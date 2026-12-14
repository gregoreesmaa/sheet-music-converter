#!/usr/bin/env python3
"""CPU-only unit tests for live per-draw Rust ``photo-degrade --stdin-worker`` integration.

Covers:
  1. ``rust_degrade_worker.py``:
     - Deterministic SplitMix64 seed & coin-flip derivation from ``(base_seed, row_idx, draw_count)``.
     - Persistent per-thread worker lifecycle, JSON-lines stdin/stdout protocol, scratch file reuse,
       auto-restart on broken pipe / EOF, thread safety, and clean ``.close()`` teardown.
     - Optional live smoke test against the real ``photo-degrade`` binary if ``--stdin-worker`` is built.
  2. ``uni_omr.py`` (``UniFullPageDataset``):
     - Two consecutive draws of the same clean page produce distinct deterministic seeds & distinct
       degraded images.
     - Clean-vs-degraded split over 200 draws matches ~65% / 35% within tolerance.
     - Same ``(base_seed, row_idx, draw_count)`` is 100% bit-reproducible (both degraded & clean draws).
     - Legacy PIL ``apply_online_augment`` / ``apply_offline_photo_rejit`` are skipped when
       ``online_rust_degrade`` handles the row (zero double-degradation).
     - ``clean_image`` override is used for ``*_photo.jpg`` rows when present; offline ``*_photo.jpg``
       rows without ``clean_image`` fall back cleanly without double-degrading; ``neg_control`` rows
       bypass Rust ``photo-degrade``.
  3. ``train_uni_v2.py``:
     - ``build_arg_parser()`` parses ``--online-rust-degrade``, ``--online-rust-degrade-prob 0.65``,
       and auto-detects ``--online-rust-degrade-bin``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import sys
from typing import Any, List, Optional
from unittest import mock

import numpy as np
from PIL import Image
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import clean_manifest_for_jit as cmj  # noqa: E402
import rust_degrade_worker as rdw  # noqa: E402
import train_uni_v2  # noqa: E402
import uni_omr  # noqa: E402


def _make_clean_sheet(width: int = 192, height: int = 256) -> Image.Image:
    arr = np.full((height, width, 3), (248, 246, 242), dtype=np.uint8)
    for sys_y in (int(height * 0.20), int(height * 0.50), int(height * 0.78)):
        for line_i in range(5):
            y = sys_y + line_i * 5
            if 0 <= y < height - 1:
                arr[y : y + 2, 16 : width - 16] = (20, 20, 24)
    return Image.fromarray(arr, mode="RGB")


def _write_dummy_bekern(path: Path) -> Path:
    path.write_text(
        "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar\n",
        encoding="utf-8",
    )
    return path


class _FakeStdinWorkerProc:
    """In-process mock of ``photo-degrade --stdin-worker`` speaking the exact JSON-lines protocol."""

    def __init__(
        self,
        records: List[dict[str, Any]],
        fail_on_write_idx: Optional[int] = None,
    ) -> None:
        self._records = records
        self._fail_on_write_idx = fail_on_write_idx
        self._write_count = 0
        self._alive = True
        self._pending_resp: str = ""
        self.terminated = False
        self.stdin = self._FakeStdin(self)
        self.stdout = self._FakeStdout(self)
        self.stderr = io.StringIO()

    class _FakeStdin:
        def __init__(self, parent: "_FakeStdinWorkerProc") -> None:
            self._p = parent

        def write(self, data: str) -> int:
            if not self._p._alive:
                raise BrokenPipeError("worker closed")
            idx = self._p._write_count
            self._p._write_count += 1
            if self._p._fail_on_write_idx is not None and idx == self._p._fail_on_write_idx:
                self._p._alive = False
                raise BrokenPipeError("simulated broken pipe")
            req = json.loads(data.strip())
            self._p._handle_req(req)
            return len(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            self._p._alive = False

    class _FakeStdout:
        def __init__(self, parent: "_FakeStdinWorkerProc") -> None:
            self._p = parent

        def readline(self) -> str:
            if not self._p._pending_resp:
                return ""
            out = self._p._pending_resp
            self._p._pending_resp = ""
            return out

        def close(self) -> None:
            pass

    def _handle_req(self, req: dict[str, Any]) -> None:
        self._records.append(dict(req))
        in_path = Path(req["in"])
        out_path = Path(req["out"])
        seed = int(req["seed"])
        max_w = int(req.get("max_width", 1536))
        fmt = str(req.get("format", "jpeg")).lower()

        with Image.open(in_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if max_w > 0 and w > max_w:
                new_h = max(16, int(round(h * (max_w / float(w)))))
                rgb = rgb.resize((max_w, new_h), Image.Resampling.BILINEAR)
            arr = np.array(rgb, dtype=np.uint8, copy=True)

        # Deterministic seed-dependent pixel perturbation (simulates distinct perspective/lighting)
        rng = np.random.default_rng(seed & ((1 << 64) - 1))
        shift_x = int(rng.integers(-6, 7))
        shift_y = int(rng.integers(-6, 7))
        tint = rng.integers(-18, 19, size=(1, 1, 3), dtype=np.int16)
        arr = np.roll(arr, shift=(shift_y, shift_x), axis=(0, 1))
        arr = np.clip(arr.astype(np.int16) + tint, 0, 255).astype(np.uint8)
        # Stamp unique seed bytes into a small corner patch so even tiny images differ bit-for-bit
        arr[0:4, 0:4, 0] = (seed >> 0) & 0xFF
        arr[0:4, 0:4, 1] = (seed >> 8) & 0xFF
        arr[0:4, 0:4, 2] = (seed >> 16) & 0xFF

        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_fmt = "PNG" if fmt == "png" else "JPEG"
        Image.fromarray(arr, mode="RGB").save(out_path, format=save_fmt, quality=92)
        self._pending_resp = json.dumps({"ok": True, "out": str(out_path), "ms": 2}) + "\n"

    def poll(self) -> Optional[int]:
        return None if self._alive else 1

    def terminate(self) -> None:
        self._alive = False
        self.terminated = True

    def kill(self) -> None:
        self._alive = False
        self.terminated = True

    def wait(self, timeout: Optional[float] = None) -> int:
        return 0


def test_consecutive_draws_distinct_seeds_and_distinct_degraded_images(tmp_path: Path):
    clean_p = tmp_path / "sheet_01.png"
    _make_clean_sheet(192, 256).save(clean_p)
    bek = _write_dummy_bekern(tmp_path / "s00.txt")

    records: List[dict[str, Any]] = []
    pool = rdw.RustPhotoDegradeWorkerPool(
        worker_factory=lambda: _FakeStdinWorkerProc(records),
        scratch_dir=tmp_path / "scratch",
    )
    try:
        ds = uni_omr.UniFullPageDataset(
            [(clean_p, [bek], "printed")],
            fullpage_max_dim=192,
            augment=True,
            online_rust_degrade=True,
            online_rust_degrade_prob=1.0,
            online_rust_degrade_seed=1234,
            online_rust_degrade_pool=pool,
        )
        draw0 = ds[0]
        draw1 = ds[0]

        assert ds._rust_draw_counts[0] == 2
        assert len(records) == 2
        assert records[0]["seed"] == rdw.derive_draw_seed(1234, 0, 0)
        assert records[1]["seed"] == rdw.derive_draw_seed(1234, 0, 1)
        assert records[0]["seed"] != records[1]["seed"]
        assert records[0]["in"] == str(clean_p)
        assert records[1]["in"] == str(clean_p)
        assert not np.array_equal(draw0["image"].numpy(), draw1["image"].numpy())
    finally:
        pool.close()


def test_clean_vs_photo_split_over_200_draws_and_skips_legacy_pil_aug(tmp_path: Path):
    clean_p = tmp_path / "sheet_split.png"
    _make_clean_sheet(192, 256).save(clean_p)
    bek = _write_dummy_bekern(tmp_path / "s00.txt")

    records: List[dict[str, Any]] = []
    pool = rdw.RustPhotoDegradeWorkerPool(
        worker_factory=lambda: _FakeStdinWorkerProc(records),
        scratch_dir=tmp_path / "scratch",
    )
    try:
        ds = uni_omr.UniFullPageDataset(
            [(clean_p, [bek], "printed")],
            fullpage_max_dim=192,
            augment=True,
            aug_prob=0.65,
            online_rust_degrade=True,
            online_rust_degrade_prob=0.65,
            online_rust_degrade_seed=42,
            online_rust_degrade_pool=pool,
        )
        with mock.patch.object(uni_omr, "apply_online_augment") as m_online, mock.patch.object(
            uni_omr, "apply_offline_photo_rejit"
        ) as m_rejit:
            for _ in range(200):
                _ = ds[0]
            assert m_online.call_count == 0, "Legacy PIL apply_online_augment must be skipped"
            assert m_rejit.call_count == 0, "Legacy apply_offline_photo_rejit must be skipped"

        degraded_count = len(records)
        clean_count = 200 - degraded_count
        assert ds._rust_draw_counts[0] == 200
        # 200 * 0.65 = 130 (sigma ~= 6.75); generous +/-3.5 sigma band -> [105, 155]
        assert 105 <= degraded_count <= 155, f"Expected ~130/200 degraded (65%), got {degraded_count}"
        assert 45 <= clean_count <= 95, f"Expected ~70/200 clean (35%), got {clean_count}"
    finally:
        pool.close()


def test_bit_reproducibility_for_same_base_seed_row_idx_draw_count(tmp_path: Path):
    clean_p = tmp_path / "sheet_repro.png"
    _make_clean_sheet(192, 256).save(clean_p)
    bek = _write_dummy_bekern(tmp_path / "s00.txt")

    rec_a: List[dict[str, Any]] = []
    rec_b: List[dict[str, Any]] = []
    pool_a = rdw.RustPhotoDegradeWorkerPool(
        worker_factory=lambda: _FakeStdinWorkerProc(rec_a),
        scratch_dir=tmp_path / "scratch_a",
    )
    pool_b = rdw.RustPhotoDegradeWorkerPool(
        worker_factory=lambda: _FakeStdinWorkerProc(rec_b),
        scratch_dir=tmp_path / "scratch_b",
    )
    try:
        ds_a = uni_omr.UniFullPageDataset(
            [(clean_p, [bek], "printed")],
            fullpage_max_dim=192,
            augment=True,
            online_rust_degrade=True,
            online_rust_degrade_prob=0.65,
            online_rust_degrade_seed=777,
            online_rust_degrade_pool=pool_a,
        )
        ds_b = uni_omr.UniFullPageDataset(
            [(clean_p, [bek], "printed")],
            fullpage_max_dim=192,
            augment=True,
            online_rust_degrade=True,
            online_rust_degrade_prob=0.65,
            online_rust_degrade_seed=777,
            online_rust_degrade_pool=pool_b,
        )
        # Verify 20 consecutive draws (mixing degraded & clean draws) are bit-for-bit identical
        for dc in range(20):
            img_a = ds_a[0]["image"].numpy()
            img_b = ds_b[0]["image"].numpy()
            assert np.array_equal(img_a, img_b), f"Mismatch at draw_count={dc}"
        assert [r["seed"] for r in rec_a] == [r["seed"] for r in rec_b]
        assert len(rec_a) > 0 and len(rec_a) < 20
    finally:
        pool_a.close()
        pool_b.close()


def test_clean_image_override_offline_photo_fallback_and_neg_control_bypass(tmp_path: Path):
    clean_p = tmp_path / "piece_01.png"
    photo_with_clean = tmp_path / "piece_01_photo.jpg"
    photo_orphan = tmp_path / "piece_02_photo.jpg"
    neg_p = tmp_path / "neg_control_01.png"
    _make_clean_sheet(192, 256).save(clean_p)
    _make_clean_sheet(192, 256).save(photo_with_clean, format="JPEG", quality=85)
    _make_clean_sheet(192, 256).save(photo_orphan, format="JPEG", quality=85)
    _make_clean_sheet(192, 256).save(neg_p)
    bek = _write_dummy_bekern(tmp_path / "s00.txt")

    records: List[dict[str, Any]] = []
    pool = rdw.RustPhotoDegradeWorkerPool(
        worker_factory=lambda: _FakeStdinWorkerProc(records),
        scratch_dir=tmp_path / "scratch",
    )
    try:
        pairs = [
            {"image": photo_with_clean, "clean_image": clean_p, "bekerns": [bek], "domain": "printed"},
            {"image": photo_orphan, "bekerns": [bek], "domain": "printed"},
            {"image": neg_p, "bekerns": [], "domain": "neg_control"},
        ]
        ds = uni_omr.UniFullPageDataset(
            pairs,
            fullpage_max_dim=192,
            augment=True,
            online_rust_degrade=True,
            online_rust_degrade_prob=1.0,
            online_rust_degrade_seed=99,
            online_rust_degrade_pool=pool,
        )
        _ = ds[0]  # has clean_image -> Rust degrades clean_p (NOT photo_with_clean)
        _ = ds[1]  # orphan *_photo.jpg without clean_image -> NO Rust double-degrade
        _ = ds[2]  # neg_control -> bypasses Rust degrade

        assert len(records) == 1
        assert records[0]["in"] == str(clean_p)
        assert ds._rust_draw_counts == [1, 0, 0]
    finally:
        pool.close()


def test_worker_pool_auto_restart_on_pipe_error_and_multithreaded_cleanup(tmp_path: Path):
    clean_p = tmp_path / "sheet_mt.png"
    _make_clean_sheet(192, 256).save(clean_p)

    # 1. Auto-restart on BrokenPipeError on first write
    spawned: List[_FakeStdinWorkerProc] = []
    records: List[dict[str, Any]] = []

    def _flaky_factory() -> _FakeStdinWorkerProc:
        fail_idx = 0 if len(spawned) == 0 else None
        p = _FakeStdinWorkerProc(records, fail_on_write_idx=fail_idx)
        spawned.append(p)
        return p

    scratch_dir = tmp_path / "scratch_mt"
    pool = rdw.RustPhotoDegradeWorkerPool(worker_factory=_flaky_factory, scratch_dir=scratch_dir)
    arr = pool.degrade(clean_p, seed=12345, max_width=192)
    assert arr.dtype == np.uint8 and arr.ndim == 3 and arr.shape[2] == 3
    assert len(spawned) == 2, "Expected 1 initial spawn + 1 auto-restart after BrokenPipeError"
    assert len(records) == 1
    pool.close()
    assert not list(scratch_dir.glob("uniomr_rust_degrade_*")), "Scratch files must be cleaned up on close()"

    # 2. Multi-threaded safety: 4 worker threads, 16 calls total -> <= 4 persistent workers
    mt_spawned: List[_FakeStdinWorkerProc] = []
    mt_records: List[dict[str, Any]] = []

    def _mt_factory() -> _FakeStdinWorkerProc:
        p = _FakeStdinWorkerProc(mt_records)
        mt_spawned.append(p)
        return p

    with rdw.RustPhotoDegradeWorkerPool(worker_factory=_mt_factory, scratch_dir=scratch_dir) as mt_pool:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(mt_pool.degrade, clean_p, rdw.derive_draw_seed(42, i, 0), 192)
                for i in range(16)
            ]
            imgs = [f.result() for f in futs]
        assert len(imgs) == 16
        assert 1 <= len(mt_spawned) <= 4
        assert len(mt_records) == 16
    assert all(p.poll() is not None for p in mt_spawned)
    assert not list(scratch_dir.glob("uniomr_rust_degrade_*"))


def test_train_uni_v2_arg_parser_online_rust_degrade_flags():
    parser = train_uni_v2.build_arg_parser()

    defaults = parser.parse_args([])
    assert defaults.online_rust_degrade is False
    assert defaults.online_rust_degrade_prob == pytest.approx(0.65)
    assert defaults.online_rust_degrade_real_prob == pytest.approx(0.50)
    assert defaults.real_sheet_jit_mode == "camera_only"
    assert defaults.real_sheet_jit_strength == pytest.approx(0.40)
    assert defaults.online_rust_degrade_profile_mix == "variance_v4"
    assert defaults.dedup_offline_photos is False
    assert Path(defaults.online_rust_degrade_bin).name in ("photo-degrade.exe", "photo-degrade")

    parsed = parser.parse_args(
        [
            "--online-rust-degrade",
            "--online-rust-degrade-prob",
            "0.65",
            "--online-rust-degrade-real-prob",
            "0.45",
            "--real-sheet-jit-mode",
            "camera_only",
            "--real-sheet-jit-strength",
            "0.35",
            "--online-rust-degrade-profile-mix",
            "variance_v4",
            "--dedup-offline-photos",
            "--online-rust-degrade-bin",
            "custom/photo-degrade.exe",
        ]
    )
    assert parsed.online_rust_degrade is True
    assert parsed.online_rust_degrade_prob == pytest.approx(0.65)
    assert parsed.online_rust_degrade_real_prob == pytest.approx(0.45)
    assert parsed.real_sheet_jit_mode == "camera_only"
    assert parsed.real_sheet_jit_strength == pytest.approx(0.35)
    assert parsed.online_rust_degrade_profile_mix == "variance_v4"
    assert parsed.dedup_offline_photos is True
    assert parsed.online_rust_degrade_bin == "custom/photo-degrade.exe"


def test_clean_manifest_for_jit_dedup_and_cli(tmp_path: Path):
    # Create clean + photo image pairs on disk
    pr_clean = tmp_path / "printed_01.png"
    pr_photo = tmp_path / "printed_01_photo.jpg"
    hw_clean_deg = tmp_path / "hw_clean_01.png"
    hw_clean_deg_photo = tmp_path / "hw_clean_01_photo.jpg"
    hw_legacy = tmp_path / "hw_legacy_01.png"
    hw_legacy_photo = tmp_path / "hw_legacy_01_photo.jpg"
    rhw_gold = tmp_path / "rhw_gold_01.jpg"
    rhw_gold_photo = tmp_path / "rhw_gold_01_photo.jpg"
    rhw_pseudo_orig = tmp_path / "rhw_pseudo_orig_01.jpg"
    rhw_pseudo_photo = tmp_path / "rhw_pseudo_01_photo.jpg"
    orphan_photo = tmp_path / "orphan_sheet_photo.jpg"
    neg_clean = tmp_path / "neg_control_01.png"
    neg_photo = tmp_path / "neg_control_02_photo.jpg"
    for p in (
        pr_clean,
        pr_photo,
        hw_clean_deg,
        hw_clean_deg_photo,
        hw_legacy,
        hw_legacy_photo,
        rhw_gold,
        rhw_gold_photo,
        rhw_pseudo_orig,
        rhw_pseudo_photo,
        orphan_photo,
        neg_clean,
        neg_photo,
    ):
        _make_clean_sheet(128, 160).save(p)

    b_pr = _write_dummy_bekern(tmp_path / "b_pr.txt")
    b_hwc = _write_dummy_bekern(tmp_path / "b_hwc.txt")
    b_hwl = _write_dummy_bekern(tmp_path / "b_hwl.txt")
    b_gold = _write_dummy_bekern(tmp_path / "b_gold.txt")
    b_pseudo = _write_dummy_bekern(tmp_path / "b_pseudo.txt")
    b_orphan = _write_dummy_bekern(tmp_path / "b_orphan.txt")

    in_rows = [
        # Printed clean + photo duplicate
        {"image": str(pr_clean), "bekerns": [str(b_pr)], "domain": "printed", "source": "pdmx", "era": "20c_21c", "capture": "clean"},
        {"image": str(pr_photo), "bekerns": [str(b_pr)], "domain": "printed", "source": "pdmx", "era": "20c_21c", "capture": "photo", "photo_degraded": True},
        # hw_sim clean_for_degrade + photo duplicate
        {"image": str(hw_clean_deg), "bekerns": [str(b_hwc)], "domain": "hw_sim", "substrate_mode": "clean_for_degrade", "era": "20c_21c"},
        {"image": str(hw_clean_deg_photo), "bekerns": [str(b_hwc)], "domain": "hw_sim", "substrate_mode": "clean_for_degrade", "era": "20c_21c", "photo_degraded": True},
        # Legacy already-aged hw_sim + photo duplicate
        {"image": str(hw_legacy), "bekerns": [str(b_hwl)], "domain": "hw_sim", "era": "19c"},
        {"image": str(hw_legacy_photo), "bekerns": [str(b_hwl)], "domain": "hw_sim", "era": "19c", "photo_degraded": True},
        # real_hw_gold clean + photo duplicate
        {"image": str(rhw_gold), "bekerns": [str(b_gold)], "domain": "real_hw_gold", "era": "19c"},
        {"image": str(rhw_gold_photo), "bekerns": [str(b_gold)], "domain": "real_hw_gold", "era": "19c", "capture": "photo"},
        # real_hw_pseudo photo-only with orig_path pointing to clean archival scan
        {"image": str(rhw_pseudo_photo), "orig_path": str(rhw_pseudo_orig), "bekerns": [str(b_pseudo)], "domain": "real_hw_pseudo", "era": "19c", "capture": "photo"},
        # Orphan offline photo (no clean sibling, no clean file on disk) -> kept with jit_eligible=False (0 data loss)
        {"image": str(orphan_photo), "bekerns": [str(b_orphan)], "domain": "printed", "capture": "photo"},
        # neg_control rows -> untouched
        {"image": str(neg_clean), "bekerns": [], "domain": "neg_control"},
        {"image": str(neg_photo), "bekerns": [], "domain": "neg_control", "capture": "photo"},
    ]

    in_jsonl = tmp_path / "in_manifest.jsonl"
    out_jsonl = tmp_path / "out_manifest.jsonl"
    sum_json = tmp_path / "summary.json"
    in_jsonl.write_text("\n".join(json.dumps(r) for r in in_rows) + "\n", encoding="utf-8")

    rc = cmj.main(["--input", str(in_jsonl), "--output", str(out_jsonl), "--summary-json", str(sum_json)])
    assert rc == 0
    assert out_jsonl.is_file() and sum_json.is_file()

    summary = json.loads(sum_json.read_text(encoding="utf-8"))
    out_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]

    # 12 input rows -> 4 offline photo duplicates dropped -> 8 unique rows (0 sheets lost!)
    assert summary["rows_before"] == 12
    assert summary["rows_after"] == 8
    assert summary["offline_photo_duplicates_dropped"] == 4
    assert summary["offline_photo_rows_reverted_to_clean"] == 1
    assert summary["orphan_offline_photo_rows_kept"] == 1
    assert summary["neg_control_rows"] == 2
    assert summary["jit_full_rows"] == 2  # printed + hw_sim(clean_for_degrade)
    assert summary["jit_camera_only_rows"] == 3  # hw_sim(legacy) + real_hw_gold + real_hw_pseudo
    assert len(out_rows) == 8

    by_img = {Path(r["image"]).name: r for r in out_rows}
    assert by_img["printed_01.png"]["jit_eligible"] is True
    assert by_img["printed_01.png"]["is_already_aged"] is False
    assert by_img["hw_clean_01.png"]["jit_eligible"] is True
    assert by_img["hw_clean_01.png"]["is_already_aged"] is False
    assert by_img["hw_legacy_01.png"]["jit_eligible"] is True
    assert by_img["hw_legacy_01.png"]["is_already_aged"] is True
    assert by_img["rhw_gold_01.jpg"]["jit_eligible"] is True
    assert by_img["rhw_gold_01.jpg"]["is_already_aged"] is True
    assert by_img["rhw_pseudo_orig_01.jpg"]["jit_eligible"] is True
    assert by_img["rhw_pseudo_orig_01.jpg"]["is_already_aged"] is True
    assert by_img["rhw_pseudo_orig_01.jpg"]["capture"] == "clean"
    assert by_img["orphan_sheet_photo.jpg"]["jit_eligible"] is False
    assert by_img["neg_control_01.png"]["jit_eligible"] is False
    assert by_img["neg_control_02_photo.jpg"]["jit_eligible"] is False


def test_clean_manifest_sibling_dir_resolution_and_post_resolve_dedup(tmp_path: Path):
    # 1. photo_out/ -> sibling clean_pages/
    wave_b = tmp_path / "font10x_wave_b"
    (wave_b / "photo_out").mkdir(parents=True)
    (wave_b / "clean_pages").mkdir(parents=True)
    wb_photo = wave_b / "photo_out" / "QmABC_b14_p01_photo.jpg"
    wb_clean = wave_b / "clean_pages" / "QmABC_b14_p01.png"
    _make_clean_sheet(96, 128).save(wb_photo, format="JPEG", quality=85)
    _make_clean_sheet(96, 128).save(wb_clean)

    # 2. pages/ -> _work/musescore/batch_000/sc_00001-2.png & _work/osmd/sc_00003_osmd.png
    rr = tmp_path / "phase1_printed_10k"
    (rr / "pages").mkdir(parents=True)
    (rr / "_work" / "musescore" / "batch_000").mkdir(parents=True)
    (rr / "_work" / "osmd").mkdir(parents=True)
    ms_photo = rr / "pages" / "sc_00001_p02_photo.jpg"
    ms_clean = rr / "_work" / "musescore" / "batch_000" / "sc_00001-2.png"
    osmd_photo = rr / "pages" / "sc_00003_p01_photo.jpg"
    osmd_clean = rr / "_work" / "osmd" / "sc_00003_osmd.png"
    for p in (ms_photo, ms_clean, osmd_photo, osmd_clean):
        _make_clean_sheet(96, 128).save(p)

    # 3. pages_photo/ with _p0_photo -> sibling pages/u01_anc_0201.jpg
    u01 = tmp_path / "exp_u01_interior_gold_wave2"
    (u01 / "pages_photo").mkdir(parents=True)
    (u01 / "pages").mkdir(parents=True)
    u01_photo = u01 / "pages_photo" / "u01_anc_0201_p0_photo.jpg"
    u01_clean = u01 / "pages" / "u01_anc_0201.jpg"
    _make_clean_sheet(96, 128).save(u01_photo, format="JPEG", quality=85)
    _make_clean_sheet(96, 128).save(u01_clean, format="JPEG", quality=92)

    # 4. pages_photo/ with p_0083_ prefix -> renders/tab_a4/pvg_...png
    pvg = tmp_path / "pvg_tab"
    (pvg / "pages_photo").mkdir(parents=True)
    (pvg / "renders" / "tab_a4").mkdir(parents=True)
    pvg_photo = pvg / "pages_photo" / "p_0083_pvg_QmXYZ_Bravura_a4-3_photo.jpg"
    pvg_clean = pvg / "renders" / "tab_a4" / "pvg_QmXYZ_Bravura_a4-3.png"
    _make_clean_sheet(96, 128).save(pvg_photo, format="JPEG", quality=85)
    _make_clean_sheet(96, 128).save(pvg_clean)

    # 5. Cross-wave NIFC sibling: nifc_all_503_photo/ -> nifc_wave1/images/
    (tmp_path / "nifc_all_503_photo").mkdir(parents=True)
    (tmp_path / "nifc_wave1" / "images").mkdir(parents=True)
    nifc_photo = tmp_path / "nifc_all_503_photo" / "nifc_pl-wtm--r-238_p06_photo.jpg"
    nifc_clean = tmp_path / "nifc_wave1" / "images" / "nifc_pl-wtm--r-238_p06.jpg"
    _make_clean_sheet(96, 128).save(nifc_photo, format="JPEG", quality=85)
    _make_clean_sheet(96, 128).save(nifc_clean, format="JPEG", quality=92)

    # 6. Cross-shard safety: exp_d14_unpacked/pages/*_photo.jpg MUST NOT falsely match exp_d15_unpacked/pages/*.jpg
    (tmp_path / "exp_d14_unpacked" / "pages").mkdir(parents=True)
    (tmp_path / "exp_d15_unpacked" / "pages").mkdir(parents=True)
    d14_photo = tmp_path / "exp_d14_unpacked" / "pages" / "expd9_modern_pencil_000001_photo.jpg"
    d15_clean = tmp_path / "exp_d15_unpacked" / "pages" / "expd9_modern_pencil_000001.jpg"
    _make_clean_sheet(96, 128).save(d14_photo, format="JPEG", quality=85)
    _make_clean_sheet(96, 128).save(d15_clean, format="JPEG", quality=92)

    # 7. Post-resolution dedup: clean row & photo row with different bekern paths but same resolved (clean_image, bekern_sha256)
    b_a = _write_dummy_bekern(tmp_path / "b_a.txt")
    b_b = _write_dummy_bekern(tmp_path / "b_b.txt")
    b_c = _write_dummy_bekern(tmp_path / "b_c.txt")
    b_d = _write_dummy_bekern(tmp_path / "b_d.txt")
    b_e = _write_dummy_bekern(tmp_path / "b_e.txt")
    b_f = _write_dummy_bekern(tmp_path / "b_f.txt")
    b_g = _write_dummy_bekern(tmp_path / "b_g.txt")
    b_h = _write_dummy_bekern(tmp_path / "b_h.txt")

    rows = [
        # Photo row + separate native clean row that resolve to the SAME (wb_clean, bekern_sha256="")
        {"image": str(wb_photo), "bekerns": [str(b_a)], "domain": "printed", "capture": "photo"},
        {"image": str(wb_clean), "bekerns": [str(b_b)], "domain": "printed", "capture": "clean"},
        # _work/musescore & _work/osmd
        {"image": str(ms_photo), "bekerns": [str(b_c)], "domain": "printed", "capture": "photo"},
        {
            "image": str(osmd_photo),
            "bekerns": [str(b_d)],
            "domain": "printed",
            "capture": "photo",
            "provenance": {"n_pages_in_score": 1},
        },
        # _p0_photo -> pages/
        {"image": str(u01_photo), "bekerns": [str(b_e)], "domain": "real_hw_gold", "capture": "photo"},
        # p_0083_ prefix -> renders/
        {"image": str(pvg_photo), "bekerns": [str(b_f)], "domain": "printed", "capture": "photo"},
        # cross-wave NIFC
        {"image": str(nifc_photo), "bekerns": [str(b_g)], "domain": "real_hw_gold", "capture": "photo"},
        # cross-shard exp_d14 photo MUST remain orphan (NOT match exp_d15 clean!)
        {"image": str(d14_photo), "bekerns": [str(b_h)], "domain": "hw_sim", "capture": "photo"},
    ]

    cleaned, summary = cmj.clean_manifest_rows_for_jit(rows, check_disk=True, base_dir=tmp_path)

    # 8 input rows -> 1 post-resolution duplicate dropped (wb_photo collided with native wb_clean) -> 7 unique rows
    assert summary["rows_before"] == 8
    assert summary["rows_after"] == 7
    assert summary["offline_photo_duplicates_dropped"] == 1
    assert summary["offline_photo_rows_reverted_to_clean"] == 5
    assert summary["orphan_offline_photo_rows_kept"] == 1

    by_name = {Path(r["image"]).name: r for r in cleaned}
    assert set(by_name.keys()) == {
        "QmABC_b14_p01.png",
        "sc_00001-2.png",
        "sc_00003_osmd.png",
        "u01_anc_0201.jpg",
        "pvg_QmXYZ_Bravura_a4-3.png",
        "nifc_pl-wtm--r-238_p06.jpg",
        "expd9_modern_pencil_000001_photo.jpg",
    }
    # Native clean row won over reverted photo duplicate
    assert "replaced_offline_photo" not in by_name["QmABC_b14_p01.png"]
    assert by_name["QmABC_b14_p01.png"]["jit_eligible"] is True
    # Reverted clean masters are verified files & JIT-eligible
    for name in (
        "sc_00001-2.png",
        "sc_00003_osmd.png",
        "u01_anc_0201.jpg",
        "pvg_QmXYZ_Bravura_a4-3.png",
        "nifc_pl-wtm--r-238_p06.jpg",
    ):
        assert by_name[name]["jit_eligible"] is True
        assert Path(by_name[name]["image"]).is_file()
        assert not cmj.is_offline_photo_path(by_name[name]["image"])
    # exp_d14 photo stayed orphan (zero false cross-shard match)
    assert by_name["expd9_modern_pencil_000001_photo.jpg"]["jit_eligible"] is False


def test_fullpage_dataset_dedup_offline_photos_in_memory(tmp_path: Path):
    pr_clean = tmp_path / "p1.png"
    pr_photo = tmp_path / "p1_photo.jpg"
    hw_clean = tmp_path / "h1.png"
    hw_photo = tmp_path / "h1_photo.jpg"
    neg_p = tmp_path / "neg_control_1.png"
    for p in (pr_clean, pr_photo, hw_clean, hw_photo, neg_p):
        _make_clean_sheet(128, 160).save(p)
    b1 = _write_dummy_bekern(tmp_path / "b1.txt")
    b2 = _write_dummy_bekern(tmp_path / "b2.txt")

    pairs = [
        {"image": pr_clean, "bekerns": [b1], "domain": "printed"},
        {"image": pr_photo, "bekerns": [b1], "domain": "printed", "photo_degraded": True},
        {"image": hw_photo, "clean_image": hw_clean, "bekerns": [b2], "domain": "hw_sim", "substrate_mode": "clean_for_degrade"},
        {"image": neg_p, "bekerns": [], "domain": "neg_control"},
    ]
    ds = uni_omr.UniFullPageDataset(
        pairs,
        fullpage_max_dim=128,
        augment=False,
        dedup_offline_photos=True,
    )
    assert len(ds) == 3
    assert ds.dedup_offline_photo_stats["offline_photo_duplicates_dropped"] == 1
    assert ds.dedup_offline_photo_stats["offline_photo_rows_reverted_to_clean"] == 1
    assert ds.dedup_offline_photo_stats["neg_control_rows"] == 1
    kept_names = [Path(e["image"]).name for e in ds.pairs]
    assert kept_names == ["p1.png", "h1.png", "neg_control_1.png"]


def test_domain_aware_jit_routing_printed_hwsim_realhw_and_neg_control(tmp_path: Path):
    pr_clean = tmp_path / "printed_clean.png"
    hw_clean = tmp_path / "hw_clean_for_degrade.png"
    hw_aged = tmp_path / "hw_legacy_aged.png"
    rhw_gold = tmp_path / "real_hw_gold_01.jpg"
    neg_p = tmp_path / "neg_control_01.png"
    for p in (pr_clean, hw_clean, hw_aged, rhw_gold, neg_p):
        _make_clean_sheet(192, 256).save(p)
    bek = _write_dummy_bekern(tmp_path / "s00.txt")

    records: List[dict[str, Any]] = []
    pool = rdw.RustPhotoDegradeWorkerPool(
        worker_factory=lambda: _FakeStdinWorkerProc(records),
        scratch_dir=tmp_path / "scratch_dom",
    )
    try:
        pairs = [
            {"image": pr_clean, "bekerns": [bek], "domain": "printed"},
            {"image": hw_clean, "bekerns": [bek], "domain": "hw_sim", "substrate_mode": "clean_for_degrade"},
            {"image": hw_aged, "bekerns": [bek], "domain": "hw_sim"},
            {"image": rhw_gold, "bekerns": [bek], "domain": "real_hw_gold"},
            {"image": neg_p, "bekerns": [], "domain": "neg_control"},
        ]
        ds = uni_omr.UniFullPageDataset(
            pairs,
            fullpage_max_dim=192,
            augment=True,
            online_rust_degrade=True,
            online_rust_degrade_prob=0.65,
            online_rust_degrade_real_prob=0.50,
            online_rust_degrade_profile_mix="variance_v4",
            real_sheet_jit_mode="camera_only",
            real_sheet_jit_strength=0.40,
            online_rust_degrade_seed=2026,
            online_rust_degrade_pool=pool,
        )

        # Draw each row 200 times to verify probabilities & profile routing
        for _ in range(200):
            for idx in range(5):
                _ = ds[idx]

        by_in: dict[str, List[dict[str, Any]]] = {}
        for r in records:
            by_in.setdefault(Path(r["in"]).name, []).append(r)

        # 1. Clean printed & clean_for_degrade hw_sim -> ~65% full variance_v4
        for fname in ("printed_clean.png", "hw_clean_for_degrade.png"):
            recs = by_in.get(fname, [])
            assert 105 <= len(recs) <= 155, f"{fname}: expected ~130/200 (65%), got {len(recs)}"
            assert all(r.get("profile_mix") == "variance_v4" for r in recs)
            assert all(r.get("fast_banks") is True for r in recs)
            assert all("profile" not in r for r in recs)

        # 2. Legacy already-aged hw_sim & real_hw_gold -> ~50% camera-only
        for fname in ("hw_legacy_aged.png", "real_hw_gold_01.jpg"):
            recs = by_in.get(fname, [])
            assert 75 <= len(recs) <= 125, f"{fname}: expected ~100/200 (50%), got {len(recs)}"
            assert all(r.get("profile") == "camera-only" for r in recs)
            assert all(r.get("fast_banks") is True for r in recs)
            assert all(r.get("strength") == pytest.approx(0.40) for r in recs)

        # 3. neg_control -> 0%
        assert len(by_in.get("neg_control_01.png", [])) == 0

        # 4. Consecutive draws of the same real HW sheet produce distinct seeds & distinct images
        rec_rhw: List[dict[str, Any]] = []
        pool_rhw = rdw.RustPhotoDegradeWorkerPool(
            worker_factory=lambda: _FakeStdinWorkerProc(rec_rhw),
            scratch_dir=tmp_path / "scratch_rhw",
        )
        try:
            ds_rhw = uni_omr.UniFullPageDataset(
                [{"image": rhw_gold, "bekerns": [bek], "domain": "real_hw_gold"}],
                fullpage_max_dim=192,
                augment=True,
                online_rust_degrade=True,
                online_rust_degrade_real_prob=1.0,
                real_sheet_jit_mode="camera_only",
                online_rust_degrade_seed=31415,
                online_rust_degrade_pool=pool_rhw,
            )
            d0 = ds_rhw[0]["image"].numpy()
            d1 = ds_rhw[0]["image"].numpy()
            assert len(rec_rhw) == 2
            assert rec_rhw[0]["seed"] != rec_rhw[1]["seed"]
            assert rec_rhw[0]["profile"] in ("camera-only", "phone-photo")
            assert not np.array_equal(d0, d1)
        finally:
            pool_rhw.close()
    finally:
        pool.close()


@pytest.mark.skipif(
    not rdw.binary_supports_stdin_worker(),
    reason="Release photo-degrade binary with --stdin-worker not built yet",
)
def test_real_rust_binary_stdin_worker_smoke(tmp_path: Path):
    clean_p = tmp_path / "sheet_real.png"
    _make_clean_sheet(384, 512).save(clean_p)
    with rdw.RustPhotoDegradeWorkerPool(scratch_dir=tmp_path / "real_scratch") as pool:
        arr0 = pool.degrade(
            clean_p,
            seed=rdw.derive_draw_seed(42, 0, 0),
            max_width=384,
            profile_mix="variance_v4",
            fast_banks=True,
        )
        arr1 = pool.degrade(
            clean_p,
            seed=rdw.derive_draw_seed(42, 0, 1),
            max_width=384,
            profile_mix="variance_v4",
            fast_banks=True,
        )
        arr_cam = pool.degrade(
            clean_p,
            seed=rdw.derive_draw_seed(42, 1, 0),
            max_width=384,
            profile="phone-photo",
            reduced=True,
            fast_banks=True,
            strength=0.40,
        )
        assert arr0.dtype == np.uint8 and arr0.ndim == 3 and arr0.shape[2] == 3
        assert arr1.dtype == np.uint8 and arr1.ndim == 3 and arr1.shape[2] == 3
        assert arr_cam.dtype == np.uint8 and arr_cam.ndim == 3 and arr_cam.shape[2] == 3
        assert not np.array_equal(arr0, arr1)


def _make_transparent_rgba_sheet(width: int = 256, height: int = 320) -> Image.Image:
    """Synthetic RGBA sheet with transparent black (0,0,0,0) background and opaque black staff/notehead."""
    rgba = np.zeros((height, width, 4), dtype=np.uint8)  # (0, 0, 0, 0) -> turns pitch black if uncomposited!
    for line_i in range(5):
        y = int(height * 0.40) + line_i * 6
        rgba[y : y + 2, 24 : width - 24] = (0, 0, 0, 255)
    # Opaque black notehead in the center
    rgba[int(height * 0.40) + 4 : int(height * 0.40) + 18, width // 2 - 8 : width // 2 + 8] = (0, 0, 0, 255)
    return Image.fromarray(rgba, mode="RGBA")


def test_transparent_rgba_png_white_bg_clean_and_rust_degrade(tmp_path: Path):
    rgba_p = tmp_path / "musescore_transparent_rgba.png"
    _make_transparent_rgba_sheet(256, 320).save(rgba_p, format="PNG")
    bek = _write_dummy_bekern(tmp_path / "s00.txt")

    # 1. Direct helper checks (RGBA, LA, P-with-transparency)
    rgb_from_uni = uni_omr._open_rgb_white_bg(rgba_p)
    rgb_from_rdw = rdw._open_rgb_white_bg(rgba_p)
    assert rgb_from_uni.mode == "RGB"
    assert rgb_from_rdw.mode == "RGB"
    assert float(np.asarray(rgb_from_uni, dtype=np.float32).mean()) > 220.0
    assert float(np.asarray(rgb_from_rdw, dtype=np.float32).mean()) > 220.0

    # LA mode (transparent black background)
    la_arr = np.zeros((64, 64, 2), dtype=np.uint8)
    la_arr[20:28, 20:28] = (0, 255)
    la_p = tmp_path / "transparent_la.png"
    Image.fromarray(la_arr, mode="LA").save(la_p, format="PNG")
    assert float(np.asarray(uni_omr._open_rgb_white_bg(la_p), dtype=np.float32).mean()) > 220.0

    # Paletted P mode with transparency
    p_im = Image.new("P", (64, 64), 0)
    p_im.putpalette([0, 0, 0, 10, 10, 10] + [0] * (256 * 3 - 6))
    for y in range(20, 28):
        for x in range(20, 28):
            p_im.putpixel((x, y), 1)
    p_path = tmp_path / "transparent_p.png"
    p_im.save(p_path, format="PNG", transparency=0)
    assert float(np.asarray(uni_omr._open_rgb_white_bg(p_path), dtype=np.float32).mean()) > 220.0

    # 2. UniFullPageDataset clean load (must composite onto white, NOT pitch black)
    ds_clean = uni_omr.UniFullPageDataset(
        [{"image": rgba_p, "bekerns": [bek], "domain": "printed"}],
        fullpage_max_dim=256,
        augment=False,
        online_rust_degrade=False,
    )
    sample_clean = ds_clean[0]["image"].numpy()  # float32 in [0, 1]
    clean_mean_255 = float(sample_clean.mean()) * 255.0
    assert clean_mean_255 > 200.0, f"Transparent RGBA clean load turned dark! mean={clean_mean_255:.1f}"
    # Verify dark ink survived (notehead/staff is not wiped out to pure white)
    assert float(sample_clean.min()) < 0.25

    # 3. Real Rust photo-degrade.exe --stdin-worker (must composite RGBA onto white/light paper)
    if rdw.binary_supports_stdin_worker():
        with rdw.RustPhotoDegradeWorkerPool(scratch_dir=tmp_path / "rgba_rust_scratch") as pool:
            degraded = pool.degrade(
                rgba_p,
                seed=rdw.derive_draw_seed(42, 0, 0),
                max_width=256,
                profile="sheet-music",
                fast_banks=True,
                strength=0.45,
            )
            assert degraded.dtype == np.uint8 and degraded.ndim == 3 and degraded.shape[2] == 3
            deg_mean = float(degraded.mean())
            assert deg_mean > 150.0, (
                f"Real photo-degrade.exe turned transparent RGBA background dark! mean={deg_mean:.1f}"
            )

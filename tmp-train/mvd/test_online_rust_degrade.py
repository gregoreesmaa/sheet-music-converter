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
    assert Path(defaults.online_rust_degrade_bin).name in ("photo-degrade.exe", "photo-degrade")

    parsed = parser.parse_args(
        [
            "--online-rust-degrade",
            "--online-rust-degrade-prob",
            "0.65",
            "--online-rust-degrade-bin",
            "custom/photo-degrade.exe",
        ]
    )
    assert parsed.online_rust_degrade is True
    assert parsed.online_rust_degrade_prob == pytest.approx(0.65)
    assert parsed.online_rust_degrade_bin == "custom/photo-degrade.exe"


@pytest.mark.skipif(
    not rdw.binary_supports_stdin_worker(),
    reason="Release photo-degrade binary with --stdin-worker not built yet",
)
def test_real_rust_binary_stdin_worker_smoke(tmp_path: Path):
    clean_p = tmp_path / "sheet_real.png"
    _make_clean_sheet(384, 512).save(clean_p)
    with rdw.RustPhotoDegradeWorkerPool(scratch_dir=tmp_path / "real_scratch") as pool:
        arr0 = pool.degrade(clean_p, seed=rdw.derive_draw_seed(42, 0, 0), max_width=384)
        arr1 = pool.degrade(clean_p, seed=rdw.derive_draw_seed(42, 0, 1), max_width=384)
        assert arr0.dtype == np.uint8 and arr0.ndim == 3 and arr0.shape[2] == 3
        assert arr1.dtype == np.uint8 and arr1.ndim == 3 and arr1.shape[2] == 3
        assert not np.array_equal(arr0, arr1)

#!/usr/bin/env python3
"""CPU-only unit & end-to-end tests for the iter33+ Infinite Non-Blocking Async JIT Render Engine.

Covers:
  1. Non-blocking fallback when async queue is empty (0ms wait, zero GPU stalls).
  2. Strict domain isolation: ``real_hw_gold``, ``real_hw_pseudo``, ``pre_engraved``,
     and ``neg_control`` NEVER pop from ``online_jit_render_pool`` (deterministic from disk),
     while ``real_hw_gold`` & ``real_hw_pseudo`` still flow into ``camera-only`` Rust JIT degradation.
  3. Real end-to-end single-page render of BOTH:
     - ``verovio`` (varied SMuFL font, page preset, margins, spacing, svgCss, DPI bucket)
     - ``hw_sim`` (``substrate_mode="clean_for_degrade"``)
     piped straight into the real ``RustPhotoDegradeWorkerPool`` (``variance_v5``) -> valid
     non-empty canonical ``bekern`` + non-blank RGB image + temp-file cleanup.
  4. ``AsyncJitRenderPool`` live background worker smoke test (spawned worker fills queue,
     ``try_pop()`` pops cleanly, ``stats()`` tracks counts, ``close()`` cleans temp dir).
  5. ``train_uni_v2.py`` CLI flag parsing for ``--online-jit-render*``.
  6. ``build_symbolic_score_catalog.py`` commercial license allowlist & quarantine checks.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional
from unittest import mock

import numpy as np
from PIL import Image
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import async_jit_renderer as ajr  # noqa: E402
import build_symbolic_score_catalog as bsc  # noqa: E402
import rust_degrade_worker as rdw  # noqa: E402
import train_uni_v2  # noqa: E402
import uni_omr  # noqa: E402

CATALOG_PATH = Path(r"D:\tmp\symbolic_score_catalog_iter33.jsonl")


def _make_clean_sheet(width: int = 256, height: int = 320, fill: int = 248) -> Image.Image:
    arr = np.full((height, width, 3), (fill, fill - 2, fill - 4), dtype=np.uint8)
    for sys_y in (int(height * 0.22), int(height * 0.52), int(height * 0.78)):
        for line_i in range(5):
            y = sys_y + line_i * 6
            if 0 <= y < height - 1:
                arr[y : y + 2, 20 : width - 20] = (20, 20, 24)
    return Image.fromarray(arr, mode="RGB")


def _write_dummy_bekern(path: Path, text: Optional[str] = None) -> Path:
    body = text or (
        "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 "
        "quarter E 4 quarter F 4 bar"
    )
    path.write_text(body + "\n", encoding="utf-8")
    return path


def _find_sample_catalog_score() -> Dict[str, Any]:
    """Pick a small, fast MusicXML/MXL score from the generated catalog for real E2E render tests."""
    if CATALOG_PATH.is_file():
        with CATALOG_PATH.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                fmt = str(row.get("format", "")).lower()
                src = str(row.get("source", "")).lower()
                p = Path(row["path"])
                if fmt in ("musicxml", "xml", "mxl") and p.is_file():
                    if any(k in src for k in ("bach_chorales", "music21", "hymnody", "big500", "openscore")):
                        if p.stat().st_size < 120_000:
                            return row
    pytest.skip(f"No suitable small MusicXML score found in {CATALOG_PATH}")


class _SpyJitPool:
    """In-memory spy implementing the AsyncJitRenderPool try_pop/release_item interface."""

    def __init__(self, items_by_bucket: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> None:
        self.items_by_bucket: Dict[str, List[Dict[str, Any]]] = {
            k: list(v) for k, v in (items_by_bucket or {}).items()
        }
        self.pop_calls: List[str] = []
        self.released: List[str] = []

    def try_pop(self, bucket: str) -> Optional[Dict[str, Any]]:
        self.pop_calls.append(bucket)
        q = self.items_by_bucket.get(bucket)
        if not q:
            return None
        return q.pop(0)

    def release_item(self, item: Optional[Dict[str, Any]]) -> None:
        if item and item.get("image_path"):
            self.released.append(str(item["image_path"]))
            p = Path(item["image_path"])
            if p.exists():
                p.unlink()


class _RecordingRustDegradePool:
    """Mock RustPhotoDegradeWorkerPool that records every call kwargs and returns a valid RGB array."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def degrade(
        self,
        clean_path: Any,
        seed: int,
        max_width: int = 1536,
        **kwargs: Any,
    ) -> np.ndarray:
        self.calls.append(
            {
                "clean_path": str(clean_path),
                "seed": int(seed),
                "max_width": int(max_width),
                **kwargs,
            }
        )
        with Image.open(clean_path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        # Apply deterministic tint so caller can confirm degradation ran
        arr = np.clip(arr.astype(np.int16) - 10, 0, 255).astype(np.uint8)
        return arr

    def close(self) -> None:
        pass


def test_empty_queue_non_blocking_fallback(tmp_path: Path) -> None:
    """When queue is empty, try_pop() returns None immediately (0ms wait) and dataset falls back to disk."""
    cat_path = tmp_path / "empty_cat.jsonl"
    cat_path.write_text("", encoding="utf-8")

    pool = ajr.AsyncJitRenderPool(
        catalog_path=cat_path,
        n_workers=0,  # no workers -> guaranteed empty queue
        max_queue_size=8,
        seed=42,
    ).start()
    try:
        t0 = time.perf_counter()
        popped = pool.try_pop("printed")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert popped is None
        assert elapsed_ms < 25.0, f"try_pop blocked for {elapsed_ms:.2f}ms"
        st = pool.stats()
        assert st["fallbacks"] == 1
        assert st["popped"] == 0

        # Dataset seamlessly falls back to disk row when queue is empty
        disk_img = tmp_path / "disk_printed.png"
        _make_clean_sheet().save(disk_img)
        disk_bek = _write_dummy_bekern(tmp_path / "disk_printed-bekern.txt")

        ds = uni_omr.UniFullPageDataset(
            pairs=[
                {
                    "image": disk_img,
                    "bekerns": [disk_bek],
                    "domain": "printed",
                    "bekern_version": "full",
                    "layer_mask": 15,
                }
            ],
            fullpage_max_dim=256,
            augment=False,
            bekern_full=True,
            online_jit_render_pool=pool,
            online_jit_render_prob=1.0,
        )
        sample = ds[0]
        assert sample["domain"] == "printed"
        assert not sample["sample_id"].startswith("jit_")
        assert sample["seq"].numel() > 4
        assert pool.stats()["fallbacks"] == 2
    finally:
        pool.close()


def test_protected_domains_never_pop_jit_and_real_hw_uses_camera_only(tmp_path: Path) -> None:
    """real_hw_gold, real_hw_pseudo, pre_engraved, neg_control NEVER pop JIT; real_hw still gets camera-only JIT."""
    spy_jit = _SpyJitPool(
        items_by_bucket={
            "printed": [
                {
                    "image_path": str(tmp_path / "unused_pr.png"),
                    "bekern": "<schema:full> clef-G-2 quarter C 4 bar",
                    "domain": "printed",
                    "renderer": "verovio",
                    "work_id": "w_pr",
                }
            ],
            "hw_sim": [
                {
                    "image_path": str(tmp_path / "unused_hw.png"),
                    "bekern": "<schema:full> clef-G-2 quarter C 4 bar",
                    "domain": "hw_sim",
                    "renderer": "hw_sim",
                    "work_id": "w_hw",
                }
            ],
        }
    )
    rec_rust = _RecordingRustDegradePool()

    protected_domains = ("real_hw_gold", "real_hw_pseudo", "pre_engraved", "neg_control")
    pairs: List[Dict[str, Any]] = []
    for dom in protected_domains:
        img_p = tmp_path / f"{dom}_page.png"
        _make_clean_sheet().save(img_p)
        bek_p = _write_dummy_bekern(
            tmp_path / f"{dom}_page-bekern.txt",
            text="" if dom == "neg_control" else None,
        )
        pairs.append(
            {
                "image": img_p,
                "bekerns": [] if dom == "neg_control" else [bek_p],
                "domain": dom,
                "bekern_version": "full",
                "layer_mask": 15,
            }
        )

    ds = uni_omr.UniFullPageDataset(
        pairs=pairs,
        fullpage_max_dim=256,
        augment=True,
        bekern_full=True,
        online_rust_degrade=True,
        online_rust_degrade_prob=1.0,
        online_rust_degrade_real_prob=1.0,
        online_rust_degrade_pool=rec_rust,
        online_rust_degrade_profile_mix="variance_v5",
        real_sheet_jit_mode="camera_only",
        real_sheet_jit_strength=0.40,
        online_jit_render_pool=spy_jit,
        online_jit_render_prob=1.0,
    )

    for idx, dom in enumerate(protected_domains):
        sample = ds[idx]
        assert sample["domain"] == dom
        assert not sample["sample_id"].startswith("jit_"), f"{dom} must NEVER use JIT synthetic render!"

    # Zero try_pop calls for all 4 protected domains!
    assert spy_jit.pop_calls == [], f"Protected domains called try_pop: {spy_jit.pop_calls}"

    # real_hw_gold and real_hw_pseudo MUST have flowed into camera-only Rust JIT degradation
    called_paths = {Path(c["clean_path"]).name: c for c in rec_rust.calls}
    for real_dom in ("real_hw_gold", "real_hw_pseudo"):
        fname = f"{real_dom}_page.png"
        assert fname in called_paths, f"{real_dom} did not flow into Rust camera-only JIT!"
        assert called_paths[fname].get("profile") == "camera-only"
        assert pytest.approx(called_paths[fname].get("strength"), abs=1e-6) == 0.40
    # neg_control MUST bypass Rust photo-degrade
    assert "neg_control_page.png" not in called_paths


def test_jit_pop_overrides_row_flows_into_rust_degrade_and_cleans_temp(tmp_path: Path) -> None:
    """When printed/hw_sim pops a JIT render, it flows into variance_v5 Rust degrade and unlinks temp PNG."""
    disk_img = tmp_path / "disk_slot.png"
    _make_clean_sheet(fill=240).save(disk_img)
    disk_bek = _write_dummy_bekern(tmp_path / "disk_slot-bekern.txt")

    jit_img = tmp_path / "jit_fresh_hwsim.png"
    _make_clean_sheet(fill=252).save(jit_img)
    jit_bek_text = (
        "<schema:full> clef-F-4 key-1 time-3-4 quarter F 3 quarter A 3 quarter C 4 bar"
    )
    spy_jit = _SpyJitPool(
        items_by_bucket={
            "hw_sim": [
                {
                    "image_path": str(jit_img),
                    "bekern": jit_bek_text,
                    "bekern_version": "full",
                    "layer_mask": 15,
                    "domain": "hw_sim",
                    "renderer": "hw_sim",
                    "work_id": "fresh_work_99",
                    "meta": {
                        "is_already_aged": False,
                        "jit_eligible": True,
                        "substrate_mode": "clean_for_degrade",
                    },
                }
            ]
        }
    )
    rec_rust = _RecordingRustDegradePool()

    ds = uni_omr.UniFullPageDataset(
        pairs=[
            {
                "image": disk_img,
                "bekerns": [disk_bek],
                "domain": "hw_sim",
                "bekern_version": "full",
                "layer_mask": 15,
                # Even if disk row was legacy aged, fresh JIT clean_for_degrade MUST get full variance_v5!
                "is_already_aged": True,
            }
        ],
        fullpage_max_dim=256,
        augment=True,
        bekern_full=True,
        online_rust_degrade=True,
        online_rust_degrade_prob=1.0,
        online_rust_degrade_pool=rec_rust,
        online_rust_degrade_profile_mix="variance_v5",
        online_jit_render_pool=spy_jit,
        online_jit_render_prob=1.0,
    )

    sample = ds[0]
    assert spy_jit.pop_calls == ["hw_sim"]
    assert sample["sample_id"] == "jit_hw_sim_fresh_work_99"
    assert len(rec_rust.calls) == 1
    assert rec_rust.calls[0]["clean_path"] == str(jit_img)
    assert rec_rust.calls[0].get("profile_mix") == "variance_v5"
    assert "profile" not in rec_rust.calls[0]  # full variance_v5, NOT camera-only!
    # Temp PNG cleaned up immediately after consumption
    assert str(jit_img) in spy_jit.released
    assert not jit_img.exists()


def test_real_e2e_verovio_and_hwsim_into_real_rust_degrade(tmp_path: Path) -> None:
    """Real E2E: render both Verovio (styled/CSS) and hw_sim (clean_for_degrade) -> real Rust variance_v5."""
    if not ajr.DEFAULT_ASER_BIN.is_file():
        pytest.skip(f"assembly-serialize binary missing: {ajr.DEFAULT_ASER_BIN}")
    if not rdw.binary_supports_stdin_worker():
        pytest.skip("photo-degrade release binary with --stdin-worker not built")

    score_entry = _find_sample_catalog_score()

    # 1) Verovio clean master render
    vrv_png = tmp_path / "e2e_verovio.png"
    vrv_item = ajr.render_verovio_page(
        score_entry=score_entry,
        out_png=vrv_png,
        seed=20261214,
        aser_bin=ajr.DEFAULT_ASER_BIN,
        timeout_sec=20.0,
    )
    assert vrv_item is not None, f"Verovio render failed on {score_entry}"
    assert vrv_png.is_file()
    assert vrv_item["domain"] == "printed"
    assert vrv_item["renderer"] == "verovio"
    assert vrv_item["bekern"].startswith("<schema:full>")
    assert len(vrv_item["bekern"].split()) >= 20
    assert vrv_item["meta"]["font"] in ajr.VEROVIO_SMUFL_FONTS
    assert isinstance(vrv_item["meta"]["text_font"], str) and bool(vrv_item["meta"]["text_font"].strip())
    assert vrv_item["meta"]["engraver"] == "verovio_v2"
    assert vrv_item["meta"]["dpi_bucket"] in ajr.VARIANCE_V5_DPI_BUCKETS
    assert vrv_item["meta"]["is_already_aged"] is False
    assert vrv_item["meta"]["jit_eligible"] is True
    assert vrv_item["micro_v6"]["schema"] == "micro_v6"
    assert vrv_item["micro_v6"]["renderer"] == "verovio"
    assert vrv_item["micro_v6"]["hide_empty_staves"] is False
    assert vrv_item["micro_v6"]["gt_invariance_ok"] is True
    assert vrv_item["meta"]["micro_v6"] == vrv_item["micro_v6"]

    # 2) hw_sim clean_for_degrade master render
    hw_png = tmp_path / "e2e_hwsim.png"
    hw_item = ajr.render_hw_sim_page(
        score_entry=score_entry,
        out_png=hw_png,
        seed=20261215,
        draw_idx=0,
        aser_bin=ajr.DEFAULT_ASER_BIN,
        timeout_sec=20.0,
    )
    assert hw_item is not None, f"hw_sim render failed on {score_entry}"
    assert hw_png.is_file()
    assert hw_item["domain"] == "hw_sim"
    assert hw_item["renderer"] == "hw_sim"
    assert hw_item["bekern"].startswith("<schema:full>")
    assert len(hw_item["bekern"].split()) >= 20
    assert hw_item["meta"]["substrate_mode"] == "clean_for_degrade"
    assert hw_item["meta"]["is_already_aged"] is False
    assert hw_item["meta"]["jit_eligible"] is True
    assert isinstance(hw_item["meta"].get("handoff_meta"), dict)
    assert hw_item["micro_v6"]["schema"] == "micro_v6"
    assert hw_item["micro_v6"]["renderer"] == "hw_sim"
    assert hw_item["micro_v6"]["hide_empty_staves"] is False
    assert hw_item["micro_v6"]["gt_invariance_ok"] is True

    # 3) Pipe BOTH clean masters through REAL RustPhotoDegradeWorkerPool (variance_v5)
    rust_pool = rdw.RustPhotoDegradeWorkerPool()
    try:
        for label, item, seed in (("verovio", vrv_item, 101), ("hw_sim", hw_item, 202)):
            degraded = rust_pool.degrade(
                Path(item["image_path"]),
                seed=seed,
                max_width=1024,
                profile_mix="variance_v5",
                fast_banks=True,
            )
            assert isinstance(degraded, np.ndarray)
            assert degraded.ndim == 3 and degraded.shape[2] == 3
            assert degraded.dtype == np.uint8
            assert degraded.shape[0] >= 256 and degraded.shape[1] >= 256
            # Non-blank check: real sheet music image has nontrivial pixel variance
            assert float(degraded.std()) > 5.0, f"{label} degraded image looks blank!"
    finally:
        rust_pool.close()


def test_async_pool_live_worker_lifecycle(tmp_path: Path) -> None:
    """Live spawn worker populates queue, try_pop returns valid items, close() cleans up temp dir."""
    if not ajr.DEFAULT_ASER_BIN.is_file():
        pytest.skip("assembly-serialize binary missing")
    score_entry = _find_sample_catalog_score()
    mini_cat = tmp_path / "mini_catalog.jsonl"
    mini_cat.write_text(json.dumps(score_entry) + "\n", encoding="utf-8")

    pool = ajr.AsyncJitRenderPool(
        catalog_path=mini_cat,
        n_workers=1,
        max_queue_size=4,
        seed=77,
        renderers=("verovio", "hw_sim"),
        hw_sim_prob=0.50,
        timeout_sec=20.0,
    ).start()
    temp_dir = pool._temp_dir
    try:
        got_item: Optional[Dict[str, Any]] = None
        deadline = time.time() + 25.0
        while time.time() < deadline and got_item is None:
            got_item = pool.try_pop("printed") or pool.try_pop("hw_sim")
            if got_item is None:
                time.sleep(0.1)
        assert got_item is not None, f"Background worker did not produce an item within 25s: {pool.stats()}"
        assert Path(got_item["image_path"]).is_file()
        assert got_item["bekern"].startswith("<schema:full>")
        assert got_item["micro_v6"]["schema"] == "micro_v6"
        assert got_item["micro_v6"]["hide_empty_staves"] is False
        assert got_item["micro_v6"]["gt_invariance_ok"] is True
        pool.release_item(got_item)
        assert not Path(got_item["image_path"]).exists()
        st = pool.stats()
        assert st["produced"] >= 1
        assert st["popped"] >= 1
        assert st["avg_render_ms"] > 0.0
        assert set(st["by_renderer"].keys()) == {"verovio", "lilypond", "musescore", "hw_sim"}
        assert "jit_fallback" in st
        assert "rate" in st["jit_fallback"]
        assert "renderer_fallback_count" in st["jit_fallback"]
    finally:
        pool.close()
    assert not temp_dir.exists(), "Temp dir was not cleaned up on pool.close()"


def test_train_uni_v2_cli_online_jit_render_flags() -> None:
    """train_uni_v2.build_arg_parser() parses --online-jit-render* with opt-in default False."""
    parser = train_uni_v2.build_arg_parser()

    defaults = parser.parse_args([])
    assert defaults.online_jit_render is False
    assert defaults.online_jit_render_workers == 2
    assert pytest.approx(defaults.online_jit_render_prob, abs=1e-6) == 0.50
    assert defaults.online_jit_render_queue_size == 48
    assert defaults.online_jit_render_catalog.endswith("symbolic_score_catalog_iter33.jsonl")

    custom = parser.parse_args(
        [
            "--online-jit-render",
            "--online-jit-render-catalog",
            "D:/tmp/custom_cat.jsonl",
            "--online-jit-render-workers",
            "4",
            "--online-jit-render-prob",
            "0.75",
            "--online-jit-render-queue-size",
            "64",
        ]
    )
    assert custom.online_jit_render is True
    assert custom.online_jit_render_catalog == "D:/tmp/custom_cat.jsonl"
    assert custom.online_jit_render_workers == 4
    assert pytest.approx(custom.online_jit_render_prob, abs=1e-6) == 0.75
    assert custom.online_jit_render_queue_size == 64


def test_catalog_license_allowlist_and_quarantine() -> None:
    """Verify commercial license allowlist rejects NC/SA/ARR and accepts PD/CC0/CC-BY/MIT/BSD/Apache."""
    for good in ("CC0-1.0", "Public Domain", "PD-US-EU-Life70", "CC-BY-4.0", "MIT", "BSD-3-Clause", "Apache-2.0"):
        assert bsc.is_commercial_clean_license(good, True), f"Expected allowed: {good}"
    for bad in ("CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "CC-BY-SA-4.0", "All Rights Reserved", "", "ARR"):
        assert not bsc.is_commercial_clean_license(bad, True), f"Expected rejected: {bad}"
    assert not bsc.is_commercial_clean_license("CC0-1.0", False)

    qf = bsc.CatalogQuarantineFilter()
    assert qf.reason_if_blocked(r"D:\tmp\_QUARANTINE_DO_NOT_TRAIN\foo.mxl") is not None
    assert qf.reason_if_blocked(r"D:\tmp\northstar-eval-pack-v0.3\foo.mxl") is not None
    assert qf.reason_if_blocked(r"D:\tmp\mozart-k458.musicxml") is not None


def test_printed_renderer_weights_and_availability_fallback() -> None:
    """Printed weights default to 48/26/26 and gracefully shift unavailable share to verovio."""
    # All 3 available -> 48% verovio / 26% lilypond / 26% musescore
    w_all, fb = ajr.resolve_printed_renderer_weights(
        ("verovio", "lilypond", "musescore", "hw_sim"),
        has_verovio=True,
        has_lilypond=True,
        has_musescore=True,
    )
    assert fb is False
    assert pytest.approx(w_all["verovio"], abs=1e-6) == 0.48
    assert pytest.approx(w_all["lilypond"], abs=1e-6) == 0.26
    assert pytest.approx(w_all["musescore"], abs=1e-6) == 0.26

    # Empirical 2000-draw check matches 48/26/26 within tolerance
    rng = random.Random(12345)
    counts = {"verovio": 0, "lilypond": 0, "musescore": 0}
    for _ in range(2000):
        counts[ajr.select_printed_renderer(rng, w_all)] += 1
    assert 0.43 <= counts["verovio"] / 2000.0 <= 0.53
    assert 0.21 <= counts["lilypond"] / 2000.0 <= 0.31
    assert 0.21 <= counts["musescore"] / 2000.0 <= 0.31

    # LilyPond absent -> verovio absorbs 26% -> 74/26
    w_no_lp, fb = ajr.resolve_printed_renderer_weights(
        ("verovio", "lilypond", "musescore"),
        has_verovio=True,
        has_lilypond=False,
        has_musescore=True,
    )
    assert fb is False
    assert set(w_no_lp.keys()) == {"verovio", "musescore"}
    assert pytest.approx(w_no_lp["verovio"], abs=1e-6) == 0.74
    assert pytest.approx(w_no_lp["musescore"], abs=1e-6) == 0.26

    # MuseScore absent -> verovio absorbs 26% -> 74/26
    w_no_ms, fb = ajr.resolve_printed_renderer_weights(
        ("verovio", "lilypond", "musescore"),
        has_verovio=True,
        has_lilypond=True,
        has_musescore=False,
    )
    assert fb is False
    assert set(w_no_ms.keys()) == {"verovio", "lilypond"}
    assert pytest.approx(w_no_ms["verovio"], abs=1e-6) == 0.74
    assert pytest.approx(w_no_ms["lilypond"], abs=1e-6) == 0.26

    # Both absent -> verovio 100%
    w_only_vrv, fb = ajr.resolve_printed_renderer_weights(
        ("verovio", "lilypond", "musescore"),
        has_verovio=True,
        has_lilypond=False,
        has_musescore=False,
    )
    assert fb is False
    assert w_only_vrv == {"verovio": 1.0}

    # Caller requested only lilypond/musescore, both absent -> forced graceful fallback to verovio
    w_forced, fb = ajr.resolve_printed_renderer_weights(
        ("lilypond", "musescore"),
        has_verovio=True,
        has_lilypond=False,
        has_musescore=False,
    )
    assert fb is True
    assert w_forced == {"verovio": 1.0}


def test_micro_v6_provenance_contract_across_all_renderers() -> None:
    """Every renderer emits canonical micro_v6 with enforced GT-safety invariants and merged engine fields."""
    # Verovio v2 with svg_perturb + tuplet_rewrite + engine micro_v6 fields
    vrv = ajr._attach_micro_v6(
        {
            "renderer": "verovio",
            "meta": {
                "page_preset": "A4",
                "mnum_interval": 5,
                "svg_perturb": {"mode": "metal_plate"},
                "tuplet_rewrite": {"enabled": True, "bracket_style": "curved", "number_style": "ratio"},
                "micro_v6": {"m1_french_beaming": True, "hide_empty_staves": True},  # invariant must override
            },
        }
    )
    assert vrv["micro_v6"] == vrv["meta"]["micro_v6"]
    assert vrv["micro_v6"]["schema"] == "micro_v6"
    assert vrv["micro_v6"]["renderer"] == "verovio"
    assert vrv["micro_v6"]["hide_empty_staves"] is False
    assert vrv["micro_v6"]["gt_invariance_ok"] is True
    assert vrv["micro_v6"]["svg_perturbed"] is True
    assert vrv["micro_v6"]["m0_bracket"] == "curved"
    assert vrv["micro_v6"]["m0_digit"] == "ratio"
    assert vrv["micro_v6"]["m1_french_beaming"] is True
    assert vrv["micro_v6"]["m10_page_size"] == "A4"

    # LilyPond
    lp = ajr._attach_micro_v6(
        {
            "renderer": "lilypond",
            "meta": {
                "page_preset": "Letter",
                "church_rests": True,
                "tuplet_style": {"tuplet_slur": True, "number_text_mode": "fraction"},
            },
        }
    )
    assert lp["micro_v6"]["schema"] == "micro_v6"
    assert lp["micro_v6"]["renderer"] == "lilypond"
    assert lp["micro_v6"]["hide_empty_staves"] is False
    assert lp["micro_v6"]["gt_invariance_ok"] is True
    assert lp["micro_v6"]["m0_bracket"] == "slur_arc"
    assert lp["micro_v6"]["m0_digit"] == "fraction"
    assert lp["micro_v6"]["m4_mmrest_style"] == "church"

    # MuseScore
    ms = ajr._attach_micro_v6(
        {
            "renderer": "musescore",
            "meta": {
                "style": {
                    "archetype": "henle",
                    "page_preset": "b4",
                    "tupletBracketType": 1,
                    "tupletNumberType": 1,
                    "tupletMaxSlope": 0.0,
                    "oldStyleMultiMeasureRests": 1,
                    "measureNumberInterval": 5,
                }
            },
        }
    )
    assert ms["micro_v6"]["schema"] == "micro_v6"
    assert ms["micro_v6"]["renderer"] == "musescore"
    assert ms["micro_v6"]["archetype_id"] == "henle"
    assert ms["micro_v6"]["manifold_mode"] == "archetype"
    assert ms["micro_v6"]["m0_bracket"] == "forced_bracket"
    assert ms["micro_v6"]["m0_digit"] == "ratio"
    assert ms["micro_v6"]["m0_slope"] == "flat"
    assert ms["micro_v6"]["m4_mmrest_style"] == "church"
    assert ms["micro_v6"]["hide_empty_staves"] is False
    assert ms["micro_v6"]["gt_invariance_ok"] is True

    # hw_sim preserves handoff_meta.micro_v6
    hw = ajr._attach_micro_v6(
        {
            "renderer": "hw_sim",
            "meta": {
                "style_name": "modern_ballpoint",
                "is_landscape": True,
                "handoff_meta": {"micro_v6": {"m0_bracket": "split_curved_arc"}},
            },
        }
    )
    assert hw["micro_v6"]["schema"] == "micro_v6"
    assert hw["micro_v6"]["renderer"] == "hw_sim"
    assert hw["micro_v6"]["m0_bracket"] == "split_curved_arc"
    assert hw["micro_v6"]["m10_page_size"] == "landscape"
    assert hw["micro_v6"]["hide_empty_staves"] is False
    assert hw["micro_v6"]["gt_invariance_ok"] is True


def test_multi_renderer_dispatch_and_graceful_fallback_to_verovio(tmp_path: Path) -> None:
    """Printed dispatcher routes to verovio/lilypond/musescore, amortizes MS batches, and falls back to verovio on failure."""
    dummy_entry = {"path": str(tmp_path / "dummy.musicxml"), "work_id": "w1", "format": "musicxml"}

    def _fake_vrv(score_entry: Dict[str, Any], out_png: Path, seed: int, **kwargs: Any) -> Dict[str, Any]:
        _make_clean_sheet().save(out_png)
        return ajr._attach_micro_v6(
            {
                "image_path": str(out_png),
                "bekern": "<schema:full> clef-G-2 quarter C 4 bar",
                "domain": "printed",
                "renderer": "verovio",
                "work_id": "w1",
                "render_ms": 12.0,
                "meta": {"engraver": "verovio_v2"},
            }
        )

    def _fake_lp(score_entry: Dict[str, Any], out_png: Path, seed: int, **kwargs: Any) -> Dict[str, Any]:
        _make_clean_sheet().save(out_png)
        return ajr._attach_micro_v6(
            {
                "image_path": str(out_png),
                "bekern": "<schema:full> clef-G-2 quarter C 4 bar",
                "domain": "printed",
                "renderer": "lilypond",
                "work_id": "w1",
                "render_ms": 25.0,
                "meta": {"engraver": "lilypond"},
            }
        )

    ms_batch_calls = 0

    def _fake_ms_batch(score_entries: Any, temp_dir: Path, seed: int, **kwargs: Any) -> List[Dict[str, Any]]:
        nonlocal ms_batch_calls
        ms_batch_calls += 1
        out: List[Dict[str, Any]] = []
        for idx, _e in enumerate(score_entries):
            p = temp_dir / f"ms_{ms_batch_calls}_{idx}.png"
            _make_clean_sheet().save(p)
            out.append(
                ajr._attach_micro_v6(
                    {
                        "image_path": str(p),
                        "bekern": "<schema:full> clef-G-2 quarter C 4 bar",
                        "domain": "printed",
                        "renderer": "musescore",
                        "work_id": f"w_ms_{idx}",
                        "render_ms": 30.0,
                        "meta": {"engraver": "musescore"},
                    }
                )
            )
        return out

    ms_buf: List[Dict[str, Any]] = []
    rng = random.Random(99)
    seen_renderers: Dict[str, int] = {"verovio": 0, "lilypond": 0, "musescore": 0}

    with (
        mock.patch.object(ajr, "render_verovio_page", side_effect=_fake_vrv),
        mock.patch.object(ajr, "render_lilypond_page", side_effect=_fake_lp),
        mock.patch.object(ajr, "render_musescore_batch", side_effect=_fake_ms_batch),
    ):
        # 1) All 3 engines active -> all 3 produce items, and MuseScore batches are buffered
        for i in range(40):
            it, fb = ajr._dispatch_printed_item(
                rng=rng,
                printed_weights={"verovio": 0.48, "lilypond": 0.26, "musescore": 0.26},
                vrv_pool=[dummy_entry, dummy_entry, dummy_entry, dummy_entry],
                ms_pool=[dummy_entry, dummy_entry, dummy_entry, dummy_entry],
                ms_buffer=ms_buf,
                temp_dir=tmp_path,
                out_png=tmp_path / f"out_{i}.png",
                draw_seed=1000 + i,
                aser_bin=ajr.DEFAULT_ASER_BIN,
                timeout_sec=10.0,
                lp_tools=object(),
                ms_bin=Path("fake_ms.exe"),
                musescore_batch_size=4,
            )
            assert it is not None
            assert fb is False
            assert it["micro_v6"]["schema"] == "micro_v6"
            seen_renderers[it["renderer"]] += 1

        assert seen_renderers["verovio"] > 0
        assert seen_renderers["lilypond"] > 0
        assert seen_renderers["musescore"] > 0
        # Batching amortized calls: fewer batch launches than total musescore items produced
        assert ms_batch_calls < seen_renderers["musescore"]

    # 2) LilyPond failure -> graceful fallback to verovio with used_fallback=True
    with (
        mock.patch.object(ajr, "render_verovio_page", side_effect=_fake_vrv),
        mock.patch.object(ajr, "render_lilypond_page", return_value=None),
    ):
        it, fb = ajr._dispatch_printed_item(
            rng=random.Random(1),
            printed_weights={"lilypond": 1.0},
            vrv_pool=[dummy_entry],
            ms_pool=[dummy_entry],
            ms_buffer=[],
            temp_dir=tmp_path,
            out_png=tmp_path / "fb_lp.png",
            draw_seed=2001,
            aser_bin=ajr.DEFAULT_ASER_BIN,
            timeout_sec=10.0,
            lp_tools=object(),
            ms_bin=None,
        )
        assert it is not None
        assert it["renderer"] == "verovio"
        assert fb is True

    # 3) MuseScore absent or batch failure -> graceful fallback to verovio with used_fallback=True
    with (
        mock.patch.object(ajr, "render_verovio_page", side_effect=_fake_vrv),
        mock.patch.object(ajr, "render_musescore_batch", side_effect=RuntimeError("ms crash")),
    ):
        it, fb = ajr._dispatch_printed_item(
            rng=random.Random(2),
            printed_weights={"musescore": 1.0},
            vrv_pool=[dummy_entry],
            ms_pool=[dummy_entry],
            ms_buffer=[],
            temp_dir=tmp_path,
            out_png=tmp_path / "fb_ms.png",
            draw_seed=2002,
            aser_bin=ajr.DEFAULT_ASER_BIN,
            timeout_sec=10.0,
            lp_tools=None,
            ms_bin=Path("fake_ms.exe"),
        )
        assert it is not None
        assert it["renderer"] == "verovio"
        assert fb is True


def test_pool_defaults_alias_and_g10_fallback_stats(tmp_path: Path) -> None:
    """AsyncJitRenderer alias, default 4-engine roster, and G10 jit_fallback stats contract."""
    assert ajr.AsyncJitRenderer is ajr.AsyncJitRenderPool
    cat_path = tmp_path / "empty_cat2.jsonl"
    cat_path.write_text("", encoding="utf-8")

    pool = ajr.AsyncJitRenderer(catalog_path=cat_path, n_workers=0, max_queue_size=8, seed=7).start()
    try:
        assert pool.renderers == ("verovio", "lilypond", "musescore", "hw_sim")
        st0 = pool.stats()
        assert set(st0["by_renderer"].keys()) == {"verovio", "lilypond", "musescore", "hw_sim"}
        assert st0["jit_fallback"]["rate"] == 0.0
        assert st0["jit_fallback"]["g10_ok"] is True

        # Trigger empty-queue fallback -> rate becomes 1.0 (> 0.15 -> g10_ok False)
        assert pool.try_pop("printed") is None
        st1 = pool.stats()
        assert st1["fallbacks"] == 1
        assert st1["jit_fallback"]["queue_empty_count"] == 1
        assert st1["jit_fallback"]["pop_attempts"] == 1
        assert pytest.approx(st1["jit_fallback"]["rate"], abs=1e-6) == 1.0
        assert st1["jit_fallback"]["g10_ok"] is False
    finally:
        pool.close()


def test_real_e2e_lilypond_and_musescore_wrappers(tmp_path: Path) -> None:
    """Real E2E smoke test of render_lilypond_page and render_musescore_page when binaries are installed."""
    if not ajr.DEFAULT_ASER_BIN.is_file():
        pytest.skip(f"assembly-serialize binary missing: {ajr.DEFAULT_ASER_BIN}")
    score_entry = _find_sample_catalog_score()

    lp_tools = ajr.detect_lilypond_tools(probe_version=False)
    if lp_tools is not None:
        lp_png = tmp_path / "e2e_lilypond.png"
        lp_item = ajr.render_lilypond_page(
            score_entry=score_entry,
            out_png=lp_png,
            seed=20261216,
            aser_bin=ajr.DEFAULT_ASER_BIN,
            timeout_sec=25.0,
            tools=lp_tools,
        )
        if lp_item is not None:
            assert lp_png.is_file()
            assert lp_item["domain"] == "printed"
            assert lp_item["renderer"] == "lilypond"
            assert lp_item["bekern"].startswith("<schema:full>")
            assert lp_item["micro_v6"]["schema"] == "micro_v6"
            assert lp_item["micro_v6"]["renderer"] == "lilypond"
            assert lp_item["micro_v6"]["hide_empty_staves"] is False
            assert lp_item["micro_v6"]["gt_invariance_ok"] is True

    ms_bin = ajr.detect_musescore_bin()
    if ms_bin is not None:
        ms_png = tmp_path / "e2e_musescore.png"
        ms_item = ajr.render_musescore_page(
            score_entry=score_entry,
            out_png=ms_png,
            seed=20261217,
            aser_bin=ajr.DEFAULT_ASER_BIN,
            timeout_sec=45.0,
            musescore_bin=ms_bin,
        )
        assert ms_item is not None, f"MuseScore render failed on {score_entry}"
        assert ms_png.is_file()
        assert ms_item["domain"] == "printed"
        assert ms_item["renderer"] == "musescore"
        assert ms_item["bekern"].startswith("<schema:full>")
        assert ms_item["micro_v6"]["schema"] == "micro_v6"
        assert ms_item["micro_v6"]["renderer"] == "musescore"
        assert ms_item["micro_v6"]["hide_empty_staves"] is False
        assert ms_item["micro_v6"]["gt_invariance_ok"] is True

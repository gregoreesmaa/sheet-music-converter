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
        # Queue-depth-aware throttle skips try_pop when qsize==0 (no busy-poll fallback bump)
        assert pool.stats()["fallbacks"] >= 1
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


def test_verovio_tuplet_provenance_canonical_and_legacy_keys() -> None:
    """build_micro_v6_provenance supports canonical bracket_mode/num_mode/placement_mode and legacy aliases."""
    canon = ajr._attach_micro_v6(
        {
            "renderer": "verovio",
            "meta": {
                "tuplet_rewrite": {
                    "enabled": True,
                    "bracket_mode": "force_no_bracket",
                    "num_mode": "ratio_both",
                    "placement_mode": "below",
                }
            },
        }
    )
    assert canon["micro_v6"]["m0_bracket"] == "force_no_bracket"
    assert canon["micro_v6"]["m0_digit"] == "ratio_both"
    assert canon["micro_v6"]["m0_placement"] == "below"

    legacy = ajr._attach_micro_v6(
        {
            "renderer": "verovio",
            "meta": {
                "tuplet_rewrite": {
                    "enabled": True,
                    "bracket_style": "curved",
                    "number_style": "ratio",
                    "placement": "above",
                }
            },
        }
    )
    assert legacy["micro_v6"]["m0_bracket"] == "curved"
    assert legacy["micro_v6"]["m0_digit"] == "ratio"
    assert legacy["micro_v6"]["m0_placement"] == "above"


def test_jit_svg_perturb_v64_wiring_manifold_and_meta_propagation() -> None:
    """perturb_verovio_svg wires G2/G3/M2-M10/G5/E9/V2 deterministically and propagates spatial_v6/context_g5/phys_v7."""
    import jit_style_manifold as jsm
    import jit_svg_perturb as jsp

    minimal_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'width="2100px" height="2970px" viewBox="0 0 21000 29700">'
        "<defs>"
        '<g id="E0A4-test"><path d="M0 0 C50 -100 200 -100 250 0 C200 100 50 100 0 0 Z" transform="scale(1,-1)"/></g>'
        "</defs>"
        '<g class="page-margin" transform="translate(500, 500)">'
        '<g class="system">'
        '<g class="measure">'
        '<g class="staff">'
        '<path d="M0 1000 L4000 1000" stroke-width="13"/>'
        '<path d="M0 1180 L4000 1180" stroke-width="13"/>'
        '<path d="M0 1360 L4000 1360" stroke-width="13"/>'
        '<path d="M0 1540 L4000 1540" stroke-width="13"/>'
        '<path d="M0 1720 L4000 1720" stroke-width="13"/>'
        '<g class="layer">'
        '<g class="note"><g class="notehead"><use xlink:href="#E0A4-test" transform="translate(500, 1360)"/></g></g>'
        '<g class="note"><g class="notehead"><use xlink:href="#E0A4-test" transform="translate(1500, 1180)"/></g></g>'
        "</g></g></g>"
        '<g class="measure">'
        '<g class="staff">'
        '<path d="M4000 1000 L8000 1000" stroke-width="13"/>'
        '<path d="M4000 1180 L8000 1180" stroke-width="13"/>'
        '<path d="M4000 1360 L8000 1360" stroke-width="13"/>'
        '<path d="M4000 1540 L8000 1540" stroke-width="13"/>'
        '<path d="M4000 1720 L8000 1720" stroke-width="13"/>'
        '<g class="layer">'
        '<g class="note"><g class="notehead"><use xlink:href="#E0A4-test" transform="translate(4600, 1540)"/></g></g>'
        '<g class="note"><g class="notehead"><use xlink:href="#E0A4-test" transform="translate(6200, 1360)"/></g></g>'
        "</g></g></g>"
        "</g></g></svg>"
    )

    mf = jsm.sample_style_manifold(random.Random(123), forced_mode="archetype", forced_archetype="henle")
    svg1, meta1 = jsp.perturb_verovio_svg(
        minimal_svg,
        rng=random.Random(4242),
        mode="intaglio_plate",
        allow_glyph_mix=False,
        manifold=mf,
        crowded_touching=True,
        enable_v64_perturb=True,
        spatial_rhythm_prob=1.0,
        collision_prob=1.0,
        l3_notation_prob=1.0,
        context_furniture_prob=1.0,
        smufl_morph_prob=1.0,
        staff_decoupling_prob=1.0,
    )
    svg2, meta2 = jsp.perturb_verovio_svg(
        minimal_svg,
        rng=random.Random(4242),
        mode="intaglio_plate",
        allow_glyph_mix=False,
        manifold=mf,
        crowded_touching=True,
        enable_v64_perturb=True,
        spatial_rhythm_prob=1.0,
        collision_prob=1.0,
        l3_notation_prob=1.0,
        context_furniture_prob=1.0,
        smufl_morph_prob=1.0,
        staff_decoupling_prob=1.0,
    )
    assert svg1 == svg2, "v6.4 SVG perturbation must be deterministic"
    assert meta1["micro_v6"]["manifold_mode"] == mf.manifold_mode
    assert meta1["micro_v6"]["archetype_id"] == "henle"
    assert meta1["micro_v6"]["crowded_touching"] is True

    assert meta1["spatial_v6"]["spatial_rhythm_applied"] is True
    assert meta1["spatial_v6"]["collision_applied"] is True
    assert meta1["spatial_v6"]["onset_inversions"] == 0
    assert meta1["spatial_v6"]["max_core_occlusion_frac"] <= 0.35

    assert meta1["context_g5"]["context_furniture_applied"] is True
    assert meta1["context_g5"]["non_gt_text_leak"] is False
    assert meta1["context_g5"]["erased_noteheads"] is False

    assert meta1["phys_v7"]["smufl_morph_applied"] is True
    assert meta1["phys_v7"]["staff_decoupling_applied"] is True
    assert meta1["phys_v7"]["double_transfer"] is False

    # Verify _attach_micro_v6 hoists spatial_v6 / context_g5 / phys_v7 from meta["svg_perturb"]
    wrapped = ajr._attach_micro_v6(
        {
            "renderer": "verovio",
            "meta": {"svg_perturb": meta1},
        }
    )
    for k in ("spatial_v6", "context_g5", "phys_v7"):
        assert k in wrapped and k in wrapped["meta"]
        assert wrapped[k] == wrapped["meta"][k] == meta1[k]


def test_cutmix_and_sym_perturb_helpers_and_deficit_controller_kwargs(tmp_path: Path) -> None:
    """Verify CutMix helper (0 schema dupes, intra_page_v6), sym_v7 helper, and DeficitJitController kwargs."""
    import deficit_jit_controller as djc

    # 1. CutMix helper
    img_a = tmp_path / "cm_a.png"
    img_b = tmp_path / "cm_b.png"
    _make_clean_sheet(width=400, height=500).save(img_a)
    _make_clean_sheet(width=400, height=500).save(img_b)
    page_a = {
        "image_path": str(img_a),
        "bekern": "<schema:full> clef-G-2 quarter C 4 bar <sys> clef-G-2 quarter D 4 bar",
        "domain": "printed",
        "renderer": "verovio",
        "work_id": "wa",
        "meta": {"sp_raw": 10.0},
    }
    page_b = {
        "image_path": str(img_b),
        "bekern": "<schema:full> clef-F-4 quarter F 3 bar <sys> clef-F-4 quarter G 3 bar",
        "domain": "printed",
        "renderer": "verovio",
        "work_id": "wb",
        "meta": {"sp_raw": 10.0},
    }
    out_cm = tmp_path / "cm_out.png"
    stitched = ajr.maybe_apply_cutmix_to_pair(page_a, page_b, out_cm, rng=random.Random(7))
    assert stitched is not None
    assert out_cm.is_file()
    assert stitched["bekern"].count("<schema:full>") == 1
    assert stitched["intra_page_v6"]["is_system_cutmix"] is True
    assert stitched["meta"]["intra_page_v6"] == stitched["intra_page_v6"]

    # 2. Symbolic perturbation helper (GT-coupled temp XML)
    mini_xml = tmp_path / "mini.musicxml"
    mini_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        "<attributes><divisions>1</divisions><key><fifths>0</fifths></key>"
        "<time><beats>4</beats><beat-type>4</beat-type></time>"
        "<clef><sign>G</sign><line>2</line></clef></attributes>"
        "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>"
        "</measure></part></score-partwise>",
        encoding="utf-8",
    )
    eff_entry, sym_v7 = ajr._maybe_apply_sym_perturb(
        {"path": str(mini_xml), "format": "musicxml", "work_id": "m1"},
        tmp_dir=tmp_path,
        rng=random.Random(11),
        sym_perturb_prob=1.0,
    )
    assert isinstance(sym_v7, dict) and sym_v7["active"] is True
    assert Path(eff_entry["path"]).is_file()
    assert eff_entry["path"] != str(mini_xml)

    # 3. DeficitJitController kwargs accepted cleanly by AsyncJitRenderPool
    ctrl = djc.DeficitJitController()
    upd = ctrl.update_from_deficits(
        {
            "renderer_signals": {"verovio": 0.4, "lilypond": 0.9, "musescore": 0.5, "hw_sim": 0.6},
            "micro_v6_signals": {"m0_bracket": 0.8},
            "var10_signals": {"dpi_150": 0.7},
        }
    )
    cat_path = tmp_path / "empty_cat_ctrl.jsonl"
    cat_path.write_text("", encoding="utf-8")
    pool = ajr.AsyncJitRenderPool(
        catalog_path=cat_path,
        n_workers=0,
        max_queue_size=8,
        seed=99,
        **upd["pool_kwargs"],
        sym_perturb_prob=0.20,
        cutmix_prob=0.10,
    ).start()
    try:
        assert pool.printed_weights == upd["pool_kwargs"]["printed_weights"]
        assert pytest.approx(pool.hw_sim_prob, abs=1e-6) == upd["pool_kwargs"]["hw_sim_prob"]
        assert pool.micro_v6_weights == upd["micro_v6_weights"]
        assert pool.var10_weights == upd["var10_weights"]
        assert pytest.approx(pool.sym_perturb_prob, abs=1e-6) == 0.20
        assert pytest.approx(pool.cutmix_prob, abs=1e-6) == 0.10
    finally:
        pool.close()


def test_generous_renderer_timeout_defaults_and_lilypond_no_slash(tmp_path: Path) -> None:
    """Verify bumped timeout defaults across all JIT renderers and that LilyPond is no longer slashed by 0.7x."""
    import inspect
    import jit_lilypond as jl
    import jit_musescore as jm
    import jit_verovio as jv

    assert inspect.signature(ajr.AsyncJitRenderPool.__init__).parameters["timeout_sec"].default == pytest.approx(40.0)
    assert inspect.signature(ajr.render_lilypond_page).parameters["timeout_sec"].default >= 35.0
    assert inspect.signature(ajr.render_musescore_page).parameters["timeout_sec"].default >= 45.0
    assert inspect.signature(ajr.render_musescore_batch).parameters["timeout_sec"].default >= 90.0
    assert inspect.signature(ajr.render_verovio_page).parameters["timeout_sec"].default >= 25.0
    assert inspect.signature(ajr.render_hw_sim_page).parameters["timeout_sec"].default >= 30.0
    assert inspect.signature(jl.render_musicxml_lilypond).parameters["lilypond_timeout_sec"].default >= 35.0
    assert inspect.signature(jl.render_musicxml_lilypond).parameters["musicxml2ly_timeout_sec"].default >= 20.0
    assert inspect.signature(jm.render_batch_musescore).parameters["timeout_sec"].default >= 90.0
    assert inspect.signature(jv.render_verovio_page_v2).parameters["timeout_sec"].default >= 25.0

    # Verify render_lilypond_page passes full remaining budget (no 0.7x slash, no 15s cap)
    mini_xml = tmp_path / "lp_to_test.musicxml"
    mini_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1"></measure><measure number="2"></measure></part>'
        "</score-partwise>",
        encoding="utf-8",
    )
    captured_lp_kwargs: Dict[str, Any] = {}

    def _capture_lp(*args: Any, **kwargs: Any) -> None:
        captured_lp_kwargs.update(kwargs)
        return None

    with mock.patch.object(jl, "render_musicxml_lilypond", side_effect=_capture_lp):
        res = ajr.render_lilypond_page(
            score_entry={"path": str(mini_xml), "work_id": "lp_to"},
            out_png=tmp_path / "lp_out.png",
            seed=123,
            timeout_sec=40.0,
            tools=object(),
        )
    assert res is None
    assert captured_lp_kwargs["lilypond_timeout_sec"] >= 35.0
    assert captured_lp_kwargs["musicxml2ly_timeout_sec"] >= 18.0


def test_per_renderer_timeout_telemetry_and_dispatch_floors(tmp_path: Path) -> None:
    """Verify timeout_count_by_renderer stats contract, dispatch timeout floors, and graceful Verovio fallback."""
    cat_path = tmp_path / "empty_cat_to.jsonl"
    cat_path.write_text("", encoding="utf-8")
    pool = ajr.AsyncJitRenderPool(catalog_path=cat_path, n_workers=0, max_queue_size=8, seed=13).start()
    try:
        assert pool.timeout_sec == pytest.approx(40.0)
        st = pool.stats()
        assert st["timeout_sec"] == pytest.approx(40.0)
        assert st["timeout_count_by_renderer"] == {
            "verovio": 0,
            "lilypond": 0,
            "musescore": 0,
            "hw_sim": 0,
        }
    finally:
        pool.close()

    dummy_entry = {"path": str(tmp_path / "d.musicxml"), "work_id": "w1", "source": "test", "era": "19c"}
    seen_lp_to: List[float] = []
    seen_ms_to: List[float] = []
    seen_vrv_to: List[float] = []

    def _timeout_lp(**kwargs: Any) -> None:
        seen_lp_to.append(float(kwargs["timeout_sec"]))
        raise TimeoutError("lilypond timed out")

    def _timeout_ms(**kwargs: Any) -> List[Dict[str, Any]]:
        seen_ms_to.append(float(kwargs["timeout_sec"]))
        raise TimeoutError("musescore timed out")

    def _ok_vrv(**kwargs: Any) -> Dict[str, Any]:
        seen_vrv_to.append(float(kwargs["timeout_sec"]))
        return ajr._attach_micro_v6(
            {
                "image_path": str(kwargs["out_png"]),
                "bekern": "<schema:full> clef-G-2 quarter C 4 bar",
                "domain": "printed",
                "renderer": "verovio",
                "work_id": "w1",
                "render_ms": 10.0,
                "meta": {"engraver": "verovio_v2"},
            }
        )

    with (
        mock.patch.object(ajr, "render_lilypond_page", side_effect=_timeout_lp),
        mock.patch.object(ajr, "render_musescore_batch", side_effect=_timeout_ms),
        mock.patch.object(ajr, "render_verovio_page", side_effect=_ok_vrv),
    ):
        to_events_lp: List[str] = []
        it_lp, fb_lp = ajr._dispatch_printed_item(
            rng=random.Random(1),
            printed_weights={"lilypond": 1.0},
            vrv_pool=[dummy_entry],
            ms_pool=[dummy_entry],
            ms_buffer=[],
            temp_dir=tmp_path,
            out_png=tmp_path / "fb_lp_to.png",
            draw_seed=101,
            aser_bin=ajr.DEFAULT_ASER_BIN,
            timeout_sec=40.0,
            lp_tools=object(),
            timeout_events=to_events_lp,
        )
        assert it_lp is not None and it_lp["renderer"] == "verovio"
        assert fb_lp is True
        assert to_events_lp == ["lilypond"]
        assert seen_lp_to == [40.0]

        to_events_ms: List[str] = []
        it_ms, fb_ms = ajr._dispatch_printed_item(
            rng=random.Random(2),
            printed_weights={"musescore": 1.0},
            vrv_pool=[dummy_entry],
            ms_pool=[dummy_entry],
            ms_buffer=[],
            temp_dir=tmp_path,
            out_png=tmp_path / "fb_ms_to.png",
            draw_seed=102,
            aser_bin=ajr.DEFAULT_ASER_BIN,
            timeout_sec=40.0,
            ms_bin=Path("fake_ms.exe"),
            timeout_events=to_events_ms,
        )
        assert it_ms is not None and it_ms["renderer"] == "verovio"
        assert fb_ms is True
        assert to_events_ms == ["musescore"]
        assert seen_ms_to == [90.0]
        assert all(t >= 25.0 for t in seen_vrv_to)


def test_render_lilypond_page_multisystem_sys_breaks_and_mismatch_rejection_e2e(tmp_path: Path) -> None:
    """A4 #1: Real LilyPond E2E wrapper emits multi-system `<sys>` breaks and rejects missing/mismatched spans."""
    import jit_lilypond as jl

    tools = ajr.detect_lilypond_tools(probe_version=False)
    if tools is None or not ajr.DEFAULT_ASER_BIN.is_file():
        pytest.skip("LilyPond or assembly-serialize not available")

    # Build a clean 16-measure 1-staff MusicXML guaranteed to wrap into >=2 systems on 1 page
    measures = []
    for m in range(1, 17):
        attrs = (
            "<attributes><divisions>2</divisions><key><fifths>0</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef></attributes>"
            if m == 1
            else ""
        )
        measures.append(
            f'<measure number="{m}">{attrs}'
            "<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>"
            "<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>"
            "<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>"
            "<note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>"
            "</measure>"
        )
    xml_path = tmp_path / "ly_multi16.musicxml"
    xml_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        f'<part id="P1">{"".join(measures)}</part></score-partwise>\n',
        encoding="utf-8",
    )

    out_png = tmp_path / "ly_multi16.png"
    entry = {"path": str(xml_path), "work_id": "ly_multi16", "source": "test", "era": "19c"}
    item = ajr.render_lilypond_page(
        score_entry=entry,
        out_png=out_png,
        seed=4242,
        aser_bin=ajr.DEFAULT_ASER_BIN,
        timeout_sec=45.0,
        tools=tools,
    )
    assert item is not None
    assert out_png.is_file()
    n_sys = int(item["meta"]["n_systems"])
    assert n_sys >= 2, f"Expected >=2 systems, got {item['meta']}"
    assert item["bekern"].count("<sys>") == n_sys - 1

    # Mismatch / missing sidecar spans MUST reject the page cleanly (return None)
    fake_png = tmp_path / "fake_page.png"
    _make_clean_sheet().save(fake_png)
    for bad_spans in (None, [], [(1, 8)]):  # missing, empty, or wrong measure count (!= 16)
        with mock.patch.object(
            jl,
            "render_musicxml_lilypond",
            return_value={
                "n_pages": 1,
                "page_paths": [str(fake_png)],
                "system_measure_spans": bad_spans,
                "meta": {},
            },
        ):
            rejected = ajr.render_lilypond_page(
                score_entry=entry,
                out_png=tmp_path / "should_not_exist.png",
                seed=4242,
                aser_bin=ajr.DEFAULT_ASER_BIN,
                timeout_sec=20.0,
                tools=tools,
            )
            assert rejected is None, f"Expected rejection for bad_spans={bad_spans}"


def test_pool_close_windows_tree_kills_stuck_worker(tmp_path: Path) -> None:
    """A4 #5: AsyncJitRenderPool.close() tree-kills live workers on Windows via taskkill /F /T /PID."""
    cat_path = tmp_path / "cat.jsonl"
    cat_path.write_text("", encoding="utf-8")
    pool = ajr.AsyncJitRenderPool(catalog_path=cat_path, n_workers=0, max_queue_size=4)

    class _StuckProc:
        pid = 98765

        def __init__(self) -> None:
            self.alive = True
            self.joins = 0

        def join(self, timeout: float = 0.0) -> None:
            self.joins += 1

        def is_alive(self) -> bool:
            return self.alive

        def terminate(self) -> None:
            self.alive = False

    stuck = _StuckProc()
    pool._workers = [stuck]  # type: ignore[list-item]

    recorded_cmds: List[List[str]] = []

    def _fake_subproc_run(cmd: List[str], **kwargs: Any) -> Any:
        recorded_cmds.append(list(cmd))
        stuck.alive = False
        return mock.MagicMock(returncode=0)

    with mock.patch.object(ajr.os, "name", "nt"), mock.patch.object(ajr.subprocess, "run", side_effect=_fake_subproc_run):
        pool.close()

    assert recorded_cmds == [["taskkill", "/F", "/T", "/PID", "98765"]]
    assert stuck.joins == 2


def test_audit_hw_variance_phys_v7_p0_gates() -> None:
    """A4 #4: audit_micro_v6 enforces phys_v7 P0 gates for hollow counter, visible staff lines, and layer dy."""
    import audit_hw_variance as ahv

    bad_rows = [
        {
            "source_id": "r_hollow",
            "domain": "printed",
            "phys_v7": {"min_hollow_counter_frac": 0.12, "visible_staff_lines_ge10pct": 5, "layer_dy_rel_sp": 0.02, "phi_clean_anchor": True},
        },
        {
            "source_id": "r_lines",
            "domain": "printed",
            "phys_v7": {"min_hollow_counter_frac": 0.35, "visible_staff_lines_ge10pct": 2, "layer_dy_rel_sp": 0.02, "phi_clean_anchor": True},
        },
        {
            "source_id": "r_dy",
            "domain": "printed",
            "phys_v7": {"min_hollow_counter_frac": 0.35, "visible_staff_lines_ge10pct": 5, "layer_dy_rel_sp": -0.19, "phi_clean_anchor": True},
        },
    ]
    rep_bad = ahv.audit_micro_v6(bad_rows)
    assert rep_bad["p0_pass"] is False
    codes = {v["code"] for v in rep_bad["p0_violations"]}
    assert "micro_v6_phys_hollow_counter_frac" in codes
    assert "micro_v6_phys_visible_staff_lines" in codes
    assert "micro_v6_phys_layer_dy_rel_sp" in codes

    good_rows = [
        {
            "source_id": "r_ok",
            "domain": "printed",
            "phys_v7": {"min_hollow_counter_frac": 0.25, "visible_staff_lines_ge10pct": 5, "layer_dy_rel_sp": 0.08, "phi_clean_anchor": True},
        }
    ]
    rep_ok = ahv.audit_micro_v6(good_rows)
    assert rep_ok["p0_pass"] is True


def test_clean_multirest_gt_inline_bekern_and_tmp_cleanup(tmp_path: Path) -> None:
    """A4 #6: clean_multirest_gt cleans inline row['bekern'], updates n_tokens/bekern_sha256, and unlinks tmp_out on error."""
    import hashlib
    import clean_multirest_gt as cmg

    poisoned_bk = "<schema:full> clef-G-2 time-4-4 multirest-1 bar quarter C 4 bar"
    in_jsonl = tmp_path / "in.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    sidecar_dir = tmp_path / "sidecars"
    in_jsonl.write_text(
        json.dumps(
            {
                "work_id": "inline_test",
                "bekern": poisoned_bk,
                "n_tokens": len(poisoned_bk.split()),
                "bekern_sha256": hashlib.sha256(poisoned_bk.encode("utf-8")).hexdigest(),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = cmg.clean_manifest_multirest_gt(in_jsonl, out_jsonl, sidecar_dir, verify=True)
    assert summary["rows_cleaned"] == 1
    assert summary["post_verify"]["remaining_poisoned_rows"] == 0

    cleaned_row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert "multirest-1" not in cleaned_row["bekern"]
    assert cleaned_row["n_tokens"] == len(cleaned_row["bekern"].split())
    assert cleaned_row["bekern_sha256"] == hashlib.sha256(cleaned_row["bekern"].encode("utf-8")).hexdigest()

    # Verify tmp_out is unlinked on error (malformed JSON line)
    bad_in = tmp_path / "bad.jsonl"
    bad_out = tmp_path / "bad_out.jsonl"
    bad_in.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        cmg.clean_manifest_multirest_gt(bad_in, bad_out, sidecar_dir, verify=False)
    assert list(tmp_path.glob("bad_out.jsonl*.tmp")) == []


def test_var10_and_micro_v6_weights_forwarded_and_consumed_and_pinned_lilypond(tmp_path: Path) -> None:
    """Fix 1 & 3b: AsyncJitRenderPool forwards var10_weights, micro_v6_weights, and pin_lilypond into _worker_loop."""
    cat_path = tmp_path / "cat.jsonl"
    cat_path.write_text("", encoding="utf-8")

    var10_w = {"era:20c_21c": 0.90, "tier:T6_large_band_orch": 0.85, "style:jazz": 0.70}
    micro_w = {"m4_mmrest_style": 0.80, "m5_accidental": 0.60, "m1_beam_slope": 0.75}

    pool = ajr.AsyncJitRenderPool(
        catalog_path=cat_path,
        n_workers=4,
        max_queue_size=16,
        seed=42,
        var10_weights=var10_w,
        micro_v6_weights=micro_w,
        pinned_lilypond_workers=1,
        temp_dir=tmp_path / "pool_v10",
    )
    assert pool.pinned_lilypond_workers == 1

    captured_kwargs: List[Dict[str, Any]] = []

    class _DummyProc:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured_kwargs.append(dict(kwargs.get("kwargs") or {}))

        def start(self) -> None:
            return None

        def is_alive(self) -> bool:
            return False

        def join(self, timeout: float = 0.0) -> None:
            return None

    try:
        with mock.patch.object(pool._ctx, "Process", side_effect=_DummyProc):
            pool.start()
        assert len(captured_kwargs) == 4
        for kw in captured_kwargs:
            assert kw["var10_weights"] == var10_w
            assert kw["micro_v6_weights"] == micro_w
            assert kw["printed_orch_8plus_q"] is pool._printed_orch_8plus_q
            assert kw["printed_perc_tab_q"] is pool._printed_perc_tab_q
            assert kw["hw_sim_8plus_q"] is pool._hw_sim_8plus_q
        pin_flags = [bool(kw["pin_lilypond"]) for kw in captured_kwargs]
        assert pin_flags == [False, False, False, True]
    finally:
        pool.close()

    # When n_workers < 4, pinned_lilypond_workers defaults to 0
    pool_small = ajr.AsyncJitRenderPool(
        catalog_path=cat_path,
        n_workers=2,
        max_queue_size=8,
        seed=42,
        pinned_lilypond_workers=1,
        temp_dir=tmp_path / "pool_small",
    )
    try:
        assert pool_small.pinned_lilypond_workers == 0
    finally:
        pool_small.close()

    # Verify _build_var10_catalog_cdf + _sample_pool_entry biases draws toward boosted era/tier
    sample_pool = [
        {"work_id": "folk_18c", "era": "18c", "n_parts": 1, "source": "folk"},
        {"work_id": "orch_20c", "era": "20c_21c", "n_parts": 12, "source": "jazz_orch"},
    ]
    cdf = ajr._build_var10_catalog_cdf(sample_pool, var10_w)
    assert cdf is not None and len(cdf) == 2
    rng = random.Random(12345)
    hits_orch = sum(1 for _ in range(400) if ajr._sample_pool_entry(rng, sample_pool, cdf)["work_id"] == "orch_20c")
    assert hits_orch > 300, f"Expected var10_weights to strongly boost orch_20c, got {hits_orch}/400"

    # Verify _sample_hwsim_era_and_style respects var10_weights era bias
    era_styles = {"18c": ["s18"], "19c": ["s19"], "20c_21c": ["s20"]}
    rng_era = random.Random(77)
    era_19_draws = sum(
        1
        for i in range(400)
        if ajr._sample_hwsim_era_and_style(i, rng_era, era_styles, (), var10_weights={"era:19c": 1.0})[0] == "19c"
    )
    assert era_19_draws > 150, f"Expected era:19c boost above baseline 25% (~100/400), got {era_19_draws}/400"

    # Verify _apply_micro_v6_weights boosts sym_perturb_prob and enables v64 perturb
    eff_sym, eff_v64 = ajr._apply_micro_v6_weights(micro_w, base_sym_perturb_prob=0.18, base_enable_v64_perturb=False)
    assert eff_sym > 0.18
    assert eff_v64 is True


def test_render_hw_sim_page_supports_up_to_16_parts(tmp_path: Path) -> None:
    """Fix 2: render_hw_sim_page lifts n_parts cap from 8/6 to 16/16 for orchestral/ensemble hw_sim."""
    fake_score = tmp_path / "orch12.musicxml"
    fake_score.write_text("<score-partwise/>", encoding="utf-8")

    class _FakeParsed:
        def __init__(self, n_parts: int, n_measures: int = 8) -> None:
            self.parts = [object() for _ in range(n_parts)]
            self.num_measures = n_measures

    seen_max_parts: List[int] = []

    def _fake_render_handwritten(**kwargs: Any) -> Dict[str, Any]:
        seen_max_parts.append(int(kwargs["max_parts"]))
        # Return empty systems so render_hw_sim_page exits cleanly right after capturing max_parts
        Path(kwargs["out_png"]).write_bytes(b"x" * 4096)
        return {"systems": []}

    import hw_score_sim.musescore_compat as hw_mc  # type: ignore
    import hw_score_sim.renderer as hw_ren  # type: ignore

    era_styles = {"18c": ["s18"], "19c": ["s19"], "20c_21c": ["s20"]}
    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(12, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_fake_render_handwritten),
        mock.patch("hw_score_sim.styles.get_style", return_value="dummy_style"),
    ):
        ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch12", "source": "test"},
            out_png=tmp_path / "out12.png",
            seed=99,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
        )
    assert seen_max_parts == [12], f"Expected max_parts=12 for 12-part score, got {seen_max_parts}"

    # Explicit hwsim_max_parts=16 rejects 17 parts (> 16), while default 52 accepts >16 and rejects 53
    seen_max_parts.clear()
    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(17, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_fake_render_handwritten),
        mock.patch("hw_score_sim.styles.get_style", return_value="dummy_style"),
    ):
        res17 = ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch17", "source": "test"},
            out_png=tmp_path / "out17.png",
            seed=100,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
            hwsim_max_parts=16,
        )
    assert res17 is None
    assert seen_max_parts == []

    # Default 52 accepts 52 parts and rejects 53
    seen_max_parts.clear()
    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(52, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_fake_render_handwritten),
        mock.patch("hw_score_sim.styles.get_style", return_value="dummy_style"),
    ):
        ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch52", "source": "test"},
            out_png=tmp_path / "out52.png",
            seed=101,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
        )
    assert seen_max_parts == [52]

    seen_max_parts.clear()
    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(53, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_fake_render_handwritten),
        mock.patch("hw_score_sim.styles.get_style", return_value="dummy_style"),
    ):
        res53 = ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch53", "source": "test"},
            out_png=tmp_path / "out53.png",
            seed=102,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
        )
    assert res53 is None
    assert seen_max_parts == []


def test_tail_buckets_never_diluted_by_generic_jit_pop(tmp_path: Path) -> None:
    """Fix 3a: orchestral_8plus, printed_tails_perc_tab, and synth_hw_8plus never pop generic printed/hw_sim JIT."""
    generic_pr_img = tmp_path / "generic_folk.png"
    _make_clean_sheet(fill=250).save(generic_pr_img)
    generic_hw_img = tmp_path / "generic_hw.png"
    _make_clean_sheet(fill=250).save(generic_hw_img)

    spy_jit = _SpyJitPool(
        items_by_bucket={
            "printed": [
                {
                    "image_path": str(generic_pr_img),
                    "bekern": "<schema:full> clef-G-2 quarter C 4 bar",
                    "domain": "printed",
                    "renderer": "verovio",
                    "work_id": "folk_1st",
                }
            ],
            "hw_sim": [
                {
                    "image_path": str(generic_hw_img),
                    "bekern": "<schema:full> clef-G-2 quarter C 4 bar",
                    "domain": "hw_sim",
                    "renderer": "hw_sim",
                    "work_id": "hw_1st",
                }
            ],
        }
    )
    rec_rust = _RecordingRustDegradePool()

    # 1) orchestral_8plus (via 8-staff bekern on a domain='printed' row)
    orch_img = tmp_path / "orch_disk.png"
    _make_clean_sheet().save(orch_img)
    orch_bek = _write_dummy_bekern(
        tmp_path / "orch_disk-bekern.txt",
        text="<schema:full> <sys> " + " ".join(["<staff> clef-G-2 quarter C 4 bar"] * 8),
    )

    # 2) printed_tails_perc_tab (via clef-T-6 TAB clef in bekern on a domain='printed' row)
    perc_img = tmp_path / "perc_disk.png"
    _make_clean_sheet().save(perc_img)
    perc_bek = _write_dummy_bekern(
        tmp_path / "perc_disk-bekern.txt",
        text="<schema:full> <sys> <staff> clef-T-6 time-4-4 quarter C 4 bar",
    )

    # 3) synth_hw_8plus (via tier metadata on a domain='hw_sim' row)
    hw8_img = tmp_path / "hw8_disk.png"
    _make_clean_sheet().save(hw8_img)
    hw8_bek = _write_dummy_bekern(tmp_path / "hw8_disk-bekern.txt")

    ds = uni_omr.UniFullPageDataset(
        pairs=[
            {"image": orch_img, "bekerns": [orch_bek], "domain": "printed", "bekern_version": "full", "layer_mask": 15},
            {"image": perc_img, "bekerns": [perc_bek], "domain": "printed", "bekern_version": "full", "layer_mask": 15},
            {
                "image": hw8_img,
                "bekerns": [hw8_bek],
                "domain": "hw_sim",
                "tier": "T6_large_band_orch",
                "bekern_version": "full",
                "layer_mask": 15,
            },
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

    for idx in range(3):
        s = ds[idx]
        assert not s["sample_id"].startswith("jit_"), f"Tail row {idx} was diluted by generic JIT: {s['sample_id']}"

    # Must ONLY have probed specialized sub-queues, NEVER generic 'printed' or 'hw_sim'!
    assert spy_jit.pop_calls == ["printed_orch_8plus", "printed_perc_tab", "hw_sim_8plus"]
    assert "printed" not in spy_jit.pop_calls
    assert "hw_sim" not in spy_jit.pop_calls
    # All 3 kept specialized disk rows still flowed into online Rust photo-degrade!
    degraded_names = {Path(c["clean_path"]).name for c in rec_rust.calls}
    assert degraded_names == {"orch_disk.png", "perc_disk.png", "hw8_disk.png"}

    # When a matching specialized sub-queue IS populated, it is popped cleanly
    orch_jit_img = tmp_path / "jit_orch_10st.png"
    _make_clean_sheet(fill=252).save(orch_jit_img)
    spy_jit.items_by_bucket["printed_orch_8plus"] = [
        {
            "image_path": str(orch_jit_img),
            "bekern": "<schema:full> <sys> " + " ".join(["<staff> clef-G-2 quarter C 4 bar"] * 10),
            "bekern_version": "full",
            "layer_mask": 15,
            "domain": "printed",
            "renderer": "verovio",
            "work_id": "orch_jit_10st",
        }
    ]
    s_orch = ds[0]
    assert s_orch["sample_id"] == "jit_verovio_orch_jit_10st"


def test_hwsim_max_parts_default_16_and_iter38_24_upgrade(tmp_path: Path) -> None:
    """Configurable hwsim_max_parts (default 52, iter38=24) with A3/B4 geometry & telemetry."""
    cat_path = tmp_path / "cat_max_parts.jsonl"
    cat_path.write_text("", encoding="utf-8")

    # 1. Default AsyncJitRenderer / AsyncJitRenderPool preserves DEFAULT_HWSIM_MAX_PARTS=52 in attr & stats
    pool_default = ajr.AsyncJitRenderer(
        catalog_path=cat_path,
        n_workers=0,
        max_queue_size=8,
        seed=42,
        temp_dir=tmp_path / "pool_def",
    )
    try:
        assert ajr.DEFAULT_HWSIM_MAX_PARTS == 52
        assert pool_default.hwsim_max_parts == 52
        assert pool_default.stats()["hwsim_max_parts"] == 52
    finally:
        pool_default.close()

    # 2. hwsim_max_parts=24 is stored, logged in stats(), and forwarded to spawned workers
    captured_kwargs: List[Dict[str, Any]] = []

    class _DummyProc:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured_kwargs.append(dict(kwargs.get("kwargs") or {}))

        def start(self) -> None:
            return None

        def is_alive(self) -> bool:
            return False

        def join(self, timeout: float = 0.0) -> None:
            return None

    pool_24 = ajr.AsyncJitRenderer(
        catalog_path=cat_path,
        n_workers=2,
        max_queue_size=8,
        seed=42,
        hwsim_max_parts=24,
        temp_dir=tmp_path / "pool_24",
    )
    try:
        assert pool_24.hwsim_max_parts == 24
        assert pool_24.stats()["hwsim_max_parts"] == 24
        with mock.patch.object(pool_24._ctx, "Process", side_effect=_DummyProc):
            pool_24.start()
        assert len(captured_kwargs) == 2
        assert all(kw["hwsim_max_parts"] == 24 for kw in captured_kwargs)
    finally:
        pool_24.close()

    # 3. Geometry helper: <=16 uses standard bases; 17..24 uses larger A3/B4 bases & prefers portrait (65/35)
    rng_std = random.Random(123)
    std_land = 0
    for _ in range(200):
        w, h, is_land, _ = ajr._select_hwsim_page_geometry(12, rng_std)
        assert (w, h) in (ajr.HWSIM_LANDSCAPE_BASES if is_land else ajr.HWSIM_PORTRAIT_BASES)
        std_land += int(is_land)
    assert 30 < std_land < 95  # ~30% landscape

    rng_orch = random.Random(123)
    orch_land = 0
    for _ in range(200):
        w, h, is_land, _ = ajr._select_hwsim_page_geometry(20, rng_orch)
        assert (w, h) in (ajr.HWSIM_ORCH_LANDSCAPE_BASES if is_land else ajr.HWSIM_ORCH_PORTRAIT_BASES)
        assert h >= 1800  # tall enough for 17..24 staves to stay legible
        assert max(w, h) <= 3200  # bounded to avoid OOM
        orch_land += int(is_land)
    assert 40 < orch_land < 100  # ~35% landscape / ~65% portrait preference

    # 4. render_hw_sim_page behavior for default 16 vs hwsim_max_parts=24
    fake_score = tmp_path / "orch20.musicxml"
    fake_score.write_text("<score-partwise/>", encoding="utf-8")

    class _FakeParsed:
        def __init__(self, n_parts: int, n_measures: int = 8) -> None:
            self.parts = [object() for _ in range(n_parts)]
            self.num_measures = n_measures

    seen_calls: List[Dict[str, Any]] = []
    fake_bekern = "<schema:full> " + " ".join(
        ["<staff> clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"] * 4
    )

    def _make_fake_renderer(staff_space_px: float = 5.8) -> Any:
        def _fake_render(**kwargs: Any) -> Dict[str, Any]:
            seen_calls.append(
                {
                    "max_parts": int(kwargs["max_parts"]),
                    "page_w": int(kwargs["page_w"]),
                    "page_h": int(kwargs["page_h"]),
                }
            )
            out_p = Path(kwargs["out_png"])
            rng_img = np.random.default_rng(int(kwargs.get("seed", 0)))
            arr = rng_img.integers(220, 250, size=(400, 320, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(out_p)
            strip_dir = Path(kwargs["export_train_dir"])
            strip_dir.mkdir(parents=True, exist_ok=True)
            sys_xml = strip_dir / "sys_0.musicxml"
            sys_xml.write_text("<score-partwise/>", encoding="utf-8")
            return {
                "systems": [
                    {
                        "system_index": 0,
                        "measure_start": 0,
                        "measure_end": 4,
                        "staff_space_px": staff_space_px,
                        "is_blank_prerule": False,
                    }
                ],
                "train_exports": [{"system_index": 0, "musicxml": str(sys_xml)}],
                "handoff_meta": {"era": "20c_21c"},
            }

        return _fake_render

    import hw_score_sim.musescore_compat as hw_mc  # type: ignore
    import hw_score_sim.renderer as hw_ren  # type: ignore

    era_styles = {"18c": ["s18"], "19c": ["s19"], "20c_21c": ["s20"]}

    # 4a. Explicit hwsim_max_parts=16 rejects n_parts=20
    seen_calls.clear()
    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(20, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_make_fake_renderer(6.8)),
        mock.patch("hw_score_sim.styles.get_style", return_value={}),
    ):
        res_def_20 = ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch20", "source": "test"},
            out_png=tmp_path / "out_def_20.png",
            seed=201,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
            hwsim_max_parts=16,
        )
    assert res_def_20 is None
    assert seen_calls == []

    # 4b. hwsim_max_parts=24 accepts n_parts=20 with legible sp=5.8 and A3/B4 page geometry
    seen_calls.clear()
    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(20, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_make_fake_renderer(5.8)),
        mock.patch("hw_score_sim.styles.get_style", return_value={}),
        mock.patch.object(ajr, "_emit_system_bekern_full", return_value=fake_bekern),
    ):
        res_24_20 = ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch20", "source": "test"},
            out_png=tmp_path / "out_24_20.png",
            seed=202,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
            hwsim_max_parts=24,
        )
    assert res_24_20 is not None
    assert len(seen_calls) == 1
    assert seen_calls[0]["max_parts"] == 20
    assert (seen_calls[0]["page_w"], seen_calls[0]["page_h"]) in (
        ajr.HWSIM_ORCH_LANDSCAPE_BASES + ajr.HWSIM_ORCH_PORTRAIT_BASES
    )
    assert res_24_20["meta"]["n_parts"] == 20
    assert res_24_20["meta"]["hwsim_max_parts"] == 24
    assert res_24_20["meta"]["orch_large_page"] is True

    # 4c. hwsim_max_parts=24 accepts n_parts=24 at boundary
    seen_calls.clear()
    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(24, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_make_fake_renderer(5.6)),
        mock.patch("hw_score_sim.styles.get_style", return_value={}),
        mock.patch.object(ajr, "_emit_system_bekern_full", return_value=fake_bekern),
    ):
        res_24_24 = ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch24", "source": "test"},
            out_png=tmp_path / "out_24_24.png",
            seed=203,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
            hwsim_max_parts=24,
        )
    assert res_24_24 is not None
    assert seen_calls[0]["max_parts"] == 24
    assert res_24_24["meta"]["n_parts"] == 24

    # 4d. Still rejects unreadable micro-staves (sp < 5.5) even with hwsim_max_parts=24
    seen_calls.clear()
    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(20, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_make_fake_renderer(4.9)),
        mock.patch("hw_score_sim.styles.get_style", return_value={}),
        mock.patch.object(ajr, "_emit_system_bekern_full", return_value=fake_bekern),
    ):
        res_micro = ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch20_micro", "source": "test"},
            out_png=tmp_path / "out_24_micro.png",
            seed=204,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
            hwsim_max_parts=24,
        )
    assert res_micro is None

    # 4e. Still rejects n_parts > 24 when hwsim_max_parts=24
    seen_calls.clear()
    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(25, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_make_fake_renderer(6.0)),
        mock.patch("hw_score_sim.styles.get_style", return_value={}),
    ):
        res_25 = ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch25", "source": "test"},
            out_png=tmp_path / "out_24_25.png",
            seed=205,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
            hwsim_max_parts=24,
        )
    assert res_25 is None
    assert seen_calls == []

    # 4f. Still enforces n_tokens <= 3900 guard on 17..24-part pages
    huge_bekern = "<schema:full> " + " ".join(["quarter C 4"] * 1400)
    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(20, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_make_fake_renderer(6.0)),
        mock.patch("hw_score_sim.styles.get_style", return_value={}),
        mock.patch.object(ajr, "_emit_system_bekern_full", return_value=huge_bekern),
    ):
        res_huge = ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch20_huge", "source": "test"},
            out_png=tmp_path / "out_24_huge.png",
            seed=206,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
            hwsim_max_parts=24,
        )
    assert res_huge is None

    # 4g. Reads staff_space_px from nested s["staves"] (real hw-score-sim layout)
    def _make_nested_staves_renderer(staff_space_px: float) -> Any:
        def _fake_render(**kwargs: Any) -> Dict[str, Any]:
            out_p = Path(kwargs["out_png"])
            rng_img = np.random.default_rng(int(kwargs.get("seed", 0)))
            arr = rng_img.integers(220, 250, size=(400, 320, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(out_p)
            strip_dir = Path(kwargs["export_train_dir"])
            strip_dir.mkdir(parents=True, exist_ok=True)
            sys_xml = strip_dir / "sys_0.musicxml"
            sys_xml.write_text("<score-partwise/>", encoding="utf-8")
            return {
                "systems": [
                    {
                        "system_index": 0,
                        "measure_start": 0,
                        "measure_end": 4,
                        "staves": [{"staff_space_px": staff_space_px}],
                        "is_blank_prerule": False,
                    }
                ],
                "train_exports": [{"system_index": 0, "musicxml": str(sys_xml)}],
                "handoff_meta": {"era": "20c_21c"},
            }

        return _fake_render

    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(20, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_make_nested_staves_renderer(4.8)),
        mock.patch("hw_score_sim.styles.get_style", return_value={}),
        mock.patch.object(ajr, "_emit_system_bekern_full", return_value=fake_bekern),
    ):
        res_nested_reject = ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch20_nested_bad", "source": "test"},
            out_png=tmp_path / "out_nested_bad.png",
            seed=207,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
            hwsim_max_parts=24,
        )
    assert res_nested_reject is None

    with (
        mock.patch.object(hw_mc, "parse_score", return_value=_FakeParsed(20, 8)),
        mock.patch.object(hw_ren, "render_score_handwritten", side_effect=_make_nested_staves_renderer(5.9)),
        mock.patch("hw_score_sim.styles.get_style", return_value={}),
        mock.patch.object(ajr, "_emit_system_bekern_full", return_value=fake_bekern),
    ):
        res_nested_ok = ajr.render_hw_sim_page(
            score_entry={"path": str(fake_score), "work_id": "orch20_nested_ok", "source": "test"},
            out_png=tmp_path / "out_nested_ok.png",
            seed=208,
            draw_idx=1,
            era_styles=era_styles,
            modern_preset_names=(),
            hwsim_max_parts=24,
        )
    assert res_nested_ok is not None


def test_render_lilypond_page_lifts_staves_cap_to_52_with_staff_size_scaling(tmp_path: Path) -> None:
    """render_lilypond_page accepts up to 52 staves (scaling staff_size for >12 staves) and rejects 53."""
    import jit_lilypond as jl

    fake_xml = tmp_path / "orch_lp.musicxml"
    fake_xml.write_text("<score-partwise/>", encoding="utf-8")
    captured_styles: List[Any] = []

    def _capture_render(*args: Any, **kwargs: Any) -> None:
        captured_styles.append(kwargs.get("style_override"))
        return None

    base_style = jl.sample_lilypond_style(seed=77)
    assert base_style.staff_size > 10.0

    # 1. 24 and 52 staves proceed to render_musicxml_lilypond with scaled-down staff_size
    for n_staves in (24, 52):
        captured_styles.clear()
        with (
            mock.patch.object(jl, "inspect_musicxml_structure", return_value=(16, n_staves)),
            mock.patch.object(jl, "sample_lilypond_style", return_value=base_style),
            mock.patch.object(jl, "slice_musicxml_measures", return_value=fake_xml),
            mock.patch.object(jl, "render_musicxml_lilypond", side_effect=_capture_render),
        ):
            ajr.render_lilypond_page(
                score_entry={"path": str(fake_xml), "work_id": f"lp_{n_staves}"},
                out_png=tmp_path / f"lp_{n_staves}.png",
                seed=77,
                timeout_sec=30.0,
                tools=object(),
            )
        assert len(captured_styles) >= 1
        assert captured_styles[0].staff_size < base_style.staff_size
        assert captured_styles[0].staff_size >= 6.0
        assert captured_styles[0].is_landscape is False

    # 2. 53 staves is rejected (> 52 cap)
    captured_styles.clear()
    with (
        mock.patch.object(jl, "inspect_musicxml_structure", return_value=(16, 53)),
        mock.patch.object(jl, "render_musicxml_lilypond", side_effect=_capture_render),
    ):
        res53 = ajr.render_lilypond_page(
            score_entry={"path": str(fake_xml), "work_id": "lp_53"},
            out_png=tmp_path / "lp_53.png",
            seed=77,
            timeout_sec=30.0,
            tools=object(),
        )
    assert res53 is None
    assert captured_styles == []


def _write_test_multipart_musicxml(path: Path, n_parts: int = 12, n_bars: int = 4) -> Path:
    pl = "\n".join(
        f'    <score-part id="P{i + 1}"><part-name>Inst{i + 1}</part-name></score-part>'
        for i in range(n_parts)
    )
    parts_xml = []
    for p_i in range(n_parts):
        ms = []
        for m_i in range(1, n_bars + 1):
            attrs = (
                "<attributes><divisions>4</divisions><key><fifths>0</fifths></key>"
                "<time><beats>4</beats><beat-type>4</beat-type></time>"
                "<clef><sign>G</sign><line>2</line></clef></attributes>"
                if m_i == 1
                else ""
            )
            ms.append(
                f'    <measure number="{m_i}">{attrs}'
                "<note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>"
                "</measure>"
            )
        parts_xml.append(f'  <part id="P{p_i + 1}">\n' + "\n".join(ms) + "\n  </part>")
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        f'  <part-list>\n{pl}\n  </part-list>\n'
        + "\n".join(parts_xml)
        + "\n</score-partwise>\n",
        encoding="utf-8",
    )
    return path


def test_orch_stacker_wired_into_async_jit_renderer_with_safe_fallback(tmp_path: Path) -> None:
    """AsyncJitRenderPool & _dispatch_printed_item wire jit_orch_stacker deterministically with safe fallback."""
    # 1. Default orch_stack_prob=0.05, custom override, worker kwarg forwarding, hot-reload, stats
    cat_path = tmp_path / "cat_orch.jsonl"
    cat_path.write_text("", encoding="utf-8")

    pool_def = ajr.AsyncJitRenderPool(catalog_path=cat_path, n_workers=0, max_queue_size=8, seed=11)
    try:
        assert pool_def.orch_stack_prob == pytest.approx(0.05)
        st = pool_def.stats()
        assert st["orch_stack_prob"] == pytest.approx(0.05)
        assert st["orch_stacked"] == 0
    finally:
        pool_def.close()

    captured_kwargs: List[Dict[str, Any]] = []

    class _DummyProc:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            captured_kwargs.append(dict(kwargs.get("kwargs") or {}))

        def start(self) -> None:
            return None

        def is_alive(self) -> bool:
            return False

        def join(self, timeout: float = 0.0) -> None:
            return None

    pool_custom = ajr.AsyncJitRenderPool(
        catalog_path=cat_path,
        n_workers=2,
        max_queue_size=8,
        seed=22,
        orch_stack_prob=0.18,
        temp_dir=tmp_path / "pool_orch",
    )
    try:
        assert pool_custom.orch_stack_prob == pytest.approx(0.18)
        with mock.patch.object(pool_custom._ctx, "Process", side_effect=_DummyProc):
            pool_custom.start()
        assert len(captured_kwargs) == 2
        assert all(kw["orch_stack_prob"] == pytest.approx(0.18) for kw in captured_kwargs)
        assert all(kw["orch_stacked_cnt"] is pool_custom._orch_stacked_cnt for kw in captured_kwargs)
        pool_custom.update_weights(orch_stack_prob=0.25)
        assert pool_custom.orch_stack_prob == pytest.approx(0.25)
        hot_payload = json.loads((pool_custom._temp_dir / "_hot_weights.json").read_text(encoding="utf-8"))
        assert hot_payload["orch_stack_prob"] == pytest.approx(0.25)
    finally:
        pool_custom.close()

    # 2. _build_orch_stack_donor_pools + _maybe_build_orch_stacked_entry (deterministic 20-52st XML)
    d1 = _write_test_multipart_musicxml(tmp_path / "donor1.musicxml", n_parts=12, n_bars=4)
    d2 = _write_test_multipart_musicxml(tmp_path / "donor2.musicxml", n_parts=14, n_bars=4)
    donor_rows = [
        {"path": str(d1), "format": "musicxml", "work_id": "d1", "source": "openscore_orchestra", "era": "19c", "n_staves": 12},
        {"path": str(d2), "format": "musicxml", "work_id": "d2", "source": "openscore_orchestra", "era": "20c_21c", "n_staves": 14},
    ]
    pools = ajr._build_orch_stack_donor_pools(donor_rows)
    assert len(pools[0]) == 2 and len(pools[1]) == 2

    e1 = ajr._maybe_build_orch_stacked_entry(random.Random(101), pools, tmp_path / "st1", seed=909, target_parts_range=(20, 52))
    e2 = ajr._maybe_build_orch_stacked_entry(random.Random(101), pools, tmp_path / "st2", seed=909, target_parts_range=(20, 52))
    assert e1 is not None and e2 is not None
    assert 20 <= e1["n_staves"] <= 52
    assert Path(e1["path"]).read_text(encoding="utf-8") == Path(e2["path"]).read_text(encoding="utf-8")

    # Safe fallback returns None when donors are absent on disk or < 2 candidates
    empty_pools = ajr._build_orch_stack_donor_pools([{"path": str(tmp_path / "missing.musicxml"), "format": "musicxml", "n_staves": 12}])
    assert ajr._maybe_build_orch_stacked_entry(random.Random(1), empty_pools, tmp_path / "st_empty", seed=1) is None

    # 3. _dispatch_printed_item with orch_stack_prob=1.0 routes stacked 20-52st score and classifies to printed_orch_8plus
    seen_entries: List[Dict[str, Any]] = []

    def _fake_vrv_capture(score_entry: Dict[str, Any], out_png: Path, seed: int, **kwargs: Any) -> Dict[str, Any]:
        seen_entries.append(dict(score_entry))
        _make_clean_sheet().save(out_png)
        return ajr._attach_micro_v6(
            {
                "image_path": str(out_png),
                "bekern": "<schema:full> <sys> " + " ".join(["<staff> clef-G-2 quarter C 4 bar"] * int(score_entry.get("n_staves", 1))),
                "domain": "printed",
                "renderer": "verovio",
                "work_id": str(score_entry.get("work_id", "w")),
                "render_ms": 10.0,
                "meta": {"engraver": "verovio_v2"},
            }
        )

    with mock.patch.object(ajr, "render_verovio_page", side_effect=_fake_vrv_capture):
        item, fb = ajr._dispatch_printed_item(
            rng=random.Random(7),
            printed_weights={"verovio": 1.0},
            vrv_pool=donor_rows,
            ms_pool=donor_rows,
            ms_buffer=[],
            temp_dir=tmp_path,
            out_png=tmp_path / "stacked_pr.png",
            draw_seed=777,
            aser_bin=ajr.DEFAULT_ASER_BIN,
            timeout_sec=20.0,
            orch_stack_prob=1.0,
            orch_donor_pools=pools,
        )
    assert item is not None
    assert fb is False
    assert seen_entries[0]["source"] == "jit_orch_stacker"
    assert 20 <= item["meta"]["n_staves"] <= 52
    assert isinstance(item["meta"].get("orch_stack"), dict)
    assert ajr._classify_rendered_tail_subqueue(item) == "printed_orch_8plus"

    # 4. Safe fallback to normal catalog entry when stacking yields None
    seen_entries.clear()
    missing_pools = (
        [{"path": str(tmp_path / "nonexistent.musicxml"), "format": "musicxml", "n_staves": 12}],
        [{"path": str(tmp_path / "nonexistent.musicxml"), "format": "musicxml", "n_staves": 12}],
    )
    with mock.patch.object(ajr, "render_verovio_page", side_effect=_fake_vrv_capture):
        fallback_item, _ = ajr._dispatch_printed_item(
            rng=random.Random(8),
            printed_weights={"verovio": 1.0},
            vrv_pool=donor_rows,
            ms_pool=donor_rows,
            ms_buffer=[],
            temp_dir=tmp_path,
            out_png=tmp_path / "fallback_pr.png",
            draw_seed=778,
            aser_bin=ajr.DEFAULT_ASER_BIN,
            timeout_sec=20.0,
            orch_stack_prob=1.0,
            orch_donor_pools=missing_pools,
        )
    assert fallback_item is not None
    assert seen_entries[0]["work_id"] in ("d1", "d2")
    assert "orch_stack" not in fallback_item["meta"]





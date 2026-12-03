#!/usr/bin/env python3
"""Unit tests for tmp-train/mvd/prune_bad_real_hw.py visual & topology gates.

CPU-only, deterministic. Verifies both synthetic edge cases and real manuscript
pages from ``D:\\tmp\\real_hw_train_diag``:
  - Catches #01 (prose letter), #25 (Korean farmer photo), #70 (marbled endpaper),
    #20 (blank staves), #17/#22 (unsplit double spread + colorchecker), and
    #04/#06/#12 (wrong topology).
  - Passes clean true-positive real-HW pages (LCS > 0.98) and genuine hard GOLD
    pages (#02 Bach Toccata).
  - Verifies generated prune outputs (``pruned_clean_real_hw.jsonl``,
    ``pruned_bad_real_hw_blocklist.json``, ``prune_report.json``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image
import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import prune_bad_real_hw as pr  # noqa: E402


DIAG_DIR = Path(r"D:\tmp\real_hw_train_diag")
INV_PATH = DIAG_DIR / "real_hw_train_inventory.jsonl"
SCORES_PATH = DIAG_DIR / "scores.jsonl"
B10_PATH = DIAG_DIR / "bottom10_summary.json"
HAS_REAL_DATA = INV_PATH.is_file() and SCORES_PATH.is_file() and B10_PATH.is_file()


def _load_diag_maps():
    with INV_PATH.open("r", encoding="utf-8") as f:
        inv = {r["page_id"]: r for r in (json.loads(line) for line in f if line.strip())}
    with SCORES_PATH.open("r", encoding="utf-8") as f:
        scores = {r["page_id"]: r for r in (json.loads(line) for line in f if line.strip())}
    with B10_PATH.open("r", encoding="utf-8") as f:
        b10 = {p["bottom_rank"]: p for p in json.load(f)["bottom10_pages"]}
    return inv, scores, b10


# ---------------------------------------------------------------------------
# Pure synthetic tests (always run, zero external data dependency)
# ---------------------------------------------------------------------------

def test_synthetic_blank_white_page_fails_staff_presence():
    im = Image.fromarray(np.full((600, 450, 3), 240, dtype=np.uint8))
    res = pr.check_staff_presence_and_topology(im, ref_sys=4, ref_staves=2)
    assert not res["passed"]
    assert "no_visual_staves" in res["flags"]


def test_synthetic_dark_marbled_surface_fails_non_music():
    rng = np.random.default_rng(42)
    arr = rng.integers(30, 120, size=(600, 800, 3), dtype=np.uint8)
    im = Image.fromarray(arr)
    res = pr.check_not_blank_or_non_music(im, staves=[])
    assert not res["passed"]
    assert "dark_non_paper_texture" in res["flags"]


def test_synthetic_unsplit_double_spread_with_gutter_fails():
    # Wide landscape 1600x900 page with balanced left/right ink and a dark central fold
    arr = np.full((900, 1600, 3), 215, dtype=np.uint8)
    # Add dark notation-like horizontal stripes on both halves
    for y in range(150, 750, 40):
        arr[y : y + 8, 120:680] = 60
        arr[y : y + 8, 920:1480] = 60
    # Dark vertical central gutter
    arr[:, 785:815] = 40
    im = Image.fromarray(arr)
    res = pr.check_no_unsplit_double_spread(im)
    assert not res["passed"]
    assert "unsplit_double_spread_gutter" in res["flags"]


def test_synthetic_clean_single_page_passes_double_spread_gate():
    arr = np.full((1200, 900, 3), 220, dtype=np.uint8)
    for y in range(150, 1050, 60):
        arr[y : y + 4, 90:810] = 50
    im = Image.fromarray(arr)
    res = pr.check_no_unsplit_double_spread(im)
    assert res["passed"]
    assert res["flags"] == []


# ---------------------------------------------------------------------------
# Real manuscript regression tests against D:\tmp\real_hw_train_diag
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_REAL_DATA, reason="D:\\tmp\\real_hw_train_diag not present")
def test_visual_gates_catch_prose_01():
    inv, _, b10 = _load_diag_maps()
    row = inv[b10[1]["page_id"]]
    res = pr.evaluate_candidate_page(row["image"], bekerns=row["bekerns"])
    assert not res["passed"]
    assert not res["topology_gate"]["passed"]
    assert "total_staves_mismatch" in res["topology_gate"]["flags"]


@pytest.mark.skipif(not HAS_REAL_DATA, reason="D:\\tmp\\real_hw_train_diag not present")
def test_visual_gates_catch_korean_farmer_photo_25():
    inv, _, b10 = _load_diag_maps()
    row = inv[b10[25]["page_id"]]
    g_nm = pr.check_not_blank_or_non_music(row["image"])
    assert not g_nm["passed"]
    assert "photographic_non_music" in g_nm["flags"]
    g_topo = pr.check_staff_presence_and_topology(row["image"], bekerns=row["bekerns"])
    assert not g_topo["passed"]


@pytest.mark.skipif(not HAS_REAL_DATA, reason="D:\\tmp\\real_hw_train_diag not present")
def test_visual_gates_catch_marbled_endpaper_70():
    inv, _, b10 = _load_diag_maps()
    row = inv[b10[70]["page_id"]]
    g_nm = pr.check_not_blank_or_non_music(row["image"])
    assert not g_nm["passed"]
    assert "dark_non_paper_texture" in g_nm["flags"]
    g_topo = pr.check_staff_presence_and_topology(row["image"], bekerns=row["bekerns"])
    assert not g_topo["passed"]


@pytest.mark.skipif(not HAS_REAL_DATA, reason="D:\\tmp\\real_hw_train_diag not present")
def test_visual_gates_catch_blank_staves_20():
    inv, _, b10 = _load_diag_maps()
    row = inv[b10[20]["page_id"]]
    g_nm = pr.check_not_blank_or_non_music(row["image"])
    assert not g_nm["passed"]
    assert "blank_staves" in g_nm["flags"]


@pytest.mark.skipif(not HAS_REAL_DATA, reason="D:\\tmp\\real_hw_train_diag not present")
@pytest.mark.parametrize("rank", [17, 22])
def test_visual_gates_catch_unsplit_double_spread_and_colorchecker(rank: int):
    inv, _, b10 = _load_diag_maps()
    row = inv[b10[rank]["page_id"]]
    g_sp = pr.check_no_unsplit_double_spread(row["image"])
    assert not g_sp["passed"]
    assert "unsplit_double_spread_gutter" in g_sp["flags"]
    assert "unsplit_spread_colorchecker" in g_sp["flags"]


@pytest.mark.skipif(not HAS_REAL_DATA, reason="D:\\tmp\\real_hw_train_diag not present")
@pytest.mark.parametrize("rank", [4, 6, 12])
def test_visual_gates_catch_wrong_topology(rank: int):
    inv, _, b10 = _load_diag_maps()
    row = inv[b10[rank]["page_id"]]
    g_topo = pr.check_staff_presence_and_topology(row["image"], bekerns=row["bekerns"])
    assert not g_topo["passed"]
    assert len(g_topo["flags"]) >= 1


@pytest.mark.skipif(not HAS_REAL_DATA, reason="D:\\tmp\\real_hw_train_diag not present")
def test_visual_gates_pass_clean_true_positive_real_hw_pages():
    inv, scores, b10 = _load_diag_maps()

    # 1. Genuine hard valid GOLD page #02 (Bach Toccata) MUST pass all visual gates
    bach_row = inv[b10[2]["page_id"]]
    bach_res = pr.evaluate_candidate_page(bach_row["image"], bekerns=bach_row["bekerns"])
    assert bach_res["passed"], f"#02 Bach Toccata failed: {bach_res['flags']}"

    # 2. Verified archival true positives (real_hw_archival, LCS > 0.98) MUST pass
    #    100% of double-spread and non-music visual gates
    arch_candidates = [
        inv[pid]
        for pid, sc in sorted(scores.items())
        if sc.get("tok_lcs", 0.0) > 0.98 and inv[pid].get("domain") == "real_hw_archival"
    ]
    step_a = max(1, len(arch_candidates) // 12)
    arch_sample = arch_candidates[::step_a][:12]
    assert len(arch_sample) == 12
    for row in arch_sample:
        g_sp = pr.check_no_unsplit_double_spread(row["image"])
        g_nm = pr.check_not_blank_or_non_music(row["image"])
        assert g_sp["passed"], f"Archival TP {row['page_id']} failed spread gate: {g_sp['flags']}"
        assert g_nm["passed"], f"Archival TP {row['page_id']} failed non-music gate: {g_nm['flags']}"

    # 3. Clean real_hw_pseudo pages (LCS > 0.98) pass full visual+topology gates at >= 90%
    #    (the remaining few are self-consistent pseudo spreads/topology mismatches)
    pseudo_candidates = [
        inv[pid]
        for pid, sc in sorted(scores.items())
        if sc.get("tok_lcs", 0.0) > 0.98 and inv[pid].get("domain") == "real_hw_pseudo"
    ]
    step_p = max(1, len(pseudo_candidates) // 20)
    pseudo_sample = pseudo_candidates[::step_p][:20]
    assert len(pseudo_sample) == 20

    n_pass = sum(
        1
        for row in pseudo_sample
        if pr.evaluate_candidate_page(row["image"], bekerns=row["bekerns"])["passed"]
    )
    assert n_pass >= 18, f"Expected >= 18/20 clean pseudo LCS>0.98 pages to pass, got {n_pass}/20"


@pytest.mark.skipif(not HAS_REAL_DATA, reason="D:\\tmp\\real_hw_train_diag not present")
def test_prune_outputs_integrity_and_improvement():
    clean_path = DIAG_DIR / "pruned_clean_real_hw.jsonl"
    blocklist_path = DIAG_DIR / "pruned_bad_real_hw_blocklist.json"
    report_path = DIAG_DIR / "prune_report.json"

    assert clean_path.is_file()
    assert blocklist_path.is_file()
    assert report_path.is_file()

    with clean_path.open("r", encoding="utf-8") as f:
        clean_rows = [json.loads(line) for line in f if line.strip()]
    blocklist = json.loads(blocklist_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["n_total"] == 854
    assert len(clean_rows) == report["n_kept"]
    assert blocklist["n_blocked"] == report["n_rejected"]
    assert report["n_kept"] + report["n_rejected"] == 854

    # All 28 eyeball-confirmed bad pages must be blocked
    blocked_ids = set(blocklist["blocked_page_ids"])
    for bad_pid in pr.EYEBALL_BAD_PAGE_TO_CLASS:
        assert bad_pid in blocked_ids, f"Eyeball bad page missing from blocklist: {bad_pid}"

    # #02 Bach Toccata (genuine hard GOLD page) must be KEPT
    _, _, b10 = _load_diag_maps()
    bach_pid = b10[2]["page_id"]
    clean_ids = {r["page_id"] for r in clean_rows}
    assert bach_pid in clean_ids
    assert bach_pid not in blocked_ids

    # After-prune metrics must strictly improve over before
    assert report["after"]["mean_tok_lcs"] > report["before"]["mean_tok_lcs"]
    assert report["after"]["p10_tok_lcs"] > report["before"]["p10_tok_lcs"]
    assert report["after"]["pct_above_0.80_lcs"] > report["before"]["pct_above_0.80_lcs"]
    assert report["after"]["pct_above_0.85_f1"] > report["before"]["pct_above_0.85_f1"]
    assert report["by_domain"]["real_hw_archival"]["n_rejected"] == 0

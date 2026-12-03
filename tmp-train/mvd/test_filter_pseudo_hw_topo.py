#!/usr/bin/env python3
"""Unit and regression tests for tmp-train/mvd/filter_pseudo_hw_topo.py (CPU-only)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np
from PIL import Image
import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import filter_pseudo_hw_topo as ftopo  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic manuscript image generator for deterministic CPU unit tests
# ---------------------------------------------------------------------------

def _render_synthetic_score(
    n_systems: int,
    staves_per_sys: int,
    *,
    width: int = 1000,
    staff_line_gap: int = 7,
    intra_gap: int = 44,
    inter_gap: int = 92,
    draw_left_bar: bool = True,
    draw_inner_bars: bool = True,
) -> Image.Image:
    """Render a clean synthetic grayscale score with exact (n_systems, staves_per_sys)."""
    staff_h = 4 * staff_line_gap
    margin_top = 80
    margin_bot = 80
    x_left = 100
    x_right = width - 100

    # Compute y_top for every staff
    staff_ys: List[Tuple[int, int]] = []
    sys_ranges: List[Tuple[int, int]] = []
    y = margin_top
    for _ in range(n_systems):
        s_top = y
        for s_idx in range(staves_per_sys):
            staff_ys.append((y, y + staff_h))
            y += staff_h
            if s_idx + 1 < staves_per_sys:
                y += intra_gap
        s_bot = staff_ys[-1][1]
        sys_ranges.append((s_top, s_bot))
        y += inter_gap

    height = y - inter_gap + margin_bot
    arr = np.full((height, width), 245, dtype=np.uint8)

    # Draw 5-line horizontal staves + vertical note stems/barlines inside each staff
    for y0, y1 in staff_ys:
        for li in range(5):
            ly = y0 + li * staff_line_gap
            arr[ly : ly + 2, x_left:x_right] = 30
        # Draw note stems & noteheads so v_density passes the blank-staff filter
        for nx in range(x_left + 70, x_right - 40, 45):
            arr[y0 + 3 : y1 - 2, nx : nx + 3] = 25
            arr[y0 + 10 : y0 + 18, nx - 4 : nx + 5] = 25

    # Draw connecting left-edge barline & inner measure barlines across multi-staff systems
    if staves_per_sys >= 2:
        for s_top, s_bot in sys_ranges:
            if draw_left_bar:
                arr[s_top : s_bot + 2, x_left : x_left + 4] = 20
            if draw_inner_bars:
                for bx in (
                    x_left + int(0.32 * (x_right - x_left)),
                    x_left + int(0.64 * (x_right - x_left)),
                    x_right - 3,
                ):
                    arr[s_top : s_bot + 2, bx : bx + 3] = 20
    else:
        # Single-staff measure barlines only inside each staff (never across gaps)
        for y0, y1 in staff_ys:
            for bx in (
                x_left + int(0.32 * (x_right - x_left)),
                x_left + int(0.64 * (x_right - x_left)),
                x_right - 3,
            ):
                arr[y0 : y1 + 2, bx : bx + 3] = 20

    return Image.fromarray(arr, mode="L")


# ---------------------------------------------------------------------------
# 1. Reference bekern topology extraction
# ---------------------------------------------------------------------------

def test_extract_ref_topology_inline_and_files(tmp_path: Path) -> None:
    s_piano = "clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 voice-1 quarter C 4 bar"
    s_mono = "clef-G-2 key-1 time-3-4 voice-1 half G 4 bar"
    s_fallback = "voice-1 quarter C 4 <staff> voice-2 quarter C 3 bar"

    # Inline texts
    r1 = ftopo.extract_ref_topology([s_piano, s_piano, s_piano, s_piano])
    assert r1["ref_sys"] == 4
    assert r1["ref_staves"] == 2
    assert r1["ref_total_staves"] == 8

    # Fallback <staff> separator without header clefs
    assert ftopo.count_staves_in_system_tokens(s_fallback.split()) == 2

    # File paths
    paths = []
    for i in range(6):
        p = tmp_path / f"sys_{i:02d}.txt"
        p.write_text(s_mono, encoding="utf-8")
        paths.append(str(p))
    r2 = ftopo.extract_ref_topology(paths)
    assert r2["ref_sys"] == 6
    assert r2["ref_staves"] == 1
    assert r2["ref_total_staves"] == 6


# ---------------------------------------------------------------------------
# 2. Gap periodicity analysis
# ---------------------------------------------------------------------------

def test_analyze_gap_periodicity_periodic_vs_uniform() -> None:
    # Periodic k=2 piano gaps (small intra, large inter)
    gaps_piano = [50, 87, 52, 87, 55, 81, 55, 84, 54]
    p2 = ftopo.analyze_gap_periodicity(gaps_piano, n_staves=10, k=2)
    assert p2["valid"] is True
    assert p2["supports_k"] is True
    assert p2["med_ratio"] > 1.5
    assert p2["local_peak_frac"] == 1.0

    # Uniform monophonic gaps (like beethoven_450022172_c055)
    gaps_mono = [66, 71, 73, 73, 68]
    pm2 = ftopo.analyze_gap_periodicity(gaps_mono, n_staves=6, k=2)
    assert pm2["valid"] is True
    assert pm2["supports_k"] is False

    # Short / invalid input
    p_bad = ftopo.analyze_gap_periodicity([50], n_staves=2, k=2)
    assert p_bad["valid"] is False
    assert p_bad["supports_k"] is False


# ---------------------------------------------------------------------------
# 3. Synthetic visual detector & gate tests
# ---------------------------------------------------------------------------

def test_synthetic_piano_4x2_passes_4x2_and_catches_2x4() -> None:
    im = _render_synthetic_score(n_systems=4, staves_per_sys=2, intra_gap=40, inter_gap=88)
    vis1 = ftopo.estimate_visual_topology(im)
    vis2 = ftopo.estimate_visual_topology(im)
    assert vis1 == vis2  # Strictly deterministic
    assert vis1["visual_total_staves"] == 8
    assert vis1["visual_staves_per_sys"] == 2
    assert vis1["visual_sys_count"] == 4

    # Matches 4x2 GT -> PASS
    g_ok = ftopo.evaluate_topology_gate(vis1, ref_sys=4, ref_staves=2)
    assert g_ok["passed"] is True
    assert g_ok["flags"] == []

    # Poisoned 2x4 GT (like D-B_464000352_c024) -> FAIL
    g_bad = ftopo.evaluate_topology_gate(vis1, ref_sys=2, ref_staves=4)
    assert g_bad["passed"] is False
    assert "confident_grouping_mismatch" in g_bad["flags"]


def test_synthetic_monophonic_6x1_and_9x1_catch_multistaff_poison() -> None:
    # 6x1 monophonic page (like beethoven_450022172_c055)
    im6 = _render_synthetic_score(n_systems=6, staves_per_sys=1, inter_gap=70)
    vis6 = ftopo.estimate_visual_topology(im6)
    assert vis6["visual_total_staves"] == 6
    assert vis6["visual_staves_per_sys"] == 1
    assert vis6["visual_sys_count"] == 6

    assert ftopo.evaluate_topology_gate(vis6, ref_sys=6, ref_staves=1)["passed"] is True
    g_bad6 = ftopo.evaluate_topology_gate(vis6, ref_sys=4, ref_staves=2)
    assert g_bad6["passed"] is False
    assert "monophonic_labeled_multistaff" in g_bad6["flags"]

    # 9x1 monophonic tunebook (like IRothBook_201408_c041)
    im9 = _render_synthetic_score(n_systems=9, staves_per_sys=1, inter_gap=68)
    vis9 = ftopo.estimate_visual_topology(im9)
    assert vis9["visual_total_staves"] == 9
    assert vis9["visual_staves_per_sys"] == 1
    assert vis9["visual_sys_count"] == 9

    assert ftopo.evaluate_topology_gate(vis9, ref_sys=9, ref_staves=1)["passed"] is True
    g_bad9 = ftopo.evaluate_topology_gate(vis9, ref_sys=2, ref_staves=5)
    assert g_bad9["passed"] is False
    assert "monophonic_labeled_multistaff" in g_bad9["flags"]


def test_blank_image_and_total_staves_tolerance() -> None:
    blank = Image.fromarray(np.full((600, 800), 250, dtype=np.uint8), mode="L")
    vis_blank = ftopo.estimate_visual_topology(blank)
    assert vis_blank["visual_total_staves"] == 0
    g_blank = ftopo.evaluate_topology_gate(vis_blank, ref_sys=4, ref_staves=2)
    assert g_blank["passed"] is False
    assert "no_visual_staves" in g_blank["flags"]

    # Boundary tolerance check: diff=2 on ref_total=10 (tol=2.5) -> PASS; diff=4 -> FAIL
    mock_vis = {
        "visual_total_staves": 12,
        "visual_staves_per_sys": 2,
        "visual_sys_count": 6,
        "system_staff_counts": [2, 2, 2, 2, 2, 2],
        "all_systems_uniform": True,
        "inter_gaps": [40, 85, 40, 85, 40, 85, 40, 85, 40, 85, 40],
        "gap_cv": 0.35,
        "left_conn_frac": 1.0,
        "reason": "ok",
    }
    assert ftopo.evaluate_topology_gate(mock_vis, ref_sys=5, ref_staves=2)["passed"] is True

    mock_vis_far = dict(mock_vis, visual_total_staves=14, visual_sys_count=7, system_staff_counts=[2] * 7)
    g_far = ftopo.evaluate_topology_gate(mock_vis_far, ref_sys=5, ref_staves=2)
    assert g_far["passed"] is False
    assert "total_staves_mismatch" in g_far["flags"]


# ---------------------------------------------------------------------------
# 4. Summary & correlation math
# ---------------------------------------------------------------------------

def test_summarize_audit_results_correlations() -> None:
    results = [
        {"page_id": "p1", "manifest_group": "g1", "passed": True, "flags": []},
        {"page_id": "p2", "manifest_group": "g1", "passed": True, "flags": []},
        {"page_id": "p3", "manifest_group": "g1", "passed": True, "flags": []},
        {"page_id": "p4", "manifest_group": "g1", "passed": False, "flags": ["monophonic_labeled_multistaff"]},
        {"page_id": "p5", "manifest_group": "g1", "passed": False, "flags": ["confident_grouping_mismatch"]},
    ]
    scores = {
        "p1": {"tok_lcs": 0.99},
        "p2": {"tok_lcs": 0.985},
        "p3": {"tok_lcs": 0.95},
        "p4": {"tok_lcs": 0.12},
        "p5": {"tok_lcs": 0.10},
    }
    s = ftopo.summarize_audit_results(results, scores)
    ov = s["overall"]
    assert ov["n_total"] == 5
    assert ov["n_pass"] == 3
    assert ov["n_fail"] == 2
    assert ov["high_lcs_gt98_pass"] == 2
    assert ov["high_lcs_gt98_total"] == 2
    assert ov["low_lcs_lt30_caught"] == 2
    assert ov["pearson_r_pass_vs_tok_lcs"] > 0.95
    assert ov["spearman_rho_pass_vs_tok_lcs"] > 0.80


# ---------------------------------------------------------------------------
# 5. Real-data regression: 3 eyeballed poisoned pages + top clean LCS>0.98 pages
# ---------------------------------------------------------------------------

_INV_PATH = Path(ftopo.DEFAULT_INVENTORY)
_SCORES_PATH = Path(ftopo.DEFAULT_SCORES)


@pytest.mark.skipif(
    not (_INV_PATH.exists() and _SCORES_PATH.exists()),
    reason="Local real_hw_train_diag inventory/scores not present",
)
def test_real_data_catches_3_poisoned_and_passes_clean_pages() -> None:
    inv_by_id = {}
    with _INV_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            inv_by_id[row["page_id"]] = row

    # All 3 eyeballed poisoned pages MUST fail
    poisoned_ids = [
        "gold_dp_wave4_t4__D-B_464000352_c024",
        "gold_dp_wave4_t4__digitale-sammlungen_beethoven_450022172_c055",
        "gold_dp_wave4_t4__inte_IRothBook_201408_c041",
    ]
    for pid in poisoned_ids:
        row = inv_by_id[pid]
        assert Path(row["image"]).exists(), f"Missing image {row['image']}"
        res = ftopo.check_inventory_row(row)
        assert res["passed"] is False, f"Expected poisoned page {pid} to FAIL, got {res}"

    # Sample of top LCS > 0.98 clean wave4 pages MUST pass
    clean_ids = [
        "gold_dp_wave4_t4__page_014",
        "gold_dp_wave4_t4__polona_MTEzMzI1OTMw_c0010",
        "gold_dp_wave4_t4__polona_OTc1NDU5MTM_c0024",
        "gold_dp_wave4_t4__ia20c_b104820913_p0025",
        "gold_dp_wave4_t4__usa_b104820913_c178",
        "gold_dp_wave4_t4__inte_Tenor1_c035",
        "gold_dp_wave4_t4__pl-wumfc--r254--001_paderewski-ignacy-jan--tobie_p001",
        "gold_dp_wave4_t4__polona_ODI1NDAxMDA_c0002",
    ]
    for pid in clean_ids:
        row = inv_by_id[pid]
        res = ftopo.check_inventory_row(row)
        assert res["passed"] is True, f"Expected clean page {pid} to PASS, got {res}"

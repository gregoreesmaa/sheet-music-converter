#!/usr/bin/env python3
"""Unit tests for EXP-U08 Phase-0 SA-AbS Staff-Relative Semantic Rasterizer + 1D-DTW Verifier."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sa_abs_verifier as sav


def _make_synthetic_score_image(tmp_path: Path, n_systems: int = 2) -> Path:
    """Create a clean synthetic white page with `n_systems` dark horizontal bands & vertical bars."""
    h, w = 600, 800
    arr = np.full((h, w), 245, dtype=np.uint8)
    band_h = 80
    gap = (h - 120 - n_systems * band_h) // max(1, n_systems)
    for s in range(n_systems):
        y0 = 60 + s * (band_h + gap)
        # 5 horizontal staff lines
        for ln in range(5):
            yy = y0 + 16 + ln * 12
            arr[yy : yy + 2, 60:740] = 30
        # 4 vertical barlines
        for bx in (200, 380, 560, 735):
            arr[y0 + 16 : y0 + 66, bx : bx + 3] = 20
        # Notehead blobs along middle/upper staff
        for nx in range(100, 720, 45):
            ny = y0 + 28 + ((nx // 45) % 3) * 10
            arr[ny : ny + 8, nx : nx + 10] = 15
    p = tmp_path / f"synth_{n_systems}sys.png"
    Image.fromarray(arr, mode="L").save(p)
    return p


def test_sauvola_binarize_and_band_extraction(tmp_path: Path):
    img_p = _make_synthetic_score_image(tmp_path, n_systems=2)
    prof = sav.extract_page_image_profile(img_p, max_width=800, sauvola_window=25, target_cols=48)
    assert prof.width == 800 and prof.height == 600
    assert len(prof.systems) == 2
    assert prof.total_ink_mass > 0.0
    for sys_p in prof.systems:
        assert sys_p.features.shape == (48, sav.N_CHANNELS)
        assert sys_p.bar_peaks >= 2


def test_clef_anchor_and_vertical_pitch_ordering():
    # Treble clef: high note (F5, staff_step=8) must land in a LOWER bin index (closer to top)
    # than low note (E4, staff_step=0), matching top-to-bottom image coordinates.
    hi_sys = sav.rasterize_bekern_systems("clef-G-2 quarter F 5 quarter F 5 bar", target_cols=24)[0]
    lo_sys = sav.rasterize_bekern_systems("clef-G-2 quarter E 4 quarter E 4 bar", target_cols=24)[0]
    hi_centroid = float(np.average(np.arange(sav.N_PITCH_BINS), weights=hi_sys.features[:, :sav.N_PITCH_BINS].sum(axis=0) + 1e-8))
    lo_centroid = float(np.average(np.arange(sav.N_PITCH_BINS), weights=lo_sys.features[:, :sav.N_PITCH_BINS].sum(axis=0) + 1e-8))
    assert hi_centroid < lo_centroid, f"Expected high pitch closer to top (bin 0), got hi={hi_centroid} vs lo={lo_centroid}"


def test_multistaff_vertical_stacking_and_system_splitting():
    bk = (
        "<schema:full> clef-G-2 quarter C 5 quarter D 5 bar "
        "<staff> clef-F-4 quarter C 3 quarter G 2 bar "
        "<sys> clef-G-2 eighth E 5 eighth F 5 bar "
        "<staff> clef-F-4 half C 3 bar"
    )
    systems = sav.rasterize_bekern_systems(bk, target_cols=32)
    assert len(systems) == 2
    assert systems[0].n_staves == 2
    assert systems[0].n_notes == 4
    assert systems[1].n_staves == 2
    assert systems[1].n_notes == 3
    assert systems[0].features.shape == (32, sav.N_CHANNELS)
    # Beamed eighth notes in system 2 must produce non-zero beam channel (ch 10)
    assert float(systems[1].features[:, 10].max()) > 0.0


def test_dtw_identity_vs_mismatch_and_scoring(tmp_path: Path):
    img_p = _make_synthetic_score_image(tmp_path, n_systems=2)
    prof = sav.extract_page_image_profile(img_p, target_cols=48)

    # Identical feature sequence -> DTW similarity near 1.0
    f0 = prof.systems[0].features
    assert sav.sakoe_chiba_dtw_cosine(f0, f0) > 0.99

    # 2-system rollout should outscore a 1-system collapsed rollout and an empty rollout
    good_bk = (
        "clef-G-2 quarter C 5 quarter D 5 quarter E 5 bar quarter F 5 quarter G 5 bar "
        "<sys> clef-G-2 quarter A 4 quarter B 4 quarter C 5 bar quarter D 5 quarter E 5 bar"
    )
    half_bk = "clef-G-2 quarter C 5 quarter D 5 bar"
    empty_bk = ""

    r_good = sav.score_bekern_against_profile(good_bk, prof)
    r_half = sav.score_bekern_against_profile(half_bk, prof)
    r_empty = sav.score_bekern_against_profile(empty_bk, prof)

    assert r_empty.score == 0.0
    assert r_good.sys_parity == 1.0
    assert r_half.sys_parity == 0.5
    assert r_good.score > r_half.score > r_empty.score
    assert r_good.total_ms < 20.0  # comfortably fast on CPU

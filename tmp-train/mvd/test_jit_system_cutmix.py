#!/usr/bin/env python3
"""Unit tests for System-Level CutMix & Intra-Page Heterogeneity (G4: jit_system_cutmix.py)."""
from __future__ import annotations

from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw
import pytest

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import jit_system_cutmix as jsc  # noqa: E402


def _make_synthetic_page(
    n_systems: int = 4,
    width: int = 800,
    height: int = 1200,
    sp_raw: float = 12.0,
    staves_per_sys: int = 1,
    notes_per_sys: int = 6,
    with_schema: bool = True,
    prose_boxes: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Build a synthetic page with crisp dark staff systems at known vertical bands."""
    img = Image.new("RGB", (width, height), (252, 252, 250))
    draw = ImageDraw.Draw(img)

    top_margin = 80
    bot_margin = 80
    usable_h = height - top_margin - bot_margin
    slot_h = usable_h // n_systems
    sys_h = max(36, int(slot_h * 0.45))

    y_ranges: List[Tuple[int, int]] = []
    bekerns: List[str] = []

    for i in range(n_systems):
        y0 = top_margin + i * slot_h + (slot_h - sys_h) // 4
        y1 = y0 + sys_h
        y_ranges.append((y0, y1))

        # Draw 5 horizontal staff lines + vertical note stems for strong ink signal
        for line_idx in range(5):
            ly = y0 + int(round(line_idx * (sys_h - 4) / 4))
            draw.line([(60, ly), (width - 60, ly)], fill=(20, 20, 20), width=2)
        for nx in range(100, width - 80, 90):
            draw.ellipse([nx - 6, y0 + 8, nx + 6, y0 + 18], fill=(15, 15, 15))
            draw.line([(nx + 6, y0 + 12), (nx + 6, y1 - 4)], fill=(15, 15, 15), width=2)

        body = " ".join(f"C4 quarter" for _ in range(notes_per_sys))
        if staves_per_sys == 2:
            sys_str = f"clef-G-2 key0 time-4-4 {body} bar <staff> clef-F-4 key0 time-4-4 {body} bar"
        else:
            sys_str = f"clef-G-2 key0 time-4-4 {body} bar"
        if with_schema and i == 0:
            sys_str = f"<schema:full> {sys_str}"
        bekerns.append(sys_str)

    return {
        "img": img,
        "bekerns": bekerns,
        "bekern": " <sys> ".join(bekerns),
        "prose_gt_boxes": prose_boxes if prose_boxes is not None else [],
        "system_y_ranges": y_ranges,
        "sp_raw": sp_raw,
    }


def test_cutmix_zero_schema_dupes_and_system_count_parity() -> None:
    page_a = _make_synthetic_page(n_systems=4, staves_per_sys=1, notes_per_sys=4)
    page_b = _make_synthetic_page(n_systems=4, staves_per_sys=2, notes_per_sys=12)

    out = jsc.apply_system_cutmix(
        page_a,
        page_b,
        random.Random(42),
        max_tokens=3950,
        k=2,
        m=2,
        p_mixed_scale=0.0,
        p_ink_nonstationary=0.0,
    )
    assert out is not None
    bekerns = out["bekerns"]
    assert len(bekerns) == 4

    # <schema:full> appears ONLY on bekerns[0], 0 duplicates anywhere
    assert bekerns[0].startswith("<schema:full> ")
    assert bekerns[0].split().count("<schema:full>") == 1
    for s in bekerns[1:]:
        assert "<schema:full>" not in s
    assert out["bekern"].split().count("<schema:full>") == 1

    # Visual system count detected on stitched image == len(bekerns)
    detected_bands = jsc._detect_system_y_ranges(out["img"], len(bekerns))
    assert len(detected_bands) == len(bekerns) == 4
    assert len(out["system_y_ranges"]) == len(bekerns)

    # intra_page_v6 schema & values
    ipv6 = out["intra_page_v6"]
    assert ipv6["is_system_cutmix"] is True
    assert ipv6["min_sp_raw"] >= 6.5
    assert ipv6["min_staves"] == 1
    assert ipv6["max_staves"] == 2
    assert ipv6["tok_per_sys_ratio"] >= 2.5
    assert ipv6["residual_contrast_min"] >= 0.08


def test_prose_gt_boxes_cocrop_shift_and_drop() -> None:
    # Page A: title at top (y in [0.02, 0.06] -> KEPT), footer at bottom (y in [0.92, 0.97] -> DROPPED)
    boxes_a = [
        {"cls": "title", "bbox": [0.30, 0.02, 0.70, 0.06], "orientation_deg": 0},
        {"cls": "copyright_footer", "bbox": [0.20, 0.92, 0.80, 0.97], "orientation_deg": 0},
    ]
    # Page B: title at top (y in [0.02, 0.06] -> DROPPED), footer at bottom (y in [0.92, 0.97] -> KEPT & SHIFTED)
    boxes_b = [
        {"cls": "title", "bbox": [0.25, 0.02, 0.75, 0.06], "orientation_deg": 0},
        {"cls": "copyright_footer", "bbox": [0.15, 0.92, 0.85, 0.97], "orientation_deg": 0},
    ]
    page_a = _make_synthetic_page(n_systems=4, height=1200, prose_boxes=boxes_a)
    page_b = _make_synthetic_page(n_systems=4, height=1200, prose_boxes=boxes_b)

    out = jsc.apply_system_cutmix(
        page_a,
        page_b,
        random.Random(7),
        k=2,
        m=2,
        p_mixed_scale=0.0,
        p_ink_nonstationary=0.0,
    )
    assert out is not None
    kept = out["prose_gt_boxes"]
    assert len(kept) == 2

    kept_by_cls = {b["cls"]: b for b in kept}
    assert "title" in kept_by_cls
    assert "copyright_footer" in kept_by_cls

    # Title must remain near top of stitched page; footer must remain near bottom
    t_box = kept_by_cls["title"]["bbox"]
    f_box = kept_by_cls["copyright_footer"]["bbox"]
    assert 0.0 <= t_box[1] < t_box[3] < 0.25
    assert 0.75 < f_box[1] < f_box[3] <= 1.0
    # X coords preserved for identical-width unscaled pages
    assert pytest.approx(t_box[0], abs=1e-3) == 0.30
    assert pytest.approx(f_box[0], abs=1e-3) == 0.15


def test_mixed_staff_scale_and_min_sp_raw_guard() -> None:
    # Case 1: Plenty of headroom (sp_raw=14.0) -> 0.70x downscale allowed
    page_a = _make_synthetic_page(n_systems=3, sp_raw=14.0)
    page_b = _make_synthetic_page(n_systems=3, sp_raw=14.0)
    out = jsc.apply_system_cutmix(
        page_a,
        page_b,
        random.Random(10),
        k=2,
        m=1,
        mixed_scale_factor=0.70,
        p_ink_nonstationary=0.0,
    )
    assert out is not None
    ipv6 = out["intra_page_v6"]
    assert 0.60 <= ipv6["scale_ratio_min"] <= 0.80
    assert ipv6["min_sp_raw"] >= 6.5

    # Case 2: Tight sp_raw=7.0 -> requesting 0.60x MUST NOT drop min_sp_raw below 6.5
    page_c = _make_synthetic_page(n_systems=3, sp_raw=7.0)
    page_d = _make_synthetic_page(n_systems=3, sp_raw=7.0)
    out_guarded = jsc.apply_system_cutmix(
        page_c,
        page_d,
        random.Random(11),
        k=2,
        m=1,
        mixed_scale_factor=0.60,
        p_ink_nonstationary=0.0,
    )
    assert out_guarded is not None
    assert out_guarded["intra_page_v6"]["min_sp_raw"] >= 6.5

    # Case 3: Sub-guard donor (sp_raw=5.0) -> upscaled to enforce min_sp_raw >= 6.5
    page_e = _make_synthetic_page(n_systems=3, sp_raw=5.0)
    page_f = _make_synthetic_page(n_systems=3, sp_raw=10.0)
    out_upscaled = jsc.apply_system_cutmix(
        page_e,
        page_f,
        random.Random(12),
        k=1,
        m=2,
        p_mixed_scale=0.0,
        p_ink_nonstationary=0.0,
    )
    assert out_upscaled is not None
    assert out_upscaled["intra_page_v6"]["min_sp_raw"] >= 6.5


def test_ink_nonstationarity_and_residual_contrast_guard() -> None:
    page_a = _make_synthetic_page(n_systems=3, sp_raw=12.0)
    page_b = _make_synthetic_page(n_systems=3, sp_raw=12.0)

    rng = random.Random(101)
    nonstat_count = 0
    n_trials = 40
    for _ in range(n_trials):
        out = jsc.apply_system_cutmix(
            page_a,
            page_b,
            rng,
            p_mixed_scale=0.35,
            p_ink_nonstationary=0.35,
        )
        assert out is not None
        ipv6 = out["intra_page_v6"]
        assert ipv6["min_sp_raw"] >= 6.5
        assert ipv6["residual_contrast_min"] >= 0.08
        if ipv6["ink_nonstationary"]:
            nonstat_count += 1

    # >= 10% non-stationary rate
    assert nonstat_count / n_trials >= 0.10


def test_token_budget_enforced_under_3950() -> None:
    # Each system has ~1200 tokens; 4+4 would be ~9600 > 3950
    page_a = _make_synthetic_page(n_systems=4, notes_per_sys=600)
    page_b = _make_synthetic_page(n_systems=4, notes_per_sys=600)

    out = jsc.apply_system_cutmix(
        page_a,
        page_b,
        random.Random(55),
        max_tokens=3950,
        k=3,
        m=3,
        p_mixed_scale=0.0,
        p_ink_nonstationary=0.0,
    )
    assert out is not None
    assert out["meta"]["token_count"] <= 3950
    assert len(out["bekerns"]) == len(out["system_y_ranges"])

    # If even (1, 1) exceeds max_tokens, returns None cleanly
    out_none = jsc.apply_system_cutmix(
        page_a,
        page_b,
        random.Random(55),
        max_tokens=50,
        k=1,
        m=1,
    )
    assert out_none is None

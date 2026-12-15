#!/usr/bin/env python3
"""Unit tests for jit_svg_morph.py (G7/E9/V2) with real resvg_py rasterization."""
from __future__ import annotations

import io
import random
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import pytest
import resvg_py  # type: ignore
import verovio  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))

import jit_svg_morph as jm  # noqa: E402


def _render_hollow_and_ledger_svg() -> str:
    """Render a Verovio SVG containing whole (E0A2), half (E0A3), quarter (E0A4) & ledger lines."""
    tk = verovio.toolkit()
    tk.setOptions({
        "pageWidth": 2100,
        "pageHeight": 1400,
        "scale": 40,
        "breaks": "none",
    })
    mei = """<?xml version="1.0" encoding="UTF-8"?>
<mei xmlns="http://www.music-encoding.org/ns/mei">
  <music><body><mdiv><score>
    <scoreDef><staffGrp><staffDef n="1" lines="5" clef.shape="G" clef.line="2" meter.count="4" meter.unit="4"/></staffGrp></scoreDef>
    <section>
      <measure n="1"><staff n="1"><layer n="1">
        <note dur="2" oct="4" pname="c"/>
        <note dur="2" oct="6" pname="c"/>
      </layer></staff></measure>
      <measure n="2"><staff n="1"><layer n="1">
        <note dur="1" oct="5" pname="c"/>
      </layer></staff></measure>
      <measure n="3"><staff n="1"><layer n="1">
        <note dur="4" oct="4" pname="e"/>
        <note dur="4" oct="4" pname="g"/>
        <note dur="4" oct="5" pname="e"/>
        <note dur="4" oct="5" pname="g"/>
      </layer></staff></measure>
    </section>
  </score></mdiv></body></music>
</mei>"""
    tk.loadData(mei)
    return tk.renderToSVG(1)


def _rasterize_rgb(svg_str: str, width: int = 800) -> np.ndarray:
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_str, width=width)
    rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.split()[3])
    return np.asarray(bg, dtype=np.float32) / 255.0


@pytest.fixture(scope="module")
def sample_svg() -> str:
    return _render_hollow_and_ledger_svg()


def test_e9_g7_6d_smufl_morph_and_p0_hollow_counter_guard(sample_svg: str) -> None:
    for mode in ("page_coherent", "class_decoupled"):
        rng = random.Random(501 if mode == "page_coherent" else 502)
        svg_out, sym = jm.morph_smufl_defs_svg(sample_svg, rng, force_coherence_mode=mode)

        assert sym["coherence_mode"] == mode
        assert sym["morphed_glyphs"] >= 3
        assert 0.65 <= sym["bezier_handle_scale"] <= 1.40
        assert 0.84 <= sym["notehead_height_sp"] <= 1.16
        assert sym["pitch_anchor_drift_sp"] <= 1e-4
        assert sym["p0_hollow_counter_ok"] is True
        assert sym["hollow_counter_luminance_min"] is not None
        assert sym["hollow_counter_luminance_min"] >= 0.18

        rgb = _rasterize_rgb(svg_out, width=700)
        assert rgb.shape[1] == 700
        assert float((rgb.mean(axis=2) < 0.85).mean()) > 0.002


def test_e9_p0_hollow_counter_auto_fallback_on_collapsed_counter(sample_svg: str) -> None:
    """Adversarially shrink inner_counter_scale to 0.02 so the hollow counter collapses -> must auto-fallback."""
    rng = random.Random(777)
    _svg_out, sym = jm.morph_smufl_defs_svg(
        sample_svg,
        rng,
        force_coherence_mode="page_coherent",
        override_params={
            "inner_counter_scale": 0.02,
            "nib_strength": 0.0,
        },
    )
    assert sym["hollow_counter_fallbacks"] >= 1
    assert sym["p0_hollow_counter_ok"] is True
    assert sym["hollow_counter_luminance_min"] is not None
    assert sym["hollow_counter_luminance_min"] >= 0.18


def test_e9_p0_hollow_counter_ok_true_after_fallback_for_narrow_orig_font() -> None:
    """Regression: Gootville E0A2 has orig_lum ~0.1788 < 0.18; after clean fallback p0_hollow_counter_ok must be True."""
    tk = verovio.toolkit()
    tk.setOptions({"font": "Gootville", "footer": "none", "pageWidth": 2100, "pageHeight": 1400, "scale": 40})
    mei = """<?xml version="1.0" encoding="UTF-8"?>
<mei xmlns="http://www.music-encoding.org/ns/mei">
  <music><body><mdiv><score>
    <scoreDef><staffGrp><staffDef n="1" lines="5" clef.shape="G" clef.line="2" meter.count="4" meter.unit="4"/></staffGrp></scoreDef>
    <section>
      <measure n="1"><staff n="1"><layer n="1"><note dur="1" oct="5" pname="c"/></layer></staff></measure>
      <measure n="2"><staff n="1"><layer n="1"><note dur="2" oct="4" pname="e"/><note dur="2" oct="4" pname="g"/></layer></staff></measure>
    </section>
  </score></mdiv></body></music>
</mei>"""
    tk.loadData(mei)
    goot_svg = tk.renderToSVG(1)

    svg_out, sym = jm.morph_smufl_defs_svg(
        goot_svg,
        random.Random(888),
        force_coherence_mode="page_coherent",
        override_params={"inner_counter_scale": 0.02, "nib_strength": 0.0},
    )
    assert sym["hollow_counter_fallbacks"] >= 1
    assert sym["p0_hollow_counter_ok"] is True
    assert sym["hollow_counter_luminance_min"] is not None
    # Must reflect the kept original unmorphed glyph (~0.1788), never the collapsed morphed glyph (~0.01)
    assert sym["hollow_counter_luminance_min"] >= 0.15
    assert "<svg" in svg_out


def test_v2_g7_ghosted_staff_p0_guard_and_mutual_exclusion(sample_svg: str) -> None:
    for seed in range(6):
        rng = random.Random(600 + seed)
        svg_out, phys = jm.perturb_staff_symbol_decoupling_svg(
            sample_svg,
            rng,
            force_staff_mode="ghosted",
        )
        assert phys["ghosted_staff"] is True
        assert phys["ghosted_contrast"] is not None
        assert 0.22 <= phys["ghosted_contrast"] <= 0.38
        # [P0] >= 3 of L1-L5 staff lines have >= 10% contrast
        assert phys["visible_staff_lines_min"] >= 3
        # Strictly mutually exclusive with broken_staff and non_uniform_gaps
        assert phys["broken_staff"] is False
        assert phys["non_uniform_gaps"] is False
        assert phys["double_transfer"] is False

        # Verify no stroke-dasharray leaked onto ghosted staff lines
        root = ET.fromstring(svg_out)
        for el in root.iter():
            if el.tag.endswith("g") and "staff" in el.attrib.get("class", "").split():
                for ch in el:
                    if ch.tag.endswith("path") and "stroke-opacity" in ch.attrib:
                        assert "stroke-dasharray" not in ch.attrib

    rgb = _rasterize_rgb(svg_out, width=800)
    # Ghosted staves are faint (light gray) while noteheads remain dark black
    luma = rgb.mean(axis=2)
    assert float((luma < 0.25).mean()) > 0.001  # crisp dark noteheads present
    assert float(((luma >= 0.70) & (luma <= 0.94)).mean()) > 0.0005  # ghosted gray staff lines visible


def test_v2_g7_all_staff_symbol_decoupling_modes(sample_svg: str) -> None:
    for idx, mode in enumerate(
        ("chromatic", "dichromatic", "heavy_staff_faint_notation", "tapered_wavy", "non_uniform_gaps")
    ):
        rng = random.Random(800 + idx)
        svg_out, phys = jm.perturb_staff_symbol_decoupling_svg(
            sample_svg,
            rng,
            force_staff_mode=mode,
            force_staff_on_top=(idx == 0),
            force_opaque_hollow=(idx == 1),
            force_usm_halo=(idx == 2),
        )
        assert phys["staff_mode"] == mode
        assert phys["ghosted_staff"] is False
        assert 0.45 <= phys["ledger_width_mult"] <= 2.60
        if mode == "heavy_staff_faint_notation":
            assert 0.28 <= phys["notation_contrast"] <= 0.65
        elif mode == "non_uniform_gaps":
            assert phys["non_uniform_gaps"] is True
            assert 0.08 <= phys["gap_jitter_frac"] <= 0.14
        elif mode in ("chromatic", "dichromatic"):
            assert phys["staff_color"] is not None

        if idx == 0:
            assert phys["staff_on_top"] is True
        elif idx == 1:
            assert phys["opaque_hollow_counter"] is True
            assert phys["n_hollow_underlays"] >= 1
        elif idx == 2:
            assert phys["usm_white_halo"] is True
            assert phys["n_usm_halos"] >= 1

        rgb = _rasterize_rgb(svg_out, width=700)
        assert rgb.shape[1] == 700
        if mode in ("chromatic", "dichromatic"):
            # Chromatic staves have non-zero color channel divergence (max - min RGB > 0.08)
            chroma = rgb.max(axis=2) - rgb.min(axis=2)
            assert float((chroma > 0.08).mean()) > 0.0002

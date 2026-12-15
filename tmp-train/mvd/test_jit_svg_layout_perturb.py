#!/usr/bin/env python3
"""Unit tests for jit_svg_layout_perturb.py (G2/G3/G5/M2-M10) with real resvg_py rasterization."""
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

import jit_svg_layout_perturb as lp  # noqa: E402


def _render_rich_verovio_svg() -> str:
    """Render a rich multi-measure Verovio SVG containing G2/G3/G5/M2-M10 elements."""
    tk = verovio.toolkit()
    tk.setOptions({
        "pageWidth": 2100,
        "pageHeight": 2970,
        "scale": 40,
        "breaks": "none",
    })
    mei = """<?xml version="1.0" encoding="UTF-8"?>
<mei xmlns="http://www.music-encoding.org/ns/mei">
  <music><body><mdiv><score>
    <scoreDef><staffGrp><staffDef n="1" lines="5" clef.shape="G" clef.line="2" meter.count="4" meter.unit="4"/></staffGrp></scoreDef>
    <section>
      <measure n="1">
        <staff n="1"><layer n="1">
          <beam>
            <note xml:id="n1" dur="8" oct="4" pname="c" accid="s">
              <verse n="1"><syl>La</syl></verse>
              <verse n="2"><syl>Do</syl></verse>
            </note>
            <note xml:id="n2" dur="8" oct="4" pname="e">
              <verse n="1"><syl>la</syl></verse>
              <verse n="2"><syl>mi</syl></verse>
            </note>
            <note xml:id="n3" dur="8" oct="4" pname="g" accid="x"/>
            <note xml:id="n4" dur="8" oct="5" pname="c"/>
          </beam>
          <note xml:id="n5" dur="2" oct="5" pname="e"/>
        </layer></staff>
        <slur startid="#n1" endid="#n4"/>
        <dynam staff="1" tstamp="1">cresc.</dynam>
        <fermata startid="#n5" place="below"/>
        <trill startid="#n5"/>
        <harm staff="1" tstamp="1">Cmaj7</harm>
        <harm staff="1" tstamp="3">Dm7</harm>
        <fb staff="1" tstamp="1"><f>6</f></fb>
        <dir staff="1" tstamp="1">D.S. al Coda</dir>
      </measure>
      <measure n="2">
        <staff n="1"><layer n="1">
          <chord xml:id="ch1" dur="2">
            <note oct="4" pname="c"/>
            <note oct="4" pname="e"/>
            <note oct="4" pname="g"/>
          </chord>
          <note xml:id="n6" dur="2" oct="4" pname="f" accid="s" accid.ges="s"/>
        </layer></staff>
        <arpeg plist="#ch1"/>
        <pedal staff="1" tstamp="1" dir="down" form="line"/>
        <pedal staff="1" tstamp="4" dir="up"/>
      </measure>
      <measure n="3">
        <staff n="1"><layer n="1">
          <mRest/>
        </layer></staff>
      </measure>
      <ending n="1">
        <measure n="4">
          <staff n="1"><layer n="1">
            <note xml:id="n7" dur="2" oct="4" pname="a"/>
            <note xml:id="n8" dur="2" oct="4" pname="b"/>
          </layer></staff>
        </measure>
      </ending>
    </section>
  </score></mdiv></body></music>
</mei>"""
    tk.loadData(mei)
    return tk.renderToSVG(1)


def _rasterize_svg_luma(svg_str: str, width: int = 800) -> np.ndarray:
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_str, width=width)
    rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.split()[3])
    return np.asarray(bg.convert("L"), dtype=np.float32) / 255.0


@pytest.fixture(scope="module")
def rich_svg() -> str:
    return _render_rich_verovio_svg()


def test_g2_spatial_rhythm_warp_and_p0_guards(rich_svg: str) -> None:
    prose_boxes = [
        {"cls": "prose_paragraph", "x0": 0.10, "y0": 0.05, "x1": 0.45, "y1": 0.12, "orientation_deg": 0.0},
        {"cls": "footnote", "x0": 0.10, "y0": 0.88, "x1": 0.60, "y1": 0.94, "orientation_deg": 0.0},
    ]
    for seed in range(8):
        rng = random.Random(100 + seed)
        svg_out, spatial = lp.perturb_spatial_rhythm_svg(rich_svg, rng, prose_gt_boxes=prose_boxes)

        assert spatial["onset_inversions"] == 0
        assert spatial["min_onset_gap_sp"] >= 0.90
        assert spatial["warp_amplitude"] <= 0.35
        assert spatial["n_measures_warped"] >= 2
        if not spatial["warp_clamped"]:
            assert spatial["bar_w_cv"] >= 0.15

        # Verify prose_gt_boxes exact co-transform (valid monotonic normalized boxes preserved)
        out_boxes = spatial["prose_gt_boxes"]
        assert out_boxes is not None and len(out_boxes) == 2
        for ob in out_boxes:
            assert 0.0 <= ob["x0"] < ob["x1"] <= 1.0
            assert 0.0 <= ob["y0"] < ob["y1"] <= 1.0

    # Real resvg_py rasterization check
    arr = _rasterize_svg_luma(svg_out, width=700)
    assert arr.shape[0] > 100 and arr.shape[1] == 700
    assert float((arr < 0.85).mean()) > 0.002


def test_g2_onset_guard_auto_clamps_tight_onsets() -> None:
    # Construct minimal SVG with two very tight noteheads (0.95 sp apart) inside a cramped measure
    svg = """<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 10000 4000">
      <g class="page-margin" transform="translate(200, 200)">
        <g class="system">
          <g class="measure">
            <g class="staff">
              <path d="M0 540 L2000 540" stroke-width="13"/>
              <path d="M0 720 L2000 720" stroke-width="13"/>
              <path d="M0 900 L2000 900" stroke-width="13"/>
              <g class="layer">
                <g class="notehead"><use xlink:href="#E0A4" transform="translate(1500, 720) scale(0.72, 0.72)"/></g>
                <g class="notehead"><use xlink:href="#E0A4" transform="translate(1675, 720) scale(0.72, 0.72)"/></g>
              </g>
            </g>
          </g>
          <g class="measure">
            <g class="staff">
              <path d="M2000 540 L4000 540" stroke-width="13"/>
              <path d="M2000 720 L4000 720" stroke-width="13"/>
              <path d="M2000 900 L4000 900" stroke-width="13"/>
              <g class="layer">
                <g class="notehead"><use xlink:href="#E0A4" transform="translate(2500, 720) scale(0.72, 0.72)"/></g>
              </g>
            </g>
          </g>
        </g>
      </g>
    </svg>"""
    rng = random.Random(42)
    _svg_out, spatial = lp.perturb_spatial_rhythm_svg(svg, rng, force_regime="cramped")
    assert spatial["onset_inversions"] == 0
    assert spatial["min_onset_gap_sp"] >= 0.90
    assert spatial["warp_clamped"] is True


def test_g3_collision_topology_and_p0_occlusion_guard(rich_svg: str) -> None:
    for seed in range(6):
        rng = random.Random(200 + seed)
        svg_out, col = lp.perturb_collision_topology_svg(rich_svg, rng, force_crowd_frac=1.0)
        assert col["max_core_occlusion_frac"] <= 0.35
        total_shifts = (
            col["n_slur_stem_pierce"]
            + col["n_dynam_ledger_graze"]
            + col["n_lyric_beam_kiss"]
            + col["n_accid_barline_graze"]
        )
        assert total_shifts >= 1

    arr = _rasterize_svg_luma(svg_out, width=700)
    assert float((arr < 0.85).mean()) > 0.002


def test_m2_to_m10_l3_and_notation_and_zero_l2_leaks(rich_svg: str) -> None:
    all_distractors = []
    jazz_hits = 0
    for seed in range(20):
        rng = random.Random(300 + seed)
        svg_out, meta = lp.perturb_l3_and_notation_svg(
            rich_svg,
            rng,
            force_ossia=(seed == 0),
            force_accid_halo=(seed == 0),
            force_jazz_prob=1.0 if seed < 10 else 0.5,
        )
        assert meta["m10_forbidden_l2_leaks"] == 0
        for tok in meta["m10_distractors"]:
            assert tok not in lp.FORBIDDEN_L2_TOKENS
            assert tok in lp.ALLOWED_M10_DISTRACTORS
            all_distractors.append(tok)
        if meta["m8_harm_jazz_count"] > 0:
            jazz_hits += 1
        if seed == 0:
            assert meta["m7_ossia_inset"] is True
            assert "ossia-visual-only" in svg_out
            assert meta["m5_accid_halos"] >= 1
            assert meta["m6_fermata_below_count"] >= 1
            assert meta["m4_multirest_ranges"] >= 1
            assert meta["m4_boxed_nav"] >= 1
            assert meta["m2_slurs_reshaped"] >= 1
            assert meta["m7_arpeg_arcs"] >= 1
            assert meta["m8_verses_italic"] >= 1

            # Verify valid resvg_py rasterization
            arr = _rasterize_svg_luma(svg_out, width=700)
            assert float((arr < 0.85).mean()) > 0.002

    assert jazz_hits >= 10
    assert len(all_distractors) >= 20


def test_m10_no_empty_floating_gray_callout_box(rich_svg: str) -> None:
    """Regression: never draw an empty floating gray rectangle in corner margin; only tint existing <g class='reh'>."""
    for seed in range(25):
        svg_out, meta = lp.perturb_l3_and_notation_svg(rich_svg, random.Random(500 + seed))
        # rich_svg has no <g class="reh">, so no shaded callout box should ever be drawn
        assert meta["m10_shaded_callout"] is False
        root = ET.fromstring(svg_out)
        for el in root.iter():
            if el.tag.endswith("g") and "m10-non-gt-distractors" in el.attrib.get("class", "").split():
                rects = [ch for ch in el if ch.tag.endswith("rect")]
                assert rects == [], "Empty floating rect found inside m10-non-gt-distractors"
            if el.tag.endswith("rect"):
                assert el.attrib.get("fill") != "#e8e8e8", "Legacy empty gray box #e8e8e8 must never be emitted"

    # When an existing <g class="reh"> IS present, shaded callout highlights it (never empty margin box)
    svg_with_reh = rich_svg.replace(
        "</svg>",
        '<g class="reh"><text x="1000" y="600">A</text></g></svg>',
    )
    reh_hits = 0
    for seed in range(30):
        svg_out, meta = lp.perturb_l3_and_notation_svg(svg_with_reh, random.Random(900 + seed))
        if meta["m10_shaded_callout"]:
            reh_hits += 1
            root = ET.fromstring(svg_out)
            reh_gs = [
                el for el in root.iter()
                if el.tag.endswith("g") and "reh" in el.attrib.get("class", "").split()
            ]
            assert any(
                ch.tag.endswith("rect") and ch.attrib.get("class") == "m10-reh-highlight"
                for rg in reh_gs
                for ch in rg
            )
    assert reh_hits >= 3


def test_g5_context_furniture_rehearsal_and_prose_gt_boxes(rich_svg: str) -> None:
    rng = random.Random(404)
    svg_out, g5 = lp.perturb_context_furniture_svg(
        rich_svg,
        rng,
        prose_gt_boxes=[],
        force_all_furniture=True,
        force_prose=True,
    )
    assert g5["non_gt_text_leak"] is False
    assert g5["erased_noteheads"] is False
    assert g5["max_annotation_alpha"] <= 0.32
    assert g5["min_residual_contrast"] >= 0.25
    assert g5["has_border"] is True
    assert g5["has_footnote_rule"] is True
    assert g5["has_logo"] is True
    assert g5["has_non_guitar_diagram"] is True
    assert g5["n_rehearsal_marks"] >= 1
    assert g5["has_multicol_prose"] is True
    assert g5["has_footnotes"] is True
    # 2 prose columns + 1 footnote = 3 exact GT boxes
    assert len(g5["prose_gt_boxes"]) == 3
    classes = [b["cls"] for b in g5["prose_gt_boxes"]]
    assert classes.count("prose_paragraph") == 2
    assert classes.count("footnote") == 1
    for b in g5["prose_gt_boxes"]:
        assert 0.0 <= b["x0"] < b["x1"] <= 1.0
        assert 0.0 <= b["y0"] < b["y1"] <= 1.0

    # Verify clean resvg_py rasterization
    arr = _rasterize_svg_luma(svg_out, width=700)
    assert float((arr < 0.85).mean()) > 0.003

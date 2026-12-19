#!/usr/bin/env python3
"""Unit tests for Verovio v2 JIT engine (jit_verovio.py) and SVG perturbation (jit_svg_perturb.py)."""
from __future__ import annotations

from pathlib import Path
import random
import re
import sys
import xml.etree.ElementTree as ET

from PIL import Image
import pytest

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import jit_musicxml_tuplet  # noqa: E402
import jit_svg_perturb  # noqa: E402
import jit_verovio  # noqa: E402

SAMPLE_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <work><work-title>Verovio v2 Test Etude</work-title></work>
  <identification><creator type="composer">Test Composer</creator></identification>
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type>
          <metronome><beat-unit>quarter</beat-unit><per-minute>108</per-minute></metronome>
        </direction-type>
      </direction>
      <direction placement="below">
        <direction-type><dynamics><mf/></dynamics></direction-type>
      </direction>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <notations><slur type="start" number="1"/></notations>
        <lyric number="1"><text>Al-le</text></lyric>
      </note>
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>1</duration><type>eighth</type><beam number="1">begin</beam>
      </note>
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>1</duration><type>eighth</type><beam number="1">end</beam>
      </note>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <notations><slur type="stop" number="1"/><tied type="start"/></notations>
        <lyric number="1"><text>lu-ia</text></lyric>
      </note>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <notations><tied type="stop"/></notations>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
      </note>
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>2</duration><type>quarter</type>
      </note>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>4</duration><type>half</type>
      </note>
      <barline location="right"><bar-style>light-heavy</bar-style></barline>
    </measure>
  </part>
</score-partwise>
"""


def _assert_valid_white_bg_rgb_png(png_path: Path) -> None:
    assert png_path.is_file() and png_path.stat().st_size > 2048
    with Image.open(png_path) as im:
        assert im.mode == "RGB", f"Expected RGB PNG, got {im.mode}"
        w, h = im.size
        assert w >= 256 and h >= 256
        # Corners must be crisp white background (not RGBA-black)
        corners = [
            im.getpixel((0, 0)),
            im.getpixel((w - 1, 0)),
            im.getpixel((0, h - 1)),
            im.getpixel((w - 1, h - 1)),
        ]
        assert any(c == (255, 255, 255) for c in corners), f"Expected white background corners, got {corners}"
        # Must be non-blank (must contain dark notation ink pixels)
        gray = im.convert("L")
        lo, hi = gray.getextrema()
        assert hi >= 245, f"Expected white background max>=245, got {hi}"
        assert lo <= 80, f"Expected dark ink pixels min<=80 (non-blank), got {lo}"


# ---------------------------------------------------------------------------
# (a) Font discovery & Windows CSS bug prevention
# ---------------------------------------------------------------------------


def test_font_discovery_fallback_when_dir_absent(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist_fonts_10x"
    reg = jit_verovio.discover_staged_fonts(missing, use_cache=False)
    assert reg.fonts_root is None
    assert reg.verovio_smufl_fonts == jit_verovio.VEROVIO_BUILTIN_SMUFL_FONTS
    assert not reg.has_staged_text_fonts
    assert not reg.has_staged_smufl_fonts

    opts, aux = jit_verovio.sample_verovio_options(random.Random(123), font_registry=reg)
    assert opts["fontTextLiberation"] is True
    assert aux["font_files"] == []
    assert "Helvetica" not in opts["svgCss"]
    assert "Palatino" not in opts["svgCss"]


def test_font_discovery_staged_dir() -> None:
    staged = jit_verovio.DEFAULT_FONTS_10X_DIR
    if not staged.is_dir():
        pytest.skip(f"Staged font directory not present: {staged}")

    reg = jit_verovio.discover_staged_fonts(staged)
    assert reg.has_staged_text_fonts
    assert reg.has_staged_smufl_fonts
    assert len(reg.all_text_families) >= 50
    assert len(reg.staged_smufl_files) >= 20

    opts, aux = jit_verovio.sample_verovio_options(random.Random(77), font_registry=reg)
    assert opts["fontTextLiberation"] is False
    assert len(aux["font_files"]) >= 1
    for fp in aux["font_files"]:
        assert Path(fp).is_file()
    assert "Helvetica" not in opts["svgCss"]
    assert "Palatino" not in opts["svgCss"]
    # Verify per-role CSS selectors are emitted without clobbering inline SMuFL tspans
    assert ".pgHead text" in opts["svgCss"]
    assert ".verse text" in opts["svgCss"]
    assert ".dynam text" in opts["svgCss"]
    assert ".tempo text" in opts["svgCss"]
    assert "!important" not in opts["svgCss"]


# ---------------------------------------------------------------------------
# (b) Option sampling & zero Verovio warnings/errors
# ---------------------------------------------------------------------------


def test_verified_options_all_exist_in_runtime_and_zero_warnings(capfd: pytest.CaptureFixture[str]) -> None:
    import verovio  # type: ignore

    runtime_opts = jit_verovio.get_runtime_available_options()
    unknown_declared = set(jit_verovio.VERIFIED_VEROVIO_OPTIONS) - runtime_opts
    assert not unknown_declared, f"Unknown Verovio options in VERIFIED_VEROVIO_OPTIONS: {unknown_declared}"

    reg = jit_verovio.discover_staged_fonts()
    verovio.enableLog(verovio.LOG_WARNING)
    capfd.readouterr()  # flush prior output

    for seed in range(1, 21):
        opts, _ = jit_verovio.sample_verovio_options(random.Random(seed), font_registry=reg)
        # No unknown keys, no forbidden GT-dropping keys
        assert set(opts.keys()) <= runtime_opts
        assert not (set(opts.keys()) & jit_verovio.FORBIDDEN_GT_OPTIONS)
        assert opts["condense"] == "none"
        assert opts["breaks"] == "auto"
        assert opts["adjustPageHeight"] is False

        tk = verovio.toolkit()
        ok_opts = tk.setOptions(opts)
        assert ok_opts is True, f"setOptions failed for seed={seed}"
        ok_load = tk.loadData(SAMPLE_MUSICXML)
        assert ok_load is True, f"loadData failed for seed={seed}"
        assert tk.getPageCount() >= 1
        svg = tk.renderToSVG(1)
        assert "<svg" in svg

    captured = capfd.readouterr()
    combined = (captured.out + "\n" + captured.err).strip()
    assert "Warning" not in combined and "Error" not in combined and "Unknown" not in combined, (
        f"Verovio emitted warnings/errors:\n{combined}"
    )


# ---------------------------------------------------------------------------
# (c) Deterministic seeded rendering -> valid RGB white-bg PNG + bekern contract
# ---------------------------------------------------------------------------


def test_deterministic_seeded_render_verovio_v2(tmp_path: Path) -> None:
    sample_xml = tmp_path / "etude.musicxml"
    sample_xml.write_text(SAMPLE_MUSICXML, encoding="utf-8")

    # Prefer real corpus file if available and assembly-serialize binary exists
    corpus_xml = REPO_ROOT / "data-gen" / "score-corpus" / "big500-renders" / "ds0001.musicxml"
    score_path = corpus_xml if corpus_xml.is_file() else sample_xml

    if not jit_verovio.DEFAULT_ASER_BIN.is_file():
        pytest.skip(f"assembly-serialize binary not built: {jit_verovio.DEFAULT_ASER_BIN}")

    entry = {
        "path": str(score_path),
        "work_id": "test_work_v2",
        "source": "unit_test",
        "era": "19c",
    }
    png1 = tmp_path / "out_seed42_a.png"
    png2 = tmp_path / "out_seed42_b.png"

    res1 = jit_verovio.render_verovio_page_v2(entry, png1, seed=4242, enable_svg_perturb=True)
    res2 = jit_verovio.render_verovio_page_v2(entry, png2, seed=4242, enable_svg_perturb=True)

    assert res1 is not None and res2 is not None
    _assert_valid_white_bg_rgb_png(png1)
    _assert_valid_white_bg_rgb_png(png2)

    # Contract parity with async_jit_renderer.render_verovio_page
    for key in (
        "image_path",
        "bekern",
        "bekern_version",
        "layer_mask",
        "domain",
        "renderer",
        "work_id",
        "source",
        "era",
        "render_ms",
        "meta",
    ):
        assert key in res1

    assert res1["bekern"] == res2["bekern"]
    assert res1["bekern"].startswith("<schema:full>")
    assert res1["domain"] == "printed"
    assert res1["renderer"] == "verovio"
    assert res1["meta"]["engraver"] == "verovio_v2"
    assert res1["meta"]["font"] == res2["meta"]["font"]
    assert res1["meta"]["text_roles"] == res2["meta"]["text_roles"]
    assert res1["meta"]["svg_perturb"]["mode"] == res2["meta"]["svg_perturb"]["mode"]
    assert "micro_v6" in res1["meta"]
    assert res1["meta"]["micro_v6"] == res2["meta"]["micro_v6"]
    for mk in (
        "m0_bracket",
        "m0_digit",
        "m0_erase_bg",
        "m2_slur_line",
        "m3_clef_allograph",
        "m4_qrest_style",
        "m6_dyn_style",
        "m6_fermata_style",
        "m10_reh_style",
        "svg_perturbed",
        "gt_invariance_ok",
    ):
        assert mk in res1["meta"]["micro_v6"], f"Missing canonical micro_v6 key: {mk}"
    assert res1["meta"]["micro_v6"]["gt_invariance_ok"] is True

    # Deterministic pixel output for identical seed
    with Image.open(png1) as im1, Image.open(png2) as im2:
        assert im1.size == im2.size
        assert im1.tobytes() == im2.tobytes()


# ---------------------------------------------------------------------------
# (d) All 5 jit_svg_perturb modes produce valid rasterizable SVGs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", jit_svg_perturb.PRINT_TECH_MODES)
def test_all_svg_perturb_modes_valid_and_rasterizable(mode: str, tmp_path: Path) -> None:
    import verovio  # type: ignore

    verovio.enableLog(verovio.LOG_ERROR)
    tk = verovio.toolkit()
    tk.setOptions({"font": "Bravura", "scale": 40, "pageWidth": 2100, "pageHeight": 2970})
    assert tk.loadData(SAMPLE_MUSICXML)
    base_svg = tk.renderToSVG(1)

    reg = jit_verovio.discover_staged_fonts()
    svg_a, meta_a = jit_svg_perturb.perturb_verovio_svg(
        base_svg,
        rng=random.Random(9001),
        mode=mode,
        allow_glyph_mix=True,
        donor_smufl_fonts=reg.staged_smufl_files,
        glyph_mix_prob=1.0,
    )
    svg_b, meta_b = jit_svg_perturb.perturb_verovio_svg(
        base_svg,
        rng=random.Random(9001),
        mode=mode,
        allow_glyph_mix=True,
        donor_smufl_fonts=reg.staged_smufl_files,
        glyph_mix_prob=1.0,
    )

    assert meta_a["mode"] == mode
    assert svg_a == svg_b, f"Mode {mode} is not deterministic"

    # Must be valid XML
    root = ET.fromstring(svg_a)
    assert root.tag.endswith("svg")

    if mode == "clean_vector":
        assert svg_a == base_svg
        assert meta_a["glyphs_swapped"] == 0
        assert meta_a["micro_v6"]["svg_perturbed"] is False
    else:
        assert svg_a != base_svg
        assert meta_a["micro_v6"]["svg_perturbed"] is True

    assert meta_a["micro_v6"]["gt_invariance_ok"] is True
    for mk in (
        "m0_bracket",
        "m0_digit",
        "m0_erase_bg",
        "m2_slur_line",
        "m3_clef_allograph",
        "m4_qrest_style",
        "m6_dyn_style",
        "m6_fermata_style",
        "m10_reh_style",
        "svg_perturbed",
        "gt_invariance_ok",
    ):
        assert mk in meta_a["micro_v6"], f"Missing micro_v6 key {mk} in mode={mode}"

    if mode == "letterpress_punch":
        assert meta_a["use_jittered"] > 0
        # Verify every surviving non-dynam <use> translation delta stays strictly within +-0.15 staff spaces
        sp = meta_a["staff_space_units"]
        base_root = ET.fromstring(base_svg)

        def _non_dynam_uses(r_el: ET.Element) -> list[str]:
            out_u: list[str] = []
            for parent in r_el.iter():
                if parent.tag.endswith("g") and "dynam" in parent.attrib.get("class", "").split():
                    continue
                for ch in parent:
                    if ch.tag.endswith("use"):
                        out_u.append(ch.attrib.get("transform", ""))
            return out_u

        base_uses = _non_dynam_uses(base_root)
        pert_uses = _non_dynam_uses(root)
        assert len(base_uses) == len(pert_uses)
        tr_re = re.compile(r"translate\(\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*\)")
        for b_tf, p_tf in zip(base_uses, pert_uses):
            mb = tr_re.search(b_tf)
            mp = tr_re.search(p_tf)
            if mb and mp:
                dx = abs(float(mp.group(1)) - float(mb.group(1)))
                dy = abs(float(mp.group(2)) - float(mb.group(2)))
                assert dx <= sp * 0.151, f"dx={dx} exceeds 0.15 staff spaces ({sp * 0.15})"
                assert dy <= sp * 0.151, f"dy={dy} exceeds 0.15 staff spaces ({sp * 0.15})"

    # Rasterize via resvg_py and confirm valid white-bg RGB PNG
    out_png = tmp_path / f"perturb_{mode}.png"
    jit_verovio.render_svg_to_rgb_png(svg_a, width_px=1024, out_png=out_png)
    _assert_valid_white_bg_rgb_png(out_png)

    if mode == "breitkopf_mosaic_type":
        assert meta_a["staff_lines_segmented"] > 0


# ---------------------------------------------------------------------------
# (e) Wave-1 Tuplet/Triplet MusicXML rewriter + SVG perturbation + print-tech
# ---------------------------------------------------------------------------

TUPLET_SAMPLE_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>6</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <!-- Triplet 1 (beamed) -->
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">begin</beam>
        <notations><tuplet type="start" bracket="yes"/></notations>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">continue</beam>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">end</beam>
        <notations><tuplet type="stop"/></notations>
      </note>
      <!-- Triplet 2 (beamed) -->
      <note>
        <pitch><step>F</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">begin</beam>
        <notations><tuplet type="start" bracket="yes"/></notations>
      </note>
      <note>
        <pitch><step>G</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">continue</beam>
      </note>
      <note>
        <pitch><step>A</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">end</beam>
        <notations><tuplet type="stop"/></notations>
      </note>
      <!-- Triplet 3 (beamed — eligible for simile drop) -->
      <note>
        <pitch><step>G</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">begin</beam>
        <notations><tuplet type="start" bracket="yes"/></notations>
      </note>
      <note>
        <pitch><step>F</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">continue</beam>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">end</beam>
        <notations><tuplet type="stop"/></notations>
      </note>
      <!-- Triplet 4 (beamed — eligible for simile drop) -->
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">begin</beam>
        <notations><tuplet type="start" bracket="yes"/></notations>
      </note>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">continue</beam>
      </note>
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">end</beam>
        <notations><tuplet type="stop"/></notations>
      </note>
    </measure>
    <measure number="2">
      <!-- Unbeamed quarter triplet -->
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <notations><tuplet type="start" bracket="yes"/></notations>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
      </note>
      <note>
        <pitch><step>G</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <notations><tuplet type="stop"/></notations>
      </note>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>12</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def _extract_time_modifications(xml_str: str) -> list[tuple[str, str]]:
    root = ET.fromstring(xml_str)
    out: list[tuple[str, str]] = []
    for el in root.iter():
        if el.tag.endswith("time-modification"):
            act = el.findtext("actual-notes", "")
            norm = el.findtext("normal-notes", "")
            out.append((act, norm))
    return out


def test_musicxml_tuplet_rewriter_preserves_time_modification_and_applies_styles() -> None:
    base_tm = _extract_time_modifications(TUPLET_SAMPLE_MUSICXML)
    assert len(base_tm) == 15

    # Test every bracket/num/placement combination + simile drop
    for bm in jit_musicxml_tuplet.BRACKET_MODES:
        for nm in jit_musicxml_tuplet.NUM_MODES:
            for pm in jit_musicxml_tuplet.PLACEMENT_MODES:
                mod_xml, meta = jit_musicxml_tuplet.rewrite_musicxml_tuplet_styles(
                    TUPLET_SAMPLE_MUSICXML.encode("utf-8"),
                    rng=random.Random(101),
                    bracket_mode=bm,
                    num_mode=nm,
                    placement_mode=pm,
                    simile_drop=False,
                )
                assert _extract_time_modifications(mod_xml) == base_tm
                assert meta["tuplets_found"] == 5
                assert meta["tuplets_rewritten"] == 5
                assert meta["simile_dropped"] == 0

                root = ET.fromstring(mod_xml)
                starts = [
                    el for el in root.iter() if el.tag.endswith("tuplet") and el.attrib.get("type") == "start"
                ]
                assert len(starts) == 5
                if bm == "curved":
                    assert all(s.attrib.get("line-shape") == "curved" and s.attrib.get("bracket") == "yes" for s in starts)
                elif bm == "never_on_beamed":
                    # First 4 are beamed -> bracket="no"; 5th is unbeamed -> bracket="yes"
                    assert [s.attrib.get("bracket") for s in starts] == ["no", "no", "no", "no", "yes"]
                if nm == "both":
                    assert all(s.attrib.get("show-number") == "both" for s in starts)
                elif nm == "both_type":
                    assert all(
                        s.attrib.get("show-number") == "both" and s.attrib.get("show-type") == "both"
                        for s in starts
                    )
                if pm in ("above", "below"):
                    assert all(s.attrib.get("placement") == pm for s in starts)

    # Test consecutive simile drop on 3rd+ identical beamed triplets in same measure/staff
    sim_xml, sim_meta = jit_musicxml_tuplet.rewrite_musicxml_tuplet_styles(
        TUPLET_SAMPLE_MUSICXML,
        rng=random.Random(202),
        bracket_mode="always",
        num_mode="actual",
        placement_mode="auto",
        simile_drop=True,
    )
    assert _extract_time_modifications(sim_xml) == base_tm
    assert sim_meta["simile_dropped"] == 2
    sim_root = ET.fromstring(sim_xml)
    sim_starts = [
        el for el in sim_root.iter() if el.tag.endswith("tuplet") and el.attrib.get("type") == "start"
    ]
    # 1st & 2nd keep bracket="yes" show-number="actual"; 3rd & 4th dropped; 5th (measure 2) kept
    assert sim_starts[0].attrib.get("bracket") == "yes"
    assert sim_starts[1].attrib.get("bracket") == "yes"
    assert sim_starts[2].attrib.get("bracket") == "no"
    assert sim_starts[2].attrib.get("show-number") == "none"
    assert sim_starts[3].attrib.get("bracket") == "no"
    assert sim_starts[3].attrib.get("show-number") == "none"
    assert sim_starts[4].attrib.get("bracket") == "yes"


@pytest.mark.parametrize("bracket_shape", jit_svg_perturb.TUPLET_BRACKET_SHAPES)
@pytest.mark.parametrize("use_text_numeral", [False, True])
@pytest.mark.parametrize("erase_bg", [False, True])
def test_svg_tuplet_perturb_modes_and_resvg_rasterize(
    bracket_shape: str,
    use_text_numeral: bool,
    erase_bg: bool,
    tmp_path: Path,
) -> None:
    import verovio  # type: ignore

    verovio.enableLog(verovio.LOG_ERROR)
    tk = verovio.toolkit()
    tk.setOptions({"font": "Bravura", "scale": 40, "pageWidth": 2100, "pageHeight": 2970})
    assert tk.loadData(TUPLET_SAMPLE_MUSICXML)
    base_svg = tk.renderToSVG(1)

    pert_svg, meta = jit_svg_perturb.perturb_tuplet_svg(
        base_svg,
        rng=random.Random(777),
        bracket_shape=bracket_shape,
        use_text_numeral=use_text_numeral,
        erase_bg=erase_bg,
        text_font_family="Georgia",
    )
    assert meta["tuplets_seen"] >= 5
    root = ET.fromstring(pert_svg)

    if bracket_shape == "curved_slur_arc":
        assert meta["brackets_modified"] >= 1
        arc_paths = [
            ch
            for g in root.iter()
            if g.tag.endswith("g") and "tupletBracket" in g.attrib.get("class", "").split()
            for ch in g
            if ch.tag.endswith("path") and "Q" in ch.attrib.get("d", "")
        ]
        assert len(arc_paths) >= 1
    elif bracket_shape == "unbroken_straight":
        assert meta["brackets_modified"] >= 1
        four_pt_polys = [
            ch
            for g in root.iter()
            if g.tag.endswith("g") and "tupletBracket" in g.attrib.get("class", "").split()
            for ch in g
            if ch.tag.endswith("polyline") and len(ch.attrib.get("points", "").split()) == 4
        ]
        assert len(four_pt_polys) >= 1

    if use_text_numeral:
        assert meta["numerals_to_text"] >= 1
        txt_els = [
            ch
            for g in root.iter()
            if g.tag.endswith("g") and "tupletNum" in g.attrib.get("class", "").split()
            for ch in g
            if ch.tag.endswith("text") and ch.text
        ]
        assert len(txt_els) >= 1
        assert all(t.text == "3" for t in txt_els)

    if erase_bg:
        assert meta["erase_bg_added"] >= 1
        rects = [
            el
            for el in root.iter()
            if el.tag.endswith("rect") and el.attrib.get("class") == "tupletEraseBg"
        ]
        assert len(rects) >= 1
        assert all(r.attrib.get("fill") == "#ffffff" for r in rects)

    out_png = tmp_path / f"tup_{bracket_shape}_txt{int(use_text_numeral)}_bg{int(erase_bg)}.png"
    jit_verovio.render_svg_to_rgb_png(pert_svg, width_px=1024, out_png=out_png)
    _assert_valid_white_bg_rgb_png(out_png)


def test_tuplet_bracket_polyline_stroke_scaling_and_expanded_smufl_ranges() -> None:
    import verovio  # type: ignore

    # Verify newly expanded SMuFL safe swap ranges
    for cp in (0xE047, 0xE0D0, 0xE220, 0xE566, 0xE5D2, 0xE610, 0xE650, 0xE871, 0xE883, 0xEA50, 0xEAA0):
        assert jit_svg_perturb._is_safe_swap_codepoint(cp), f"Expected U+{cp:04X} to be safe-swappable"

    verovio.enableLog(verovio.LOG_ERROR)
    tk = verovio.toolkit()
    tk.setOptions({"font": "Bravura", "scale": 40, "pageWidth": 2100, "pageHeight": 2970})
    assert tk.loadData(TUPLET_SAMPLE_MUSICXML)
    base_svg = tk.renderToSVG(1)

    heavy_svg, heavy_meta = jit_svg_perturb.perturb_verovio_svg(
        base_svg,
        rng=random.Random(1234),
        mode="studio_copyist_heavy",
        enable_tuplet_perturb=False,
    )
    thin_svg, thin_meta = jit_svg_perturb.perturb_verovio_svg(
        base_svg,
        rng=random.Random(1234),
        mode="photolitho_pocket_reduce",
        enable_tuplet_perturb=False,
    )
    assert "tupletBracket" in heavy_meta["class_multipliers"]
    assert "tupletBracket" in thin_meta["class_multipliers"]

    def _first_tuplet_poly_sw(svg_str: str) -> float:
        r = ET.fromstring(svg_str)
        for g in r.iter():
            if g.tag.endswith("g") and "tupletBracket" in g.attrib.get("class", "").split():
                for ch in g:
                    if ch.tag.endswith("polyline") and "stroke-width" in ch.attrib:
                        return float(ch.attrib["stroke-width"])
        raise AssertionError("No tupletBracket polyline found")

    base_sw = _first_tuplet_poly_sw(base_svg)
    heavy_sw = _first_tuplet_poly_sw(heavy_svg)
    thin_sw = _first_tuplet_poly_sw(thin_svg)
    assert heavy_sw > base_sw > thin_sw


def test_verovio_tuplet_option_sampling_ranges() -> None:
    reg = jit_verovio.FontRegistry(fonts_root=None)
    num_head_hits = 0
    angled_hits = 0
    thicknesses: list[float] = []
    for seed in range(1, 81):
        opts, _ = jit_verovio.sample_verovio_options(random.Random(seed), font_registry=reg)
        if opts["tupletNumHead"]:
            num_head_hits += 1
        if opts["tupletAngledOnBeams"]:
            angled_hits += 1
        t = float(opts["tupletBracketThickness"])
        assert 0.12 <= t <= 0.42
        thicknesses.append(t)
    assert 5 <= num_head_hits <= 45
    assert 15 <= angled_hits <= 60
    assert min(thicknesses) < 0.16 and max(thicknesses) > 0.38


# ---------------------------------------------------------------------------
# (f) VARIANCE.md v6.3 Pure Engraving-Layer Adherence (M0-M10 & E1-E10)
# ---------------------------------------------------------------------------

RICH_ENGRAVING_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><rehearsal enclosure="square">A</rehearsal></direction-type>
      </direction>
      <direction placement="above">
        <direction-type><octave-shift type="down" size="8"/></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><dynamics><mf/></dynamics></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><wedge type="crescendo"/></direction-type>
      </direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <notations><slur type="start" number="1"/><fermata type="upright"/></notations>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <notations><slur type="stop" number="1"/><tied type="start"/></notations>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>2</duration><type>quarter</type>
        <notations><tied type="stop"/></notations>
      </note>
      <direction placement="below">
        <direction-type><wedge type="stop"/></direction-type>
      </direction>
      <direction placement="above">
        <direction-type><octave-shift type="stop" size="8"/></direction-type>
      </direction>
      <note><rest/><duration>2</duration><type>quarter</type></note>
    </measure>
    <measure number="2">
      <direction placement="below">
        <direction-type><dynamics><ff/></dynamics></direction-type>
      </direction>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>8</duration><type>whole</type>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def test_verovio_v63_options_ranges_and_zero_warnings(capfd: pytest.CaptureFixture[str]) -> None:
    import verovio  # type: ignore

    runtime_opts = jit_verovio.get_runtime_available_options()
    expected_new_opts = (
        "beamMixedStemMin",
        "beamMaxSlope",
        "slurEndpointFlexibility",
        "slurMargin",
        "repeatEndingLineThickness",
        "repeatBarLineDotSeparation",
        "leftMarginAccid",
        "rightMarginAccid",
        "topMarginArtic",
        "bottomMarginArtic",
        "ossiaStaffSize",
        "spacingOssia",
        "graceFactor",
        "systemDivider",
        "smuflTextFont",
        "lyricElision",
        "lyricLineThickness",
    )
    for opt_name in expected_new_opts:
        assert opt_name in jit_verovio.VERIFIED_VEROVIO_OPTIONS, f"{opt_name} missing from VERIFIED_VEROVIO_OPTIONS"
        assert opt_name in runtime_opts, f"{opt_name} not supported by installed Verovio"

    reg = jit_verovio.FontRegistry(fonts_root=None)
    verovio.enableLog(verovio.LOG_WARNING)
    capfd.readouterr()

    flat_beam_hits = 0
    left_right_hits = 0
    smufl_none_hits = 0
    elisions_seen: set[str] = set()

    for seed in range(1, 101):
        opts, _ = jit_verovio.sample_verovio_options(random.Random(seed), font_registry=reg)
        assert 2.0 <= float(opts["beamMixedStemMin"]) <= 5.5
        assert opts["beamMaxSlope"] == 0 or (4 <= int(opts["beamMaxSlope"]) <= 20)
        if opts["beamMaxSlope"] == 0:
            flat_beam_hits += 1
        assert 0.0 <= float(opts["slurEndpointFlexibility"]) <= 0.85
        assert 0.20 <= float(opts["slurMargin"]) <= 2.00
        assert 0.12 <= float(opts["repeatEndingLineThickness"]) <= 0.45
        assert 0.22 <= float(opts["repeatBarLineDotSeparation"]) <= 0.65
        assert 0.40 <= float(opts["leftMarginAccid"]) <= 1.45
        assert 0.18 <= float(opts["rightMarginAccid"]) <= 0.90
        assert 0.15 <= float(opts["topMarginArtic"]) <= 1.30
        assert 0.15 <= float(opts["bottomMarginArtic"]) <= 1.30
        assert 0.50 <= float(opts["harmDist"]) <= 2.40
        assert 1.60 <= float(opts["hairpinSize"]) <= 4.80
        assert 0.58 <= float(opts["ossiaStaffSize"]) <= 0.78
        assert 0.20 <= float(opts["spacingOssia"]) <= 0.65
        assert 0.55 <= float(opts["graceFactor"]) <= 0.78
        assert opts["systemDivider"] in ("auto", "none", "left", "left-right")
        if opts["systemDivider"] == "left-right":
            left_right_hits += 1
        assert opts["smuflTextFont"] in ("embedded", "none")
        if opts["smuflTextFont"] == "none":
            smufl_none_hits += 1
        assert opts["lyricElision"] in ("unicode", "narrow", "regular", "wide")
        elisions_seen.add(opts["lyricElision"])
        assert 0.15 <= float(opts["lyricLineThickness"]) <= 0.45

        if seed <= 25:
            tk = verovio.toolkit()
            assert tk.setOptions(opts) is True
            assert tk.loadData(RICH_ENGRAVING_MUSICXML) is True
            assert "<svg" in tk.renderToSVG(1)

    captured = capfd.readouterr()
    combined = (captured.out + "\n" + captured.err).strip()
    assert "Warning" not in combined and "Error" not in combined and "Unknown" not in combined, (
        f"Verovio emitted warnings/errors:\n{combined}"
    )
    assert flat_beam_hits >= 2
    assert left_right_hits >= 10
    assert 15 <= smufl_none_hits <= 55
    assert len(elisions_seen) == 4


def test_svg_v63_safe_ranges_and_independent_allograph_swaps() -> None:
    # Verify newly added safe swap ranges
    for cp in (0xE4C0, 0xE4CF, 0xE4DF, 0xE500, 0xE501, 0xE502, 0xE270, 0xE280, 0xE28F):
        assert jit_svg_perturb._is_safe_swap_codepoint(cp), f"Expected U+{cp:04X} to be safe-swappable"

    # GT-invariance guardrails: never morph stacc (E4A2) or cross-swap mrep (E500..E502)
    assert 0xE4A2 not in jit_svg_perturb._ALLOGRAPH_SWAPS
    assert 0xE500 not in jit_svg_perturb._ALLOGRAPH_SWAPS
    assert 0xE501 not in jit_svg_perturb._ALLOGRAPH_SWAPS
    assert 0xE502 not in jit_svg_perturb._ALLOGRAPH_SWAPS

    # Verify all required allograph swaps exist and fire independently of glyph_mix_prob=0.0
    synthetic_defs_svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000">
      <defs>
        <g id="E4E5-test"><path d="M0 0 L10 10"/></g>
        <g id="E047-test"><path d="M0 0 L10 10"/></g>
        <g id="E048-test"><path d="M0 0 L10 10"/></g>
        <g id="E4C0-test"><path d="M0 0 L10 10"/></g>
        <g id="E06D-test"><path d="M0 0 L10 10"/></g>
        <g id="E052-test"><path d="M0 0 L10 10"/></g>
        <g id="E069-test"><path d="M0 0 L10 10"/></g>
      </defs>
      <g class="page-margin"/>
    </svg>"""

    seen_swaps: dict[str, set[str]] = {}
    for seed in range(1, 60):
        _, meta = jit_svg_perturb.perturb_verovio_svg(
            synthetic_defs_svg,
            rng=random.Random(seed),
            mode="intaglio_plate",
            allow_glyph_mix=False,
            glyph_mix_prob=0.0,
        )
        for src_cp, tgt_cp in meta["allograph_map"].items():
            seen_swaps.setdefault(src_cp, set()).add(tgt_cp)

    assert "E4E6" in seen_swaps.get("E4E5", set())
    assert "E04A" in seen_swaps.get("E047", set())
    assert "E049" in seen_swaps.get("E048", set())
    assert seen_swaps.get("E4C0", set()) == {"E4C4", "E4C6"}
    assert "E06E" in seen_swaps.get("E06D", set())
    assert "E051" in seen_swaps.get("E052", set())
    assert "E06A" in seen_swaps.get("E069", set())


def test_svg_v63_micro_perturbations_and_resvg_rasterize(tmp_path: Path) -> None:
    import verovio  # type: ignore

    verovio.enableLog(verovio.LOG_ERROR)
    tk = verovio.toolkit()
    tk.setOptions({"font": "Bravura", "scale": 40, "pageWidth": 2100, "pageHeight": 2970})
    assert tk.loadData(RICH_ENGRAVING_MUSICXML)
    base_svg = tk.renderToSVG(1)

    # 1. Editorial dashed slur/tie + hairpin jitter + italic dynam text + each reh & octave style
    for idx, (reh_style, oct_style) in enumerate(
        zip(
            jit_svg_perturb.REH_ENCLOSURE_STYLES,
            ("dotted", "short_dash", "long_dash", "solid", "dotted"),
        )
    ):
        root = ET.fromstring(base_svg)
        sp = jit_svg_perturb._estimate_staff_space_units(root)
        rng = random.Random(500 + idx)

        slur_m = jit_svg_perturb._perturb_slur_tie_elements(root, rng, sp, force_dashed=True)
        assert slur_m["slur_line"] == "dashed"
        assert slur_m["slurs_dashed"] >= 2  # 1 slur + 1 tie

        hp_m = jit_svg_perturb._perturb_hairpin_elements(root, rng)
        assert hp_m["hairpins_perturbed"] >= 1

        dyn_m = jit_svg_perturb._perturb_dynam_elements(
            root, rng, sp, text_font_family="Georgia", force_italic_text=True
        )
        assert dyn_m["dyn_style"] == "italic_text"
        assert dyn_m["dynams_swapped"] >= 2

        reh_m = jit_svg_perturb._perturb_reh_elements(root, rng, sp, reh_style=reh_style)
        assert reh_m["reh_style"] == reh_style
        assert reh_m["rehs_perturbed"] >= 1

        oct_m = jit_svg_perturb._perturb_octave_elements(root, rng, sp, dash_style=oct_style)
        assert oct_m["octave_dash_style"] == oct_style
        assert oct_m["octaves_perturbed"] >= 1

        pert_svg = ET.tostring(root, encoding="unicode")
        # Verify expected DOM artifacts
        if reh_style == "circle":
            assert any(el.tag.endswith("ellipse") for el in root.iter())
        elif reh_style == "double_box":
            reh_gs = [
                el for el in root.iter()
                if el.tag.endswith("g") and "reh" in el.attrib.get("class", "").split()
            ]
            assert sum(1 for ch in reh_gs[0] if ch.tag.endswith("rect")) == 2
        elif reh_style == "plain":
            reh_gs = [
                el for el in root.iter()
                if el.tag.endswith("g") and "reh" in el.attrib.get("class", "").split()
            ]
            assert not any(ch.tag.endswith("rect") for ch in reh_gs[0])

        out_png = tmp_path / f"v63_micro_{reh_style}_{oct_style}.png"
        jit_verovio.render_svg_to_rgb_png(pert_svg, width_px=1024, out_png=out_png)
        _assert_valid_white_bg_rgb_png(out_png)


# ---------------------------------------------------------------------------
# (g) Agent A: Compound-meter simile_drop guard, 12+ page sizes, G1/G3 & micro_v6
# ---------------------------------------------------------------------------


def _make_triplet_xml(beats: int, beat_type: int, break_tag: str = "") -> str:
    """Build a 2-measure MusicXML with 2 beamed triplets in m1 and 2 beamed triplets in m2."""
    triplet_block = """
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">begin</beam>
        <notations><tuplet type="start" bracket="yes"/></notations>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">continue</beam>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">end</beam>
        <notations><tuplet type="stop"/></notations>
      </note>"""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>6</divisions>
        <time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      {triplet_block}
      {triplet_block}
    </measure>
    <measure number="2">
      {break_tag}
      {triplet_block}
      {triplet_block}
    </measure>
  </part>
</score-partwise>"""


@pytest.mark.parametrize("beats,beat_type", [(6, 8), (9, 8), (12, 8)])
def test_tuplet_simile_drop_strictly_excluded_on_compound_meters(beats: int, beat_type: int) -> None:
    xml_str = _make_triplet_xml(beats, beat_type)
    mod_xml, meta = jit_musicxml_tuplet.rewrite_musicxml_tuplet_styles(
        xml_str,
        rng=random.Random(17),
        bracket_mode="always",
        num_mode="actual",
        placement_mode="auto",
        simile_drop=True,
    )
    assert meta["tuplets_found"] == 4
    assert meta["simile_dropped"] == 0, f"Compound meter {beats}/{beat_type} must never simile_drop"
    root = ET.fromstring(mod_xml)
    starts = [el for el in root.iter() if el.tag.endswith("tuplet") and el.attrib.get("type") == "start"]
    assert all(s.attrib.get("show-number") == "actual" for s in starts)


def test_tuplet_simile_drop_resets_across_system_and_page_breaks() -> None:
    # Without break: 4 consecutive beamed triplets across m1+m2 in 4/4 -> 3rd & 4th dropped
    xml_no_break = _make_triplet_xml(4, 4, break_tag="")
    _, meta_no_break = jit_musicxml_tuplet.rewrite_musicxml_tuplet_styles(
        xml_no_break,
        rng=random.Random(31),
        bracket_mode="always",
        num_mode="actual",
        placement_mode="auto",
        simile_drop=True,
    )
    assert meta_no_break["simile_dropped"] == 2

    # With <print new-system="yes"/> or <print new-page="yes"/>: counter resets -> 0 dropped
    for brk in ('<print new-system="yes"/>', '<print new-page="yes"/>'):
        xml_brk = _make_triplet_xml(4, 4, break_tag=brk)
        mod_xml, meta_brk = jit_musicxml_tuplet.rewrite_musicxml_tuplet_styles(
            xml_brk,
            rng=random.Random(31),
            bracket_mode="always",
            num_mode="actual",
            placement_mode="auto",
            simile_drop=True,
        )
        assert meta_brk["tuplets_found"] == 4
        assert meta_brk["simile_dropped"] == 0, f"Failed to reset triplet count across {brk}"
        root = ET.fromstring(mod_xml)
        starts = [el for el in root.iter() if el.tag.endswith("tuplet") and el.attrib.get("type") == "start"]
        assert all(s.attrib.get("show-number") == "actual" for s in starts)


def test_verovio_12plus_page_sizes_and_zero_warnings(capfd: pytest.CaptureFixture[str]) -> None:
    import verovio  # type: ignore

    presets = {p[0]: p for p in jit_verovio.VEROVIO_PAGE_PRESETS}
    assert len(presets) >= 12, f"Expected >= 12 page sizes, got {len(presets)}"

    required_dims = {
        "A5": (1480, 2100),
        "Octavo": (1710, 2670),
        "Folio": (2160, 3300),
        "march_card": (1710, 1330),
        "pew_6x9": (1520, 2290),
        "oblong_9x6": (2290, 1520),
        "concert_9x12": (2290, 3050),
        "concert_10x13": (2540, 3300),
    }
    for name, (exp_w, exp_h) in required_dims.items():
        assert name in presets, f"Missing page preset: {name}"
        assert (presets[name][1], presets[name][2]) == (exp_w, exp_h)

    verovio.enableLog(verovio.LOG_WARNING)
    capfd.readouterr()
    reg = jit_verovio.FontRegistry(fonts_root=None)
    for idx, (name, pw, ph, _, sc_lo, sc_hi, _) in enumerate(jit_verovio.VEROVIO_PAGE_PRESETS):
        opts, _ = jit_verovio.sample_verovio_options(random.Random(1000 + idx), font_registry=reg)
        opts["pageWidth"] = pw
        opts["pageHeight"] = ph
        opts["scale"] = (sc_lo + sc_hi) // 2
        tk = verovio.toolkit()
        assert tk.setOptions(opts) is True
        assert tk.loadData(SAMPLE_MUSICXML) is True
        assert "<svg" in tk.renderToSVG(1)

    captured = capfd.readouterr()
    combined = (captured.out + "\n" + captured.err).strip()
    assert "Warning" not in combined and "Error" not in combined and "Unknown" not in combined, (
        f"Verovio emitted warnings/errors across page presets:\n{combined}"
    )


def test_verovio_manifold_harm_css_dynam_crowded_and_canonical_micro_v6(
    capfd: pytest.CaptureFixture[str],
) -> None:
    import verovio  # type: ignore

    runtime_opts = jit_verovio.get_runtime_available_options()
    assert "harmDist" in jit_verovio.VERIFIED_VEROVIO_OPTIONS
    assert "harmDist" in runtime_opts
    assert "dynamSingleGlyphs" in jit_verovio.VERIFIED_VEROVIO_OPTIONS
    assert "dynamSingleGlyphs" in runtime_opts

    # Synthetic registry with 8 distinct text families to test 2-6 multi-role splitting
    synth_fams = tuple(
        jit_verovio.TextFontFamily(family=f"SynthFont{i}", category="text_standard", files=())
        for i in range(8)
    )
    synth_reg = jit_verovio.FontRegistry(
        fonts_root=None,
        text_standard=synth_fams[:5],
        text_distinctive=synth_fams[5:],
    )

    verovio.enableLog(verovio.LOG_WARNING)
    capfd.readouterr()

    dyn_single_hits = 0
    crowded_hits = 0
    hp_sizes: list[float] = []
    role_counts: set[int] = set()
    modes_seen: set[str] = set()

    for seed in range(1, 151):
        opts, aux = jit_verovio.sample_verovio_options(random.Random(seed), font_registry=synth_reg)
        assert ".harm text" in opts["svgCss"]
        assert ".fb text" in opts["svgCss"]
        assert "!important" not in opts["svgCss"]
        assert 2 <= aux["distinct_text_role_count"] <= 6
        role_counts.add(aux["distinct_text_role_count"])
        modes_seen.add(aux["manifold_mode"])
        hp_sizes.append(float(opts["hairpinSize"]))
        if opts["dynamSingleGlyphs"]:
            dyn_single_hits += 1
        if aux["crowded_touching"]:
            crowded_hits += 1
            assert int(opts["spacingStaff"]) <= 9
            assert int(opts["spacingSystem"]) <= 8
            assert float(opts["slurMargin"]) <= 0.60
            assert float(opts["harmDist"]) <= 0.95

        # Verify full canonical micro_v6 schema keys (m0_*..m10_* + manifold_mode + archetype_id)
        micro = jit_verovio.build_canonical_micro_v6(vrv_opts=opts, aux=aux)
        for ck in jit_verovio.CANONICAL_MICRO_V6_KEYS:
            assert ck in micro, f"Missing canonical micro_v6 key: {ck}"
        assert micro["schema"] == "micro_v6"
        assert micro["hide_empty_staves"] is False
        assert micro["gt_invariance_ok"] is True
        assert micro["manifold_mode"] == aux["manifold_mode"]
        assert micro["archetype_id"] == aux["archetype_id"]

        if seed <= 15:
            tk = verovio.toolkit()
            assert tk.setOptions(opts) is True
            assert tk.loadData(RICH_ENGRAVING_MUSICXML) is True
            assert "<svg" in tk.renderToSVG(1)

    captured = capfd.readouterr()
    combined = (captured.out + "\n" + captured.err).strip()
    assert "Warning" not in combined and "Error" not in combined and "Unknown" not in combined, (
        f"Verovio emitted warnings/errors:\n{combined}"
    )

    assert modes_seen == {"archetype", "interp", "uncoupled"}
    assert len(role_counts) >= 3  # exercises 2..6 multi-role splitting
    assert 35 <= dyn_single_hits <= 75  # ~35% of 150
    assert 22 <= crowded_hits <= 55  # ~25% of 150
    assert min(hp_sizes) <= 1.95 and max(hp_sizes) >= 4.30


def test_figured_bass_css_preserves_smufl_and_footer_always_none(tmp_path: Path) -> None:
    """Regression: .fb text must NEVER override font-family to a non-SMuFL font, and footer must always be 'none'."""
    import verovio  # type: ignore

    fb_musicxml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Continuo</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <figured-bass>
        <figure><prefix>sharp</prefix><figure-number>6</figure-number></figure>
        <figure><prefix>natural</prefix><figure-number>4</figure-number></figure>
      </figured-bass>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><type>half</type></note>
      <figured-bass>
        <figure><prefix>flat</prefix><figure-number>7</figure-number></figure>
        <figure><prefix>sharp</prefix></figure>
      </figured-bass>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><type>half</type></note>
    </measure>
  </part>
</score-partwise>"""

    fb_rule_re = re.compile(r"\.fb\s+text\s*\{([^}]*)\}")
    registries = [jit_verovio.FontRegistry(fonts_root=None)]
    if jit_verovio.DEFAULT_FONTS_10X_DIR.is_dir():
        registries.append(jit_verovio.discover_staged_fonts(jit_verovio.DEFAULT_FONTS_10X_DIR))

    for reg in registries:
        for seed in range(1, 31):
            opts, aux = jit_verovio.sample_verovio_options(random.Random(seed), font_registry=reg)
            # G9: Never emit "MEI engraved with Verovio" footer
            assert opts["footer"] == "none", f"footer must always be 'none', got {opts['footer']!r}"
            # .fb text must never set font-family to a plain non-SMuFL font
            m = fb_rule_re.search(opts["svgCss"])
            assert m is not None, f"Missing .fb text rule in svgCss: {opts['svgCss']}"
            assert "font-family" not in m.group(1), (
                f".fb text must not override font-family (corrupts SMuFL accidentals): {m.group(0)}"
            )
            assert "fb" not in aux["text_roles"]
            if reg.has_staged_smufl_fonts:
                stems = {Path(fp).stem.lower() for fp in aux["font_files"]}
                assert opts["font"].lower() in stems, (
                    f"Active SMuFL font {opts['font']!r} missing from resvg font_files: {stems}"
                )

    # Render figured bass end-to-end and verify zero Verovio footer text + clean RGB PNG
    reg = registries[-1]
    opts, aux = jit_verovio.sample_verovio_options(random.Random(42), font_registry=reg)
    tk = verovio.toolkit()
    assert tk.setOptions(opts) is True
    assert tk.loadData(fb_musicxml) is True
    svg = tk.renderToSVG(1)
    assert "MEI engraved with Verovio" not in svg
    assert 'class="pgFoot"' not in svg
    out_png = tmp_path / "fb_clean.png"
    jit_verovio.render_svg_to_rgb_png(svg, width_px=1024, out_png=out_png, font_files=aux["font_files"])
    _assert_valid_white_bg_rgb_png(out_png)


def test_v65_verovio_publisher_fingerprints_and_expanded_options_zero_warnings(
    capfd: pytest.CaptureFixture[str],
) -> None:
    import verovio  # type: ignore

    runtime_opts = jit_verovio.get_runtime_available_options()
    v65_opts = (
        "breaksNoWidow",
        "breaksSmartSb",
        "measureMinWidth",
        "minLastJustification",
        "evenNoteSpacing",
        "textEnclosureThickness",
        "leftMarginClef",
        "rightMarginClef",
        "leftMarginKeySig",
        "rightMarginKeySig",
        "leftMarginMeterSig",
        "rightMarginMeterSig",
        "topMarginHarm",
        "bottomMarginHarm",
        "bottomMarginOctave",
        "dashedBarLineDashLength",
        "dashedBarLineGapLength",
        "lyricHeightFactor",
        "lyricNoStartHyphen",
        "lyricTopMinMargin",
        "extenderLineMinSpace",
    )
    for opt_name in v65_opts:
        assert opt_name in jit_verovio.VERIFIED_VEROVIO_OPTIONS, f"{opt_name} missing from VERIFIED_VEROVIO_OPTIONS"
        assert opt_name in runtime_opts, f"{opt_name} rejected by installed Verovio runtime"
    # Verify non-existent beamMinSlope is never emitted
    assert "beamMinSlope" not in runtime_opts
    assert "beamMinSlope" not in jit_verovio.VERIFIED_VEROVIO_OPTIONS

    reg = jit_verovio.FontRegistry(fonts_root=None)
    verovio.enableLog(verovio.LOG_WARNING)
    capfd.readouterr()

    seen_fonts: set[str] = set()
    seen_headers: set[str] = set()
    seen_no_widow: set[bool] = set()
    for seed in range(1, 61):
        opts, _ = jit_verovio.sample_verovio_options(random.Random(seed), font_registry=reg)
        assert set(opts.keys()) <= runtime_opts
        seen_fonts.add(opts["font"])
        seen_headers.add(opts["header"])
        seen_no_widow.add(bool(opts["breaksNoWidow"]))
        assert opts["breaks"] == "auto"
        assert 10 <= int(opts["measureMinWidth"]) <= 22
        assert 0.45 <= float(opts["minLastJustification"]) <= 0.95
        assert 0.15 <= float(opts["textEnclosureThickness"]) <= 0.48
        assert 0.55 <= float(opts["leftMarginClef"]) <= 1.55

    assert seen_fonts == set(jit_verovio.VEROVIO_BUILTIN_SMUFL_FONTS)
    assert seen_headers == {"auto", "none"}
    assert seen_no_widow == {True, False}

    # Verify all 4 VARIANCE.md v6.5 publisher fingerprint overlays render cleanly with zero warnings
    for idx, fp_name in enumerate(jit_verovio.VEROVIO_PUBLISHER_FINGERPRINTS):
        opts, aux = jit_verovio.sample_verovio_options(
            random.Random(500 + idx),
            font_registry=reg,
            publisher_fingerprint=fp_name,
        )
        assert aux["publisher_fingerprint"] == fp_name
        assert set(opts.keys()) <= runtime_opts
        assert not (set(opts.keys()) & jit_verovio.FORBIDDEN_GT_OPTIONS)

        tk = verovio.toolkit()
        assert tk.setOptions(opts) is True
        assert tk.loadData(RICH_ENGRAVING_MUSICXML) is True
        svg = tk.renderToSVG(1)
        assert svg.count('class="measure"') == 2

    # Muzgiz slab overlay must be heavier than Peters/Henle Urtext overlay
    muz_opts, _ = jit_verovio.sample_verovio_options(
        random.Random(77), font_registry=reg, publisher_fingerprint="muzgiz_slab"
    )
    urt_opts, _ = jit_verovio.sample_verovio_options(
        random.Random(77), font_registry=reg, publisher_fingerprint="peters_henle_urtext"
    )
    assert float(muz_opts["staffLineWidth"]) > float(urt_opts["staffLineWidth"])
    assert float(muz_opts["textEnclosureThickness"]) > float(urt_opts["textEnclosureThickness"])

    captured = capfd.readouterr()
    combined = (captured.out + "\n" + captured.err).strip()
    assert "Warning" not in combined and "Error" not in combined and "Unknown" not in combined, (
        f"Verovio emitted warnings/errors on v6.5 publisher fingerprints:\n{combined}"
    )


def test_verovio_small_scores_exclude_conductor_a3_presets() -> None:
    """1-11 staff scores must never pick A3_Portrait/A3_Landscape (prevents 21-bar 1-system cramming)."""
    reg = jit_verovio.FontRegistry(fonts_root=None)
    for n_st in (1, 2, 4, 8, 11):
        for seed in range(1, 80):
            opts, aux = jit_verovio.sample_verovio_options(
                random.Random(seed), font_registry=reg, n_staves=n_st
            )
            assert aux["page_preset"] not in jit_verovio.VEROVIO_CONDUCTOR_A3_PRESETS, (
                f"n_staves={n_st} unexpectedly picked conductor preset {aux['page_preset']}"
            )
            assert opts["scaleToPageSize"] is False
    # 20+ staff conductor scores still exclusively pick A3 presets
    for seed in range(1, 20):
        opts, aux = jit_verovio.sample_verovio_options(
            random.Random(seed), font_registry=reg, n_staves=24
        )
        assert aux["page_preset"] in jit_verovio.VEROVIO_CONDUCTOR_A3_PRESETS
        assert opts["scaleToPageSize"] is True


def test_verovio_always_includes_leipzig_and_bravura_for_chord_accidentals(tmp_path: Path) -> None:
    """Leipzig and Bravura SMuFL files must always be passed to resvg_py so U+EA64 never falls back to a wedge."""
    fake_leipzig = tmp_path / "Leipzig.otf"
    fake_bravura = tmp_path / "Bravura.otf"
    fake_leland = tmp_path / "Leland.otf"
    fake_gootville = tmp_path / "Gootville.otf"
    fake_cardo = tmp_path / "Cardo-Regular.ttf"
    fake_gentium = tmp_path / "GentiumPlus-Regular.ttf"
    for fp in (fake_leipzig, fake_bravura, fake_leland, fake_gootville, fake_cardo, fake_gentium):
        fp.write_bytes(b"")

    reg = jit_verovio.FontRegistry(
        fonts_root=tmp_path,
        staged_smufl_files=(fake_leipzig, fake_bravura, fake_leland, fake_gootville),
        text_standard=(
            jit_verovio.TextFontFamily(family="Cardo", category="text_standard", files=(fake_cardo,)),
            jit_verovio.TextFontFamily(family="Gentium Plus", category="text_standard", files=(fake_gentium,)),
        ),
    )
    for seed in range(1, 40):
        opts, aux = jit_verovio.sample_verovio_options(random.Random(seed), font_registry=reg, n_staves=2)
        stems = {Path(p).stem.lower() for p in aux["font_files"]}
        assert "leipzig" in stems, f"seed={seed} font={opts['font']} missing Leipzig.otf"
        assert "bravura" in stems, f"seed={seed} font={opts['font']} missing Bravura.otf"
        assert "Gentium Plus" in opts["svgCss"] or aux["text_roles"]["harm"] == "Gentium Plus"


def test_verovio_rejects_guitar_tab_and_async_routes_tab_away(tmp_path: Path) -> None:
    """Verovio must reject <sign>TAB</sign> by default, and async_jit_renderer must route TAB away from Verovio."""
    import async_jit_renderer as ajr

    tab_xml = tmp_path / "guitar_tab.musicxml"
    tab_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>\n'
        '  <part id="P1">\n'
        '    <measure number="1"><attributes><divisions>1</divisions>'
        '<time><beats>4</beats><beat-type>4</beat-type></time>'
        '<clef><sign>TAB</sign><line>5</line></clef></attributes>'
        '<note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration><type>whole</type></note>'
        '</measure>\n'
        '    <measure number="2"><note><pitch><step>A</step><octave>3</octave></pitch>'
        '<duration>4</duration><type>whole</type></note></measure>\n'
        '  </part>\n'
        '</score-partwise>\n',
        encoding="utf-8",
    )
    assert jit_verovio.xml_has_tab_clef(tab_xml) is True
    assert ajr._entry_has_tab_clef({"path": str(tab_xml)}) is True
    out_png = tmp_path / "tab_vrv.png"
    assert jit_verovio.render_verovio_page_v2({"path": str(tab_xml)}, out_png, seed=7) is None
    assert not out_png.exists()

    # Verify _render_symbol_soup_item routes TAB away from Verovio when verovio is initially chosen
    called: list[str] = []
    orig_select = ajr.select_symbol_soup_renderer
    orig_build = ajr._build_symbol_soup_entry
    orig_vrv = ajr.render_verovio_page
    orig_hw = ajr.render_hw_sim_page
    try:
        ajr.select_symbol_soup_renderer = lambda *a, **kw: "verovio"  # type: ignore[assignment]
        ajr._build_symbol_soup_entry = lambda **kw: {  # type: ignore[assignment]
            "path": str(tab_xml),
            "format": "musicxml",
            "source": "jit_symbol_soup",
            "symbol_soup_meta": {"n_bars": 2, "n_staves": 1, "clefs": ["staff-guitar-tab"], "features": ["staff-guitar-tab"]},
        }
        ajr.render_verovio_page = lambda *a, **kw: called.append("verovio") or None  # type: ignore[assignment]
        ajr.render_hw_sim_page = lambda *a, **kw: (called.append("hw_sim") or {"renderer": "hw_sim", "meta": {}})  # type: ignore[assignment]
        item, _ = ajr._render_symbol_soup_item(
            rng=random.Random(1),
            out_png=tmp_path / "routed.png",
            draw_seed=1,
            draw_idx=0,
            aser_bin=jit_verovio.DEFAULT_ASER_BIN,
            timeout_sec=10.0,
            allow_hw=True,
            allow_verovio=True,
            allow_musescore=False,
            era_styles=None,
            modern_preset_names=None,
            ms_bin=None,
        )
        assert item is not None and item["renderer"] == "hw_sim"
        assert called == ["hw_sim"], f"Expected TAB to bypass verovio and route to hw_sim, got {called}"
    finally:
        ajr.select_symbol_soup_renderer = orig_select  # type: ignore[assignment]
        ajr._build_symbol_soup_entry = orig_build  # type: ignore[assignment]
        ajr.render_verovio_page = orig_vrv  # type: ignore[assignment]
        ajr.render_hw_sim_page = orig_hw  # type: ignore[assignment]


def test_multipage_symbol_soup_single_page_gt_slicing(tmp_path: Path) -> None:
    """Multi-page Symbol Soup scores must slice bekern GT strictly to visible on-page bars (0 off-page leakage)."""
    import async_jit_renderer as ajr
    import jit_symbol_soup as jss

    if not jit_verovio.DEFAULT_ASER_BIN.is_file():
        pytest.skip("assembly-serialize release binary not built")

    # Find a non-TAB, non-multirest 44-bar 2-staff symbol_soup score
    xml_str = None
    soup_meta = None
    for s in range(100, 140):
        x, m = jss.generate_symbol_soup_musicxml(random.Random(s), n_bars=44, n_staves=2, include_jazz_chords=True)
        if "<sign>TAB</sign>" not in x and "<multiple-rest>" not in x:
            xml_str, soup_meta = x, m
            break
    assert xml_str is not None and soup_meta is not None
    xml_p = tmp_path / "soup44.musicxml"
    xml_p.write_text(xml_str, encoding="utf-8")
    entry = {
        "path": str(xml_p),
        "format": "musicxml",
        "source": "jit_symbol_soup",
        "era": "20c_21c",
        "symbol_soup_meta": soup_meta,
    }

    def _count_bekern_measures(bek: str) -> int:
        return sum(
            1
            for s in bek.split("<sys>")
            for tok in s.split()
            if tok == "bar" or tok.startswith("bar-")
        )

    # 1. Verovio multi-page render (pick a seed that produces >=2 pages)
    vrv_item = None
    for seed in range(10, 40):
        cand = ajr.render_verovio_page(entry, tmp_path / f"vrv_{seed}.png", seed=seed)
        if cand is not None and int(cand["meta"].get("n_pages", 1)) >= 2:
            vrv_item = cand
            break
    assert vrv_item is not None, "Expected >=2-page Verovio render on 44-bar symbol_soup score"
    v_meta = vrv_item["meta"]
    assert v_meta["total_xml_measures"] == 44
    assert 1 <= v_meta["n_page_measures"] < 44
    assert _count_bekern_measures(vrv_item["bekern"]) == v_meta["n_page_measures"]

    # 2. hw_sim single-page render on 44-bar score
    hw_item = ajr.render_hw_sim_page(entry, tmp_path / "hw.png", seed=42, draw_idx=0)
    assert hw_item is not None
    h_meta = hw_item["meta"]
    assert h_meta["total_xml_measures"] == 44
    assert 1 <= h_meta["n_page_measures"] < 44
    assert _count_bekern_measures(hw_item["bekern"]) == h_meta["n_page_measures"]

    # 3. MuseScore multi-page render (if MuseScore 4 binary is installed)
    if ajr.detect_musescore_bin() is not None:
        ms_item = ajr.render_musescore_page(entry, tmp_path / "ms.png", seed=42)
        assert ms_item is not None
        m_meta = ms_item["meta"]
        assert m_meta["total_xml_measures"] == 44
        assert m_meta["n_pages"] >= 2
        assert 1 <= m_meta["n_page_measures"] < 44
        assert _count_bekern_measures(ms_item["bekern"]) == m_meta["n_page_measures"]

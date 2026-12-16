#!/usr/bin/env python3
"""Unit & end-to-end smoke tests for tmp-train/mvd/jit_lilypond.py."""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
import pytest

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import jit_lilypond as jl


MINIMAL_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <work><work-title>JIT LilyPond Smoke</work-title></work>
  <identification>
    <creator type="composer">Test Composer</creator>
  </identification>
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
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>1</duration><type>eighth</type><beam number="1">begin</beam></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>eighth</type><beam number="1">end</beam></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><type>half</type></note>
    </measure>
  </part>
</score-partwise>
"""


def test_detect_lilypond_tools():
    tools = jl.detect_lilypond_tools(probe_version=True)
    assert tools is not None, "GNU LilyPond 2.24.4 should be detected on this machine"
    assert Path(tools.lilypond_bin).is_file()
    assert len(tools.musicxml2ly_cmd) >= 1
    if os.name == "nt":
        assert tools.python_bin is not None and Path(tools.python_bin).is_file()
        assert tools.musicxml2ly_script is not None and Path(tools.musicxml2ly_script).is_file()
        assert tools.musicxml2ly_script.lower().endswith("musicxml2ly.py")
        assert tools.musicxml2ly_cmd == (tools.python_bin, tools.musicxml2ly_script)
    assert tools.version is not None and tools.version.startswith("2.")


def test_discover_lilypond_fonts_staged_and_filtering(tmp_path: Path):
    # 1. Real staged directory (if present on this machine)
    if jl.DEFAULT_LILYPOND_FONTS_DIR.is_dir():
        fonts = jl.discover_lilypond_fonts(jl.DEFAULT_LILYPOND_FONTS_DIR)
        slugs = [f.slug for f in fonts]
        assert "emmentaler" in slugs
        # 12 staged commercial-clean Feta fonts + emmentaler = 13
        assert len(fonts) >= 13
        assert "beethoven" in slugs
        assert "gonville" in slugs
        # Non-Feta SMuFL fonts and denied GPL fonts must NOT be included
        assert "bravura" not in slugs
        assert "ekmelos" not in slugs
        assert "cadence" not in slugs
        assert "lilyjazz" not in slugs
        # Fonts without *-brace.otf fall back cleanly to emmentaler brace
        by_slug = {f.slug: f for f in fonts}
        assert by_slug["beethoven"].brace_slug == "beethoven"
        assert by_slug["lilyboulez"].brace_slug == "emmentaler"

    # 2. Synthetic directory license & Feta filtering test
    good_dir = tmp_path / "cleanfeta"
    good_dir.mkdir()
    (good_dir / "cleanfeta-20.otf").write_bytes(b"OTTO")
    (good_dir / "cleanfeta-brace.otf").write_bytes(b"OTTO")
    (good_dir / "OFL.txt").write_text("SIL Open Font License 1.1", encoding="utf-8")

    gpl_dir = tmp_path / "gplfeta"
    gpl_dir.mkdir()
    (gpl_dir / "gplfeta-20.otf").write_bytes(b"OTTO")
    (gpl_dir / "LICENSE").write_text("GNU General Public License v3", encoding="utf-8")

    denied_dir = tmp_path / "lilyjazz"
    denied_dir.mkdir()
    (denied_dir / "lilyjazz-20.otf").write_bytes(b"OTTO")
    (denied_dir / "OFL.txt").write_text("SIL Open Font License 1.1", encoding="utf-8")

    non_feta = tmp_path / "smuflonly"
    non_feta.mkdir()
    (non_feta / "SmuflOnly.otf").write_bytes(b"OTTO")
    (non_feta / "OFL.txt").write_text("SIL Open Font License 1.1", encoding="utf-8")

    synth_fonts = jl.discover_lilypond_fonts(fonts_dir=tmp_path, include_builtin=True)
    synth_slugs = [f.slug for f in synth_fonts]
    assert synth_slugs == ["emmentaler", "cleanfeta"]
    assert synth_fonts[1].brace_slug == "cleanfeta"


def test_inject_lilypond_style_guarantees():
    raw_ly = (
        '\\version "2.24.4"\n'
        "\\header { title = \"Demo\" }\n"
        "\\layout {\n"
        "  \\context { \\Staff \\RemoveEmptyStaves }\n"
        "  \\context { \\GrandStaff \\RemoveAllEmptyStaves }\n"
        "}\n"
        "\\score { \\new Staff { c'4 d' e' f' } \\layout {} }\n"
    )
    fonts = [
        jl.LilyPondFont(
            slug="beethoven",
            name="Beethoven",
            brace_slug="beethoven",
            font_dir=Path(r"D:\tmp\fonts_10x\lilypond_fonts\beethoven"),
            license="SIL-OFL-1.1",
            style_world="classical_engraving",
        )
    ]
    style_a = jl.sample_lilypond_style(seed=42, fonts=fonts, dpi=200)
    style_b = jl.sample_lilypond_style(seed=42, fonts=fonts, dpi=200)
    assert style_a == style_b

    injected = jl.inject_lilypond_style(raw_ly, style_a)
    assert "tagline = ##f" in injected
    assert "RemoveEmptyStaves" not in injected
    assert "RemoveAllEmptyStaves" not in injected
    assert "\\pointAndClickOff" in injected
    assert "#(set-global-staff-size " in injected
    assert "#(set-paper-size " in injected
    assert 'set-global-fonts' in injected
    assert '#:music "beethoven"' in injected
    assert "StaffSymbol.thickness" in injected
    assert "Stem.thickness" in injected
    assert "Beam.beam-thickness" in injected
    # Footer tagline override appears after the original \header block
    assert injected.rfind("tagline = ##f") > injected.find('title = "Demo"')


def test_hard_timeout_kills_process():
    with pytest.raises(subprocess.TimeoutExpired):
        jl._run_with_hard_timeout(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout_sec=0.6,
        )


def test_render_musicxml_lilypond_smoke_e2e(tmp_path: Path):
    tools = jl.detect_lilypond_tools(probe_version=True)
    if tools is None:
        pytest.skip("LilyPond not installed")

    fonts = jl.discover_lilypond_fonts()
    # Pick a staged Feta font if available so we exercise -I font_dir too
    staged = [f for f in fonts if f.font_dir is not None]
    test_fonts = [staged[0]] if staged else fonts

    before_tmp = set(Path(tempfile.gettempdir()).glob("ly_jit_*"))
    res = jl.render_musicxml_lilypond(
        MINIMAL_MUSICXML,
        seed=1337,
        out_dir=tmp_path,
        stem="smoke_e2e",
        dpi=200,
        tools=tools,
        fonts=test_fonts,
    )
    after_tmp = set(Path(tempfile.gettempdir()).glob("ly_jit_*"))

    assert res is not None, "End-to-end LilyPond render returned None"
    assert after_tmp == before_tmp, "Isolated temp dir was not cleaned up"
    assert res["n_pages"] == 1
    assert res["renderer"] == "lilypond"
    assert res["render_ms"] > 0

    png_path = Path(res["page_paths"][0])
    assert png_path.is_file()
    with Image.open(png_path) as im:
        assert im.mode == "RGB"
        w, h = im.size
        assert w >= 1024 and h >= 512
        arr = np.asarray(im, dtype=np.uint8)

    # White background check (corners must be pure white)
    assert tuple(int(c) for c in arr[0, 0]) == (255, 255, 255)
    assert tuple(int(c) for c in arr[-1, -1]) == (255, 255, 255)

    # Non-blank ink check (significant dark notation pixels present)
    dark_pixels = int((arr.mean(axis=2) < 180).sum())
    assert dark_pixels > 500, f"Expected non-blank engraved score, got only {dark_pixels} dark px"

    print(
        f"\n[LilyPond E2E] version={res['lilypond_version']} font={res['meta']['font']} "
        f"size={w}x{h} dark_px={dark_pixels} "
        f"total={res['render_ms']}ms (m2l={res['musicxml2ly_ms']}ms, "
        f"ly={res['lilypond_ms']}ms, ras={res['raster_ms']}ms)"
    )


TRIPLET_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <work><work-title>Triplet and Church Rest Smoke</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Violin</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>6</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>2</duration><type>eighth</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">begin</beam>
        <notations><tuplet type="start" bracket="yes"/></notations>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>2</duration><type>eighth</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">continue</beam>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>2</duration><type>eighth</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <beam number="1">end</beam>
        <notations><tuplet type="stop"/></notations>
      </note>
      <note>
        <pitch><step>F</step><octave>5</octave></pitch>
        <duration>6</duration><type>quarter</type>
      </note>
      <note>
        <pitch><step>G</step><octave>5</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <notations><tuplet type="start" bracket="yes"/></notations>
      </note>
      <note>
        <pitch><step>A</step><octave>5</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
      </note>
      <note>
        <pitch><step>B</step><octave>5</octave></pitch>
        <duration>4</duration><type>quarter</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <notations><tuplet type="stop"/></notations>
      </note>
    </measure>
    <measure number="2">
      <attributes>
        <measure-style><multiple-rest>4</multiple-rest></measure-style>
      </attributes>
      <note><rest measure="yes"/><duration>24</duration></note>
    </measure>
    <measure number="3">
      <note><rest measure="yes"/><duration>24</duration></note>
    </measure>
    <measure number="4">
      <note><rest measure="yes"/><duration>24</duration></note>
    </measure>
    <measure number="5">
      <note><rest measure="yes"/><duration>24</duration></note>
    </measure>
  </part>
</score-partwise>
"""


def test_tuplet_style_and_church_rests_sampling_distribution():
    fonts = [
        jl.LilyPondFont(
            slug="emmentaler",
            name="Emmentaler",
            brace_slug="emmentaler",
            font_dir=None,
            license="GPL-3.0-with-font-exception",
            style_world="standard_lilypond",
        )
    ]
    n = 2000
    vis_counts = {"##t": 0, "#'if-no-beam": 0, "##f": 0}
    slur_true = 0
    dir_counts = {None: 0, "#UP": 0, "#DOWN": 0}
    txt_counts = {"default": 0, "fraction": 0, "fraction_note": 0}
    shape_counts = {"#'italic": 0, "#'upright": 0}
    series_counts = {"#'medium": 0, "#'bold": 0}
    church_true = 0

    for seed in range(n):
        st = jl.sample_lilypond_style(seed=seed, fonts=fonts, dpi=200)
        ts = st.tuplet_style
        assert 0.8 <= ts.thickness <= 2.2
        assert 0.0 <= ts.edge_height <= 1.2
        assert 0.0 <= ts.bracket_flare <= 0.45
        assert 0.6 <= ts.padding <= 1.8
        assert -2.0 <= ts.font_size <= 2.0

        vis_counts[ts.bracket_visibility] += 1
        slur_true += int(ts.tuplet_slur)
        dir_counts[ts.direction] += 1
        txt_counts[ts.number_text_mode] += 1
        shape_counts[ts.font_shape] += 1
        series_counts[ts.font_series] += 1
        church_true += int(st.church_rests)

    assert abs(vis_counts["##t"] / n - 0.35) < 0.04
    assert abs(vis_counts["#'if-no-beam"] / n - 0.45) < 0.04
    assert abs(vis_counts["##f"] / n - 0.20) < 0.04
    assert abs(slur_true / n - 0.25) < 0.04
    assert abs(dir_counts[None] / n - 0.60) < 0.04
    assert abs(dir_counts["#UP"] / n - 0.20) < 0.04
    assert abs(dir_counts["#DOWN"] / n - 0.20) < 0.04
    assert abs(txt_counts["default"] / n - 0.65) < 0.04
    assert abs(txt_counts["fraction"] / n - 0.25) < 0.04
    assert abs(txt_counts["fraction_note"] / n - 0.10) < 0.03
    assert abs(shape_counts["#'italic"] / n - 0.55) < 0.04
    assert abs(shape_counts["#'upright"] / n - 0.45) < 0.04
    assert series_counts["#'medium"] > 700 and series_counts["#'bold"] > 700
    assert abs(church_true / n - 0.25) < 0.04


def test_inject_tuplet_style_and_church_rests_modes():
    raw_ly = '\\version "2.24.4"\n\\score { \\new Staff { \\tuplet 3/2 { c\'8 d\' e\' } } \\layout {} }\n'
    fonts = [
        jl.LilyPondFont(
            slug="emmentaler",
            name="Emmentaler",
            brace_slug="emmentaler",
            font_dir=None,
            license="GPL-3.0-with-font-exception",
            style_world="standard_lilypond",
        )
    ]
    base = jl.sample_lilypond_style(seed=7, fonts=fonts, dpi=200)

    # Mode 1: tuplet-slur + append-note-wrapper + upright/bold + #UP + church rests (#8)
    s_slur = replace(
        base,
        tuplet_style=jl.TupletStyle(
            bracket_visibility="##t",
            tuplet_slur=True,
            thickness=1.85,
            edge_height=0.95,
            bracket_flare=0.35,
            padding=1.40,
            direction="#UP",
            number_text_mode="fraction_note",
            font_shape="#'upright",
            font_series="#'bold",
            font_size=1.25,
        ),
        church_rests=True,
    )
    ly_slur = jl.inject_lilypond_style(raw_ly, s_slur)
    assert "\\context {\n    \\Voice\n" in ly_slur
    assert "\\override TupletBracket.bracket-visibility = ##t" in ly_slur
    assert "\\override TupletBracket.tuplet-slur = ##t" in ly_slur
    assert "\\override TupletBracket.thickness = #1.85" in ly_slur
    assert "\\override TupletBracket.edge-height = #'(0.95 . 0.95)" in ly_slur
    assert "\\override TupletBracket.bracket-flare = #'(0.35 . 0.35)" in ly_slur
    assert "\\override TupletBracket.padding = #1.40" in ly_slur
    assert "\\override TupletBracket.direction = #UP" in ly_slur
    assert (
        "\\override TupletNumber.text = "
        "#(tuplet-number::append-note-wrapper tuplet-number::calc-fraction-text (ly:make-duration 3 0))"
    ) in ly_slur
    assert "\\override TupletNumber.font-shape = #'upright" in ly_slur
    assert "\\override TupletNumber.font-series = #'bold" in ly_slur
    assert "\\override TupletNumber.font-size = #1.25" in ly_slur
    assert "\\override MultiMeasureRest.expand-limit = #8" in ly_slur

    # Mode 2: calc-fraction-text + #'if-no-beam + #DOWN + italic/medium + H-bar (#1)
    s_frac = replace(
        base,
        tuplet_style=jl.TupletStyle(
            bracket_visibility="#'if-no-beam",
            tuplet_slur=False,
            thickness=0.90,
            edge_height=0.0,
            bracket_flare=0.0,
            padding=0.65,
            direction="#DOWN",
            number_text_mode="fraction",
            font_shape="#'italic",
            font_series="#'medium",
            font_size=-1.50,
        ),
        church_rests=False,
    )
    ly_frac = jl.inject_lilypond_style(raw_ly, s_frac)
    assert "\\override TupletBracket.bracket-visibility = #'if-no-beam" in ly_frac
    assert "\\override TupletBracket.tuplet-slur = ##f" in ly_frac
    assert "\\override TupletBracket.direction = #DOWN" in ly_frac
    assert "\\override TupletNumber.text = #tuplet-number::calc-fraction-text" in ly_frac
    assert "\\override TupletNumber.font-shape = #'italic" in ly_frac
    assert "\\override TupletNumber.font-series = #'medium" in ly_frac
    assert "\\override MultiMeasureRest.expand-limit = #1" in ly_frac

    # Mode 3: neutral direction + default denominator text -> neither override emitted
    s_def = replace(
        base,
        tuplet_style=jl.TupletStyle(
            bracket_visibility="##f",
            tuplet_slur=False,
            direction=None,
            number_text_mode="default",
        ),
        church_rests=False,
    )
    ly_def = jl.inject_lilypond_style(raw_ly, s_def)
    assert "\\override TupletBracket.bracket-visibility = ##f" in ly_def
    assert "TupletBracket.direction" not in ly_def
    assert "TupletNumber.text" not in ly_def


def test_render_musicxml_triplet_all_tuplet_modes_e2e(tmp_path: Path):
    tools = jl.detect_lilypond_tools(probe_version=True)
    if tools is None:
        pytest.skip("LilyPond not installed")

    builtin_only = [
        jl.LilyPondFont(
            slug="emmentaler",
            name="Emmentaler",
            brace_slug="emmentaler",
            font_dir=None,
            license="GPL-3.0-with-font-exception",
            style_world="standard_lilypond",
        )
    ]
    base = jl.sample_lilypond_style(seed=101, fonts=builtin_only, dpi=200)

    modes = [
        (
            "slur_fracnote_upright_bold_church",
            replace(
                base,
                tuplet_style=jl.TupletStyle(
                    bracket_visibility="##t",
                    tuplet_slur=True,
                    thickness=1.9,
                    edge_height=0.8,
                    bracket_flare=0.3,
                    padding=1.2,
                    direction="#UP",
                    number_text_mode="fraction_note",
                    font_shape="#'upright",
                    font_series="#'bold",
                    font_size=1.0,
                ),
                church_rests=True,
            ),
        ),
        (
            "ifnobeam_fraction_italic_medium_hbar",
            replace(
                base,
                tuplet_style=jl.TupletStyle(
                    bracket_visibility="#'if-no-beam",
                    tuplet_slur=False,
                    thickness=1.1,
                    edge_height=0.5,
                    bracket_flare=0.1,
                    padding=0.8,
                    direction="#DOWN",
                    number_text_mode="fraction",
                    font_shape="#'italic",
                    font_series="#'medium",
                    font_size=-1.0,
                ),
                church_rests=False,
            ),
        ),
        (
            "hidden_default_neutral_upright_bold",
            replace(
                base,
                tuplet_style=jl.TupletStyle(
                    bracket_visibility="##f",
                    tuplet_slur=False,
                    thickness=0.85,
                    edge_height=0.0,
                    bracket_flare=0.0,
                    padding=0.6,
                    direction=None,
                    number_text_mode="default",
                    font_shape="#'upright",
                    font_series="#'bold",
                    font_size=0.0,
                ),
                church_rests=True,
            ),
        ),
    ]

    # 1. Verify raw LilyPond 2.24.4 compilation with --loglevel=WARN produces zero
    #    syntax, Guile, or property type-check errors/warnings on musicxml2ly output.
    xml_file = tmp_path / "triplet.musicxml"
    xml_file.write_text(TRIPLET_MUSICXML, encoding="utf-8")
    raw_ly = tmp_path / "triplet_raw.ly"
    m2l_res = jl._run_with_hard_timeout(
        [
            *tools.musicxml2ly_cmd,
            "--no-page-layout",
            "--nd",
            "--nrp",
            "--loglevel=ERROR",
            "-o",
            str(raw_ly),
            str(xml_file),
        ],
        timeout_sec=10.0,
        cwd=tmp_path,
    )
    assert m2l_res.returncode == 0 and raw_ly.is_file()
    raw_ly_text = raw_ly.read_text(encoding="utf-8")

    for name, style_cfg in modes:
        styled_ly = tmp_path / f"{name}.ly"
        styled_ly.write_text(jl.inject_lilypond_style(raw_ly_text, style_cfg), encoding="utf-8")
        ly_res = jl._run_with_hard_timeout(
            [
                tools.lilypond_bin,
                "-dbackend=svg",
                "-dno-point-and-click",
                "--loglevel=WARN",
                "-o",
                str(tmp_path / f"chk_{name}"),
                str(styled_ly),
            ],
            timeout_sec=15.0,
            cwd=tmp_path,
        )
        assert ly_res.returncode == 0, f"LilyPond failed for {name}: {ly_res.stderr}"
        # Filter out benign 'ignoring unsupported formats (pdf)' emitted when -dbackend=svg is set
        bad_lines = [
            ln
            for ln in (ly_res.stderr or "").splitlines()
            if ln.strip() and "ignoring unsupported formats" not in ln.lower()
        ]
        assert not bad_lines, f"Unexpected LilyPond/Guile warnings for {name}: {bad_lines}"

        # 2. Verify full end-to-end render_musicxml_lilypond + metadata recording
        out_sub = tmp_path / f"e2e_{name}"
        res = jl.render_musicxml_lilypond(
            TRIPLET_MUSICXML,
            seed=101,
            out_dir=out_sub,
            stem=name,
            dpi=200,
            tools=tools,
            style_override=style_cfg,
        )
        assert res is not None, f"render_musicxml_lilypond returned None for {name}"
        assert res["n_pages"] >= 1
        assert res["meta"]["church_rests"] is style_cfg.church_rests
        assert res["meta"]["tuplet_style"]["tuplet_slur"] is style_cfg.tuplet_style.tuplet_slur
        assert res["meta"]["tuplet_style"]["number_text_mode"] == style_cfg.tuplet_style.number_text_mode
        assert res["meta"]["tuplet_style"]["bracket_visibility"] == style_cfg.tuplet_style.bracket_visibility
        assert res["meta"]["tuplet_style"]["font_shape"] == style_cfg.tuplet_style.font_shape
        assert res["meta"]["tuplet_style"]["font_series"] == style_cfg.tuplet_style.font_series
        png_path = Path(res["page_paths"][0])
        assert png_path.is_file()
        with Image.open(png_path) as im:
            arr = np.asarray(im, dtype=np.uint8)
            assert int((arr.mean(axis=2) < 180).sum()) > 500


def test_v63_optical_staff_size_and_engraving_distributions():
    fonts = [
        jl.LilyPondFont(
            slug="emmentaler",
            name="Emmentaler",
            brace_slug="emmentaler",
            font_dir=None,
            license="GPL-3.0-with-font-exception",
            style_world="standard_lilypond",
        )
    ]
    n = 2000
    min_staff = 999.0
    max_staff = 0.0
    flat_beam = 0
    french_beam = 0
    flag_counts = {
        "default": 0,
        "#modern-straight-flag": 0,
        "#old-straight-flag": 0,
        "#flat-flag": 0,
    }
    rect_trem = 0
    dashed_slur = 0
    key_cancel_false = 0
    numeric_ts = 0
    classical_rest = 0
    reh_counts = {
        "#format-mark-box-letters": 0,
        "#format-mark-circle-letters": 0,
        "#format-mark-letters": 0,
    }
    bnum_counts = {"system_start": 0, "every_1": 0, "every_5": 0, "every_10": 0}
    slash_sep = 0
    extra_nat = 0
    acc_whiteout = 0
    avoid_slur_seen = set()
    stem_shift_seen = set()
    pedal_seen = set()
    merge_diff = 0

    for seed in range(n):
        st = jl.sample_lilypond_style(seed=seed, fonts=fonts, dpi=200)
        min_staff = min(min_staff, st.staff_size)
        max_staff = max(max_staff, st.staff_size)
        assert 11.0 <= st.staff_size <= 26.0
        assert st.beam_damping == 100000.0 or (0.6 <= st.beam_damping <= 2.5)
        assert 0.85 <= st.stem_length_fraction <= 1.18
        assert 0.15 <= st.stem_tremolo_slope <= 0.50
        assert 1.0 <= st.slur_thickness <= 2.2
        assert 1.2 <= st.slur_height_limit <= 3.0
        assert -0.8 <= st.slur_eccentricity <= 0.8
        assert 1.0 <= st.tie_thickness <= 2.2
        assert 0.8 <= st.tie_height_limit <= 1.8
        assert 0.4 <= st.hairpin_height <= 1.0
        assert 1.0 <= st.volta_bracket_thickness <= 2.2
        assert 1.2 <= st.volta_bracket_edge_height <= 2.6
        assert 0.18 <= st.ledger_length_fraction <= 0.45

        flat_beam += int(st.beam_damping >= 1000.0)
        french_beam += int(st.beam_french_beaming)
        flag_counts[st.flag_stencil] += 1
        rect_trem += int(st.stem_tremolo_style == "#'rectangle")
        dashed_slur += int(st.slur_dashed)
        key_cancel_false += int(not st.print_key_cancellation)
        numeric_ts += int(st.numeric_time_signature)
        classical_rest += int(st.rest_style == "#'classical")
        reh_counts[st.rehearsal_mark_formatter] += 1
        bnum_counts[st.bar_number_visibility] += 1
        slash_sep += int(st.system_separator_slash)
        extra_nat += int(st.extra_natural)
        acc_whiteout += int(st.accidental_whiteout)
        avoid_slur_seen.add(st.script_avoid_slur)
        stem_shift_seen.add(st.script_toward_stem_shift)
        pedal_seen.add(st.pedal_sustain_style)
        merge_diff += int(st.merge_differently_headed)

        if seed < 20:
            mv6 = jl.build_lilypond_micro_v6(st)
            assert mv6["schema"] == "micro_v6"
            assert mv6["renderer"] == "jit_lilypond"
            assert mv6["hide_empty_staves"] is False
            assert mv6["gt_invariance_ok"] is True
            for req_k in (
                "m0_bracket", "m1_beam_slope", "m1_french_beaming", "m1_flag_style",
                "m2_slur_curve", "m2_slur_line", "m2_hairpin_aperture",
                "m3_key_cancel", "m3_meter_style", "m4_qrest_style", "m4_mmrest_style",
                "m5_caut_acc", "m5_acc_whiteout", "m6_staccato", "m7_pedal_style",
                "m9_notehead_var", "m9_unison_mode", "m10_divider", "m10_mnum", "m10_reh_style",
            ):
                assert req_k in mv6

    # Full 11.0..26.0 pt range spanning all 8 Emmentaler optical masters (E1)
    assert min_staff <= 11.2, f"Expected min staff_size <= 11.2, got {min_staff}"
    assert max_staff >= 25.8, f"Expected max staff_size >= 25.8, got {max_staff}"

    assert abs(flat_beam / n - 0.12) < 0.03
    assert abs(french_beam / n - 0.20) < 0.035
    assert abs(flag_counts["#modern-straight-flag"] / n - 0.15) < 0.03
    assert abs(flag_counts["#old-straight-flag"] / n - 0.08) < 0.025
    assert abs(flag_counts["#flat-flag"] / n - 0.05) < 0.02
    assert abs(rect_trem / n - 0.30) < 0.04
    assert abs(dashed_slur / n - 0.05) < 0.02
    assert abs(key_cancel_false / n - 0.35) < 0.04
    assert abs(numeric_ts / n - 0.50) < 0.04
    assert abs(classical_rest / n - 0.15) < 0.03
    assert all(c > 200 for c in reh_counts.values())
    assert all(c > 180 for c in bnum_counts.values())
    assert abs(slash_sep / n - 0.25) < 0.04
    assert abs(extra_nat / n - 0.35) < 0.04
    assert abs(acc_whiteout / n - 0.15) < 0.03
    assert avoid_slur_seen == {"#'inside", "#'outside", "#'around"}
    assert stem_shift_seen == {0.0, 0.5, 1.0}
    assert pedal_seen == {"#'text", "#'bracket", "#'mixed"}
    assert abs(merge_diff / n - 0.50) < 0.04


def test_v63_lilypond_all_overrides_zero_warnings_e2e(tmp_path: Path):
    tools = jl.detect_lilypond_tools(probe_version=True)
    if tools is None:
        pytest.skip("LilyPond not installed")

    builtin_only = [
        jl.LilyPondFont(
            slug="emmentaler",
            name="Emmentaler",
            brace_slug="emmentaler",
            font_dir=None,
            license="GPL-3.0-with-font-exception",
            style_world="standard_lilypond",
        )
    ]
    base = jl.sample_lilypond_style(seed=2026, fonts=builtin_only, dpi=200)

    rich_ly = r"""\version "2.24.4"
\score {
  \new GrandStaff <<
    \new Staff {
      \key d \major \time 4/4
      \mark \default
      c''8( d'' e'' f'') g''4:16-. r4 |
      \key c \major
      cis''4~ cis''4\< c''4\! r4 |
      \repeat volta 2 { c''4 d'' e'' f'' }
      \alternative { { g''1 } { c''1 } }
    }
    \new Staff {
      \clef bass \key d \major
      c2\sustainOn g2\sustainOff |
      \key c \major
      c1 |
      \repeat volta 2 { c4 d e f }
      \alternative { { g1 } { c1 } }
    }
  >>
  \layout {}
}
"""

    extreme_styles = [
        (
            "opt11_flat_modern_rect_dashed_classical_box_ev1",
            replace(
                base,
                staff_size=11.0,
                beam_damping=100000.0,
                beam_french_beaming=True,
                stem_length_fraction=0.85,
                flag_stencil="#modern-straight-flag",
                stem_tremolo_slope=0.18,
                stem_tremolo_style="#'rectangle",
                slur_thickness=2.20,
                slur_height_limit=3.00,
                slur_eccentricity=0.75,
                slur_dashed=True,
                tie_thickness=2.10,
                tie_height_limit=1.75,
                hairpin_height=0.45,
                print_key_cancellation=False,
                numeric_time_signature=True,
                rest_style="#'classical",
                volta_bracket_thickness=2.10,
                volta_bracket_edge_height=2.50,
                rehearsal_mark_formatter="#format-mark-box-letters",
                bar_number_visibility="every_1",
                system_separator_slash=True,
                extra_natural=True,
                accidental_whiteout=True,
                script_avoid_slur="#'inside",
                script_toward_stem_shift=0.0,
                pedal_sustain_style="#'mixed",
                ledger_length_fraction=0.44,
                merge_differently_headed=True,
            ),
        ),
        (
            "opt26_steep_oldstraight_circle_ev5_bracket",
            replace(
                base,
                staff_size=26.0,
                beam_damping=0.65,
                beam_french_beaming=False,
                stem_length_fraction=1.18,
                flag_stencil="#old-straight-flag",
                stem_tremolo_slope=0.48,
                stem_tremolo_style="default",
                slur_thickness=1.05,
                slur_height_limit=1.25,
                slur_eccentricity=-0.75,
                slur_dashed=False,
                tie_thickness=1.05,
                tie_height_limit=0.85,
                hairpin_height=0.98,
                print_key_cancellation=True,
                numeric_time_signature=False,
                rest_style="default",
                volta_bracket_thickness=1.05,
                volta_bracket_edge_height=1.25,
                rehearsal_mark_formatter="#format-mark-circle-letters",
                bar_number_visibility="every_5",
                system_separator_slash=False,
                extra_natural=False,
                accidental_whiteout=False,
                script_avoid_slur="#'outside",
                script_toward_stem_shift=1.0,
                pedal_sustain_style="#'bracket",
                ledger_length_fraction=0.19,
                merge_differently_headed=False,
            ),
        ),
        (
            "opt18_damped_flatflag_plain_ev10_text",
            replace(
                base,
                staff_size=18.0,
                beam_damping=2.45,
                beam_french_beaming=True,
                stem_length_fraction=1.02,
                flag_stencil="#flat-flag",
                stem_tremolo_slope=0.30,
                stem_tremolo_style="#'rectangle",
                slur_dashed=False,
                rehearsal_mark_formatter="#format-mark-letters",
                bar_number_visibility="every_10",
                system_separator_slash=True,
                script_avoid_slur="#'around",
                script_toward_stem_shift=0.5,
                pedal_sustain_style="#'text",
            ),
        ),
    ]

    for name, st in extreme_styles:
        styled_ly = tmp_path / f"{name}.ly"
        styled_ly.write_text(jl.inject_lilypond_style(rich_ly, st), encoding="utf-8")
        ly_res = jl._run_with_hard_timeout(
            [
                tools.lilypond_bin,
                "-dbackend=svg",
                "-dno-point-and-click",
                "--loglevel=WARN",
                "-o",
                str(tmp_path / f"out_{name}"),
                str(styled_ly),
            ],
            timeout_sec=15.0,
            cwd=tmp_path,
        )
        assert ly_res.returncode == 0, f"LilyPond failed for {name}: {ly_res.stderr}"
        bad_lines = [
            ln
            for ln in (ly_res.stderr or "").splitlines()
            if ln.strip() and "ignoring unsupported formats" not in ln.lower()
        ]
        assert not bad_lines, f"Unexpected LilyPond/Guile warnings for {name}: {bad_lines}"

    # Verify render_musicxml_lilypond attaches canonical meta["micro_v6"]
    res = jl.render_musicxml_lilypond(
        MINIMAL_MUSICXML,
        seed=2026,
        out_dir=tmp_path / "e2e_v63",
        stem="v63_meta",
        dpi=200,
        tools=tools,
        style_override=extreme_styles[0][1],
    )
    assert res is not None
    mv6 = res["meta"]["micro_v6"]
    assert mv6["schema"] == "micro_v6"
    assert mv6["renderer"] == "jit_lilypond"
    assert mv6["hide_empty_staves"] is False
    assert mv6["gt_invariance_ok"] is True
    assert mv6["m1_beam_slope"] == "flat"
    assert mv6["m1_french_beaming"] is True
    assert mv6["m1_flag_style"] == "modern-straight-flag"
    assert mv6["m2_slur_line"] == "dashed"
    assert mv6["m3_key_cancel"] is False
    assert mv6["m3_meter_style"] == "numeric"
    assert mv6["m4_qrest_style"] == "classical"
    assert mv6["m5_acc_whiteout"] is True
    assert mv6["m7_pedal_style"] == "mixed"
    assert mv6["m10_divider"] == "slash"
    assert mv6["m10_mnum"] == "every_1"
    assert mv6["m10_reh_style"] == "box"


def test_operational_guards_no_page_layout_tagline_and_key_zero_cancel():
    # 1. Operational guard: build_musicxml2ly_cmd ALWAYS includes --no-page-layout
    fake_tools = jl.LilyPondTools(
        lilypond_bin="lilypond",
        musicxml2ly_cmd=("python.exe", "musicxml2ly.py"),
    )
    cmd = jl.build_musicxml2ly_cmd(fake_tools, "out.ly", "in.musicxml")
    assert "--no-page-layout" in cmd

    # 2. Operational guard: key+0 modulation NEVER emits printKeyCancellation = ##f
    ly_mod_c_major = (
        '\\version "2.24.4"\n'
        '\\score { \\new Staff { \\key d \\major d\'4 e\' f\' g\' | \\key c \\major c\'1 } \\layout {} }\n'
    )
    ly_mod_a_minor = (
        '\\version "2.24.4"\n'
        '\\score { \\new Staff { \\key g \\major g\'1 | \\key a \\minor a\'1 } \\layout {} }\n'
    )
    ly_no_mod_zero = (
        '\\version "2.24.4"\n'
        '\\score { \\new Staff { \\key g \\major g\'1 | \\key d \\major d\'1 } \\layout {} }\n'
    )
    assert jl.ly_modulates_to_key_zero(ly_mod_c_major) is True
    assert jl.ly_modulates_to_key_zero(ly_mod_a_minor) is True
    assert jl.ly_modulates_to_key_zero(ly_no_mod_zero) is False

    fonts = [
        jl.LilyPondFont(
            slug="emmentaler",
            name="Emmentaler",
            brace_slug="emmentaler",
            font_dir=None,
            license="GPL-3.0-with-font-exception",
            style_world="standard_lilypond",
        )
    ]
    st_off = replace(jl.sample_lilypond_style(seed=123, fonts=fonts, dpi=200), print_key_cancellation=False)

    inj_c = jl.inject_lilypond_style(ly_mod_c_major, st_off)
    assert "printKeyCancellation = ##t" in inj_c
    assert "printKeyCancellation = ##f" not in inj_c
    assert "tagline = ##f" in inj_c

    inj_a = jl.inject_lilypond_style(ly_mod_a_minor, st_off)
    assert "printKeyCancellation = ##t" in inj_a
    assert "printKeyCancellation = ##f" not in inj_a

    inj_non_zero = jl.inject_lilypond_style(ly_no_mod_zero, st_off)
    assert "printKeyCancellation = ##f" in inj_non_zero


def test_lilypond_13_page_sizes_g1_manifold_and_extended_overrides():
    # 1. Verify >= 12 standard page sizes including all required presets
    assert len(jl.LILYPOND_PAPER_PRESETS) >= 12
    preset_names = {p[0] for p in jl.LILYPOND_PAPER_PRESETS}
    for req_p in (
        "A4", "Letter", "B4", "A5", "Octavo", "Folio",
        "march_card", "pew_6x9", "oblong_9x6", "concert_9x12", "concert_10x13",
    ):
        assert req_p in preset_names, f"Missing LilyPond paper preset: {req_p}"

    fonts = [
        jl.LilyPondFont(
            slug="emmentaler",
            name="Emmentaler",
            brace_slug="emmentaler",
            font_dir=None,
            license="GPL-3.0-with-font-exception",
            style_world="standard_lilypond",
        )
    ]

    # 2. Verify G1 70/20/10 manifold distribution & reachability of all 13 page sizes
    n = 2000
    mode_counts = {"archetype": 0, "interp": 0, "uncoupled": 0}
    seen_presets = set()
    spacing_counts = {"cramped": 0, "normal": 0, "stretched": 0}
    crowded_count = 0
    subdiv_count = 0
    stemlet_count = 0
    autobeam_off_count = 0
    arp_curved_count = 0

    for seed in range(n):
        st = jl.sample_lilypond_style(seed=50000 + seed, fonts=fonts, dpi=200)
        mode_counts[st.manifold_mode] += 1
        seen_presets.add(st.paper_preset)
        spacing_counts[st.spacing_regime] += 1
        crowded_count += int(st.crowded_skyline)
        subdiv_count += int(st.subdivide_beams)
        stemlet_count += int(st.stemlet_length > 0.0)
        autobeam_off_count += int(st.auto_beam_off)
        arp_curved_count += int(st.arpeggio_curved)

        if seed < 25:
            mv6 = jl.build_lilypond_micro_v6(st)
            assert mv6["manifold_mode"] == st.manifold_mode
            assert mv6["archetype_id"] == st.archetype_id
            for k in (
                "m1_subdivide_beams", "m1_stemlet", "m1_vocal_auto_beam_off",
                "m2_gliss_style", "m3_clef_allograph", "m3_barline_style",
                "m6_dyn_style", "m6_ottava_style", "m6_breath_style",
                "m7_arp_style", "g2_spacing_regime", "g3_crowded_skyline",
            ):
                assert k in mv6

    assert abs(mode_counts["archetype"] / n - 0.70) < 0.04
    assert abs(mode_counts["interp"] / n - 0.20) < 0.04
    assert abs(mode_counts["uncoupled"] / n - 0.10) < 0.03
    assert seen_presets == preset_names
    assert spacing_counts["cramped"] / n >= 0.18
    assert spacing_counts["stretched"] / n >= 0.14
    assert 0.15 <= crowded_count / n <= 0.35
    assert subdiv_count / n >= 0.18
    assert stemlet_count / n >= 0.14
    assert autobeam_off_count / n >= 0.10
    assert 0.10 <= arp_curved_count / n <= 0.22

    # 3. Verify all new \paper and \layout overrides are emitted in injected .ly
    raw_ly = '\\version "2.24.4"\n\\score { \\new Staff { c\'4 d\' e\' f\' } \\layout {} }\n'
    st_custom = replace(
        jl.sample_lilypond_style(seed=42, fonts=fonts, dpi=200),
        paper_preset="concert_10x13",
        paper_size="concert_10x13",
        width_mm=254.0,
        height_mm=330.0,
        is_landscape=False,
        subdivide_beams=True,
        stemlet_length=0.75,
        auto_beam_off=True,
        crowded_skyline=True,
        glissando_style="#'zigzag",
        dynamic_spanner_style="#'dashed-line",
        ottava_style="#'dotted-line",
        breathing_sign_style="tickmark",
        arpeggio_curved=True,
        clef_transposition_style="#'parenthesized",
        repeat_bar_style="winged",
        span_bar_style="broken_vocal",
    )
    inj = jl.inject_lilypond_style(raw_ly, st_custom)
    for needle in (
        '#(set! paper-alist (cons \'("concert_10x13"',
        '#(set-paper-size "concert_10x13")',
        "indent = ",
        "short-indent = ",
        "subdivideBeams = ##t",
        "\\override Stem.stemlet-length = #0.75",
        "autoBeaming = ##f",
        "SpacingSpanner.common-shortest-duration",
        "VerticalAxisGroup.staff-staff-spacing.padding",
        "TieColumn.padding",
        "Glissando.style = #'zigzag",
        "DynamicTextSpanner.style = #'dashed-line",
        "OttavaBracket.style = #'dotted-line",
        "BreathingSign.text",
        "PianoPedalBracket.edge-height",
        "PianoPedalBracket.bracket-flare",
        "Arpeggio.stencil = #ly:arpeggio::brew-chord-slur",
        "DotColumn.padding",
        "RestCollision.minimum-distance",
        "clefTranspositionStyle = #'parenthesized",
        'startRepeatBarType = "[|:"',
        "SpanBar.break-visibility = #all-invisible",
        "tagline = ##f",
    ):
        assert needle in inj, f"Expected override missing from injected .ly: {needle}"


def _build_long_multistaff_musicxml(n_measures: int = 60, n_staves: int = 2) -> str:
    """Build a valid multi-measure, multi-staff MusicXML score for slicing & Cairo tests."""
    attr_m1 = (
        "<attributes>"
        "<divisions>2</divisions>"
        "<key><fifths>2</fifths></key>"
        "<time><beats>4</beats><beat-type>4</beat-type></time>"
        + (f"<staves>{n_staves}</staves>" if n_staves > 1 else "")
        + '<clef number="1"><sign>G</sign><line>2</line></clef>'
        + ('<clef number="2"><sign>F</sign><line>4</line></clef>' if n_staves >= 2 else "")
        + "</attributes>"
    )
    measures: list[str] = []
    for m in range(1, n_measures + 1):
        extra_attr = ""
        if m == 1:
            extra_attr = attr_m1
        elif m == 10:
            extra_attr = "<attributes><key><fifths>-1</fifths></key></attributes>"
        pr_tag = '<print new-page="yes"/>' if m in (15, 30, 45) else ""
        note_s1 = (
            "<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>half</type>"
            + ("<staff>1</staff>" if n_staves > 1 else "")
            + "</note>"
            "<note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><type>half</type>"
            + ("<staff>1</staff>" if n_staves > 1 else "")
            + "</note>"
        )
        note_s2 = ""
        if n_staves >= 2:
            note_s2 = (
                "<backup><duration>8</duration></backup>"
                "<note><pitch><step>D</step><octave>3</octave></pitch><duration>8</duration>"
                "<type>whole</type><staff>2</staff></note>"
            )
        measures.append(f'<measure number="{m}">{pr_tag}{extra_attr}{note_s1}{note_s2}</measure>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        '  <credit page="1"><credit-words>Long Test Title</credit-words></credit>\n'
        '  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>\n'
        '  <part id="P1">\n'
        + "\n".join(measures)
        + "\n  </part>\n</score-partwise>\n"
    )


def test_collect_lilypond_pngs_ordering(tmp_path: Path):
    # Single-page naming
    d1 = tmp_path / "single"
    d1.mkdir()
    (d1 / "page.png").write_bytes(b"PNG")
    assert [p.name for p in jl._collect_lilypond_pngs(d1, "page")] == ["page.png"]

    # Multi-page Cairo naming (page-page1.png .. page-page10.png)
    d2 = tmp_path / "multi"
    d2.mkdir()
    for i in (10, 2, 1, 3):
        (d2 / f"page-page{i}.png").write_bytes(b"PNG")
    assert [p.name for p in jl._collect_lilypond_pngs(d2, "page")] == [
        "page-page1.png",
        "page-page2.png",
        "page-page3.png",
        "page-page10.png",
    ]


def test_inspect_window_and_slice_musicxml_measures(tmp_path: Path):
    src_xml = tmp_path / "long60.musicxml"
    src_xml.write_text(_build_long_multistaff_musicxml(n_measures=60, n_staves=2), encoding="utf-8")

    total_m, total_staves = jl.inspect_musicxml_structure(src_xml)
    assert total_m == 60
    assert total_staves == 2

    # Window sizing scales down for more staves and fits within [4, 32]
    s1, e1 = jl.choose_lilypond_measure_window(60, total_staves=1, seed=11, staff_size=20.0, height_mm=297.0)
    s4, e4 = jl.choose_lilypond_measure_window(60, total_staves=4, seed=11, staff_size=20.0, height_mm=297.0)
    assert (e1 - s1 + 1) > (e4 - s4 + 1) >= 4
    assert jl.choose_lilypond_measure_window(8, total_staves=2, seed=11) == (1, 8)

    # Mid-score slice [12, 20] must carry forward key=-1 (from m10), divisions=2, time=4/4, staves=2, clefs 1&2,
    # strip <credit> and new-page="yes", and contain exactly 9 measures.
    sliced = jl.slice_musicxml_measures(src_xml, 12, 20, tmp_path / "mid.musicxml")
    assert sliced is not None and sliced.is_file()
    sm, sst = jl.inspect_musicxml_structure(sliced)
    assert sm == 9
    assert sst == 2
    txt = sliced.read_text(encoding="utf-8")
    assert "<divisions>2</divisions>" in txt
    assert "<fifths>-1</fifths>" in txt
    assert "<staves>2</staves>" in txt
    assert "<credit" not in txt
    assert 'new-page="yes"' not in txt

    # E2E render of the mid-score slice via Cairo backend must succeed on 1 page with white RGB PNG
    tools = jl.detect_lilypond_tools(probe_version=False)
    if tools is not None:
        fonts = jl.discover_lilypond_fonts()
        # Specifically test an external OpenLilyPondFont if staged (previously crashed under -dbackend=svg)
        ext_fonts = [f for f in fonts if f.slug != "emmentaler"]
        chosen = ext_fonts[0] if ext_fonts else fonts[0]
        style = jl.sample_lilypond_style(seed=1003, fonts=[chosen], dpi=200)
        res = jl.render_musicxml_lilypond(
            sliced,
            seed=1003,
            out_dir=tmp_path / "out_mid",
            max_pages=1,
            tools=tools,
            style_override=style,
        )
        assert res is not None, f"Cairo E2E render failed for font={chosen.slug}"
        assert res["n_pages"] == 1
        with Image.open(res["page_paths"][0]) as im:
            assert im.mode == "RGB"
            assert 1024 <= im.size[0] <= 2480
            arr = np.asarray(im)
            assert float(arr.mean()) > 200.0, "Expected white-background engraved score"


def test_slice_musicxml_preserves_staff_details_per_staff_and_mid_measure_attributes(tmp_path: Path):
    """A4 #2: Preserve per-staff <staff-details>/<key>/<time>/<transpose>, never reuse mid-measure <attributes>, enforce DTD order."""
    import xml.etree.ElementTree as ET

    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>TAB+Perc</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key number="1"><fifths>2</fifths></key>
        <key number="2"><fifths>0</fifths></key>
        <time number="1"><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>TAB</sign><line>5</line></clef>
        <clef number="2"><sign>percussion</sign><line>2</line></clef>
        <staff-details number="1"><staff-lines>6</staff-lines></staff-details>
        <staff-details number="2"><staff-lines>1</staff-lines></staff-details>
        <transpose number="2"><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><type>whole</type><staff>1</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>8</duration><type>whole</type><staff>1</staff></note>
    </measure>
    <measure number="3">
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><type>half</type><staff>1</staff></note>
      <attributes>
        <clef number="1"><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><type>half</type><staff>1</staff></note>
    </measure>
    <measure number="4">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><type>whole</type><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    src_xml = tmp_path / "tab_perc.musicxml"
    src_xml.write_text(xml_text, encoding="utf-8")

    sliced = jl.slice_musicxml_measures(src_xml, 3, 4, tmp_path / "sliced_3_4.musicxml")
    assert sliced is not None and sliced.is_file()

    root = ET.parse(str(sliced)).getroot()
    measures = [el for el in root.find("part") if el.tag.endswith("measure")]
    assert len(measures) == 2

    m3 = measures[0]
    m3_children = [ch.tag for ch in m3]
    # Fresh <attributes> MUST be at index 0 (before the first <note>), and mid-measure <attributes> stays intact after <note>
    assert m3_children[0] == "attributes"
    assert m3_children[1] == "note"
    assert m3_children[2] == "attributes"

    lead_attr = m3[0]
    child_tags = [ch.tag for ch in lead_attr]
    # Verify DTD order: divisions -> key -> time -> staves -> clef -> staff-details -> transpose
    dtd_order = ["divisions", "key", "time", "staves", "clef", "staff-details", "transpose"]
    ranks = [dtd_order.index(t) for t in child_tags]
    assert ranks == sorted(ranks), f"Non-DTD attribute order: {child_tags}"

    # Verify per-staff <staff-details> (6-line TAB & 1-line percussion), <key>, <time>, <transpose> preserved
    sd_by_num = {el.attrib.get("number"): el.findtext("staff-lines") for el in lead_attr.findall("staff-details")}
    assert sd_by_num == {"1": "6", "2": "1"}
    key_by_num = {el.attrib.get("number"): el.findtext("fifths") for el in lead_attr.findall("key")}
    assert key_by_num == {"1": "2", "2": "0"}
    assert len(lead_attr.findall("time")) == 1
    assert len(lead_attr.findall("transpose")) == 1
    assert lead_attr.find("transpose").attrib.get("number") == "2"


def test_breathing_sign_gt_invariance_and_font_discovery_cache(tmp_path: Path):
    """A4 #3 & #7: breathing_sign_style restricted to default/tickmark; discover_lilypond_fonts caches per worker."""
    seen = set()
    for s in range(200):
        st = jl.sample_lilypond_style(seed=1000 + s, fonts=[])
        seen.add(st.breathing_sign_style)
    assert seen <= {"default", "tickmark"}, f"GT-unsafe breathing_sign_style sampled: {seen}"
    assert seen == {"default", "tickmark"}

    # Even if forced on a LilyPondStyle instance, caesura/upbow must NEVER be injected
    base_st = jl.sample_lilypond_style(seed=42, fonts=[])
    for bad in ("caesura", "upbow"):
        forced = replace(base_st, breathing_sign_style=bad)
        inj = jl.inject_lilypond_style('\\version "2.24.4"\n\\score { { c\'4 } }\n', forced)
        assert "scripts.caesura" not in inj
        assert "scripts.upbow" not in inj

    # Font discovery cache returns equal results without rescanning
    d = tmp_path / "fcache"
    d.mkdir()
    f1 = jl.discover_lilypond_fonts(fonts_dir=d, include_builtin=True)
    f2 = jl.discover_lilypond_fonts(fonts_dir=d, include_builtin=True)
    assert f1 == f2 and [f.slug for f in f1] == ["emmentaler"]


def test_render_musicxml_lilypond_multisystem_breaks_e2e(tmp_path: Path):
    """A4 #1: Real LilyPond E2E render emits exact per-system [m_start, m_end] spans matching multi-system PNG."""
    tools = jl.detect_lilypond_tools(probe_version=False)
    if tools is None:
        pytest.skip("LilyPond not installed")

    xml_path = tmp_path / "multi16.musicxml"
    xml_path.write_text(_build_long_multistaff_musicxml(n_measures=16, n_staves=1), encoding="utf-8")

    base_style = jl.sample_lilypond_style(seed=777, fonts=[], dpi=150)
    style = replace(
        base_style,
        paper_size="a4",
        width_mm=210.0,
        height_mm=297.0,
        is_landscape=False,
        staff_size=20.0,
    )
    res = jl.render_musicxml_lilypond(
        xml_path,
        seed=777,
        out_dir=tmp_path / "out_multi16",
        max_pages=1,
        tools=tools,
        style_override=style,
    )
    assert res is not None
    assert res["n_pages"] == 1
    spans = res.get("system_measure_spans")
    assert spans is not None and len(spans) >= 2, f"Expected >=2 systems for 16 measures, got {spans}"
    assert spans[0][0] == 1
    assert spans[-1][1] == 16
    for i in range(1, len(spans)):
        assert spans[i][0] == spans[i - 1][1] + 1

    # Sanity-check rendered PNG has >= 2 distinct dark horizontal system bands
    with Image.open(res["page_paths"][0]) as im:
        gray = np.asarray(im.convert("L"))
        row_ink = (gray < 200).mean(axis=1) > 0.05
        # Count contiguous vertical bands separated by >= 30px of whitespace
        bands = 0
        in_band = False
        gap = 0
        for val in row_ink:
            if val:
                if not in_band:
                    bands += 1
                    in_band = True
                gap = 0
            elif in_band:
                gap += 1
                if gap >= 30:
                    in_band = False
        assert bands >= 2, f"Expected >=2 visual system bands on PNG, got {bands}"


def test_render_musicxml_lilypond_cleans_all_page_paths_on_failure(tmp_path: Path, monkeypatch):
    """A4 #7: Unlink ALL already-written page_paths when a later page fails size check."""
    tools = jl.LilyPondTools(lilypond_bin="fake_lp", musicxml2ly_cmd=("fake_m2l",), version="2.24.4")
    xml_path = tmp_path / "two_page.musicxml"
    xml_path.write_text(MINIMAL_MUSICXML, encoding="utf-8")
    out_dir = tmp_path / "out_fail"

    def _fake_run(cmd, timeout_sec, cwd=None, env=None):
        cwd_p = Path(cwd)
        if "fake_m2l" in cmd[0]:
            (cwd_p / "converted.ly").write_text('\\version "2.24.4"\n\\score { { c\'4 } }\n', encoding="utf-8")
        else:
            (cwd_p / "page-page1.png").write_bytes(b"PNG1")
            (cwd_p / "page-page2.png").write_bytes(b"PNG2")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    calls = {"n": 0}

    def _fake_finalize(src_png, width_px, out_png):
        calls["n"] += 1
        Path(out_png).write_bytes(b"PNG")
        return (1200, 1600) if calls["n"] == 1 else (100, 100)

    monkeypatch.setattr(jl, "_run_with_hard_timeout", _fake_run)
    monkeypatch.setattr(jl, "_finalize_cairo_png", _fake_finalize)

    res = jl.render_musicxml_lilypond(
        xml_path,
        seed=55,
        out_dir=out_dir,
        max_pages=4,
        tools=tools,
        fonts=[],
    )
    assert res is None
    assert list(out_dir.glob("*.png")) == [], f"Orphaned page PNGs left behind: {list(out_dir.glob('*.png'))}"

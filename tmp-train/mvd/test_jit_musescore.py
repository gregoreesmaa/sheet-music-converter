#!/usr/bin/env python3
"""Unit tests + real 2-item MuseScore 4.70 -j smoke test for jit_musescore.py."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from PIL import Image
import pytest

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import jit_musescore as jms  # noqa: E402


TUPLET_MS470_TAGS = (
    "tupletBracketType",
    "tupletNumberType",
    "tupletDirection",
    "tupletOutOfStaff",
    "tupletMaxSlope",
    "tupletBracketWidth",
    "tupletBracketHookHeight",
    "tupletUseSymbols",
    "tupletMusicalSymbolsScale",
    "tupletFontSize",
    "tupletFontStyle",
    "tupletVHeadDistance",
    "tupletVStemDistance",
    "tupletStemLeftDistance",
)

VALID_MS470_TAGS = (
    "pageWidth",
    "pageHeight",
    "pagePrintableWidth",
    "Spatium",
    "hideEmptyStaves",
    "dontHideStavesInFirstSystem",
    "musicalSymbolFont",
    "musicalTextFont",
    "staffLineWidth",
    "stemWidth",
    "barWidth",
    "doubleBarWidth",
    "endBarWidth",
    "ledgerLineWidth",
    "ledgerLineLength",
    "beamWidth",
    "beamDistance",
    "beamMinLen",
    "beamNoSlope",
    "slurMidWidth",
    "slurEndWidth",
    "measureSpacing",
    "minMeasureWidth",
    "bracketWidth",
    "pedalLineStyle",
    "showMeasureNumber",
    "measureNumberInterval",
    *TUPLET_MS470_TAGS,
    "createMultiMeasureRests",
    "minEmptyMeasures",
    "oldStyleMultiMeasureRests",
    # VARIANCE.md v6.3 M1-M10 / E1-E10 verified MS 4.70 tags
    "useStraightNoteFlags",
    "stemLength",
    "shortenStem",
    "tremoloStrokeStyle",
    "tieMidWidth",
    "tieEndWidth",
    "hairpinHeight",
    "hairpinLineWidth",
    "glissandoLineWidth",
    "keySigNaturals",
    "startBarlineSingle",
    "timeSigPlacement",
    "repeatBarTips",
    "mmRestShowMeasureNumberRange",
    "voltaLineWidth",
    "voltaHook",
    "repeatLeftFrameType",
    "repeatRightFrameType",
    "accidentalNoteDistance",
    "accidentalDistance",
    "dynamicsPlacement",
    "dynamicsSize",
    "dynamicsOverrideFont",
    "ottavaNumbersOnly",
    "ottavaLineStyle",
    "ottavaLineWidth",
    "ottavaHookAbove",
    "ottavaHookBelow",
    "ottavaFontStyle",
    "ornamentStyle",
    "chordStyle",
    "fretMag",
    "fretNumPos",
    "fretNutThickness",
    "fretDotSize",
    "fretFretSpacing",
    "fretStringSpacing",
    "figuredBassStyle",
    "figuredBassAlignment",
    "figuredBassFontSize",
    "figuredBassLineHeight",
    "tempoPlacement",
    "tempoFontStyle",
    "tempoFontSize",
    "tempoMinDistance",
    "tempoAlignRightOfRehearsalMark",
    "tabFretPadding",
    "tabFretNumberFontFace",
    "tabFretNumberFontSize",
    "tabFretNumberFontStyle",
    "showRhythmic",
    "dotNoteDistance",
    "dotRestDistance",
    "dotDotDistance",
    "arpeggioLineWidth",
    "arpeggioNoteDistance",
    "ArpeggioHookLen",
    "ArpeggioAccidentalDistance",
    "graceNoteMag",
    "smallNoteMag",
    "smallClefMag",
    "smallStaffMag",
    "pedalLineWidth",
    "pedalHookHeight",
    "dividerLeft",
    "dividerRight",
    "measureNumberMode",
    "measureNumberVPlacement",
    "measureNumberHPlacement",
    "measureNumberFrameType",
    "rehearsalMarkFrameType",
    "rehearsalMarkFrameWidth",
    "rehearsalMarkFrameRound",
    "staffDistance",
    "minSystemDistance",
)

FORBIDDEN_MS470_TAGS = (
    "beamMaxSlope",
    "dontHidStavesInFirstSystm",
    "pedalListStyle",
    "figuredBassFontFace",
)


def test_all_nine_publisher_archetypes_emit_valid_ms470_mss():
    assert len(jms.PUBLISHER_ARCHETYPES) == 9
    assert "muzgiz_slab" in jms.PUBLISHER_ARCHETYPES
    assert "baroque_orchestral" in jms.PUBLISHER_ARCHETYPES

    for idx, arch in enumerate(jms.PUBLISHER_ARCHETYPES):
        spec1 = jms.sample_publisher_style(seed=1000 + idx, archetype=arch)
        spec2 = jms.sample_publisher_style(seed=1000 + idx, archetype=arch)
        assert spec1 == spec2, f"archetype {arch} must be deterministic"
        assert spec1["archetype"] == arch

        mss = jms.build_style_mss_xml(spec1)
        root = ET.fromstring(mss)
        assert root.tag == "museScore"
        style = root.find("Style")
        assert style is not None

        for tag in VALID_MS470_TAGS:
            el = style.find(tag)
            assert el is not None and el.text, f"{arch}: missing <{tag}>"

        for bad in FORBIDDEN_MS470_TAGS:
            assert style.find(bad) is None, f"{arch}: forbidden tag <{bad}> emitted"

        # Layer 1 GT defense
        assert style.findtext("hideEmptyStaves") == "0"
        assert style.findtext("dontHideStavesInFirstSystem") == "1"

        # Paired SMuFL music font
        m_font = style.findtext("musicalSymbolFont")
        assert style.findtext("musicalTextFont") == f"{m_font} Text"

        # Role-split text fonts present
        assert "tabFretNumberFontFace" in jms.UTILITY_FONT_KEYS
        assert style.findtext("titleFontFace") == spec1["title_font"]
        assert style.findtext("lyricsOddFontFace") == spec1["body_font"]
        assert style.findtext("chordSymbolAFontFace") == spec1["utility_font"]
        assert style.findtext("tabFretNumberFontFace") == spec1["utility_font"]

        # Valid pedalLineStyle value
        assert style.findtext("pedalLineStyle") in ("solid", "dashed", "dotted")
        assert style.findtext("beamNoSlope") in ("0", "1")
        assert style.findtext("oldStyleMultiMeasureRests") in ("0", "1")

        # Validate all 14 <tuplet*> key domains & bounds
        assert int(style.findtext("tupletBracketType")) in (0, 1, 2)
        assert int(style.findtext("tupletNumberType")) in (0, 1)
        assert int(style.findtext("tupletDirection")) in (0, 1, 2)
        assert int(style.findtext("tupletOutOfStaff")) in (0, 1)
        max_slope = float(style.findtext("tupletMaxSlope"))
        assert max_slope == 0.0 or (0.25 <= max_slope <= 0.65)
        assert 0.08 <= float(style.findtext("tupletBracketWidth")) <= 0.22
        hook_h = float(style.findtext("tupletBracketHookHeight"))
        assert hook_h == 0.0 or (0.45 <= hook_h <= 1.25)
        assert int(style.findtext("tupletUseSymbols")) in (0, 1)
        assert 0.80 <= float(style.findtext("tupletMusicalSymbolsScale")) <= 1.25
        assert 7.5 <= float(style.findtext("tupletFontSize")) <= 12.5
        assert int(style.findtext("tupletFontStyle")) in (0, 1, 2, 3)
        assert 0.30 <= float(style.findtext("tupletVHeadDistance")) <= 1.00
        assert 0.25 <= float(style.findtext("tupletVStemDistance")) <= 0.95
        assert 0.0 <= float(style.findtext("tupletStemLeftDistance")) <= 0.80

        # Validate VARIANCE.md v6.3 M1-M10 / E1-E10 MS 4.70 tags & bounds
        assert int(style.findtext("useStraightNoteFlags")) in (0, 1)
        assert 3.0 <= float(style.findtext("stemLength")) <= 4.0
        assert int(style.findtext("shortenStem")) in (0, 1)
        assert int(style.findtext("tremoloStrokeStyle")) in (0, 1, 2)
        assert 0.20 <= float(style.findtext("beamDistance")) <= 0.46
        assert 0.18 <= float(style.findtext("tieMidWidth")) <= 0.28
        assert 0.05 <= float(style.findtext("tieEndWidth")) <= 0.11
        assert 0.8 <= float(style.findtext("hairpinHeight")) <= 1.6
        assert 0.09 <= float(style.findtext("hairpinLineWidth")) <= 0.20
        assert 0.10 <= float(style.findtext("glissandoLineWidth")) <= 0.24
        assert int(style.findtext("keySigNaturals")) in (0, 1, 2)
        assert int(style.findtext("repeatBarTips")) in (0, 1)
        assert int(style.findtext("mmRestShowMeasureNumberRange")) in (0, 1)
        assert 0.09 <= float(style.findtext("voltaLineWidth")) <= 0.22
        assert 1.4 <= float(style.findtext("voltaHook")) <= 2.6
        assert int(style.findtext("repeatLeftFrameType")) in (0, 1)
        assert int(style.findtext("repeatRightFrameType")) in (0, 1)
        assert 0.16 <= float(style.findtext("accidentalNoteDistance")) <= 0.38
        assert 0.16 <= float(style.findtext("accidentalDistance")) <= 0.36
        assert int(style.findtext("dynamicsPlacement")) in (0, 1)
        assert 0.85 <= float(style.findtext("dynamicsSize")) <= 1.25
        assert 0.55 <= float(style.findtext("graceNoteMag")) <= 0.75
        assert 0.58 <= float(style.findtext("smallNoteMag")) <= 0.78
        assert 0.68 <= float(style.findtext("smallClefMag")) <= 0.88
        assert 0.62 <= float(style.findtext("smallStaffMag")) <= 0.82
        assert 0.09 <= float(style.findtext("pedalLineWidth")) <= 0.22
        assert int(style.findtext("dividerLeft")) in (0, 1)
        assert int(style.findtext("dividerRight")) in (0, 1)
        assert int(style.findtext("showMeasureNumber")) in (0, 1)
        assert int(style.findtext("measureNumberMode")) in (0, 1, 2)
        assert int(style.findtext("measureNumberFrameType")) in (0, 1, 2)
        assert int(style.findtext("rehearsalMarkFrameType")) in (0, 1, 2)
        assert 3.6 <= float(style.findtext("staffDistance")) <= 9.0
        assert 5.2 <= float(style.findtext("minSystemDistance")) <= 14.0
        # Operational anti-shortcut guard: minEmptyMeasures >= 2 whenever createMultiMeasureRests == 1
        assert int(style.findtext("createMultiMeasureRests")) in (0, 1)
        if int(style.findtext("createMultiMeasureRests")) == 1:
            assert int(style.findtext("minEmptyMeasures")) == 2
        else:
            assert int(style.findtext("minEmptyMeasures")) >= 2


def test_v63_musescore_engraving_distributions_and_micro_v6():
    n = 1400
    min_beam_dist = 999.0
    max_beam_dist = 0.0
    repeat_tips = 0
    mm_range = 0
    show_mnum_on = 0
    div_left = 0
    div_right = 0
    trem_seen = set()
    ks_seen = set()
    mnum_mode_seen = set()
    mnum_ft_seen = set()
    reh_ft_seen = set()

    for s in range(n):
        arch = jms.PUBLISHER_ARCHETYPES[s % len(jms.PUBLISHER_ARCHETYPES)]
        spec = jms.sample_publisher_style(seed=90000 + s, archetype=arch)
        min_beam_dist = min(min_beam_dist, spec["beamDistance"])
        max_beam_dist = max(max_beam_dist, spec["beamDistance"])
        repeat_tips += int(spec["repeatBarTips"] == 1)
        mm_range += int(spec["mmRestShowMeasureNumberRange"] == 1)
        show_mnum_on += int(spec["showMeasureNumber"] == 1)
        div_left += int(spec["dividerLeft"] == 1)
        div_right += int(spec["dividerRight"] == 1)
        trem_seen.add(spec["tremoloStrokeStyle"])
        ks_seen.add(spec["keySigNaturals"])
        mnum_mode_seen.add(spec["measureNumberMode"])
        mnum_ft_seen.add(spec["measureNumberFrameType"])
        reh_ft_seen.add(spec["rehearsalMarkFrameType"])

        if s < 21:
            mv6 = jms.build_musescore_micro_v6(spec)
            assert mv6["schema"] == "micro_v6"
            assert mv6["renderer"] == "jit_musescore"
            assert mv6["hide_empty_staves"] is False
            assert mv6["gt_invariance_ok"] is True
            assert mv6["manifold_mode"] == "archetype"
            assert mv6["archetype_id"] == arch
            for req_k in (
                "m0_bracket", "m1_beam_slope", "m1_flag_style", "m2_hairpin_aperture",
                "m3_key_cancel", "m3_barline_style", "m4_mmrest_style", "m4_volta_style",
                "m4_nav_style", "m6_dyn_style", "m7_grace_scale", "m7_cue_scale",
                "m7_pedal_style", "m10_divider", "m10_mnum", "m10_reh_style",
            ):
                assert req_k in mv6

    assert min_beam_dist <= 0.21
    assert max_beam_dist >= 0.45
    assert abs(repeat_tips / n - 0.25) < 0.04
    assert abs(mm_range / n - 0.30) < 0.04
    assert abs(show_mnum_on / n - 0.80) < 0.04
    assert div_left > 180 and div_right > 50
    assert trem_seen == {0, 1, 2}
    assert ks_seen == {0, 1, 2}
    assert mnum_mode_seen == {0, 1, 2}
    assert mnum_ft_seen == {0, 1, 2}
    assert reh_ft_seen == {0, 1, 2}

    # Straight flags: ~20% classical vs ~40% jazz
    jazz_flags = [
        jms.sample_publisher_style(seed=120000 + i, archetype="modern_jazz_realbook")["useStraightNoteFlags"]
        for i in range(400)
    ]
    henle_flags = [
        jms.sample_publisher_style(seed=120000 + i, archetype="henle")["useStraightNoteFlags"]
        for i in range(400)
    ]
    assert abs(sum(jazz_flags) / len(jazz_flags) - 0.40) < 0.07
    assert abs(sum(henle_flags) / len(henle_flags) - 0.20) < 0.06


def test_wave1_tuplet_church_rest_distributions_and_new_page_sizes():
    # Verify the 4 new page-size presets exist with exact mm dimensions
    expected_new_pages = {
        "march_card": (171.0, 133.0),
        "pew_6x9": (152.0, 229.0),
        "oblong_9x6": (229.0, 152.0),
        "concert_9x12": (229.0, 305.0),
    }
    for name, dims in expected_new_pages.items():
        assert jms.PAGE_SIZES_MM[name] == dims

    # Sample across all archetypes to confirm distributions, priors, and page reachability
    n_samples = 700
    seen_pages = set()
    bracket_counts = {0: 0, 1: 0, 2: 0}
    num_type_counts = {0: 0, 1: 0}
    dir_counts = {0: 0, 1: 0, 2: 0}
    flat_slope_count = 0
    use_symbols_count = 0
    zero_hook_count = 0
    church_rest_count = 0

    for s in range(n_samples):
        arch = jms.PUBLISHER_ARCHETYPES[s % len(jms.PUBLISHER_ARCHETYPES)]
        spec = jms.sample_publisher_style(seed=50000 + s, archetype=arch)
        seen_pages.add(spec["page_preset"])
        bracket_counts[spec["tupletBracketType"]] += 1
        num_type_counts[spec["tupletNumberType"]] += 1
        dir_counts[spec["tupletDirection"]] += 1
        if spec["tupletMaxSlope"] == 0.0:
            flat_slope_count += 1
        if spec["tupletUseSymbols"] == 1:
            use_symbols_count += 1
        if spec["tupletBracketHookHeight"] == 0.0:
            zero_hook_count += 1
        if spec["oldStyleMultiMeasureRests"] == 1:
            church_rest_count += 1

    for name in expected_new_pages:
        assert name in seen_pages, f"new page preset {name} was never sampled"

    # Global empirical targets (with generous statistical tolerance)
    assert 0.38 <= bracket_counts[0] / n_samples <= 0.52
    assert 0.28 <= bracket_counts[1] / n_samples <= 0.42
    assert 0.14 <= bracket_counts[2] / n_samples <= 0.26
    assert 0.68 <= num_type_counts[0] / n_samples <= 0.82
    assert all(c > 0 for c in dir_counts.values())
    assert 0.18 <= flat_slope_count / n_samples <= 0.32
    assert 0.43 <= use_symbols_count / n_samples <= 0.57
    assert zero_hook_count > 0
    assert 0.19 <= church_rest_count / n_samples <= 0.31

    # Verify per-archetype priors: jazz favors bracketed+upright, henle favors SMuFL italic, dover favors outOfStaff=0
    jazz_specs = [jms.sample_publisher_style(seed=70000 + i, archetype="modern_jazz_realbook") for i in range(150)]
    henle_specs = [jms.sample_publisher_style(seed=70000 + i, archetype="henle") for i in range(150)]
    dover_specs = [jms.sample_publisher_style(seed=70000 + i, archetype="dover_19c") for i in range(150)]
    assert sum(s["tupletBracketType"] == 1 for s in jazz_specs) / len(jazz_specs) > 0.60
    assert sum(s["tupletUseSymbols"] == 1 for s in henle_specs) / len(henle_specs) > 0.60
    assert sum(s["tupletOutOfStaff"] == 0 for s in dover_specs) / len(dover_specs) > 0.70


def test_sanitize_score_hide_empty_staves_mscx_and_musicxml(tmp_path: Path):
    # Case 1: MSCX with hideEmptyStaves=1 and legacy typo dontHidStavesInFirstSystm=0
    dirty_mscx = tmp_path / "dirty.mscx"
    dirty_mscx.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<museScore version="4.00"><Score><Style>'
        '<hideEmptyStaves>1</hideEmptyStaves>'
        '<dontHidStavesInFirstSystm>0</dontHidStavesInFirstSystm>'
        '</Style></Score></museScore>\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "san"
    san_p, modified = jms.sanitize_score_hide_empty_staves(dirty_mscx, out_dir, "dirty")
    assert modified is True
    san_txt = san_p.read_text(encoding="utf-8")
    assert "<hideEmptyStaves>0</hideEmptyStaves>" in san_txt
    assert "<hideEmptyStaves>1</hideEmptyStaves>" not in san_txt
    assert "<dontHideStavesInFirstSystem>1</dontHideStavesInFirstSystem>" in san_txt
    assert "dontHidStavesInFirstSystm" not in san_txt

    # Case 2: MusicXML with staff-details print-object="no"
    dirty_xml = tmp_path / "dirty.musicxml"
    dirty_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1"><part id="P1"><measure number="1">'
        '<attributes><staff-details number="2" print-object="no"/></attributes>'
        '</measure></part></score-partwise>\n',
        encoding="utf-8",
    )
    san_xml, mod_xml = jms.sanitize_score_hide_empty_staves(dirty_xml, out_dir, "dirty_xml")
    assert mod_xml is True
    san_xml_txt = san_xml.read_text(encoding="utf-8")
    assert 'print-object="yes"' in san_xml_txt
    assert 'print-object="no"' not in san_xml_txt

    # Case 3: Clean score returns modified=False
    clean_xml = tmp_path / "clean.musicxml"
    clean_xml.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1"><part id="P1"><measure number="1"/></part></score-partwise>\n',
        encoding="utf-8",
    )
    _, mod_clean = jms.sanitize_score_hide_empty_staves(clean_xml, out_dir, "clean_xml")
    assert mod_clean is False


def test_build_batch_jobs_json_format():
    entries = [
        {"in": r"C:\tmp\a.mscx", "out": [r"C:\out\a.png"]},
        {"in": r"C:\tmp\b.musicxml", "out": [r"C:\out\b.png", r"C:\out\b.musicxml"]},
    ]
    payload = jms.build_batch_jobs_json(entries)
    parsed = json.loads(payload)
    assert isinstance(parsed, list)
    assert len(parsed) == 2
    assert parsed[0] == {"in": r"C:\tmp\a.mscx", "out": [r"C:\out\a.png"]}
    assert parsed[1]["out"] == [r"C:\out\b.png", r"C:\out\b.musicxml"]


def test_flatten_png_to_white_rgb(tmp_path: Path):
    p = tmp_path / "alpha.png"
    im = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    im.putpixel((4, 4), (0, 0, 0, 255))
    im.save(p, format="PNG")

    w, h = jms.flatten_png_to_white_rgb(p)
    assert (w, h) == (16, 16)
    with Image.open(p) as out:
        assert out.mode == "RGB"
        assert out.getpixel((0, 0)) == (255, 255, 255)
        assert out.getpixel((4, 4)) == (0, 0, 0)


def _count_running_musescore_processes() -> int:
    if os.name != "nt":
        return 0
    proc = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq MuseScore4.exe", "/NH"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10.0,
    )
    return sum(
        1
        for line in proc.stdout.splitlines()
        if "musescore4.exe" in line.lower()
    )


def test_real_musescore_batch_smoke_two_items(tmp_path: Path):
    ms_bin = jms.find_musescore_binary()
    if ms_bin is None:
        pytest.skip("MuseScore 4 binary not installed on this host")

    corpus_dir = REPO_ROOT / "data-gen" / "score-corpus" / "big500"
    item1 = corpus_dir / "ds0001.mscx"
    item2 = corpus_dir / "ds0002.mscx"
    assert item1.is_file() and item2.is_file(), "Expected big500 sample scores"

    out_dir = tmp_path / "renders"
    results = jms.render_batch_musescore(
        items=[
            {"path": item1, "stem": "smoke_a", "work_id": "ds0001"},
            {"path": item2, "stem": "smoke_b", "work_id": "ds0002"},
        ],
        seed=20261215,
        out_dir=out_dir,
        batch_size=12,
        musescore_bin=ms_bin,
        dpi=200,
        timeout_sec=60.0,
    )

    assert len(results) == 2
    total_pages = 0
    for res in results:
        assert res["ok"] is True, f"Render failed: {res}"
        assert res["timed_out"] is False
        assert res["returncode"] == 0
        assert len(res["pages"]) >= 1
        assert res["ms_per_page"] is not None and res["ms_per_page"] > 0
        mv6 = res["meta"]["micro_v6"]
        assert mv6["schema"] == "micro_v6"
        assert mv6["renderer"] == "jit_musescore"
        assert mv6["hide_empty_staves"] is False
        assert mv6["gt_invariance_ok"] is True
        total_pages += len(res["pages"])

        for png_str in res["pages"]:
            png_p = Path(png_str)
            assert png_p.is_file()
            with Image.open(png_p) as im:
                assert im.mode == "RGB", f"Expected flattened RGB, got {im.mode}"
                w, h = im.size
                assert w >= 500 and h >= 500
                # Corners must be pure white background (255, 255, 255)
                assert im.getpixel((0, 0)) == (255, 255, 255)
                assert im.getpixel((w - 1, 0)) == (255, 255, 255)
                # Page must contain dark notation ink (not blank white)
                extrema = im.convert("L").getextrema()
                assert extrema[0] < 64, f"Expected dark ink pixels, got extrema={extrema}"

    print(
        f"\n[SMOKE] MuseScore4 -j 2-item batch: {total_pages} pages in "
        f"{results[0]['batch_ms']:.1f} ms ({results[0]['ms_per_page']:.1f} ms/page), "
        f"archetype={results[0]['style']['archetype']}, "
        f"music_font={results[0]['style']['music_font']}"
    )

    # Confirm zero lingering MuseScore4.exe processes
    assert _count_running_musescore_processes() == 0, "Lingering MuseScore4.exe process detected!"


def test_min_empty_measures_guard_g1_manifold_and_concert_10x13():
    # 1. Verify 13 page sizes including concert_10x13
    assert len(jms.PAGE_SIZES_MM) >= 13
    assert jms.PAGE_SIZES_MM["concert_10x13"] == (254.0, 330.0)

    # 2. Operational guard: build_style_mss_xml ALWAYS forces minEmptyMeasures=2 when createMultiMeasureRests=1
    spec = jms.sample_publisher_style(seed=42, archetype="henle")
    bad_spec = dict(spec)
    bad_spec["createMultiMeasureRests"] = 1
    bad_spec["minEmptyMeasures"] = 1  # attempt degenerate <multirest> 1
    root = ET.fromstring(jms.build_style_mss_xml(bad_spec))
    style = root.find("Style")
    assert style is not None
    assert style.findtext("createMultiMeasureRests") == "1"
    assert style.findtext("minEmptyMeasures") == "2"

    # 3. Verify G1 70/20/10 manifold distribution & crowded staffDistance (G3)
    n = 2000
    mode_counts = {"archetype": 0, "interp": 0, "uncoupled": 0}
    crowded_count = 0
    seen_concert_10x13 = False

    for seed in range(n):
        st = jms.sample_publisher_style(seed=300000 + seed)
        mode_counts[st["manifold_mode"]] += 1
        if st["staffDistance"] < 5.0:
            crowded_count += 1
        if st["page_preset"] == "concert_10x13":
            seen_concert_10x13 = True
        if st["createMultiMeasureRests"] == 1:
            assert st["minEmptyMeasures"] == 2
        if seed < 25:
            mv6 = jms.build_musescore_micro_v6(st)
            assert mv6["manifold_mode"] == st["manifold_mode"]
            assert mv6["archetype_id"] == st["archetype_id"]
            assert "g3_crowded_staff" in mv6
            assert "m6_ottava_style" in mv6

    assert abs(mode_counts["archetype"] / n - 0.70) < 0.04
    assert abs(mode_counts["interp"] / n - 0.20) < 0.04
    assert abs(mode_counts["uncoupled"] / n - 0.10) < 0.03
    assert 0.18 <= crowded_count / n <= 0.30
    assert seen_concert_10x13 is True


def test_tab_fret_number_font_face_inherits_utility_font():
    spec = jms.sample_publisher_style(seed=42, archetype="modern_jazz_realbook")
    spec = dict(spec)
    spec["utility_font"] = "MuseJazz Text"
    root = ET.fromstring(jms.build_style_mss_xml(spec))
    style = root.find("Style")
    assert style is not None
    assert style.findtext("tabFretNumberFontFace") == "MuseJazz Text"


def test_v65_publisher_fingerprints_muzgiz_urtext_jazz_baroque(tmp_path: Path):
    # 1. Muzgiz heavy slab preset vs Peters Urtext: heavier beams/bars/endBarWidth/staffLineWidth & boxed mNums
    muzgiz_specs = [jms.sample_publisher_style(seed=40000 + i, archetype="muzgiz_slab") for i in range(150)]
    peters_specs = [jms.sample_publisher_style(seed=40000 + i, archetype="peters") for i in range(150)]
    henle_specs = [jms.sample_publisher_style(seed=40000 + i, archetype="henle") for i in range(150)]
    jazz_specs = [jms.sample_publisher_style(seed=40000 + i, archetype="modern_jazz_realbook") for i in range(150)]
    baroque_specs = [jms.sample_publisher_style(seed=40000 + i, archetype="baroque_orchestral") for i in range(150)]

    assert sum(s["beamWidth"] for s in muzgiz_specs) / len(muzgiz_specs) > 0.55
    assert sum(s["barWidth"] for s in muzgiz_specs) / len(muzgiz_specs) > 0.22
    assert sum(s["endBarWidth"] for s in muzgiz_specs) / len(muzgiz_specs) > 0.65
    assert sum(s["staffLineWidth"] for s in muzgiz_specs) / len(muzgiz_specs) > 0.14
    assert sum(s["measureNumberFrameType"] == 1 for s in muzgiz_specs) / len(muzgiz_specs) > 0.55
    assert sum(s["ledgerLineLength"] for s in muzgiz_specs) / len(muzgiz_specs) > (
        sum(s["ledgerLineLength"] for s in peters_specs) / len(peters_specs) + 0.08
    )

    # 2. Peters & Henle Urtext: tight ledgerLineLength, mNum placement/mode/frame variety,
    #    winged repeats, // dividers, pedalLineStyle + pedalHookHeight variety, oldStyleMultiMeasureRests
    urtext_specs = peters_specs + henle_specs
    assert sum(s["ledgerLineLength"] for s in peters_specs) / len(peters_specs) < 0.30
    assert {s["measureNumberVPlacement"] for s in urtext_specs} == {0, 1}
    assert {"left", "center", "right"} == {s["measureNumberHPlacement"] for s in urtext_specs}
    assert {s["measureNumberMode"] for s in urtext_specs} == {0, 1, 2}
    assert {s["measureNumberFrameType"] for s in urtext_specs} == {0, 1, 2}
    assert {s["repeatBarTips"] for s in urtext_specs} == {0, 1}
    assert any(s["dividerLeft"] == 1 for s in urtext_specs)
    assert any(s["dividerRight"] == 1 for s in urtext_specs)
    assert {"solid", "dashed", "dotted"} <= {s["pedalLineStyle"] for s in urtext_specs}
    assert {-1.2, 0.0, 1.2} <= {s["pedalHookHeight"] for s in urtext_specs}
    assert {s["oldStyleMultiMeasureRests"] for s in urtext_specs} == {0, 1}

    # 3. Jazz BigBand / RealBook: repeatBarTips=1, framed rehearsal marks, chordStyle=jazz,
    #    tupletBracketType & tupletNumberType variety
    assert all(s["repeatBarTips"] == 1 for s in jazz_specs)
    assert all(s["chordStyle"] == "jazz" for s in jazz_specs)
    assert all(s["rehearsalMarkFrameType"] in (1, 2) for s in jazz_specs)
    assert {s["tupletBracketType"] for s in jazz_specs} == {0, 1, 2}
    assert {s["tupletNumberType"] for s in jazz_specs} == {0, 1}

    # 4. Baroque / Orchestral: elevated church multi-measure rests, baroque ornaments, dividers
    assert sum(s["oldStyleMultiMeasureRests"] == 1 for s in baroque_specs) / len(baroque_specs) > 0.35
    assert sum(s["dividerLeft"] == 1 for s in baroque_specs) / len(baroque_specs) > 0.25
    assert sum(s["ornamentStyle"] == 1 for s in baroque_specs) / len(baroque_specs) > 0.40

    # 5. Real MuseScore 4.70 render verification for muzgiz_slab preset (if MS4 installed)
    ms_bin = jms.find_musescore_binary()
    if ms_bin is not None:
        item1 = REPO_ROOT / "data-gen" / "score-corpus" / "big500" / "ds0001.mscx"
        if item1.is_file():
            res = jms.render_batch_musescore(
                items=[{"path": item1, "stem": "muzgiz_smoke", "work_id": "ds0001"}],
                seed=20261218,
                out_dir=tmp_path / "muzgiz_out",
                musescore_bin=ms_bin,
                archetype="muzgiz_slab",
                dpi=200,
                timeout_sec=60.0,
            )
            assert len(res) == 1 and res[0]["ok"] is True and res[0]["returncode"] == 0
            assert res[0]["style"]["archetype"] == "muzgiz_slab"
            assert len(res[0]["pages"]) >= 1
            assert _count_running_musescore_processes() == 0

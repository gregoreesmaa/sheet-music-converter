#!/usr/bin/env python3
"""CPU-only unit tests for OOD Renderer & Big Band / Modern multi-staff data pipeline fixes."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import pathlib
import random
import sys
import xml.etree.ElementTree as ET

import pytest

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_bigband_jazz_wave as bbw
import build_full_rerender_v1 as bfr


def test_write_musescore_style_mss_15staff_a3_land(tmp_path: pathlib.Path) -> None:
    """15-staff a3_land emits dynamic spatium <= 1.35 mm and tight Big Band vertical spacing."""
    mss_path = tmp_path / "bigband_15_a3_land.mss"
    spatium_mm = bfr.write_musescore_style_mss(
        mss_path,
        music_font="MuseJazz",
        text_font="MuseJazz Text",
        page_size="a3_land",
        margin_frac=0.05,
        n_staves=15,
    )
    assert 0.95 <= spatium_mm <= 1.35
    xml_text = mss_path.read_text(encoding="utf-8")
    root = ET.fromstring(xml_text)
    style = root.find("Style")
    assert style is not None
    assert style.findtext("staffDistance") == "5.0"
    assert style.findtext("akkoladeDistance") == "4.8"
    assert style.findtext("staffUpperBorder") == "4.5"
    assert style.findtext("staffLowerBorder") == "4.5"
    assert float(style.findtext("Spatium")) <= 1.35
    assert style.findtext("musicalSymbolFont") == "MuseJazz"
    assert style.findtext("musicalTextFont") == "MuseJazz Text"
    assert style.findtext("defaultFontFace") == "MuseJazz Text"
    # Verify 420x297 mm page dimensions in inches
    assert abs(float(style.findtext("pageWidth")) - (420.0 / 25.4)) < 0.01
    assert abs(float(style.findtext("pageHeight")) - (297.0 / 25.4)) < 0.01


def test_write_musescore_style_mss_24staff_tabloid_land(tmp_path: pathlib.Path) -> None:
    """24-staff tabloid_land dynamically scales spatium below 1.35 mm instead of clamping >= 1.41 mm."""
    mss_path = tmp_path / "bigband_24_tabloid_land.mss"
    spatium_mm = bfr.write_musescore_style_mss(
        mss_path,
        music_font="Petaluma",
        text_font="Petaluma Script",
        page_size="tabloid_land",
        n_staves=24,
    )
    expected = round(min(1.35, max(0.95, 0.86 * 279.4 / (24.0 * 9.5))), 4)
    assert abs(spatium_mm - expected) < 1e-4
    assert 0.95 <= spatium_mm < 1.35


def test_write_musescore_style_mss_standard_keeps_clamp(tmp_path: pathlib.Path) -> None:
    """Standard <=9-staff scores retain the sp@1024 >= 4.5 clamp and omit Big Band spacing overrides."""
    mss_path = tmp_path / "std_2_a4.mss"
    spatium_mm = bfr.write_musescore_style_mss(
        mss_path,
        music_font="Leland",
        text_font="Edwin",
        page_size="a4",
        n_staves=2,
    )
    assert spatium_mm >= 1.41
    root = ET.fromstring(mss_path.read_text(encoding="utf-8"))
    style = root.find("Style")
    assert style is not None
    assert style.find("staffDistance") is None


def test_score_adaptive_page_sizes() -> None:
    """Exclude a5/a5_land for n_staves >= 8; include a3_land and tabloid_land for n_staves >= 10."""
    rng = random.Random(1234)
    sizes_8 = {bfr.sample_page_size(rng, landscape_rate=0.5, n_staves=8) for _ in range(200)}
    assert "a5" not in sizes_8
    assert "a5_land" not in sizes_8

    sizes_15_land = {bfr.sample_page_size(rng, landscape_rate=1.0, n_staves=15) for _ in range(200)}
    assert "a5_land" not in sizes_15_land
    assert "a3_land" in sizes_15_land
    assert "tabloid_land" in sizes_15_land


def test_effective_sp1024_floor_and_raw_floor() -> None:
    """Allow sp@1024 >= 3.0 for >=12-staff landscape, keep 4.5 for <=11 staves, keep raw >= 6.5 intact."""
    assert bfr.effective_min_staff_space_1024_px(12, is_landscape=True) == 3.0
    assert bfr.effective_min_staff_space_1024_px(18, is_landscape=True) == 3.0
    assert bfr.effective_min_staff_space_1024_px(11, is_landscape=True) == 4.5
    assert bfr.effective_min_staff_space_1024_px(15, is_landscape=False) == 4.5

    base_row = {
        "image": "dummy.jpg",
        "bekerns": ["dummy.bekern"],
        "layer_mask": 15,
        "domain": "printed",
        "capture": "clean",
        "license": "cc0",
        "source_id": "pdmx_cc0_original_bigband",
        "era": "20c_21c",
        "tier": "large_ensemble",
        "style": "jazz",
        "purpose": "full_score",
        "orientation": "landscape",
        "generator": "musescore4@4.4",
        "xml_ref": {"sha256": "abc", "xml_entry": "x.xml.gz", "page": 1, "measures": [[1, 8]]},
        "provenance": {"n_staves": 15, "min_staff_space_px": 7.5},
        "width": 2200,
        "height": 1555,
    }
    # sp@1024 = 7.5 * (1024 / 2200) = 3.49 px -> PASS for 15-staff landscape, FAIL for 10-staff
    assert bfr.validate_canonical_row_schema(base_row) is None

    row_10 = {**base_row, "provenance": {"n_staves": 10, "min_staff_space_px": 7.5}}
    err_10 = bfr.validate_canonical_row_schema(row_10)
    assert err_10 is not None and err_10.startswith("staff_space_1024_floor:")

    # Raw floor < 6.5 MUST still fail even for 15-staff landscape
    row_raw_low = {**base_row, "provenance": {"n_staves": 15, "min_staff_space_px": 6.0}}
    err_raw = bfr.validate_canonical_row_schema(row_raw_low)
    assert err_raw is not None and err_raw.startswith("staff_space_raw_floor:")


def test_jazz_idiomatic_font_pairing_breaks_lockstep() -> None:
    """Jazz engraving fonts pair idiomatically; classical fonts sample independently (no % 6 lockstep)."""
    rng = random.Random(77)
    for _ in range(20):
        assert bfr.choose_musescore_text_font("MuseJazz", rng) == "MuseJazz Text"
        assert bfr.choose_musescore_text_font("Petaluma", rng) == "Petaluma Script"
        assert bfr.choose_musescore_text_font("Finale Broadway", rng) == "Finale Broadway Text"

    classical_seen = {bfr.choose_musescore_text_font("Leland", rng) for _ in range(60)}
    assert len(classical_seen) >= 3
    assert classical_seen.issubset(set(bfr.MUSESCORE_CLASSICAL_TEXT_FONTS))


def _make_bigband_test_xml(include_existing_rehearsal: bool = False) -> bytes:
    reh_xml = (
        '<direction placement="above"><direction-type>'
        '<rehearsal enclosure="rectangle">Intro</rehearsal>'
        "</direction-type></direction>"
        if include_existing_rehearsal
        else ""
    )
    p1_measures = []
    p2_measures = []
    p3_measures = []
    for m in range(1, 13):
        attr = (
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            if m == 1
            else ""
        )
        r_tag = reh_xml if m == 1 else ""
        p1_measures.append(
            f'<measure number="{m}">{attr}{r_tag}'
            "<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>"
            "</measure>"
        )
        # Guitar comping with <harmony> and repeated bars
        p2_measures.append(
            f'<measure number="{m}">{attr}'
            "<harmony><root><root-step>F</root-step></root><kind>dominant</kind></harmony>"
            "<note><pitch><step>A</step><octave>3</octave></pitch><duration>4</duration><type>whole</type></note>"
            "</measure>"
        )
        # Drumkit with identical repeated bars
        p3_measures.append(
            f'<measure number="{m}">{attr}'
            "<note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>"
            "<duration>4</duration><type>whole</type></note>"
            "</measure>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="3.1">\n'
        "  <part-list>\n"
        '    <score-part id="P1"><part-name>Alto Saxophone</part-name></score-part>\n'
        '    <score-part id="P2"><part-name>Electric Guitar</part-name></score-part>\n'
        '    <score-part id="P3"><part-name>Drumset</part-name>'
        '<midi-instrument id="P3-I1"><midi-channel>10</midi-channel></midi-instrument></score-part>\n'
        "  </part-list>\n"
        f'  <part id="P1">{"".join(p1_measures)}</part>\n'
        f'  <part id="P2">{"".join(p2_measures)}</part>\n'
        f'  <part id="P3">{"".join(p3_measures)}</part>\n'
        "</score-partwise>\n"
    ).encode("utf-8")


def test_stylize_bigband_musicxml_elements_and_determinism() -> None:
    """stylize_bigband_musicxml emits valid MusicXML with <measure-repeat>, <slash>, <rehearsal>, preserving <harmony>."""
    raw = _make_bigband_test_xml(include_existing_rehearsal=False)
    out1, stats1 = bbw.stylize_bigband_musicxml(
        raw,
        seed=99,
        measure_repeat_prob=0.5,
        slash_comping_prob=0.9,
        rehearsal_interval=4,
    )
    out2, stats2 = bbw.stylize_bigband_musicxml(
        raw,
        seed=99,
        measure_repeat_prob=0.5,
        slash_comping_prob=0.9,
        rehearsal_interval=4,
    )
    assert out1 == out2
    assert stats1 == stats2

    root = ET.fromstring(out1)
    assert root.tag == "score-partwise"
    assert set(stats1["rhythm_part_ids"]) == {"P2", "P3"}
    assert stats1["harmonies_before"] == 12
    assert stats1["harmonies_after"] == 12

    mr_starts = [el for el in root.iter("measure-repeat") if el.attrib.get("type") == "start"]
    assert len(mr_starts) >= 1
    assert all(el.text == "1" for el in mr_starts)

    slash_starts = [el for el in root.iter("slash") if el.attrib.get("type") == "start"]
    assert len(slash_starts) >= 1
    assert all(el.attrib.get("use-stems") == "yes" for el in slash_starts)

    rehs = list(root.iter("rehearsal"))
    assert [r.text for r in rehs] == ["A", "B", "C"]
    assert all(r.attrib.get("enclosure") == "rectangle" for r in rehs)


def test_stylize_bigband_musicxml_preserves_existing_rehearsal() -> None:
    """When <rehearsal> already exists in the score, stylizer does not inject duplicates."""
    raw = _make_bigband_test_xml(include_existing_rehearsal=True)
    out, stats = bbw.stylize_bigband_musicxml(raw, seed=7, rehearsal_interval=4)
    assert stats["rehearsal_marks_added"] == 0
    root = ET.fromstring(out)
    rehs = list(root.iter("rehearsal"))
    assert len(rehs) == 1 and rehs[0].text == "Intro"


def test_filter_pdmx_cc0_original_band_strict_gating(tmp_path: pathlib.Path) -> None:
    """Strictly accepts only cc-zero + is_original=True + 8..24 staves + band ensemble + non-blocklisted."""
    csv_path = tmp_path / "mini_pdmx.csv"
    fieldnames = [
        "path", "license", "is_original", "is_draft", "subset:deduplicated",
        "n_tracks", "tracks", "song_length.bars", "title", "song_name",
        "composer_name", "artist_name", "genres", "tags",
    ]
    rows = [
        # PASS: Big Band Jazz (cc-zero, is_original=True, 16 tracks)
        {
            "path": "./data/a/a/QmPassBigBand001.json",
            "license": "cc-zero", "is_original": "True", "is_draft": "False",
            "subset:deduplicated": "True", "n_tracks": "16",
            "tracks": "0-27-32-56-56-56-56-57-57-57-57-65-65-66-66-67",
            "song_length.bars": "64", "title": "Original Swing Chart", "song_name": "Original Swing Chart",
            "composer_name": "Jane Doe", "artist_name": "Jane Doe", "genres": "jazz", "tags": "big band",
        },
        # REJECT: is_original=False (cover/arrangement risk!)
        {
            "path": "./data/a/a/QmRejectCover002.json",
            "license": "cc-zero", "is_original": "False", "is_draft": "False",
            "subset:deduplicated": "True", "n_tracks": "16",
            "tracks": "0-27-32-56-57-65-66-67-56-56-57-57-65-66-0-32",
            "song_length.bars": "64", "title": "Famous Cover", "song_name": "Famous Cover",
            "composer_name": "Arranger", "artist_name": "Arranger", "genres": "jazz", "tags": "big band",
        },
        # REJECT: non-cc-zero license (by-nc)
        {
            "path": "./data/a/a/QmRejectNC003.json",
            "license": "by-nc", "is_original": "True", "is_draft": "False",
            "subset:deduplicated": "True", "n_tracks": "14",
            "tracks": "0-27-32-56-57-65-66-67-56-56-57-57-65-66",
            "song_length.bars": "48", "title": "NC Big Band", "song_name": "NC Big Band",
            "composer_name": "Someone", "artist_name": "Someone", "genres": "jazz", "tags": "big band",
        },
        # REJECT: orchestral bowed strings (violin 40, viola 41, cello 42)
        {
            "path": "./data/a/a/QmRejectOrch004.json",
            "license": "cc-zero", "is_original": "True", "is_draft": "False",
            "subset:deduplicated": "True", "n_tracks": "12",
            "tracks": "40-40-41-42-43-56-57-60-68-70-71-73",
            "song_length.bars": "80", "title": "Original Symphony", "song_name": "Original Symphony",
            "composer_name": "Composer", "artist_name": "Composer", "genres": "classical", "tags": "orchestra",
        },
        # REJECT: blocklisted CID
        {
            "path": "./data/a/a/QmBlockedVault005.json",
            "license": "cc-zero", "is_original": "True", "is_draft": "False",
            "subset:deduplicated": "True", "n_tracks": "12",
            "tracks": "0-27-32-56-57-65-66-67-56-57-65-66",
            "song_length.bars": "32", "title": "Vault Piece", "song_name": "Vault Piece",
            "composer_name": "Vault Composer", "artist_name": "Vault Composer", "genres": "jazz", "tags": "",
        },
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    excl = {"ids": {"qmblockedvault005"}, "titles": set(), "shas": set()}
    selected, stats = bbw.filter_pdmx_cc0_original_band(csv_path, exclusions=excl)
    assert len(selected) == 1
    assert selected[0]["cid"] == "QmPassBigBand001"
    assert selected[0]["ensemble"] == "big_band_jazz"
    assert stats["excluded_blocklist"] == 1

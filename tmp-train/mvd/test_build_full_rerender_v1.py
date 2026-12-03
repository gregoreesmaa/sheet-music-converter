#!/usr/bin/env python3
"""Unit tests for `build_full_rerender_v1.py` (Full Native `bekern-full` Re-Render Builder)."""

from __future__ import annotations

import json
import pathlib
import sys
import xml.etree.ElementTree as ET

import pytest

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_full as bf  # noqa: E402
import build_full_rerender_v1 as bfr  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Zero-Byte C: Isolation
# ---------------------------------------------------------------------------

def test_build_isolated_env_redirects_all_to_d(tmp_path: pathlib.Path) -> None:
    env = bfr.build_isolated_env(
        base_root=tmp_path,
        extra_temp_subdir="ms_test",
        strip_qt_platform=True,
    )
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["OMP_NUM_THREADS"] == "1"
    assert str(tmp_path) in env["TEMP"]
    assert str(tmp_path) in env["TMP"]
    assert str(tmp_path) in env["HF_HOME"]
    assert str(tmp_path) in env["LOCALAPPDATA"]
    assert str(tmp_path) in env["APPDATA"]
    assert str(tmp_path) in env["QML_DISK_CACHE_PATH"]
    assert str(tmp_path) in env["QT_SHADER_CACHE_PATH"]
    assert str(tmp_path) in env["XDG_CACHE_HOME"]
    assert str(tmp_path) in env["MPLCONFIGDIR"]
    assert "QT_QPA_PLATFORM" not in env


# ---------------------------------------------------------------------------
# 2. Commercial-Clean Positive Allowlist & Internal XML Rights
# ---------------------------------------------------------------------------

def test_allowlist_phase1_allowed_and_blocked() -> None:
    assert bfr.check_source_allowlist("openscore_lieder", "mxl")[0] is True
    assert bfr.check_source_allowlist("openscore_string_quartets", "mxl")[0] is True
    assert bfr.check_source_allowlist("dcml_bach_chorales", "mscx")[0] is True
    assert bfr.check_source_allowlist("malerlab_ossq_omr", "musicxml")[0] is True

    # Phase 2 deferred (.krn)
    ok, reason = bfr.check_source_allowlist("nifc_polish_scores", "krn")
    assert not ok and "deferred_phase2" in reason
    ok, reason = bfr.check_source_allowlist("nifc_chopin_first_editions", "krn")
    assert not ok and "deferred_phase2" in reason

    # Hard-blocked sources
    for blocked in (
        "openewld_jazz",
        "debussy_bnf_and_real_hw_local",
        "imslp_pd_plates_and_autographs",
        "rism_iiif_manuscripts",
        "cvc-muscima",
    ):
        ok, reason = bfr.check_source_allowlist(blocked, "mxl")
        assert not ok and "hard_blocked" in reason, f"Expected hard block for {blocked}"

    # Unknown source rejected by default
    ok, reason = bfr.check_source_allowlist("some_random_unverified_scrape", "musicxml")
    assert not ok and "unknown_source" in reason


def test_allowlist_pdmx_composer_and_title_gates() -> None:
    # Pre-1950 PD composer passes
    ok, reason = bfr.check_source_allowlist("pdmx_dedup_clean", "mxl", composer="J. S. Bach", title="Prelude in C")
    assert ok and reason == "ok_pd_composer"

    # Traditional passes with mandatory XML rights flag
    ok, reason = bfr.check_source_allowlist("pdmx_dedup_clean", "mxl", composer="Traditional", title="Greensleeves")
    assert ok and reason == "ok_traditional_needs_xml_rights_check"

    # Modern composer blocked
    ok, reason = bfr.check_source_allowlist("pdmx_dedup_clean", "mxl", composer="Thelonious Monk", title="Blue Monk")
    assert not ok and "modern_composer" in reason

    # Modern title blocked even if composer is claimed Traditional
    ok, reason = bfr.check_source_allowlist("pdmx_dedup_clean", "mxl", composer="Traditional", title="Megalovania (Undertale)")
    assert not ok and "modern_title" in reason

    # Unknown modern arranger blocked
    ok, reason = bfr.check_source_allowlist("pdmx_dedup_clean", "mxl", composer="Chris Perry", title="My Song")
    assert not ok and "unverified_composer" in reason


def test_xml_internal_rights_gate() -> None:
    clean_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="3.1">
      <identification>
        <creator type="composer">Traditional</creator>
        <rights>Public Domain</rights>
      </identification>
      <part id="P1"><measure number="1"><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note></measure></part>
    </score-partwise>"""
    assert bfr.check_xml_internal_rights(clean_xml, require_strict_trad_check=True)[0] is True

    copyrighted_xml = clean_xml.replace(b"Public Domain", b"Copyright 2021 All Rights Reserved")
    ok, reason = bfr.check_xml_internal_rights(copyrighted_xml, require_strict_trad_check=True)
    assert not ok and "copyright" in reason

    arranger_xml = clean_xml.replace(
        b'<creator type="composer">Traditional</creator>',
        b'<creator type="composer">Traditional</creator><creator type="arranger">Jane Modern</creator>',
    )
    ok, reason = bfr.check_xml_internal_rights(arranger_xml, require_strict_trad_check=True)
    assert not ok and "arranger" in reason


# ---------------------------------------------------------------------------
# 3. Hardened EvalBlocklist & Melodic N-Gram Fingerprint
# ---------------------------------------------------------------------------

def _make_melody_xml(pitches: list[tuple[str, int, int]]) -> bytes:
    """Build minimal MusicXML from list of (step, octave, duration)."""
    notes = "".join(
        f"<note><pitch><step>{st}</step><octave>{oc}</octave></pitch><duration>{du}</duration><type>quarter</type></note>"
        for st, oc, du in pitches
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        f'<part id="P1"><measure number="1"><attributes><divisions>4</divisions></attributes>{notes}</measure></part>'
        "</score-partwise>"
    ).encode("utf-8")


def test_eval_blocklist_meta_and_melodic_fingerprint(tmp_path: pathlib.Path) -> None:
    # Non-monotonic 15-note melody with >= 4 distinct intervals
    eval_melody = [
        ("C", 4, 4), ("G", 4, 2), ("E", 4, 2), ("A", 4, 4), ("F", 4, 4),
        ("D", 4, 2), ("B", 4, 2), ("G", 4, 4), ("C", 5, 4), ("E", 4, 2),
        ("A", 4, 2), ("D", 4, 4), ("G", 4, 4), ("C", 4, 4), ("F", 4, 4),
    ]
    eval_xml = _make_melody_xml(eval_melody)
    gt_file = tmp_path / "gt_eval.musicxml"
    gt_file.write_bytes(eval_xml)

    ns_manifest = tmp_path / "ns_manifest.json"
    ns_manifest.write_text(
        json.dumps(
            {
                "pages": [
                    {"page_id": "cdr-test-piece", "work_id": "work-test-piece", "gt_musicxml": str(gt_file), "is_negative_control": False},
                    {"page_id": "nc-blank", "work_id": "work-nc-blank", "gt_musicxml": str(gt_file), "is_negative_control": True},
                ]
            }
        ),
        encoding="utf-8",
    )

    bl = bfr.EvalBlocklist.from_manifests(
        suite31_path=tmp_path / "nonexistent.json",
        northstar_path=ns_manifest,
        gate20_path=tmp_path / "nonexistent2.json",
        load_fingerprints=True,
    )
    assert bl.stats["ns_skipped_neg_control"] == 1
    assert bl.check_metadata("mozart-k458") is not None
    assert bl.check_metadata("cdr-test-piece") is not None

    # Exact melody (even if renamed) is caught by n=12 fingerprint
    assert bl.check_xml_fingerprint(eval_xml) is not None

    # Transposed up an octave -> identical signed intervals -> caught!
    transposed_xml = _make_melody_xml([(s, o + 1, d) for s, o, d in eval_melody])
    assert bl.check_xml_fingerprint(transposed_xml) is not None

    # Trivial monotonic ascending scale -> NOT caught (filtered out as trivial)
    scale_xml = _make_melody_xml(
        [("C", 4, 4), ("D", 4, 4), ("E", 4, 4), ("F", 4, 4), ("G", 4, 4), ("A", 4, 4), ("B", 4, 4)] * 3
    )
    assert bl.check_xml_fingerprint(scale_xml) is None


# ---------------------------------------------------------------------------
# 4. Pre-Render XML Sanitizer (§4.1)
# ---------------------------------------------------------------------------

def test_sanitize_musicxml_strips_print_object_no_except_note_rest() -> None:
    raw = b"""<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="3.1">
      <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>1</divisions></attributes>
          <harmony print-object="no"><root><root-step>C</root-step></root><kind>major</kind></harmony>
          <direction print-object="no"><direction-type><words>Hidden</words></direction-type></direction>
          <note print-object="no">
            <pitch><step>C</step><octave>4</octave></pitch>
            <duration>2</duration>
            <lyric print-object="no"><text>ghost</text></lyric>
          </note>
          <note>
            <rest print-object="no"/>
            <duration>2</duration>
          </note>
        </measure>
      </part>
    </score-partwise>"""
    san_bytes, sha, stats, err = bfr.sanitize_musicxml(raw)
    assert err is None and san_bytes is not None and sha is not None
    assert stats["n_measures"] == 1
    assert stats["stripped_print_object_no"] == 3  # harmony, direction, lyric
    root = ET.fromstring(san_bytes)
    tags = [el.tag.split("}")[-1] for el in root.iter()]
    assert "harmony" not in tags
    assert "direction" not in tags
    assert "lyric" not in tags
    assert "note" in tags
    assert "rest" in tags


def test_sanitize_musicxml_rejects_empty_measures() -> None:
    empty = b"""<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="3.1">
      <part id="P1"><measure number="1"></measure></part>
    </score-partwise>"""
    san_bytes, _, _, err = bfr.sanitize_musicxml(empty)
    assert san_bytes is None and err == "empty_no_notes"


# ---------------------------------------------------------------------------
# 5. `<harm>` Negative Regexes & Gate 5.3
# ---------------------------------------------------------------------------

def test_harm_negative_regexes() -> None:
    for good in (
        "C", "F#m7", "Bbmaj7/D", "G7sus4", "Ebm", "Cdim7", "A/C#",
        "@0 F#7", "@12 Bm7/D", "@0 C @16 G7", "N.C.", "NC", "@0 N.C.", "@8 NC",
    ):
        assert bfr.validate_harm_span(good) is None, f"Unexpected reject for {good}"

    # Rootless
    assert bfr.validate_harm_span("m7") is not None
    assert bfr.validate_harm_span("@0 m7") is not None
    assert bfr.validate_harm_span("/G") is not None
    # Double-root
    assert bfr.validate_harm_span("CG") is not None
    assert bfr.validate_harm_span("@4 F#B") is not None
    # Leaked MusicXML enum
    assert bfr.validate_harm_span("Cdominant-seventh") is not None
    assert bfr.validate_harm_span("@0 Gmajor-seventh") is not None
    assert bfr.validate_harm_span("Dminor-seventh") is not None
    assert bfr.validate_harm_span("Bhalf-diminished") is not None
    assert bfr.validate_harm_span("Csuspended-fourth") is not None


def test_gate_5_3_neg_control_and_header_stripping() -> None:
    # Empty neg_control skips non-empty FSA and emits [BOS_ID, EOS_ID]
    ok, meta, err = bfr.validate_gate_5_3([], is_neg_control=True)
    assert ok and err is None
    assert meta["n_music_ids"] == 2

    # Valid 2-system page: s00 has <schema:full>, s01 does NOT
    s00 = "<schema:full> <staff> clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar <harm> C </text_span>"
    s01 = "<staff> clef-G-2 key+0 time-4-4 half G 4 half C 5 bar"
    ok, meta, err = bfr.validate_gate_5_3([s00, s01], is_neg_control=False)
    assert ok, f"Gate 5.3 failed unexpectedly: {err}"
    assert meta["layer3_counts"]["harm"] == 1

    # s01 carrying <schema:full> MUST fail
    ok_bad, _, err_bad = bfr.validate_gate_5_3([s00, "<schema:full> " + s01], is_neg_control=False)
    assert not ok_bad and "s01_has_schema_full" in (err_bad or "")

    # Leaked enum in <harm> MUST fail
    s00_bad = "<schema:full> <staff> clef-G-2 key+0 time-4-4 whole C 4 bar <harm> Cdominant-seventh </text_span>"
    ok_h, _, err_h = bfr.validate_gate_5_3([s00_bad], is_neg_control=False)
    assert not ok_h and "harm_leaked_enum" in (err_h or "")


def test_procedural_harmonizer_produces_valid_harmonies() -> None:
    raw = _make_melody_xml([("C", 4, 4), ("E", 4, 4), ("G", 4, 4), ("C", 5, 4)])
    harmonized = bfr.inject_procedural_harmonies(raw, seed=42)
    root = ET.fromstring(harmonized)
    harms = [el for el in root.iter() if el.tag.split("}")[-1] == "harmony"]
    assert len(harms) == 1
    assert harms[0].find("root/root-step").text == "C"


# ---------------------------------------------------------------------------
# 6. [P0] MuseScore Font Preservation (`MScoreBC` & `<musicalTextFont>`)
# ---------------------------------------------------------------------------

def test_p0_musescore_font_preservation(tmp_path: pathlib.Path) -> None:
    # [P0] figuredBassFontFace MUST NOT be overwritten (preserves MScoreBC)
    assert "figuredBassFontFace" not in bfr.MUSESCORE_TEXT_FONT_KEYS

    for m_font in bfr.MUSESCORE_ENGRAVING_FONTS:
        style_p = tmp_path / f"style_{m_font.replace(' ', '_')}.mss"
        bfr.write_musescore_style_mss(
            style_p,
            music_font=m_font,
            text_font="Edwin",
            page_size="a4",
            margin_frac=0.12,
            layout_profile="cutaway",
            spacing_profile="tight",
        )
        txt = style_p.read_text(encoding="utf-8")
        assert "<figuredBassFontFace>" not in txt
        assert f"<musicalSymbolFont>{m_font}</musicalSymbolFont>" in txt
        assert f"<musicalTextFont>{m_font} Text</musicalTextFont>" in txt
        assert "<musicalTextFont>Edwin</musicalTextFont>" not in txt
        assert "<hideEmptyStaves>1</hideEmptyStaves>" in txt
        assert "<pageOddLeftMargin>" in txt
        assert "<measureSpacing>1.05</measureSpacing>" in txt


# ---------------------------------------------------------------------------
# 7. [P0] Hard `max_width <= 2480` Clamp (Clean & Post-Degrade)
# ---------------------------------------------------------------------------

def test_p0_hard_max_width_clamp(tmp_path: pathlib.Path) -> None:
    import random
    from PIL import Image

    # Oversized clean image -> clamped to 2480
    big_im = Image.new("RGB", (2800, 3600), (255, 255, 255))
    clean_p = tmp_path / "big_clean.jpg"
    w, h, q, sf = bfr.save_clean_jpeg(big_im, clean_p, random.Random(1))
    assert w == bfr.MAX_IMAGE_WIDTH
    assert h == int(round(3600 * (2480 / 2800)))
    assert 72 <= q <= 92
    assert sf < 1.0

    # Oversized post-degrade file on disk -> hard clamped to <= 2480
    over_p = tmp_path / "post_deg_over.jpg"
    Image.new("RGB", (2640, 3300), (240, 240, 235)).save(over_p, format="JPEG", quality=85)
    w2, h2, sf2 = bfr.clamp_image_file_max_width(over_p, max_width=bfr.MAX_IMAGE_WIDTH)
    assert w2 == bfr.MAX_IMAGE_WIDTH
    assert h2 == int(round(3300 * (2480 / 2640)))
    assert sf2 < 1.0
    with Image.open(over_p) as checked:
        assert checked.width == bfr.MAX_IMAGE_WIDTH

    # Already-compliant image -> untouched
    ok_p = tmp_path / "ok.jpg"
    Image.new("RGB", (1800, 2400), (255, 255, 255)).save(ok_p, format="JPEG", quality=85)
    w3, h3, sf3 = bfr.clamp_image_file_max_width(ok_p, max_width=bfr.MAX_IMAGE_WIDTH)
    assert (w3, h3, sf3) == (1800, 2400, 1.0)


# ---------------------------------------------------------------------------
# 8. VARIANCE.md v3 §6.2: 14-Field Canonical Row Schema & Normalizers
# ---------------------------------------------------------------------------

def test_canonical_row_schema_14_fields() -> None:
    assert len(bfr.CANONICAL_ROW_SCHEMA_FIELDS) == 14
    valid_printed = {
        "image": "D:/tmp/rerender_full/p01.jpg",
        "bekerns": ["D:/tmp/rerender_full/p01_s00.txt"],
        "layer_mask": 15,
        "domain": "printed",
        "license": "CC0-1.0",
        "source_id": "openscore_lieder",
        "xml_ref": {
            "sha256": "abc123",
            "xml_entry": "sidecars/xml/abc123.musicxml.gz",
            "page": [1, 2],
            "measures": [[1, 4]],
        },
        "generator": "verovio@6.4.1",
        "capture": "photo",
        "era": "19c",
        "style": "romantic_art_song",
        "purpose": "vocal_choral",
        "tier": "T5_vocal_ensemble",
        "orientation": "portrait",
        "width": 1654,
        "height": 2339,
    }
    assert bfr.validate_canonical_row_schema(valid_printed) is None

    # Width > 2480 fails schema validation
    bad_w = dict(valid_printed, width=2500)
    assert bfr.validate_canonical_row_schema(bad_w) is not None

    # Missing field fails
    bad_missing = dict(valid_printed)
    del bad_missing["orientation"]
    assert "missing_field:orientation" in (bfr.validate_canonical_row_schema(bad_missing) or "")

    # Valid neg_control
    valid_nc = dict(
        valid_printed,
        bekerns=[],
        domain="neg_control",
        xml_ref=None,
        generator="neg_control@1.0",
        era="unknown",
        style="neg_control",
        purpose="neg_control",
        tier="neg_control",
    )
    assert bfr.validate_canonical_row_schema(valid_nc) is None

    # Normalizers
    assert bfr.normalize_era("18c") == "<=18c"
    assert bfr.normalize_era("21c") == "20c_21c"
    assert bfr.normalize_era("", composer="J. S. Bach") == "<=18c"
    assert bfr.normalize_era("", composer="Edward Elgar") == "20c_21c"
    assert bfr.normalize_tier(1) == "T1_solo"
    assert bfr.normalize_tier(2) == "T3_keyboard"
    assert bfr.normalize_tier(4) == "T4_quartet_satb"
    assert bfr.normalize_tier(6) == "T5_vocal_ensemble"


# ---------------------------------------------------------------------------
# 9. VARIANCE.md v3 §1.3: Transposed vs Concert-Pitch & Mid-Piece Doubling
# ---------------------------------------------------------------------------

def test_v3_transposition_concert_pitch_and_doubling() -> None:
    # Bb Clarinet written D4 in key of D (+2 fifths) -> sounds C4 in key of C (0 fifths)
    measures_xml = "".join(
        f'<measure number="{i}">'
        + (
            "<attributes><divisions>1</divisions><key><fifths>2</fifths></key>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef><sign>G</sign><line>2</line></clef>"
            "<transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose></attributes>"
            if i == 1
            else ""
        )
        + "<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>"
        + "</measure>"
        for i in range(1, 9)
    )
    xml_bytes = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="3.1">'
        '<part-list><score-part id="P1"><part-name>Clarinet in Bb</part-name></score-part></part-list>'
        f'<part id="P1">{measures_xml}</part>'
        "</score-partwise>"
    ).encode("utf-8")

    # Transposed mode preserves <transpose> and written D4
    tr_out, tr_info = bfr.apply_transposition_and_doubling(xml_bytes, mode="transposed", seed=7, inject_doubling=False)
    assert tr_info["transposition_mode"] == "transposed"
    assert tr_info["parts_converted_to_concert"] == 0
    tr_root = ET.fromstring(tr_out)
    assert tr_root.find(".//transpose") is not None
    assert tr_root.find(".//note/pitch/step").text == "D"

    # Concert-pitch mode shifts D4 -> C4, key +2 -> 0, drops <transpose>, and injects doubling cue
    cp_out, cp_info = bfr.apply_transposition_and_doubling(xml_bytes, mode="concert_pitch", seed=7, inject_doubling=True)
    assert cp_info["transposition_mode"] == "concert_pitch"
    assert cp_info["parts_converted_to_concert"] == 1
    assert cp_info["doubling_injected"] is True
    assert cp_info["doubling_text"] in bfr._DOUBLING_CUES
    cp_root = ET.fromstring(cp_out)
    assert cp_root.find(".//transpose") is None
    assert cp_root.find(".//key/fifths").text == "0"
    assert cp_root.find(".//note/pitch/step").text == "C"
    words_texts = [el.text for el in cp_root.iter("words") if el.text]
    assert cp_info["doubling_text"] in words_texts


# ---------------------------------------------------------------------------
# 10. VARIANCE.md v3 §1.4: Jazz Shorthand (Δ/ø/-7) & Continental H/B
# ---------------------------------------------------------------------------

def test_v3_jazz_shorthand_and_continental_hb_harmonies() -> None:
    xml_bytes = b"""<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="3.1">
      <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1">
          <attributes><divisions>1</divisions></attributes>
          <harmony><root><root-step>B</root-step></root><kind>half-diminished</kind></harmony>
          <note><pitch><step>B</step><octave>4</octave></pitch><duration>2</duration><type>half</type></note>
          <harmony><root><root-step>C</root-step></root><kind>major-seventh</kind></harmony>
          <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
          <harmony><root><root-step>D</root-step></root><kind>minor-seventh</kind></harmony>
          <note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
        </measure>
      </part>
    </score-partwise>"""

    styled, info = bfr.style_harmonies_v3(xml_bytes, seed=123, jazz_rate=1.0, continental_rate=1.0)
    assert info["jazz_shorthand_applied"] is True
    assert info["continental_hb_applied"] is True
    assert info["harmonies_styled"] == 3

    root = ET.fromstring(styled)
    harms = list(root.iter("harmony"))
    assert len(harms) == 3
    # Canonical elements preserved; visual `text` attributes applied
    assert harms[0].find("root/root-step").text == "B"
    assert harms[0].find("root/root-step").attrib.get("text") == "H"
    assert harms[0].find("kind").text == "half-diminished"
    assert harms[0].find("kind").attrib.get("text") in ("ø7", "ø")
    assert harms[1].find("kind").text == "major-seventh"
    assert harms[1].find("kind").attrib.get("text") in ("Δ7", "Δ")
    assert harms[2].find("kind").text == "minor-seventh"
    assert harms[2].find("kind").attrib.get("text") == "-7"


# ---------------------------------------------------------------------------
# 11. VARIANCE.md v3 §2.2 & §2.1: Layout Geometry & Renderer Mix Weights
# ---------------------------------------------------------------------------

def test_v3_layout_geometry_and_renderer_weights() -> None:
    import random

    rng = random.Random(2026)
    land_cnt = 0
    profiles = set()
    for i in range(1000):
        g = bfr.sample_layout_geometry(rng, n_staves=(i % 6) + 1, landscape_rate=0.34)
        assert 0.03 <= g["margin_frac"] <= 0.18
        if g["page_size"] in bfr.LANDSCAPE_PAGE_SIZES:
            land_cnt += 1
        profiles.add(g["layout_profile"])
    assert 0.30 <= land_cnt / 1000.0 <= 0.38
    assert {"standard", "pocket", "large_print", "cutaway"}.issubset(profiles)

    # Default 60/30/10 renderer mix
    assert bfr.compute_renderer_targets(100, 0.60, 0.30, 0.10) == (60, 30, 10)
    # Custom weights normalized cleanly
    v, m, o = bfr.compute_renderer_targets(120, 0.50, 0.35, 0.15)
    assert v + m + o == 120 and v == 60 and m == 42 and o == 18


# ---------------------------------------------------------------------------
# 12. R1 Fixes: <harm> Rate Cap, Default Photo Rate & v3 Stratified NegControls
# ---------------------------------------------------------------------------

def test_r1_harm_injection_cap_and_default_photo_rate() -> None:
    # Default photo rate is 0.65 (strictly inside [0.55, 0.68]) and default NC share is 300/10300 = 2.91% in [2.0%, 3.5%]
    ns = bfr.parse_args([])
    assert ns.photo_rate == pytest.approx(0.65)
    assert 0.55 <= ns.photo_rate <= 0.68
    assert ns.target_neg_control == 300
    nc_rate = ns.target_neg_control / (ns.target_printed + ns.target_neg_control)
    assert 0.02 <= nc_rate <= 0.035

    # Simulate 200 scores with 0% native harmony -> procedural injection lands in [0.06, 0.095]
    n_harm_0 = 0
    for n_ready in range(200):
        if bfr.should_inject_procedural_harmony(n_ready=n_ready, n_harm=n_harm_0):
            n_harm_0 += 1
    assert 0.06 <= (n_harm_0 / 200.0) <= 0.095

    # Simulate 200 scores with 6% native harmony -> combined rate stays <= 0.095
    n_harm_6 = 0
    for n_ready in range(200):
        has_native = (n_ready % 17 == 0)  # ~6% native
        if has_native:
            n_harm_6 += 1
        elif bfr.should_inject_procedural_harmony(n_ready=n_ready, n_harm=n_harm_6):
            n_harm_6 += 1
    assert 0.06 <= (n_harm_6 / 200.0) <= 0.095

    # Simulate 200 scores where native harmony is already 10% -> 0 procedural injections added
    n_harm_10 = 0
    proc_added = 0
    for n_ready in range(200):
        if n_ready % 10 == 0:
            n_harm_10 += 1
        elif bfr.should_inject_procedural_harmony(n_ready=n_ready, n_harm=n_harm_10):
            n_harm_10 += 1
            proc_added += 1
    assert proc_added == 0


def test_r1_generate_neg_controls_delegates_to_v3_stratified_plan() -> None:
    import os
    import shutil
    import time
    from collections import Counter

    d_tmp = pathlib.Path(r"D:\tmp\rerender_full\tmp") / f"pytest_bfr_nc_{os.getpid()}_{int(time.time() * 1000)}"
    d_tmp.mkdir(parents=True, exist_ok=True)
    try:
        rows = bfr.generate_neg_controls(
            count=20,
            out_dir=d_tmp,
            master_seed=12345,
            mscz_rs_commit="testcommit",
            photo_rate=0.50,
            landscape_rate=0.35,
        )
        assert len(rows) == 20
        cats = Counter(r["neg_category"] for r in rows)
        assert cats["blank_staves"] / 20 <= 0.35
        assert cats["hard_confounder"] / 20 >= 0.30
        for r in rows:
            assert bfr.validate_canonical_row_schema(r) is None
            assert r["bekerns"] == []
            assert r["layer_mask"] == 15
            assert r["provenance"]["engraver"] == "neg_control"
            assert r["width"] <= bfr.MAX_IMAGE_WIDTH
    finally:
        shutil.rmtree(d_tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 13. R3 Fixes: MS4 Landscape `<page-layout>` Stripping & `sp@1024 >= 4.5` Gate
# ---------------------------------------------------------------------------

def test_r3_strip_page_layout_for_musescore() -> None:
    raw = b"""<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="3.1">
      <defaults>
        <scaling><millimeters>7.0</millimeters><tenths>40</tenths></scaling>
        <page-layout>
          <page-height>1683</page-height>
          <page-width>1190</page-width>
          <page-margins type="both">
            <left-margin>70</left-margin><right-margin>70</right-margin>
          </page-margins>
        </page-layout>
        <word-font font-family="Edwin"/>
      </defaults>
      <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
      <part id="P1">
        <measure number="1">
          <print new-page="yes">
            <page-layout>
              <page-height>1683</page-height>
              <page-width>1190</page-width>
            </page-layout>
            <system-layout><system-distance>100</system-distance></system-layout>
          </print>
          <attributes><divisions>1</divisions></attributes>
          <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>
        </measure>
      </part>
    </score-partwise>"""

    stripped = bfr.strip_page_layout_for_musescore(raw)
    root = ET.fromstring(stripped)
    assert root.find(".//page-layout") is None
    assert root.find("./defaults/scaling") is None
    # Sibling tags inside <defaults> and <print> must be preserved
    assert root.find("./defaults/word-font") is not None
    assert root.find(".//print/system-layout") is not None
    assert root.find(".//note/pitch/step").text == "C"

    # No-op when <page-layout> and <scaling> are already absent
    assert bfr.strip_page_layout_for_musescore(stripped) == stripped


def test_r4_parse_spatium_mm_from_xml() -> None:
    xml_with_scaling = ET.fromstring(
        """<score-partwise version="3.1">
          <defaults>
            <scaling><millimeters>5.6</millimeters><tenths>40</tenths></scaling>
          </defaults>
        </score-partwise>"""
    )
    assert abs(bfr.parse_spatium_mm_from_xml(xml_with_scaling, 1.95) - 1.4) < 1e-6

    # Namespaced MusicXML + non-40 tenths
    xml_ns = ET.fromstring(
        """<score-partwise xmlns="http://www.musicxml.org/ns/musicxml" version="3.1">
          <defaults>
            <scaling><millimeters>8.4</millimeters><tenths>42</tenths></scaling>
          </defaults>
        </score-partwise>"""
    )
    assert abs(bfr.parse_spatium_mm_from_xml(xml_ns, 1.75) - 2.0) < 1e-6

    # Missing <scaling> falls back to .mss spatium_mm
    xml_missing = ET.fromstring(
        """<score-partwise version="3.1"><defaults><word-font font-family="Edwin"/></defaults></score-partwise>"""
    )
    assert bfr.parse_spatium_mm_from_xml(xml_missing, 1.88) == 1.88

    # Invalid / zero tenths falls back safely
    xml_bad = ET.fromstring(
        """<score-partwise version="3.1">
          <defaults><scaling><millimeters>7.0</millimeters><tenths>0</tenths></scaling></defaults>
        </score-partwise>"""
    )
    assert bfr.parse_spatium_mm_from_xml(xml_bad, 1.88) == 1.88


def test_r3_sp_at_1024_gate_and_spatium_clamp(tmp_path: pathlib.Path) -> None:
    # 1. Every (page_size, layout_profile) in write_musescore_style_mss must guarantee sp@1024 >= 4.5
    for pg_size, (w_mm, h_mm, _) in bfr.PAGE_SIZE_MM.items():
        for lp in ("standard", "pocket", "large_print", "cutaway"):
            style_p = tmp_path / f"st_{pg_size}_{lp}.mss"
            sp_mm = bfr.write_musescore_style_mss(
                style_p,
                music_font="Leland",
                text_font="Edwin",
                page_size=pg_size,
                margin_frac=0.08,
                layout_profile=lp,
                spacing_profile="normal",
            )
            sp_1024 = (sp_mm / max(w_mm, h_mm)) * 1024.0
            assert sp_1024 >= bfr.MIN_STAFF_SPACE_1024_PX, (
                f"{pg_size}/{lp} produced sp@1024={sp_1024:.2f} < {bfr.MIN_STAFF_SPACE_1024_PX}"
            )

    # 2. Schema gate rejects sp@1024 < 4.5 (e.g. sc_00021_p03: 7.99 * 1024 / 2046 = 4.00)
    base_row = {
        "image": "D:/tmp/rerender_full/p01.jpg",
        "bekerns": ["D:/tmp/rerender_full/p01_s00.txt"],
        "layer_mask": 15,
        "domain": "printed",
        "license": "CC0-1.0",
        "source_id": "openscore_lieder",
        "xml_ref": {
            "sha256": "abc123",
            "xml_entry": "sidecars/xml/abc123.musicxml.gz",
            "page": [1, 2],
            "measures": [[1, 4]],
        },
        "generator": "musescore4@4.x",
        "capture": "clean",
        "era": "20c_21c",
        "style": "contemporary_band",
        "purpose": "conductor_ensemble",
        "tier": "T5_vocal_ensemble",
        "orientation": "portrait",
        "width": 1447,
        "height": 2046,
        "provenance": {"min_staff_space_px": 7.99},
    }
    assert bfr.compute_sp_at_1024(7.99, 1447, 2046) < bfr.MIN_STAFF_SPACE_1024_PX
    err = bfr.validate_canonical_row_schema(base_row)
    assert err is not None and "staff_space_1024_floor" in err

    # Raw staff-space floor < 6.5 also rejected
    raw_bad = dict(base_row, provenance={"min_staff_space_px": 6.2})
    err_raw = bfr.validate_canonical_row_schema(raw_bad)
    assert err_raw is not None and "staff_space_raw_floor" in err_raw

    # Passing row (9.5 * 1024 / 2046 = 4.75 >= 4.5)
    good_row = dict(base_row, provenance={"min_staff_space_px": 9.5})
    assert bfr.validate_canonical_row_schema(good_row) is None

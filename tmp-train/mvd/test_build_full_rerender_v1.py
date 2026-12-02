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
    for good in ("C", "F#m7", "Bbmaj7/D", "G7sus4", "Ebm", "Cdim7", "A/C#", "@0 F#7", "@12 Bm7/D", "@0 C @16 G7"):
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

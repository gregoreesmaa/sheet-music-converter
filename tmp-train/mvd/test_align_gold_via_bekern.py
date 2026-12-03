#!/usr/bin/env python3
"""Unit tests for Fix-R1-8: <staff> tracking, XML namespaces/backup/mismatch, license gates, and slicer hygiene."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import align_gold_via_bekern as agb  # noqa: E402
import build_clean_strips_and_tails as bcst  # noqa: E402
import modelfree_slicer as mfs  # noqa: E402


def test_parse_bekern_tracks_staff_separator() -> None:
    """Multi-staff `voice-1` notes separated by `<staff>` MUST NOT interleave."""
    # 2-staff piano system, 2 bars:
    # Staff 0 voice-1: m1 C5 E5 G5 F#5 | m2 G5 Bb5 A5 D5
    # Staff 1 voice-1: m1 C3 G3 C3 G3  | m2 D3 A3 D3 A3
    bekern = (
        "clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 "
        "voice-1 quarter C 5 quarter E 5 quarter G 5 quarter F 5 a1 "
        "<staff> "
        "voice-1 quarter C 3 quarter G 3 quarter C 3 quarter G 3 "
        "bar "
        "voice-1 quarter G 5 quarter B 5 a-1 quarter A 5 quarter D 5 "
        "<staff> "
        "voice-1 quarter D 3 quarter A 3 quarter D 3 quarter A 3 "
        "bar"
    )
    sig = agb.parse_bekern_system_signature(bekern, sys_idx=0)
    assert sig.n_staves == 2
    assert sig.n_measures == 2
    assert "s0_voice-1" in sig.voice_streams
    assert "s1_voice-1" in sig.voice_streams
    # Staff 0 pitches: C5=72, E5=76, G5=79, F#5=78, G5=79, Bb5=82, A5=81, D5=74
    assert sig.voice_streams["s0_voice-1"][0] == (72, 76, 79, 78, 79, 82, 81, 74)
    # Staff 1 pitches: C3=48, G3=55, C3=48, G3=55, D3=50, A3=57, D3=50, A3=57
    assert sig.voice_streams["s1_voice-1"][0] == (48, 55, 48, 55, 50, 57, 50, 57)
    # Primary melody is s0_voice-1 (not interleaved with bass!)
    assert sig.melody_pitches == (72, 76, 79, 78, 79, 82, 81, 74)


def test_allowed_archives_and_blocked_substrings() -> None:
    """All 6 formerly dead colon-prefixed archives work; doremi/deb_/btv1b blocked."""
    for arch in (
        "archive_bsb_sbb:sbb",
        "archive_bsb_sbb:bsb",
        "archive_onb_loc_bach:d-leb",
        "rism_iiif:d-b",
        "rism_iiif:d-dl",
        "rism_iiif:d-mbs",
    ):
        assert agb.is_commercial_clean(arch, "PDM 1.0", "CC0-1.0"), f"Should allow {arch}"

    assert not agb.is_commercial_clean("slub-dresden", "PDM 1.0", image_path="/data/deb_001.jpg")
    assert not agb.is_commercial_clean("slub-dresden", "PDM 1.0", image_path="/data/btv1b12345.jpg")
    assert not agb.is_commercial_clean("slub-dresden", "PDM 1.0", score_path="/data/doremi/score.mxl")
    assert not agb.is_commercial_clean("slub-dresden", "PDM 1.0", digital_license="CC-BY-3.0")


def test_xml_namespace_stripping_backup_and_part_measure_mismatch() -> None:
    """Namespaced MusicXML parses cleanly; <backup> keeps staves separate; mismatch detected."""
    ns_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise xmlns="http://www.musicxml.org/ns/score-partwise" version="3.1">'
        '<part id="P1">'
        '<measure number="1">'
        '<attributes><divisions>4</divisions><staves>2</staves></attributes>'
        '<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>'
        '<backup><duration>8</duration></backup>'
        '<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>'
        '<note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>'
        '</measure>'
        '</part>'
        '<part id="P2">'
        '<measure number="1"><attributes><divisions>4</divisions></attributes>'
        '<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note></measure>'
        '<measure number="2">'
        '<note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note></measure>'
        '</part>'
        '</score-partwise>'
    ).encode("utf-8")

    measures, meta = agb.extract_mxl_measures(ns_xml)
    assert meta["n_parts"] == 2
    assert meta["n_staves"] == 3
    assert meta["part_measure_counts"] == [1, 2]
    assert meta["part_measure_mismatch"] is True
    assert len(measures) == 2

    # Ensure extract_melodic_ngrams works on namespaced XML without error
    ng12, ng10 = agb.extract_melodic_ngrams(ns_xml)
    assert isinstance(ng12, set) and isinstance(ng10, set)


def test_modelfree_slicer_quarantine_and_license_gate() -> None:
    assert mfs.check_quarantine_and_license({"image_path": r"D:\tmp\deb_001.jpg"})[0] is True
    assert mfs.check_quarantine_and_license({"work_source_path": r"D:\tmp\DoReMi\foo.mxl"})[0] is True
    assert mfs.check_quarantine_and_license({"archive": "gallica"})[0] is True
    assert mfs.check_quarantine_and_license({"digital_license": "CC-BY-NC 4.0"})[0] is True
    assert mfs.check_quarantine_and_license({"image_path": r"D:\tmp\slub_001.jpg", "license": "PDM 1.0"})[0] is False


def test_build_clean_strips_eval_blocklist_and_license_allowlist() -> None:
    assert bcst.normalize_allowlist_license("CC0-1.0") == "CC0 1.0"
    assert bcst.normalize_allowlist_license("PDM-1.0") == "PDM 1.0"
    assert bcst.normalize_allowlist_license("CC-BY-4.0") == "CC-BY 4.0"
    assert bcst.normalize_allowlist_license("MIT") == "MIT"
    assert bcst.normalize_allowlist_license("Apache-2.0") == "Apache-2.0"
    assert bcst.normalize_allowlist_license("PD") is None
    assert bcst.normalize_allowlist_license("CC-BY-3.0") is None
    assert bcst.normalize_allowlist_license("CC-BY-NC-4.0") is None

    slugs, hashes = bcst.load_eval_exclusion_sets()
    assert len(hashes) >= 45  # Suite31 clean + photo sha256s loaded from item["clean"]["sha256"]
    assert "mozart-k464" in slugs  # hw-mozart-k464 stripped of hw-
    assert "ds0072-3" in slugs  # gate20/exclusion.json loaded
    assert bcst.match_eval_slug(slugs, "Mozart_K464_quartet") is not None
    assert bcst.is_quarantined_name("hw-mozart-k458") is not None

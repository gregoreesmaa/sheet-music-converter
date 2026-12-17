#!/usr/bin/env python3
"""Unit tests for `@i`-safe `<schema:full>` `bekern_canon.py` (Spec §5.4.1)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bekern_canon
from bekern_canon import (
    canonicalize_bekern,
    canonicalize_bekern_full,
    canonicalize_bekern_text,
    canonicalize_bekern_tokens,
)


def test_bekern_canon_unpitched_perm_cumulative_i_and_multitoken_attrs():
    """Review Focus #3: `<transpose>`, `unpitched`, `<multirest>`, alternating meter, cumulative `@i`."""
    src = (
        "<schema:full> <part> <part_name> Horn in F </text_span> "
        "<staff-def> lines-5 clef-perc time-3-4 time-2-4 <transpose> -1 -2 "
        "voice-2 quarter D 4 <chord> unpitched eighth E 4 "
        "voice-1 grace unpitched eighth C 4 "
        "<multirest> multirest-2 bar "
        "<sys_lyr> v=1 hi @1 </text_span> "
        "<dir> out @99 </text_span>"
    )
    canon = canonicalize_bekern_full(src)
    assert "time-3-4 time-2-4" in canon
    assert "<part_name> Horn in F </text_span>" in canon
    assert "<transpose> -1 -2" in canon
    assert "<multirest> multirest-2" in canon
    # Original noteheads:
    #   voice-2: 0=quarter D 4, 1=unpitched eighth E 4
    #   voice-1: 2=grace unpitched eighth C 4
    # After voice regrouping (voice-1 before voice-2):
    #   voice-1: 0=grace unpitched eighth C 4 (was 2)
    #   voice-2: 1=quarter D 4 (was 0), 2=unpitched eighth E 4 (was 1)
    # Wait: within voice-2 chord, D4 (midi 62) vs E4 (midi 64) stays D4 then E4.
    # So old @1 (E4) remaps to @2; old @99 (>= total_sys_notes=3) is preserved verbatim as @99!
    assert "@2" in canon
    assert "@99" in canon
    # Idempotence
    assert canonicalize_bekern_full(canon) == canon


def test_bekern_canon_voice_and_chord_perm_composition_with_cumulative_sys_offset():
    """Compose @perm_voice + @perm_chord across multiple measures & staves with cumulative offset."""
    # Measure 1, Staff 0: 2 notes (0: C4, 1: E4)
    # Measure 1, Staff 1: voice-2 has chord (G4 <chord> C4) [old 2, 3], voice-1 has A4 [old 4]
    # After voice regrouping on Staff 1: voice-1 (A4) -> local 0, voice-2 (G4 <chord> C4) -> local 1, 2
    # After chord pitch sort on voice-2: C4 -> local 1, G4 -> local 2
    # Cumulative offset for Staff 1 = 2:
    #   old 2 (G4) -> 2 + 2 = 4
    #   old 3 (C4) -> 2 + 1 = 3
    #   old 4 (A4) -> 2 + 0 = 2
    src = (
        "<schema:full> "
        "<part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 "
        "quarter C 4 quarter E 4 "
        "<staff> "
        "voice-2 quarter G 4 <chord> quarter C 4 "
        "voice-1 quarter A 4 "
        "bar "
        "<sys_lyr> v=1 top @0 g_note @2 c_note @3 a_note @4 oob @10 </text_span>"
    )
    canon = canonicalize_bekern_full(src)
    assert "top @0" in canon
    assert "g_note @4" in canon
    assert "c_note @3" in canon
    assert "a_note @2" in canon
    assert "oob @10" in canon
    assert canonicalize_bekern_full(canon) == canon


def test_bekern_canon_leading_headers_no_cross_clef_sort_and_part_name_preserved():
    """Never sort/dedup headers across clef-* staff boundaries; preserve <group>/<part>/<part_name>."""
    src = (
        "<schema:full> <score_meta> Title </score_meta> "
        "<group> brace <part> <part_name> Piano </text_span> "
        "<staff-def> lines-5 time-3-4 key-2 clef-G-2 <transpose> 0 0 "
        "<staff-def> lines-5 key-2 clef-F-4 time-3-4 "
        "quarter C 4 bar"
    )
    canon = canonicalize_bekern_full(src)
    assert canon.startswith("<schema:full> <score_meta> Title </score_meta>")
    assert "<group> brace <part> <part_name> Piano </text_span>" in canon
    # Staff 0: clef-G-2 key-2 time-3-4 (unobservable <transpose> 0 0 stripped for Piano)
    # Staff 1: <staff-def> lines-5 clef-F-4 key-2 time-3-4
    idx_g = canon.index("clef-G-2")
    idx_f = canon.index("clef-F-4")
    assert idx_g < idx_f
    assert "<transpose>" not in canon
    assert "clef-G-2 key-2 time-3-4 <staff-def> lines-5 clef-F-4 key-2 time-3-4" in canon
    assert canonicalize_bekern_full(canon) == canon


def test_bekern_canon_measure_attrs_and_atomic_multitoken_peel():
    """Single-token full measure attrs and atomic <transpose>/<multirest> peel across voice reorder."""
    src = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "voice-2 quarter C 4 "
        "15ma-open pedal-sost-open <inst-change> <transpose> -1 -2 <pickup> D.C. "
        "voice-1 quarter E 4 bar"
    )
    canon = canonicalize_bekern_full(src)
    # Trailing measure attrs before voice-1 must stay attached before voice-1 after reorder
    assert "15ma-open pedal-sost-open <inst-change> <transpose> -1 -2 <pickup> D.C. voice-1 quarter E 4" in canon
    assert canon.index("voice-1") < canon.index("voice-2")


def test_bekern_canon_lone_rest_whole_empty_tail_guard():
    """Lone [voice-N] rest whole (barlen < 4.0) -> bar-rest ONLY when zero modifier tail tokens."""
    # 3/4 bar with bare rest whole -> bar-rest
    src_bare = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-3-4 "
        "voice-1 rest whole bar"
    )
    canon_bare = canonicalize_bekern_full(src_bare)
    assert "voice-1 bar-rest bar" in canon_bare

    # 3/4 bar with rest whole fermata -> MUST NOT collapse to bar-rest
    src_fermata = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-3-4 "
        "voice-1 rest whole fermata bar"
    )
    canon_fermata = canonicalize_bekern_full(src_fermata)
    assert "voice-1 rest whole fermata bar" in canon_fermata

    # 4/4 bar with rest whole (barlen == 4.0, not < 4.0) -> keep rest whole
    src_44 = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "voice-1 rest whole bar"
    )
    canon_44 = canonicalize_bekern_full(src_44)
    assert "voice-1 rest whole bar" in canon_44


def test_bekern_canon_text_span_containing_bar_word_not_split():
    """End-of-system Layer-3 spans containing the word 'bar' must not be split as barlines."""
    src = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "quarter C 4 bar "
        "<dir> at bar 2 @0 </text_span>"
    )
    canon = canonicalize_bekern_full(src)
    assert canon.endswith("<dir> at bar 2 @0 </text_span>")


def test_bekern_canon_legacy_v1_v2a_backward_compatible():
    """Existing v1/v2a canonicalize_bekern_text remains idempotent and backward compatible."""
    legacy = "clef-G-2 time-4-4 key-1 quarter G 4 chord quarter C 4 bar"
    out = canonicalize_bekern_text(legacy)
    assert out == "clef-G-2 key-1 time-4-4 quarter C 4 chord quarter G 4 bar"
    assert canonicalize_bekern_text(out) == out


def test_bekern_canon_expanded_transposing_part_names_preserved():
    """Key-prefix, multilingual en/em/in, and octave-transposing names keep observable <transpose>."""
    transposing_names = [
        "Bb Trumpet",
        "B♭ Trumpet 1",
        "D Trumpet",
        "Eb Clarinet",
        "B♭ Clarinet",
        "Bass Clarinet",
        "BaccidentalFlat Trumpet",
        "B Trompete",
        "Cornet",
        "Cornet en Sib",
        "Mellophone",
        "Saxophone Alto",
        "Saxophone Ténor",
        "Saxophone Baryton",
        "Saxofone Alto",
        "Saxofón contralto",
        "Alt-saxofoon",
        "Clarinette en Sib",
        "Trompette en Si♭",
        "Trompa en Fa",
        "Trompa em F",
        "Clarinetto in Sib",
        "Bass Guitar",
        "Electric Bass",
        "Acoustic Bass",
        "Contrabass",
        "Contrabasses",
        "Contrabas",
        "Contrabaixo",
        "Glockenspiel",
        "Xylophone",
        "Piccolo",
        "ピッコロ",
        "Violone",
    ]
    for pname in transposing_names:
        src = (
            f"<schema:full> <part> <part_name> {pname} </text_span> "
            "<staff-def> lines-5 clef-G-2 key0 time-4-4 <transpose> -1 -2 "
            "quarter C 4 bar"
        )
        canon = canonicalize_bekern_full(src)
        assert "<transpose> -1 -2" in canon, f"Lost <transpose> for transposing part {pname!r}: {canon}"

    # Concert-pitch & ambiguous names without differing sibling keys STILL strip <transpose>
    for pname in ("Piano", "Violin I", "Clarinet", "Basso Continuo"):
        src = (
            f"<schema:full> <part> <part_name> {pname} </text_span> "
            "<staff-def> lines-5 clef-G-2 key0 time-4-4 <transpose> 0 0 "
            "quarter C 4 bar"
        )
        canon = canonicalize_bekern_full(src)
        assert "<transpose>" not in canon, f"Failed to strip <transpose> for {pname!r}: {canon}"


def test_bekern_canon_abbreviated_transposing_names_and_chromatic_retention():
    """Abbreviated orchestral names, <NO_PART_NAME> pages, and multi-staff scores keep chromatic <transpose>."""
    abbreviated_names = [
        "Cl. 1",
        "Hn. 1 2",
        "Tpt. 1",
        "Trp. 2",
        "Cor. 1",
        "Corno 1",
        "Sax. 1",
        "Picc.",
        "Glk.",
        "Cbs.",
        "Cb.",
        "D.B.",
        "B. Cl.",
        "Eng. Hn.",
        "Oboe d'amore",
        "Bajo eléctrico",
        "Guitar",
    ]
    for pname in abbreviated_names:
        src = (
            f"<schema:full> <part> <part_name> {pname} </text_span> "
            "<staff-def> lines-5 clef-G-2 key0 time-4-4 <transpose> -1 -2 "
            "quarter C 4 bar"
        )
        canon = canonicalize_bekern_full(src)
        assert "<transpose> -1 -2" in canon, f"Lost <transpose> for abbreviated part {pname!r}: {canon}"

    # <NO_PART_NAME> continuation page: chromatic transposition (-1 -2) MUST be retained
    no_name_chromatic = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2 key+0 time-4-4 "
        "<transpose> -1 -2 quarter C 4 bar"
    )
    canon_no_name = canonicalize_bekern_full(no_name_chromatic)
    assert "<transpose> -1 -2" in canon_no_name

    # <NO_PART_NAME> continuation page: octave-only / identity noise (0 0, 0 -12) IS stripped
    for tr_pair in ("0 0", "0 -12", "-7 -12"):
        no_name_oct = (
            f"<schema:full> <part> <staff-def> lines-5 clef-G-2 key+0 time-4-4 "
            f"<transpose> {tr_pair} quarter C 4 bar"
        )
        canon_oct = canonicalize_bekern_full(no_name_oct)
        assert "<transpose>" not in canon_oct, f"Expected octave/identity {tr_pair} stripped: {canon_oct}"

    # Multi-staff conductor score with identical keys: chromatic <transpose> (-1 -2) is retained,
    # while octave-only / continuo noise (0 -12, 0 0) on Piano/Continuo is stripped.
    multistaff_src = (
        "<schema:full> "
        "<part> <part_name> Clarinet </text_span> "
        "<staff-def> lines-5 clef-G-2 key+0 time-4-4 <transpose> -1 -2 "
        "<part> <part_name> Basso Continuo </text_span> "
        "<staff-def> lines-5 clef-F-4 key+0 time-4-4 <transpose> 0 -12 "
        "quarter C 4 <staff> quarter C 3 bar"
    )
    canon_ms = canonicalize_bekern_full(multistaff_src)
    assert "<transpose> -1 -2" in canon_ms
    assert "<transpose> 0 -12" not in canon_ms
    assert canonicalize_bekern_full(canon_ms) == canon_ms

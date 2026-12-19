#!/usr/bin/env python3
"""Grammar-valid uniform-coverage ``symbol_soup`` online JIT MusicXML generator for UniOMR iter39+.

Synthesizes 100% grammar-valid MusicXML 3.1 ``<score-partwise>`` scores with exact
measure beat sums (``DIVISIONS = 3360``, LCM of 1..8, 16, 32 -> exact integer ticks
for ``breve``..``128th``, dotted values, ``3:2``/``5:4``/``6:4``/``7:4`` tuplets, and
every meter denominator ``1..32``) covering 100% of reachable model-predictable
``bekern_full`` tokens with balanced, uniform edge-case sampling across 18 families:

  1.  ``jazz_harmony``              — 26 Jazz/BigBand ``<harmony>`` chords
  2.  ``measure_repeat``            — ``mrep-1``, ``mrep-2``, ``mrep-4``
  3.  ``rhythm_slash``              — ``<slash-start>``, ``<slash-stop>``, ``nh-slash``
  4.  ``piano_pedal``               — ``pedal-start/change/stop``, ``pedal-sost-*``, ``pedal-uc-*``
  5.  ``octave_shift``              — ``8va``, ``8vb``, ``15ma``, ``15mb`` (with in-staff pitch shift)
  6.  ``navigation_fermata``        — ``Segno``, ``Coda``, ``D.S.``, ``D.C.``, ``Fine``, ``fermata``, ``caesura``
  7.  ``dynamics_hairpins``         — all 15 ``dyn-*`` + all 9 ``hairpin-{1,2,3}-{cresc,dim,close}``
  8.  ``articulations_ornaments``   — ``stacc``, ``accent``, ``tenuto``, ``marcato``, ``art-staccatissimo``,
                                      ``art-soft-accent``, ``turn``, ``turn-inv``, ``mordent-up/lo``,
                                      ``art-trill`` + ``trill-line-*``, ``gliss-*``, ``arp-*``,
                                      ``tremolo-1/2/3/2n``, ``fing-1..5``, ``up/down-bow``, ``harmonics``, ``breath``
  9.  ``tuplets_durations_rests``   — ``3:2``/``5:4``/``6:4``/``7:4`` tuplets, ``breve``..``128th``,
                                      ``dot``, ``rest``, ``bar-rest``, ``<multirest>`` (2..24), ``<pickup>``,
                                      ``tie-start/stop``, ``grace``, ``grace-slash``
  10. ``clefs_all``                 — all 25 ``clef-*`` tokens in ``bekern_full`` (G1-5, F1-5, C1-5,
                                      G2-8va/8vb/15ma, F4-8va/8vb, percussion, TAB T2/T4/T5/T6)
  11. ``keys_accidentals_pitch``    — uniform keys ``-7..+7``, ``a-2``, ``a2``, ``a0``, ``acc-caut``,
                                      ``acc-paren``, microtones ``q#/qb/3q#/3qb``, extreme octaves ``0`` & ``8``
  12. ``meters_all``                — all 57 ``time-*`` meters in ``bekern_full`` (standard + rare/asymmetric)
  13. ``barlines_voltas_slurs``     — ``bar-double``, ``bar-repeat-left``, ``bar-repeat-right``,
                                      dotted/dashed barlines, ``volta-1/2``, ``slur-{1..4}-open/close``
  14. ``engraving_stems_beams_nh``  — ``stem-up/down``, ``beam-start/cont/end/hook-l/hook-r``,
                                      all 6 noteheads (``nh-x/diamond/slash/triangle/circle-x/square``),
                                      mid-bar clef, ``laissez vibrer``, ``cue``
  15. ``bigband_jazz_quirks``       — ``falloff/doit/scoop/plop``, square/diamond ``<reh>``, ``N.C.``
  16. ``instruments_tab_perc``      — ``lines-1/2/3/4/6``, ``tuning-guitar-std``, ``tuning-lute-ren``,
                                      ``str-1..6``, ``fret-0..24``, ``hopo``, ``bend``
  17. ``polyphony_group_transpose`` — ``<group> brace/bracket/barline``, ``voice-1..4``, ``xstaff-1/2``,
                                      ``<staff-hidden>``, ``<transpose>`` (with transposing part names),
                                      ``<inst-change>``
  18. ``text_metadata_lyrics``      — ``<tempo>``, ``<fb>``, ``<dir>``, ``<part_name>``, score metadata
                                      (``work-title``, ``composer``, ``lyricist``, ``part-abbreviation``),
                                      and structural ``<sys_lyr>`` anchors (``v=1..8``, ``lyr-beg/mid/end/ext``)

Strictly CPU-only and deterministic for any seeded ``random.Random``.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import escape as _xml_escape

# LCM(1, 2, 3, 4, 5, 6, 7, 8, 16, 32) = 3360:
# exact integer ticks for breve (26880) down to 128th (105), dotted notes,
# 3:2/5:4/6:4/7:4 tuplets, and every meter denominator 1..32.
DIVISIONS: int = 3360

# ---------------------------------------------------------------------------
# Score / Part Metadata Pools (for realistic rendered text & <part_name>)
# ---------------------------------------------------------------------------
_WORK_TITLES: Tuple[str, ...] = (
    "Symbol Soup Study",
    "Concert Etude No. 4",
    "Big Band Sketch in Bb",
    "Nocturne & Caprice",
    "Sinfonietta Fragment",
    "Suite for Chamber Ensemble",
    "Prelude in Mixed Meter",
    "Jazz Ballad Study",
)
_COMPOSERS: Tuple[str, ...] = (
    "A. Vivaldi",
    "C. Debussy",
    "B. Strayhorn",
    "E. Grieg",
    "M. Ravel",
    "G. Mahler",
    "F. Chopin",
    "S. Nestico",
)
_LYRICISTS: Tuple[str, ...] = (
    "H. Heine",
    "P. Verlaine",
    "J. Mercer",
    "R. Burns",
    "E. Dickinson",
    "Traditional",
)
_LYRIC_SYLLABLES: Tuple[str, ...] = (
    "la", "do", "re", "mi", "fa", "sol", "ti", "ah", "oh", "sing", "day", "night",
)
_DIR_WORDS: Tuple[str, ...] = (
    "a 2",
    "div.",
    "unis.",
    "pizz.",
    "arco",
    "con sord.",
    "rit.",
    "a tempo",
    "SOLO",
    "molto espress.",
)
_TEMPO_SPECS: Tuple[Tuple[str, bool, int, str], ...] = (
    ("quarter", False, 120, "Allegro"),
    ("quarter", False, 88, "Andante"),
    ("quarter", True, 66, "Moderato"),
    ("half", False, 72, "Alla breve"),
    ("eighth", False, 144, "Vivace"),
    ("quarter", False, 132, "Swing"),
)
_FIGURED_BASS_SPECS: Tuple[Tuple[Tuple[Optional[str], str], ...], ...] = (
    ((None, "6"),),
    ((None, "6"), (None, "4")),
    ((None, "7"),),
    (("sharp", "6"),),
    ((None, "4"), (None, "3")),
    (("flat", "7"), (None, "5")),
)

# ---------------------------------------------------------------------------
# Family 1: Jazz / BigBand <harmony> chords (exact 26 symbols)
# (label, root_step, root_alter, kind_val, kind_text, bass_step, bass_alter)
# ---------------------------------------------------------------------------
JAZZ_CHORDS: Tuple[Tuple[str, str, int, str, str, Optional[str], int], ...] = (
    ("Bb6", "B", -1, "major-sixth", "6", None, 0),
    ("Dm7", "D", 0, "minor-seventh", "m7", None, 0),
    ("BbΔ7", "B", -1, "major-seventh", "Δ7", None, 0),
    ("Ebm(Δ7)", "E", -1, "major-minor", "m(Δ7)", None, 0),
    ("Fm7/Bb", "F", 0, "minor-seventh", "m7", "B", -1),
    ("EbΔ7", "E", -1, "major-seventh", "Δ7", None, 0),
    ("Ebm7/Ab", "E", -1, "minor-seventh", "m7", "A", -1),
    ("Ebm6/Gb", "E", -1, "minor-sixth", "m6", "G", -1),
    ("Bb/F", "B", -1, "major", "", "F", 0),
    ("Asus", "A", 0, "suspended-fourth", "sus", None, 0),
    ("A7", "A", 0, "dominant", "7", None, 0),
    ("DΔ7", "D", 0, "major-seventh", "Δ7", None, 0),
    ("Ab13", "A", -1, "dominant-13th", "13", None, 0),
    ("C#Δ7", "C", 1, "major-seventh", "Δ7", None, 0),
    ("F7b9", "F", 0, "dominant", "7b9", None, 0),
    ("Bb13sus", "B", -1, "dominant-13th", "13sus", None, 0),
    ("EbΔ9", "E", -1, "major-ninth", "Δ9", None, 0),
    ("Gb9", "G", -1, "dominant-ninth", "9", None, 0),
    ("Gm9", "G", 0, "minor-ninth", "m9", None, 0),
    ("C7", "C", 0, "dominant", "7", None, 0),
    ("F7sus", "F", 0, "dominant", "7sus", None, 0),
    ("F9", "F", 0, "dominant-ninth", "9", None, 0),
    ("Am7b5", "A", 0, "half-diminished", "m7b5", None, 0),
    ("G7#11", "G", 0, "dominant", "7#11", None, 0),
    ("Cdim7", "C", 0, "diminished-seventh", "dim7", None, 0),
    ("F+7", "F", 0, "augmented-seventh", "+7", None, 0),
)

# ---------------------------------------------------------------------------
# Meters, Keys, Clefs, Transpositions, Microtonals
# ---------------------------------------------------------------------------
STANDARD_METERS: Tuple[Tuple[int, int], ...] = (
    (4, 4),
    (3, 4),
    (2, 4),
    (6, 8),
    (2, 2),
)
RARE_METERS: Tuple[Tuple[int, int], ...] = (
    (5, 4),
    (7, 8),
    (12, 8),
    (9, 8),
    (11, 8),
    (3, 8),
    (2, 2),
    (6, 4),
)
# Complete set of all 57 time-* meters in bekern_full vocab.json
ALL_METERS: Tuple[Tuple[int, int], ...] = (
    (4, 4), (3, 4), (2, 4), (5, 4), (6, 4), (2, 2), (3, 2), (4, 2),
    (3, 8), (4, 8), (6, 8), (7, 8), (8, 8), (9, 8), (12, 8), (12, 16),
    (5, 8), (15, 8), (2, 8), (1, 2), (1, 16), (1, 32), (9, 4), (4, 16),
    (9, 16), (7, 4), (6, 16), (8, 16), (1, 4), (12, 4), (27, 8), (2, 1),
    (3, 1), (1, 8), (8, 4), (11, 8), (13, 8), (13, 16), (15, 16), (16, 4),
    (17, 16), (3, 16), (5, 16), (7, 16), (10, 8), (10, 4), (14, 4), (18, 4),
    (19, 16), (2, 16), (6, 2), (22, 8), (17, 8), (11, 16), (19, 32), (21, 16),
    (35, 32),
)
ALL_KEYS: Tuple[int, ...] = tuple(range(-7, 8))
RARE_KEYS: Tuple[int, ...] = (-7, -6, -5, -4, 4, 5, 6, 7)

# (feature_id -> (sign, line, octave_change, pitch_pool_low_oct, is_perc))
CLEF_SPECS: Dict[str, Tuple[str, int, int, int, bool]] = {
    # G clefs (all 5 lines + 8va/8vb/15ma)
    "clef-G1": ("G", 1, 0, 4, False),
    "clef-G2": ("G", 2, 0, 4, False),
    "clef-G3": ("G", 3, 0, 4, False),
    "clef-G4": ("G", 4, 0, 4, False),
    "clef-G5": ("G", 5, 0, 4, False),
    "clef-G2-8va": ("G", 2, 1, 4, False),
    "clef-G2-8vb": ("G", 2, -1, 4, False),
    "clef-G2-15ma": ("G", 2, 2, 4, False),
    # F clefs (all 5 lines + 8va/8vb)
    "clef-F1": ("F", 1, 0, 3, False),
    "clef-F2": ("F", 2, 0, 3, False),
    "clef-F3": ("F", 3, 0, 3, False),
    "clef-F4": ("F", 4, 0, 3, False),
    "clef-F5": ("F", 5, 0, 2, False),
    "clef-F4-8va": ("F", 4, 1, 3, False),
    "clef-F4-8vb": ("F", 4, -1, 3, False),
    # C clefs (all 5 lines)
    "clef-C1": ("C", 1, 0, 4, False),
    "clef-C2": ("C", 2, 0, 4, False),
    "clef-C3": ("C", 3, 0, 3, False),
    "clef-C4": ("C", 4, 0, 3, False),
    "clef-C5": ("C", 5, 0, 3, False),
    # Percussion & special staves
    "clef-percussion": ("percussion", 2, 0, 4, True),
    "staff-perc-1line": ("percussion", 2, 0, 4, True),
    "staff-perc-2line": ("percussion", 2, 0, 4, True),
    "staff-perc-3line": ("percussion", 2, 0, 4, True),
    "staff-perc-4line": ("percussion", 2, 0, 4, True),
    # TAB clefs (lines 2, 4, 5, 6)
    "staff-guitar-tab": ("TAB", 5, 0, 3, False),
    "staff-lute-tab": ("TAB", 6, 0, 3, False),
    "staff-bass-tab": ("TAB", 4, 0, 2, False),
    "staff-tab-2line": ("TAB", 2, 0, 3, False),
}

# Empirically verified Verovio/MuseScore <unpitched> display position centered on
# each N-line percussion staff (bottom line = E4 in Verovio, 0 ledger lines).
_PERC_DISPLAY_POS: Dict[str, Tuple[str, int]] = {
    "staff-perc-1line": ("E", 4),
    "staff-perc-2line": ("F", 4),
    "staff-perc-3line": ("G", 4),
    "staff-perc-4line": ("B", 4),
    "clef-percussion": ("C", 5),
}

SPECIAL_STAFF_FEATURES: Tuple[str, ...] = (
    "staff-perc-1line",
    "staff-perc-2line",
    "staff-perc-3line",
    "staff-perc-4line",
    "staff-guitar-tab",
    "staff-lute-tab",
    "staff-bass-tab",
    "staff-tab-2line",
)

PERC_STAFF_FEATURES: Tuple[str, ...] = (
    "staff-perc-1line",
    "staff-perc-2line",
    "staff-perc-3line",
    "staff-perc-4line",
)

TAB_STAFF_FEATURES: Tuple[str, ...] = (
    "staff-guitar-tab",
    "staff-lute-tab",
    "staff-bass-tab",
    "staff-tab-2line",
)

RARE_CLEF_FEATURES: Tuple[str, ...] = (
    "clef-G1",
    "clef-G3",
    "clef-G4",
    "clef-G5",
    "clef-G2-8va",
    "clef-G2-8vb",
    "clef-G2-15ma",
    "clef-F1",
    "clef-F2",
    "clef-F3",
    "clef-F5",
    "clef-F4-8va",
    "clef-F4-8vb",
    "clef-C1",
    "clef-C2",
    "clef-C3",
    "clef-C4",
    "clef-C5",
    "clef-percussion",
)

ALL_CLEF_FEATURES: Tuple[str, ...] = (
    "clef-G2",
    "clef-F4",
    *RARE_CLEF_FEATURES,
)

# Standard 6-string guitar tuning: line 1 (lowest pitch E2) .. line 6 (highest pitch E4)
GUITAR_STD_TUNING: Tuple[Tuple[int, str, int], ...] = (
    (1, "E", 2),
    (2, "A", 2),
    (3, "D", 3),
    (4, "G", 3),
    (5, "B", 3),
    (6, "E", 4),
)

# Renaissance 6-course lute tuning: G2 C3 F3 A3 D4 G4
LUTE_REN_TUNING: Tuple[Tuple[int, str, int], ...] = (
    (1, "G", 2),
    (2, "C", 3),
    (3, "F", 3),
    (4, "A", 3),
    (5, "D", 4),
    (6, "G", 4),
)

# 4-string bass TAB tuning: E1 A1 D2 G2
BASS_4_TUNING: Tuple[Tuple[int, str, int], ...] = (
    (1, "E", 1),
    (2, "A", 1),
    (3, "D", 2),
    (4, "G", 2),
)

# 2-string TAB tuning: D3 A3
TAB_2_TUNING: Tuple[Tuple[int, str, int], ...] = (
    (1, "D", 3),
    (2, "A", 3),
)

# String number 1 (highest) .. N (lowest) -> open MIDI pitch per TAB type
_TAB_OPEN_MIDI: Dict[str, Dict[int, int]] = {
    "staff-guitar-tab": {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40},
    "staff-lute-tab": {1: 67, 2: 62, 3: 57, 4: 53, 5: 48, 6: 43},
    "staff-bass-tab": {1: 43, 2: 38, 3: 33, 4: 28},
    "staff-tab-2line": {1: 57, 2: 50},
}

_MIDI_TO_STEP_ALTER: Tuple[Tuple[str, int], ...] = (
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
)

# Transposing instruments covering negative diatonic/chromatic values (-1..-24)
# Part names match bekern_canon._TRANSPOSING_PART_NAME_RE so <transpose> is preserved!
TRANSPOSING_INSTRUMENTS: Tuple[Tuple[str, str, int, int], ...] = (
    ("Clarinet in Bb", "Cl. Bb", -1, -2),
    ("Clarinet in A", "Cl. A", -2, -3),
    ("Trumpet in G", "Tpt. G", -3, -5),
    ("Horn in F", "Hn. F", -4, -7),
    ("Alto Sax", "A. Sax", -5, -9),
    ("Cornet in Db", "Cnt. Db", -6, -10),
    ("Contrabass", "Cb.", -7, -12),
    ("Tenor Sax", "T. Sax", -8, -14),
    ("Bass Clarinet in A", "B. Cl.", -9, -15),
    ("Horn in F basso", "Hn. b.", -11, -19),
    ("Baritone Sax", "B. Sax", -12, -21),
    ("Bass Sax", "Bs. Sax", -13, -22),
    ("Double Bass in Bb", "D.B.", -14, -24),
    ("Horn in Eb", "Hn. Eb", -6, -11),
    ("Alto Sax in F", "A. Sax", -10, -17),
    ("Horn in D", "Hn. D", -10, -16),
    ("Horn in C basso", "Hn. C", -11, -18),
    ("Baritone Sax in G", "B. Sax", -11, -20),
    ("Contrabass Clarinet", "Cb. Cl.", -13, -23),
    ("Piccolo", "Picc.", 7, 12),
)

MICROTONE_FEATURES: Dict[str, Tuple[str, int]] = {
    # feature_id -> (MusicXML <accidental> text, integer <alter> safe for mscz-rs)
    "micro-quarter-sharp": ("quarter-sharp", 0),
    "micro-quarter-flat": ("quarter-flat", 0),
    "micro-three-quarters-sharp": ("three-quarters-sharp", 1),
    "micro-three-quarters-flat": ("three-quarters-flat", -1),
}

ALL_DYNAMICS: Tuple[str, ...] = (
    "dyn-ppp", "dyn-pp", "dyn-p", "dyn-mp", "dyn-mf", "dyn-f", "dyn-ff", "dyn-fff",
    "dyn-fp", "dyn-sf", "dyn-sfp", "dyn-sfz", "dyn-fz", "dyn-rfz", "dyn-sffz",
)

ALL_HAIRPINS: Tuple[str, ...] = (
    "hairpin-1-cresc", "hairpin-1-dim",
    "hairpin-2-cresc", "hairpin-2-dim",
    "hairpin-3-cresc", "hairpin-3-dim",
)

# All 18 feature families for 100% uniform bekern_full coverage
FEATURE_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "jazz_harmony": tuple(f"harm:{c[0]}" for c in JAZZ_CHORDS),
    "measure_repeat": ("mrep-1", "mrep-2", "mrep-4"),
    "rhythm_slash": ("slash-stems-no", "slash-stems-yes"),
    "piano_pedal": (
        "pedal-start-stop",
        "pedal-start-change-stop",
        "pedal-sost",
        "pedal-uc",
    ),
    "octave_shift": ("oct-15ma", "oct-15mb", "oct-8va", "oct-8vb"),
    "navigation_fermata": (
        "nav-segno",
        "nav-coda",
        "nav-ds",
        "nav-dc",
        "nav-fine",
        "fermata",
        "caesura",
    ),
    "dynamics_hairpins": (
        *ALL_DYNAMICS,
        *ALL_HAIRPINS,
    ),
    "articulations_ornaments": (
        "art-stacc",
        "art-accent",
        "art-tenuto",
        "art-marcato",
        "art-staccatissimo",
        "art-soft-accent",
        "orn-turn",
        "orn-inverted-turn",
        "orn-mordent",
        "orn-mordent-up",
        "orn-trill-wavy",
        "glissando",
        "arpeggiate",
        "arp-up",
        "arp-down",
        "arp-non",
        "tremolo-1",
        "tremolo-2",
        "tremolo-3",
        "tremolo-2n",
        "fing-1",
        "fing-2",
        "fing-3",
        "fing-4",
        "fing-5",
        "tech-up-bow",
        "tech-down-bow",
        "tech-harmonic",
        "breath-mark",
    ),
    "tuplets_durations_rests": (
        "tuplet-3:2",
        "tuplet-5:4",
        "tuplet-6:4",
        "tuplet-7:4",
        "dur-breve",
        "dur-whole",
        "dur-32nd",
        "dur-64th",
        "dur-128th",
        "dur-dotted",
        "rest-inline",
        "rest-bar",
        "multirest-short",
        "multirest-long",
        "pickup-bar",
        "tie-pair",
        "grace-plain",
        "grace-slash",
    ),
    "clefs_all": ALL_CLEF_FEATURES,
    "keys_accidentals_pitch": (
        "acc-double-sharp",
        "acc-double-flat",
        "acc-explicit-nat",
        "acc-paren",
        "acc-bracket",
        *tuple(MICROTONE_FEATURES.keys()),
        "ext-oct-0",
        "ext-oct-8",
    ),
    "meters_all": tuple(f"meter-{b}-{bt}" for b, bt in ALL_METERS),
    "barlines_voltas_slurs": (
        "barline-double",
        "barline-repeat-left",
        "barline-repeat-right",
        "barline-dotted",
        "barline-dashed",
        "volta-ranged",
        "volta-open",
        "slur-1",
        "slur-2",
        "slur-3",
        "slur-4",
        "slur-dashed",
    ),
    "engraving_stems_beams_nh": (
        "stem-up",
        "stem-down",
        "beam-group",
        "beam-hooks",
        "nh-ghost-x",
        "nh-diamond",
        "nh-triangle",
        "nh-circle-x",
        "nh-square",
        "midbar-clef",
        "tie-lv",
        "cue-note",
    ),
    "bigband_jazz_quirks": (
        "jazz-falloff",
        "jazz-doit",
        "jazz-scoop",
        "jazz-plop",
        "reh-square",
        "reh-diamond",
        "harm-nc",
    ),
    "instruments_tab_perc": SPECIAL_STAFF_FEATURES,
    "polyphony_group_transpose": (
        "group-brace",
        "group-bracket",
        "group-barline",
        "multi-voice-2",
        "multi-voice-34",
        "xstaff-grand",
        "staff-hidden",
        "transpose-inst",
        "transpose-inst-deep",
        "inst-change",
    ),
    "text_metadata_lyrics": (
        "tempo-metronome",
        "figured-bass",
        "dir-a2",
        "dir-div",
        "dir-unis",
        "dir-expr",
        "lyrics-v1",
        "lyrics-multi-verse",
    ),
}

# Length regimes spanning 1 to 3 rendered pages
LENGTH_REGIMES: Tuple[Tuple[str, int, int, float], ...] = (
    ("sparse", 4, 8, 0.30),    # 1 short system / partial page
    ("medium", 12, 24, 0.40),  # ~1 full page
    ("dense", 32, 64, 0.30),   # 2-3 rendered pages
)

_DIATONIC_STEPS: Tuple[str, ...] = ("C", "D", "E", "F", "G", "A", "B")
_CHORD_BY_LABEL: Dict[str, Tuple[str, str, int, str, str, Optional[str], int]] = {
    c[0]: c for c in JAZZ_CHORDS
}

# Exact tick -> (note_type, dot) decomposition table (descending)
_DUR_TABLE: Tuple[Tuple[int, str, bool], ...] = (
    (26880, "breve", False),
    (13440, "whole", False),
    (6720, "half", False),
    (3360, "quarter", False),
    (1680, "eighth", False),
    (840, "16th", False),
    (420, "32nd", False),
    (210, "64th", False),
    (105, "128th", False),
)


def _bar_ticks(beats: int, beat_type: int) -> int:
    """Exact bar duration in ``DIVISIONS`` ticks."""
    return int(beats * (DIVISIONS * 4 // beat_type))


def _sample_length_regime(rng: random.Random) -> Tuple[str, int]:
    u = rng.random()
    acc = 0.0
    for name, lo, hi, prob in LENGTH_REGIMES:
        acc += prob
        if u <= acc:
            return name, rng.randint(lo, hi)
    name, lo, hi, _ = LENGTH_REGIMES[-1]
    return name, rng.randint(lo, hi)


def _classify_length_regime(n_bars: int) -> str:
    if n_bars <= 8:
        return "sparse"
    if n_bars <= 24:
        return "medium"
    return "dense"


def _sample_features(
    rng: random.Random,
    *,
    n_bars: int,
    include_jazz_chords: bool,
    target_count: Optional[int] = None,
) -> Tuple[List[str], Dict[str, List[str]]]:
    """Uniformly sample features with guaranteed coverage across ALL 18 families
    and balanced extra draws for larger families so every edge-case token gets
    roughly equal probability."""
    valid_mreps: List[str] = ["mrep-1"]
    if n_bars >= 6:
        valid_mreps.append("mrep-2")
    if n_bars >= 10:
        valid_mreps.append("mrep-4")

    active_families: Dict[str, List[str]] = {}
    for fam, feats in FEATURE_FAMILIES.items():
        if fam == "jazz_harmony" and not include_jazz_chords:
            continue
        if fam == "measure_repeat":
            active_families[fam] = list(valid_mreps)
        else:
            active_families[fam] = list(feats)

    k = int(target_count) if target_count is not None else rng.randint(24, 34)
    k = max(len(active_families), min(40, k))

    picked: List[str] = []
    picked_set = set()
    by_family: Dict[str, List[str]] = {fam: [] for fam in active_families}

    # Step 1: guarantee at least 1 feature from every active family (uniform within family;
    # keep TAB draws at ~28% of instruments_tab_perc so ~20-25% of soup pages have a TAB staff
    # instead of ~85%, while preserving 100% TAB clef/tuning/fret coverage across 200 seeds).
    for fam, pool in active_families.items():
        if fam == "instruments_tab_perc":
            sub_pool = TAB_STAFF_FEATURES if rng.random() < 0.28 else PERC_STAFF_FEATURES
            choice = rng.choice(sub_pool)
        else:
            choice = rng.choice(pool)
        picked.append(choice)
        picked_set.add(choice)
        by_family[fam].append(choice)

    # Step 2: uniformly sample remaining features across ALL remaining candidates
    # (naturally gives larger families proportionally more draws, equalizing per-token rates!)
    remaining_candidates: List[Tuple[str, str]] = []
    for fam, pool in active_families.items():
        if fam in ("measure_repeat", "rhythm_slash", "meters_all", "instruments_tab_perc"):
            continue
        for f in pool:
            if f not in picked_set:
                remaining_candidates.append((fam, f))

    rng.shuffle(remaining_candidates)
    special_staff_count = sum(1 for f in picked if f in SPECIAL_STAFF_FEATURES)
    for fam, feat in remaining_candidates:
        if len(picked) >= k:
            break
        if feat in picked_set:
            continue
        if fam == "jazz_harmony" and len(by_family["jazz_harmony"]) >= 3:
            continue
        if feat in SPECIAL_STAFF_FEATURES and special_staff_count >= 2:
            continue
        if fam == "clefs_all" and len(by_family["clefs_all"]) >= 3:
            continue
        picked.append(feat)
        picked_set.add(feat)
        by_family[fam].append(feat)
        if feat in SPECIAL_STAFF_FEATURES:
            special_staff_count += 1

    return picked, by_family


def _format_harmony_xml(chord_label: str) -> str:
    if chord_label == "N.C.":
        return "\n".join(
            [
                "      <harmony>",
                '        <root><root-step text="">C</root-step></root>',
                '        <kind text="N.C.">none</kind>',
                "      </harmony>",
            ]
        )
    _, r_step, r_alter, kind_val, kind_text, b_step, b_alter = _CHORD_BY_LABEL[chord_label]
    parts = [
        "      <harmony>",
        f"        <root><root-step>{r_step}</root-step>",
    ]
    if r_alter != 0:
        parts.append(f"<root-alter>{r_alter}</root-alter>")
    parts.append("</root>")
    text_attr = f' text="{_xml_escape(kind_text)}"' if kind_text != "" else ' text=""'
    parts.append(f'        <kind{text_attr}>{kind_val}</kind>')
    if b_step is not None:
        bass_alt = f"<bass-alter>{b_alter}</bass-alter>" if b_alter != 0 else ""
        parts.append(f"        <bass><bass-step>{b_step}</bass-step>{bass_alt}</bass>")
    parts.append("      </harmony>")
    return "\n".join(parts)


def _format_note_xml(
    *,
    duration: Optional[int],
    note_type: Optional[str],
    step: str = "C",
    alter: int = 0,
    octave: int = 4,
    is_rest: bool = False,
    rest_measure: bool = False,
    is_unpitched: bool = False,
    is_chord: bool = False,
    is_cue: bool = False,
    is_grace: bool = False,
    grace_slash: bool = False,
    notehead: Optional[str] = None,
    notehead_parens: bool = False,
    accidental: Optional[str] = None,
    accidental_attrs: Optional[str] = None,
    time_mod: Optional[Tuple[int, int]] = None,
    notations: Optional[List[str]] = None,
    voice: int = 1,
    staff: Optional[int] = None,
    stem: Optional[str] = None,
    beam: Optional[str] = None,
    dot: bool = False,
    lyrics: Optional[List[Tuple[int, Optional[str], Optional[str], Optional[str]]]] = None,
) -> str:
    lines: List[str] = ["      <note>"]
    if is_grace:
        lines.append('        <grace slash="yes"/>' if grace_slash else "        <grace/>")
    if is_cue:
        lines.append("        <cue/>")
    if is_chord:
        lines.append("        <chord/>")
    if is_rest:
        lines.append('        <rest measure="yes"/>' if rest_measure else "        <rest/>")
    elif is_unpitched:
        lines.append(
            f"        <unpitched><display-step>{step}</display-step>"
            f"<display-octave>{octave}</display-octave></unpitched>"
        )
    else:
        alt_xml = f"<alter>{alter}</alter>" if alter != 0 else ""
        lines.append(
            f"        <pitch><step>{step}</step>{alt_xml}<octave>{octave}</octave></pitch>"
        )
    if duration is not None and not is_grace:
        lines.append(f"        <duration>{int(duration)}</duration>")
    lines.append(f"        <voice>{int(voice)}</voice>")
    if note_type:
        lines.append(f"        <type>{note_type}</type>")
    if dot:
        lines.append("        <dot/>")
    if accidental:
        attrs = accidental_attrs or ""
        lines.append(f"        <accidental{attrs}>{accidental}</accidental>")
    if time_mod is not None:
        act, norm = time_mod
        lines.append(
            f"        <time-modification><actual-notes>{act}</actual-notes>"
            f"<normal-notes>{norm}</normal-notes></time-modification>"
        )
    if stem:
        lines.append(f"        <stem>{stem}</stem>")
    if notehead:
        nh_attr = ' parentheses="yes"' if notehead_parens else ""
        lines.append(f"        <notehead{nh_attr}>{notehead}</notehead>")
    if staff is not None:
        lines.append(f"        <staff>{int(staff)}</staff>")
    if beam:
        lines.append(f'        <beam number="1">{beam}</beam>')
    if notations:
        lines.append("        <notations>")
        for n_xml in notations:
            lines.append(f"          {n_xml}")
        lines.append("        </notations>")
    if lyrics:
        for v_num, syl_kind, lyr_txt, ext_type in lyrics:
            if ext_type == "stop" and lyr_txt is None:
                lines.append(f'        <lyric number="{int(v_num)}"><extend type="stop"/></lyric>')
            else:
                ext_xml = f'<extend type="{ext_type}"/>' if ext_type else ""
                syl_xml = f"<syllabic>{syl_kind}</syllabic>" if syl_kind else ""
                txt_xml = f"<text>{_xml_escape(lyr_txt or '')}</text>"
                lines.append(
                    f'        <lyric number="{int(v_num)}">{syl_xml}{txt_xml}{ext_xml}</lyric>'
                )
    lines.append("      </note>")
    return "\n".join(lines)


def _tab_pitch_from_string_fret(tab_kind: str, string_num: int, fret: int) -> Tuple[str, int, int]:
    """Compute exact (step, alter, octave) for the given TAB tuning."""
    open_map = _TAB_OPEN_MIDI.get(tab_kind, _TAB_OPEN_MIDI["staff-guitar-tab"])
    midi = open_map[string_num] + int(fret)
    step, alter = _MIDI_TO_STEP_ALTER[midi % 12]
    octave = (midi // 12) - 1
    return step, alter, octave


def _rand_pitch(
    rng: random.Random,
    base_oct: int,
    key_fifths: int,
    oct_delta: int = 0,
    clef_oct_chg: int = 0,
) -> Tuple[str, int, int]:
    """Sample a musically sensible pitch in the staff's clef range."""
    step = rng.choice(_DIATONIC_STEPS)
    oct_v = (
        base_oct
        + (1 if step in ("C", "D", "E") and rng.random() < 0.35 else 0)
        + oct_delta
        + clef_oct_chg
    )
    lo_oct, hi_oct = (0, 8) if clef_oct_chg != 0 else (1, 7)
    oct_v = max(lo_oct, min(hi_oct, oct_v))
    sharp_order = ("F", "C", "G", "D", "A", "E", "B")
    flat_order = ("B", "E", "A", "D", "G", "C", "F")
    alter = 0
    if key_fifths > 0 and step in sharp_order[:key_fifths]:
        alter = 1
    elif key_fifths < 0 and step in flat_order[: abs(key_fifths)]:
        alter = -1
    return step, alter, oct_v


def _pick_dur_for_rem(rem: int, *, allow_long: bool = True) -> Tuple[int, str, bool]:
    """Pick the largest exact duration <= rem from _DUR_TABLE."""
    for ticks, ntype, is_dot in _DUR_TABLE:
        if not allow_long and ticks > DIVISIONS:
            continue
        if rem >= ticks:
            return ticks, ntype, is_dot
    return 105, "128th", False


def _build_tuplet_notes(
    rng: random.Random,
    tuplet_kind: str,
    base_oct: int,
    key_fifths: int,
    is_perc: bool,
    oct_delta: int = 0,
    clef_oct_chg: int = 0,
    perc_display: Tuple[str, int] = ("C", 5),
    voice: int = 1,
    staff: Optional[int] = None,
) -> List[str]:
    """Build an exact 1-quarter-beat (3360-tick) tuplet group for 3:2, 5:4, 6:4, or 7:4."""
    spec_map = {
        "tuplet-3:2": (3, 2, 1120, "eighth"),
        "tuplet-5:4": (5, 4, 672, "16th"),
        "tuplet-6:4": (6, 4, 560, "16th"),
        "tuplet-7:4": (7, 4, 480, "16th"),
    }
    act, norm, dur, ntype = spec_map[tuplet_kind]
    out: List[str] = []
    for idx in range(act):
        notations: List[str] = []
        if idx == 0:
            notations.append('<tuplet type="start" bracket="yes"/>')
        elif idx == act - 1:
            notations.append('<tuplet type="stop"/>')
        if is_perc:
            out.append(
                _format_note_xml(
                    duration=dur,
                    note_type=ntype,
                    step=perc_display[0],
                    octave=perc_display[1],
                    is_unpitched=True,
                    time_mod=(act, norm),
                    notations=notations or None,
                    voice=voice,
                    staff=staff,
                )
            )
        else:
            step, alter, oct_v = _rand_pitch(
                rng, base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=clef_oct_chg
            )
            out.append(
                _format_note_xml(
                    duration=dur,
                    note_type=ntype,
                    step=step,
                    alter=alter,
                    octave=oct_v,
                    time_mod=(act, norm),
                    notations=notations or None,
                    voice=voice,
                    staff=staff,
                )
            )
    return out


def _fill_rest_bar(total_ticks: int, *, voice: int = 1, staff: Optional[int] = None) -> List[str]:
    return [
        _format_note_xml(
            duration=total_ticks,
            note_type=None,
            is_rest=True,
            rest_measure=True,
            voice=voice,
            staff=staff,
        )
    ]


def _fill_simple_voice(
    rng: random.Random,
    *,
    total_ticks: int,
    base_oct: int,
    key_fifths: int,
    is_perc: bool,
    clef_oct_chg: int = 0,
    perc_display: Tuple[str, int] = ("C", 5),
    voice: int,
    staff: Optional[int] = None,
    xstaff_target: Optional[int] = None,
    is_rest_only: bool = False,
) -> List[str]:
    """Fill a secondary voice (or staff 2 of a grand staff) summing to exact total_ticks."""
    if is_rest_only:
        return _fill_rest_bar(total_ticks, voice=voice, staff=staff)
    elems: List[str] = []
    rem = total_ticks
    emitted_xstaff = False
    note_idx = 0
    while rem > 0:
        dur, ntype, is_dot = _pick_dur_for_rem(rem, allow_long=(rem >= 6720 and note_idx > 0))
        note_staff = staff
        if xstaff_target is not None and not emitted_xstaff and note_idx >= 1:
            note_staff = xstaff_target
            emitted_xstaff = True
        note_idx += 1
        if is_perc:
            elems.append(
                _format_note_xml(
                    duration=dur,
                    note_type=ntype,
                    step=perc_display[0],
                    octave=perc_display[1],
                    is_unpitched=True,
                    voice=voice,
                    staff=note_staff,
                    dot=is_dot,
                )
            )
        else:
            step, alter, oct_v = _rand_pitch(rng, base_oct, key_fifths, clef_oct_chg=clef_oct_chg)
            elems.append(
                _format_note_xml(
                    duration=dur,
                    note_type=ntype,
                    step=step,
                    alter=alter,
                    octave=oct_v,
                    voice=voice,
                    staff=note_staff,
                    dot=is_dot,
                )
            )
        rem -= dur
    return elems


def _fill_bar_notes(
    rng: random.Random,
    *,
    total_ticks: int,
    base_oct: int,
    key_fifths: int,
    is_perc: bool,
    clef_oct_chg: int = 0,
    perc_display: Tuple[str, int] = ("C", 5),
    tab_kind: Optional[str] = None,
    tab_bar_idx: int = 0,
    slash_mode: bool = False,
    slash_use_stems: bool = True,
    slash_step_oct: Tuple[str, int] = ("B", 4),
    bar_features: Optional[List[str]] = None,
    bar_harmony: Optional[List[str]] = None,
    bar_pedal: Optional[str] = None,
    bar_octave_shift: Optional[Tuple[str, str, int]] = None,
    bar_nav: Optional[List[str]] = None,
    bar_dyn: Optional[str] = None,
    bar_hairpin: Optional[str] = None,
    bar_rehearsal: Optional[Tuple[str, str]] = None,
    bar_words: Optional[str] = None,
    bar_tempo: Optional[Tuple[str, bool, int, str]] = None,
    bar_fb: Optional[Tuple[Tuple[Optional[str], str], ...]] = None,
    bar_inst_change: bool = False,
    bar_midbar_clef: Optional[Tuple[str, int]] = None,
    bar_lyrics_verses: Optional[List[int]] = None,
    voice: int = 1,
    staff: Optional[int] = None,
    xstaff_target: Optional[int] = None,
) -> List[str]:
    """Generate exact-duration notes + directions + harmonies for one measure."""
    elems: List[str] = []
    feats = list(bar_features or [])
    is_tab = tab_kind is not None
    active_base_oct = base_oct
    active_clef_oct_chg = clef_oct_chg

    # Instrument change direction
    if bar_inst_change:
        elems.append(
            '      <direction placement="above"><direction-type>'
            "<other-direction>inst-change</other-direction></direction-type></direction>"
        )

    # Tempo metronome mark
    if bar_tempo is not None:
        bu, bu_dot, bpm, t_word = bar_tempo
        dot_xml = "<beat-unit-dot/>" if bu_dot else ""
        elems.append(
            f'      <direction placement="above">'
            f"<direction-type><words>{_xml_escape(t_word)}</words></direction-type>"
            f"<direction-type><metronome><beat-unit>{bu}</beat-unit>{dot_xml}"
            f"<per-minute>{bpm}</per-minute></metronome></direction-type></direction>"
        )

    # Rehearsal mark at start of measure (boxy/diamond BigBand enclosures)
    if bar_rehearsal is not None:
        enc, reh_lbl = bar_rehearsal
        elems.append(
            f'      <direction placement="above"><direction-type>'
            f'<rehearsal enclosure="{enc}">{_xml_escape(reh_lbl)}</rehearsal>'
            f"</direction-type></direction>"
        )

    # Ensemble / expressive direction words
    if bar_words:
        elems.append(
            f'      <direction placement="above"><direction-type>'
            f"<words>{_xml_escape(bar_words)}</words></direction-type></direction>"
        )

    # Navigation markers at start of measure
    for nav in (bar_nav or []):
        if nav == "nav-segno":
            elems.append(
                '      <direction placement="above"><direction-type><segno/></direction-type></direction>'
            )
        elif nav == "nav-coda":
            elems.append(
                '      <direction placement="above"><direction-type><coda/></direction-type></direction>'
            )
        elif nav == "nav-ds":
            elems.append(
                '      <direction placement="above"><direction-type><words>D.S.</words></direction-type>'
                '<sound dalsegno="yes"/></direction>'
            )
        elif nav == "nav-dc":
            elems.append(
                '      <direction placement="above"><direction-type><words>D.C.</words></direction-type>'
                '<sound dacapo="yes"/></direction>'
            )
        elif nav == "nav-fine":
            elems.append(
                '      <direction placement="above"><direction-type><words>Fine</words></direction-type>'
                '<sound fine="yes"/></direction>'
            )

    # Harmony chord at beat 1
    harm_queue = list(bar_harmony or [])
    if harm_queue:
        elems.append(_format_harmony_xml(harm_queue.pop(0)))

    # Figured bass at beat 1
    if bar_fb is not None and not is_perc and not is_tab:
        fig_parts = ["      <figured-bass>"]
        for f_prefix, f_num in bar_fb:
            pre_xml = f"<prefix>{f_prefix}</prefix>" if f_prefix else ""
            fig_parts.append(f"        <figure>{pre_xml}<figure-number>{f_num}</figure-number></figure>")
        fig_parts.append("      </figured-bass>")
        elems.append("\n".join(fig_parts))

    # Dynamic at start of measure
    if bar_dyn:
        dyn_tag = bar_dyn.replace("dyn-", "")
        elems.append(
            f'      <direction placement="below"><direction-type>'
            f"<dynamics><{dyn_tag}/></dynamics></direction-type></direction>"
        )

    # Hairpin open (hairpin-{1,2,3}-{cresc,dim})
    hp_close_num: Optional[int] = None
    if bar_hairpin:
        hp_parts = bar_hairpin.split("-")  # ["hairpin", "1", "cresc"]
        hp_num = int(hp_parts[1])
        hp_type = "crescendo" if hp_parts[2] == "cresc" else "diminuendo"
        elems.append(
            f'      <direction placement="below"><direction-type>'
            f'<wedge type="{hp_type}" number="{hp_num}"/></direction-type></direction>'
        )
        hp_close_num = hp_num

    # Octave shift open
    oct_close_size: Optional[int] = None
    oct_delta = 0
    if bar_octave_shift is not None:
        oct_dir, oct_place, oct_size = bar_octave_shift
        elems.append(
            f'      <direction placement="{oct_place}"><direction-type>'
            f'<octave-shift type="{oct_dir}" size="{oct_size}"/></direction-type></direction>'
        )
        oct_close_size = oct_size
        oct_steps = 2 if oct_size >= 15 else 1
        oct_delta = oct_steps if oct_dir == "down" else -oct_steps

    # Pedal start (damper, sostenuto, una corda)
    if bar_pedal in ("pedal-start-stop", "pedal-start-change-stop"):
        elems.append(
            '      <direction placement="below"><direction-type>'
            '<pedal type="start" line="yes"/></direction-type></direction>'
        )
    elif bar_pedal == "pedal-sost":
        elems.append(
            '      <direction placement="below"><direction-type>'
            '<pedal type="start" sostenuto="yes"/></direction-type></direction>'
        )
    elif bar_pedal == "pedal-uc":
        elems.append(
            '      <direction placement="below"><direction-type>'
            '<pedal type="start" soft="yes"/></direction-type></direction>'
        )

    def _close_bar_spanners() -> None:
        if hp_close_num is not None:
            elems.append(
                f'      <direction placement="below"><direction-type>'
                f'<wedge type="stop" number="{hp_close_num}"/></direction-type></direction>'
            )
        if oct_close_size is not None:
            elems.append(
                f'      <direction><direction-type>'
                f'<octave-shift type="stop" size="{oct_close_size}"/></direction-type></direction>'
            )
        if bar_pedal in ("pedal-start-stop", "pedal-start-change-stop"):
            elems.append(
                '      <direction placement="below"><direction-type>'
                '<pedal type="stop" line="yes"/></direction-type></direction>'
            )
        elif bar_pedal == "pedal-sost":
            elems.append(
                '      <direction placement="below"><direction-type>'
                '<pedal type="stop" sostenuto="yes"/></direction-type></direction>'
            )
        elif bar_pedal == "pedal-uc":
            elems.append(
                '      <direction placement="below"><direction-type>'
                '<pedal type="stop" soft="yes"/></direction-type></direction>'
            )

    # Whole-bar rest feature (if requested and no octave-shift/slash/tab active)
    if "rest-bar" in feats and not slash_mode and not is_tab and bar_octave_shift is None:
        elems.extend(_fill_rest_bar(total_ticks, voice=voice, staff=staff))
        _close_bar_spanners()
        return elems

    # Breve bar feature (total_ticks == 26880)
    if "dur-breve" in feats and total_ticks >= 26880 and not slash_mode and not is_tab:
        feats.remove("dur-breve")
        rem = total_ticks
        if is_perc:
            elems.append(
                _format_note_xml(
                    duration=26880, note_type="breve", step=perc_display[0], octave=perc_display[1],
                    is_unpitched=True, voice=voice, staff=staff,
                )
            )
        else:
            st, al, oc = _rand_pitch(
                rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
            )
            elems.append(
                _format_note_xml(
                    duration=26880, note_type="breve", step=st, alter=al, octave=oc,
                    voice=voice, staff=staff,
                )
            )
        rem -= 26880
        while rem > 0:
            d, nt, dt = _pick_dur_for_rem(rem)
            if is_perc:
                st, al, oc = perc_display[0], 0, perc_display[1]
            else:
                st, al, oc = _rand_pitch(
                    rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
                )
            elems.append(
                _format_note_xml(
                    duration=d, note_type=nt, step=st, alter=al, octave=oc,
                    is_unpitched=is_perc, voice=voice, staff=staff, dot=dt,
                )
            )
            rem -= d
        _close_bar_spanners()
        return elems

    # Slash-notation bar: fill with clean slash noteheads matching total_ticks
    if slash_mode:
        sl_step, sl_oct = perc_display if is_perc else slash_step_oct
        rem = total_ticks
        while rem > 0:
            dur, ntype, is_dot = _pick_dur_for_rem(rem, allow_long=False)
            elems.append(
                _format_note_xml(
                    duration=dur,
                    note_type=ntype,
                    step=sl_step,
                    octave=sl_oct,
                    is_unpitched=is_perc,
                    notehead="slash",
                    stem=("up" if slash_use_stems else None),
                    voice=voice,
                    staff=staff,
                    dot=is_dot,
                )
            )
            rem -= dur
        _close_bar_spanners()
        return elems

    # TAB bar (Guitar 6-str, Lute 6-str, Bass 4-str, 2-str): frets 0..24 + hopo + bend
    if is_tab:
        assert tab_kind is not None
        open_map = _TAB_OPEN_MIDI.get(tab_kind, _TAB_OPEN_MIDI["staff-guitar-tab"])
        n_strings = len(open_map)
        rem = total_ticks
        tech_mode = tab_bar_idx % 3  # 0: hammer-on, 1: pull-off, 2: bend
        did_tech = False
        while rem > 0:
            if not did_tech and tech_mode in (0, 1) and rem >= 2 * DIVISIONS:
                s_num = rng.randint(1, n_strings)
                f_lo = rng.randint(0, 21)
                f_hi = f_lo + rng.choice((2, 3))
                if tech_mode == 0:
                    f1, f2, tag, lbl = f_lo, f_hi, "hammer-on", "H"
                else:
                    f1, f2, tag, lbl = f_hi, f_lo, "pull-off", "P"
                st1, al1, oc1 = _tab_pitch_from_string_fret(tab_kind, s_num, f1)
                st2, al2, oc2 = _tab_pitch_from_string_fret(tab_kind, s_num, f2)
                elems.append(
                    _format_note_xml(
                        duration=DIVISIONS, note_type="quarter", step=st1, alter=al1, octave=oc1,
                        notations=[
                            f"<technical><string>{s_num}</string><fret>{f1}</fret>"
                            f'<{tag} type="start" number="1">{lbl}</{tag}></technical>'
                        ],
                        voice=voice, staff=staff,
                    )
                )
                elems.append(
                    _format_note_xml(
                        duration=DIVISIONS, note_type="quarter", step=st2, alter=al2, octave=oc2,
                        notations=[
                            f"<technical><string>{s_num}</string><fret>{f2}</fret>"
                            f'<{tag} type="stop" number="1"/></technical>'
                        ],
                        voice=voice, staff=staff,
                    )
                )
                rem -= 2 * DIVISIONS
                did_tech = True
                continue

            dur, ntype, is_dot = _pick_dur_for_rem(rem, allow_long=False)
            s_num = rng.randint(1, n_strings)
            fret = rng.randint(0, 24)
            st, al, oc = _tab_pitch_from_string_fret(tab_kind, s_num, fret)
            if not did_tech and tech_mode == 2:
                tech_xml = (
                    f"<technical><string>{s_num}</string><fret>{fret}</fret>"
                    "<bend><bend-alter>2</bend-alter></bend></technical>"
                )
                did_tech = True
            else:
                tech_xml = f"<technical><string>{s_num}</string><fret>{fret}</fret></technical>"
            elems.append(
                _format_note_xml(
                    duration=dur, note_type=ntype, step=st, alter=al, octave=oc,
                    notations=[tech_xml], voice=voice, staff=staff, dot=is_dot,
                )
            )
            rem -= dur
        _close_bar_spanners()
        return elems

    # Normal pitched or percussion bar: sum to EXACTLY total_ticks
    rem = total_ticks
    mid_bar_ticks = total_ticks // 2
    pedal_changed = False
    harm_mid_emitted = False
    midbar_clef_emitted = False
    emitted_xstaff = False

    # Pop multi-note / rhythmic-pattern features
    tuplet_feat: Optional[str] = None
    for f in list(feats):
        if f.startswith("tuplet-"):
            tuplet_feat = f
            feats.remove(f)
            break

    want_gliss = False
    if "glissando" in feats and not is_perc and rem >= 2 * DIVISIONS:
        want_gliss = True
        feats.remove("glissando")

    arp_feat: Optional[str] = None
    for af in ("arpeggiate", "arp-up", "arp-down", "arp-non"):
        if af in feats and not is_perc and rem >= DIVISIONS:
            arp_feat = af
            feats.remove(af)
            break

    want_trill_wavy = False
    if "orn-trill-wavy" in feats and not is_perc and rem >= 2 * DIVISIONS:
        want_trill_wavy = True
        feats.remove("orn-trill-wavy")

    want_tremolo_2n = False
    if "tremolo-2n" in feats and not is_perc and rem >= 2 * DIVISIONS:
        want_tremolo_2n = True
        feats.remove("tremolo-2n")

    slur_feat: Optional[Tuple[int, bool]] = None  # (slur_num, is_dashed)
    for sf_name, s_num, s_dash in (
        ("slur-dashed", 1, True),
        ("slur-1", 1, False),
        ("slur-2", 2, False),
        ("slur-3", 3, False),
        ("slur-4", 4, False),
    ):
        if sf_name in feats and rem >= 2 * DIVISIONS:
            slur_feat = (s_num, s_dash)
            feats.remove(sf_name)
            break

    want_tie_pair = False
    if "tie-pair" in feats and not is_perc and rem >= 2 * DIVISIONS:
        want_tie_pair = True
        feats.remove("tie-pair")

    want_beam_group = False
    if "beam-group" in feats and rem >= 3 * (DIVISIONS // 2):
        want_beam_group = True
        feats.remove("beam-group")

    want_beam_hooks = False
    if "beam-hooks" in feats and rem >= DIVISIONS // 2:
        want_beam_hooks = True
        feats.remove("beam-hooks")

    want_subdiv_dur: Optional[str] = None
    for df in ("dur-128th", "dur-64th", "dur-32nd", "dur-dotted", "dur-whole"):
        if df in feats:
            if df == "dur-whole" and rem < 13440:
                continue
            if df == "dur-dotted" and rem < 6720:
                continue
            want_subdiv_dur = df
            feats.remove(df)
            break

    want_inline_rest = False
    if "rest-inline" in feats and rem >= DIVISIONS:
        want_inline_rest = True
        feats.remove("rest-inline")

    grace_feat: Optional[bool] = None  # False = plain, True = slash
    if "grace-slash" in feats and not is_perc:
        grace_feat = True
        feats.remove("grace-slash")
    elif "grace-plain" in feats and not is_perc:
        grace_feat = False
        feats.remove("grace-plain")

    micro_feat: Optional[str] = None
    if not is_perc:
        for f in list(feats):
            if f in MICROTONE_FEATURES:
                micro_feat = f
                feats.remove(f)
                break

    # Remaining single-note decorations
    note_decos: List[str] = [f for f in feats if f != "rest-bar"]
    lyric_step_idx = rng.randrange(4)
    lyric_syll_cycle = ("begin", "middle", "end", "single")
    allow_lyric_extend = bool(bar_lyrics_verses) and max(bar_lyrics_verses) <= 3
    lyric_ext_open = False
    lyric_ext_start_elem_idx: Optional[int] = None

    def _next_lyrics(
        can_start_ext: bool = False,
    ) -> Optional[List[Tuple[int, Optional[str], Optional[str], Optional[str]]]]:
        nonlocal lyric_step_idx, lyric_ext_open, lyric_ext_start_elem_idx
        if not bar_lyrics_verses or is_perc or is_tab:
            return None
        if lyric_ext_open:
            lyric_ext_open = False
            lyric_ext_start_elem_idx = None
            return [(v_num, None, None, "stop") for v_num in bar_lyrics_verses]
        syl = lyric_syll_cycle[lyric_step_idx % len(lyric_syll_cycle)]
        ext_type: Optional[str] = (
            "start" if (syl == "single" and allow_lyric_extend and can_start_ext) else None
        )
        out_l: List[Tuple[int, Optional[str], Optional[str], Optional[str]]] = [
            (v_num, syl, _LYRIC_SYLLABLES[(lyric_step_idx + v_num) % len(_LYRIC_SYLLABLES)], ext_type)
            for v_num in bar_lyrics_verses
        ]
        if ext_type == "start":
            lyric_ext_open = True
            lyric_ext_start_elem_idx = len(elems)
        lyric_step_idx += 1
        return out_l

    while rem > 0:
        if (
            not midbar_clef_emitted
            and bar_midbar_clef is not None
            and rem <= mid_bar_ticks
            and rem < total_ticks
        ):
            mc_sign, mc_line = bar_midbar_clef
            elems.append(
                f"      <attributes><clef><sign>{mc_sign}</sign><line>{mc_line}</line></clef></attributes>"
            )
            midbar_clef_emitted = True
            active_clef_oct_chg = 0
            active_base_oct = 4 if mc_sign == "G" else 3

        if (
            not pedal_changed
            and bar_pedal == "pedal-start-change-stop"
            and rem <= mid_bar_ticks
            and rem < total_ticks
        ):
            elems.append(
                '      <direction placement="below"><direction-type>'
                '<pedal type="change" line="yes"/></direction-type></direction>'
            )
            pedal_changed = True

        if not harm_mid_emitted and harm_queue and rem <= mid_bar_ticks and rem < total_ticks:
            elems.append(_format_harmony_xml(harm_queue.pop(0)))
            harm_mid_emitted = True

        # Optional grace note (zero duration!) before next note
        if grace_feat is not None:
            gs, ga, go = _rand_pitch(
                rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
            )
            elems.append(
                _format_note_xml(
                    duration=None, note_type="eighth", step=gs, alter=ga, octave=go,
                    is_grace=True, grace_slash=grace_feat, voice=voice, staff=staff,
                )
            )
            grace_feat = None

        # 1. Tuplet group (3360 ticks)
        if tuplet_feat is not None and rem >= DIVISIONS:
            elems.extend(
                _build_tuplet_notes(
                    rng, tuplet_feat, active_base_oct, key_fifths, is_perc,
                    oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg,
                    perc_display=perc_display, voice=voice, staff=staff,
                )
            )
            rem -= DIVISIONS
            tuplet_feat = None
            continue

        # 2. Glissando pair (2 quarters = 6720 ticks)
        if want_gliss and rem >= 2 * DIVISIONS:
            s1, a1, o1 = _rand_pitch(
                rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
            )
            s2, a2, o2 = _rand_pitch(
                rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
            )
            elems.append(_format_note_xml(
                duration=DIVISIONS, note_type="quarter", step=s1, alter=a1, octave=o1,
                notations=['<glissando type="start" number="1"/>'], voice=voice, staff=staff,
            ))
            elems.append(_format_note_xml(
                duration=DIVISIONS, note_type="quarter", step=s2, alter=a2, octave=o2,
                notations=['<glissando type="stop" number="1"/>'], voice=voice, staff=staff,
            ))
            rem -= 2 * DIVISIONS
            want_gliss = False
            continue

        # 3. Trill + wavy-line span (2 quarters)
        if want_trill_wavy and rem >= 2 * DIVISIONS:
            s1, a1, o1 = _rand_pitch(
                rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
            )
            s2, a2, o2 = _rand_pitch(
                rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
            )
            elems.append(_format_note_xml(
                duration=DIVISIONS, note_type="quarter", step=s1, alter=a1, octave=o1,
                notations=['<ornaments><trill-mark/><wavy-line type="start"/></ornaments>'],
                voice=voice, staff=staff,
            ))
            elems.append(_format_note_xml(
                duration=DIVISIONS, note_type="quarter", step=s2, alter=a2, octave=o2,
                notations=['<ornaments><wavy-line type="stop"/></ornaments>'],
                voice=voice, staff=staff,
            ))
            rem -= 2 * DIVISIONS
            want_trill_wavy = False
            continue

        # 4. Two-note fingered tremolo (2 quarters)
        if want_tremolo_2n and rem >= 2 * DIVISIONS:
            s1, a1, o1 = _rand_pitch(
                rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
            )
            s2, a2, o2 = _rand_pitch(
                rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
            )
            elems.append(_format_note_xml(
                duration=DIVISIONS, note_type="quarter", step=s1, alter=a1, octave=o1,
                notations=['<ornaments><tremolo type="start">2</tremolo></ornaments>'],
                voice=voice, staff=staff,
            ))
            elems.append(_format_note_xml(
                duration=DIVISIONS, note_type="quarter", step=s2, alter=a2, octave=o2,
                notations=['<ornaments><tremolo type="stop">2</tremolo></ornaments>'],
                voice=voice, staff=staff,
            ))
            rem -= 2 * DIVISIONS
            want_tremolo_2n = False
            continue

        # 5. Slur pair (numbers 1..4 + optional dashed)
        if slur_feat is not None and rem >= 2 * DIVISIONS:
            s_num, s_dash = slur_feat
            dash_attr = ' line-type="dashed"' if s_dash else ""
            for idx_s in range(2):
                s_tag = f'<slur type="start" number="{s_num}"{dash_attr}/>' if idx_s == 0 else f'<slur type="stop" number="{s_num}"/>'
                if is_perc:
                    elems.append(_format_note_xml(
                        duration=DIVISIONS, note_type="quarter", step=perc_display[0], octave=perc_display[1],
                        is_unpitched=True, notations=[s_tag], voice=voice, staff=staff,
                    ))
                else:
                    sp, ap, op = _rand_pitch(
                        rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
                    )
                    elems.append(_format_note_xml(
                        duration=DIVISIONS, note_type="quarter", step=sp, alter=ap, octave=op,
                        notations=[s_tag], voice=voice, staff=staff,
                        lyrics=_next_lyrics(can_start_ext=(idx_s == 0)),
                    ))
            rem -= 2 * DIVISIONS
            slur_feat = None
            continue

        # 6. Tie pair (same pitch, tie-start -> tie-stop)
        if want_tie_pair and rem >= 2 * DIVISIONS:
            sp, ap, op = _rand_pitch(
                rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
            )
            elems.append(_format_note_xml(
                duration=DIVISIONS, note_type="quarter", step=sp, alter=ap, octave=op,
                notations=['<tied type="start"/>'], voice=voice, staff=staff,
            ))
            elems.append(_format_note_xml(
                duration=DIVISIONS, note_type="quarter", step=sp, alter=ap, octave=op,
                notations=['<tied type="stop"/>'], voice=voice, staff=staff,
            ))
            rem -= 2 * DIVISIONS
            want_tie_pair = False
            continue

        # 7. Beam group (3 eighths = begin, continue, end -> 5040 ticks)
        if want_beam_group and rem >= 3 * (DIVISIONS // 2):
            for b_state in ("begin", "continue", "end"):
                if is_perc:
                    elems.append(_format_note_xml(
                        duration=DIVISIONS // 2, note_type="eighth", step=perc_display[0], octave=perc_display[1],
                        is_unpitched=True, beam=b_state, voice=voice, staff=staff,
                    ))
                else:
                    sp, ap, op = _rand_pitch(
                        rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
                    )
                    elems.append(_format_note_xml(
                        duration=DIVISIONS // 2, note_type="eighth", step=sp, alter=ap, octave=op,
                        beam=b_state, voice=voice, staff=staff,
                    ))
            rem -= 3 * (DIVISIONS // 2)
            want_beam_group = False
            continue

        # 8. Beam hooks (dotted 16th forward-hook + 32nd backward-hook = 1680 ticks)
        if want_beam_hooks and rem >= DIVISIONS // 2:
            for d_h, nt_h, dot_h, bm_h in (
                (1260, "16th", True, "forward hook"),
                (420, "32nd", False, "backward hook"),
            ):
                if is_perc:
                    elems.append(_format_note_xml(
                        duration=d_h, note_type=nt_h, step=perc_display[0], octave=perc_display[1],
                        is_unpitched=True, beam=bm_h, dot=dot_h, voice=voice, staff=staff,
                    ))
                else:
                    sp, ap, op = _rand_pitch(
                        rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
                    )
                    elems.append(_format_note_xml(
                        duration=d_h, note_type=nt_h, step=sp, alter=ap, octave=op,
                        beam=bm_h, dot=dot_h, voice=voice, staff=staff,
                    ))
            rem -= DIVISIONS // 2
            want_beam_hooks = False
            continue

        # 9. Specific duration patterns (whole, dotted, 32nd, 64th, 128th)
        if want_subdiv_dur is not None:
            def _subdiv_pitch() -> Tuple[str, int, int]:
                if is_perc:
                    return perc_display[0], 0, perc_display[1]
                return _rand_pitch(
                    rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
                )

            if want_subdiv_dur == "dur-whole" and rem >= 13440:
                sp, ap, op = _subdiv_pitch()
                elems.append(_format_note_xml(
                    duration=13440, note_type="whole", step=sp, alter=ap, octave=op,
                    is_unpitched=is_perc, voice=voice, staff=staff,
                ))
                rem -= 13440
                want_subdiv_dur = None
                continue
            if want_subdiv_dur == "dur-dotted" and rem >= 2 * DIVISIONS:
                # Dotted quarter (5040) + eighth (1680) = 6720
                for d_p, nt_p, dt_p in ((5040, "quarter", True), (1680, "eighth", False)):
                    sp, ap, op = _subdiv_pitch()
                    elems.append(_format_note_xml(
                        duration=d_p, note_type=nt_p, step=sp, alter=ap, octave=op,
                        is_unpitched=is_perc, dot=dt_p, voice=voice, staff=staff,
                    ))
                rem -= 2 * DIVISIONS
                want_subdiv_dur = None
                continue
            if want_subdiv_dur == "dur-32nd" and rem >= 840:
                for _ in range(2):
                    sp, ap, op = _subdiv_pitch()
                    elems.append(_format_note_xml(
                        duration=420, note_type="32nd", step=sp, alter=ap, octave=op,
                        is_unpitched=is_perc, voice=voice, staff=staff,
                    ))
                rem -= 840
                want_subdiv_dur = None
                continue
            if want_subdiv_dur == "dur-64th" and rem >= 420:
                for _ in range(2):
                    sp, ap, op = _subdiv_pitch()
                    elems.append(_format_note_xml(
                        duration=210, note_type="64th", step=sp, alter=ap, octave=op,
                        is_unpitched=is_perc, voice=voice, staff=staff,
                    ))
                rem -= 420
                want_subdiv_dur = None
                continue
            if want_subdiv_dur == "dur-128th" and rem >= 210:
                for _ in range(2):
                    sp, ap, op = _subdiv_pitch()
                    elems.append(_format_note_xml(
                        duration=105, note_type="128th", step=sp, alter=ap, octave=op,
                        is_unpitched=is_perc, voice=voice, staff=staff,
                    ))
                rem -= 210
                want_subdiv_dur = None
                continue
            want_subdiv_dur = None

        # 10. Inline rest (1 quarter)
        if want_inline_rest and rem >= DIVISIONS:
            elems.append(_format_note_xml(
                duration=DIVISIONS, note_type="quarter", is_rest=True, voice=voice, staff=staff,
            ))
            rem -= DIVISIONS
            want_inline_rest = False
            continue

        # 11. Arpeggiated chord (art-arpeggiate / arp-up / arp-down / arp-non)
        if arp_feat is not None and rem >= DIVISIONS:
            arp_lo, arp_hi = (0, 8) if active_clef_oct_chg != 0 else (1, 7)
            arp_oct = max(arp_lo, min(arp_hi, active_base_oct + oct_delta + active_clef_oct_chg))
            if arp_feat == "arp-up":
                arp_xml = '<arpeggiate direction="up"/>'
            elif arp_feat == "arp-down":
                arp_xml = '<arpeggiate direction="down"/>'
            elif arp_feat == "arp-non":
                arp_xml = '<non-arpeggiate type="top"/>'
            else:
                arp_xml = "<arpeggiate/>"
            for idx_c, st_c in enumerate(("C", "E", "G")):
                elems.append(_format_note_xml(
                    duration=DIVISIONS, note_type="quarter", step=st_c, alter=0, octave=arp_oct,
                    is_chord=(idx_c > 0), notations=[arp_xml], voice=voice, staff=staff,
                ))
            rem -= DIVISIONS
            arp_feat = None
            continue

        # 12. Standard note (compact fill for huge bars when no decorations remain)
        if not note_decos and micro_feat is None and rem >= 13440:
            dur, ntype, is_dot = _pick_dur_for_rem(rem, allow_long=True)
        elif rem >= 2 * DIVISIONS and not note_decos and micro_feat is None and rng.random() < 0.25:
            dur, ntype, is_dot = 2 * DIVISIONS, "half", False
        else:
            dur, ntype, is_dot = _pick_dur_for_rem(rem, allow_long=False)

        notations: List[str] = []
        art_tags: List[str] = []
        orn_tags: List[str] = []
        tech_tags: List[str] = []
        nh_val: Optional[str] = None
        nh_parens = False
        is_cue_note = False
        caut_acc_mode: Optional[str] = None
        stem_val: Optional[str] = None
        force_alter: Optional[int] = None
        force_explicit_nat = False
        force_ext_oct: Optional[int] = None

        if note_decos:
            deco = note_decos.pop(0)
            if deco == "art-stacc":
                art_tags.append("<staccato/>")
            elif deco == "art-accent":
                art_tags.append("<accent/>")
            elif deco == "art-tenuto":
                art_tags.append("<tenuto/>")
            elif deco == "art-marcato":
                art_tags.append("<strong-accent/>")
            elif deco == "art-staccatissimo":
                art_tags.append("<staccatissimo/>")
            elif deco == "art-soft-accent":
                art_tags.append("<soft-accent/>")
            elif deco == "caesura":
                art_tags.append("<caesura/>")
            elif deco == "breath-mark":
                art_tags.append("<breath-mark/>")
            elif deco == "jazz-falloff":
                art_tags.append("<falloff/>")
            elif deco == "jazz-doit":
                art_tags.append("<doit/>")
            elif deco == "jazz-scoop":
                art_tags.append("<scoop/>")
            elif deco == "jazz-plop":
                art_tags.append("<plop/>")
            elif deco == "fermata":
                notations.append('<fermata type="upright"/>')
            elif deco == "tie-lv":
                notations.append('<tied type="let-ring"/>')
            elif deco == "orn-turn":
                orn_tags.append("<turn/>")
            elif deco == "orn-inverted-turn":
                orn_tags.append("<inverted-turn/>")
            elif deco == "orn-mordent":
                orn_tags.append("<mordent/>")
            elif deco == "orn-mordent-up":
                orn_tags.append("<inverted-mordent/>")
            elif deco == "tremolo-1":
                orn_tags.append('<tremolo type="single">1</tremolo>')
            elif deco in ("tremolo", "tremolo-2"):
                orn_tags.append('<tremolo type="single">2</tremolo>')
            elif deco == "tremolo-3":
                orn_tags.append('<tremolo type="single">3</tremolo>')
            elif deco == "nh-ghost-x":
                nh_val = "x"
                nh_parens = True
            elif deco == "nh-diamond":
                nh_val = "diamond"
            elif deco == "nh-triangle":
                nh_val = "triangle"
            elif deco == "nh-circle-x":
                nh_val = "circle-x"
            elif deco == "nh-square":
                nh_val = "square"
            elif deco == "stem-up":
                stem_val = "up"
            elif deco == "stem-down":
                stem_val = "down"
            elif deco == "cue-note":
                is_cue_note = True
            elif deco in ("acc-paren", "acc-bracket"):
                caut_acc_mode = deco
            elif deco == "acc-double-sharp":
                force_alter = 2
            elif deco == "acc-double-flat":
                force_alter = -2
            elif deco == "acc-explicit-nat":
                force_explicit_nat = True
            elif deco == "ext-oct-0" and bar_octave_shift is None:
                force_ext_oct = 0
            elif deco == "ext-oct-8" and bar_octave_shift is None:
                force_ext_oct = 8
            elif deco == "tech-up-bow":
                tech_tags.append("<up-bow/>")
            elif deco == "tech-down-bow":
                tech_tags.append("<down-bow/>")
            elif deco == "tech-harmonic":
                tech_tags.append("<harmonic/>")
            elif deco.startswith("fing-"):
                tech_tags.append(f"<fingering>{deco.split('-')[1]}</fingering>")

        if art_tags and not is_tab:
            notations.append(f"<articulations>{''.join(art_tags)}</articulations>")
        if orn_tags:
            notations.append(f"<ornaments>{''.join(orn_tags)}</ornaments>")
        if tech_tags:
            notations.append(f"<technical>{''.join(tech_tags)}</technical>")

        note_staff = staff
        if xstaff_target is not None and not emitted_xstaff and not is_perc and rem < total_ticks:
            note_staff = xstaff_target
            emitted_xstaff = True

        if is_perc:
            elems.append(
                _format_note_xml(
                    duration=dur, note_type=ntype, step=perc_display[0], octave=perc_display[1],
                    is_unpitched=True, is_cue=is_cue_note, notehead=nh_val,
                    notehead_parens=nh_parens, stem=stem_val,
                    notations=notations or None, voice=voice, staff=note_staff, dot=is_dot,
                )
            )
        else:
            step, alter, oct_v = _rand_pitch(
                rng, active_base_oct, key_fifths, oct_delta=oct_delta, clef_oct_chg=active_clef_oct_chg
            )
            if force_ext_oct is not None:
                oct_v = force_ext_oct
            acc_txt: Optional[str] = None
            acc_attrs: Optional[str] = None
            if micro_feat is not None:
                acc_txt, alter = MICROTONE_FEATURES[micro_feat]
                micro_feat = None
            elif force_alter is not None:
                alter = force_alter
                acc_txt = "double-sharp" if alter == 2 else "flat-flat"
            elif force_explicit_nat:
                alter = 0
                acc_txt = "natural"
            elif caut_acc_mode is not None:
                acc_txt = {1: "sharp", -1: "flat"}.get(alter, "natural")
                if caut_acc_mode == "acc-paren":
                    acc_attrs = ' cautionary="yes" parentheses="yes"'
                else:
                    acc_attrs = ' cautionary="yes" bracket="yes"'
            elems.append(
                _format_note_xml(
                    duration=dur, note_type=ntype, step=step, alter=alter, octave=oct_v,
                    is_cue=is_cue_note, notehead=nh_val, notehead_parens=nh_parens,
                    accidental=acc_txt, accidental_attrs=acc_attrs, stem=stem_val,
                    notations=notations or None, voice=voice, staff=note_staff,
                    dot=is_dot, lyrics=_next_lyrics(can_start_ext=(rem > dur)),
                )
            )
        rem -= dur

    if lyric_ext_open and lyric_ext_start_elem_idx is not None:
        elems[lyric_ext_start_elem_idx] = elems[lyric_ext_start_elem_idx].replace(
            '<extend type="start"/>', ""
        )
        lyric_ext_open = False
        lyric_ext_start_elem_idx = None

    _close_bar_spanners()
    return elems


def generate_symbol_soup_musicxml(
    rng: Union[random.Random, int],
    *,
    n_staves: Optional[int] = None,
    n_bars: Optional[int] = None,
    include_jazz_chords: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """Generate a 100% grammar-valid MusicXML 3.1 ``symbol_soup`` score + metadata."""
    r = rng if isinstance(rng, random.Random) else random.Random(int(rng))

    staves = int(n_staves) if n_staves is not None else r.randint(1, 4)
    staves = max(1, min(4, staves))

    if n_bars is not None:
        bars = max(4, int(n_bars))
        length_regime = _classify_length_regime(bars)
    else:
        length_regime, bars = _sample_length_regime(r)

    features, by_family = _sample_features(
        r,
        n_bars=bars,
        include_jazz_chords=include_jazz_chords,
    )

    # Uniform key signature across ALL 15 keys (-7..+7)
    key_fifths = r.choice(ALL_KEYS)

    # Resolve primary meter from meters_all (uniform across ALL 57 meters!)
    meter_feats = [f for f in features if f.startswith("meter-")]
    if meter_feats:
        _, b_str, bt_str = meter_feats[0].split("-")
        beats, beat_type = int(b_str), int(bt_str)
    else:
        beats, beat_type = r.choice(ALL_METERS)
    ticks_per_bar = _bar_ticks(beats, beat_type)

    # Resolve per-staff clefs
    sampled_special_staves = [f for f in features if f in SPECIAL_STAFF_FEATURES]
    sampled_clefs = [f for f in features if f in ALL_CLEF_FEATURES]
    staff_clefs: List[str] = []
    if staves == 1:
        if sampled_clefs and r.random() < 0.70:
            staff_clefs.append(sampled_clefs[0])
        elif sampled_special_staves:
            staff_clefs.append(sampled_special_staves[0])
        else:
            staff_clefs.append("clef-G2")
    else:
        pitched_clefs = [c for c in sampled_clefs if c != "clef-percussion"]
        perc_clefs = [c for c in sampled_clefs if c == "clef-percussion"]
        # Preserve frequent clef-G2 on staff 0 while still uniformly hitting all clefs
        if pitched_clefs and r.random() < 0.75:
            staff_clefs.append(pitched_clefs.pop(0))
        else:
            staff_clefs.append("clef-G2")
        later_pool = list(sampled_special_staves) + pitched_clefs + perc_clefs
        for s_idx in range(1, staves):
            if later_pool:
                staff_clefs.append(later_pool.pop(0))
            elif s_idx == 1:
                staff_clefs.append("clef-F4")
            else:
                staff_clefs.append(r.choice(ALL_CLEF_FEATURES))

    # Grand-staff mode (2 staves inside Part 1) when xstaff-grand or staff-hidden is active
    # and all parts are pitched (never alters mixed G2 + perc-3line tests!).
    want_xstaff = "xstaff-grand" in features
    want_staff_hidden = "staff-hidden" in features
    use_grand_staff_p0 = (
        (want_xstaff or want_staff_hidden)
        and staff_clefs[0] not in SPECIAL_STAFF_FEATURES
        and not CLEF_SPECS[staff_clefs[0]][4]
        and not any(c in SPECIAL_STAFF_FEATURES for c in staff_clefs)
    )

    # Transposing instrument assignment (pitched non-TAB part)
    want_transpose = ("transpose-inst" in features) or ("transpose-inst-deep" in features)
    part_transpose: Dict[int, Tuple[str, str, int, int]] = {}
    if want_transpose:
        pitched_indices = [
            i for i, c in enumerate(staff_clefs)
            if c not in TAB_STAFF_FEATURES and not CLEF_SPECS[c][4] and CLEF_SPECS[c][2] == 0
        ]
        if pitched_indices:
            if "transpose-inst-deep" in features:
                deep_pool = [t for t in TRANSPOSING_INSTRUMENTS if t[3] <= -13]
                part_transpose[pitched_indices[-1]] = r.choice(deep_pool)
            else:
                part_transpose[pitched_indices[-1]] = r.choice(TRANSPOSING_INSTRUMENTS)
            if len(pitched_indices) >= 2 and "transpose-inst" in features and "transpose-inst-deep" in features:
                part_transpose[pitched_indices[0]] = r.choice(TRANSPOSING_INSTRUMENTS)

    # Plan measure-repeat block(s) and slash-notation block(s) on non-overlapping bars
    # Reserve bar 0 if pickup-bar is requested
    want_pickup = "pickup-bar" in features and ticks_per_bar >= 2 * DIVISIONS
    used_special_bars: set = {0} if want_pickup else set()

    mrep_feats = [f for f in features if f.startswith("mrep-")]
    mrep_spans: Dict[int, int] = {}
    mrep_stops: set = set()
    for mf in mrep_feats:
        mlen = int(mf.split("-")[1])
        min_start = max(mlen, 1 if want_pickup else 0)
        max_start = bars - mlen - 1
        if max_start < min_start:
            continue
        candidates = [
            b for b in range(min_start, max_start + 1)
            if not any(x in used_special_bars for x in range(b, b + mlen + 1))
        ]
        if not candidates:
            continue
        start_b = r.choice(candidates)
        for k_off in range(mlen):
            mrep_spans[start_b + k_off] = mlen
            used_special_bars.add(start_b + k_off)
        mrep_stops.add(start_b + mlen)
        used_special_bars.add(start_b + mlen)

    # Plan rhythm-slash bar(s)
    slash_feats = [f for f in features if f.startswith("slash-")]
    slash_start_bars: Dict[int, bool] = {}
    slash_stop_bars: set = set()
    if slash_feats:
        use_stems = slash_feats[0] == "slash-stems-yes"
        candidates = [
            b for b in range(0, max(1, bars - 1))
            if b not in used_special_bars and (b + 1) not in used_special_bars
        ]
        if not candidates:
            candidates = [b for b in range(bars) if b not in mrep_spans] or [0]
        sb = r.choice(candidates)
        slash_start_bars[sb] = use_stems
        used_special_bars.add(sb)
        if sb + 1 < bars:
            slash_stop_bars.add(sb + 1)
            used_special_bars.add(sb + 1)

    # Plan multirest bar (all staves rest together with <multiple-rest>N</multiple-rest>)
    multirest_bar: Optional[int] = None
    multirest_count: int = 4
    if "multirest-long" in features or "multirest-short" in features:
        mr_cands = [b for b in range(1, bars - 1) if b not in used_special_bars]
        if mr_cands:
            multirest_bar = r.choice(mr_cands)
            if "multirest-long" in features:
                multirest_count = r.randint(13, 24)
            else:
                multirest_count = r.randint(2, 12)
            used_special_bars.add(multirest_bar)

    # Plan breve bar (if dur-breve is sampled and home meter < 26880 ticks, temporarily switch to 4/2)
    breve_bar: Optional[int] = None
    if "dur-breve" in features:
        bv_cands = [b for b in range(1, bars - 1) if b not in used_special_bars]
        if bv_cands:
            breve_bar = r.choice(bv_cands)
            used_special_bars.add(breve_bar)

    # Plan an optional secondary mid-score meter change (accelerates 57-meter coverage!)
    secondary_meter_bar: Optional[int] = None
    secondary_meter: Optional[Tuple[int, int]] = None
    if bars >= 6:
        sm_cands = [
            b for b in range(1, bars - 1)
            if b not in used_special_bars and (b - 1) != breve_bar and (b + 1) != breve_bar
        ]
        if sm_cands:
            secondary_meter_bar = r.choice(sm_cands)
            secondary_meter = r.choice(ALL_METERS)
            used_special_bars.add(secondary_meter_bar)

    # Plan staff-hidden bar (on staff 2 of grand staff, distinct from multirest_bar)
    staff_hidden_bar: Optional[int] = None
    if use_grand_staff_p0 and want_staff_hidden:
        sh_cands = [b for b in range(1, bars) if b != multirest_bar]
        if sh_cands:
            staff_hidden_bar = r.choice(sh_cands)

    # Collect normal bars
    normal_bars = [
        b for b in range(bars)
        if b not in mrep_spans
        and b not in slash_start_bars
        and b != multirest_bar
        and b != breve_bar
        and not (want_pickup and b == 0)
    ]
    if not normal_bars:
        normal_bars = [b for b in range(bars) if b != multirest_bar] or [0]

    harm_labels = [f.split(":", 1)[1] for f in features if f.startswith("harm:")]
    if "harm-nc" in features:
        harm_labels.append("N.C.")
    pedal_feats = [f for f in features if f.startswith("pedal-")]
    oct_feats = [f for f in features if f.startswith("oct-")]
    nav_feats = [f for f in features if f.startswith("nav-")]
    dyn_feats = [f for f in features if f.startswith("dyn-")]
    hp_feats = [f for f in features if f.startswith("hairpin-")]
    reh_feats = [f for f in features if f in ("reh-square", "reh-diamond")]
    word_feats = [f for f in features if f in ("dir-a2", "dir-div", "dir-unis", "dir-expr")]
    volta_feats = [f for f in features if f in ("volta-ranged", "volta-open")]
    barline_feats = [
        f for f in features
        if f in ("barline-double", "barline-repeat-left", "barline-repeat-right", "barline-dotted", "barline-dashed")
    ]
    want_midbar_clef = "midbar-clef" in features
    want_tempo = "tempo-metronome" in features
    want_fb = "figured-bass" in features
    want_inst_change = "inst-change" in features
    want_mv2 = "multi-voice-2" in features
    want_mv34 = "multi-voice-34" in features
    want_lyr_v1 = "lyrics-v1" in features
    want_lyr_multi = "lyrics-multi-verse" in features

    _NOTE_LEVEL_SET = {
        "fermata", "caesura", "art-stacc", "art-accent", "art-tenuto", "art-marcato",
        "art-staccatissimo", "art-soft-accent", "orn-turn", "orn-inverted-turn",
        "orn-mordent", "orn-mordent-up", "orn-trill-wavy", "glissando", "arpeggiate",
        "arp-up", "arp-down", "arp-non", "tremolo-1", "tremolo-2", "tremolo-3",
        "tremolo-2n", "tuplet-3:2", "tuplet-5:4", "tuplet-6:4", "tuplet-7:4",
        "dur-whole", "dur-32nd", "dur-64th", "dur-128th", "dur-dotted",
        "rest-inline", "rest-bar", "tie-pair", "grace-plain", "grace-slash",
        "jazz-falloff", "jazz-doit", "jazz-scoop", "jazz-plop",
        "nh-ghost-x", "nh-diamond", "nh-triangle", "nh-circle-x", "nh-square",
        "stem-up", "stem-down", "beam-group", "beam-hooks",
        "breath-mark", "slur-1", "slur-2", "slur-3", "slur-4", "slur-dashed",
        "tie-lv", "cue-note", "acc-double-sharp", "acc-double-flat",
        "acc-explicit-nat", "acc-paren", "acc-bracket", "ext-oct-0", "ext-oct-8",
        "tech-up-bow", "tech-down-bow", "tech-harmonic",
        "fing-1", "fing-2", "fing-3", "fing-4", "fing-5",
    }
    note_level_feats = [
        f for f in features if f in _NOTE_LEVEL_SET or f in MICROTONE_FEATURES
    ]

    # Plan voltas & barlines on non-overlapping interior bars
    interior_bars = [b for b in normal_bars if 0 < b < bars - 1]
    if not interior_bars:
        interior_bars = [b for b in range(0, max(1, bars - 1)) if b not in mrep_spans and b != multirest_bar]
    bar_voltas: Dict[int, str] = {}
    bar_right_styles: Dict[int, str] = {}
    bar_left_repeats: set = set()
    used_barline_bars: set = set()
    for vf in volta_feats:
        avail = [b for b in interior_bars if b not in used_barline_bars]
        if avail:
            vb = r.choice(avail)
            bar_voltas[vb] = vf
            used_barline_bars.add(vb)
    for bf in barline_feats:
        avail = [b for b in interior_bars if b not in used_barline_bars]
        if avail:
            bb = r.choice(avail)
            if bf == "barline-repeat-left":
                bar_left_repeats.add(bb)
            else:
                bar_right_styles[bb] = bf
            used_barline_bars.add(bb)

    n_chunks = max(1, (bars + 15) // 16)
    chunk_size = max(1, bars // n_chunks)

    bar_harmonies: Dict[int, List[str]] = {b: [] for b in range(bars)}
    bar_pedals: Dict[int, Optional[str]] = {b: None for b in range(bars)}
    bar_octaves: Dict[int, Optional[Tuple[str, str, int]]] = {b: None for b in range(bars)}
    bar_navs: Dict[int, List[str]] = {b: [] for b in range(bars)}
    bar_dyns: Dict[int, Optional[str]] = {b: None for b in range(bars)}
    bar_hairpins: Dict[int, Optional[str]] = {b: None for b in range(bars)}
    bar_rehearsals: Dict[int, Optional[Tuple[str, str]]] = {b: None for b in range(bars)}
    bar_words: Dict[int, Optional[str]] = {b: None for b in range(bars)}
    bar_tempos: Dict[int, Optional[Tuple[str, bool, int, str]]] = {b: None for b in range(bars)}
    bar_fbs: Dict[int, Optional[Tuple[Tuple[Optional[str], str], ...]]] = {b: None for b in range(bars)}
    bar_inst_changes: set = set()
    bar_midbar_clefs: Dict[int, Optional[Tuple[str, int]]] = {b: None for b in range(bars)}
    bar_note_feats: Dict[int, List[str]] = {b: [] for b in range(bars)}
    bar_lyrics: Dict[int, Optional[List[int]]] = {b: None for b in range(bars)}
    bar_extra_voices: Dict[int, int] = {}

    if breve_bar is not None:
        bar_note_feats[breve_bar].append("dur-breve")

    oct_map: Dict[str, Tuple[str, str, int]] = {
        "oct-15ma": ("down", "above", 15),
        "oct-15mb": ("up", "below", 15),
        "oct-8va": ("down", "above", 8),
        "oct-8vb": ("up", "below", 8),
    }
    words_map: Dict[str, str] = {
        "dir-a2": "a 2",
        "dir-div": "div.",
        "dir-unis": "unis.",
    }
    reh_letters = ("A", "B", "C", "D", "E", "F", "G", "H")
    reh_cursor = 0

    for chunk_idx in range(n_chunks):
        c_lo = chunk_idx * chunk_size
        c_hi = bars if chunk_idx == n_chunks - 1 else min(bars, (chunk_idx + 1) * chunk_size)
        c_normal = [b for b in normal_bars if c_lo <= b < c_hi] or normal_bars

        c_harm_bars = [b for b in range(c_lo, c_hi) if b not in mrep_spans and b != multirest_bar] or c_normal
        for h_idx, h_lbl in enumerate(harm_labels):
            bar_harmonies[c_harm_bars[h_idx % len(c_harm_bars)]].append(h_lbl)

        for p_idx, pf in enumerate(pedal_feats):
            bar_pedals[c_normal[(p_idx * 2) % len(c_normal)]] = pf

        for o_idx, of in enumerate(oct_feats):
            bar_octaves[c_normal[(o_idx * 2 + 1) % len(c_normal)]] = oct_map[of]

        for n_idx, nf in enumerate(nav_feats):
            bar_navs[c_normal[(n_idx + 1) % len(c_normal)]].append(nf)

        for d_idx, df in enumerate(dyn_feats):
            bar_dyns[c_normal[(d_idx * 2) % len(c_normal)]] = df

        for hp_idx, hpf in enumerate(hp_feats):
            bar_hairpins[c_normal[(hp_idx * 2 + 1) % len(c_normal)]] = hpf

        for r_idx, rf in enumerate(reh_feats):
            enc = "square" if rf == "reh-square" else "diamond"
            bar_rehearsals[c_normal[(r_idx * 3) % len(c_normal)]] = (
                enc, reh_letters[reh_cursor % len(reh_letters)]
            )
            reh_cursor += 1

        for w_idx, wf in enumerate(word_feats):
            w_txt = words_map.get(wf, r.choice(_DIR_WORDS))
            bar_words[c_normal[(w_idx * 2 + 1) % len(c_normal)]] = w_txt

        if want_tempo and chunk_idx == 0:
            bar_tempos[c_normal[0]] = r.choice(_TEMPO_SPECS)

        if want_fb:
            bar_fbs[c_normal[-1]] = r.choice(_FIGURED_BASS_SPECS)

        if want_inst_change and chunk_idx == 0:
            bar_inst_changes.add(c_normal[len(c_normal) // 2])

        if want_midbar_clef:
            tb = c_normal[len(c_normal) // 2]
            s0_sign, s0_line = CLEF_SPECS[staff_clefs[0]][:2]
            alt_clefs = [c for c in (("G", 2), ("F", 4), ("C", 3), ("C", 4)) if c != (s0_sign, s0_line)]
            bar_midbar_clefs[tb] = r.choice(alt_clefs)

        if want_lyr_v1 or want_lyr_multi:
            tb = c_normal[0]
            if want_lyr_multi:
                if staves == 1 and not use_grand_staff_p0:
                    # 1-staff only: exercise v=4..8 vocab coverage without <extend/> (max > 3)
                    bar_lyrics[tb] = [1] + sorted(r.sample((4, 5, 6, 7, 8), 2))
                else:
                    # Multi-staff / grand staff: cap strictly to 2-3 verses (v=1..3) so lyrics
                    # never overflow vertically into Staff 2
                    bar_lyrics[tb] = [1, 2] if r.random() < 0.5 else [1, 2, 3]
            else:
                bar_lyrics[tb] = [1]

        if want_mv34:
            bar_extra_voices[c_normal[0]] = 4
        elif want_mv2:
            bar_extra_voices[c_normal[0]] = 2

        for nf_idx, nf in enumerate(note_level_feats):
            bar_note_feats[c_normal[nf_idx % len(c_normal)]].append(nf)

    # Assemble MusicXML 3.1 <score-partwise> with rich metadata & <part-group>
    work_title = r.choice(_WORK_TITLES)
    composer = r.choice(_COMPOSERS)
    lyricist = r.choice(_LYRICISTS)
    xml_lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<score-partwise version="3.1">',
        f"  <work><work-title>{_xml_escape(work_title)}</work-title></work>",
        "  <identification>",
        f'    <creator type="composer">{_xml_escape(composer)}</creator>',
        f'    <creator type="lyricist">{_xml_escape(lyricist)}</creator>',
        "  </identification>",
        "  <part-list>",
    ]

    group_feat: Optional[str] = None
    for gf in ("group-brace", "group-bracket", "group-barline"):
        if gf in features:
            group_feat = gf
            break

    if group_feat is not None:
        gsym = {"group-brace": "brace", "group-bracket": "bracket", "group-barline": "line"}[group_feat]
        xml_lines.append(
            f'    <part-group type="start" number="1"><group-symbol>{gsym}</group-symbol></part-group>'
        )

    for s_idx in range(staves):
        pid = f"P{s_idx + 1}"
        clef_id = staff_clefs[s_idx]
        if s_idx in part_transpose:
            pname, pabbr, _, _ = part_transpose[s_idx]
        elif clef_id in ("clef-percussion", "staff-perc-1line", "staff-perc-2line", "staff-perc-3line", "staff-perc-4line"):
            pname, pabbr = "Percussion", "Perc."
        elif clef_id == "staff-guitar-tab":
            pname, pabbr = "Guitar TAB", "Gtr."
        elif clef_id == "staff-lute-tab":
            pname, pabbr = "Lute TAB", "Lute"
        elif clef_id == "staff-bass-tab":
            pname, pabbr = "Bass TAB", "Bass"
        elif clef_id == "staff-tab-2line":
            pname, pabbr = "Folk TAB", "TAB"
        elif s_idx == 0 and use_grand_staff_p0:
            pname, pabbr = "Piano", "Pno."
        else:
            pname, pabbr = f"Part {s_idx + 1}", f"P{s_idx + 1}"
        xml_lines.append(
            f'    <score-part id="{pid}"><part-name>{_xml_escape(pname)}</part-name>'
            f"<part-abbreviation>{_xml_escape(pabbr)}</part-abbreviation></score-part>"
        )

    if group_feat is not None:
        xml_lines.append('    <part-group type="stop" number="1"/>')
    xml_lines.append("  </part-list>")

    slash_center_map: Dict[str, Tuple[str, int]] = {
        "clef-G1": ("B", 4), "clef-G2": ("B", 4), "clef-G3": ("B", 4),
        "clef-G4": ("B", 4), "clef-G5": ("B", 4),
        "clef-G2-8va": ("B", 5), "clef-G2-8vb": ("B", 3), "clef-G2-15ma": ("B", 6),
        "clef-F1": ("D", 3), "clef-F2": ("D", 3), "clef-F3": ("D", 3),
        "clef-F4": ("D", 3), "clef-F5": ("D", 3),
        "clef-F4-8va": ("D", 4), "clef-F4-8vb": ("D", 2),
        "clef-C1": ("C", 4), "clef-C2": ("C", 4), "clef-C3": ("C", 4),
        "clef-C4": ("A", 3), "clef-C5": ("A", 3),
    }

    # Only emit piano pedal on the lowest pitched non-percussion, non-TAB staff
    # (skip pedal completely if all staves are percussion/TAB).
    pitched_staff_indices = [
        i for i, c in enumerate(staff_clefs)
        if c not in TAB_STAFF_FEATURES and not CLEF_SPECS[c][4]
    ]
    pedal_staff_idx: Optional[int] = pitched_staff_indices[-1] if pitched_staff_indices else None

    for s_idx in range(staves):
        pid = f"P{s_idx + 1}"
        clef_id = staff_clefs[s_idx]
        c_sign, c_line, c_oct_chg, base_oct, is_perc = CLEF_SPECS[clef_id]
        perc_display = _PERC_DISPLAY_POS.get(clef_id, ("C", 5))
        tab_kind: Optional[str] = clef_id if clef_id in TAB_STAFF_FEATURES else None
        is_tab = tab_kind is not None
        is_grand = (s_idx == 0 and use_grand_staff_p0)
        slash_step_oct = slash_center_map.get(clef_id, ("B", 4))
        xml_lines.append(f'  <part id="{pid}">')

        cur_beats, cur_bt = beats, beat_type

        for b_idx in range(bars):
            m_num = b_idx + 1
            is_pickup_bar = want_pickup and b_idx == 0
            if is_pickup_bar:
                xml_lines.append(f'    <measure number="{m_num}" implicit="yes">')
            else:
                xml_lines.append(f'    <measure number="{m_num}">')

            # Effective meter for this measure (consistent across ALL parts!)
            target_beats, target_bt = beats, beat_type
            if b_idx == breve_bar and ticks_per_bar < 26880:
                target_beats, target_bt = 4, 2
            elif b_idx == secondary_meter_bar and secondary_meter is not None:
                target_beats, target_bt = secondary_meter
            meter_changed = (b_idx > 0) and ((target_beats, target_bt) != (cur_beats, cur_bt))
            cur_beats, cur_bt = target_beats, target_bt
            bar_total_ticks = DIVISIONS if is_pickup_bar else _bar_ticks(cur_beats, cur_bt)

            # Left barline (volta start or left repeat)
            left_inner: List[str] = []
            if b_idx in bar_left_repeats:
                left_inner.append('<repeat direction="forward"/>')
            if b_idx in bar_voltas:
                v_kind = bar_voltas[b_idx]
                if v_kind == "volta-ranged":
                    left_inner.append('<ending number="1, 2" type="start">1., 2.</ending>')
                else:
                    left_inner.append('<ending number="2" type="start">2.</ending>')
            if left_inner:
                xml_lines.append(f'      <barline location="left">{"".join(left_inner)}</barline>')

            # Build <attributes> block if needed
            attr_parts: List[str] = []
            if b_idx == 0:
                attr_parts.append(f"        <divisions>{DIVISIONS}</divisions>")
                if not is_perc and not is_tab:
                    attr_parts.append(f"        <key><fifths>{key_fifths}</fifths></key>")
                else:
                    attr_parts.append("        <key><fifths>0</fifths></key>")
                attr_parts.append(
                    f"        <time><beats>{cur_beats}</beats><beat-type>{cur_bt}</beat-type></time>"
                )
                if is_grand:
                    attr_parts.append("        <staves>2</staves>")
                    oct_xml = f"<clef-octave-change>{c_oct_chg}</clef-octave-change>" if c_oct_chg != 0 else ""
                    attr_parts.append(
                        f'        <clef number="1"><sign>{c_sign}</sign><line>{c_line}</line>{oct_xml}</clef>'
                    )
                    attr_parts.append('        <clef number="2"><sign>F</sign><line>4</line></clef>')
                else:
                    oct_xml = f"<clef-octave-change>{c_oct_chg}</clef-octave-change>" if c_oct_chg != 0 else ""
                    attr_parts.append(
                        f"        <clef><sign>{c_sign}</sign><line>{c_line}</line>{oct_xml}</clef>"
                    )
                if clef_id == "staff-perc-1line":
                    attr_parts.append("        <staff-details><staff-lines>1</staff-lines></staff-details>")
                elif clef_id == "staff-perc-2line":
                    attr_parts.append("        <staff-details><staff-lines>2</staff-lines></staff-details>")
                elif clef_id == "staff-perc-3line":
                    attr_parts.append("        <staff-details><staff-lines>3</staff-lines></staff-details>")
                elif clef_id == "staff-perc-4line":
                    attr_parts.append("        <staff-details><staff-lines>4</staff-lines></staff-details>")
                elif is_tab:
                    if clef_id == "staff-guitar-tab":
                        t_lines, t_spec = 6, GUITAR_STD_TUNING
                    elif clef_id == "staff-lute-tab":
                        t_lines, t_spec = 6, LUTE_REN_TUNING
                    elif clef_id == "staff-bass-tab":
                        t_lines, t_spec = 4, BASS_4_TUNING
                    else:
                        t_lines, t_spec = 2, TAB_2_TUNING
                    tuning_lines = [
                        "        <staff-details>",
                        f"          <staff-lines>{t_lines}</staff-lines>",
                    ]
                    for t_line, t_step, t_oct in t_spec:
                        tuning_lines.append(
                            f'          <staff-tuning line="{t_line}">'
                            f"<tuning-step>{t_step}</tuning-step>"
                            f"<tuning-octave>{t_oct}</tuning-octave></staff-tuning>"
                        )
                    tuning_lines.append("        </staff-details>")
                    attr_parts.extend(tuning_lines)
                if s_idx in part_transpose:
                    _, _, t_dia, t_chr = part_transpose[s_idx]
                    attr_parts.append(
                        f"        <transpose><diatonic>{t_dia}</diatonic>"
                        f"<chromatic>{t_chr}</chromatic></transpose>"
                    )
            else:
                if meter_changed:
                    attr_parts.append(
                        f"        <time><beats>{cur_beats}</beats><beat-type>{cur_bt}</beat-type></time>"
                    )
                if (
                    s_idx == 0
                    and not is_perc
                    and not is_tab
                    and not is_grand
                    and (b_idx - 1) >= 0
                    and bar_midbar_clefs.get(b_idx - 1) is not None
                ):
                    oct_xml = f"<clef-octave-change>{c_oct_chg}</clef-octave-change>" if c_oct_chg != 0 else ""
                    attr_parts.append(
                        f"        <clef><sign>{c_sign}</sign><line>{c_line}</line>{oct_xml}</clef>"
                    )

            if is_grand and b_idx == staff_hidden_bar:
                attr_parts.append('        <staff-details number="2" print-object="no"/>')

            if b_idx == multirest_bar:
                attr_parts.append(
                    f"        <measure-style><multiple-rest>{multirest_count}</multiple-rest></measure-style>"
                )

            # Sync measure-repeat across ALL staves so bar numbers & system breaks stay aligned
            if b_idx != multirest_bar:
                if b_idx in mrep_spans:
                    mlen = mrep_spans[b_idx]
                    if (b_idx - 1) not in mrep_spans or mrep_spans.get(b_idx - 1) != mlen:
                        attr_parts.append(
                            f'        <measure-style><measure-repeat type="start">{mlen}'
                            f"</measure-repeat></measure-style>"
                        )
                elif b_idx in mrep_stops:
                    attr_parts.append(
                        '        <measure-style><measure-repeat type="stop"/></measure-style>'
                    )

            if s_idx == 0 and b_idx != multirest_bar:
                if b_idx in slash_start_bars and not is_tab:
                    stems_str = "yes" if slash_start_bars[b_idx] else "no"
                    attr_parts.append(
                        f'        <measure-style><slash type="start" use-stems="{stems_str}"/>'
                        f"</measure-style>"
                    )
                elif b_idx in slash_stop_bars and not is_tab:
                    attr_parts.append(
                        '        <measure-style><slash type="stop"/></measure-style>'
                    )

            if attr_parts:
                xml_lines.append("      <attributes>")
                xml_lines.extend(attr_parts)
                xml_lines.append("      </attributes>")

            # Emit measure contents
            if b_idx == multirest_bar:
                if is_grand:
                    xml_lines.extend(_fill_rest_bar(bar_total_ticks, voice=1, staff=1))
                    xml_lines.append(f"      <backup><duration>{bar_total_ticks}</duration></backup>")
                    xml_lines.extend(_fill_rest_bar(bar_total_ticks, voice=2, staff=2))
                else:
                    xml_lines.extend(_fill_rest_bar(bar_total_ticks, voice=1))
            else:
                if s_idx == 0:
                    is_slash = (b_idx in slash_start_bars) and not is_tab
                    slash_stems = slash_start_bars.get(b_idx, True)
                    b_harm = bar_harmonies[b_idx] if not is_perc else None
                    b_ped = bar_pedals[b_idx] if (s_idx == pedal_staff_idx) else None
                    b_oct = bar_octaves[b_idx] if (not is_perc and not is_tab) else None
                    b_nav = bar_navs[b_idx]
                    b_dyn = bar_dyns[b_idx]
                    b_hp = bar_hairpins[b_idx]
                    b_reh = bar_rehearsals[b_idx]
                    b_words = bar_words[b_idx]
                    b_tempo = bar_tempos[b_idx]
                    b_fb = bar_fbs[b_idx]
                    b_ic = b_idx in bar_inst_changes
                    b_midclef = bar_midbar_clefs[b_idx] if (not is_perc and not is_tab and not is_grand) else None
                    b_nfeats = bar_note_feats[b_idx] if not is_tab else None
                    b_lyr = bar_lyrics[b_idx] if (not is_perc and not is_tab) else None
                else:
                    is_slash = False
                    slash_stems = True
                    b_harm = None
                    b_ped = bar_pedals[b_idx] if (s_idx == pedal_staff_idx) else None
                    b_oct = None
                    b_nav = None
                    b_dyn = None
                    b_hp = None
                    b_reh = None
                    b_words = None
                    b_tempo = None
                    b_fb = None
                    b_ic = False
                    b_midclef = None
                    b_nfeats = None
                    b_lyr = None

                xst_1 = 2 if (is_grand and want_xstaff and b_idx == normal_bars[0]) else None
                note_elems = _fill_bar_notes(
                    r,
                    total_ticks=bar_total_ticks,
                    base_oct=base_oct,
                    key_fifths=(0 if (is_perc or is_tab) else key_fifths),
                    is_perc=is_perc,
                    clef_oct_chg=c_oct_chg,
                    perc_display=perc_display,
                    tab_kind=tab_kind,
                    tab_bar_idx=b_idx,
                    slash_mode=is_slash,
                    slash_use_stems=slash_stems,
                    slash_step_oct=slash_step_oct,
                    bar_features=b_nfeats,
                    bar_harmony=b_harm,
                    bar_pedal=b_ped,
                    bar_octave_shift=b_oct,
                    bar_nav=b_nav,
                    bar_dyn=b_dyn,
                    bar_hairpin=b_hp,
                    bar_rehearsal=b_reh,
                    bar_words=b_words,
                    bar_tempo=b_tempo,
                    bar_fb=b_fb,
                    bar_inst_change=b_ic,
                    bar_midbar_clef=b_midclef,
                    bar_lyrics_verses=b_lyr,
                    voice=1,
                    staff=(1 if is_grand else None),
                    xstaff_target=xst_1,
                )
                xml_lines.extend(note_elems)

                # Additional voices on staff 0 when multi-voice is sampled (not on slash/tab/pickup)
                if (
                    s_idx == 0
                    and not is_slash
                    and not is_tab
                    and not is_pickup_bar
                    and not is_grand
                    and b_idx in bar_extra_voices
                    and b_oct is None
                ):
                    n_v = bar_extra_voices[b_idx]
                    for v_idx in range(2, n_v + 1):
                        xml_lines.append(f"      <backup><duration>{bar_total_ticks}</duration></backup>")
                        xml_lines.extend(
                            _fill_simple_voice(
                                r,
                                total_ticks=bar_total_ticks,
                                base_oct=max(2, base_oct - 1),
                                key_fifths=(0 if is_perc else key_fifths),
                                is_perc=is_perc,
                                clef_oct_chg=c_oct_chg,
                                perc_display=perc_display,
                                voice=v_idx,
                            )
                        )

                # Staff 2 of grand staff (with optional cross-staff back to staff 1 -> xstaff-1)
                if is_grand:
                    xml_lines.append(f"      <backup><duration>{bar_total_ticks}</duration></backup>")
                    xst_2 = 1 if (want_xstaff and b_idx == normal_bars[-1]) else None
                    xml_lines.extend(
                        _fill_simple_voice(
                            r,
                            total_ticks=bar_total_ticks,
                            base_oct=3,
                            key_fifths=key_fifths,
                            is_perc=False,
                            voice=2,
                            staff=2,
                            xstaff_target=xst_2,
                            is_rest_only=(b_idx == staff_hidden_bar),
                        )
                    )

            # Right barline
            if b_idx == bars - 1:
                xml_lines.append(
                    '      <barline location="right"><bar-style>light-heavy</bar-style></barline>'
                )
            elif b_idx in bar_voltas:
                v_kind = bar_voltas[b_idx]
                if v_kind == "volta-ranged":
                    xml_lines.append(
                        '      <barline location="right"><bar-style>light-heavy</bar-style>'
                        '<repeat direction="backward"/><ending number="1, 2" type="stop"/></barline>'
                    )
                else:
                    xml_lines.append(
                        '      <barline location="right">'
                        '<ending number="2" type="discontinue"/></barline>'
                    )
            elif b_idx in bar_right_styles:
                rs = bar_right_styles[b_idx]
                if rs == "barline-double":
                    xml_lines.append(
                        '      <barline location="right"><bar-style>light-light</bar-style></barline>'
                    )
                elif rs == "barline-repeat-right":
                    xml_lines.append(
                        '      <barline location="right"><bar-style>light-heavy</bar-style>'
                        '<repeat direction="backward"/></barline>'
                    )
                elif rs == "barline-dotted":
                    xml_lines.append(
                        '      <barline location="right"><bar-style>dotted</bar-style></barline>'
                    )
                elif rs == "barline-dashed":
                    xml_lines.append(
                        '      <barline location="right"><bar-style>dashed</bar-style></barline>'
                    )

            xml_lines.append("    </measure>")
        xml_lines.append("  </part>")

    xml_lines.append("</score-partwise>\n")
    musicxml_str = "\n".join(xml_lines)

    meta: Dict[str, Any] = {
        "generator": "jit_symbol_soup",
        "n_staves": staves,
        "n_bars": bars,
        "length_regime": length_regime,
        "key_fifths": key_fifths,
        "meter": f"{beats}/{beat_type}",
        "clefs": list(staff_clefs),
        "include_jazz_chords": bool(include_jazz_chords),
        "features": list(features),
        "families": {k: list(v) for k, v in by_family.items()},
        "n_features": len(features),
    }
    return musicxml_str, meta


__all__ = [
    "DIVISIONS",
    "JAZZ_CHORDS",
    "RARE_METERS",
    "ALL_METERS",
    "RARE_CLEF_FEATURES",
    "ALL_CLEF_FEATURES",
    "SPECIAL_STAFF_FEATURES",
    "TAB_STAFF_FEATURES",
    "GUITAR_STD_TUNING",
    "LUTE_REN_TUNING",
    "TRANSPOSING_INSTRUMENTS",
    "MICROTONE_FEATURES",
    "ALL_DYNAMICS",
    "ALL_HAIRPINS",
    "FEATURE_FAMILIES",
    "LENGTH_REGIMES",
    "generate_symbol_soup_musicxml",
]

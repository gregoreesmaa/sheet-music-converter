#!/usr/bin/env python3
"""Grammar-valid uniform-coverage ``symbol_soup`` online JIT MusicXML generator for UniOMR iter39+.

Synthesizes 100% grammar-valid MusicXML 3.1 ``<score-partwise>`` scores with exact
measure beat sums (``divisions = 840``, divisible by 2, 3, 4, 5, 6, 7, 8) that
uniformly sample 12-18 distinct starved/0-count musical features per score across
all 11 rare-token families:
  1. Jazz / BigBand ``<harmony>`` chords (26 rich chord symbols with root/kind/bass)
  2. Measure Repeats (``mrep-1``, ``mrep-2``, ``mrep-4``)
  3. Rhythm Slash Notation (``<slash-start>``, ``<slash-stop>``, ``nh-slash``)
  4. Piano Pedal (``pedal-start``, ``pedal-change``, ``pedal-stop``)
  5. Octave Shifts (``15ma``, ``15mb``, ``8va``, ``8vb``)
  6. Navigation & Fermata/Caesura (``Segno``, ``Coda``, ``D.S.``, ``D.C.``, ``Fine``, ``fermata``, ``caesura``)
  7. Rare Dynamics, Articulations, Ornaments & Tuplets (``sffz``, ``rfz``, ``sfp``, ``sfz``,
     ``soft-accent``, ``turn``, ``inverted-turn``, ``mordent``, ``trill-mark`` + ``wavy-line``,
     ``glissando``, ``arpeggiate``, ``tremolo``, tuplets ``3:2``, ``5:4``, ``6:4``, ``7:4``)
  8. Rare Clefs / Keys / Meters / Microtonals (keys ``-7..+7``, rare meters
     ``5/4``, ``7/8``, ``12/8``, ``9/8``, ``11/8``, ``3/8``, ``2/2``, ``6/4``,
     clefs ``C3``, ``C4``, ``G2 8vb``, ``G2 15ma``, ``F4 8va``, ``percussion``,
     quarter-tone accidentals ``quarter-sharp``, ``quarter-flat``,
     ``three-quarters-sharp``, ``three-quarters-flat``)
  9. BigBand / Jazz Quirks (falls/doits/scoops/plops, square/diamond rehearsal marks,
     ``N.C.`` harmony, parenthesized cross/ghost noteheads, open & ranged voltas, ``breath-mark``)
 10. Micro-Engraving & Publisher Quirks (mid-bar courtesy clef changes, dotted/dashed barlines,
     dashed slurs, ``laissez vibrer`` ties, ``Stichnoten`` cue notes, two-note fingered tremolos,
     1/2/3-stroke stem repeat slashes, parenthesized/bracketed courtesy accidentals,
     ``a 2`` / ``div.`` / ``unis.`` directions)
 11. Instrument Coverage (1-line & 3-line percussion staves, 6-line Guitar TAB with standard
     tuning + ``string``/``fret``/``hammer-on``/``pull-off``/``bend``, string bowings
     ``up-bow``/``down-bow`` & ``harmonic``)

Length varies widely across 1 to 3 rendered pages (sparse 4-8 bars, medium 12-24 bars,
dense 32-64 bars) and 1-4 staves, feeding into both printed renderers (Verovio / MuseScore)
and handwritten ``hw-score-sim``.

Strictly CPU-only and deterministic for any seeded ``random.Random``.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import escape as _xml_escape

DIVISIONS: int = 840  # LCM(1, 2, 3, 4, 5, 6, 7, 8) = 840 -> exact integer ticks for 3:2, 5:4, 6:4, 7:4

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
# Family 8: Rare Meters, Keys, Clefs, Microtonals
# ---------------------------------------------------------------------------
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
STANDARD_METERS: Tuple[Tuple[int, int], ...] = (
    (4, 4),
    (3, 4),
    (2, 4),
)
ALL_KEYS: Tuple[int, ...] = tuple(range(-7, 8))
RARE_KEYS: Tuple[int, ...] = (-7, -6, -5, -4, 4, 5, 6, 7)

# (feature_id, sign, line, octave_change, pitch_pool_low_oct, is_perc)
CLEF_SPECS: Dict[str, Tuple[str, int, int, int, bool]] = {
    "clef-G2": ("G", 2, 0, 4, False),
    "clef-F4": ("F", 4, 0, 3, False),
    "clef-C3": ("C", 3, 0, 3, False),
    "clef-C4": ("C", 4, 0, 3, False),
    "clef-G2-8vb": ("G", 2, -1, 3, False),
    "clef-G2-15ma": ("G", 2, 2, 5, False),
    "clef-F4-8va": ("F", 4, 1, 3, False),
    "clef-percussion": ("percussion", 2, 0, 4, True),
    "staff-perc-1line": ("percussion", 2, 0, 4, True),
    "staff-perc-3line": ("percussion", 2, 0, 4, True),
    "staff-guitar-tab": ("TAB", 5, 0, 3, False),
}

SPECIAL_STAFF_FEATURES: Tuple[str, ...] = (
    "staff-perc-1line",
    "staff-perc-3line",
    "staff-guitar-tab",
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

# String number 1 (high E4) .. 6 (low E2) -> open MIDI pitch
_GUITAR_STRING_OPEN_MIDI: Dict[int, int] = {
    1: 64,  # E4
    2: 59,  # B3
    3: 55,  # G3
    4: 50,  # D3
    5: 45,  # A2
    6: 40,  # E2
}
_MIDI_TO_STEP_ALTER: Tuple[Tuple[str, int], ...] = (
    ("C", 0),
    ("C", 1),
    ("D", 0),
    ("D", 1),
    ("E", 0),
    ("F", 0),
    ("F", 1),
    ("G", 0),
    ("G", 1),
    ("A", 0),
    ("A", 1),
    ("B", 0),
)

RARE_CLEF_FEATURES: Tuple[str, ...] = (
    "clef-C3",
    "clef-C4",
    "clef-G2-8vb",
    "clef-G2-15ma",
    "clef-F4-8va",
    "clef-percussion",
)

MICROTONE_FEATURES: Dict[str, Tuple[str, int]] = {
    # feature_id -> (MusicXML <accidental> text, integer <alter> safe for mscz-rs)
    "micro-quarter-sharp": ("quarter-sharp", 0),
    "micro-quarter-flat": ("quarter-flat", 0),
    "micro-three-quarters-sharp": ("three-quarters-sharp", 1),
    "micro-three-quarters-flat": ("three-quarters-flat", -1),
}

# All 11 feature families for uniform coverage sampling
FEATURE_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "jazz_harmony": tuple(f"harm:{c[0]}" for c in JAZZ_CHORDS),
    "measure_repeat": ("mrep-1", "mrep-2", "mrep-4"),
    "rhythm_slash": ("slash-stems-no", "slash-stems-yes"),
    "piano_pedal": ("pedal-start-stop", "pedal-start-change-stop"),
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
    "rare_expr_orn_tuplet": (
        "dyn-sffz",
        "dyn-rfz",
        "dyn-sfp",
        "dyn-sfz",
        "art-soft-accent",
        "orn-turn",
        "orn-inverted-turn",
        "orn-mordent",
        "orn-trill-wavy",
        "glissando",
        "arpeggiate",
        "tremolo",
        "tuplet-3:2",
        "tuplet-5:4",
        "tuplet-6:4",
        "tuplet-7:4",
    ),
    "rare_clef_key_meter_micro": (
        "rare-key",
        "rare-meter",
        *RARE_CLEF_FEATURES,
        *tuple(MICROTONE_FEATURES.keys()),
    ),
    "bigband_jazz_quirks": (
        "jazz-falloff",
        "jazz-doit",
        "jazz-scoop",
        "jazz-plop",
        "reh-square",
        "reh-diamond",
        "harm-nc",
        "nh-ghost-x",
        "volta-ranged",
        "volta-open",
        "breath-mark",
    ),
    "micro_engraving_publisher": (
        "midbar-clef",
        "barline-dotted",
        "barline-dashed",
        "slur-dashed",
        "tie-lv",
        "cue-note",
        "tremolo-2n",
        "tremolo-1",
        "tremolo-2",
        "tremolo-3",
        "acc-paren",
        "acc-bracket",
        "dir-a2",
        "dir-div",
        "dir-unis",
    ),
    "instrument_coverage": (
        "staff-perc-1line",
        "staff-perc-3line",
        "staff-guitar-tab",
        "tech-up-bow",
        "tech-down-bow",
        "tech-harmonic",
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
    """Uniformly sample 12-18 distinct features with guaranteed coverage across all 11 families."""
    # Filter measure_repeat choices that fit cleanly in n_bars
    # A k-bar repeat needs at least k prior bars + k repeat bars + 1 stop bar => 2*k + 1 bars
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

    k = int(target_count) if target_count is not None else rng.randint(12, 18)
    k = max(len(active_families), min(24, k))

    picked: List[str] = []
    picked_set = set()
    by_family: Dict[str, List[str]] = {fam: [] for fam in active_families}

    # Step 1: guarantee at least 1 feature from every active family
    for fam, pool in active_families.items():
        choice = rng.choice(pool)
        picked.append(choice)
        picked_set.add(choice)
        by_family[fam].append(choice)

    # Step 2: uniformly sample remaining features across all families until we hit k
    # (cap measure_repeat to 1 per score on sparse pages so blocks never collide)
    remaining_candidates: List[Tuple[str, str]] = []
    for fam, pool in active_families.items():
        if fam == "measure_repeat" and n_bars < 14:
            continue
        if fam == "rhythm_slash":
            # At most one slash variant needed; extra features are better spent on other tokens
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
        # Keep at most 3 jazz chords in the feature list so other families stay rich
        if fam == "jazz_harmony" and len(by_family["jazz_harmony"]) >= 3:
            continue
        # Keep at most 2 special-staff features so staff assignment stays clean
        if feat in SPECIAL_STAFF_FEATURES and special_staff_count >= 2:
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
    duration: int,
    note_type: str,
    step: str = "C",
    alter: int = 0,
    octave: int = 4,
    is_rest: bool = False,
    is_unpitched: bool = False,
    is_chord: bool = False,
    is_cue: bool = False,
    notehead: Optional[str] = None,
    notehead_parens: bool = False,
    accidental: Optional[str] = None,
    accidental_attrs: Optional[str] = None,
    time_mod: Optional[Tuple[int, int]] = None,
    notations: Optional[List[str]] = None,
    voice: int = 1,
    staff: Optional[int] = None,
    stem: Optional[str] = None,
    dot: bool = False,
) -> str:
    lines: List[str] = ["      <note>"]
    if is_cue:
        lines.append("        <cue/>")
    if is_chord:
        lines.append("        <chord/>")
    if is_rest:
        lines.append("        <rest/>")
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
    lines.append(f"        <duration>{int(duration)}</duration>")
    lines.append(f"        <voice>{int(voice)}</voice>")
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
    if notations:
        lines.append("        <notations>")
        for n_xml in notations:
            lines.append(f"          {n_xml}")
        lines.append("        </notations>")
    lines.append("      </note>")
    return "\n".join(lines)


def _tab_pitch_from_string_fret(string_num: int, fret: int) -> Tuple[str, int, int]:
    """Compute exact (step, alter, octave) for standard 6-string guitar TAB."""
    midi = _GUITAR_STRING_OPEN_MIDI[string_num] + int(fret)
    step, alter = _MIDI_TO_STEP_ALTER[midi % 12]
    octave = (midi // 12) - 1
    return step, alter, octave


def _rand_pitch(
    rng: random.Random,
    base_oct: int,
    key_fifths: int,
    oct_delta: int = 0,
) -> Tuple[str, int, int]:
    """Sample a musically sensible pitch in the staff's clef range."""
    step = rng.choice(_DIATONIC_STEPS)
    oct_v = base_oct + (1 if step in ("C", "D", "E") and rng.random() < 0.35 else 0) + oct_delta
    oct_v = max(1, min(7, oct_v))
    # Apply key signature alteration occasionally, or keep natural
    sharp_order = ("F", "C", "G", "D", "A", "E", "B")
    flat_order = ("B", "E", "A", "D", "G", "C", "F")
    alter = 0
    if key_fifths > 0 and step in sharp_order[:key_fifths]:
        alter = 1
    elif key_fifths < 0 and step in flat_order[: abs(key_fifths)]:
        alter = -1
    return step, alter, oct_v


def _build_tuplet_notes(
    rng: random.Random,
    tuplet_kind: str,
    base_oct: int,
    key_fifths: int,
    is_perc: bool,
    oct_delta: int = 0,
) -> List[str]:
    """Build an exact 1-quarter-beat (840-tick) tuplet group for 3:2, 5:4, 6:4, or 7:4."""
    spec_map = {
        "tuplet-3:2": (3, 2, 280, "eighth"),
        "tuplet-5:4": (5, 4, 168, "16th"),
        "tuplet-6:4": (6, 4, 140, "16th"),
        "tuplet-7:4": (7, 4, 120, "16th"),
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
                    step="C",
                    octave=5,
                    is_unpitched=True,
                    time_mod=(act, norm),
                    notations=notations or None,
                )
            )
        else:
            step, alter, oct_v = _rand_pitch(rng, base_oct, key_fifths, oct_delta=oct_delta)
            out.append(
                _format_note_xml(
                    duration=dur,
                    note_type=ntype,
                    step=step,
                    alter=alter,
                    octave=oct_v,
                    time_mod=(act, norm),
                    notations=notations or None,
                )
            )
    return out


def _fill_bar_notes(
    rng: random.Random,
    *,
    total_ticks: int,
    base_oct: int,
    key_fifths: int,
    is_perc: bool,
    is_tab: bool = False,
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
    bar_rehearsal: Optional[Tuple[str, str]] = None,
    bar_words: Optional[str] = None,
    bar_midbar_clef: Optional[Tuple[str, int]] = None,
) -> List[str]:
    """Generate exact-duration notes + directions + harmonies for one measure."""
    elems: List[str] = []
    feats = list(bar_features or [])

    # Rehearsal mark at start of measure (boxy/diamond BigBand enclosures)
    if bar_rehearsal is not None:
        enc, reh_lbl = bar_rehearsal
        elems.append(
            f'      <direction placement="above"><direction-type>'
            f'<rehearsal enclosure="{enc}">{_xml_escape(reh_lbl)}</rehearsal>'
            f"</direction-type></direction>"
        )

    # Ensemble direction words ("a 2", "div.", "unis.")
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

    # Rare dynamic at start of measure
    if bar_dyn:
        dyn_tag = bar_dyn.replace("dyn-", "")
        elems.append(
            f'      <direction placement="below"><direction-type>'
            f'<dynamics><{dyn_tag}/></dynamics></direction-type></direction>'
        )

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
        # MusicXML octave-shift="down" (8va/15ma) draws written notes 1/2 octaves lower
        # than sounding <pitch>, so shift sounding <pitch> UP by +1/+2 to keep written
        # notes inside the staff; octave-shift="up" (8vb/15mb) shifts sounding <pitch> DOWN.
        oct_steps = 2 if oct_size >= 15 else 1
        oct_delta = oct_steps if oct_dir == "down" else -oct_steps

    # Pedal start
    if bar_pedal in ("pedal-start-stop", "pedal-start-change-stop"):
        elems.append(
            '      <direction placement="below"><direction-type>'
            '<pedal type="start" line="yes"/></direction-type></direction>'
        )

    # Slash-notation bar: fill with clean slash noteheads matching total_ticks
    if slash_mode:
        sl_step, sl_oct = ("B", 4) if is_perc else slash_step_oct
        rem = total_ticks
        while rem > 0:
            if rem >= DIVISIONS:
                dur, ntype = DIVISIONS, "quarter"
            else:
                dur, ntype = DIVISIONS // 2, "eighth"
            elems.append(
                _format_note_xml(
                    duration=dur,
                    note_type=ntype,
                    step=sl_step,
                    octave=sl_oct,
                    is_unpitched=is_perc,
                    notehead="slash",
                    stem=("up" if slash_use_stems else None),
                )
            )
            rem -= dur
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
        return elems

    # 6-line Guitar TAB bar: fill with authentic string/fret + hammer-on/pull-off/bend notes
    if is_tab:
        rem = total_ticks
        # Rotate technique per bar so hammer-on, pull-off, and bend all appear cleanly
        tech_mode = tab_bar_idx % 3  # 0: hammer-on, 1: pull-off, 2: bend
        did_tech = False
        while rem > 0:
            if not did_tech and tech_mode in (0, 1) and rem >= 2 * DIVISIONS:
                s_num = rng.randint(1, 6)
                f_lo = rng.randint(0, 7)
                f_hi = f_lo + rng.choice((2, 3))
                if tech_mode == 0:
                    f1, f2, tag, lbl = f_lo, f_hi, "hammer-on", "H"
                else:
                    f1, f2, tag, lbl = f_hi, f_lo, "pull-off", "P"
                st1, al1, oc1 = _tab_pitch_from_string_fret(s_num, f1)
                st2, al2, oc2 = _tab_pitch_from_string_fret(s_num, f2)
                elems.append(
                    _format_note_xml(
                        duration=DIVISIONS,
                        note_type="quarter",
                        step=st1,
                        alter=al1,
                        octave=oc1,
                        notations=[
                            f"<technical><string>{s_num}</string><fret>{f1}</fret>"
                            f'<{tag} type="start" number="1">{lbl}</{tag}></technical>'
                        ],
                    )
                )
                elems.append(
                    _format_note_xml(
                        duration=DIVISIONS,
                        note_type="quarter",
                        step=st2,
                        alter=al2,
                        octave=oc2,
                        notations=[
                            f"<technical><string>{s_num}</string><fret>{f2}</fret>"
                            f'<{tag} type="stop" number="1"/></technical>'
                        ],
                    )
                )
                rem -= 2 * DIVISIONS
                did_tech = True
                continue

            if rem >= DIVISIONS:
                dur, ntype = DIVISIONS, "quarter"
            else:
                dur, ntype = DIVISIONS // 2, "eighth"
            s_num = rng.randint(1, 6)
            fret = rng.randint(0, 10)
            st, al, oc = _tab_pitch_from_string_fret(s_num, fret)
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
                    duration=dur,
                    note_type=ntype,
                    step=st,
                    alter=al,
                    octave=oc,
                    notations=[tech_xml],
                )
            )
            rem -= dur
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
        return elems

    # Build rhythmic events summing to EXACTLY total_ticks
    rem = total_ticks
    mid_bar_ticks = total_ticks // 2
    pedal_changed = False
    harm_mid_emitted = False
    midbar_clef_emitted = False

    # Pop tuplet if requested and bar has >= 840 ticks
    tuplet_feat: Optional[str] = None
    for f in feats:
        if f.startswith("tuplet-"):
            tuplet_feat = f
            feats.remove(f)
            break

    # Pop glissando if requested and bar has >= 1680 ticks (needs 2 consecutive pitched notes)
    want_gliss = False
    if "glissando" in feats and not is_perc and rem >= 2 * DIVISIONS:
        want_gliss = True
        feats.remove("glissando")

    # Pop arpeggiate if requested and not percussion
    want_arp = False
    if "arpeggiate" in feats and not is_perc and rem >= DIVISIONS:
        want_arp = True
        feats.remove("arpeggiate")

    # Pop trill+wavy-line if requested and bar has >= 1680 ticks
    want_trill_wavy = False
    if "orn-trill-wavy" in feats and not is_perc and rem >= 2 * DIVISIONS:
        want_trill_wavy = True
        feats.remove("orn-trill-wavy")

    # Pop two-note fingered tremolo if requested and bar has >= 1680 ticks
    want_tremolo_2n = False
    if "tremolo-2n" in feats and not is_perc and rem >= 2 * DIVISIONS:
        want_tremolo_2n = True
        feats.remove("tremolo-2n")

    # Pop dashed slur if requested and bar has >= 1680 ticks
    want_slur_dashed = False
    if "slur-dashed" in feats and rem >= 2 * DIVISIONS:
        want_slur_dashed = True
        feats.remove("slur-dashed")

    # Pop microtone accidental if requested and not percussion
    micro_feat: Optional[str] = None
    if not is_perc:
        for f in list(feats):
            if f in MICROTONE_FEATURES:
                micro_feat = f
                feats.remove(f)
                break

    # Remaining single-note decorations (articulations, ornaments, fermata, caesura, tremolo, etc.)
    note_decos: List[str] = list(feats)

    while rem > 0:
        # Mid-bar courtesy clef change (between notes)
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

        # Mid-bar pedal change & optional second harmony chord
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

        # 1. Tuplet group (consumes exactly 840 ticks)
        if tuplet_feat is not None and rem >= DIVISIONS:
            elems.extend(
                _build_tuplet_notes(
                    rng, tuplet_feat, base_oct, key_fifths, is_perc, oct_delta=oct_delta
                )
            )
            rem -= DIVISIONS
            tuplet_feat = None
            continue

        # 2. Glissando pair (consumes 2 quarters = 1680 ticks)
        if want_gliss and rem >= 2 * DIVISIONS:
            s1, a1, o1 = _rand_pitch(rng, base_oct, key_fifths, oct_delta=oct_delta)
            s2, a2, o2 = _rand_pitch(rng, base_oct, key_fifths, oct_delta=oct_delta)
            elems.append(
                _format_note_xml(
                    duration=DIVISIONS,
                    note_type="quarter",
                    step=s1,
                    alter=a1,
                    octave=o1,
                    notations=['<glissando type="start" number="1"/>'],
                )
            )
            elems.append(
                _format_note_xml(
                    duration=DIVISIONS,
                    note_type="quarter",
                    step=s2,
                    alter=a2,
                    octave=o2,
                    notations=['<glissando type="stop" number="1"/>'],
                )
            )
            rem -= 2 * DIVISIONS
            want_gliss = False
            continue

        # 3. Trill + wavy-line span (consumes 2 quarters = 1680 ticks)
        if want_trill_wavy and rem >= 2 * DIVISIONS:
            s1, a1, o1 = _rand_pitch(rng, base_oct, key_fifths, oct_delta=oct_delta)
            s2, a2, o2 = _rand_pitch(rng, base_oct, key_fifths, oct_delta=oct_delta)
            elems.append(
                _format_note_xml(
                    duration=DIVISIONS,
                    note_type="quarter",
                    step=s1,
                    alter=a1,
                    octave=o1,
                    notations=['<ornaments><trill-mark/><wavy-line type="start"/></ornaments>'],
                )
            )
            elems.append(
                _format_note_xml(
                    duration=DIVISIONS,
                    note_type="quarter",
                    step=s2,
                    alter=a2,
                    octave=o2,
                    notations=['<ornaments><wavy-line type="stop"/></ornaments>'],
                )
            )
            rem -= 2 * DIVISIONS
            want_trill_wavy = False
            continue

        # 3b. Two-note fingered tremolo (consumes 2 quarters = 1680 ticks)
        if want_tremolo_2n and rem >= 2 * DIVISIONS:
            s1, a1, o1 = _rand_pitch(rng, base_oct, key_fifths, oct_delta=oct_delta)
            s2, a2, o2 = _rand_pitch(rng, base_oct, key_fifths, oct_delta=oct_delta)
            elems.append(
                _format_note_xml(
                    duration=DIVISIONS,
                    note_type="quarter",
                    step=s1,
                    alter=a1,
                    octave=o1,
                    notations=['<ornaments><tremolo type="start">2</tremolo></ornaments>'],
                )
            )
            elems.append(
                _format_note_xml(
                    duration=DIVISIONS,
                    note_type="quarter",
                    step=s2,
                    alter=a2,
                    octave=o2,
                    notations=['<ornaments><tremolo type="stop">2</tremolo></ornaments>'],
                )
            )
            rem -= 2 * DIVISIONS
            want_tremolo_2n = False
            continue

        # 3c. Dashed slur pair (consumes 2 quarters = 1680 ticks)
        if want_slur_dashed and rem >= 2 * DIVISIONS:
            if is_perc:
                elems.append(
                    _format_note_xml(
                        duration=DIVISIONS,
                        note_type="quarter",
                        step="C",
                        octave=5,
                        is_unpitched=True,
                        notations=['<slur type="start" number="1" line-type="dashed"/>'],
                    )
                )
                elems.append(
                    _format_note_xml(
                        duration=DIVISIONS,
                        note_type="quarter",
                        step="C",
                        octave=5,
                        is_unpitched=True,
                        notations=['<slur type="stop" number="1"/>'],
                    )
                )
            else:
                s1, a1, o1 = _rand_pitch(rng, base_oct, key_fifths, oct_delta=oct_delta)
                s2, a2, o2 = _rand_pitch(rng, base_oct, key_fifths, oct_delta=oct_delta)
                elems.append(
                    _format_note_xml(
                        duration=DIVISIONS,
                        note_type="quarter",
                        step=s1,
                        alter=a1,
                        octave=o1,
                        notations=['<slur type="start" number="1" line-type="dashed"/>'],
                    )
                )
                elems.append(
                    _format_note_xml(
                        duration=DIVISIONS,
                        note_type="quarter",
                        step=s2,
                        alter=a2,
                        octave=o2,
                        notations=['<slur type="stop" number="1"/>'],
                    )
                )
            rem -= 2 * DIVISIONS
            want_slur_dashed = False
            continue

        # 4. Arpeggiated chord (consumes 1 quarter = 840 ticks)
        if want_arp and rem >= DIVISIONS:
            arp_oct = max(1, min(7, base_oct + oct_delta))
            elems.append(
                _format_note_xml(
                    duration=DIVISIONS,
                    note_type="quarter",
                    step="C",
                    alter=0,
                    octave=arp_oct,
                    notations=["<arpeggiate/>"],
                )
            )
            elems.append(
                _format_note_xml(
                    duration=DIVISIONS,
                    note_type="quarter",
                    step="E",
                    alter=0,
                    octave=arp_oct,
                    is_chord=True,
                    notations=["<arpeggiate/>"],
                )
            )
            elems.append(
                _format_note_xml(
                    duration=DIVISIONS,
                    note_type="quarter",
                    step="G",
                    alter=0,
                    octave=arp_oct,
                    is_chord=True,
                    notations=["<arpeggiate/>"],
                )
            )
            rem -= DIVISIONS
            want_arp = False
            continue

        # 5. Standard note (quarter or eighth, or half if no decorations left and rem >= 1680)
        if rem >= 2 * DIVISIONS and not note_decos and micro_feat is None and rng.random() < 0.25:
            dur, ntype = 2 * DIVISIONS, "half"
        elif rem >= DIVISIONS:
            dur, ntype = DIVISIONS, "quarter"
        else:
            dur, ntype = DIVISIONS // 2, "eighth"

        # Attach pending single-note decoration
        notations: List[str] = []
        art_tags: List[str] = []
        orn_tags: List[str] = []
        tech_tags: List[str] = []
        nh_val: Optional[str] = None
        nh_parens = False
        is_cue_note = False
        caut_acc_mode: Optional[str] = None
        if note_decos:
            deco = note_decos.pop(0)
            if deco == "art-soft-accent":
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
            elif deco == "tremolo":
                orn_tags.append('<tremolo type="single">2</tremolo>')
            elif deco == "tremolo-1":
                orn_tags.append('<tremolo type="single">1</tremolo>')
            elif deco == "tremolo-2":
                orn_tags.append('<tremolo type="single">2</tremolo>')
            elif deco == "tremolo-3":
                orn_tags.append('<tremolo type="single">3</tremolo>')
            elif deco == "nh-ghost-x":
                nh_val = "x"
                nh_parens = True
            elif deco == "cue-note":
                is_cue_note = True
            elif deco in ("acc-paren", "acc-bracket"):
                caut_acc_mode = deco
            elif deco == "tech-up-bow":
                tech_tags.append("<up-bow/>")
            elif deco == "tech-down-bow":
                tech_tags.append("<down-bow/>")
            elif deco == "tech-harmonic":
                tech_tags.append("<harmonic/>")
        if art_tags:
            notations.append(f"<articulations>{''.join(art_tags)}</articulations>")
        if orn_tags:
            notations.append(f"<ornaments>{''.join(orn_tags)}</ornaments>")
        if tech_tags:
            notations.append(f"<technical>{''.join(tech_tags)}</technical>")

        if is_perc:
            elems.append(
                _format_note_xml(
                    duration=dur,
                    note_type=ntype,
                    step="C",
                    octave=5,
                    is_unpitched=True,
                    is_cue=is_cue_note,
                    notehead=nh_val,
                    notehead_parens=nh_parens,
                    notations=notations or None,
                )
            )
        else:
            step, alter, oct_v = _rand_pitch(rng, base_oct, key_fifths, oct_delta=oct_delta)
            acc_txt: Optional[str] = None
            acc_attrs: Optional[str] = None
            if micro_feat is not None:
                acc_txt, alter = MICROTONE_FEATURES[micro_feat]
                micro_feat = None
            elif caut_acc_mode is not None:
                acc_txt = {1: "sharp", -1: "flat"}.get(alter, "natural")
                if caut_acc_mode == "acc-paren":
                    acc_attrs = ' cautionary="yes" parentheses="yes"'
                else:
                    acc_attrs = ' cautionary="yes" bracket="yes"'
            elems.append(
                _format_note_xml(
                    duration=dur,
                    note_type=ntype,
                    step=step,
                    alter=alter,
                    octave=oct_v,
                    is_cue=is_cue_note,
                    notehead=nh_val,
                    notehead_parens=nh_parens,
                    accidental=acc_txt,
                    accidental_attrs=acc_attrs,
                    notations=notations or None,
                )
            )
        rem -= dur

    # Close octave-shift and pedal at end of measure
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

    return elems


def generate_symbol_soup_musicxml(
    rng: Union[random.Random, int],
    *,
    n_staves: Optional[int] = None,
    n_bars: Optional[int] = None,
    include_jazz_chords: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """Generate a 100% grammar-valid MusicXML 3.1 ``symbol_soup`` score + metadata.

    Args:
        rng: Seeded ``random.Random`` instance (or integer seed).
        n_staves: Optional number of staves (1-4). Sampled uniformly from 1..4 if None.
        n_bars: Optional number of bars. When None, sampled across sparse (4-8),
            medium (12-24), and dense (32-64) regimes spanning 1-3 rendered pages.
        include_jazz_chords: Whether to include Family 1 Jazz/BigBand ``<harmony>`` chords.

    Returns:
        ``(musicxml_str, meta)`` where ``meta["features"]`` lists every sampled feature
        and ``meta["families"]`` maps family names to sampled feature IDs.
    """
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

    # Resolve key signature (Family 8)
    if "rare-key" in features:
        key_fifths = r.choice(RARE_KEYS)
    else:
        key_fifths = r.choice(ALL_KEYS)

    # Resolve meter (Family 8)
    if "rare-meter" in features:
        beats, beat_type = r.choice(RARE_METERS)
    else:
        beats, beat_type = r.choice(STANDARD_METERS)
    ticks_per_bar = _bar_ticks(beats, beat_type)

    # Resolve per-staff clefs (Family 8 + Family 11 special staves)
    sampled_special_staves = [f for f in features if f in SPECIAL_STAFF_FEATURES]
    sampled_rare_clefs = [f for f in features if f in RARE_CLEF_FEATURES]
    staff_clefs: List[str] = []
    if staves == 1:
        if sampled_special_staves:
            staff_clefs.append(sampled_special_staves[0])
        elif sampled_rare_clefs:
            staff_clefs.append(sampled_rare_clefs[0])
        else:
            staff_clefs.append("clef-G2")
    else:
        # Keep staff 0 pitched when possible; place special staves (TAB / 1-line / 3-line perc) on later staves
        pitched_rare = [c for c in sampled_rare_clefs if c != "clef-percussion"]
        perc_rare = [c for c in sampled_rare_clefs if c == "clef-percussion"]
        staff_clefs.append(pitched_rare.pop(0) if pitched_rare else "clef-G2")
        later_pool = list(sampled_special_staves) + pitched_rare + perc_rare
        for s_idx in range(1, staves):
            if later_pool:
                staff_clefs.append(later_pool.pop(0))
            elif s_idx == 1:
                staff_clefs.append("clef-F4")
            else:
                staff_clefs.append(r.choice(("clef-G2", "clef-F4", "clef-C3", "clef-C4")))

    # Plan measure-repeat block(s) and slash-notation block(s) on non-overlapping bars
    mrep_feats = [f for f in features if f.startswith("mrep-")]
    mrep_spans: Dict[int, int] = {}  # bar_idx (0-based) -> repeat_len (1|2|4)
    mrep_stops: set = set()
    used_special_bars: set = set()

    for mf in mrep_feats:
        mlen = int(mf.split("-")[1])
        # Valid start bar: >= mlen (needs mlen prior bars) and start + mlen < bars (needs stop bar)
        min_start = mlen
        max_start = bars - mlen - 1
        if max_start < min_start:
            continue
        candidates = [
            b
            for b in range(min_start, max_start + 1)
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
    slash_start_bars: Dict[int, bool] = {}  # bar_idx -> use_stems
    slash_stop_bars: set = set()
    if slash_feats:
        use_stems = slash_feats[0] == "slash-stems-yes"
        # Pick a bar with room for a stop bar right after
        candidates = [
            b
            for b in range(0, max(1, bars - 1))
            if b not in used_special_bars and (b + 1) not in used_special_bars
        ]
        if not candidates:
            candidates = [0]
        sb = r.choice(candidates)
        slash_start_bars[sb] = use_stems
        used_special_bars.add(sb)
        if sb + 1 < bars:
            slash_stop_bars.add(sb + 1)
            used_special_bars.add(sb + 1)

    # Collect remaining features to distribute across normal (non-mrep, non-slash) bars
    normal_bars = [b for b in range(bars) if b not in mrep_spans and b not in slash_start_bars]
    if not normal_bars:
        normal_bars = [0]

    harm_labels = [f.split(":", 1)[1] for f in features if f.startswith("harm:")]
    if "harm-nc" in features:
        harm_labels.append("N.C.")
    pedal_feats = [f for f in features if f.startswith("pedal-")]
    oct_feats = [f for f in features if f.startswith("oct-")]
    nav_feats = [f for f in features if f.startswith("nav-")]
    dyn_feats = [f for f in features if f.startswith("dyn-")]
    reh_feats = [f for f in features if f in ("reh-square", "reh-diamond")]
    word_feats = [f for f in features if f in ("dir-a2", "dir-div", "dir-unis")]
    volta_feats = [f for f in features if f in ("volta-ranged", "volta-open")]
    barline_feats = [f for f in features if f in ("barline-dotted", "barline-dashed")]
    want_midbar_clef = "midbar-clef" in features
    note_level_feats = [
        f
        for f in features
        if f in (
            "fermata",
            "caesura",
            "art-soft-accent",
            "orn-turn",
            "orn-inverted-turn",
            "orn-mordent",
            "orn-trill-wavy",
            "glissando",
            "arpeggiate",
            "tremolo",
            "tuplet-3:2",
            "tuplet-5:4",
            "tuplet-6:4",
            "tuplet-7:4",
            "jazz-falloff",
            "jazz-doit",
            "jazz-scoop",
            "jazz-plop",
            "nh-ghost-x",
            "breath-mark",
            "slur-dashed",
            "tie-lv",
            "cue-note",
            "tremolo-2n",
            "tremolo-1",
            "tremolo-2",
            "tremolo-3",
            "acc-paren",
            "acc-bracket",
            "tech-up-bow",
            "tech-down-bow",
            "tech-harmonic",
        )
        or f in MICROTONE_FEATURES
    ]

    # Plan voltas & dotted/dashed interior barlines on non-overlapping interior bars
    interior_bars = [b for b in normal_bars if 0 < b < bars - 1]
    if not interior_bars:
        interior_bars = [b for b in range(0, max(1, bars - 1)) if b not in mrep_spans]
    bar_voltas: Dict[int, str] = {}
    bar_styles: Dict[int, str] = {}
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
            bar_styles[bb] = "dotted" if bf == "barline-dotted" else "dashed"
            used_barline_bars.add(bb)

    # For dense multi-page scores (32-64 bars), replicate feature assignments across
    # ~16-bar page chunks so pages 1, 2, and 3 all receive dense rare-token coverage.
    n_chunks = max(1, (bars + 15) // 16)
    chunk_size = max(1, bars // n_chunks)

    bar_harmonies: Dict[int, List[str]] = {b: [] for b in range(bars)}
    bar_pedals: Dict[int, Optional[str]] = {b: None for b in range(bars)}
    bar_octaves: Dict[int, Optional[Tuple[str, str, int]]] = {b: None for b in range(bars)}
    bar_navs: Dict[int, List[str]] = {b: [] for b in range(bars)}
    bar_dyns: Dict[int, Optional[str]] = {b: None for b in range(bars)}
    bar_rehearsals: Dict[int, Optional[Tuple[str, str]]] = {b: None for b in range(bars)}
    bar_words: Dict[int, Optional[str]] = {b: None for b in range(bars)}
    bar_midbar_clefs: Dict[int, Optional[Tuple[str, int]]] = {b: None for b in range(bars)}
    bar_note_feats: Dict[int, List[str]] = {b: [] for b in range(bars)}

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
        c_normal = [b for b in normal_bars if c_lo <= b < c_hi]
        if not c_normal:
            c_normal = normal_bars

        # Harmonies: place across bars in this chunk (including slash bars!)
        c_harm_bars = [b for b in range(c_lo, c_hi) if b not in mrep_spans] or c_normal
        for h_idx, h_lbl in enumerate(harm_labels):
            tb = c_harm_bars[h_idx % len(c_harm_bars)]
            bar_harmonies[tb].append(h_lbl)
        # On dense chunks, sprinkle a couple extra random chords from JAZZ_CHORDS if enabled
        if include_jazz_chords and chunk_idx > 0 and len(c_harm_bars) >= 4:
            for extra_b in r.sample(c_harm_bars, k=min(3, len(c_harm_bars))):
                if not bar_harmonies[extra_b]:
                    bar_harmonies[extra_b].append(r.choice(JAZZ_CHORDS)[0])

        # Pedals
        for p_idx, pf in enumerate(pedal_feats):
            tb = c_normal[(p_idx * 2) % len(c_normal)]
            bar_pedals[tb] = pf

        # Octave shifts
        for o_idx, of in enumerate(oct_feats):
            tb = c_normal[(o_idx * 2 + 1) % len(c_normal)]
            bar_octaves[tb] = oct_map[of]

        # Navigation markers
        for n_idx, nf in enumerate(nav_feats):
            tb = c_normal[(n_idx + 1) % len(c_normal)]
            bar_navs[tb].append(nf)

        # Rare dynamics
        for d_idx, df in enumerate(dyn_feats):
            tb = c_normal[(d_idx * 2) % len(c_normal)]
            bar_dyns[tb] = df

        # Rehearsal marks (boxy/diamond)
        for r_idx, rf in enumerate(reh_feats):
            tb = c_normal[(r_idx * 3) % len(c_normal)]
            enc = "square" if rf == "reh-square" else "diamond"
            bar_rehearsals[tb] = (enc, reh_letters[reh_cursor % len(reh_letters)])
            reh_cursor += 1

        # Ensemble direction words ("a 2", "div.", "unis.")
        for w_idx, wf in enumerate(word_feats):
            tb = c_normal[(w_idx * 2 + 1) % len(c_normal)]
            bar_words[tb] = words_map[wf]

        # Mid-bar courtesy clef change
        if want_midbar_clef:
            tb = c_normal[len(c_normal) // 2]
            s0_sign, s0_line = CLEF_SPECS[staff_clefs[0]][:2]
            alt_clefs = [c for c in (("G", 2), ("F", 4), ("C", 3), ("C", 4)) if c != (s0_sign, s0_line)]
            bar_midbar_clefs[tb] = r.choice(alt_clefs)

        # Note-level features (tuplets, ornaments, articulations, fermata, caesura, microtones, etc.)
        for nf_idx, nf in enumerate(note_level_feats):
            tb = c_normal[nf_idx % len(c_normal)]
            bar_note_feats[tb].append(nf)

    # Assemble valid MusicXML 3.1 <score-partwise>
    xml_lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<score-partwise version="3.1">',
        "  <work><work-title>Symbol Soup Study</work-title></work>",
        "  <part-list>",
    ]
    for s_idx in range(staves):
        pid = f"P{s_idx + 1}"
        clef_id = staff_clefs[s_idx]
        if clef_id in ("clef-percussion", "staff-perc-1line", "staff-perc-3line"):
            pname = "Percussion"
        elif clef_id == "staff-guitar-tab":
            pname = "Guitar TAB"
        else:
            pname = f"Part {s_idx + 1}"
        xml_lines.append(f'    <score-part id="{pid}"><part-name>{pname}</part-name></score-part>')
    xml_lines.append("  </part-list>")

    slash_center_map: Dict[str, Tuple[str, int]] = {
        "clef-G2": ("B", 4),
        "clef-G2-8vb": ("B", 3),
        "clef-G2-15ma": ("B", 6),
        "clef-F4": ("D", 3),
        "clef-F4-8va": ("D", 4),
        "clef-C3": ("C", 4),
        "clef-C4": ("A", 3),
    }

    for s_idx in range(staves):
        pid = f"P{s_idx + 1}"
        clef_id = staff_clefs[s_idx]
        c_sign, c_line, c_oct_chg, base_oct, is_perc = CLEF_SPECS[clef_id]
        is_tab = clef_id == "staff-guitar-tab"
        slash_step_oct = slash_center_map.get(clef_id, ("B", 4))
        xml_lines.append(f'  <part id="{pid}">')

        for b_idx in range(bars):
            m_num = b_idx + 1
            xml_lines.append(f'    <measure number="{m_num}">')

            # Left barline for volta start
            if b_idx in bar_voltas:
                v_kind = bar_voltas[b_idx]
                if v_kind == "volta-ranged":
                    xml_lines.append(
                        '      <barline location="left">'
                        '<ending number="1, 2" type="start">1., 2.</ending></barline>'
                    )
                else:
                    xml_lines.append(
                        '      <barline location="left">'
                        '<ending number="2" type="start">2.</ending></barline>'
                    )

            # Build <attributes> block if needed
            attr_parts: List[str] = []
            if b_idx == 0:
                attr_parts.append(f"        <divisions>{DIVISIONS}</divisions>")
                if not is_perc and not is_tab:
                    attr_parts.append(f"        <key><fifths>{key_fifths}</fifths></key>")
                else:
                    attr_parts.append("        <key><fifths>0</fifths></key>")
                attr_parts.append(
                    f"        <time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>"
                )
                oct_xml = (
                    f"<clef-octave-change>{c_oct_chg}</clef-octave-change>"
                    if c_oct_chg != 0
                    else ""
                )
                attr_parts.append(
                    f"        <clef><sign>{c_sign}</sign><line>{c_line}</line>{oct_xml}</clef>"
                )
                if clef_id == "staff-perc-1line":
                    attr_parts.append("        <staff-details><staff-lines>1</staff-lines></staff-details>")
                elif clef_id == "staff-perc-3line":
                    attr_parts.append("        <staff-details><staff-lines>3</staff-lines></staff-details>")
                elif is_tab:
                    tuning_lines = [
                        "        <staff-details>",
                        "          <staff-lines>6</staff-lines>",
                    ]
                    for t_line, t_step, t_oct in GUITAR_STD_TUNING:
                        tuning_lines.append(
                            f'          <staff-tuning line="{t_line}">'
                            f"<tuning-step>{t_step}</tuning-step>"
                            f"<tuning-octave>{t_oct}</tuning-octave></staff-tuning>"
                        )
                    tuning_lines.append("        </staff-details>")
                    attr_parts.extend(tuning_lines)
            elif (
                s_idx == 0
                and not is_perc
                and not is_tab
                and (b_idx - 1) >= 0
                and bar_midbar_clefs.get(b_idx - 1) is not None
            ):
                # Restore home clef cleanly on the bar after a mid-bar courtesy clef change
                oct_xml = (
                    f"<clef-octave-change>{c_oct_chg}</clef-octave-change>"
                    if c_oct_chg != 0
                    else ""
                )
                attr_parts.append(
                    f"        <clef><sign>{c_sign}</sign><line>{c_line}</line>{oct_xml}</clef>"
                )

            # Measure-style transitions (only on staff 0 for mrep/slash so multi-staff stays crisp)
            if s_idx == 0:
                if b_idx in mrep_spans:
                    mlen = mrep_spans[b_idx]
                    # Emit start on the first bar of the repeat span
                    if (b_idx - 1) not in mrep_spans or mrep_spans.get(b_idx - 1) != mlen:
                        attr_parts.append(
                            f'        <measure-style><measure-repeat type="start">{mlen}'
                            f"</measure-repeat></measure-style>"
                        )
                elif b_idx in mrep_stops:
                    attr_parts.append(
                        '        <measure-style><measure-repeat type="stop"/></measure-style>'
                    )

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

            # Determine per-staff feature assignments for this bar
            if s_idx == 0:
                is_slash = (b_idx in slash_start_bars) and not is_tab
                slash_stems = slash_start_bars.get(b_idx, True)
                b_harm = bar_harmonies[b_idx] if not is_perc else None
                b_ped = bar_pedals[b_idx] if (staves == 1 and not is_tab) else None
                b_oct = bar_octaves[b_idx] if (not is_perc and not is_tab) else None
                b_nav = bar_navs[b_idx]
                b_dyn = bar_dyns[b_idx]
                b_reh = bar_rehearsals[b_idx]
                b_words = bar_words[b_idx]
                b_midclef = bar_midbar_clefs[b_idx] if (not is_perc and not is_tab) else None
                b_nfeats = bar_note_feats[b_idx] if not is_tab else None
            else:
                is_slash = False
                slash_stems = True
                b_harm = None
                # Put piano pedal on the bottom staff when staves >= 2 and not TAB
                b_ped = bar_pedals[b_idx] if (s_idx == staves - 1 and not is_tab) else None
                b_oct = None
                b_nav = None
                b_dyn = None
                b_reh = None
                b_words = None
                b_midclef = None
                b_nfeats = None

            note_elems = _fill_bar_notes(
                r,
                total_ticks=ticks_per_bar,
                base_oct=base_oct,
                key_fifths=(0 if (is_perc or is_tab) else key_fifths),
                is_perc=is_perc,
                is_tab=is_tab,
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
                bar_rehearsal=b_reh,
                bar_words=b_words,
                bar_midbar_clef=b_midclef,
            )
            xml_lines.extend(note_elems)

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
            elif b_idx in bar_styles:
                xml_lines.append(
                    f'      <barline location="right"><bar-style>{bar_styles[b_idx]}</bar-style></barline>'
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
    "RARE_CLEF_FEATURES",
    "SPECIAL_STAFF_FEATURES",
    "GUITAR_STD_TUNING",
    "MICROTONE_FEATURES",
    "FEATURE_FAMILIES",
    "LENGTH_REGIMES",
    "generate_symbol_soup_musicxml",
]

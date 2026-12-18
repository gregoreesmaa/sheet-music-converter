#!/usr/bin/env python3
"""Grammar-valid uniform-coverage ``symbol_soup`` online JIT MusicXML generator for UniOMR iter39+.

Synthesizes 100% grammar-valid MusicXML 3.1 ``<score-partwise>`` scores with exact
measure beat sums (``divisions = 840``, divisible by 2, 3, 4, 5, 6, 7, 8) that
uniformly sample 10-15 distinct starved/0-count musical features per score across
all 8 rare-token families:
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
}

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

# All 8 feature families for uniform coverage sampling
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
    """Uniformly sample 10-15 distinct features with guaranteed coverage across all 8 families."""
    k = int(target_count) if target_count is not None else rng.randint(10, 15)
    k = max(8, min(20, k))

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
    for fam, feat in remaining_candidates:
        if len(picked) >= k:
            break
        if feat in picked_set:
            continue
        # Keep at most 3 jazz chords in the feature list so other families stay rich
        if fam == "jazz_harmony" and len(by_family["jazz_harmony"]) >= 3:
            continue
        picked.append(feat)
        picked_set.add(feat)
        by_family[fam].append(feat)

    return picked, by_family


def _format_harmony_xml(chord_label: str) -> str:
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
    notehead: Optional[str] = None,
    accidental: Optional[str] = None,
    time_mod: Optional[Tuple[int, int]] = None,
    notations: Optional[List[str]] = None,
    voice: int = 1,
    staff: Optional[int] = None,
    stem: Optional[str] = None,
    dot: bool = False,
) -> str:
    lines: List[str] = ["      <note>"]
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
        lines.append(f"        <accidental>{accidental}</accidental>")
    if time_mod is not None:
        act, norm = time_mod
        lines.append(
            f"        <time-modification><actual-notes>{act}</actual-notes>"
            f"<normal-notes>{norm}</normal-notes></time-modification>"
        )
    if stem:
        lines.append(f"        <stem>{stem}</stem>")
    if notehead:
        lines.append(f"        <notehead>{notehead}</notehead>")
    if staff is not None:
        lines.append(f"        <staff>{int(staff)}</staff>")
    if notations:
        lines.append("        <notations>")
        for n_xml in notations:
            lines.append(f"          {n_xml}")
        lines.append("        </notations>")
    lines.append("      </note>")
    return "\n".join(lines)


def _rand_pitch(rng: random.Random, base_oct: int, key_fifths: int) -> Tuple[str, int, int]:
    """Sample a musically sensible pitch in the staff's clef range."""
    step = rng.choice(_DIATONIC_STEPS)
    oct_v = base_oct + (1 if step in ("C", "D", "E") and rng.random() < 0.35 else 0)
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
            step, alter, oct_v = _rand_pitch(rng, base_oct, key_fifths)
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
    slash_mode: bool = False,
    slash_use_stems: bool = True,
    bar_features: Optional[List[str]] = None,
    bar_harmony: Optional[List[str]] = None,
    bar_pedal: Optional[str] = None,
    bar_octave_shift: Optional[Tuple[str, str, int]] = None,
    bar_nav: Optional[List[str]] = None,
    bar_dyn: Optional[str] = None,
) -> List[str]:
    """Generate exact-duration notes + directions + harmonies for one measure."""
    elems: List[str] = []
    feats = list(bar_features or [])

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
    if bar_octave_shift is not None:
        oct_dir, oct_place, oct_size = bar_octave_shift
        elems.append(
            f'      <direction placement="{oct_place}"><direction-type>'
            f'<octave-shift type="{oct_dir}" size="{oct_size}"/></direction-type></direction>'
        )
        oct_close_size = oct_size

    # Pedal start
    if bar_pedal in ("pedal-start-stop", "pedal-start-change-stop"):
        elems.append(
            '      <direction placement="below"><direction-type>'
            '<pedal type="start" line="yes"/></direction-type></direction>'
        )

    # Slash-notation bar: fill with clean slash noteheads matching total_ticks
    if slash_mode:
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
                    step="B",
                    octave=4,
                    is_unpitched=True,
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

    # Build rhythmic events summing to EXACTLY total_ticks
    rem = total_ticks
    mid_bar_ticks = total_ticks // 2
    pedal_changed = False
    harm_mid_emitted = False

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

    # Pop microtone accidental if requested and not percussion
    micro_feat: Optional[str] = None
    if not is_perc:
        for f in list(feats):
            if f in MICROTONE_FEATURES:
                micro_feat = f
                feats.remove(f)
                break

    # Remaining single-note decorations (articulations, ornaments, fermata, caesura, tremolo)
    note_decos: List[str] = list(feats)

    while rem > 0:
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
            elems.extend(_build_tuplet_notes(rng, tuplet_feat, base_oct, key_fifths, is_perc))
            rem -= DIVISIONS
            tuplet_feat = None
            continue

        # 2. Glissando pair (consumes 2 quarters = 1680 ticks)
        if want_gliss and rem >= 2 * DIVISIONS:
            s1, a1, o1 = _rand_pitch(rng, base_oct, key_fifths)
            s2, a2, o2 = _rand_pitch(rng, base_oct, key_fifths)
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
            s1, a1, o1 = _rand_pitch(rng, base_oct, key_fifths)
            s2, a2, o2 = _rand_pitch(rng, base_oct, key_fifths)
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

        # 4. Arpeggiated chord (consumes 1 quarter = 840 ticks)
        if want_arp and rem >= DIVISIONS:
            elems.append(
                _format_note_xml(
                    duration=DIVISIONS,
                    note_type="quarter",
                    step="C",
                    alter=0,
                    octave=base_oct,
                    notations=["<arpeggiate/>"],
                )
            )
            elems.append(
                _format_note_xml(
                    duration=DIVISIONS,
                    note_type="quarter",
                    step="E",
                    alter=0,
                    octave=base_oct,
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
                    octave=base_oct,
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

        # Attach 1-2 pending single-note decorations
        notations: List[str] = []
        art_tags: List[str] = []
        orn_tags: List[str] = []
        if note_decos:
            deco = note_decos.pop(0)
            if deco == "art-soft-accent":
                art_tags.append("<soft-accent/>")
            elif deco == "caesura":
                art_tags.append("<caesura/>")
            elif deco == "fermata":
                notations.append('<fermata type="upright"/>')
            elif deco == "orn-turn":
                orn_tags.append("<turn/>")
            elif deco == "orn-inverted-turn":
                orn_tags.append("<inverted-turn/>")
            elif deco == "orn-mordent":
                orn_tags.append("<mordent/>")
            elif deco == "tremolo":
                orn_tags.append('<tremolo type="single">2</tremolo>')
        if art_tags:
            notations.append(f"<articulations>{''.join(art_tags)}</articulations>")
        if orn_tags:
            notations.append(f"<ornaments>{''.join(orn_tags)}</ornaments>")

        if is_perc:
            elems.append(
                _format_note_xml(
                    duration=dur,
                    note_type=ntype,
                    step="C",
                    octave=5,
                    is_unpitched=True,
                    notations=notations or None,
                )
            )
        else:
            step, alter, oct_v = _rand_pitch(rng, base_oct, key_fifths)
            acc_txt: Optional[str] = None
            if micro_feat is not None:
                acc_txt, alter = MICROTONE_FEATURES[micro_feat]
                micro_feat = None
            elems.append(
                _format_note_xml(
                    duration=dur,
                    note_type=ntype,
                    step=step,
                    alter=alter,
                    octave=oct_v,
                    accidental=acc_txt,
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

    # Resolve per-staff clefs (Family 8)
    sampled_rare_clefs = [f for f in features if f in RARE_CLEF_FEATURES]
    staff_clefs: List[str] = []
    for s_idx in range(staves):
        if s_idx < len(sampled_rare_clefs):
            staff_clefs.append(sampled_rare_clefs[s_idx])
        elif s_idx == 0:
            staff_clefs.append("clef-G2")
        elif s_idx == 1:
            staff_clefs.append("clef-F4")
        else:
            staff_clefs.append(r.choice(("clef-G2", "clef-F4", "clef-C3", "clef-C4")))
    # Ensure staff 0 is pitched whenever jazz chords or pitched ornaments are present
    # (move percussion clef to a later staff if staves >= 2)
    if staves >= 2 and staff_clefs[0] == "clef-percussion":
        for j in range(1, staves):
            if staff_clefs[j] != "clef-percussion":
                staff_clefs[0], staff_clefs[j] = staff_clefs[j], staff_clefs[0]
                break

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
    pedal_feats = [f for f in features if f.startswith("pedal-")]
    oct_feats = [f for f in features if f.startswith("oct-")]
    nav_feats = [f for f in features if f.startswith("nav-")]
    dyn_feats = [f for f in features if f.startswith("dyn-")]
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
        )
        or f in MICROTONE_FEATURES
    ]

    # For dense multi-page scores (32-64 bars), replicate feature assignments across
    # ~16-bar page chunks so pages 1, 2, and 3 all receive dense rare-token coverage.
    n_chunks = max(1, (bars + 15) // 16)
    chunk_size = max(1, bars // n_chunks)

    bar_harmonies: Dict[int, List[str]] = {b: [] for b in range(bars)}
    bar_pedals: Dict[int, Optional[str]] = {b: None for b in range(bars)}
    bar_octaves: Dict[int, Optional[Tuple[str, str, int]]] = {b: None for b in range(bars)}
    bar_navs: Dict[int, List[str]] = {b: [] for b in range(bars)}
    bar_dyns: Dict[int, Optional[str]] = {b: None for b in range(bars)}
    bar_note_feats: Dict[int, List[str]] = {b: [] for b in range(bars)}

    oct_map: Dict[str, Tuple[str, str, int]] = {
        "oct-15ma": ("down", "above", 15),
        "oct-15mb": ("up", "below", 15),
        "oct-8va": ("down", "above", 8),
        "oct-8vb": ("up", "below", 8),
    }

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

        # Note-level features (tuplets, ornaments, articulations, fermata, caesura, microtones)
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
        pname = "Percussion" if clef_id == "clef-percussion" else f"Part {s_idx + 1}"
        xml_lines.append(f'    <score-part id="{pid}"><part-name>{pname}</part-name></score-part>')
    xml_lines.append("  </part-list>")

    for s_idx in range(staves):
        pid = f"P{s_idx + 1}"
        clef_id = staff_clefs[s_idx]
        c_sign, c_line, c_oct_chg, base_oct, is_perc = CLEF_SPECS[clef_id]
        xml_lines.append(f'  <part id="{pid}">')

        for b_idx in range(bars):
            m_num = b_idx + 1
            xml_lines.append(f'    <measure number="{m_num}">')

            # Build <attributes> block if needed
            attr_parts: List[str] = []
            if b_idx == 0:
                attr_parts.append(f"        <divisions>{DIVISIONS}</divisions>")
                if not is_perc:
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

            # Measure-style transitions (only on staff 0 for mrep/slash so multi-staff stays crisp,
            # or on all staves for mrep so every part is self-consistent)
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

                if b_idx in slash_start_bars:
                    stems_str = "yes" if slash_start_bars[b_idx] else "no"
                    attr_parts.append(
                        f'        <measure-style><slash type="start" use-stems="{stems_str}"/>'
                        f"</measure-style>"
                    )
                elif b_idx in slash_stop_bars:
                    attr_parts.append(
                        '        <measure-style><slash type="stop"/></measure-style>'
                    )

            if attr_parts:
                xml_lines.append("      <attributes>")
                xml_lines.extend(attr_parts)
                xml_lines.append("      </attributes>")

            # Determine per-staff feature assignments for this bar
            if s_idx == 0:
                is_slash = b_idx in slash_start_bars
                slash_stems = slash_start_bars.get(b_idx, True)
                b_harm = bar_harmonies[b_idx] if not is_perc else None
                b_ped = bar_pedals[b_idx] if (staves == 1) else None
                b_oct = bar_octaves[b_idx] if not is_perc else None
                b_nav = bar_navs[b_idx]
                b_dyn = bar_dyns[b_idx]
                b_nfeats = bar_note_feats[b_idx]
            else:
                is_slash = False
                slash_stems = True
                b_harm = None
                # Put piano pedal on the bottom staff when staves >= 2
                b_ped = bar_pedals[b_idx] if (s_idx == staves - 1) else None
                b_oct = None
                b_nav = None
                b_dyn = None
                b_nfeats = None

            note_elems = _fill_bar_notes(
                r,
                total_ticks=ticks_per_bar,
                base_oct=base_oct,
                key_fifths=(0 if is_perc else key_fifths),
                is_perc=is_perc,
                slash_mode=is_slash,
                slash_use_stems=slash_stems,
                bar_features=b_nfeats,
                bar_harmony=b_harm,
                bar_pedal=b_ped,
                bar_octave_shift=b_oct,
                bar_nav=b_nav,
                bar_dyn=b_dyn,
            )
            xml_lines.extend(note_elems)

            if b_idx == bars - 1:
                xml_lines.append(
                    '      <barline location="right"><bar-style>light-heavy</bar-style></barline>'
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
    "MICROTONE_FEATURES",
    "FEATURE_FAMILIES",
    "LENGTH_REGIMES",
    "generate_symbol_soup_musicxml",
]

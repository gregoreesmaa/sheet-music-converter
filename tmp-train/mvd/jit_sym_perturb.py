#!/usr/bin/env python3
"""GT-Coupled Symbolic Perturbation (VARIANCE.md G8) for live MusicXML JIT.

Applies pre-render symbolic MusicXML transforms that preserve valid MusicXML 3.1
semantics so that downstream engraving (Verovio / LilyPond / MuseScore /
hw-score-sim) and canonical ``bekern`` extraction remain 100% GT-coupled:

  1. ``transpose`` (8-12% of live JIT): coherent key-signature (``<key><fifths>``)
     and/or octave transposition updating every pitched ``<pitch>`` (and
     ``<harmony><root>`` when present) while leaving ``<unpitched>`` intact.
  2. ``clef_remap`` (4-6%): G2 <-> C3 / C4 / F4 clef re-mapping with
     octave-appropriate note-range preservation.
  3. ``meter_rebeam`` (4-6%): 4/4 <-> 2/2, 3/4 <-> 6/8, 2/4 <-> 4/8 time-signature
     and beam-grouping updates preserving exact measure rhythmic validity.
  4. ``rhythmic_errata`` (3-6%, <= 8% cap): isolated single-measure literal
     rhythmic errata (``actual_beats != nominal_beats``) without adding sibling
     rests or shifting any downstream ``<measure number="...">`` attribute.
  5. ``atonal_tuplet`` (3-5%, <= 6% cap): isolated 5:4 or 7:4 atonal dense-tuplet
     stress bar injection with valid ``<time-modification>`` + ``<tuplet>`` and
     exact integer ``<divisions>`` scaling.
  6. ``measure_repeat`` (4-6%): detects identical consecutive bars (or clones
     safe ostinato/accompaniment bars) and injects GT-coupled
     ``<measure-style><measure-repeat type="start">1|2|4</measure-repeat></measure-style>``
     with matching ``<measure-repeat type="stop"/>`` (``mrep-1/2/4``).

Emits ``sym_v7 = {"active": bool, "ops": [...], "actual_beats_errata": bool}``.
"""
from __future__ import annotations

import copy
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import xml.etree.ElementTree as ET

# Canonical operation names
OP_TRANSPOSE = "transpose"
OP_CLEF_REMAP = "clef_remap"
OP_METER_REBEAM = "meter_rebeam"
OP_RHYTHMIC_ERRATA = "rhythmic_errata"
OP_ATONAL_TUPLET = "atonal_tuplet"
OP_MEASURE_REPEAT = "measure_repeat"

ALL_SYM_OPS: Tuple[str, ...] = (
    OP_TRANSPOSE,
    OP_CLEF_REMAP,
    OP_METER_REBEAM,
    OP_RHYTHMIC_ERRATA,
    OP_ATONAL_TUPLET,
    OP_MEASURE_REPEAT,
)

# Conditional activation probabilities given active (at p_apply=0.20):
#   transpose       ~10.8%  (target 8-12%)
#   clef_remap      ~5.4%   (target 4-6%)
#   meter_rebeam    ~5.4%   (target 4-6%)
#   rhythmic_errata ~4.7%   (target 3-6%, <= 8% cap)
#   atonal_tuplet   ~4.3%   (target 3-5%, <= 6% cap)
#   measure_repeat  ~5.4%   (target >= 3.5% corpus mrep-1/2/4 boost)
_CONDITIONAL_OP_PROBS: Dict[str, float] = {
    OP_TRANSPOSE: 0.50,
    OP_CLEF_REMAP: 0.25,
    OP_METER_REBEAM: 0.25,
    OP_RHYTHMIC_ERRATA: 0.22,
    OP_ATONAL_TUPLET: 0.20,
    OP_MEASURE_REPEAT: 0.25,
}

# Hard live-stream caps (VARIANCE.md G8)
RHYTHMIC_ERRATA_HARD_CAP: float = 0.08
ATONAL_TUPLET_HARD_CAP: float = 0.06

# Pitch / circle-of-fifths tables
_STEP_TO_SEMI: Dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}
_STEP_TO_FIFTHS: Dict[str, int] = {
    "F": -1,
    "C": 0,
    "G": 1,
    "D": 2,
    "A": 3,
    "E": 4,
    "B": 5,
}
_FIFTHS_TO_STEP: Tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")

_ALTER_TO_ACCIDENTAL: Dict[int, str] = {
    -2: "flat-flat",
    -1: "flat",
    0: "natural",
    1: "sharp",
    2: "double-sharp",
}

# Standard clefs: (sign, line) -> approximate middle-line MIDI pitch
_CLEF_CENTER_MIDI: Dict[Tuple[str, str], int] = {
    ("G", "2"): 71,  # B4
    ("C", "3"): 60,  # C4 (alto)
    ("C", "4"): 57,  # A3 (tenor)
    ("F", "4"): 50,  # D3 (bass)
}

_CLEF_REMAP_TARGETS: Dict[Tuple[str, str], Tuple[Tuple[str, str], ...]] = {
    ("G", "2"): (("C", "3"), ("C", "4"), ("F", "4")),
    ("C", "3"): (("G", "2"), ("C", "4"), ("F", "4")),
    ("C", "4"): (("G", "2"), ("C", "3"), ("F", "4")),
    ("F", "4"): (("C", "4"), ("C", "3"), ("G", "2")),
}

# Meter re-beam swaps: (beats, beat_type) -> (new_beats, new_beat_type, group_eighths)
# All pairs preserve exact total measure duration in eighth notes.
_METER_SWAPS: Dict[Tuple[int, int], Tuple[int, int, int]] = {
    (4, 4): (2, 2, 4),  # 4/4 (8 eighths) -> 2/2 (beam in half-note groups = 4 eighths)
    (2, 2): (4, 4, 2),  # 2/2 (8 eighths) -> 4/4 (beam in quarter-note groups = 2 eighths)
    (3, 4): (6, 8, 3),  # 3/4 (6 eighths) -> 6/8 (beam in dotted-quarter groups = 3 eighths)
    (6, 8): (3, 4, 2),  # 6/8 (6 eighths) -> 3/4 (beam in quarter-note groups = 2 eighths)
    (2, 4): (4, 8, 2),  # 2/4 (4 eighths) -> 4/8 (beam in 2-eighth groups)
    (4, 8): (2, 4, 2),  # 4/8 (4 eighths) -> 2/4 (beam in 2-eighth groups)
}

_BEAMABLE_TYPES = frozenset(("eighth", "16th", "32nd", "64th", "128th"))

_TYPE_TO_QUARTERS: Dict[str, float] = {
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
}

# Errata duration mutations: old_type -> candidate new types (different duration)
_ERRATA_MUTATIONS: Dict[str, Tuple[str, ...]] = {
    "whole": ("half", "quarter"),
    "half": ("quarter", "eighth"),
    "quarter": ("eighth", "half"),
    "eighth": ("quarter", "16th"),
    "16th": ("eighth", "quarter"),
}

# Key-signature diatonic default alters for fifths in [-7, +7]
_SHARP_ORDER: Tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER: Tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _ns_prefix(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[0] + "}"
    return ""


def _find_child(el: ET.Element, name: str) -> Optional[ET.Element]:
    for ch in el:
        if _local_tag(ch.tag) == name:
            return ch
    return None


def _find_children(el: ET.Element, name: str) -> List[ET.Element]:
    return [ch for ch in el if _local_tag(ch.tag) == name]


def _child_text(el: ET.Element, name: str, default: str = "") -> str:
    ch = _find_child(el, name)
    if ch is not None and ch.text is not None:
        return ch.text.strip()
    return default


def _set_or_create_child(parent: ET.Element, name: str, text: str, ns: str = "") -> ET.Element:
    ch = _find_child(parent, name)
    if ch is None:
        ch = ET.SubElement(parent, f"{ns}{name}")
    ch.text = text
    return ch


def _key_default_alters(fifths: int) -> Dict[str, int]:
    alters = {s: 0 for s in _STEP_TO_SEMI}
    if fifths > 0:
        for s in _SHARP_ORDER[: min(7, fifths)]:
            alters[s] = 1
    elif fifths < 0:
        for s in _FLAT_ORDER[: min(7, -fifths)]:
            alters[s] = -1
    return alters


def _decode_xml(xml_bytes_or_str: Union[bytes, str]) -> str:
    if isinstance(xml_bytes_or_str, bytes):
        try:
            return xml_bytes_or_str.decode("utf-8")
        except UnicodeDecodeError:
            return xml_bytes_or_str.decode("latin-1")
    return str(xml_bytes_or_str)


def _transpose_pitch_step_alter_octave(
    step: str,
    alter: int,
    octave: int,
    delta_fifths: int,
    delta_semitones: int,
    octave_shift: int,
) -> Tuple[str, int, int]:
    """Coherently transpose (step, alter, octave) along the line of fifths + octave."""
    old_midi = (octave + 1) * 12 + _STEP_TO_SEMI[step] + alter
    new_midi = old_midi + delta_semitones + 12 * octave_shift
    while new_midi < 24:
        new_midi += 12
    while new_midi > 108:
        new_midi -= 12

    old_tpc = _STEP_TO_FIFTHS[step] + 7 * alter
    new_tpc = old_tpc + delta_fifths
    new_alter = (new_tpc + 1) // 7
    while new_alter > 1:
        new_tpc -= 12
        new_alter = (new_tpc + 1) // 7
    while new_alter < -1:
        new_tpc += 12
        new_alter = (new_tpc + 1) // 7

    new_step = _FIFTHS_TO_STEP[(new_tpc + 1) % 7]
    new_octave = (new_midi - _STEP_TO_SEMI[new_step] - new_alter) // 12 - 1
    return new_step, new_alter, new_octave


def _apply_transpose(root: ET.Element, rng: random.Random) -> bool:
    """Apply coherent key-signature and/or octave transposition across the score."""
    ns = _ns_prefix(root.tag)
    existing_fifths: List[int] = []
    for el in root.iter():
        if _local_tag(el.tag) == "key":
            f_txt = _child_text(el, "fifths")
            if f_txt:
                try:
                    existing_fifths.append(int(f_txt))
                except ValueError:
                    pass

    pitched_notes: List[Tuple[ET.Element, ET.Element]] = []
    midis: List[int] = []
    for note in root.iter():
        if _local_tag(note.tag) != "note":
            continue
        pitch = _find_child(note, "pitch")
        if pitch is None:
            continue
        step = _child_text(pitch, "step")
        oct_txt = _child_text(pitch, "octave")
        if step not in _STEP_TO_SEMI or not oct_txt:
            continue
        try:
            oct_val = int(oct_txt)
            alt_val = int(float(_child_text(pitch, "alter", "0") or "0"))
        except ValueError:
            continue
        pitched_notes.append((note, pitch))
        midis.append((oct_val + 1) * 12 + _STEP_TO_SEMI[step] + alt_val)

    if not pitched_notes:
        return False

    # Choose between key transposition (~75%) and pure octave shift (~25%)
    valid_df = [
        df
        for df in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)
        if all(-7 <= (f + df) <= 7 for f in (existing_fifths or [0]))
    ]
    mean_midi = sum(midis) / len(midis)
    valid_oct_shifts: List[int] = []
    if mean_midi - 12 >= 36:
        valid_oct_shifts.append(-1)
    if mean_midi + 12 <= 88:
        valid_oct_shifts.append(1)

    do_key = bool(valid_df) and (rng.random() < 0.75 or not valid_oct_shifts)
    if do_key:
        delta_fifths = rng.choice(valid_df)
        # Minimal semitone shift congruent to 7*df (mod 12) in [-5, +6]
        ds = (delta_fifths * 7) % 12
        if ds > 6:
            ds -= 12
        octave_shift = 0
    elif valid_oct_shifts:
        delta_fifths = 0
        ds = 0
        octave_shift = rng.choice(valid_oct_shifts)
    else:
        return False

    # 1. Update all <key><fifths>
    if delta_fifths != 0:
        for el in root.iter():
            if _local_tag(el.tag) == "key":
                f_el = _find_child(el, "fifths")
                if f_el is not None and f_el.text is not None:
                    try:
                        old_f = int(f_el.text.strip())
                        f_el.text = str(max(-7, min(7, old_f + delta_fifths)))
                    except ValueError:
                        pass

    # 2. Update every pitched <note> (and refresh/remove <accidental> coherently)
    for part in _find_children(root, "part"):
        cur_fifths = existing_fifths[0] + delta_fifths if existing_fifths else delta_fifths
        key_alters = _key_default_alters(cur_fifths)
        for measure in _find_children(part, "measure"):
            attrs = _find_child(measure, "attributes")
            if attrs is not None:
                key_el = _find_child(attrs, "key")
                if key_el is not None:
                    f_txt = _child_text(key_el, "fifths")
                    if f_txt:
                        try:
                            cur_fifths = int(f_txt)
                            key_alters = _key_default_alters(cur_fifths)
                        except ValueError:
                            pass
            for note in _find_children(measure, "note"):
                pitch = _find_child(note, "pitch")
                if pitch is None:
                    continue
                step = _child_text(pitch, "step")
                oct_txt = _child_text(pitch, "octave")
                if step not in _STEP_TO_SEMI or not oct_txt:
                    continue
                try:
                    oct_val = int(oct_txt)
                    alt_val = int(float(_child_text(pitch, "alter", "0") or "0"))
                except ValueError:
                    continue
                new_step, new_alter, new_oct = _transpose_pitch_step_alter_octave(
                    step, alt_val, oct_val, delta_fifths, ds, octave_shift
                )
                _set_or_create_child(pitch, "step", new_step, ns=ns)
                alt_el = _find_child(pitch, "alter")
                if new_alter != 0:
                    if alt_el is None:
                        # Insert <alter> immediately after <step> (MusicXML XSD order)
                        alt_el = ET.Element(f"{ns}alter")
                        alt_el.text = str(new_alter)
                        step_idx = next(
                            (i for i, c in enumerate(pitch) if _local_tag(c.tag) == "step"),
                            0,
                        )
                        pitch.insert(step_idx + 1, alt_el)
                    else:
                        alt_el.text = str(new_alter)
                elif alt_el is not None:
                    pitch.remove(alt_el)
                _set_or_create_child(pitch, "octave", str(new_oct), ns=ns)

                # Keep <accidental> consistent with new pitch & key signature
                acc_el = _find_child(note, "accidental")
                if acc_el is not None:
                    if new_alter == key_alters.get(new_step, 0):
                        note.remove(acc_el)
                    elif new_alter in _ALTER_TO_ACCIDENTAL:
                        acc_el.text = _ALTER_TO_ACCIDENTAL[new_alter]

            # Update <harmony><root> if present
            if delta_fifths != 0:
                for harm in _find_children(measure, "harmony"):
                    root_el = _find_child(harm, "root")
                    if root_el is None:
                        continue
                    r_step = _child_text(root_el, "root-step")
                    if r_step not in _STEP_TO_SEMI:
                        continue
                    try:
                        r_alt = int(float(_child_text(root_el, "root-alter", "0") or "0"))
                    except ValueError:
                        r_alt = 0
                    ns_step, ns_alt, _ = _transpose_pitch_step_alter_octave(
                        r_step, r_alt, 4, delta_fifths, ds, 0
                    )
                    _set_or_create_child(root_el, "root-step", ns_step, ns=ns)
                    ra_el = _find_child(root_el, "root-alter")
                    if ns_alt != 0:
                        _set_or_create_child(root_el, "root-alter", str(ns_alt), ns=ns)
                    elif ra_el is not None:
                        root_el.remove(ra_el)

    return True


def _apply_clef_remap(root: ET.Element, rng: random.Random) -> bool:
    """Re-map a staff's clef (e.g. G2 <-> C3/C4/F4) with octave-appropriate note range."""
    candidates: List[Tuple[ET.Element, str, Tuple[str, str], List[ET.Element]]] = []

    for part in _find_children(root, "part"):
        # Find initial clefs per staff number
        staff_clefs: Dict[str, Tuple[Tuple[str, str], List[ET.Element]]] = {}
        for measure in _find_children(part, "measure"):
            attrs = _find_child(measure, "attributes")
            if attrs is None:
                continue
            for clef in _find_children(attrs, "clef"):
                sign = _child_text(clef, "sign")
                line = _child_text(clef, "line")
                st_num = clef.attrib.get("number", "1")
                key = (sign, line)
                if key not in _CLEF_REMAP_TARGETS:
                    continue
                if st_num not in staff_clefs:
                    staff_clefs[st_num] = (key, [clef])
                elif staff_clefs[st_num][0] == key:
                    staff_clefs[st_num][1].append(clef)
        for st_num, (old_clef, clef_els) in staff_clefs.items():
            candidates.append((part, st_num, old_clef, clef_els))

    if not candidates:
        return False

    part, st_num, old_clef, clef_els = rng.choice(candidates)
    new_clef = rng.choice(_CLEF_REMAP_TARGETS[old_clef])
    target_center = _CLEF_CENTER_MIDI[new_clef]

    # Collect pitched notes on this staff
    staff_pitches: List[Tuple[ET.Element, int]] = []
    for measure in _find_children(part, "measure"):
        for note in _find_children(measure, "note"):
            note_staff = _child_text(note, "staff", "1") or "1"
            if note_staff != st_num:
                continue
            pitch = _find_child(note, "pitch")
            if pitch is None:
                continue
            step = _child_text(pitch, "step")
            oct_txt = _child_text(pitch, "octave")
            if step not in _STEP_TO_SEMI or not oct_txt:
                continue
            try:
                oct_val = int(oct_txt)
                alt_val = int(float(_child_text(pitch, "alter", "0") or "0"))
            except ValueError:
                continue
            midi = (oct_val + 1) * 12 + _STEP_TO_SEMI[step] + alt_val
            staff_pitches.append((pitch, midi))

    # Choose octave shift preserving clef-appropriate range
    octave_shift = 0
    if staff_pitches:
        mean_midi = sum(m for _, m in staff_pitches) / len(staff_pitches)
        min_midi = min(m for _, m in staff_pitches)
        max_midi = max(m for _, m in staff_pitches)
        best_shift = 0
        best_dist = abs(mean_midi - target_center)
        for sh in (-2, -1, 0, 1, 2):
            if min_midi + 12 * sh < 28 or max_midi + 12 * sh > 98:
                continue
            d = abs((mean_midi + 12 * sh) - target_center)
            if d < best_dist:
                best_dist = d
                best_shift = sh
        octave_shift = best_shift

    # Apply clef change
    ns = _ns_prefix(root.tag)
    for clef_el in clef_els:
        _set_or_create_child(clef_el, "sign", new_clef[0], ns=ns)
        _set_or_create_child(clef_el, "line", new_clef[1], ns=ns)
        oct_chg = _find_child(clef_el, "clef-octave-change")
        if oct_chg is not None:
            clef_el.remove(oct_chg)

    # Apply octave shift to notes on this staff
    if octave_shift != 0:
        for pitch, _ in staff_pitches:
            oct_el = _find_child(pitch, "octave")
            if oct_el is not None and oct_el.text is not None:
                try:
                    oct_el.text = str(int(oct_el.text.strip()) + octave_shift)
                except ValueError:
                    pass

    return True


def _rebeam_measure_notes(
    measure: ET.Element,
    divisions: int,
    group_eighths: int,
    ns: str,
) -> None:
    """Re-group primary `<beam number="1">` spans according to `group_eighths`."""
    group_ticks = max(1, (divisions * group_eighths) // 2)
    # Track per-(voice, staff) note runs with their onset ticks
    voice_events: Dict[Tuple[str, str], List[Tuple[int, ET.Element, bool]]] = {}
    cursor = 0
    last_onset = 0

    for child in list(measure):
        tag = _local_tag(child.tag)
        if tag == "backup":
            dur = int(_child_text(child, "duration", "0") or "0")
            cursor = max(0, cursor - dur)
            continue
        if tag == "forward":
            dur = int(_child_text(child, "duration", "0") or "0")
            cursor += dur
            continue
        if tag != "note":
            continue

        is_grace = _find_child(child, "grace") is not None
        is_chord = _find_child(child, "chord") is not None
        is_rest = _find_child(child, "rest") is not None
        dur = 0 if is_grace else int(_child_text(child, "duration", "0") or "0")
        onset = last_onset if is_chord else cursor
        if not is_chord and not is_grace:
            last_onset = cursor
            cursor += dur

        if is_grace or is_chord:
            continue

        voice = _child_text(child, "voice", "1") or "1"
        staff = _child_text(child, "staff", "1") or "1"
        ntype = _child_text(child, "type", "")
        beamable = (not is_rest) and (ntype in _BEAMABLE_TYPES)
        voice_events.setdefault((voice, staff), []).append((onset, child, beamable))

    for events in voice_events.values():
        # Strip existing level-1 beams on beamable notes before re-beaming
        runs: List[List[ET.Element]] = []
        cur_run: List[ET.Element] = []
        cur_group: Optional[int] = None

        for onset, note_el, beamable in events:
            for b in list(_find_children(note_el, "beam")):
                if b.attrib.get("number", "1") == "1":
                    note_el.remove(b)
            if not beamable:
                if len(cur_run) >= 2:
                    runs.append(cur_run)
                cur_run = []
                cur_group = None
                continue
            grp = onset // group_ticks
            if cur_group is None or grp == cur_group:
                cur_run.append(note_el)
                cur_group = grp
            else:
                if len(cur_run) >= 2:
                    runs.append(cur_run)
                cur_run = [note_el]
                cur_group = grp

        if len(cur_run) >= 2:
            runs.append(cur_run)

        for run in runs:
            for idx, note_el in enumerate(run):
                b_el = ET.Element(f"{ns}beam", {"number": "1"})
                if idx == 0:
                    b_el.text = "begin"
                elif idx == len(run) - 1:
                    b_el.text = "end"
                else:
                    b_el.text = "continue"
                # Insert before <notations> or <lyric> if present
                ins_idx = len(note_el)
                for ci, ch in enumerate(note_el):
                    if _local_tag(ch.tag) in ("notations", "lyric"):
                        ins_idx = ci
                        break
                note_el.insert(ins_idx, b_el)


def _apply_meter_rebeam(root: ET.Element, rng: random.Random) -> bool:
    """Swap compatible time signatures (4/4<->2/2, 3/4<->6/8, 2/4<->4/8) and re-beam."""
    ns = _ns_prefix(root.tag)
    # Check if the score has a swappable time signature
    swapped_any = False

    for part in _find_children(root, "part"):
        divisions = 1
        active_group_eighths: Optional[int] = None
        for measure in _find_children(part, "measure"):
            attrs = _find_child(measure, "attributes")
            if attrs is not None:
                div_txt = _child_text(attrs, "divisions")
                if div_txt:
                    try:
                        divisions = max(1, int(div_txt))
                    except ValueError:
                        pass
                time_el = _find_child(attrs, "time")
                if time_el is not None:
                    b_txt = _child_text(time_el, "beats")
                    bt_txt = _child_text(time_el, "beat-type")
                    try:
                        sig = (int(b_txt), int(bt_txt))
                    except ValueError:
                        sig = (0, 0)
                    if sig in _METER_SWAPS:
                        nb, nbt, grp_8 = _METER_SWAPS[sig]
                        _set_or_create_child(time_el, "beats", str(nb), ns=ns)
                        _set_or_create_child(time_el, "beat-type", str(nbt), ns=ns)
                        if "symbol" in time_el.attrib:
                            del time_el.attrib["symbol"]
                        active_group_eighths = grp_8
                        swapped_any = True
                    else:
                        active_group_eighths = None
            if active_group_eighths is not None:
                _rebeam_measure_notes(measure, divisions, active_group_eighths, ns)

    return swapped_any


def _apply_rhythmic_errata(
    root: ET.Element,
    rng: random.Random,
    exclude_measures: Optional[Set[int]] = None,
) -> Tuple[bool, Optional[int]]:
    """Mutate one note's duration in a single isolated measure (actual_beats != nominal_beats).

    STRICT INVARIANTS:
      - NEVER inserts sibling rests into any voice/staff/part.
      - NEVER alters or shifts any `<measure number="...">` attribute.
    """
    excluded = exclude_measures or set()
    parts = _find_children(root, "part")
    if not parts:
        return False, None

    # Gather candidate (part_idx, meas_idx, note_el, divisions, old_type)
    candidates: List[Tuple[int, ET.Element, int, str]] = []
    for p_idx, part in enumerate(parts):
        divisions = 1
        measures = _find_children(part, "measure")
        for m_idx, measure in enumerate(measures):
            attrs = _find_child(measure, "attributes")
            if attrs is not None:
                div_txt = _child_text(attrs, "divisions")
                if div_txt:
                    try:
                        divisions = max(1, int(div_txt))
                    except ValueError:
                        pass
            if m_idx in excluded:
                continue
            # Prefer interior measures when score has >= 3 measures
            if len(measures) >= 3 and m_idx == 0:
                continue
            for note in _find_children(measure, "note"):
                if _find_child(note, "rest") is not None:
                    continue
                if _find_child(note, "grace") is not None:
                    continue
                if _find_child(note, "chord") is not None:
                    continue
                if _find_child(note, "time-modification") is not None:
                    continue
                ntype = _child_text(note, "type", "")
                if ntype not in _ERRATA_MUTATIONS:
                    continue
                dur_el = _find_child(note, "duration")
                if dur_el is None:
                    continue
                candidates.append((m_idx, note, divisions, ntype))

    if not candidates:
        return False, None

    m_idx, note_el, divisions, old_type = rng.choice(candidates)
    new_type = rng.choice(_ERRATA_MUTATIONS[old_type])
    new_dur = max(1, int(round(divisions * _TYPE_TO_QUARTERS[new_type])))
    old_dur = int(_child_text(note_el, "duration", "0") or "0")
    if new_dur == old_dur:
        new_dur = max(1, old_dur + 1)

    ns = _ns_prefix(root.tag)
    _set_or_create_child(note_el, "duration", str(new_dur), ns=ns)
    _set_or_create_child(note_el, "type", new_type, ns=ns)
    for dot in list(_find_children(note_el, "dot")):
        note_el.remove(dot)
    if new_type not in _BEAMABLE_TYPES:
        for b in list(_find_children(note_el, "beam")):
            note_el.remove(b)

    return True, m_idx


def _scale_part_divisions(part: ET.Element, factor: int) -> None:
    """Losslessly scale `<divisions>` and all `<duration>` elements in a part by `factor`."""
    if factor <= 1:
        return
    for el in part.iter():
        tag = _local_tag(el.tag)
        if tag in ("divisions", "duration") and el.text is not None:
            try:
                el.text = str(int(el.text.strip()) * factor)
            except ValueError:
                pass


def _apply_atonal_tuplet(
    root: ET.Element,
    rng: random.Random,
    exclude_measures: Optional[Set[int]] = None,
) -> Tuple[bool, Optional[int]]:
    """Inject a valid 5:4 or 7:4 atonal dense-tuplet stress bar into one isolated measure."""
    excluded = exclude_measures or set()
    ns = _ns_prefix(root.tag)
    parts = _find_children(root, "part")
    if not parts:
        return False, None

    actual_notes = rng.choice((5, 7))
    normal_notes = 4

    # Find a single replaceable non-chord, non-grace, non-tuplet quarter or half note
    candidates: List[Tuple[ET.Element, ET.Element, int, ET.Element, int, str]] = []
    for part in parts:
        divisions = 1
        measures = _find_children(part, "measure")
        for m_idx, measure in enumerate(measures):
            attrs = _find_child(measure, "attributes")
            if attrs is not None:
                div_txt = _child_text(attrs, "divisions")
                if div_txt:
                    try:
                        divisions = max(1, int(div_txt))
                    except ValueError:
                        pass
            if m_idx in excluded:
                continue
            for note in _find_children(measure, "note"):
                if _find_child(note, "grace") is not None:
                    continue
                if _find_child(note, "chord") is not None:
                    continue
                if _find_child(note, "time-modification") is not None:
                    continue
                if _find_child(note, "dot") is not None:
                    continue
                ntype = _child_text(note, "type", "")
                if ntype not in ("quarter", "half"):
                    continue
                dur_txt = _child_text(note, "duration", "")
                try:
                    dur_val = int(dur_txt)
                except ValueError:
                    continue
                expected = divisions if ntype == "quarter" else 2 * divisions
                if dur_val != expected:
                    continue
                candidates.append((part, measure, m_idx, note, divisions, ntype))

    if not candidates:
        return False, None

    part, measure, m_idx, target_note, divisions, target_type = rng.choice(candidates)

    # Scale part divisions so target_dur is an exact multiple of actual_notes
    scale_factor = actual_notes // math.gcd(divisions, actual_notes)
    _scale_part_divisions(part, scale_factor)
    new_divisions = divisions * scale_factor
    span_dur = new_divisions if target_type == "quarter" else 2 * new_divisions
    per_note_dur = span_dur // actual_notes
    tuplet_note_type = "16th" if target_type == "quarter" else "eighth"

    voice = _child_text(target_note, "voice", "1") or "1"
    staff_el = _find_child(target_note, "staff")
    staff_txt = staff_el.text.strip() if (staff_el is not None and staff_el.text) else None

    # Anchor octave near existing pitch if pitched, else octave 4
    base_midi = 64
    p_el = _find_child(target_note, "pitch")
    if p_el is not None:
        st = _child_text(p_el, "step")
        ot = _child_text(p_el, "octave")
        if st in _STEP_TO_SEMI and ot:
            try:
                base_midi = (int(ot) + 1) * 12 + _STEP_TO_SEMI[st]
            except ValueError:
                pass

    # Build N atonal tuplet notes with chromatic intervals
    chromatic_offsets = [rng.randint(-7, 7) for _ in range(actual_notes)]
    # Ensure non-trivial atonal contour (at least 3 distinct pitch classes)
    if len(set(chromatic_offsets)) < 3:
        chromatic_offsets = [(i * 3 - 5) for i in range(actual_notes)]

    tuplet_notes: List[ET.Element] = []
    # Map pitch class -> (step, alter) with varied sharp/flat spellings for atonal density
    pc_spellings: Tuple[Tuple[str, int], ...] = (
        ("C", 0),
        ("C", 1),
        ("D", 0),
        ("E", -1),
        ("E", 0),
        ("F", 0),
        ("F", 1),
        ("G", 0),
        ("A", -1),
        ("A", 0),
        ("B", -1),
        ("B", 0),
    )

    for idx, off in enumerate(chromatic_offsets):
        midi = max(36, min(92, base_midi + off))
        step, alter = pc_spellings[midi % 12]
        octave = (midi - _STEP_TO_SEMI[step] - alter) // 12 - 1

        n_el = ET.Element(f"{ns}note")
        pitch = ET.SubElement(n_el, f"{ns}pitch")
        ET.SubElement(pitch, f"{ns}step").text = step
        if alter != 0:
            ET.SubElement(pitch, f"{ns}alter").text = str(alter)
        ET.SubElement(pitch, f"{ns}octave").text = str(octave)

        ET.SubElement(n_el, f"{ns}duration").text = str(per_note_dur)
        ET.SubElement(n_el, f"{ns}voice").text = voice
        ET.SubElement(n_el, f"{ns}type").text = tuplet_note_type

        tm = ET.SubElement(n_el, f"{ns}time-modification")
        ET.SubElement(tm, f"{ns}actual-notes").text = str(actual_notes)
        ET.SubElement(tm, f"{ns}normal-notes").text = str(normal_notes)

        if alter in _ALTER_TO_ACCIDENTAL and alter != 0:
            ET.SubElement(n_el, f"{ns}accidental").text = _ALTER_TO_ACCIDENTAL[alter]

        if staff_txt is not None:
            ET.SubElement(n_el, f"{ns}staff").text = staff_txt

        beam_val = "begin" if idx == 0 else ("end" if idx == actual_notes - 1 else "continue")
        b1 = ET.SubElement(n_el, f"{ns}beam", {"number": "1"})
        b1.text = beam_val
        if tuplet_note_type == "16th":
            b2 = ET.SubElement(n_el, f"{ns}beam", {"number": "2"})
            b2.text = beam_val

        if idx == 0:
            notations = ET.SubElement(n_el, f"{ns}notations")
            ET.SubElement(notations, f"{ns}tuplet", {"type": "start", "bracket": "yes"})
        elif idx == actual_notes - 1:
            notations = ET.SubElement(n_el, f"{ns}notations")
            ET.SubElement(notations, f"{ns}tuplet", {"type": "stop"})

        tuplet_notes.append(n_el)

    # Replace target_note in-place inside measure
    children = list(measure)
    insert_pos = children.index(target_note)
    measure.remove(target_note)
    for offset_i, tn in enumerate(tuplet_notes):
        measure.insert(insert_pos + offset_i, tn)

    return True, m_idx


def _measure_part_staves_count(part: ET.Element) -> int:
    st_max = 1
    for attr in part.iter():
        if _local_tag(attr.tag) == "staves" and attr.text:
            try:
                st_max = max(st_max, int(attr.text.strip()))
            except ValueError:
                pass
    return st_max


def _measure_mrep_info(measure: ET.Element) -> Tuple[Optional[Tuple[str, ...]], bool, bool, bool]:
    """Return ``(fingerprint, has_sounding, has_attr_or_bar_change, is_spanner_safe)``."""
    if measure.attrib.get("implicit", "").strip().lower() == "yes":
        return None, False, True, False
    if measure.attrib.get("number", "").strip() == "0":
        return None, False, True, False

    has_attr_change = False
    for attr in _find_children(measure, "attributes"):
        for ch in attr:
            if _local_tag(ch.tag) in (
                "time",
                "key",
                "clef",
                "transpose",
                "staves",
                "staff-details",
                "measure-style",
            ):
                has_attr_change = True
                break

    for bl in _find_children(measure, "barline"):
        if _find_child(bl, "repeat") is not None or _find_child(bl, "ending") is not None:
            has_attr_change = True

    # Check spanners that could cross bar boundaries
    spanner_safe = True
    for d in _find_children(measure, "direction"):
        dt = _find_child(d, "direction-type")
        if dt is not None:
            if _find_child(dt, "wedge") is not None or _find_child(dt, "octave-shift") is not None:
                spanner_safe = False

    fp: List[str] = []
    has_sounding = False
    for ch in measure:
        tag = _local_tag(ch.tag)
        if tag == "note":
            if _find_child(ch, "grace") is not None:
                spanner_safe = False
                continue
            if _find_child(ch, "tie") is not None:
                spanner_safe = False
            nots = _find_child(ch, "notations")
            if nots is not None:
                if _find_child(nots, "tied") is not None or _find_child(nots, "slur") is not None:
                    spanner_safe = False
            dur = _child_text(ch, "duration", "0")
            voice = _child_text(ch, "voice", "1")
            staff = _child_text(ch, "staff", "1")
            ntype = _child_text(ch, "type", "")
            is_chord = "c" if _find_child(ch, "chord") is not None else "n"
            dots = str(len(_find_children(ch, "dot")))
            rest_el = _find_child(ch, "rest")
            if rest_el is not None:
                fp.append(f"R:{voice}:{staff}:{dur}:{ntype}:{dots}")
            else:
                has_sounding = True
                p_el = _find_child(ch, "pitch")
                if p_el is not None:
                    p_str = (
                        f"{_child_text(p_el, 'step', 'C')}"
                        f"{_child_text(p_el, 'alter', '0')}"
                        f"{_child_text(p_el, 'octave', '4')}"
                    )
                else:
                    up_el = _find_child(ch, "unpitched")
                    if up_el is not None:
                        p_str = (
                            f"U{_child_text(up_el, 'display-step', 'B')}"
                            f"{_child_text(up_el, 'display-octave', '4')}"
                        )
                    else:
                        p_str = "X"
                tm_el = _find_child(ch, "time-modification")
                tm_str = (
                    f"{_child_text(tm_el, 'actual-notes', '')}/{_child_text(tm_el, 'normal-notes', '')}"
                    if tm_el is not None
                    else ""
                )
                fp.append(f"N:{is_chord}:{voice}:{staff}:{p_str}:{dur}:{ntype}:{dots}:{tm_str}")
        elif tag == "backup":
            fp.append(f"B:{_child_text(ch, 'duration', '0')}")
        elif tag == "forward":
            fp.append(f"F:{_child_text(ch, 'duration', '0')}")

    return (tuple(fp) if fp else None), has_sounding, has_attr_change, spanner_safe


def _inject_measure_style_repeat(
    measure: ET.Element,
    ns: str,
    child_el: ET.Element,
    *,
    staff_number: Optional[str] = None,
) -> None:
    """Attach ``<measure-style><measure-repeat .../></measure-style>`` into ``measure``."""
    attrs = _find_child(measure, "attributes")
    if attrs is None:
        attrs = ET.Element(f"{ns}attributes")
        ins_idx = 0
        for idx, ch in enumerate(list(measure)):
            if _local_tag(ch.tag) == "print":
                ins_idx = idx + 1
            else:
                break
        measure.insert(ins_idx, attrs)
    ms_attrib = {"number": staff_number} if staff_number is not None else {}
    ms = ET.SubElement(attrs, f"{ns}measure-style", ms_attrib)
    ms.append(child_el)


def _clone_ostinato_content(src_m: ET.Element, dst_m: ET.Element) -> None:
    """Replace ``dst_m``'s note/backup/forward content with a clean copy of ``src_m``'s content."""
    keep_tags = {"note", "backup", "forward", "harmony"}
    for ch in list(dst_m):
        if _local_tag(ch.tag) in keep_tags or _local_tag(ch.tag) in ("direction", "figured-bass"):
            dst_m.remove(ch)

    ins_idx = 0
    for idx, ch in enumerate(list(dst_m)):
        if _local_tag(ch.tag) in ("print", "attributes"):
            ins_idx = idx + 1
        else:
            break

    offset = 0
    for ch in src_m:
        if _local_tag(ch.tag) in keep_tags:
            dst_m.insert(ins_idx + offset, copy.deepcopy(ch))
            offset += 1


def _apply_measure_repeat(
    root: ET.Element,
    rng: random.Random,
    exclude_measures: Optional[Set[int]] = None,
) -> Tuple[bool, Set[int]]:
    """Detect identical consecutive measures or clone ostinato bars to inject ``mrep-1/2/4``."""
    excluded = exclude_measures or set()
    ns = _ns_prefix(root.tag)
    parts = _find_children(root, "part")
    if not parts:
        return False, set()

    # Strongly prefer single-staff parts so Verovio/LilyPond/hw-score-sim/mscz-rs agree 100%
    part_staves = [(p, _measure_part_staves_count(p)) for p in parts]
    single_parts = [(p, st) for p, st in part_staves if st == 1]
    candidate_parts = single_parts if single_parts else part_staves

    natural_hits: List[Tuple[ET.Element, int, int, int, int]] = []  # (part, n_st, anchor, rep_start, span)
    clone_hits: List[Tuple[ET.Element, int, int, int, int]] = []

    for part, n_st in candidate_parts:
        measures = _find_children(part, "measure")
        n_m = len(measures)
        if n_m < 2:
            continue
        infos = [_measure_mrep_info(m) for m in measures]

        def _range_ok(a_start: int, r_start: int, span: int) -> bool:
            if a_start < 0 or (r_start + span) > n_m:
                return False
            for idx in range(a_start, r_start + span):
                if idx in excluded:
                    return False
                fp, snd, attr_chg, sp_ok = infos[idx]
                if fp is None or not snd or not sp_ok:
                    return False
                # Repeated bars cannot have header/repeat-barline changes; anchor bar cannot have repeat barline
                if idx >= r_start and attr_chg:
                    return False
                if idx > a_start and idx < r_start and attr_chg:
                    return False
            # Also ensure stop bar (if present) isn't excluded
            if r_start + span < n_m and (r_start + span) in excluded:
                return False
            return True

        # Check natural identical consecutive bars (4, 2, 1)
        for span in (4, 2, 1):
            if n_m < 2 * span:
                continue
            for r_start in range(span, n_m - span + 1):
                a_start = r_start - span
                if not _range_ok(a_start, r_start, span):
                    continue
                if all(infos[a_start + k][0] == infos[r_start + k][0] for k in range(span)):
                    natural_hits.append((part, n_st, a_start, r_start, span))

        # Build safe cloneable candidates across spans (1, 2, 4)
        for span in (1, 2, 4):
            if n_m < 2 * span:
                continue
            for r_start in range(span, n_m - span + 1):
                a_start = r_start - span
                if not _range_ok(a_start, r_start, span):
                    continue
                # Ensure anchor doesn't end right on an attributes-changing bar in multi-bar clones
                if any(infos[a_start + k][2] for k in range(1, span)):
                    continue
                clone_hits.append((part, n_st, a_start, r_start, span))

    chosen_actions: List[Tuple[ET.Element, int, int, int, int, bool]] = []
    used_parts: Set[int] = set()

    if natural_hits:
        # Prefer multi-bar natural repeats ~35% of the time when available
        multi_nat = [h for h in natural_hits if h[4] in (2, 4)]
        pick_pool = multi_nat if (multi_nat and rng.random() < 0.35) else natural_hits
        hit = rng.choice(pick_pool)
        chosen_actions.append((*hit, False))
        used_parts.add(id(hit[0]))
    elif clone_hits:
        # Choose span weighted ~70% 1-bar, ~20% 2-bar, ~10% 4-bar among available spans
        by_span: Dict[int, List[Tuple[ET.Element, int, int, int, int]]] = {}
        for h in clone_hits:
            by_span.setdefault(h[4], []).append(h)
        avail_spans = sorted(by_span.keys())
        span_weights = [{1: 0.70, 2: 0.20, 4: 0.10}[s] for s in avail_spans]
        chosen_span = rng.choices(avail_spans, weights=span_weights, k=1)[0]
        hit = rng.choice(by_span[chosen_span])
        chosen_actions.append((*hit, True))
        used_parts.add(id(hit[0]))

    if not chosen_actions:
        return False, set()

    # On multi-part scores (e.g. orchestral), optionally add 1 more independent mrep part (35%)
    if len(candidate_parts) >= 3 and rng.random() < 0.35:
        extra_pool = [h for h in (natural_hits or clone_hits) if id(h[0]) not in used_parts]
        if extra_pool:
            hit2 = rng.choice(extra_pool)
            chosen_actions.append((*hit2, not bool(natural_hits)))

    touched_measures: Set[int] = set()
    for part, n_st, a_start, r_start, span, need_clone in chosen_actions:
        measures = _find_children(part, "measure")
        if need_clone:
            for k in range(span):
                _clone_ostinato_content(measures[a_start + k], measures[r_start + k])

        staff_num_attr = "1" if n_st > 1 else None
        mr_start = ET.Element(f"{ns}measure-repeat", {"type": "start"})
        mr_start.text = str(span)
        _inject_measure_style_repeat(measures[r_start], ns, mr_start, staff_number=staff_num_attr)

        stop_idx = r_start + span
        if stop_idx < len(measures):
            mr_stop = ET.Element(f"{ns}measure-repeat", {"type": "stop"})
            _inject_measure_style_repeat(measures[stop_idx], ns, mr_stop, staff_number=staff_num_attr)
            touched_measures.add(stop_idx)

        for idx in range(a_start, r_start + span):
            touched_measures.add(idx)

    return True, touched_measures


def _sample_ops(rng: random.Random, p_apply: float) -> List[str]:
    """Sample G8 symbolic ops obeying live-stream target bands and hard caps."""
    if p_apply <= 0.0 or rng.random() >= p_apply:
        return []

    # Respect hard caps when p_apply is in normal live-stream range
    cond_probs = dict(_CONDITIONAL_OP_PROBS)
    if p_apply > 0.0:
        cond_probs[OP_RHYTHMIC_ERRATA] = min(
            cond_probs[OP_RHYTHMIC_ERRATA],
            RHYTHMIC_ERRATA_HARD_CAP / max(p_apply, 1e-6),
        )
        cond_probs[OP_ATONAL_TUPLET] = min(
            cond_probs[OP_ATONAL_TUPLET],
            ATONAL_TUPLET_HARD_CAP / max(p_apply, 1e-6),
        )

    chosen = [op for op in ALL_SYM_OPS if rng.random() < cond_probs[op]]
    if not chosen:
        # Guarantee at least one op fires once p_apply triggers
        weights = [cond_probs[op] for op in ALL_SYM_OPS]
        chosen = [rng.choices(ALL_SYM_OPS, weights=weights, k=1)[0]]
    return chosen


def perturb_musicxml_symbolic(
    xml_bytes_or_str: Union[bytes, str],
    rng: random.Random,
    p_apply: float = 0.20,
    *,
    force_ops: Optional[Sequence[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Apply GT-coupled pre-render symbolic perturbations to a MusicXML document.

    Args:
        xml_bytes_or_str: Raw MusicXML document as ``bytes`` or ``str``.
        rng: Deterministic ``random.Random`` instance.
        p_apply: Probability of activating symbolic perturbation (default ``0.20``).
        force_ops: Optional explicit sequence of op names (from ``ALL_SYM_OPS``)
            for deterministic testing or targeted stress generation.

    Returns:
        ``(xml_out, sym_v7)`` where ``sym_v7`` has exact canonical keys:
        ``{"active": bool, "ops": list[str], "actual_beats_errata": bool}``.
    """
    xml_str = _decode_xml(xml_bytes_or_str)
    empty_meta: Dict[str, Any] = {
        "active": False,
        "ops": [],
        "actual_beats_errata": False,
    }

    if force_ops is not None:
        selected_ops = list(force_ops)
        for op in selected_ops:
            if op not in ALL_SYM_OPS:
                raise ValueError(f"Unknown symbolic op {op!r}; expected one of {ALL_SYM_OPS}")
    else:
        selected_ops = _sample_ops(rng, p_apply)

    if not selected_ops:
        return xml_str, empty_meta

    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return xml_str, empty_meta

    applied_ops: List[str] = []
    used_measures: Set[int] = set()

    # Fixed safe execution order:
    # transpose -> clef_remap -> meter_rebeam -> measure_repeat -> atonal_tuplet -> rhythmic_errata
    if OP_TRANSPOSE in selected_ops:
        if _apply_transpose(root, rng):
            applied_ops.append(OP_TRANSPOSE)

    if OP_CLEF_REMAP in selected_ops:
        if _apply_clef_remap(root, rng):
            applied_ops.append(OP_CLEF_REMAP)

    if OP_METER_REBEAM in selected_ops:
        if _apply_meter_rebeam(root, rng):
            applied_ops.append(OP_METER_REBEAM)

    if OP_MEASURE_REPEAT in selected_ops:
        ok, m_touched = _apply_measure_repeat(root, rng, exclude_measures=used_measures)
        if ok:
            applied_ops.append(OP_MEASURE_REPEAT)
            used_measures.update(m_touched)

    if OP_ATONAL_TUPLET in selected_ops:
        ok, m_idx = _apply_atonal_tuplet(root, rng, exclude_measures=used_measures)
        if ok:
            applied_ops.append(OP_ATONAL_TUPLET)
            if m_idx is not None:
                used_measures.add(m_idx)

    if OP_RHYTHMIC_ERRATA in selected_ops:
        ok, m_idx = _apply_rhythmic_errata(root, rng, exclude_measures=used_measures)
        if ok:
            applied_ops.append(OP_RHYTHMIC_ERRATA)
            if m_idx is not None:
                used_measures.add(m_idx)

    if not applied_ops:
        return xml_str, empty_meta

    xml_out = ET.tostring(root, encoding="unicode", xml_declaration=True)
    sym_v7: Dict[str, Any] = {
        "active": True,
        "ops": applied_ops,
        "actual_beats_errata": OP_RHYTHMIC_ERRATA in applied_ops,
    }
    return xml_out, sym_v7

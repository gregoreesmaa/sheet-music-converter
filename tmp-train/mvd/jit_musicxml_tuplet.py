#!/usr/bin/env python3
"""Visual-only MusicXML `<tuplet>` style rewriter for Verovio JIT rendering.

Rewrites ONLY visual `<tuplet>` notation attributes (`bracket`, `line-shape`,
`show-number`, `show-type`, `placement`) on `<tuplet type="start">` elements.

GT-SAFE INVARIANT:
  NEVER creates, deletes, or modifies `<time-modification>`, `<duration>`,
  `<type>`, `<pitch>`, `<beam>`, or any rhythmic/pitch element. Canonical
  `bekern` ground truth is 100% unchanged.
"""
from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple, Union
import xml.etree.ElementTree as ET

BRACKET_MODES: Tuple[str, ...] = ("auto", "always", "never_on_beamed", "curved")
BRACKET_MODE_WEIGHTS: Tuple[float, ...] = (0.35, 0.35, 0.20, 0.10)

NUM_MODES: Tuple[str, ...] = ("actual", "both", "both_type")
NUM_MODE_WEIGHTS: Tuple[float, ...] = (0.75, 0.20, 0.05)

PLACEMENT_MODES: Tuple[str, ...] = ("auto", "above", "below")
PLACEMENT_MODE_WEIGHTS: Tuple[float, ...] = (0.55, 0.225, 0.225)

SIMILE_DROP_PROB: float = 0.10


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _find_child(el: ET.Element, name: str) -> Optional[ET.Element]:
    for ch in el:
        if _local_tag(ch.tag) == name:
            return ch
    return None


def _child_text(el: ET.Element, name: str, default: str = "") -> str:
    ch = _find_child(el, name)
    if ch is not None and ch.text is not None:
        return ch.text.strip()
    return default


def _note_is_beamed(note_el: ET.Element) -> bool:
    for ch in note_el:
        if _local_tag(ch.tag) == "beam":
            return True
    return False


def _note_time_mod_signature(note_el: ET.Element) -> Optional[Tuple[str, str]]:
    tm = _find_child(note_el, "time-modification")
    if tm is None:
        return None
    actual = _child_text(tm, "actual-notes")
    normal = _child_text(tm, "normal-notes")
    if not actual or not normal:
        return None
    return (actual, normal)


def _parse_time_element(time_el: ET.Element) -> Optional[Tuple[int, int]]:
    """Parse ``<time><beats>N</beats><beat-type>M</beat-type></time>`` into ``(beats, beat_type)``."""
    beats_txt = _child_text(time_el, "beats")
    bt_txt = _child_text(time_el, "beat-type")
    if not beats_txt or not bt_txt:
        return None
    try:
        beats = int(beats_txt)
        beat_type = int(bt_txt)
    except ValueError:
        return None
    return (beats, beat_type)


def _is_compound_meter(time_sig: Optional[Tuple[int, int]]) -> bool:
    """Return True for compound meters (6/8, 9/8, 12/8) where simile_drop is forbidden."""
    if time_sig is None:
        return False
    beats, beat_type = time_sig
    return beats in (6, 9, 12) and beat_type == 8


def _is_system_or_page_break(print_el: ET.Element) -> bool:
    """Return True if a ``<print>`` element starts a new system or new page."""
    new_sys = print_el.attrib.get("new-system", "").strip().lower() == "yes"
    new_page = print_el.attrib.get("new-page", "").strip().lower() == "yes"
    return new_sys or new_page


def rewrite_musicxml_tuplet_styles(
    xml_bytes_or_str: Union[bytes, str],
    rng: random.Random,
    bracket_mode: Optional[str] = None,
    num_mode: Optional[str] = None,
    placement_mode: Optional[str] = None,
    simile_drop: Optional[bool] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Rewrite ONLY visual `<tuplet>` attributes in a MusicXML document.

    Args:
        xml_bytes_or_str: Raw MusicXML document as `bytes` or `str`.
        rng: Deterministic `random.Random` instance.
        bracket_mode: Optional explicit override from `BRACKET_MODES`.
        num_mode: Optional explicit override from `NUM_MODES`.
        placement_mode: Optional explicit override from `PLACEMENT_MODES`.
        simile_drop: Optional explicit override for 3rd+ consecutive identical
            beamed triplet *simile* suppression (`bracket="no" show-number="none"`).

    Returns:
        `(modified_xml_str, style_meta_dict)` where `<time-modification>` is
        guaranteed 100% untouched.
    """
    if isinstance(xml_bytes_or_str, bytes):
        try:
            xml_str = xml_bytes_or_str.decode("utf-8")
        except UnicodeDecodeError:
            xml_str = xml_bytes_or_str.decode("latin-1")
    else:
        xml_str = str(xml_bytes_or_str)

    chosen_bracket = (
        bracket_mode
        if bracket_mode is not None
        else rng.choices(BRACKET_MODES, weights=BRACKET_MODE_WEIGHTS, k=1)[0]
    )
    if chosen_bracket not in BRACKET_MODES:
        raise ValueError(f"Unknown bracket_mode={chosen_bracket!r}; expected one of {BRACKET_MODES}")

    chosen_num = (
        num_mode
        if num_mode is not None
        else rng.choices(NUM_MODES, weights=NUM_MODE_WEIGHTS, k=1)[0]
    )
    if chosen_num not in NUM_MODES:
        raise ValueError(f"Unknown num_mode={chosen_num!r}; expected one of {NUM_MODES}")

    chosen_placement = (
        placement_mode
        if placement_mode is not None
        else rng.choices(PLACEMENT_MODES, weights=PLACEMENT_MODE_WEIGHTS, k=1)[0]
    )
    if chosen_placement not in PLACEMENT_MODES:
        raise ValueError(
            f"Unknown placement_mode={chosen_placement!r}; expected one of {PLACEMENT_MODES}"
        )

    chosen_simile = (
        bool(simile_drop)
        if simile_drop is not None
        else (rng.random() < SIMILE_DROP_PROB)
    )

    meta: Dict[str, Any] = {
        "bracket_mode": chosen_bracket,
        "num_mode": chosen_num,
        "placement_mode": chosen_placement,
        "simile_drop": chosen_simile,
        "tuplets_found": 0,
        "tuplets_rewritten": 0,
        "simile_dropped": 0,
    }

    # Fast path when the score contains no <tuplet elements
    if "<tuplet" not in xml_str:
        return xml_str, meta

    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        return xml_str, meta

    tuplets_found = 0
    tuplets_rewritten = 0
    simile_dropped = 0

    for part_el in root.iter():
        if _local_tag(part_el.tag) != "part":
            continue

        # Track active time signature (part-wide + optional per-staff) across measures
        part_time_sig: Optional[Tuple[int, int]] = None
        staff_time_sig: Dict[str, Tuple[int, int]] = {}

        # Track consecutive identical beamed triplets per (staff, voice) within a system
        run_sig: Dict[Tuple[str, str], Optional[Tuple[str, str, str]]] = {}
        run_count: Dict[Tuple[str, str], int] = {}

        for meas_el in part_el:
            if _local_tag(meas_el.tag) != "measure":
                continue

            for item in meas_el:
                tag = _local_tag(item.tag)

                # Reset consecutive triplet counts across system or page breaks
                if tag == "print":
                    if _is_system_or_page_break(item):
                        run_sig.clear()
                        run_count.clear()
                    continue

                # Track active meter changes (simple vs compound 6/8, 9/8, 12/8)
                if tag == "attributes":
                    saw_time = False
                    for ch in item:
                        if _local_tag(ch.tag) == "time":
                            parsed_ts = _parse_time_element(ch)
                            if parsed_ts is not None:
                                saw_time = True
                                staff_num = ch.attrib.get("number")
                                if staff_num:
                                    staff_time_sig[str(staff_num)] = parsed_ts
                                else:
                                    part_time_sig = parsed_ts
                                    staff_time_sig.clear()
                    if saw_time:
                        run_sig.clear()
                        run_count.clear()
                    continue

                if tag != "note":
                    continue
                # Chord tones share the same rhythmic slot as the anchor note
                if _find_child(item, "chord") is not None:
                    continue

                staff = _child_text(item, "staff", "1")
                voice = _child_text(item, "voice", "1")
                sv_key = (staff, voice)
                tm_sig = _note_time_mod_signature(item)

                if tm_sig is None:
                    # Non-tuplet note breaks any consecutive triplet run
                    run_sig[sv_key] = None
                    run_count[sv_key] = 0
                    continue

                # Collect <tuplet type="start"> elements inside <notations>
                start_tuplets = []
                for ch in item:
                    if _local_tag(ch.tag) == "notations":
                        for sub in ch:
                            if _local_tag(sub.tag) == "tuplet" and sub.attrib.get("type") == "start":
                                start_tuplets.append(sub)

                if not start_tuplets:
                    continue

                active_time_sig = staff_time_sig.get(staff, part_time_sig)
                is_compound = _is_compound_meter(active_time_sig)
                is_beamed = _note_is_beamed(item)
                note_type = _child_text(item, "type", "")
                is_beamed_triplet = is_beamed and tm_sig == ("3", "2")

                if is_beamed_triplet and not is_compound:
                    cur_sig = (tm_sig[0], tm_sig[1], note_type)
                    if run_sig.get(sv_key) == cur_sig:
                        run_count[sv_key] = run_count.get(sv_key, 0) + 1
                    else:
                        run_sig[sv_key] = cur_sig
                        run_count[sv_key] = 1
                else:
                    run_sig[sv_key] = None
                    run_count[sv_key] = 0

                apply_simile = (
                    chosen_simile
                    and (not is_compound)
                    and is_beamed_triplet
                    and (run_count.get(sv_key, 0) >= 3)
                )

                for tup_el in start_tuplets:
                    tuplets_found += 1
                    if apply_simile:
                        tup_el.attrib["bracket"] = "no"
                        tup_el.attrib["show-number"] = "none"
                        tup_el.attrib.pop("line-shape", None)
                        tup_el.attrib.pop("show-type", None)
                        simile_dropped += 1
                        tuplets_rewritten += 1
                        continue

                    # 1. Bracket style
                    if chosen_bracket == "auto":
                        tup_el.attrib.pop("bracket", None)
                        tup_el.attrib.pop("line-shape", None)
                    elif chosen_bracket == "always":
                        tup_el.attrib["bracket"] = "yes"
                        tup_el.attrib.pop("line-shape", None)
                    elif chosen_bracket == "never_on_beamed":
                        tup_el.attrib["bracket"] = "no" if is_beamed else "yes"
                        tup_el.attrib.pop("line-shape", None)
                    elif chosen_bracket == "curved":
                        tup_el.attrib["bracket"] = "yes"
                        tup_el.attrib["line-shape"] = "curved"

                    # 2. Numeral display mode
                    if chosen_num == "actual":
                        tup_el.attrib["show-number"] = "actual"
                        tup_el.attrib.pop("show-type", None)
                    elif chosen_num == "both":
                        tup_el.attrib["show-number"] = "both"
                        tup_el.attrib.pop("show-type", None)
                    elif chosen_num == "both_type":
                        tup_el.attrib["show-number"] = "both"
                        tup_el.attrib["show-type"] = "both"

                    # 3. Placement mode
                    if chosen_placement == "auto":
                        tup_el.attrib.pop("placement", None)
                    elif chosen_placement == "above":
                        tup_el.attrib["placement"] = "above"
                    elif chosen_placement == "below":
                        tup_el.attrib["placement"] = "below"

                    tuplets_rewritten += 1

    meta["tuplets_found"] = tuplets_found
    meta["tuplets_rewritten"] = tuplets_rewritten
    meta["simile_dropped"] = simile_dropped

    if tuplets_rewritten == 0:
        return xml_str, meta

    out_xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")
    return out_xml, meta

#!/usr/bin/env python3
"""Deterministic 100% Tier-1 33-52-Part Orchestral MusicXML Stacker.

Combines 2-3 bar-aligned Tier-1 12-27-part MusicXML works into a valid
33-52-part single-system conductor MusicXML (2-4 bars), preserving:
  - ``<part-group>`` braces and brackets with collision-free group numbers
  - ``<transpose>`` headers (diatonic, chromatic, octave-change)
  - percussion clefs (``<clef><sign>percussion</sign>...</clef>``) and
    custom ``<staff-details>`` (e.g., 1-line percussion)
  - optional ``~20%`` cutaway/tacet staves (``<rest measure="yes"/>`` +
    ``hideEmptyStaves=1`` metadata)
  - clean bar numbering (``1..N``), single-system layout, balanced spanners,
    and lyrics-free OMR compliance.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import io
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import xml.etree.ElementTree as ET
import zipfile


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _strip_ns_inplace(el: ET.Element) -> ET.Element:
    """Recursively strip XML namespaces from element tags in-place."""
    el.tag = _local_tag(el.tag)
    for child in el:
        _strip_ns_inplace(child)
    return el


def _find_child(parent: ET.Element, tag: str) -> Optional[ET.Element]:
    for ch in parent:
        if _local_tag(ch.tag) == tag:
            return ch
    return None


def _find_children(parent: ET.Element, tag: str) -> List[ET.Element]:
    return [ch for ch in parent if _local_tag(ch.tag) == tag]


def _child_text(parent: ET.Element, tag: str, default: str = "") -> str:
    ch = _find_child(parent, tag)
    if ch is not None and ch.text is not None:
        return ch.text.strip()
    return default


def _load_xml_root(src: Union[str, Path, bytes]) -> Optional[Tuple[ET.Element, str]]:
    """Load a MusicXML root from Path (.musicxml/.xml/.mxl), raw XML str, or bytes."""
    label = "<memory>"
    raw_bytes: Optional[bytes] = None
    if isinstance(src, Path) or (
        isinstance(src, str) and not src.lstrip().startswith("<")
    ):
        p = Path(src)
        label = p.stem
        if not p.is_file():
            return None
        if p.suffix.lower() == ".mxl":
            try:
                with zipfile.ZipFile(p, "r") as zf:
                    names = zf.namelist()
                    target: Optional[str] = None
                    if "META-INF/container.xml" in names:
                        try:
                            c_root = ET.fromstring(zf.read("META-INF/container.xml"))
                            for el in c_root.iter():
                                if _local_tag(el.tag) == "rootfile" and el.attrib.get("full-path"):
                                    cand = el.attrib["full-path"]
                                    if cand in names:
                                        target = cand
                                        break
                        except Exception:
                            pass
                    if target is None:
                        for n in names:
                            nl = n.lower()
                            if not nl.startswith("meta-inf/") and nl.endswith((".xml", ".musicxml")):
                                target = n
                                break
                    if target is None:
                        return None
                    raw_bytes = zf.read(target)
            except Exception:
                return None
        else:
            raw_bytes = p.read_bytes()
    elif isinstance(src, bytes):
        raw_bytes = src
    elif isinstance(src, str):
        raw_bytes = src.encode("utf-8")
    else:
        return None

    try:
        root = ET.fromstring(raw_bytes)
    except ET.ParseError:
        return None
    _strip_ns_inplace(root)
    if _local_tag(root.tag) != "score-partwise":
        return None
    return root, label


@dataclass
class _DonorPart:
    orig_id: str
    score_part_el: ET.Element
    measures: List[ET.Element]
    n_staves: int
    has_transpose: bool
    has_percussion: bool


@dataclass
class _PartGroupEvent:
    kind: str  # "start" | "stop" | "part"
    group_num: str = "1"
    group_el: Optional[ET.Element] = None
    part_idx: int = -1


@dataclass
class _DonorWork:
    work_id: str
    parts: List[_DonorPart]
    part_list_events: List[_PartGroupEvent]
    measure_time_sigs: List[Tuple[int, int]]  # per non-pickup measure index
    invalid_measure_indices: Set[int]  # multirest or time-change bars

    @property
    def n_parts(self) -> int:
        return len(self.parts)

    @property
    def total_staves(self) -> int:
        return sum(p.n_staves for p in self.parts)

    def valid_windows(
        self,
        n_bars: int,
        *,
        allow_mixed_meter: bool = True,
    ) -> List[Tuple[int, Tuple[Tuple[int, int], ...]]]:
        """Return ``(start_idx, ts_seq)`` for contiguous ``n_bars`` windows with consistent meter/durations."""
        out: List[Tuple[int, Tuple[Tuple[int, int], ...]]] = []
        n_m = len(self.measure_time_sigs)
        if n_m < n_bars:
            return out
        for start in range(0, n_m - n_bars + 1):
            ts0 = self.measure_time_sigs[start]
            if ts0[0] <= 0 or ts0[1] <= 0:
                continue
            ok = True
            seq: List[Tuple[int, int]] = []
            for off in range(n_bars):
                idx = start + off
                if idx in self.invalid_measure_indices:
                    ok = False
                    break
                ts_cur = self.measure_time_sigs[idx]
                if ts_cur[0] <= 0 or ts_cur[1] <= 0:
                    ok = False
                    break
                if (not allow_mixed_meter) and ts_cur != ts0:
                    ok = False
                    break
                seq.append(ts_cur)
            if ok:
                out.append((start, tuple(seq)))
        return out


def _measure_duration_ok(m_el: ET.Element, divisions: int, time_sig: Tuple[int, int]) -> bool:
    """Verify measure musical duration matches ``time_sig`` under ``divisions``."""
    beats, beat_type = time_sig
    if divisions <= 0 or beats <= 0 or beat_type <= 0:
        return False
    expected_float = (float(divisions) * float(beats) * 4.0) / float(beat_type)
    if expected_float <= 0.0:
        return False

    cursor = 0
    max_cursor = 0
    for ch in m_el:
        tag = _local_tag(ch.tag)
        if tag == "note":
            if _find_child(ch, "grace") is not None:
                continue
            if _find_child(ch, "chord") is not None:
                continue
            rest_el = _find_child(ch, "rest")
            dur_txt = _child_text(ch, "duration", "")
            if rest_el is not None and (rest_el.attrib.get("measure") or "").strip().lower() == "yes":
                if dur_txt:
                    try:
                        d = int(dur_txt)
                    except ValueError:
                        return False
                else:
                    d = int(round(expected_float))
            else:
                if not dur_txt:
                    return False
                try:
                    d = int(dur_txt)
                except ValueError:
                    return False
            if d < 0:
                return False
            cursor += d
            if cursor > max_cursor:
                max_cursor = cursor
        elif tag == "backup":
            try:
                d = int(_child_text(ch, "duration", "0"))
            except ValueError:
                return False
            cursor = max(0, cursor - max(0, d))
        elif tag == "forward":
            try:
                d = int(_child_text(ch, "duration", "0"))
            except ValueError:
                return False
            cursor += max(0, d)
            if cursor > max_cursor:
                max_cursor = cursor

    if max_cursor <= 0:
        return False
    tol = 1 if (divisions >= 12 or abs(expected_float - round(expected_float)) > 1e-6) else 0
    return abs(float(max_cursor) - expected_float) <= tol


def _is_pickup_measure(m_el: ET.Element) -> bool:
    if m_el.attrib.get("implicit", "").strip().lower() == "yes":
        return True
    num = m_el.attrib.get("number", "").strip()
    if num == "0":
        return True
    return False


def _parse_donor_work(root: ET.Element, work_id: str) -> Optional[_DonorWork]:
    part_list = _find_child(root, "part-list")
    if part_list is None:
        return None
    xml_parts = _find_children(root, "part")
    if not xml_parts:
        return None

    parts_by_id: Dict[str, ET.Element] = {}
    for p_el in xml_parts:
        pid = p_el.attrib.get("id", "")
        if pid:
            parts_by_id[pid] = p_el

    score_part_els: Dict[str, ET.Element] = {}
    raw_events: List[Tuple[str, str, Optional[ET.Element]]] = []
    for ch in part_list:
        tag = _local_tag(ch.tag)
        if tag == "part-group":
            ptype = (ch.attrib.get("type") or "").strip().lower()
            gnum = (ch.attrib.get("number") or "1").strip()
            if ptype in ("start", "stop"):
                raw_events.append((ptype, gnum, copy.deepcopy(ch)))
        elif tag == "score-part":
            pid = ch.attrib.get("id", "")
            if pid and pid in parts_by_id:
                score_part_els[pid] = copy.deepcopy(ch)
                raw_events.append(("part", pid, None))

    if not score_part_els:
        return None

    # Keep only non-pickup measures aligned across all parts
    ordered_pids = [ev[1] for ev in raw_events if ev[0] == "part"]
    part_measures_map: Dict[str, List[ET.Element]] = {}
    for pid in ordered_pids:
        ms = [m for m in _find_children(parts_by_id[pid], "measure") if not _is_pickup_measure(m)]
        part_measures_map[pid] = ms

    min_len = min((len(ms) for ms in part_measures_map.values()), default=0)
    if min_len < 2:
        return None

    # Compute per-measure time signature, detect multirest / polymeter / mid-bar changes,
    # and enforce per-part bar duration consistency against each bar's meter.
    measure_time_sigs: List[Tuple[int, int]] = []
    invalid_bars: Set[int] = set()
    cur_ts: Tuple[int, int] = (4, 4)
    part_divisions: Dict[str, int] = {pid: 1 for pid in ordered_pids}

    for m_idx in range(min_len):
        found_ts: Optional[Tuple[int, int]] = None
        is_invalid = False
        for pid in ordered_pids:
            m_el = part_measures_map[pid][m_idx]
            for attr in _find_children(m_el, "attributes"):
                d_txt = _child_text(attr, "divisions", "")
                if d_txt:
                    try:
                        part_divisions[pid] = max(1, int(d_txt))
                    except ValueError:
                        is_invalid = True
                for ms in _find_children(attr, "measure-style"):
                    mr = _find_child(ms, "multiple-rest")
                    if mr is not None:
                        is_invalid = True
                t_el = _find_child(attr, "time")
                if t_el is not None:
                    if _find_child(t_el, "senza-misura") is not None:
                        is_invalid = True
                    beats_els = _find_children(t_el, "beats")
                    bt_els = _find_children(t_el, "beat-type")
                    if len(beats_els) != 1 or len(bt_els) != 1:
                        is_invalid = True
                    else:
                        try:
                            b = int((beats_els[0].text or "0").strip())
                            bt = int((bt_els[0].text or "0").strip())
                            if b > 0 and bt > 0:
                                if found_ts is None:
                                    found_ts = (b, bt)
                                elif found_ts != (b, bt):
                                    is_invalid = True
                            else:
                                is_invalid = True
                        except ValueError:
                            is_invalid = True
        if found_ts is not None:
            cur_ts = found_ts
        if not is_invalid:
            for pid in ordered_pids:
                if not _measure_duration_ok(part_measures_map[pid][m_idx], part_divisions[pid], cur_ts):
                    is_invalid = True
                    break
        if is_invalid:
            invalid_bars.add(m_idx)
        measure_time_sigs.append(cur_ts)

    donor_parts: List[_DonorPart] = []
    pid_to_idx: Dict[str, int] = {}
    for pid in ordered_pids:
        ms = part_measures_map[pid][:min_len]
        max_st = 1
        has_tr = False
        has_perc = False
        for m_el in ms:
            for attr in _find_children(m_el, "attributes"):
                st_txt = _child_text(attr, "staves", "")
                if st_txt:
                    try:
                        max_st = max(max_st, int(st_txt))
                    except ValueError:
                        pass
                if _find_child(attr, "transpose") is not None:
                    has_tr = True
                for cl in _find_children(attr, "clef"):
                    if _child_text(cl, "sign", "").lower() == "percussion":
                        has_perc = True
        idx = len(donor_parts)
        pid_to_idx[pid] = idx
        donor_parts.append(
            _DonorPart(
                orig_id=pid,
                score_part_el=score_part_els[pid],
                measures=ms,
                n_staves=max_st,
                has_transpose=has_tr,
                has_percussion=has_perc,
            )
        )

    events: List[_PartGroupEvent] = []
    for kind, val, gel in raw_events:
        if kind == "part":
            if val in pid_to_idx:
                events.append(_PartGroupEvent(kind="part", part_idx=pid_to_idx[val]))
        else:
            events.append(_PartGroupEvent(kind=kind, group_num=val, group_el=gel))

    return _DonorWork(
        work_id=work_id,
        parts=donor_parts,
        part_list_events=events,
        measure_time_sigs=measure_time_sigs,
        invalid_measure_indices=invalid_bars,
    )


def _prune_dangling_spanners(measures: List[ET.Element]) -> None:
    """Remove unmatched cross-boundary ties, slurs, tuplets, wedges, octave-shifts."""
    # Balance <tied>, <slur>, <tuplet> per staff/number
    for tag_name in ("tied", "slur", "tuplet"):
        open_keys: Dict[str, List[ET.Element]] = {}
        for m in measures:
            for note in _find_children(m, "note"):
                nots = _find_child(note, "notations")
                if nots is None:
                    continue
                st = _child_text(note, "staff", "1")
                for el in list(nots):
                    if _local_tag(el.tag) != tag_name:
                        continue
                    t = (el.attrib.get("type") or "").strip().lower()
                    num = el.attrib.get("number", "1")
                    key = f"{st}:{num}"
                    if t == "start":
                        open_keys.setdefault(key, []).append(el)
                    elif t == "stop":
                        if open_keys.get(key):
                            open_keys[key].pop()
                        else:
                            nots.remove(el)
                if len(nots) == 0:
                    note.remove(nots)
        # Drop any unclosed starts at the slice end
        for rem_list in open_keys.values():
            for el in rem_list:
                # Find parent notations
                for m in measures:
                    for note in _find_children(m, "note"):
                        nots = _find_child(note, "notations")
                        if nots is not None and el in list(nots):
                            nots.remove(el)
                            if len(nots) == 0:
                                note.remove(nots)

    # Balance <tie> on <note>
    open_ties: int = 0
    tie_starts: List[Tuple[ET.Element, ET.Element]] = []
    for m in measures:
        for note in _find_children(m, "note"):
            for el in list(note):
                if _local_tag(el.tag) != "tie":
                    continue
                t = (el.attrib.get("type") or "").strip().lower()
                if t == "start":
                    open_ties += 1
                    tie_starts.append((note, el))
                elif t == "stop":
                    if open_ties > 0:
                        open_ties -= 1
                        if tie_starts:
                            tie_starts.pop()
                    else:
                        note.remove(el)
    for note, el in tie_starts:
        if el in list(note):
            note.remove(el)

    # Balance <wedge> and <octave-shift> directions
    for dtag in ("wedge", "octave-shift"):
        open_dirs: List[Tuple[ET.Element, ET.Element]] = []
        for m in measures:
            for d in list(_find_children(m, "direction")):
                dt = _find_child(d, "direction-type")
                if dt is None:
                    continue
                sp = _find_child(dt, dtag)
                if sp is None:
                    continue
                t = (sp.attrib.get("type") or "").strip().lower()
                if t in ("crescendo", "diminuendo", "up", "down"):
                    open_dirs.append((m, d))
                elif t == "stop":
                    if open_dirs:
                        open_dirs.pop()
                    else:
                        m.remove(d)
        for m_owner, d in open_dirs:
            if d in list(m_owner):
                m_owner.remove(d)


SPARSE_ENTRY_PATTERNS: Tuple[str, ...] = (
    "full_tacet",
    "late_entry",
    "early_exit",
    "island",
    "gap",
)
PARTIAL_SPARSE_PATTERNS: Tuple[str, ...] = (
    "late_entry",
    "early_exit",
    "island",
    "gap",
)


def _normalize_ts_seq(
    expected_ts: Union[Tuple[int, int], Sequence[Tuple[int, int]]],
    n_bars: int,
) -> List[Tuple[int, int]]:
    if (
        isinstance(expected_ts, tuple)
        and len(expected_ts) == 2
        and isinstance(expected_ts[0], int)
        and isinstance(expected_ts[1], int)
    ):
        return [(int(expected_ts[0]), int(expected_ts[1])) for _ in range(n_bars)]
    seq = [(int(ts[0]), int(ts[1])) for ts in expected_ts]  # type: ignore[index]
    if len(seq) != n_bars:
        raise ValueError(f"Expected {n_bars} time signatures, got {len(seq)}")
    return seq


def _ensure_measure_time_element(m_el: ET.Element, target_ts: Tuple[int, int]) -> None:
    """Ensure ``m_el`` contains an ``<attributes><time>`` matching ``target_ts``."""
    attr = _find_child(m_el, "attributes")
    if attr is None:
        attr = ET.Element("attributes")
        m_el.insert(0, attr)
    t_el = _find_child(attr, "time")
    if t_el is not None:
        b_txt = _child_text(t_el, "beats", "")
        bt_txt = _child_text(t_el, "beat-type", "")
        if b_txt == str(target_ts[0]) and bt_txt == str(target_ts[1]):
            return
        attr.remove(t_el)
    new_t = ET.Element("time")
    ET.SubElement(new_t, "beats").text = str(target_ts[0])
    ET.SubElement(new_t, "beat-type").text = str(target_ts[1])
    # Insert after <key> if present, else after <divisions> or at start
    insert_pos = 0
    for idx, ch in enumerate(list(attr)):
        if _local_tag(ch.tag) in ("divisions", "key"):
            insert_pos = idx + 1
    attr.insert(insert_pos, new_t)


def _slice_donor_part_measures(
    donor_part: _DonorPart,
    m_start: int,
    n_bars: int,
    expected_ts: Union[Tuple[int, int], Sequence[Tuple[int, int]]],
) -> Tuple[List[ET.Element], int, Tuple[Tuple[int, int], ...]]:
    """Extract ``n_bars`` measures starting at ``m_start``, synthesizing exact Measure 1 ``<attributes>``."""
    ts_seq = _normalize_ts_seq(expected_ts, n_bars)
    divisions = 1
    key_el: Optional[ET.Element] = None
    time_el: Optional[ET.Element] = None
    staves_val = 1
    clefs: Dict[str, ET.Element] = {}
    staff_details: Dict[str, ET.Element] = {}
    transpose_els: Dict[str, ET.Element] = {}

    def _absorb_attrs(attr: ET.Element) -> None:
        nonlocal divisions, key_el, time_el, staves_val
        d_txt = _child_text(attr, "divisions", "")
        if d_txt:
            try:
                divisions = max(1, int(d_txt))
            except ValueError:
                pass
        k = _find_child(attr, "key")
        if k is not None:
            key_el = copy.deepcopy(k)
        t = _find_child(attr, "time")
        if t is not None:
            time_el = copy.deepcopy(t)
        s_txt = _child_text(attr, "staves", "")
        if s_txt:
            try:
                staves_val = max(1, int(s_txt))
            except ValueError:
                pass
        for cl in _find_children(attr, "clef"):
            cnum = cl.attrib.get("number", "1")
            clefs[cnum] = copy.deepcopy(cl)
        for sd in _find_children(attr, "staff-details"):
            snum = sd.attrib.get("number", "1")
            staff_details[snum] = copy.deepcopy(sd)
        for tr in _find_children(attr, "transpose"):
            tnum = tr.attrib.get("number", "1")
            transpose_els[tnum] = copy.deepcopy(tr)

    # Track running state up to m_start (inclusive of m_start's attributes)
    for idx in range(0, m_start + 1):
        for attr in _find_children(donor_part.measures[idx], "attributes"):
            _absorb_attrs(attr)

    sliced: List[ET.Element] = []
    for out_idx in range(n_bars):
        src_m = donor_part.measures[m_start + out_idx]
        m_copy = copy.deepcopy(src_m)
        m_copy.attrib = {"number": str(out_idx + 1)}

        # Strip print, lyrics, sound, and repeat/ending barlines for clean single-system alignment
        for ch in list(m_copy):
            tag = _local_tag(ch.tag)
            if tag in ("print", "sound"):
                m_copy.remove(ch)
            elif tag == "barline":
                if _find_child(ch, "repeat") is not None or _find_child(ch, "ending") is not None:
                    m_copy.remove(ch)
            elif tag == "note":
                for lyr in _find_children(ch, "lyric"):
                    ch.remove(lyr)

        if out_idx == 0:
            # Remove original attributes and synthesize complete Measure 1 <attributes>
            for old_attr in _find_children(m_copy, "attributes"):
                m_copy.remove(old_attr)
            new_attr = ET.Element("attributes")
            ET.SubElement(new_attr, "divisions").text = str(divisions)
            if key_el is not None:
                new_attr.append(copy.deepcopy(key_el))
            else:
                k_def = ET.SubElement(new_attr, "key")
                ET.SubElement(k_def, "fifths").text = "0"
            t0 = ts_seq[0]
            if (
                time_el is not None
                and _child_text(time_el, "beats", "") == str(t0[0])
                and _child_text(time_el, "beat-type", "") == str(t0[1])
            ):
                new_attr.append(copy.deepcopy(time_el))
            else:
                t_def = ET.SubElement(new_attr, "time")
                ET.SubElement(t_def, "beats").text = str(t0[0])
                ET.SubElement(t_def, "beat-type").text = str(t0[1])
            if staves_val > 1:
                ET.SubElement(new_attr, "staves").text = str(staves_val)
            for snum in sorted(staff_details.keys()):
                sd_c = copy.deepcopy(staff_details[snum])
                if sd_c.attrib.get("print-object") == "no":
                    del sd_c.attrib["print-object"]
                new_attr.append(sd_c)
            if clefs:
                for cnum in sorted(clefs.keys()):
                    new_attr.append(copy.deepcopy(clefs[cnum]))
            else:
                cl_def = ET.SubElement(new_attr, "clef")
                ET.SubElement(cl_def, "sign").text = "G"
                ET.SubElement(cl_def, "line").text = "2"
            for tnum in sorted(transpose_els.keys()):
                new_attr.append(copy.deepcopy(transpose_els[tnum]))
            m_copy.insert(0, new_attr)
        elif ts_seq[out_idx] != ts_seq[out_idx - 1]:
            # Ensure every part emits the aligned mixed-meter <time> change at this bar
            _ensure_measure_time_element(m_copy, ts_seq[out_idx])

        if out_idx == n_bars - 1:
            has_final_bar = any(
                _child_text(b, "bar-style", "") == "light-heavy"
                for b in _find_children(m_copy, "barline")
            )
            if not has_final_bar:
                for old_b in _find_children(m_copy, "barline"):
                    if old_b.attrib.get("location", "right") == "right":
                        m_copy.remove(old_b)
                bl = ET.SubElement(m_copy, "barline", {"location": "right"})
                ET.SubElement(bl, "bar-style").text = "light-heavy"

        sliced.append(m_copy)

    _prune_dangling_spanners(sliced)
    return sliced, divisions, tuple(ts_seq)


def _sample_sparse_rest_mask(
    n_bars: int,
    pattern: str,
    rng: random.Random,
) -> List[bool]:
    """Build a per-bar boolean rest mask (True = whole-measure rest) for ``pattern``."""
    if n_bars <= 1 or pattern == "full_tacet":
        return [True] * max(1, n_bars)

    if pattern == "late_entry":
        k_rest = rng.randint(1, n_bars - 1)
        return [True] * k_rest + [False] * (n_bars - k_rest)

    if pattern == "early_exit":
        k_play = rng.randint(1, n_bars - 1)
        return [False] * k_play + [True] * (n_bars - k_play)

    if pattern == "island":
        if n_bars == 2:
            return [True, False] if rng.random() < 0.5 else [False, True]
        active_idx = rng.randint(1, n_bars - 2) if rng.random() < 0.7 else rng.randrange(n_bars)
        mask = [True] * n_bars
        mask[active_idx] = False
        return mask

    # "gap" / intermittent rests
    if n_bars == 2:
        return [False, True] if rng.random() < 0.5 else [True, False]
    if n_bars >= 4 and rng.random() < 0.35:
        start_odd = rng.random() < 0.5
        return [((i % 2) == (0 if start_odd else 1)) for i in range(n_bars)]
    rest_idx = rng.randint(1, n_bars - 2)
    mask = [False] * n_bars
    mask[rest_idx] = True
    return mask


def _apply_part_rest_mask(
    measures: List[ET.Element],
    divisions: int,
    time_sigs: Union[Tuple[int, int], Sequence[Tuple[int, int]]],
    rest_mask: Sequence[bool],
    *,
    mark_staff_hidden: bool = False,
    n_staves: int = 1,
) -> None:
    """Replace selected bars (where ``rest_mask[m_idx]`` is True) with aligned whole-measure rests."""
    n_bars = len(measures)
    if n_bars == 0:
        return
    ts_seq = _normalize_ts_seq(time_sigs, n_bars)
    if len(rest_mask) != n_bars:
        raise ValueError(f"rest_mask length {len(rest_mask)} != {n_bars}")

    eff_divisions = divisions
    all_rest = all(bool(r) for r in rest_mask)
    eff_staves = max(1, int(n_staves))

    for m_idx, m_el in enumerate(measures):
        # Track running divisions across bars before deciding bar_dur
        for attr in _find_children(m_el, "attributes"):
            d_txt = _child_text(attr, "divisions", "")
            if d_txt:
                try:
                    eff_divisions = max(1, int(d_txt))
                except ValueError:
                    pass
        if not rest_mask[m_idx]:
            continue

        beats, beat_type = ts_seq[m_idx]
        bar_dur = max(1, int(round(eff_divisions * float(beats) * (4.0 / max(1, beat_type)))))
        # Preserve ALL <attributes> (Measure 1 setup + mid-slice <time>/<clef>/<key> changes) and <barline>
        keep_attrs = _find_children(m_el, "attributes")
        keep_bars = _find_children(m_el, "barline")
        for ch in list(m_el):
            m_el.remove(ch)

        for a in keep_attrs:
            if mark_staff_hidden and all_rest:
                sd = _find_child(a, "staff-details")
                if sd is None:
                    ET.SubElement(a, "staff-details", {"print-object": "no"})
                else:
                    sd.attrib["print-object"] = "no"
            m_el.append(a)

        if m_idx > 0 and mark_staff_hidden and all_rest and not keep_attrs:
            a = ET.SubElement(m_el, "attributes")
            ET.SubElement(a, "staff-details", {"print-object": "no"})

        for st_i in range(1, eff_staves + 1):
            if st_i > 1:
                bk = ET.SubElement(m_el, "backup")
                ET.SubElement(bk, "duration").text = str(bar_dur)
            note = ET.SubElement(m_el, "note")
            ET.SubElement(note, "rest", {"measure": "yes"})
            ET.SubElement(note, "duration").text = str(bar_dur)
            ET.SubElement(note, "voice").text = str((st_i - 1) * 4 + 1)
            if eff_staves > 1:
                ET.SubElement(note, "staff").text = str(st_i)

        for b in keep_bars:
            m_el.append(b)

    if not all_rest:
        _prune_dangling_spanners(measures)


def _make_part_tacet_cutaway(
    measures: List[ET.Element],
    divisions: int,
    time_sig: Union[Tuple[int, int], Sequence[Tuple[int, int]]],
    *,
    mark_staff_hidden: bool = False,
) -> None:
    """Convert all bars of a part to whole-measure rests for cutaway choirs."""
    _apply_part_rest_mask(
        measures,
        divisions=divisions,
        time_sigs=time_sig,
        rest_mask=[True] * len(measures),
        mark_staff_hidden=mark_staff_hidden,
        n_staves=1,
    )


def _resolve_frac(val: Union[float, Tuple[float, float]], rng: random.Random, lo: float, hi: float) -> float:
    if isinstance(val, (tuple, list)):
        a = max(lo, min(hi, float(val[0])))
        b = max(a, min(hi, float(val[1])))
        return rng.uniform(a, b)
    return max(lo, min(hi, float(val)))


def stack_orchestral_musicxml(
    source_xmls: Sequence[Union[str, Path, bytes]],
    *,
    seed: int = 42,
    target_parts_range: Tuple[int, int] = (33, 52),
    n_bars: Optional[int] = None,
    cutaway_prob: float = 0.20,
    cutaway_staff_frac: Union[float, Tuple[float, float]] = 0.20,
    force_cutaway: Optional[bool] = None,
    cutaway_mark_staff_hidden: bool = False,
    sparse_entry_prob: float = 0.35,
    sparse_entry_frac: Union[float, Tuple[float, float]] = (0.10, 0.30),
    allow_mixed_meter: bool = True,
    prefer_mixed_meter: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Deterministically stack 2+ bar-aligned MusicXML works into a
    valid 20-52-part single-system conductor MusicXML (2-4 bars).

    Supports:
      - variable sparse-entry rest patterns (``full_tacet``, ``late_entry``,
        ``early_exit``, ``island``, ``gap``) across cutaway & choir/orchestral parts
      - aligned mixed-meter windows where part bar counts and durations stay consistent.

    Returns ``(xml_str, meta_dict)``.
    """
    if not source_xmls:
        raise ValueError("source_xmls must be non-empty")

    rng = random.Random(int(seed))
    min_p, max_p = int(target_parts_range[0]), int(target_parts_range[1])
    if min_p < 1 or max_p < min_p:
        raise ValueError(f"Invalid target_parts_range: {target_parts_range!r}")

    eff_bars = int(n_bars) if n_bars is not None else rng.randint(2, 4)
    eff_bars = max(2, min(4, eff_bars))

    # Parse all candidate donors
    donors: List[_DonorWork] = []
    for idx, src in enumerate(source_xmls):
        loaded = _load_xml_root(src)
        if loaded is None:
            continue
        root, label = loaded
        work_id = f"{label}_{idx}" if label == "<memory>" else label
        dw = _parse_donor_work(root, work_id)
        if dw is not None and dw.valid_windows(eff_bars, allow_mixed_meter=allow_mixed_meter):
            donors.append(dw)

    if not donors:
        raise ValueError(f"No valid MusicXML donors with >= {eff_bars} aligned bars")

    def _index_by_ts_seq(
        cand_donors: Sequence[_DonorWork],
    ) -> Dict[Tuple[Tuple[int, int], ...], List[Tuple[_DonorWork, List[int]]]]:
        idx_map: Dict[Tuple[Tuple[int, int], ...], List[Tuple[_DonorWork, List[int]]]] = {}
        for dw in cand_donors:
            wins = dw.valid_windows(eff_bars, allow_mixed_meter=allow_mixed_meter)
            seq_starts: Dict[Tuple[Tuple[int, int], ...], List[int]] = {}
            for st_idx, ts_seq in wins:
                seq_starts.setdefault(ts_seq, []).append(st_idx)
            for ts_seq, starts in seq_starts.items():
                idx_map.setdefault(ts_seq, []).append((dw, starts))
        return idx_map

    # Prefer Tier-1 12-27-part donors when >=2 share at least one aligned meter sequence
    tier1_donors = [d for d in donors if 12 <= d.n_parts <= 27]
    by_ts_seq = _index_by_ts_seq(tier1_donors) if len(tier1_donors) >= 2 else {}
    if not any(len(lst) >= 2 for lst in by_ts_seq.values()):
        by_ts_seq = _index_by_ts_seq(donors)

    # Pick a meter sequence whose distinct donors can reach >= min_p (prefer >= 2 donors)
    eligible_ts = [
        ts_seq
        for ts_seq, lst in by_ts_seq.items()
        if len(lst) >= 2 and sum(d.n_parts for d, _ in lst) >= min_p
    ]
    if not eligible_ts:
        eligible_ts = [
            ts_seq for ts_seq, lst in by_ts_seq.items() if sum(d.n_parts for d, _ in lst) >= min_p
        ]
    if not eligible_ts:
        # Fallback: pick largest total-part meter sequence (may repeat a donor if pool is tiny)
        chosen_ts_seq = max(by_ts_seq.keys(), key=lambda ts_seq: sum(d.n_parts for d, _ in by_ts_seq[ts_seq]))
    else:
        if prefer_mixed_meter:
            mixed_eligible = [ts_seq for ts_seq in eligible_ts if len(set(ts_seq)) > 1]
            if mixed_eligible:
                eligible_ts = mixed_eligible
        chosen_ts_seq = rng.choice(sorted(eligible_ts))

    ts_candidates = list(by_ts_seq[chosen_ts_seq])
    rng.shuffle(ts_candidates)

    # Select 2+ donors whose combined part count hits [min_p, max_p]
    target_parts = rng.randint(min_p, max_p)
    chosen_donors: List[Tuple[_DonorWork, int]] = []
    acc_parts = 0

    for dw, starts in ts_candidates:
        if len(chosen_donors) >= 3 and acc_parts >= min_p:
            break
        start_idx = rng.choice(starts)
        chosen_donors.append((dw, start_idx))
        acc_parts += dw.n_parts
        if len(chosen_donors) >= 2 and acc_parts >= target_parts:
            break

    # If pool had too few distinct works to reach min_p, cycle deterministically up to 16 donors
    cycle_idx = 0
    while acc_parts < min_p and ts_candidates and len(chosen_donors) < 16:
        dw, starts = ts_candidates[cycle_idx % len(ts_candidates)]
        start_idx = rng.choice(starts)
        chosen_donors.append((dw, start_idx))
        acc_parts += dw.n_parts
        cycle_idx += 1

    # Assemble stacked score-partwise
    out_root = ET.Element("score-partwise", {"version": "3.1"})
    work_el = ET.SubElement(out_root, "work")
    ET.SubElement(work_el, "work-title").text = "Conductor Stacked Score"

    out_part_list = ET.SubElement(out_root, "part-list")
    out_parts_els: List[ET.Element] = []
    part_divisions: List[int] = []
    part_measures_list: List[List[ET.Element]] = []
    part_n_staves: List[int] = []

    remaining_budget = min(max_p, max(min_p, target_parts))
    remaining_staves = max_p
    next_part_num = 1
    next_group_num = 1
    part_groups_preserved = 0
    has_transpose = False
    has_percussion_clef = False
    donor_part_counts: List[int] = []

    for dw, m_start in chosen_donors:
        if remaining_budget <= 0 or remaining_staves <= 0:
            break
        # Count how many parts fit inside both part and staff budgets
        take_n = 0
        used_st = 0
        for dp in dw.parts:
            if take_n >= remaining_budget or (used_st + dp.n_staves) > remaining_staves:
                break
            take_n += 1
            used_st += dp.n_staves
        if take_n <= 0:
            continue
        donor_part_counts.append(take_n)
        remaining_budget -= take_n
        remaining_staves -= used_st

        # Map donor's local part-group numbers to globally unique IDs, skipping empty groups
        local_group_map: Dict[str, str] = {}
        open_groups: List[Tuple[str, str]] = []  # (orig_num, mapped_num)
        included_local_indices = set(range(take_n))
        pl_events = dw.part_list_events

        def _group_has_included_parts(start_pos: int, orig_num: str) -> bool:
            for k in range(start_pos + 1, len(pl_events)):
                kev = pl_events[k]
                if kev.kind == "stop" and kev.group_num == orig_num:
                    break
                if kev.kind == "part" and kev.part_idx in included_local_indices:
                    return True
            return False

        for ev_idx, ev in enumerate(pl_events):
            if ev.kind == "start" and ev.group_el is not None:
                if not _group_has_included_parts(ev_idx, ev.group_num):
                    continue
                mapped = str(next_group_num)
                next_group_num += 1
                local_group_map[ev.group_num] = mapped
                gel = copy.deepcopy(ev.group_el)
                gel.attrib["number"] = mapped
                out_part_list.append(gel)
                open_groups.append((ev.group_num, mapped))
                part_groups_preserved += 1
            elif ev.kind == "stop":
                mapped = local_group_map.get(ev.group_num)
                if mapped is not None and any(m == mapped for _, m in open_groups):
                    gel = copy.deepcopy(ev.group_el) if ev.group_el is not None else ET.Element("part-group", {"type": "stop"})
                    gel.attrib["number"] = mapped
                    out_part_list.append(gel)
                    open_groups = [(o, m) for o, m in open_groups if m != mapped]
            elif ev.kind == "part":
                if ev.part_idx not in included_local_indices:
                    continue
                dp = dw.parts[ev.part_idx]
                new_pid = f"P{next_part_num}"
                next_part_num += 1

                sp_copy = copy.deepcopy(dp.score_part_el)
                sp_copy.attrib["id"] = new_pid
                out_part_list.append(sp_copy)

                sliced_ms, div_val, _ = _slice_donor_part_measures(
                    dp, m_start=m_start, n_bars=eff_bars, expected_ts=chosen_ts_seq
                )
                p_el = ET.Element("part", {"id": new_pid})
                for m_el in sliced_ms:
                    p_el.append(m_el)
                out_parts_els.append(p_el)
                part_divisions.append(div_val)
                part_measures_list.append(sliced_ms)
                part_n_staves.append(dp.n_staves)
                if dp.has_transpose:
                    has_transpose = True
                if dp.has_percussion:
                    has_percussion_clef = True

        # Close any part-groups left open by truncation of this donor
        for _, mapped in reversed(open_groups):
            out_part_list.append(ET.Element("part-group", {"type": "stop", "number": mapped}))

    # Optional cutaway staves with variable sparse-entry patterns
    cutaway_active = (
        bool(force_cutaway)
        if force_cutaway is not None
        else (rng.random() < float(max(0.0, min(1.0, cutaway_prob))))
    )
    cutaway_parts: List[int] = []
    cutaway_patterns: Dict[int, str] = {}
    if cutaway_active and len(out_parts_els) >= 4:
        single_staff_idxs = [i for i, nst in enumerate(part_n_staves) if nst == 1]
        eff_cut_frac = _resolve_frac(cutaway_staff_frac, rng, 0.05, 0.40)
        k_cut = max(1, int(round(len(out_parts_els) * eff_cut_frac)))
        k_cut = min(k_cut, max(1, len(single_staff_idxs) - 1))
        if single_staff_idxs:
            cutaway_parts = sorted(rng.sample(single_staff_idxs, k=k_cut))
            # Ensure >=1 full_tacet cutaway staff and mix in variable sparse-entry patterns
            for pos_i, idx in enumerate(cutaway_parts):
                if pos_i == 0:
                    pat = "full_tacet"
                elif rng.random() < 0.45:
                    pat = "full_tacet"
                else:
                    pat = rng.choice(PARTIAL_SPARSE_PATTERNS)
                mask = _sample_sparse_rest_mask(eff_bars, pat, rng)
                _apply_part_rest_mask(
                    part_measures_list[idx],
                    divisions=part_divisions[idx],
                    time_sigs=chosen_ts_seq,
                    rest_mask=mask,
                    mark_staff_hidden=cutaway_mark_staff_hidden,
                    n_staves=part_n_staves[idx],
                )
                cutaway_patterns[idx] = pat
            ident = ET.Element("identification")
            misc = ET.SubElement(ident, "miscellaneous")
            mf = ET.SubElement(misc, "miscellaneous-field", {"name": "hideEmptyStaves"})
            mf.text = "1"
            out_root.insert(1, ident)

    # Independent variable sparse-entry patterns across additional choir/orchestral parts
    sparse_entry_parts: List[int] = []
    sparse_entry_patterns: Dict[int, str] = {}
    if len(out_parts_els) >= 4 and rng.random() < float(max(0.0, min(1.0, sparse_entry_prob))):
        already_cut = set(cutaway_parts)
        avail_idxs = [i for i in range(len(out_parts_els)) if i not in already_cut]
        # Keep >=2 dense non-rest parts intact
        max_sparse = max(0, len(avail_idxs) - 2)
        if max_sparse > 0:
            eff_sp_frac = _resolve_frac(sparse_entry_frac, rng, 0.05, 0.45)
            k_sp = max(1, int(round(len(out_parts_els) * eff_sp_frac)))
            k_sp = min(k_sp, max_sparse)
            sparse_entry_parts = sorted(rng.sample(avail_idxs, k=k_sp))
            for idx in sparse_entry_parts:
                pat = rng.choice(PARTIAL_SPARSE_PATTERNS)
                mask = _sample_sparse_rest_mask(eff_bars, pat, rng)
                _apply_part_rest_mask(
                    part_measures_list[idx],
                    divisions=part_divisions[idx],
                    time_sigs=chosen_ts_seq,
                    rest_mask=mask,
                    mark_staff_hidden=False,
                    n_staves=part_n_staves[idx],
                )
                sparse_entry_patterns[idx] = pat

    for p_el in out_parts_els:
        out_root.append(p_el)

    xml_str = ET.tostring(out_root, encoding="unicode", xml_declaration=True)
    n_parts_out = len(out_parts_els)
    n_staves_out = sum(part_n_staves)
    all_sparse = set(cutaway_parts) | set(sparse_entry_parts)
    meta: Dict[str, Any] = {
        "n_parts": n_parts_out,
        "n_staves": n_staves_out,
        "n_bars": eff_bars,
        "time_sig": list(chosen_ts_seq[0]),
        "time_sigs": [list(ts) for ts in chosen_ts_seq],
        "is_mixed_meter": len(set(chosen_ts_seq)) > 1,
        "donor_count": len(donor_part_counts),
        "donor_work_ids": [dw.work_id for dw, _ in chosen_donors[: len(donor_part_counts)]],
        "donor_part_counts": donor_part_counts,
        "part_groups_preserved": part_groups_preserved,
        "has_transpose": has_transpose,
        "has_percussion_clef": has_percussion_clef,
        "cutaway_active": cutaway_active,
        "cutaway_parts": cutaway_parts,
        "cutaway_patterns": cutaway_patterns,
        "cutaway_frac": round(len(cutaway_parts) / max(1, n_parts_out), 4),
        "sparse_entry_parts": sparse_entry_parts,
        "sparse_entry_patterns": sparse_entry_patterns,
        "sparse_total_frac": round(len(all_sparse) / max(1, n_parts_out), 4),
    }
    return xml_str, meta

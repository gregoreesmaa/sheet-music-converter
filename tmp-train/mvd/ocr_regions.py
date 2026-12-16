"""11-class `ocr_regions[]` emitter and staff-safe upright OCR crop helper (Python).

Implements Spec §5.3.1:
  - Gear-2 `y_range_norm` band-to-page `[0, 1]^4` coordinate mapping
  - Band-seam union (`x_IoU >= 0.60`) for same-class/same-orientation boxes BEFORE class-aware NMS (`IoU >= 0.45`)
  - Layer-3 `<sys_lyr>` `(system_index, staff_index, verse)` partitioning via `@nidx` `ca_xy_stats` `E_x`
  - Layer-3 `<tempo>`/`<dir>`/`<reh>`/`<part_name>` musical anchoring + deduplication (`IoU >= 0.35` or containment `>= 0.60`)
  - `extract_clean_ocr_crop`: upright rotation (`90°`/`270°` -> `0°`) + `<1.5 ms` 1D horizontal
    morphological staff-line removal gated on BOTH 5-line horizontal comb `conf >= 0.25`
    AND vertical ink run-length `<= max(2, round(0.32 * sp_px))`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

BOILERPLATE_CLASSES = frozenset({"page_number"})

_L3_TAG_TO_CLS: Dict[str, str] = {
    "<tempo>": "tempo_prose",
    "<dir>": "verbal_directive_comment",
    "<reh>": "section_header",
    "<part_name>": "part_label",
    "<harm>": "verbal_directive_comment",
}

_LYR_AFFIX_MAP: Dict[str, str] = {
    "lyr-beg": "begin",
    "lyr-mid": "middle",
    "lyr-end": "end",
    "lyr-ext": "single",
}


def _is_lyric_open_tag(tok: str) -> bool:
    return tok == "<sys_lyr>" or (tok.startswith("<sys_lyr:") and tok.endswith(">"))


def _parse_lyric_tag_verse(open_tok: str) -> Optional[int]:
    if open_tok.startswith("<sys_lyr:") and open_tok.endswith(">"):
        inner = open_tok[len("<sys_lyr:") : -1].strip()
        if inner.startswith("v="):
            inner = inner[2:]
        elif inner.startswith("v"):
            inner = inner[1:]
        if inner.isdigit() and int(inner) >= 1:
            return int(inner)
    return None

_NOTE_DURATION_TOKENS = frozenset({
    "longa",
    "breve",
    "whole",
    "half",
    "quarter",
    "eighth",
    "16th",
    "32nd",
    "64th",
    "128th",
})

_L3_COMPAT_CLASSES: Dict[str, frozenset] = {
    "tempo_prose": frozenset({"tempo_prose", "verbal_directive_comment"}),
    "verbal_directive_comment": frozenset({"verbal_directive_comment", "tempo_prose", "section_header"}),
    "section_header": frozenset({"section_header", "verbal_directive_comment"}),
    "part_label": frozenset({"part_label"}),
    "lyric_block": frozenset({"lyric_block"}),
}


@dataclass
class CleanedCrop:
    """Result of `extract_clean_ocr_crop`."""

    image: np.ndarray
    upright_deg: int
    comb_conf: float
    staff_lines_removed: bool
    crossbar_pixels_preserved: int = 0
    expected_crossbar_pixels: int = 0


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else float(v))


def _box_area(b: Sequence[float]) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def _box_inter(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = _box_inter(a, b)
    if inter <= 0.0:
        return 0.0
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 1e-12 else 0.0


def _box_containment(a: Sequence[float], b: Sequence[float]) -> float:
    inter = _box_inter(a, b)
    if inter <= 0.0:
        return 0.0
    min_area = min(_box_area(a), _box_area(b))
    return inter / min_area if min_area > 1e-12 else 0.0


def _x_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    ix1 = min(float(a[2]), float(b[2]))
    inter = max(0.0, ix1 - ix0)
    if inter <= 0.0:
        return 0.0
    ux0 = min(float(a[0]), float(b[0]))
    ux1 = max(float(a[2]), float(b[2]))
    union = max(1e-12, ux1 - ux0)
    return inter / union


def _y_gap(a: Sequence[float], b: Sequence[float]) -> float:
    if float(a[3]) < float(b[1]):
        return float(b[1]) - float(a[3])
    if float(b[3]) < float(a[1]):
        return float(a[1]) - float(b[3])
    return 0.0


def _flatten_band_boxes(bands: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Map Gear-2 band-local boxes via `y_range_norm` into page `[0, 1]^4`."""
    flat: List[Dict[str, Any]] = []
    for band_idx, item in enumerate(bands or []):
        if "boxes" in item and "y_range_norm" in item:
            by0, by1 = float(item["y_range_norm"][0]), float(item["y_range_norm"][1])
            span_y = by1 - by0
            for raw in item["boxes"]:
                bx0, ly0, bx1, ly1 = [float(v) for v in raw["bbox"]]
                py0 = _clamp01(by0 + ly0 * span_y)
                py1 = _clamp01(by0 + ly1 * span_y)
                cls_name = str(raw["cls"])
                flat.append(
                    {
                        "cls": cls_name,
                        "orientation_deg": int(raw.get("orientation_deg", 0)),
                        "bbox": [_clamp01(bx0), py0, _clamp01(bx1), py1],
                        "conf": float(raw.get("conf", 1.0)),
                        "is_boilerplate": cls_name in BOILERPLATE_CLASSES,
                        "_band_idx": band_idx,
                    }
                )
        else:
            bx0, by0, bx1, by1 = [float(v) for v in item["bbox"]]
            cls_name = str(item["cls"])
            entry = {
                "cls": cls_name,
                "orientation_deg": int(item.get("orientation_deg", 0)),
                "bbox": [_clamp01(bx0), _clamp01(by0), _clamp01(bx1), _clamp01(by1)],
                "conf": float(item.get("conf", 1.0)),
                "is_boilerplate": cls_name in BOILERPLATE_CLASSES,
                "_band_idx": item.get("_band_idx", None),
            }
            if "omr_draft" in item:
                entry["omr_draft"] = item["omr_draft"]
            if "musical_anchor" in item:
                entry["musical_anchor"] = item["musical_anchor"]
            flat.append(entry)
    return flat


def _seam_union_boxes(
    boxes: List[Dict[str, Any]],
    seam_x_iou: float = 0.60,
    seam_y_gap: float = 0.02,
) -> List[Dict[str, Any]]:
    """Union same-class, same-orientation boxes straddling a Gear-2 band seam (`x_IoU >= 0.60`)."""
    merged = [dict(b, bbox=list(b["bbox"])) for b in boxes]
    changed = True
    while changed:
        changed = False
        out: List[Dict[str, Any]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                other = merged[j]
                if cur["cls"] != other["cls"] or cur["orientation_deg"] != other["orientation_deg"]:
                    continue
                # If both boxes carry explicit band indices, only seam-union across distinct bands
                bi, bj = cur.get("_band_idx"), other.get("_band_idx")
                if bi is not None and bj is not None and bi == bj:
                    continue
                if _x_iou(cur["bbox"], other["bbox"]) >= seam_x_iou and _y_gap(cur["bbox"], other["bbox"]) <= seam_y_gap:
                    cur["bbox"] = [
                        min(cur["bbox"][0], other["bbox"][0]),
                        min(cur["bbox"][1], other["bbox"][1]),
                        max(cur["bbox"][2], other["bbox"][2]),
                        max(cur["bbox"][3], other["bbox"][3]),
                    ]
                    cur["conf"] = max(cur["conf"], other["conf"])
                    cur["_band_idx"] = None
                    used[j] = True
                    changed = True
            out.append(cur)
        merged = out
    return merged


def _class_aware_nms(boxes: List[Dict[str, Any]], nms_iou: float = 0.45) -> List[Dict[str, Any]]:
    """Class-aware (and orientation-aware) greedy NMS."""
    by_group: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for b in boxes:
        key = (str(b["cls"]), int(b["orientation_deg"]))
        by_group.setdefault(key, []).append(b)

    kept: List[Dict[str, Any]] = []
    for group in by_group.values():
        group_sorted = sorted(group, key=lambda x: (-float(x["conf"]), x["bbox"][1], x["bbox"][0]))
        suppressed = [False] * len(group_sorted)
        for i in range(len(group_sorted)):
            if suppressed[i]:
                continue
            bi = group_sorted[i]
            kept.append(bi)
            for j in range(i + 1, len(group_sorted)):
                if not suppressed[j] and _box_iou(bi["bbox"], group_sorted[j]["bbox"]) >= nms_iou:
                    suppressed[j] = True
    return kept


def _is_note_onset_token(tok: str) -> bool:
    """Return True if `tok` represents a musical note onset in bekern (word-form or compact kern)."""
    if tok in _NOTE_DURATION_TOKENS:
        return True
    # Compact kern note like "4c", "4c4", "8g#", "16d-" (digits followed by pitch letter a-g/A-G, not 'r' rest)
    if len(tok) >= 2 and tok[0].isdigit():
        idx = 0
        while idx < len(tok) and tok[idx].isdigit():
            idx += 1
        if idx < len(tok) and tok[idx] in "abcdefgABCDEFG":
            return True
    return False


def _parse_verse_token(tok: str) -> Optional[int]:
    """Parse verse prefix token in either `v1` or `v=1` form."""
    if tok.startswith("v=") and tok[2:].isdigit():
        return int(tok[2:])
    if tok.startswith("v") and tok[1:].isdigit():
        return int(tok[1:])
    return None


def _normalize_sys_y_bands(sys_y_norms: Optional[Sequence[Any]]) -> List[Tuple[float, float]]:
    """Convert `sys_y_norms` (list of center floats or `(y0, y1)` pairs) into clamped `(y_top, y_bot)` bands."""
    if not sys_y_norms:
        return []
    first = sys_y_norms[0]
    if isinstance(first, (tuple, list)) and len(first) >= 2:
        bands: List[Tuple[float, float]] = []
        for item in sys_y_norms:
            y0 = _clamp01(float(item[0]))
            y1 = _clamp01(float(item[1]))
            if y1 < y0:
                y0, y1 = y1, y0
            if y1 - y0 < 0.01:
                y1 = _clamp01(y0 + 0.02)
            bands.append((y0, y1))
        return bands

    centers = [_clamp01(float(v)) for v in sys_y_norms]
    if len(centers) >= 2:
        gaps = [centers[k + 1] - centers[k] for k in range(len(centers) - 1) if centers[k + 1] > centers[k]]
        spacing = float(np.median(gaps)) if gaps else 0.18
    else:
        spacing = min(0.22, max(0.12, 0.5 * (1.0 - centers[0])))
    half_h = min(0.055, max(0.018, 0.28 * spacing))
    bands = []
    for k, yc in enumerate(centers):
        y_top = _clamp01(yc - half_h)
        y_bot = _clamp01(yc + half_h)
        if k > 0:
            mid_prev = 0.5 * (centers[k - 1] + yc)
            if y_top < mid_prev:
                y_top = _clamp01(mid_prev)
        if k + 1 < len(centers):
            mid_next = 0.5 * (yc + centers[k + 1])
            if y_bot > mid_next:
                y_bot = _clamp01(mid_next)
        if y_bot - y_top < 0.01:
            y_bot = _clamp01(y_top + 0.02)
        bands.append((y_top, y_bot))
    return bands


def _estimate_lyric_corridor_y(
    y_top: float,
    y_bot: float,
    below_limit: float,
    *,
    staff_index: int = 0,
    n_staves: int = 1,
    verse: int = 1,
) -> Tuple[float, float]:
    """Compute normalized ``(y0, y1)`` lyric corridor for ``staff_index`` in an ``n_staves`` system.

    For non-bottom staves (``staff_index < n_staves - 1``, e.g. Voice in a 3-staff
    Voice+Piano system), places the corridor directly below staff ``staff_index``
    inside ``[y_top, y_bot]`` instead of below the Piano bass staff.
    For the bottom staff (``staff_index == n_staves - 1`` or single-staff systems),
    places the corridor directly below ``y_bot`` with generous ``0.045–0.060`` page height.
    """
    h_sys = max(0.025, float(y_bot) - float(y_top))
    ns = max(1, int(n_staves))
    s_idx = max(0, min(ns - 1, int(staff_index)))
    v = max(1, int(verse))

    if s_idx < ns - 1:
        staff_h = h_sys / float(ns)
        base_y0 = float(y_top) + (float(s_idx) + 0.58) * staff_h
        base_y1 = float(y_top) + (float(s_idx) + 1.28) * staff_h
        max_y = _clamp01(float(y_bot) + 0.05)
        if v > 1:
            v_step = min(0.022, max(0.010, 0.30 * staff_h))
            y0 = base_y0 + float(v - 1) * v_step
            y1 = max(base_y1, y0 + max(0.025, 0.55 * staff_h))
        else:
            y0 = base_y0
            y1 = base_y1
        y0 = _clamp01(max(float(y_top), min(max_y, y0)))
        y1 = _clamp01(max(y0, min(max_y, y1)))
        if y1 - y0 < 0.020:
            y1 = _clamp01(min(max_y, y0 + 0.025))
            if y1 - y0 < 0.020:
                y0 = _clamp01(max(float(y_top), y1 - 0.025))
        return y0, y1

    # Bottom staff (or single-staff system): generous 0.045-0.060 corridor below y_bot
    verse_h = min(0.060, max(0.045, 0.45 * h_sys))
    v_step = min(verse_h, 0.035)
    y0 = _clamp01(float(y_bot) + float(v - 1) * v_step)
    y1 = _clamp01(min(float(below_limit), y0 + verse_h))
    if y1 - y0 < 0.020:
        y0 = _clamp01(min(float(y_bot), 0.96))
        y1 = _clamp01(min(1.0, y0 + 0.040))
    return y0, y1


def estimate_span_bboxes_from_sys_y(
    tokens: Sequence[str],
    sys_y_norms: Optional[Sequence[Any]],
) -> Dict[str, Any]:
    """Estimate musically-grounded `[x0, y0, x1, y1]` bboxes & per-syllable `x_norm`s from `sys_y_norms`.

    Accepts `sys_y_norms` as either:
      - a sequence of system vertical center floats `[yc_0, yc_1, ...]`, or
      - a sequence of `(y0, y1)` normalized vertical band pairs `[(y0, y1), ...]`.

    Spatial rules per Layer-3 tag on system `s` with vertical band `(y_top, y_bot)`:
      - `<part_name>`: left margin of system `s` (`x in [0.0, 0.20]`, `y` band of system `s`)
      - `<tempo>` / `<reh>`: top band above system `s` at note/measure `x` fraction
      - `<harm>`: top band above system `s` at note/measure `x` fraction
      - `<dir>`: band below system `s` (or above if near bottom edge) at note/measure `x` fraction
      - `<sys_lyr>`: lyric strip below `staff_index` inside system `s` (for non-bottom staves
        of multi-staff systems) or below `y_bot` (for bottom/single-staff systems), with
        per-syllable `x_norm` estimated from note-index fraction in the system.
    """
    sys_bands = _normalize_sys_y_bands(sys_y_norms)
    if not tokens or not sys_bands:
        return {"spans": {}, "syllable_x_norms": {}}

    # Pass 1: count measures, staves, & notes per system, and record each Layer-3 span's musical coordinates.
    n_measures_in_sys: Dict[int, int] = {}
    n_notes_in_sys: Dict[int, int] = {}
    n_staves_in_sys: Dict[int, int] = {}
    max_nidx_in_sys: Dict[int, int] = {}
    span_records: List[Dict[str, Any]] = []

    sys_idx = 0
    seen_non_header = False
    m_in_sys = 0
    note_in_sys = 0
    cur_measure_staves = 1
    span_idx = 0
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        if tok.startswith("<schema:"):
            i += 1
            continue
        if tok == "<sys>":
            if seen_non_header:
                n_measures_in_sys[sys_idx] = max(1, m_in_sys + 1)
                n_notes_in_sys[sys_idx] = max(n_notes_in_sys.get(sys_idx, 0), note_in_sys)
                n_staves_in_sys[sys_idx] = max(n_staves_in_sys.get(sys_idx, 1), cur_measure_staves)
                sys_idx += 1
                m_in_sys = 0
                note_in_sys = 0
                cur_measure_staves = 1
            i += 1
            continue
        seen_non_header = True
        if tok == "<staff>" or (tok.startswith("<staff:") and tok.endswith(">")):
            cur_measure_staves += 1
            i += 1
            continue
        if tok.startswith("bar") and tok != "bar-rest":
            n_staves_in_sys[sys_idx] = max(n_staves_in_sys.get(sys_idx, 1), cur_measure_staves)
            cur_measure_staves = 1
            m_in_sys += 1
            i += 1
            continue
        if tok in _L3_TAG_TO_CLS or _is_lyric_open_tag(tok):
            open_tok = tok
            j = i + 1
            body: List[str] = []
            while j < n and tokens[j] != "</text_span>":
                body.append(tokens[j])
                j += 1
            cur_span = span_idx
            span_idx += 1
            i = j + 1 if j < n else n

            verse = 1
            anchor_nidx: Optional[int] = None
            lyr_nidxs: List[int] = []
            if _is_lyric_open_tag(open_tok):
                tag_v = _parse_lyric_tag_verse(open_tok)
                if tag_v is not None:
                    verse = tag_v
                k = 0
                if body:
                    parsed_v = _parse_verse_token(body[0])
                    if parsed_v is not None:
                        verse = parsed_v
                        k = 1
                while k < len(body):
                    if body[k].startswith("@") and body[k][1:].isdigit():
                        ni = int(body[k][1:])
                        lyr_nidxs.append(ni)
                        max_nidx_in_sys[sys_idx] = max(max_nidx_in_sys.get(sys_idx, -1), ni)
                    k += 1
            else:
                for bt in body:
                    if bt.startswith("@") and bt[1:].isdigit() and anchor_nidx is None:
                        anchor_nidx = int(bt[1:])
                        max_nidx_in_sys[sys_idx] = max(max_nidx_in_sys.get(sys_idx, -1), anchor_nidx)
                        break

            span_records.append(
                {
                    "span_index": cur_span,
                    "open_tok": open_tok,
                    "sys_idx": sys_idx,
                    "m_in_sys": m_in_sys,
                    "note_in_sys": note_in_sys,
                    "anchor_nidx": anchor_nidx,
                    "verse": verse,
                    "lyr_nidxs": lyr_nidxs,
                }
            )
            continue

        if _is_note_onset_token(tok):
            note_in_sys += 1
        i += 1

    # Finalize counts for the last system
    n_measures_in_sys[sys_idx] = max(1, m_in_sys + 1)
    n_notes_in_sys[sys_idx] = max(n_notes_in_sys.get(sys_idx, 0), note_in_sys)
    n_staves_in_sys[sys_idx] = max(n_staves_in_sys.get(sys_idx, 1), cur_measure_staves)

    # Pass 2: compute normalized [x0, y0, x1, y1] bboxes for each span and syllable x_norm.
    spans_out: Dict[int, Dict[str, Any]] = {}
    syllable_x_norms: Dict[Tuple[int, int], float] = {}

    for rec in span_records:
        cur_span = rec["span_index"]
        open_tok = rec["open_tok"]
        raw_s = rec["sys_idx"]
        s = min(max(0, raw_s), len(sys_bands) - 1)
        y_top, y_bot = sys_bands[s]
        h_sys = max(0.025, y_bot - y_top)

        # Headroom above / below system s bounded by neighboring systems
        above_limit = sys_bands[s - 1][1] if s > 0 else 0.0
        below_limit = sys_bands[s + 1][0] if s + 1 < len(sys_bands) else 1.0
        margin_above = min(0.055, max(0.022, 0.55 * h_sys))
        margin_below = min(0.055, max(0.022, 0.55 * h_sys))

        n_meas = max(1, n_measures_in_sys.get(raw_s, 1))
        n_notes = max(1, n_notes_in_sys.get(raw_s, 0), max_nidx_in_sys.get(raw_s, -1) + 1)
        n_staves = max(1, n_staves_in_sys.get(raw_s, 1))
        m_frac = min(0.95, float(rec["m_in_sys"]) / float(n_meas))

        if open_tok == "<part_name>":
            x0, x1 = 0.0, 0.20
            y0 = _clamp01(max(above_limit, y_top - 0.15 * h_sys))
            y1 = _clamp01(min(below_limit, y_bot + 0.15 * h_sys))
            if y1 - y0 < 0.015:
                y0 = _clamp01(y_top)
                y1 = _clamp01(max(y_bot, y0 + 0.02))
            bbox = [x0, y0, x1, y1]

        elif open_tok in ("<tempo>", "<reh>"):
            if rec["anchor_nidx"] is not None:
                x_frac = min(0.98, float(rec["anchor_nidx"]) / float(n_notes))
            else:
                x_frac = m_frac
            x_anchor = 0.08 + x_frac * 0.86
            if open_tok == "<tempo>":
                x0 = _clamp01(max(0.06, x_anchor - 0.02))
                x1 = _clamp01(min(0.98, x_anchor + 0.32))
            else:
                x0 = _clamp01(max(0.04, x_anchor - 0.03))
                x1 = _clamp01(min(0.98, x_anchor + 0.09))
            y0 = _clamp01(max(above_limit, y_top - margin_above))
            y1 = _clamp01(min(y_bot, y_top + min(0.015, 0.10 * h_sys)))
            if y1 - y0 < 0.015:
                y0 = _clamp01(max(0.0, y1 - 0.025))
            bbox = [x0, y0, x1, y1]

        elif open_tok == "<harm>":
            if rec["anchor_nidx"] is not None:
                x_frac = min(0.98, float(rec["anchor_nidx"]) / float(n_notes))
            else:
                x_frac = m_frac
            x_anchor = 0.06 + x_frac * 0.88
            x0 = _clamp01(max(0.02, x_anchor - 0.03))
            x1 = _clamp01(min(0.98, x_anchor + 0.15))
            y0 = _clamp01(max(above_limit, y_top - margin_above))
            y1 = _clamp01(min(y_bot, y_top + min(0.015, 0.10 * h_sys)))
            if y1 - y0 < 0.015:
                y0 = _clamp01(max(0.0, y1 - 0.025))
            bbox = [x0, y0, x1, y1]

        elif open_tok == "<dir>":
            if rec["anchor_nidx"] is not None:
                x_frac = min(0.98, float(rec["anchor_nidx"]) / float(n_notes))
            else:
                x_frac = m_frac
            x_anchor = 0.06 + x_frac * 0.88
            x0 = _clamp01(max(0.02, x_anchor - 0.04))
            x1 = _clamp01(min(0.98, x_anchor + 0.22))
            # Place below system s by default; fall back above if system sits right at bottom edge
            if below_limit - y_bot >= 0.015:
                y0 = _clamp01(max(y_top, y_bot - 0.08 * h_sys))
                y1 = _clamp01(min(below_limit, y_bot + margin_below))
            else:
                y0 = _clamp01(max(above_limit, y_top - margin_above))
                y1 = _clamp01(min(y_bot, y_top + 0.10 * h_sys))
            if y1 - y0 < 0.015:
                y1 = _clamp01(min(1.0, y0 + 0.025))
            bbox = [x0, y0, x1, y1]

        else:  # "<sys_lyr>"
            verse = max(1, int(rec["verse"]))
            y0, y1 = _estimate_lyric_corridor_y(
                y_top,
                y_bot,
                below_limit,
                staff_index=0,
                n_staves=n_staves,
                verse=verse,
            )
            bbox = [0.05, y0, 0.96, y1]
            for ni in rec["lyr_nidxs"]:
                x_frac = min(0.98, float(ni) / float(n_notes))
                syllable_x_norms[(cur_span, ni)] = _clamp01(0.06 + x_frac * 0.88)

        spans_out[cur_span] = {
            "norm_bbox": bbox,
            "system_index": s,
            "n_staves": n_staves,
            "sys_band": (y_top, y_bot),
            "below_limit": below_limit,
        }

    return {"spans": spans_out, "syllable_x_norms": syllable_x_norms}


def _extract_layer3_regions(
    tokens: Sequence[str],
    ca_xy_stats: Optional[Dict[str, Any]],
    sys_y_norms: Optional[Sequence[Any]] = None,
) -> List[Dict[str, Any]]:
    """Parse Layer-3 `<sys_lyr>`, `<tempo>`, `<dir>`, `<reh>`, `<part_name>`, `<harm>` spans into anchored regions."""
    if not tokens:
        return []
    notes_map = (ca_xy_stats or {}).get("notes", {}) if isinstance(ca_xy_stats, dict) else {}
    spans_map = (ca_xy_stats or {}).get("spans", {}) if isinstance(ca_xy_stats, dict) else {}
    sys_y_est = estimate_span_bboxes_from_sys_y(tokens, sys_y_norms) if sys_y_norms else {"spans": {}, "syllable_x_norms": {}}
    sys_y_spans = sys_y_est["spans"]
    sys_y_syl_x = sys_y_est["syllable_x_norms"]

    def _lookup(mapping: Dict[Any, Any], idx: int) -> Optional[Dict[str, Any]]:
        if idx in mapping:
            return mapping[idx]
        if str(idx) in mapping:
            return mapping[str(idx)]
        return None

    l3_regions: List[Dict[str, Any]] = []
    sys_idx = 0
    seen_non_header = False
    measure = 1
    span_idx = 0
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        if tok.startswith("<schema:"):
            i += 1
            continue
        if tok == "<sys>":
            if seen_non_header:
                sys_idx += 1
            i += 1
            continue
        seen_non_header = True
        if tok.startswith("bar") and tok != "bar-rest":
            measure += 1
            i += 1
            continue

        if tok in _L3_TAG_TO_CLS or _is_lyric_open_tag(tok):
            open_tok = tok
            j = i + 1
            body: List[str] = []
            while j < n and tokens[j] != "</text_span>":
                body.append(tokens[j])
                j += 1
            cur_span_idx = span_idx
            span_stat = _lookup(spans_map, cur_span_idx)
            sys_y_span = sys_y_spans.get(cur_span_idx)
            span_idx += 1
            i = j + 1 if j < n else n

            if _is_lyric_open_tag(open_tok):
                # Parse verse (`<sys_lyr:v=2>` / `v1` / `v=1`) and (@nidx, text) pairs
                verse = _parse_lyric_tag_verse(open_tok) or 1
                k = 0
                if body:
                    parsed_v = _parse_verse_token(body[0])
                    if parsed_v is not None:
                        verse = parsed_v
                        k = 1
                # Partition by (system_index, staff_index, verse)
                partitions: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}
                prev_ended_hyphen: Dict[Tuple[int, int, int], bool] = {}

                while k < len(body):
                    if body[k].startswith("@") and body[k][1:].isdigit():
                        nidx = int(body[k][1:])
                        k += 1
                        parts: List[str] = []
                        while k < len(body) and not (body[k].startswith("@") and body[k][1:].isdigit()):
                            parts.append(body[k])
                            k += 1

                        explicit_affix: Optional[str] = None
                        clean_parts: List[str] = []
                        for p in parts:
                            if p in _LYR_AFFIX_MAP:
                                if p != "lyr-ext" or explicit_affix is None:
                                    explicit_affix = _LYR_AFFIX_MAP[p]
                            else:
                                clean_parts.append(p)
                        draft = " ".join(clean_parts).strip()

                        nstat = _lookup(notes_map, nidx) or {}
                        s_sys = int(nstat.get("system_index", sys_idx))
                        s_staff = int(nstat.get("staff_index", 0))
                        pkey = (s_sys, s_staff, verse)

                        if explicit_affix is not None:
                            affix = explicit_affix
                            prev_ended_hyphen[pkey] = explicit_affix in ("begin", "middle")
                        else:
                            prev_hyph = prev_ended_hyphen.get(pkey, False)
                            starts_hyph = draft.startswith("-")
                            ends_hyph = draft.endswith("-")
                            if (prev_hyph or starts_hyph) and ends_hyph:
                                affix = "middle"
                            elif ends_hyph:
                                affix = "begin"
                            elif prev_hyph or starts_hyph:
                                affix = "end"
                            else:
                                affix = "single"
                            prev_ended_hyphen[pkey] = ends_hyph

                        if "E_x" in nstat:
                            x_norm = float(nstat["E_x"])
                        elif (cur_span_idx, nidx) in sys_y_syl_x:
                            x_norm = float(sys_y_syl_x[(cur_span_idx, nidx)])
                        else:
                            x_norm = 0.0

                        partitions.setdefault(pkey, []).append(
                            {
                                "note_index": nidx,
                                "measure": int(nstat.get("measure", max(1, measure - 1))),
                                "beat_num": int(nstat.get("beat_num", 0)),
                                "beat_den": int(nstat.get("beat_den", 1)),
                                "x_norm": x_norm,
                                "syllable_affix": affix,
                                "omr_draft": draft,
                            }
                        )
                    else:
                        k += 1

                for (s_sys, s_staff, s_verse), syls in partitions.items():
                    if span_stat and "norm_bbox" in span_stat:
                        bbox = [_clamp01(float(v)) for v in span_stat["norm_bbox"]]
                        is_dummy = False
                    elif sys_y_span and "norm_bbox" in sys_y_span:
                        if s_staff != 0 and "sys_band" in sys_y_span:
                            sb_top, sb_bot = sys_y_span["sys_band"]
                            ly0, ly1 = _estimate_lyric_corridor_y(
                                sb_top,
                                sb_bot,
                                float(sys_y_span.get("below_limit", 1.0)),
                                staff_index=s_staff,
                                n_staves=int(sys_y_span.get("n_staves", 1)),
                                verse=s_verse,
                            )
                            bbox = [0.05, ly0, 0.96, ly1]
                        else:
                            bbox = [_clamp01(float(v)) for v in sys_y_span["norm_bbox"]]
                        is_dummy = False
                    else:
                        xs = [s["x_norm"] for s in syls]
                        x0 = _clamp01(min(xs) - 0.02) if xs else 0.0
                        x1 = _clamp01(max(xs) + 0.05) if xs else 1.0
                        bbox = [x0, 0.0, x1, 0.05]
                        is_dummy = True
                    l3_regions.append(
                        {
                            "cls": "lyric_block",
                            "orientation_deg": 0,
                            "bbox": bbox,
                            "conf": float((span_stat or {}).get("conf", 0.90)),
                            "is_boilerplate": False,
                            "is_dummy_bbox": is_dummy,
                            "omr_draft": " ".join(s["omr_draft"] for s in syls),
                            "musical_anchor": {
                                "span_index": cur_span_idx,
                                "system_index": s_sys,
                                "staff_index": s_staff,
                                "verse": s_verse,
                                "syllables": syls,
                            },
                        }
                    )
            else:
                cls_name = _L3_TAG_TO_CLS[open_tok]
                anchor_nidx: Optional[int] = None
                text_parts: List[str] = []
                for bt in body:
                    if bt.startswith("@") and bt[1:].isdigit() and anchor_nidx is None:
                        anchor_nidx = int(bt[1:])
                    else:
                        text_parts.append(bt)
                draft = " ".join(text_parts).strip()
                nstat = _lookup(notes_map, anchor_nidx) if anchor_nidx is not None else None
                m_num = int((nstat or {}).get("measure", max(1, measure - 1)))
                b_num = int((nstat or {}).get("beat_num", 0))
                b_den = int((nstat or {}).get("beat_den", 1))
                part_id = str((nstat or {}).get("part_id", "P1"))
                s_sys = int((nstat or {}).get("system_index", sys_idx))
                if span_stat and "norm_bbox" in span_stat:
                    bbox = [_clamp01(float(v)) for v in span_stat["norm_bbox"]]
                    is_dummy = False
                elif nstat is not None:
                    ex = float(nstat.get("E_x", 0.1))
                    ey = float(nstat.get("E_y", 0.1))
                    bbox = [_clamp01(ex - 0.05), _clamp01(ey - 0.03), _clamp01(ex + 0.10), _clamp01(ey + 0.02)]
                    is_dummy = False
                elif sys_y_span and "norm_bbox" in sys_y_span:
                    bbox = [_clamp01(float(v)) for v in sys_y_span["norm_bbox"]]
                    is_dummy = False
                else:
                    bbox = [0.0, 0.0, 0.1, 0.05]
                    is_dummy = True
                l3_regions.append(
                    {
                        "cls": cls_name,
                        "orientation_deg": 0,
                        "bbox": bbox,
                        "conf": float((span_stat or {}).get("conf", 0.90)),
                        "is_boilerplate": False,
                        "is_dummy_bbox": is_dummy,
                        "omr_draft": draft,
                        "musical_anchor": {
                            "span_index": cur_span_idx,
                            "system_index": s_sys,
                            "part_id": part_id,
                            "measure": m_num,
                            "beat_num": b_num,
                            "beat_den": b_den,
                            "tag": open_tok,
                        },
                    }
                )
            continue

        i += 1

    return l3_regions


def _dedup_against_layer3(
    head_boxes: List[Dict[str, Any]],
    l3_regions: List[Dict[str, Any]],
    l3_iou: float = 0.35,
    l3_containment: float = 0.60,
) -> List[Dict[str, Any]]:
    """Deduplicate ProseLayoutHead boxes against Layer-3 spans (`IoU >= 0.35` or containment `>= 0.60`)."""
    out: List[Dict[str, Any]] = []
    matched_l3 = [False] * len(l3_regions)

    for hb in head_boxes:
        best_j = -1
        best_score = 0.0
        compat = _L3_COMPAT_CLASSES.get(hb["cls"], frozenset({hb["cls"]}))
        for j, l3 in enumerate(l3_regions):
            if matched_l3[j] or l3["cls"] not in compat:
                continue
            iou = _box_iou(hb["bbox"], l3["bbox"])
            cont = _box_containment(hb["bbox"], l3["bbox"])
            if iou >= l3_iou or cont >= l3_containment:
                score = max(iou, cont)
                if score > best_score:
                    best_score = score
                    best_j = j
        clean_hb = {k: v for k, v in hb.items() if not k.startswith("_")}
        clean_hb["is_dummy_bbox"] = False
        if best_j >= 0:
            matched_l3[best_j] = True
            l3 = l3_regions[best_j]
            clean_hb["musical_anchor"] = l3["musical_anchor"]
            if "omr_draft" in l3:
                clean_hb["omr_draft"] = l3["omr_draft"]
            clean_hb["conf"] = max(float(clean_hb["conf"]), float(l3["conf"]))
        out.append(clean_hb)

    for j, l3 in enumerate(l3_regions):
        if not matched_l3[j]:
            out.append({k: v for k, v in l3.items() if not k.startswith("_")})

    out.sort(key=lambda r: (r["bbox"][1], r["bbox"][0], r["cls"]))
    return out


def emit_ocr_regions(
    bands: Sequence[Dict[str, Any]],
    tokens: Optional[Sequence[str]] = None,
    ca_xy_stats: Optional[Dict[str, Any]] = None,
    content_hw_px: Optional[Tuple[int, int]] = None,
    *,
    sys_y_norms: Optional[Sequence[Any]] = None,
    seam_x_iou: float = 0.60,
    seam_y_gap: float = 0.02,
    nms_iou: float = 0.45,
    l3_iou: float = 0.35,
    l3_containment: float = 0.60,
) -> List[Dict[str, Any]]:
    """Emit deduplicated, musically-anchored 11-class `ocr_regions[]`."""
    _ = content_hw_px  # Normalized [0, 1]^4 coords are already content-relative
    flat = _flatten_band_boxes(bands)
    unioned = _seam_union_boxes(flat, seam_x_iou=seam_x_iou, seam_y_gap=seam_y_gap)
    nms_kept = _class_aware_nms(unioned, nms_iou=nms_iou)
    l3_regions = _extract_layer3_regions(tokens or [], ca_xy_stats, sys_y_norms=sys_y_norms)
    return _dedup_against_layer3(nms_kept, l3_regions, l3_iou=l3_iou, l3_containment=l3_containment)


def _rotate_upright(img: np.ndarray, orientation_deg: int) -> np.ndarray:
    deg = int(orientation_deg) % 360
    if deg == 90:
        return np.rot90(img, k=1).copy()
    if deg == 270:
        return np.rot90(img, k=3).copy()
    return img.copy()


def _estimate_5line_comb_conf(ink_mask: np.ndarray, sp_px: float) -> float:
    """Fast 1D horizontal projection 5-line comb detector returning confidence in [0, 1]."""
    h, w = ink_mask.shape
    if h < int(round(4.0 * sp_px)) + 2 or w < 8 or sp_px <= 1.0:
        return 0.0
    row_density = ink_mask.mean(axis=1).astype(np.float32)
    step = float(sp_px)
    max_y0 = h - 1 - int(round(4.0 * step))
    if max_y0 <= 0:
        return 0.0
    best = 0.0
    for y0 in range(max_y0 + 1):
        # Average ink density at the 5 expected staff line rows minus midpoint valley density
        line_sum = 0.0
        valley_sum = 0.0
        for k in range(5):
            yr = min(h - 1, max(0, int(round(y0 + k * step))))
            # Allow ±1 px jitter per line
            line_sum += float(row_density[max(0, yr - 1) : min(h, yr + 2)].max())
            if k < 4:
                yv = min(h - 1, max(0, int(round(y0 + (k + 0.5) * step))))
                valley_sum += float(row_density[yv])
        score = (line_sum / 5.0) - (valley_sum / 4.0)
        if score > best:
            best = score
    return float(max(0.0, min(1.0, best)))


def _horiz_opening_1d(ink: np.ndarray, length: int) -> np.ndarray:
    """Fast O(H*W) 1D horizontal morphological opening (keeps horizontal ink runs >= `length`)."""
    h, w = ink.shape
    if length <= 1 or w < length:
        return np.zeros_like(ink, dtype=bool)
    # Compute horizontal run lengths via cumulative sum of non-ink gaps
    out = np.zeros((h, w), dtype=bool)
    for y in range(h):
        row = ink[y]
        if not row.any():
            continue
        # Find contiguous True runs
        padded = np.empty(w + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = row
        padded[-1] = 0
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        for s, e in zip(starts, ends):
            if (e - s) >= length:
                out[y, s:e] = True
    return out


def _vertical_run_lengths(ink: np.ndarray) -> np.ndarray:
    """Compute the full vertical contiguous ink run-length at every ink pixel."""
    h, w = ink.shape
    vrun = np.zeros((h, w), dtype=np.int32)
    for x in range(w):
        col = ink[:, x]
        if not col.any():
            continue
        padded = np.empty(h + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = col
        padded[-1] = 0
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        for s, e in zip(starts, ends):
            vrun[s:e, x] = int(e - s)
    return vrun


def extract_clean_ocr_crop(
    image: np.ndarray,
    region: Optional[Dict[str, Any]] = None,
    sp_px: float = 12.0,
    *,
    orientation_deg: Optional[int] = None,
    comb_conf: Optional[float] = None,
    ink_thresh: int = 160,
    expected_preserve_mask: Optional[np.ndarray] = None,
) -> CleanedCrop:
    """Crop (if `region` has `bbox`), rotate upright (`90°`/`270°` -> `0°`), and strip staff lines safely.

    Staff-line removal is gated on BOTH:
      1. 5-line horizontal comb `conf >= 0.25`
      2. Vertical ink run-length `<= max(2, round(0.32 * sp_px))`
      3. Horizontal contiguous run-length `>= max(10, round(2.0 * sp_px))` (1D horizontal opening)
    so hyphens, em-dashes, `=`, and letter crossbars (e.g. `'t'`) are preserved.
    """
    crop = np.asarray(image)
    if region is not None and "bbox" in region and region["bbox"] is not None:
        h_img, w_img = crop.shape[:2]
        if h_img > 0 and w_img > 0:
            x0 = max(0, min(w_img - 1, int(round(float(region["bbox"][0]) * w_img))))
            y0 = max(0, min(h_img - 1, int(round(float(region["bbox"][1]) * h_img))))
            x1 = max(x0 + 1, min(w_img, int(round(float(region["bbox"][2]) * w_img))))
            y1 = max(y0 + 1, min(h_img, int(round(float(region["bbox"][3]) * h_img))))
            crop = crop[y0:y1, x0:x1]

    orient = int(orientation_deg) if orientation_deg is not None else int((region or {}).get("orientation_deg", 0))
    upright = _rotate_upright(crop, orient)

    if upright.ndim == 3:
        gray = upright.mean(axis=2)
    else:
        gray = upright.astype(np.float32)

    ink = gray < float(ink_thresh)
    eff_comb_conf = float(comb_conf) if comb_conf is not None else _estimate_5line_comb_conf(ink, sp_px)

    removed = False
    cleaned = upright.copy()
    if eff_comb_conf >= 0.25 and ink.any():
        max_v_run = max(2, int(round(0.32 * float(sp_px))))
        min_h_run = max(10, int(round(2.0 * float(sp_px))))
        h_open = _horiz_opening_1d(ink, min_h_run)
        if h_open.any():
            v_run = _vertical_run_lengths(ink)
            staff_mask = h_open & (v_run > 0) & (v_run <= max_v_run)
            if staff_mask.any():
                bg_val = int(np.median(gray[~ink])) if (~ink).any() else 255
                if cleaned.ndim == 3:
                    cleaned[staff_mask] = bg_val
                else:
                    cleaned[staff_mask] = bg_val
                removed = True

    preserved_count = 0
    expected_count = 0
    if expected_preserve_mask is not None:
        mask = np.asarray(expected_preserve_mask, dtype=bool)
        expected_count = int(mask.sum())
        c_gray = cleaned.mean(axis=2) if cleaned.ndim == 3 else cleaned
        preserved_count = int((c_gray[mask] < float(ink_thresh)).sum())

    return CleanedCrop(
        image=cleaned,
        upright_deg=0,
        comb_conf=eff_comb_conf,
        staff_lines_removed=removed,
        crossbar_pixels_preserved=preserved_count,
        expected_crossbar_pixels=expected_count,
    )


def refresh_synthetic_l3_regions(
    regions: Sequence[Dict[str, Any]],
    tokens: Sequence[str],
    sys_y_norms: Optional[Sequence[Any]],
) -> List[Dict[str, Any]]:
    """Re-estimate synthetic ``sys_y_norms``-derived Layer-3 bboxes while preserving learned boxes.

    Used during ``--replay-ocr-from`` so cached ``decoded_bekern.jsonl`` rows benefit
    from updated multi-staff ``lyric_block`` and ``<tempo>``/``<reh>`` spatial geometry
    without discarding ``ProseLayoutHead`` detections.
    """
    if not regions or not tokens or not sys_y_norms:
        return [dict(r) for r in (regions or ())]
    est = estimate_span_bboxes_from_sys_y(tokens, sys_y_norms)
    est_spans = est.get("spans") or {}
    if not est_spans:
        return [dict(r) for r in regions]

    refreshed: List[Dict[str, Any]] = []
    for reg in regions:
        out_reg = dict(reg)
        anchor = out_reg.get("musical_anchor")
        if isinstance(anchor, dict) and "span_index" in anchor:
            sidx = int(anchor["span_index"])
            sp = est_spans.get(sidx)
            if sp and "norm_bbox" in sp:
                cls_name = str(out_reg.get("cls", ""))
                raw_bb = out_reg.get("bbox")
                is_synth_lyric = (
                    cls_name == "lyric_block"
                    and isinstance(raw_bb, (list, tuple))
                    and len(raw_bb) == 4
                    and abs(float(raw_bb[0]) - 0.05) <= 1e-3
                    and abs(float(raw_bb[2]) - 0.96) <= 1e-3
                )
                is_synth_l3 = (
                    cls_name in ("tempo_prose", "section_header", "verbal_directive_comment")
                    and abs(float(out_reg.get("conf", 0.0)) - 0.90) <= 1e-6
                )
                if is_synth_lyric:
                    s_staff = int(anchor.get("staff_index", 0))
                    s_verse = int(anchor.get("verse", 1))
                    if s_staff != 0 and "sys_band" in sp:
                        sb_top, sb_bot = sp["sys_band"]
                        ly0, ly1 = _estimate_lyric_corridor_y(
                            sb_top,
                            sb_bot,
                            float(sp.get("below_limit", 1.0)),
                            staff_index=s_staff,
                            n_staves=int(sp.get("n_staves", 1)),
                            verse=s_verse,
                        )
                        out_reg["bbox"] = [0.05, ly0, 0.96, ly1]
                    else:
                        out_reg["bbox"] = list(sp["norm_bbox"])
                elif is_synth_l3:
                    out_reg["bbox"] = list(sp["norm_bbox"])
        refreshed.append(out_reg)
    return refreshed

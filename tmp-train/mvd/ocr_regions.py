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
}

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


def _extract_layer3_regions(
    tokens: Sequence[str],
    ca_xy_stats: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Parse Layer-3 `<sys_lyr>`, `<tempo>`, `<dir>`, `<reh>`, `<part_name>` spans into anchored regions."""
    if not tokens:
        return []
    notes_map = (ca_xy_stats or {}).get("notes", {}) if isinstance(ca_xy_stats, dict) else {}
    spans_map = (ca_xy_stats or {}).get("spans", {}) if isinstance(ca_xy_stats, dict) else {}

    def _lookup(mapping: Dict[Any, Any], idx: int) -> Optional[Dict[str, Any]]:
        if idx in mapping:
            return mapping[idx]
        if str(idx) in mapping:
            return mapping[str(idx)]
        return None

    l3_regions: List[Dict[str, Any]] = []
    sys_idx = 0
    measure = 1
    span_idx = 0
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        if tok == "<sys>":
            sys_idx += 1
            i += 1
            continue
        if tok.startswith("bar") and tok != "bar-rest":
            measure += 1
            i += 1
            continue

        if tok in _L3_TAG_TO_CLS or tok == "<sys_lyr>":
            open_tok = tok
            j = i + 1
            body: List[str] = []
            while j < n and tokens[j] != "</text_span>":
                body.append(tokens[j])
                j += 1
            span_stat = _lookup(spans_map, span_idx)
            span_idx += 1
            i = j + 1 if j < n else n

            if open_tok == "<sys_lyr>":
                # Parse verse and (@nidx, text) pairs
                verse = 1
                k = 0
                if body and body[0].startswith("v") and body[0][1:].isdigit():
                    verse = int(body[0][1:])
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
                        draft = " ".join(parts).strip()
                        nstat = _lookup(notes_map, nidx) or {}
                        s_sys = int(nstat.get("system_index", sys_idx))
                        s_staff = int(nstat.get("staff_index", 0))
                        pkey = (s_sys, s_staff, verse)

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

                        partitions.setdefault(pkey, []).append(
                            {
                                "note_index": nidx,
                                "measure": int(nstat.get("measure", max(1, measure - 1))),
                                "beat_num": int(nstat.get("beat_num", 0)),
                                "beat_den": int(nstat.get("beat_den", 1)),
                                "x_norm": float(nstat.get("E_x", 0.0)),
                                "syllable_affix": affix,
                                "omr_draft": draft,
                            }
                        )
                    else:
                        k += 1

                for (s_sys, s_staff, s_verse), syls in partitions.items():
                    if span_stat and "norm_bbox" in span_stat:
                        bbox = [_clamp01(float(v)) for v in span_stat["norm_bbox"]]
                    else:
                        xs = [s["x_norm"] for s in syls]
                        x0 = _clamp01(min(xs) - 0.02) if xs else 0.0
                        x1 = _clamp01(max(xs) + 0.05) if xs else 1.0
                        bbox = [x0, 0.0, x1, 0.05]
                    l3_regions.append(
                        {
                            "cls": "lyric_block",
                            "orientation_deg": 0,
                            "bbox": bbox,
                            "conf": float((span_stat or {}).get("conf", 0.90)),
                            "is_boilerplate": False,
                            "omr_draft": " ".join(s["omr_draft"] for s in syls),
                            "musical_anchor": {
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
                if span_stat and "norm_bbox" in span_stat:
                    bbox = [_clamp01(float(v)) for v in span_stat["norm_bbox"]]
                elif nstat is not None:
                    ex = float(nstat.get("E_x", 0.1))
                    ey = float(nstat.get("E_y", 0.1))
                    bbox = [_clamp01(ex - 0.05), _clamp01(ey - 0.03), _clamp01(ex + 0.10), _clamp01(ey + 0.02)]
                else:
                    bbox = [0.0, 0.0, 0.1, 0.05]
                l3_regions.append(
                    {
                        "cls": cls_name,
                        "orientation_deg": 0,
                        "bbox": bbox,
                        "conf": float((span_stat or {}).get("conf", 0.90)),
                        "is_boilerplate": False,
                        "omr_draft": draft,
                        "musical_anchor": {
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
    l3_regions = _extract_layer3_regions(tokens or [], ca_xy_stats)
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
        x0 = max(0, min(w_img, int(round(float(region["bbox"][0]) * w_img))))
        y0 = max(0, min(h_img, int(round(float(region["bbox"][1]) * h_img))))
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

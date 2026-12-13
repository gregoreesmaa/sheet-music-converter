"""Resilient OCR-free multi-part packet & anthology splitter (`split_and_stitch_packet_pages`).

Implements Spec §5.3.2 & §5.3.3 (Review Focus #2):
  - Digital `"TACET"` vs scanned (`part_label >= 0.70` + centered `verbal_directive_comment >= 0.65`)
    `tacet_sheet` detection, internal movement TACET vs standalone `tacet_part` (`active_doc = None`)
  - Complete 4-branch `pending_non_music_pages` flush (`cover_pages`, `interior_prose_pages`, `back_matter_pages`)
  - `q_prev = last_music_page(active_doc)` open-bar / open-tie lock with `bar-light-heavy` + `title` + changed `part_label` override
  - Encoder-only + `q_prev` `<prev_state>` suppression with decoder-only re-run when split is declined
  - Confirmed Split (`active_doc is None`, `pending_cover_signal`, Rule A w/ multi-movement guard, Rule B)
  - L2-normalized `/8` `p3` `4x16` (`±1`-cell shift) ROI + ink-trimmed Sobel/luma cosine (`>= 0.70` -> `new_part` vs `new_work`)
  - `part_label` trailing-25% `2x` weighting + `<part_name>` edit distance
  - Post-stitch `flagged_measures[]` with document-global measure offsets & canonical `ScoreConversionResponse`.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_TACET_LINE_RE = re.compile(r"^\s*(?:[\w\s\.\-\(\)]{0,24}\b)?tacet\b(?:\s+[\w\s\.\-]{0,24})?\s*$", re.IGNORECASE)
_TRAILING_NUM_RE = re.compile(r"(?:\b(\d+|[ivxlcdm]+)\s*)$", re.IGNORECASE)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def _levenshtein(s1: str, s2: str) -> int:
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        curr = [i]
        for j, c2 in enumerate(s2, start=1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _pool_2d_grid(arr: np.ndarray, out_h: int = 4, out_w: int = 16) -> np.ndarray:
    """Average-pool `[C, H, W]` or `[H, W]` array into `[..., out_h, out_w]`."""
    squeeze = arr.ndim == 2
    x = arr[None, ...] if squeeze else arr
    c, h, w = x.shape
    out = np.zeros((c, out_h, out_w), dtype=np.float32)
    if h == 0 or w == 0:
        return out[0] if squeeze else out
    for oy in range(out_h):
        y0 = int(np.floor(oy * h / out_h))
        y1 = max(y0 + 1, int(np.ceil((oy + 1) * h / out_h)))
        y1 = min(h, y1)
        for ox in range(out_w):
            x0 = int(np.floor(ox * w / out_w))
            x1 = max(x0 + 1, int(np.ceil((ox + 1) * w / out_w)))
            x1 = min(w, x1)
            out[:, oy, ox] = x[:, y0:y1, x0:x1].mean(axis=(1, 2))
    return out[0] if squeeze else out


def _extract_p3_roi_vec(
    p3: np.ndarray,
    bbox: Sequence[float],
    dy: int = 0,
    dx: int = 0,
    trailing_2x: bool = False,
) -> np.ndarray:
    c, h3, w3 = p3.shape
    gx0 = max(0, min(w3 - 1, int(round(float(bbox[0]) * w3)) + dx))
    gy0 = max(0, min(h3 - 1, int(round(float(bbox[1]) * h3)) + dy))
    gx1 = max(gx0 + 1, min(w3, int(round(float(bbox[2]) * w3)) + dx))
    gy1 = max(gy0 + 1, min(h3, int(round(float(bbox[3]) * h3)) + dy))
    roi = p3[:, gy0:gy1, gx0:gx1].astype(np.float32)
    pooled = _pool_2d_grid(roi, 4, 16)  # [C, 4, 16]
    if trailing_2x:
        pooled[:, :, 12:] *= 2.0  # Weight trailing 25% width (cols 12..15) 2x
    vec = pooled.reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def _extract_sobel_luma_roi_vec(
    luma: np.ndarray,
    bbox: Sequence[float],
    trailing_2x: bool = False,
) -> np.ndarray:
    h, w = luma.shape[:2]
    x0 = max(0, min(w - 1, int(round(float(bbox[0]) * w))))
    y0 = max(0, min(h - 1, int(round(float(bbox[1]) * h))))
    x1 = max(x0 + 1, min(w, int(round(float(bbox[2]) * w))))
    y1 = max(y0 + 1, min(h, int(round(float(bbox[3]) * h))))
    crop = luma[y0:y1, x0:x1]
    if crop.ndim == 3:
        crop = crop.mean(axis=2)
    inv = np.clip((255.0 - crop.astype(np.float32)) / 255.0, 0.0, 1.0)
    # Ink-trim empty border margins
    row_ink = inv.mean(axis=1) > 0.02
    col_ink = inv.mean(axis=0) > 0.02
    if row_ink.any() and col_ink.any():
        ry = np.flatnonzero(row_ink)
        rx = np.flatnonzero(col_ink)
        inv = inv[ry[0] : ry[-1] + 1, rx[0] : rx[-1] + 1]

    # Simple Sobel gradient magnitude
    padded = np.pad(inv, ((1, 1), (1, 1)), mode="edge")
    gx = (
        -padded[:-2, :-2] + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2] + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2] + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:]
        + padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
    )
    mag = np.sqrt(gx * gx + gy * gy)
    p_inv = _pool_2d_grid(inv, 4, 16)
    p_mag = _pool_2d_grid(mag, 4, 16)
    if trailing_2x:
        p_inv[:, 12:] *= 2.0
        p_mag[:, 12:] *= 2.0
    vec = np.concatenate([p_inv.reshape(-1), p_mag.reshape(-1)])
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def _get_best_box(page: Dict[str, Any], cls_name: str, min_conf: float = 0.0) -> Optional[Dict[str, Any]]:
    best = None
    for b in page.get("prose_boxes") or []:
        if b.get("cls") == cls_name and float(b.get("conf", 0.0)) >= min_conf:
            if best is None or float(b.get("conf", 0.0)) > float(best.get("conf", 0.0)):
                best = b
    return best


def compute_title_roi_similarity(page_a: Dict[str, Any], page_b: Dict[str, Any]) -> Optional[float]:
    """L2-normalized `/8` `p3` `4x16` (`±1`-cell shift) ROI + ink-trimmed Sobel/luma cosine similarity."""
    sims: List[float] = []

    bbox_a = page_a.get("title_bbox") or (_get_best_box(page_a, "title") or {}).get("bbox")
    bbox_b = page_b.get("title_bbox") or (_get_best_box(page_b, "title") or {}).get("bbox")

    if page_a.get("p3") is not None and page_b.get("p3") is not None and bbox_a is not None and bbox_b is not None:
        p3_a = np.asarray(page_a["p3"], dtype=np.float32)
        p3_b = np.asarray(page_b["p3"], dtype=np.float32)
        va = _extract_p3_roi_vec(p3_a, bbox_a, dy=0, dx=0)
        best_p3 = -1.0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                vb = _extract_p3_roi_vec(p3_b, bbox_b, dy=dy, dx=dx)
                c = _cosine(va, vb)
                if c > best_p3:
                    best_p3 = c
        sims.append(best_p3)

    if (
        page_a.get("luma_image") is not None
        and page_b.get("luma_image") is not None
        and bbox_a is not None
        and bbox_b is not None
    ):
        sa = _extract_sobel_luma_roi_vec(np.asarray(page_a["luma_image"]), bbox_a)
        sb = _extract_sobel_luma_roi_vec(np.asarray(page_b["luma_image"]), bbox_b)
        sims.append(_cosine(sa, sb))

    if not sims and page_a.get("title_feature") is not None and page_b.get("title_feature") is not None:
        sims.append(
            _cosine(
                np.asarray(page_a["title_feature"], dtype=np.float32),
                np.asarray(page_b["title_feature"], dtype=np.float32),
            )
        )

    return float(sum(sims) / len(sims)) if sims else None


def _get_part_label_text(page: Dict[str, Any], min_conf: float = 0.70) -> Optional[str]:
    if page.get("part_label_text"):
        return str(page["part_label_text"]).strip()
    if page.get("part_name"):
        return str(page["part_name"]).strip()
    box = _get_best_box(page, "part_label", min_conf=min_conf)
    if box and box.get("text"):
        return str(box["text"]).strip()
    return None


def _has_explicit_part_label(page: Dict[str, Any], min_conf: float = 0.70) -> bool:
    if _get_best_box(page, "part_label", min_conf=min_conf) is not None:
        return True
    return bool(page.get("part_label_text") or page.get("part_name"))


def are_part_labels_same(page_a: Dict[str, Any], page_b: Dict[str, Any]) -> Optional[bool]:
    """Compare part labels using trailing-25% `2x` ROI weighting + `<part_name>` edit distance."""
    ta = _get_part_label_text(page_a)
    tb = _get_part_label_text(page_b)
    if ta is not None and tb is not None:
        na = " ".join(ta.lower().split())
        nb = " ".join(tb.lower().split())
        if na == nb:
            return True
        ma = _TRAILING_NUM_RE.search(na)
        mb = _TRAILING_NUM_RE.search(nb)
        if ma and mb and ma.group(1) != mb.group(1):
            return False
        dist = _levenshtein(na, nb)
        return (dist / max(len(na), len(nb), 1)) <= 0.20

    # Fallback to visual part_label ROI with trailing 25% weighted 2x
    ba = (_get_best_box(page_a, "part_label", 0.70) or {}).get("bbox")
    bb = (_get_best_box(page_b, "part_label", 0.70) or {}).get("bbox")
    if page_a.get("p3") is not None and page_b.get("p3") is not None and ba is not None and bb is not None:
        va = _extract_p3_roi_vec(np.asarray(page_a["p3"], dtype=np.float32), ba, trailing_2x=True)
        vb = _extract_p3_roi_vec(np.asarray(page_b["p3"], dtype=np.float32), bb, trailing_2x=True)
        return _cosine(va, vb) >= 0.80
    if page_a.get("part_label_feature") is not None and page_b.get("part_label_feature") is not None:
        return (
            _cosine(
                np.asarray(page_a["part_label_feature"], dtype=np.float32),
                np.asarray(page_b["part_label_feature"], dtype=np.float32),
            )
            >= 0.80
        )
    return None


def _is_page1_title(page: Dict[str, Any], is_music_page: bool = True) -> bool:
    """Page-1-geometry `title` masthead (`conf >= 0.65`, `bbox_h >= 1.6 * sp_px` or `sys1_y0` sinkage, excluding p.2+ running headers)."""
    tbox = _get_best_box(page, "title", min_conf=0.65)
    if tbox is None:
        return False
    bx0, by0, bx1, by1 = [float(v) for v in tbox["bbox"]]
    bh_norm = max(0.0, by1 - by0)
    page_h_px = float(page.get("page_height_px", 1000.0))
    sp_px = float(page.get("sp_px", 12.0))
    bh_px = bh_norm * page_h_px
    sys1_y0 = page.get("sys1_y0")

    # Exclude small running-header baselines when page_number >= 2 is present without sinkage
    pnum = page.get("page_number_val")
    if pnum is not None and int(pnum) >= 2 and bh_px < 1.6 * sp_px and (sys1_y0 is None or float(sys1_y0) < 0.14):
        return False

    if is_music_page:
        if sys1_y0 is not None and by0 > float(sys1_y0) + 0.02:
            return False
        return (bh_px >= 1.6 * sp_px) or (sys1_y0 is not None and float(sys1_y0) >= 0.14)
    return ((by0 + by1) * 0.5) < 0.65


def _is_digital_tacet(page: Dict[str, Any]) -> bool:
    lines = page.get("pdf_text_lines")
    if not lines:
        return False
    for line in lines:
        s = str(line).strip()
        if not s:
            continue
        # Exclude multi-sentence paragraphs
        if s.count(". ") >= 1 and len(s.split()) > 6:
            continue
        if len(s.split()) <= 6 and _TACET_LINE_RE.match(s):
            return True
    return False


def _is_scanned_tacet_candidate(page: Dict[str, Any]) -> bool:
    """0-system page lacking PDF text layer with top `part_label >= 0.70` + centered `verbal_directive_comment >= 0.65`."""
    if page.get("pdf_text_lines"):
        return False
    pl = _get_best_box(page, "part_label", min_conf=0.70)
    vd = _get_best_box(page, "verbal_directive_comment", min_conf=0.65)
    if pl is None or vd is None:
        return False
    y_center = 0.5 * (float(vd["bbox"][1]) + float(vd["bbox"][3]))
    return 0.25 <= y_center <= 0.75


def _is_blank_page(page: Dict[str, Any]) -> bool:
    return int(page.get("staff_count", 0)) == 0 and not (page.get("prose_boxes") or page.get("pdf_text_lines"))


def _has_opening_bar1_time(dec: Dict[str, Any]) -> bool:
    if "has_opening_bar1_time" in dec:
        return bool(dec["has_opening_bar1_time"])
    tokens = dec.get("tokens") or []
    for tok in tokens:
        if tok.startswith("bar") and tok != "bar-rest":
            return False
        if tok.startswith("time-"):
            return True
    return False


def _make_doc(
    doc_idx: int,
    work_group_id: int,
    split_reason: str,
    start_page: int,
    is_music_score: bool,
    part_label: Optional[str] = None,
    cover_pages: Optional[List[int]] = None,
    title_ref: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "document_index": doc_idx,
        "work_group_id": work_group_id,
        "split_reason": split_reason,
        "page_range": [start_page, start_page],
        "cover_pages": list(cover_pages or []),
        "interior_prose_pages": [],
        "back_matter_pages": [],
        "is_music_score": is_music_score,
        "part_label": part_label,
        "mscz_bytes": None,
        "musicxml": "",
        "metadata": {},
        "ocr_regions": [],
        "flagged_measures": [],
        "_last_music_page": None,
        "_title_ref": title_ref,
        "_part_ref": None,
        "_measure_offset": 0,
    }


def _append_page_artifacts(doc: Dict[str, Any], page_idx: int, dec: Dict[str, Any]) -> None:
    if dec.get("ocr_regions"):
        for r in dec["ocr_regions"]:
            doc["ocr_regions"].append({**r, "page_index": page_idx})
    m_off = int(doc["_measure_offset"])
    for fm in dec.get("flagged_measures") or []:
        doc["flagged_measures"].append(
            {
                "page_index": page_idx,
                "system_index": int(fm.get("system_index", 0)),
                "part_id": str(fm.get("part_id", "P1")),
                "measure": m_off + int(fm.get("measure", 0)),
                "actual_beats": fm.get("actual_beats"),
                "expected_beats": fm.get("expected_beats"),
                "confidence": float(fm.get("confidence", 0.0)),
                "flags": list(fm.get("flags") or []),
                "norm_bbox": fm.get("norm_bbox"),
            }
        )
    for w in dec.get("mscz_warnings") or []:
        doc["flagged_measures"].append(
            {
                "page_index": page_idx,
                "system_index": int(w.get("system_index", 0)),
                "part_id": str(w.get("part_id", "P1")),
                "measure": m_off + int(w.get("measure", 0)),
                "actual_beats": w.get("actual_beats"),
                "expected_beats": w.get("expected_beats"),
                "confidence": float(w.get("confidence", 1.0)),
                "flags": list(w.get("flags") or ["printed_meter_mismatch"]),
                "norm_bbox": w.get("norm_bbox"),
            }
        )
    doc["_measure_offset"] = m_off + int(dec.get("measure_count", 0))


def split_and_stitch_packet_pages(
    pages: Sequence[Dict[str, Any]],
    encoder_fn: Optional[Callable[[Dict[str, Any], int], Dict[str, Any]]] = None,
    decoder_fn: Optional[Callable[[Dict[str, Any], int, Dict[str, Any], Any], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Split and stitch a multi-part PDF / anthology packet into `ScoreConversionResponse`."""
    n_pages = len(pages)
    if n_pages == 0:
        return {"documents": []}

    # Stage 1: Encoder pass cached once per page (reused across any speculative decoder re-runs)
    encoded: List[Dict[str, Any]] = []
    for idx, page in enumerate(pages):
        enc = encoder_fn(page, idx) if encoder_fn is not None else dict(page)
        encoded.append(enc)

    documents: List[Dict[str, Any]] = []
    active_doc: Optional[Dict[str, Any]] = None
    last_work_ref: Optional[Dict[str, Any]] = None
    last_work_group_id: int = 0
    pending_non_music_pages: List[int] = []
    pending_cover_signal: bool = False
    pending_cover_ref: Optional[Dict[str, Any]] = None

    def _next_non_blank(start_idx: int) -> Optional[Dict[str, Any]]:
        for k in range(start_idx, n_pages):
            if not _is_blank_page(encoded[k]):
                return encoded[k]
        return None

    def _resolve_work_group_and_reason(
        cur_ref: Dict[str, Any],
        has_changed_part: bool,
    ) -> Tuple[int, str]:
        nonlocal last_work_group_id
        if not documents:
            return 0, "first_document"
        if last_work_ref is not None:
            sim = compute_title_roi_similarity(cur_ref, last_work_ref)
            if sim is not None:
                if sim >= 0.70:
                    return last_work_group_id, "new_part"
                last_work_group_id += 1
                return last_work_group_id, "new_work"
        if has_changed_part:
            return last_work_group_id, "new_part"
        last_work_group_id += 1
        return last_work_group_id, "new_work"

    for p_idx in range(n_pages):
        enc = encoded[p_idx]
        is_music = int(enc.get("staff_count", 0)) > 0

        if not is_music:
            # Check tacet_sheet (digital OR scanned)
            is_digital = _is_digital_tacet(enc)
            is_scanned_cand = _is_scanned_tacet_candidate(enc)
            is_tacet = False

            if is_digital:
                is_tacet = True
            elif is_scanned_cand:
                nxt = _next_non_blank(p_idx + 1)
                if nxt is None:
                    is_tacet = True
                else:
                    same_next = are_part_labels_same(enc, nxt)
                    if same_next is False or (active_doc is not None and are_part_labels_same(enc, active_doc["_part_ref"] or {}) is True):
                        is_tacet = True

            if is_tacet:
                # Internal movement TACET vs standalone tacet_sheet
                tacet_pl = _get_part_label_text(enc)
                is_internal = False
                if active_doc is not None:
                    if not _has_explicit_part_label(enc):
                        is_internal = True
                    elif active_doc["_part_ref"] is not None and are_part_labels_same(enc, active_doc["_part_ref"]) is True:
                        is_internal = True

                if is_internal and active_doc is not None:
                    if pending_non_music_pages:
                        active_doc["interior_prose_pages"].extend(pending_non_music_pages)
                        pending_non_music_pages = []
                        pending_cover_signal = False
                        pending_cover_ref = None
                    active_doc["interior_prose_pages"].append(p_idx)
                    active_doc["page_range"][1] = p_idx
                else:
                    cover_for_tacet: List[int] = []
                    if pending_non_music_pages:
                        if active_doc is not None:
                            active_doc["interior_prose_pages"].extend(pending_non_music_pages)
                            active_doc["page_range"][1] = max(active_doc["page_range"][1], pending_non_music_pages[-1])
                        else:
                            cover_for_tacet = list(pending_non_music_pages)
                        pending_non_music_pages = []
                        pending_cover_signal = False
                        pending_cover_ref = None

                    wg_id = last_work_group_id
                    if last_work_ref is not None:
                        sim = compute_title_roi_similarity(enc, last_work_ref)
                        if sim is not None and sim < 0.70:
                            last_work_group_id += 1
                            wg_id = last_work_group_id
                    tacet_doc = _make_doc(
                        doc_idx=len(documents),
                        work_group_id=wg_id,
                        split_reason="tacet_part",
                        start_page=p_idx,
                        is_music_score=False,
                        part_label=tacet_pl,
                        cover_pages=cover_for_tacet,
                        title_ref=enc if (enc.get("title_feature") is not None or _get_best_box(enc, "title")) else None,
                    )
                    _append_page_artifacts(tacet_doc, p_idx, enc)
                    documents.append(tacet_doc)
                    # Standalone tacet_sheet MUST reset active_doc = None
                    active_doc = None
                continue

            # Non-tacet 0-system page -> buffer into pending_non_music_pages
            pending_non_music_pages.append(p_idx)
            has_cov_title = _is_page1_title(enc, is_music_page=False)
            has_cov_changed_pl = (
                _has_explicit_part_label(enc, 0.70)
                and (
                    active_doc is None
                    or active_doc["_part_ref"] is None
                    or are_part_labels_same(enc, active_doc["_part_ref"]) is False
                )
            )
            if has_cov_title or has_cov_changed_pl:
                pending_cover_signal = True
                pending_cover_ref = enc
            continue

        # --- Music Page p ---
        q_prev = active_doc["_last_music_page"] if active_doc is not None else None
        has_p1_title = _is_page1_title(enc, is_music_page=True)
        has_explicit_pl = _has_explicit_part_label(enc, 0.70)
        pl_same = (
            are_part_labels_same(enc, active_doc["_part_ref"])
            if (active_doc is not None and active_doc["_part_ref"] is not None and has_explicit_pl)
            else None
        )
        has_changed_pl = has_explicit_pl and (pl_same is False)

        # Open-bar / open-tie lock
        open_bar_locked = q_prev is not None and bool(q_prev.get("has_partial_bar", False))
        open_tie_override = (
            q_prev is not None
            and q_prev.get("last_bar") == "bar-light-heavy"
            and has_p1_title
            and has_changed_pl
        )
        open_tie_locked = q_prev is not None and bool(q_prev.get("has_open_tie", False)) and not open_tie_override
        lock_clear = not open_bar_locked and not open_tie_locked

        # Pre-decode <prev_state> suppression (encoder-only + q_prev signals)
        speculative_trigger = has_p1_title or has_changed_pl
        suppress_prev_state = lock_clear and (
            active_doc is None or pending_cover_signal or speculative_trigger
        )
        was_speculative = lock_clear and (active_doc is not None) and (not pending_cover_signal) and speculative_trigger

        q_prev_state = q_prev.get("outgoing_prev_state") if q_prev is not None else None
        init_prev_state = None if suppress_prev_state else q_prev_state
        dec = decoder_fn(pages[p_idx], p_idx, enc, init_prev_state) if decoder_fn is not None else dict(enc)

        # Confirmed Document Split (q_prev -> Page p)
        bar_terminal = q_prev is not None and (
            q_prev.get("last_bar") == "bar-light-heavy" or bool(q_prev.get("has_trailing_dc_ds_nav", False))
        )
        has_bar1_time = _has_opening_bar1_time(dec)

        title_sim_active = (
            compute_title_roi_similarity(enc, active_doc["_title_ref"])
            if (active_doc is not None and active_doc["_title_ref"] is not None)
            else None
        )
        mvt_same_part_guard = (pl_same is True) and (title_sim_active is not None and title_sim_active >= 0.70)

        rule_a = has_p1_title and (has_bar1_time or bar_terminal) and (not mvt_same_part_guard)
        rule_b = has_changed_pl and (has_bar1_time or bar_terminal)

        should_split = lock_clear and (
            active_doc is None or pending_cover_signal or rule_a or rule_b
        )

        # Speculative suppression rejected -> re-run ONLY Page p's decoder with q_prev <prev_state>
        if was_speculative and not should_split and decoder_fn is not None:
            dec = decoder_fn(pages[p_idx], p_idx, enc, q_prev_state)

        if should_split:
            # Flush pending_non_music_pages -> Branch (i) or (ii): cover_pages of new doc
            cov_pages = list(pending_non_music_pages)
            ref_for_work = pending_cover_ref if (pending_cover_ref is not None and not has_p1_title) else enc
            if ref_for_work.get("title_feature") is None and _get_best_box(ref_for_work, "title") is None and pending_cover_ref is not None:
                ref_for_work = pending_cover_ref

            wg_id, reason = _resolve_work_group_and_reason(
                ref_for_work,
                has_changed_part=has_changed_pl or (pending_cover_ref is not None and _has_explicit_part_label(pending_cover_ref, 0.70)),
            )
            pl_text = _get_part_label_text(enc) or (_get_part_label_text(pending_cover_ref) if pending_cover_ref else None)
            part_ref = enc if has_explicit_pl else (pending_cover_ref if (pending_cover_ref and _has_explicit_part_label(pending_cover_ref, 0.70)) else None)

            new_doc = _make_doc(
                doc_idx=len(documents),
                work_group_id=wg_id,
                split_reason=reason,
                start_page=p_idx,
                is_music_score=True,
                part_label=pl_text,
                cover_pages=cov_pages,
                title_ref=ref_for_work if (ref_for_work.get("title_feature") is not None or _get_best_box(ref_for_work, "title") is not None) else None,
            )
            new_doc["_part_ref"] = part_ref
            new_doc["_last_music_page"] = dec
            _append_page_artifacts(new_doc, p_idx, dec)
            documents.append(new_doc)
            active_doc = new_doc
            if new_doc["_title_ref"] is not None:
                last_work_ref = new_doc["_title_ref"]
            pending_non_music_pages = []
            pending_cover_signal = False
            pending_cover_ref = None
        else:
            # Continue active_doc -> Branch (iii): flush pending_non_music_pages to interior_prose_pages
            assert active_doc is not None
            if pending_non_music_pages:
                active_doc["interior_prose_pages"].extend(pending_non_music_pages)
                pending_non_music_pages = []
                pending_cover_signal = False
                pending_cover_ref = None
            active_doc["page_range"][1] = p_idx
            active_doc["_last_music_page"] = dec
            _append_page_artifacts(active_doc, p_idx, dec)

    # Branch (iv): EOF flush -> ALL trailing pending_non_music_pages go to (active_doc ?? documents[-1]).back_matter_pages
    if pending_non_music_pages:
        target = active_doc if active_doc is not None else (documents[-1] if documents else None)
        if target is not None:
            target["back_matter_pages"].extend(pending_non_music_pages)
        else:
            standalone = _make_doc(
                doc_idx=0,
                work_group_id=0,
                split_reason="non_music_only",
                start_page=pending_non_music_pages[0],
                is_music_score=False,
            )
            standalone["page_range"] = [pending_non_music_pages[0], pending_non_music_pages[-1]]
            standalone["back_matter_pages"] = list(pending_non_music_pages)
            documents.append(standalone)

    # Strip internal scratch keys
    clean_docs = [{k: v for k, v in d.items() if not k.startswith("_")} for d in documents]
    return {"documents": clean_docs}


def compute_split_f1(pred_boundaries: Sequence[int], gt_boundaries: Sequence[int]) -> float:
    """Compute exact boundary Split F1 between predicted and ground-truth split page indices."""
    p_set = set(int(x) for x in pred_boundaries)
    g_set = set(int(x) for x in gt_boundaries)
    if not p_set and not g_set:
        return 1.0
    tp = len(p_set & g_set)
    prec = tp / len(p_set) if p_set else 0.0
    rec = tp / len(g_set) if g_set else 0.0
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

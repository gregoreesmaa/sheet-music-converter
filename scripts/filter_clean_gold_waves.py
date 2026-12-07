#!/usr/bin/env python3
"""Clean-filter NIFC full-score GOLD (w1/w2/w3/anon, excluding w4 partbooks) and
GPU Symbolic GOLD waves per HWSplit-QA-03/04/05/06/07 automatic quality gates.

Outputs:
  - D:\\tmp\\nifc_all_clean_gold_65_35.jsonl
  - D:\\tmp\\symbolic_hw_gold\\symbolic_gold_w1_clean_65_35.jsonl
"""
from __future__ import annotations

import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMPDIR"] = r"D:\tmp\rerender_full\tmp"

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tmp-train" / "mvd"))
import train_uni_v2 as tuv  # noqa: E402


# ---------------------------------------------------------------------------
# NIFC Filters (HWSplit-QA-03/04/05)
# ---------------------------------------------------------------------------

def non_staff_ink_density(img_path: str) -> float:
    """Compute foreground ink fraction after subtracting horizontal staff lines."""
    bgr = cv2.imread(img_path)
    if bgr is None:
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    # Crop 5% border margin to ignore archival dark scanner frame
    y0, y1 = int(h * 0.05), int(h * 0.95)
    x0, x1 = int(w * 0.05), int(w * 0.95)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    f = roi.astype(np.float32)
    k = min(61, max(25, (min(roi.shape[:2]) // 24) | 1))
    mu = cv2.boxFilter(f, -1, (k, k), borderType=cv2.BORDER_REPLICATE)
    paper = mu > 70.0
    ink = (((mu - f) > 20.0) & paper).astype(np.uint8)
    # Subtract horizontal staff lines via morphological opening with wide horizontal kernel
    hw_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, roi.shape[1] // 35), 1))
    staff_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, hw_kern)
    non_staff = cv2.subtract(ink, staff_lines)
    return float(non_staff.sum()) / float(max(1, int(paper.sum())))


def xml_measure_number_mismatch(xml_path: str, cache: Dict[str, bool]) -> bool:
    """Return True if len(<measure>) != max(int(@number)) on first <part> (catches -2-bar drift)."""
    if not xml_path:
        return False
    if xml_path in cache:
        return cache[xml_path]
    p = Path(xml_path)
    if not p.is_file():
        cache[xml_path] = False
        return False
    try:
        tree = ET.parse(p)
        part = tree.getroot().find("part")
        if part is None:
            cache[xml_path] = False
            return False
        measures = part.findall("measure")
        if not measures:
            cache[xml_path] = False
            return False
        nums: List[int] = []
        for m in measures:
            raw_num = str(m.get("number") or "").strip()
            m_int = re.match(r"^(\d+)$", raw_num)
            if m_int:
                nums.append(int(m_int.group(1)))
            else:
                # Non-numeric measure number (e.g. X1, 1a) -> mismatch with 1-based element index!
                cache[xml_path] = True
                return True
        bad = (len(measures) != max(nums)) or (min(nums) != 1)
        cache[xml_path] = bad
        return bad
    except Exception:
        cache[xml_path] = False
        return False


def filter_nifc_clean_rows(
    rows: List[Dict[str, Any]],
    *,
    min_non_staff_density: float = 0.016,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Apply HWSplit-QA-03/04/05 filters to NIFC full-score GOLD rows."""
    stats: Counter[str] = Counter()
    xml_cache: Dict[str, bool] = {}

    # Filter 2 pre-pass: detect works whose minimum mapped xml_ref.page[0] > 1
    work_min_page: Dict[str, int] = {}
    for r in rows:
        # Exclude nifc_wave4_partbooks unconditionally
        if "nifc_wave4" in str(r.get("image") or "").lower() or "partbook" in str(r.get("source") or "").lower():
            continue
        wkey = str(r.get("source_rel") or (r.get("xml_ref") or {}).get("xml_entry") or r.get("group") or "")
        pg = (r.get("xml_ref") or {}).get("page")
        p0 = pg[0] if isinstance(pg, list) and pg else (pg if isinstance(pg, int) else None)
        if wkey and isinstance(p0, int):
            if wkey not in work_min_page or p0 < work_min_page[wkey]:
                work_min_page[wkey] = p0

    bad_offset_works = {wk for wk, mp in work_min_page.items() if mp > 1}

    kept: List[Dict[str, Any]] = []
    dropped_examples: Dict[str, List[str]] = defaultdict(list)

    for r in rows:
        img = str(r.get("image") or "")
        sid = str(r.get("source_id") or Path(img).stem)
        # 0. Exclude nifc_wave4_partbooks
        if "nifc_wave4" in img.lower() or "partbook" in str(r.get("source") or "").lower():
            stats["drop_wave4_partbooks"] += 1
            dropped_examples["drop_wave4_partbooks"].append(sid)
            continue
        # 1. Multi-song sub-work page[0] > 1 offset drift
        wkey = str(r.get("source_rel") or (r.get("xml_ref") or {}).get("xml_entry") or r.get("group") or "")
        if wkey in bad_offset_works:
            stats["drop_page_offset_gt1"] += 1
            if len(dropped_examples["drop_page_offset_gt1"]) < 5:
                dropped_examples["drop_page_offset_gt1"].append(f"{sid} ({Path(wkey).name})")
            continue
        # 2. MusicXML len(<measure>) != max(@number)
        xml_entry = str((r.get("xml_ref") or {}).get("xml_entry") or "")
        if xml_measure_number_mismatch(xml_entry, xml_cache):
            stats["drop_xml_measure_num_mismatch"] += 1
            if len(dropped_examples["drop_xml_measure_num_mismatch"]) < 5:
                dropped_examples["drop_xml_measure_num_mismatch"].append(f"{sid} ({Path(xml_entry).name})")
            continue
        # 3. Blank ruled-paper cover page (non-staff ink density)
        # Prefer clean source image if photo-degraded for accurate ink density measurement
        dens = non_staff_ink_density(img)
        if dens < min_non_staff_density:
            stats["drop_blank_ruled_cover"] += 1
            if len(dropped_examples["drop_blank_ruled_cover"]) < 10:
                dropped_examples["drop_blank_ruled_cover"].append(f"{sid} (dens={dens:.4f})")
            continue

        kept.append(r)

    return kept, {"kept": len(kept), "raw": len(rows), "stats": dict(stats), "examples": dict(dropped_examples)}


# ---------------------------------------------------------------------------
# GPU Symbolic GOLD Filters (HWSplit-QA-06/07)
# ---------------------------------------------------------------------------

def has_large_black_cutout(img_path: str, max_blob_frac: float = 0.015) -> bool:
    """Return True if interior of page has a large solid-black cut-out hole (catches c036)."""
    bgr = cv2.imread(img_path)
    if bgr is None:
        return False
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    # Trim 6% border so archival desk frame isn't counted as an interior cut-out
    roi = gray[int(h * 0.06) : int(h * 0.94), int(w * 0.06) : int(w * 0.94)]
    if roi.size == 0:
        return False
    dark = (roi < 28).astype(np.uint8)
    # Erode slightly so normal dense ink clusters don't trigger; only solid cut-out patches survive
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    solid = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kern)
    n_labels, _, comps, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n_labels <= 1:
        return False
    max_area = int(comps[1:, cv2.CC_STAT_AREA].max())
    return (float(max_area) / float(roi.size)) >= max_blob_frac


def has_extreme_bar_skew(measure_ranges: Any, max_ratio: float = 2.0) -> bool:
    """Return True if bar-count ratio max(bars)/min(bars) >= max_ratio across systems (catches c061 [6,7,3])."""
    if not isinstance(measure_ranges, list) or len(measure_ranges) < 2:
        return False
    counts: List[int] = []
    for rng in measure_ranges:
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            try:
                c = int(rng[1]) - int(rng[0]) + 1
                if c > 0:
                    counts.append(c)
            except (TypeError, ValueError):
                pass
    if len(counts) < 2 or min(counts) <= 0:
        return False
    return (float(max(counts)) / float(min(counts))) >= max_ratio


def filter_symbolic_gold_rows(
    rows: List[Dict[str, Any]],
    *,
    min_sys_score_floor: float = 0.60,
    check_black_cutout: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Apply HWSplit-QA-06/07 automatic quality filters to GPU Symbolic GOLD rows."""
    stats: Counter[str] = Counter()
    dropped_examples: Dict[str, List[str]] = defaultdict(list)

    # First pass: group unique physical pages by (group, winning_cand_id) using bekern[0]
    # so a clean page and its own degraded/photo variants share ONE page identity!
    def _page_id(r: Dict[str, Any]) -> str:
        bks = r.get("bekern_paths") or r.get("bekerns") or r.get("bekern_files") or []
        if bks:
            return Path(str(bks[0])).stem
        st = Path(str(r.get("image") or "")).stem
        return re.sub(r"(_degraded|_photo).*$", "", st)

    by_work: Dict[Tuple[str, str], List[Tuple[str, int, int, float]]] = defaultdict(list)
    seen_work_page: set[Tuple[str, str, str]] = set()
    for r in rows:
        wk = (str(r.get("group") or ""), str(r.get("winning_cand_id") or ""))
        pid = _page_id(r)
        mr = r.get("measure_ranges") or (r.get("xml_ref") or {}).get("measures") or []
        if not mr or (wk[0], wk[1], pid) in seen_work_page:
            continue
        seen_work_page.add((wk[0], wk[1], pid))
        lo = min(int(x[0]) for x in mr if isinstance(x, (list, tuple)) and len(x) == 2)
        hi = max(int(x[1]) for x in mr if isinstance(x, (list, tuple)) and len(x) == 2)
        sc = float(r.get("mean_sys_score") or 0.0)
        by_work[wk].append((pid, lo, hi, sc))

    overlap_drop_pages: set[Tuple[str, str, str]] = set()
    for wk, items in by_work.items():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            pid_i, lo_i, hi_i, sc_i = items[i]
            for j in range(i + 1, len(items)):
                pid_j, lo_j, hi_j, sc_j = items[j]
                if max(lo_i, lo_j) <= min(hi_i, hi_j):
                    # Overlap between two DIFFERENT physical pages of the same work -> drop lower-scoring (or both if tied)
                    if sc_i < sc_j:
                        overlap_drop_pages.add((wk[0], wk[1], pid_i))
                    elif sc_j < sc_i:
                        overlap_drop_pages.add((wk[0], wk[1], pid_j))
                    else:
                        overlap_drop_pages.add((wk[0], wk[1], pid_i))
                        overlap_drop_pages.add((wk[0], wk[1], pid_j))

    kept: List[Dict[str, Any]] = []
    cutout_cache: Dict[str, bool] = {}
    for r in rows:
        img = str(r.get("image") or "")
        st = Path(img).stem
        pid = _page_id(r)
        wk = (str(r.get("group") or ""), str(r.get("winning_cand_id") or ""))

        # 1. min_sys_score >= 0.60
        ms = r.get("min_sys_score")
        if ms is not None and float(ms) < min_sys_score_floor:
            stats["drop_min_sys_score_lt_060"] += 1
            if len(dropped_examples["drop_min_sys_score_lt_060"]) < 8:
                dropped_examples["drop_min_sys_score_lt_060"].append(f"{st} (min_sys={float(ms):.3f})")
            continue

        # 2a. Cross-page overlapping measure_ranges
        if (wk[0], wk[1], pid) in overlap_drop_pages:
            stats["drop_cross_page_measure_overlap"] += 1
            if len(dropped_examples["drop_cross_page_measure_overlap"]) < 8:
                dropped_examples["drop_cross_page_measure_overlap"].append(f"{st} ({wk[1]})")
            continue

        # 2b. Solid black cut-out hole
        if check_black_cutout and img and Path(img).is_file():
            if img not in cutout_cache:
                cutout_cache[img] = has_large_black_cutout(img)
            if cutout_cache[img]:
                stats["drop_black_cutout_hole"] += 1
                if len(dropped_examples["drop_black_cutout_hole"]) < 8:
                    dropped_examples["drop_black_cutout_hole"].append(st)
                continue

        # 3. Extreme system bar-count skew max(bars)/min(bars) >= 2.0
        mr = r.get("measure_ranges") or (r.get("xml_ref") or {}).get("measures")
        if has_extreme_bar_skew(mr, max_ratio=2.0):
            stats["drop_extreme_bar_skew"] += 1
            if len(dropped_examples["drop_extreme_bar_skew"]) < 8:
                dropped_examples["drop_extreme_bar_skew"].append(f"{st} ({mr})")
            continue

        kept.append(r)

    return kept, {"kept": len(kept), "raw": len(rows), "stats": dict(stats), "examples": dict(dropped_examples)}


def main() -> int:
    # 1. Clean-filter NIFC full scores (starting from our 501 TUV-verified 65/35 union)
    nifc_in = Path(r"D:\tmp\nifc_all_503_gold_65_35.jsonl")
    nifc_rows = [json.loads(l) for l in nifc_in.read_text(encoding="utf-8").splitlines() if l.strip()]
    nifc_kept, nifc_rep = filter_nifc_clean_rows(nifc_rows)
    tuv.validate_bekern_full_gt_rows([(r["image"], r.get("bekerns", []), "real_hw_gold") for r in nifc_kept])
    nifc_out = Path(r"D:\tmp\nifc_all_clean_gold_65_35.jsonl")
    tmp = nifc_out.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in nifc_kept) + "\n", encoding="utf-8")
    tmp.replace(nifc_out)
    n_ph = sum(1 for r in nifc_kept if str(r.get("capture", "")).lower() == "photo")
    print(f"=== NIFC CLEAN ({nifc_out}) ===")
    print(json.dumps({**nifc_rep, "photo": n_ph, "photo_pct": round(100.0 * n_ph / max(1, len(nifc_kept)), 2)}, indent=2))

    # 2. Clean-filter GPU Symbolic GOLD W1
    sym_in = Path(r"D:\tmp\symbolic_hw_gold\symbolic_gold_w1_65_35.jsonl")
    sym_rows = [json.loads(l) for l in sym_in.read_text(encoding="utf-8").splitlines() if l.strip()]
    sym_kept, sym_rep = filter_symbolic_gold_rows(sym_rows)
    sym_out = Path(r"D:\tmp\symbolic_hw_gold\symbolic_gold_w1_clean_65_35.jsonl")
    tmp2 = sym_out.with_suffix(".jsonl.tmp")
    tmp2.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sym_kept) + "\n", encoding="utf-8")
    tmp2.replace(sym_out)
    s_ph = sum(1 for r in sym_kept if str(r.get("capture", "")).lower() == "photo")
    print(f"\n=== SYMBOLIC W1 CLEAN ({sym_out}) ===")
    print(json.dumps({**sym_rep, "photo": s_ph, "photo_pct": round(100.0 * s_ph / max(1, len(sym_kept)), 2)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

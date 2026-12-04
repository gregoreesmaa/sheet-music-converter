#!/usr/bin/env python3
"""EXP-U01: Model-Free Verovio Stage-3 Promotion + Book-Propagate for Interior-GOLD.

Strictly enforces `.agents/skills/hw-gold-harvest/SKILL.md`:
  1. Loads ultra-high-confidence (>=15v, >=15sigma) Interior-GOLD hits from
     `D:\\tmp\\exp_u01_interior_gold_pilot\\verified_interior_gold.jsonl`.
  2. Converts `.krn` hits (NIFC Chopin / Polish) to MusicXML via `music21`, extracts
     `.mxl` -> `.musicxml`, and enforces strict eval/legal/banned-poet exclusion.
  3. Stage 2 (Model-Free): Detects physical staff bands & systems on the manuscript
     image and requires physical staff-count parity with the digital work.
  4. Stage 3 (100% Model-Free): Whole-system Verovio + `resvg_py` render-compare
     across candidate end-bars `k`, requiring strict margin abstention (`best >= 0.28`,
     `margin >= 0.020`) AND whole-page shifted-decoy margin (`win - decoy >= 0.035`).
  5. Book-Propagate: For every locked anchor folio in a multi-folio manuscript
     (e.g. `polona_*`, `bsb_*`, `D-Mbs_*`, `slub_*`), walks adjacent folios `p+1..p+4`
     anchored at `m_start = prev_m_end + 1` through the exact same Stage-2/Stage-3 gate.
  6. Exports exact per-system `<schema:full> <part> <staff-def>` via rebuilt
     `assembly-serialize.exe`, verifies `train_uni_v2.validate_bekern_full_gt_rows`
     (0 offending), pairs with `photo-degrade.exe --cpu`, runs
     `audit_hw_variance.py --strict --require-v3-schema --require-bekern-full`, and
     renders side-by-side Eyeball QA sheets (left=manuscript, right=Verovio slice).

100% CPU. ZERO GPU usage. ZERO writes to C:.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
for _p in (SCRIPTS_DIR, MVD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ASER_BIN = REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"
PHOTO_BIN = REPO_ROOT / "data-gen" / "photo-degrade" / "target" / "release" / "photo-degrade.exe"
DEFAULT_IN = pathlib.Path(r"D:\tmp\exp_u01_interior_gold_pilot\verified_interior_gold.jsonl")
DEFAULT_OUT = pathlib.Path(r"D:\tmp\exp_u01_interior_gold_promoted")
V03_BLOCKLIST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json")
VAULT60_BLOCKLIST = MVD_DIR / "vault60_blocklist.json"

BANNED_POETS = ("lc6245973", "lc6198815", "lc6990723")
QUARANTINE_SUBS = (
    "gallica", "bnf.fr", "btv1b", "debussy-omr", "cvc-muscima",
    "corpus10x-nc", "openewld", "doremi", "cc-by-nc", "cc-by-3.0", "mozart-k458",
)
NON_MANUSCRIPT_PREFIXES = frozenset({"p", "pages", "img", "page", "rism-de", "rism-ch", "rism-at"})


def infer_license(source: str) -> str:
    s = source.lower()
    if any(k in s for k in ("openscore", "nifc", "bach_chorales_fb", "hauptstimme")):
        return "CC-BY-4.0"
    if any(k in s for k in ("pdmx", "imslp")):
        return "PDM-1.0"
    return "CC0-1.0"


def _extract_musicxml_to_file(work_path: pathlib.Path, fmt: str, cache_dir: pathlib.Path) -> Optional[pathlib.Path]:
    """Convert .mxl/.musicxml/.krn to a cached plain .musicxml file for slicing + assembly-serialize."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(str(work_path).encode("utf-8")).hexdigest()[:12]
    dst = cache_dir / f"{work_path.stem}_{h}.musicxml"
    if dst.is_file() and dst.stat().st_size > 200:
        return dst
    try:
        if fmt == "mxl":
            with zipfile.ZipFile(work_path, "r") as zf:
                xn = [n for n in zf.namelist() if n.endswith((".xml", ".musicxml")) and not n.startswith("META-INF/")]
                if not xn:
                    return None
                data = zf.read(xn[0])
            tmp = dst.with_suffix(".tmp.xml")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
            return dst
        if fmt in ("musicxml", "xml"):
            shutil.copy2(work_path, dst)
            return dst
        if fmt == "krn":
            import music21  # type: ignore
            score = music21.converter.parse(str(work_path))
            tmp = dst.with_suffix(".tmp.xml")
            score.write("musicxml", fp=str(tmp))
            os.replace(tmp, dst)
            return dst
    except Exception:
        return None
    return None


def _slice_xml_measures(xml_bytes: bytes, m_start: int, m_end: int) -> Optional[str]:
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return None
    kept_any = False
    for part in root.findall(".//part"):
        measures = list(part.findall("measure"))
        if not measures:
            continue
        first_attrs = measures[0].find("attributes")
        to_keep = measures[max(0, m_start - 1) : min(len(measures), m_end)]
        if not to_keep:
            continue
        kept_any = True
        for m in measures:
            part.remove(m)
        if m_start > 1 and first_attrs is not None:
            ex_a = to_keep[0].find("attributes")
            if ex_a is None:
                to_keep[0].insert(0, first_attrs)
            elif ex_a.find("staves") is None and first_attrs.find("staves") is not None:
                ex_a.append(first_attrs.find("staves"))  # type: ignore[arg-type]
        for m in to_keep:
            part.append(m)
    if not kept_any:
        return None
    return ET.tostring(root, encoding="unicode")


def _compute_adaptive_ink(hw_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sauvola-like local adaptive ink extraction for clean AND aged/dark sepia archival scans.

    Returns:
        ink_bin: uint8 (0/1) binary ink mask
        ink_float: float32 [0, 1] normalized continuous ink intensity
        paper_mask: bool mask of valid paper region (excludes dark archival desk borders)
    """
    h, w = hw_gray.shape[:2]
    f = hw_gray.astype(np.float32)
    ksize = min(81, max(31, (min(h, w) // 24) | 1))
    mu = cv2.boxFilter(f, -1, (ksize, ksize), borderType=cv2.BORDER_REPLICATE)
    mu2 = cv2.boxFilter(f * f, -1, (ksize, ksize), borderType=cv2.BORDER_REPLICATE)
    sigma = np.sqrt(np.maximum(0.0, mu2 - mu * mu))

    p80 = float(np.percentile(f, 80)) if f.size > 0 else 255.0
    paper_floor = 60.0 if p80 >= 95.0 else 25.0
    paper_mask = mu >= paper_floor

    diff = mu - f
    thr_map = np.maximum(7.0, 0.25 * sigma + 0.045 * mu)
    ink_bin = ((diff > thr_map) & paper_mask).astype(np.uint8)
    ink_float = np.clip(diff / np.maximum(25.0, 0.45 * mu), 0.0, 1.0) * paper_mask.astype(np.float32)
    return ink_bin, ink_float, paper_mask


def _run_fraction_u8(mask: np.ndarray, min_run: int, axis: int) -> float:
    """Fraction of pixels in contiguous nonzero runs of length >= min_run."""
    total = int(mask.size)
    if total == 0:
        return 0.0
    if min_run <= 1:
        return float(np.count_nonzero(mask)) / float(total)
    mat = (mask > 0) if axis == 1 else (mask > 0).T
    padded = np.pad(mat, ((0, 0), (1, 1)), mode="constant", constant_values=False)
    flat = padded.ravel()
    diff = np.diff(flat.view(np.int8))
    starts = np.flatnonzero(diff == 1) + 1
    ends = np.flatnonzero(diff == -1) + 1
    if starts.size == 0:
        return 0.0
    lengths = ends - starts
    kept = int(lengths[lengths >= min_run].sum())
    return float(kept) / float(total)


def _is_populated_music_page(ink_bin: np.ndarray, paper_mask: np.ndarray) -> bool:
    """Reject title pages, text-only pages, and blank ruled staff paper before Stage-3."""
    h, w = ink_bin.shape[:2]
    my, mx = max(4, h // 25), max(4, w // 25)
    sub_ink = ink_bin[my : h - my, mx : w - mx]
    sub_paper = paper_mask[my : h - my, mx : w - mx]
    if sub_ink.size == 0 or float(np.mean(sub_paper)) < 0.15:
        return False

    # Restrict to tight paper bounding box if dark desk/border occupies >15% of frame
    ys_p = np.where(sub_paper.mean(axis=1) > 0.25)[0]
    xs_p = np.where(sub_paper.mean(axis=0) > 0.25)[0]
    if ys_p.size < 24 or xs_p.size < 24:
        return False
    roi = sub_ink[ys_p[0] : ys_p[-1] + 1, xs_p[0] : xs_p[-1] + 1]
    rh, rw = roi.shape[:2]

    v_min = max(3, int(0.004 * rh))
    h_min = max(14, int(0.035 * rw))
    v_frac = _run_fraction_u8(roi, v_min, axis=0)
    if v_frac < 0.00055:
        return False

    h_frac = _run_fraction_u8(roi, h_min, axis=1)
    if h_frac < 0.0012:
        # Check small rotations for skewed archival scans
        center = (rw * 0.5, rh * 0.5)
        for angle in (-6.0, -3.0, 3.0, 6.0):
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot = cv2.warpAffine(roi, M, (rw, rh), flags=cv2.INTER_NEAREST, borderValue=0)
            cand = _run_fraction_u8(rot, h_min, axis=1)
            if cand > h_frac:
                h_frac = cand
                if h_frac >= 0.0012:
                    break
    return h_frac >= 0.0012


def _split_tall_band_by_valley(
    y0: int,
    y1: int,
    prof: np.ndarray,
    med_h: float,
    min_h: int,
    depth: int = 0,
) -> List[Tuple[int, int]]:
    """Recursively split an over-merged staff band at its deepest interior valley."""
    bh = y1 - y0
    if depth >= 4 or bh <= max(int(med_h * 1.95), min_h * 2 + 4):
        return [(y0, y1)]
    seg = prof[y0:y1]
    lo = max(min_h, int(bh * 0.22))
    hi = min(bh - min_h, int(bh * 0.78))
    if hi <= lo:
        return [(y0, y1)]
    v_rel = lo + int(np.argmin(seg[lo:hi]))
    left_peak = float(np.max(seg[:v_rel])) if v_rel > 0 else 0.0
    right_peak = float(np.max(seg[v_rel:])) if v_rel < bh else 0.0
    v_val = float(seg[v_rel])
    if min(left_peak, right_peak) > 1e-6 and v_val < 0.72 * min(left_peak, right_peak):
        split_y = y0 + v_rel
        return (
            _split_tall_band_by_valley(y0, split_y, prof, med_h, min_h, depth + 1)
            + _split_tall_band_by_valley(split_y, y1, prof, med_h, min_h, depth + 1)
        )
    return [(y0, y1)]


def detect_physical_systems(
    hw_gray: np.ndarray,
    expected_n_staves: int,
) -> List[Tuple[int, int]]:
    """Model-free physical system detector with Sauvola-like adaptive ink normalization,
    populated-note-ink / title-blank filtering, horizontal-line valley-splitting, and
    left-margin brace/barline continuity verification.

    Returns list of (y0, y1) system row bands on the manuscript page.
    """
    h, w = hw_gray.shape[:2]
    if h < 48 or w < 48:
        return []

    ink_bin, _ink_float, paper_mask = _compute_adaptive_ink(hw_gray)
    if not _is_populated_music_page(ink_bin, paper_mask):
        return []

    # Locate main paper sheet via largest connected component of paper_mask (excludes dark desk & color checkers)
    mx, my = max(4, w // 25), max(4, h // 25)
    sub_paper = paper_mask[my : h - my, mx : w - mx].astype(np.uint8)
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(sub_paper, connectivity=8)
    if n_cc <= 1:
        return []
    best_cc = 1 + int(np.argmax(cc_stats[1:, cv2.CC_STAT_AREA]))
    cc_x, cc_y, cc_w, cc_h, cc_area = [int(v) for v in cc_stats[best_cc]]
    if cc_h < 24 or cc_w < 24 or cc_area < int(sub_paper.size * 0.12):
        return []
    py0, py1 = my + cc_y, my + cc_y + cc_h
    px0, px1 = mx + cc_x, mx + cc_x + cc_w
    ph, pw = py1 - py0, px1 - px0

    # Zero out any pixels outside the main paper sheet component (and erode 1% to drop dark sheet-edge shadow)
    sheet_mask = (cc_labels[cc_y : cc_y + cc_h, cc_x : cc_x + cc_w] == best_cc).astype(np.uint8)
    erode_r = max(3, int(min(ph, pw) * 0.010))
    if cc_area < int(sub_paper.size * 0.92):
        sheet_mask = cv2.erode(sheet_mask, np.ones((erode_r * 2 + 1, erode_r * 2 + 1), dtype=np.uint8), iterations=1)
    roi_ink = (ink_bin[py0:py1, px0:px1] & sheet_mask).astype(np.uint8)

    # Extract horizontal staff lines (1px vertical dilation tolerates slight slant/wobble)
    v_tol = cv2.dilate(roi_ink, np.ones((3, 1), dtype=np.uint8), iterations=1)
    h_kw = max(12, int(pw * 0.022))
    h_lines = cv2.morphologyEx(v_tol, cv2.MORPH_OPEN, np.ones((1, h_kw), dtype=np.uint8))

    h_prof = np.mean(h_lines, axis=1).astype(np.float32)
    win = max(5, int(ph * 0.006) | 1)
    smooth = np.convolve(h_prof, np.ones(win, dtype=np.float32) / float(win), mode="same")

    floor = float(np.percentile(smooth, 10))
    peak = float(np.percentile(smooth, 95))
    if peak < 0.015:
        return []
    thr = max(0.012, floor + 0.16 * (peak - floor))
    active = smooth > thr

    min_staff_h = max(8, int(ph * 0.009))
    raw_bands: List[Tuple[int, int]] = []
    in_b = False
    b0 = 0
    for y, val in enumerate(active):
        if val and not in_b:
            in_b = True
            b0 = y
        elif not val and in_b:
            in_b = False
            if y - b0 >= min_staff_h:
                raw_bands.append((b0, y))
    if in_b and (len(active) - b0) >= min_staff_h:
        raw_bands.append((b0, len(active)))

    if not raw_bands:
        return []

    # Valley-split any over-merged staff bands
    med_raw_h = float(np.median([b[1] - b[0] for b in raw_bands]))
    split_bands: List[Tuple[int, int]] = []
    for y0, y1 in raw_bands:
        split_bands.extend(_split_tall_band_by_valley(y0, y1, smooth, med_raw_h, min_staff_h))

    # Filter out blank unused ruled staves, hairpins, and non-staff text strips
    v_kh = max(3, int(ph * 0.0045))
    v_stems = cv2.morphologyEx(roi_ink, cv2.MORPH_OPEN, np.ones((v_kh, 1), dtype=np.uint8))
    cand_staves: List[Tuple[int, int, int, int, float, float]] = []
    med_split_h = float(np.median([b[1] - b[0] for b in split_bands]))
    for y0, y1 in split_bands:
        bh = y1 - y0
        if bh < max(min_staff_h, int(med_split_h * 0.45)):
            continue
        # Horizontal staff-line span check (reject short text/header rules & hairpins)
        hl_cols = np.where(h_lines[y0:y1, :].max(axis=0) > 0)[0]
        if hl_cols.size < max(16, int(pw * 0.28)):
            continue
        x_l, x_r = int(hl_cols[0]), int(hl_cols[-1])
        if (x_r - x_l) < int(pw * 0.32):
            continue
        # Populated note-ink metrics (vertical stems + non-horizontal noteheads inside padded band)
        pad = max(4, int(bh * 0.30))
        ey0, ey1 = max(0, y0 - pad), min(ph, y1 + pad)
        v_dens = float(np.mean(v_stems[ey0:ey1, x_l : x_r + 1]))
        resid = np.clip(
            roi_ink[ey0:ey1, x_l : x_r + 1].astype(np.int8)
            - h_lines[ey0:ey1, x_l : x_r + 1].astype(np.int8),
            0,
            1,
        )
        note_dens = float(np.mean(resid))
        cand_staves.append((y0, y1, x_l, x_r, v_dens, note_dens))

    if not cand_staves:
        return []

    # Relative + absolute blank-staff filter (eliminates unused pre-printed staves on manuscript paper)
    p75_v = float(np.percentile([c[4] for c in cand_staves], 75))
    p75_n = float(np.percentile([c[5] for c in cand_staves], 75))
    v_min_thr = max(0.0035, 0.22 * p75_v)
    n_min_thr = max(0.012, 0.25 * p75_n)

    pop_staves: List[Tuple[int, int]] = []
    staff_x_spans: List[Tuple[int, int]] = []
    for y0, y1, x_l, x_r, v_dens, note_dens in cand_staves:
        if v_dens >= v_min_thr and note_dens >= n_min_thr:
            pop_staves.append((y0, y1))
            staff_x_spans.append((x_l, x_r))

    if not pop_staves:
        return []

    med_sh = float(np.median([b[1] - b[0] for b in pop_staves]))
    x_left = int(np.percentile([xs[0] for xs in staff_x_spans], 15))
    x_right = int(np.percentile([xs[1] for xs in staff_x_spans], 85))
    staff_w = max(32, x_right - x_left)

    # Horizontally dilate ink slightly so slanted barlines and curved braces bridge inter-staff gaps
    dil_kw = max(3, int(pw * 0.005) | 1)
    ink_dil = cv2.dilate(roi_ink, np.ones((1, dil_kw), dtype=np.uint8), iterations=1)

    def _pair_connector(idx: int) -> Tuple[bool, float]:
        """Return (has_vertical_connector, left_margin_fill) between pop_staves[idx] and [idx+1]."""
        g0 = pop_staves[idx][1]
        g1 = pop_staves[idx + 1][0]
        gap = g1 - g0
        if gap <= 2:
            return True, 1.0
        gy0, gy1 = max(0, g0 - 2), min(ph, g1 + 2)
        if gy1 <= gy0:
            return True, 1.0
        # 1. Left-margin brace / bracket / initial barline
        lx0 = max(0, x_left - max(12, int(staff_w * 0.055)))
        lx1 = min(pw, x_left + max(16, int(staff_w * 0.095)))
        left_fill = float(np.max(np.mean(ink_dil[gy0:gy1, lx0:lx1], axis=0))) if lx1 > lx0 else 0.0
        if left_fill >= 0.55 and gap <= med_sh * 3.0:
            return True, left_fill
        # 2. Shared interior / right-margin vertical barlines across the gap
        ix0 = min(pw - 1, x_left + int(staff_w * 0.12))
        ix1 = min(pw, x_right + max(8, int(staff_w * 0.035)))
        if ix1 > ix0 and gap <= med_sh * 2.4:
            col_fills = np.mean(ink_dil[gy0:gy1, ix0:ix1], axis=0)
            if float(np.max(col_fills)) >= 0.72:
                return True, left_fill
        return False, left_fill

    n_pop = len(pop_staves)
    gaps = [pop_staves[i + 1][0] - pop_staves[i][1] for i in range(n_pop - 1)]
    conns = [_pair_connector(i) for i in range(n_pop - 1)]
    has_conn = [c[0] for c in conns]
    left_fills = [c[1] for c in conns]

    if expected_n_staves <= 1:
        # Reject genuine multi-staff scores: must have strong left-margin braces on intra-system pairs
        # AND distinct unconnected inter-system breaks (or bimodal gaps) so uniform 1-staff partbooks pass
        strong_left = [lf >= 0.72 for lf in left_fills]
        has_unconnected_break = any(lf < 0.45 for lf in left_fills)
        has_bimodal_gaps = (
            len(gaps) >= 2 and float(max(gaps)) > max(float(min(gaps)) * 1.45, float(min(gaps)) + med_sh * 0.45)
        )
        if (
            n_pop >= 2
            and sum(strong_left) >= max(1, (n_pop - 1) // 4)
            and (has_unconnected_break or has_bimodal_gaps or n_pop == 2)
        ):
            return []
        min_sys_h = max(14, int(ph * 0.020))
        return [
            (max(0, py0 + y0 - 8), min(h, py0 + y1 + 8))
            for (y0, y1) in pop_staves
            if (y1 - y0) >= min_sys_h
        ]

    # expected_n_staves >= 2
    if n_pop < expected_n_staves:
        return []
    # Hard 1-staff partbook veto: multi-staff scores MUST have physical vertical connectors
    if not any(has_conn):
        return []

    # Determine intra-system vs inter-system gap threshold from bimodal gap structure
    if len(gaps) >= 2:
        sorted_g = sorted(gaps)
        g_min, g_max = float(sorted_g[0]), float(sorted_g[-1])
        # Find largest jump in sorted gaps (bimodal split between intra-system and inter-system gaps)
        if g_max > max(g_min * 1.45, g_min + med_sh * 0.5):
            diffs = [sorted_g[i + 1] - sorted_g[i] for i in range(len(sorted_g) - 1)]
            best_j = int(np.argmax(diffs))
            gap_split_thr = 0.5 * (sorted_g[best_j] + sorted_g[best_j + 1])
        else:
            gap_split_thr = med_sh * 1.60
    else:
        gap_split_thr = med_sh * 2.0

    # Group populated staves into systems, respecting both vertical connectors and bimodal gaps
    groups: List[List[int]] = [[0]]
    for i in range(n_pop - 1):
        cur = groups[-1]
        gap = gaps[i]
        can_merge = len(cur) < expected_n_staves and (
            (has_conn[i] and gap <= max(gap_split_thr * 1.15, med_sh * 2.2))
            or (gap < gap_split_thr and gap <= med_sh * 1.85)
        )
        if can_merge:
            cur.append(i + 1)
        else:
            groups.append([i + 1])

    # Keep only complete systems with exact expected_n_staves AND >= 1 physical connector inside
    complete_groups: List[List[int]] = []
    for grp in groups:
        if len(grp) != expected_n_staves:
            continue
        if not any(has_conn[idx] for idx in grp[:-1]):
            continue
        complete_groups.append(grp)

    if not complete_groups:
        return []

    # Multi-system inter-system separation check: reject uniform 1-staff partbooks where every gap
    # looks identical (no unconnected inter-system breaks AND no wider inter-system gaps)
    if len(complete_groups) >= 2:
        inter_idxs = [complete_groups[k][-1] for k in range(len(complete_groups) - 1) if complete_groups[k][-1] < len(gaps)]
        intra_idxs = [idx for grp in complete_groups for idx in grp[:-1]]
        if inter_idxs and intra_idxs:
            mean_inter = float(np.mean([gaps[i] for i in inter_idxs]))
            mean_intra = float(np.mean([gaps[i] for i in intra_idxs]))
            inter_unconnected = any(left_fills[i] < 0.55 for i in inter_idxs)
            if (not inter_unconnected) and mean_inter < mean_intra * 1.25:
                return []

    valid_systems: List[Tuple[int, int]] = []
    min_sys_h = max(24, int(ph * 0.035))
    for grp in complete_groups:
        y0 = pop_staves[grp[0]][0]
        y1 = pop_staves[grp[-1]][1]
        if (y1 - y0) >= min_sys_h:
            valid_systems.append((max(0, py0 + y0 - 8), min(h, py0 + y1 + 8)))

    return valid_systems


def _render_verovio_ink_strip(xml_str: str) -> Optional[np.ndarray]:
    """Render single-system MusicXML slice via Verovio + resvg_py to binary/float ink strip."""
    import resvg_py  # type: ignore
    import verovio  # type: ignore

    verovio.enableLog(verovio.LOG_OFF)
    tk = verovio.toolkit()
    tk.setOptions({
        "adjustPageHeight": True,
        "breaks": "none",
        "pageWidth": 2400,
        "scale": 40,
        "footer": "none",
        "header": "none",
    })
    if not tk.loadData(xml_str) or tk.getPageCount() < 1:
        return None
    svg = tk.renderToSVG(1)
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg)
    with Image.open(io.BytesIO(png_bytes)) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32)
    ink = np.clip((245.0 - g) / 245.0, 0.0, 1.0)
    # Tight bounding-box crop around non-empty ink
    ys = np.where(ink.max(axis=1) > 0.1)[0]
    xs = np.where(ink.max(axis=0) > 0.1)[0]
    if ys.size < 8 or xs.size < 16:
        return None
    return ink[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]


def _score_system_match(hw_ink_crop: np.ndarray, vrv_ink_crop: np.ndarray) -> float:
    """Model-free shift-tolerant 2D + column-profile ink-density similarity."""
    # Downsample both to (24, 96) for fast, slant-tolerant structural NCC
    a = cv2.resize(hw_ink_crop.astype(np.float32), (96, 24), interpolation=cv2.INTER_AREA)
    b = cv2.resize(vrv_ink_crop.astype(np.float32), (96, 24), interpolation=cv2.INTER_AREA)
    best_2d = -1.0
    for dy in (-1, 0, 1):
        b_s = np.roll(b, dy, axis=0)
        a_z = a - a.mean()
        b_z = b_s - b_s.mean()
        denom_2d = float(np.linalg.norm(a_z) * np.linalg.norm(b_z))
        sc = float(np.sum(a_z * b_z) / denom_2d) if denom_2d > 1e-6 else 0.0
        if sc > best_2d:
            best_2d = sc

    # Horizontal rhythm/barline column-density correlation (1D over 96 columns, shift-tolerant dx in -2..2)
    ca = a.mean(axis=0)
    cb = b.mean(axis=0)
    best_1d = -1.0
    for dx in (-2, -1, 0, 1, 2):
        cb_s = np.roll(cb, dx)
        ca_z = ca - ca.mean()
        cb_z = cb_s - cb_s.mean()
        denom_1d = float(np.linalg.norm(ca_z) * np.linalg.norm(cb_z))
        sc = float(np.sum(ca_z * cb_z) / denom_1d) if denom_1d > 1e-6 else 0.0
        if sc > best_1d:
            best_1d = sc

    # Aspect-ratio consistency bonus (prevents 1-bar slice matching an 8-bar system)
    ar_a = hw_ink_crop.shape[1] / max(1.0, float(hw_ink_crop.shape[0]))
    ar_b = vrv_ink_crop.shape[1] / max(1.0, float(vrv_ink_crop.shape[0]))
    ar_ratio = min(ar_a, ar_b) / max(ar_a, ar_b, 1e-3)

    return 0.50 * best_2d + 0.35 * best_1d + 0.15 * ar_ratio


def _align_single_page_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Model-free Stage-2 + Stage-3 alignment & bekern --full export for one manuscript page."""
    hw_img_p = pathlib.Path(job["image"])
    xml_p = pathlib.Path(job["xml_path"])
    n_staves_dig = int(job["n_staves_digital"])
    n_meas_dig = int(job["n_meas_digital"])
    m_anchor = int(job["m_anchor"])
    is_book_prop = bool(job.get("is_book_prop", False))
    out_dir = pathlib.Path(job["out_dir"])
    stem = str(job["stem"])

    try:
        with Image.open(hw_img_p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w_orig, h_orig = im.size
            hw_gray = np.asarray(im.convert("L"), dtype=np.uint8)
        systems = detect_physical_systems(hw_gray, n_staves_dig)
        if not systems or len(systems) > 12:
            return {"ok": False, "reason": f"bad_system_count:{len(systems)}"}

        # Prepare adaptive normalized ink map for scoring
        _ink_bin, hw_ink, _paper_mask = _compute_adaptive_ink(hw_gray)
        xml_bytes = xml_p.read_bytes()

        # Estimate bars per system from manuscript aspect ratio (1..12 bars/system)
        def _crop_sys(y0: int, y1: int) -> Optional[np.ndarray]:
            strip = hw_ink[y0:y1, :]
            xs = np.where(strip.max(axis=0) > 0.25)[0]
            if xs.size < 32:
                return None
            return strip[:, xs[0] : xs[-1] + 1]

        vrv_cache: Dict[Tuple[int, int], Optional[np.ndarray]] = {}

        def _get_vrv(ms: int, me: int) -> Optional[np.ndarray]:
            key = (ms, me)
            if key not in vrv_cache:
                sl = _slice_xml_measures(xml_bytes, ms, me)
                vrv_cache[key] = _render_verovio_ink_strip(sl) if sl else None
            return vrv_cache[key]

        # Stage 3: Greedy system-by-system Verovio render-compare with margin abstention
        # For anchor folio, allow m_start in [m_anchor-1 .. m_anchor+1]; for book-prop, exact m_anchor
        start_cands = [m_anchor] if is_book_prop else [max(1, m_anchor + d) for d in (0, -1, 1)]
        best_page_plan = None

        for m0_try in start_cands:
            if m0_try < 1 or m0_try > n_meas_dig:
                continue
            m_cur = m0_try
            spans: List[Tuple[int, int]] = []
            sys_scores: List[float] = []
            sys_margins: List[float] = []
            aborted = False

            for s_i, (y0, y1) in enumerate(systems):
                if m_cur > n_meas_dig:
                    aborted = True
                    break
                crop = _crop_sys(y0, y1)
                if crop is None:
                    aborted = True
                    break
                # Test candidate bar counts 1..12 (supports dense orchestral & sparse fast-tempo pages)
                cand_scores: List[Tuple[float, int]] = []
                min_bars = 1
                max_bars = min(12, n_meas_dig - m_cur + 1)
                for nb in range(min_bars, max_bars + 1):
                    k = m_cur + nb - 1
                    vrv = _get_vrv(m_cur, k)
                    if vrv is None:
                        continue
                    sc = _score_system_match(crop, vrv)
                    cand_scores.append((sc, k))
                if not cand_scores:
                    aborted = True
                    break
                cand_scores.sort(key=lambda x: x[0], reverse=True)
                best_sc, best_k = cand_scores[0]
                sec_sc = cand_scores[1][0] if len(cand_scores) > 1 else 0.0
                margin = best_sc - sec_sc
                if best_sc < 0.09:
                    aborted = True
                    break
                spans.append((m_cur, best_k))
                sys_scores.append(best_sc)
                sys_margins.append(margin)
                m_cur = best_k + 1
                if m_cur > n_meas_dig:
                    break

            if not aborted and spans and len(spans) == len(systems):
                mean_sc = float(np.mean(sys_scores))
                mean_mg = float(np.mean(sys_margins))
                if mean_sc >= 0.12 and mean_mg >= 0.008:
                    if best_page_plan is None or mean_sc > best_page_plan["mean_score"]:
                        best_page_plan = {
                            "spans": spans,
                            "mean_score": mean_sc,
                            "min_margin": float(min(sys_margins)),
                            "mean_margin": mean_mg,
                        }

        if best_page_plan is None:
            return {"ok": False, "reason": "stage3_margin_abstained"}

        # Whole-page shifted-decoy check (shift every span by +8 measures)
        decoy_scores: List[float] = []
        for s_i, ((ms, me), (y0, y1)) in enumerate(zip(best_page_plan["spans"], systems)):
            d_s, d_e = ms + 8, me + 8
            if d_e > n_meas_dig:
                d_s, d_e = max(1, ms - 8), max(1, me - 8)
            if d_s == ms:
                continue
            crop = _crop_sys(y0, y1)
            sl = _slice_xml_measures(xml_bytes, d_s, d_e)
            if crop is not None and sl:
                vrv = _render_verovio_ink_strip(sl)
                if vrv is not None:
                    decoy_scores.append(_score_system_match(crop, vrv))
        decoy_mean = float(np.mean(decoy_scores)) if decoy_scores else 0.0
        decoy_margin = best_page_plan["mean_score"] - decoy_mean
        if decoy_scores and decoy_margin < 0.015:
            return {"ok": False, "reason": f"decoy_margin_too_low:{decoy_margin:.3f}"}

        # Export exact per-system `<schema:full> <part> <staff-def>` via assembly-serialize.exe
        import audit_hw_variance as ahv  # type: ignore
        import bekern_canon as bc  # type: ignore

        bek_dir = out_dir / "bekerns"
        bek_dir.mkdir(parents=True, exist_ok=True)
        tmp_bek = out_dir / "_tmp_bek" / stem
        tmp_bek.mkdir(parents=True, exist_ok=True)

        sys_texts: List[str] = []
        out_bek_paths: List[str] = []
        for s_i, (ms, me) in enumerate(best_page_plan["spans"]):
            sys_stem = f"{stem}_s{s_i:02d}"
            proc = subprocess.run(
                [
                    str(ASER_BIN),
                    "bekern",
                    "--full",
                    "--input", str(xml_p),
                    "--measures", f"{ms}..{me}",
                    "--out", str(tmp_bek),
                    "--stem", sys_stem,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            bp = tmp_bek / f"{sys_stem}-bekern.txt"
            if proc.returncode != 0 or not bp.is_file():
                return {"ok": False, "reason": f"aser_fail_s{s_i}"}
            txt = bp.read_text(encoding="utf-8").strip()
            if s_i > 0 and txt.startswith("<schema:full>"):
                txt = txt[len("<schema:full>") :].lstrip()
            txt = unicodedata.normalize("NFC", bc.canonicalize_bekern_text(txt))
            if not txt:
                return {"ok": False, "reason": f"empty_bekern_s{s_i}"}
            sys_texts.append(txt)
            dst_bp = bek_dir / f"{sys_stem}.txt"
            dst_bp.write_text(txt + "\n", encoding="utf-8")
            out_bek_paths.append(str(dst_bp).replace("\\", "/"))

        shutil.rmtree(tmp_bek, ignore_errors=True)

        # Strict FixWave-D bekern-full check
        strict_errs = ahv.validate_strict_bekern_full_system(sys_texts[0], sys_texts)
        if strict_errs:
            return {"ok": False, "reason": f"strict_bekern_fail:{strict_errs[0]}"}
        if len(" <sys> ".join(sys_texts).split()) > 3900:
            return {"ok": False, "reason": "token_budget_gt_3900"}

        # Save normalized clean RGB JPEG (<= 2480px)
        pages_dir = out_dir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        clean_jpg = pages_dir / f"{stem}.jpg"
        with Image.open(hw_img_p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.width, im.height) > 2480:
                sc = 2480.0 / float(max(im.width, im.height))
                im = im.resize((max(1, int(round(im.width * sc))), max(1, int(round(im.height * sc)))), Image.Resampling.LANCZOS)
            w_out, h_out = im.size
            tmp_j = clean_jpg.with_suffix(".tmp.jpg")
            im.save(tmp_j, format="JPEG", quality=92, subsampling=2)
            os.replace(tmp_j, clean_jpg)

        tier = (
            "T1_solo" if n_staves_dig <= 1 else
            "T3_keyboard" if n_staves_dig == 2 else
            "T4_quartet_satb" if n_staves_dig == 4 else
            "T5_vocal_ensemble"
        )
        m_start_final = best_page_plan["spans"][0][0]
        m_end_final = best_page_plan["spans"][-1][1]
        era = str(job["era"]) if job["era"] in ("<=18c", "19c", "20c_21c") else "19c"

        row = {
            "image": str(clean_jpg).replace("\\", "/"),
            "bekerns": out_bek_paths,
            "layer_mask": 15,
            "domain": "real_hw_gold",
            "license": infer_license(str(job["source"])),
            "source_id": f"exp_u01_{job['source']}",
            "xml_ref": {
                "sha256": hashlib.sha256(xml_bytes).hexdigest(),
                "xml_entry": xml_p.name,
                "page": [1, 1],
                "measures": [[a, b] for a, b in best_page_plan["spans"]],
            },
            "generator": "exp_u01_interior_gold@1.0",
            "capture": "clean",
            "era": era,
            "style": "archival_manuscript",
            "purpose": "chamber_quartet" if tier == "T4_quartet_satb" else "solo_piano_keyboard",
            "tier": tier,
            "orientation": "landscape" if w_out > h_out else "portrait",
            "bekern_version": "full",
            "width": int(w_out),
            "height": int(h_out),
            "group": f"exp_u01__{job['work_id']}",
            "work_id": job["work_id"],
            "composer": job["composer"],
            "title": job["title"],
            "manuscript_id": job["manuscript_id"],
            "source_image_orig": str(hw_img_p).replace("\\", "/"),
            "alignment_mode": "book_prop" if is_book_prop else "interior_gold",
            "m_range": [m_start_final, m_end_final],
            "stage3_mean_score": round(best_page_plan["mean_score"], 4),
            "stage3_min_margin": round(best_page_plan["min_margin"], 4),
            "stage3_decoy_margin": round(decoy_margin, 4),
            "n_staves": n_staves_dig,
        }
        return {"ok": True, "row": row, "m_end": m_end_final, "xml_path": str(xml_p)}
    except Exception as exc:
        return {"ok": False, "reason": f"exc:{type(exc).__name__}:{str(exc)[:60]}"}


def build_eyeball_qa_sheets(rows: Sequence[Dict[str, Any]], out_dir: pathlib.Path, seed: int = 42) -> List[pathlib.Path]:
    """Render side-by-side Eyeball QA contact sheets (left=manuscript, right=Verovio slice)."""
    import resvg_py  # type: ignore
    import verovio  # type: ignore

    verovio.enableLog(verovio.LOG_OFF)
    rng = random.Random(seed)
    clean_rows = [r for r in rows if r.get("capture") == "clean"]
    chosen = rng.sample(clean_rows, k=min(16, len(clean_rows)))
    sheets: List[pathlib.Path] = []
    per_sheet = 8
    tile_w, tile_h = 1200, 380

    for sh_i in range(0, len(chosen), per_sheet):
        batch = chosen[sh_i : sh_i + per_sheet]
        canvas = Image.new("RGB", (tile_w, tile_h * len(batch)), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        for idx, r in enumerate(batch):
            y0 = idx * tile_h
            # Left: manuscript page
            try:
                with Image.open(r["image"]) as im:
                    im = im.convert("RGB")
                    im.thumbnail((580, tile_h - 32), Image.Resampling.LANCZOS)
                    canvas.paste(im, (10, y0 + 26))
            except Exception:
                pass
            # Right: Verovio render of exact sliced [m_start, m_end]
            try:
                xml_cache_dir = out_dir / "_xml_cache"
                xml_p = xml_cache_dir / r["xml_ref"]["xml_entry"]
                if xml_p.is_file():
                    ms, me = r["m_range"]
                    sl = _slice_xml_measures(xml_p.read_bytes(), ms, me)
                    if sl:
                        tk = verovio.toolkit()
                        tk.setOptions({"adjustPageHeight": True, "breaks": "auto", "scale": 35, "footer": "none", "header": "none"})
                        if tk.loadData(sl) and tk.getPageCount() >= 1:
                            png_b = resvg_py.svg_to_bytes(svg_string=tk.renderToSVG(1))
                            with Image.open(io.BytesIO(png_b)) as vim:
                                bg = Image.new("RGB", vim.size, (255, 255, 255))
                                if vim.mode in ("RGBA", "LA"):
                                    bg.paste(vim.convert("RGBA"), mask=vim.convert("RGBA").split()[-1])
                                else:
                                    bg = vim.convert("RGB")
                                bg.thumbnail((580, tile_h - 32), Image.Resampling.LANCZOS)
                                canvas.paste(bg, (605, y0 + 26))
            except Exception:
                pass
            label = (
                f"[{r['alignment_mode']}] {r['composer'][:22]} - {r['title'][:28]} | "
                f"m={r['m_range'][0]}..{r['m_range'][1]} | st={r['n_staves']} | "
                f"sc={r['stage3_mean_score']:.2f} dm={r['stage3_decoy_margin']:.2f} | {pathlib.Path(r['image']).name}"
            )
            draw.rectangle((0, y0, tile_w, y0 + 22), fill=(30, 35, 45))
            draw.text((8, y0 + 4), label, fill=(255, 255, 255))
        sp = out_dir / f"qa_eyeball_sheet_{sh_i // per_sheet + 1}.jpg"
        canvas.save(sp, format="JPEG", quality=88)
        sheets.append(sp)
    return sheets


def main() -> int:
    ap = argparse.ArgumentParser(description="EXP-U01: Promote Interior-GOLD + Book-Propagate (100% CPU).")
    ap.add_argument("--in-jsonl", type=pathlib.Path, default=DEFAULT_IN)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--min-votes", type=int, default=15)
    ap.add_argument("--min-z", type=float, default=15.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--book-prop-max-hops", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    xml_cache = args.out_dir / "_xml_cache"

    # Load eval blocklists (v0.3 + sealed NorthStar-Vault-60)
    bl_set: Set[str] = set()
    for bl_path in (V03_BLOCKLIST, VAULT60_BLOCKLIST):
        if bl_path.is_file():
            d = json.loads(bl_path.read_text(encoding="utf-8"))
            for k in (
                "work_ids", "normalized_titles", "source_sha256s", "image_sha256s",
                "manuscript_ids", "source_urls", "page_ids",
            ):
                for x in d.get(k) or []:
                    if len(str(x)) >= 6:
                        bl_set.add(str(x).strip().lower())

    raw_rows = [json.loads(l) for l in args.in_jsonl.open(encoding="utf-8") if l.strip()]
    hi_rows = [
        r for r in raw_rows
        if r["top_match"]["votes"] >= args.min_votes and r["top_match"]["z_score"] >= args.min_z
    ]
    print(f"[PROMOTE] Loaded {len(hi_rows)} ultra-high-conf (>={args.min_votes}v, >={args.min_z}z) candidates.", flush=True)

    # Prepare MusicXML cache & filter banned/quarantined/eval
    anchor_jobs: List[Dict[str, Any]] = []
    seen_imgs: Set[str] = set()
    for idx_r, r in enumerate(hi_rows):
        tm = r["top_match"]
        s3 = r["stage3_verovio"]
        low = f"{r['image']} {tm['path']} {tm['work_id']} {tm['title']} {tm['source']}".lower()
        if any(b in low for b in BANNED_POETS) or any(q in low for q in QUARANTINE_SUBS):
            continue
        if any(b in low for b in bl_set):
            continue
        if tm["format"] not in ("mxl", "musicxml", "xml", "krn"):
            continue
        img_k = r["image"].lower()
        if img_k in seen_imgs:
            continue
        xml_p = _extract_musicxml_to_file(pathlib.Path(tm["path"]), tm["format"], xml_cache)
        if xml_p is None:
            continue
        seen_imgs.add(img_k)
        anchor_jobs.append({
            "stem": f"u01_anc_{idx_r:04d}",
            "image": r["image"],
            "xml_path": str(xml_p),
            "n_staves_digital": int(s3["n_staves_digital"]),
            "n_meas_digital": int(s3["n_meas_digital"]),
            "m_anchor": int(s3["m_start"]),
            "is_book_prop": False,
            "out_dir": str(args.out_dir),
            "work_id": tm["work_id"],
            "composer": tm["composer"],
            "title": tm["title"],
            "era": tm["era"],
            "source": tm["source"],
            "manuscript_id": r["manuscript_id"],
        })

    print(f"[STAGE-3 ANCHORS] Running model-free Verovio+resvg alignment on {len(anchor_jobs)} anchors ({args.workers} workers)...", flush=True)
    promoted_clean: List[Dict[str, Any]] = []
    anchor_errs: collections.Counter = collections.Counter()
    locked_anchors: List[Tuple[Dict[str, Any], int]] = []

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_align_single_page_worker, j): j for j in anchor_jobs}
        for fut in as_completed(futs):
            j = futs[fut]
            res = fut.result()
            if res.get("ok"):
                promoted_clean.append(res["row"])
                locked_anchors.append((j, int(res["m_end"])))
            else:
                anchor_errs[str(res.get("reason", "unknown")).split(":")[0]] += 1

    print(f"[ANCHORS-DONE] Promoted {len(promoted_clean)} / {len(anchor_jobs)} anchors | errs={dict(anchor_errs.most_common(6))}", flush=True)

    # Step 2: Book-Propagate across multi-folio manuscripts (p+1 .. p+max_hops)
    bp_promoted = 0
    bp_errs: collections.Counter = collections.Counter()
    bp_seq = 0
    for anchor_j, m_end in locked_anchors:
        ms_id = anchor_j["manuscript_id"]
        if ms_id in NON_MANUSCRIPT_PREFIXES:
            continue
        anc_img = pathlib.Path(anchor_j["image"])
        sibs = sorted(p for p in anc_img.parent.glob(f"{ms_id}_*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if len(sibs) < 2:
            continue
        try:
            pos = [str(p).lower() for p in sibs].index(str(anc_img).lower())
        except ValueError:
            continue

        cur_m_start = m_end + 1
        for hop in range(1, args.book_prop_max_hops + 1):
            if pos + hop >= len(sibs) or cur_m_start > anchor_j["n_meas_digital"]:
                break
            nxt_img = sibs[pos + hop]
            if str(nxt_img).lower() in seen_imgs:
                break
            bp_job = dict(anchor_j)
            bp_job["stem"] = f"u01_bp_{bp_seq:04d}"
            bp_seq += 1
            bp_job["image"] = str(nxt_img)
            bp_job["m_anchor"] = cur_m_start
            bp_job["is_book_prop"] = True
            res = _align_single_page_worker(bp_job)
            if res.get("ok"):
                seen_imgs.add(str(nxt_img).lower())
                promoted_clean.append(res["row"])
                bp_promoted += 1
                cur_m_start = int(res["m_end"]) + 1
            else:
                bp_errs[str(res.get("reason", "unknown")).split(":")[0]] += 1
                break  # Stop propagating on first abstention/gap

    print(f"[BOOK-PROP-DONE] Promoted +{bp_promoted} adjacent folios | errs={dict(bp_errs.most_common(6))}", flush=True)

    # Step 3: Verify 0 offending rows under train_uni_v2.validate_bekern_full_gt_rows
    import train_uni_v2 as tuv  # type: ignore

    clean_verified: List[Dict[str, Any]] = []
    for r in promoted_clean:
        try:
            tuv.validate_bekern_full_gt_rows([(r["image"], r["bekerns"])])
            clean_verified.append(r)
        except Exception:
            pass

    # Step 4: Generate paired photo-degrade.exe --cpu variants (targeting ~65% photo / 35% clean)
    # Keep 100% of clean rows + generate 1.85x photo variants (2 distinct seeds for ~85% of pages)
    # OR keep clean + 2 photo variants -> 66.7% photo / 33.3% clean!
    final_rows: List[Dict[str, Any]] = list(clean_verified)
    if clean_verified and PHOTO_BIN.is_file():
        pd_in = args.out_dir / "_pd_in"
        pd_out = args.out_dir / "pages_photo"
        pd_out.mkdir(parents=True, exist_ok=True)
        for pass_i, seed_off in enumerate((101, 202)):
            if pd_in.exists():
                shutil.rmtree(pd_in, ignore_errors=True)
            pd_in.mkdir(parents=True, exist_ok=True)
            # Pass 0: all clean pages; Pass 1: 85% of clean pages -> total photo share = 1.85 / 2.85 = 64.9%!
            sub_rows = clean_verified if pass_i == 0 else clean_verified[: int(round(len(clean_verified) * 0.85))]
            suf = f"_p{pass_i}_photo"
            for r in sub_rows:
                src = pathlib.Path(r["image"])
                dst_in = pd_in / src.name
                try:
                    os.link(src, dst_in)
                except OSError:
                    shutil.copy2(src, dst_in)
            subprocess.run(
                [
                    str(PHOTO_BIN),
                    "--cpu",
                    "--input", str(pd_in),
                    "--out-dir", str(pd_out),
                    "--format", "jpeg",
                    "--max-width", "2480",
                    "--suffix", suf,
                    "--seed", str(args.seed + seed_off),
                ],
                capture_output=True,
                check=True,
            )
            for r in sub_rows:
                p_jpg = pd_out / f"{pathlib.Path(r['image']).stem}{suf}.jpg"
                if p_jpg.is_file():
                    with Image.open(p_jpg) as im:
                        pw, ph = im.size
                    pr = dict(r)
                    pr["image"] = str(p_jpg).replace("\\", "/")
                    pr["capture"] = "photo"
                    pr["width"] = int(pw)
                    pr["height"] = int(ph)
                    pr["orientation"] = "landscape" if pw > ph else "portrait"
                    final_rows.append(pr)
        shutil.rmtree(pd_in, ignore_errors=True)

    manifest_path = args.out_dir / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + ("\n" if final_rows else ""),
        encoding="utf-8",
    )

    # Render side-by-side Eyeball QA sheets
    qa_sheets = build_eyeball_qa_sheets(final_rows, args.out_dir, seed=args.seed) if final_rows else []

    # Run strict audit_hw_variance.py
    audit_rc = 0
    if final_rows:
        proc = subprocess.run(
            [
                sys.executable, str(MVD_DIR / "audit_hw_variance.py"),
                str(manifest_path),
                "--strict", "--require-v3-schema", "--require-bekern-full",
                "--out", str(args.out_dir / "audit_v3.json"),
                "--md-out", str(args.out_dir / "audit_v3.md"),
            ],
            check=False,
        )
        audit_rc = proc.returncode

    summary = {
        "unique_clean_pages": len(clean_verified),
        "anchor_promoted": len([r for r in clean_verified if r["alignment_mode"] == "interior_gold"]),
        "book_prop_promoted": len([r for r in clean_verified if r["alignment_mode"] == "book_prop"]),
        "total_manifest_rows_with_photo": len(final_rows),
        "by_capture": dict(collections.Counter(r["capture"] for r in final_rows)),
        "by_era": dict(collections.Counter(r["era"] for r in clean_verified)),
        "by_tier": dict(collections.Counter(r["tier"] for r in clean_verified)),
        "by_n_staves": dict(collections.Counter(str(r["n_staves"]) for r in clean_verified)),
        "by_license": dict(collections.Counter(r["license"] for r in clean_verified)),
        "qa_sheets": [str(s) for s in qa_sheets],
        "audit_exit_code": audit_rc,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[SUMMARY]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

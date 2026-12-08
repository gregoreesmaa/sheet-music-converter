#!/usr/bin/env python3
"""Symbolic GPU-Query / CPU-DP Aligner for Cached & Indexed Real-HW GOLD Pools.

Uses a trained UniOMR model (e.g. EXP-L5c 400, NS 58.29) ONLY as a noisy symbolic query
to identify the exact song/part spine and exact per-system [m_start, m_end] measure range
against clean ground-truth digital MusicXML/KRN scores — NEVER using model tokens as GT!

Supported pools (--pool):
  - wien           : Wienbibliothek MHc-5391 Winterreise (68 cached JPEGs) <-> OpenScore Lieder 01..12
  - onb_berg       : ÖNB 10031AC9 Berg String Quartet Op. 3 (72 cached canvases) <-> berg_op3_4st.musicxml
  - sbb_cached     : Cached SBB/BSB/SLUB 19c-20c canvases <-> clean PDMX-CC0 / OpenScore / BCFB .mxl
  - nifc_partbooks : 19c-20c PL-CZ / PL-Kk / PL-STAb multi-part NIFC manuscripts (part-spine + bar ID)
  - all            : Inventory/dry-run across all 4 pools

ZERO GPU touched during --dry-run, cached --preds-dir runs, or unit tests.
ZERO C:\\ bytes written (all caches/temp forced to D:\\tmp\\).
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

if os.name == "nt" and Path("D:/").exists():
    _WIN_TMP = r"D:\tmp\rerender_full\tmp"
    os.makedirs(_WIN_TMP, exist_ok=True)
    for _env_k in ("TEMP", "TMP", "TMPDIR"):
        _cur_v = os.environ.get(_env_k, "")
        if not _cur_v or _cur_v.upper().startswith("C:"):
            os.environ[_env_k] = _WIN_TMP

import argparse
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageOps, UnidentifiedImageError
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

_ORIG_CUDA_VISIBLE = os.environ.get("CUDA_VISIBLE_DEVICES")
import align_gold_via_bekern as ag  # noqa: E402
if _ORIG_CUDA_VISIBLE is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _ORIG_CUDA_VISIBLE
import audit_hw_variance as awv  # noqa: E402
import bekern_full as bf  # noqa: E402

ASER_BIN = REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / ("assembly-serialize.exe" if os.name == "nt" else "assembly-serialize")

WIEN_WR_IMG_DIR = Path(r"D:\tmp\imslp_sbb_wien_gold1\images\Wienbibliothek_MHc-5391_vlid435712")
WIEN_WR_MXL_ROOT = Path(r"D:\tmp\openscore-lieder\scores\Schubert,_Franz\Winterreise,_D.911")
WIEN_W2_JOBS_JSONL = Path(r"D:\tmp\wien_gold_w2\jobs.jsonl")
POLONA_JOBS_JSONL = Path(r"D:\tmp\polona_paired_gold\jobs.jsonl")
RISM_BULK_JOBS_JSONL = Path(r"D:\tmp\rism_bulk_gold\jobs.jsonl")
NIFC_PARTBOOKS_STAGED_JSONL = Path(r"D:\tmp\nifc_partbooks_staged\staged_partbooks_manifest.jsonl")
IMSLP_MSS_W2_JSONL = Path(r"D:\tmp\imslp_mss_gold_w2\paired_manifest.jsonl")
ONB_BERG_IMG_DIR = Path(r"D:\tmp\onb_gold1\canvases\10031AC9")
ONB_BERG_XML = Path(r"D:\tmp\onb_gold1\xml_cache\berg_op3_4st.musicxml")
ONB_GOLD1_DIR = Path(r"D:\tmp\onb_gold1")
ONB_CANDS_JSONL = Path(r"D:\tmp\onb_musman\onb_gold_candidates.jsonl")
SBB_CACHED_IMG_DIR = Path(r"D:\tmp\imslp_sbb_wien_gold1\images")
IMSLP_GOLD_CANDS = Path(r"D:\tmp\imslp_ppn_crosswalk\imslp_19c20c_gold_candidates.jsonl")
PDM_CACHED_DIRS: Tuple[Path, ...] = (
    Path(r"D:\tmp\pdm-bach-chopin-hw"),
    Path(r"D:\tmp\pdm-openscore-hw"),
    Path(r"D:\tmp\pdm-openscore-sq-hw"),
)
NIFC_POLISH_HW_DIR = Path(r"D:\tmp\nifc-polish-hw")
NIFC_DONE_ROOT = Path(r"D:\tmp")
NIFC_REPO = Path(r"D:\tmp\nifc_polish_scores\repo")

ALLOW_DIGITAL_SOURCES = {"pdmx_curated", "openscore_lieder", "openscore_sq", "bach_chorales_fb", "nifc_chopin"}
PARTBOOK_SIGLA = {"PL-CZ", "PL-KK", "PL-STAB"}
BLOCKED_SUBSTRINGS = ("gallica", "bnf.fr", "by-nc", "noc-nc", "non-commercial", "dcml", "openewld", "muscima", "mozart-k458", "k458", "k.458")


# ---------------------------------------------------------------------------
# 1. Single-Part MusicXML Extraction (for NIFC Part-Books)
# ---------------------------------------------------------------------------

def list_musicxml_parts(xml_bytes: bytes) -> List[Tuple[str, str]]:
    """Return list of (part_id, part_name) from a MusicXML partwise document."""
    root = ET.fromstring(xml_bytes)
    names: Dict[str, str] = {}
    for sp in root.findall("./part-list/score-part"):
        pid = sp.attrib.get("id", "")
        pn = (sp.findtext("part-name") or pid).strip()
        if pid:
            names[pid] = pn
    out: List[Tuple[str, str]] = []
    for p in root.findall("part"):
        pid = p.attrib.get("id", "")
        if pid:
            out.append((pid, names.get(pid, pid)))
    return out


def extract_part_musicxml_bytes(xml_bytes: bytes, part_id: str) -> bytes:
    """Extract a single <part id='part_id'> into a standalone valid MusicXML 3.1 document."""
    root = ET.fromstring(xml_bytes)
    new_root = ET.Element(root.tag, dict(root.attrib))
    for child in root:
        if child.tag == "part-list":
            new_pl = ET.SubElement(new_root, "part-list")
            for sp in child.findall("score-part"):
                if sp.attrib.get("id") == part_id:
                    new_pl.append(copy.deepcopy(sp))
        elif child.tag == "part":
            if child.attrib.get("id") == part_id:
                new_root.append(copy.deepcopy(child))
        else:
            new_root.append(copy.deepcopy(child))
    return ET.tostring(new_root, encoding="utf-8", xml_declaration=True)


# ---------------------------------------------------------------------------
# 2. Symbolic DP Alignment with Strict Decoy / Part-Spine Margin
# ---------------------------------------------------------------------------

def split_decoded_systems(bekern_text: str) -> List[str]:
    """Split a full-page decoded bekern string into per-system strings."""
    toks = bekern_text.strip().split()
    if not toks:
        return []
    systems: List[List[str]] = []
    cur: List[str] = []
    for tk in toks:
        if tk == "<sys>":
            if cur:
                systems.append(cur)
                cur = []
        else:
            cur.append(tk)
    if cur:
        systems.append(cur)
    # Filter out header-only chunks with no notes/bars
    out = [" ".join(s) for s in systems if any(t == "bar" or t in ("A", "B", "C", "D", "E", "F", "G") for t in s)]
    return out


def has_black_cutout_hole(
    img_path: Path,
    *,
    luma_thr: int = 28,
    min_area_frac: float = 0.05,
) -> Tuple[bool, float]:
    """Detect large solid black scissor cut-out / paste-over rectangles inside the staff band
    (e.g. Berg c036). Uses a 7x7 morphological erosion (MinFilter) on a <=360px grayscale
    thumbnail so normal dense ink strokes vanish while solid black holes >=5% of image area trigger.
    """
    try:
        with Image.open(img_path) as im:
            g = ImageOps.exif_transpose(im).convert("L")
            g.thumbnail((360, 360), Image.Resampling.BILINEAR)
            w, h = g.size
            if w < 32 or h < 32:
                return False, 0.0
            # Binary mask: 255 where pixel is solid black (< luma_thr), else 0
            dark_im = g.point(lambda v: 255 if v < luma_thr else 0)
            # Erode by 7x7 so thin lines / noteheads / beams disappear; only solid black blocks survive
            eroded = dark_im.filter(ImageFilter.MinFilter(7))
            arr = np.asarray(eroded, dtype=np.uint8)
            y0, y1 = int(h * 0.10), max(int(h * 0.90), int(h * 0.10) + 1)
            x0, x1 = int(w * 0.10), max(int(w * 0.90), int(w * 0.10) + 1)
            interior = arr[y0:y1, x0:x1] > 0
            frac = float(interior.sum()) / float(w * h)
            return frac >= float(min_area_frac), round(frac, 4)
    except Exception:
        return False, 0.0


def _visual_bar_count(a: int, b: int, measures: Optional[Sequence[Any]] = None) -> int:
    """Count visual bars in 1-based [a, b], collapsing consecutive all-rest runs (multi-bar rests) to 1."""
    if measures is None or not measures:
        return max(1, int(b) - int(a) + 1)
    n_m = len(measures)
    lo = max(0, int(a) - 1)
    hi = min(n_m, int(b))
    if hi <= lo:
        return 1
    vis = 0
    in_rest_run = False
    for idx in range(lo, hi):
        m = measures[idx]
        is_rest = len(getattr(m, "melody_pitches", ())) == 0
        if is_rest:
            if not in_rest_run:
                vis += 1
                in_rest_run = True
        else:
            vis += 1
            in_rest_run = False
    return max(1, vis)


def has_extreme_bar_skew(
    measure_ranges: Sequence[Sequence[int]],
    *,
    total_work_measures: Optional[int] = None,
    max_ratio: float = 2.0,
    measures: Optional[Sequence[Any]] = None,
    allow_short_last_system: bool = False,
) -> Tuple[bool, float]:
    """Reject pages with extreme system bar-count skew (max_bars / min_bars >= 2.0) across
    non-final systems (and across ALL systems on non-final pages of a work, catching [6,7,3]
    over-grabs like c061 while permitting short coda/section endings and partbook multi-bar rests).
    """
    if len(measure_ranges) < 2:
        return False, 1.0
    is_final_page = (
        total_work_measures is not None
        and total_work_measures > 0
        and int(measure_ranges[-1][1]) >= int(total_work_measures)
    )
    drop_last = is_final_page or allow_short_last_system or (len(measure_ranges) == 2 and total_work_measures is None)
    check_ranges = measure_ranges[:-1] if drop_last else measure_ranges
    if len(check_ranges) < 2:
        return False, 1.0
    counts = [_visual_bar_count(a, b, measures) for a, b in check_ranges]
    ratio = float(max(counts)) / float(min(counts))
    return ratio >= float(max_ratio), round(ratio, 3)


def _folio_sort_key(stem: str) -> Tuple[Any, ...]:
    """Natural numeric sort key so c001..c100 / page_1..page_20 sort in true folio order."""
    parts = re.split(r"(\d+)", str(stem))
    return tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in parts)


def _select_best_monotonic_nonoverlapping(
    items: Sequence[Tuple[int, int, int, float]],
) -> List[int]:
    """Given (orig_idx, start_bar, end_bar, weight) sorted in folio order, return indices of the
    maximum-weight strictly monotonic non-overlapping chain (prev.end_bar < next.start_bar).
    """
    n = len(items)
    if n == 0:
        return []
    dp = [float(items[i][3]) for i in range(n)]
    parent = [-1] * n
    for i in range(n):
        _, si, _ei, wi = items[i]
        for j in range(i):
            _, _sj, ej, _wj = items[j]
            if ej < si and dp[j] + wi > dp[i]:
                dp[i] = dp[j] + wi
                parent[i] = j
    best_end = max(range(n), key=lambda i: dp[i])
    chosen: List[int] = []
    cur = best_end
    while cur != -1:
        chosen.append(items[cur][0])
        cur = parent[cur]
    chosen.reverse()
    return chosen


class _OffsetRangeCache:
    """View into a work-level `range_cache` translating 1-based local slice keys by `offset`."""

    __slots__ = ("_base", "_offset")

    def __init__(self, base: Dict[Tuple[int, int], Any], offset: int) -> None:
        self._base = base
        self._offset = int(offset)

    def get(self, key: Tuple[int, int], default: Any = None) -> Any:
        a, b = key
        return self._base.get((a + self._offset, b + self._offset), default)

    def __setitem__(self, key: Tuple[int, int], value: Any) -> None:
        a, b = key
        self._base[(a + self._offset, b + self._offset)] = value


def is_truncated_prediction(decoded_bekern: str, *, max_pred_tokens: int = 4000) -> bool:
    """Return True when a decoded prediction hit the decoder max-length ceiling without terminating.

    Cached greedy predictions normally strip `<eos>` on normal termination, so sequences below
    `max_pred_tokens` (default 4000 vs max_len=4096) are treated as complete. Sequences reaching
    `>= max_pred_tokens` without an explicit `<eos>` token are rejected as truncated (preventing
    partial 1–3 bar false-positive anchor matches on dense orchestral pages).
    """
    if max_pred_tokens <= 0:
        return False
    toks = decoded_bekern.split()
    if len(toks) < max_pred_tokens:
        return False
    return "<eos>" not in toks


def estimate_pred_staves(sys_strs: Sequence[str]) -> Optional[int]:
    """Estimate predicted staves-per-system from decoded `<staff-def>` counts (median across systems)."""
    counts = [s.count("<staff-def>") for s in sys_strs if s.count("<staff-def>") > 0]
    if not counts:
        return None
    counts.sort()
    mid = len(counts) // 2
    if len(counts) % 2 == 1:
        return int(counts[mid])
    return int(round(0.5 * (counts[mid - 1] + counts[mid])))


def count_musicxml_staves(xml_bytes: Optional[bytes]) -> Optional[int]:
    """Count total staves across all `<part>` elements in a MusicXML payload.

    Each `<part>` contributes `max(<staves>)` (default 1 when `<staves>` is absent).
    Returns None if `xml_bytes` is empty, unparseable, or contains no `<part>` elements.
    """
    if not xml_bytes:
        return None
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return None
    total_staves = 0
    n_parts = 0
    for elem in root:
        tag = elem.tag.split("}", 1)[-1]
        if tag != "part":
            continue
        n_parts += 1
        part_staves = 1
        for child in elem.iter():
            ctag = child.tag.split("}", 1)[-1]
            if ctag == "staves" and child.text:
                try:
                    val = int(child.text.strip())
                    if val > part_staves:
                        part_staves = val
                except ValueError:
                    pass
        total_staves += part_staves
    return total_staves if n_parts > 0 else None


def get_candidate_n_staves(cand: Dict[str, Any]) -> Optional[int]:
    """Return cached or freshly parsed total staff count for a candidate dict."""
    if cand.get("n_staves") is not None:
        try:
            v = int(cand["n_staves"])
            return v if v > 0 else None
        except (TypeError, ValueError):
            pass
    if "_n_staves" in cand:
        return cand["_n_staves"]
    n_st = count_musicxml_staves(cand.get("xml_bytes"))
    cand["_n_staves"] = n_st
    return n_st


def align_decoded_page_to_candidates(
    decoded_bekern: str,
    candidates: Sequence[Dict[str, Any]],
    *,
    min_sys_score: float = 0.60,
    min_pitch_score: float = 0.50,
    min_dp_margin: float = 0.03,
    min_cand_margin: float = 0.06,
    min_systems: int = 1,
    enforce_bar_skew: bool = True,
    max_pred_tokens: int = 4000,
    max_staff_diff: Optional[int] = 1,
) -> Dict[str, Any]:
    """Align a decoded bekern page against 1+ digital MusicXML candidates/parts via monotonic DP.

    Each candidate dict must provide:
      - cand_id: str
      - xml_bytes: bytes (or pre-extracted 'measures': List[MeasureSignature])
      - optional part_id: str
    Enforces strict score floor (>=0.60), within-candidate DP margin, runner-up decoy margin,
    non-final system bar-count skew guard (max/min < 2.0), truncated-prediction rejection
    (>= 4000 tokens without <eos>), and arrangement staff-count compatibility (|gt - pred| <= 1).
    """
    if is_truncated_prediction(decoded_bekern, max_pred_tokens=max_pred_tokens):
        return {
            "accepted": False,
            "reason": f"truncated_prediction({len(decoded_bekern.split())}>={max_pred_tokens})",
        }

    sys_strs = split_decoded_systems(decoded_bekern)
    if len(sys_strs) < min_systems:
        return {"accepted": False, "reason": f"too_few_decoded_systems({len(sys_strs)}<{min_systems})"}

    sys_sigs = [ag.parse_bekern_system_signature(s, sys_idx=i) for i, s in enumerate(sys_strs)]
    if not sys_sigs or all(len(s.melody_pitches) < 3 for s in sys_sigs):
        return {"accepted": False, "reason": "empty_decoded_pitch_stream"}

    pred_staves = estimate_pred_staves(sys_strs)
    n_staff_mismatch = 0
    first_staff_mm: Optional[Tuple[int, int]] = None

    scored: List[Tuple[float, Dict[str, Any], ag.AlignmentResult, Sequence[Any]]] = []
    for cand in candidates:
        if max_staff_diff is not None and pred_staves is not None:
            gt_staves = get_candidate_n_staves(cand)
            if gt_staves is not None and abs(gt_staves - pred_staves) > max_staff_diff:
                n_staff_mismatch += 1
                if first_staff_mm is None:
                    first_staff_mm = (gt_staves, pred_staves)
                continue
        measures = cand.get("measures")
        if measures is None:
            measures, _meta = ag.extract_mxl_measures(cand["xml_bytes"])
        if not measures:
            continue
        rcache = cand.get("range_cache")
        if rcache is None and cand.get("measures") is not None:
            rcache = cand.setdefault("range_cache", {})
        aln = ag.align_systems_to_measures(sys_sigs, measures, range_cache=rcache)
        if aln is None:
            continue
        scored.append((float(aln.mean_sys_score), cand, aln, measures))

    if not scored:
        if n_staff_mismatch > 0 and first_staff_mm is not None:
            return {
                "accepted": False,
                "reason": f"staff_count_mismatch(gt={first_staff_mm[0]},pred={first_staff_mm[1]})",
            }
        return {"accepted": False, "reason": "no_valid_dp_alignment"}

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_cand, best_aln, best_measures = scored[0]
    total_measures = len(best_measures)
    runner_up_score = scored[1][0] if len(scored) >= 2 else 0.0
    cand_margin = best_score - runner_up_score if len(scored) >= 2 else 1.0

    # Strict acceptance gates
    if best_aln.min_sys_score < min_sys_score:
        return {
            "accepted": False,
            "reason": f"low_min_sys_score({best_aln.min_sys_score:.3f}<{min_sys_score})",
            "best_cand_id": best_cand["cand_id"],
            "mean_sys_score": round(best_score, 4),
        }
    if best_aln.min_pitch_score < min_pitch_score:
        return {
            "accepted": False,
            "reason": f"low_min_pitch_score({best_aln.min_pitch_score:.3f}<{min_pitch_score})",
            "best_cand_id": best_cand["cand_id"],
            "mean_sys_score": round(best_score, 4),
        }
    if best_aln.dp_margin < min_dp_margin:
        return {
            "accepted": False,
            "reason": f"low_dp_margin({best_aln.dp_margin:.3f}<{min_dp_margin})",
            "best_cand_id": best_cand["cand_id"],
            "mean_sys_score": round(best_score, 4),
        }
    if len(scored) >= 2 and cand_margin < min_cand_margin:
        return {
            "accepted": False,
            "reason": f"ambiguous_candidate_margin({cand_margin:.3f}<{min_cand_margin})",
            "best_cand_id": best_cand["cand_id"],
            "runner_up_cand_id": scored[1][1]["cand_id"],
            "mean_sys_score": round(best_score, 4),
        }

    mranges = [[int(a), int(b)] for a, b in best_aln.measure_ranges]
    if enforce_bar_skew:
        high_conf_section_end = (
            float(best_aln.min_sys_score) >= 0.80 and float(best_aln.min_pitch_score) >= 0.70
        )
        skew_bad, skew_ratio = has_extreme_bar_skew(
            mranges,
            total_work_measures=total_measures,
            measures=best_measures,
            allow_short_last_system=high_conf_section_end,
        )
        if skew_bad:
            return {
                "accepted": False,
                "reason": f"extreme_bar_skew({skew_ratio:.2f}>=2.0)",
                "best_cand_id": best_cand["cand_id"],
                "mean_sys_score": round(best_score, 4),
                "measure_ranges": mranges,
            }

    return {
        "accepted": True,
        "reason": "ok",
        "winning_cand_id": best_cand["cand_id"],
        "winning_part_id": best_cand.get("part_id"),
        "winning_title": best_cand.get("title", ""),
        "measure_ranges": mranges,
        "total_work_measures": total_measures,
        "mean_sys_score": round(float(best_aln.mean_sys_score), 4),
        "min_sys_score": round(float(best_aln.min_sys_score), 4),
        "min_pitch_score": round(float(best_aln.min_pitch_score), 4),
        "dp_margin": round(float(best_aln.dp_margin), 4),
        "cand_margin": round(float(cand_margin), 4),
        "n_candidates_evaluated": len(scored),
        "alignment_pass": "pass1_global",
    }


def resolve_work_global_monotonic(
    work_pages: Sequence[Dict[str, Any]],
    *,
    min_sys_score: float = 0.60,
    min_pitch_score: float = 0.50,
    min_dp_margin: float = 0.03,
    min_cand_margin: float = 0.06,
    anchor_min_sys_score: float = 0.65,
    anchor_min_dp_margin: float = 0.05,
    max_gap_bars: int = 40,
    max_pred_tokens: int = 4000,
    max_staff_diff: Optional[int] = 1,
    out_unaligned_reasons: Optional[Dict[str, str]] = None,
) -> Tuple[List[Dict[str, Any]], Counter[str]]:
    """Whole-work 2-pass global monotonic DP + strict cross-page non-overlap enforcement.

    Each item in `work_pages` must have:
      - job: Dict (with 'stem', 'image', ...)
      - decoded: str
      - resolved_cands: List[Dict] (with 'cand_id', 'xml_bytes', 'measures', 'title', 'part_id')
    Returns `(accepted_entries, rej_reasons)` where each accepted entry has `'job'`, `'aln'`, `'win_cand'`.
    """
    rej: Counter[str] = Counter()
    # Sort pages in true folio order (c001..cN)
    ordered = sorted(work_pages, key=lambda wp: _folio_sort_key(wp["job"]["stem"]))
    n = len(ordered)
    pass1_alns: List[Optional[Dict[str, Any]]] = [None] * n
    pass1_rej_reason: List[Optional[str]] = [None] * n
    cand_maps: List[Dict[str, Dict[str, Any]]] = [
        {c["cand_id"]: c for c in wp["resolved_cands"]} for wp in ordered
    ]

    # Pass 1: per-page global alignment
    for i, wp in enumerate(ordered):
        aln = align_decoded_page_to_candidates(
            wp["decoded"],
            wp["resolved_cands"],
            min_sys_score=min_sys_score,
            min_pitch_score=min_pitch_score,
            min_dp_margin=min_dp_margin,
            min_cand_margin=min_cand_margin,
            max_pred_tokens=max_pred_tokens,
            max_staff_diff=max_staff_diff,
        )
        if aln.get("accepted"):
            pass1_alns[i] = aln
        else:
            pass1_rej_reason[i] = str(aln.get("reason", "rejected")).split("(")[0]

    # Select high-confidence strictly non-overlapping monotonic anchors per winning_cand_id
    anchors_by_cand: Dict[str, List[int]] = {}
    cand_ids = sorted({a["winning_cand_id"] for a in pass1_alns if a is not None})
    for cid in cand_ids:
        raw_anch = []
        for i, a in enumerate(pass1_alns):
            if (
                a is not None
                and a["winning_cand_id"] == cid
                and float(a["min_sys_score"]) >= anchor_min_sys_score
                and float(a["dp_margin"]) >= anchor_min_dp_margin
            ):
                s_bar = int(a["measure_ranges"][0][0])
                e_bar = int(a["measure_ranges"][-1][1])
                raw_anch.append((i, s_bar, e_bar, float(a["mean_sys_score"])))
        kept_idx = _select_best_monotonic_nonoverlapping(raw_anch)
        anchors_by_cand[cid] = kept_idx
        for i in kept_idx:
            if pass1_alns[i] is not None:
                pass1_alns[i]["alignment_pass"] = "pass1_anchor"

    # Pass 2: Bracketed interpolation rescue for unaligned pages strictly between two consecutive anchors
    for cid, anch_idxs in anchors_by_cand.items():
        if len(anch_idxs) < 2:
            continue
        for k in range(len(anch_idxs) - 1):
            i_prev, i_next = anch_idxs[k], anch_idxs[k + 1]
            if i_next - i_prev <= 1:
                continue
            a_prev = pass1_alns[i_prev]
            a_next = pass1_alns[i_next]
            assert a_prev is not None and a_next is not None
            gap_start = int(a_prev["measure_ranges"][-1][1]) + 1
            gap_end = int(a_next["measure_ranges"][0][0]) - 1
            gap_len = gap_end - gap_start + 1
            if gap_len < 1 or gap_len > max_gap_bars:
                continue

            for j in range(i_prev + 1, i_next):
                if pass1_alns[j] is not None:
                    continue
                cand = cand_maps[j].get(cid)
                if cand is None or not cand.get("measures"):
                    continue
                all_measures = cand["measures"]
                if gap_start < 1 or gap_end > len(all_measures):
                    continue
                if is_truncated_prediction(ordered[j]["decoded"], max_pred_tokens=max_pred_tokens):
                    continue
                sys_strs = split_decoded_systems(ordered[j]["decoded"])
                if not sys_strs:
                    continue
                if max_staff_diff is not None:
                    pred_staves = estimate_pred_staves(sys_strs)
                    gt_staves = get_candidate_n_staves(cand)
                    if (
                        pred_staves is not None
                        and gt_staves is not None
                        and abs(gt_staves - pred_staves) > max_staff_diff
                    ):
                        continue
                sys_sigs = [ag.parse_bekern_system_signature(s, sys_idx=si) for si, s in enumerate(sys_strs)]
                if not sys_sigs or all(len(s.melody_pitches) < 3 for s in sys_sigs):
                    continue
                sliced_measures = all_measures[gap_start - 1 : gap_end]
                offset = gap_start - 1
                sub_cache = _OffsetRangeCache(cand.setdefault("range_cache", {}), offset)
                aln_sub = ag.align_systems_to_measures(sys_sigs, sliced_measures, range_cache=sub_cache)
                if aln_sub is None:
                    continue
                if (
                    float(aln_sub.min_sys_score) < min_sys_score
                    or float(aln_sub.min_pitch_score) < min_pitch_score
                    or float(aln_sub.dp_margin) < min_dp_margin
                ):
                    continue
                # Remap 1-based local slice ranges back to global 1-based XML measure numbers
                global_ranges = [[int(a) + offset, int(b) + offset] for a, b in aln_sub.measure_ranges]
                if global_ranges[0][0] < gap_start or global_ranges[-1][1] > gap_end:
                    continue
                skew_bad, _ = has_extreme_bar_skew(
                    global_ranges,
                    total_work_measures=len(all_measures),
                    measures=all_measures,
                )
                if skew_bad:
                    continue
                pass1_alns[j] = {
                    "accepted": True,
                    "reason": "ok",
                    "winning_cand_id": cid,
                    "winning_part_id": cand.get("part_id"),
                    "winning_title": cand.get("title", ""),
                    "measure_ranges": global_ranges,
                    "total_work_measures": len(all_measures),
                    "mean_sys_score": round(float(aln_sub.mean_sys_score), 4),
                    "min_sys_score": round(float(aln_sub.min_sys_score), 4),
                    "min_pitch_score": round(float(aln_sub.min_pitch_score), 4),
                    "dp_margin": round(float(aln_sub.dp_margin), 4),
                    "cand_margin": 1.0,
                    "n_candidates_evaluated": 1,
                    "alignment_pass": "pass2_bracketed",
                }

    # Final strict cross-page non-overlapping monotonic enforcement per winning_cand_id
    accepted: List[Dict[str, Any]] = []
    all_cids = sorted({a["winning_cand_id"] for a in pass1_alns if a is not None})
    kept_global: set[int] = set()
    for cid in all_cids:
        cand_items = []
        for i, a in enumerate(pass1_alns):
            if a is not None and a["winning_cand_id"] == cid:
                s_bar = int(a["measure_ranges"][0][0])
                e_bar = int(a["measure_ranges"][-1][1])
                # Slight bonus for pass1_anchor so anchors win ties cleanly
                bonus = 0.05 if a.get("alignment_pass") == "pass1_anchor" else 0.0
                cand_items.append((i, s_bar, e_bar, float(a["mean_sys_score"]) + bonus))
        chosen = set(_select_best_monotonic_nonoverlapping(cand_items))
        kept_global.update(chosen)

    # Tally rejections cleanly after Pass 2 + cross-page non-overlap resolution
    for i in range(n):
        if i in kept_global:
            continue
        if pass1_alns[i] is not None:
            reason = "cross_page_overlap_dropped"
        else:
            reason = pass1_rej_reason[i] or "rejected"
        rej[reason] += 1
        if out_unaligned_reasons is not None:
            out_unaligned_reasons[ordered[i]["job"]["stem"]] = reason

    for i in sorted(kept_global):
        a = pass1_alns[i]
        assert a is not None
        accepted.append({
            "job": ordered[i]["job"],
            "aln": a,
            "win_cand": cand_maps[i][a["winning_cand_id"]],
        })
    return accepted, rej


def generate_balanced_split_candidates(
    gap_start: int,
    gap_end: int,
    *,
    n_systems_hint: Optional[int] = None,
    total_work_measures: Optional[int] = None,
    measures: Optional[Sequence[Any]] = None,
    max_candidates: int = 8,
) -> List[List[List[int]]]:
    """Generate up to `max_candidates` balanced (span, <sys>-split) measure_ranges inside [gap_start, gap_end]
    that pass the bar-skew guard, prioritizing `n_systems_hint` (and +/-1) plus +/-1 boundary shifts.
    """
    gap_len = int(gap_end) - int(gap_start) + 1
    if gap_len < 1:
        return []

    cand_sys_counts: List[int] = []
    if n_systems_hint is not None and 1 <= int(n_systems_hint) <= min(6, gap_len):
        cand_sys_counts.append(int(n_systems_hint))
    for k in (2, 3, 4, 1, 5, 6):
        if 1 <= k <= gap_len and k not in cand_sys_counts:
            cand_sys_counts.append(k)

    seen: set[Tuple[Tuple[int, int], ...]] = set()
    out: List[List[List[int]]] = []

    def _try_add(ranges: List[List[int]]) -> None:
        if len(out) >= max_candidates:
            return
        if not ranges or ranges[0][0] < gap_start or ranges[-1][1] > gap_end:
            return
        if any(b < a for a, b in ranges):
            return
        skew_bad, _ = has_extreme_bar_skew(ranges, total_work_measures=total_work_measures, measures=measures)
        if skew_bad:
            return
        key = tuple((a, b) for a, b in ranges)
        if key not in seen:
            seen.add(key)
            out.append(ranges)

    for k in cand_sys_counts:
        if len(out) >= max_candidates:
            break
        base_sz = gap_len // k
        rem = gap_len % k
        # Balanced partition
        ranges: List[List[int]] = []
        cur = gap_start
        for s in range(k):
            sz = base_sz + (1 if s < rem else 0)
            ranges.append([cur, cur + sz - 1])
            cur += sz
        _try_add(ranges)
        # +/-1 bar boundary shifts on multi-system splits (plus 1-bar trimmed endpoints if gap > k)
        if k >= 2:
            for s in range(k - 1):
                for delta in (-1, 1):
                    shifted = [list(r) for r in ranges]
                    shifted[s][1] += delta
                    shifted[s + 1][0] += delta
                    _try_add(shifted)
        if gap_len > k + 1:
            # Also try slightly narrower sub-span [gap_start, gap_end - 1]
            sub_len = gap_len - 1
            b2, r2 = sub_len // k, sub_len % k
            sub_ranges: List[List[int]] = []
            cur = gap_start
            for s in range(k):
                sz = b2 + (1 if s < r2 else 0)
                sub_ranges.append([cur, cur + sz - 1])
                cur += sz
            _try_add(sub_ranges)

    return out[:max_candidates]


def _resolve_amp_dtype(dtype_str: str, device: Any) -> Optional[Any]:
    """Resolve AMP autocast dtype cleanly for Turing T4 (fp16) vs Ampere+ (bf16) vs CPU (None)."""
    import torch

    is_cuda = (getattr(device, "type", str(device)) == "cuda")
    if not is_cuda:
        return None
    d = (dtype_str or "auto").strip().lower()
    if d == "fp32":
        return None
    if d == "fp16":
        return torch.float16
    if d == "bf16":
        return torch.bfloat16
    # auto: prefer bf16 on Ampere/Ada/Hopper, fall back to fp16 on Turing (T4 SM 7.5)
    try:
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16


_AUTO_DTYPE = object()


def score_candidate_token_seqs_tf(
    img_t: Any,
    token_seqs: Sequence[Sequence[int]],
    model: Any,
    device: Any,
    *,
    pad_id: int = bf.PAD_ID,
    batch_chunk: int = 4,
    amp_dtype: Any = _AUTO_DTYPE,
) -> List[float]:
    """Encode `img_t` ONCE (`model.encode_image`), then score candidate token sequences via
    batched teacher-forced `model.decode_tokens` log-likelihood (nats/tok, chunked for VRAM safety).
    """
    import torch
    import torch.nn.functional as F

    if not token_seqs:
        return []
    is_cuda = (getattr(device, "type", str(device)) == "cuda")
    if amp_dtype is _AUTO_DTYPE:
        eff_dtype = _resolve_amp_dtype("auto", device) if is_cuda else None
    else:
        eff_dtype = amp_dtype
    use_amp = bool(is_cuda and eff_dtype is not None)
    scores: List[float] = []
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=(eff_dtype or torch.float16), enabled=use_amp):
            enc_out = model.encode_image(img_t)
            coord_feat = None
            if isinstance(enc_out, tuple):
                mem = enc_out[0]
                for item in enc_out[1:]:
                    if isinstance(item, dict) and item.get("coord_feat") is not None:
                        coord_feat = item["coord_feat"]
                        break
            else:
                mem = enc_out

            for start in range(0, len(token_seqs), max(1, int(batch_chunk))):
                chunk = token_seqs[start : start + max(1, int(batch_chunk))]
                B = len(chunk)
                max_len = max(len(s) for s in chunk)
                tgt = torch.full((B, max_len), int(pad_id), dtype=torch.long, device=device)
                for bi, seq in enumerate(chunk):
                    tgt[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

                if isinstance(mem, tuple):
                    mem_b = tuple(
                        t.expand(B, *([-1] * (t.ndim - 1))) if isinstance(t, torch.Tensor) else t
                        for t in mem
                    )
                elif isinstance(mem, torch.Tensor):
                    mem_b = mem.expand(B, *([-1] * (mem.ndim - 1)))
                else:
                    mem_b = mem

                coord_b = (
                    coord_feat.expand(B, *([-1] * (coord_feat.ndim - 1)))
                    if isinstance(coord_feat, torch.Tensor)
                    else coord_feat
                )

                if coord_b is not None:
                    dec_out = model.decode_tokens(
                        tgt[:, :-1], mem_b, apply_tok_dropout=False, coord_feat=coord_b
                    )
                else:
                    dec_out = model.decode_tokens(tgt[:, :-1], mem_b, apply_tok_dropout=False)
                logits = dec_out[0] if isinstance(dec_out, tuple) else dec_out
                # Mean per-token log-likelihood (nats/tok) = -CE over non-PAD targets
                targets = tgt[:, 1:]
                log_probs = F.log_softmax(logits.float(), dim=-1)
                tok_ll = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                mask = targets != int(pad_id)
                for bi in range(B):
                    n_tok = int(mask[bi].sum().item())
                    if n_tok <= 0:
                        scores.append(-1e9)
                    else:
                        scores.append(float((tok_ll[bi][mask[bi]].sum() / n_tok).item()))
    return scores


def tf_refine_bracketed_gap(
    *,
    img_path: Path,
    cand: Dict[str, Any],
    gap_start: int,
    gap_end: int,
    n_systems_hint: Optional[int],
    model: Any,
    device: Any,
    tmp_dir: Path,
    page_stem: str,
    min_delta_ll: float = 0.08,
    min_mean_ll: float = -1.5,
    max_candidates: int = 8,
    batch_chunk: int = 4,
    amp_dtype: Any = _AUTO_DTYPE,
) -> Optional[Dict[str, Any]]:
    """Stage B teacher-forced log-likelihood refinement on an unaligned interior gap page."""
    import torchvision.transforms.functional as TF

    all_measures = cand.get("measures") or []
    total_measures = len(all_measures)
    splits = generate_balanced_split_candidates(
        gap_start,
        gap_end,
        n_systems_hint=n_systems_hint,
        total_work_measures=total_measures,
        measures=all_measures,
        max_candidates=max_candidates,
    )
    if len(splits) < 2:
        return None

    tmp_dir.mkdir(parents=True, exist_ok=True)
    xml_tmp = tmp_dir / f"{page_stem}_tf.musicxml"
    xml_tmp.write_bytes(cand["xml_bytes"])

    valid_splits: List[List[List[int]]] = []
    valid_seqs: List[List[int]] = []
    try:
        for c_idx, mr in enumerate(splits):
            bk_paths, bk_strs, err = ag.export_page_bekerns_full(
                xml_tmp, mr, tmp_dir, f"{page_stem}_tfc{c_idx}", aser_bin=ASER_BIN
            )
            if bk_paths:
                for bp in bk_paths:
                    bp.unlink(missing_ok=True)
            if err or not bk_strs:
                continue
            toks: List[str] = []
            for s_i, s_txt in enumerate(bk_strs):
                if s_i > 0:
                    toks.append("<sys>")
                toks.extend(s_txt.split())
            if len(toks) < 8 or len(toks) > 3950:
                continue
            try:
                enc = bf.encode_bekern_full_sequence(" ".join(toks), add_bos_eos=True)
            except ValueError:
                continue
            ids = enc["music_ids"]
            if len(ids) < 10 or len(ids) > 3952:
                continue
            valid_splits.append(mr)
            valid_seqs.append(ids)
    finally:
        xml_tmp.unlink(missing_ok=True)

    if len(valid_seqs) < 2:
        return None

    try:
        with Image.open(img_path) as im:
            im_rgb = ImageOps.exif_transpose(im).convert("RGB")
            if max(im_rgb.size) > 1536:
                im_rgb.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
            img_t = TF.to_tensor(im_rgb).unsqueeze(0).to(device)
    except (OSError, UnidentifiedImageError):
        return None

    lls = score_candidate_token_seqs_tf(img_t, valid_seqs, model, device, batch_chunk=batch_chunk, amp_dtype=amp_dtype)
    ranked = sorted(zip(lls, valid_splits), key=lambda x: x[0], reverse=True)
    best_ll, best_ranges = ranked[0]
    runner_ll, _ = ranked[1]
    delta_ll = float(best_ll - runner_ll)
    if float(best_ll) < float(min_mean_ll) or delta_ll < float(min_delta_ll):
        return None

    return {
        "accepted": True,
        "reason": "ok",
        "winning_cand_id": cand["cand_id"],
        "winning_part_id": cand.get("part_id"),
        "winning_title": cand.get("title", ""),
        "measure_ranges": best_ranges,
        "total_work_measures": total_measures,
        "mean_sys_score": None,
        "min_sys_score": None,
        "min_pitch_score": None,
        "dp_margin": None,
        "cand_margin": None,
        "tf_mean_ll": round(float(best_ll), 4),
        "tf_delta_ll": round(delta_ll, 4),
        "n_candidates_evaluated": len(ranked),
        "alignment_pass": "stageB_tf_refine",
    }


def verify_bekern_rust_roundtrip(bekern_paths: Sequence[Path]) -> Tuple[bool, str]:
    """Verify 100% strict Rust assembly-serialize.exe bekern2musicxml round-trip on every system."""
    if not bekern_paths:
        return False, "empty_paths"
    rt_dir = bekern_paths[0].parent / "_rt_check"
    rt_dir.mkdir(exist_ok=True)
    for idx, bp in enumerate(bekern_paths):
        txt = bp.read_text(encoding="utf-8").strip()
        if not txt:
            return False, f"empty_sys_{idx}"
        # Rust bekern2musicxml expects <schema:full> on standalone system files
        tmp_in = rt_dir / f"{bp.stem}_rt_in.txt"
        try:
            tmp_in.write_text(txt if txt.startswith("<schema:full>") else f"<schema:full> {txt}", encoding="utf-8")
            proc = subprocess.run(
                [
                    str(ASER_BIN),
                    "bekern2musicxml",
                    "--input", str(tmp_in),
                    "--out", str(rt_dir),
                    "--stem", bp.stem,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
        except subprocess.TimeoutExpired:
            return False, f"rust_rt_timeout_s{idx}"
        finally:
            tmp_in.unlink(missing_ok=True)
            for out_f in rt_dir.glob(f"{bp.stem}*"):
                out_f.unlink(missing_ok=True)
        if proc.returncode != 0:
            return False, f"rust_rt_fail_s{idx}:{proc.stderr[:100]}"
    return True, "ok"


# ---------------------------------------------------------------------------
# 3. Pool Inventory Discovery (All 4 Real-HW Pools on D:\tmp\)
# ---------------------------------------------------------------------------

def discover_pool_inventory(pool: str) -> Dict[str, Any]:
    """Inventory cached/indexed pages and candidate digital scores across the 4 real-HW pools."""
    vault_bl = awv.load_vault60_blocklist()
    pools = ["wien", "onb_berg", "sbb_cached", "nifc_partbooks"] if pool == "all" else [pool]
    inv: Dict[str, Any] = {}

    for p in pools:
        if p == "wien":
            imgs = sorted(WIEN_WR_IMG_DIR.glob("c*.jpg")) if WIEN_WR_IMG_DIR.is_dir() else []
            mxls = sorted(WIEN_WR_MXL_ROOT.glob("0[1-9]_*/**/*.mxl")) + sorted(WIEN_WR_MXL_ROOT.glob("1[0-2]_*/**/*.mxl"))
            # Deduplicate
            mxls = sorted(set(mxls))
            inv["wien"] = {
                "archive": "Wienbibliothek (PDM 1.0)",
                "era": "19c",
                "cached_pages": len(imgs),
                "candidate_digital_scores": len(mxls),
                "image_dir": str(WIEN_WR_IMG_DIR),
                "sample_scores": [m.parent.name for m in mxls[:6]],
                "ready_for_gpu_decode": len(imgs) > 0 and len(mxls) > 0,
            }
        elif p == "onb_berg":
            imgs = sorted(ONB_BERG_IMG_DIR.glob("*.*")) if ONB_BERG_IMG_DIR.is_dir() else []
            has_xml = ONB_BERG_XML.is_file()
            inv["onb_berg"] = {
                "archive": "ÖNB 10031AC9 Alban Berg Op. 3 (PDM 1.0)",
                "era": "20c_21c",
                "cached_pages": len(imgs),
                "candidate_digital_scores": 1 if has_xml else 0,
                "image_dir": str(ONB_BERG_IMG_DIR),
                "digital_xml": str(ONB_BERG_XML) if has_xml else None,
                "ready_for_gpu_decode": len(imgs) > 0 and has_xml,
            }
        elif p == "sbb_cached":
            work_dirs = [d for d in sorted(SBB_CACHED_IMG_DIR.iterdir()) if d.is_dir() and "Wienbibliothek_MHc-5391" not in d.name] if SBB_CACHED_IMG_DIR.is_dir() else []
            total_imgs = sum(len(list(d.glob("*.jpg"))) for d in work_dirs)
            clean_cands = 0
            if IMSLP_GOLD_CANDS.is_file():
                for ln in IMSLP_GOLD_CANDS.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    if r.get("digital_source") in ALLOW_DIGITAL_SOURCES and r.get("library") in ("SBB", "BSB", "SLUB"):
                        probe = {"image": r.get("imslp_title", ""), "group": r.get("imslp_title", ""), "title": r.get("work_title", "")}
                        if not awv.check_eval_blocklist(probe) and not awv.check_vault60_blocklist(probe, vault_bl):
                            clean_cands += 1
            inv["sbb_cached"] = {
                "archive": "SBB / BSB / SLUB (PDM 1.0)",
                "era": "19c–20c",
                "cached_work_dirs": len(work_dirs),
                "cached_pages": total_imgs,
                "candidate_digital_scores": clean_cands,
                "image_dir": str(SBB_CACHED_IMG_DIR),
                "ready_for_gpu_decode": total_imgs > 0 and clean_cands > 0,
            }
        elif p == "nifc_partbooks":
            n_pb_works = 0
            n_pb_19c = 0
            n_pb_20c = 0
            est_part_spines = 0
            by_siglum: Counter[str] = Counter()
            if NIFC_REPO.is_dir():
                for krn in NIFC_REPO.rglob("*.krn"):
                    sig = krn.relative_to(NIFC_REPO).parts[0].upper()
                    if sig not in PARTBOOK_SIGLA:
                        continue
                    txt = krn.read_text(encoding="utf-8", errors="ignore")
                    low = txt.lower()
                    if "gallica" in low or "bnf.fr" in low or "druki-muzyczne" in str(krn).lower():
                        continue
                    if "cc-by-4.0" not in low:
                        continue
                    # Must have PDF/scan URL & composer death in (1800, 1950]
                    if "repozytorium.nifc.pl" not in low:
                        continue
                    m_cdt = re.search(r"^!!!CDT:.*?[-–].*?(\d{4})", txt, re.M)
                    if not m_cdt:
                        continue
                    dy = int(m_cdt.group(1))
                    if dy <= 1800 or dy > 1950:
                        continue
                    # Part-book indicator: local !LO:PB breaks OR multi-spine (>1 **kern) without global !!LO:PB
                    has_local_pb = "!LO:PB" in txt
                    has_global_pb = "!!LO:PB" in txt
                    if not has_local_pb and has_global_pb:
                        continue
                    n_spines = 0
                    for ln in txt.splitlines():
                        if ln.startswith("**"):
                            n_spines = sum(1 for t in ln.split("\t") if t == "**kern")
                            break
                    if n_spines < 2:
                        continue
                    n_pb_works += 1
                    est_part_spines += n_spines
                    by_siglum[sig] += 1
                    if dy > 1900:
                        n_pb_20c += 1
                    else:
                        n_pb_19c += 1
            inv["nifc_partbooks"] = {
                "archive": "NIFC PL-CZ / PL-Kk / PL-STAb Part-Books (CC-BY-4.0 + CC0)",
                "era": "19c–20c",
                "indexed_partbook_works": n_pb_works,
                "works_19c": n_pb_19c,
                "works_20c": n_pb_20c,
                "est_part_spines": est_part_spines,
                "by_siglum": dict(by_siglum),
                "ready_for_gpu_decode": n_pb_works > 0,
            }
        else:
            raise ValueError(f"Unknown pool: {p}")

    return inv


def build_qa_contact_sheet(promoted: Sequence[Dict[str, Any]], out_path: Path, max_tiles: int = 12) -> None:
    if not promoted:
        return
    tiles = list(promoted[:max_tiles])
    cols = 4
    rows_n = math.ceil(len(tiles) / cols)
    tw, th, hdr_h = 420, 560, 64
    canvas = Image.new("RGB", (cols * tw, rows_n * (th + hdr_h)), (240, 240, 240))
    draw = ImageDraw.Draw(canvas)
    for idx, r in enumerate(tiles):
        rr, cc = idx // cols, idx % cols
        x0, y0 = cc * tw, rr * (th + hdr_h)
        try:
            with Image.open(r["image"]) as im:
                im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                im_rgb.thumbnail((tw - 12, th - 12), Image.Resampling.LANCZOS)
                canvas.paste(im_rgb, (x0 + 6, y0 + hdr_h + 6))
        except Exception:
            pass
        l1 = f"#{idx+1} [{r.get('source_archive','')}] {r.get('era','')} | part={r.get('winning_part_id') or 'full'}"
        l2 = f"{str(r.get('winning_title',''))[:36]}"
        sc_val = r.get("mean_sys_score") if r.get("mean_sys_score") is not None else r.get("tf_mean_ll")
        mrg_val = r.get("cand_margin") if r.get("cand_margin") is not None else r.get("tf_delta_ll")
        l3 = f"bars={r.get('measure_ranges')} sc={sc_val} mrg={mrg_val}"
        draw.rectangle([x0, y0, x0 + tw - 1, y0 + hdr_h], fill=(25, 35, 50))
        draw.text((x0 + 8, y0 + 6), l1, fill=(130, 235, 165))
        draw.text((x0 + 8, y0 + 24), l2, fill=(255, 255, 255))
        draw.text((x0 + 8, y0 + 42), l3, fill=(235, 220, 130))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


_VAULT60_BL_CACHE: Optional[Any] = None


def _get_vault60_blocklist() -> Any:
    global _VAULT60_BL_CACHE
    if _VAULT60_BL_CACHE is None:
        _VAULT60_BL_CACHE = awv.load_vault60_blocklist()
    return _VAULT60_BL_CACHE


def _normalize_single_license_token(lic: str) -> str:
    s = str(lic or "").strip()
    if re.fullmatch(r"pd[-_\s]us[-_\s]eu[-_\s]life70", s, re.IGNORECASE):
        return "Public Domain"
    return s


def _check_commercial_and_eval_gate(
    *,
    vault_bl: Any,
    license_str: Any,
    image: Any = "",
    stem: Any = "",
    work_group: Any = "",
    title: Any = "",
    composer: Any = "",
    source_archive: Any = "",
    digital_license: Any = "",
    rights: Any = "",
    source_url: Any = "",
    composer_death_year: Any = None,
    sha256: Any = "",
) -> Tuple[bool, str]:
    """Single mandatory eval / Vault-60 / commercial-allowlist gate.

    Fails closed on missing, empty, unknown, or non-allowlisted license metadata.
    """
    if _is_blocked_text(
        stem, image, work_group, title, composer, source_archive, license_str, digital_license, rights, source_url
    ):
        return False, "blocked_substring"

    probe: Dict[str, Any] = {
        "image": str(image or stem or work_group),
        "work_id": str(work_group or stem),
        "source_id": str(stem or work_group),
        "group": str(work_group or stem),
        "title": str(title or ""),
        "composer": str(composer or ""),
    }
    sha_s = str(sha256 or "").strip().lower()
    if sha_s:
        probe["sha256"] = sha_s
        probe["image_sha256"] = sha_s
    if awv.check_eval_blocklist(probe):
        return False, "eval_blocklist"
    if awv.check_vault60_blocklist(probe, vault_bl):
        return False, "vault60_blocklist"

    raw_lic = str(license_str or "").strip()
    if not raw_lic:
        return False, "missing_or_unknown_license"

    lic_parts = [p.strip() for p in re.split(r"\s*\+\s*", raw_lic) if p.strip()]
    if not lic_parts:
        return False, "missing_or_unknown_license"

    base_row: Dict[str, Any] = {
        "image": str(image or stem),
        "group": str(work_group),
        "title": str(title),
        "composer": str(composer),
        "archive": str(source_archive),
        "source": str(source_url or source_archive),
        "rights": str(rights or ""),
    }
    if composer_death_year is not None:
        base_row["composer_death_year"] = composer_death_year

    if str(digital_license or "").strip():
        d_parts = [p.strip() for p in re.split(r"\s*\+\s*", str(digital_license).strip()) if p.strip()]
        for dp in d_parts:
            d_row = dict(base_row)
            d_row["license"] = _normalize_single_license_token(dp)
            ok_d, why_d = awv.check_license_compliance(d_row)
            if not ok_d:
                return False, f"digital_license_fail:{why_d}"

    for lp in lic_parts:
        row = dict(base_row)
        row["license"] = _normalize_single_license_token(lp)
        ok_lic, why_lic = awv.check_license_compliance(row)
        if not ok_lic:
            return False, f"license_fail:{why_lic}"

    return True, "ok"


def _matches_delimited_id(dir_name: str, key: str) -> bool:
    """Exact or delimiter-bounded ID match (prevents substring collisions like '123' in 'PPN12345')."""
    k = str(key or "").strip()
    if not k:
        return False
    if dir_name == k:
        return True
    return re.search(rf"(?:^|[_\-/\.]){re.escape(k)}(?:$|[_\-/\.])", dir_name) is not None


def promote_aligned_page(
    *,
    img_path: Path,
    xml_bytes: bytes,
    aln: Dict[str, Any],
    out_dir: Path,
    page_stem: str,
    source_archive: str,
    era: str,
    license_str: str,
    work_group: str,
    composer: str = "",
    sha256: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Slice exact ground-truth MusicXML bars via assembly-serialize.exe + verify Rust round-trip."""
    if not aln.get("accepted"):
        return None, str(aln.get("reason", "rejected"))

    img_sha = str(sha256 or "").strip().lower()
    if not img_sha and img_path.is_file():
        try:
            img_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
        except OSError:
            img_sha = ""

    ok_gate, gate_why = _check_commercial_and_eval_gate(
        vault_bl=_get_vault60_blocklist(),
        license_str=license_str,
        image=str(img_path),
        stem=page_stem,
        work_group=work_group,
        title=str(aln.get("winning_title") or ""),
        composer=composer,
        source_archive=source_archive,
        sha256=img_sha,
    )
    if not ok_gate:
        return None, f"compliance_gate:{gate_why}"

    tmp_xml_dir = out_dir / "_xml_tmp"
    tmp_xml_dir.mkdir(parents=True, exist_ok=True)
    xml_tmp = tmp_xml_dir / f"{page_stem}.musicxml"
    xml_tmp.write_bytes(xml_bytes)

    bk_dir = out_dir / "bekern"
    bk_dir.mkdir(parents=True, exist_ok=True)
    try:
        bk_paths, bk_strs, err = ag.export_page_bekerns_full(
            xml_tmp, aln["measure_ranges"], bk_dir, page_stem, aser_bin=ASER_BIN
        )
    finally:
        xml_tmp.unlink(missing_ok=True)

    if err or not bk_paths or not bk_strs:
        return None, f"export_fail:{err}"

    ok_rt, rt_msg = verify_bekern_rust_roundtrip(bk_paths)
    if not ok_rt:
        for bp in bk_paths:
            bp.unlink(missing_ok=True)
        return None, rt_msg

    # Verify vocab + token budget (Gate 5.3 dual-head <= 3950)
    full_toks: List[str] = []
    for s_i, s_txt in enumerate(bk_strs):
        if s_i > 0:
            full_toks.append("<sys>")
        full_toks.extend(s_txt.split())
    if len(full_toks) > 3950:
        for bp in bk_paths:
            bp.unlink(missing_ok=True)
        return None, f"tok_budget_exceeded({len(full_toks)}>3950)"

    try:
        with Image.open(img_path) as im:
            im_t = ImageOps.exif_transpose(im)
            w, h = im_t.size
    except (OSError, UnidentifiedImageError) as exc:
        for bp in bk_paths:
            bp.unlink(missing_ok=True)
        return None, f"corrupt_image:{type(exc).__name__}"

    row = {
        "image": str(img_path),
        "bekerns": [str(p) for p in bk_paths],
        "bekern_paths": [str(p) for p in bk_paths],
        "n_systems": len(bk_paths),
        "domain": "real_hw_gold",
        "gt_tier": "real_hw_gold",
        "source_archive": source_archive,
        "era": era,
        "license": license_str,
        "group": work_group,
        "capture": "clean",
        "photo_clean": "clean",
        "orientation": "landscape" if int(w) > int(h) else "portrait",
        "layer_mask": 14,
        "width": int(w),
        "height": int(h),
        "winning_cand_id": aln["winning_cand_id"],
        "winning_part_id": aln.get("winning_part_id"),
        "winning_title": aln.get("winning_title", ""),
        "measure_ranges": aln["measure_ranges"],
        "mean_sys_score": aln.get("mean_sys_score"),
        "min_sys_score": aln.get("min_sys_score"),
        "min_pitch_score": aln.get("min_pitch_score"),
        "dp_margin": aln.get("dp_margin"),
        "cand_margin": aln.get("cand_margin"),
        "rust_roundtrip": True,
    }
    if "tf_mean_ll" in aln:
        row["tf_mean_ll"] = aln["tf_mean_ll"]
    if "tf_delta_ll" in aln:
        row["tf_delta_ll"] = aln["tf_delta_ll"]
    return row, "ok"


def _load_xml_or_mxl_bytes(path: Path) -> bytes:
    import hashlib
    import zipfile
    suf = path.suffix.lower()
    if suf == ".mxl":
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            name_set = set(names)
            container_name = next((n for n in names if n.lower() == "meta-inf/container.xml"), None)
            if container_name is not None:
                try:
                    c_root = ET.fromstring(zf.read(container_name))
                    for el in c_root.iter():
                        if el.tag.endswith("rootfile"):
                            fp = (el.attrib.get("full-path") or "").strip().lstrip("/")
                            if fp and fp in name_set:
                                return zf.read(fp)
                except Exception:
                    pass
            xml_names = [
                n for n in names
                if n.lower().endswith((".musicxml", ".xml")) and "meta-inf" not in n.lower()
            ]
            if not xml_names:
                raise ValueError(f"No XML inside MXL: {path}")
            return zf.read(xml_names[0])
    if suf == ".krn":
        cache_dir = Path(tempfile.gettempdir()) / "krn_xml_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
        out_xml = cache_dir / f"{path.stem}_{h}.musicxml"
        if not out_xml.is_file():
            import music21
            sc = music21.converter.parseData(path.read_text(encoding="utf-8", errors="ignore"), format="humdrum")
            tmp_xml = out_xml.with_name(f"{out_xml.name}.{os.getpid()}.tmp")
            try:
                sc.write("musicxml", fp=str(tmp_xml))
                tmp_xml.replace(out_xml)
            finally:
                tmp_xml.unlink(missing_ok=True)
        return out_xml.read_bytes()
    return path.read_bytes()


def _load_cand_xml_and_measures(xml_path: Path, part_id: Optional[str] = None) -> Tuple[bytes, Any]:
    """Load XML/MXL/KRN bytes and extract measures, isolating `part_id` for MusicXML/MXL when set."""
    xb = _load_xml_or_mxl_bytes(xml_path)
    pid = str(part_id or "").strip()
    if pid and pid.lower() != "full" and xml_path.suffix.lower() in (".mxl", ".musicxml", ".xml"):
        xb = extract_part_musicxml_bytes(xb, pid)
    ms, _ = ag.extract_mxl_measures(xb)
    return xb, ms


def _infer_era_from_composer_or_tag(era_raw: Any, composer: str = "") -> str:
    s = str(era_raw or "").lower()
    if "20c" in s or "21c" in s or "1900" in s or "contemporary_1960_2026" in s or "contemporary" in s:
        return "20c_21c"
    if "19c" in s or "1800" in s:
        return "19c"
    if "18c" in s or "17c" in s or "1700" in s:
        return "<=18c"
    comp = str(composer or "").lower()
    if "strauss" in comp:
        if any(k in comp for k in ("richard", "r. strauss", "strauss, r")):
            return "20c_21c"
        if any(k in comp for k in ("johann", "j. strauss", "strauss, j", "eduard", "josef")):
            return "19c"
        return "unknown"
    if any(k in comp for k in ("berg", "mahler", "schoenberg", "webern", "bartok", "bartók", "stravinsky", "debussy", "ravel", "scriabin", "rachmanin", "prokofiev", "shostakovich", "elgar", "puccini", "szymanowski", "karlowicz", "karłowicz", "noskowski", "paderewski")):
        return "20c_21c"
    if "offenbach" in comp:
        return "19c"
    if any(k in comp for k in ("bach", "mozart", "haydn", "handel", "händel", "vivaldi", "telemann", "scarlatti", "couperin", "gluck", "pergolesi")):
        return "<=18c"
    if any(k in comp for k in (
        "schubert", "chopin", "brahms", "schumann", "liszt", "mendelssohn", "beethoven",
        "wagner", "verdi", "bruckner", "dvorak", "dvořák", "tchaikovsky", "berlioz",
        "rossini", "bellini", "donizetti", "grieg", "saint-sa", "franck", "mussorgsky",
        "rimsky", "wolf", "faure", "fauré", "moniuszko", "paganini", "weber", "meyerbeer",
        "offenbach", "smetana", "borodin", "bizet", "massenet", "delibes", "gounod",
    )):
        return "19c"
    return "unknown"


def _is_blocked_text(*vals: Any) -> bool:
    blob = " ".join(str(v or "") for v in vals).lower()
    return any(tok in blob for tok in BLOCKED_SUBSTRINGS)


def _load_nifc_done_work_ids() -> set[str]:
    done: set[str] = set()
    for pat in ("nifc_wave*/*.jsonl", "nifc_anon_19c/*.jsonl"):
        for jf in NIFC_DONE_ROOT.glob(pat):
            try:
                for ln in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    for k in ("work_id", "source_id", "group"):
                        v = str(r.get(k) or "").strip().lower()
                        if v:
                            done.add(v)
                    im = str(r.get("image") or "")
                    if im:
                        stem = Path(im).stem.lower()
                        done.add(stem)
                        if "_p" in stem:
                            done.add(stem.rsplit("_p", 1)[0])
            except Exception:
                continue
    return done


def _load_pool_jobs(pool: str, max_pages: int, *, lazy_xml: bool = False) -> List[Dict[str, Any]]:
    """Build per-page alignment jobs (image + candidate digital XMLs + provenance) for a pool."""
    vault_bl = awv.load_vault60_blocklist()
    jobs: List[Dict[str, Any]] = []

    def _make_cand(cand_id: str, title: str, xml_path: Path, part_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if not xml_path.is_file():
            return None
        if lazy_xml:
            return {"cand_id": cand_id, "part_id": part_id, "title": title, "xml_path": xml_path}
        try:
            xb, ms = _load_cand_xml_and_measures(xml_path, part_id)
        except Exception:
            return None
        return {"cand_id": cand_id, "part_id": part_id, "title": title, "xml_path": xml_path, "xml_bytes": xb, "measures": ms}

    def _load_jobs_jsonl_file(jpath: Path, default_archive: str, default_group: str) -> None:
        if not jpath.is_file():
            return
        for ln in jpath.read_text(encoding="utf-8", errors="ignore").splitlines():
            if len(jobs) >= max_pages:
                break
            if not ln.strip():
                continue
            r = json.loads(ln)
            # Support BOTH page-level rows (`image` + `candidates`) and work-level rows (`pages` + `digital_path`/`digital_candidates`)
            raw_pages: List[str] = []
            if r.get("image"):
                raw_pages = [str(r["image"])]
            elif r.get("pages"):
                for pg in r["pages"]:
                    raw_pages.append(str(pg["file"] if isinstance(pg, dict) else pg))
            if not raw_pages:
                continue

            wid = str(r.get("work_group") or r.get("job_id") or r.get("work_id") or default_group)
            title = str(r.get("title") or r.get("digital_title") or wid)
            comp = str(r.get("composer") or "")
            raw_lic = str(r.get("license") or r.get("rights") or "").strip()
            archive = str(r.get("source_archive") or r.get("source_pool") or default_archive)
            ok_gate, _ = _check_commercial_and_eval_gate(
                vault_bl=vault_bl,
                license_str=raw_lic,
                image=r.get("stem", wid),
                stem=r.get("stem", wid),
                work_group=wid,
                title=title,
                composer=comp,
                source_archive=archive,
                digital_license=r.get("digital_license"),
                rights=r.get("rights"),
                source_url=r.get("source_url"),
                composer_death_year=r.get("composer_death_year"),
            )
            if not ok_gate:
                continue

            cands = []
            raw_cands = list(r.get("candidates") or [])
            if not raw_cands:
                if r.get("digital_path"):
                    raw_cands.append({
                        "cand_id": str(r.get("digital_work_id") or wid),
                        "title": title,
                        "digital_path": r["digital_path"],
                        "license": r.get("digital_license") or raw_lic,
                        "digital_license": r.get("digital_license"),
                        "part_id": r.get("part_id"),
                    })
                for dc in r.get("digital_candidates") or []:
                    if isinstance(dc, dict) and (dc.get("digital_path") or dc.get("path")):
                        raw_cands.append({
                            "cand_id": str(dc.get("digital_work_id") or dc.get("id") or Path(str(dc.get("digital_path") or dc.get("path"))).stem),
                            "title": str(dc.get("title") or title),
                            "digital_path": str(dc.get("digital_path") or dc.get("path")),
                            "license": dc.get("license") or dc.get("digital_license") or r.get("digital_license") or raw_lic,
                            "digital_license": dc.get("digital_license") or r.get("digital_license"),
                            "rights": dc.get("rights") or r.get("rights"),
                            "source_url": dc.get("source_url") or r.get("source_url"),
                            "part_id": dc.get("part_id"),
                        })
            seen_xp: set[Tuple[str, str]] = set()
            for c in raw_cands:
                xp = Path(str(c.get("digital_path") or c.get("xml_path") or ""))
                if not xp.is_file():
                    xp = Path(str(c.get("orig_digital_path") or ""))
                part_id = c.get("part_id")
                cand_key = (str(xp).lower(), str(part_id or ""))
                if not xp.is_file() or cand_key in seen_xp:
                    continue
                cand_lic = str(c.get("license") or c.get("digital_license") or r.get("digital_license") or raw_lic).strip()
                ok_c, _ = _check_commercial_and_eval_gate(
                    vault_bl=vault_bl,
                    license_str=cand_lic,
                    image=str(xp),
                    stem=str(c.get("cand_id") or xp.stem),
                    work_group=wid,
                    title=str(c.get("title") or title),
                    composer=comp,
                    source_archive=str(c.get("source_archive") or archive),
                    digital_license=c.get("digital_license") or r.get("digital_license"),
                    rights=c.get("rights") or r.get("rights"),
                    source_url=c.get("source_url") or r.get("source_url"),
                    composer_death_year=r.get("composer_death_year"),
                )
                if not ok_c:
                    continue
                seen_xp.add(cand_key)
                mc = _make_cand(str(c.get("cand_id") or xp.stem), str(c.get("title") or xp.stem), xp, part_id)
                if mc is not None:
                    cands.append(mc)
            if not cands:
                continue

            era = _infer_era_from_composer_or_tag(r.get("era"), comp or wid)
            lic = "PDM-1.0" if "pdm" in raw_lic.lower() else raw_lic
            for p_str in raw_pages:
                if len(jobs) >= max_pages:
                    break
                im_p = Path(p_str)
                if not im_p.is_file():
                    continue
                stem = str(r.get("stem")) if (len(raw_pages) == 1 and r.get("stem")) else f"{wid}_{im_p.stem}"
                jobs.append({
                    "stem": stem,
                    "image": im_p,
                    "candidates": cands,
                    "source_archive": archive,
                    "era": era,
                    "license": lic,
                    "work_group": wid,
                    "composer": comp,
                })

    if pool == "wien":
        ok_wien, _ = _check_commercial_and_eval_gate(
            vault_bl=vault_bl,
            license_str="PDM-1.0",
            work_group="wien_schubert_winterreise_mhc5391",
            title="Winterreise, D.911",
            composer="Schubert, Franz",
            source_archive="wienbibliothek_pdm",
            composer_death_year=1828,
        )
        if ok_wien:
            imgs = sorted(WIEN_WR_IMG_DIR.glob("c*.jpg")) if WIEN_WR_IMG_DIR.is_dir() else []
            mxls = sorted(set(
                list(WIEN_WR_MXL_ROOT.glob("0[1-9]_*/**/*.mxl"))
                + list(WIEN_WR_MXL_ROOT.glob("1[0-2]_*/**/*.mxl"))
            ))
            cands = []
            for mxl in mxls:
                ok_c, _ = _check_commercial_and_eval_gate(
                    vault_bl=vault_bl,
                    license_str="CC0-1.0",
                    work_group="wien_schubert_winterreise_mhc5391",
                    title=mxl.parent.name,
                    composer="Schubert, Franz",
                    source_archive="wienbibliothek_pdm",
                )
                if not ok_c:
                    continue
                c = _make_cand(f"wien_{mxl.parent.name}", mxl.parent.name, mxl)
                if c is not None:
                    cands.append(c)
            if cands:
                for im_p in imgs[:max_pages]:
                    jobs.append({
                        "stem": f"wien_mhc5391_{im_p.stem}",
                        "image": im_p,
                        "candidates": cands,
                        "source_archive": "wienbibliothek_pdm",
                        "era": "19c",
                        "license": "PDM-1.0",
                        "work_group": "wien_schubert_winterreise_mhc5391",
                    })

    elif pool == "onb_berg":
        ok_berg, _ = _check_commercial_and_eval_gate(
            vault_bl=vault_bl,
            license_str="PDM-1.0",
            work_group="onb_berg_op3_10031AC9",
            title="Berg String Quartet Op. 3",
            composer="Berg, Alban",
            source_archive="onb_pdm",
            composer_death_year=1935,
        )
        if ok_berg:
            imgs = sorted(ONB_BERG_IMG_DIR.glob("*.*")) if ONB_BERG_IMG_DIR.is_dir() else []
            c = _make_cand("onb_berg_op3_4st", "Berg String Quartet Op. 3", ONB_BERG_XML)
            if c is not None:
                for im_p in imgs[:max_pages]:
                    jobs.append({
                        "stem": f"onb_berg_op3_{im_p.stem}",
                        "image": im_p,
                        "candidates": [c],
                        "source_archive": "onb_pdm",
                        "era": "20c_21c",
                        "license": "PDM-1.0",
                        "work_group": "onb_berg_op3_10031AC9",
                    })

    elif pool == "sbb_cached":
        qualified_keys: List[Tuple[str, Dict[str, Any]]] = []
        bare_keys: List[Tuple[str, Dict[str, Any]]] = []
        if IMSLP_GOLD_CANDS.is_file():
            for ln in IMSLP_GOLD_CANDS.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("digital_source") not in ALLOW_DIGITAL_SOURCES:
                    continue
                lib = str(r.get("library") or "").strip()
                lic_sbb = str(r.get("license") or r.get("rights") or "").strip()
                ok_sbb, _ = _check_commercial_and_eval_gate(
                    vault_bl=vault_bl,
                    license_str=lic_sbb,
                    image=r.get("imslp_title", ""),
                    work_group=r.get("imslp_title", ""),
                    title=r.get("work_title", ""),
                    composer=r.get("composer", ""),
                    source_archive=f"imslp_{lib.lower()}_pdm" if lib else "imslp",
                    digital_license=r.get("digital_license"),
                    rights=r.get("rights"),
                    composer_death_year=r.get("composer_death_year"),
                )
                if not ok_sbb:
                    continue
                dp = Path(r.get("digital_path", ""))
                if not dp.is_file():
                    continue
                pids: List[str] = []
                for p_raw in r.get("upstream_ids") or []:
                    if p_raw:
                        pids.append(str(p_raw).strip())
                if r.get("upstream_id"):
                    pids.append(str(r["upstream_id"]).strip())
                for link in r.get("all_upstream_links") or []:
                    if isinstance(link, dict) and link.get("id"):
                        pids.append(str(link["id"]).strip())
                for pid in pids:
                    if not pid:
                        continue
                    if lib:
                        qualified_keys.append((f"{lib}_{pid}", r))
                    bare_keys.append((pid, r))
        # Prefer exact/delimited qualified "{lib}_{pid}" matches before bare "{pid}" matches
        ordered_keys = qualified_keys + bare_keys
        work_dirs = [d for d in sorted(SBB_CACHED_IMG_DIR.iterdir()) if d.is_dir() and "Wienbibliothek_MHc-5391" not in d.name] if SBB_CACHED_IMG_DIR.is_dir() else []
        for wd in work_dirs:
            matched_r = None
            for k, r in ordered_keys:
                if _matches_delimited_id(wd.name, k):
                    matched_r = r
                    break
            if matched_r is None:
                continue
            dp = Path(matched_r["digital_path"])
            c = _make_cand(f"{wd.name}_{dp.stem}", matched_r.get("work_title", wd.name), dp)
            if c is None:
                continue
            era = _infer_era_from_composer_or_tag(matched_r.get("era"), matched_r.get("composer", ""))
            lib = str(matched_r.get("library") or "sbb").lower()
            lic_out = str(matched_r.get("license") or matched_r.get("rights") or "").strip()
            for im_p in sorted(wd.glob("*.jpg")):
                if len(jobs) >= max_pages:
                    break
                jobs.append({
                    "stem": f"sbb_{wd.name}_{im_p.stem}",
                    "image": im_p,
                    "candidates": [c],
                    "source_archive": f"imslp_{lib}_pdm",
                    "era": era,
                    "license": lic_out,
                    "work_group": f"imslp_{wd.name}",
                })
            if len(jobs) >= max_pages:
                break

    elif pool == "onb_gold1":
        # All remaining ÖNB works in D:\tmp\onb_gold1\canvases\ (excluding 10031AC9 Berg Op. 3 already done)
        ms_path = ONB_GOLD1_DIR / "manifest_summary.json"
        mf_sum = json.loads(ms_path.read_text(encoding="utf-8")) if ms_path.is_file() else {}
        cands_by_mid: Dict[str, Dict[str, Any]] = {}
        if ONB_CANDS_JSONL.is_file():
            for ln in ONB_CANDS_JSONL.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    cands_by_mid[str(r.get("manifest_id", ""))] = r
        # Dedup already promoted onb_wave1_gold.jsonl stems
        done_onb_stems: set[str] = set()
        w1_p = ONB_GOLD1_DIR / "onb_wave1_gold.jsonl"
        if w1_p.is_file():
            for ln in w1_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    done_onb_stems.add(Path(json.loads(ln).get("image", "")).stem.lower())

        canv_root = ONB_GOLD1_DIR / "canvases"
        mxl_dir = ONB_GOLD1_DIR / "pdmx_mxl"
        xml_cache_dir = ONB_GOLD1_DIR / "xml_cache"
        work_dirs = sorted(d for d in canv_root.iterdir() if d.is_dir()) if canv_root.is_dir() else []
        for wd in work_dirs:
            mid = wd.name
            if mid == "10031AC9":
                continue  # Already handled in onb_berg
            ms = mf_sum.get(mid)
            if not isinstance(ms, dict) or ms.get("has_noc_nc") is not False:
                continue  # Fail closed when manifest summary or has_noc_nc verification is missing/True
            cr = cands_by_mid.get(mid, {})
            title = str(cr.get("main_title") or mid)
            comp = str(cr.get("persons") or cr.get("composer_key") or "")
            onb_lic = str(ms.get("rights") or "").strip()
            ok_onb, _ = _check_commercial_and_eval_gate(
                vault_bl=vault_bl,
                license_str=onb_lic,
                image=f"onb_{mid}_{title}",
                stem=f"onb_{mid}",
                work_group=f"onb_{mid}",
                title=title,
                composer=comp,
                source_archive="onb_pdm",
                rights=ms.get("rights"),
            )
            if not ok_onb:
                continue

            # Resolve all commercial-clean candidate digital XML/MXL files for this manifest_id
            xml_paths: List[Path] = []
            seen_xp: set[str] = set()
            for m in cr.get("matches") or []:
                ok_m, _ = _check_commercial_and_eval_gate(
                    vault_bl=vault_bl,
                    license_str=m.get("license"),
                    work_group=f"onb_{mid}",
                    title=title,
                    composer=comp,
                    source_archive=str(m.get("corpus") or "onb_pdm"),
                )
                if not ok_m:
                    continue
                for cand_p in (
                    mxl_dir / f"{Path(str(m.get('score_id', ''))).stem}.mxl",
                    mxl_dir / f"{Path(str(m.get('local_path', ''))).stem}.mxl",
                    Path(str(m.get("local_path", ""))),
                ):
                    if cand_p.is_file() and cand_p.suffix.lower() in (".mxl", ".musicxml", ".xml"):
                        k = str(cand_p).lower()
                        if k not in seen_xp:
                            seen_xp.add(k)
                            xml_paths.append(cand_p)
                # Also check xml_cache by score_id prefix
                sid = str(m.get("score_id") or "")
                if sid and xml_cache_dir.is_dir():
                    for xf in xml_cache_dir.glob(f"*{sid}*.musicxml"):
                        k = str(xf).lower()
                        if k not in seen_xp:
                            seen_xp.add(k)
                            xml_paths.append(xf)
            if cr.get("composer_key") == "berg" and ONB_BERG_XML.is_file():
                k = str(ONB_BERG_XML).lower()
                if k not in seen_xp:
                    seen_xp.add(k)
                    xml_paths.append(ONB_BERG_XML)
            if not xml_paths:
                continue

            work_cands = [
                c for xp in xml_paths[:6]
                if (c := _make_cand(f"onb_{mid}_{xp.stem}", title, xp)) is not None
            ]
            if not work_cands:
                continue
            era = _infer_era_from_composer_or_tag(cr.get("era"), comp)
            for im_p in sorted(wd.glob("*.*")):
                if im_p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                if f"onb_{mid}_{im_p.stem}".lower() in done_onb_stems:
                    continue
                if len(jobs) >= max_pages:
                    break
                jobs.append({
                    "stem": f"onb_{mid}_{im_p.stem}",
                    "image": im_p,
                    "candidates": work_cands,
                    "source_archive": "onb_pdm",
                    "era": era,
                    "license": onb_lic,
                    "work_group": f"onb_{mid}",
                })
            if len(jobs) >= max_pages:
                break

    elif pool == "pdm_cached":
        for pdir in PDM_CACHED_DIRS:
            mf = pdir / "manifest.jsonl"
            if not mf.is_file():
                continue
            for ln in mf.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("eval_overlap"):
                    continue
                slug = str(r.get("slug") or "")
                comp = str(r.get("composer") or "")
                title = str(r.get("title") or r.get("work") or slug)
                rights = str(r.get("rights") or r.get("license_raw") or r.get("license") or "").strip()
                xml_lic = str(r.get("xml_license") or "").strip()
                ok_pdm, _ = _check_commercial_and_eval_gate(
                    vault_bl=vault_bl,
                    license_str=rights,
                    image=slug,
                    stem=slug,
                    work_group=f"{pdir.name}_{slug}",
                    title=title,
                    composer=comp,
                    source_archive=pdir.name,
                    digital_license=xml_lic,
                    rights=rights,
                )
                if not ok_pdm:
                    continue
                xp = Path(str(r.get("xml_path") or ""))
                if not xp.is_file():
                    xp = Path(str(r.get("openscore_mxl") or ""))
                c = _make_cand(f"pdm_{slug}", title, xp)
                if c is None:
                    continue
                era = _infer_era_from_composer_or_tag(r.get("era"), comp)
                for pp_str in r.get("page_paths") or []:
                    im_p = Path(pp_str)
                    if not im_p.is_file():
                        continue
                    if len(jobs) >= max_pages:
                        break
                    jobs.append({
                        "stem": f"pdm_{slug}_{im_p.stem}",
                        "image": im_p,
                        "candidates": [c],
                        "source_archive": pdir.name,
                        "era": era,
                        "license": rights,
                        "work_group": f"{pdir.name}_{slug}",
                    })
                if len(jobs) >= max_pages:
                    break
            if len(jobs) >= max_pages:
                break

    elif pool == "wien_w2":
        _load_jobs_jsonl_file(WIEN_W2_JOBS_JSONL, "wienbibliothek_pdm", "wien_w2")

    elif pool == "polona_rism":
        _load_jobs_jsonl_file(POLONA_JOBS_JSONL, "polona_pl", "polona_gold")
        _load_jobs_jsonl_file(RISM_BULK_JOBS_JSONL, "rism_pdm", "rism_bulk")

    elif pool == "nifc_partbooks":
        if NIFC_PARTBOOKS_STAGED_JSONL.is_file():
            raw_rows = [
                json.loads(ln)
                for ln in NIFC_PARTBOOKS_STAGED_JSONL.read_text(encoding="utf-8", errors="ignore").splitlines()
                if ln.strip()
            ]
            # Deduplicate anthology PDFs by BOTH normalized pdf_url AND overlapping image paths:
            # in staged_partbooks_manifest.jsonl, shared bound anthologies repeat across multiple works.
            def _norm_pdf_url(u: Any) -> str:
                return str(u or "").strip().rstrip("/").lower()

            def _norm_img_path(p: Any) -> str:
                return os.path.normcase(os.path.normpath(str(p or "").strip()))

            pdf_url_counts = Counter(_norm_pdf_url(r.get("pdf_url")) for r in raw_rows if _norm_pdf_url(r.get("pdf_url")))
            img_path_counts: Counter[str] = Counter()
            for r in raw_rows:
                row_imgs = {_norm_img_path(p) for p in (r.get("images") or []) if str(p or "").strip()}
                for np_str in row_imgs:
                    img_path_counts[np_str] += 1

            standalone_rows = [
                r for r in raw_rows
                if (not _norm_pdf_url(r.get("pdf_url")) or pdf_url_counts[_norm_pdf_url(r.get("pdf_url"))] == 1)
                and not any(
                    img_path_counts[_norm_img_path(p)] > 1
                    for p in (r.get("images") or [])
                    if str(p or "").strip()
                )
            ]
            # Prioritize 20c_21c works first!
            standalone_rows.sort(
                key=lambda r: (
                    0 if _infer_era_from_composer_or_tag(r.get("era"), str(r.get("composer") or "")) == "20c_21c" else 1,
                    str(r.get("work_id") or ""),
                )
            )
            seen_img_paths: set[str] = set()
            for r in standalone_rows:
                if len(jobs) >= max_pages:
                    break
                wid = str(r.get("work_id") or "")
                title = str(r.get("title") or wid)
                comp = str(r.get("composer") or "")
                pb_lic = str(r.get("license") or "").strip()
                ok_pb, _ = _check_commercial_and_eval_gate(
                    vault_bl=vault_bl,
                    license_str=pb_lic,
                    image=wid,
                    stem=wid,
                    work_group=f"nifcpb_{wid}",
                    title=title,
                    composer=comp,
                    source_archive=f"nifc_partbooks_{str(r.get('siglum') or 'pl').lower()}",
                    source_url=r.get("pdf_url"),
                )
                if not ok_pb:
                    continue
                cands = []
                for pk in r.get("part_krns") or []:
                    pk_p = Path(str(pk))
                    mc = _make_cand(f"nifc_pb_{wid}_{pk_p.stem}", f"{title} ({pk_p.stem})", pk_p, part_id=pk_p.stem)
                    if mc is not None:
                        cands.append(mc)
                # For full-score ('partytura') works, also include the full multi-staff krn_path.
                if "partytura" in (title + " " + wid).lower() and r.get("krn_path"):
                    kp = Path(str(r["krn_path"]))
                    mc_full = _make_cand(f"nifc_pb_{wid}_full", f"{title} (full)", kp, part_id="full")
                    if mc_full is not None:
                        cands.append(mc_full)
                if not cands:
                    continue
                era = _infer_era_from_composer_or_tag(r.get("era"), comp)
                for im_str in r.get("images") or []:
                    if len(jobs) >= max_pages:
                        break
                    np_str = _norm_img_path(im_str)
                    if not np_str or np_str in seen_img_paths:
                        continue
                    im_p = Path(str(im_str))
                    if not im_p.is_file():
                        continue
                    seen_img_paths.add(np_str)
                    jobs.append({
                        "stem": f"nifcpb_{wid}_{im_p.stem}",
                        "image": im_p,
                        "candidates": cands,
                        "source_archive": f"nifc_partbooks_{str(r.get('siglum') or 'pl').lower()}",
                        "era": era,
                        "license": pb_lic,
                        "work_group": f"nifcpb_{wid}",
                    })

    elif pool == "imslp_mss_w2":
        if IMSLP_MSS_W2_JSONL.is_file():
            for ln in IMSLP_MSS_W2_JSONL.read_text(encoding="utf-8", errors="ignore").splitlines():
                if len(jobs) >= max_pages:
                    break
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("commercial_clean_verified") is not True:
                    continue  # Fail closed unless explicitly verified commercial-clean
                slug = str(r.get("work_slug") or "")
                title = str(r.get("work_title") or slug)
                comp = str(r.get("composer") or "")
                lib = str(r.get("library") or "imslp").lower()
                w2_lic = str(r.get("rights_detected") or "").strip()
                ok_w2, _ = _check_commercial_and_eval_gate(
                    vault_bl=vault_bl,
                    license_str=w2_lic,
                    image=slug,
                    stem=slug,
                    work_group=f"imslpw2_{slug}",
                    title=title,
                    composer=comp,
                    source_archive=f"imslp_{lib}_pdm",
                    digital_license=r.get("digital_license"),
                    rights=r.get("rights_detected"),
                    source_url=r.get("digital_source"),
                    composer_death_year=r.get("composer_death_year"),
                )
                if not ok_w2:
                    continue
                xp = Path(str(r.get("musicxml_path") or ""))
                c = _make_cand(f"imslpw2_{slug}", title, xp)
                if c is None:
                    continue
                era = _infer_era_from_composer_or_tag(r.get("era"), comp)
                for im_str in r.get("canvas_paths") or []:
                    if len(jobs) >= max_pages:
                        break
                    im_p = Path(str(im_str))
                    if not im_p.is_file():
                        continue
                    jobs.append({
                        "stem": f"imslpw2_{slug}_{im_p.stem}",
                        "image": im_p,
                        "candidates": [c],
                        "source_archive": f"imslp_{lib}_pdm",
                        "era": era,
                        "license": w2_lic,
                        "work_group": f"imslpw2_{slug}",
                    })

    elif pool.startswith("jsonl:"):
        jp = Path(pool[len("jsonl:") :])
        _load_jobs_jsonl_file(jp, jp.parent.name, jp.stem)

    elif pool == "nifc_cached":
        mf = NIFC_POLISH_HW_DIR / "manifest.jsonl"
        done_ids = _load_nifc_done_work_ids()
        if mf.is_file():
            for ln in mf.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("status") != "ok":
                    continue
                wid = str(r.get("work_id") or "")
                if not wid or wid.lower() in done_ids:
                    continue
                comp = str(r.get("composer") or "")
                title = str(r.get("title") or wid)
                scan_lic = str(r.get("scan_license") or "").strip()
                krn_lic = str(r.get("krn_license") or "").strip()
                ok_nifc, _ = _check_commercial_and_eval_gate(
                    vault_bl=vault_bl,
                    license_str=scan_lic,
                    image=wid,
                    stem=wid,
                    work_group=f"nifc_{wid}",
                    title=title,
                    composer=comp,
                    source_archive="nifc_polish_hw",
                    digital_license=krn_lic,
                    source_url=r.get("url_scan"),
                )
                if not ok_nifc:
                    continue
                xf_raw = str(r.get("xml_file") or "")
                xp = Path(xf_raw) if Path(xf_raw).is_absolute() else (NIFC_POLISH_HW_DIR / xf_raw)
                c = _make_cand(f"nifc_{wid}", title, xp)
                if c is None:
                    continue
                era = _infer_era_from_composer_or_tag(r.get("era"), comp)
                for pg in r.get("pages") or []:
                    pf_raw = pg.get("file") if isinstance(pg, dict) else str(pg)
                    if not pf_raw:
                        continue
                    im_p = Path(pf_raw) if Path(pf_raw).is_absolute() else (NIFC_POLISH_HW_DIR / pf_raw)
                    if not im_p.is_file() or im_p.stem.lower() in done_ids:
                        continue
                    if len(jobs) >= max_pages:
                        break
                    jobs.append({
                        "stem": f"nifc_{im_p.stem}",
                        "image": im_p,
                        "candidates": [c],
                        "source_archive": "nifc_polish_hw",
                        "era": era,
                        "license": krn_lic or scan_lic,
                        "work_group": f"nifc_{wid}",
                    })
                if len(jobs) >= max_pages:
                    break

    return jobs[:max_pages]


def _decode_image_gpu(
    img_path: Path,
    model: Any,
    cfg: Any,
    device: Any,
    eval_mod: Any,
    decode_args: Any,
    *,
    amp_dtype: Optional[Any] = None,
) -> str:
    """Lazy-GPU greedy decode of one page image via eval_uni_suite31._decode_single_view."""
    import contextlib
    import torch
    import torchvision.transforms.functional as TF
    try:
        with Image.open(img_path) as im:
            im_rgb = ImageOps.exif_transpose(im).convert("RGB")
            max_dim = 1536
            if max(im_rgb.size) > max_dim:
                im_rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            img_t = TF.to_tensor(im_rgb).unsqueeze(0).to(device)
    except (OSError, UnidentifiedImageError):
        return ""
    is_cuda = (getattr(device, "type", str(device)) == "cuda")
    use_bf16 = bool(is_cuda and amp_dtype == torch.bfloat16)
    use_fp16 = bool(is_cuda and amp_dtype == torch.float16)
    ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_fp16 else contextlib.nullcontext()
    with torch.inference_mode(), ctx:
        ids_t, _, _, _ = eval_mod._decode_single_view(
            model, cfg, img_t, decode_args, device,
            use_bf16=use_bf16,
            beam_size=1, beam_length_penalty=0.6, measure_beam_size=1,
        )
    toks = eval_mod.decode_uni_compat(ids_t[0].tolist(), vocab_size=int(cfg.vocab_size), skip_special=True)
    return " ".join(toks)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Symbolic GPU-Query / CPU-DP Aligner for Cached Real-HW GOLD Pools")
    ap.add_argument("--checkpoint", type=Path, default=None, help="UniOMR checkpoint (e.g. EXP-L5c 400 / iter27_s2 6k) for GPU decode")
    ap.add_argument("--preds-dir", type=Path, default=None, help="Optional dir of cached <stem>.bekern.txt predictions (CPU-only!)")
    ap.add_argument(
        "--pool",
        choices=["wien", "wien_w2", "polona_rism", "imslp_mss_w2", "onb_berg", "sbb_cached", "onb_gold1", "pdm_cached", "nifc_cached", "nifc_partbooks", "all"],
        default="all",
    )
    ap.add_argument(
        "--jobs-jsonl",
        action="append",
        default=[],
        help="Optional repeatable path(s) to pre-built jobs.jsonl files (overrides --pool when given)",
    )
    default_out_jsonl = (
        Path(r"D:\tmp\symbolic_hw_gold\gold_pages.jsonl")
        if (os.name == "nt" and Path("D:/").exists())
        else Path(tempfile.gettempdir()) / "symbolic_hw_gold" / "gold_pages.jsonl"
    )
    ap.add_argument("--out-jsonl", type=Path, default=default_out_jsonl)
    ap.add_argument("--max-pages", type=int, default=5000)
    ap.add_argument("--min-sys-score", type=float, default=0.60)
    ap.add_argument("--min-pitch-score", type=float, default=0.50)
    ap.add_argument("--min-dp-margin", type=float, default=0.03)
    ap.add_argument("--min-cand-margin", type=float, default=0.06)
    ap.add_argument("--tf-refine", action="store_true", help="Enable Stage B batched teacher-forced log-likelihood refinement on bracketed single-page interior gaps (requires --checkpoint)")
    ap.add_argument("--tf-refine-min-margin", type=float, default=0.08, help="Minimum Stage B delta log-likelihood margin in nats/tok (default: 0.08)")
    ap.add_argument("--tf-refine-min-mean-ll", type=float, default=-1.5, help="Minimum Stage B absolute mean log-likelihood floor in nats/tok (default: -1.5)")
    ap.add_argument("--tf-refine-max-gap", type=int, default=25, help="Max bracketed bar gap for Stage B --tf-refine (default: 25)")
    ap.add_argument("--tf-refine-max-cands", type=int, default=8, help="Max balanced split candidates per gap page for Stage B --tf-refine (default: 8)")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto", help="CUDA autocast dtype (default: auto -> bf16 on Ampere+, fp16 on Turing T4)")
    ap.add_argument("--use-mtp-spec", action=argparse.BooleanOptionalAction, default=True, help="Enable MTP speculative decoding during Stage A GPU decode (default: True)")
    ap.add_argument("--list-jobs", action="store_true", help="Fast CPU dry-run listing exact live job counts per pool without GPU decode")
    ap.add_argument("--dry-run", action="store_true", help="Inventory target pools on disk without GPU decode")
    args = ap.parse_args(argv)

    all_runnable_pools = ["wien", "wien_w2", "polona_rism", "imslp_mss_w2", "onb_berg", "sbb_cached", "onb_gold1", "pdm_cached", "nifc_cached", "nifc_partbooks"]
    if args.jobs_jsonl:
        target_pools = [f"jsonl:{p}" for p in args.jobs_jsonl]
    else:
        target_pools = all_runnable_pools if args.pool == "all" else [args.pool]

    if args.list_jobs:
        summary: Dict[str, Any] = {}
        total_jobs = 0
        for tp in target_pools:
            p_jobs = _load_pool_jobs(tp, max_pages=args.max_pages, lazy_xml=True)
            total_jobs += len(p_jobs)
            summary[tp] = {
                "jobs": len(p_jobs),
                "unique_works": len({j["work_group"] for j in p_jobs}),
                "by_era": dict(Counter(j["era"] for j in p_jobs)),
            }
        print(json.dumps({"list_jobs": True, "pool": args.pool, "total_jobs": total_jobs, "pools": summary}, indent=2, ensure_ascii=False))
        return 0

    if args.dry_run:
        inv_pool = args.pool if args.pool in ("wien", "onb_berg", "sbb_cached", "nifc_partbooks", "all") else "all"
        inv = discover_pool_inventory(inv_pool)
        print(json.dumps({"dry_run": True, "pool": args.pool, "inventory": inv}, indent=2, ensure_ascii=False))
        return 0
    if args.checkpoint is None and args.preds_dir is None:
        print("[align-symbolic] Pass --checkpoint <ckpt.pt> or --preds-dir <dir> to run alignment (or --list-jobs / --dry-run).", file=sys.stderr)
        return 2

    jobs: List[Dict[str, Any]] = []
    for tp in target_pools:
        jobs.extend(_load_pool_jobs(tp, max_pages=args.max_pages, lazy_xml=True))
    jobs = jobs[:args.max_pages]

    out_dir = args.out_jsonl.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_cache_dir = args.preds_dir if args.preds_dir is not None else (out_dir / "preds_cache")
    preds_cache_dir.mkdir(parents=True, exist_ok=True)

    # Lazy GPU init ONLY if --checkpoint is passed
    model = cfg = device = eval_mod = decode_args = amp_dtype = None
    if args.checkpoint is not None:
        import torch
        import eval_uni_suite31 as eval_mod  # noqa: E402
        torch.backends.cudnn.enabled = False
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = _resolve_amp_dtype(args.dtype, device)
        model, cfg, _ = eval_mod.load_uni_checkpoint(str(args.checkpoint), device=device)
        dec_cli = ["--ckpt", str(args.checkpoint), "--no-cudnn"]
        if amp_dtype == torch.bfloat16:
            dec_cli.append("--bf16")
        if args.use_mtp_spec:
            dec_cli.append("--use-mtp-spec")
        decode_args = eval_mod.build_arg_parser().parse_args(dec_cli)

    xml_cache: Dict[Tuple[str, Optional[str]], Tuple[bytes, Any, Dict[Tuple[int, int], Any]]] = {}
    promoted: List[Dict[str, Any]] = []
    rej_reasons: Counter[str] = Counter()

    # Group jobs by work_group so each work gets whole-work 2-pass global monotonic DP + non-overlap enforcement
    jobs_by_work: Dict[str, List[Dict[str, Any]]] = {}
    for job in jobs:
        jobs_by_work.setdefault(job["work_group"], []).append(job)

    for work_group, w_jobs in jobs_by_work.items():
        work_pages: List[Dict[str, Any]] = []
        for orig_folio_idx, job in enumerate(sorted(w_jobs, key=lambda j: _folio_sort_key(j["stem"]))):
            is_hole, _hole_frac = has_black_cutout_hole(job["image"])
            if is_hole:
                rej_reasons["black_cutout_hole"] += 1
                continue

            pred_file = preds_cache_dir / f"{job['stem']}.bekern.txt"
            if pred_file.is_file():
                decoded = pred_file.read_text(encoding="utf-8").strip()
            elif model is not None:
                decoded = _decode_image_gpu(job["image"], model, cfg, device, eval_mod, decode_args, amp_dtype=amp_dtype)
                if not decoded:
                    rej_reasons["corrupt_or_empty_decode"] += 1
                    continue
                tmp_pred = pred_file.with_name(f"{pred_file.name}.{os.getpid()}.tmp")
                tmp_pred.write_text(decoded, encoding="utf-8")
                tmp_pred.replace(pred_file)
            else:
                rej_reasons["missing_cached_pred"] += 1
                continue

            # Lazily load & cache XML bytes + extracted measures + range_cache per unique (path, part_id)
            resolved_cands: List[Dict[str, Any]] = []
            for c in job["candidates"]:
                if c.get("xml_bytes") is not None and c.get("measures") is not None:
                    c.setdefault("range_cache", {})
                    resolved_cands.append(c)
                    continue
                xp = c.get("xml_path")
                if xp is None:
                    continue
                part_id = c.get("part_id")
                xk = (str(xp), str(part_id) if part_id is not None else None)
                if xk not in xml_cache:
                    try:
                        xb, ms = _load_cand_xml_and_measures(Path(xp), part_id)
                        xml_cache[xk] = (xb, ms, {})
                    except Exception:
                        xml_cache[xk] = (b"", None, {})
                xb, ms, rcache = xml_cache[xk]
                if not xb or not ms:
                    continue
                rc = dict(c)
                rc["xml_bytes"] = xb
                rc["measures"] = ms
                rc["range_cache"] = rcache
                resolved_cands.append(rc)

            if not resolved_cands:
                rej_reasons["no_parseable_xml"] += 1
                continue

            work_pages.append({
                "job": job,
                "decoded": decoded,
                "resolved_cands": resolved_cands,
                "orig_folio_idx": orig_folio_idx,
            })

        if not work_pages:
            continue

        unaligned_reasons: Dict[str, str] = {}
        accepted_entries, w_rej = resolve_work_global_monotonic(
            work_pages,
            min_sys_score=args.min_sys_score,
            min_pitch_score=args.min_pitch_score,
            min_dp_margin=args.min_dp_margin,
            min_cand_margin=args.min_cand_margin,
            out_unaligned_reasons=unaligned_reasons,
        )

        # Optional Stage B (--tf-refine): batched teacher-forced log-likelihood rescue on remaining
        # unaligned single-page interior gaps (orig_folio_idx gap == 2, 1 <= gap_bars <= tf_refine_max_gap).
        if args.tf_refine and model is not None and len(accepted_entries) >= 2:
            acc_by_stem = {e["job"]["stem"]: e for e in accepted_entries}
            ordered_wp = sorted(work_pages, key=lambda wp: _folio_sort_key(wp["job"]["stem"]))
            # Group accepted anchors in folio order per winning_cand_id
            for cid in sorted({e["aln"]["winning_cand_id"] for e in accepted_entries}):
                anch_pos = [
                    idx for idx, wp in enumerate(ordered_wp)
                    if wp["job"]["stem"] in acc_by_stem
                    and acc_by_stem[wp["job"]["stem"]]["aln"]["winning_cand_id"] == cid
                ]
                for k in range(len(anch_pos) - 1):
                    i_prev, i_next = anch_pos[k], anch_pos[k + 1]
                    if i_next - i_prev != 2:
                        continue
                    orig_prev = ordered_wp[i_prev].get("orig_folio_idx")
                    orig_next = ordered_wp[i_next].get("orig_folio_idx")
                    orig_mid = ordered_wp[i_prev + 1].get("orig_folio_idx")
                    if (
                        orig_prev is not None
                        and orig_next is not None
                        and orig_mid is not None
                        and (orig_next - orig_prev != 2 or orig_mid != orig_prev + 1)
                    ):
                        continue
                    a_prev = acc_by_stem[ordered_wp[i_prev]["job"]["stem"]]["aln"]
                    a_next = acc_by_stem[ordered_wp[i_next]["job"]["stem"]]["aln"]
                    g_start = int(a_prev["measure_ranges"][-1][1]) + 1
                    g_end = int(a_next["measure_ranges"][0][0]) - 1
                    g_len = g_end - g_start + 1
                    if g_len < 1 or g_len > int(args.tf_refine_max_gap):
                        continue
                    wp = ordered_wp[i_prev + 1]
                    if wp["job"]["stem"] in acc_by_stem:
                        continue
                    cand = next((c for c in wp["resolved_cands"] if c["cand_id"] == cid), None)
                    if cand is None:
                        continue
                    n_hint = len(split_decoded_systems(wp["decoded"])) or None
                    tf_aln = tf_refine_bracketed_gap(
                        img_path=wp["job"]["image"],
                        cand=cand,
                        gap_start=g_start,
                        gap_end=g_end,
                        n_systems_hint=n_hint,
                        model=model,
                        device=device,
                        tmp_dir=out_dir / "_tf_tmp",
                        page_stem=wp["job"]["stem"],
                        min_delta_ll=float(args.tf_refine_min_margin),
                        min_mean_ll=float(args.tf_refine_min_mean_ll),
                        max_candidates=int(args.tf_refine_max_cands),
                        amp_dtype=amp_dtype,
                    )
                    if tf_aln is not None:
                        ent = {"job": wp["job"], "aln": tf_aln, "win_cand": cand}
                        accepted_entries.append(ent)
                        acc_by_stem[wp["job"]["stem"]] = ent
                        prev_rej = unaligned_reasons.pop(wp["job"]["stem"], None)
                        if prev_rej and w_rej[prev_rej] > 0:
                            w_rej[prev_rej] -= 1
                            if w_rej[prev_rej] == 0:
                                del w_rej[prev_rej]

        rej_reasons.update(w_rej)

        for ent in accepted_entries:
            job = ent["job"]
            aln = ent["aln"]
            win_cand = ent["win_cand"]
            row, msg = promote_aligned_page(
                img_path=job["image"],
                xml_bytes=win_cand["xml_bytes"],
                aln=aln,
                out_dir=out_dir,
                page_stem=job["stem"],
                source_archive=job["source_archive"],
                era=job["era"],
                license_str=job["license"],
                work_group=job["work_group"],
                composer=str(job.get("composer") or ""),
            )
            if row is not None:
                row["alignment_pass"] = aln.get("alignment_pass", "pass1_global")
                promoted.append(row)
            else:
                rej_reasons[msg.split(":")[0]] += 1

    tmp_jsonl = args.out_jsonl.with_name(f"{args.out_jsonl.name}.{os.getpid()}.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as fh:
        for r in promoted:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(args.out_jsonl)

    if promoted:
        build_qa_contact_sheet(promoted, out_dir / "qa_sheet.png", max_tiles=12)

    print(json.dumps({
        "pool": args.pool,
        "jobs_evaluated": len(jobs),
        "promoted": len(promoted),
        "rejections": dict(rej_reasons),
        "out_jsonl": str(args.out_jsonl),
        "qa_sheet": str(out_dir / "qa_sheet.png") if promoted else None,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

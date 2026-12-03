#!/usr/bin/env python3
"""Purely visual horizontal-projection / staff-band topology gate for pseudo-labeled HW OMR.

CPU-only, deterministic, zero neural models.

Detects physical 5-line horizontal staff bands on a manuscript page, clusters
consecutive staves into systems using both barline/brace connectivity and
robust inter-staff vs intra-system gap periodicity, and compares the visual
topology against the candidate bekern ground-truth ``(ref_sys, ref_staves)``.

Catches topology-poisoned pseudo-labels such as:
  - ``4 sys x 2 stf`` piano sketch mislabeled as ``2 sys x 4 stf``
  - ``6 sys x 1 stf`` vocal page mislabeled as ``4 sys x 2 stf``
  - ``9 sys x 1 stf`` monophonic tunebook mislabeled as ``2 sys x 5 stf``

Usage:
    .\\.venv\\Scripts\\python.exe tmp-train/mvd/filter_pseudo_hw_topo.py \\
        --inventory D:\\tmp\\real_hw_train_diag\\real_hw_train_inventory.jsonl \\
        --scores D:\\tmp\\real_hw_train_diag\\scores.jsonl \\
        --out-json D:\\tmp\\real_hw_train_diag\\wave4_topo_audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import grammar  # noqa: E402
import modelfree_slicer as mfs  # noqa: E402


DEFAULT_INVENTORY = r"D:\tmp\real_hw_train_diag\real_hw_train_inventory.jsonl"
DEFAULT_SCORES = r"D:\tmp\real_hw_train_diag\scores.jsonl"
DEFAULT_OUT_JSON = r"D:\tmp\real_hw_train_diag\wave4_topo_audit.json"


# ---------------------------------------------------------------------------
# Reference bekern topology extraction
# ---------------------------------------------------------------------------

def count_staves_in_system_tokens(sys_toks: Sequence[str]) -> int:
    """Count staves in one bekern system from header clefs or ``<staff>`` separators."""
    header_clefs = 0
    for tok in sys_toks:
        if tok.startswith("voice-") or tok in grammar.BAR_LIKES:
            break
        if tok.startswith("clef-"):
            header_clefs += 1
    if header_clefs > 0:
        return header_clefs
    first_bar_staff = 0
    for tok in sys_toks:
        if tok in grammar.BAR_LIKES:
            break
        if tok == "<staff>":
            first_bar_staff += 1
    return max(1, first_bar_staff + 1) if sys_toks else 0


def extract_ref_topology(bekerns: Sequence[str]) -> Dict[str, Any]:
    """Extract ``ref_sys``, ``ref_staves``, and ``ref_total_staves`` from bekern paths or texts."""
    sys_staves: List[int] = []
    for item in bekerns:
        text = ""
        if isinstance(item, (str, Path)):
            s = str(item).strip()
            p = Path(s)
            is_path_like = isinstance(item, Path) or (
                ("\n" not in s)
                and (
                    p.suffix.lower() in {".txt", ".bekern", ".krn"}
                    or (" " not in s and ("/" in s or "\\" in s))
                )
            )
            if is_path_like:
                if p.is_file():
                    text = p.read_text(encoding="utf-8", errors="replace").strip()
                else:
                    # Missing bekern file path: fail cleanly (do not parse the path string as 1-staff text)
                    text = ""
            else:
                text = s
        toks = text.split() if text else []
        if toks:
            sys_staves.append(count_staves_in_system_tokens(toks))

    ref_sys = len(sys_staves)
    if not sys_staves:
        return {
            "ref_sys": 0,
            "ref_staves": 0,
            "ref_total_staves": 0,
            "ref_sys_staves": [],
        }
    cnt = Counter(sys_staves)
    # Deterministic tie-break: higher count first, then larger staff count
    ref_staves = sorted(cnt.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[0][0]
    ref_total_staves = int(sum(sys_staves))
    return {
        "ref_sys": int(ref_sys),
        "ref_staves": int(ref_staves),
        "ref_total_staves": int(ref_total_staves),
        "ref_sys_staves": sys_staves,
    }


# ---------------------------------------------------------------------------
# Gap-periodicity analysis & visual topology estimation
# ---------------------------------------------------------------------------

def analyze_gap_periodicity(
    gaps: Sequence[Union[int, float]],
    n_staves: int,
    k: int,
) -> Dict[str, Any]:
    """Test whether inter-staff gaps show periodic system grouping of size ``k``."""
    out: Dict[str, Any] = {
        "k": int(k),
        "valid": False,
        "med_in": 0.0,
        "med_out": 0.0,
        "med_ratio": 0.0,
        "min_out_over_max_in": 0.0,
        "local_peak_frac": 0.0,
        "supports_k": False,
    }
    if k < 2 or n_staves < 2 * k or len(gaps) != n_staves - 1:
        return out

    # Allow exact divisibility or 1 extra/missing trailing staff when testing periodicity
    n_full_sys = n_staves // k
    if n_full_sys < 2:
        return out

    g_in = [float(gaps[i]) for i in range(len(gaps)) if (i + 1) % k != 0]
    g_out_idxs = [i for i in range(len(gaps)) if (i + 1) % k == 0]
    g_out = [float(gaps[i]) for i in g_out_idxs]
    if not g_in or not g_out:
        return out

    med_in = float(np.median(g_in))
    med_out = float(np.median(g_out))
    med_ratio = med_out / max(1.0, med_in)
    min_out_over_max_in = float(min(g_out)) / max(1.0, float(max(g_in)))

    # Local peak fraction: how many inter-system gaps strictly exceed adjacent intra-system gaps
    local_peaks = 0
    for idx in g_out_idxs:
        val = float(gaps[idx])
        left_ok = (idx == 0) or (val > float(gaps[idx - 1]))
        right_ok = (idx == len(gaps) - 1) or (val > float(gaps[idx + 1]))
        if left_ok and right_ok:
            local_peaks += 1
    local_peak_frac = float(local_peaks) / float(len(g_out_idxs))

    # Robust support: either clear median separation + local peaks, or strict non-overlapping separation
    supports_k = bool(
        (med_ratio >= 1.15 and local_peak_frac >= 0.65)
        or (min_out_over_max_in >= 1.08 and med_ratio >= 1.12)
        or (med_ratio >= 1.35 and local_peak_frac >= 0.50)
    )

    out.update(
        {
            "valid": True,
            "med_in": round(med_in, 2),
            "med_out": round(med_out, 2),
            "med_ratio": round(med_ratio, 4),
            "min_out_over_max_in": round(min_out_over_max_in, 4),
            "local_peak_frac": round(local_peak_frac, 4),
            "supports_k": supports_k,
        }
    )
    return out


def _refine_systems_with_gap_periodicity(
    staves: Sequence[Dict[str, Any]],
    raw_sys_counts: Sequence[int],
    inter_gaps: Sequence[int],
) -> Tuple[List[int], Optional[int]]:
    """If raw barline grouping fragmented a periodic multi-staff page into mostly 1-staff
    groups, recover the periodic grouping ``k`` using robust gap periodicity."""
    n_st = len(staves)
    counts = list(raw_sys_counts)
    if n_st < 4 or len(inter_gaps) != n_st - 1:
        return counts, None

    # Only refine if raw grouping is predominantly fragmented (mostly 1s)
    frac_single = sum(1 for c in counts if c == 1) / float(max(1, len(counts)))
    if frac_single < 0.60:
        return counts, None

    best_k: Optional[int] = None
    best_score = 0.0
    for k in (2, 3, 4, 5, 6):
        if n_st % k != 0 or (n_st // k) < 2:
            continue
        p = analyze_gap_periodicity(inter_gaps, n_st, k)
        if p["supports_k"]:
            score = float(p["med_ratio"]) * (0.5 + 0.5 * float(p["local_peak_frac"]))
            if score > best_score:
                best_score = score
                best_k = k

    if best_k is not None:
        return [best_k] * (n_st // best_k), best_k
    return counts, None


def estimate_visual_topology(
    image_or_path: Union[str, Path, Image.Image],
) -> Dict[str, Any]:
    """Run purely visual horizontal-projection / staff-band detection on a page image.

    Returns a JSON-serializable summary dict with:
      - ``visual_total_staves``
      - ``visual_staves_per_sys``
      - ``visual_sys_count``
      - ``system_staff_counts``
      - ``raw_system_staff_counts``
      - ``all_systems_uniform``
      - ``inter_gaps``
      - ``gap_cv``
      - ``left_conn_frac``
      - ``periodic_k_recovered``
      - ``med_staff_h``, ``d_line``, ``angle_deg``, ``reason``
    """
    if isinstance(image_or_path, Image.Image):
        pil_im = image_or_path
    else:
        pil_im = mfs.safe_open_image(Path(image_or_path))

    det = mfs.detect_staves_and_systems(pil_im)
    staves: List[Dict[str, Any]] = []
    for crop in det.get("system_crops", []):
        staves.extend(crop.get("staves", []))

    n_st = int(det.get("n_staves_total", len(staves)))
    raw_counts = [int(c) for c in det.get("system_staff_counts", [])]
    inter_gaps = [
        int(max(0, staves[i + 1]["y_top"] - staves[i]["y_bot"]))
        for i in range(len(staves) - 1)
    ]

    if len(inter_gaps) >= 2:
        g_arr = np.asarray(inter_gaps, dtype=np.float64)
        mean_g = float(np.mean(g_arr))
        gap_cv = float(np.std(g_arr) / max(1.0, mean_g))
    else:
        gap_cv = 0.0

    left_conn_frac = (
        float(sum(1 for s in staves if s.get("left_connected", False))) / float(len(staves))
        if staves
        else 0.0
    )

    refined_counts, periodic_k = _refine_systems_with_gap_periodicity(
        staves, raw_counts, inter_gaps
    )

    if refined_counts:
        cnt = Counter(refined_counts)
        modal_staves = sorted(cnt.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[0][0]
        all_uniform = len(set(refined_counts)) == 1
        vis_sys_count = len(refined_counts)
    else:
        modal_staves = 0
        all_uniform = False
        vis_sys_count = 0

    return {
        "visual_total_staves": n_st,
        "visual_staves_per_sys": int(modal_staves),
        "visual_sys_count": int(vis_sys_count),
        "system_staff_counts": refined_counts,
        "raw_system_staff_counts": raw_counts,
        "all_systems_uniform": bool(all_uniform),
        "inter_gaps": inter_gaps,
        "gap_cv": round(gap_cv, 4),
        "left_conn_frac": round(left_conn_frac, 4),
        "periodic_k_recovered": periodic_k,
        "med_staff_h": float(det.get("med_staff_h", 0.0)),
        "d_line": float(det.get("d_line", 0.0)),
        "angle_deg": float(det.get("angle_deg", 0.0)),
        "reason": str(det.get("reason", "unknown")),
    }


# ---------------------------------------------------------------------------
# Topology gate decision logic
# ---------------------------------------------------------------------------

def evaluate_topology_gate(
    vis: Dict[str, Any],
    ref_sys: int,
    ref_staves: int,
    ref_total_staves: Optional[int] = None,
    *,
    abs_total_tol: int = 2,
    rel_total_tol: float = 0.25,
) -> Dict[str, Any]:
    """Compare visual topology against candidate bekern GT ``(ref_sys, ref_staves)``.

    Returns a dict with ``passed`` (bool), ``flags`` (list of failure codes),
    and diagnostic fields.
    """
    if ref_total_staves is None:
        ref_total_staves = int(ref_sys) * int(ref_staves)

    vis_tot = int(vis.get("visual_total_staves", 0))
    vis_stf = int(vis.get("visual_staves_per_sys", 0))
    vis_sys = int(vis.get("visual_sys_count", 0))
    sys_counts = [int(c) for c in vis.get("system_staff_counts", [])]
    inter_gaps = [int(g) for g in vis.get("inter_gaps", [])]
    gap_cv = float(vis.get("gap_cv", 0.0))
    left_conn_frac = float(vis.get("left_conn_frac", 0.0))

    flags: List[str] = []
    reasons: List[str] = []

    if ref_sys <= 0 or ref_staves <= 0 or ref_total_staves <= 0:
        flags.append("invalid_ref_topology")
        reasons.append(f"invalid ref topology ref={ref_sys}x{ref_staves} (tot={ref_total_staves})")

    if vis_tot <= 0:
        flags.append("no_visual_staves")
        reasons.append(f"detector found 0 staves (reason={vis.get('reason')})")

    # 1. Total staff count gate: |vis_tot - ref_tot| > max(2, 0.25 * ref_tot)
    total_diff = abs(vis_tot - ref_total_staves)
    total_tol = max(float(abs_total_tol), float(rel_total_tol) * float(ref_total_staves))
    if vis_tot > 0 and ref_total_staves > 0 and float(total_diff) > total_tol:
        flags.append("total_staves_mismatch")
        reasons.append(
            f"visual_total_staves={vis_tot} vs ref_total_staves={ref_total_staves} "
            f"(diff={total_diff} > tol={total_tol:.2f})"
        )

    # Compute periodicity check specifically for ref_staves when ref_staves >= 2
    ref_k_periodicity = analyze_gap_periodicity(inter_gaps, vis_tot, ref_staves)

    # 2. Confident multi-staff grouping mismatch
    # E.g., 4x2 piano page labeled as 2x4 (counts=[2,2,2,2], vis_stf=2 vs ref_staves=4)
    # Or 2x3 page labeled as 6x1 (counts=[3,3], vis_stf=3 vs ref_staves=1)
    if vis_tot >= 4 and vis_sys >= 2 and sys_counts:
        modal_frac = sum(1 for c in sys_counts if c == vis_stf) / float(len(sys_counts))
        if vis_stf >= 2 and modal_frac >= 0.75 and vis_stf != ref_staves:
            # Don't trip if ref_staves periodicity is clearly supported by gaps and raw barlines were ambiguous
            if not (ref_staves >= 2 and ref_k_periodicity["supports_k"] and not vis.get("all_systems_uniform", False)):
                flags.append("confident_grouping_mismatch")
                reasons.append(
                    f"visual grouping {vis_sys}x{vis_stf} (counts={sys_counts}, modal_frac={modal_frac:.2f}) "
                    f"contradicts ref={ref_sys}x{ref_staves}"
                )

    # 3. Confident monophonic (1-staff) page labeled as multi-staff (ref_staves >= 2)
    # E.g., 6x1 vocal page labeled as 4x2, or 9x1 tunebook labeled as 2x5
    if vis_tot >= 4 and vis_sys >= 3 and ref_staves >= 2 and sys_counts:
        frac_single = sum(1 for c in sys_counts if c == 1) / float(len(sys_counts))
        if frac_single >= 0.75 and not ref_k_periodicity["supports_k"]:
            # For ref_staves >= 3, a predominantly 1-staff page with no k-periodicity is a severe mismatch.
            # For ref_staves == 2, also require either low left-edge connectivity OR uniform spacing (low gap_cv)
            # OR ref_k_periodicity med_ratio < 1.12 so faint-barline 2-staff piano pages don't false-positive.
            is_severe_mono = (
                ref_staves >= 3
                or (left_conn_frac < 0.50)
                or (gap_cv < 0.08)
                or (ref_k_periodicity["valid"] and ref_k_periodicity["med_ratio"] < 1.10)
            )
            if is_severe_mono:
                flags.append("monophonic_labeled_multistaff")
                reasons.append(
                    f"page appears monophonic ({vis_sys} systems, frac_single={frac_single:.2f}, "
                    f"gap_cv={gap_cv:.3f}, left_conn={left_conn_frac:.2f}, "
                    f"k={ref_staves} med_ratio={ref_k_periodicity['med_ratio']:.2f}) "
                    f"but ref claims {ref_sys}x{ref_staves}"
                )

    return {
        "passed": len(flags) == 0,
        "flags": flags,
        "reasons": reasons,
        "ref_sys": int(ref_sys),
        "ref_staves": int(ref_staves),
        "ref_total_staves": int(ref_total_staves),
        "visual_total_staves": vis_tot,
        "visual_staves_per_sys": vis_stf,
        "visual_sys_count": vis_sys,
        "total_staves_diff": int(total_diff),
        "total_staves_tol": round(total_tol, 2),
        "ref_k_periodicity": ref_k_periodicity,
    }


def check_inventory_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Run visual topology extraction + gate evaluation on a single inventory row."""
    page_id = str(row.get("page_id", ""))
    img_path = str(row.get("image", ""))
    bekerns = row.get("bekerns") or []
    ref = extract_ref_topology(bekerns)

    if not img_path or not Path(img_path).exists():
        vis = {
            "visual_total_staves": 0,
            "visual_staves_per_sys": 0,
            "visual_sys_count": 0,
            "system_staff_counts": [],
            "raw_system_staff_counts": [],
            "all_systems_uniform": False,
            "inter_gaps": [],
            "gap_cv": 0.0,
            "left_conn_frac": 0.0,
            "periodic_k_recovered": None,
            "med_staff_h": 0.0,
            "d_line": 0.0,
            "angle_deg": 0.0,
            "reason": "missing_image",
        }
    else:
        vis = estimate_visual_topology(img_path)

    gate = evaluate_topology_gate(
        vis,
        ref_sys=ref["ref_sys"],
        ref_staves=ref["ref_staves"],
        ref_total_staves=ref["ref_total_staves"],
    )

    return {
        "page_id": page_id,
        "image": img_path,
        "manifest_group": row.get("manifest_group"),
        "domain": row.get("domain"),
        "bucket": row.get("bucket"),
        "source": row.get("source"),
        "archive": row.get("archive"),
        "era_bucket": row.get("era_bucket"),
        "passed": gate["passed"],
        "flags": gate["flags"],
        "reasons": gate["reasons"],
        "ref_sys": ref["ref_sys"],
        "ref_staves": ref["ref_staves"],
        "ref_total_staves": ref["ref_total_staves"],
        "visual_total_staves": vis["visual_total_staves"],
        "visual_staves_per_sys": vis["visual_staves_per_sys"],
        "visual_sys_count": vis["visual_sys_count"],
        "system_staff_counts": vis["system_staff_counts"],
        "raw_system_staff_counts": vis["raw_system_staff_counts"],
        "all_systems_uniform": vis["all_systems_uniform"],
        "gap_cv": vis["gap_cv"],
        "left_conn_frac": vis["left_conn_frac"],
        "periodic_k_recovered": vis["periodic_k_recovered"],
        "ref_k_med_ratio": gate["ref_k_periodicity"]["med_ratio"],
        "detector_reason": vis["reason"],
    }


# ---------------------------------------------------------------------------
# Correlation & audit reporting
# ---------------------------------------------------------------------------

def _rankdata(xs: Sequence[float]) -> np.ndarray:
    """Compute average ranks (1-based) for Spearman correlation without scipy dependency."""
    arr = np.asarray(xs, dtype=np.float64)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx == 0.0 or sy == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return _pearson_r(_rankdata(xs), _rankdata(ys))


def summarize_audit_results(
    results: Sequence[Dict[str, Any]],
    scores_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Aggregate pass/fail counts, per-group breakdowns, and tok_lcs correlations."""
    scores_by_id = scores_by_id or {}

    def _summarize_subset(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        n_total = len(sub)
        n_pass = sum(1 for r in sub if r["passed"])
        n_fail = n_total - n_pass
        flag_counts = Counter(f for r in sub for f in r.get("flags", []))

        scored = [r for r in sub if r["page_id"] in scores_by_id and scores_by_id[r["page_id"]].get("tok_lcs") is not None]
        pass_lcs = [float(scores_by_id[r["page_id"]]["tok_lcs"]) for r in scored if r["passed"]]
        fail_lcs = [float(scores_by_id[r["page_id"]]["tok_lcs"]) for r in scored if not r["passed"]]

        pass_flags = [1.0 if r["passed"] else 0.0 for r in scored]
        lcs_vals = [float(scores_by_id[r["page_id"]]["tok_lcs"]) for r in scored]

        hi_clean = [r for r in scored if float(scores_by_id[r["page_id"]]["tok_lcs"]) > 0.98]
        hi_clean_pass = sum(1 for r in hi_clean if r["passed"])
        lo_bad = [r for r in scored if float(scores_by_id[r["page_id"]]["tok_lcs"]) < 0.30]
        lo_bad_fail = sum(1 for r in lo_bad if not r["passed"])

        return {
            "n_total": n_total,
            "n_pass": n_pass,
            "n_fail": n_fail,
            "pass_rate": round(n_pass / float(n_total), 4) if n_total else 0.0,
            "fail_rate": round(n_fail / float(n_total), 4) if n_total else 0.0,
            "flag_counts": dict(flag_counts.most_common()),
            "n_scored": len(scored),
            "pass_mean_tok_lcs": round(statistics.mean(pass_lcs), 4) if pass_lcs else None,
            "pass_median_tok_lcs": round(statistics.median(pass_lcs), 4) if pass_lcs else None,
            "fail_mean_tok_lcs": round(statistics.mean(fail_lcs), 4) if fail_lcs else None,
            "fail_median_tok_lcs": round(statistics.median(fail_lcs), 4) if fail_lcs else None,
            "pearson_r_pass_vs_tok_lcs": round(r_val, 4) if (r_val := _pearson_r(pass_flags, lcs_vals)) is not None else None,
            "spearman_rho_pass_vs_tok_lcs": round(rho_val, 4) if (rho_val := _spearman_rho(pass_flags, lcs_vals)) is not None else None,
            "high_lcs_gt98_total": len(hi_clean),
            "high_lcs_gt98_pass": hi_clean_pass,
            "high_lcs_gt98_pass_rate": round(hi_clean_pass / float(len(hi_clean)), 4) if hi_clean else None,
            "low_lcs_lt30_total": len(lo_bad),
            "low_lcs_lt30_caught": lo_bad_fail,
            "low_lcs_lt30_catch_rate": round(lo_bad_fail / float(len(lo_bad)), 4) if lo_bad else None,
        }

    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_group[str(r.get("manifest_group") or "unknown")].append(r)

    group_summaries = {
        g: _summarize_subset(rows)
        for g, rows in sorted(by_group.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    }

    # Attach tok_lcs to each result row for convenient downstream inspection
    enriched_rows: List[Dict[str, Any]] = []
    for r in results:
        row_copy = dict(r)
        sc = scores_by_id.get(r["page_id"])
        if sc is not None:
            row_copy["tok_lcs"] = sc.get("tok_lcs")
            row_copy["tok_f1"] = sc.get("tok_f1")
            row_copy["pred_sys"] = sc.get("pred_sys")
            row_copy["pred_staves"] = sc.get("pred_staves")
        enriched_rows.append(row_copy)

    failed_rows = [r for r in enriched_rows if not r["passed"]]
    failed_rows.sort(key=lambda r: (r.get("tok_lcs") if r.get("tok_lcs") is not None else 9.9, r["page_id"]))

    return {
        "overall": _summarize_subset(results),
        "by_manifest_group": group_summaries,
        "failed_pages": failed_rows,
        "all_pages": enriched_rows,
    }


def run_audit(
    inventory_path: Path,
    scores_path: Optional[Path] = None,
    *,
    domains: Sequence[str] = ("real_hw_pseudo",),
    manifest_groups: Optional[Sequence[str]] = None,
    workers: int = 8,
) -> Dict[str, Any]:
    """Run the visual topology gate across filtered rows of an inventory JSONL."""
    t0 = time.time()
    inv_rows: List[Dict[str, Any]] = []
    with inventory_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if domains and row.get("domain") not in domains:
                continue
            if manifest_groups and row.get("manifest_group") not in manifest_groups:
                continue
            inv_rows.append(row)

    scores_by_id: Dict[str, Dict[str, Any]] = {}
    if scores_path is not None and scores_path.exists():
        with scores_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sc = json.loads(line)
                pid = sc.get("page_id")
                if pid:
                    scores_by_id[str(pid)] = sc

    results: List[Dict[str, Any]] = []
    if workers <= 1 or len(inv_rows) <= 4:
        for row in inv_rows:
            results.append(check_inventory_row(row))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(check_inventory_row, row) for row in inv_rows]
            for fut in as_completed(futs):
                results.append(fut.result())

    # Deterministic output order by page_id
    results.sort(key=lambda r: r["page_id"])
    summary = summarize_audit_results(results, scores_by_id)
    summary["meta"] = {
        "inventory": str(inventory_path),
        "scores": str(scores_path) if scores_path else None,
        "domains": list(domains),
        "manifest_groups": list(manifest_groups) if manifest_groups else None,
        "elapsed_secs": round(time.time() - t0, 2),
    }
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Visual horizontal-projection / staff-band topology gate for pseudo-labeled HW OMR."
    )
    parser.add_argument("--inventory", type=Path, default=Path(DEFAULT_INVENTORY))
    parser.add_argument("--scores", type=Path, default=Path(DEFAULT_SCORES))
    parser.add_argument("--out-json", type=Path, default=Path(DEFAULT_OUT_JSON))
    parser.add_argument(
        "--domains",
        nargs="*",
        default=["real_hw_pseudo"],
        help="Inventory domains to audit (empty = all).",
    )
    parser.add_argument(
        "--groups",
        nargs="*",
        default=None,
        help="Optional manifest_group filter.",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    report = run_audit(
        inventory_path=args.inventory,
        scores_path=args.scores if args.scores and args.scores.exists() else None,
        domains=args.domains,
        manifest_groups=args.groups,
        workers=max(1, args.workers),
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out_json.with_name(f"{args.out_json.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(tmp_path, args.out_json)

    ov = report["overall"]
    print(
        f"[filter_pseudo_hw_topo] Audited {ov['n_total']} pages in {report['meta']['elapsed_secs']}s: "
        f"PASS={ov['n_pass']} ({ov['pass_rate']*100:.1f}%) FAIL={ov['n_fail']} ({ov['fail_rate']*100:.1f}%)"
    )
    print(
        f"  Scored={ov['n_scored']} | PASS mean/med LCS={ov['pass_mean_tok_lcs']}/{ov['pass_median_tok_lcs']} | "
        f"FAIL mean/med LCS={ov['fail_mean_tok_lcs']}/{ov['fail_median_tok_lcs']} | "
        f"r={ov['pearson_r_pass_vs_tok_lcs']} rho={ov['spearman_rho_pass_vs_tok_lcs']}"
    )
    print(
        f"  Clean LCS>0.98 pass={ov['high_lcs_gt98_pass']}/{ov['high_lcs_gt98_total']} "
        f"({(ov['high_lcs_gt98_pass_rate'] or 0)*100:.1f}%) | "
        f"Low LCS<0.30 caught={ov['low_lcs_lt30_caught']}/{ov['low_lcs_lt30_total']} "
        f"({(ov['low_lcs_lt30_catch_rate'] or 0)*100:.1f}%)"
    )
    for grp, st in report["by_manifest_group"].items():
        print(
            f"  [{grp:24s}] total={st['n_total']:3d} pass={st['n_pass']:3d} fail={st['n_fail']:3d} "
            f"({st['fail_rate']*100:4.1f}%) | scored={st['n_scored']:3d} "
            f"pass_lcs={st['pass_mean_tok_lcs']} fail_lcs={st['fail_mean_tok_lcs']} "
            f"r={st['pearson_r_pass_vs_tok_lcs']}"
        )
    print(f"  Wrote report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

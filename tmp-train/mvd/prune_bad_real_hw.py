#!/usr/bin/env python3
"""Reusable pre-acceptance visual & topology gates and real-HW training pruner.

CPU-only, deterministic, zero neural models.

Provides three reusable pre-acceptance gates for ALL future GOLD / pseudo-label
harvesting and manifest-building runs (Wave 5/6 acceptors, iter20+ builders):

  1. ``check_staff_presence_and_topology()``:
     Wraps ``filter_pseudo_hw_topo.evaluate_topology_gate`` — requires at least
     one detected visual staff (``visual_total_staves >= 1``), valid reference
     topology (``ref_sys >= 1``, ``ref_staves >= 1``), and no severe staff/system
     topology mismatch.
  2. ``check_no_unsplit_double_spread()``:
     Detects unsplit 2-page double spreads (wide landscape aspect ratio with a
     central vertical dark gutter/fold splitting two balanced notation halves)
     and archival double-spread scans containing high-chroma RGB colorchecker
     reference cards.
  3. ``check_not_blank_or_non_music()``:
     Detects blank/empty staff paper (low sharp horizontal-gradient density
     inside detected staff bands), dark marbled endpapers / non-paper textures,
     photographic non-music scenes, and prose/letter pages.

When executed as a CLI over ``real_hw_train_inventory.jsonl`` joined with
``scores.jsonl``, also applies the eyeball-confirmed bad-page blocklist and
severe pseudo-GT failure filter (``tok_lcs < 0.50`` on ``real_hw_pseudo`` only,
preserving genuine hard archival/GOLD pages such as Bach Toccata), and writes:

  - ``D:\\tmp\\real_hw_train_diag\\pruned_clean_real_hw.jsonl``
  - ``D:\\tmp\\real_hw_train_diag\\pruned_bad_real_hw_blocklist.json``
  - ``D:\\tmp\\real_hw_train_diag\\prune_report.json``
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import filter_pseudo_hw_topo as ftopo  # noqa: E402
import modelfree_slicer as mfs  # noqa: E402


DEFAULT_INVENTORY = Path(r"D:\tmp\real_hw_train_diag\real_hw_train_inventory.jsonl")
DEFAULT_SCORES = Path(r"D:\tmp\real_hw_train_diag\scores.jsonl")
DEFAULT_OUT_CLEAN = Path(r"D:\tmp\real_hw_train_diag\pruned_clean_real_hw.jsonl")
DEFAULT_OUT_BLOCKLIST = Path(r"D:\tmp\real_hw_train_diag\pruned_bad_real_hw_blocklist.json")
DEFAULT_OUT_REPORT = Path(r"D:\tmp\real_hw_train_diag\prune_report.json")


# ---------------------------------------------------------------------------
# Eyeball-confirmed bad-page IDs from bottom10_summary.json (all 86 eyeballed)
# ---------------------------------------------------------------------------

EYEBALL_CONFIRMED_BAD_BY_CLASS: Dict[str, List[str]] = {
    "eyeball_non_music_or_blank": [
        "pseudo_v1__polona_pl__polona_OTU5MDE1NDM__p0054",  # #01 prose letter
        "pseudo_v31__D-Dl_270000816_c015",  # #20 blank staves
        "pseudo_v1__internet_archive__ia_1904-06-streamside-laundry-scene-seoul-korea__p0000",  # #25 Korean farmer photo
        "pseudo_v4_batch2__rism-de_450057924",  # #27 title page
        "pseudo_v4_batch2__D-Dl_1001170709_c02",  # #53 title page
        "pseudo_v2__slub_426603486_c0002",  # #70 marbled endpaper
    ],
    "eyeball_unsplit_double_spread": [
        "gold_dp_wave4_t4__pl-kk--kk-i-152--001_anonim--ecce-sacredos-magnus_p005",  # #07
        "gold_dp_wave4_t4__pl-kk--kk-i-10--001-001_anonim--aliud-de-passione-domini-kyrie_p010",  # #17
        "gold_dp_wave4_t4__pl-wtm--r-1054_kurpinski-karol-kazimierz--prozno-milosc-prawdziwa_p007",  # #18
        "gold_dp_wave4_t4__pl-kk--kk-i-109--001-001_pekiel-bartlomiej--missa-paschalis-kyrie_p005",  # #22
        "gold_dp_wave4_t4__pl-kk--kk-i-10--001-001_anonim--aliud-de-passione-domini-kyrie_p008",  # #23
        "gold_dp_wave4_t4__pl-kk--kk-i-114--001-001_anonim--missa-benedicite-dominum-benedicite-dominum_p001",  # #28
        "gold_dp_wave4_t4__pl-kk--kk-i-114--001-001_anonim--missa-benedicite-dominum-benedicite-dominum_p006",  # #29
        "gold_dp_wave4_t4__pl-wtm--r-1143-1--001-001_dobrzynski-ignacy-feliks--studium-na-temat-oryginalny-op-62-tema_p013",  # #31
        "pseudo_v1__pl-stab--20b_gall-jan-karol--anielski-chor-pasterzom-oglasza-zbawienie_p007",  # #33
        "pseudo_v4_goldpool996__slub-dresden_211009018_c04",  # #46
    ],
    "eyeball_medieval_4line_neumes": [
        "pseudo_v1__D-Mbs_456053442_c107",  # #10
        "pseudo_v31__D-Mbs_456051802_c064",  # #14
        "pseudo_v4_batch2__D-Mbs_456051802_c008",  # #15
        "pseudo_v4_iter18_4k__D-Mbs_456051860_c068",  # #16
    ],
    "eyeball_printed_mislabeled_hw": [
        "pseudo_v4_batch2__slub_368404935_c0199",  # #03
        "pseudo_v1__internet_archive__ia_valse-de-concert-alfred-d_-cammeyer__p0019",  # #35
        "gold_dp_wave4_t4__polona_OTc1NDU5MTM_c0075",  # #50
        "pseudo_v1__polona_pl__polona_MTEzMzQxMTgz__p0065",  # #54
        "pseudo_v1__polona_pl__polona_MTA4NTc0NzY1__p0007",  # #73
        "pseudo_v1__polona_pl__polona_NzYwOTEzNjk__p0004",  # #76
        "pseudo_v2__commons20c_6657574_c0000",  # #85
        "pseudo_v1__polona_pl__polona_NzYwOTE1NjQ__p0006",  # #86
    ],
}

EYEBALL_BAD_PAGE_TO_CLASS: Dict[str, str] = {
    pid: cls
    for cls, pids in EYEBALL_CONFIRMED_BAD_BY_CLASS.items()
    for pid in pids
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_pil_image(image_or_path: Union[str, Path, Image.Image]) -> Image.Image:
    if isinstance(image_or_path, Image.Image):
        return image_or_path
    return mfs.safe_open_image(Path(image_or_path))


def _downscale_rgb(pil_im: Image.Image, max_dim: int = 800) -> Tuple[np.ndarray, float]:
    w0, h0 = pil_im.size
    aspect_ratio = float(w0) / float(max(1, h0))
    scale = min(1.0, float(max_dim) / float(max(1, w0, h0)))
    if scale < 1.0:
        im_s = pil_im.resize(
            (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
            Image.BILINEAR,
        )
    else:
        im_s = pil_im
    rgb = np.asarray(im_s.convert("RGB"), dtype=np.float32)
    return rgb, aspect_ratio


def _rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _extract_vis_and_staves(
    pil_im: Image.Image,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run ``detect_staves_and_systems`` once and build both visual topology dict & staff list."""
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
        gap_cv = float(np.std(g_arr) / max(1.0, float(np.mean(g_arr))))
    else:
        gap_cv = 0.0

    left_conn_frac = (
        float(sum(1 for s in staves if s.get("left_connected", False))) / float(len(staves))
        if staves
        else 0.0
    )

    refined_counts, periodic_k = ftopo._refine_systems_with_gap_periodicity(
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

    vis = {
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
    return vis, staves


def compute_file_sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Gate 1: Staff presence & topology
# ---------------------------------------------------------------------------

def check_staff_presence_and_topology(
    image_or_path: Union[str, Path, Image.Image],
    bekerns: Optional[Sequence[str]] = None,
    *,
    ref_sys: Optional[int] = None,
    ref_staves: Optional[int] = None,
    ref_total_staves: Optional[int] = None,
    vis: Optional[Dict[str, Any]] = None,
    abs_total_tol: int = 2,
    rel_total_tol: float = 0.25,
) -> Dict[str, Any]:
    """Check that >=1 staff is visually detected and matches candidate bekern topology.

    Wraps ``filter_pseudo_hw_topo.evaluate_topology_gate``. If neither ``bekerns``
    nor ``(ref_sys, ref_staves)`` is supplied, checks pure visual staff presence
    (``visual_total_staves >= 1``).
    """
    if vis is None:
        pil_im = _load_pil_image(image_or_path)
        vis, _ = _extract_vis_and_staves(pil_im)

    if bekerns is not None and (ref_sys is None or ref_staves is None):
        ref = ftopo.extract_ref_topology(bekerns)
        ref_sys = ref["ref_sys"]
        ref_staves = ref["ref_staves"]
        ref_total_staves = ref["ref_total_staves"]

    if ref_sys is None or ref_staves is None:
        vis_tot = int(vis.get("visual_total_staves", 0))
        flags = [] if vis_tot >= 1 else ["no_visual_staves"]
        reasons = (
            []
            if vis_tot >= 1
            else [f"detector found 0 staves (reason={vis.get('reason')})"]
        )
        return {
            "passed": len(flags) == 0,
            "flags": flags,
            "reasons": reasons,
            "visual_total_staves": vis_tot,
            "visual_staves_per_sys": int(vis.get("visual_staves_per_sys", 0)),
            "visual_sys_count": int(vis.get("visual_sys_count", 0)),
        }

    gate = ftopo.evaluate_topology_gate(
        vis,
        ref_sys=int(ref_sys),
        ref_staves=int(ref_staves),
        ref_total_staves=ref_total_staves,
        abs_total_tol=abs_total_tol,
        rel_total_tol=rel_total_tol,
    )
    return gate


# ---------------------------------------------------------------------------
# Gate 2: Unsplit double spread & colorchecker card detection
# ---------------------------------------------------------------------------

def check_no_unsplit_double_spread(
    image_or_path: Union[str, Path, Image.Image],
    *,
    gutter_aspect_min: float = 1.55,
    gutter_drop_min: float = 16.0,
    lr_balance_min: float = 0.25,
    half_ink_min: float = 0.015,
    colorchecker_aspect_min: float = 1.65,
    colorchecker_min_hues: int = 4,
    colorchecker_non_sepia_min: float = 0.008,
) -> Dict[str, Any]:
    """Reject unsplit 2-page double spreads and archival spreads with colorchecker cards.

    Checks two purely visual signatures:
      1. ``unsplit_double_spread_gutter``: wide landscape aspect ratio
         (``w/h >= gutter_aspect_min``) with a dark central vertical gutter/fold
         in ``x in [0.38, 0.62]`` separating two ink-balanced left/right page halves.
      2. ``unsplit_spread_colorchecker``: wide archival scan
         (``w/h >= colorchecker_aspect_min``) containing a high-chroma multi-hue
         RGB colorchecker cluster (``>= 4`` vivid primary/secondary hue bins and
         ``>= 0.8%`` non-sepia pixels).
    """
    pil_im = _load_pil_image(image_or_path)
    rgb, ar = _downscale_rgb(pil_im, max_dim=800)
    h, w, _ = rgb.shape
    gray = _rgb_to_gray(rgb)

    # Central vertical gutter drop in interior y in [15%, 85%]
    y0, y1 = int(0.15 * h), max(int(0.15 * h) + 1, int(0.85 * h))
    inner_y = gray[y0:y1, :]
    col_p50 = np.median(inner_y, axis=0)

    l_med = float(np.median(col_p50[int(0.15 * w) : max(int(0.15 * w) + 1, int(0.35 * w))]))
    r_med = float(np.median(col_p50[int(0.65 * w) : max(int(0.65 * w) + 1, int(0.85 * w))]))
    mid_l, mid_r = int(0.38 * w), max(int(0.38 * w) + 1, int(0.62 * w))
    mid_band = col_p50[mid_l:mid_r]
    gutter_min = float(mid_band.min())
    gutter_drop = min(l_med, r_med) - gutter_min
    gutter_x_frac = float(mid_l + int(np.argmin(mid_band))) / float(max(1, w))

    # Balanced notation ink on left & right halves
    l_half = inner_y[:, int(0.08 * w) : max(int(0.08 * w) + 1, int(0.44 * w))]
    r_half = inner_y[:, int(0.56 * w) : max(int(0.56 * w) + 1, int(0.92 * w))]
    l_ink = float((l_half < (float(np.percentile(l_half, 50)) - 30.0)).mean())
    r_ink = float((r_half < (float(np.percentile(r_half, 50)) - 30.0)).mean())
    lr_balance = min(l_ink, r_ink) / max(1e-5, max(l_ink, r_ink))

    # Colorchecker high-chroma RGB patch cluster
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    chroma = cmax - cmin
    sat = chroma / np.maximum(cmax, 1.0)
    r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    non_sepia_frac = float(
        (((b_ch > r_ch + 15.0) | (g_ch > r_ch + 15.0)) & (chroma > 25.0)).mean()
    )
    vivid = (chroma > 45.0) & (sat > 0.35) & (cmax > 65.0)
    hue_bins = [
        vivid & (r_ch > g_ch + 35.0) & (r_ch > b_ch + 35.0),  # red
        vivid & (g_ch > r_ch + 20.0) & (g_ch > b_ch + 20.0),  # green
        vivid & (b_ch > r_ch + 20.0) & (b_ch > g_ch + 15.0),  # blue
        vivid & (r_ch > b_ch + 45.0) & (g_ch > b_ch + 45.0) & (np.abs(r_ch - g_ch) < 35.0),  # yellow
        vivid & (g_ch > r_ch + 25.0) & (b_ch > r_ch + 25.0),  # cyan
        vivid & (r_ch > g_ch + 25.0) & (b_ch > g_ch + 25.0),  # magenta
    ]
    n_vivid_hues = sum(1 for b in hue_bins if float(b.mean()) >= 0.0003)

    flags: List[str] = []
    reasons: List[str] = []

    if (
        ar >= gutter_aspect_min
        and gutter_drop >= gutter_drop_min
        and lr_balance >= lr_balance_min
        and min(l_ink, r_ink) >= half_ink_min
    ):
        flags.append("unsplit_double_spread_gutter")
        reasons.append(
            f"wide landscape spread (ar={ar:.2f}) with central dark gutter "
            f"(drop={gutter_drop:.1f} at x={gutter_x_frac:.2f}) and balanced halves "
            f"(l_ink={l_ink:.3f}, r_ink={r_ink:.3f}, bal={lr_balance:.2f})"
        )

    if (
        ar >= colorchecker_aspect_min
        and n_vivid_hues >= colorchecker_min_hues
        and non_sepia_frac >= colorchecker_non_sepia_min
    ):
        flags.append("unsplit_spread_colorchecker")
        reasons.append(
            f"wide archival scan (ar={ar:.2f}) with colorchecker RGB cluster "
            f"(n_vivid_hues={n_vivid_hues}, non_sepia_frac={non_sepia_frac:.4f})"
        )

    return {
        "passed": len(flags) == 0,
        "flags": flags,
        "reasons": reasons,
        "aspect_ratio": round(ar, 3),
        "gutter_drop": round(gutter_drop, 2),
        "gutter_x_frac": round(gutter_x_frac, 3),
        "left_ink_frac": round(l_ink, 4),
        "right_ink_frac": round(r_ink, 4),
        "lr_balance": round(lr_balance, 3),
        "n_vivid_hues": int(n_vivid_hues),
        "non_sepia_frac": round(non_sepia_frac, 4),
    }


# ---------------------------------------------------------------------------
# Gate 3: Blank staves & non-music (prose, photograph, marbled endpaper)
# ---------------------------------------------------------------------------

def check_not_blank_or_non_music(
    image_or_path: Union[str, Path, Image.Image],
    *,
    staves: Optional[List[Dict[str, Any]]] = None,
    blank_med_sharp_dx_max: float = 0.0010,
    blank_max_sharp_dx_max: float = 0.0021,
    blank_dark_abs_max: float = 0.03,
    marbled_p50_max: float = 130.0,
    marbled_dark_abs_min: float = 0.35,
    photo_vivid_min: float = 0.25,
    photo_ink_rel_min: float = 0.30,
    photo_dynamic_range_min: float = 130.0,
    photo_max_staves: int = 3,
) -> Dict[str, Any]:
    """Reject blank staff pages, marbled endpapers, and photographic non-music scenes.

    Computes:
      - Sharp horizontal gradient density inside detected staff bands
        (``|dI/dx| > 25``), which cancels both constant horizontal staff lines
        and slow paper illumination gradients to isolate noteheads/stems/clefs.
      - Interior luminance & chroma statistics to catch dark marbled endpapers
        and photographic non-music scenes.
    """
    pil_im = _load_pil_image(image_or_path)
    if staves is None:
        _, staves = _extract_vis_and_staves(pil_im)

    rgb_s, _ = _downscale_rgb(pil_im, max_dim=800)
    hs, ws, _ = rgb_s.shape
    gray_s = _rgb_to_gray(rgb_s)

    ig = gray_s[int(0.10 * hs) : max(int(0.10 * hs) + 1, int(0.90 * hs)),
                int(0.10 * ws) : max(int(0.10 * ws) + 1, int(0.90 * ws))]
    p50 = float(np.percentile(ig, 50))
    p10 = float(np.percentile(ig, 10))
    p90 = float(np.percentile(ig, 90))
    dyn_range = p90 - p10
    dark_abs = float((ig < 110.0).mean())
    ink_rel = float((ig < (p50 - 35.0)).mean())

    cmax = rgb_s.max(axis=2)
    cmin = rgb_s.min(axis=2)
    chroma = cmax - cmin
    sat = chroma / np.maximum(cmax, 1.0)
    vivid_frac = float(((chroma > 40.0) & (sat > 0.30) & (cmax > 60.0)).mean())

    gray_full = np.asarray(pil_im.convert("L"), dtype=np.float32)
    hf, wf = gray_full.shape

    sharp_dx_list: List[float] = []
    dx_over_dy_list: List[float] = []
    for s in staves:
        y0 = max(0, int(s["y_top"]))
        y1 = min(hf, int(s["y_bot"]) + 1)
        x0 = max(int(0.06 * wf), int(s.get("x0", int(0.06 * wf))))
        x1 = min(int(0.94 * wf), int(s.get("x1", int(0.94 * wf))))
        if y1 - y0 < 6 or x1 - x0 < 40:
            continue
        band = gray_full[y0:y1, x0:x1]
        dx = np.abs(np.diff(band, axis=1))
        dy = np.abs(np.diff(band, axis=0))
        sharp_dx_list.append(float((dx > 25.0).mean()))

        bp90 = float(np.percentile(band, 90))
        bp10 = float(np.percentile(band, 10))
        thr = max(8.0, 0.22 * max(12.0, bp90 - bp10))
        fdx = float((dx > thr).mean())
        fdy = float((dy > thr).mean())
        dx_over_dy_list.append(fdx / max(1e-5, fdy))

    med_sharp_dx = float(np.median(sharp_dx_list)) if sharp_dx_list else 0.0
    max_sharp_dx = float(np.max(sharp_dx_list)) if sharp_dx_list else 0.0
    med_dx_over_dy = float(np.median(dx_over_dy_list)) if dx_over_dy_list else 0.0
    n_staves = len(staves)

    flags: List[str] = []
    reasons: List[str] = []

    if (
        n_staves >= 2
        and med_sharp_dx < blank_med_sharp_dx_max
        and max_sharp_dx < blank_max_sharp_dx_max
        and dark_abs < blank_dark_abs_max
    ):
        flags.append("blank_staves")
        reasons.append(
            f"detected {n_staves} staves with near-zero notehead/stem gradient "
            f"(med_sharp_dx={med_sharp_dx:.4f}, max_sharp_dx={max_sharp_dx:.4f}, dark={dark_abs:.4f})"
        )

    if p50 < marbled_p50_max and dark_abs > marbled_dark_abs_min:
        flags.append("dark_non_paper_texture")
        reasons.append(
            f"dark non-paper / marbled surface (interior p50={p50:.1f}, dark_abs={dark_abs:.3f})"
        )

    if (
        vivid_frac > photo_vivid_min
        and ink_rel > photo_ink_rel_min
        and dyn_range > photo_dynamic_range_min
        and n_staves <= photo_max_staves
    ):
        flags.append("photographic_non_music")
        reasons.append(
            f"photographic / non-music scene (vivid={vivid_frac:.3f}, ink_rel={ink_rel:.3f}, "
            f"dyn_range={dyn_range:.1f}, n_staves={n_staves})"
        )

    return {
        "passed": len(flags) == 0,
        "flags": flags,
        "reasons": reasons,
        "n_staves": n_staves,
        "med_sharp_dx": round(med_sharp_dx, 5),
        "max_sharp_dx": round(max_sharp_dx, 5),
        "med_dx_over_dy": round(med_dx_over_dy, 4),
        "interior_p50": round(p50, 2),
        "interior_dyn_range": round(dyn_range, 2),
        "interior_dark_abs": round(dark_abs, 4),
        "interior_ink_rel": round(ink_rel, 4),
        "vivid_frac": round(vivid_frac, 4),
    }


# ---------------------------------------------------------------------------
# Unified reusable pre-acceptance gate for Wave 5/6 & iter20+ builders
# ---------------------------------------------------------------------------

def evaluate_candidate_page(
    image_or_path: Union[str, Path, Image.Image],
    bekerns: Optional[Sequence[str]] = None,
    *,
    ref_sys: Optional[int] = None,
    ref_staves: Optional[int] = None,
    ref_total_staves: Optional[int] = None,
    page_id: Optional[str] = None,
    blocklist_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Run all three visual pre-acceptance gates in a single image-load + staff-detection pass.

    Intended for direct import by Wave 5/6 pseudo-label acceptors, GOLD harvesters,
    and ``iter20+`` manifest builders.
    """
    pil_im = _load_pil_image(image_or_path)
    vis, staves = _extract_vis_and_staves(pil_im)

    g_topo = check_staff_presence_and_topology(
        pil_im,
        bekerns=bekerns,
        ref_sys=ref_sys,
        ref_staves=ref_staves,
        ref_total_staves=ref_total_staves,
        vis=vis,
    )
    g_spread = check_no_unsplit_double_spread(pil_im)
    g_nonmusic = check_not_blank_or_non_music(pil_im, staves=staves)

    flags: List[str] = []
    reasons: List[str] = []
    for g in (g_topo, g_spread, g_nonmusic):
        flags.extend(g["flags"])
        reasons.extend(g["reasons"])

    if page_id and page_id in EYEBALL_BAD_PAGE_TO_CLASS:
        cls = EYEBALL_BAD_PAGE_TO_CLASS[page_id]
        flags.append(cls)
        reasons.append(f"eyeball-confirmed bad page ({cls})")

    if page_id and blocklist_ids and page_id in blocklist_ids:
        flags.append("explicit_blocklist")
        reasons.append(f"page_id {page_id} is in blocklist")

    return {
        "passed": len(flags) == 0,
        "flags": flags,
        "reasons": reasons,
        "topology_gate": g_topo,
        "double_spread_gate": g_spread,
        "non_music_gate": g_nonmusic,
    }


# ---------------------------------------------------------------------------
# Batch pruning over inventory + scores
# ---------------------------------------------------------------------------

def _evaluate_inventory_row(
    row: Dict[str, Any],
    score: Optional[Dict[str, Any]],
    pseudo_lcs_floor: float,
) -> Dict[str, Any]:
    page_id = str(row.get("page_id", ""))
    img_path = Path(str(row.get("image", "")))
    domain = str(row.get("domain", ""))
    bekerns = row.get("bekerns") or []
    is_pseudo = domain == "real_hw_pseudo"
    tok_lcs = float(score["tok_lcs"]) if (score and score.get("tok_lcs") is not None) else None
    tok_f1 = float(score["tok_f1"]) if (score and score.get("tok_f1") is not None) else None

    if not img_path.is_file():
        return {
            "page_id": page_id,
            "row": row,
            "tok_lcs": tok_lcs,
            "tok_f1": tok_f1,
            "passed": False,
            "flags": ["missing_image"],
            "reasons": [f"image file missing: {img_path}"],
            "sha256": None,
        }

    pil_im = _load_pil_image(img_path)
    vis, staves = _extract_vis_and_staves(pil_im)

    g_topo = check_staff_presence_and_topology(pil_im, bekerns=bekerns, vis=vis)
    g_spread = check_no_unsplit_double_spread(pil_im)
    g_nonmusic = check_not_blank_or_non_music(pil_im, staves=staves)

    flags: List[str] = []
    reasons: List[str] = []

    # Visual gates:
    # - For real_hw_pseudo: enforce ALL three visual gates (topology, double-spread, non-music).
    # - For verified archival/GOLD domains (real_hw_archival / real_hw): enforce
    #   invalid_ref_topology + double-spread + non-music gates (never drop verified
    #   high-LCS archival GOLD pages on faint-scan staff-detector misses).
    if is_pseudo:
        for g in (g_topo, g_spread, g_nonmusic):
            flags.extend(g["flags"])
            reasons.extend(g["reasons"])
    else:
        for f, r in zip(g_topo["flags"], g_topo["reasons"]):
            if f == "invalid_ref_topology":
                flags.append(f)
                reasons.append(r)
        for g in (g_spread, g_nonmusic):
            flags.extend(g["flags"])
            reasons.extend(g["reasons"])

    # Eyeball-confirmed bad-page IDs
    if page_id in EYEBALL_BAD_PAGE_TO_CLASS:
        cls = EYEBALL_BAD_PAGE_TO_CLASS[page_id]
        flags.append(cls)
        reasons.append(f"eyeball-confirmed bad page ({cls})")

    # Severe pseudo-GT failure filter (ONLY on real_hw_pseudo — keeps genuine hard GOLD pages like #02 Bach Toccata)
    if is_pseudo and tok_lcs is not None and tok_lcs < pseudo_lcs_floor:
        flags.append("severe_pseudo_gt_low_lcs")
        reasons.append(f"real_hw_pseudo tok_lcs={tok_lcs:.4f} < {pseudo_lcs_floor:.2f}")

    # Deduplicate flags while preserving order
    dedup_flags: List[str] = []
    seen: Set[str] = set()
    for fl in flags:
        if fl not in seen:
            seen.add(fl)
            dedup_flags.append(fl)

    passed = len(dedup_flags) == 0
    sha256 = None if passed else compute_file_sha256(img_path)

    return {
        "page_id": page_id,
        "row": row,
        "tok_lcs": tok_lcs,
        "tok_f1": tok_f1,
        "passed": passed,
        "flags": dedup_flags,
        "reasons": reasons,
        "sha256": sha256,
        "visual_total_staves": g_topo.get("visual_total_staves", 0),
        "ref_sys": g_topo.get("ref_sys", 0),
        "ref_staves": g_topo.get("ref_staves", 0),
        "aspect_ratio": g_spread.get("aspect_ratio"),
        "gutter_drop": g_spread.get("gutter_drop"),
        "n_vivid_hues": g_spread.get("n_vivid_hues"),
        "med_sharp_dx": g_nonmusic.get("med_sharp_dx"),
        "interior_p50": g_nonmusic.get("interior_p50"),
    }


def _compute_metrics(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    lcs_vals = [float(x["tok_lcs"]) for x in items if x.get("tok_lcs") is not None]
    f1_vals = [float(x["tok_f1"]) for x in items if x.get("tok_f1") is not None]
    if not lcs_vals:
        return {
            "N": n,
            "n_scored": 0,
            "mean_tok_lcs": None,
            "median_tok_lcs": None,
            "p10_tok_lcs": None,
            "mean_tok_f1": None,
            "median_tok_f1": None,
            "pct_above_0.80_lcs": None,
            "pct_above_0.85_f1": None,
        }
    return {
        "N": n,
        "n_scored": len(lcs_vals),
        "mean_tok_lcs": round(float(statistics.mean(lcs_vals)), 6),
        "median_tok_lcs": round(float(statistics.median(lcs_vals)), 6),
        "p10_tok_lcs": round(float(np.percentile(lcs_vals, 10)), 6),
        "mean_tok_f1": round(float(statistics.mean(f1_vals)), 6) if f1_vals else None,
        "median_tok_f1": round(float(statistics.median(f1_vals)), 6) if f1_vals else None,
        "pct_above_0.80_lcs": round(100.0 * sum(1 for v in lcs_vals if v >= 0.80) / float(len(lcs_vals)), 2),
        "pct_above_0.85_f1": round(100.0 * sum(1 for v in f1_vals if v >= 0.85) / float(len(f1_vals)), 2) if f1_vals else None,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run_prune(
    inventory_path: Path = DEFAULT_INVENTORY,
    scores_path: Path = DEFAULT_SCORES,
    out_clean_path: Path = DEFAULT_OUT_CLEAN,
    out_blocklist_path: Path = DEFAULT_OUT_BLOCKLIST,
    out_report_path: Path = DEFAULT_OUT_REPORT,
    *,
    pseudo_lcs_floor: float = 0.50,
    workers: int = 8,
) -> Dict[str, Any]:
    t0 = time.time()
    inv_rows: List[Dict[str, Any]] = []
    with inventory_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                inv_rows.append(json.loads(line))

    scores_by_id: Dict[str, Dict[str, Any]] = {}
    if scores_path.is_file():
        with scores_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    sc = json.loads(line)
                    if sc.get("page_id"):
                        scores_by_id[str(sc["page_id"])] = sc

    results: List[Dict[str, Any]] = []
    if workers <= 1 or len(inv_rows) <= 4:
        for row in inv_rows:
            results.append(
                _evaluate_inventory_row(row, scores_by_id.get(str(row.get("page_id", ""))), pseudo_lcs_floor)
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    _evaluate_inventory_row,
                    row,
                    scores_by_id.get(str(row.get("page_id", ""))),
                    pseudo_lcs_floor,
                )
                for row in inv_rows
            ]
            for fut in as_completed(futs):
                results.append(fut.result())

    # Preserve original inventory order deterministically
    order_map = {str(r.get("page_id", "")): idx for idx, r in enumerate(inv_rows)}
    results.sort(key=lambda x: order_map.get(x["page_id"], 10**9))

    kept = [r for r in results if r["passed"]]
    rejected = [r for r in results if not r["passed"]]

    # 1. Write pruned_clean_real_hw.jsonl
    clean_lines = [json.dumps(r["row"], ensure_ascii=False) for r in kept]
    _atomic_write_text(out_clean_path, "\n".join(clean_lines) + ("\n" if clean_lines else ""))

    # 2. Write pruned_bad_real_hw_blocklist.json
    blocklist_entries: List[Dict[str, Any]] = []
    for r in rejected:
        img_str = str(r["row"].get("image", ""))
        blocklist_entries.append(
            {
                "page_id": r["page_id"],
                "image": img_str,
                "stem": Path(img_str).stem if img_str else "",
                "sha256": r["sha256"],
                "domain": r["row"].get("domain"),
                "manifest_group": r["row"].get("manifest_group"),
                "tok_lcs": r["tok_lcs"],
                "tok_f1": r["tok_f1"],
                "flags": r["flags"],
                "reasons": r["reasons"],
            }
        )

    blocklist_payload = {
        "schema_version": "v1",
        "generated_from": str(inventory_path),
        "n_blocked": len(blocklist_entries),
        "blocked_page_ids": sorted({e["page_id"] for e in blocklist_entries if e["page_id"]}),
        "blocked_images": sorted({e["image"] for e in blocklist_entries if e["image"]}),
        "blocked_stems": sorted({e["stem"] for e in blocklist_entries if e["stem"]}),
        "blocked_sha256s": sorted({e["sha256"] for e in blocklist_entries if e["sha256"]}),
        "entries": blocklist_entries,
    }
    _atomic_write_text(out_blocklist_path, json.dumps(blocklist_payload, indent=2))

    # 3. Write prune_report.json
    flag_counts = Counter(fl for r in rejected for fl in r["flags"])
    primary_reason_counts = Counter(r["flags"][0] if r["flags"] else "unknown" for r in rejected)

    by_domain: Dict[str, Dict[str, Any]] = {}
    domains = sorted({str(r["row"].get("domain") or "unknown") for r in results})
    for dom in domains:
        sub_all = [r for r in results if str(r["row"].get("domain") or "unknown") == dom]
        sub_kept = [r for r in kept if str(r["row"].get("domain") or "unknown") == dom]
        sub_rej = [r for r in rejected if str(r["row"].get("domain") or "unknown") == dom]
        by_domain[dom] = {
            "before": _compute_metrics(sub_all),
            "after": _compute_metrics(sub_kept),
            "n_rejected": len(sub_rej),
            "reject_rate_pct": round(100.0 * len(sub_rej) / float(max(1, len(sub_all))), 2),
        }

    by_group: Dict[str, Dict[str, Any]] = {}
    groups = sorted({str(r["row"].get("manifest_group") or "unknown") for r in results})
    for grp in groups:
        sub_all = [r for r in results if str(r["row"].get("manifest_group") or "unknown") == grp]
        sub_kept = [r for r in kept if str(r["row"].get("manifest_group") or "unknown") == grp]
        sub_rej = [r for r in rejected if str(r["row"].get("manifest_group") or "unknown") == grp]
        by_group[grp] = {
            "before": _compute_metrics(sub_all),
            "after": _compute_metrics(sub_kept),
            "n_rejected": len(sub_rej),
            "reject_rate_pct": round(100.0 * len(sub_rej) / float(max(1, len(sub_all))), 2),
        }

    # Check clean LCS>0.98 retention & rejected stats
    hi_clean_all = [r for r in results if r.get("tok_lcs") is not None and r["tok_lcs"] > 0.98]
    hi_clean_kept = [r for r in hi_clean_all if r["passed"]]
    hi_clean_rej = [
        {"page_id": r["page_id"], "flags": r["flags"], "tok_lcs": r["tok_lcs"]}
        for r in hi_clean_all
        if not r["passed"]
    ]

    report = {
        "meta": {
            "inventory": str(inventory_path),
            "scores": str(scores_path),
            "out_clean": str(out_clean_path),
            "out_blocklist": str(out_blocklist_path),
            "pseudo_lcs_floor": pseudo_lcs_floor,
            "elapsed_secs": round(time.time() - t0, 2),
        },
        "before": _compute_metrics(results),
        "after": _compute_metrics(kept),
        "rejected_metrics": _compute_metrics(rejected),
        "n_total": len(results),
        "n_kept": len(kept),
        "n_rejected": len(rejected),
        "reject_rate_pct": round(100.0 * len(rejected) / float(max(1, len(results))), 2),
        "high_lcs_gt98_retention": {
            "total": len(hi_clean_all),
            "kept": len(hi_clean_kept),
            "rejected": len(hi_clean_rej),
            "retention_pct": round(100.0 * len(hi_clean_kept) / float(max(1, len(hi_clean_all))), 2),
            "rejected_details": hi_clean_rej,
        },
        "rejection_breakdown_all_flags": dict(flag_counts.most_common()),
        "rejection_breakdown_primary_flag": dict(primary_reason_counts.most_common()),
        "by_domain": by_domain,
        "by_manifest_group": by_group,
    }
    _atomic_write_text(out_report_path, json.dumps(report, indent=2))
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prune bad real-HW training pages using visual/topology gates & eyeball blocklist."
    )
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--out-clean", type=Path, default=DEFAULT_OUT_CLEAN)
    parser.add_argument("--out-blocklist", type=Path, default=DEFAULT_OUT_BLOCKLIST)
    parser.add_argument("--out-report", type=Path, default=DEFAULT_OUT_REPORT)
    parser.add_argument("--pseudo-lcs-floor", type=float, default=0.50)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    rep = run_prune(
        inventory_path=args.inventory,
        scores_path=args.scores,
        out_clean_path=args.out_clean,
        out_blocklist_path=args.out_blocklist,
        out_report_path=args.out_report,
        pseudo_lcs_floor=args.pseudo_lcs_floor,
        workers=max(1, args.workers),
    )

    b, a = rep["before"], rep["after"]
    print(
        f"[prune_bad_real_hw] Processed {rep['n_total']} pages in {rep['meta']['elapsed_secs']}s: "
        f"KEPT={rep['n_kept']} REJECTED={rep['n_rejected']} ({rep['reject_rate_pct']}%)"
    )
    def _fmt(val: Any) -> str:
        return f"{val:.4f}" if isinstance(val, (int, float)) else "n/a"

    print(
        f"  BEFORE: N={b['N']} mean_LCS={_fmt(b['mean_tok_lcs'])} med_LCS={_fmt(b['median_tok_lcs'])} "
        f"p10_LCS={_fmt(b['p10_tok_lcs'])} >=0.80_LCS={b['pct_above_0.80_lcs']}% >=0.85_F1={b['pct_above_0.85_f1']}%"
    )
    print(
        f"  AFTER : N={a['N']} mean_LCS={_fmt(a['mean_tok_lcs'])} med_LCS={_fmt(a['median_tok_lcs'])} "
        f"p10_LCS={_fmt(a['p10_tok_lcs'])} >=0.80_LCS={a['pct_above_0.80_lcs']}% >=0.85_F1={a['pct_above_0.85_f1']}%"
    )
    hi = rep["high_lcs_gt98_retention"]
    print(f"  Clean LCS>0.98 retention: {hi['kept']}/{hi['total']} ({hi['retention_pct']}%)")
    print(f"  Rejection flags: {rep['rejection_breakdown_all_flags']}")
    print(f"  Wrote clean     -> {args.out_clean}")
    print(f"  Wrote blocklist -> {args.out_blocklist}")
    print(f"  Wrote report    -> {args.out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

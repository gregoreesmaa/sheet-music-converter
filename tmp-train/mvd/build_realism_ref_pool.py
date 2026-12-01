#!/usr/bin/env python3
"""Build a Stratified, Bar/Staff-Sanity-Verified Multi-Archive Real-HW Realism Reference Pool.

Scans all available real historical handwritten score archives on disk (CPU-only),
enforces strict eval-leakage exclusion, verifies every page is genuine music notation
(rejecting covers/title pages/blank sheets via neg_control_gate + physical staff detection),
measures orientation / sepia-vs-dark-ink / staff-count strata, and outputs a balanced
JSONL manifest (`D:\\tmp\\hw-corpus-50k\\realism_ref_pool.jsonl`) ready for
`hw_score_sim.realism_bench --real-ref-manifest`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import modelfree_slicer as mfs  # noqa: E402
import neg_control_gate as ncg  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}

DEFAULT_ARCHIVE_DIRS: List[Tuple[str, Path]] = [
    ("rism_hw", Path(r"D:\tmp\unlabeled-10k-real\rism_hw\images")),
    # QUARANTINED (BnF Gallica non-commercial ToS): excluded from commercial-clean reference pools
    # ("debussy_archive", Path(r"D:\tmp\debussy-omr\train_pages")),
    ("nifc_polish_hw", Path(r"D:\tmp\nifc-polish-hw\pages")),
    ("pdm_openscore_hw", Path(r"D:\tmp\pdm-openscore-hw\pages")),
    ("pdm_openscore_sq_hw", Path(r"D:\tmp\pdm-openscore-sq-hw\pages")),
    ("rism_pdm_hw", Path(r"D:\tmp\rism-pdm-hw\pages")),
    ("rism_pdm_hw_extra", Path(r"D:\tmp\rism-pdm-hw-extra\pages")),
    ("rism_gold_multicanvas", Path(r"D:\tmp\rism-gold-multicanvas\pages")),
    ("hw_gold_v25_promoted", Path(r"D:\tmp\hw-gold-v25-promoted\pages")),
    ("hw_corpus_rism_iiif", Path(r"D:\tmp\hw-corpus-50k\rism_iiif")),
    ("hw_corpus_archives_pd", Path(r"D:\tmp\hw-corpus-50k\archives_pd")),
]

DEBUSSY_EVAL_DOCS = {
    "12148_btv1b100760232",
    "12148_btv1b10076394j",
    "12148_btv1b52500675r",
    "12148_btv1b55000830z",
}

DEFAULT_OUT_MANIFEST = Path(r"D:\tmp\hw-corpus-50k\realism_ref_pool.jsonl")


def infer_archive_group(archive: str, path: Path) -> str:
    """Derive a manuscript-level group ID so CV folds never split a single manuscript."""
    stem = path.stem
    if archive == "debussy_archive":
        # 12148_btv1b10073993b_f2 -> 12148_btv1b10073993b
        m = re.match(r"^(\d+_btv1b[A-Za-z0-9]+)", stem)
        if m:
            return f"{archive}:{m.group(1)}"
    if archive in ("pdm_openscore_hw", "pdm_openscore_sq_hw"):
        return f"{archive}:{path.parent.name}"
    # Strip trailing page/canvas suffix (_c01, _p001, _page_001, _f12)
    base = re.sub(r"(_c\d+|_p\d+|_page_\d+|_f\d+)$", "", stem, flags=re.I)
    return f"{archive}:{base or stem}"


def classify_ink_tone(im: Image.Image) -> Tuple[str, float]:
    """Classify page as 'sepia' vs 'dark_ink' using interior ink RGB warmth (R - B)."""
    small = im.convert("RGB")
    w, h = small.size
    if max(w, h) > 512:
        sc = 512.0 / float(max(w, h))
        small = small.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    sh, sw, _ = arr.shape
    inner = arr[int(0.1 * sh) : int(0.9 * sh), int(0.1 * sw) : int(0.9 * sw)]
    if inner.size == 0:
        inner = arr
    gray = 0.299 * inner[:, :, 0] + 0.587 * inner[:, :, 1] + 0.114 * inner[:, :, 2]
    p85 = float(np.percentile(gray, 85))
    thr = min(190.0, max(45.0, p85 - 28.0))
    ink = inner[gray < thr]
    if ink.shape[0] < 32:
        # Fallback to darkest 5% pixels
        p05 = float(np.percentile(gray, 5))
        ink = inner[gray <= p05]
    if ink.shape[0] == 0:
        return "dark_ink", 0.0
    warmth = float(np.median(ink[:, 0] - ink[:, 2]))
    # Sepia/iron-gall ink has distinct R-B > 18; carbon/dark-gray ink has R-B <= 18
    return ("sepia" if warmth > 18.0 else "dark_ink"), round(warmth, 2)


def _eval_one_candidate(task: Tuple[str, str]) -> Optional[Dict[str, Any]]:
    archive, path_str = task
    p = Path(path_str)
    if not p.is_file():
        return None
    low = str(p).lower()
    if any(ed in low for ed in DEBUSSY_EVAL_DOCS) or "k458" in low:
        return None
    try:
        with mfs.safe_open_image(p) as im:
            w, h = im.size
            if min(w, h) < 400 or max(w, h) < 600:
                return None
            is_nm, nm_info = ncg.is_non_music_page(im)
            if is_nm:
                return None
            vis = mfs.detect_staves_and_systems(im)
            vis_st = int(vis.get("visual_n_staves", 0))
            vis_sys = int(vis.get("visual_n_systems", 0))
            if vis_st < 1 or vis_sys < 1 or int(vis.get("n_staves_total", 0)) < 2:
                return None
            tone, warmth = classify_ink_tone(im)
            orient = "landscape" if w > h else "portrait"
            st_bucket = str(vis_st) if vis_st <= 4 else "5+"
            return {
                "image": str(p),
                "archive": archive,
                "group": infer_archive_group(archive, p),
                "width": int(w),
                "height": int(h),
                "orientation": orient,
                "ink_tone": tone,
                "ink_warmth_rb": warmth,
                "visual_n_staves": vis_st,
                "visual_n_systems": vis_sys,
                "staff_bucket": st_bucket,
                "d_line": float(vis.get("d_line", 0.0)),
            }
    except Exception:
        return None


def stratified_select(
    records: List[Dict[str, Any]],
    *,
    target_total: int = 800,
    max_per_archive: int = 250,
    max_per_group: int = 4,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select a balanced pool across archives, orientation, ink_tone, and staff_bucket."""
    rng = np.random.default_rng(seed)

    # First cap pages per manuscript group so no single work dominates
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_group.setdefault(r["group"], []).append(r)

    capped: List[Dict[str, Any]] = []
    for g in sorted(by_group.keys()):
        items = list(by_group[g])
        if len(items) > max_per_group:
            idx = rng.choice(len(items), size=max_per_group, replace=False)
            items = [items[int(i)] for i in sorted(idx)]
        capped.extend(items)

    # Group by archive, and within each archive round-robin over (orientation, ink_tone, staff_bucket)
    by_arch: Dict[str, List[Dict[str, Any]]] = {}
    for r in capped:
        by_arch.setdefault(r["archive"], []).append(r)

    arch_ordered: Dict[str, List[Dict[str, Any]]] = {}
    for arch in sorted(by_arch.keys()):
        strata: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for r in by_arch[arch]:
            key = (r["orientation"], r["ink_tone"], r["staff_bucket"])
            strata.setdefault(key, []).append(r)
        s_keys = sorted(strata.keys())
        for k in s_keys:
            perm = rng.permutation(len(strata[k]))
            strata[k] = [strata[k][int(i)] for i in perm]
        ptrs = {k: 0 for k in s_keys}
        ordered: List[Dict[str, Any]] = []
        while len(ordered) < min(max_per_archive, len(by_arch[arch])):
            progressed = False
            for k in s_keys:
                if len(ordered) >= max_per_archive:
                    break
                if ptrs[k] < len(strata[k]):
                    ordered.append(strata[k][ptrs[k]])
                    ptrs[k] += 1
                    progressed = True
            if not progressed:
                break
        arch_ordered[arch] = ordered

    # Round-robin across archives up to target_total
    selected: List[Dict[str, Any]] = []
    arch_names = sorted(arch_ordered.keys())
    aptrs = {a: 0 for a in arch_names}
    while len(selected) < target_total:
        progressed = False
        for a in arch_names:
            if len(selected) >= target_total:
                break
            if aptrs[a] < len(arch_ordered[a]):
                selected.append(arch_ordered[a][aptrs[a]])
                aptrs[a] += 1
                progressed = True
        if not progressed:
            break

    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description="Build stratified multi-archive real-HW realism reference pool.")
    ap.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    ap.add_argument("--target-total", type=int, default=800)
    ap.add_argument("--max-scan-per-archive", type=int, default=450)
    ap.add_argument("--max-per-archive", type=int, default=250)
    ap.add_argument("--max-per-group", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    guards = mfs.build_combined_leakage_guards()

    candidates: List[Tuple[str, str]] = []
    archive_raw_counts: Dict[str, int] = {}
    for arch, root in DEFAULT_ARCHIVE_DIRS:
        if not root.is_dir():
            continue
        imgs = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        # Filter eval overlap up front
        clean_imgs: List[Path] = []
        for p in imgs:
            low = str(p).lower()
            if any(ed in low for ed in DEBUSSY_EVAL_DOCS) or "k458" in low:
                continue
            leaked, _ = mfs.check_eval_overlap({"rism_id": p.stem, "image_path": str(p)}, guards)
            if not leaked:
                clean_imgs.append(p)
        archive_raw_counts[arch] = len(clean_imgs)
        if len(clean_imgs) > args.max_scan_per_archive:
            idx = sorted(int(i) for i in rng.choice(len(clean_imgs), size=args.max_scan_per_archive, replace=False))
            clean_imgs = [clean_imgs[i] for i in idx]
        for p in clean_imgs:
            candidates.append((arch, str(p)))

    print(
        f"[Pool] Scanning {len(candidates)} candidate pages across {len(archive_raw_counts)} archives "
        f"(raw counts: {archive_raw_counts})",
        flush=True,
    )

    verified: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_eval_one_candidate, c) for c in candidates]
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is not None:
                verified.append(rec)

    selected = stratified_select(
        verified,
        target_total=args.target_total,
        max_per_archive=args.max_per_archive,
        max_per_group=args.max_per_group,
        seed=args.seed,
    )

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = args.out_manifest.with_name(args.out_manifest.name + ".tmp")
    tmp_m.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + ("\n" if selected else ""),
        encoding="utf-8",
    )
    os.replace(tmp_m, args.out_manifest)

    summary = {
        "out_manifest": str(args.out_manifest),
        "candidates_scanned": len(candidates),
        "verified_music_pages": len(verified),
        "selected_pool_size": len(selected),
        "unique_manuscript_groups": len({r["group"] for r in selected}),
        "archive_raw_counts": archive_raw_counts,
        "selected_by_archive": dict(Counter(r["archive"] for r in selected)),
        "selected_by_orientation": dict(Counter(r["orientation"] for r in selected)),
        "selected_by_ink_tone": dict(Counter(r["ink_tone"] for r in selected)),
        "selected_by_staff_bucket": dict(Counter(r["staff_bucket"] for r in selected)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    sum_path = args.out_manifest.with_name(args.out_manifest.stem + "_summary.json")
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Built Real-HW Realism Reference Pool: {len(selected)} pages ({summary['unique_manuscript_groups']} groups) in {summary['elapsed_s']:.1f}s", flush=True)
    print("  By archive:", summary["selected_by_archive"], flush=True)
    print("  By orientation:", summary["selected_by_orientation"], flush=True)
    print("  By ink_tone:", summary["selected_by_ink_tone"], flush=True)
    print("  By staff_bucket:", summary["selected_by_staff_bucket"], flush=True)


if __name__ == "__main__":
    main()

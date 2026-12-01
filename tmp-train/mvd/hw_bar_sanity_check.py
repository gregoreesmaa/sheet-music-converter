#!/usr/bin/env python3
"""Fast, deterministic, multi-threaded CPU Bar-Finding & Manuscript Sanity Gate.

CPU-ONLY (zero torch imports, CUDA_VISIBLE_DEVICES="").

For each candidate manuscript page image, computes (target <= 30 ms/page on CPU):
  1. ``is_music``: non-music / blank / text / cover rejection adapted from
     ``neg_control_gate.py`` (horizontal staff-run & vertical stem/barline fractions
     with automatic ±9° rotation fallback for skewed archival scans).
  2. ``n_staves``: detected 5-line staff count (require >= 2 for full pages),
     reusing horizontal-morphology peak clustering and recursive cluster splitting
     from ``modelfree_slicer.py``.
  3. ``n_bars_detected``: detected vertical barline candidates spanning staff
     heights (require >= 2 to pass bar-finding sanity check).
  4. ``sp_1024``: estimated staff-space in pixels normalized to 1024 px width,
     ``contrast_p50_p5`` (paper median minus 5th-percentile ink), ``aspect`` (W/H),
     ``is_double_spread``, and 64-bit ``dhash`` for exact/near-duplicate dedup.
  5. Strict 0-eval-overlap guard: BOTH work/slug denylist (``EvalLeakageGuard``)
     AND 64-bit dHash Hamming distance > 6 against ALL ``suite31_hw`` (clean + photo)
     and ``OMR-NorthStar`` images.

CLI supports incremental ``--resume`` so it can be re-run as harvesters scale
toward 50,000+ pages into ``D:\\tmp\\hw-corpus-50k\\verified_hw_index.jsonl``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[2]
MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import fingerprint_harvester as fh  # noqa: E402
import neg_control_gate as ncg  # noqa: E402

IMAGE_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}

DEFAULT_SUITE31_MANIFEST = (
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
)
DEFAULT_GATE20_EXCLUSION = (
    REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "exclusion.json"
)
DEFAULT_NORTHSTAR_MANIFESTS: Tuple[Path, ...] = (
    Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json"),
    Path(r"D:\tmp\northstar-eval-pack\manifest.json"),
    Path(r"D:\tmp\omr-northstar-hf-v0.1\manifest.json"),
)
DEFAULT_OUT_PATH = Path(r"D:\tmp\hw-corpus-50k\verified_hw_index.jsonl")

# Precomputed 8-bit popcount lookup table for fast vectorized uint64 Hamming distance
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# ---------------------------------------------------------------------------
# Perceptual 64-bit dHash & Vectorized Hamming Distance
# ---------------------------------------------------------------------------

def compute_dhash_from_gray(gray_pil: Image.Image) -> int:
    """Compute a deterministic 64-bit horizontal difference hash (dHash)."""
    small = gray_pil.resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).ravel()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def format_dhash(val: int) -> str:
    """Format a 64-bit integer dHash as a 16-char lowercase hex string."""
    return f"{int(val) & 0xFFFFFFFFFFFFFFFF:016x}"


def parse_dhash(hex_str: str) -> int:
    """Parse a 16-char hex dHash string into a 64-bit integer."""
    return int(str(hex_str).strip(), 16) & 0xFFFFFFFFFFFFFFFF


def dhash_hamming_distance(h1: int, h2: int) -> int:
    """Exact Hamming distance between two 64-bit dHashes."""
    return (int(h1) ^ int(h2)).bit_count()


def min_hamming_distance_uint64(
    query: int,
    bank: np.ndarray,
) -> Tuple[int, int]:
    """Return ``(min_dist, best_idx)`` between ``query`` and uint64 array ``bank``.

    Returns ``(65, -1)`` if ``bank`` is empty.
    """
    if bank.size == 0:
        return 65, -1
    xor = np.bitwise_xor(bank, np.uint64(int(query) & 0xFFFFFFFFFFFFFFFF))
    bytes_view = xor.view(np.uint8).reshape(-1, 8)
    dists = _POPCOUNT_LUT[bytes_view].sum(axis=1)
    best_idx = int(np.argmin(dists))
    return int(dists[best_idx]), best_idx


# ---------------------------------------------------------------------------
# Safe Fast Image Loading
# ---------------------------------------------------------------------------

def _open_grayscale_fast(
    img_path: Path,
    *,
    draft_max_dim: int = 1200,
) -> Tuple[Image.Image, int, int]:
    """Open image as grayscale (RGBA composited on white, EXIF-transposed).

    Returns ``(gray_pil, orig_w, orig_h)``. Uses libjpeg ``draft()`` for large
    JPEGs to avoid decoding huge multi-megapixel buffers on CPU.
    """
    with Image.open(img_path) as raw:
        # Determine EXIF-adjusted original dimensions before any draft downscale
        orig_w, orig_h = raw.size
        try:
            exif = raw.getexif()
            orient = int(exif.get(274, 1)) if exif else 1
        except Exception:
            orient = 1
        if orient in (5, 6, 7, 8):
            orig_w, orig_h = orig_h, orig_w

        if (
            raw.format == "JPEG"
            and draft_max_dim > 0
            and max(raw.size) > draft_max_dim * 2
        ):
            try:
                raw.draft("L", (draft_max_dim, draft_max_dim))
            except Exception:
                pass

        raw.load()
        try:
            im = ImageOps.exif_transpose(raw)
        except Exception:
            im = raw

        if im.mode in ("RGBA", "LA") or (
            im.mode == "P" and "transparency" in im.info
        ):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            gray = Image.alpha_composite(bg, rgba).convert("L")
        elif im.mode != "L":
            gray = im.convert("L")
        else:
            gray = im.copy()

    return gray, int(orig_w), int(orig_h)


def _pil_to_gray(img_pil: Image.Image) -> Image.Image:
    """Convert an in-memory PIL image to grayscale, compositing transparency on white."""
    if img_pil.mode in ("RGBA", "LA") or (
        img_pil.mode == "P" and "transparency" in img_pil.info
    ):
        rgba = img_pil.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("L")
    if img_pil.mode != "L":
        return img_pil.convert("L")
    return img_pil


# ---------------------------------------------------------------------------
# Eval Overlap Index (Slug Denylist + dHash Bank across suite31_hw & NorthStar)
# ---------------------------------------------------------------------------

def collect_eval_image_paths(
    *,
    suite31_manifest: Optional[Path] = DEFAULT_SUITE31_MANIFEST,
    northstar_manifests: Sequence[Path] = DEFAULT_NORTHSTAR_MANIFESTS,
) -> List[Tuple[str, Path]]:
    """Collect all existing eval image paths from suite31_hw and NorthStar manifests."""
    items: List[Tuple[str, Path]] = []
    seen_paths: Set[str] = set()

    if suite31_manifest and Path(suite31_manifest).is_file():
        s31_path = Path(suite31_manifest)
        s31_dir = s31_path.parent
        data = json.loads(s31_path.read_text(encoding="utf-8"))
        for piece in data.get("pieces", []):
            slug = str(piece.get("slug", "")).strip()
            for variant in ("clean", "photo"):
                entry = piece.get(variant)
                if isinstance(entry, dict) and entry.get("file"):
                    fp = (s31_dir / entry["file"]).resolve()
                    key = str(fp).lower()
                    if fp.is_file() and key not in seen_paths:
                        seen_paths.add(key)
                        items.append((f"suite31:{slug}:{variant}", fp))

    for ns_manifest in northstar_manifests:
        ns_path = Path(ns_manifest)
        if not ns_path.is_file():
            continue
        ns_dir = ns_path.parent
        data = json.loads(ns_path.read_text(encoding="utf-8"))
        for page in data.get("pages", []):
            pid = str(page.get("page_id", "")).strip()
            raw_img = page.get("image_path") or page.get("image") or ""
            if not raw_img:
                continue
            fp = Path(raw_img)
            if not fp.is_absolute():
                fp = ns_dir / fp
            fp = fp.resolve()
            key = str(fp).lower()
            if fp.is_file() and key not in seen_paths:
                seen_paths.add(key)
                items.append((f"northstar:{ns_dir.name}:{pid}", fp))

    return items


class EvalOverlapIndex:
    """Strict zero-eval-overlap guard combining slug denylist and dHash bank."""

    def __init__(
        self,
        guards: Sequence[Tuple[str, fh.EvalLeakageGuard]],
        eval_hashes: np.ndarray,
        eval_labels: List[str],
        *,
        min_hamming_dist: int = 7,
    ) -> None:
        self.guards = list(guards)
        self.eval_hashes = np.asarray(eval_hashes, dtype=np.uint64)
        self.eval_labels = list(eval_labels)
        # Strict requirement: Hamming distance > 6  <=>  distance >= 7
        self.min_hamming_dist = int(min_hamming_dist)

    @classmethod
    def build(
        cls,
        *,
        suite31_manifest: Optional[Path] = DEFAULT_SUITE31_MANIFEST,
        gate20_exclusion: Optional[Path] = DEFAULT_GATE20_EXCLUSION,
        northstar_manifests: Sequence[Path] = DEFAULT_NORTHSTAR_MANIFESTS,
        workers: int = 6,
        min_hamming_dist: int = 7,
    ) -> "EvalOverlapIndex":
        guards: List[Tuple[str, fh.EvalLeakageGuard]] = []
        for ns_path in northstar_manifests:
            if Path(ns_path).is_file():
                guards.append(
                    (
                        Path(ns_path).parent.name,
                        fh.EvalLeakageGuard.from_files(
                            suite31_manifest=suite31_manifest,
                            gate20_exclusion=gate20_exclusion,
                            northstar_manifest=ns_path,
                        ),
                    )
                )
        if not guards:
            guards.append(
                (
                    "default",
                    fh.EvalLeakageGuard.from_files(
                        suite31_manifest=suite31_manifest,
                        gate20_exclusion=gate20_exclusion,
                        northstar_manifest=None,
                    ),
                )
            )

        eval_items = collect_eval_image_paths(
            suite31_manifest=suite31_manifest,
            northstar_manifests=northstar_manifests,
        )

        def _hash_one(item: Tuple[str, Path]) -> Optional[Tuple[str, int]]:
            label, fp = item
            try:
                gray, _, _ = _open_grayscale_fast(fp, draft_max_dim=512)
                return label, compute_dhash_from_gray(gray)
            except Exception:
                return None

        hashes: List[int] = []
        labels: List[str] = []
        if eval_items:
            if workers <= 1:
                results = [_hash_one(it) for it in eval_items]
            else:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    results = list(ex.map(_hash_one, eval_items))
            for res in results:
                if res is not None:
                    labels.append(res[0])
                    hashes.append(res[1])

        return cls(
            guards=guards,
            eval_hashes=np.array(hashes, dtype=np.uint64),
            eval_labels=labels,
            min_hamming_dist=min_hamming_dist,
        )

    def check(
        self,
        *identifiers: str,
        dhash_int: Optional[int] = None,
    ) -> Tuple[bool, str, int]:
        """Return ``(is_overlap, reason, min_eval_dhash_dist)``."""
        for gname, guard in self.guards:
            leaked, reason = guard.check(*identifiers)
            if leaked:
                return True, f"slug:{gname}:{reason}", -1

        min_dist = 65
        if dhash_int is not None and self.eval_hashes.size > 0:
            min_dist, best_idx = min_hamming_distance_uint64(dhash_int, self.eval_hashes)
            if min_dist < self.min_hamming_dist:
                matched = self.eval_labels[best_idx] if 0 <= best_idx < len(self.eval_labels) else "eval"
                return True, f"dhash(dist={min_dist},match={matched})", min_dist

        return False, "", min_dist


# ---------------------------------------------------------------------------
# Fast Staff-Finding, Barline-Finding & Double-Spread Detection
# ---------------------------------------------------------------------------

def _split_merged_staff_clusters(
    clusters: List[List[int]], d_line: float
) -> List[List[int]]:
    """Recursively split clusters containing 2+ merged staves (from modelfree_slicer)."""
    min_inter_staff_gap = max(1.25 * float(d_line), float(d_line) + 2.0)
    queue: List[List[int]] = list(clusters)
    split_clusters: List[List[int]] = []
    while queue:
        cl = queue.pop(0)
        if len(cl) >= 8 and (cl[-1] - cl[0]) >= 7.0 * d_line:
            cgaps = np.diff(cl)
            lo_idx = 3
            hi_idx = len(cl) - 3
            if hi_idx >= lo_idx:
                cut_rel = int(np.argmax(cgaps[lo_idx - 1 : hi_idx]))
                cut = lo_idx + cut_rel
                if float(cgaps[cut - 1]) > min_inter_staff_gap:
                    left = cl[:cut]
                    right = cl[cut:]
                    if len(left) >= 3 and len(right) >= 3:
                        queue.insert(0, right)
                        queue.insert(0, left)
                        continue
        split_clusters.append(cl)
    return split_clusters


def _detect_line_peaks(
    mask_sub: np.ndarray,
    h: int,
) -> Tuple[List[int], float, str]:
    """Detect horizontal staff-line y-peaks and estimate median line spacing ``d_line``."""
    proj_sub = mask_sub.mean(axis=1).astype(np.float32)
    proj_sm = cv2.GaussianBlur(proj_sub.reshape(-1, 1), (1, 3), 0).ravel()
    nz_sub = proj_sm[proj_sm > 0.015]
    if nz_sub.size < 8:
        return [], 0.0, "no_horizontal_lines"
    p_thr = max(0.045, 0.22 * float(np.percentile(nz_sub, 95)))
    m_dist = max(2, int(round(0.0028 * h)))

    # Vectorized local-maxima candidates
    mid = proj_sm[1:-1]
    is_pk = (mid >= p_thr) & (mid >= proj_sm[:-2]) & (mid >= proj_sm[2:])
    cand_ys = np.flatnonzero(is_pk) + 1
    pks: List[int] = []
    for y_val in cand_ys:
        y = int(y_val)
        if pks and (y - pks[-1]) < m_dist:
            if proj_sm[y] > proj_sm[pks[-1]]:
                pks[-1] = y
        else:
            pks.append(y)

    if len(pks) < 3:
        return pks, 0.0, f"too_few_line_peaks({len(pks)})"
    g_arr = np.diff(pks)
    sg_arr = g_arr[(g_arr >= 2) & (g_arr <= max(16, int(0.03 * h)))]
    if sg_arr.size == 0:
        return pks, 0.0, "no_regular_line_spacing"
    dl = max(2.5, float(np.median(sg_arr)))
    return pks, dl, "ok"


def _detect_double_spread_fast(
    h_mask: np.ndarray,
    gray_u8: np.ndarray,
    aspect: float,
    *,
    min_aspect: float = 1.35,
) -> bool:
    """Fast double-spread gutter check reusing ``h_mask`` (adapted from modelfree_slicer)."""
    if aspect <= min_aspect:
        return False
    h, w = h_mask.shape
    if h < 64 or w < 128:
        return False

    y0, y1 = int(0.08 * h), max(int(0.08 * h) + 16, int(0.92 * h))
    x_lo = max(1, int(round(0.42 * w)))
    x_hi = min(w - 1, int(round(0.58 * w)))
    if x_hi - x_lo < 4:
        return False

    col_h_ink = cv2.GaussianBlur(
        h_mask[y0:y1, :].mean(axis=0).astype(np.float32).reshape(1, -1), (5, 1), 0
    ).ravel()
    outer_l = col_h_ink[int(0.15 * w) : int(0.38 * w)]
    outer_r = col_h_ink[int(0.62 * w) : int(0.85 * w)]
    outer_cols = (
        np.concatenate([outer_l, outer_r])
        if (outer_l.size and outer_r.size)
        else col_h_ink
    )
    outer_h_p75 = float(np.percentile(outer_cols, 75)) if outer_cols.size > 0 else 0.0
    band_h = col_h_ink[x_lo:x_hi]
    min_h_ink = float(band_h.min()) if band_h.size > 0 else 0.0

    # Clear staff-line gap in central gutter
    if outer_h_p75 > 0.015 and min_h_ink <= 0.25 * outer_h_p75:
        return True

    # Dark crease valley check
    roi = gray_u8[y0:y1, :]
    inner = roi[:, int(0.10 * w) : max(int(0.10 * w) + 4, int(0.90 * w))]
    med_paper = float(np.percentile(inner, 75)) if inner.size > 0 else 220.0
    col_mean = cv2.GaussianBlur(
        roi.mean(axis=0).astype(np.float32).reshape(1, -1), (7, 1), 0
    ).ravel()
    band_dark = np.clip(med_paper - col_mean[x_lo:x_hi], 0.0, 255.0)
    if float(band_dark.max()) >= max(24.0, 0.18 * med_paper) and min_h_ink <= 0.45 * max(
        outer_h_p75, 1e-6
    ):
        return True

    return False


def analyze_page_image(
    img_pil: Image.Image,
    *,
    orig_w: Optional[int] = None,
    orig_h: Optional[int] = None,
    work_width: int = 800,
    v_thr: float = 0.0005,
    h_thr: float = 0.0015,
    min_staves: int = 2,
    min_bars: int = 2,
) -> Dict[str, Any]:
    """Run fast CPU Bar-Finding & Manuscript Sanity Gate on a PIL image.

    Returns a JSON-serializable dict with:
      ``passed``, ``fail_reason``, ``is_music``, ``n_staves``, ``n_bars_detected``,
      ``sp_1024``, ``contrast_p50_p5``, ``aspect``, ``is_double_spread``,
      ``dhash``, ``orig_w``, ``orig_h``, ``v_frac``, ``h_frac``, ``h_angle_deg``,
      ``elapsed_ms``.
    """
    t0 = time.perf_counter()
    gray_full = _pil_to_gray(img_pil)
    gw, gh = gray_full.size
    ow = int(orig_w) if orig_w is not None else int(gw)
    oh = int(orig_h) if orig_h is not None else int(gh)
    aspect = round(float(ow) / float(max(1, oh)), 4)

    dhash_int = compute_dhash_from_gray(gray_full)
    dhash_hex = format_dhash(dhash_int)

    if ow < 64 or oh < 64 or gw < 32 or gh < 32:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "passed": False,
            "fail_reason": "image_too_small",
            "is_music": False,
            "n_staves": 0,
            "n_bars_detected": 0,
            "sp_1024": 0.0,
            "contrast_p50_p5": 0.0,
            "aspect": aspect,
            "is_double_spread": False,
            "dhash": dhash_hex,
            "dhash_int": dhash_int,
            "orig_w": ow,
            "orig_h": oh,
            "v_frac": 0.0,
            "h_frac": 0.0,
            "h_angle_deg": 0.0,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    # Single resize to working width (default 800 px)
    if gw > work_width:
        new_w = work_width
        new_h = max(1, int(round(gh * (work_width / float(gw)))))
        gray_work = gray_full.resize((new_w, new_h), Image.Resampling.BILINEAR)
    else:
        gray_work = gray_full
        new_w, new_h = gw, gh

    arr_u8 = np.asarray(gray_work, dtype=np.uint8)
    arr_f32 = arr_u8.astype(np.float32)
    h, w = arr_u8.shape

    # Contrast & neg-control percentiles on 2x2 strided grid (fast, <0.5 ms)
    sub_u8 = arr_u8[::2, ::2] if (h >= 64 and w >= 64) else arr_u8
    p5, p50, p85 = [float(x) for x in np.percentile(sub_u8, [5, 50, 85])]
    contrast_p50_p5 = round(p50 - p5, 2)

    # 1. Non-music gate (adapted from neg_control_gate.py)
    ink_thr = min(p85 - 30.0, 0.80 * p85)
    ink = arr_f32 < ink_thr
    v_min_run = max(3, int(0.004 * h))
    h_min_run = max(16, int(0.04 * w))

    v_frac = ncg._run_fraction(ink, v_min_run, axis=0)
    h_frac = ncg._run_fraction(ink, h_min_run, axis=1)
    h_angle_deg = 0.0

    if h_frac < h_thr:
        fill_val = int(round(max(0.0, min(255.0, p85))))
        for angle in (-9.0, -6.0, -3.0, 3.0, 6.0, 9.0):
            rot_im = gray_work.rotate(
                angle,
                resample=Image.Resampling.BILINEAR,
                fillcolor=fill_val,
            )
            rot_ink = np.asarray(rot_im, dtype=np.float32) < ink_thr
            cand = ncg._run_fraction(rot_ink, h_min_run, axis=1)
            if cand > h_frac:
                h_frac = cand
                h_angle_deg = angle

    low_v = v_frac < v_thr
    low_h = h_frac < h_thr
    is_music = not (low_v or low_h)

    if not is_music:
        if low_v and low_h:
            neg_reason = "non_music:low_v_and_h_frac"
        elif low_v:
            neg_reason = "non_music:low_v_frac"
        else:
            neg_reason = "non_music:low_h_frac"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "passed": False,
            "fail_reason": neg_reason,
            "is_music": False,
            "n_staves": 0,
            "n_bars_detected": 0,
            "sp_1024": 0.0,
            "contrast_p50_p5": contrast_p50_p5,
            "aspect": aspect,
            "is_double_spread": False,
            "dhash": dhash_hex,
            "dhash_int": dhash_int,
            "orig_w": ow,
            "orig_h": oh,
            "v_frac": round(v_frac, 6),
            "h_frac": round(h_frac, 6),
            "h_angle_deg": h_angle_deg,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    # Rotate working image if skew was detected by the neg-control rotation pass
    if abs(h_angle_deg) > 0.1:
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), h_angle_deg, 1.0)
        arr_u8 = cv2.warpAffine(
            arr_u8,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=float(p85),
        )
        arr_f32 = arr_u8.astype(np.float32)

    # 2. Horizontal staff-line & vertical barline morphology (adapted from modelfree_slicer)
    k_bg_y = max(11, int(round(h * 0.020)) | 1)
    bg_y = cv2.GaussianBlur(arr_f32, (1, k_bg_y), 0)
    diff_h = np.clip(bg_y - arr_f32, 0.0, 255.0)

    k_bg_x = max(11, int(round(w * 0.025)) | 1)
    bg_x = cv2.GaussianBlur(arr_f32, (k_bg_x, 1), 0)
    diff_v = np.clip(bg_x - arr_f32, 0.0, 255.0)

    pos_h = diff_h[diff_h > 4.0]
    pos_v = diff_v[diff_v > 4.0]
    if pos_h.size < 80 or pos_v.size < 80:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "passed": False,
            "fail_reason": "no_ink_contrast",
            "is_music": True,
            "n_staves": 0,
            "n_bars_detected": 0,
            "sp_1024": 0.0,
            "contrast_p50_p5": contrast_p50_p5,
            "aspect": aspect,
            "is_double_spread": False,
            "dhash": dhash_hex,
            "dhash_int": dhash_int,
            "orig_w": ow,
            "orig_h": oh,
            "v_frac": round(v_frac, 6),
            "h_frac": round(h_frac, 6),
            "h_angle_deg": h_angle_deg,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    p85_h = float(np.percentile(pos_h[::4] if pos_h.size > 4096 else pos_h, 85))
    p85_v = float(np.percentile(pos_v[::4] if pos_v.size > 4096 else pos_v, 85))
    thr_line = max(7.0, min(26.0, 0.28 * p85_h))
    thr_vert = max(7.0, min(28.0, 0.30 * p85_v))

    ink_line = (diff_h > thr_line).astype(np.uint8)
    ink_vert = (diff_v > thr_vert).astype(np.uint8)

    bx = max(3, int(0.02 * w))
    by = max(3, int(0.02 * h))
    for mat in (ink_line, ink_vert):
        mat[:by, :] = 0
        mat[h - by :, :] = 0
        mat[:, :bx] = 0
        mat[:, w - bx :] = 0

    min_h_run = max(10, int(round(0.015 * w)))
    h_kernel = np.ones((1, min_h_run), dtype=np.uint8)
    h_mask = cv2.morphologyEx(ink_line, cv2.MORPH_OPEN, h_kernel) > 0

    is_double_spread = _detect_double_spread_fast(h_mask, arr_u8, aspect)

    # Detect staff line peaks (full width -> central 50% strip -> left/right halves)
    peaks, d_line, pk_reason = _detect_line_peaks(h_mask, h)
    if pk_reason != "ok":
        cx0, cx1 = int(0.25 * w), max(int(0.25 * w) + 1, int(0.75 * w))
        peaks, d_line, pk_reason = _detect_line_peaks(h_mask[:, cx0:cx1], h)
    if pk_reason != "ok":
        # Left/right half fallback for double spreads or curved pages
        for sx0, sx1 in ((int(0.08 * w), int(0.46 * w)), (int(0.54 * w), int(0.92 * w))):
            if sx1 > sx0 + 16:
                peaks, d_line, pk_reason = _detect_line_peaks(h_mask[:, sx0:sx1], h)
                if pk_reason == "ok":
                    break

    staves: List[Dict[str, Any]] = []
    if pk_reason == "ok" and d_line > 0.0:
        max_intra_gap = max(d_line * 1.9, d_line + 3.5)
        clusters: List[List[int]] = [[peaks[0]]]
        for p in peaks[1:]:
            if (p - clusters[-1][-1]) <= max_intra_gap:
                clusters[-1].append(p)
            else:
                clusters.append([p])

        split_clusters = _split_merged_staff_clusters(clusters, d_line)
        for cl in split_clusters:
            if len(cl) < 3:
                continue
            y_top = cl[0]
            y_bot = cl[-1]
            sh_px = y_bot - y_top
            if sh_px < 1.8 * d_line or sh_px > 8.5 * d_line:
                continue
            band = h_mask[max(0, y_top - 2) : min(h, y_bot + 3), :]
            col_has = band.any(axis=0)
            xs = np.flatnonzero(col_has)
            if xs.size == 0:
                continue
            x_left = int(xs[0])
            x_right = int(xs[-1])
            span_frac = float(x_right - x_left + 1) / float(w)
            cov_frac = float(col_has.sum()) / float(w)
            if span_frac < 0.22 or cov_frac < 0.12:
                continue
            staves.append(
                {
                    "y_top": int(y_top),
                    "y_bot": int(y_bot),
                    "h": int(sh_px),
                    "x_left": x_left,
                    "x_right": x_right,
                }
            )

    n_staves = len(staves)
    sp_1024 = round(float(d_line) * (1024.0 / float(w)), 2) if d_line > 0.0 else 0.0

    # 3. Vertical barline detection spanning staff heights
    n_bars_detected = 0
    if staves:
        # 3x5 dilation tolerates slight handwritten barline slant (~±8-10 deg)
        v_dil = cv2.dilate(ink_vert, np.ones((3, 5), dtype=np.uint8), iterations=1) > 0
        max_grp_gap = max(10, int(round(0.015 * w)))
        max_grp_width = max(14, int(round(0.018 * w)))

        for s in staves:
            yt = s["y_top"]
            yb = s["y_bot"]
            if yb <= yt:
                continue
            sb = v_dil[yt : yb + 1, :]
            col_fill = sb.mean(axis=0)
            span = max(1, s["x_right"] - s["x_left"])
            xl_b = s["x_left"] + int(0.06 * span)
            xr_b = s["x_right"] - int(0.01 * span)
            if xr_b <= xl_b:
                continue
            xs_raw = np.flatnonzero(col_fill[xl_b:xr_b] >= 0.72) + xl_b
            if xs_raw.size == 0:
                continue
            # Group contiguous columns into barline candidates
            grp_start = int(xs_raw[0])
            grp_prev = grp_start
            for x_val in xs_raw[1:]:
                xi = int(x_val)
                if xi - grp_prev <= max_grp_gap:
                    grp_prev = xi
                else:
                    if (grp_prev - grp_start + 1) <= max_grp_width:
                        n_bars_detected += 1
                    grp_start = xi
                    grp_prev = xi
            if (grp_prev - grp_start + 1) <= max_grp_width:
                n_bars_detected += 1

    # Verdict
    if n_staves < min_staves:
        passed = False
        fail_reason = f"too_few_staves({n_staves})"
    elif n_bars_detected < min_bars:
        passed = False
        fail_reason = f"too_few_bars({n_bars_detected})"
    else:
        passed = True
        fail_reason = "ok"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "passed": passed,
        "fail_reason": fail_reason,
        "is_music": True,
        "n_staves": n_staves,
        "n_bars_detected": n_bars_detected,
        "sp_1024": sp_1024,
        "contrast_p50_p5": contrast_p50_p5,
        "aspect": aspect,
        "is_double_spread": bool(is_double_spread),
        "dhash": dhash_hex,
        "dhash_int": dhash_int,
        "orig_w": ow,
        "orig_h": oh,
        "v_frac": round(v_frac, 6),
        "h_frac": round(h_frac, 6),
        "h_angle_deg": h_angle_deg,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def analyze_page_file(
    img_path: Path,
    *,
    work_width: int = 800,
    v_thr: float = 0.0005,
    h_thr: float = 0.0015,
    min_staves: int = 2,
    min_bars: int = 2,
) -> Dict[str, Any]:
    """Load an image file from disk and run ``analyze_page_image`` safely."""
    t0 = time.perf_counter()
    try:
        gray, orig_w, orig_h = _open_grayscale_fast(
            img_path, draft_max_dim=max(1024, work_width)
        )
        res = analyze_page_image(
            gray,
            orig_w=orig_w,
            orig_h=orig_h,
            work_width=work_width,
            v_thr=v_thr,
            h_thr=h_thr,
            min_staves=min_staves,
            min_bars=min_bars,
        )
        res["path"] = str(img_path)
        res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return res
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "path": str(img_path),
            "passed": False,
            "fail_reason": f"load_error:{type(exc).__name__}",
            "is_music": False,
            "n_staves": 0,
            "n_bars_detected": 0,
            "sp_1024": 0.0,
            "contrast_p50_p5": 0.0,
            "aspect": 0.0,
            "is_double_spread": False,
            "dhash": "",
            "dhash_int": None,
            "orig_w": 0,
            "orig_h": 0,
            "v_frac": 0.0,
            "h_frac": 0.0,
            "h_angle_deg": 0.0,
            "elapsed_ms": round(elapsed_ms, 2),
        }


# ---------------------------------------------------------------------------
# Corpus Discovery, Dedup, Resume & CLI Indexing
# ---------------------------------------------------------------------------

def discover_image_files(dirs: Sequence[Path]) -> List[Tuple[str, Path]]:
    """Deterministically discover all image files under ``dirs`` with source tag."""
    found: List[Tuple[str, Path]] = []
    seen_real: Set[str] = set()
    for d in dirs:
        root = Path(d)
        if not root.exists():
            continue
        source_tag = root.name
        if root.is_file():
            if root.suffix.lower() in IMAGE_EXTS:
                key = str(root.resolve()).lower()
                if key not in seen_real:
                    seen_real.add(key)
                    found.append((root.parent.name, root.resolve()))
            continue
        paths = sorted(
            (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=lambda p: str(p).lower(),
        )
        for p in paths:
            rp = p.resolve()
            key = str(rp).lower()
            if key not in seen_real:
                seen_real.add(key)
                found.append((source_tag, rp))
    return found


def _norm_path_key(p: str) -> str:
    return str(Path(p).resolve()).lower()


def run_indexer(
    dirs: Sequence[Path],
    out_path: Path,
    *,
    workers: int = 6,
    resume: bool = False,
    min_staves: int = 2,
    min_bars: int = 2,
    dedup_max_hamming: int = 4,
    eval_min_hamming: int = 7,
    work_width: int = 800,
    suite31_manifest: Optional[Path] = DEFAULT_SUITE31_MANIFEST,
    gate20_exclusion: Optional[Path] = DEFAULT_GATE20_EXCLUSION,
    northstar_manifests: Sequence[Path] = DEFAULT_NORTHSTAR_MANIFESTS,
    eval_index: Optional[EvalOverlapIndex] = None,
) -> Dict[str, Any]:
    """Scan ``dirs``, filter through bar-finding sanity gate + eval guard + dHash dedup.

    Writes verified passing records to ``out_path`` (JSONL) and tracks all scanned
    paths in ``<out_path>.scanned.jsonl`` so ``--resume`` skips already-evaluated files.
    """
    t_start = time.perf_counter()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scanned_path = out_path.with_name(out_path.name + ".scanned.jsonl")

    if eval_index is None:
        eval_index = EvalOverlapIndex.build(
            suite31_manifest=suite31_manifest,
            gate20_exclusion=gate20_exclusion,
            northstar_manifests=northstar_manifests,
            workers=workers,
            min_hamming_dist=eval_min_hamming,
        )

    already_scanned: Set[str] = set()
    kept_hashes_list: List[int] = []
    kept_count_existing = 0

    if resume:
        if out_path.is_file():
            with out_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    p = rec.get("path")
                    if p:
                        already_scanned.add(_norm_path_key(p))
                    dh = rec.get("dhash")
                    if dh:
                        kept_hashes_list.append(parse_dhash(dh))
                    kept_count_existing += 1
        if scanned_path.is_file():
            with scanned_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        p = rec.get("path")
                        if p:
                            already_scanned.add(_norm_path_key(p))
                    except Exception:
                        continue
    else:
        # Fresh run: truncate outputs
        out_path.write_text("", encoding="utf-8")
        scanned_path.write_text("", encoding="utf-8")

    discovered = discover_image_files(dirs)
    pending = [
        (src, fp)
        for src, fp in discovered
        if _norm_path_key(str(fp)) not in already_scanned
    ]

    stats: Dict[str, Any] = {
        "discovered": len(discovered),
        "skipped_resume": len(discovered) - len(pending),
        "processed": 0,
        "passed": 0,
        "kept_existing": kept_count_existing,
        "failed_load": 0,
        "failed_non_music": 0,
        "failed_staves": 0,
        "failed_bars": 0,
        "failed_eval_overlap": 0,
        "failed_duplicate": 0,
        "double_spreads_passed": 0,
        "eval_bank_size": int(eval_index.eval_hashes.size),
    }

    if not pending:
        stats["total_verified"] = kept_count_existing
        stats["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        return stats

    # Maintain chunked numpy array of kept hashes for fast vectorized dedup
    kept_hashes_arr = np.array(kept_hashes_list, dtype=np.uint64)
    new_hashes_buf: List[int] = []

    def _worker(item: Tuple[str, Path]) -> Tuple[str, Dict[str, Any]]:
        src, fp = item
        res = analyze_page_file(
            fp,
            work_width=work_width,
            min_staves=min_staves,
            min_bars=min_bars,
        )
        return src, res

    # Process in deterministic order (executor.map preserves input order!)
    with (
        out_path.open("a", encoding="utf-8") as out_f,
        scanned_path.open("a", encoding="utf-8") as scan_f,
    ):
        if workers <= 1:
            results_iter: Iterable[Tuple[str, Dict[str, Any]]] = (
                _worker(it) for it in pending
            )
            exec_ctx = None
        else:
            exec_ctx = ThreadPoolExecutor(max_workers=workers)
            results_iter = exec_ctx.map(_worker, pending)

        try:
            for src, res in results_iter:
                stats["processed"] += 1
                fp_str = res["path"]
                fp = Path(fp_str)
                dhash_int = res.pop("dhash_int", None)

                final_pass = bool(res["passed"])
                final_reason = str(res["fail_reason"])

                if not final_pass:
                    if final_reason.startswith("load_error"):
                        stats["failed_load"] += 1
                    elif final_reason.startswith("non_music") or final_reason in (
                        "image_too_small",
                        "no_ink_contrast",
                    ):
                        stats["failed_non_music"] += 1
                    elif final_reason.startswith("too_few_staves"):
                        stats["failed_staves"] += 1
                    elif final_reason.startswith("too_few_bars"):
                        stats["failed_bars"] += 1
                else:
                    # 1. Strict 0-eval-overlap check (slug + dHash > 6)
                    leaked, leak_reason, min_eval_dist = eval_index.check(
                        fp.stem,
                        fp.parent.name,
                        fp_str,
                        dhash_int=dhash_int,
                    )
                    res["eval_min_dhash_dist"] = int(min_eval_dist)
                    if leaked:
                        final_pass = False
                        final_reason = f"eval_overlap:{leak_reason}"
                        stats["failed_eval_overlap"] += 1
                    elif dhash_int is not None:
                        # 2. Exact & near-duplicate dedup across corpus
                        is_dup = False
                        if kept_hashes_arr.size > 0:
                            d_arr, _ = min_hamming_distance_uint64(dhash_int, kept_hashes_arr)
                            if d_arr <= dedup_max_hamming:
                                is_dup = True
                        if not is_dup and new_hashes_buf:
                            for prev_h in new_hashes_buf:
                                if dhash_hamming_distance(dhash_int, prev_h) <= dedup_max_hamming:
                                    is_dup = True
                                    break
                        if is_dup:
                            final_pass = False
                            final_reason = "duplicate_dhash"
                            stats["failed_duplicate"] += 1
                        else:
                            new_hashes_buf.append(dhash_int)
                            if len(new_hashes_buf) >= 256:
                                kept_hashes_arr = (
                                    np.concatenate(
                                        [kept_hashes_arr, np.array(new_hashes_buf, dtype=np.uint64)]
                                    )
                                    if kept_hashes_arr.size > 0
                                    else np.array(new_hashes_buf, dtype=np.uint64)
                                )
                                new_hashes_buf.clear()

                res["source"] = src
                res["passed"] = final_pass
                res["fail_reason"] = final_reason

                scan_f.write(
                    json.dumps(
                        {
                            "path": fp_str,
                            "passed": final_pass,
                            "fail_reason": final_reason,
                            "dhash": res.get("dhash", ""),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                if final_pass:
                    stats["passed"] += 1
                    if res.get("is_double_spread"):
                        stats["double_spreads_passed"] += 1
                    out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
        finally:
            if exec_ctx is not None:
                exec_ctx.shutdown(wait=True)

    stats["total_verified"] = kept_count_existing + stats["passed"]
    stats["elapsed_s"] = round(time.perf_counter() - t_start, 2)
    stats["ms_per_page_wall"] = (
        round((stats["elapsed_s"] * 1000.0) / max(1, stats["processed"]), 2)
        if stats["processed"] > 0
        else 0.0
    )
    return stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fast CPU Bar-Finding Sanity Gate & Unified HW Corpus Indexer."
    )
    parser.add_argument(
        "--dirs",
        nargs="+",
        required=True,
        help="One or more directories (or image files) to scan recursively.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help=f"Output verified JSONL index path (default: {DEFAULT_OUT_PATH}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of CPU worker threads (default: 6).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip paths already recorded in --out / --out.scanned.jsonl and append new verified records.",
    )
    parser.add_argument(
        "--min-staves",
        type=int,
        default=2,
        help="Minimum detected staves required to pass (default: 2).",
    )
    parser.add_argument(
        "--min-bars",
        type=int,
        default=2,
        help="Minimum detected vertical barline candidates required to pass (default: 2).",
    )
    parser.add_argument(
        "--dedup-max-hamming",
        type=int,
        default=4,
        help="Maximum 64-bit dHash Hamming distance treated as duplicate (default: 4).",
    )
    parser.add_argument(
        "--eval-min-hamming",
        type=int,
        default=7,
        help="Minimum 64-bit dHash Hamming distance required from eval images (default: 7, i.e. > 6).",
    )
    parser.add_argument(
        "--work-width",
        type=int,
        default=800,
        help="Working grayscale width for fast CPU morphology (default: 800).",
    )
    args = parser.parse_args(argv)

    stats = run_indexer(
        dirs=[Path(d) for d in args.dirs],
        out_path=args.out,
        workers=args.workers,
        resume=args.resume,
        min_staves=args.min_staves,
        min_bars=args.min_bars,
        dedup_max_hamming=args.dedup_max_hamming,
        eval_min_hamming=args.eval_min_hamming,
        work_width=args.work_width,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

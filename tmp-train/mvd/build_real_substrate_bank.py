#!/usr/bin/env python3
"""EXP-U02: Offline Real-Substrate Transplanting Bank Builder + Beer-Lambert Blender.

Extracts pure, notation-free real archival paper substrates (B_real) from verified
commercial-allowlist (PDM-1.0 / CC0-1.0 ONLY) handwritten manuscript pages across
18c/19c/20c-21c eras (VARIANCE.md era-balanced: <=18c <= 40%, 19c >= 25%, 20c_21c >= 35%).

Algorithm:
  1. Resize source page to max_dim <= 2000 (Lanczos).
  2. 31x31 Gaussian high-pass local-background filter to detect foreground ink
     (diff = bg - gray > threshold), leaving faint verso-ghosting, foxing, yellowing,
     and binding shadows intact.
  3. Morphological closing + dilation (dilate_px=3) + cv2.inpaint(INPAINT_TELEA)
     to remove all readable foreground notes/staves.
  4. Quality gate: reject dark covers (mean_paper_luma < 120), heavy ink/inverted
     microfilms (ink_mask_frac > 0.45), or residual foreground ink > 0.015 (1.5%).
  5. Save JPEG (q=92, max_dim=2000) atomically (*.tmp.jpg -> os.replace) + full legal
     provenance in manifest.jsonl.

Also exports `blend_ink_on_real_substrate(clean_ink_rgb, real_substrate_rgb, ...)`
implementing physical Beer-Lambert multiplicative blending:
    I_syn = clip(B_real * ((1 - alpha) + alpha * T_ink ** gamma), 0, 255)
with automatic ink-SNR floor enforcement (>= 3.5).

CPU-only. ZERO GPU usage. ZERO writes to C:.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import pathlib
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

V03_BLOCKLIST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json")

QUARANTINE_SUBSTRINGS = (
    "gallica",
    "bnf.fr",
    "debussy",
    "cvc-muscima",
    "corpus10x-nc",
    "openewld",
    "doremi",
    "cc-by-nc",
    "cc-by-3.0",
    "non-commercial",
    "noncommercial",
    "quarantine",
    "mozart-k458",
)


def _normalize_license_pdm_cc0(raw_lic: Any) -> Optional[str]:
    """Return canonical SPDX 'PDM-1.0' or 'CC0-1.0' ONLY; None for anything else."""
    s = str(raw_lic or "").strip().lower()
    if not s or any(bad in s for bad in ("nc", "3.0", "by-sa", "by 4", "by-4", "all rights", "unknown")):
        return None
    if s.startswith("pdm") or "public domain" in s:
        return "PDM-1.0"
    if s.startswith("cc0"):
        return "CC0-1.0"
    return None


def _load_v03_blocklist() -> Tuple[Set[str], Set[str]]:
    work_ids: Set[str] = set()
    shas: Set[str] = set()
    if V03_BLOCKLIST.is_file():
        d = json.loads(V03_BLOCKLIST.read_text(encoding="utf-8"))
        for w in d.get("work_ids") or []:
            s = str(w).strip().lower()
            if len(s) >= 6:
                work_ids.add(s)
        for k in ("source_sha256s", "image_sha256s", "gt_sha256s"):
            for h in d.get(k) or []:
                shas.add(str(h).strip().lower())
    return work_ids, shas


def _infer_year_era(raw: Dict[str, Any], default_era: str) -> str:
    era_s = str(raw.get("era") or "").strip().lower()
    if era_s in ("<=18c", "19c", "20c_21c"):
        return era_s
    if any(k in era_s for k in ("20c", "21c", "modern", "folk", "jazz", "stage", "contemporary")):
        return "20c_21c"
    for field in ("year", "date", "composer_death_year"):
        val = str(raw.get(field) or "")
        m = re.search(r"(1[5-9]\d\d|20[0-2]\d)", val)
        if m:
            yr = int(m.group(1))
            if yr <= 1800:
                return "<=18c"
            if yr <= 1900:
                return "19c"
            return "20c_21c"
    return default_era


def extract_real_substrate(
    img_rgb: np.ndarray,
    *,
    max_dim: int = 2000,
    hp_kernel: int = 31,
    ink_diff_thresh: float = 15.0,
    dilate_px: int = 3,
    inpaint_radius: int = 5,
    max_ink_mask_frac: float = 0.45,
    max_residual_ink_frac: float = 0.015,
    min_paper_luma: float = 120.0,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Extract a notation-free real archival substrate B_real from an RGB manuscript page.

    Returns (substrate_rgb_or_None, metrics_dict).
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        return None, {"ok": False, "error": "not_rgb"}
    h, w = img_rgb.shape[:2]
    if min(h, w) < 256:
        return None, {"ok": False, "error": "too_small"}

    if max(h, w) > max_dim:
        sc = max_dim / float(max(h, w))
        new_w = max(1, int(round(w * sc)))
        new_h = max(1, int(round(h * sc)))
        img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = img_rgb.shape[:2]

    k = hp_kernel if hp_kernel % 2 == 1 else hp_kernel + 1
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    diff = bg - gray  # positive = darker than local background (ink)

    # Adaptive foreground ink threshold: catches stafflines & noteheads while sparing faint verso ghosting
    pos_vals = diff[diff > 3.0]
    if pos_vals.size > 100:
        mad_est = float(np.percentile(pos_vals, 55))
        thr = float(np.clip(max(ink_diff_thresh, mad_est * 1.15), 14.0, 26.0))
    else:
        thr = float(ink_diff_thresh)

    raw_mask = (diff > thr).astype(np.uint8) * 255

    # Morphological closing (fills small hollow noteheads / double bars) + dilation (covers ink halos)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, close_k)
    if dilate_px > 0:
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, dil_k, iterations=1)

    ink_mask_frac = float(np.mean(mask > 0))
    if ink_mask_frac > max_ink_mask_frac:
        return None, {"ok": False, "error": f"ink_mask_frac_gt_{max_ink_mask_frac:.2f}", "ink_mask_frac": round(ink_mask_frac, 4)}

    paper_pixels = gray[mask == 0]
    mean_paper_luma = float(np.mean(paper_pixels)) if paper_pixels.size > 0 else 0.0
    if mean_paper_luma < min_paper_luma:
        return None, {"ok": False, "error": "dark_non_paper", "mean_paper_luma": round(mean_paper_luma, 1)}

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    sub_bgr = cv2.inpaint(img_bgr, mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)
    sub_rgb = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2RGB)

    # Second-pass residual foreground ink check on extracted substrate
    sub_gray = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sub_bg = cv2.GaussianBlur(sub_gray, (k, k), 0)
    sub_diff = sub_bg - sub_gray
    residual_ink_frac = float(np.mean(sub_diff > 18.0))

    # If slight residual ink remains (<= 0.04), run one gentle cleanup inpaint pass
    if max_residual_ink_frac < residual_ink_frac <= 0.045:
        mask2 = (sub_diff > 16.0).astype(np.uint8) * 255
        dil_k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask2 = cv2.dilate(mask2, dil_k2, iterations=1)
        sub_bgr = cv2.inpaint(sub_bgr, mask2, inpaintRadius=max(3, inpaint_radius - 1), flags=cv2.INPAINT_TELEA)
        sub_rgb = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2RGB)
        sub_gray = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        sub_bg = cv2.GaussianBlur(sub_gray, (k, k), 0)
        residual_ink_frac = float(np.mean((sub_bg - sub_gray) > 18.0))

    if residual_ink_frac > max_residual_ink_frac:
        return None, {
            "ok": False,
            "error": "residual_ink_too_high",
            "residual_ink_frac": round(residual_ink_frac, 5),
            "ink_mask_frac": round(ink_mask_frac, 4),
        }

    return sub_rgb, {
        "ok": True,
        "width": int(w),
        "height": int(h),
        "ink_mask_frac": round(ink_mask_frac, 4),
        "residual_ink_frac": round(residual_ink_frac, 5),
        "mean_paper_luma": round(mean_paper_luma, 1),
        "extraction_mode": "telea_inpaint",
        "inpainted": True,
    }


def _largest_rect_in_binary_grid(valid: np.ndarray) -> Tuple[int, int, int, int]:
    """Return (y0, x0, y1, x1) of the maximum-area all-True rectangle in a 2D bool grid."""
    gh, gw = valid.shape
    heights = [0] * gw
    best_area = 0
    best_box = (0, 0, 0, 0)
    for y in range(gh):
        row = valid[y]
        for x in range(gw):
            heights[x] = heights[x] + 1 if row[x] else 0
        # Standard O(gw) monotonic stack for largest rectangle in histogram
        stack: List[Tuple[int, int]] = []  # (start_x, height)
        for x in range(gw + 1):
            cur_h = heights[x] if x < gw else 0
            start = x
            while stack and stack[-1][1] > cur_h:
                sx, sh = stack.pop()
                area = sh * (x - sx)
                if area > best_area:
                    best_area = area
                    best_box = (y - sh + 1, sx, y + 1, x)
                start = sx
            if cur_h > 0 and (not stack or stack[-1][1] < cur_h):
                stack.append((start, cur_h))
    return best_box


def extract_blank_margin_substrate(
    img_rgb: np.ndarray,
    *,
    max_dim: int = 2000,
    hp_kernel: int = 31,
    ink_diff_thresh: float = 15.0,
    dilate_px: int = 4,
    min_margin_dim: int = 256,
    max_aspect: float = 4.0,
    max_residual_ink_frac: float = 0.015,
    min_paper_luma: float = 120.0,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Extract a genuinely ink-free archival paper patch (blank verso or clean margin).

    Unlike `extract_real_substrate`, this NEVER runs TELEA inpainting — eliminating all
    blurred inpaint ribbons by cropping only the largest contiguous ink-free, non-dark
    paper rectangle on the page.
    """
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        return None, {"ok": False, "error": "not_rgb"}
    h, w = img_rgb.shape[:2]
    if min(h, w) < min_margin_dim:
        return None, {"ok": False, "error": "too_small"}

    if max(h, w) > max_dim:
        sc = max_dim / float(max(h, w))
        new_w = max(1, int(round(w * sc)))
        new_h = max(1, int(round(h * sc)))
        img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = img_rgb.shape[:2]

    k = hp_kernel if hp_kernel % 2 == 1 else hp_kernel + 1
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    diff = bg - gray

    raw_ink = (diff > float(ink_diff_thresh)).astype(np.uint8) * 255
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ink_mask = cv2.morphologyEx(raw_ink, cv2.MORPH_CLOSE, close_k)
    if dilate_px > 0:
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        ink_mask = cv2.dilate(ink_mask, dil_k, iterations=1)

    # Valid paper = no ink AND brighter than dark scan/desk border threshold
    valid_px = (ink_mask == 0) & (gray >= float(min_paper_luma))

    # Downsample to an 8px block grid requiring 100% valid pixels in each block,
    # then erode 1 cell (8px safety buffer from any ink or desk edge).
    cell = 8
    gh, gw = h // cell, w // cell
    if gh < 4 or gw < 4:
        return None, {"ok": False, "error": "too_small"}
    trimmed = valid_px[: gh * cell, : gw * cell]
    grid = trimmed.reshape(gh, cell, gw, cell).all(axis=(1, 3))
    erode_k = np.ones((3, 3), dtype=np.uint8)
    grid_safe = cv2.erode(grid.astype(np.uint8), erode_k, iterations=1) > 0

    gy0, gx0, gy1, gx1 = _largest_rect_in_binary_grid(grid_safe)
    y0, x0, y1, x1 = gy0 * cell, gx0 * cell, gy1 * cell, gx1 * cell
    rh, rw = y1 - y0, x1 - x0
    if min(rh, rw) < min_margin_dim:
        return None, {
            "ok": False,
            "error": "no_blank_margin_found",
            "best_margin_h": int(rh),
            "best_margin_w": int(rw),
        }

    # Clamp extreme strip aspect ratio by center-cropping the long axis
    if max_aspect > 1.0:
        if rw > int(round(rh * max_aspect)):
            target_w = int(round(rh * max_aspect))
            dx = (rw - target_w) // 2
            x0 += dx
            x1 = x0 + target_w
            rw = target_w
        elif rh > int(round(rw * max_aspect)):
            target_h = int(round(rw * max_aspect))
            dy = (rh - target_h) // 2
            y0 += dy
            y1 = y0 + target_h
            rh = target_h

    crop_rgb = np.ascontiguousarray(img_rgb[y0:y1, x0:x1])
    crop_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean_paper_luma = float(np.mean(crop_gray))
    if mean_paper_luma < min_paper_luma:
        return None, {"ok": False, "error": "dark_non_paper", "mean_paper_luma": round(mean_paper_luma, 1)}

    crop_bg = cv2.GaussianBlur(crop_gray, (k, k), 0)
    residual_ink_frac = float(np.mean((crop_bg - crop_gray) > 18.0))
    if residual_ink_frac > max_residual_ink_frac:
        return None, {
            "ok": False,
            "error": "residual_ink_too_high",
            "residual_ink_frac": round(residual_ink_frac, 5),
        }

    return crop_rgb, {
        "ok": True,
        "width": int(rw),
        "height": int(rh),
        "ink_mask_frac": 0.0,
        "residual_ink_frac": round(residual_ink_frac, 5),
        "mean_paper_luma": round(mean_paper_luma, 1),
        "extraction_mode": "blank_margin",
        "inpainted": False,
        "crop_box": [int(x0), int(y0), int(x1), int(y1)],
    }


def _rng_randrange(rng: Any, stop: int) -> int:
    """Draw uniform int in [0, stop) from either Python random.Random or numpy Generator."""
    if stop <= 1:
        return 0
    if hasattr(rng, "randrange"):
        return int(rng.randrange(stop))
    if hasattr(rng, "integers"):
        return int(rng.integers(0, stop))
    return int(rng.randint(0, stop - 1))


def blend_ink_on_real_substrate(
    clean_ink_rgb: np.ndarray,
    real_substrate_rgb: np.ndarray,
    *,
    alpha: float = 1.0,
    gamma: float = 1.0,
    min_ink_snr: float = 3.5,
    rng: Any = None,
    bg_flatten: bool = False,
    bg_white_knee: float = 0.92,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Beer-Lambert multiplicative blending of clean foreground ink onto a real substrate.

    I_syn = clip(B_real * ((1 - alpha) + alpha * T_ink ** gamma), 0, 255)
    where T_ink = clip(I_clean / W_clean, 0.02, 1.0).

    Uses aspect-preserving cover-resize + crop (never distorting stretch!) and automatically
    enforces `ink_snr >= min_ink_snr` (ratio of foreground ink contrast to substrate local
    luminance std) by gently boosting gamma / lifting substrate floor if needed.

    When `bg_flatten=True`, estimates and divides out the local background paper field of
    `clean_ink_rgb` (with adaptive white-floor knee clamping) before Beer-Lambert blending.
    This eliminates double-paper artifacts (double yellowing, double vignette, double grain)
    when `clean_ink_rgb` already has synthetic paper (e.g., `hw-score-sim` renders).
    """
    h, w = clean_ink_rgb.shape[:2]
    sh, sw = real_substrate_rgb.shape[:2]
    if (sh, sw) != (h, w):
        scale = max(float(w) / max(1.0, float(sw)), float(h) / max(1.0, float(sh)))
        rw = max(w, int(round(sw * scale)))
        rh = max(h, int(round(sh * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(real_substrate_rgb, (rw, rh), interpolation=interp)
        if rng is not None:
            y0 = _rng_randrange(rng, rh - h + 1) if rh > h else 0
            x0 = _rng_randrange(rng, rw - w + 1) if rw > w else 0
        else:
            y0 = (rh - h) // 2
            x0 = (rw - w) // 2
        sub = resized[y0 : y0 + h, x0 : x0 + w]
    else:
        sub = real_substrate_rgb

    clean_f = clean_ink_rgb.astype(np.float32)
    sub_f = sub.astype(np.float32)

    if bg_flatten:
        # Downscale 4x -> morphological dilation (removes dark ink) -> Gaussian blur -> upscale
        # cleanly tracks local paper color/vignette without dipping around dense staves.
        ds_w = max(8, w // 4)
        ds_h = max(8, h // 4)
        small = cv2.resize(clean_f, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        small_bg = cv2.dilate(small, dil_k, iterations=1)
        small_bg = cv2.GaussianBlur(small_bg, (21, 21), 0)
        bg_local = cv2.resize(small_bg, (w, h), interpolation=cv2.INTER_LINEAR)
        t_raw = clean_f / np.maximum(bg_local, 60.0)
        # Adaptive white-floor knee suppresses synthetic paper grain while preserving ink AA edges
        t_raw_gray = np.mean(t_raw, axis=2)
        paper_vals = t_raw_gray[t_raw_gray > 0.85]
        if paper_vals.size > 100:
            bg_noise_std = float(np.std(paper_vals))
            eff_knee = float(np.clip(min(float(bg_white_knee), 1.0 - 2.5 * bg_noise_std), 0.84, 0.97))
        else:
            eff_knee = float(np.clip(bg_white_knee, 0.84, 0.97))
        t_ink = np.clip(t_raw / eff_knee, 0.02, 1.0)
    else:
        # Estimate clean-paper white level per channel (98th percentile, clamped >= 235)
        w_clean = np.maximum(235.0, np.percentile(clean_f.reshape(-1, 3), 98, axis=0)).astype(np.float32)
        t_ink = np.clip(clean_f / w_clean[None, None, :], 0.02, 1.0)

    # Identify foreground ink pixels (transmission < 0.85) for SNR measurement
    t_gray = np.mean(t_ink, axis=2)
    fg_mask = t_gray < 0.85
    bg_mask = ~fg_mask

    eff_gamma = float(gamma)
    eff_alpha = float(np.clip(alpha, 0.0, 1.0))

    def _compose(g_val: float, sub_arr: np.ndarray) -> np.ndarray:
        t_eff = (1.0 - eff_alpha) + eff_alpha * np.power(t_ink, g_val)
        return np.clip(sub_arr * t_eff, 0.0, 255.0)

    out_f = _compose(eff_gamma, sub_f)

    # Compute ink SNR: (mean_bg - mean_fg) / max(std_bg, 4.0)
    out_gray = 0.299 * out_f[:, :, 0] + 0.587 * out_f[:, :, 1] + 0.114 * out_f[:, :, 2]
    if np.any(fg_mask) and np.any(bg_mask):
        bg_vals = out_gray[bg_mask]
        fg_vals = out_gray[fg_mask]
        bg_std = max(4.0, float(np.std(bg_vals)))
        snr = float((np.mean(bg_vals) - np.mean(fg_vals)) / bg_std)
        if snr < min_ink_snr:
            # Lift dark substrate slightly and deepen ink optical density
            sub_lifted = np.clip(sub_f * 1.15 + 15.0, 0.0, 252.0)
            eff_gamma = max(eff_gamma, 1.35)
            out_f = _compose(eff_gamma, sub_lifted)
            out_gray = 0.299 * out_f[:, :, 0] + 0.587 * out_f[:, :, 1] + 0.114 * out_f[:, :, 2]
            bg_vals = out_gray[bg_mask]
            fg_vals = out_gray[fg_mask]
            bg_std = max(4.0, float(np.std(bg_vals)))
            snr = float((np.mean(bg_vals) - np.mean(fg_vals)) / bg_std)
    else:
        snr = 99.0

    # Measure interior background ghosting (exclude outer 5% desk/binding border)
    sub_gray = 0.299 * sub_f[:, :, 0] + 0.587 * sub_f[:, :, 1] + 0.114 * sub_f[:, :, 2]
    sub_bg = cv2.GaussianBlur(sub_gray, (31, 31), 0)
    my, mx = max(1, h // 20), max(1, w // 20)
    interior_diff = (sub_bg - sub_gray)[my : h - my, mx : w - mx]
    ghost_frac = float(np.mean(interior_diff > 18.0))

    return out_f.astype(np.uint8), {
        "ink_snr": round(snr, 2),
        "ghost_ink_frac": round(ghost_frac, 5),
        "eff_gamma": round(eff_gamma, 3),
        "bg_flattened": 1.0 if bg_flatten else 0.0,
    }


def _process_one(job: Dict[str, Any]) -> Dict[str, Any]:
    src_path = pathlib.Path(job["source_image"])
    out_jpg = pathlib.Path(job["substrate_path"])
    try:
        with Image.open(src_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            img_rgb = np.asarray(im, dtype=np.uint8)
        if job.get("extract_blank_margins"):
            sub_rgb, meta = extract_blank_margin_substrate(
                img_rgb,
                max_dim=int(job["max_dim"]),
                hp_kernel=int(job["hp_kernel"]),
                dilate_px=int(job["dilate_px"]),
                min_margin_dim=int(job.get("min_margin_dim", 256)),
                max_residual_ink_frac=float(job["max_residual_ink_frac"]),
            )
        else:
            sub_rgb, meta = extract_real_substrate(
                img_rgb,
                max_dim=int(job["max_dim"]),
                hp_kernel=int(job["hp_kernel"]),
                dilate_px=int(job["dilate_px"]),
                inpaint_radius=int(job["inpaint_radius"]),
                max_residual_ink_frac=float(job["max_residual_ink_frac"]),
            )
        if not meta.get("ok") or sub_rgb is None:
            return {"ok": False, "error": meta.get("error", "extract_failed"), "era": job["era"]}

        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_jpg.with_suffix(".tmp.jpg")
        Image.fromarray(sub_rgb).save(tmp, format="JPEG", quality=int(job["jpeg_quality"]), subsampling=2)
        os.replace(tmp, out_jpg)
        sub_sha = hashlib.sha256(out_jpg.read_bytes()).hexdigest()

        row = {
            "substrate_id": job["substrate_id"],
            "substrate_path": str(out_jpg).replace("\\", "/"),
            "source_image": str(src_path).replace("\\", "/"),
            "source": job["source"],
            "license": job["license"],
            "era": job["era"],
            "width": meta["width"],
            "height": meta["height"],
            "ink_mask_frac": meta["ink_mask_frac"],
            "residual_ink_frac": meta["residual_ink_frac"],
            "mean_paper_luma": meta["mean_paper_luma"],
            "extraction_mode": meta.get("extraction_mode", "telea_inpaint"),
            "inpainted": bool(meta.get("inpainted", True)),
            "source_sha256": job.get("source_sha256") or "",
            "substrate_sha256": sub_sha,
            "file_bytes": out_jpg.stat().st_size,
        }
        if "crop_box" in meta:
            row["crop_box"] = meta["crop_box"]
        return {"ok": True, "row": row, "era": job["era"]}
    except Exception as exc:
        return {"ok": False, "error": f"exc:{type(exc).__name__}", "era": job["era"]}


def collect_clean_candidates(seed: int) -> Dict[str, List[Dict[str, Any]]]:
    """Collect strictly PDM-1.0 / CC0-1.0 real archival HW pages stratified by era."""
    rng = random.Random(seed)
    work_ids, bl_shas = _load_v03_blocklist()
    by_era: Dict[str, List[Dict[str, Any]]] = {"<=18c": [], "19c": [], "20c_21c": []}
    seen_paths: Set[str] = set()

    def _try_add(raw: Dict[str, Any], img_p_str: str, default_era: str, default_source: str) -> None:
        if not img_p_str:
            return
        if raw.get("synthetic") is True:
            return
        low = img_p_str.lower()
        if any(q in low for q in QUARANTINE_SUBSTRINGS):
            return
        src_s = str(raw.get("source") or raw.get("source_repo") or raw.get("archive") or default_source)
        if any(q in src_s.lower() for q in QUARANTINE_SUBSTRINGS):
            return
        lic = _normalize_license_pdm_cc0(raw.get("license_spdx") or raw.get("license"))
        if not lic:
            return
        sha = str(raw.get("sha256") or "").strip().lower()
        if sha and sha in bl_shas:
            return
        if any(w in low for w in work_ids):
            return
        p = pathlib.Path(img_p_str)
        if not p.is_file():
            return
        pk = str(p).lower()
        if pk in seen_paths:
            return
        seen_paths.add(pk)
        era = _infer_year_era(raw, default_era)
        if era not in by_era:
            return
        by_era[era].append(
            {
                "source_image": str(p),
                "source": src_s,
                "license": lic,
                "era": era,
                "source_sha256": sha,
            }
        )

    sources = [
        (pathlib.Path(r"D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl"), "image_path", "20c_21c", "hw_corpus_20c21c"),
        (pathlib.Path(r"D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest.jsonl"), "image", "19c", "mega_corpus_unlabeled_hw"),
        (pathlib.Path(r"D:\tmp\unlabeled-10k-real\intl_hw\manifest.jsonl"), "image_path", "19c", "unlabeled_intl_hw"),
        (pathlib.Path(r"D:\tmp\unlabeled-10k-real\rism_hw\manifest.jsonl"), "image_path", "<=18c", "unlabeled_rism_hw"),
    ]
    for mp, img_key, def_era, def_src in sources:
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                img_s = str(r.get(img_key) or r.get("image") or r.get("image_path") or "").strip()
                _try_add(r, img_s, def_era, def_src)

    for era_list in by_era.values():
        rng.shuffle(era_list)
    return by_era


def run_10page_blending_sanity(rows: Sequence[Dict[str, Any]], out_dir: pathlib.Path, seed: int = 42) -> Dict[str, Any]:
    """Verify Beer-Lambert blending on 10 extracted substrates + synthetic clean ink."""
    rng = random.Random(seed)
    sample = rng.sample(list(rows), k=min(10, len(rows)))
    snrs: List[float] = []
    ghosts: List[float] = []
    times_ms: List[float] = []

    # Build a realistic synthetic clean-ink music page (5-line staves + noteheads + stems)
    h, w = 1400, 1000
    clean = np.full((h, w, 3), 255, dtype=np.uint8)
    for sy in range(180, 1250, 220):
        for li in range(5):
            cv2.line(clean, (90, sy + li * 16), (w - 90, sy + li * 16), (18, 18, 18), 2)
        for nx in range(140, w - 120, 65):
            ny = sy + (nx % 5) * 16
            cv2.ellipse(clean, (nx, ny), (9, 6), -20, 0, 360, (12, 12, 12), -1)
            cv2.line(clean, (nx + 8, ny), (nx + 8, ny - 45), (15, 15, 15), 2)

    sanity_dir = out_dir / "sanity_composites"
    sanity_dir.mkdir(parents=True, exist_ok=True)
    for idx, r in enumerate(sample):
        with Image.open(r["substrate_path"]) as im:
            sub_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        t0 = time.perf_counter()
        comp, stats = blend_ink_on_real_substrate(clean, sub_rgb, alpha=1.0, gamma=1.0, min_ink_snr=3.5)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        snrs.append(stats["ink_snr"])
        ghosts.append(stats["ghost_ink_frac"])
        times_ms.append(dt_ms)
        if idx < 4:
            Image.fromarray(comp).save(sanity_dir / f"sanity_{idx:02d}.jpg", format="JPEG", quality=90)

    return {
        "n_tested": len(sample),
        "min_ink_snr": round(min(snrs), 2) if snrs else 0.0,
        "mean_ink_snr": round(sum(snrs) / max(1, len(snrs)), 2),
        "max_ghost_ink_frac": round(max(ghosts), 5) if ghosts else 0.0,
        "mean_blend_ms": round(sum(times_ms) / max(1, len(times_ms)), 2),
        "passed": bool(snrs) and min(snrs) >= 3.5 and max(ghosts) <= 0.015,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="EXP-U02: Build real-archival substrate bank (1,000 PDM-1.0/CC0-1.0 pages).")
    ap.add_argument("--out-dir", default=r"D:\tmp\exp_u02_real_substrates")
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--max-dim", type=int, default=2000)
    ap.add_argument("--hp-kernel", type=int, default=31)
    ap.add_argument("--dilate-px", type=int, default=3)
    ap.add_argument("--inpaint-radius", type=int, default=5)
    ap.add_argument("--max-residual-ink-frac", type=float, default=0.015)
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--extract-blank-margins",
        action="store_true",
        help="Extract genuinely ink-free archival margins/versos with ZERO TELEA inpainting.",
    )
    ap.add_argument(
        "--min-margin-dim",
        type=int,
        default=256,
        help="Minimum height and width (px) of ink-free margin patch when --extract-blank-margins is set.",
    )
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    sub_dir = out_dir / "substrates"
    sub_dir.mkdir(parents=True, exist_ok=True)

    # Era quotas: <=18c = 30% (<=40%), 19c = 30% (>=25%), 20c_21c = 40% (>=35%)
    q_18 = int(round(args.target * 0.30))
    q_19 = int(round(args.target * 0.30))
    q_20 = args.target - q_18 - q_19
    era_targets = {"<=18c": q_18, "19c": q_19, "20c_21c": q_20}

    existing: List[Dict[str, Any]] = []
    done_srcs: Set[str] = set()
    era_done: collections.Counter = collections.Counter()
    if args.resume and manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    existing.append(r)
                    done_srcs.add(r["source_image"].lower())
                    era_done[r["era"]] += 1
        print(f"[RESUME] Loaded {len(existing)} existing substrates: {dict(era_done)}", flush=True)

    by_era = collect_clean_candidates(args.seed)
    print("[SCAN] Clean PDM-1.0/CC0-1.0 candidates: " + ", ".join(f"{k}={len(v)}" for k, v in by_era.items()), flush=True)

    jobs: List[Dict[str, Any]] = []
    seq = len(existing)
    for era, target_n in era_targets.items():
        need_e = max(0, target_n - era_done[era])
        if need_e == 0:
            continue
        # Oversample per era to absorb quality-gate rejections (higher for blank-margin mode)
        oversample = 4.0 if args.extract_blank_margins else 1.8
        cands = [c for c in by_era[era] if c["source_image"].lower() not in done_srcs][: int(need_e * oversample) + 40]
        for c in cands:
            sid = f"sub_{era.replace('<=', 'le')}_{seq:05d}"
            seq += 1
            jobs.append(
                {
                    "substrate_id": sid,
                    "substrate_path": str(sub_dir / f"{sid}.jpg"),
                    "source_image": c["source_image"],
                    "source": c["source"],
                    "license": c["license"],
                    "era": era,
                    "source_sha256": c["source_sha256"],
                    "max_dim": args.max_dim,
                    "hp_kernel": args.hp_kernel,
                    "dilate_px": args.dilate_px,
                    "inpaint_radius": args.inpaint_radius,
                    "max_residual_ink_frac": args.max_residual_ink_frac,
                    "jpeg_quality": args.jpeg_quality,
                    "extract_blank_margins": bool(args.extract_blank_margins),
                    "min_margin_dim": int(args.min_margin_dim),
                }
            )

    print(f"[LAUNCH] Extracting substrates (target={args.target}, era_targets={era_targets}, queued={len(jobs)}, workers={args.workers})...", flush=True)
    t0 = time.time()
    kept_rows = list(existing)
    errs: collections.Counter = collections.Counter()

    if jobs:
        ex = ProcessPoolExecutor(max_workers=args.workers)
        try:
            futs = [ex.submit(_process_one, j) for j in jobs]
            with manifest_path.open("a", encoding="utf-8") as mf:
                for fut in as_completed(futs):
                    res = fut.result()
                    if not res.get("ok"):
                        errs[str(res.get("error", "unknown"))] += 1
                        continue
                    row = res["row"]
                    era = row["era"]
                    if era_done[era] >= era_targets[era]:
                        # Delete surplus file cleanly
                        try:
                            pathlib.Path(row["substrate_path"]).unlink(missing_ok=True)
                        except OSError:
                            pass
                        continue
                    mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    mf.flush()
                    kept_rows.append(row)
                    era_done[era] += 1
                    if len(kept_rows) % 100 == 0 or all(era_done[e] >= era_targets[e] for e in era_targets):
                        el = time.time() - t0
                        print(
                            f"[PROG] {len(kept_rows)}/{args.target} ({(len(kept_rows)-len(existing))/max(1e-3,el):.2f} pg/s, {el:.0f}s) | "
                            f"eras={dict(era_done)} errs={dict(errs.most_common(4))}",
                            flush=True,
                        )
                    if all(era_done[e] >= era_targets[e] for e in era_targets):
                        break
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    sanity = run_10page_blending_sanity(kept_rows, out_dir, seed=args.seed)
    total_mb = sum(r.get("file_bytes", 0) for r in kept_rows) / (1024**2)
    summary = {
        "total_substrates": len(kept_rows),
        "total_mb": round(total_mb, 1),
        "by_era": dict(collections.Counter(r["era"] for r in kept_rows)),
        "by_license": dict(collections.Counter(r["license"] for r in kept_rows)),
        "by_source": dict(collections.Counter(r["source"] for r in kept_rows).most_common(12)),
        "mean_ink_mask_frac": round(sum(r["ink_mask_frac"] for r in kept_rows) / max(1, len(kept_rows)), 4),
        "max_residual_ink_frac": round(max((r["residual_ink_frac"] for r in kept_rows), default=0.0), 5),
        "sanity_10page_blend": sanity,
        "filter_errors": dict(errs.most_common()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] {json.dumps(summary, indent=2)}", flush=True)
    return 0 if (len(kept_rows) >= args.target and sanity["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

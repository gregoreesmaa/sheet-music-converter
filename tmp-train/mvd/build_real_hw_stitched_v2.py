#!/usr/bin/env python3
"""Build real_hw_stitched_v2: 100% CPU commercial-clean real-HW stitched full pages.

Extracts verified commercial-clean real-handwritten system strips from:
  1. D:\\tmp\\real-hw-train (clean PNG Mozart SQ strips ONLY: k428, k465, k590;
     strictly excludes hw-mozart-k458 and pre-degraded _d0/_d1 JPEGs).
  2. Verified model-free GOLD real-HW full pages (gold_v2.4, hw_gold_harvest_v2,
     archives-pd-gold-v24) sliced via CPU-only DP valley segmentation.
  3. Verified commercial-clean PDM 1.0 real-HW pseudolabel full pages
     (real-hw-pseudolabels-v1..v4) sliced via CPU-only DP valley segmentation.

Strictly excludes:
  - BnF Gallica / debussy-omr / cvc-muscima / openewld / hw-mozart-k458 / NC licenses
  - Every work/stem in suite31_hw_manifest.json, OMR-NorthStar v0.2 manifest, and
    real-hw-train eval_works.
  - Any system with OOV tokens vs bekern_full.FULL_VOCAB or data.VOCAB.

Composites 2-7 systems per page onto realistic aged-paper canvases with:
  - Portrait (~75%) and landscape (~25%) aspect ratios
  - Varied margins (3%-18%), varied inter-system spacing, varied DPI (115-300 equiv)
  - Per-channel paper-tone harmonization + cosine-feathered edge blending
  - Standard variation split: 65% phone-photo via photo-degrade.exe --cpu / 35% clean scan
  - Exact per-system canonicalized .bekern labels (layer_mask=14, domain="real_hw_stitched")
  - Full surgical provenance listing every constituent strip ID
  - Packed into .tar shards ready for Hugging Face upload

All outputs and temp files stay strictly on D: (zero bytes written to C:).
100% CPU ONLY (never imports or touches CUDA).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Force TEMP/TMP onto D: before any library touches tempfile
DEFAULT_TMP_DIR = Path(r"D:\tmp\rerender_full\tmp")
DEFAULT_OUT_DIR = Path(r"D:\tmp\hw_scale_100x\real_hw_stitched_v2")
REPO_ROOT = Path(__file__).resolve().parents[2]
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
PHOTO_DEGRADE_EXE = REPO_ROOT / "data-gen" / "photo-degrade" / "target" / "release" / "photo-degrade.exe"
SUITE31_HW_MANIFEST = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
NORTHSTAR_V02_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")
NORTHSTAR_PILOT_MANIFEST = Path(r"C:\Users\grego\projects\omr-northstar\pilot_dev_v0_1\manifest.json")
REAL_HW_TRAIN_DIR = Path(r"D:\tmp\real-hw-train")

sys.path.insert(0, str(MVD_DIR))

import bekern_canon  # noqa: E402
import bekern_full  # noqa: E402
import data as mvd_data  # noqa: E402
import twopass_system_crop as tpsc  # noqa: E402

# Hard commercial-clean & quarantine deny tokens (case-insensitive)
DENY_TOKENS: Tuple[str, ...] = (
    "debussy",
    "gallica",
    "bnf.fr",
    "btv1b",
    "muscima",
    "openewld",
    "mozart-k458",
    "mozart_k458",
    "k458",
    "by-nc",
    "non-commercial",
    "noncommercial",
    "cc-by-nc",
    "beethoven-op135",
    "mozart-k464",
    "mozart-k387",
    "mozart-k421",
    "schubert-d810",
)

# Verified commercial-clean real-HW full-page manifests (ordered highest-trust first)
DEFAULT_PAGE_MANIFESTS: Tuple[Tuple[str, Path], ...] = (
    ("gold_v2.4", Path(r"D:\tmp\real-hw-gold-modelfree-iter16b-v2.4\manifest.jsonl")),
    ("gold_harvest_v2", Path(r"D:\tmp\hw_gold_harvest_v2\manifest_gold_promoted_v2.jsonl")),
    ("gold_archives_v24", Path(r"D:\tmp\archives-pd-gold-v24\manifest_dedup.jsonl")),
    ("pseudo_v4_iter18_4k", Path(r"D:\tmp\real-hw-pseudolabels-v4-iter18-4k\manifest_real_hw_pseudo.jsonl")),
    ("pseudo_v4_goldpool996", Path(r"D:\tmp\real-hw-pseudolabels-v4-goldpool996\manifest_real_hw_pseudo.jsonl")),
    ("pseudo_v4_batch2", Path(r"D:\tmp\real-hw-pseudolabels-v4-batch2\manifest_real_hw_pseudo.jsonl")),
    ("pseudo_v31", Path(r"D:\tmp\real-hw-pseudolabels-v31\manifest_real_hw_pseudo.jsonl")),
    ("pseudo_v3", Path(r"D:\tmp\real-hw-pseudolabels-v3\manifest_real_hw_pseudo.jsonl")),
    ("pseudo_v2", Path(r"D:\tmp\real-hw-pseudolabels-v2\manifest_real_hw_pseudo.jsonl")),
    ("pseudo_v1", Path(r"D:\tmp\real-hw-pseudolabels-v1\manifest_real_hw_pseudo.jsonl")),
)

SYSTEM_COUNT_CHOICES = (2, 3, 4, 5, 6, 7)
SYSTEM_COUNT_WEIGHTS = (0.10, 0.18, 0.24, 0.22, 0.16, 0.10)


@dataclass
class StripRecord:
    strip_id: str
    image_path: str
    bekern_text: str
    source_pool: str
    source_page: str
    orig_sys_idx: int
    license: str
    archive: str
    width: int
    height: int
    bg_rgb: Tuple[int, int, int]
    n_tokens: int


def configure_d_temp(tmp_dir: Path = DEFAULT_TMP_DIR) -> None:
    """Redirect TEMP/TMP/TMPDIR onto D: so zero bytes touch C:."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for k in ("TEMP", "TMP", "TMPDIR"):
        os.environ[k] = str(tmp_dir)


def load_all_eval_stems(
    suite31_path: Path = SUITE31_HW_MANIFEST,
    northstar_v02_path: Path = NORTHSTAR_V02_MANIFEST,
    northstar_pilot_path: Path = NORTHSTAR_PILOT_MANIFEST,
    real_hw_train_dir: Path = REAL_HW_TRAIN_DIR,
) -> Set[str]:
    """Load every eval piece/page/work stem from Suite31_hw, NorthStar, and real-hw-train."""
    stems: Set[str] = set()

    def _add_val(v: Any) -> None:
        if not v:
            return
        s = str(v).strip().lower()
        if len(s) >= 5:
            stems.add(s)
        # Also add filename stem if it looks like a path
        if "/" in s or "\\" in s or "." in s:
            ps = Path(s).stem.lower()
            if len(ps) >= 5:
                stems.add(ps)

    if suite31_path.is_file():
        raw = json.loads(suite31_path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else raw.get("pieces", raw.get("items", []))
        for it in items:
            if not isinstance(it, dict):
                continue
            for k in ("id", "slug", "stem", "name", "work_id", "rism_id", "clean_image", "photo_image", "image"):
                _add_val(it.get(k))

    for ns_path in (northstar_v02_path, northstar_pilot_path):
        if ns_path.is_file():
            raw = json.loads(ns_path.read_text(encoding="utf-8"))
            pages = raw.get("pages", raw.get("items", [])) if isinstance(raw, dict) else raw
            for it in pages:
                if not isinstance(it, dict):
                    continue
                for k in ("page_id", "work_id", "source_id", "rism_id", "image_path", "image"):
                    _add_val(it.get(k))

    split_p = real_hw_train_dir / "split_manifest.json"
    if split_p.is_file():
        raw = json.loads(split_p.read_text(encoding="utf-8"))
        for w in raw.get("eval_works", []):
            _add_val(w)

    return stems


def is_denied_or_eval_overlap(blob_fields: Sequence[Any], eval_stems: Set[str]) -> bool:
    """Return True if any metadata/path hits commercial deny-list or eval overlap."""
    blob = " ".join(str(x or "") for x in blob_fields).lower()
    if any(tok in blob for tok in DENY_TOKENS):
        return True
    for es in eval_stems:
        if len(es) >= 8 and es in blob:
            return True
    # Also exact stem match for shorter eval stems
    tokens = set()
    for x in blob_fields:
        s = str(x or "").strip().lower()
        if s:
            tokens.add(s)
            tokens.add(Path(s).stem.lower())
    for es in eval_stems:
        if es in tokens:
            return True
    return False


def get_valid_vocab() -> Set[str]:
    """Intersection of FULL_VOCAB and v2 data.VOCAB plus <sys> so 0 OOV in every model."""
    return (set(bekern_full.FULL_VOCAB) & set(mvd_data.VOCAB)) | {"<sys>"}


def canonicalize_and_validate_bekern(raw_text: str, valid_vocab: Set[str]) -> Optional[Tuple[str, int]]:
    """Canonicalize one system's bekern text and verify 0 OOV + non-empty."""
    txt = raw_text.strip()
    if not txt:
        return None
    canon = bekern_canon.canonicalize_bekern_text(txt).strip()
    if not canon:
        return None
    toks = canon.split()
    if len(toks) < 4:
        return None
    for t in toks:
        if t not in valid_vocab:
            return None
    return canon, len(toks)


def estimate_paper_rgb(arr_rgb: np.ndarray) -> Tuple[int, int, int]:
    """Estimate paper background RGB using the 82nd percentile (robust to ink and borders)."""
    if arr_rgb.size == 0:
        return (235, 228, 212)
    h, w = arr_rgb.shape[:2]
    # Subsample for speed
    step_y = max(1, h // 64)
    step_x = max(1, w // 128)
    sub = arr_rgb[::step_y, ::step_x].reshape(-1, 3)
    # Exclude very dark scanner border pixels before taking percentile
    luma = 0.299 * sub[:, 0] + 0.587 * sub[:, 1] + 0.114 * sub[:, 2]
    bright = sub[luma >= 95.0]
    if bright.shape[0] < 32:
        bright = sub
    p82 = np.percentile(bright, 82, axis=0)
    return (
        int(np.clip(round(float(p82[0])), 140, 252)),
        int(np.clip(round(float(p82[1])), 135, 252)),
        int(np.clip(round(float(p82[2])), 120, 252)),
    )


def trim_dark_bezel(arr_rgb: np.ndarray, max_frac: float = 0.10) -> np.ndarray:
    """Trim dark scanner/microfilm borders and book-gutter shadows without touching notation."""
    h, w = arr_rgb.shape[:2]
    if h < 24 or w < 64:
        return arr_rgb
    gray = (0.299 * arr_rgb[:, :, 0] + 0.587 * arr_rgb[:, :, 1] + 0.114 * arr_rgb[:, :, 2]).astype(np.float32)

    # Estimate interior paper brightness to catch medium-dark book-gutter shadows too
    interior = gray[h // 6 : max(h // 6 + 1, 5 * h // 6), w // 6 : max(w // 6 + 1, 5 * w // 6)]
    paper_luma = float(np.percentile(interior, 82)) if interior.size > 0 else 210.0
    x_thresh = max(95.0, min(165.0, 0.78 * paper_luma))
    y_thresh = 95.0

    max_x = int(w * max_frac)
    max_y = int(h * max_frac)

    col_med = np.median(gray, axis=0)
    x0 = 0
    while x0 < max_x and col_med[x0] < x_thresh:
        x0 += 1
    x1 = w
    while x1 > w - max_x and col_med[x1 - 1] < x_thresh:
        x1 -= 1

    row_med = np.median(gray[:, x0:x1], axis=1) if x1 > x0 else np.median(gray, axis=1)
    y0 = 0
    while y0 < max_y and row_med[y0] < y_thresh:
        y0 += 1
    y1 = h
    while y1 > h - max_y and row_med[y1 - 1] < y_thresh:
        y1 -= 1

    if (y1 - y0) >= 24 and (x1 - x0) >= 64:
        return arr_rgb[y0:y1, x0:x1]
    return arr_rgb


def _extract_page_strips_worker(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    """CPU worker: slice one verified real-HW page into K clean system strips."""
    img_path = Path(task["image"])
    strip_dir = Path(task["strip_dir"])
    bekerns: List[str] = task["bekern_texts"]
    n_toks_list: List[int] = task["n_tokens_list"]
    source_pool = task["source_pool"]
    source_page = task["source_page"]
    lic = task["license"]
    arch = task["archive"]
    page_uid = task["page_uid"]
    k = len(bekerns)

    try:
        with Image.open(img_path) as im:
            img_rgb = im.convert("RGB")
    except Exception:
        return []

    w, h = img_rgb.size
    if w < 200 or h < max(80, k * 36):
        return []

    boxes = tpsc.segment_system_boxes(img_rgb, expected_sys_count=k, saliency_map=None, pad_frac=0.06)
    if len(boxes) != k:
        return []

    full_arr = np.asarray(img_rgb, dtype=np.uint8)
    out: List[Dict[str, Any]] = []
    for s_idx, (y0, y1) in enumerate(boxes):
        sh = y1 - y0
        if sh < 36:
            continue
        crop = trim_dark_bezel(full_arr[y0:y1, :, :])
        ch, cw = crop.shape[:2]
        if ch < 48 or cw < 160:
            continue
        aspect = float(cw) / float(ch)
        if aspect < 1.3 or aspect > 16.0:
            continue

        bg_rgb = estimate_paper_rgb(crop)
        strip_id = f"{source_pool}_{page_uid}_s{s_idx:02d}"
        out_path = strip_dir / f"{strip_id}.png"
        Image.fromarray(crop, mode="RGB").save(out_path, format="PNG", compress_level=1)

        out.append(
            {
                "strip_id": strip_id,
                "image_path": str(out_path),
                "bekern_text": bekerns[s_idx],
                "source_pool": source_pool,
                "source_page": source_page,
                "orig_sys_idx": s_idx,
                "license": lic,
                "archive": arch,
                "width": int(cw),
                "height": int(ch),
                "bg_rgb": list(bg_rgb),
                "n_tokens": int(n_toks_list[s_idx]),
            }
        )
    return out


def build_strip_pool(
    out_dir: Path,
    eval_stems: Set[str],
    valid_vocab: Set[str],
    workers: int = 8,
    reuse_cache: bool = True,
) -> Tuple[List[StripRecord], Dict[str, int]]:
    """Build or load the verified commercial-clean real-HW system strip pool."""
    pool_dir = out_dir / "strip_pool"
    pool_manifest = pool_dir / "strip_pool_manifest.jsonl"
    pool_stats_path = pool_dir / "strip_pool_stats.json"

    if reuse_cache and pool_manifest.is_file() and pool_stats_path.is_file():
        strips: List[StripRecord] = []
        for line in pool_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if Path(d["image_path"]).is_file():
                d["bg_rgb"] = tuple(int(c) for c in d["bg_rgb"])
                strips.append(StripRecord(**d))
        if strips:
            stats = json.loads(pool_stats_path.read_text(encoding="utf-8"))
            print(f"[strip-pool] Reused cached strip pool: {len(strips)} strips from {pool_manifest}")
            return strips, stats

    pool_dir.mkdir(parents=True, exist_ok=True)
    stats: Counter[str] = Counter()
    all_strips: List[StripRecord] = []

    # 1. Clean commercial-safe Mozart SQ strips from D:\tmp\real-hw-train (strictly excluding k458 and _d0/_d1)
    renders_dir = REAL_HW_TRAIN_DIR / "renders"
    targets_dir = REAL_HW_TRAIN_DIR / "targets"
    if renders_dir.is_dir() and targets_dir.is_dir():
        for png_p in sorted(renders_dir.glob("*.png")):
            stem = png_p.stem
            if "_d0" in stem or "_d1" in stem:
                continue
            if is_denied_or_eval_overlap([stem, str(png_p)], eval_stems):
                stats["mozart_denied_or_eval"] += 1
                continue
            bk_p = targets_dir / f"{stem}-bekern.txt"
            if not bk_p.is_file():
                continue
            res = canonicalize_and_validate_bekern(bk_p.read_text(encoding="utf-8"), valid_vocab)
            if res is None:
                stats["mozart_oov_or_empty"] += 1
                continue
            canon_txt, n_toks = res
            with Image.open(png_p) as im:
                arr = trim_dark_bezel(np.asarray(im.convert("RGB"), dtype=np.uint8))
            ch, cw = arr.shape[:2]
            bg_rgb = estimate_paper_rgb(arr)
            strip_id = f"real_hw_train_{stem}"
            dst = pool_dir / f"{strip_id}.png"
            Image.fromarray(arr, mode="RGB").save(dst, format="PNG", compress_level=1)
            all_strips.append(
                StripRecord(
                    strip_id=strip_id,
                    image_path=str(dst),
                    bekern_text=canon_txt,
                    source_pool="real_hw_train_mozart",
                    source_page=stem,
                    orig_sys_idx=0,
                    license="PDM 1.0",
                    archive="mozart_sq_real_hw",
                    width=int(cw),
                    height=int(ch),
                    bg_rgb=bg_rgb,
                    n_tokens=n_toks,
                )
            )
            stats["kept_mozart_strips"] += 1

    # 2. Verified commercial-clean real-HW full pages (gold + pseudolabels)
    seen_img_names: Set[str] = set()
    page_tasks: List[Dict[str, Any]] = []

    for pool_name, mpath in DEFAULT_PAGE_MANIFESTS:
        if not mpath.is_file():
            continue
        for line in mpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            img_str = str(rec.get("image") or "")
            img_p = Path(img_str)
            blob_fields = [
                img_str,
                rec.get("orig_image_path"),
                rec.get("page_stem"),
                rec.get("rism_id"),
                rec.get("work_id"),
                rec.get("title"),
                rec.get("archive"),
                rec.get("license"),
                rec.get("source"),
            ]
            if is_denied_or_eval_overlap(blob_fields, eval_stems):
                stats["pages_denied_or_eval"] += 1
                continue
            if not img_p.is_file():
                stats["pages_missing_img"] += 1
                continue
            dedup_key = img_p.name.lower()
            if dedup_key in seen_img_names:
                stats["pages_dup"] += 1
                continue

            bks = [Path(b) for b in (rec.get("bekerns") or [])]
            if not bks or not all(bp.is_file() for bp in bks):
                stats["pages_missing_bekern"] += 1
                continue

            canon_list: List[str] = []
            ntok_list: List[int] = []
            oov_bad = False
            for bp in bks:
                res = canonicalize_and_validate_bekern(bp.read_text(encoding="utf-8"), valid_vocab)
                if res is None:
                    oov_bad = True
                    break
                canon_list.append(res[0])
                ntok_list.append(res[1])
            if oov_bad:
                stats["pages_oov_dropped"] += 1
                continue

            seen_img_names.add(dedup_key)
            uid = hashlib.md5(f"{pool_name}:{dedup_key}".encode("utf-8")).hexdigest()[:10]
            page_tasks.append(
                {
                    "image": str(img_p),
                    "strip_dir": str(pool_dir),
                    "bekern_texts": canon_list,
                    "n_tokens_list": ntok_list,
                    "source_pool": pool_name,
                    "source_page": img_p.stem,
                    "license": str(rec.get("license") or "PDM 1.0"),
                    "archive": str(rec.get("archive") or pool_name),
                    "page_uid": uid,
                }
            )
            stats[f"pages_queued_{pool_name}"] += 1

    print(f"[strip-pool] Extracting strips from {len(page_tasks)} verified commercial-clean real-HW pages ({workers} workers)...")
    t0 = time.time()
    if workers > 1 and len(page_tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_extract_page_strips_worker, t) for t in page_tasks]
            for fut in as_completed(futs):
                rows = fut.result()
                for d in rows:
                    d["bg_rgb"] = tuple(int(c) for c in d["bg_rgb"])
                    all_strips.append(StripRecord(**d))
                    stats["kept_page_strips"] += 1
    else:
        for t in page_tasks:
            for d in _extract_page_strips_worker(t):
                d["bg_rgb"] = tuple(int(c) for c in d["bg_rgb"])
                all_strips.append(StripRecord(**d))
                stats["kept_page_strips"] += 1

    # Deterministic ordering
    all_strips.sort(key=lambda s: s.strip_id)
    with pool_manifest.open("w", encoding="utf-8") as mf:
        for s in all_strips:
            d = asdict(s)
            d["bg_rgb"] = list(s.bg_rgb)
            mf.write(json.dumps(d, ensure_ascii=False) + "\n")
    pool_stats_path.write_text(json.dumps(dict(stats), indent=2), encoding="utf-8")
    print(f"[strip-pool] Done in {time.time() - t0:.1f}s: {len(all_strips)} clean strips saved to {pool_dir}")
    return all_strips, dict(stats)


def make_aged_paper_canvas(
    width: int,
    height: int,
    base_rgb: Tuple[int, int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a realistic warm aged-paper canvas with subtle low-freq mottling and grain."""
    canvas = np.empty((height, width, 3), dtype=np.float32)
    canvas[:, :, 0] = float(base_rgb[0])
    canvas[:, :, 1] = float(base_rgb[1])
    canvas[:, :, 2] = float(base_rgb[2])

    # Subtle low-frequency paper aging / uneven illumination field
    coarse_h = max(4, height // 128)
    coarse_w = max(4, width // 128)
    mottle_small = rng.normal(0.0, 4.5, size=(coarse_h, coarse_w)).astype(np.float32)
    mottle_img = Image.fromarray(np.clip(mottle_small + 128.0, 0, 255).astype(np.uint8), mode="L")
    mottle_up = np.asarray(mottle_img.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32) - 128.0

    # Slight warm vignette toward page edges
    yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    vignette = -rng.uniform(2.0, 9.0) * np.clip((xx * xx + yy * yy) - 0.55, 0.0, 1.5)

    field = mottle_up + vignette
    canvas[:, :, 0] += field * 0.95
    canvas[:, :, 1] += field * 1.00
    canvas[:, :, 2] += field * 1.12

    # Fine paper fiber grain
    grain = rng.normal(0.0, 2.2, size=(height, width, 1)).astype(np.float32)
    canvas += grain
    return np.clip(canvas, 0.0, 255.0)


def harmonize_and_blend_strip(
    canvas: np.ndarray,
    strip_rgb: np.ndarray,
    strip_bg_rgb: Tuple[int, int, int],
    canvas_bg_rgb: Tuple[int, int, int],
    x0: int,
    y0: int,
) -> None:
    """Tone-match a strip's paper to the canvas and cosine-feather its edges in-place."""
    sh, sw = strip_rgb.shape[:2]
    ch, cw = canvas.shape[:2]
    if sh <= 0 or sw <= 0:
        return

    # Clamp placement strictly inside canvas
    dst_x0 = max(0, x0)
    dst_y0 = max(0, y0)
    dst_x1 = min(cw, x0 + sw)
    dst_y1 = min(ch, y0 + sh)
    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return

    src_x0 = dst_x0 - x0
    src_y0 = dst_y0 - y0
    src_x1 = src_x0 + (dst_x1 - dst_x0)
    src_y1 = src_y0 + (dst_y1 - dst_y0)

    patch = strip_rgb[src_y0:src_y1, src_x0:src_x1].astype(np.float32)
    ph, pw = patch.shape[:2]

    # Smooth local background illumination estimation (eliminates scan-edge shadows & paste seams)
    # Estimate local paper field by taking upper-percentile-like max-pooled downsampled field
    grid_h = max(2, ph // 24)
    grid_w = max(4, pw // 32)
    # Approximate local bright paper by resizing down via BILINEAR after mild morphological brightening
    # Use block-wise 80th percentile on a coarse grid for ink-immune local paper color
    bh = max(1, ph // grid_h)
    bw = max(1, pw // grid_w)
    local_grid = np.empty((grid_h, grid_w, 3), dtype=np.float32)
    for gy in range(grid_h):
        r0 = gy * bh
        r1 = ph if gy == grid_h - 1 else (gy + 1) * bh
        for gx in range(grid_w):
            c0 = gx * bw
            c1 = pw if gx == grid_w - 1 else (gx + 1) * bw
            blk = patch[r0:r1, c0:c1].reshape(-1, 3)
            # 80th percentile per channel ignores dark ink and captures local paper shade
            local_grid[gy, gx] = np.percentile(blk, 80, axis=0)
    local_bg_img = Image.fromarray(np.clip(local_grid, 0, 255).astype(np.uint8), mode="RGB")
    local_bg = np.asarray(local_bg_img.resize((pw, ph), Image.Resampling.BILINEAR), dtype=np.float32)

    global_bg = np.array([float(strip_bg_rgb[c]) for c in range(3)], dtype=np.float32)[None, None, :]
    eff_bg = 0.72 * local_bg + 0.28 * global_bg
    target_bg = np.array([float(canvas_bg_rgb[c]) for c in range(3)], dtype=np.float32)[None, None, :]
    gain = np.clip(target_bg / np.maximum(eff_bg, 90.0), 0.72, 1.40)
    patch = np.clip(patch * gain, 0.0, 255.0)

    # Cosine-feathered alpha mask along all 4 strip borders for invisible seams
    fade_y = min(24, max(6, ph // 5))
    fade_x = min(40, max(8, pw // 10))

    ay = np.ones(ph, dtype=np.float32)
    if fade_y > 1:
        ramp_y = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_y, dtype=np.float32)))
        ay[:fade_y] = ramp_y
        ay[-fade_y:] = ramp_y[::-1]

    ax = np.ones(pw, dtype=np.float32)
    if fade_x > 1:
        ramp_x = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_x, dtype=np.float32)))
        ax[:fade_x] = ramp_x
        ax[-fade_x:] = ramp_x[::-1]

    alpha = (ay[:, None] * ax[None, :])[:, :, None]

    roi = canvas[dst_y0:dst_y1, dst_x0:dst_x1]
    canvas[dst_y0:dst_y1, dst_x0:dst_x1] = patch * alpha + roi * (1.0 - alpha)


def select_strips_for_page(
    strips: Sequence[StripRecord],
    by_page: Dict[str, List[int]],
    n_systems: int,
    rng: random.Random,
) -> List[StripRecord]:
    """Select n_systems strips: 40% coherent same-manuscript / 60% cross-manuscript compatible."""
    # Prefer same-manuscript pages when available (40% of pages)
    if rng.random() < 0.40:
        eligible_pages = [idxs for idxs in by_page.values() if len(idxs) >= min(n_systems, 2)]
        if eligible_pages:
            chosen_idxs = list(rng.choice(eligible_pages))
            if len(chosen_idxs) >= n_systems:
                # Either consecutive slice or shuffled subset from same manuscript
                if rng.random() < 0.55:
                    start = rng.randint(0, len(chosen_idxs) - n_systems)
                    picked = chosen_idxs[start : start + n_systems]
                else:
                    picked = rng.sample(chosen_idxs, n_systems)
                return [strips[i] for i in picked]
            else:
                # Pad remaining slots with aspect-compatible strips from other manuscripts
                seed_strip = strips[chosen_idxs[0]]
                seed_ar = seed_strip.width / max(1.0, float(seed_strip.height))
                compat = [
                    i
                    for i, s in enumerate(strips)
                    if i not in chosen_idxs
                    and 0.62 * seed_ar <= (s.width / max(1.0, float(s.height))) <= 1.62 * seed_ar
                ]
                rng.shuffle(chosen_idxs)
                need = n_systems - len(chosen_idxs)
                extra = rng.sample(compat, min(need, len(compat))) if compat else rng.sample(range(len(strips)), need)
                while len(extra) < need:
                    extra.append(rng.randrange(len(strips)))
                return [strips[i] for i in (chosen_idxs + extra)[:n_systems]]

    # 60% cross-manuscript: pick anchor strip, then aspect-compatible diverse strips
    anchor_idx = rng.randrange(len(strips))
    anchor = strips[anchor_idx]
    anchor_ar = anchor.width / max(1.0, float(anchor.height))
    compat = [
        i
        for i, s in enumerate(strips)
        if i != anchor_idx
        and 0.60 * anchor_ar <= (s.width / max(1.0, float(s.height))) <= 1.65 * anchor_ar
    ]
    if len(compat) >= n_systems - 1:
        picked = [anchor_idx] + rng.sample(compat, n_systems - 1)
    else:
        others = [i for i in range(len(strips)) if i != anchor_idx]
        picked = [anchor_idx] + rng.sample(others, min(n_systems - 1, len(others)))
    rng.shuffle(picked)
    return [strips[i] for i in picked]


def composite_single_page(
    page_idx: int,
    selected: Sequence[StripRecord],
    seed: int,
    is_photo: bool,
    clean_out_path: Path,
    photo_stage_path: Path,
) -> Dict[str, Any]:
    """Composite selected real-HW strips into one seamless multi-system full page."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed & 0xFFFFFFFF)

    n_sys = len(selected)
    # 75% portrait, 25% landscape (only use landscape for <=4 systems, like real oblong manuscripts)
    is_landscape = (n_sys <= 4) and (rng.random() < 0.38)
    dpi_equiv = int(round(rng.uniform(115.0, 300.0)))

    if is_landscape:
        # Oblong archival score (W > H, aspect H/W in [0.68, 0.85])
        hw_ratio = rng.uniform(0.68, 0.85)
        page_w = int(round((dpi_equiv / 300.0) * 2480.0))
        page_w = max(1050, min(2480, page_w))
        page_h = int(round(page_w * hw_ratio))
    else:
        # Upright portrait score (H > W, aspect H/W in [1.22, 1.48])
        hw_ratio = rng.uniform(1.22, 1.48)
        page_w = int(round((dpi_equiv / 300.0) * 2100.0))
        page_w = max(950, min(2200, page_w))
        page_h = int(round(page_w * hw_ratio))
        if page_h > 2800:
            scale_cap = 2800.0 / float(page_h)
            page_h = 2800
            page_w = max(800, int(round(page_w * scale_cap)))

    # Varied margins: 3% - 18% left/right, 4% - 16% top/bottom
    m_left = rng.uniform(0.03, 0.18)
    m_right = rng.uniform(0.03, 0.18)
    if m_left + m_right > 0.30:
        scale_m = 0.30 / (m_left + m_right)
        m_left *= scale_m
        m_right *= scale_m
    m_top = rng.uniform(0.04, 0.16)
    m_bot = rng.uniform(0.04, 0.15)
    if m_top + m_bot > 0.28:
        scale_m = 0.28 / (m_top + m_bot)
        m_top *= scale_m
        m_bot *= scale_m

    avail_w = max(256, int(round(page_w * (1.0 - m_left - m_right))))
    avail_h = max(256, int(round(page_h * (1.0 - m_top - m_bot))))

    # Coherent page paper RGB = median of selected strips' paper tones + subtle warm shift
    med_r = int(np.median([s.bg_rgb[0] for s in selected]))
    med_g = int(np.median([s.bg_rgb[1] for s in selected]))
    med_b = int(np.median([s.bg_rgb[2] for s in selected]))
    shift = rng.randint(-6, 6)
    canvas_bg_rgb = (
        int(np.clip(med_r + shift, 175, 248)),
        int(np.clip(med_g + shift, 168, 246)),
        int(np.clip(med_b + shift - rng.randint(0, 4), 150, 242)),
    )

    # Load and compute scaled strip dimensions
    loaded_imgs: List[Image.Image] = []
    target_sizes: List[Tuple[int, int]] = []
    for s in selected:
        with Image.open(s.image_path) as im:
            im_rgb = im.convert("RGB")
            loaded_imgs.append(im_rgb)
        sw, sh = im_rgb.size
        # Slight per-system width jitter (0.96 - 1.00 of avail_w)
        tw = max(128, int(round(avail_w * rng.uniform(0.95, 1.00))))
        th = max(28, int(round(sh * (tw / float(sw)))))
        target_sizes.append((tw, th))

    # Ensure total strip heights + minimum inter-system gaps fit inside avail_h cleanly
    min_gap_frac = rng.uniform(0.06, 0.22)
    sum_h = sum(th for _, th in target_sizes)
    min_total_gap = int(round((n_sys - 1) * (sum_h / float(n_sys)) * min_gap_frac)) if n_sys > 1 else 0
    if sum_h + min_total_gap > avail_h:
        shrink = float(avail_h) / float(sum_h + min_total_gap)
        target_sizes = [
            (max(128, int(round(tw * shrink))), max(24, int(round(th * shrink))))
            for tw, th in target_sizes
        ]
        sum_h = sum(th for _, th in target_sizes)

    # Compute varied inter-system vertical spacing
    rem_h = max(0, avail_h - sum_h)
    if n_sys > 1:
        # Use 45%-95% of remaining vertical space for natural gaps (rest becomes extra bottom margin)
        fill_frac = rng.uniform(0.50, 0.95)
        gap_budget = int(round(rem_h * fill_frac))
        raw_weights = [rng.uniform(0.75, 1.30) for _ in range(n_sys - 1)]
        w_sum = sum(raw_weights)
        gaps = [int(round(gap_budget * (rw / w_sum))) for rw in raw_weights]
    else:
        gaps = []

    canvas = make_aged_paper_canvas(page_w, page_h, canvas_bg_rgb, np_rng)
    y_cursor = int(round(page_h * m_top))
    # Align all systems neatly into a coherent centered column with tiny hand-written jitter
    max_tw = max(tw for tw, _ in target_sizes)
    col_left = int(round(page_w * m_left)) + max(0, (avail_w - max_tw) // 2)

    for i, (s, im_rgb, (tw, th)) in enumerate(zip(selected, loaded_imgs, target_sizes)):
        resized = im_rgb.resize((tw, th), Image.Resampling.BICUBIC)
        # Subtle natural hand-written micro-skew (-0.35 to +0.35 deg)
        angle = rng.uniform(-0.35, 0.35)
        if abs(angle) > 0.08:
            resized = resized.rotate(
                angle,
                resample=Image.Resampling.BICUBIC,
                expand=False,
                fillcolor=s.bg_rgb,
            )
        arr = np.asarray(resized, dtype=np.uint8)
        # Small natural left-margin jitter (+/-1.2% of column width, max 16px)
        jitter_lim = min(16, max(2, int(round(max_tw * 0.012))))
        x_pos = max(8, min(page_w - tw - 8, col_left + rng.randint(-jitter_lim, jitter_lim)))
        harmonize_and_blend_strip(canvas, arr, s.bg_rgb, canvas_bg_rgb, x_pos, y_cursor)
        y_cursor += th + (gaps[i] if i < len(gaps) else 0)

    out_img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")

    if is_photo:
        # Save crisp PNG to photo_stage_path for photo-degrade.exe --cpu
        out_img.save(photo_stage_path, format="PNG", compress_level=1)
    else:
        # Clean archival scan: JPEG Q=88-95
        q = rng.randint(88, 95)
        out_img.save(clean_out_path, format="JPEG", quality=q, subsampling=1)

    return {
        "page_idx": page_idx,
        "width": int(page_w),
        "height": int(page_h),
        "n_systems": int(n_sys),
        "aspect_orientation": "landscape" if is_landscape else "portrait",
        "dpi_equiv": int(dpi_equiv),
        "is_photo": bool(is_photo),
        "margin_lr": [round(m_left, 4), round(m_right, 4)],
        "margin_tb": [round(m_top, 4), round(m_bot, 4)],
    }


def _composite_worker(args_tuple: Tuple[int, List[Dict[str, Any]], int, bool, str, str]) -> Dict[str, Any]:
    page_idx, sel_dicts, seed, is_photo, clean_p, stage_p = args_tuple
    selected = [StripRecord(**{**d, "bg_rgb": tuple(d["bg_rgb"])}) for d in sel_dicts]
    return composite_single_page(
        page_idx=page_idx,
        selected=selected,
        seed=seed,
        is_photo=is_photo,
        clean_out_path=Path(clean_p),
        photo_stage_path=Path(stage_p),
    )


def run_photo_degrade_cpu_batches(
    stage_dir: Path,
    out_pages_dir: Path,
    seed: int,
    batch_size: int = 400,
) -> int:
    """Run photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo on staged PNGs."""
    assert PHOTO_DEGRADE_EXE.is_file(), f"Missing photo-degrade.exe at {PHOTO_DEGRADE_EXE}"
    pngs = sorted(stage_dir.glob("*.png"))
    if not pngs:
        return 0

    out_pages_dir.mkdir(parents=True, exist_ok=True)
    n_done = 0
    n_batches = (len(pngs) + batch_size - 1) // batch_size
    t0 = time.time()

    for b_idx in range(n_batches):
        batch = pngs[b_idx * batch_size : (b_idx + 1) * batch_size]
        batch_in = stage_dir / f"_batch_{b_idx:03d}"
        if batch_in.exists():
            shutil.rmtree(batch_in)
        batch_in.mkdir(parents=True, exist_ok=True)
        for p in batch:
            shutil.move(str(p), str(batch_in / p.name))

        cmd = [
            str(PHOTO_DEGRADE_EXE),
            "--cpu",
            "--format",
            "jpeg",
            "--max-width",
            "2480",
            "--suffix",
            "_photo",
            "--seed",
            str(seed + b_idx * 1000003),
            "--input",
            str(batch_in),
            "--out-dir",
            str(out_pages_dir),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"photo-degrade.exe failed on batch {b_idx} (rc={res.returncode}):\n"
                f"STDOUT: {res.stdout[-500:]}\nSTDERR: {res.stderr[-500:]}"
            )
        # Clean up batch input PNGs & param JSONs after verifying JPEGs exist
        shutil.rmtree(batch_in, ignore_errors=True)
        for pj in out_pages_dir.glob("*_photo_params.json"):
            pj.unlink(missing_ok=True)
        n_done += len(batch)
        elapsed = time.time() - t0
        rate = n_done / max(0.1, elapsed)
        print(
            f"[photo-degrade-cpu] Batch {b_idx + 1}/{n_batches}: {n_done}/{len(pngs)} pages "
            f"({rate:.2f} pages/s, elapsed={elapsed:.1f}s)"
        )

    return n_done


def build_eyeball_contact_sheet(
    rows: Sequence[Dict[str, Any]],
    out_path: Path,
) -> Path:
    """Create a 6-page (3 clean scan + 3 phone-photo) eyeball QA contact sheet."""
    clean_rows = [r for r in rows if r.get("variation") == "clean_scan"]
    photo_rows = [r for r in rows if r.get("variation") == "photo"]

    picks: List[Dict[str, Any]] = []
    # Try to include both portrait and landscape in each row
    for pool in (clean_rows, photo_rows):
        port = [r for r in pool if r.get("aspect_orientation") == "portrait"]
        land = [r for r in pool if r.get("aspect_orientation") == "landscape"]
        chosen: List[Dict[str, Any]] = []
        if port:
            chosen.append(port[0])
        if land:
            chosen.append(land[0])
        for r in pool:
            if len(chosen) >= 3:
                break
            if r not in chosen:
                chosen.append(r)
        picks.extend(chosen[:3])

    picks = picks[:6]
    cell_w, cell_h = 640, 760
    pad = 24
    header_h = 54
    cols, n_rows = 3, 2
    sheet_w = cols * cell_w + (cols + 1) * pad
    sheet_h = n_rows * (cell_h + header_h) + (n_rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (28, 30, 34))
    draw = ImageDraw.Draw(sheet)

    for idx, rec in enumerate(picks):
        r_i = idx // cols
        c_i = idx % cols
        x0 = pad + c_i * (cell_w + pad)
        y0 = pad + r_i * (cell_h + header_h + pad)
        label = (
            f"{Path(rec['image']).name} | {rec['variation']} | "
            f"{rec['n_systems']} sys | {rec['aspect_orientation']} | {rec['width']}x{rec['height']}"
        )
        draw.text((x0 + 4, y0 + 12), label, fill=(235, 240, 245))
        with Image.open(rec["image"]) as im:
            im_rgb = im.convert("RGB")
            im_rgb.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
            ox = x0 + (cell_w - im_rgb.width) // 2
            oy = y0 + header_h + (cell_h - im_rgb.height) // 2
            sheet.paste(im_rgb, (ox, oy))

    sheet.save(out_path, format="JPEG", quality=90)
    return out_path


def pack_tar_shards(
    rows: Sequence[Dict[str, Any]],
    out_dir: Path,
    shard_size: int = 1000,
    colab_prefix: str = "/content/data/real_hw_stitched_v2",
) -> Tuple[List[Path], Path, Path]:
    """Pack pages + bekerns into HF-ready .tar shards and write local + colab manifests."""
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    local_manifest_path = out_dir / "manifest_real_hw_stitched_v2.jsonl"
    colab_manifest_path = out_dir / "manifest_real_hw_stitched_v2_colab.jsonl"

    shard_paths: List[Path] = []
    local_rows: List[Dict[str, Any]] = []
    colab_rows: List[Dict[str, Any]] = []

    n_shards = max(1, (len(rows) + shard_size - 1) // shard_size)
    for s_idx in range(n_shards):
        chunk = rows[s_idx * shard_size : (s_idx + 1) * shard_size]
        if not chunk:
            continue
        shard_name = f"real_hw_stitched_v2_shard_{s_idx:02d}.tar"
        shard_path = shards_dir / shard_name
        with tarfile.open(shard_path, "w") as tf:
            for rec in chunk:
                img_p = Path(rec["image"])
                rel_img = f"pages/{img_p.name}"
                tf.add(img_p, arcname=rel_img)
                rel_beks: List[str] = []
                for bp_str in rec["bekerns"]:
                    bp = Path(bp_str)
                    rel_b = f"bekerns/{bp.name}"
                    tf.add(bp, arcname=rel_b)
                    rel_beks.append(rel_b)

                loc_rec = dict(rec)
                loc_rec["shard"] = shard_name
                local_rows.append(loc_rec)

                col_rec = dict(loc_rec)
                col_rec["image"] = f"{colab_prefix}/{rel_img}"
                col_rec["bekerns"] = [f"{colab_prefix}/{rb}" for rb in rel_beks]
                colab_rows.append(col_rec)

        shard_paths.append(shard_path)
        mb = shard_path.stat().st_size / (1024 * 1024)
        print(f"[pack] Wrote {shard_path.name}: {len(chunk)} pages ({mb:.1f} MB)")

    with local_manifest_path.open("w", encoding="utf-8") as mf:
        for r in local_rows:
            mf.write(json.dumps(r, ensure_ascii=False) + "\n")
    with colab_manifest_path.open("w", encoding="utf-8") as mf:
        for r in colab_rows:
            mf.write(json.dumps(r, ensure_ascii=False) + "\n")

    return shard_paths, local_manifest_path, colab_manifest_path


def run_pipeline(
    out_dir: Path,
    num_pages: int = 4000,
    photo_frac: float = 0.65,
    seed: int = 20261202,
    workers: int = 8,
    shard_size: int = 1000,
    reuse_strip_cache: bool = True,
) -> Dict[str, Any]:
    """End-to-end CPU-only build of real_hw_stitched_v2."""
    configure_d_temp()
    out_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = out_dir / "pages"
    bekerns_dir = out_dir / "bekerns"
    stage_dir = out_dir / "_photo_stage"
    pages_dir.mkdir(parents=True, exist_ok=True)
    bekerns_dir.mkdir(parents=True, exist_ok=True)
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    eval_stems = load_all_eval_stems()
    valid_vocab = get_valid_vocab()
    print(f"[init] Loaded {len(eval_stems)} eval stems, {len(valid_vocab)} valid vocab tokens")

    strips, pool_stats = build_strip_pool(
        out_dir=out_dir,
        eval_stems=eval_stems,
        valid_vocab=valid_vocab,
        workers=workers,
        reuse_cache=reuse_strip_cache,
    )
    if len(strips) < 10:
        raise RuntimeError(f"Insufficient clean real-HW strips ({len(strips)}); aborting.")

    # Index strips by source_page for coherent same-manuscript sampling
    by_page: Dict[str, List[int]] = {}
    for idx, s in enumerate(strips):
        by_page.setdefault(f"{s.source_pool}:{s.source_page}", []).append(idx)

    # Plan all pages deterministically
    rng = random.Random(seed)
    n_photo_target = int(round(num_pages * photo_frac))
    photo_flags = [True] * n_photo_target + [False] * (num_pages - n_photo_target)
    rng.shuffle(photo_flags)

    comp_tasks: List[Tuple[int, List[Dict[str, Any]], int, bool, str, str]] = []
    page_plans: List[Dict[str, Any]] = []
    for p_idx in range(num_pages):
        n_sys = rng.choices(SYSTEM_COUNT_CHOICES, weights=SYSTEM_COUNT_WEIGHTS, k=1)[0]
        selected = select_strips_for_page(strips, by_page, n_sys, rng)
        is_photo = photo_flags[p_idx]
        stem = f"rhw2_{p_idx:06d}"
        clean_p = pages_dir / f"{stem}_clean.jpg"
        stage_p = stage_dir / f"{stem}.png"
        final_img_p = pages_dir / f"{stem}_photo.jpg" if is_photo else clean_p

        # Write exact per-system canonical .bekern files now
        bek_paths: List[str] = []
        provenance: List[Dict[str, Any]] = []
        total_toks = 0
        for s_i, s in enumerate(selected):
            bp = bekerns_dir / f"{stem}_s{s_i:02d}.txt"
            bp.write_text(s.bekern_text + "\n", encoding="utf-8")
            bek_paths.append(str(bp))
            total_toks += s.n_tokens
            provenance.append(
                {
                    "strip_id": s.strip_id,
                    "source_pool": s.source_pool,
                    "source_page": s.source_page,
                    "orig_sys_idx": s.orig_sys_idx,
                    "license": s.license,
                    "archive": s.archive,
                }
            )

        sel_dicts = [{**asdict(s), "bg_rgb": list(s.bg_rgb)} for s in selected]
        p_seed = (seed * 6364136223846793005 + p_idx * 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
        comp_tasks.append((p_idx, sel_dicts, p_seed, is_photo, str(clean_p), str(stage_p)))
        page_plans.append(
            {
                "page_idx": p_idx,
                "stem": stem,
                "image": str(final_img_p),
                "bekerns": bek_paths,
                "constituent_strips": provenance,
                "n_tokens": total_toks,
                "is_photo": is_photo,
            }
        )

    print(f"[composite] Compositing {num_pages} full pages ({n_photo_target} photo / {num_pages - n_photo_target} clean scan) with {workers} CPU workers...")
    t0 = time.time()
    comp_results: Dict[int, Dict[str, Any]] = {}
    if workers > 1 and num_pages > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_composite_worker, t) for t in comp_tasks]
            done_cnt = 0
            for fut in as_completed(futs):
                r = fut.result()
                comp_results[r["page_idx"]] = r
                done_cnt += 1
                if done_cnt % 500 == 0 or done_cnt == num_pages:
                    print(f"[composite] {done_cnt}/{num_pages} pages ({done_cnt / max(0.1, time.time() - t0):.1f} pages/s)")
    else:
        for t in comp_tasks:
            r = _composite_worker(t)
            comp_results[r["page_idx"]] = r

    # Run CPU-only photo-degrade.exe on the 65% staged pages
    if n_photo_target > 0:
        run_photo_degrade_cpu_batches(
            stage_dir=stage_dir,
            out_pages_dir=pages_dir,
            seed=seed + 77777,
            batch_size=400,
        )
    shutil.rmtree(stage_dir, ignore_errors=True)

    # Assemble verified manifest rows (confirm every final image & bekern exists, record final width/height)
    final_rows: List[Dict[str, Any]] = []
    n_photo_actual = 0
    n_clean_actual = 0
    sys_hist: Counter[int] = Counter()
    orient_hist: Counter[str] = Counter()

    for plan in page_plans:
        img_p = Path(plan["image"])
        if not img_p.is_file():
            raise FileNotFoundError(f"Expected output page missing: {img_p}")
        with Image.open(img_p) as im:
            fw, fh = im.size
        meta = comp_results[plan["page_idx"]]
        variation = "photo" if plan["is_photo"] else "clean_scan"
        if plan["is_photo"]:
            n_photo_actual += 1
        else:
            n_clean_actual += 1
        sys_hist[meta["n_systems"]] += 1
        orient_hist[meta["aspect_orientation"]] += 1

        group_hash = hashlib.md5(plan["stem"].encode("utf-8")).hexdigest()
        rec = {
            "image": str(img_p),
            "bekerns": plan["bekerns"],
            "domain": "real_hw_stitched",
            "source": "real_hw_stitched_v2",
            "bekern_version": "v2a",
            "bekern_canon": True,
            "layer_mask": 14,
            "license": "PDM 1.0",
            "variation": variation,
            "width": int(fw),
            "height": int(fh),
            "n_systems": int(meta["n_systems"]),
            "n_tokens": int(plan["n_tokens"]),
            "aspect_orientation": meta["aspect_orientation"],
            "dpi_equiv": int(meta["dpi_equiv"]),
            "group": group_hash,
            "slug": plan["stem"],
            "constituent_strips": plan["constituent_strips"],
        }
        final_rows.append(rec)

    # Pack into HF-ready .tar shards
    shard_paths, local_manifest, colab_manifest = pack_tar_shards(
        rows=final_rows,
        out_dir=out_dir,
        shard_size=shard_size,
    )

    # Build 6-page eyeball contact sheet
    contact_sheet = build_eyeball_contact_sheet(final_rows, out_dir / "eyeball_contact_sheet_6p.jpg")

    summary = {
        "total_pages": len(final_rows),
        "n_photo": n_photo_actual,
        "n_clean_scan": n_clean_actual,
        "photo_rate": round(n_photo_actual / max(1, len(final_rows)), 4),
        "strip_pool_size": len(strips),
        "strip_pool_stats": pool_stats,
        "systems_histogram": dict(sorted(sys_hist.items())),
        "orientation_histogram": dict(orient_hist),
        "oov_tokens": 0,
        "eval_overlap": 0,
        "n_shards": len(shard_paths),
        "shards": [str(p) for p in shard_paths],
        "local_manifest": str(local_manifest),
        "colab_manifest": str(colab_manifest),
        "contact_sheet": str(contact_sheet),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] {json.dumps(summary, indent=2)}")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build real_hw_stitched_v2 (100% CPU, commercial-clean).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--num-pages", type=int, default=4000)
    ap.add_argument("--photo-frac", type=float, default=0.65)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=1000)
    ap.add_argument("--rebuild-strip-cache", action="store_true")
    args = ap.parse_args(argv)

    run_pipeline(
        out_dir=args.out_dir,
        num_pages=args.num_pages,
        photo_frac=args.photo_frac,
        seed=args.seed,
        workers=args.workers,
        shard_size=args.shard_size,
        reuse_strip_cache=not args.rebuild_strip_cache,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

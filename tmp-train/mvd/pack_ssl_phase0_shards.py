"""Phase-0 SSL WebDataset Shard Packer for EXP-SSL-02 (Pre-SFT Anisotropic I-JEPA).

Reads commercial-clean real-HW manifests (e.g. ``D:\\tmp\\mega_corpus_200gb\\unlabeled_hw\\manifest*.jsonl``)
and clean digital/printed score manifests (e.g. ``D:\\tmp\\uni_fullpage_iter24.jsonl``),
applies:
  1. Commercial-use license allowlist (PDM-1.0 / CC0-1.0 / CC-BY-4.0 / CC-BY-3.0 / MIT / BSD / Apache-2.0).
  2. Cover / blank / non-staff page rejection (metadata + pixel luma/ink gates).
  3. 64-bit ``dhash`` exact + near-duplicate deduplication (Hamming <= 4 via 4x16-bit LSH).
  4. Eval blocklist exclusion against ``suite31_hw`` & NorthStar v0.3 ``HWM`` perceptual hashes (Hamming <= 6).
  5. ``VARIANCE.md`` era balance enforcement on real-HW:
     ``<=18c <= 45%``, ``19c >= 20%``, ``20c_21c >= 35%``, ``unknown <= 5%``.
  6. Aspect-preserving resize to ``1024px`` long-edge RGB JPEG ``q=82`` (~158 KB/page).
  7. Uncompressed WebDataset ``.tar`` sharding (default ``2.0 GB``/shard, ``<= 4.8 GB`` Phase-0 cap;
     supports 2-wave rolling rotation ``<= 20 GB/wave`` for full ``~190k`` scaling).

CPU-only. Never touches GPU or mutates input manifests.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import io
import json
import math
import os
from pathlib import Path
import random
import tarfile
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}

ALLOWED_COMMERCIAL_LICENSES = {
    "pdm-1.0",
    "cc0-1.0",
    "cc0",
    "public domain",
    "pd",
    "cc-by-4.0",
    "cc-by-3.0",
    "cc-by-2.0",
    "mit",
    "bsd-3-clause",
    "bsd-2-clause",
    "apache-2.0",
}

FORBIDDEN_LICENSE_SUBSTRINGS = ("nc", "nd", "sa", "inc", "copyright", "proprietary", "gallica")

COVER_KEYWORDS = (
    "cover",
    "titlepage",
    "title_page",
    "frontispiece",
    "binding",
    "spine",
    "blank",
    "flyleaf",
    "endpaper",
)

# VARIANCE.md real-HW era constraints
ERA_MAX_LE18C = 0.45
ERA_MIN_19C = 0.20
ERA_MIN_20C_21C = 0.35
ERA_MAX_UNKNOWN = 0.05


# ---------------------------------------------------------------------------
# 64-bit dHash & Fast Hamming LSH Index
# ---------------------------------------------------------------------------

def compute_dhash64(img: Image.Image) -> int:
    """Compute 64-bit horizontal difference hash (8 rows x 9 cols grayscale)."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]  # (8, 8) bool
    bits = diff.reshape(-1)
    h = 0
    for bit in bits:
        h = (h << 1) | int(bool(bit))
    return h


def dhash_to_hex(h: int) -> str:
    return f"{int(h) & 0xFFFFFFFFFFFFFFFF:016x}"


def parse_dhash_hex(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, int):
        return val & 0xFFFFFFFFFFFFFFFF
    s = str(val).strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    if len(s) == 0 or len(s) > 16:
        return None
    try:
        return int(s, 16) & 0xFFFFFFFFFFFFFFFF
    except ValueError:
        return None


def hamming_distance64(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


class HammingIndex64:
    """Exact + near-duplicate 64-bit Hamming index using 4x16-bit pigeonhole bands.

    Exact for ``max_dist <= 3``; for ``max_dist >= 4`` falls back to linear scan
    when the index is small (e.g. eval blocklists <= 10k items) or 8x8-bit bands
    for fast O(1) average lookup.
    """

    def __init__(self, max_dist: int = 4, linear_threshold: int = 4096) -> None:
        self.max_dist = int(max_dist)
        self.linear_threshold = int(linear_threshold)
        self._exact: Set[int] = set()
        self._all: List[int] = []
        # 8 bands of 8 bits each -> guarantees at least 1 exact band match for max_dist <= 7
        self._bands: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(8)]

    def __len__(self) -> int:
        return len(self._all)

    def add(self, h: int) -> None:
        h = int(h) & 0xFFFFFFFFFFFFFFFF
        if h in self._exact:
            return
        self._exact.add(h)
        self._all.append(h)
        for band_i in range(8):
            key = (h >> (band_i * 8)) & 0xFF
            self._bands[band_i][key].append(h)

    def has_match(self, h: int, max_dist: Optional[int] = None) -> bool:
        h = int(h) & 0xFFFFFFFFFFFFFFFF
        d_max = self.max_dist if max_dist is None else int(max_dist)
        if not self._all:
            return False
        if h in self._exact:
            return True
        if d_max <= 0:
            return False
        if len(self._all) <= self.linear_threshold or d_max >= 8:
            for other in self._all:
                if (h ^ other).bit_count() <= d_max:
                    return True
            return False
        # Pigeonhole principle: 8 bands of 8 bits -> if Hamming <= 7, >= 1 band is identical
        checked: Set[int] = set()
        for band_i in range(8):
            key = (h >> (band_i * 8)) & 0xFF
            for cand in self._bands[band_i].get(key, ()):
                if cand in checked:
                    continue
                checked.add(cand)
                if (h ^ cand).bit_count() <= d_max:
                    return True
        return False


# ---------------------------------------------------------------------------
# Filtering, Content Checks & Resize
# ---------------------------------------------------------------------------

def is_commercial_clean(row: Dict[str, Any]) -> bool:
    """Enforce commercial-safe license allowlist."""
    if row.get("commercial_use_allowed") is False:
        return False
    lic = str(row.get("license_spdx") or row.get("license") or "").strip().lower()
    if not lic:
        return bool(row.get("commercial_use_allowed", False))
    if lic in ALLOWED_COMMERCIAL_LICENSES:
        return True
    for bad in FORBIDDEN_LICENSE_SUBSTRINGS:
        if bad in lic:
            return False
    return lic.startswith("cc-by") or lic.startswith("pdm") or lic.startswith("cc0")


def normalize_era(raw_era: Any) -> str:
    s = str(raw_era or "").strip().lower()
    if s in ("<=18c", "18c", "17c", "16c", "baroque", "classical_early", "pre1800"):
        return "<=18c"
    if s in ("19c", "romantic"):
        return "19c"
    if s in ("20c_21c", "20c", "21c", "20c-21c", "modern", "contemporary"):
        return "20c_21c"
    return "unknown"


def is_metadata_cover_or_blank(row: Dict[str, Any], min_staves: int = 1) -> bool:
    """Fast metadata filter for covers, blanks, and non-staff pages."""
    n_staves = row.get("n_staves")
    if n_staves is not None:
        try:
            if int(n_staves) < int(min_staves):
                return True
        except (TypeError, ValueError):
            pass
    page_type = str(row.get("page_type") or row.get("role") or "").strip().lower()
    if page_type and any(kw in page_type for kw in COVER_KEYWORDS):
        return True
    img_path = str(row.get("image") or row.get("path") or "").lower()
    stem = Path(img_path).stem if img_path else ""
    if stem and any(kw in stem for kw in COVER_KEYWORDS):
        return True
    return False


def check_image_is_valid_score_page(
    img: Image.Image,
    min_luma_std: float = 0.015,
    min_ink_frac: float = 0.002,
    max_ink_frac: float = 0.75,
    min_median_luma: float = 0.25,
) -> Tuple[bool, str]:
    """Pixel-level content gate rejecting blank pages and dark photo covers."""
    thumb = img.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(thumb, dtype=np.float32) / 255.0
    std = float(arr.std())
    med = float(np.median(arr))
    # Adaptive dark-ink fraction relative to page paper tone
    ink_thresh = max(0.15, med - 0.18)
    ink_frac = float((arr < ink_thresh).mean())

    if std < min_luma_std or ink_frac < min_ink_frac:
        return False, "blank_or_low_contrast"
    if med < min_median_luma or ink_frac > max_ink_frac:
        return False, "dark_cover_or_solid"
    return True, "ok"


def resize_and_encode_jpeg(
    img: Image.Image,
    long_edge: int = 1024,
    jpeg_quality: int = 82,
) -> Tuple[bytes, int, int]:
    """Resize RGB image so ``max(W, H) == long_edge`` (aspect-preserving, no upscale if smaller? Wait: clamp <= long_edge)."""
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if longest > long_edge:
        scale = float(long_edge) / float(longest)
        nw = max(16, int(round(w * scale)))
        nh = max(16, int(round(h * scale)))
        rgb = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    else:
        nw, nh = w, h
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
    return buf.getvalue(), nw, nh


# ---------------------------------------------------------------------------
# Eval Blocklist Loader
# ---------------------------------------------------------------------------

def load_eval_blocklist_hashes(
    blocklist_dirs: Sequence[str | Path] = (),
    blocklist_manifests: Sequence[str | Path] = (),
    blocklist_hashes_files: Sequence[str | Path] = (),
    hamming_threshold: int = 6,
) -> HammingIndex64:
    """Load 64-bit dHashes for suite31_hw & NorthStar v0.3 HWM eval pages."""
    idx = HammingIndex64(max_dist=int(hamming_threshold))

    for hf in blocklist_hashes_files:
        p = Path(hf)
        if not p.is_file():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        items = raw.values() if isinstance(raw, dict) else raw
        for v in items:
            h = parse_dhash_hex(v.get("dhash") if isinstance(v, dict) else v)
            if h is not None:
                idx.add(h)

    for mf in blocklist_manifests:
        p = Path(mf)
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        rows: List[Dict[str, Any]] = []
        if p.suffix.lower() == ".jsonl":
            for line in text.splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        else:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                rows = [r for r in parsed if isinstance(r, dict)]
            elif isinstance(parsed, dict):
                for key in ("items", "pieces", "pages", "samples", "entries"):
                    if isinstance(parsed.get(key), list):
                        rows = [r for r in parsed[key] if isinstance(r, dict)]
                        break
        for r in rows:
            h = parse_dhash_hex(r.get("dhash"))
            if h is not None:
                idx.add(h)
                continue
            for img_key in ("image", "clean_image", "photo_image", "path"):
                img_val = r.get(img_key)
                if img_val and Path(img_val).is_file():
                    try:
                        with Image.open(img_val) as im:
                            idx.add(compute_dhash64(im))
                    except Exception:
                        pass

    for d in blocklist_dirs:
        root = Path(d)
        if not root.is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower() in _IMAGE_EXTS:
                    fp = Path(dirpath) / fn
                    try:
                        with Image.open(fp) as im:
                            idx.add(compute_dhash64(im))
                    except Exception:
                        pass

    return idx


# ---------------------------------------------------------------------------
# VARIANCE.md Stratified Era Balancer
# ---------------------------------------------------------------------------

def balance_hw_by_era(
    rows: Sequence[Dict[str, Any]],
    target_count: int,
    seed: int = 42,
    max_le18c: float = ERA_MAX_LE18C,
    min_19c: float = ERA_MIN_19C,
    min_20c_21c: float = ERA_MIN_20C_21C,
    max_unknown: float = ERA_MAX_UNKNOWN,
    strict_era: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select up to ``target_count`` real-HW rows satisfying VARIANCE.md era quotas.

    Quotas enforced on selected pool:
      - ``<=18c`` <= ``max_le18c`` (0.45) of known-era pages
      - ``19c`` >= ``min_19c`` (0.20) of known-era pages
      - ``20c_21c`` >= ``min_20c_21c`` (0.35) of known-era pages
      - ``unknown`` <= ``max_unknown`` (0.05) of total pages
    """
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "<=18c": [],
        "19c": [],
        "20c_21c": [],
        "unknown": [],
    }
    for r in rows:
        era = normalize_era(r.get("era"))
        r_copy = dict(r)
        r_copy["era"] = era
        buckets[era].append(r_copy)

    for k in buckets:
        rng.shuffle(buckets[k])

    n_le18 = len(buckets["<=18c"])
    n_19 = len(buckets["19c"])
    n_20 = len(buckets["20c_21c"])
    n_unk = len(buckets["unknown"])
    n_known_avail = n_le18 + n_19 + n_20

    # Maximum known count K that can satisfy 19c >= min_19c and 20c_21c >= min_20c_21c
    k_cap_19 = int(math.floor(n_19 / min_19c)) if min_19c > 0 else n_known_avail
    k_cap_20 = int(math.floor(n_20 / min_20c_21c)) if min_20c_21c > 0 else n_known_avail
    # Also ensure K >= ceil(target_count * (1 - max_unknown)) if possible, else max feasible K
    k_max_feasible = min(n_known_avail, k_cap_19, k_cap_20)
    # With max_unknown=0.05, total T <= floor(K / (1 - max_unknown)), so target K <= target_count
    k_target = min(int(target_count), k_max_feasible)

    if k_target == 0 and n_known_avail > 0:
        if strict_era:
            raise ValueError(
                f"Cannot satisfy VARIANCE.md era quotas with available counts: "
                f"<=18c={n_le18}, 19c={n_19}, 20c_21c={n_20}, unknown={n_unk}"
            )
        # Non-strict fallback when tiny/skewed synthetic test lacks one era
        selected = (buckets["19c"] + buckets["20c_21c"] + buckets["<=18c"])[:target_count]
        return selected, compute_era_report(selected, max_le18c, min_19c, min_20c_21c, max_unknown)

    # Exact integer allocation for K known pages
    c_19 = min(n_19, int(math.ceil(min_19c * k_target)))
    c_20 = min(n_20, int(math.ceil(min_20c_21c * k_target)))
    # If ceiling pushed c_19 + c_20 > k_target, adjust k_target up by <= 1 if within target_count
    if c_19 + c_20 > k_target:
        k_target = min(target_count, c_19 + c_20)
    rem = max(0, k_target - c_19 - c_20)
    c_le18_cap = min(n_le18, int(math.floor(max_le18c * k_target)))
    c_le18 = min(rem, c_le18_cap)
    rem -= c_le18

    # Fill any remaining known slots from 20c_21c then 19c (preserves <=18c cap and >= floors)
    if rem > 0:
        add_20 = min(rem, n_20 - c_20)
        c_20 += add_20
        rem -= add_20
    if rem > 0:
        add_19 = min(rem, n_19 - c_19)
        c_19 += add_19
        rem -= add_19

    k_actual = c_le18 + c_19 + c_20
    # Unknown cap: c_unk / (k_actual + c_unk) <= max_unknown => c_unk <= floor(max_unknown / (1 - max_unknown) * k_actual)
    unk_cap_ratio = int(math.floor((max_unknown / max(1e-6, 1.0 - max_unknown)) * k_actual))
    c_unk = min(n_unk, max(0, int(target_count) - k_actual), unk_cap_ratio)

    selected = (
        buckets["<=18c"][:c_le18]
        + buckets["19c"][:c_19]
        + buckets["20c_21c"][:c_20]
        + buckets["unknown"][:c_unk]
    )
    rng.shuffle(selected)

    report = compute_era_report(selected, max_le18c, min_19c, min_20c_21c, max_unknown)
    if strict_era and not report["era_gates_pass"]:
        raise ValueError(f"VARIANCE.md era balance check failed: {report}")
    return selected, report


def compute_era_report(
    rows: Sequence[Dict[str, Any]],
    max_le18c: float = ERA_MAX_LE18C,
    min_19c: float = ERA_MIN_19C,
    min_20c_21c: float = ERA_MIN_20C_21C,
    max_unknown: float = ERA_MAX_UNKNOWN,
) -> Dict[str, Any]:
    counts = {"<=18c": 0, "19c": 0, "20c_21c": 0, "unknown": 0}
    for r in rows:
        counts[normalize_era(r.get("era"))] += 1
    total = len(rows)
    known = counts["<=18c"] + counts["19c"] + counts["20c_21c"]
    le18_frac = (counts["<=18c"] / known) if known > 0 else 0.0
    c19_frac = (counts["19c"] / known) if known > 0 else 0.0
    c20_frac = (counts["20c_21c"] / known) if known > 0 else 0.0
    unk_frac = (counts["unknown"] / total) if total > 0 else 0.0
    eps = 1e-6
    gates_pass = (
        total > 0
        and known > 0
        and le18_frac <= max_le18c + eps
        and c19_frac >= min_19c - eps
        and c20_frac >= min_20c_21c - eps
        and unk_frac <= max_unknown + eps
    )
    return {
        "total": total,
        "known": known,
        "counts": counts,
        "pct_known": {
            "<=18c": round(100.0 * le18_frac, 2),
            "19c": round(100.0 * c19_frac, 2),
            "20c_21c": round(100.0 * c20_frac, 2),
        },
        "unknown_pct_total": round(100.0 * unk_frac, 2),
        "era_gates_pass": gates_pass,
    }


# ---------------------------------------------------------------------------
# Manifest Loading & Shard Packing
# ---------------------------------------------------------------------------

def iter_jsonl_rows(paths: Sequence[str | Path]) -> Iterable[Dict[str, Any]]:
    for p_str in paths:
        p = Path(p_str)
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        yield obj
                except json.JSONDecodeError:
                    continue


def pack_ssl_shards(
    hw_manifests: Sequence[str | Path],
    digital_manifests: Sequence[str | Path],
    out_dir: str | Path,
    target_hw: int = 25000,
    target_digital: int = 5000,
    long_edge: int = 1024,
    jpeg_quality: int = 82,
    shard_max_bytes: int = 2_000_000_000,
    max_total_bytes: int = 4_800_000_000,
    dedup_hamming: int = 4,
    eval_hamming: int = 6,
    eval_blocklist_dirs: Sequence[str | Path] = (),
    eval_blocklist_manifests: Sequence[str | Path] = (),
    eval_blocklist_hashes: Sequence[str | Path] = (),
    min_staves: int = 1,
    strict_era: bool = False,
    dry_run: bool = False,
    wave_index: int = 0,
    num_waves: int = 1,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full Phase-0 (or Wave-N) SSL shard packing pipeline."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    out_path = Path(out_dir)

    eval_index = load_eval_blocklist_hashes(
        blocklist_dirs=eval_blocklist_dirs,
        blocklist_manifests=eval_blocklist_manifests,
        blocklist_hashes_files=eval_blocklist_hashes,
        hamming_threshold=eval_hamming,
    )

    stats: Dict[str, int] = defaultdict(int)

    # 1. Pre-filter real-HW candidates (read-only metadata pass)
    hw_candidates: List[Dict[str, Any]] = []
    seen_hw_paths: Set[str] = set()
    for row in iter_jsonl_rows(hw_manifests):
        stats["hw_rows_scanned"] += 1
        if not is_commercial_clean(row):
            stats["hw_reject_license"] += 1
            continue
        if is_metadata_cover_or_blank(row, min_staves=min_staves):
            stats["hw_reject_cover_or_blank_meta"] += 1
            continue
        img_str = str(row.get("image") or row.get("path") or "").strip()
        if not img_str or not Path(img_str).is_file():
            stats["hw_reject_missing_file"] += 1
            continue
        norm_p = os.path.normcase(os.path.abspath(img_str))
        if norm_p in seen_hw_paths:
            stats["hw_reject_dup_path"] += 1
            continue
        seen_hw_paths.add(norm_p)
        # Fast pre-check if manifest already carries dhash
        pre_h = parse_dhash_hex(row.get("dhash"))
        if pre_h is not None and eval_index.has_match(pre_h, max_dist=eval_hamming):
            stats["hw_reject_eval_blocklist"] += 1
            continue
        row_clean = dict(row)
        row_clean["_image_path"] = img_str
        row_clean["_pool"] = "real_hw"
        hw_candidates.append(row_clean)

    # Optional wave slicing for 2-wave rolling rotation (e.g. ~190k -> 2 waves <= 20 GB/wave)
    if num_waves > 1:
        rng_wave = random.Random(seed + 997)
        rng_wave.shuffle(hw_candidates)
        hw_candidates = [r for i, r in enumerate(hw_candidates) if (i % num_waves) == wave_index]

    # Compute exact VARIANCE.md per-era targets for target_hw, while keeping full per-era
    # pools as replacement reserves in case individual images fail content/dedup/blocklist gates.
    hw_target_sample, pre_era_report = balance_hw_by_era(
        hw_candidates,
        target_count=target_hw,
        seed=seed,
        strict_era=strict_era,
    )
    era_targets = dict(pre_era_report["counts"])
    hw_era_queues: Dict[str, List[Dict[str, Any]]] = {"<=18c": [], "19c": [], "20c_21c": [], "unknown": []}
    for r in hw_candidates:
        hw_era_queues[normalize_era(r.get("era"))].append(r)
    for k in hw_era_queues:
        rng.shuffle(hw_era_queues[k])

    # 2. Pre-filter digital/printed candidates
    digital_candidates: List[Dict[str, Any]] = []
    seen_dig_paths: Set[str] = set()
    for row in iter_jsonl_rows(digital_manifests):
        stats["digital_rows_scanned"] += 1
        if not is_commercial_clean(row):
            stats["digital_reject_license"] += 1
            continue
        dom = str(row.get("domain") or "").strip().lower()
        if dom and ("hw" in dom or "handwritten" in dom):
            stats["digital_reject_non_printed"] += 1
            continue
        if is_metadata_cover_or_blank(row, min_staves=min_staves):
            stats["digital_reject_cover_or_blank_meta"] += 1
            continue
        img_str = str(row.get("image") or row.get("path") or "").strip()
        if not img_str or not Path(img_str).is_file():
            stats["digital_reject_missing_file"] += 1
            continue
        norm_p = os.path.normcase(os.path.abspath(img_str))
        if norm_p in seen_dig_paths:
            stats["digital_reject_dup_path"] += 1
            continue
        seen_dig_paths.add(norm_p)
        row_clean = dict(row)
        row_clean["_image_path"] = img_str
        row_clean["_pool"] = "digital"
        digital_candidates.append(row_clean)

    rng.shuffle(digital_candidates)
    oversample_dig = int(math.ceil(target_digital * 1.15)) if target_digital > 0 else 0
    digital_selected = digital_candidates[:oversample_dig]

    # 3. Verify images, compute 64-bit dHash, dedup, eval-blocklist check, resize & pack into uncompressed .tar shards
    dedup_index = HammingIndex64(max_dist=dedup_hamming)
    accepted_hw_rows: List[Dict[str, Any]] = []
    accepted_dig_rows: List[Dict[str, Any]] = []

    if not dry_run:
        out_path.mkdir(parents=True, exist_ok=True)

    shard_idx = 0
    current_tar: Optional[tarfile.TarFile] = None
    current_shard_bytes = 0
    current_shard_count = 0
    total_written_bytes = 0
    shards_meta: List[Dict[str, Any]] = []
    budget_hit = False

    def _open_next_shard() -> None:
        nonlocal shard_idx, current_tar, current_shard_bytes, current_shard_count
        if current_tar is not None:
            current_tar.close()
            shards_meta[-1]["bytes"] = current_shard_bytes
            shards_meta[-1]["num_samples"] = current_shard_count
        shard_name = f"ssl_phase0_w{wave_index}_shard_{shard_idx:05d}.tar"
        shard_file = out_path / shard_name
        current_tar = tarfile.open(shard_file, mode="w")  # uncompressed WebDataset .tar
        current_shard_bytes = 0
        current_shard_count = 0
        shards_meta.append({"name": shard_name, "path": str(shard_file), "bytes": 0, "num_samples": 0})
        shard_idx += 1

    def _process_pool(
        pool_rows: List[Dict[str, Any]],
        pool_name: str,
        limit: int,
        per_era_limits: Optional[Dict[str, int]] = None,
    ) -> List[Dict[str, Any]]:
        nonlocal current_shard_bytes, current_shard_count, total_written_bytes, budget_hit
        kept: List[Dict[str, Any]] = []
        era_kept: Dict[str, int] = defaultdict(int)
        for row in pool_rows:
            if len(kept) >= limit or budget_hit:
                break
            row_era = normalize_era(row.get("era"))
            if per_era_limits is not None and era_kept[row_era] >= per_era_limits.get(row_era, 0):
                continue
            img_p = Path(row["_image_path"])
            try:
                with Image.open(img_p) as raw_im:
                    raw_im.load()
                    ok_content, reason = check_image_is_valid_score_page(raw_im)
                    if not ok_content:
                        stats[f"{pool_name}_reject_{reason}"] += 1
                        continue
                    h64 = compute_dhash64(raw_im)
                    if eval_index.has_match(h64, max_dist=eval_hamming):
                        stats[f"{pool_name}_reject_eval_blocklist"] += 1
                        continue
                    if dedup_index.has_match(h64, max_dist=dedup_hamming):
                        stats[f"{pool_name}_reject_dhash_dedup"] += 1
                        continue
                    jpg_bytes, nw, nh = resize_and_encode_jpeg(raw_im, long_edge=long_edge, jpeg_quality=jpeg_quality)
            except Exception:
                stats[f"{pool_name}_reject_decode_error"] += 1
                continue

            sample_key = f"{pool_name}_{len(kept):06d}_{dhash_to_hex(h64)}"
            meta = {
                "key": sample_key,
                "pool": pool_name,
                "era": normalize_era(row.get("era")),
                "source": str(row.get("source") or row.get("source_repo") or "unknown"),
                "work_id": str(row.get("work_id") or row.get("group") or sample_key),
                "page_idx": row.get("page_idx"),
                "license_spdx": str(row.get("license_spdx") or row.get("license") or "PDM-1.0"),
                "dhash": dhash_to_hex(h64),
                "width": nw,
                "height": nh,
                "n_staves": row.get("n_staves"),
            }
            meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
            # Tar record overhead (~1024 bytes per 2 members)
            entry_bytes = len(jpg_bytes) + len(meta_bytes) + 1024
            if total_written_bytes + entry_bytes > max_total_bytes:
                budget_hit = True
                stats["stopped_by_max_total_bytes"] += 1
                break

            dedup_index.add(h64)
            kept.append(meta)
            era_kept[row_era] += 1

            if not dry_run:
                if current_tar is None or (current_shard_bytes + entry_bytes > shard_max_bytes and current_shard_count > 0):
                    _open_next_shard()
                assert current_tar is not None

                ti_jpg = tarfile.TarInfo(name=f"{sample_key}.jpg")
                ti_jpg.size = len(jpg_bytes)
                current_tar.addfile(ti_jpg, io.BytesIO(jpg_bytes))

                ti_json = tarfile.TarInfo(name=f"{sample_key}.json")
                ti_json.size = len(meta_bytes)
                current_tar.addfile(ti_json, io.BytesIO(meta_bytes))

                current_shard_bytes += entry_bytes
                current_shard_count += 1
            total_written_bytes += entry_bytes

        return kept

    try:
        # Interleave real-HW era queues round-robin so shard ordering is era-balanced
        hw_interleaved: List[Dict[str, Any]] = []
        era_order = ("20c_21c", "19c", "<=18c", "unknown")
        max_q = max((len(v) for v in hw_era_queues.values()), default=0)
        for i in range(max_q):
            for ek in era_order:
                if i < len(hw_era_queues[ek]):
                    hw_interleaved.append(hw_era_queues[ek][i])
        accepted_hw_rows = _process_pool(hw_interleaved, "real_hw", target_hw, per_era_limits=era_targets)
        accepted_dig_rows = _process_pool(digital_selected, "digital", target_digital)
    finally:
        if current_tar is not None:
            current_tar.close()
            shards_meta[-1]["bytes"] = current_shard_bytes
            shards_meta[-1]["num_samples"] = current_shard_count

    final_hw_era_report = compute_era_report(accepted_hw_rows)
    elapsed_s = round(time.perf_counter() - t0, 2)

    summary = {
        "dry_run": bool(dry_run),
        "wave_index": int(wave_index),
        "num_waves": int(num_waves),
        "target_hw": int(target_hw),
        "target_digital": int(target_digital),
        "packed_hw": len(accepted_hw_rows),
        "packed_digital": len(accepted_dig_rows),
        "packed_total": len(accepted_hw_rows) + len(accepted_dig_rows),
        "long_edge": int(long_edge),
        "jpeg_quality": int(jpeg_quality),
        "shard_max_bytes": int(shard_max_bytes),
        "max_total_bytes": int(max_total_bytes),
        "total_bytes": int(total_written_bytes),
        "total_gb": round(total_written_bytes / (1024.0 ** 3), 4),
        "avg_kb_per_page": round(
            (total_written_bytes / 1024.0) / max(1, len(accepted_hw_rows) + len(accepted_dig_rows)), 2
        ),
        "budget_hit": bool(budget_hit),
        "eval_blocklist_size": len(eval_index),
        "eval_hamming_threshold": int(eval_hamming),
        "dedup_hamming_threshold": int(dedup_hamming),
        "pre_pack_hw_era_report": pre_era_report,
        "final_hw_era_report": final_hw_era_report,
        "filter_stats": dict(stats),
        "shards": shards_meta,
        "elapsed_s": elapsed_s,
    }
    if not dry_run:
        (out_path / "pack_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pack Phase-0 (or Wave-N) SSL WebDataset .tar shards with dHash dedup, eval blocklist, and VARIANCE.md era balance."
    )
    p.add_argument(
        "--hw-manifests",
        nargs="+",
        default=[r"D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest.jsonl"],
        help="Read-only real-HW JSONL manifest(s)",
    )
    p.add_argument(
        "--digital-manifests",
        nargs="*",
        default=[r"D:\tmp\uni_fullpage_iter24.jsonl"],
        help="Read-only digital/printed score JSONL manifest(s)",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default=r"D:\tmp\mega_corpus_200gb\ssl_phase0_shards",
        help="Output directory for uncompressed WebDataset .tar shards",
    )
    p.add_argument("--target-hw", type=int, default=25000, help="Target real-HW pages (default: 25000)")
    p.add_argument("--target-digital", type=int, default=5000, help="Target digital/printed pages (default: 5000)")
    p.add_argument("--long-edge", type=int, default=1024, help="Max long-edge pixel dimension (default: 1024)")
    p.add_argument("--jpeg-quality", type=int, default=82, help="JPEG quality (default: 82)")
    p.add_argument("--shard-max-bytes", type=int, default=2_000_000_000, help="Max bytes per .tar shard (default: 2.0 GB)")
    p.add_argument("--max-total-bytes", type=int, default=4_800_000_000, help="Total HF budget cap in bytes (default: 4.8 GB for Phase-0; 20 GB for rolling wave)")
    p.add_argument("--dedup-hamming", type=int, default=4, help="64-bit dHash dedup Hamming threshold (default: 4)")
    p.add_argument("--eval-hamming", type=int, default=6, help="Eval blocklist 64-bit dHash Hamming threshold (default: 6)")
    p.add_argument("--eval-blocklist-dirs", nargs="*", default=[], help="Directories of suite31_hw / NorthStar HWM eval images to exclude")
    p.add_argument("--eval-blocklist-manifests", nargs="*", default=[], help="JSON/JSONL eval manifests to exclude")
    p.add_argument("--eval-blocklist-hashes", nargs="*", default=[], help="Precomputed eval dHash JSON files to exclude")
    p.add_argument("--min-staves", type=int, default=1, help="Minimum n_staves metadata gate (default: 1)")
    p.add_argument("--strict-era", action="store_true", help="Fail if VARIANCE.md era balance quotas cannot be satisfied")
    p.add_argument("--wave-index", type=int, default=0, help="Rolling wave index (0-based) for multi-wave scaling")
    p.add_argument("--num-waves", type=int, default=1, help="Total rolling waves (default: 1 for Phase-0; 2 for ~190k)")
    p.add_argument("--dry-run", action="store_true", help="Validate manifests, dedup, blocklist, and era balance without writing .tar shards")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    summary = pack_ssl_shards(
        hw_manifests=args.hw_manifests,
        digital_manifests=args.digital_manifests,
        out_dir=args.out_dir,
        target_hw=args.target_hw,
        target_digital=args.target_digital,
        long_edge=args.long_edge,
        jpeg_quality=args.jpeg_quality,
        shard_max_bytes=args.shard_max_bytes,
        max_total_bytes=args.max_total_bytes,
        dedup_hamming=args.dedup_hamming,
        eval_hamming=args.eval_hamming,
        eval_blocklist_dirs=args.eval_blocklist_dirs,
        eval_blocklist_manifests=args.eval_blocklist_manifests,
        eval_blocklist_hashes=args.eval_blocklist_hashes,
        min_staves=args.min_staves,
        strict_era=args.strict_era,
        dry_run=args.dry_run,
        wave_index=args.wave_index,
        num_waves=args.num_waves,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Strictly Gated Real-HW High-Confidence Pseudo-Label Harvester (Noisy Student).

Runs a trained UniOMR / UniOMRv2 (e.g. ``PatchMerger1x2``) teacher checkpoint
over verified commercial-safe real handwritten manuscript indexes
(``verified_hw_index.jsonl``, ``verified_20c21c_index.jsonl``) and emits a
training-ready, ``--resume``-safe full-page manifest
(``manifest_real_hw_pseudo.jsonl`` + per-system canonical bekern ``.txt`` files).

Every kept page MUST pass ALL anti-hallucination, quality, confidence,
commercial-purity, and zero-eval-leakage gates:
  1. Pre-decode: ``passed`` & ``is_music`` & not ``synthetic`` & not
     ``is_double_spread``, commercial-safe provenance (rejects ``gallica``,
     ``bnf``, ``debussy``, ``cvc-muscima``, ``openewld``, ``NC``), and zero
     overlap with ``EvalLeakageGuard`` (suite31_hw, gate20, OMR-NorthStar) +
     perceptual dhash distance check.
  2. Decode: ``--use-grammar --use-mtp-spec --bf16 --no-cudnn`` with per-page
     ``torch.cuda.empty_cache()``.
  3. Clean termination: ``hit_eos == True`` (not truncated at ``--max-len``).
  4. High confidence: ``mtp_acc >= --min-mtp-acc`` (default ``0.93``) AND
     ``mean_token_logprob >= --min-mean-logprob`` (default ``-0.09``).
  5. Canonicalization & Vocab: ``bekern_canon`` idempotent AND ``0`` OOV tokens
     vs ``web/models/iter15/vocab.json``.
  6. Strict ``assembly-serialize.exe bekern-decode`` (``rc == 0``, NO
     ``--lenient``) producing valid non-empty note JSON.
  7. Non-degenerate music gates: ``>= 2`` systems, ``>= 4`` measures,
     ``>= 25`` note tokens, rest-bar fraction ``<= 0.35``, visual ``n_bars >= 4``
     (computed inline via ``hw_bar_sanity_check`` when missing from index),
     ``abs(pred_total_staves - visual_n_staves) <= max(1, int(0.15 * visual_n_staves))``,
     anti-repetition / degenerate-loop gates, and printed-score contamination guard.
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
        "max_split_size_mb:128" if sys.platform == "win32" else "expandable_segments:True"
    )

import numpy as np
from PIL import Image
import torch

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_canon  # noqa: E402
import bekern_full  # noqa: E402
import eval_sys_gate as esg  # noqa: E402
import eval_uni_suite31 as ev  # noqa: E402
from fingerprint_harvester import EvalLeakageGuard  # noqa: E402
import uni_omr  # noqa: E402


DEFAULT_OUT_DIR = Path(r"D:\tmp\real-hw-pseudolabels-v1")
DEFAULT_VOCAB_PATH = _REPO_ROOT / "web" / "models" / "iter15" / "vocab.json"
DEFAULT_DOMAIN = "real_hw_pseudo"
DEFAULT_SOURCE_TAG = "noisy_student_patchmerger1x2_v1"

CLOSING_BARLINES = frozenset(
    {"bar", "bar-double", "bar-light-heavy", "bar-repeat-right"}
)
PITCH_STEPS = frozenset({"A", "B", "C", "D", "E", "F", "G"})
OCTAVES = frozenset({"0", "1", "2", "3", "4", "5", "6", "7", "8"})
REST_TOKENS = frozenset({"rest", "bar-rest"})

# Substring/regex blockers for quarantined or non-commercial provenance.
_FORBIDDEN_SUBSTRINGS: Tuple[str, ...] = (
    "gallica",
    "debussy",
    "cvc-muscima",
    "cvc_muscima",
    "muscima",
    "openewld",
    "doremi",
    "btv1b",
    "cc-by-3.0",
    "non-commercial",
    "noncommercial",
    "all rights reserved",
    "in copyright",
)
_FORBIDDEN_REGEXES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("bnf", re.compile(r"(?<![a-z0-9])bnf(?![a-z0-9])", re.I)),
    ("nc_license", re.compile(r"(?:by[-_ ]?nc|(?<![a-z0-9])nc(?![a-z0-9]))", re.I)),
)

# Printed-score contamination blockers (Polish songbooks, IA engraved sheet music, etc.)
_PRINTED_SUSPECT_SUBDIRS: Tuple[str, ...] = ("folk_choral_jazz",)
_PRINTED_EDITION_RE: re.Pattern[str] = re.compile(
    r"(?:śpiewnik|spiewnik|songbook|verlag|edition|engraved|printed)", re.I
)

# Noisy archives hard-banned by default (high printed/non-music contamination).
# Opt back in via ``--include-noisy-archives``.
_HARD_BANNED_ARCHIVES: frozenset[str] = frozenset(
    {
        "e_manuscripta",
        "commons_wikimedia",
        "wikimedia_commons",
        "internet_archive",
        "nifc-polish-hw",
    }
)

# Verified historical manuscript archives prioritized before sampling ``--limit``.
_VERIFIED_MANUSCRIPT_ARCHIVES: frozenset[str] = frozenset(
    {
        "rism_hw",
        "rism_iiif",
        "slub_dresden",
        "rism-pdm-hw",
        "rism-gold-multicanvas",
        "pdm-openscore-hw",
        "pdm-openscore-sq-hw",
        "onb_vienna",
        "contemporary_21c",
        "bach_digital",
        "beethoven_haus",
        "morgan_library",
        "loc_20c",
        "nypl",
        "houghton",
        "bsb_munich",
        "bsb_mdz",
    }
)

# Front-matter canvas suffixes (covers, marbled endpapers, title pages) that require
# stricter paper uniformity verification (and are excluded for slub_dresden by default).
_FRONTMATTER_CANVAS_RE: re.Pattern[str] = re.compile(
    r"_c0*0[012](?:\.[^./\\]+)?$", re.I
)
_SLUB_EXCLUDED_CANVAS_RE: re.Pattern[str] = re.compile(
    r"_c0*0[012]\.(?:jpg|jpeg|png|tif|tiff)$", re.I
)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class IndexCandidate:
    """Normalized candidate page from any verified HW JSONL index."""

    image_path: str
    archive: str
    license: str
    n_staves: Optional[int] = None
    n_bars: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    dhash: Optional[str] = None
    eval_min_dhash_dist: Optional[int] = None
    composer: str = ""
    title: str = ""
    era: str = ""
    style_bucket: str = ""
    passed: bool = True
    is_music: bool = True
    synthetic: bool = False
    is_double_spread: bool = False
    index_file: str = ""


@dataclass
class DecodeResult:
    """Model decode output and confidence metrics for a single page."""

    raw_tokens: List[str]
    hit_eos: bool
    mtp_acc: float
    mean_token_logprob: Optional[float]
    n_generated_tokens: int = 0
    elapsed_secs: float = 0.0
    max_len: Optional[int] = None


@dataclass
class HarvestGateConfig:
    """Strict quality, confidence, and purity thresholds."""

    min_mtp_acc: float = 0.93
    min_mean_logprob: float = -0.09
    min_systems: int = 2
    min_measures: int = 4
    min_notes: int = 25
    max_rest_bar_frac: float = 0.35
    min_eval_dhash_dist: int = 8
    sys_count_tol: float = 1.0
    total_staves_frac_tol: float = 0.15
    min_visual_bars: int = 4
    max_consec_4gram_jaccard: float = 0.75
    exclude_printed_suspects: bool = True
    include_noisy_archives: bool = False
    min_image_dim: int = 500
    max_median_saturation: float = 0.35
    max_colorfulness: float = 55.0
    min_median_luminance: float = 80.0
    max_interior_dark_frac: float = 0.42
    max_pure_white_frac: float = 0.65
    min_bg_lum_std_for_white: float = 3.0
    enable_printed_visual_gate: bool = True
    printed_vert_edge_min: float = 0.142
    printed_mid_gray_max: float = 0.095
    max_intra_sys_ident_bars: int = 2
    max_intra_sys_sim_bars: int = 3
    intra_sys_sim_jaccard: float = 0.85
    max_repeated_pitch_run_bar_frac: float = 0.40
    repeated_pitch_run_min_len: int = 4
    repeated_pitch_run_bar_note_frac: float = 0.50
    tail_2bar_jaccard: float = 0.85
    tail_2bar_transposed_tok_jaccard: float = 0.65
    tail_2bar_transposed_rhythm_jaccard: float = 0.92
    max_cross_sys_bar_copy_frac: float = 0.50
    cross_sys_bar_copy_jaccard: float = 0.85
    max_dup_voice_bar_frac: float = 0.70
    min_dup_voice_bars: int = 3
    intra_manifest_dhash_max_dist: int = 12


# ---------------------------------------------------------------------------
# Pure Helpers (CPU-Testable)
# ---------------------------------------------------------------------------


def load_vocab(vocab_path: Path | str = DEFAULT_VOCAB_PATH) -> Set[str]:
    """Load allowed token vocabulary from ``vocab.json``."""
    payload = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("vocab"), list):
        return {str(t) for t in payload["vocab"]}
    if isinstance(payload, list):
        return {str(t) for t in payload}
    raise ValueError(f"Unsupported vocab.json format at {vocab_path}")


def resolve_harvest_vocab(
    vocab_path: Path | str = DEFAULT_VOCAB_PATH,
    vocab_size: Optional[int] = None,
) -> Tuple[Set[str], bool]:
    """Resolve allowed vocab set and ``is_bekern_full`` flag from checkpoint ``vocab_size``."""
    if vocab_size is not None and bekern_full.is_bekern_full_vocab_size(int(vocab_size)):
        return set(bekern_full.FULL_VOCAB[: int(vocab_size)]), True
    return load_vocab(vocab_path), False


def _opt_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def parse_index_row(raw: Dict[str, Any], index_file: str = "") -> Optional[IndexCandidate]:
    """Normalize a row from ``verified_hw_index.jsonl`` or ``verified_20c21c_index.jsonl``."""
    img = str(raw.get("image_path") or raw.get("path") or raw.get("image") or "").strip()
    if not img:
        return None
    archive = str(raw.get("archive") or raw.get("source") or "unknown").strip() or "unknown"
    raw_lic = str(raw.get("license") or "").strip()
    # Never silently fabricate a public-domain license when omitted; return "UNKNOWN"
    # so commercial allowlists reject unverified rows by default.
    lic = raw_lic if raw_lic else "UNKNOWN"
    return IndexCandidate(
        image_path=img,
        archive=archive,
        license=lic,
        n_staves=_opt_int(raw.get("n_staves")),
        n_bars=_opt_int(
            raw.get("n_bars_detected")
            if raw.get("n_bars_detected") is not None
            else raw.get("n_bars")
        ),
        width=_opt_int(raw.get("width") if raw.get("width") is not None else raw.get("orig_w")),
        height=_opt_int(raw.get("height") if raw.get("height") is not None else raw.get("orig_h")),
        dhash=(str(raw.get("dhash") or raw.get("dhash_hex") or "").strip() or None),
        eval_min_dhash_dist=_opt_int(raw.get("eval_min_dhash_dist")),
        composer=str(raw.get("composer") or "").strip(),
        title=str(raw.get("title") or "").strip(),
        era=str(raw.get("era") or "").strip(),
        style_bucket=str(raw.get("style_bucket") or "").strip(),
        passed=bool(raw.get("passed", True)),
        is_music=bool(raw.get("is_music", True)),
        synthetic=bool(raw.get("synthetic", False)),
        is_double_spread=bool(raw.get("is_double_spread", False)),
        index_file=str(index_file),
    )


def _norm_path_key(path_str: str) -> str:
    return path_str.replace("\\", "/").strip().lower()


def load_index_candidates(
    index_paths: Sequence[Path | str],
    limit: Optional[int] = None,
) -> List[IndexCandidate]:
    """Load and deduplicate candidates across one or more verified JSONL indexes."""
    out: List[IndexCandidate] = []
    seen: Set[str] = set()
    for idx_path in index_paths:
        p = Path(idx_path)
        if not p.is_file():
            raise FileNotFoundError(f"Index JSONL not found: {p}")
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                cand = parse_index_row(obj, index_file=str(p))
                if cand is None:
                    continue
                key = _norm_path_key(cand.image_path)
                if key in seen:
                    continue
                seen.add(key)
                out.append(cand)
                if limit is not None and len(out) >= int(limit):
                    return out
    return out


def check_commercial_purity(cand: IndexCandidate) -> Tuple[bool, str]:
    """Return ``(True, "ok")`` iff candidate provenance is commercial-safe."""
    if cand.synthetic:
        return False, "synthetic_image"

    fields_to_check = (
        ("image_path", cand.image_path),
        ("archive", cand.archive),
        ("license", cand.license),
        ("composer", cand.composer),
        ("title", cand.title),
        ("era", cand.era),
        ("style_bucket", cand.style_bucket),
    )
    for field_name, val in fields_to_check:
        if not val:
            continue
        low = val.lower()
        for tok in _FORBIDDEN_SUBSTRINGS:
            if tok in low:
                return False, f"commercial_forbidden:{tok}@{field_name}"
        for tag, pat in _FORBIDDEN_REGEXES:
            if pat.search(val):
                return False, f"commercial_forbidden:{tag}@{field_name}"
    return True, "ok"


def check_eval_leakage(
    cand: IndexCandidate,
    guard: Optional[EvalLeakageGuard],
    min_eval_dhash_dist: int = 8,
) -> Tuple[bool, str]:
    """Return ``(True, "ok")`` iff candidate has zero overlap with eval benchmarks."""
    if cand.eval_min_dhash_dist is not None and cand.eval_min_dhash_dist < int(min_eval_dhash_dist):
        return False, f"eval_dhash_too_close({cand.eval_min_dhash_dist}<{min_eval_dhash_dist})"

    if guard is not None:
        p = Path(cand.image_path)
        identifiers = [
            cand.image_path,
            p.stem,
            p.name,
            cand.title,
            cand.composer,
            f"{cand.composer} {cand.title}".strip(),
        ]
        leaked, reason = guard.check(*identifiers)
        if leaked:
            return False, f"eval_leakage:{reason}"
    return True, "ok"


def resolve_effective_archive(cand: IndexCandidate) -> str:
    """Resolve the specific sub-archive name (unwrapping generic ``archives_pd``)."""
    arch = cand.archive.strip().lower() or "unknown"
    norm_path = _norm_path_key(cand.image_path)
    parts = [p for p in norm_path.split("/") if p]
    if arch in ("archives_pd", "unknown") and len(parts) >= 2:
        parent = parts[-2].lower()
        if parent not in ("images", "pages", "scans", "train_pages"):
            return parent
    return arch


def check_noisy_archive(cand: IndexCandidate) -> Tuple[bool, str]:
    """Enforce default pure-manuscript archive whitelist and hard-bans.

    Allowed by default:
      - 50k: ``rism_hw``, ``rism_iiif``, ``slub_dresden`` (excl. ``_c0000/_c0001/_c0002``),
        ``rism-pdm-hw`` (``n_bars >= 5``), ``rism-gold-multicanvas``, ``pdm-openscore-hw``,
        ``pdm-openscore-sq-hw``, ``nifc-polish-hw``.
      - 20c21c: ``onb_vienna``, ``contemporary_21c``, ``slub_dresden`` (``rism20c_*``),
        and ``polona_pl`` ONLY in ``early20c_modernist`` with ``polona20c_*`` filenames.
    Hard-banned by default: ``e_manuscripta``, ``50k:polona_pl``, ``20c21c:polona_pl`` outside
    ``early20c_modernist``/``polona20c_*``, ``commons_wikimedia``, ``wikimedia_commons``,
    and ``internet_archive``.
    """
    eff_arch = resolve_effective_archive(cand)
    norm_path = _norm_path_key(cand.image_path)
    path_parts = set(p for p in norm_path.split("/") if p)
    fname = Path(cand.image_path).name.lower()

    for banned in _HARD_BANNED_ARCHIVES:
        if eff_arch == banned or banned in path_parts:
            return False, f"noisy_archive:{banned}"

    if eff_arch == "polona_pl" or "polona_pl" in path_parts:
        is_early20c = (
            cand.style_bucket.strip().lower() == "early20c_modernist"
            or cand.era.strip().lower() == "early20c_modernist"
            or "early20c_modernist" in path_parts
        )
        if is_early20c and fname.startswith("polona20c_"):
            return True, "ok"
        return False, "noisy_archive:polona_pl"

    if eff_arch == "slub_dresden" or "slub_dresden" in path_parts:
        if _SLUB_EXCLUDED_CANVAS_RE.search(fname):
            return False, f"slub_frontmatter_canvas:{fname}"

    return True, "ok"


def filter_and_prioritize_candidates(
    candidates: Sequence[IndexCandidate],
    *,
    include_noisy_archives: bool = False,
) -> List[IndexCandidate]:
    """Filter out noisy archives (unless opted in) and prioritize verified manuscript archives."""
    priority: List[IndexCandidate] = []
    other: List[IndexCandidate] = []
    for cand in candidates:
        if not include_noisy_archives:
            ok_arch, _ = check_noisy_archive(cand)
            if not ok_arch:
                continue
        eff_arch = resolve_effective_archive(cand)
        if eff_arch in _VERIFIED_MANUSCRIPT_ARCHIVES:
            priority.append(cand)
        else:
            other.append(cand)
    return priority + other


def sample_candidates_with_archive_cap(
    candidates: Sequence[IndexCandidate],
    limit: Optional[int],
    max_archive_frac: float = 0.35,
) -> List[IndexCandidate]:
    """Sample up to ``limit`` candidates while capping any single archive at ``max_archive_frac``."""
    if limit is None or int(limit) <= 0:
        return list(candidates)
    lim = int(limit)
    frac = float(max_archive_frac)
    if frac <= 0.0 or frac >= 1.0:
        return list(candidates[:lim])
    cap = max(1, int(lim * frac))
    out: List[IndexCandidate] = []
    per_archive: Dict[str, int] = {}
    for cand in candidates:
        arch = resolve_effective_archive(cand)
        if per_archive.get(arch, 0) >= cap:
            continue
        out.append(cand)
        per_archive[arch] = per_archive.get(arch, 0) + 1
        if len(out) >= lim:
            break
    return out


def compute_dhash_hex(pil_im: Image.Image) -> str:
    """Compute a 64-bit horizontal difference hash (16-char lowercase hex)."""
    small = pil_im.convert("L").resize((9, 8), Image.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).reshape(-1)
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def dhash_hamming_distance(h1: Optional[str], h2: Optional[str]) -> Optional[int]:
    """Return Hamming distance between two hex dHashes, or ``None`` if invalid."""
    if not h1 or not h2:
        return None
    try:
        v1 = int(str(h1).strip(), 16)
        v2 = int(str(h2).strip(), 16)
    except ValueError:
        return None
    return (v1 ^ v2).bit_count()


def is_near_duplicate_dhash(
    cand_dhash: Optional[str],
    accepted_dhashes: Sequence[str],
    max_hamming_dist: int = 10,
) -> Tuple[bool, Optional[int]]:
    """Return ``(True, min_dist)`` if ``cand_dhash`` is within ``<= max_hamming_dist``."""
    if not cand_dhash or not accepted_dhashes:
        return False, None
    min_dist: Optional[int] = None
    for existing in accepted_dhashes:
        d = dhash_hamming_distance(cand_dhash, existing)
        if d is None:
            continue
        if min_dist is None or d < min_dist:
            min_dist = d
        if d <= int(max_hamming_dist):
            return True, d
    return False, min_dist


def check_visual_pre_decode_gates(
    pil_im: Image.Image,
    *,
    image_path: str = "",
    title: str = "",
    cfg: Optional[HarvestGateConfig] = None,
) -> Tuple[List[str], Dict[str, float]]:
    """Fast CPU/PIL/numpy pre-decode rejectors for non-music, digital typeset, and printed scans.

    Checks:
      1. Digital-typeset / low-res gate: ``.gif`` title/filename, ``min(W, H) < 500``,
         pure-white synthetic bitmaps (``>65%`` RGB>=250 AND background luminance std ``<3.0``).
      2. Paper/color gate: median HSV saturation ``>0.35``, Hasler-Susstrunk colorfulness
         ``>55.0``, median luminance ``<80``, interior dark area ``>42%``, plus stricter
         front-matter (``_c0000/_c0001/_c0002``) paper uniformity check.
      3. Printed-vs-HW visual heuristic gate: crisp vertical-edge fraction (``>=0.142``)
         combined with low mid-gray ink-transition fraction (``<=0.095``).
    """
    gcfg = cfg or HarvestGateConfig()
    reasons: List[str] = []
    w, h = pil_im.size

    if image_path.lower().endswith(".gif") or ".gif" in title.lower():
        reasons.append("digital_typeset:gif")
    if min(w, h) < int(gcfg.min_image_dim):
        reasons.append(f"low_res({w}x{h}<{gcfg.min_image_dim})")

    rgb = np.asarray(pil_im.convert("RGB"), dtype=np.float32)
    step = max(1, max(w, h) // 512)
    sub = rgb[::step, ::step, :]

    lum = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
    med_lum = float(np.median(lum))

    cmax = sub.max(axis=-1)
    cmin = sub.min(axis=-1)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
    med_sat = float(np.median(sat))
    p90_sat = float(np.percentile(sat, 90))

    rg = sub[..., 0] - sub[..., 1]
    yb = 0.5 * (sub[..., 0] + sub[..., 1]) - sub[..., 2]
    colorfulness = float(
        np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
        + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    )
    pure_white_frac = float(
        np.mean((sub[..., 0] >= 250.0) & (sub[..., 1] >= 250.0) & (sub[..., 2] >= 250.0))
    )
    bg_mask = lum >= np.percentile(lum, 50)
    bg_lum_std = float(np.std(lum[bg_mask])) if np.any(bg_mask) else 0.0

    if med_sat > float(gcfg.max_median_saturation):
        reasons.append(f"paper_high_saturation({med_sat:.3f}>{gcfg.max_median_saturation})")
    if colorfulness > float(gcfg.max_colorfulness):
        reasons.append(f"paper_high_colorfulness({colorfulness:.1f}>{gcfg.max_colorfulness})")
    if med_lum < float(gcfg.min_median_luminance):
        reasons.append(f"paper_too_dark({med_lum:.1f}<{gcfg.min_median_luminance})")

    if image_path and _FRONTMATTER_CANVAS_RE.search(Path(image_path).name):
        if bg_lum_std > 12.0 or med_lum < 120.0 or p90_sat > 0.40:
            reasons.append(
                f"frontmatter_non_paper(bg_std={bg_lum_std:.1f},lum={med_lum:.1f},p90_sat={p90_sat:.2f})"
            )

    if (
        pure_white_frac > float(gcfg.max_pure_white_frac)
        and bg_lum_std < float(gcfg.min_bg_lum_std_for_white)
    ):
        reasons.append(
            f"digital_typeset_pure_white(white={pure_white_frac:.3f},bg_std={bg_lum_std:.2f})"
        )

    # Interior 80% grayscale analysis (ignores black archival scan borders).
    gray_full = np.asarray(pil_im.convert("L"), dtype=np.float32)
    y0, y1 = int(h * 0.10), max(int(h * 0.10) + 16, int(h * 0.90))
    x0, x1 = int(w * 0.10), max(int(w * 0.10) + 16, int(w * 0.90))
    crop = gray_full[y0:min(h, y1), x0:min(w, x1)]
    ch, cw = crop.shape
    scale = min(1.0, 1000.0 / max(1, max(cw, ch)))
    nw, nh = max(32, int(cw * scale)), max(32, int(ch * scale))
    g = np.asarray(
        Image.fromarray(crop.astype(np.uint8)).resize((nw, nh), Image.BILINEAR),
        dtype=np.float32,
    )

    bg_p80 = float(np.percentile(g, 80))
    thr = bg_p80 - max(25.0, 0.25 * bg_p80)
    ink = g < thr
    interior_dark_frac = float(np.mean(ink))
    if interior_dark_frac > float(gcfg.max_interior_dark_frac):
        reasons.append(
            f"paper_excessive_dark_area({interior_dark_frac:.3f}>{gcfg.max_interior_dark_frac})"
        )

    ink_vals = g[ink]
    bg_vals = g[~ink]
    if len(ink_vals) > 50 and len(bg_vals) > 50:
        med_bg = float(np.median(bg_vals))
        med_ink = float(np.median(ink_vals))
        contrast = med_bg - med_ink
        mid_lo = med_ink + 0.25 * contrast
        mid_hi = med_bg - 0.25 * contrast
        mid_gray_frac = (
            float(np.mean((g >= mid_lo) & (g <= mid_hi))) if mid_hi > mid_lo else 1.0
        )
    else:
        mid_gray_frac = 1.0

    gx = np.diff(g, axis=1)[:-1, :]
    gy = np.diff(g, axis=0)[:, :-1]
    mag = np.hypot(gx, gy)
    strong_thr = max(12.0, float(np.percentile(mag, 90)))
    strong = mag > strong_thr
    if np.any(strong):
        deg = np.degrees(np.abs(np.arctan2(np.abs(gy[strong]), np.abs(gx[strong]))))
        vert_edge_frac = float(np.mean(deg < 10.0))
    else:
        vert_edge_frac = 0.0

    if (
        bool(gcfg.enable_printed_visual_gate)
        and vert_edge_frac >= float(gcfg.printed_vert_edge_min)
        and mid_gray_frac <= float(gcfg.printed_mid_gray_max)
    ):
        reasons.append(
            f"printed_visual_heuristic(ve={vert_edge_frac:.3f},mid={mid_gray_frac:.3f})"
        )

    metrics = {
        "width": float(w),
        "height": float(h),
        "med_lum": round(med_lum, 2),
        "med_sat": round(med_sat, 4),
        "p90_sat": round(p90_sat, 4),
        "colorfulness": round(colorfulness, 2),
        "pure_white_frac": round(pure_white_frac, 4),
        "bg_lum_std": round(bg_lum_std, 3),
        "interior_dark_frac": round(interior_dark_frac, 4),
        "vert_edge_frac": round(vert_edge_frac, 4),
        "mid_gray_frac": round(mid_gray_frac, 4),
    }
    return reasons, metrics


def check_printed_score_contamination(cand: IndexCandidate) -> Tuple[bool, str]:
    """Reject printed-score suspect subdirs and printed-edition metadata titles."""
    norm_path = _norm_path_key(cand.image_path)
    arch_low = cand.archive.lower()
    bucket_low = cand.style_bucket.lower()
    for sub in _PRINTED_SUSPECT_SUBDIRS:
        if sub in norm_path or sub in arch_low or sub in bucket_low:
            return False, f"printed_suspect:{sub}"
    if cand.title:
        m = _PRINTED_EDITION_RE.search(cand.title)
        if m:
            return False, f"printed_suspect:title:{m.group(0).lower()}"
    return True, "ok"


def _import_hw_bar_sanity_check() -> Any:
    """Lazily import ``hw_bar_sanity_check`` without clobbering ``CUDA_VISIBLE_DEVICES``."""
    prev_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        import hw_bar_sanity_check as hbc  # noqa: PLC0415
    finally:
        if prev_cuda is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda
    return hbc


def compute_visual_staves_and_bars(
    pil_im: Image.Image,
    *,
    orig_w: Optional[int] = None,
    orig_h: Optional[int] = None,
) -> Tuple[Optional[int], Optional[int]]:
    """Compute visual ``(n_staves, n_bars_detected)`` inline via ``hw_bar_sanity_check`` (~15 ms CPU)."""
    hbc = _import_hw_bar_sanity_check()
    res = hbc.analyze_page_image(pil_im, orig_w=orig_w, orig_h=orig_h)
    return _opt_int(res.get("n_staves")), _opt_int(res.get("n_bars_detected"))


def check_pre_decode_gates(
    cand: IndexCandidate,
    guard: Optional[EvalLeakageGuard],
    cfg: HarvestGateConfig,
) -> List[str]:
    """Fast pre-decode rejections (index flags, archive whitelist, commercial purity, printed/digital guard, eval leakage, visual bars)."""
    reasons: List[str] = []
    if not cand.passed:
        reasons.append("index_not_passed")
    if not cand.is_music:
        reasons.append("index_not_music")
    if cand.is_double_spread:
        reasons.append("double_spread")

    if not cfg.include_noisy_archives:
        ok_arch, arch_reason = check_noisy_archive(cand)
        if not ok_arch:
            reasons.append(arch_reason)

    if cand.image_path.lower().endswith(".gif") or ".gif" in cand.title.lower():
        reasons.append("digital_typeset:gif")
    if (
        cand.width is not None
        and cand.height is not None
        and min(int(cand.width), int(cand.height)) < int(cfg.min_image_dim)
    ):
        reasons.append(f"low_res({cand.width}x{cand.height}<{cfg.min_image_dim})")

    if cfg.exclude_printed_suspects:
        ok_print, print_reason = check_printed_score_contamination(cand)
        if not ok_print:
            reasons.append(print_reason)

    eff_arch = resolve_effective_archive(cand)
    min_bars_req = max(int(cfg.min_visual_bars), 5) if eff_arch == "rism-pdm-hw" else int(cfg.min_visual_bars)
    if cand.n_bars is not None and int(cand.n_bars) < min_bars_req:
        reasons.append(f"too_few_visual_bars({cand.n_bars}<{min_bars_req})")

    ok_comm, comm_reason = check_commercial_purity(cand)
    if not ok_comm:
        reasons.append(comm_reason)

    ok_eval, eval_reason = check_eval_leakage(
        cand, guard=guard, min_eval_dhash_dist=cfg.min_eval_dhash_dist
    )
    if not ok_eval:
        reasons.append(eval_reason)
    return reasons


def split_systems(raw_tokens: Sequence[str]) -> List[List[str]]:
    """Split a full-page UniOMR token list on ``<sys>`` into non-empty standalone systems.

    Strips any leading ``<prev_state>...</prev_state>`` cross-page prefix so every
    harvested pseudo-label page is 100% standalone.
    """
    systems: List[List[str]] = []
    cur: List[str] = []
    in_prev_state = False
    for tok in raw_tokens:
        if tok == "<prev_state>":
            in_prev_state = True
            continue
        if tok == "</prev_state>":
            in_prev_state = False
            continue
        if in_prev_state:
            continue
        if tok == uni_omr.SYS_TOKEN:
            if cur:
                systems.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        systems.append(cur)
    return systems


def canonicalize_systems(
    systems: Sequence[Sequence[str]],
) -> Tuple[List[List[str]], bool]:
    """Canonicalize each system with ``bekern_canon`` and verify idempotency."""
    canon_systems: List[List[str]] = []
    idempotent = True
    for sys_toks in systems:
        c1 = bekern_canon.canonicalize_bekern_tokens(list(sys_toks))
        c2 = bekern_canon.canonicalize_bekern_tokens(c1)
        if c1 != c2:
            idempotent = False
        if c1:
            canon_systems.append(c1)
    return canon_systems, idempotent


def find_oov_tokens(
    systems: Sequence[Sequence[str]],
    vocab: Set[str],
    is_bekern_full: bool = False,
) -> List[str]:
    """Return sorted unique tokens not present in ``vocab``.

    When ``is_bekern_full=True``, free-text UTF-8 payload tokens inside Layer-3
    spans (``<dir> ... </text_span>`` etc.) and parameterized tuplet/multirest
    tokens emitted by ``eval_uni_suite31.decode_ids_to_tokens`` are allowed.
    """
    oov: Set[str] = set()
    for sys_toks in systems:
        in_text_span = False
        for tok in sys_toks:
            if is_bekern_full:
                if in_text_span:
                    if tok == bekern_full.TEXT_SPAN_CLOSE_TOKEN:
                        in_text_span = False
                    continue
                if tok in bekern_full.TEXT_SPAN_OPEN_TOKENS:
                    in_text_span = True
                    if tok not in vocab:
                        oov.add(tok)
                    continue
                if (
                    bekern_full._TUP_OPEN_PARAM_RE.match(tok) is not None
                    or bekern_full._MULTIREST_PARAM_RE.match(tok) is not None
                ):
                    continue
            if tok not in vocab:
                oov.add(tok)
    return sorted(oov)


def _count_notes_in_tokens(tokens: Sequence[str]) -> int:
    """Count note events (pitch step ``A..G`` followed by octave ``0..8``)."""
    n_notes = 0
    n = len(tokens)
    for i, tok in enumerate(tokens):
        if tok in PITCH_STEPS and (i + 1 < n and tokens[i + 1] in OCTAVES):
            n_notes += 1
    return n_notes


def _count_leading_clefs(sys_toks: Sequence[str]) -> int:
    """Count opening ``clef-*`` tokens before the first voice, note, rest, or closing barline."""
    count = 0
    n = len(sys_toks)
    for i, tok in enumerate(sys_toks):
        if tok.startswith("clef-"):
            count += 1
            continue
        if (
            tok.startswith("voice-")
            or tok in CLOSING_BARLINES
            or tok in REST_TOKENS
            or (tok in PITCH_STEPS and i + 1 < n and sys_toks[i + 1] in OCTAVES)
        ):
            break
    return count


def compute_music_stats(systems: Sequence[Sequence[str]]) -> Dict[str, Any]:
    """Compute non-degenerate music statistics over canonicalized systems."""
    n_systems = len(systems)
    n_measures = 0
    n_rest_only_measures = 0
    n_notes = 0
    n_tokens = 0
    staves_per_sys_list: List[int] = []

    for sys_toks in systems:
        n_tokens += len(sys_toks)
        n_notes += _count_notes_in_tokens(sys_toks)

        # Split system into closed measures on closing barlines (and count trailing <partial_bar> split bars).
        measures: List[List[str]] = []
        cur_m: List[str] = []
        for tok in sys_toks:
            if tok in CLOSING_BARLINES:
                measures.append(cur_m)
                cur_m = []
            else:
                cur_m.append(tok)
        if cur_m and ("<partial_bar>" in cur_m or _count_notes_in_tokens(cur_m) > 0):
            measures.append(cur_m)

        n_measures += len(measures)
        sys_staff_counts: List[int] = []
        for m_toks in measures:
            m_notes = _count_notes_in_tokens(m_toks)
            if m_notes == 0:
                n_rest_only_measures += 1
            sys_staff_counts.append(1 + sum(1 for t in m_toks if t == "<staff>"))

        n_leading_clefs = _count_leading_clefs(sys_toks)
        if sys_staff_counts:
            staves_from_seps = max(sys_staff_counts)
        else:
            staves_from_seps = 1 + sum(1 for t in sys_toks if t == "<staff>")
        staves_per_sys_list.append(max(staves_from_seps, n_leading_clefs))

    rest_bar_frac = (
        float(n_rest_only_measures) / float(n_measures)
        if n_measures > 0
        else 1.0
    )
    mean_staves_per_sys = (
        float(sum(staves_per_sys_list)) / float(len(staves_per_sys_list))
        if staves_per_sys_list
        else 1.0
    )
    return {
        "n_systems": n_systems,
        "n_measures": n_measures,
        "n_notes": n_notes,
        "n_rest_only_measures": n_rest_only_measures,
        "rest_bar_frac": round(rest_bar_frac, 6),
        "staves_per_sys_list": staves_per_sys_list,
        "pred_total_staves": int(sum(staves_per_sys_list)),
        "mean_staves_per_sys": round(mean_staves_per_sys, 4),
        "n_tokens": n_tokens,
    }


def check_visual_staves_consistency(
    n_systems: int,
    mean_staves_per_sys: float,
    n_staves: Optional[int],
    tol: float = 1.0,
    pred_total_staves: Optional[int] = None,
    total_staves_frac_tol: float = 0.15,
) -> Tuple[bool, str]:
    """Verify predicted total staves matches visual ``n_staves``.

    Enforces ``abs(pred_total_staves - visual_n_staves) <= max(1, int(total_staves_frac_tol * visual_n_staves))``
    (where ``pred_total_staves = sum(staves_in_each_predicted_system)``) AND
    ``n_systems <= visual_n_staves + 1``.
    When ``n_staves`` is ``None``, returns ``(True, "no_visual_staves")``.
    """
    if n_staves is None:
        return True, "no_visual_staves"
    vis_staves = int(n_staves)
    if vis_staves <= 0:
        return False, f"sys_staves_mismatch(vis_staves={vis_staves})"
    pred_total = (
        int(pred_total_staves)
        if pred_total_staves is not None
        else int(round(float(n_systems) * max(1.0, float(mean_staves_per_sys))))
    )
    max_diff = max(1, int(float(total_staves_frac_tol) * vis_staves))
    if abs(pred_total - vis_staves) <= max_diff and n_systems <= vis_staves + 1:
        return True, "ok"
    return (
        False,
        f"sys_staves_mismatch(pred_total={pred_total},vis_staves={vis_staves},tol={max_diff},pred_sys={n_systems})",
    )


def _strip_bar_leading_headers(bar_toks: Sequence[str]) -> List[str]:
    """Strip leading clef/key/time header tokens from the opening measure of a system."""
    i = 0
    n = len(bar_toks)
    while i < n and (
        bar_toks[i].startswith("clef-")
        or bar_toks[i].startswith("key")
        or bar_toks[i].startswith("time-")
    ):
        i += 1
    return list(bar_toks[i:])


def _multiset_jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    """Multiset (bag-of-tokens) Jaccard similarity in ``[0, 1]``."""
    ca = Counter(a)
    cb = Counter(b)
    if not ca and not cb:
        return 1.0
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    return float(inter) / float(union) if union > 0 else 0.0


def _mask_pitch_steps(tokens: Sequence[str]) -> List[str]:
    """Replace pitch step tokens ``A..G`` with ``<P>`` for pitch-transposition-invariant rhythm comparison."""
    return ["<P>" if t in PITCH_STEPS else t for t in tokens]


def _bar_repeated_pitch_run_note_frac(
    bar_toks: Sequence[str],
    min_run_len: int = 4,
) -> Tuple[int, float]:
    """Return ``(total_notes, frac_notes_in_runs)`` for within-voice consecutive identical-pitch runs."""
    segs: List[List[Tuple[str, str]]] = []
    cur: List[Tuple[str, str]] = []
    n = len(bar_toks)
    for i, tok in enumerate(bar_toks):
        if tok.startswith("voice-") or tok == "<staff>":
            if cur:
                segs.append(cur)
                cur = []
        elif tok in PITCH_STEPS and (i + 1 < n and bar_toks[i + 1] in OCTAVES):
            cur.append((tok, bar_toks[i + 1]))
    if cur:
        segs.append(cur)

    total_notes = sum(len(s) for s in segs)
    if total_notes <= 0:
        return 0, 0.0

    notes_in_runs = 0
    for seg in segs:
        i = 0
        m = len(seg)
        while i < m:
            j = i + 1
            while j < m and seg[j] == seg[i]:
                j += 1
            if (j - i) >= int(min_run_len):
                notes_in_runs += j - i
            i = j
    return total_notes, float(notes_in_runs) / float(total_notes)


def check_phantom_staves(systems: Sequence[Sequence[str]]) -> List[str]:
    """Reject pages whose headers declare ``K >= 2`` staves but body bars under-populate them.

    In canonical bekern v2a, multi-staff systems populate ``K`` staves either via
    ``K - 1`` ``<staff>`` separators per bar OR ``K`` distinct ``voice-*`` streams per bar.
    Rejects when:
      1. ``> 50%`` of multi-staff systems emit ``0`` ``<staff>`` separators and ``<= 1`` voice
         in ``> 50%`` of their bars; OR
      2. The median populated staves/voices across multi-staff systems is ``< median(K)``.
    """
    declared_ks: List[int] = []
    sys_med_pops: List[float] = []
    n_phantom_single_voice = 0

    for sys_toks in systems:
        # Count leading clefs and header <staff> separators before body content.
        n_lead_clefs = 0
        hdr_seps = 0
        n = len(sys_toks)
        for i, tok in enumerate(sys_toks):
            if tok.startswith("clef-"):
                n_lead_clefs += 1
            elif tok == "<staff>":
                hdr_seps += 1
            elif (
                tok.startswith("voice-")
                or tok in CLOSING_BARLINES
                or tok in REST_TOKENS
                or (tok in PITCH_STEPS and i + 1 < n and sys_toks[i + 1] in OCTAVES)
            ):
                break

        declared_k = max(1 + hdr_seps, n_lead_clefs)
        if declared_k < 2:
            continue

        bars: List[List[str]] = []
        cur_m: List[str] = []
        for tok in sys_toks:
            if tok in CLOSING_BARLINES:
                if cur_m:
                    bars.append(_strip_bar_leading_headers(cur_m))
                    cur_m = []
            else:
                cur_m.append(tok)

        if not bars:
            declared_ks.append(declared_k)
            sys_med_pops.append(0.0)
            n_phantom_single_voice += 1
            continue

        bar_pops: List[int] = []
        n_single_voice_no_staff = 0
        for b in bars:
            n_seps = sum(1 for t in b if t == "<staff>")
            n_voices = len({t for t in b if t.startswith("voice-")})
            bar_pops.append(max(1 + n_seps, n_voices))
            if n_seps == 0 and n_voices <= 1:
                n_single_voice_no_staff += 1

        sys_med_pop = float(statistics.median(bar_pops))
        single_frac = float(n_single_voice_no_staff) / float(len(bars))
        declared_ks.append(declared_k)
        sys_med_pops.append(sys_med_pop)
        if single_frac > 0.50:
            n_phantom_single_voice += 1

    if not declared_ks:
        return []

    reasons: List[str] = []
    med_k = float(statistics.median(declared_ks))
    med_pop = float(statistics.median(sys_med_pops))
    if n_phantom_single_voice > len(declared_ks) / 2.0:
        reasons.append(
            f"phantom_staves_single_voice(phantom_sys={n_phantom_single_voice}/{len(declared_ks)},med_k={med_k:.1f})"
        )
    elif med_pop < med_k:
        reasons.append(
            f"phantom_staves_underpopulated(med_pop={med_pop:.2f}<med_k={med_k:.2f})"
        )
    return reasons


def _split_bar_voice_streams(bar_toks: Sequence[str]) -> Dict[str, List[str]]:
    """Split a bar's tokens into per-(staff, voice) streams for duplicate-voice detection."""
    has_staff = "<staff>" in bar_toks
    streams: Dict[str, List[str]] = {}
    staff_idx = 0
    cur_voice: Optional[str] = None
    cur_toks: List[str] = []

    def _flush() -> None:
        if cur_voice is None:
            return
        key = f"s{staff_idx}:{cur_voice}" if has_staff else cur_voice
        streams.setdefault(key, []).extend(cur_toks)

    for tok in bar_toks:
        if tok == "<staff>":
            _flush()
            staff_idx += 1
            cur_voice = None
            cur_toks = []
        elif tok.startswith("voice-"):
            _flush()
            cur_voice = tok
            cur_toks = []
        else:
            if cur_voice is None:
                cur_voice = "voice-1"
            cur_toks.append(tok)
    _flush()
    return streams


def check_degenerate_repetition(
    systems: Sequence[Sequence[str]],
    max_consec_4gram_jaccard: float = 0.75,
    max_intra_sys_ident_bars: int = 2,
    max_intra_sys_sim_bars: int = 3,
    intra_sys_sim_jaccard: float = 0.85,
    max_repeated_pitch_run_bar_frac: float = 0.40,
    repeated_pitch_run_min_len: int = 4,
    repeated_pitch_run_bar_note_frac: float = 0.50,
    tail_2bar_jaccard: float = 0.85,
    tail_2bar_transposed_tok_jaccard: float = 0.65,
    tail_2bar_transposed_rhythm_jaccard: float = 0.92,
    max_cross_sys_bar_copy_frac: float = 0.50,
    cross_sys_bar_copy_jaccard: float = 0.85,
    max_dup_voice_bar_frac: float = 0.70,
    min_dup_voice_bars: int = 3,
) -> List[str]:
    """Zero-cost CPU anti-loop / repetition gate across and within predicted systems."""
    reasons: List[str] = []
    flagged_ident = False
    flagged_sim = False
    flagged_tail_2bar = False
    total_non_rest_bars = 0
    repeated_pitch_run_bars = 0
    sys_non_rest_bars: List[List[List[str]]] = []
    voice_pair_total: Counter[Tuple[str, str]] = Counter()
    voice_pair_ident: Counter[Tuple[str, str]] = Counter()

    # 0. Per-system bar-level checks (run for ANY n_systems >= 1):
    #    - >=3 identical consecutive non-rest bars OR >=4 similar consecutive non-rest bars
    #    - Tail 2-bar block duplication: (b[-4], b[-3]) vs (b[-2], b[-1])
    #    - Repeated-pitch run loop across page bars
    #    - Collect non-rest bars for cross-system copy & duplicate-voice checks
    for s_idx, sys_toks in enumerate(systems):
        bars: List[List[str]] = []
        cur_m: List[str] = []
        for tok in sys_toks:
            if tok in CLOSING_BARLINES:
                if cur_m:
                    bars.append(_strip_bar_leading_headers(cur_m))
                    cur_m = []
            else:
                cur_m.append(tok)

        cur_non_rest: List[List[str]] = []
        for b in bars:
            bar_notes, run_note_frac = _bar_repeated_pitch_run_note_frac(
                b, min_run_len=int(repeated_pitch_run_min_len)
            )
            if bar_notes > 0:
                cur_non_rest.append(b)
                total_non_rest_bars += 1
                if run_note_frac >= float(repeated_pitch_run_bar_note_frac):
                    repeated_pitch_run_bars += 1
                v_streams = _split_bar_voice_streams(b)
                v_keys = sorted(v_streams.keys())
                for vi in range(len(v_keys)):
                    for vj in range(vi + 1, len(v_keys)):
                        va, vb = v_keys[vi], v_keys[vj]
                        ta, tb = v_streams[va], v_streams[vb]
                        if _count_notes_in_tokens(ta) > 0 or _count_notes_in_tokens(tb) > 0:
                            voice_pair_total[(va, vb)] += 1
                            if ta == tb:
                                voice_pair_ident[(va, vb)] += 1
        sys_non_rest_bars.append(cur_non_rest)

        if not flagged_tail_2bar and len(bars) >= 4:
            b_m4, b_m3, b_m2, b_m1 = bars[-4], bars[-3], bars[-2], bars[-1]
            if (
                _count_notes_in_tokens(b_m4) > 0
                and _count_notes_in_tokens(b_m3) > 0
                and _count_notes_in_tokens(b_m2) > 0
                and _count_notes_in_tokens(b_m1) > 0
            ):
                j_a = _multiset_jaccard(b_m4, b_m2)
                j_b = _multiset_jaccard(b_m3, b_m1)
                min_tok_j = min(j_a, j_b)
                if min_tok_j >= float(tail_2bar_jaccard):
                    reasons.append(
                        f"degenerate_tail_2bar_loop(sys={s_idx},j=({j_a:.3f},{j_b:.3f})>={tail_2bar_jaccard})"
                    )
                    flagged_tail_2bar = True
                elif min_tok_j >= float(tail_2bar_transposed_tok_jaccard):
                    jr_a = _multiset_jaccard(_mask_pitch_steps(b_m4), _mask_pitch_steps(b_m2))
                    jr_b = _multiset_jaccard(_mask_pitch_steps(b_m3), _mask_pitch_steps(b_m1))
                    if min(jr_a, jr_b) >= float(tail_2bar_transposed_rhythm_jaccard):
                        reasons.append(
                            f"degenerate_tail_2bar_loop(sys={s_idx},j=({j_a:.3f},{j_b:.3f}),rhythm=({jr_a:.3f},{jr_b:.3f}))"
                        )
                        flagged_tail_2bar = True

        if len(bars) < 3 or (flagged_ident and flagged_sim):
            continue

        ident_run = 1
        sim_run = 1
        max_ident_run = 1
        max_sim_run = 1
        for i in range(1, len(bars)):
            prev_b = bars[i - 1]
            cur_b = bars[i]
            # Ignore consecutive rest-only bars (handled separately by max_rest_bar_frac)
            if _count_notes_in_tokens(prev_b) == 0 or _count_notes_in_tokens(cur_b) == 0:
                ident_run = 1
                sim_run = 1
                continue
            if cur_b == prev_b:
                ident_run += 1
                sim_run += 1
            else:
                ident_run = 1
                if _multiset_jaccard(prev_b, cur_b) >= float(intra_sys_sim_jaccard):
                    sim_run += 1
                else:
                    sim_run = 1
            if ident_run > max_ident_run:
                max_ident_run = ident_run
            if sim_run > max_sim_run:
                max_sim_run = sim_run

        if not flagged_ident and max_ident_run > int(max_intra_sys_ident_bars):
            reasons.append(
                f"degenerate_intra_sys_identical_bars(sys={s_idx},run={max_ident_run}>{max_intra_sys_ident_bars})"
            )
            flagged_ident = True
        if not flagged_sim and max_sim_run > int(max_intra_sys_sim_bars):
            reasons.append(
                f"degenerate_intra_sys_similar_bars(sys={s_idx},run={max_sim_run}>{max_intra_sys_sim_bars})"
            )
            flagged_sim = True

    if total_non_rest_bars > 0:
        run_bar_frac = float(repeated_pitch_run_bars) / float(total_non_rest_bars)
        if run_bar_frac >= float(max_repeated_pitch_run_bar_frac):
            reasons.append(
                f"degenerate_repeated_pitch_runs(bars={repeated_pitch_run_bars}/{total_non_rest_bars}={run_bar_frac:.3f}>={max_repeated_pitch_run_bar_frac})"
            )

    # 0b. Cross-system consecutive verbatim/near-verbatim bar copy gate (n_systems >= 2)
    for i in range(len(sys_non_rest_bars) - 1):
        b1 = sys_non_rest_bars[i]
        b2 = sys_non_rest_bars[i + 1]
        if not b1 or not b2:
            continue
        m12 = sum(
            1
            for x in b1
            if any(_multiset_jaccard(x, y) >= float(cross_sys_bar_copy_jaccard) for y in b2)
        )
        m21 = sum(
            1
            for y in b2
            if any(_multiset_jaccard(y, x) >= float(cross_sys_bar_copy_jaccard) for x in b1)
        )
        shared_frac = float(m12 + m21) / float(len(b1) + len(b2))
        if min(m12, m21) >= 3 and shared_frac >= float(max_cross_sys_bar_copy_frac):
            reasons.append(
                f"degenerate_cross_sys_bar_copy(sys={i}-{i + 1},shared={m12}/{len(b1)}+{m21}/{len(b2)}={shared_frac:.3f}>={max_cross_sys_bar_copy_frac})"
            )
            break

    # 0c. Duplicate-voice / duplicate-staff gate (n_systems >= 1)
    best_dup_voice: Optional[Tuple[float, Tuple[str, str], int, int]] = None
    for pair, tot in voice_pair_total.items():
        if tot < int(min_dup_voice_bars):
            continue
        ident = voice_pair_ident.get(pair, 0)
        frac = float(ident) / float(tot)
        if frac >= float(max_dup_voice_bar_frac):
            if best_dup_voice is None or frac > best_dup_voice[0]:
                best_dup_voice = (frac, pair, ident, tot)
    if best_dup_voice is not None:
        frac, (va, vb), ident, tot = best_dup_voice
        reasons.append(
            f"degenerate_duplicate_voice({va}={vb},bars={ident}/{tot}={frac:.3f}>={max_dup_voice_bar_frac})"
        )

    n_systems = len(systems)
    if n_systems < 3:
        return reasons

    # 1. Identical token length across all systems (n_systems >= 3)
    sys_lens = [len(s) for s in systems]
    if len(set(sys_lens)) == 1:
        reasons.append(
            f"degenerate_identical_sys_lens(n_sys={n_systems},len={sys_lens[0]})"
        )

    # 2. Identical notes/bars ratio across all systems within 1e-6 (n_systems >= 4)
    if n_systems >= 4:
        ratios: List[float] = []
        all_have_bars = True
        for s in systems:
            n_bars = sum(1 for t in s if t in CLOSING_BARLINES)
            if n_bars <= 0:
                all_have_bars = False
                break
            n_notes = _count_notes_in_tokens(s)
            ratios.append(float(n_notes) / float(n_bars))
        if all_have_bars and ratios and (max(ratios) - min(ratios) <= 1e-6):
            reasons.append(
                f"degenerate_identical_notes_per_bar(n_sys={n_systems},ratio={ratios[0]:.4f})"
            )

    # 3. High mean consecutive-system 4-gram Jaccard similarity (n_systems >= 3)
    ngrams: List[Set[Tuple[str, ...]]] = [
        {tuple(s[j : j + 4]) for j in range(len(s) - 3)} if len(s) >= 4 else set()
        for s in systems
    ]
    jaccs: List[float] = []
    for i in range(n_systems - 1):
        union = ngrams[i] | ngrams[i + 1]
        jaccs.append((len(ngrams[i] & ngrams[i + 1]) / float(len(union))) if union else 0.0)
    mean_jacc = sum(jaccs) / float(len(jaccs)) if jaccs else 0.0
    if mean_jacc > float(max_consec_4gram_jaccard):
        reasons.append(
            f"degenerate_consec_4gram_jaccard(mean={mean_jacc:.4f}>{max_consec_4gram_jaccard})"
        )

    return reasons


def check_strict_bekern_decode(
    stitched_tokens: Sequence[str],
    workdir: Path,
    stem: str,
    aser_bin: Optional[str] = None,
) -> Tuple[bool, str]:
    """Run STRICT ``assembly-serialize.exe bekern-decode`` (rc==0, NO --lenient)."""
    if not stitched_tokens:
        return False, "empty_stitched_tokens"

    exe = aser_bin or esg.ASER
    in_txt = workdir / f"{stem}-bekern.txt"
    out_json = workdir / f"{stem}-notes.json"
    in_txt.write_text(" ".join(stitched_tokens) + "\n", encoding="utf-8")
    if out_json.exists():
        out_json.unlink()

    proc = esg.run_cli([
        exe,
        "bekern-decode",
        "--input",
        str(in_txt),
        "--out",
        str(out_json),
    ])
    if proc.returncode != 0:
        return False, f"bekern_decode_rc({proc.returncode})"
    if not out_json.is_file():
        return False, "bekern_decode_no_output"

    try:
        payload = json.loads(out_json.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False, "bekern_decode_bad_json"

    n_decoded_notes = 0
    if isinstance(payload, dict):
        parts = payload.get("parts")
        if isinstance(parts, list):
            n_decoded_notes = sum(
                len(p.get("notes", []))
                for p in parts
                if isinstance(p, dict) and isinstance(p.get("notes"), list)
            )
        elif isinstance(payload.get("notes"), list):
            n_decoded_notes = len(payload["notes"])
    elif isinstance(payload, list):
        n_decoded_notes = len(payload)

    if n_decoded_notes <= 0:
        return False, "bekern_decode_zero_notes"
    return True, "ok"


def join_systems_with_sys_token(systems: Sequence[Sequence[str]]) -> List[str]:
    """Join per-system token lists with ``<sys>`` separators."""
    joined: List[str] = []
    for i, sys_toks in enumerate(systems):
        if i > 0:
            joined.append(uni_omr.SYS_TOKEN)
        joined.extend(sys_toks)
    return joined


def evaluate_decoded_page(
    cand: IndexCandidate,
    dec: DecodeResult,
    vocab: Set[str],
    cfg: HarvestGateConfig,
    strict_decode_fn: Callable[[Sequence[str]], Tuple[bool, str]],
    is_bekern_full: bool = False,
) -> Dict[str, Any]:
    """Evaluate all post-decode anti-hallucination & quality gates on a page."""
    reject_reasons: List[str] = []

    if not dec.hit_eos:
        reject_reasons.append("no_eos_truncated")
    if dec.max_len is not None and int(dec.n_generated_tokens) >= int(dec.max_len) - 2:
        reject_reasons.append(
            f"near_max_len_truncated(gen={dec.n_generated_tokens}>={int(dec.max_len) - 2})"
        )
    if float(dec.mtp_acc) < float(cfg.min_mtp_acc):
        reject_reasons.append(f"low_mtp_acc({dec.mtp_acc:.4f}<{cfg.min_mtp_acc})")
    if dec.mean_token_logprob is None:
        reject_reasons.append("missing_mean_logprob")
    elif float(dec.mean_token_logprob) < float(cfg.min_mean_logprob):
        reject_reasons.append(
            f"low_mean_logprob({dec.mean_token_logprob:.4f}<{cfg.min_mean_logprob})"
        )

    raw_systems = split_systems(dec.raw_tokens)
    canon_systems, is_idempotent = canonicalize_systems(raw_systems)
    if not is_idempotent:
        reject_reasons.append("bekern_canon_not_idempotent")

    oov = find_oov_tokens(canon_systems, vocab, is_bekern_full=is_bekern_full)
    if oov:
        reject_reasons.append(f"oov_tokens({len(oov)}:{','.join(oov[:5])})")

    stats = compute_music_stats(canon_systems)
    if stats["n_systems"] < int(cfg.min_systems):
        reject_reasons.append(f"too_few_systems({stats['n_systems']}<{cfg.min_systems})")
    if stats["n_measures"] < int(cfg.min_measures):
        reject_reasons.append(f"too_few_measures({stats['n_measures']}<{cfg.min_measures})")
    if stats["n_notes"] < int(cfg.min_notes):
        reject_reasons.append(f"too_few_notes({stats['n_notes']}<{cfg.min_notes})")
    if stats["rest_bar_frac"] > float(cfg.max_rest_bar_frac):
        reject_reasons.append(
            f"high_rest_bar_frac({stats['rest_bar_frac']:.3f}>{cfg.max_rest_bar_frac})"
        )

    ok_vis, vis_reason = check_visual_staves_consistency(
        n_systems=stats["n_systems"],
        mean_staves_per_sys=stats["mean_staves_per_sys"],
        n_staves=cand.n_staves,
        tol=cfg.sys_count_tol,
        pred_total_staves=stats["pred_total_staves"],
        total_staves_frac_tol=cfg.total_staves_frac_tol,
    )
    if not ok_vis:
        reject_reasons.append(vis_reason)

    eff_arch = resolve_effective_archive(cand)
    min_bars_req = max(int(cfg.min_visual_bars), 5) if eff_arch == "rism-pdm-hw" else int(cfg.min_visual_bars)
    if cand.n_bars is not None and int(cand.n_bars) < min_bars_req:
        reject_reasons.append(f"too_few_visual_bars({cand.n_bars}<{min_bars_req})")

    phantom_reasons = check_phantom_staves(canon_systems)
    reject_reasons.extend(phantom_reasons)

    rep_reasons = check_degenerate_repetition(
        canon_systems,
        max_consec_4gram_jaccard=cfg.max_consec_4gram_jaccard,
        max_intra_sys_ident_bars=cfg.max_intra_sys_ident_bars,
        max_intra_sys_sim_bars=cfg.max_intra_sys_sim_bars,
        intra_sys_sim_jaccard=cfg.intra_sys_sim_jaccard,
        max_repeated_pitch_run_bar_frac=cfg.max_repeated_pitch_run_bar_frac,
        repeated_pitch_run_min_len=cfg.repeated_pitch_run_min_len,
        repeated_pitch_run_bar_note_frac=cfg.repeated_pitch_run_bar_note_frac,
        tail_2bar_jaccard=cfg.tail_2bar_jaccard,
        tail_2bar_transposed_tok_jaccard=cfg.tail_2bar_transposed_tok_jaccard,
        tail_2bar_transposed_rhythm_jaccard=cfg.tail_2bar_transposed_rhythm_jaccard,
        max_cross_sys_bar_copy_frac=cfg.max_cross_sys_bar_copy_frac,
        cross_sys_bar_copy_jaccard=cfg.cross_sys_bar_copy_jaccard,
        max_dup_voice_bar_frac=cfg.max_dup_voice_bar_frac,
        min_dup_voice_bars=cfg.min_dup_voice_bars,
    )
    reject_reasons.extend(rep_reasons)

    # Strict bekern-decode gate (only skip subprocess if already rejected on cheap gates
    # OR if canon_systems is empty; always runs before any page can be accepted).
    stitched_tokens: List[str] = []
    decode_ok = False
    decode_msg = "skipped"
    if canon_systems and not reject_reasons:
        canon_joined = join_systems_with_sys_token(canon_systems)
        stitched_tokens, _ = ev.stitch_uni_tokens(canon_joined)
        decode_ok, decode_msg = strict_decode_fn(stitched_tokens)
        if not decode_ok:
            reject_reasons.append(f"strict_decode_fail:{decode_msg}")

    accepted = len(reject_reasons) == 0
    return {
        "accepted": accepted,
        "reject_reasons": reject_reasons,
        "canon_systems": canon_systems,
        "stitched_tokens": stitched_tokens,
        "decode_ok": decode_ok,
        "decode_msg": decode_msg,
        "stats": stats,
        "hit_eos": bool(dec.hit_eos),
        "mtp_acc": round(float(dec.mtp_acc), 6),
        "mean_token_logprob": (
            round(float(dec.mean_token_logprob), 6)
            if dec.mean_token_logprob is not None
            else None
        ),
        "elapsed_secs": round(float(dec.elapsed_secs), 4),
    }


def make_page_key(image_path: str) -> str:
    """Deterministic collision-free filename stem for an image path."""
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(image_path).stem)[:48].strip("_") or "page"
    digest = hashlib.sha1(_norm_path_key(image_path).encode("utf-8")).hexdigest()[:10]
    return f"{stem}_{digest}"


def write_accepted_bekerns(
    canon_systems: Sequence[Sequence[str]],
    bekerns_dir: Path,
    page_key: str,
) -> List[str]:
    """Atomically write per-system canonical bekern ``.txt`` files."""
    bekerns_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    for s_idx, sys_toks in enumerate(canon_systems):
        dst = bekerns_dir / f"{page_key}_s{s_idx:02d}.txt"
        tmp = dst.with_suffix(".txt.tmp")
        tmp.write_text(" ".join(sys_toks) + "\n", encoding="utf-8")
        tmp.replace(dst)
        paths.append(dst.as_posix())
    return paths


def build_manifest_row(
    cand: IndexCandidate,
    eval_res: Dict[str, Any],
    bekern_paths: List[str],
    *,
    ckpt: str,
    ckpt_step: Any,
    max_dim: int,
    domain: str = DEFAULT_DOMAIN,
    source_tag: str = DEFAULT_SOURCE_TAG,
    bekern_version: str = "v2a",
    layer_mask: Optional[int] = None,
) -> Dict[str, Any]:
    """Construct a training-ready full-page manifest row preserving provenance."""
    stats = eval_res["stats"]
    eff_layer_mask = int(layer_mask) if layer_mask is not None else (15 if bekern_version == "full" else 14)
    row: Dict[str, Any] = {
        "image": cand.image_path.replace("\\", "/"),
        "bekerns": list(bekern_paths),
        "domain": domain,
        "source": source_tag,
        "bekern_version": str(bekern_version),
        "layer_mask": eff_layer_mask,
        "bekern_canon": True,
        "license": cand.license,
        "archive": cand.archive,
        "n_systems": int(stats["n_systems"]),
        "n_measures": int(stats["n_measures"]),
        "n_notes": int(stats["n_notes"]),
        "rest_bar_frac": float(stats["rest_bar_frac"]),
        "n_tokens": int(stats["n_tokens"]),
        "mtp_acc": float(eval_res["mtp_acc"]),
        "mean_token_logprob": float(eval_res["mean_token_logprob"]),
        "ckpt": str(ckpt),
        "ckpt_step": ckpt_step,
        "max_dim": int(max_dim),
    }
    if cand.width is not None:
        row["width"] = int(cand.width)
    if cand.height is not None:
        row["height"] = int(cand.height)
    if cand.n_staves is not None:
        row["n_staves_visual"] = int(cand.n_staves)
    if cand.n_bars is not None:
        row["n_bars_visual"] = int(cand.n_bars)
    if cand.dhash:
        row["dhash"] = cand.dhash
    if cand.era:
        row["era"] = cand.era
    if cand.style_bucket:
        row["style_bucket"] = cand.style_bucket
    if cand.composer:
        row["composer"] = cand.composer
    if cand.title:
        row["title"] = cand.title
    return row


# ---------------------------------------------------------------------------
# GPU Decoding & Resume-Safe Orchestration
# ---------------------------------------------------------------------------


def _is_cuda_oom_error(exc: BaseException) -> bool:
    """Return True if ``exc`` is a CUDA out-of-memory error (including WDDM AcceleratorError)."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    if "out of memory" in msg and (
        "cuda" in msg
        or "allocator" in msg
        or "accelerator" in type(exc).__name__.lower()
        or "cublas" in msg
    ):
        return True
    return False


def _cleanup_cuda_memory(device: torch.device, *, run_gc: bool = False) -> None:
    """Release cached CUDA memory (and optionally run Python GC first)."""
    if run_gc:
        gc.collect()
    if device.type == "cuda":
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            pass


def decode_page_model(
    model: Any,
    cfg: Any,
    pil_im: Image.Image,
    *,
    device: torch.device,
    max_dim: int,
    max_len: int,
    use_grammar: bool,
    use_mtp_spec: bool,
    use_bf16: bool,
    use_fp16: bool = False,
    min_mtp_acc_for_logprob: float = 0.0,
    oom_retries: int = 1,
) -> DecodeResult:
    """Decode a single page with grammar + MTP-spec + bf16/fp16 and per-page CUDA cleanup."""
    if use_bf16 and use_fp16:
        raise ValueError("Cannot enable both use_bf16 and use_fp16 simultaneously.")
    rgb = pil_im.convert("RGB")
    resized = uni_omr._resize_fullpage_pil(rgb, int(max_dim))
    pad_id, _, eos_id, _, _, _ = ev._vocab_spec(int(cfg.vocab_size))
    max_attempts = max(0, int(oom_retries)) + 1

    for attempt in range(max_attempts):
        img_t: Optional[torch.Tensor] = None
        seq: Optional[torch.Tensor] = None
        hit_oom = False
        t0 = time.perf_counter()
        try:
            img_t = uni_omr._pil_to_chw_tensor(resized).unsqueeze(0).to(device)
            if device.type == "cuda" and use_fp16:
                ctx = torch.autocast(device_type="cuda", dtype=torch.float16)
            elif device.type == "cuda" and use_bf16:
                ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            else:
                ctx = contextlib.nullcontext()
            with torch.inference_mode(), ctx:
                if use_mtp_spec:
                    seq, mtp_stats = ev.generate_mtp_spec(
                        model,
                        img_t,
                        max_len=int(max_len),
                        use_grammar=bool(use_grammar),
                        strict_grammar=False,
                        return_stats=True,
                    )
                    mtp_acc = float(mtp_stats.get("acceptance_rate", 0.0))
                elif use_grammar:
                    seq, _ = ev.generate_constrained(
                        model,
                        img_t,
                        max_len=int(max_len),
                        strict=False,
                        return_info=True,
                    )
                    mtp_acc = 1.0
                else:
                    seq = model.generate(img_t, max_len=int(max_len))
                    mtp_acc = 1.0

                seq_ids = seq[0].detach().cpu().tolist()
                hit_eos = eos_id in seq_ids[1:]

                mean_lp: Optional[float] = None
                if hit_eos and mtp_acc >= float(min_mtp_acc_for_logprob):
                    mean_lp = float(
                        ev.compute_sequence_mean_logprob(
                            model, img_t, seq, pad_id=pad_id
                        )
                    )

            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = max(1e-6, time.perf_counter() - t0)
            raw_tokens = ev.decode_uni_compat(
                seq_ids, vocab_size=int(cfg.vocab_size), skip_special=True
            )
            return DecodeResult(
                raw_tokens=raw_tokens,
                hit_eos=hit_eos,
                mtp_acc=mtp_acc,
                mean_token_logprob=mean_lp,
                n_generated_tokens=max(0, len(seq_ids) - 1),
                elapsed_secs=elapsed,
                max_len=int(max_len),
            )
        except Exception as exc:  # noqa: BLE001
            hit_oom = _is_cuda_oom_error(exc)
            if hit_oom and exc.__traceback__ is not None:
                traceback.clear_frames(exc.__traceback__)
            if hit_oom and attempt + 1 < max_attempts:
                continue
            raise
        finally:
            del img_t, seq
            _cleanup_cuda_memory(device, run_gc=hit_oom)

    raise RuntimeError("decode_page_model exhausted retry attempts unexpectedly")


def _load_seen_keys(manifest_path: Path, ledger_path: Path) -> Set[str]:
    """Load already-decided image keys for ``--resume``.

    Skips ``accepted``, ``rejected``, and ``pre_rejected`` rows, while intentionally
    excluding transient ``status == "error"`` ledger rows so OOM/transient failures
    are always re-attempted on resume.
    """
    seen: Set[str] = set()
    for p, is_ledger in ((manifest_path, False), (ledger_path, True)):
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if is_ledger:
                    status = str(obj.get("status") or "").strip().lower()
                    if status == "error":
                        continue
                img = obj.get("image") or obj.get("image_path")
                if img:
                    seen.add(_norm_path_key(str(img)))
    return seen


def _load_accepted_dhashes(manifest_path: Path) -> List[str]:
    """Load accepted dHash hex strings from an existing manifest for ``--resume`` dedup."""
    dhashes: List[str] = []
    if not manifest_path.is_file():
        return dhashes
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            dh = str(obj.get("dhash") or "").strip()
            if dh:
                dhashes.append(dh)
    return dhashes


def run_harvest(args: argparse.Namespace) -> Dict[str, Any]:
    """Run the end-to-end strictly gated Real-HW pseudo-label harvester."""
    if bool(args.no_cudnn):
        torch.backends.cudnn.enabled = False

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest_real_hw_pseudo.jsonl"
    ledger_path = out_dir / "processed_ledger.jsonl"
    summary_path = out_dir / "summary.json"
    bekerns_dir = out_dir / "bekerns"

    guard = EvalLeakageGuard.from_files()
    include_noisy_archives = bool(getattr(args, "include_noisy_archives", False))
    candidates = load_index_candidates(args.index, limit=None)
    max_staves = int(getattr(args, "max_staves", 0) or 0)
    if max_staves > 0:
        candidates = [
            c for c in candidates
            if c.n_staves is None or int(c.n_staves) <= max_staves
        ]
    shuffle_seed = getattr(args, "shuffle_seed", None)
    if shuffle_seed is not None:
        import random as _random
        _rng = _random.Random(int(shuffle_seed))
        _rng.shuffle(candidates)
    candidates = filter_and_prioritize_candidates(
        candidates, include_noisy_archives=include_noisy_archives
    )
    if args.limit and int(args.limit) > 0:
        candidates = sample_candidates_with_archive_cap(
            candidates,
            limit=int(args.limit),
            max_archive_frac=float(getattr(args, "max_archive_frac", 0.35)),
        )

    seen: Set[str] = (
        _load_seen_keys(manifest_path, ledger_path) if bool(args.resume) else set()
    )
    accepted_dhashes: List[str] = (
        _load_accepted_dhashes(manifest_path) if bool(args.resume) else []
    )
    if not bool(args.resume):
        manifest_path.write_text("", encoding="utf-8")
        ledger_path.write_text("", encoding="utf-8")

    gate_cfg = HarvestGateConfig(
        min_mtp_acc=float(args.min_mtp_acc),
        min_mean_logprob=float(args.min_mean_logprob),
        min_systems=int(args.min_systems),
        min_measures=int(args.min_measures),
        min_notes=int(args.min_notes),
        max_rest_bar_frac=float(args.max_rest_bar_frac),
        exclude_printed_suspects=bool(getattr(args, "exclude_printed_suspects", True)),
        enable_printed_visual_gate=bool(getattr(args, "printed_visual_gate", True)),
        max_pure_white_frac=float(getattr(args, "max_pure_white_frac", 0.65)),
        include_noisy_archives=include_noisy_archives,
    )

    model, model_cfg, ckpt_meta = ev.load_uni_checkpoint(args.ckpt, device=device)
    vocab, is_bekern_full = resolve_harvest_vocab(args.vocab, int(model_cfg.vocab_size))
    bekern_version = "full" if is_bekern_full else "v2a"
    layer_mask = 15 if is_bekern_full else 14
    print(
        f"[Real-HW Pseudo-Harvester] Schema={bekern_version} "
        f"(model_vocab={model_cfg.vocab_size}, allowed_vocab={len(vocab)}, layer_mask={layer_mask})",
        flush=True,
    )

    use_fp16 = bool(getattr(args, "fp16", False))
    use_bf16 = bool(getattr(args, "bf16", True)) and not use_fp16
    if device.type == "cuda" and use_bf16:
        cc_major = torch.cuda.get_device_capability(device)[0]
        if cc_major < 8:
            print(
                f"[Real-HW Pseudo-Harvester] WARNING: CUDA device cc={cc_major}.x lacks native BF16; "
                "falling back to FP16 autocast to avoid slow BF16 emulation.",
                flush=True,
            )
            use_bf16 = False
            use_fp16 = True

    print(
        f"[Real-HW Pseudo-Harvester] ckpt={args.ckpt} (arch={ckpt_meta['arch']}, "
        f"step={ckpt_meta['step']}) | device={device} | cudnn={torch.backends.cudnn.enabled} | "
        f"bf16={use_bf16} | fp16={use_fp16} | candidates={len(candidates)} (resume_skip={len(seen)}) | "
        f"max_dim={args.max_dim} | max_len={args.max_len} | "
        f"min_mtp={gate_cfg.min_mtp_acc:g} | min_lp={gate_cfg.min_mean_logprob:g}",
        flush=True,
    )

    counts: Dict[str, int] = {
        "total_candidates": len(candidates),
        "skipped_resume": 0,
        "pre_rejected": 0,
        "decoded": 0,
        "accepted": 0,
        "rejected": 0,
        "errors": 0,
    }
    reason_hist: Dict[str, int] = {}
    workdir = Path(tempfile.mkdtemp(prefix="hw_pseudo_harvest_"))
    t_start = time.perf_counter()

    with (
        manifest_path.open("a", encoding="utf-8") as mf,
        ledger_path.open("a", encoding="utf-8") as lf,
    ):
        for idx, cand in enumerate(candidates, start=1):
            norm_key = _norm_path_key(cand.image_path)
            if norm_key in seen:
                counts["skipped_resume"] += 1
                continue

            pre_reasons = check_pre_decode_gates(cand, guard=guard, cfg=gate_cfg)
            if cand.dhash:
                is_dup, dup_dist = is_near_duplicate_dhash(
                    cand.dhash,
                    accepted_dhashes,
                    max_hamming_dist=gate_cfg.intra_manifest_dhash_max_dist,
                )
                if is_dup:
                    pre_reasons.append(
                        f"intra_manifest_dhash_dup(dist={dup_dist}<={gate_cfg.intra_manifest_dhash_max_dist})"
                    )
            if pre_reasons:
                counts["pre_rejected"] += 1
                for r in pre_reasons:
                    k = r.split("(", 1)[0]
                    reason_hist[k] = reason_hist.get(k, 0) + 1
                lf.write(
                    json.dumps(
                        {
                            "image": cand.image_path,
                            "status": "pre_rejected",
                            "reasons": pre_reasons,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                lf.flush()
                seen.add(norm_key)
                continue

            img_path = Path(cand.image_path)
            if not img_path.is_file():
                counts["errors"] += 1
                reason_hist["missing_file"] = reason_hist.get("missing_file", 0) + 1
                lf.write(
                    json.dumps(
                        {
                            "image": cand.image_path,
                            "status": "error",
                            "reasons": ["missing_file"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                lf.flush()
                seen.add(norm_key)
                continue

            try:
                with Image.open(img_path) as raw_im:
                    if cand.width is None or cand.height is None:
                        cand.width, cand.height = raw_im.size
                    inline_pre_reasons: List[str] = []
                    if not cand.dhash:
                        cand.dhash = compute_dhash_hex(raw_im)
                        is_dup, dup_dist = is_near_duplicate_dhash(
                            cand.dhash,
                            accepted_dhashes,
                            max_hamming_dist=gate_cfg.intra_manifest_dhash_max_dist,
                        )
                        if is_dup:
                            inline_pre_reasons.append(
                                f"intra_manifest_dhash_dup(dist={dup_dist}<={gate_cfg.intra_manifest_dhash_max_dist})"
                            )
                    vis_pre_reasons, _ = check_visual_pre_decode_gates(
                        raw_im,
                        image_path=cand.image_path,
                        title=cand.title,
                        cfg=gate_cfg,
                    )
                    inline_pre_reasons.extend(vis_pre_reasons)
                    if not inline_pre_reasons and (cand.n_staves is None or cand.n_bars is None):
                        vis_staves, vis_bars = compute_visual_staves_and_bars(
                            raw_im, orig_w=cand.width, orig_h=cand.height
                        )
                        if cand.n_staves is None:
                            cand.n_staves = vis_staves
                        if cand.n_bars is None:
                            cand.n_bars = vis_bars
                    eff_arch = resolve_effective_archive(cand)
                    min_bars_req = (
                        max(int(gate_cfg.min_visual_bars), 5)
                        if eff_arch == "rism-pdm-hw"
                        else int(gate_cfg.min_visual_bars)
                    )
                    if cand.n_bars is not None and int(cand.n_bars) < min_bars_req:
                        inline_pre_reasons.append(
                            f"too_few_visual_bars({cand.n_bars}<{min_bars_req})"
                        )
                    if max_staves > 0 and cand.n_staves is not None and int(cand.n_staves) > max_staves:
                        inline_pre_reasons.append(
                            f"too_many_visual_staves({cand.n_staves}>{max_staves})"
                        )
                    if inline_pre_reasons:
                        counts["pre_rejected"] += 1
                        for r in inline_pre_reasons:
                            k = r.split("(", 1)[0]
                            reason_hist[k] = reason_hist.get(k, 0) + 1
                        lf.write(
                            json.dumps(
                                {
                                    "image": cand.image_path,
                                    "status": "pre_rejected",
                                    "reasons": inline_pre_reasons,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        lf.flush()
                        seen.add(norm_key)
                        continue
                    dec = decode_page_model(
                        model,
                        model_cfg,
                        raw_im,
                        device=device,
                        max_dim=int(args.max_dim),
                        max_len=int(args.max_len),
                        use_grammar=bool(args.use_grammar),
                        use_mtp_spec=bool(args.use_mtp_spec),
                        use_bf16=use_bf16,
                        use_fp16=use_fp16,
                        min_mtp_acc_for_logprob=gate_cfg.min_mtp_acc,
                    )
                counts["decoded"] += 1

                def _strict_decode(toks: Sequence[str]) -> Tuple[bool, str]:
                    return check_strict_bekern_decode(
                        toks,
                        workdir=workdir,
                        stem="cur",
                        aser_bin=args.aser_bin,
                    )

                eval_res = evaluate_decoded_page(
                    cand=cand,
                    dec=dec,
                    vocab=vocab,
                    cfg=gate_cfg,
                    strict_decode_fn=_strict_decode,
                    is_bekern_full=is_bekern_full,
                )

                if eval_res["accepted"]:
                    page_key = make_page_key(cand.image_path)
                    bek_paths = write_accepted_bekerns(
                        eval_res["canon_systems"],
                        bekerns_dir=bekerns_dir,
                        page_key=page_key,
                    )
                    row = build_manifest_row(
                        cand=cand,
                        eval_res=eval_res,
                        bekern_paths=bek_paths,
                        ckpt=str(args.ckpt),
                        ckpt_step=ckpt_meta.get("step"),
                        max_dim=int(args.max_dim),
                        domain=DEFAULT_DOMAIN,
                        source_tag=str(args.source_tag),
                        bekern_version=bekern_version,
                        layer_mask=layer_mask,
                    )
                    mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    mf.flush()
                    if cand.dhash:
                        accepted_dhashes.append(cand.dhash)
                    counts["accepted"] += 1
                    status_str = "accepted"
                else:
                    counts["rejected"] += 1
                    status_str = "rejected"
                    for r in eval_res["reject_reasons"]:
                        k = r.split("(", 1)[0]
                        reason_hist[k] = reason_hist.get(k, 0) + 1

                lf.write(
                    json.dumps(
                        {
                            "image": cand.image_path,
                            "status": status_str,
                            "mtp_acc": eval_res["mtp_acc"],
                            "mean_token_logprob": eval_res["mean_token_logprob"],
                            "n_systems": eval_res["stats"]["n_systems"],
                            "n_measures": eval_res["stats"]["n_measures"],
                            "n_notes": eval_res["stats"]["n_notes"],
                            "reasons": eval_res["reject_reasons"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                lf.flush()
                seen.add(norm_key)

                if idx % max(1, int(args.log_every)) == 0 or eval_res["accepted"]:
                    lp_disp = (
                        f"{eval_res['mean_token_logprob']:.3f}"
                        if eval_res["mean_token_logprob"] is not None
                        else "None"
                    )
                    print(
                        f"[{idx:05d}/{len(candidates):05d}] {img_path.name:36s} | "
                        f"{status_str.upper():8s} | mtp={eval_res['mtp_acc']:.3f} "
                        f"lp={lp_disp} sys={eval_res['stats']['n_systems']} "
                        f"bar={eval_res['stats']['n_measures']} "
                        f"notes={eval_res['stats']['n_notes']} "
                        f"acc={counts['accepted']}/{counts['decoded']}",
                        flush=True,
                    )
            except Exception as exc:  # noqa: BLE001
                exc_name = type(exc).__name__
                exc_msg = str(exc)
                is_oom = _is_cuda_oom_error(exc)
                if exc.__traceback__ is not None:
                    traceback.clear_frames(exc.__traceback__)
                counts["errors"] += 1
                reason_hist["exception"] = reason_hist.get("exception", 0) + 1
                if is_oom and counts["decoded"] == 0:
                    # OOM on the very first page of a fresh CUDA context: mark
                    # rejected so --resume advances past this oversized page.
                    row_status = "rejected"
                    row_reasons = ["cuda_oom_too_large", f"exception:{exc_name}:{exc_msg}"]
                else:
                    row_status = "error"
                    row_reasons = [f"exception:{exc_name}:{exc_msg}"]
                lf.write(
                    json.dumps(
                        {
                            "image": cand.image_path,
                            "status": row_status,
                            "reasons": row_reasons,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                lf.flush()
                _cleanup_cuda_memory(device, run_gc=True)
                first_line = exc_msg.splitlines()[0][:120] if exc_msg else ""
                print(
                    f"[{idx:05d}/{len(candidates):05d}] {img_path.name:36s} | "
                    f"ERROR    | {exc_name}: {first_line}",
                    flush=True,
                )
                if is_oom:
                    print(
                        "[Real-HW Pseudo-Harvester] Exiting with rc=42 after CUDA OOM "
                        "(Windows WDDM context poisoned); relaunch with --resume.",
                        flush=True,
                    )
                    sys.exit(42)

    elapsed_total = round(time.perf_counter() - t_start, 2)
    summary = {
        "ckpt": str(args.ckpt),
        "ckpt_arch": ckpt_meta.get("arch"),
        "ckpt_step": ckpt_meta.get("step"),
        "indexes": [str(p) for p in args.index],
        "out_dir": str(out_dir),
        "manifest": str(manifest_path),
        "gate_config": asdict(gate_cfg),
        "counts": counts,
        "accept_rate_decoded": (
            round(counts["accepted"] / max(1, counts["decoded"]), 6)
            if counts["decoded"] > 0
            else 0.0
        ),
        "reason_hist": dict(sorted(reason_hist.items(), key=lambda kv: -kv[1])),
        "elapsed_secs": elapsed_total,
    }
    tmp_sum = summary_path.with_suffix(".json.tmp")
    tmp_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_sum.replace(summary_path)
    print(
        f"[Real-HW Pseudo-Harvester] DONE in {elapsed_total:.1f}s | "
        f"accepted={counts['accepted']}/{counts['decoded']} "
        f"({100.0 * summary['accept_rate_decoded']:.1f}%) | "
        f"pre_rejected={counts['pre_rejected']} | errors={counts['errors']} | "
        f"manifest={manifest_path}",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Strictly gated Real-HW High-Confidence Pseudo-Label Harvester (Noisy Student)."
    )
    p.add_argument("--ckpt", type=Path, required=True, help="Teacher checkpoint path (.pt).")
    p.add_argument(
        "--index",
        type=Path,
        action="extend",
        nargs="+",
        required=True,
        help="One or more verified HW JSONL index paths.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR}).",
    )
    p.add_argument("--limit", type=int, default=None, help="Optional cap on candidate pages.")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume cleanly by skipping already-processed images in out-dir.",
    )
    p.add_argument("--min-mtp-acc", type=float, default=0.93, help="Min MTP acceptance rate.")
    p.add_argument(
        "--min-mean-logprob",
        type=float,
        default=-0.09,
        help="Min teacher-forced mean token log-probability (default: -0.09).",
    )
    p.add_argument("--max-dim", type=int, default=1536, help="Max image dimension for decode.")
    p.add_argument("--max-len", type=int, default=3584, help="Max decode token length.")
    p.add_argument(
        "--use-grammar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable FSA grammar-constrained decoding (default: True).",
    )
    p.add_argument(
        "--use-mtp-spec",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable MTP self-speculative decoding (default: True).",
    )
    p.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable BF16 autocast on CUDA (default: True; overridden by --fp16 or cc<8).",
    )
    p.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable FP16 autocast on CUDA (mandatory on Turing T4 cc<8; overrides default --bf16).",
    )
    p.add_argument(
        "--no-cudnn",
        action="store_true",
        default=False,
        help="Disable cuDNN (mandatory on Windows variable-shape full-page batches).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (default: cuda if available else cpu).",
    )
    p.add_argument(
        "--vocab",
        type=Path,
        default=DEFAULT_VOCAB_PATH,
        help=f"Vocab JSON path (default: {DEFAULT_VOCAB_PATH}).",
    )
    p.add_argument(
        "--aser-bin",
        type=str,
        default=None,
        help="Optional path to assembly-serialize.exe binary.",
    )
    p.add_argument(
        "--source-tag",
        type=str,
        default=DEFAULT_SOURCE_TAG,
        help=f"Manifest source tag (default: {DEFAULT_SOURCE_TAG}).",
    )
    p.add_argument("--min-systems", type=int, default=2)
    p.add_argument("--min-measures", type=int, default=4)
    p.add_argument("--min-notes", type=int, default=25)
    p.add_argument("--max-rest-bar-frac", type=float, default=0.35)
    p.add_argument("--max-staves", type=int, default=0, help="Optional upper cap on visual n_staves (0 = no cap).")
    p.add_argument("--shuffle-seed", type=int, default=None, help="Optional deterministic shuffle seed across archives before --limit.")
    p.add_argument(
        "--exclude-printed-suspects",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip folk_choral_jazz subdirs and printed-edition metadata titles (default: True).",
    )
    p.add_argument(
        "--printed-visual-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable printed-vs-HW visual heuristic rejector (default: True; disable for pre_engraved harvests).",
    )
    p.add_argument(
        "--max-pure-white-frac",
        type=float,
        default=0.65,
        help="Max pure-white fraction before digital_typeset_pure_white reject (default: 0.65; raise to 0.99 for pre_engraved harvests).",
    )
    p.add_argument(
        "--include-noisy-archives",
        action="store_true",
        default=False,
        help="Opt back into quarantined noisy archives (e_manuscripta, polona_pl, commons_wikimedia, internet_archive).",
    )
    p.add_argument(
        "--max-archive-frac",
        type=float,
        default=0.35,
        help="Cap any single archive at this fraction of --limit when sampling candidates (default: 0.35).",
    )
    p.add_argument("--log-every", type=int, default=25)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_harvest(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

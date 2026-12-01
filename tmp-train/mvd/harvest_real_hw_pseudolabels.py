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
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image
import torch

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_canon  # noqa: E402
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
    # verified_hw_index.jsonl omits per-row license because every archive in it
    # was pre-verified as PD/PDM; preserve explicit license whenever present.
    lic = raw_lic if raw_lic else "PDM 1.0"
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
        arch = cand.archive.strip().lower() or "unknown"
        if per_archive.get(arch, 0) >= cap:
            continue
        out.append(cand)
        per_archive[arch] = per_archive.get(arch, 0) + 1
        if len(out) >= lim:
            break
    return out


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
    """Fast pre-decode rejections (index flags, commercial purity, printed guard, eval leakage, visual bars)."""
    reasons: List[str] = []
    if not cand.passed:
        reasons.append("index_not_passed")
    if not cand.is_music:
        reasons.append("index_not_music")
    if cand.is_double_spread:
        reasons.append("double_spread")

    if cfg.exclude_printed_suspects:
        ok_print, print_reason = check_printed_score_contamination(cand)
        if not ok_print:
            reasons.append(print_reason)

    if cand.n_bars is not None and int(cand.n_bars) < int(cfg.min_visual_bars):
        reasons.append(f"too_few_visual_bars({cand.n_bars}<{cfg.min_visual_bars})")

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
    """Split a full-page UniOMR token list on ``<sys>`` into non-empty systems."""
    systems: List[List[str]] = []
    cur: List[str] = []
    for tok in raw_tokens:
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
) -> List[str]:
    """Return sorted unique tokens not present in ``vocab``."""
    oov: Set[str] = set()
    for sys_toks in systems:
        for tok in sys_toks:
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

        # Split system into closed measures on closing barlines.
        measures: List[List[str]] = []
        cur_m: List[str] = []
        for tok in sys_toks:
            if tok in CLOSING_BARLINES:
                measures.append(cur_m)
                cur_m = []
            else:
                cur_m.append(tok)

        n_measures += len(measures)
        sys_staff_counts: List[int] = []
        for m_toks in measures:
            m_notes = _count_notes_in_tokens(m_toks)
            if m_notes == 0:
                n_rest_only_measures += 1
            sys_staff_counts.append(1 + sum(1 for t in m_toks if t == "<staff>"))

        if sys_staff_counts:
            staves_per_sys_list.append(max(sys_staff_counts))
        else:
            # Fallback if no closed barlines: count leading clef-* tokens or <staff>+1
            n_staff_seps = sum(1 for t in sys_toks if t == "<staff>")
            staves_per_sys_list.append(1 + n_staff_seps)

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


def check_degenerate_repetition(
    systems: Sequence[Sequence[str]],
    max_consec_4gram_jaccard: float = 0.75,
) -> List[str]:
    """Zero-cost CPU anti-loop / repetition gate across predicted systems."""
    reasons: List[str] = []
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
) -> Dict[str, Any]:
    """Evaluate all post-decode anti-hallucination & quality gates on a page."""
    reject_reasons: List[str] = []

    if not dec.hit_eos:
        reject_reasons.append("no_eos_truncated")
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

    oov = find_oov_tokens(canon_systems, vocab)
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

    if cand.n_bars is not None and int(cand.n_bars) < int(cfg.min_visual_bars):
        reject_reasons.append(f"too_few_visual_bars({cand.n_bars}<{cfg.min_visual_bars})")

    rep_reasons = check_degenerate_repetition(
        canon_systems,
        max_consec_4gram_jaccard=cfg.max_consec_4gram_jaccard,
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
) -> Dict[str, Any]:
    """Construct a training-ready full-page manifest row preserving provenance."""
    stats = eval_res["stats"]
    row: Dict[str, Any] = {
        "image": cand.image_path.replace("\\", "/"),
        "bekerns": list(bekern_paths),
        "domain": domain,
        "source": source_tag,
        "bekern_version": "v2a",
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
    min_mtp_acc_for_logprob: float = 0.0,
) -> DecodeResult:
    """Decode a single page with grammar + MTP-spec + bf16 and per-page CUDA cleanup."""
    rgb = pil_im.convert("RGB")
    resized = uni_omr._resize_fullpage_pil(rgb, int(max_dim))
    img_t: Optional[torch.Tensor] = None
    seq: Optional[torch.Tensor] = None
    t0 = time.perf_counter()
    try:
        img_t = uni_omr._pil_to_chw_tensor(resized).unsqueeze(0).to(device)
        pad_id, _, eos_id, _, _, _ = ev._vocab_spec(int(cfg.vocab_size))
        ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (use_bf16 and device.type == "cuda")
            else ev._nullcontext()
        )
        with torch.no_grad(), ctx:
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
        )
    finally:
        del img_t, seq
        if device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass


def _load_seen_keys(manifest_path: Path, ledger_path: Path) -> Set[str]:
    seen: Set[str] = set()
    for p in (manifest_path, ledger_path):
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
                img = obj.get("image") or obj.get("image_path")
                if img:
                    seen.add(_norm_path_key(str(img)))
    return seen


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

    vocab = load_vocab(args.vocab)
    guard = EvalLeakageGuard.from_files()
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
    if args.limit and int(args.limit) > 0:
        candidates = sample_candidates_with_archive_cap(
            candidates,
            limit=int(args.limit),
            max_archive_frac=float(getattr(args, "max_archive_frac", 0.35)),
        )

    seen: Set[str] = (
        _load_seen_keys(manifest_path, ledger_path) if bool(args.resume) else set()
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
    )

    model, model_cfg, ckpt_meta = ev.load_uni_checkpoint(args.ckpt, device=device)

    print(
        f"[Real-HW Pseudo-Harvester] ckpt={args.ckpt} (arch={ckpt_meta['arch']}, "
        f"step={ckpt_meta['step']}) | device={device} | cudnn={torch.backends.cudnn.enabled} | "
        f"bf16={args.bf16} | candidates={len(candidates)} (resume_skip={len(seen)}) | "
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
                    if cand.n_staves is None or cand.n_bars is None:
                        vis_staves, vis_bars = compute_visual_staves_and_bars(
                            raw_im, orig_w=cand.width, orig_h=cand.height
                        )
                        if cand.n_staves is None:
                            cand.n_staves = vis_staves
                        if cand.n_bars is None:
                            cand.n_bars = vis_bars
                    inline_pre_reasons: List[str] = []
                    if cand.n_bars is not None and int(cand.n_bars) < int(gate_cfg.min_visual_bars):
                        inline_pre_reasons.append(
                            f"too_few_visual_bars({cand.n_bars}<{gate_cfg.min_visual_bars})"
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
                        use_bf16=bool(args.bf16),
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
                    )
                    mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    mf.flush()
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
                counts["errors"] += 1
                reason_hist["exception"] = reason_hist.get("exception", 0) + 1
                lf.write(
                    json.dumps(
                        {
                            "image": cand.image_path,
                            "status": "error",
                            "reasons": [f"exception:{type(exc).__name__}:{exc}"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                lf.flush()
                seen.add(norm_key)
                if device.type == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except RuntimeError:
                        pass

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
        help="Enable BF16 autocast on CUDA (default: True).",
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

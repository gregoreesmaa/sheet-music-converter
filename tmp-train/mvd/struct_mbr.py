"""Confidence-Gated Multi-Contrast x Multi-Scale Structural-MBR Reranker (EXP-INF-03).

Pure CPU (PIL + numpy + OpenCV CLAHE; zero torch dependency) module for
eliminating tail catastrophic OMR failures (truncation, dropped systems,
iron-gall/low-contrast photo derailment) with 0% latency overhead on clean
high-confidence pages.
"""

from __future__ import annotations

import difflib
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - fallback when OpenCV is absent
    cv2 = None

_ABSTENTION_SPECIAL_TOKENS = frozenset(
    {
        "<bos>",
        "<eos>",
        "<pad>",
        "<sys>",
        "<schema:v1>",
        "<schema:v2a>",
        "<schema:full>",
    }
)

# Trigger thresholds (Pass 1 -> MBR gating)
TRIGGER_MEAN_LOGPROB_THR = -0.10
TRIGGER_MTP_ACC_THR = 0.90
TRIGGER_SYS_PRED_MIN = 1.5
TRIGGER_SYS_DIFF_MIN = 0.85
TRIGGER_RBE_MAX = 2
TRIGGER_CONSEC_REST_BARS_MIN = 4

# Negative-control clean abstention guard
NC_ABSTAIN_MIN_LOGPROB = -0.05
NC_ABSTAIN_MAX_SYS_PRED = 0.5

# Structural-MBR candidate scoring weights
WEIGHT_EOS_BONUS = 0.35
WEIGHT_SYS_MISMATCH = -0.25
WEIGHT_RBE_PENALTY = -0.08
RBE_CAP = 10
WEIGHT_LOGPROB = 1.5
WEIGHT_PAIRWISE_LCS = 0.40

# View generation defaults
HIRES_SCALE = 1.18
HIRES_CAP_DIM = 2048
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)


def _round_mult16(val: float, *, min_val: int = 16, max_val: int = 2048) -> int:
    rounded = int(round(float(val) / 16.0)) * 16
    return max(int(min_val), min(int(max_val), rounded))


def _resize_to_max_dim(
    img: Image.Image,
    max_dim: int,
    *,
    allow_upscale: bool = False,
    max_upscale: float = 1.0,
) -> Image.Image:
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    orig_w, orig_h = rgb.size
    max_side = max(orig_w, orig_h, 1)
    if allow_upscale:
        scale = min(float(max_upscale), float(max_dim) / float(max_side))
    else:
        scale = min(1.0, float(max_dim) / float(max_side))
    target_w = _round_mult16(orig_w * scale, min_val=16, max_val=max_dim)
    target_h = _round_mult16(orig_h * scale, min_val=16, max_val=max_dim)
    if (orig_w, orig_h) == (target_w, target_h):
        return rgb.copy()
    return rgb.resize((target_w, target_h), Image.Resampling.BICUBIC)


def is_empty_abstention(tokens: Sequence[str]) -> bool:
    """Return True when ``tokens`` contain no musical content (clean abstention)."""
    for tok in tokens:
        t = str(tok).strip()
        if not t or t in _ABSTENTION_SPECIAL_TOKENS:
            continue
        return False
    return True


def count_emitted_systems(tokens: Sequence[str]) -> int:
    """Count emitted non-empty musical systems separated by ``<sys>``."""
    if is_empty_abstention(tokens):
        return 0
    systems = 0
    has_musical = False
    for tok in tokens:
        t = str(tok).strip()
        if t == "<sys>":
            if has_musical:
                systems += 1
                has_musical = False
        elif t and t not in _ABSTENTION_SPECIAL_TOKENS:
            has_musical = True
    if has_musical:
        systems += 1
    return systems


def max_consecutive_rest_bars(tokens: Sequence[str]) -> int:
    """Return the longest run of consecutive full-bar rests (``bar-rest``) in ``tokens``.

    Barlines (``bar`` / ``bar-*`` except ``bar-rest``) and structural tags
    (``<staff>``, ``<sys>``, ``<bos>``, ``<eos>``, ``<pad>``, ``<schema:*>``)
    do not break a run; any pitched note or other musical token resets the run.
    """
    best = 0
    cur = 0
    for tok in tokens:
        t = str(tok).strip()
        if not t:
            continue
        if t == "bar-rest":
            cur += 1
            if cur > best:
                best = cur
        elif t == "bar" or t.startswith("bar-") or t == "<staff>" or t in _ABSTENTION_SPECIAL_TOKENS:
            continue
        else:
            cur = 0
    return best


def should_trigger_struct_mbr(
    pass1_meta: Mapping[str, Any],
    *,
    rest_bar_excess_unreferenced: Optional[bool] = None,
) -> bool:
    """Return True iff Pass 1 shows a low-confidence or structural anomaly.

    Clean high-confidence pages return ``False`` (0% latency overhead).
    Triggers when ANY of the following hold:
      1. ``not hit_eos`` (truncated)
      2. ``mean_logprob < -0.10``
      3. ``mtp_acc < 0.90``
      4. ``sys_count_pred >= 1.5`` and ``abs(emitted_sys - sys_count_pred) >= 0.85``
      5. Referenced: ``rest_bar_excess > 2``.
         Unreferenced (``rest_bar_excess_unreferenced=True``, e.g. NorthStar
         where no beKern GT exists): ``max_consecutive_rest_bars(toks) >= 4``
         (does NOT trigger on raw scattered ``rest_bar_hyp > 2``).
    """
    hit_eos = bool(pass1_meta.get("hit_eos", True))
    if not hit_eos:
        return True

    mean_lp = pass1_meta.get("mean_logprob")
    sys_pred = pass1_meta.get("sys_count_pred")

    # Guard: clean high-confidence negative-control abstentions ([BOS, EOS]) must NOT
    # trigger 3x MBR decoding even if mtp_acc is None or 0.0 (no drafts proposed).
    has_empty_abstention = (
        ("toks" in pass1_meta and is_empty_abstention(pass1_meta.get("toks") or ()))
        or (
            "toks" not in pass1_meta
            and pass1_meta.get("emitted_sys") is not None
            and int(pass1_meta["emitted_sys"]) == 0
        )
    )
    if (
        has_empty_abstention
        and (mean_lp is None or float(mean_lp) > NC_ABSTAIN_MIN_LOGPROB)
        and (sys_pred is None or float(sys_pred) < NC_ABSTAIN_MAX_SYS_PRED)
    ):
        return False

    if mean_lp is not None and float(mean_lp) < TRIGGER_MEAN_LOGPROB_THR:
        return True

    mtp_acc = pass1_meta.get("mtp_acc")
    if mtp_acc is not None and float(mtp_acc) < TRIGGER_MTP_ACC_THR:
        return True

    if sys_pred is not None and float(sys_pred) >= TRIGGER_SYS_PRED_MIN:
        emitted_sys = pass1_meta.get("emitted_sys")
        if emitted_sys is None:
            emitted_sys = count_emitted_systems(pass1_meta.get("toks") or ())
        if abs(int(emitted_sys) - float(sys_pred)) >= TRIGGER_SYS_DIFF_MIN - 1e-9:
            return True

    if rest_bar_excess_unreferenced is None:
        unreferenced = bool(pass1_meta.get("rest_bar_excess_unreferenced", False))
    else:
        unreferenced = bool(rest_bar_excess_unreferenced)

    if unreferenced:
        toks = pass1_meta.get("toks") or pass1_meta.get("hyp_toks") or ()
        if max_consecutive_rest_bars(toks) >= TRIGGER_CONSEC_REST_BARS_MIN:
            return True
    else:
        rbe = pass1_meta.get("rest_bar_excess")
        if rbe is not None and int(rbe) > TRIGGER_RBE_MAX:
            return True

    return False


def apply_clahe_rgb(
    img_pil: Image.Image,
    *,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: tuple[int, int] = CLAHE_TILE_GRID,
) -> Image.Image:
    """Apply adaptive local contrast normalization (CLAHE on LAB L-channel)."""
    rgb = img_pil if img_pil.mode == "RGB" else img_pil.convert("RGB")
    if cv2 is None:  # pragma: no cover
        return ImageOps.autocontrast(rgb, cutoff=1)
    arr = np.asarray(rgb, dtype=np.uint8)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    out_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(out_rgb, mode="RGB")


def generate_mbr_views(
    img_pil: Image.Image,
    base_max_dim: int = 1536,
) -> List[Dict[str, Any]]:
    """Produce 2 complementary views on top of Pass 1 (``orig @ base_max_dim``).

    * View 2 (``clahe``): CLAHE adaptive local-contrast normalized RGB at
      ``base_max_dim`` (rescues faded iron-gall & low-contrast phone photos).
    * View 3 (``hires``): Higher-resolution RGB at
      ``min(2048, int(base_max_dim * 1.18))`` (rescues dense 4-staff quartets
      and 6-system Debussy pages).
    """
    base_dim = max(16, int(base_max_dim))
    hires_dim = min(HIRES_CAP_DIM, int(base_dim * HIRES_SCALE))
    hires_dim = max(base_dim, hires_dim)

    rgb = img_pil if img_pil.mode == "RGB" else img_pil.convert("RGB")
    base_rgb = _resize_to_max_dim(rgb, base_dim, allow_upscale=False)
    clahe_img = apply_clahe_rgb(base_rgb)

    hires_img = _resize_to_max_dim(
        rgb,
        hires_dim,
        allow_upscale=True,
        max_upscale=HIRES_SCALE,
    )

    return [
        {"name": "clahe", "image": clahe_img, "max_dim": base_dim},
        {"name": "hires", "image": hires_img, "max_dim": hires_dim},
    ]


def pairwise_tok_lcs(toks_a: Sequence[str], toks_b: Sequence[str]) -> float:
    """Normalized pairwise token sequence similarity in ``[0.0, 1.0]``."""
    a = list(toks_a)
    b = list(toks_b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return float(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio())


def _score_candidate(
    cand: Mapping[str, Any],
    mean_pairwise_lcs: float,
) -> Dict[str, float]:
    toks = cand.get("toks") or ()
    hit_eos = bool(cand.get("hit_eos", False))
    eos_bonus = WEIGHT_EOS_BONUS if hit_eos else 0.0

    sys_pred = cand.get("sys_count_pred")
    if sys_pred is not None and float(sys_pred) >= TRIGGER_SYS_PRED_MIN:
        emitted_sys = cand.get("emitted_sys")
        if emitted_sys is None:
            emitted_sys = count_emitted_systems(toks)
        sys_match_score = WEIGHT_SYS_MISMATCH * abs(int(emitted_sys) - round(float(sys_pred)))
    else:
        sys_match_score = 0.0

    if bool(cand.get("rest_bar_excess_unreferenced", False)):
        rbe = max(0, max_consecutive_rest_bars(toks) - (TRIGGER_CONSEC_REST_BARS_MIN - 1))
    else:
        rbe = int(cand.get("rest_bar_excess", 0) or 0)
    rbe_penalty = WEIGHT_RBE_PENALTY * min(RBE_CAP, max(0, rbe))

    mean_lp = cand.get("mean_logprob")
    logprob_term = WEIGHT_LOGPROB * float(mean_lp) if mean_lp is not None else 0.0

    pairwise_lcs_consensus = WEIGHT_PAIRWISE_LCS * float(mean_pairwise_lcs)
    total_score = (
        eos_bonus
        + sys_match_score
        + rbe_penalty
        + logprob_term
        + pairwise_lcs_consensus
    )
    return {
        "eos_bonus": round(eos_bonus, 6),
        "sys_match_score": round(sys_match_score, 6),
        "rbe_penalty": round(rbe_penalty, 6),
        "logprob_term": round(logprob_term, 6),
        "mean_pairwise_tok_lcs": round(float(mean_pairwise_lcs), 6),
        "pairwise_lcs_consensus": round(pairwise_lcs_consensus, 6),
        "total_score": round(total_score, 6),
    }


def select_best_mbr_candidate(
    candidates: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Select the best candidate under the structural + MBR consensus objective.

    Preserves clean negative-control abstention when Pass 1 (``candidates[0]``)
    abstained cleanly (``len(toks) == 0`` / empty abstention) with high
    confidence (``mean_logprob > -0.05`` and ``sys_count_pred < 0.5``).
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")

    n = len(candidates)
    tok_lists: List[List[str]] = [list(c.get("toks") or ()) for c in candidates]

    # Pairwise LCS matrix (symmetric)
    mean_lcs_per_cand: List[float] = [0.0] * n
    if n > 1:
        sim = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                s = pairwise_tok_lcs(tok_lists[i], tok_lists[j])
                sim[i][j] = s
                sim[j][i] = s
        for i in range(n):
            mean_lcs_per_cand[i] = sum(sim[i][j] for j in range(n) if j != i) / float(n - 1)

    breakdowns = [_score_candidate(candidates[i], mean_lcs_per_cand[i]) for i in range(n)]
    scores = [b["total_score"] for b in breakdowns]

    # Guard: preserve high-confidence Pass 1 clean abstention (negative controls)
    pass1 = candidates[0]
    pass1_lp = pass1.get("mean_logprob")
    pass1_sys_pred = pass1.get("sys_count_pred")
    if (
        is_empty_abstention(tok_lists[0])
        and pass1_lp is not None
        and float(pass1_lp) > NC_ABSTAIN_MIN_LOGPROB
        and pass1_sys_pred is not None
        and float(pass1_sys_pred) < NC_ABSTAIN_MAX_SYS_PRED
    ):
        winner = dict(pass1)
        winner.update(
            {
                "mbr_index": 0,
                "mbr_swapped": False,
                "mbr_score": scores[0],
                "mbr_breakdown": breakdowns[0],
                "mbr_preserved_abstention": True,
                "mbr_all_scores": scores,
            }
        )
        return winner

    best_idx = 0
    best_score = scores[0]
    for i in range(1, n):
        if scores[i] > best_score:
            best_score = scores[i]
            best_idx = i

    winner = dict(candidates[best_idx])
    winner.update(
        {
            "mbr_index": best_idx,
            "mbr_swapped": bool(best_idx != 0),
            "mbr_score": best_score,
            "mbr_breakdown": breakdowns[best_idx],
            "mbr_preserved_abstention": False,
            "mbr_all_scores": scores,
        }
    )
    return winner

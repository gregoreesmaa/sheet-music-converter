#!/usr/bin/env python3
"""Continuous [0, 1] Shifted M-PLM Soft Measure Weighting (Sub-Shift 3C).

Replaces binary measure-masking in teacher-forced pseudo-label learning with a
continuous shifted dead-zone power law, content-token-only confidence estimation,
prefix-integrity gating, and an unweighted-denominator CE reduction that prevents
normalization cancellation on low-weight pages.

Core equations:
  1. Per-measure content probability ``p_m`` (excluding structural tokens
     ``bar``, ``<staff>``, ``voice-*``, ``<sys>``, ``<schema:*>``):
       ``p_m = mean_{t in C_m} exp(lp_t / cal_temp)``
  2. Shifted dead-zone power law with min-token veto:
       ``w_m = I[min_{t in C_m} lp_t >= veto_logp] * clip((p_m - p0) / (1 - p0), 0, 1)^gamma``
     Defaults: ``p0 = 0.68``, ``gamma = 2.0``, ``veto_logp = -3.0``.
  3. Prefix-integrity gate:
       ``frac(w_m > 0) >= 0.70`` AND every structural boundary token has ``p_t >= 0.85``.
     If tripped, the entire page's weights are zeroed so corrupted prefixes cannot
     poison autoregressive teacher forcing.
  4. Unweighted-denominator CE:
       ``L = sum(per_tok_ce * token_weights * valid_mask) / valid_mask.sum().clamp(min=1)``
     Guarantees that a uniform ``w = 0.1`` page contributes exact ``0.1x`` loss vs
     a ``w = 1.0`` page (never cancelled by dividing by ``sum(token_weights)``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402

Id2Tok = Union[Mapping[int, str], Sequence[str]]

DEFAULT_P0: float = 0.68
DEFAULT_GAMMA: float = 2.0
DEFAULT_VETO_LOGP: float = -3.0
DEFAULT_MIN_ACTIVE_MEASURE_FRAC: float = 0.70
DEFAULT_MIN_BOUNDARY_PROB: float = 0.85

_SCHEMA_TOKENS = frozenset(bekern_full.SCHEMA_TOKENS)
_SPECIAL_TOKENS = frozenset(("<pad>", "<bos>", "<eos>", "PAD", "BOS", "EOS"))
_SYS_TOKENS = frozenset(("<sys>", "SYS"))
_LAYER3_TOKENS = (
    frozenset(bekern_full.LAYER3_TOKENS)
    | frozenset(bekern_full.TEXT_SPAN_OPEN_TOKENS)
    | frozenset((bekern_full.TEXT_SPAN_CLOSE_TOKEN,))
)


def _lookup_tok(tid: int, id2tok: Optional[Id2Tok]) -> str:
    if id2tok is None:
        return bekern_full.FULL_ID_TO_TOKEN.get(tid, "")
    if isinstance(id2tok, Mapping):
        return str(id2tok.get(tid, ""))
    if 0 <= tid < len(id2tok):
        return str(id2tok[tid])
    return ""


def _to_token_strings(
    tokens: Sequence[Union[str, int]],
    id2tok: Optional[Id2Tok] = None,
) -> List[str]:
    if not tokens:
        return []
    items = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
    if not items:
        return []
    first = items[0]
    if isinstance(first, int) or type(first).__name__.startswith(("int", "uint")):
        return [_lookup_tok(int(t), id2tok) for t in items]
    return [str(t) for t in items]


def is_bar_delimiter(tok: str) -> bool:
    """True for measure-ending barline tokens (``bar``, ``=``, ``bar-*`` excluding ``bar-rest``)."""
    return tok == "bar" or tok == "=" or (tok.startswith("bar-") and tok != "bar-rest")


def is_layer3_token(tok: str) -> bool:
    """True for Layer-3 text/lyric/directive tokens excluded from music note-veto pooling."""
    return tok in _LAYER3_TOKENS


def is_structural_token(tok: str) -> bool:
    """True for structural tokens excluded from per-measure content confidence ``p_m``."""
    if not tok:
        return True
    if tok in _SPECIAL_TOKENS or tok in _SCHEMA_TOKENS or tok in _SYS_TOKENS:
        return True
    if tok == "<staff>" or tok.startswith("voice-"):
        return True
    if is_bar_delimiter(tok):
        return True
    return False


def is_structural_boundary_token(tok: str) -> bool:
    """True for structural boundary tokens checked by the ``p_t >= 0.85`` prefix gate."""
    if tok in _SCHEMA_TOKENS or tok in _SYS_TOKENS or tok == "<staff>":
        return True
    if is_bar_delimiter(tok):
        return True
    return False


@dataclass
class ShiftedMPLMResult:
    """Structured output of ``compute_shifted_measure_weights``."""

    token_weights: List[float]
    measure_weights: List[float]
    measure_probs: List[float]
    measure_min_logp: List[float]
    active_measure_frac: float
    boundary_min_prob: float
    prefix_integrity_ok: bool
    page_mean_weight: float


def compute_shifted_measure_weights(
    tokens: Sequence[Union[str, int]],
    token_logprobs: Sequence[float],
    cal_temp: float = 1.0,
    p0: float = DEFAULT_P0,
    gamma: float = DEFAULT_GAMMA,
    veto_logp: float = DEFAULT_VETO_LOGP,
    *,
    min_active_measure_frac: float = DEFAULT_MIN_ACTIVE_MEASURE_FRAC,
    min_boundary_prob: float = DEFAULT_MIN_BOUNDARY_PROB,
    id2tok: Optional[Id2Tok] = None,
    layer3_mask: Optional[Sequence[bool]] = None,
) -> ShiftedMPLMResult:
    """Compute continuous ``[0, 1]`` shifted M-PLM per-token weights for one pseudo-labeled page.

    Parameters
    ----------
    tokens : Sequence[Union[str, int]]
        Token strings or token IDs for the pseudo-labeled sequence.
    token_logprobs : Sequence[float]
        Per-token log-probabilities ``log P(t_i | context)`` (same length as ``tokens``).
    cal_temp : float
        Temperature calibration divisor (> 0, default ``1.0``).
    p0 : float
        Dead-zone threshold (default ``0.68``); measures with ``p_m <= p0`` get weight ``0.0``.
    gamma : float
        Power-law sharpness exponent (default ``2.0``).
    veto_logp : float
        Per-measure min-token log-prob veto (default ``-3.0``); any content token with
        calibrated ``logp < veto_logp`` zeroes the entire measure.
    min_active_measure_frac : float
        Prefix-integrity gate: minimum fraction of content measures with ``w_m > 0`` (default ``0.70``).
    min_boundary_prob : float
        Prefix-integrity gate: minimum probability for every structural boundary token (default ``0.85``).
    """
    tok_strs = _to_token_strings(tokens, id2tok=id2tok)
    lps_raw = token_logprobs.tolist() if hasattr(token_logprobs, "tolist") else list(token_logprobs)
    n = len(tok_strs)
    if len(lps_raw) != n:
        raise ValueError(
            f"Length mismatch: len(tokens)={n} != len(token_logprobs)={len(lps_raw)}"
        )
    if n == 0:
        return ShiftedMPLMResult(
            token_weights=[],
            measure_weights=[],
            measure_probs=[],
            measure_min_logp=[],
            active_measure_frac=0.0,
            boundary_min_prob=1.0,
            prefix_integrity_ok=False,
            page_mean_weight=0.0,
        )

    if layer3_mask is not None and len(layer3_mask) != n:
        raise ValueError(
            f"Length mismatch: len(tokens)={n} != len(layer3_mask)={len(layer3_mask)}"
        )

    temp = max(float(cal_temp), 1e-6)
    cal_lps: List[float] = [min(0.0, float(lp) / temp) for lp in lps_raw]

    # Segment token indices into measures; each measure holds all its indices + content indices
    # Layer-3 tokens (or positions marked True in layer3_mask) are excluded from content/veto pooling.
    measure_all_idx: List[List[int]] = []
    measure_content_idx: List[List[int]] = []
    cur_all: List[int] = []
    cur_content: List[int] = []

    boundary_min_prob = 1.0

    for idx, (tok, lp) in enumerate(zip(tok_strs, cal_lps)):
        if is_structural_boundary_token(tok):
            p_b = math.exp(lp)
            if p_b < boundary_min_prob:
                boundary_min_prob = p_b

        is_l3 = is_layer3_token(tok) or (bool(layer3_mask[idx]) if layer3_mask is not None else False)
        cur_all.append(idx)
        if not is_structural_token(tok) and not is_l3:
            cur_content.append(idx)

        if is_bar_delimiter(tok) or tok in _SYS_TOKENS:
            measure_all_idx.append(cur_all)
            measure_content_idx.append(cur_content)
            cur_all = []
            cur_content = []

    if cur_all:
        measure_all_idx.append(cur_all)
        measure_content_idx.append(cur_content)

    # Compute per-measure content confidence p_m, min_logp veto, and shifted power-law weight w_m
    denom_span = max(1.0 - float(p0), 1e-6)
    measure_weights: List[float] = []
    measure_probs: List[float] = []
    measure_min_logp: List[float] = []

    n_content_measures = 0
    n_active_measures = 0
    last_active_measure_w = 0.0

    for c_idxs in measure_content_idx:
        if not c_idxs:
            # Post-barline trailer segments (e.g. '</text_span> <sys>', '<eos>') inherit the
            # preceding system's active measure weight (zeroed below if prefix_ok is False).
            measure_weights.append(float(last_active_measure_w))
            measure_probs.append(0.0)
            measure_min_logp.append(0.0)
            continue

        n_content_measures += 1
        min_lp = min(cal_lps[i] for i in c_idxs)
        p_m = sum(math.exp(cal_lps[i]) for i in c_idxs) / float(len(c_idxs))

        if min_lp < float(veto_logp):
            w_m = 0.0
        else:
            scaled = (p_m - float(p0)) / denom_span
            if scaled <= 0.0:
                w_m = 0.0
            elif scaled >= 1.0:
                w_m = 1.0
            else:
                w_m = scaled ** float(gamma)

        if w_m > 0.0:
            n_active_measures += 1
            last_active_measure_w = float(w_m)

        measure_weights.append(float(w_m))
        measure_probs.append(float(p_m))
        measure_min_logp.append(float(min_lp))

    active_measure_frac = (
        float(n_active_measures) / float(n_content_measures)
        if n_content_measures > 0
        else 0.0
    )
    prefix_ok = (
        n_content_measures > 0
        and active_measure_frac >= float(min_active_measure_frac)
        and boundary_min_prob >= float(min_boundary_prob)
    )

    token_weights = [0.0] * n
    if prefix_ok:
        for idxs, w_m in zip(measure_all_idx, measure_weights):
            for idx in idxs:
                token_weights[idx] = w_m

    page_mean_weight = sum(token_weights) / float(n)
    return ShiftedMPLMResult(
        token_weights=token_weights,
        measure_weights=measure_weights,
        measure_probs=measure_probs,
        measure_min_logp=measure_min_logp,
        active_measure_frac=float(active_measure_frac),
        boundary_min_prob=float(boundary_min_prob),
        prefix_integrity_ok=bool(prefix_ok),
        page_mean_weight=float(page_mean_weight),
    )


# ---------------------------------------------------------------------------
# Unweighted-Denominator CE Reduction & _ActiveClassLabelSmoothedCE Hook Spec
# ---------------------------------------------------------------------------

def weighted_ce_unweighted_denom(
    per_tok_ce: torch.Tensor,
    token_weights: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Reduce per-token CE with continuous soft weights using an UNWEIGHTED ``N_valid`` denominator.

    Formula:
        ``N_valid = valid_mask.sum().clamp(min=1)``
        ``loss = (per_tok_ce * token_weights * valid_mask).sum() / N_valid``

    Why unweighted ``N_valid`` is mandatory:
      Dividing by ``(token_weights * valid_mask).sum()`` cancels uniform page weights
      (a ``w = 0.1`` page gets ``0.1 / 0.1 = 1.0x`` loss, identical to a ``w = 1.0`` page).
      Dividing by ``N_valid`` guarantees exact ``0.1x`` gradient scaling for ``w = 0.1``.
    """
    dtype = per_tok_ce.dtype
    valid = valid_mask.to(device=per_tok_ce.device, dtype=dtype)
    w = token_weights.to(device=per_tok_ce.device, dtype=dtype)
    n_valid = valid.sum().clamp(min=1.0)
    return (per_tok_ce * w * valid).sum() / n_valid


def active_class_soft_weighted_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masked_cols: torch.Tensor,
    token_weights: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
    pad_id: int = 0,
) -> torch.Tensor:
    """Reference differentiable active-class label-smoothed CE with soft per-token weights.

    Documents and verifies the exact ``_ActiveClassLabelSmoothedCE`` hook contract:
      - In ``uni_omr_v2._ActiveClassLabelSmoothedCE.forward``, ``scale`` is computed as
        ``w_cls / denom`` where ``denom`` depends ONLY on ``valid`` (and class weights),
        NEVER on ``token_weights``.
      - Soft M-PLM per-position weights ``token_weights`` (shape matching ``targets``)
        are multiplied into ``scale`` AFTER dividing by ``denom``:
            ``scale = (valid / valid.sum().clamp(min=1)) * token_weights``
        preserving exact ``0.1x`` loss & gradient proportionality on ``w = 0.1`` pages.
    """
    V = int(logits.shape[-1])
    ls = float(label_smoothing)
    valid = targets != int(pad_id)
    safe_t = targets.clamp(min=0, max=V - 1)

    masked_logits = logits.float().masked_fill(masked_cols, -1e30)
    lp = F.log_softmax(masked_logits, dim=-1).masked_fill(masked_cols, 0.0)
    nll = -lp.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)

    if ls > 0.0:
        n_act = (~masked_cols).sum(dim=-1).clamp(min=1).to(torch.float32)
        smooth = -lp.sum(dim=-1) / n_act
        per_tok = (1.0 - ls) * nll + ls * smooth
    else:
        per_tok = nll

    return weighted_ce_unweighted_denom(per_tok, token_weights, valid)


def compute_soft_mplm_weights(
    tokens: Sequence[Union[str, int]],
    *,
    measure_scores: Optional[Sequence[float]] = None,
    token_logprobs: Optional[Sequence[float]] = None,
    prefix_ok: bool = True,
    layer3_mask: Optional[Sequence[bool]] = None,
    id2tok: Optional[Id2Tok] = None,
    cal_temp: float = 1.0,
    p0: float = DEFAULT_P0,
    gamma: float = DEFAULT_GAMMA,
    veto_logp: float = DEFAULT_VETO_LOGP,
    min_active_measure_frac: float = DEFAULT_MIN_ACTIVE_MEASURE_FRAC,
    min_boundary_prob: float = DEFAULT_MIN_BOUNDARY_PROB,
) -> List[float]:
    """Compute per-token soft M-PLM weights from either ``token_logprobs`` or precomputed ``measure_scores``.

    - When ``token_logprobs`` is given, delegates to ``compute_shifted_measure_weights``
      and returns ``res.token_weights``.
    - When ``measure_scores`` is given, segments ``tokens`` into measures (excluding
      structural and Layer-3 tokens from content indices), maps each content measure to
      its corresponding score in ``measure_scores``, and lets post-barline ``c_idxs == []``
      trailers (e.g. ``'</text_span> <sys> <eos>'``) inherit the preceding active measure
      weight when ``prefix_ok`` is True (or ``0.0`` if ``prefix_ok`` is False).
    """
    if token_logprobs is not None:
        res = compute_shifted_measure_weights(
            tokens,
            token_logprobs,
            cal_temp=cal_temp,
            p0=p0,
            gamma=gamma,
            veto_logp=veto_logp,
            min_active_measure_frac=min_active_measure_frac,
            min_boundary_prob=min_boundary_prob,
            id2tok=id2tok,
            layer3_mask=layer3_mask,
        )
        return res.token_weights if prefix_ok else [0.0] * len(res.token_weights)

    tok_strs = _to_token_strings(tokens, id2tok=id2tok)
    n = len(tok_strs)
    if n == 0 or not prefix_ok:
        return [0.0] * n
    if layer3_mask is not None and len(layer3_mask) != n:
        raise ValueError(
            f"Length mismatch: len(tokens)={n} != len(layer3_mask)={len(layer3_mask)}"
        )

    measure_all_idx: List[List[int]] = []
    measure_content_idx: List[List[int]] = []
    cur_all: List[int] = []
    cur_content: List[int] = []

    for idx, tok in enumerate(tok_strs):
        is_l3 = is_layer3_token(tok) or (bool(layer3_mask[idx]) if layer3_mask is not None else False)
        cur_all.append(idx)
        if not is_structural_token(tok) and not is_l3:
            cur_content.append(idx)
        if is_bar_delimiter(tok) or tok in _SYS_TOKENS:
            measure_all_idx.append(cur_all)
            measure_content_idx.append(cur_content)
            cur_all = []
            cur_content = []
    if cur_all:
        measure_all_idx.append(cur_all)
        measure_content_idx.append(cur_content)

    scores = [float(s) for s in (measure_scores or ())]
    token_weights = [0.0] * n
    content_m_idx = 0
    last_active_w = 0.0
    for idxs, c_idxs in zip(measure_all_idx, measure_content_idx):
        if not c_idxs:
            w_m = last_active_w
        else:
            w_m = scores[content_m_idx] if content_m_idx < len(scores) else 0.0
            content_m_idx += 1
            if w_m > 0.0:
                last_active_w = w_m
        for idx in idxs:
            token_weights[idx] = float(w_m)
    return token_weights


def mtp_soft_weighted_ce(
    per_tok_mtp_ce: torch.Tensor,
    token_weights: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Post-denominator unweighted-N_valid CE reduction for ``mtp_heads`` with soft M-PLM weights."""
    return weighted_ce_unweighted_denom(per_tok_mtp_ce, token_weights, valid_mask)


def page_valid_mask_from_token_weights(token_weights: torch.Tensor) -> torch.Tensor:
    """Return ``[B]`` bool mask (``True`` where page has any weight > 0) for gating aux heads.

    Used to gate ``BD3``, ``SysY``, ``SysCount``, ``ModeGate``, and ``text_aux`` losses so
    pages rejected by the prefix-integrity gate (all-zero ``token_weights``) contribute
    exact ``0.0`` auxiliary gradient.
    """
    if token_weights.ndim == 1:
        return (token_weights.detach().float() > 0.0).any().unsqueeze(0)
    reduce_dims = tuple(range(1, token_weights.ndim))
    return (token_weights.detach().float() > 0.0).amax(dim=reduce_dims)


__all__ = [
    "DEFAULT_P0",
    "DEFAULT_GAMMA",
    "DEFAULT_VETO_LOGP",
    "DEFAULT_MIN_ACTIVE_MEASURE_FRAC",
    "DEFAULT_MIN_BOUNDARY_PROB",
    "ShiftedMPLMResult",
    "is_bar_delimiter",
    "is_layer3_token",
    "is_structural_token",
    "is_structural_boundary_token",
    "compute_shifted_measure_weights",
    "compute_soft_mplm_weights",
    "weighted_ce_unweighted_denom",
    "mtp_soft_weighted_ce",
    "page_valid_mask_from_token_weights",
    "active_class_soft_weighted_ce",
]

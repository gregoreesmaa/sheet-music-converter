#!/usr/bin/env python3
"""Sequence-Level GRPO / RLVR Post-Training for UniOMR v2 (EXP-L1).

Directly optimizes free-run sequence ordering (``tok_lcs``), bar/voice structure
(``bar_note_f1``), system completeness (``sys_completeness``), rest-bar excess
(``rest_bar_excess``), multi-staff consistency (``staff_drop_penalty``), and
blank-page abstention (``neg_control``) using Group-Relative Policy Optimization
(GRPO) anchored to a frozen EMA reference policy (``--kl-beta 0.04``).

Supports BOTH ``265``-vocab (``v2a``) and ``746``-vocab (``bekern-full``)
``UniOMRv2Net`` checkpoints, including ``--aniso-patch-merger`` (``PatchMerger1x2``),
``--max-mem-tokens 6144``, ``CoordKey-CA``, and ``YOCO-CLA`` KV caches.

Reuses existing utilities from ``rlvr_verifier.py``, ``rlvr_grpo.py``,
``eval_uni_suite31.py``, ``train_uni_v2.py``, ``bekern_full.py``, and
``uni_omr_v2.py`` without duplicating core logic.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import inspect
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import eval_uni_suite31 as eval_s31  # noqa: E402
import rlvr_grpo  # noqa: E402
import rlvr_verifier  # noqa: E402
import train_uni_v2  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


# ---------------------------------------------------------------------------
# Composite Sequence Reward Weights (EXP-L1)
# ---------------------------------------------------------------------------

W_TOK_LCS: float = 0.45
W_BAR_NOTE_F1: float = 0.35
W_SYS_COMPLETENESS: float = 0.20
W_REST_BAR_EXCESS: float = 0.15
W_STAFF_DROP: float = 0.25
W_NC_FP: float = 0.50

_SPECIAL_SKIP = frozenset(("<pad>", "<bos>", "PAD", "BOS"))
_SPECIAL_EOS = frozenset(("<eos>", "EOS"))
_SCHEMA_TOKENS = frozenset(bekern_full.SCHEMA_TOKENS)
_TEXT_SPAN_OPENS = frozenset(bekern_full.TEXT_SPAN_OPEN_TOKENS)
_TEXT_SPAN_CLOSE = str(bekern_full.TEXT_SPAN_CLOSE_TOKEN)

Id2Tok = Union[Mapping[int, str], Sequence[str]]


# ---------------------------------------------------------------------------
# Fast Pure-Python Composite OMR Sequence Reward (< 5 ms / sample on CPU)
# ---------------------------------------------------------------------------

def _lookup_tok(tid: int, id2tok: Optional[Id2Tok]) -> str:
    if id2tok is None:
        return bekern_full.FULL_ID_TO_TOKEN.get(tid, "")
    if isinstance(id2tok, Mapping):
        return str(id2tok.get(tid, ""))
    if 0 <= tid < len(id2tok):
        return str(id2tok[tid])
    return ""


def _normalize_tokens(
    seq: Union[str, Sequence[str], Sequence[int]],
    id2tok: Optional[Id2Tok] = None,
) -> List[str]:
    """Normalize string, token-list, or token-ID sequence into cleaned token strings."""
    if seq is None:
        return []
    if isinstance(seq, str):
        raw: List[str] = seq.split()
    else:
        items = seq.tolist() if hasattr(seq, "tolist") else list(seq)
        if not items:
            return []
        if isinstance(items[0], (int, np.integer)):
            raw = [_lookup_tok(int(t), id2tok) for t in items]
        else:
            raw = [str(t) for t in items]

    out: List[str] = []
    for tok in raw:
        if not tok:
            continue
        if tok in _SPECIAL_EOS:
            break
        if tok in _SPECIAL_SKIP:
            continue
        out.append(tok)
    return out


def _strip_layer3_and_schema(toks: Sequence[str]) -> List[str]:
    """Return music-layer tokens only (strips ``<schema:*>`` and Layer-3 text spans).

    Prevents free-text lyric/tempo payloads inside ``<open> ... </text_span>``
    from corrupting pitched-note extraction, rest counts, or ``<staff>`` checks.
    """
    music: List[str] = []
    in_text_span = False
    for tok in toks:
        if in_text_span:
            if tok == _TEXT_SPAN_CLOSE:
                in_text_span = False
            continue
        if tok in _TEXT_SPAN_OPENS:
            in_text_span = True
            continue
        if tok in _SCHEMA_TOKENS or tok == _TEXT_SPAN_CLOSE:
            continue
        music.append(tok)
    return music


def _fast_tok_lcs_f1(pred_toks: Sequence[str], ref_toks: Sequence[str]) -> float:
    """Exact bit-parallel token LCS F1 (``2 * LCS / (|pred| + |ref|)``) in O(|b|*|a|/64)."""
    n_p = len(pred_toks)
    n_r = len(ref_toks)
    if n_p == 0 and n_r == 0:
        return 1.0
    if n_p == 0 or n_r == 0:
        return 0.0
    sym_map: Dict[str, int] = {}
    pred_ids: List[int] = []
    for t in pred_toks:
        sid = sym_map.get(t)
        if sid is None:
            sid = len(sym_map)
            sym_map[t] = sid
        pred_ids.append(sid)
    ref_ids: List[int] = []
    for t in ref_toks:
        sid = sym_map.get(t)
        if sid is None:
            sid = len(sym_map)
            sym_map[t] = sid
        ref_ids.append(sid)
    lcs_len = rlvr_verifier._bit_parallel_lcs_len(pred_ids, ref_ids)
    return (2.0 * float(lcs_len)) / float(n_p + n_r)


def compute_omr_sequence_reward(
    pred_toks: Union[str, Sequence[str], Sequence[int]],
    ref_toks: Union[str, Sequence[str], Sequence[int]],
    *,
    id2tok: Optional[Id2Tok] = None,
    is_neg_control: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute composite sequence-level OMR reward in pure Python (< 5 ms/sample on CPU).

    Normal music rows (``ref_toks != []``):
      ``R = 0.45 * tok_lcs + 0.35 * bar_note_f1 + 0.20 * sys_completeness
            - 0.15 * min(1.0, rest_bar_excess / 10.0)
            - 0.25 * staff_drop_penalty
            - 0.50 * nc_fp_penalty``

    Negative-control rows (``ref_toks == []``):
      ``R = +1.0`` if ``pred_toks == []`` (clean abstention),
      else ``-1.0 * min(1.0, len(pred_toks) / 20.0)``.
    """
    pred_clean = _normalize_tokens(pred_toks, id2tok=id2tok)
    ref_clean = _normalize_tokens(ref_toks, id2tok=id2tok)

    neg_ctrl = (len(ref_clean) == 0) if is_neg_control is None else bool(is_neg_control)
    if neg_ctrl and len(ref_clean) == 0:
        if len(pred_clean) == 0:
            return {
                "reward": 1.0,
                "tok_lcs": 1.0,
                "bar_note_f1": 1.0,
                "sys_completeness": 1.0,
                "rest_bar_excess": 0,
                "rbe_penalty": 0.0,
                "staff_drop_penalty": 0.0,
                "nc_fp_penalty": 0.0,
                "is_neg_control": True,
                "n_sys_pred": 0,
                "n_sys_ref": 0,
                "n_bars_pred": 0,
                "n_bars_ref": 0,
                "n_staff_pred": 0,
                "n_staff_ref": 0,
            }
        nc_fp = min(1.0, float(len(pred_clean)) / 20.0)
        return {
            "reward": float(-1.0 * nc_fp),
            "tok_lcs": 0.0,
            "bar_note_f1": 0.0,
            "sys_completeness": 0.0,
            "rest_bar_excess": 0,
            "rbe_penalty": 0.0,
            "staff_drop_penalty": 0.0,
            "nc_fp_penalty": float(nc_fp),
            "is_neg_control": True,
            "n_sys_pred": 0,
            "n_sys_ref": 0,
            "n_bars_pred": 0,
            "n_bars_ref": 0,
            "n_staff_pred": 0,
            "n_staff_ref": 0,
        }

    # 1. Exact bit-parallel token LCS F1 (includes all layers & Layer-3 spans)
    tok_lcs = _fast_tok_lcs_f1(pred_clean, ref_clean)

    # 2. Music-layer structural parse (strip <schema:*> & Layer-3 text spans)
    pred_music = _strip_layer3_and_schema(pred_clean)
    ref_music = _strip_layer3_and_schema(ref_clean)

    n_sys_pred, pred_bars, rest_pred, max_voice_pred = rlvr_verifier._parse_bekern_structure(pred_music)
    n_sys_ref, ref_bars, rest_ref, max_voice_ref = rlvr_verifier._parse_bekern_structure(ref_music)

    # 3. Per-bar pitched-note multiset F1
    bar_note_f1 = rlvr_verifier._compute_bar_note_f1(pred_bars, ref_bars)

    # 4. System & measure completeness
    m_pred = len(pred_bars)
    m_ref = len(ref_bars)
    if n_sys_pred == 0 and n_sys_ref > 0:
        sys_completeness = 0.0
    else:
        sys_match = max(0.0, 1.0 - abs(n_sys_pred - n_sys_ref) / float(max(n_sys_ref, 1)))
        bar_match = max(0.0, 1.0 - abs(m_pred - m_ref) / float(max(m_ref, 1)))
        sys_completeness = float(sys_match * bar_match)

    # 5. Rest-bar excess penalty
    rest_bar_excess = max(0, int(rest_pred) - int(rest_ref))
    rbe_penalty = min(1.0, float(rest_bar_excess) / 10.0)

    # 6. <staff> and multi-voice drop consistency penalty
    n_staff_pred = sum(1 for t in pred_music if t == "<staff>")
    n_staff_ref = sum(1 for t in ref_music if t == "<staff>")
    staff_sep_drop = (
        max(0.0, float(n_staff_ref - n_staff_pred) / float(n_staff_ref))
        if n_staff_ref > 0
        else 0.0
    )
    voice_drop = (
        max(0.0, float(max_voice_ref - max_voice_pred) / float(max_voice_ref))
        if max_voice_ref > 1
        else 0.0
    )
    staff_drop_penalty = min(1.0, max(staff_sep_drop, voice_drop))

    # 7. Negative-control false-positive penalty (0.0 on normal music rows)
    nc_fp_penalty = 0.0

    reward = (
        W_TOK_LCS * tok_lcs
        + W_BAR_NOTE_F1 * bar_note_f1
        + W_SYS_COMPLETENESS * sys_completeness
        - W_REST_BAR_EXCESS * rbe_penalty
        - W_STAFF_DROP * staff_drop_penalty
        - W_NC_FP * nc_fp_penalty
    )

    return {
        "reward": float(reward),
        "tok_lcs": float(tok_lcs),
        "bar_note_f1": float(bar_note_f1),
        "sys_completeness": float(sys_completeness),
        "rest_bar_excess": int(rest_bar_excess),
        "rbe_penalty": float(rbe_penalty),
        "staff_drop_penalty": float(staff_drop_penalty),
        "nc_fp_penalty": float(nc_fp_penalty),
        "is_neg_control": False,
        "n_sys_pred": int(n_sys_pred),
        "n_sys_ref": int(n_sys_ref),
        "n_bars_pred": int(m_pred),
        "n_bars_ref": int(m_ref),
        "n_staff_pred": int(n_staff_pred),
        "n_staff_ref": int(n_staff_ref),
    }


# ---------------------------------------------------------------------------
# UniOMR v2 Rollout Sampling & Log-Prob Helpers (265-vocab & 746-vocab)
# ---------------------------------------------------------------------------

def _model_vocab_size(model: nn.Module) -> int:
    cfg = getattr(model, "cfg", None)
    if cfg is not None and hasattr(cfg, "vocab_size"):
        return int(cfg.vocab_size)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and hasattr(lm_head, "out_features"):
        return int(lm_head.out_features)
    return int(bekern_full.LEGACY_VOCAB_SIZE)


def _supports_kwarg(fn: Any, name: str) -> bool:
    return name in inspect.signature(fn).parameters


def _encode_v2_with_coord(
    model: nn.Module,
    images: torch.Tensor,
    keep_ratio_override: Optional[float] = None,
) -> Tuple[Any, Optional[torch.Tensor]]:
    """Encode images and return ``(mem_levels, coord_feat)``."""
    out = model.encode_image(
        images,
        keep_ratio_override=keep_ratio_override,
        return_aux=False,
    )
    mem_levels = out[0]
    router_info = out[2] if len(out) >= 3 and isinstance(out[2], dict) else {}
    coord_feat = router_info.get("coord_feat", None)
    return mem_levels, coord_feat


def _repeat_optional_tensor(t: Optional[torch.Tensor], repeats: int) -> Optional[torch.Tensor]:
    if t is None:
        return None
    return t.repeat_interleave(repeats, dim=0)


def _decode_v2_step(
    model: nn.Module,
    cur_ids: torch.Tensor,
    memory: Optional[Any],
    past_kvs: Optional[Any],
    coord_feat: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Any]:
    """Run one KV-cached decoder step on ``UniOMRv2Net`` (supports CoordKey-CA & YOCO-CLA)."""
    kwargs: Dict[str, Any] = dict(
        memory=memory,
        return_mtp=False,
        past_kvs=past_kvs,
        use_cache=True,
        apply_tok_dropout=False,
    )
    if _supports_kwarg(model.decode_tokens, "return_aux"):
        kwargs["return_aux"] = False
    if coord_feat is not None and _supports_kwarg(model.decode_tokens, "coord_feat"):
        kwargs["coord_feat"] = coord_feat
    out = model.decode_tokens(cur_ids, **kwargs)
    return out[0], out[2]


def _decode_v2_full(
    model: nn.Module,
    inp_ids: torch.Tensor,
    memory: Any,
    coord_feat: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run full teacher-forced decoder pass on ``UniOMRv2Net``."""
    kwargs: Dict[str, Any] = dict(
        memory=memory,
        return_mtp=False,
        use_cache=False,
        apply_tok_dropout=False,
    )
    if _supports_kwarg(model.decode_tokens, "return_aux"):
        kwargs["return_aux"] = False
    if coord_feat is not None and _supports_kwarg(model.decode_tokens, "coord_feat"):
        kwargs["coord_feat"] = coord_feat
    out = model.decode_tokens(inp_ids, **kwargs)
    return out[0]


@torch.no_grad()
def sample_v2_rollouts(
    model: nn.Module,
    images: torch.Tensor,
    *,
    group_size: int = 4,
    max_len: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.95,
    use_grammar: bool = True,
    strict_grammar: bool = False,
    keep_ratio_override: Optional[float] = None,
    amp_dtype: Optional[torch.dtype] = None,
) -> rlvr_grpo.RolloutBatch:
    """Sample ``G`` rollouts per page under ``BekernFullGrammarState`` (746) or ``PrefixState`` (265)."""
    G = int(group_size)
    if G < 1:
        raise ValueError(f"group_size must be >= 1, got {G}")
    if max_len < 1:
        raise ValueError(f"max_len must be >= 1, got {max_len}")

    was_training = model.training
    model.eval()
    use_amp = (amp_dtype is not None) and (images.device.type == "cuda")
    try:
        B = int(images.shape[0])
        device = images.device
        vocab_size = _model_vocab_size(model)
        pad_id, bos_id, eos_id, _, tok_to_id, _ = eval_s31._vocab_spec(vocab_size)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            mem, coord_feat = _encode_v2_with_coord(
                model, images, keep_ratio_override=keep_ratio_override
            )
        mem_exp = rlvr_grpo._repeat_memory(mem, G)
        coord_exp = _repeat_optional_tensor(coord_feat, G)

        N = B * G
        cur_ids = torch.full((N, 1), bos_id, dtype=torch.long, device=device)
        past_kvs: Optional[Any] = None
        finished = torch.zeros(N, dtype=torch.bool, device=device)

        states: Optional[List[Any]] = None
        if use_grammar:
            states = [
                eval_s31._make_grammar_state(
                    vocab_size, strict=strict_grammar, vocab_map=tok_to_id
                )
                for _ in range(N)
            ]

        out_tokens: List[torch.Tensor] = [cur_ids]
        old_lp_steps: List[torch.Tensor] = []
        mask_steps: List[torch.Tensor] = []

        for _ in range(int(max_len)):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, past_kvs = _decode_v2_step(
                    model,
                    cur_ids,
                    memory=mem_exp if past_kvs is None else None,
                    past_kvs=past_kvs,
                    coord_feat=coord_exp if past_kvs is None else None,
                )
            raw_step = logits[:, -1, :].float()  # (N, V)
            raw_log_probs = F.log_softmax(raw_step, dim=-1)

            if states is not None:
                masked_step = torch.full_like(raw_step, float("-inf"))
                for idx in range(N):
                    if bool(finished[idx]):
                        masked_step[idx, pad_id] = 0.0
                        continue
                    allowed = eval_s31._allowed_ids_for_state(states[idx], vocab_size)
                    if allowed:
                        idx_t = torch.tensor(allowed, dtype=torch.long, device=device)
                        masked_step[idx, idx_t] = raw_step[idx, idx_t]
                    else:
                        masked_step[idx] = raw_step[idx]
                sample_logits = masked_step
            else:
                sample_logits = raw_step.clone()
                sample_logits[:, pad_id] = float("-inf")
                sample_logits[:, bos_id] = float("-inf")

            next_tok = rlvr_grpo.sample_top_p(
                sample_logits, temperature=temperature, top_p=top_p
            )
            active = ~finished
            next_tok = torch.where(active, next_tok, torch.full_like(next_tok, pad_id))

            step_lp = raw_log_probs.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
            step_lp = torch.where(active, step_lp, torch.zeros_like(step_lp))

            out_tokens.append(next_tok.unsqueeze(1))
            old_lp_steps.append(step_lp.unsqueeze(1))
            mask_steps.append(active.to(torch.float32).unsqueeze(1))

            if states is not None:
                for idx in range(N):
                    if bool(active[idx]):
                        states[idx] = eval_s31._advance_grammar_state(
                            states[idx],
                            int(next_tok[idx].item()),
                            strict=strict_grammar,
                            vocab_size=vocab_size,
                        )

            finished = finished | (next_tok == eos_id)
            if bool(finished.all()):
                break
            cur_ids = next_tok.unsqueeze(1)

        seq_flat = torch.cat(out_tokens, dim=1)         # (B*G, L)
        old_lp_flat = torch.cat(old_lp_steps, dim=1)    # (B*G, L-1)
        mask_flat = torch.cat(mask_steps, dim=1)        # (B*G, L-1)

        L = int(seq_flat.shape[1])
        seq_ids = seq_flat.view(B, G, L)
        old_log_probs = old_lp_flat.view(B, G, L - 1)
        action_mask = mask_flat.view(B, G, L - 1)

        decoded: List[List[List[str]]] = []
        for b in range(B):
            row: List[List[str]] = []
            for g in range(G):
                ids_list = seq_ids[b, g].tolist()
                row.append(
                    eval_s31.decode_uni_compat(
                        ids_list, vocab_size=vocab_size, skip_special=True
                    )
                )
            decoded.append(row)

        return rlvr_grpo.RolloutBatch(
            seq_ids=seq_ids,
            old_log_probs=old_log_probs,
            action_mask=action_mask,
            decoded_tokens=decoded,
            terminated_eos=finished.view(B, G),
        )
    finally:
        if was_training:
            model.train()


def compute_v2_sequence_logprobs(
    model: nn.Module,
    images: torch.Tensor,
    seq_ids: torch.Tensor,
    *,
    keep_ratio_override: Optional[float] = None,
    amp_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Compute per-token policy log-probs ``(B, G, L-1)`` for ``seq_ids`` ``(B, G, L)``."""
    if seq_ids.ndim != 3:
        raise ValueError(f"Expected seq_ids of shape (B, G, L), got {tuple(seq_ids.shape)}")
    B, G, L = seq_ids.shape
    if L < 2:
        raise ValueError(f"seq_ids length must be >= 2 (BOS + >=1 token), got {L}")

    use_amp = (amp_dtype is not None) and (images.device.type == "cuda")
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        mem, coord_feat = _encode_v2_with_coord(
            model, images, keep_ratio_override=keep_ratio_override
        )
        mem_exp = rlvr_grpo._repeat_memory(mem, G)
        coord_exp = _repeat_optional_tensor(coord_feat, G)

        flat_seq = seq_ids.reshape(B * G, L)
        inp_ids = flat_seq[:, :-1]
        tgt_ids = flat_seq[:, 1:]

        logits = _decode_v2_full(model, inp_ids, mem_exp, coord_feat=coord_exp)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok_lp = log_probs.gather(-1, tgt_ids.unsqueeze(-1)).squeeze(-1)
    return tok_lp.view(B, G, L - 1)


# ---------------------------------------------------------------------------
# GRPO Training Step & Frozen Reference Anchor
# ---------------------------------------------------------------------------

@dataclass
class GRPOTrainerConfig:
    """Hyperparameters for EXP-L1 Sequence-Level GRPO / RLVR post-training."""

    group_size: int = 4
    max_len: int = 512
    temperature: float = 0.7
    top_p: float = 0.95
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    adv_eps: float = 1e-6
    use_grammar: bool = True
    strict_grammar: bool = False
    keep_ratio_override: Optional[float] = None


def make_frozen_reference(model: nn.Module) -> nn.Module:
    """Create a frozen, eval-mode deep copy of ``model`` as the KL reference anchor."""
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    return ref_model


def grpo_rlvr_step(
    model: nn.Module,
    ref_model: nn.Module,
    images: torch.Tensor,
    ref_tokens_batch: Sequence[Union[str, Sequence[str]]],
    *,
    cfg: Optional[GRPOTrainerConfig] = None,
    amp_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Run one complete EXP-L1 GRPO/RLVR step on a batch of pages.

    1. Samples ``G`` FSA-constrained rollouts per page.
    2. Scores each rollout with ``compute_omr_sequence_reward``.
    3. Computes group-normalized advantages ``(r_i - mean(r)) / (std(r) + 1e-6)``.
    4. Evaluates current policy & frozen EMA reference log-probs.
    5. Computes clipped GRPO surrogate + KL-to-reference penalty (``--kl-beta 0.04``).
    """
    c = cfg if cfg is not None else GRPOTrainerConfig()
    B = int(images.shape[0])
    if len(ref_tokens_batch) != B:
        raise ValueError(
            f"Expected {B} reference sequences to match images batch, got {len(ref_tokens_batch)}"
        )

    rollouts = sample_v2_rollouts(
        model,
        images,
        group_size=c.group_size,
        max_len=c.max_len,
        temperature=c.temperature,
        top_p=c.top_p,
        use_grammar=c.use_grammar,
        strict_grammar=c.strict_grammar,
        keep_ratio_override=c.keep_ratio_override,
        amp_dtype=amp_dtype,
    )

    G = int(c.group_size)
    rewards = torch.zeros((B, G), dtype=torch.float32, device=images.device)
    metric_keys = (
        "tok_lcs",
        "bar_note_f1",
        "sys_completeness",
        "rbe_penalty",
        "staff_drop_penalty",
        "nc_fp_penalty",
    )
    sums: Dict[str, float] = {k: 0.0 for k in metric_keys}
    n_neg_ctrl = 0

    for b in range(B):
        ref_b = ref_tokens_batch[b]
        for g in range(G):
            res = compute_omr_sequence_reward(rollouts.decoded_tokens[b][g], ref_b)
            rewards[b, g] = float(res["reward"])
            if g == 0 and res["is_neg_control"]:
                n_neg_ctrl += 1
            for k in metric_keys:
                sums[k] += float(res[k])

    advantages = rlvr_grpo.compute_group_advantages(rewards, eps=c.adv_eps)

    new_log_probs = compute_v2_sequence_logprobs(
        model,
        images,
        rollouts.seq_ids,
        keep_ratio_override=c.keep_ratio_override,
        amp_dtype=amp_dtype,
    )
    with torch.no_grad():
        ref_was_training = ref_model.training
        ref_model.eval()
        try:
            ref_log_probs = compute_v2_sequence_logprobs(
                ref_model,
                images,
                rollouts.seq_ids,
                keep_ratio_override=c.keep_ratio_override,
                amp_dtype=amp_dtype,
            )
        finally:
            if ref_was_training:
                ref_model.train()

    loss_dict = rlvr_grpo.grpo_loss(
        new_log_probs,
        rollouts.old_log_probs,
        ref_log_probs,
        advantages,
        rollouts.action_mask,
        clip_eps=c.clip_eps,
        kl_beta=c.kl_beta,
    )

    denom = float(max(1, B * G))
    stats: Dict[str, Any] = {
        "loss": float(loss_dict["loss"].detach().item()),
        "pg_loss": float(loss_dict["pg_loss"].detach().item()),
        "kl_loss": float(loss_dict["kl_loss"].detach().item()),
        "mean_ratio": float(loss_dict["mean_ratio"].detach().item()),
        "clip_frac": float(loss_dict["clip_frac"].detach().item()),
        "mean_reward": float(rewards.mean().item()),
        "std_reward": float(rewards.std(unbiased=False).item()),
        "mean_tok_lcs": sums["tok_lcs"] / denom,
        "mean_bar_note_f1": sums["bar_note_f1"] / denom,
        "mean_sys_completeness": sums["sys_completeness"] / denom,
        "mean_rbe_penalty": sums["rbe_penalty"] / denom,
        "mean_staff_drop_penalty": sums["staff_drop_penalty"] / denom,
        "mean_nc_fp_penalty": sums["nc_fp_penalty"] / denom,
        "n_neg_ctrl": int(n_neg_ctrl),
        "seq_len": int(rollouts.seq_ids.shape[-1]),
        "rewards": rewards.detach(),
        "advantages": advantages.detach(),
    }
    return loss_dict["loss"], stats


# ---------------------------------------------------------------------------
# Manifest Loading, Image Preprocessing & Checkpointing
# ---------------------------------------------------------------------------

def load_page_tensor(
    img_path: Path,
    *,
    max_width: int = 1024,
    max_height: int = 1536,
    div_multiple: int = 16,
) -> torch.Tensor:
    """Load an RGB page image as float32 ``(3, H, W)`` in ``[0, 1]`` with dims divisible by ``div_multiple``."""
    with Image.open(img_path) as pil_im:
        im = pil_im.convert("RGB")
        w, h = im.size
        scale = min(1.0, float(max_width) / max(1, w), float(max_height) / max(1, h))
        nw = max(div_multiple, int(round(w * scale / div_multiple)) * div_multiple)
        nh = max(div_multiple, int(round(h * scale / div_multiple)) * div_multiple)
        if (nw, nh) != (w, h):
            im = im.resize((nw, nh), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_ref_tokens_from_files(bekern_paths: Sequence[Path]) -> List[str]:
    """Read and join per-system beKern files with ``<sys>`` separators (empty list for neg_control)."""
    if not bekern_paths:
        return []
    parts: List[List[str]] = []
    for bp in bekern_paths:
        txt = Path(bp).read_text(encoding="utf-8").strip()
        toks = txt.split()
        if toks:
            parts.append(toks)
    if not parts:
        return []
    out: List[str] = []
    for idx, p in enumerate(parts):
        if idx > 0:
            out.append("<sys>")
        out.extend(p)
    return out


def pad_image_batch(imgs: Sequence[torch.Tensor]) -> torch.Tensor:
    """Pad variable-size ``(3, H, W)`` tensors to batch max ``(B, 3, H_max, W_max)`` with white (1.0)."""
    if len(imgs) == 1:
        return imgs[0].unsqueeze(0)
    max_h = max(int(t.shape[1]) for t in imgs)
    max_w = max(int(t.shape[2]) for t in imgs)
    batch = torch.ones((len(imgs), 3, max_h, max_w), dtype=imgs[0].dtype)
    for i, t in enumerate(imgs):
        _, h, w = t.shape
        batch[i, :, :h, :w] = t
    return batch


def save_grpo_checkpoint(
    out_dir: Path,
    model: UniOMRv2Net,
    optimizer: torch.optim.Optimizer,
    step: int,
    args: argparse.Namespace,
) -> Path:
    """Save a UniOMR v2-compatible checkpoint to ``out_dir/step_{step:06d}.pt`` and ``latest.pt``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": int(step),
        "cfg": asdict(model.cfg),
        "vocab": train_uni_v2._model_vocab_list(model.cfg),
        "args": vars(args),
    }
    step_path = out_dir / f"step_{int(step):06d}.pt"
    tmp_path = out_dir / f"step_{int(step):06d}.pt.tmp"
    torch.save(payload, str(tmp_path))
    tmp_path.replace(step_path)

    latest_path = out_dir / "latest.pt"
    latest_tmp = out_dir / "latest.pt.tmp"
    torch.save(payload, str(latest_tmp))
    latest_tmp.replace(latest_path)
    return step_path


# ---------------------------------------------------------------------------
# Model Construction, CPU Smoke Test & Main Loop
# ---------------------------------------------------------------------------

def build_config_from_args(args: argparse.Namespace) -> UniOMRv2Config:
    """Construct ``UniOMRv2Config`` honoring ``--preset``, ``--bekern-full``, ``--aniso-patch-merger``, ``--max-mem-tokens``."""
    overrides: Dict[str, Any] = {
        "max_mem_tokens": int(args.max_mem_tokens),
        "aniso_patch_merger": bool(args.aniso_patch_merger),
        "grad_checkpoint": bool(getattr(args, "grad_checkpoint", False)),
        "use_sys_y_aux": False,
        "use_sys_count_aux": False,
        "use_staff_seg_aux": False,
        "use_stroke_hog_head": False,
    }
    if bool(args.bekern_full):
        overrides.update(
            bekern_full=True,
            vocab_size=bekern_full.FULL_VOCAB_SIZE,
            pad_id=bekern_full.PAD_ID,
            bos_id=bekern_full.BOS_ID,
            eos_id=bekern_full.EOS_ID,
            sys_id=bekern_full.SYS_ID,
            music_vocab_end=bekern_full.MUSIC_VOCAB_END,
            use_text_aux_head=True,
            text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
            text_aux_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        )
    return train_uni_v2.build_v2_config(args.preset, **overrides)


def run_cpu_smoke(args: argparse.Namespace) -> Dict[str, Any]:
    """Run a 2-step CPU smoke test on a tiny synthetic ``UniOMRv2Net`` (265-vocab or 746-vocab)."""
    torch.manual_seed(int(args.seed))
    random.seed(int(args.seed))

    tiny_overrides: Dict[str, Any] = dict(
        max_mem_tokens=min(256, int(args.max_mem_tokens)),
        aniso_patch_merger=bool(args.aniso_patch_merger),
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    if bool(args.bekern_full):
        tiny_overrides.update(
            bekern_full=True,
            vocab_size=bekern_full.FULL_VOCAB_SIZE,
            pad_id=bekern_full.PAD_ID,
            bos_id=bekern_full.BOS_ID,
            eos_id=bekern_full.EOS_ID,
            sys_id=bekern_full.SYS_ID,
            music_vocab_end=bekern_full.MUSIC_VOCAB_END,
            use_text_aux_head=True,
            text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
            text_aux_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        )

    cfg = train_uni_v2.uni_omr_v2_tiny(**tiny_overrides)
    model = UniOMRv2Net(cfg)
    ref_model = make_frozen_reference(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=0.0)

    grpo_cfg = GRPOTrainerConfig(
        group_size=int(args.group_size),
        max_len=min(16, int(args.max_len)),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        clip_eps=float(args.clip_eps),
        kl_beta=float(args.kl_beta),
        use_grammar=not bool(args.no_grammar),
        strict_grammar=bool(args.strict_grammar),
    )

    sample_music = (
        "<schema:full> clef-G2 k0 t4/4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"
        if bool(args.bekern_full)
        else "clef-G2 k0 t4/4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"
    )
    ref_batch: List[Union[str, List[str]]] = [sample_music, []]  # 1 music + 1 neg_control
    n_steps = min(2, max(1, int(args.max_steps)))
    history: List[Dict[str, float]] = []

    model.train()
    for step in range(1, n_steps + 1):
        images = torch.rand((2, 3, 64, 64), dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        loss, stats = grpo_rlvr_step(model, ref_model, images, ref_batch, cfg=grpo_cfg)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite GRPO smoke loss at step {step}: {loss.item()}")
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip)))
        optimizer.step()
        entry = {
            "step": float(step),
            "loss": float(stats["loss"]),
            "pg_loss": float(stats["pg_loss"]),
            "kl_loss": float(stats["kl_loss"]),
            "mean_reward": float(stats["mean_reward"]),
            "grad_norm": grad_norm,
        }
        history.append(entry)
        print(
            f"[cpu-smoke] step={step}/{n_steps} vocab={cfg.vocab_size} "
            f"aniso={cfg.aniso_patch_merger} loss={entry['loss']:.4f} "
            f"pg={entry['pg_loss']:.4f} kl={entry['kl_loss']:.4f} "
            f"rew={entry['mean_reward']:.4f} grad_norm={grad_norm:.4f}"
        )

    return {"vocab_size": int(cfg.vocab_size), "steps": n_steps, "history": history}


def train_grpo_rlvr(args: argparse.Namespace) -> None:
    """Run full EXP-L1 GRPO/RLVR post-training over ``--manifest``."""
    if bool(args.no_cudnn):
        torch.backends.cudnn.enabled = False

    if bool(args.cpu_smoke):
        run_cpu_smoke(args)
        return

    if not args.manifest:
        raise ValueError("--manifest is required unless --cpu-smoke is set.")

    torch.manual_seed(int(args.seed))
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (bool(args.bf16) and device.type == "cuda") else None

    cfg = build_config_from_args(args)
    model = UniOMRv2Net(cfg).to(device)
    if args.init_from:
        load_info = train_uni_v2.load_v2_checkpoint(model, Path(args.init_from), encoder_only=False)
        print(f"[init] loaded policy checkpoint {args.init_from}: {load_info}")

    if args.ref_ckpt:
        ref_model = UniOMRv2Net(cfg).to(device)
        train_uni_v2.load_v2_checkpoint(ref_model, Path(args.ref_ckpt), encoder_only=False)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
    else:
        ref_model = make_frozen_reference(model)

    rows = train_uni_v2.load_fullpage_manifest_rows(Path(args.manifest))
    if not rows:
        raise RuntimeError(f"No valid rows found in manifest: {args.manifest}")
    print(
        f"[data] loaded {len(rows)} manifest rows from {args.manifest} "
        f"(vocab={cfg.vocab_size}, aniso={cfg.aniso_patch_merger}, "
        f"max_mem={cfg.max_mem_tokens}, kl_beta={args.kl_beta}, G={args.group_size})"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    grpo_cfg = GRPOTrainerConfig(
        group_size=int(args.group_size),
        max_len=int(args.max_len),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        clip_eps=float(args.clip_eps),
        kl_beta=float(args.kl_beta),
        use_grammar=not bool(args.no_grammar),
        strict_grammar=bool(args.strict_grammar),
    )

    out_dir = Path(args.out_dir)
    rng = random.Random(int(args.seed))
    grad_accum = max(1, int(args.grad_accum))
    batch_size = max(1, int(args.batch_size))

    model.train()
    t0 = time.perf_counter()
    for step in range(1, int(args.max_steps) + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        last_stats: Dict[str, Any] = {}

        for _ in range(grad_accum):
            chosen = [rng.choice(rows) for _ in range(batch_size)]
            img_tensors = [
                load_page_tensor(
                    r[0], max_width=int(args.max_width), max_height=int(args.max_height)
                )
                for r in chosen
            ]
            images = pad_image_batch(img_tensors).to(device, non_blocking=True)
            ref_toks_batch = [load_ref_tokens_from_files(r[1]) for r in chosen]

            loss, stats = grpo_rlvr_step(
                model,
                ref_model,
                images,
                ref_toks_batch,
                cfg=grpo_cfg,
                amp_dtype=amp_dtype,
            )
            scaled_loss = loss / float(grad_accum)
            if torch.isfinite(scaled_loss):
                scaled_loss.backward()
                accum_loss += float(scaled_loss.detach().item())
            last_stats = stats

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip)))
        optimizer.step()

        if step == 1 or (step % max(1, int(args.log_every)) == 0) or step == int(args.max_steps):
            elapsed = time.perf_counter() - t0
            print(
                f"[grpo] step={step}/{args.max_steps} loss={accum_loss:.4f} "
                f"pg={last_stats.get('pg_loss', 0.0):.4f} kl={last_stats.get('kl_loss', 0.0):.4f} "
                f"rew={last_stats.get('mean_reward', 0.0):.4f} "
                f"lcs={last_stats.get('mean_tok_lcs', 0.0):.3f} "
                f"barF1={last_stats.get('mean_bar_note_f1', 0.0):.3f} "
                f"sys={last_stats.get('mean_sys_completeness', 0.0):.3f} "
                f"grad={grad_norm:.3f} elapsed={elapsed:.1f}s"
            )

        if int(args.save_every) > 0 and (step % int(args.save_every) == 0 or step == int(args.max_steps)):
            ckpt_p = save_grpo_checkpoint(out_dir, model, optimizer, step, args)
            print(f"[ckpt] saved {ckpt_p}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="EXP-L1 Sequence-Level GRPO / RLVR Post-Trainer for UniOMR v2 (265 & 746 vocab)."
    )
    ap.add_argument("--init-from", type=str, default=None, help="Warm-start UniOMRv2Net checkpoint path.")
    ap.add_argument("--ref-ckpt", type=str, default=None, help="Optional separate frozen EMA reference checkpoint.")
    ap.add_argument("--manifest", type=str, default=None, help="Full-page JSONL manifest path.")
    ap.add_argument("--out-dir", type=str, default="out/grpo_rlvr", help="Output directory for checkpoints.")
    ap.add_argument(
        "--preset",
        type=str,
        default="iter15_pro200m",
        help="UniOMRv2Net preset (iter15_pro200m, iter16_pro200m, small_45m, edge85m, pro200m, tiny).",
    )
    ap.add_argument("--bekern-full", action="store_true", help="Enable 746-vocab bekern-full mode.")
    ap.add_argument("--aniso-patch-merger", action="store_true", help="Enable anisotropic 1x2 patch merger.")
    ap.add_argument("--max-mem-tokens", type=int, default=6144, help="Max visual encoder memory tokens (default: 6144).")
    ap.add_argument("--group-size", type=int, default=4, help="GRPO rollout group size G (default: 4).")
    ap.add_argument("--temperature", type=float, default=0.7, help="Rollout sampling temperature (default: 0.7).")
    ap.add_argument("--top-p", type=float, default=0.95, help="Rollout nucleus top-p (default: 0.95).")
    ap.add_argument("--clip-eps", type=float, default=0.2, help="Clipped PPO/GRPO surrogate epsilon (default: 0.2).")
    ap.add_argument("--kl-beta", type=float, default=0.04, help="Frozen EMA reference KL penalty weight (default: 0.04).")
    ap.add_argument("--max-len", type=int, default=512, help="Max rollout tokens per page (default: 512).")
    ap.add_argument("--no-grammar", action="store_true", help="Disable FSA grammar constraints during rollouts.")
    ap.add_argument("--strict-grammar", action="store_true", help="Enable strict FSA mode during rollouts.")
    ap.add_argument("--lr", type=float, default=1e-5, help="AdamW learning rate (default: 1e-5).")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (default: 0.01).")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient norm clip (default: 1.0).")
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (default: 1).")
    ap.add_argument("--batch-size", type=int, default=1, help="Pages per GRPO micro-step (default: 1).")
    ap.add_argument("--max-width", type=int, default=1024, help="Max input image width (default: 1024).")
    ap.add_argument("--max-height", type=int, default=1536, help="Max input image height (default: 1536).")
    ap.add_argument("--no-cudnn", action="store_true", help="Disable cuDNN (mandatory on Windows cuDNN 9.10).")
    ap.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 autocast.")
    ap.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing to fit L4/A100 VRAM.")
    ap.add_argument("--max-steps", type=int, default=2000, help="Total GRPO optimizer steps (default: 2000).")
    ap.add_argument("--save-every", type=int, default=250, help="Checkpoint save interval in steps (default: 250).")
    ap.add_argument("--log-every", type=int, default=10, help="Console log interval in steps (default: 10).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    ap.add_argument("--cpu-smoke", action="store_true", help="Run tiny synthetic 2-step CPU smoke test.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    train_grpo_rlvr(args)
    return 0


__all__ = [
    "W_TOK_LCS",
    "W_BAR_NOTE_F1",
    "W_SYS_COMPLETENESS",
    "W_REST_BAR_EXCESS",
    "W_STAFF_DROP",
    "W_NC_FP",
    "GRPOTrainerConfig",
    "compute_omr_sequence_reward",
    "sample_v2_rollouts",
    "compute_v2_sequence_logprobs",
    "make_frozen_reference",
    "grpo_rlvr_step",
    "build_config_from_args",
    "run_cpu_smoke",
    "train_grpo_rlvr",
    "build_arg_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())

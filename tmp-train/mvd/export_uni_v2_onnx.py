#!/usr/bin/env python3
"""Multi-target ONNX exporter for UniOMR v2 (WebGPU, NPU, CPU/WASM).

Exports a ``UniOMRv2Net`` checkpoint (or preset ``small_45m`` / ``edge85m`` /
``--tiny-test``) into ``<out-dir>/{webgpu,npu,cpu}/`` plus ``vocab.json`` and
a top-level ``manifest.json`` describing every exported target.

Targets:
  - ``webgpu``: Dynamic ``(H, W)`` (multiples of 16), dynamic ``k_mem`` capped
    at ``max_mem_tokens``, zero-copy on-GPU KV-cache slicing via ``step_pos``,
    all-T MTP draft heads, 4D Q-fold GQA, pure float32 additive causal mask,
    and INT4 ``MatMulNBits`` quantization (with per-channel INT8 Conv weights).
  - ``npu``: 100% static shapes (zero recompiles for WebNN NPU / CoreML ANE /
    Snapdragon QNN / Intel OpenVINO / AMD XDNA), fixed encoder input bucket
    ``--npu-hw`` and fixed ``--npu-k-mem``, static ring-buffer KV cache
    ``(1, n_kv_heads, kv_max_len, head_dim)``, and standard ONNX opset-17
    ``DequantizeLinear`` INT8 weight-only quantization (zero contrib ops).
  - ``cpu``: Dynamic ``(H, W)`` + dynamic ``k_mem`` + 32-bit WASM-safe tiled
    Q-chunked SDPA (``chunk_q=256``, < 200 MB RAM), pure FP32 activations,
    and optional dynamic INT8 or INT4 quantization.

Runs strictly on CPU (never touches CUDA).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, fields, is_dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Force CPU-only execution before importing torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import data  # noqa: E402
import uni_omr_v2  # noqa: E402


DEFAULT_OUT_DIR = REPO_ROOT / "web" / "models_v2"
VALID_TARGETS = ("webgpu", "npu", "cpu")


def _assert_no_unsupported_iter15_flags(
    cfg: uni_omr_v2.UniOMRv2Config,
    model: Optional[uni_omr_v2.UniOMRv2Net] = None,
) -> None:
    """Fail fast if any unlowered Iter-15+ inference-active flag is enabled."""
    unsupported: List[str] = []
    # YOCO-CLA bank routing is lowered (spike 1); heterogeneous head counts ride along.
    if not bool(getattr(cfg, "use_yoco_cla", False)):
        yoco_self_kv = getattr(cfg, "yoco_self_kv_heads", None)
        if yoco_self_kv is not None and int(yoco_self_kv) != int(cfg.n_kv_heads):
            unsupported.append(
                f"yoco_self_kv_heads={int(yoco_self_kv)} (n_kv_heads={int(cfg.n_kv_heads)})"
            )
        yoco_cross_kv = getattr(cfg, "yoco_cross_kv_heads", None)
        if yoco_cross_kv is not None and int(yoco_cross_kv) != int(cfg.n_kv_heads):
            unsupported.append(
                f"yoco_cross_kv_heads={int(yoco_cross_kv)} (n_kv_heads={int(cfg.n_kv_heads)})"
            )
    # Post-Iter-15 inference-active flags whose ONNX lowering is not yet implemented.
    for flag in (
        "p2_subpatch_pack",
        "vertical_conv_sys_count",
        "soft_band_cross_attn",
        "visual_gated_xattn",
        "staff_geometry_field",
        "enable_staff_rectifier",
        "enable_vprofile_struct_head",
    ):
        if bool(getattr(cfg, flag, False)):
            unsupported.append(f"{flag}=True")
    rope_scale_y = getattr(cfg, "rope_coord_scale_y", None)
    rope_scale_x = float(getattr(cfg, "rope_coord_scale", 128.0))
    if rope_scale_y is not None and float(rope_scale_y) != rope_scale_x:
        unsupported.append(
            f"rope_coord_scale_y={float(rope_scale_y)} (rope_coord_scale={rope_scale_x})"
        )
    vision_backbone = str(getattr(cfg, "vision_backbone", "aniso_hybrid"))
    if vision_backbone != "aniso_hybrid":
        unsupported.append(f"vision_backbone={vision_backbone!r}")
    if model is not None:
        enc = getattr(model, "encoder", None)
        router = getattr(enc, "router", None) if enc is not None else None
        if bool(getattr(router, "percentile_border_thr", False)):
            unsupported.append("encoder.router.percentile_border_thr=True")
    # Chained MTP is lowered (spike 2: all-T greedy argmax-feedback chain).
    # Diff-cross-attn + CoordKey-CA are lowered (spike 3: fused 40-dim branch).
    # Mode-gate + per-head temperature are lowered (spike 4: Q-side linears).
    if unsupported:
        raise NotImplementedError(
            "ONNX lowering is not yet implemented for config flags: "
            + ", ".join(unsupported)
            + ". Wait for ONNX export support before exporting this model."
        )


# ---------------------------------------------------------------------------
# Shared Clean ONNX-Safe Primitives (Zero WebGPU/NPU CPU-Fallback Ops)
# ---------------------------------------------------------------------------

def _rms_norm_onnx(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Explicit opset-17 RMSNorm (avoids custom RMSNorm contrib op)."""
    norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * norm * weight


def _sys_count_head_onnx(head: nn.Module, memory: torch.Tensor) -> torch.Tensor:
    """Opset-17 ONNX-safe mirror of ``uni_omr_v2.SysCountHead.forward``.

    Args: ``(1, L, D)`` -> returns ``(1,)`` positive predicted system count.
    """
    mean_pool = memory.mean(dim=1)
    max_pool = memory.amax(dim=1)
    pooled = torch.cat([mean_pool, max_pool], dim=-1)
    norm_layer = head.net[0]
    lin1 = head.net[1]
    lin2 = head.net[3]
    h = _rms_norm_onnx(pooled, norm_layer.weight, norm_layer.eps)
    h = F.silu(lin1(h))
    return F.softplus(lin2(h).squeeze(-1))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_single_onnx(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Rotary embeddings on one tensor ``(B, H, L, D)`` (YOCO consumer layers).

    Mirrors ``uni_omr_v2._apply_rope_single``: avoids double rotation when the
    K/V bank was already roped by its producer layer.
    """
    half = x.shape[-1] // 2
    c = cos[..., :half]
    s = sin[..., :half]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


def _chained_mtp_onnx(
    h_out: torch.Tensor,
    main_logits: torch.Tensor,
    tok_emb: torch.nn.Embedding,
    mtp_heads: Sequence[torch.nn.Module],
    lm_head: torch.nn.Linear,
) -> List[torch.Tensor]:
    """All-T greedy argmax-feedback chain for DeepSeek-V3 sequential MTP heads.

    ``mtp_logits_j[t]`` = head-j logits of the chain seeded with
    ``argmax(main_logits[t])``, advancing
    with each head's own argmax — exactly ``draft_mtp_tokens`` at the position
    the web runtime reads (``acceptedCount - 1``). All ops (Embedding/Gather,
    RMSNorm, Concat, SiLU, ArgMax) are stock opset-17 ONNX.
    """
    mtp_logits: List[torch.Tensor] = []
    h_prev = h_out
    prev_logits = main_logits
    for head in mtp_heads:
        next_tok = prev_logits.argmax(dim=-1)
        next_emb = tok_emb(next_tok).to(h_prev.dtype)
        h_k = head(h_prev, next_emb)
        logits_k = lm_head(h_k)
        mtp_logits.append(logits_k)
        h_prev = h_k
        prev_logits = logits_k
    return mtp_logits


def _yoco_self_kv_heads(cfg: uni_omr_v2.UniOMRv2Config) -> int:
    """Self-attention KV head count (heterogeneous under YOCO-CLA)."""
    if bool(getattr(cfg, "use_yoco_cla", False)):
        v = getattr(cfg, "yoco_self_kv_heads", None)
        if v is not None:
            return int(v)
    return int(cfg.n_kv_heads)


def _yoco_cross_kv_heads(cfg: uni_omr_v2.UniOMRv2Config) -> int:
    """Cross-attention KV head count (heterogeneous under YOCO-CLA)."""
    if bool(getattr(cfg, "use_yoco_cla", False)):
        v = getattr(cfg, "yoco_cross_kv_heads", None)
        if v is not None:
            return int(v)
    return int(cfg.n_kv_heads)


def _cross_k_pack_dims(cfg: uni_omr_v2.UniOMRv2Config) -> Tuple[int, int]:
    """Packed cross-K IO geometry ``(n_k_heads, k_width)``.

    Stock: ``(n_kv, head_dim)``. Diff: ``(2*n_kv, half_dim[+half_coord])``.
    CoordKey-only: ``(n_kv, head_dim+coord_dim)``. V dims never change.
    """
    nkk = _yoco_cross_kv_heads(cfg)
    head_dim = int(cfg.d_model) // int(cfg.n_heads)
    if bool(getattr(cfg, "use_diff_cross_attn", False)):
        kd = head_dim // 2
        if bool(getattr(cfg, "use_coordkey_ca", False)):
            kd += int(cfg.coord_dim) // 2
        return 2 * nkk, kd
    if bool(getattr(cfg, "use_coordkey_ca", False)):
        return nkk, head_dim + int(cfg.coord_dim)
    return nkk, head_dim


def _cross_attn_layer_onnx(
    ca: torch.nn.Module,
    h2: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """One cross-attention layer matching ``GroupedQueryAttention`` inference.

    Covers the stock GQA path, the Differential path (with or without
    CoordKey, batched 2H SDPA + SubLN tail + per-layer lambda scalar), and the
    CoordKey-only path (content+spatial concatenated Q/K). Mode-gate and
    per-head temperature are applied when the modules carry them (spike 4);
    both are absent (None) on earlier models.
    """
    n_kv = int(ca.n_kv_heads)  # type: ignore[attr-defined]
    n_rep = n_heads // n_kv
    use_diff = bool(getattr(ca, "use_diff_attn", False))
    use_coord = bool(getattr(ca, "use_coordkey", False))

    # ModeGate (spike 4) modulates q_in before both content and coord Q-projs.
    mg = getattr(ca, "mode_gate", None)
    if mg is not None:
        alpha = torch.sigmoid(mg(h2)).to(h2.dtype)
        gamma = ca.film_gamma.to(h2.dtype)  # type: ignore[attr-defined]
        beta = ca.film_beta.to(h2.dtype)  # type: ignore[attr-defined]
        q_delta = ca.q_up(F.silu(ca.q_down(h2)))  # type: ignore[attr-defined]
        q_mod = h2 * (1.0 + alpha * gamma) + alpha * (beta + q_delta)
    else:
        q_mod = h2

    if use_diff:
        half_dim = int(ca.half_dim)  # type: ignore[attr-defined]
        q_c_raw = ca.q_proj(q_mod).view(1, -1, n_heads, 2, half_dim)  # type: ignore[attr-defined]
        q1 = ca.q1_norm(q_c_raw[:, :, :, 0, :]).transpose(1, 2)  # type: ignore[attr-defined]
        q2 = ca.q2_norm(q_c_raw[:, :, :, 1, :]).transpose(1, 2)  # type: ignore[attr-defined]
        if use_coord:
            hcd = int(ca.half_coord_dim)  # type: ignore[attr-defined]
            q_s_raw = ca.q_coord_proj(q_mod).view(1, -1, n_heads, 2, hcd)  # type: ignore[attr-defined]
            q_s1 = ca.q_s1_norm(q_s_raw[:, :, :, 0, :]).transpose(1, 2)  # type: ignore[attr-defined]
            q_s2 = ca.q_s2_norm(q_s_raw[:, :, :, 1, :]).transpose(1, 2)  # type: ignore[attr-defined]
            q1 = torch.cat([q1, q_s1], dim=-1)
            q2 = torch.cat([q2, q_s2], dim=-1)
        ht = getattr(ca, "head_temp", None)
        if ht is not None:
            ht_f = ht.to(q1.dtype)
            q1 = q1 * ht_f
            q2 = q2 * ht_f
        # Batch (q1, q2) along head dim -> 1 SDPA call; expand K/V to 2H.
        if n_rep == 1:
            k12_exp = k
        else:
            bk, nk2, lk, dk = k.shape
            k12_exp = k.unsqueeze(2).expand(bk, nk2, n_rep, lk, dk).reshape(bk, nk2 * n_rep, lk, dk)
        q12 = torch.cat([q1, q2], dim=1)
        v_exp = v if n_rep == 1 else v.unsqueeze(2).expand(
            v.shape[0], n_kv, n_rep, v.shape[2], v.shape[3]
        ).reshape(v.shape[0], n_kv * n_rep, v.shape[2], v.shape[3])
        v12 = v_exp.repeat(1, 2, 1, 1)
        attn12 = _manual_sdpa(q12, k12_exp, v12)
        attn1, attn2 = attn12.chunk(2, dim=1)
        lam = ca._compute_lambda(q1.dtype)  # type: ignore[attr-defined]
        lam_init = float(ca.lambda_init)  # type: ignore[attr-defined]
        out = ca.subln(attn1 - lam * attn2) * (1.0 - lam_init)  # type: ignore[attr-defined]
        return ca.o_proj(out.transpose(1, 2).reshape(1, -1, ca.d_model))  # type: ignore[attr-defined]

    q = ca.q_norm(ca.q_proj(q_mod).view(1, -1, n_heads, head_dim)).transpose(1, 2)  # type: ignore[attr-defined]
    if use_coord:
        q_s = ca.q_coord_norm(  # type: ignore[attr-defined]
            ca.q_coord_proj(q_mod).view(1, -1, n_heads, int(ca.coord_dim))  # type: ignore[attr-defined]
        ).transpose(1, 2)
        q = torch.cat([q, q_s], dim=-1)
    ht = getattr(ca, "head_temp", None)
    if ht is not None:
        q = q * ht.to(q.dtype)
    if n_rep == 1 and not use_coord:
        out = _manual_sdpa(q, k, v)
    else:
        k_exp = k if n_rep == 1 else k.unsqueeze(2).expand(
            k.shape[0], n_kv, n_rep, k.shape[2], k.shape[3]
        ).reshape(k.shape[0], n_kv * n_rep, k.shape[2], k.shape[3])
        v_exp = v if n_rep == 1 else v.unsqueeze(2).expand(
            v.shape[0], n_kv, n_rep, v.shape[2], v.shape[3]
        ).reshape(v.shape[0], n_kv * n_rep, v.shape[2], v.shape[3])
        out = _manual_sdpa(q, k_exp, v_exp)
    return ca.o_proj(out.transpose(1, 2).reshape(1, -1, ca.d_model))  # type: ignore[attr-defined]


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _manual_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Standard 4D opset-17 scaled dot-product attention (no custom SDPA op)."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    attn = F.softmax(attn, dim=-1)
    return torch.matmul(attn, v)


def _gqa_sdpa_qfold(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_kv_heads: int,
    n_rep: int,
    causal_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-copy 4D Q-fold Grouped-Query Attention.

    Keeps ``k, v`` in compact ``(1, n_kv_heads, L_k, hd)`` and folds
    ``q`` from ``(1, n_heads, T, hd)`` to ``(1, n_kv_heads, n_rep * T, hd)``
    so K/V are never copied or broadcast-expanded ``n_rep`` times.
    """
    hd = q.shape[-1]
    v_hd = v.shape[-1]
    t_len = q.shape[2]
    scale = 1.0 / math.sqrt(hd)
    if n_rep == 1:
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if causal_bias is not None:
            scores = scores + causal_bias
        attn = F.softmax(scores, dim=-1)
        return torch.matmul(attn, v)

    q_fold = q.reshape(1, n_kv_heads, n_rep * t_len, hd)
    scores = torch.matmul(q_fold, k.transpose(-2, -1)) * scale
    if causal_bias is not None:
        # Repeat causal_bias (1, 1, T, L_k) -> (1, 1, n_rep * T, L_k) in 4D.
        bias_rep = torch.cat([causal_bias] * n_rep, dim=2)
        scores = scores + bias_rep
    attn = F.softmax(scores, dim=-1)
    out_fold = torch.matmul(attn, v)  # (1, n_kv_heads, n_rep * T, v_hd)
    return out_fold.reshape(1, n_kv_heads * n_rep, t_len, v_hd)


@torch.jit.script
def _chunked_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    chunk_q: int = 256,
) -> torch.Tensor:
    """32-bit WASM-safe Q-chunked SDPA exported as an ONNX opset-17 Loop.

    Caps peak attention buffer size at ``O(H * chunk_q * Lk)`` (< 200 MB RAM)
    while remaining mathematically identical to full SDPA.
    """
    lq = q.shape[2]
    d = q.shape[3]
    scale = 1.0 / math.sqrt(float(d))
    k_t = k.transpose(-2, -1)
    chunks: List[torch.Tensor] = []
    i = 0
    while i < lq:
        end = i + chunk_q
        if end > lq:
            end = lq
        q_chunk = q[:, :, i:end, :]
        scores = torch.matmul(q_chunk, k_t) * scale
        probs = F.softmax(scores, dim=-1)
        chunks.append(torch.matmul(probs, v))
        i = end
    return torch.cat(chunks, dim=2)


def _pixel_unshuffle_2x2_4d(x: torch.Tensor, c: int, h_out: Any, w_out: Any) -> torch.Tensor:
    """4D-only equivalent of ``nn.PixelUnshuffle(2)`` for ``B=1`` (no SpaceToDepth).

    Maps ``(1, C, 2*h_out, 2*w_out)`` -> ``(1, 4*C, h_out, w_out)`` using only
    <= 4D reshapes and transposes, bit-identical to ``nn.PixelUnshuffle(2)``.
    """
    w_in = w_out * 2
    t = x.reshape(c, h_out, 2, w_in)
    t = t.transpose(1, 2)                    # (C, 2, h_out, 2*w_out)
    t = t.reshape(2 * c, h_out, w_out, 2)    # (2*C, h_out, w_out, 2)
    t = t.permute(0, 3, 1, 2)                # (2*C, 2, h_out, w_out)
    return t.reshape(1, 4 * c, h_out, w_out)


# ---------------------------------------------------------------------------
# 1. Shared ONNX Encoder Wrapper (Dynamic for WebGPU/CPU, Static for NPU)
# ---------------------------------------------------------------------------

class UniOMRv2EncoderONNX(nn.Module):
    """ONNX-friendly UniOMR v2 encoder with pre-projected DeepStack Cross-KV.

    When ``static_hw`` and ``static_k_mem`` are provided (``npu`` target),
    every tensor shape in the graph is 100% static (zero dynamic spatial or
    sequence dimensions, zero ONNX Loop ops).
    """

    def __init__(
        self,
        model: uni_omr_v2.UniOMRv2Net,
        use_chunked_sdpa: bool = False,
        attn_chunk_q: int = 256,
        static_hw: Optional[Tuple[int, int]] = None,
        static_k_mem: Optional[int] = None,
        export_sys_count_head: Optional[bool] = None,
    ) -> None:
        super().__init__()
        _assert_no_unsupported_iter15_flags(model.cfg, model=model)
        self.cfg = model.cfg
        self.use_chunked_sdpa = bool(use_chunked_sdpa) and (static_hw is None)
        self.attn_chunk_q = int(attn_chunk_q)
        self.static_hw = static_hw
        self.static_k_mem = static_k_mem
        raw_sys_count_head = getattr(model, "sys_count_head", None)
        want_sys_count = (raw_sys_count_head is not None) if export_sys_count_head is None else (
            bool(export_sys_count_head) and (raw_sys_count_head is not None)
        )
        self.sys_count_head: Optional[nn.Module] = raw_sys_count_head if want_sys_count else None

        # Backbone submodules
        bb = model.backbone
        self.stage1 = bb.stage1
        self.stage2 = bb.stage2
        self.stage3 = bb.stage3
        self.stage4 = bb.stage4
        self.p2_ch = int(bb.p2_ch)
        self.p2_to_p3 = bb.p2_to_p3
        self.p2_to_p4 = bb.p2_to_p4
        self.bb_proj = bb.proj
        self.bb_out_norm = bb.out_norm

        # Hybrid encoder submodules
        enc = model.encoder
        self.axial_layers = enc.axial_layers
        self.patch_merger = enc.patch_merger
        self.aniso_patch_merger = bool(getattr(model.cfg, "aniso_patch_merger", False)) or isinstance(
            enc.patch_merger, uni_omr_v2.PatchMerger1x2
        )
        self.patch_stride_h = 8 if self.aniso_patch_merger else 16
        self.patch_stride_w = 16
        self.router = enc.router
        self.pos2d_proj = enc.pos2d_proj
        self.n_register_tokens = int(model.cfg.n_register_tokens) if enc.register_tokens is not None else 0
        self.register_tokens = enc.register_tokens
        self.global_layers = enc.global_layers
        self.enc_norm = enc.enc_norm

        # DeepStack fusions + pre-projected decoder cross-attention K/V (compact n_kv_heads)
        self.deepstack_fusions = model.deepstack_fusions
        self.use_yoco = bool(model.cfg.use_yoco_cla)
        self.cross_kv_heads = _yoco_cross_kv_heads(model.cfg)
        self.use_diff_attn = bool(model.cfg.use_diff_cross_attn)
        self.use_coordkey = bool(model.cfg.use_coordkey_ca)
        self.coord_mlp = model.coord_mlp if self.use_coordkey else None
        # YOCO/diff/coordkey/resformer models route cross-KV precompute through
        # the layers' own compute_kv (bank producers for YOCO, every layer
        # otherwise); stock models keep the inline projection path below.
        self.use_kv_route = (
            self.use_yoco
            or self.use_diff_attn
            or self.use_coordkey
            or bool(getattr(model.cfg, "use_resformer_v_res", False))
        )
        if self.use_yoco:
            # YOCO-CLA: consumer layers own no K/V (k_proj=None). Output IO keeps
            # per-layer cross_k_*/cross_v_* names (bank tensors duplicated).
            self.cross_bank_of_layer = tuple(model._cross_bank_of_layer)
            self.yoco_cross_banks = tuple(model.yoco_cross_banks)
            unit_prods = list(self.yoco_cross_banks)
        else:
            self.cross_bank_of_layer = ()
            self.yoco_cross_banks = ()
            unit_prods = list(range(int(model.cfg.n_dec_layers)))
        self.unit_cross_attns = nn.ModuleList([model.dec_layers[p].cross_attn for p in unit_prods])
        if not self.use_kv_route:
            self.cross_k_projs = nn.ModuleList([l.cross_attn.k_proj for l in model.dec_layers])
            self.cross_k_norms = nn.ModuleList([l.cross_attn.k_norm for l in model.dec_layers])
            self.cross_v_projs = nn.ModuleList([l.cross_attn.v_proj for l in model.dec_layers])
        else:
            self.cross_k_projs = nn.ModuleList()
            self.cross_k_norms = nn.ModuleList()
            self.cross_v_projs = nn.ModuleList()

        self.d_model = int(model.cfg.d_model)
        self.n_heads = int(model.cfg.n_heads)
        self.n_kv_heads = self.cross_kv_heads if self.use_yoco else int(model.cfg.n_kv_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_dec_layers = int(model.cfg.n_dec_layers)
        self.irope_nope_every = int(model.cfg.irope_nope_every)
        self.rope_coord_scale = float(model.cfg.rope_coord_scale)

        # RoPE / sinusoidal frequency buffers
        self.register_buffer(
            "axial_inv_freq",
            enc.axial_rope.inv_freq.detach().clone().to(torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "rope2d_inv_freq",
            enc.rope2d.inv_freq.detach().clone().to(torch.float32),
            persistent=False,
        )
        q = self.d_model // 4
        pos2d_freqs = torch.exp(
            torch.arange(0, q, dtype=torch.float32) * (-math.log(10000.0) / max(1, q))
        )
        self.register_buffer("pos2d_freqs", pos2d_freqs, persistent=False)

    def _backbone_onnx(self, images: torch.Tensor) -> torch.Tensor:
        h1 = self.stage1(images)
        p2 = self.stage2(h1)  # (1, c2, H/4, W/4)
        p3 = self.stage3(p2)  # (1, c3, H/8, W/8)

        if self.static_hw is not None:
            h8 = self.static_hw[0] // 8
            w8 = self.static_hw[1] // 8
        else:
            p3_shape = torch._shape_as_tensor(p3)
            h8 = p3_shape[2]
            w8 = p3_shape[3]

        p2_unshuffled = _pixel_unshuffle_2x2_4d(p2, self.p2_ch, h8, w8)
        p3 = p3 + F.silu(self.p2_to_p3.norm(self.p2_to_p3.proj(p2_unshuffled)))
        p4 = self.stage4(p3)
        p4 = p4 + F.silu(self.p2_to_p4.norm(self.p2_to_p4.proj(p2_unshuffled)))
        return self.bb_out_norm(self.bb_proj(p4))

    def _axial_rope_onnx(self, seq_len: Any, seq_len_t: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len_t is None:
            L = int(seq_len)
            denom = float(max(1, L - 1))
            pos = torch.arange(L, dtype=torch.float32) * (self.rope_coord_scale / denom)
            freqs = pos.unsqueeze(-1) * self.axial_inv_freq.unsqueeze(0)
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos().view(1, 1, L, self.head_dim), emb.sin().view(1, 1, L, self.head_dim)
        denom = torch.clamp(seq_len_t - 1, min=1).to(torch.float32)
        pos = torch.arange(seq_len, dtype=torch.float32) * (self.rope_coord_scale / denom)
        freqs = pos.unsqueeze(-1) * self.axial_inv_freq.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().view(1, 1, -1, self.head_dim), emb.sin().view(1, 1, -1, self.head_dim)

    def _self_attn_onnx(
        self,
        sa: uni_omr_v2._SelfAttention,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        use_chunked: bool = False,
    ) -> torch.Tensor:
        b_dim = x.shape[0]
        l_dim = x.shape[1]
        q, k, v = sa.qkv_proj(x).chunk(3, dim=-1)
        q = _rms_norm_onnx(
            q.reshape(b_dim, l_dim, self.n_heads, self.head_dim),
            sa.q_norm.weight,
            sa.q_norm.eps,
        ).transpose(1, 2)
        k = _rms_norm_onnx(
            k.reshape(b_dim, l_dim, self.n_heads, self.head_dim),
            sa.k_norm.weight,
            sa.k_norm.eps,
        ).transpose(1, 2)
        v = v.reshape(b_dim, l_dim, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, rope_cos, rope_sin)
        if use_chunked:
            out = _chunked_sdpa(q, k, v, self.attn_chunk_q)
        else:
            out = _manual_sdpa(q, k, v)
        out = out.transpose(1, 2).contiguous().reshape(b_dim, l_dim, self.d_model)
        return sa.o_proj(out)

    def _axial_layer_onnx(
        self,
        layer: uni_omr_v2.AxialEncoderLayer,
        x: torch.Tensor,
        h_p: Any,
        w_p: Any,
        row_cos: torch.Tensor,
        row_sin: torch.Tensor,
        col_cos: torch.Tensor,
        col_sin: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Row attention: (H', W', D)
        x_row = _rms_norm_onnx(x, layer.norm_row.weight, layer.norm_row.eps).reshape(h_p, w_p, self.d_model)
        row_out = self._self_attn_onnx(layer.row_attn, x_row, row_cos, row_sin, use_chunked=False)
        x = x + row_out.reshape(1, h_p, w_p, self.d_model)

        # 2. Column attention: (W', H', D)
        x_col = _rms_norm_onnx(x, layer.norm_col.weight, layer.norm_col.eps).permute(0, 2, 1, 3).reshape(w_p, h_p, self.d_model)
        col_out = self._self_attn_onnx(layer.col_attn, x_col, col_cos, col_sin, use_chunked=False)
        x = x + col_out.reshape(1, w_p, h_p, self.d_model).permute(0, 2, 1, 3)

        # 3. SwiGLU FFN
        h_ffn = _rms_norm_onnx(x, layer.norm_ffn.weight, layer.norm_ffn.eps)
        gate, up = layer.ffn.w_gate_up(h_ffn).chunk(2, dim=-1)
        x = x + layer.ffn.w_down(F.silu(gate) * up)
        return x

    def _patch_merger_4d_onnx(self, x: torch.Tensor, h_m: Any, w_m: Any) -> torch.Tensor:
        """4D PatchMerger2x2 or PatchMerger1x2 for B=1 (zero 6D permute)."""
        pm = self.patch_merger
        x = _rms_norm_onnx(x, pm.norm.weight, pm.norm.eps)
        if self.aniso_patch_merger:
            x = x.reshape(1, h_m, w_m, 2 * self.d_model)
        else:
            x = x.reshape(h_m, 2, w_m, 2 * self.d_model).transpose(1, 2).reshape(1, h_m, w_m, 4 * self.d_model)
        return pm.fc2(F.silu(pm.fc1(x)))

    def _compute_ink_and_paper_gate_f32(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure float32 InkTokenRouterV2 edge-connected dark-border ink map + paper_gate.

        Exact parity with ``InkTokenRouterV2._compute_ink_and_paper_gate`` using
        zero ``bool`` ``~`` / ``&`` / ``|`` / ``Where`` ops.
        """
        luma = (
            0.299 * images[:, 0:1]
            + 0.587 * images[:, 1:2]
            + 0.114 * images[:, 2:3]
        )

        # Per-image adaptive dark-border thresholds from 90th-percentile luma (4x downsampled).
        luma_ds = F.avg_pool2d(luma, kernel_size=4, stride=4)
        luma_flat = luma_ds.flatten(1)
        luma_sorted, _ = torch.sort(luma_flat, dim=1)
        # Pure int64 quantile index: avoids FP16 overflow when H/4 * W/4 > 65504
        # and eliminates ConstantOfShape/ReduceSum/Round FP16 ops on WebGPU.
        n_ds_i64 = torch._shape_as_tensor(luma_flat)[1:2].to(torch.int64)
        k90_idx = (
            torch.div((n_ds_i64 - 1).clamp(min=0) * 9 + 5, 10, rounding_mode="floor")
            .expand(luma_flat.shape[0])
            .view(-1, 1)
        )
        p90_luma = torch.gather(luma_sorted, 1, k90_idx).view(-1, 1, 1, 1)
        bright_thr = (0.85 * p90_luma).clamp(min=0.05, max=0.35)
        dark_thr = (0.65 * p90_luma).clamp(min=0.05, max=0.22)

        # Edge-connected dark-border mask via float32 cumsums (exact for H, W <= 2^24).
        bright_f = (luma >= bright_thr).to(torch.float32)
        cs_y = bright_f.cumsum(dim=2)
        cs_x = bright_f.cumsum(dim=3)
        top_dark = (cs_y < 0.5).to(torch.float32)
        bot_dark = ((cs_y[:, :, -1:, :] - cs_y) < 0.5).to(torch.float32)
        left_dark = (cs_x < 0.5).to(torch.float32)
        right_dark = ((cs_x[:, :, :, -1:] - cs_x) < 0.5).to(torch.float32)
        edge_dark_f = (top_dark + bot_dark + left_dark + right_dark).clamp(0.0, 1.0)
        border_px = edge_dark_f * (luma < dark_thr).to(torch.float32)

        border_dilated_px = F.max_pool2d(
            F.max_pool2d(border_px, kernel_size=(1, 13), stride=1, padding=(0, 6)),
            kernel_size=(13, 1),
            stride=1,
            padding=(6, 0),
        )
        paper_px = (1.0 - border_dilated_px).clamp(0.0, 1.0)

        local_bg = F.avg_pool2d(
            F.avg_pool2d(
                luma,
                kernel_size=(1, 31),
                stride=1,
                padding=(0, 15),
                count_include_pad=False,
            ),
            kernel_size=(31, 1),
            stride=1,
            padding=(15, 0),
            count_include_pad=False,
        )
        local_ink = ((local_bg - luma) / local_bg.clamp(min=0.15)).clamp(0.0, 1.0) * paper_px

        # Merged grid is /16x/16 (PatchMerger2x2) or /8x/16 (PatchMerger1x2).
        ks = (self.patch_stride_h, self.patch_stride_w)
        ink_max = F.max_pool2d(local_ink, kernel_size=ks, stride=ks)
        ink_avg = F.avg_pool2d(local_ink, kernel_size=ks, stride=ks)
        local_ink_grid = 0.5 * ink_max + 0.5 * ink_avg

        paper_grid_f = F.avg_pool2d(paper_px, kernel_size=ks, stride=ks)
        effective_paper_f = (paper_grid_f > 0.5).to(torch.float32)

        local_ink_grid = local_ink_grid * effective_paper_f
        paper_gate = 0.05 + 0.95 * effective_paper_f
        return local_ink_grid, paper_gate, effective_paper_f

    def _route_v2_onnx(
        self,
        merged_2d: torch.Tensor,
        images: torch.Tensor,
        h_m_t: Optional[torch.Tensor],
        w_m_t: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure float32 InkTokenRouterV2 forward (dynamic or static k_mem)."""
        r = self.router
        saliency_logits = r.saliency_net(merged_2d)
        if r.vrfm_band_alpha > 0.0 and merged_2d.shape[2] >= 3:
            row_mean = saliency_logits.mean(dim=3, keepdim=True)
            row_smooth = F.avg_pool2d(
                row_mean,
                kernel_size=(3, 1),
                stride=1,
                padding=(1, 0),
                count_include_pad=False,
            )
            saliency_logits = saliency_logits + r.vrfm_band_alpha * row_smooth
        saliency_prob = torch.sigmoid(saliency_logits)

        local_ink_grid, paper_gate, effective_paper_f = self._compute_ink_and_paper_gate_f32(images)
        saliency_prob = saliency_prob * paper_gate

        if r.use_ink_prior:
            # Sort-free mean + 2.5*std normalization (exact parity with uni_omr_v2.py).
            flat_f = local_ink_grid.flatten(1)
            mean_f = flat_f.mean(dim=-1, keepdim=True)
            var_f = ((flat_f - mean_f) * (flat_f - mean_f)).mean(dim=-1, keepdim=True)
            std_f = torch.sqrt(var_f.clamp(min=0.0))
            denom = (mean_f + 2.5 * std_f).clamp(min=1e-4).view(1, 1, 1, 1)
            local_ink_norm = (local_ink_grid / denom).clamp(0.0, 1.0)
            score = saliency_prob + torch.sigmoid(r.ink_prior_scale) * local_ink_norm
        else:
            score = saliency_prob

        score_flat = score.flatten(1)  # (1, N)
        tokens_flat = merged_2d.permute(0, 2, 3, 1).reshape(1, -1, self.d_model)  # (1, N, D)

        if self.static_hw is not None:
            h_m = self.static_hw[0] // self.patch_stride_h
            w_m = self.static_hw[1] // self.patch_stride_w
            n_total = h_m * w_m
            ys = torch.arange(h_m, dtype=torch.float32)
            xs = torch.arange(w_m, dtype=torch.float32)
            grid_y = ys.unsqueeze(1).expand(h_m, w_m)
            grid_x = xs.unsqueeze(0).expand(h_m, w_m)
            grid_coords = torch.stack([grid_y.reshape(-1), grid_x.reshape(-1)], dim=-1).unsqueeze(0)

            target_k_mem = self.static_k_mem if self.static_k_mem is not None else min(n_total, r.max_mem_tokens)
            k_kept_int = max(1, min(n_total - 1 if n_total > 1 else 1, target_k_mem - r.n_bg_summary))
            _, topk_idx = torch.topk(score_flat, k=k_kept_int, dim=1, largest=True, sorted=False)
            kept_idx, _ = torch.sort(topk_idx, dim=1)
            cy = torch.tensor((h_m - 1) * 0.5, dtype=torch.float32)
            cx = torch.tensor((w_m - 1) * 0.5, dtype=torch.float32)
        else:
            assert h_m_t is not None and w_m_t is not None
            n_t = h_m_t * w_m_t
            ys = torch.arange(merged_2d.shape[2], dtype=torch.float32)
            xs = torch.arange(merged_2d.shape[3], dtype=torch.float32)
            grid_y = ys.unsqueeze(1).expand(merged_2d.shape[2], merged_2d.shape[3])
            grid_x = xs.unsqueeze(0).expand(merged_2d.shape[2], merged_2d.shape[3])
            grid_coords = torch.stack([grid_y.reshape(-1), grid_x.reshape(-1)], dim=-1).unsqueeze(0)

            if r.dynamic_routing:
                flat_paper_f = effective_paper_f.flatten(1)
                n_valid_f = flat_paper_f.sum(dim=1)
                has_valid_f = (n_valid_f > 0.5).to(torch.float32).view(1, 1)
                score_masked_sorted, _ = torch.sort(score_flat + (1.0 - flat_paper_f) * 1e6, dim=1)
                pos_m = (n_valid_f - 1.0).clamp(min=0.0) * 0.10
                lo_m = torch.floor(pos_m)
                hi_m = torch.ceil(pos_m)
                frac_m = (pos_m - lo_m).view(1, 1)
                v_lo_m = torch.gather(score_masked_sorted, 1, lo_m.to(torch.long).view(1, 1))
                v_hi_m = torch.gather(score_masked_sorted, 1, hi_m.to(torch.long).view(1, 1))
                p10_masked = v_lo_m + frac_m * (v_hi_m - v_lo_m)

                score_sorted, _ = torch.sort(score_flat, dim=1)
                pos = (n_t - 1).clamp(min=0).to(torch.float32) * 0.10
                lo_f = torch.floor(pos)
                hi_f = torch.ceil(pos)
                frac = (pos - lo_f).view(1, 1)
                v_lo = torch.gather(score_sorted, 1, lo_f.to(torch.long).view(1, 1))
                v_hi = torch.gather(score_sorted, 1, hi_f.to(torch.long).view(1, 1))
                p10_fallback = v_lo + frac * (v_hi - v_lo)

                p10 = has_valid_f * p10_masked + (1.0 - has_valid_f) * p10_fallback
                thr = float(getattr(r, "active_eval_saliency_thr", r.saliency_thr))
                above = (score_flat > (p10 + thr)).to(torch.long).sum(dim=1)
                k_min = torch.clamp(torch.ceil(n_t.to(torch.float32) * r.min_keep_ratio).to(torch.long), min=1)
                k_max = torch.minimum(
                    n_t,
                    torch.maximum(k_min, torch.ceil(n_t.to(torch.float32) * r.max_keep_ratio).to(torch.long)),
                )
                k_t = torch.minimum(k_max, torch.maximum(k_min, above[0]))
            else:
                k_t = torch.minimum(
                    n_t,
                    torch.clamp(torch.ceil(n_t.to(torch.float32) * r.keep_ratio).to(torch.long), min=1),
                )

            max_kept = max(1, r.max_mem_tokens - r.n_bg_summary)
            n_cap = torch.clamp(n_t - 1, min=1)
            k_t = torch.clamp(
                torch.minimum(k_t, torch.minimum(n_cap, torch.tensor(max_kept, dtype=torch.long))),
                min=1,
            )
            _, topk_idx = torch.topk(score_flat, k=k_t, dim=1, largest=True, sorted=False)
            kept_idx, _ = torch.sort(topk_idx, dim=1)
            cy = (h_m_t.to(torch.float32) - 1.0) * 0.5
            cx = (w_m_t.to(torch.float32) - 1.0) * 0.5

        kept_scores = torch.gather(score_flat, 1, kept_idx)
        kept_gate = (0.5 + 0.5 * torch.sigmoid(kept_scores)).unsqueeze(-1)

        idx_feat = kept_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
        kept_tokens = torch.gather(tokens_flat, 1, idx_feat) * kept_gate

        idx_coords = kept_idx.unsqueeze(-1).expand(-1, -1, 2)
        kept_coords = torch.gather(grid_coords, 1, idx_coords)

        # Pure float32 ScatterElements + additive (-1e4) mask + bg_q_proj on 4 bg_queries.
        kept_mask_f = torch.zeros_like(score_flat).scatter(
            1, kept_idx, torch.ones_like(kept_idx, dtype=score_flat.dtype)
        )
        bg_q_proj = F.linear(r.bg_queries, r.bg_key_proj.weight.t())  # (1, M, D)
        bg_logits = torch.bmm(bg_q_proj, tokens_flat.transpose(1, 2)) / math.sqrt(self.d_model)
        bg_logits = bg_logits - score_flat.unsqueeze(1) + kept_mask_f.unsqueeze(1) * (-1e4)
        bg_attn = F.softmax(bg_logits, dim=-1)
        pooled = torch.bmm(bg_attn, tokens_flat)
        bg_tokens = _rms_norm_onnx(
            r.bg_val_proj(pooled), r.bg_out_norm.weight, r.bg_out_norm.eps
        )

        center_coord = torch.stack([cy, cx]).view(1, 1, 2).expand(1, r.n_bg_summary, 2)
        out_tokens = torch.cat([kept_tokens, bg_tokens], dim=1)
        out_coords = torch.cat([kept_coords, center_coord], dim=1)
        return out_tokens, out_coords, kept_idx

    def _sinusoidal_pos2d_onnx(
        self,
        coords: torch.Tensor,
        y_denom: Any,
        x_denom: Any,
    ) -> torch.Tensor:
        y = (coords[..., 0] / y_denom) * self.rope_coord_scale
        x = (coords[..., 1] / x_denom) * self.rope_coord_scale
        fy = y.unsqueeze(-1) * self.pos2d_freqs
        fx = x.unsqueeze(-1) * self.pos2d_freqs
        return torch.cat([fy.sin(), fy.cos(), fx.sin(), fx.cos()], dim=-1)

    def _rope2d_onnx(
        self,
        coords: torch.Tensor,
        y_denom: Any,
        x_denom: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y_norm = coords[..., 0] / y_denom
        x_norm = coords[..., 1] / x_denom
        fy = (y_norm * self.rope_coord_scale).unsqueeze(-1) * self.rope2d_inv_freq
        fx = (x_norm * self.rope_coord_scale).unsqueeze(-1) * self.rope2d_inv_freq
        emb_half = torch.stack([fy, fx], dim=-1).flatten(-2)
        emb = torch.cat([emb_half, emb_half], dim=-1)
        return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)

    def _global_layer_onnx(
        self,
        layer: uni_omr_v2.GlobalEncoderLayer,
        x: torch.Tensor,
        cos2d: torch.Tensor,
        sin2d: torch.Tensor,
    ) -> torch.Tensor:
        h = _rms_norm_onnx(x, layer.norm1.weight, layer.norm1.eps)
        x = x + self._self_attn_onnx(layer.self_attn, h, cos2d, sin2d, use_chunked=self.use_chunked_sdpa)
        h2 = _rms_norm_onnx(x, layer.norm2.weight, layer.norm2.eps)
        gate, up = layer.ffn.w_gate_up(h2).chunk(2, dim=-1)
        x = x + layer.ffn.w_down(F.silu(gate) * up)
        return x

    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        feat_2d = self._backbone_onnx(image)  # (1, D, H/8, W/8)

        if self.static_hw is not None:
            h_p = self.static_hw[0] // 8
            w_p = self.static_hw[1] // 8
            h_m = self.static_hw[0] // self.patch_stride_h
            w_m = self.static_hw[1] // self.patch_stride_w
            h_m_t = None
            w_m_t = None
            row_cos, row_sin = self._axial_rope_onnx(w_p, None)
            col_cos, col_sin = self._axial_rope_onnx(h_p, None)
            y_denom: Any = float(max(1, h_m - 1))
            x_denom: Any = float(max(1, w_m - 1))
        else:
            f_shape = torch._shape_as_tensor(feat_2d)
            h_p = feat_2d.shape[2]
            w_p = feat_2d.shape[3]
            h_p_t = f_shape[2]
            w_p_t = f_shape[3]
            h_m = h_p if self.aniso_patch_merger else (h_p // 2)
            w_m = w_p // 2
            h_m_t = h_p_t if self.aniso_patch_merger else (h_p_t // 2)
            w_m_t = w_p_t // 2
            row_cos, row_sin = self._axial_rope_onnx(w_p, w_p_t)
            col_cos, col_sin = self._axial_rope_onnx(h_p, h_p_t)
            y_denom = torch.clamp(h_m_t - 1, min=1).to(torch.float32)
            x_denom = torch.clamp(w_m_t - 1, min=1).to(torch.float32)

        x = feat_2d.permute(0, 2, 3, 1).contiguous()  # (1, H/8, W/8, D)
        for layer in self.axial_layers:
            x = self._axial_layer_onnx(layer, x, h_p, w_p, row_cos, row_sin, col_cos, col_sin)

        merged = self._patch_merger_4d_onnx(x, h_m, w_m)  # (1, H/16, W/16, D)
        merged_2d = merged.permute(0, 3, 1, 2).contiguous()

        routed_tokens, routed_coords, kept_idx = self._route_v2_onnx(merged_2d, image, h_m_t, w_m_t)
        mem_post_merger = routed_tokens

        # Shared Fourier coordinate features for CoordKey-CA (kept_idx path of
        # FourierCoordMLP, exact when n_bg_summary > 0, which all lowered
        # models satisfy). Inlined (not a coord_mlp call) because Python
        # int()/float()/max() on shape-derived ints BAKE the dummy size under
        # torchscript tracing (verified by probe); tensor denominators and
        # aten ops stay dynamic, matching the stock encoder convention.
        coord_feat: Optional[torch.Tensor] = None
        if self.use_coordkey and self.coord_mlp is not None:
            if h_m_t is not None and w_m_t is not None:
                y_den = torch.clamp(h_m_t - 1, min=1).to(torch.float32)
                x_den = torch.clamp(w_m_t - 1, min=1).to(torch.float32)
            else:
                y_den = torch.tensor(float(max(1, h_m - 1)))
                x_den = torch.tensor(float(max(1, w_m - 1)))
            n_bg = int(self.router.n_bg_summary)
            y_idx = torch.div(kept_idx, w_m, rounding_mode="floor").to(torch.float32)
            x_idx = (kept_idx % w_m).to(torch.float32)
            y_norm = y_idx / y_den
            x_norm = x_idx / x_den
            if n_bg > 0:
                b_1 = kept_idx.shape[0]
                cy = torch.full((b_1, n_bg), 0.5, device=kept_idx.device, dtype=torch.float32)
                cx = torch.full((b_1, n_bg), 0.5, device=kept_idx.device, dtype=torch.float32)
                y_norm = torch.cat([y_norm, cy], dim=1)
                x_norm = torch.cat([x_norm, cx], dim=1)
            f = self.coord_mlp.freqs
            fy = y_norm.unsqueeze(-1) * f
            fx = x_norm.unsqueeze(-1) * f
            feats = torch.cat(
                [y_norm.unsqueeze(-1), x_norm.unsqueeze(-1), fy.sin(), fy.cos(), fx.sin(), fx.cos()],
                dim=-1,
            ).to(mem_post_merger.dtype)
            coord_feat = self.coord_mlp.fc2(F.silu(self.coord_mlp.fc1(feats)))

        pos2d = self.pos2d_proj(self._sinusoidal_pos2d_onnx(routed_coords, y_denom, x_denom))
        cos2d, sin2d = self._rope2d_onnx(routed_coords, y_denom, x_denom)
        mem = routed_tokens + pos2d

        n_reg = self.n_register_tokens
        if n_reg > 0 and self.register_tokens is not None:
            reg = self.register_tokens.to(mem.dtype)
            mem = torch.cat([reg, mem], dim=1)
            ones_c = torch.ones((1, 1, n_reg, self.head_dim), dtype=cos2d.dtype)
            zeros_s = torch.zeros((1, 1, n_reg, self.head_dim), dtype=sin2d.dtype)
            cos2d = torch.cat([ones_c, cos2d], dim=2)
            sin2d = torch.cat([zeros_s, sin2d], dim=2)

        n_global = len(self.global_layers)
        mid_idx = max(0, (n_global // 2) - 1)
        mem_global_mid = mem_post_merger
        for i, layer in enumerate(self.global_layers):
            mem = self._global_layer_onnx(layer, mem, cos2d, sin2d)
            if i == mid_idx:
                mem_global_mid = mem[:, n_reg:, :] if n_reg > 0 else mem

        if n_reg > 0:
            mem = mem[:, n_reg:, :]
        mem_final = _rms_norm_onnx(mem, self.enc_norm.weight, self.enc_norm.eps) + pos2d
        extra_outs: List[torch.Tensor] = (
            [_sys_count_head_onnx(self.sys_count_head, mem_final)]
            if self.sys_count_head is not None
            else []
        )

        # Encoder-side DeepStackFusion + pre-projected Cross-K/V (compact n_kv_heads).
        level_mems = (mem_post_merger, mem_global_mid)
        cross_ks: List[torch.Tensor] = []
        cross_vs: List[torch.Tensor] = []
        if self.use_kv_route:
            # YOCO: one K/V bank per cross-bank producer (ResFormer value
            # residual blended once via compute_kv), duplicated under consumer
            # layer names. Diff/CoordKey (YOCO or not): per-layer compute_kv
            # with shared Fourier coord features (packed K for Diff).
            n_units = len(self.yoco_cross_banks) if self.use_yoco else self.n_dec_layers
            bank_ks: List[torch.Tensor] = []
            bank_vs: List[torch.Tensor] = []
            cross_v0: Optional[torch.Tensor] = None
            for u in range(n_units):
                if u < len(self.deepstack_fusions):
                    ds = self.deepstack_fusions[u]
                    layer_mem = mem_final + torch.tanh(ds.gate) * ds.proj(
                        _rms_norm_onnx(level_mems[u], ds.norm.weight, ds.norm.eps)
                    )
                else:
                    layer_mem = mem_final
                ca = self.unit_cross_attns[u]
                k, v = ca.compute_kv(layer_mem, coord_feat=coord_feat, v0=cross_v0)
                if u == 0:
                    cross_v0 = v
                bank_ks.append(k)
                bank_vs.append(v)
            if self.use_yoco:
                for b in self.cross_bank_of_layer:
                    cross_ks.append(bank_ks[b])
                    cross_vs.append(bank_vs[b])
            else:
                cross_ks = bank_ks
                cross_vs = bank_vs
            return tuple(cross_ks + cross_vs + extra_outs)
        for idx in range(self.n_dec_layers):
            if idx < len(self.deepstack_fusions):
                ds = self.deepstack_fusions[idx]
                delta = ds.proj(_rms_norm_onnx(level_mems[idx], ds.norm.weight, ds.norm.eps))
                layer_mem = mem_final + torch.tanh(ds.gate) * delta
            else:
                layer_mem = mem_final
            ck = _rms_norm_onnx(
                self.cross_k_projs[idx](layer_mem).reshape(1, -1, self.n_kv_heads, self.head_dim),
                self.cross_k_norms[idx].weight,
                self.cross_k_norms[idx].eps,
            ).transpose(1, 2)
            cv = self.cross_v_projs[idx](layer_mem).reshape(1, -1, self.n_kv_heads, self.head_dim).transpose(1, 2)
            cross_ks.append(ck)
            cross_vs.append(cv)

        return tuple(cross_ks + cross_vs + extra_outs)


# ---------------------------------------------------------------------------
# 2. Dynamic-KV Decoder Wrapper (WebGPU + CPU: Zero-Copy Slice + All-T MTP)
# ---------------------------------------------------------------------------

class UniOMRv2DecoderDynamicONNX(nn.Module):
    """Variable-T GQA KV-cached decoder with on-GPU ``step_pos`` KV slicing & all-T MTP.

    Inputs:
      - ``token_ids``: int64 ``(1, T)``
      - ``step_pos``: int64 ``(1,)`` (slices ``past_k/v[:, :, :step_pos, :]`` on-device)
      - ``past_k_0..L-1``, ``past_v_0..L-1``: float32 ``(1, n_kv_heads, past_len, head_dim)``
      - ``cross_k_0..L-1``, ``cross_v_0..L-1``: float32 ``(1, n_kv_heads, n_mem, head_dim)``
    Outputs:
      - ``logits``: float32 ``(1, T, vocab_size)``
      - ``mtp_logits_0..K-2``: float32 ``(1, T, vocab_size)`` (all-T positions!)
      - ``present_k_0..L-1``, ``present_v_0..L-1``: float32 ``(1, n_kv_heads, step_pos + T, head_dim)``
    """

    def __init__(self, model: uni_omr_v2.UniOMRv2Net) -> None:
        super().__init__()
        _assert_no_unsupported_iter15_flags(model.cfg, model=model)
        self.d_model = int(model.cfg.d_model)
        self.n_heads = int(model.cfg.n_heads)
        self.n_kv_heads = int(model.cfg.n_kv_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = self.d_model // self.n_heads
        self.n_dec_layers = int(model.cfg.n_dec_layers)
        self.irope_nope_every = int(model.cfg.irope_nope_every)
        # YOCO-CLA bank routing (heterogeneous self/cross head counts).
        self.use_yoco = bool(model.cfg.use_yoco_cla)
        self.self_kv_heads = _yoco_self_kv_heads(model.cfg)
        self.cross_kv_heads = _yoco_cross_kv_heads(model.cfg)
        self.n_rep_self = self.n_heads // self.self_kv_heads
        self.n_rep_cross = self.n_heads // self.cross_kv_heads
        if self.use_yoco:
            self.cross_bank_of_layer = tuple(model._cross_bank_of_layer)
            self.yoco_cross_banks = tuple(model.yoco_cross_banks)
            self.n_self_banks = int(model._n_self_banks)
        else:
            self.cross_bank_of_layer = ()
            self.yoco_cross_banks = ()
            self.n_self_banks = int(model.cfg.n_dec_layers)

        self.tok_emb = model.tok_emb
        self.dec_layers = model.dec_layers
        self.dec_norm = model.dec_norm
        self.lm_head = model.lm_head
        self.mtp_heads = model.mtp_heads
        self.text_mode_gate = (
            model.text_mode_gate if bool(getattr(model.cfg, "bekern_full", False)) else None
        )
        self.use_chained_mtp = bool(model.cfg.use_chained_mtp)
        self.use_diff_attn = bool(model.cfg.use_diff_cross_attn)
        self.use_coordkey = bool(model.cfg.use_coordkey_ca)
        self.use_xattn_branch = (self.use_diff_attn or self.use_coordkey or int(model.cfg.mode_gate_layers) > 0 or bool(model.cfg.use_quantvla_head_temp))
        self.register_buffer(
            "rope1d_inv_freq",
            model.rope1d.inv_freq.detach().clone().to(torch.float32),
            persistent=False,
        )

    def _forward_yoco(
        self,
        x: torch.Tensor,
        t_len: int,
        pos0: torch.Tensor,
        cos1d: torch.Tensor,
        sin1d: torch.Tensor,
        causal_bias: torch.Tensor,
        past_ks: Sequence[torch.Tensor],
        past_vs: Sequence[torch.Tensor],
        cross_ks: Sequence[torch.Tensor],
        cross_vs: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:
        """YOCO-CLA bank-routed decode loop (dynamic KV slice).

        Even layers own self-KV (one bank per pair); cross-KV is precomputed
        per bank by the encoder and read directly under each layer's own
        ``cross_k_*/cross_v_*`` input (the encoder duplicates bank tensors
        under consumer names, so every input stays live in the graph).
        Self-KV consumer layers reuse their bank's current-step tensors; their
        (redundant but contract-required) ``past_k_*/past_v_*`` inputs are kept
        live via an always-true ``Where`` fallback selecting the producer slice.
        Present outputs keep per-layer ``present_k_*/present_v_*`` names with
        consumer entries aliasing the producer bank tensor. Mirrors
        ``UniOMRv2Net._decode_tokens_impl`` (use_cache + return_bank_state).
        """
        L = self.n_dec_layers
        bank_past_k = [past_ks[2 * bi] for bi in range(self.n_self_banks)]
        bank_past_v = [past_vs[2 * bi] for bi in range(self.n_self_banks)]
        bank_cons_k = [past_ks[2 * bi + 1] if 2 * bi + 1 < L else None for bi in range(self.n_self_banks)]
        bank_cons_v = [past_vs[2 * bi + 1] if 2 * bi + 1 < L else None for bi in range(self.n_self_banks)]
        bank_cur_k: List[Optional[torch.Tensor]] = [None] * self.n_self_banks
        bank_cur_v: List[Optional[torch.Tensor]] = [None] * self.n_self_banks
        # Always-true selector: producer bank slice is authoritative; the
        # consumer input rides along as the Where fallback so its IO slot is
        # retained (the web runtime feeds every per-layer past_k_*/past_v_*).
        keep_prod = (pos0 >= 0).view(1, 1, 1, 1)
        self_v0: Optional[torch.Tensor] = None

        present_ks: List[torch.Tensor] = [past_ks[0]] * L
        present_vs: List[torch.Tensor] = [past_vs[0]] * L

        for idx, layer in enumerate(self.dec_layers):
            bi = idx // 2
            # 1. Causal GQA self-attention with on-device KV slice + QK-Norm.
            h = _rms_norm_onnx(x, layer.norm1.weight, layer.norm1.eps)
            sa = layer.self_attn
            q = _rms_norm_onnx(
                sa.q_proj(h).reshape(1, t_len, self.n_heads, self.head_dim),
                sa.q_norm.weight,
                sa.q_norm.eps,
            ).transpose(1, 2)
            if layer.owns_self_kv:
                k = _rms_norm_onnx(
                    sa.k_proj(h).reshape(1, t_len, self.self_kv_heads, self.head_dim),
                    sa.k_norm.weight,
                    sa.k_norm.eps,
                ).transpose(1, 2)
                v = sa.v_proj(h).reshape(1, t_len, self.self_kv_heads, self.head_dim).transpose(1, 2)
                if bool(getattr(sa, "use_v_res", False)) and self_v0 is not None:
                    g = torch.sigmoid(sa.v_res_alpha).to(v.dtype)
                    v = (1.0 - g) * v + g * self_v0
                if bool(getattr(layer, "use_rope", True)):
                    q, k = _apply_rope(q, k, cos1d, sin1d)
                sa_ht = getattr(sa, "head_temp", None)
                if sa_ht is not None:
                    q = q * sa_ht.to(q.dtype)
                prod_k: torch.Tensor = bank_past_k[bi][:, :, :pos0, :]
                prod_v: torch.Tensor = bank_past_v[bi][:, :, :pos0, :]
                k_cat = torch.cat([prod_k, k], dim=2)
                v_cat = torch.cat([prod_v, v], dim=2)
                if bank_cons_k[bi] is not None and bank_cons_v[bi] is not None:
                    # Run Where AFTER cat with non-empty `k`/`v` (t_len >= 1) so
                    # step 0 (pos0 == 0) never dispatches a 0-element Where shader
                    # on WebGPU (NormalizeDispatchGroupSize (0, 1, 1)).
                    k_cat_cons = torch.cat([bank_cons_k[bi][:, :, :pos0, :], k], dim=2)
                    v_cat_cons = torch.cat([bank_cons_v[bi][:, :, :pos0, :], v], dim=2)
                    k_cat = torch.where(keep_prod, k_cat, k_cat_cons)
                    v_cat = torch.where(keep_prod, v_cat, v_cat_cons)
                bank_cur_k[bi] = k_cat
                bank_cur_v[bi] = v_cat
                if idx == 0:
                    self_v0 = v
            else:
                if bool(getattr(layer, "use_rope", True)):
                    q = _apply_rope_single_onnx(q, cos1d, sin1d)
                sa_ht = getattr(sa, "head_temp", None)
                if sa_ht is not None:
                    q = q * sa_ht.to(q.dtype)
                assert bank_cur_k[bi] is not None and bank_cur_v[bi] is not None
                k_cat = bank_cur_k[bi]
                v_cat = bank_cur_v[bi]

            sa_out = (
                _gqa_sdpa_qfold(q, k_cat, v_cat, self.self_kv_heads, self.n_rep_self, causal_bias=causal_bias)
                .transpose(1, 2)
                .contiguous()
                .reshape(1, t_len, self.d_model)
            )
            x = x + sa.o_proj(sa_out)
            present_ks[idx] = k_cat
            present_vs[idx] = v_cat

            # 2. Cross-attention using bank-routed pre-projected DeepStack K/V.
            h2 = _rms_norm_onnx(x, layer.norm2.weight, layer.norm2.eps)
            ca = layer.cross_attn
            if self.use_xattn_branch:
                x = x + _cross_attn_layer_onnx(
                    ca, h2, cross_ks[idx], cross_vs[idx], self.n_heads, self.head_dim
                )
            else:
                cq = _rms_norm_onnx(
                    ca.q_proj(h2).reshape(1, t_len, self.n_heads, self.head_dim),
                    ca.q_norm.weight,
                    ca.q_norm.eps,
                ).transpose(1, 2)
                # Cross K/V arrive precomputed (ResFormer value residual already
                # blended once in the encoder precompute); use as-is like torch
                # decode (past_kv pass-through, no re-blend).
                ck = cross_ks[idx]
                cv = cross_vs[idx]
                ca_out = (
                    _gqa_sdpa_qfold(cq, ck, cv, self.cross_kv_heads, self.n_rep_cross, causal_bias=None)
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(1, t_len, self.d_model)
                )
                x = x + ca.o_proj(ca_out)

            # 3. SwiGLU FFN.
            h3 = _rms_norm_onnx(x, layer.norm3.weight, layer.norm3.eps)
            gate, up = layer.ffn.w_gate_up(h3).chunk(2, dim=-1)
            x = x + layer.ffn.w_down(F.silu(gate) * up)

        h_out = _rms_norm_onnx(x, self.dec_norm.weight, self.dec_norm.eps)  # (1, T, D)
        logits = self.lm_head(h_out)  # (1, T, vocab_size)

        # All-T MTP draft heads (plain parallel heads, or the chained
        # argmax-feedback chain under use_chained_mtp).
        if self.use_chained_mtp:
            mtp_logits = _chained_mtp_onnx(h_out, logits, self.tok_emb, self.mtp_heads, self.lm_head)
        else:
            mtp_logits = []
            for head in self.mtp_heads:
                h_mtp = h_out + F.silu(
                    head.proj(_rms_norm_onnx(h_out, head.norm.weight, head.norm.eps))
                )
                mtp_logits.append(self.lm_head(h_mtp))  # (1, T, vocab_size)

        if self.text_mode_gate is not None:
            text_gate_prob = torch.sigmoid(self.text_mode_gate(h_out)).squeeze(-1)
            return (logits, *mtp_logits, *present_ks, *present_vs, text_gate_prob)
        return (logits, *mtp_logits, *present_ks, *present_vs)

    def forward(
        self,
        token_ids: torch.Tensor,
        step_pos: torch.Tensor,
        *kv_tensors: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        L = self.n_dec_layers
        past_ks = kv_tensors[0:L]
        past_vs = kv_tensors[L : 2 * L]
        cross_ks = kv_tensors[2 * L : 3 * L]
        cross_vs = kv_tensors[3 * L : 4 * L]

        x = self.tok_emb(token_ids)  # (1, T, D)
        t_len = token_ids.shape[1]
        pos0 = step_pos[0]  # scalar int64 tensor

        # 1D RoPE for positions [step_pos, ..., step_pos + T - 1].
        # Compute integer positions first so step_pos >= 2048 stays exact under FP16 export.
        t_arange_i = torch.arange(t_len, dtype=torch.long)
        pos_i = step_pos.view(1, 1) + t_arange_i.view(1, -1)                # (1, T) int64
        pos = pos_i.to(torch.float32)                                       # (1, T)
        freqs = pos.unsqueeze(-1) * self.rope1d_inv_freq.view(1, 1, -1)     # (1, T, hd // 2)
        emb = torch.cat([freqs, freqs], dim=-1)                             # (1, T, hd)
        cos1d = emb.cos().unsqueeze(1)                                      # (1, 1, T, hd)
        sin1d = emb.sin().unsqueeze(1)                                      # (1, 1, T, hd)

        # Pure integer causal comparison before casting 0/1 mask to float (avoids FP16 ULP=2 at step_pos >= 2048).
        # Slice past_k/v on-device to :step_pos so partial-accept rewind is zero-copy!
        row_pos_i = (pos0 + t_arange_i).view(1, 1, -1, 1)
        total_len = pos0 + t_len
        col_pos_i = torch.arange(total_len, dtype=torch.long).view(1, 1, 1, -1)
        causal_bias = (col_pos_i > row_pos_i).to(torch.float32) * (-1e9)

        if self.use_yoco:
            return self._forward_yoco(
                x, t_len, pos0, cos1d, sin1d, causal_bias,
                past_ks, past_vs, cross_ks, cross_vs,
            )

        present_ks: List[torch.Tensor] = []
        present_vs: List[torch.Tensor] = []
        self_v0: Optional[torch.Tensor] = None

        for idx, layer in enumerate(self.dec_layers):
            # 1. Causal GQA self-attention with on-device KV slice + QK-Norm.
            h = _rms_norm_onnx(x, layer.norm1.weight, layer.norm1.eps)
            sa = layer.self_attn
            q = _rms_norm_onnx(
                sa.q_proj(h).reshape(1, t_len, self.n_heads, self.head_dim),
                sa.q_norm.weight,
                sa.q_norm.eps,
            ).transpose(1, 2)
            k = _rms_norm_onnx(
                sa.k_proj(h).reshape(1, t_len, self.n_kv_heads, self.head_dim),
                sa.k_norm.weight,
                sa.k_norm.eps,
            ).transpose(1, 2)
            v = sa.v_proj(h).reshape(1, t_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if (
                bool(getattr(sa, "use_v_res", False))
                and self_v0 is not None
                and getattr(sa, "v_res_alpha", None) is not None
            ):
                g = torch.sigmoid(sa.v_res_alpha).to(v.dtype)
                v = (1.0 - g) * v + g * self_v0
            if idx == 0:
                self_v0 = v
            use_rope = getattr(
                layer,
                "use_rope",
                (self.irope_nope_every <= 0) or (((idx + 1) % self.irope_nope_every) != 0),
            )
            if use_rope:
                q, k = _apply_rope(q, k, cos1d, sin1d)
            sa_ht = getattr(sa, "head_temp", None)
            if sa_ht is not None:
                q = q * sa_ht.to(q.dtype)

            pk = past_ks[idx][:, :, :pos0, :]
            pv = past_vs[idx][:, :, :pos0, :]
            k_cat = torch.cat([pk, k], dim=2)
            v_cat = torch.cat([pv, v], dim=2)
            present_ks.append(k_cat)
            present_vs.append(v_cat)

            sa_out = (
                _gqa_sdpa_qfold(q, k_cat, v_cat, self.n_kv_heads, self.n_rep, causal_bias=causal_bias)
                .transpose(1, 2)
                .contiguous()
                .reshape(1, t_len, self.d_model)
            )
            x = x + sa.o_proj(sa_out)

            # 2. Cross-attention using pre-projected DeepStack K/V (4D Q-fold GQA).
            h2 = _rms_norm_onnx(x, layer.norm2.weight, layer.norm2.eps)
            ca = layer.cross_attn
            if self.use_xattn_branch:
                x = x + _cross_attn_layer_onnx(
                    ca, h2, cross_ks[idx], cross_vs[idx], self.n_heads, self.head_dim
                )
            else:
                cq = _rms_norm_onnx(
                    ca.q_proj(h2).reshape(1, t_len, self.n_heads, self.head_dim),
                    ca.q_norm.weight,
                    ca.q_norm.eps,
                ).transpose(1, 2)
                ca_out = (
                    _gqa_sdpa_qfold(cq, cross_ks[idx], cross_vs[idx], self.n_kv_heads, self.n_rep, causal_bias=None)
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(1, t_len, self.d_model)
                )
                x = x + ca.o_proj(ca_out)

            # 3. SwiGLU FFN.
            h3 = _rms_norm_onnx(x, layer.norm3.weight, layer.norm3.eps)
            gate, up = layer.ffn.w_gate_up(h3).chunk(2, dim=-1)
            x = x + layer.ffn.w_down(F.silu(gate) * up)

        h_out = _rms_norm_onnx(x, self.dec_norm.weight, self.dec_norm.eps)  # (1, T, D)
        logits = self.lm_head(h_out)  # (1, T, vocab_size)

        # All-T MTP draft heads (eliminates post-mismatch T=1 fallback steps!).
        if self.use_chained_mtp:
            mtp_logits = _chained_mtp_onnx(h_out, logits, self.tok_emb, self.mtp_heads, self.lm_head)
        else:
            mtp_logits = []
            for head in self.mtp_heads:
                h_mtp = h_out + F.silu(
                    head.proj(_rms_norm_onnx(h_out, head.norm.weight, head.norm.eps))
                )
                mtp_logits.append(self.lm_head(h_mtp))  # (1, T, vocab_size)

        if self.text_mode_gate is not None:
            text_gate_prob = torch.sigmoid(self.text_mode_gate(h_out)).squeeze(-1)
            return (logits, *mtp_logits, *present_ks, *present_vs, text_gate_prob)
        return (logits, *mtp_logits, *present_ks, *present_vs)


# ---------------------------------------------------------------------------
# 3. Static Ring-Buffer KV Decoder Wrapper (NPU: 100% Constant Shapes)
# ---------------------------------------------------------------------------

class UniOMRv2DecoderNPUONNX(nn.Module):
    """100% static-shape ring-buffer KV-cache GQA decoder for NPU compilers.

    Inputs (ALL static shapes):
      - ``token_ids``: int64 ``(1, T)`` (fixed ``T = static_t``)
      - ``step_pos``: int64 ``(1,)`` (write offset in ``[0, kv_max_len - T]``)
      - ``past_k_0..L-1``, ``past_v_0..L-1``: float32 ``(1, n_kv_heads, kv_max_len, head_dim)``
      - ``cross_k_0..L-1``, ``cross_v_0..L-1``: float32 ``(1, n_kv_heads, static_k_mem, head_dim)``
    Outputs (ALL static shapes):
      - ``logits``: float32 ``(1, T, vocab_size)``
      - ``mtp_logits_0..K-2``: float32 ``(1, T, vocab_size)``
      - ``present_k_0..L-1``, ``present_v_0..L-1``: float32 ``(1, n_kv_heads, kv_max_len, head_dim)``
    """

    def __init__(
        self,
        model: uni_omr_v2.UniOMRv2Net,
        kv_max_len: int = 2048,
        static_t: int = 1,
    ) -> None:
        super().__init__()
        _assert_no_unsupported_iter15_flags(model.cfg, model=model)
        self.d_model = int(model.cfg.d_model)
        self.n_heads = int(model.cfg.n_heads)
        self.n_kv_heads = int(model.cfg.n_kv_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = self.d_model // self.n_heads
        self.n_dec_layers = int(model.cfg.n_dec_layers)
        self.irope_nope_every = int(model.cfg.irope_nope_every)
        self.kv_max_len = int(kv_max_len)
        self.static_t = int(static_t)
        # YOCO-CLA bank routing (heterogeneous self/cross head counts).
        self.use_yoco = bool(model.cfg.use_yoco_cla)
        self.self_kv_heads = _yoco_self_kv_heads(model.cfg)
        self.cross_kv_heads = _yoco_cross_kv_heads(model.cfg)
        self.n_rep_self = self.n_heads // self.self_kv_heads
        self.n_rep_cross = self.n_heads // self.cross_kv_heads
        if self.use_yoco:
            self.cross_bank_of_layer = tuple(model._cross_bank_of_layer)
            self.yoco_cross_banks = tuple(model.yoco_cross_banks)
            self.n_self_banks = int(model._n_self_banks)
        else:
            self.cross_bank_of_layer = ()
            self.yoco_cross_banks = ()
            self.n_self_banks = int(model.cfg.n_dec_layers)

        self.tok_emb = model.tok_emb
        self.dec_layers = model.dec_layers
        self.dec_norm = model.dec_norm
        self.lm_head = model.lm_head
        self.mtp_heads = model.mtp_heads
        self.text_mode_gate = (
            model.text_mode_gate if bool(getattr(model.cfg, "bekern_full", False)) else None
        )
        self.use_chained_mtp = bool(model.cfg.use_chained_mtp)
        self.use_diff_attn = bool(model.cfg.use_diff_cross_attn)
        self.use_coordkey = bool(model.cfg.use_coordkey_ca)
        self.use_xattn_branch = (self.use_diff_attn or self.use_coordkey or int(model.cfg.mode_gate_layers) > 0 or bool(model.cfg.use_quantvla_head_temp))
        self.register_buffer(
            "rope1d_inv_freq",
            model.rope1d.inv_freq.detach().clone().to(torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "kv_pos_idx",
            torch.arange(self.kv_max_len, dtype=torch.float32).view(1, 1, 1, self.kv_max_len),
            persistent=False,
        )
        self.register_buffer(
            "t_arange_f",
            torch.arange(self.static_t, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "t_arange_i",
            torch.arange(self.static_t, dtype=torch.long).view(1, 1, self.static_t, 1),
            persistent=False,
        )

    def _forward_yoco_npu(
        self,
        x: torch.Tensor,
        T: int,
        step_pos: torch.Tensor,
        cos1d: torch.Tensor,
        sin1d: torch.Tensor,
        causal_bias: torch.Tensor,
        write_idx: torch.Tensor,
        past_ks: Sequence[torch.Tensor],
        past_vs: Sequence[torch.Tensor],
        cross_ks: Sequence[torch.Tensor],
        cross_vs: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:
        """YOCO-CLA bank-routed decode loop (static ring buffer).

        Only self-KV bank producers scatter into the ring; consumers reuse the
        producer buffer. Cross banks are static inputs routed per layer.
        """
        L = self.n_dec_layers
        bank_buf_k = [past_ks[2 * bi] for bi in range(self.n_self_banks)]
        bank_buf_v = [past_vs[2 * bi] for bi in range(self.n_self_banks)]
        # Always-true selector retaining contract-required consumer past inputs
        # (values are identical to the producer buffers; the producer is authoritative).
        keep_buf = (step_pos >= 0).view(1, 1, 1, 1)
        for bi in range(self.n_self_banks):
            if 2 * bi + 1 < L:
                bank_buf_k[bi] = torch.where(keep_buf, bank_buf_k[bi], past_ks[2 * bi + 1])
                bank_buf_v[bi] = torch.where(keep_buf, bank_buf_v[bi], past_vs[2 * bi + 1])
        self_v0: Optional[torch.Tensor] = None

        present_ks: List[torch.Tensor] = [past_ks[0]] * L
        present_vs: List[torch.Tensor] = [past_vs[0]] * L

        for idx, layer in enumerate(self.dec_layers):
            bi = idx // 2
            h = _rms_norm_onnx(x, layer.norm1.weight, layer.norm1.eps)
            sa = layer.self_attn
            q = _rms_norm_onnx(
                sa.q_proj(h).reshape(1, T, self.n_heads, self.head_dim),
                sa.q_norm.weight,
                sa.q_norm.eps,
            ).transpose(1, 2)
            if layer.owns_self_kv:
                k = _rms_norm_onnx(
                    sa.k_proj(h).reshape(1, T, self.self_kv_heads, self.head_dim),
                    sa.k_norm.weight,
                    sa.k_norm.eps,
                ).transpose(1, 2)
                v = sa.v_proj(h).reshape(1, T, self.self_kv_heads, self.head_dim).transpose(1, 2)
                if bool(getattr(sa, "use_v_res", False)) and self_v0 is not None:
                    g = torch.sigmoid(sa.v_res_alpha).to(v.dtype)
                    v = (1.0 - g) * v + g * self_v0
                if bool(getattr(layer, "use_rope", True)):
                    q, k = _apply_rope(q, k, cos1d, sin1d)
                sa_ht = getattr(sa, "head_temp", None)
                if sa_ht is not None:
                    q = q * sa_ht.to(q.dtype)
                k_buf = bank_buf_k[bi].scatter(2, write_idx, k)
                v_buf = bank_buf_v[bi].scatter(2, write_idx, v)
                bank_buf_k[bi] = k_buf
                bank_buf_v[bi] = v_buf
                if idx == 0:
                    self_v0 = v
            else:
                if bool(getattr(layer, "use_rope", True)):
                    q = _apply_rope_single_onnx(q, cos1d, sin1d)
                sa_ht = getattr(sa, "head_temp", None)
                if sa_ht is not None:
                    q = q * sa_ht.to(q.dtype)
                k_buf = bank_buf_k[bi]
                v_buf = bank_buf_v[bi]

            sa_out = (
                _gqa_sdpa_qfold(q, k_buf, v_buf, self.self_kv_heads, self.n_rep_self, causal_bias=causal_bias)
                .transpose(1, 2)
                .contiguous()
                .reshape(1, T, self.d_model)
            )
            x = x + sa.o_proj(sa_out)
            present_ks[idx] = k_buf
            present_vs[idx] = v_buf

            h2 = _rms_norm_onnx(x, layer.norm2.weight, layer.norm2.eps)
            ca = layer.cross_attn
            if self.use_xattn_branch:
                x = x + _cross_attn_layer_onnx(
                    ca, h2, cross_ks[idx], cross_vs[idx], self.n_heads, self.head_dim
                )
            else:
                cq = _rms_norm_onnx(
                    ca.q_proj(h2).reshape(1, T, self.n_heads, self.head_dim),
                    ca.q_norm.weight,
                    ca.q_norm.eps,
                ).transpose(1, 2)
                # Cross K/V arrive precomputed (ResFormer value residual already
                # blended once in the encoder precompute); use as-is like torch
                # decode (past_kv pass-through, no re-blend).
                ck = cross_ks[idx]
                cv = cross_vs[idx]
                ca_out = (
                    _gqa_sdpa_qfold(cq, ck, cv, self.cross_kv_heads, self.n_rep_cross, causal_bias=None)
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(1, T, self.d_model)
                )
                x = x + ca.o_proj(ca_out)

            h3 = _rms_norm_onnx(x, layer.norm3.weight, layer.norm3.eps)
            gate, up = layer.ffn.w_gate_up(h3).chunk(2, dim=-1)
            x = x + layer.ffn.w_down(F.silu(gate) * up)

        h_out = _rms_norm_onnx(x, self.dec_norm.weight, self.dec_norm.eps)
        logits = self.lm_head(h_out)

        if self.use_chained_mtp:
            mtp_logits = _chained_mtp_onnx(h_out, logits, self.tok_emb, self.mtp_heads, self.lm_head)
        else:
            mtp_logits = []
            for head in self.mtp_heads:
                h_mtp = h_out + F.silu(
                    head.proj(_rms_norm_onnx(h_out, head.norm.weight, head.norm.eps))
                )
                mtp_logits.append(self.lm_head(h_mtp))

        if self.text_mode_gate is not None:
            text_gate_prob = torch.sigmoid(self.text_mode_gate(h_out)).squeeze(-1)
            return (logits, *mtp_logits, *present_ks, *present_vs, text_gate_prob)
        return (logits, *mtp_logits, *present_ks, *present_vs)

    def forward(
        self,
        token_ids: torch.Tensor,
        step_pos: torch.Tensor,
        *kv_tensors: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        L = self.n_dec_layers
        T = self.static_t
        past_ks = kv_tensors[0:L]
        past_vs = kv_tensors[L : 2 * L]
        cross_ks = kv_tensors[2 * L : 3 * L]
        cross_vs = kv_tensors[3 * L : 4 * L]

        x = self.tok_emb(token_ids)  # (1, T, D)

        # 1D RoPE for positions [step_pos .. step_pos + T - 1].
        pos = step_pos.to(torch.float32).view(1, 1) + self.t_arange_f.view(1, T)  # (1, T)
        freqs = pos.unsqueeze(-1) * self.rope1d_inv_freq.view(1, 1, -1)          # (1, T, hd // 2)
        emb = torch.cat([freqs, freqs], dim=-1)                                  # (1, T, hd)
        cos1d = emb.cos().unsqueeze(1)                                           # (1, 1, T, hd)
        sin1d = emb.sin().unsqueeze(1)                                           # (1, 1, T, hd)

        # Static pure-float32 causal + valid-ring-buffer mask:
        # Allowed iff kv_pos_idx <= step_pos + t (masks future tokens AND unwritten slots >= step_pos + T).
        row_pos = pos.view(1, 1, T, 1)
        causal_bias = torch.clamp(self.kv_pos_idx - row_pos, min=0.0, max=1.0) * (-1e9)

        # Static ScatterElements write indices for slots [step_pos .. step_pos + T - 1].
        write_n_kv = self.self_kv_heads if self.use_yoco else self.n_kv_heads
        write_idx = (step_pos.view(1, 1, 1, 1) + self.t_arange_i).expand(
            1, write_n_kv, T, self.head_dim
        )

        if self.use_yoco:
            return self._forward_yoco_npu(
                x, T, step_pos, cos1d, sin1d, causal_bias, write_idx,
                past_ks, past_vs, cross_ks, cross_vs,
            )

        present_ks: List[torch.Tensor] = []
        present_vs: List[torch.Tensor] = []
        self_v0: Optional[torch.Tensor] = None

        for idx, layer in enumerate(self.dec_layers):
            h = _rms_norm_onnx(x, layer.norm1.weight, layer.norm1.eps)
            sa = layer.self_attn
            q = _rms_norm_onnx(
                sa.q_proj(h).reshape(1, T, self.n_heads, self.head_dim),
                sa.q_norm.weight,
                sa.q_norm.eps,
            ).transpose(1, 2)
            k = _rms_norm_onnx(
                sa.k_proj(h).reshape(1, T, self.n_kv_heads, self.head_dim),
                sa.k_norm.weight,
                sa.k_norm.eps,
            ).transpose(1, 2)
            v = sa.v_proj(h).reshape(1, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if (
                bool(getattr(sa, "use_v_res", False))
                and self_v0 is not None
                and getattr(sa, "v_res_alpha", None) is not None
            ):
                g = torch.sigmoid(sa.v_res_alpha).to(v.dtype)
                v = (1.0 - g) * v + g * self_v0
            if idx == 0:
                self_v0 = v
            use_rope = getattr(
                layer,
                "use_rope",
                (self.irope_nope_every <= 0) or (((idx + 1) % self.irope_nope_every) != 0),
            )
            if use_rope:
                q, k = _apply_rope(q, k, cos1d, sin1d)
            sa_ht = getattr(sa, "head_temp", None)
            if sa_ht is not None:
                q = q * sa_ht.to(q.dtype)

            k_buf = past_ks[idx].scatter(2, write_idx, k)
            v_buf = past_vs[idx].scatter(2, write_idx, v)
            present_ks.append(k_buf)
            present_vs.append(v_buf)

            sa_out = (
                _gqa_sdpa_qfold(q, k_buf, v_buf, self.n_kv_heads, self.n_rep, causal_bias=causal_bias)
                .transpose(1, 2)
                .contiguous()
                .reshape(1, T, self.d_model)
            )
            x = x + sa.o_proj(sa_out)

            # Cross-attention using pre-projected DeepStack K/V.
            h2 = _rms_norm_onnx(x, layer.norm2.weight, layer.norm2.eps)
            ca = layer.cross_attn
            if self.use_xattn_branch:
                x = x + _cross_attn_layer_onnx(
                    ca, h2, cross_ks[idx], cross_vs[idx], self.n_heads, self.head_dim
                )
            else:
                cq = _rms_norm_onnx(
                    ca.q_proj(h2).reshape(1, T, self.n_heads, self.head_dim),
                    ca.q_norm.weight,
                    ca.q_norm.eps,
                ).transpose(1, 2)
                ca_out = (
                    _gqa_sdpa_qfold(cq, cross_ks[idx], cross_vs[idx], self.n_kv_heads, self.n_rep, causal_bias=None)
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(1, T, self.d_model)
                )
                x = x + ca.o_proj(ca_out)

            # SwiGLU FFN.
            h3 = _rms_norm_onnx(x, layer.norm3.weight, layer.norm3.eps)
            gate, up = layer.ffn.w_gate_up(h3).chunk(2, dim=-1)
            x = x + layer.ffn.w_down(F.silu(gate) * up)

        h_out = _rms_norm_onnx(x, self.dec_norm.weight, self.dec_norm.eps)
        logits = self.lm_head(h_out)  # (1, T, vocab_size)

        if self.use_chained_mtp:
            mtp_logits = _chained_mtp_onnx(h_out, logits, self.tok_emb, self.mtp_heads, self.lm_head)
        else:
            mtp_logits = []
            for head in self.mtp_heads:
                h_mtp = h_out + F.silu(
                    head.proj(_rms_norm_onnx(h_out, head.norm.weight, head.norm.eps))
                )
                mtp_logits.append(self.lm_head(h_mtp))

        if self.text_mode_gate is not None:
            text_gate_prob = torch.sigmoid(self.text_mode_gate(h_out)).squeeze(-1)
            return (logits, *mtp_logits, *present_ks, *present_vs, text_gate_prob)
        return (logits, *mtp_logits, *present_ks, *present_vs)


# ---------------------------------------------------------------------------
# Quantization Helpers (WebGPU MatMulNBits, NPU Opset-17 DequantizeLinear, CPU)
# ---------------------------------------------------------------------------

def _compress_weights_int8_dequant(
    model_proto: Any,
    op_types: Sequence[str] = ("Conv",),
    min_elems: int = 256,
) -> int:
    """Compress FP32 weight initializers of ``op_types`` to per-channel INT8 + opset-17 DequantizeLinear.

    Produces 100% standard ONNX opset-17 nodes (zero ``com.microsoft`` contrib ops)
    so every NPU compiler (WebNN, CoreML ANE, QNN, OpenVINO, XDNA) and WebGPU EP
    can ingest it cleanly.
    """
    import onnx
    from onnx import helper, numpy_helper

    op_set = set(op_types)
    init_map = {init.name: idx for idx, init in enumerate(model_proto.graph.initializer)}
    compressed = 0
    new_inits: List[Any] = []
    new_nodes: List[Any] = []
    replaced_init_names: set[str] = set()
    dq_cache: Dict[str, str] = {}

    for node in model_proto.graph.node:
        if node.op_type in op_set and len(node.input) >= 2:
            w_name = node.input[1]
            if w_name in dq_cache:
                node.input[1] = dq_cache[w_name]
            elif w_name in init_map and w_name not in replaced_init_names:
                init = model_proto.graph.initializer[init_map[w_name]]
                if init.data_type == onnx.TensorProto.FLOAT:
                    w = numpy_helper.to_array(init)
                    if w.size >= min_elems and w.ndim in (2, 4):
                        if node.op_type == "Conv" and w.ndim == 4:
                            axis = 0
                            reduce_axes = (1, 2, 3)
                            bcast_shape = (-1, 1, 1, 1)
                        elif node.op_type == "MatMul" and w.ndim == 2:
                            axis = 1
                            reduce_axes = (0,)
                            bcast_shape = (1, -1)
                        elif node.op_type == "Gemm" and w.ndim == 2:
                            trans_b = 0
                            for attr in node.attribute:
                                if attr.name == "transB":
                                    trans_b = int(attr.i)
                            axis = 0 if trans_b else 1
                            reduce_axes = (1,) if axis == 0 else (0,)
                            bcast_shape = (-1, 1) if axis == 0 else (1, -1)
                        else:
                            axis = -1

                        if axis >= 0:
                            max_abs = np.max(np.abs(w), axis=reduce_axes)
                            scale = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
                            w_q = np.clip(
                                np.round(w / scale.reshape(bcast_shape)), -127, 127
                            ).astype(np.int8)
                            zp = np.zeros(w.shape[axis], dtype=np.int8)

                            q_name = f"{w_name}_i8"
                            s_name = f"{w_name}_scale"
                            z_name = f"{w_name}_zp"
                            dq_out = f"{w_name}_dequant"

                            new_inits.append(numpy_helper.from_array(w_q, name=q_name))
                            new_inits.append(numpy_helper.from_array(scale, name=s_name))
                            new_inits.append(numpy_helper.from_array(zp, name=z_name))
                            dq_node = helper.make_node(
                                "DequantizeLinear",
                                inputs=[q_name, s_name, z_name],
                                outputs=[dq_out],
                                name=f"Dequant_{w_name}",
                                axis=axis,
                            )
                            new_nodes.append(dq_node)
                            node.input[1] = dq_out
                            dq_cache[w_name] = dq_out
                            replaced_init_names.add(w_name)
                            compressed += 1
        new_nodes.append(node)

    if compressed > 0:
        still_used = {inp for node in new_nodes for inp in node.input}
        kept_inits = [
            init
            for init in model_proto.graph.initializer
            if (init.name not in replaced_init_names) or (init.name in still_used)
        ]
        del model_proto.graph.initializer[:]
        model_proto.graph.initializer.extend(kept_inits)
        model_proto.graph.initializer.extend(new_inits)
        del model_proto.graph.node[:]
        model_proto.graph.node.extend(new_nodes)

    return compressed


_FP16_MAX = 65504.0


def _assert_range_fits_fp16(proto) -> int:
    """Raise if any constant Range bound exceeds the fp16 finite range.

    ``_repair_fp16_range_inputs`` keeps Range bounds in exact fp32 but bridges the
    Range *output* to fp16 for converted consumers, so a position index above
    65504 would overflow silently. Dynamic (non-Constant) bounds are not checked.
    Returns the number of Range nodes with constant bounds that were checked.
    """
    import numpy as np
    from onnx import numpy_helper

    consts = {}
    for n in proto.graph.node:
        if n.op_type == "Constant" and n.output:
            for a in n.attribute:
                if a.name == "value" and a.HasField("t"):
                    consts[n.output[0]] = numpy_helper.to_array(a.t)
    for init in proto.graph.initializer:
        consts.setdefault(init.name, numpy_helper.to_array(init))
    checked = 0
    for n in proto.graph.node:
        if n.op_type != "Range" or len(n.input) != 3:
            continue
        for inp in n.input[:2]:
            v = consts.get(inp)
            if v is None:
                continue
            checked += 1
            if v.size and float(np.max(np.abs(v.astype(np.float64)))) > _FP16_MAX:
                raise ValueError(
                    f"Range bound {inp!r}={v.tolist()} exceeds fp16 max {_FP16_MAX:g} "
                    f"(65504): fp16 consumers of {n.output[0]!r} would overflow"
                )
    return checked


def _collect_rope_fp32_nodes(proto) -> List[str]:
    """Collect Cos/Sin RoPE nodes and their upstream float pos/freqs chain to keep in FLOAT32.

    Prevents FP16 ULP=2 precision collapse on ``pos`` / ``freqs`` when ``step_pos >= 2048``.
    Stops at ``Cast`` nodes so upstream INT64 index ops (``Range``/``Reshape``/``Add``) are
    never included in the FP32 block list.
    """
    from onnx import TensorProto

    producers = {}
    for n in proto.graph.node:
        for o in n.output:
            producers[o] = n
    walkable = {"Cos", "Sin", "Concat", "Mul", "Add", "Unsqueeze", "Reshape", "Cast", "Div", "Sub"}
    keep: List[str] = []
    seen = set()
    queue = [(n, 0) for n in proto.graph.node if n.op_type in ("Cos", "Sin")]
    while queue:
        node, depth = queue.pop()
        if id(node) in seen or depth > 8:
            continue
        seen.add(id(node))
        if node.op_type == "Cast":
            to_attr = next((a for a in node.attribute if a.name == "to"), None)
            if to_attr is not None and to_attr.i == TensorProto.FLOAT and node.name:
                keep.append(node.name)
            # Do not walk past Cast into integer index producers.
            continue
        if node.name:
            keep.append(node.name)
        for inp in node.input:
            parent = producers.get(inp)
            if parent is not None and parent.op_type in walkable:
                queue.append((parent, depth + 1))
    return keep


def _convert_fp16_mixed(fp32_path: Path, out_path: Path) -> bool:
    """Convert FP32 model to mixed FP16 while keeping norms/softmax/router in FP32.

    Never silent: on any failure the reason is logged to stderr and ``False`` is
    returned (callers then fall back to the fp32 graph and record it in the
    manifest). On success the written file is ``onnx.checker`` + ORT-load validated.
    """
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        from onnxconverter_common import float16
        import onnx

        proto = onnx.load(str(fp32_path))
        _assert_range_fits_fp16(proto)
        rope_fp32_nodes = _collect_rope_fp32_nodes(proto)
        fp16_proto = float16.convert_float_to_float16(
            proto,
            keep_io_types=True,
            op_block_list=[
                "Softmax",
                "ReduceMean",
                "Pow",
                "Sqrt",
                "Rsqrt",
                "GroupNormalization",
                "InstanceNormalization",
                "LayerNormalization",
                "TopK",
                "ScatterElements",
                "Round",
                "Floor",
                "Ceil",
                "AveragePool",
                "MaxPool",
                "CumSum",
            ],
            node_block_list=rope_fp32_nodes,
        )
        _repair_fp16_range_inputs(fp16_proto, proto)
        _repair_fp16_types(fp16_proto, proto, keep_fp32_nodes=set(rope_fp32_nodes))
        _repair_fp16_int64_casts(fp16_proto)
        onnx.save(fp16_proto, str(tmp_path))
        onnx.checker.check_model(str(tmp_path))
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        ort.InferenceSession(str(tmp_path), sess_options=so, providers=["CPUExecutionProvider"])
        os.replace(tmp_path, out_path)
        return True
    except Exception as exc:  # noqa: BLE001 - logged, caller falls back to fp32
        import sys
        import traceback

        print(
            f"[export] WARNING: fp16 conversion failed for {fp32_path} "
            f"({type(exc).__name__}: {exc}); falling back to fp32",
            file=sys.stderr,
            flush=True,
        )
        traceback.print_exc(file=sys.stderr)
        return False
    finally:
        tmp_path.unlink(missing_ok=True)


def _repair_fp16_int64_casts(fp16_proto) -> int:
    """Prevent ORT RemoveDuplicateCastTransformer from creating Cast(INT64 -> FLOAT16).

    In ONNX Runtime WebGPU EP, ``RemoveDuplicateCastTransformer`` fuses
    ``Cast(INT64 -> FLOAT32) -> Cast(FLOAT32 -> FLOAT16)`` into a single
    ``Cast(INT64 -> FLOAT16)`` node while leaving it assigned to
    ``WebGpuExecutionProvider`` (which has no INT64->FLOAT16 Cast kernel),
    causing ``TransformerMemcpyImpl::ProcessInitializers`` to throw an uncaught
    C++ exception during ``InferenceSession.create``. Routing INT64 through a
    narrowing ``Cast(INT64 -> INT32) -> Cast(INT32 -> FLOAT16)`` avoids fusion
    and uses WebGPU's native INT32->FLOAT16 Cast kernel.
    """
    from onnx import TensorProto, helper, shape_inference

    inferred = shape_inference.infer_shapes(fp16_proto)
    vt = {}
    for vi in (
        list(inferred.graph.input)
        + list(inferred.graph.value_info)
        + list(inferred.graph.output)
    ):
        if vi.type.HasField("tensor_type"):
            vt[vi.name] = vi.type.tensor_type.elem_type
    for init in fp16_proto.graph.initializer:
        vt[init.name] = init.data_type

    prod = {o: n for n in fp16_proto.graph.node for o in n.output}
    new_nodes = []
    fixed = 0
    for idx, node in enumerate(fp16_proto.graph.node):
        if node.op_type == "Cast" and node.input:
            to_attr = next((a for a in node.attribute if a.name == "to"), None)
            if to_attr is not None and to_attr.i == TensorProto.FLOAT16:
                src_name = node.input[0]
                src_type = vt.get(src_name, TensorProto.UNDEFINED)
                parent = prod.get(src_name)
                if src_type == TensorProto.INT64:
                    i32_out = f"{node.name or f'cast_{idx}'}_i32"
                    new_nodes.append(
                        helper.make_node(
                            "Cast",
                            [src_name],
                            [i32_out],
                            name=f"{node.name or f'cast_{idx}'}_to_i32",
                            to=TensorProto.INT32,
                        )
                    )
                    node.input[0] = i32_out
                    fixed += 1
                elif parent is not None and parent.op_type == "Cast" and parent.input:
                    p_to = next((a for a in parent.attribute if a.name == "to"), None)
                    p_src_type = vt.get(parent.input[0], TensorProto.UNDEFINED)
                    if (
                        p_to is not None
                        and p_to.i == TensorProto.FLOAT
                        and p_src_type == TensorProto.INT64
                    ):
                        i32_out = f"{node.name or f'cast_{idx}'}_i32"
                        new_nodes.append(
                            helper.make_node(
                                "Cast",
                                [parent.input[0]],
                                [i32_out],
                                name=f"{node.name or f'cast_{idx}'}_to_i32",
                                to=TensorProto.INT32,
                            )
                        )
                        node.input[0] = i32_out
                        fixed += 1
        new_nodes.append(node)
    if fixed:
        del fp16_proto.graph.node[:]
        fp16_proto.graph.node.extend(new_nodes)
    return fixed


_FP16_KEEP_FP32_OPS = frozenset({
    "Softmax", "ReduceMean", "Pow", "Sqrt", "Rsqrt",
    "GroupNormalization", "InstanceNormalization", "LayerNormalization", "TopK",
    "ScatterElements", "Round", "Floor", "Ceil", "AveragePool", "MaxPool",
    "CumSum",
})
# Elementwise/comparison/matmul ops whose inputs must share one compute
# dtype (None = node compute dtype; "bool" = must stay BOOL for Where cond).
_FP16_OP_RULES = {
    "Mul": None, "Add": None, "Sub": None, "Div": None,
    "Less": None, "LessOrEqual": None, "Greater": None, "GreaterOrEqual": None,
    "Equal": None, "Min": None, "Max": None, "Pow": None,
    "MatMul": None, "Gemm": None, "Conv": None, "Clip": None,
    "Concat": None,
    "Where": ("bool", None, None),
}
_FP16_PASSTHROUGH_OPS = frozenset({
    "Transpose", "Reshape", "Slice", "Gather", "GatherElements", "Squeeze",
    "Unsqueeze", "Flatten", "Expand", "Tile", "Split", "Pad", "Dropout",
    "Clip", "Concat", "Identity", "ArgMax", "ArgMin", "OneHot",
    "ScatterND", "EyeLike", "ReduceSum", "ReduceMin", "ReduceMax",
    "ReduceL1", "ReduceL2",
    "Reciprocal", "Sin", "Cos", "Exp", "Sigmoid", "Tanh", "Neg", "Abs",
    "Softplus",
})


def _fp16_base(nm: str) -> str:
    for sfx in ("_fp16bridge", ".fp32bridge"):
        if nm.endswith(sfx):
            return nm[: -len(sfx)]
    return nm


def _fp16_node_out_dtype(node, type_of, keep_fp32_nodes: Optional[set] = None):
    """Forward dtype inference for one node (FLOAT16 unless kept/a special)."""
    from onnx import TensorProto

    if node.op_type == "Range":
        return type_of.get(node.input[0], TensorProto.FLOAT) if node.input else TensorProto.FLOAT
    if node.op_type == "Cast":
        to_attr = next((a for a in node.attribute if a.name == "to"), None)
        if to_attr is not None:
            return to_attr.i
        return TensorProto.FLOAT16
    if node.op_type in _FP16_KEEP_FP32_OPS:
        return TensorProto.FLOAT
    if keep_fp32_nodes and node.name in keep_fp32_nodes:
        return TensorProto.FLOAT
    if node.op_type == "Constant":
        return None  # handled via the constant tensor dtype
    if node.op_type in ("Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Equal"):
        return TensorProto.BOOL
    if node.op_type in _FP16_PASSTHROUGH_OPS and node.input:
        return type_of.get(node.input[0], TensorProto.FLOAT16)
    if node.op_type == "Where" and len(node.input) >= 3:
        return type_of.get(node.input[1], TensorProto.FLOAT16)
    return TensorProto.FLOAT16


def _repair_fp16_range_inputs(fp16_proto, ref_proto) -> int:
    """Restore exact fp32 Range bound constants; Range rejects float16 inputs.

    ``convert_float_to_float16`` also rewrites the small Constant tensors
    feeding ``Range`` (arange bounds for position encodings), which ORT
    rejects (Range allows float/double/int16/32/64 only). Copies the exact
    values back from the fp32 reference export and re-bridges the Range
    output to fp16 for converted consumers. Idempotent.
    """
    from onnx import TensorProto, helper

    fg, rg = fp16_proto.graph, ref_proto.graph
    graph_output_names = {o.name for o in fg.output}
    ref_const = {}
    ref_const_dtype = {}
    for n in rg.node:
        if n.op_type == "Constant" and n.output:
            ref_const[n.output[0]] = n
            for a in n.attribute:
                if a.name == "value" and a.HasField("t"):
                    ref_const_dtype[n.output[0]] = a.t.data_type
    fixed = 0
    for node in list(fg.node):
        if node.op_type != "Range" or len(node.input) != 3:
            continue
        # Only bridge FLOAT Range nodes; integer Range (e.g. int64 arange) must stay integer.
        is_float_range = any(
            ref_const_dtype.get(inp) == TensorProto.FLOAT for inp in node.input
        )
        if not is_float_range:
            continue
        # Range inputs must be fp32: undo any fp16 bridge on them.
        for idx, inp in enumerate(list(node.input)):
            if inp.endswith("_fp16bridge"):
                node.input[idx] = inp[: -len("_fp16bridge")]
                fixed += 1
        # Restore exact constant bytes from the fp32 reference.
        for inp in node.input:
            c = next(
                (n for n in fg.node if n.op_type == "Constant" and inp in n.output),
                None,
            )
            rc = ref_const.get(inp)
            if c is None or rc is None:
                continue
            for a in c.attribute:
                if a.name == "value" and a.HasField("t"):
                    for ra in rc.attribute:
                        if ra.name == "value" and ra.HasField("t"):
                            a.t.CopyFrom(ra.t)
            for v in list(fg.value_info) + list(fg.output):
                if v.name == inp and v.type.HasField("tensor_type"):
                    v.type.tensor_type.elem_type = TensorProto.FLOAT
        fixed += 1
        out = node.output[0]
        if out in graph_output_names:
            continue
        bridge_out = out + "_fp16bridge"
        if bridge_out not in {o for n2 in fg.node for o in n2.output}:
            bridge = helper.make_node(
                "Cast", [out], [bridge_out], to=TensorProto.FLOAT16,
                name=node.name + "_fp16bridge2",
            )
            fg.value_info.append(helper.make_tensor_value_info(
                bridge_out, TensorProto.FLOAT16, None))
        # Rewire first, insert after: the new bridge must never match its
        # own input during the sweep (self-loop = cyclic graph). Bridge
        # producers from an earlier run are skipped too (idempotent).
        for peer in fg.node:
            if peer is node or peer.op_type == "Range":
                continue
            if any(o.endswith(("_fp16bridge", ".fp32bridge")) for o in peer.output):
                continue
            for idx, i2 in enumerate(peer.input):
                if i2 == out:
                    peer.input[idx] = bridge_out
        if bridge_out not in {o for n2 in fg.node for o in n2.output}:
            nodes = list(fg.node)
            fg.node.insert(nodes.index(node) + 1, bridge)
    return fixed


def _repair_fp16_types(
    fp16_proto,
    ref_proto,
    max_rounds: int = 20,
    keep_fp32_nodes: Optional[set] = None,
) -> int:
    """Fixpoint dtype repair for fp16-converted graphs. See module docstring.

    ``convert_float_to_float16`` rewrites every float32 tensor to float16,
    including outputs that must stay fp32 (Cast-to-X, block-listed norms,
    Range bounds/outputs, int/shape chains, graph IO) and it does not insert
    bridges for pro200m-only patterns (bool masks, cross-output reuse,
    integer index math). This pass forward-propagates dtypes anchored on the
    fp32 reference (+ its shape inference), restores stored annotations, and
    inserts explicit Cast bridges at every mixed edge. Returns bridge count.
    """
    from onnx import TensorProto, helper

    graph = fp16_proto.graph
    total_bridges = 0
    # The converter reuses one inserted-Cast name per source tensor, so a
    # tensor feeding two converted consumers yields duplicate node AND
    # tensor names (ORT: "two nodes with same node name" / "Duplicate
    # definition of name"). Node names are cosmetic -> uniquify; duplicate
    # Casts with identical (input, output, to) compute the same value, so
    # keep the first and drop the rest (consumers reference the shared
    # tensor name and need no rewiring).
    seen_names: dict = {}
    seen_casts: dict = {}
    drop = []
    for n in graph.node:
        if n.name:
            if n.name in seen_names:
                seen_names[n.name] += 1
                n.name = f"{n.name}__dup{seen_names[n.name]}"
            else:
                seen_names[n.name] = 0
        if n.op_type == "Cast" and n.input and n.output:
            to_attr = next((a for a in n.attribute if a.name == "to"), None)
            key = (n.input[0], n.output[0], to_attr.i if to_attr is not None else None)
            if key in seen_casts:
                drop.append(n)
            else:
                seen_casts[key] = n
    for n in drop:
        graph.node.remove(n)
    # Ground truth from the fp32 reference: non-float can never be fp16.
    ref_types: dict = {}
    for v in list(ref_proto.graph.value_info) + list(ref_proto.graph.output) + list(ref_proto.graph.input):
        if v.type.HasField("tensor_type"):
            ref_types[v.name] = v.type.tensor_type.elem_type
    for t in ref_proto.graph.initializer:
        ref_types[t.name] = t.data_type
    for n in ref_proto.graph.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value" and a.HasField("t"):
                    for o in n.output:
                        ref_types.setdefault(o, a.t.data_type)
    try:
        import onnx as _onnx

        rinf = _onnx.shape_inference.infer_shapes(ref_proto, strict_mode=False)
        for v in list(rinf.graph.value_info) + list(rinf.graph.output):
            if v.type.HasField("tensor_type"):
                ref_types.setdefault(v.name, v.type.tensor_type.elem_type)
    except Exception:
        pass

    for _ in range(max_rounds):
        type_of: dict = {}
        for t in graph.initializer:
            type_of[t.name] = t.data_type
        for v in graph.input:
            if v.type.HasField("tensor_type"):
                type_of[v.name] = TensorProto.FLOAT
        for v in graph.output:
            if v.type.HasField("tensor_type"):
                type_of[v.name] = TensorProto.FLOAT
        for _pass in range(2):
            for n in graph.node:
                if n.op_type == "Constant":
                    for a in n.attribute:
                        if a.name == "value" and a.HasField("t"):
                            for o in n.output:
                                type_of[o] = a.t.data_type
                    continue
                d = _fp16_node_out_dtype(n, type_of, keep_fp32_nodes)
                if d is not None:
                    for o in n.output:
                        type_of[o] = d
        for o, r in ref_types.items():
            if r != TensorProto.FLOAT:
                type_of[o] = r
        # Anchor fp32: graph IO, Range / kept-op outputs, Cast-to-non-fp16
        # outputs, Identity chains rooted at an anchor, and down-bridge
        # outputs. Anchors pin fp32 compute; masks (Cast-to-float feeding
        # activations) are NOT anchors and bridge down to fp16.
        producers: dict = {}
        for n in graph.node:
            for o in n.output:
                producers.setdefault(o, n)
        graph_io = {v.name for v in list(graph.input) + list(graph.output)}
        anchor: set = set(graph_io)
        for n in graph.node:
            if n.op_type == "Range" or n.op_type in _FP16_KEEP_FP32_OPS:
                anchor.update(n.output)
            # NOTE: Cast outputs are deliberately NOT anchors here, even
            # Cast-to-float. Masks (bool->float feeding activations) must
            # bridge down to fp16; converter-inserted back-casts feed graph
            # outputs and are covered by the graph-io rule above.
        for _ap in range(10):
            grown = False
            for n in graph.node:
                if n.op_type == "Identity" and n.input and n.input[0] in anchor:
                    for o in n.output:
                        if o not in anchor:
                            anchor.add(o)
                            grown = True
            if not grown:
                break

        def _is_anchor(t: str, _depth: int = 0) -> bool:
            # Bridges are transparent: anchor-ness comes from the base
            # tensor, so relic bridges cannot pin fp32 on their own.
            if _depth < 4:
                b = _fp16_base(t)
                if b != t:
                    return _is_anchor(b, _depth + 1)
            if t.endswith(".fp32bridge"):
                return True
            if t.endswith("_fp16bridge"):
                return False
            return t in anchor

        def _has_anchor_float_leg(n) -> bool:
            for inp in n.input:
                if not inp:
                    continue
                if type_of.get(inp) == TensorProto.FLOAT and _is_anchor(inp):
                    return True
            return False

        # Anchor-forced fp32: any non-type-changing op with an anchor-float
        # leg computes in fp32 (reference semantics). Applied inline during
        # forward inference below so forced dtypes propagate downstream in
        # the same pass (a separate post-pass would leave passthrough
        # consumers stale). Never touches ref-anchored non-floats.
        for _pass in range(3):
            for n in graph.node:
                if n.op_type == "Constant":
                    for a in n.attribute:
                        if a.name == "value" and a.HasField("t"):
                            for o in n.output:
                                type_of[o] = a.t.data_type
                    continue
                d = _fp16_node_out_dtype(n, type_of, keep_fp32_nodes)
                if (d == TensorProto.FLOAT16
                        and n.op_type not in ("Cast", "Where", "Constant")
                        and n.op_type not in ("Less", "LessOrEqual", "Greater",
                                              "GreaterOrEqual", "Equal")
                        and n.op_type not in _FP16_KEEP_FP32_OPS
                        and _has_anchor_float_leg(n)):
                    d = TensorProto.FLOAT
                if d is not None:
                    for o in n.output:
                        if ref_types.get(o, TensorProto.FLOAT) != TensorProto.FLOAT:
                            continue
                        type_of[o] = d
        stored = {}
        for v in list(graph.value_info) + list(graph.output):
            if v.type.HasField("tensor_type"):
                stored[v.name] = v
        for n in graph.node:
            for o in n.output:
                want_t = type_of.get(o)
                if want_t is not None and o in stored:
                    stored[o].type.tensor_type.elem_type = want_t
        existing_outputs = {o for n2 in graph.node for o in n2.output}

        def _ensure_bridge(src_name: str, b_out: str, elem: int, b_name: str) -> bool:
            nonlocal total_bridges
            if b_out in existing_outputs:
                return False
            b = helper.make_node("Cast", [src_name], [b_out], to=elem, name=b_name)
            if src_name in producers:
                ins_idx = 0
                for pos, n2 in enumerate(graph.node):
                    if src_name in n2.output:
                        ins_idx = pos + 1
                        break
            else:
                ins_idx = 0
            graph.node.insert(ins_idx, b)
            graph.value_info.append(helper.make_tensor_value_info(b_out, elem, None))
            existing_outputs.add(b_out)
            producers[b_out] = b
            total_bridges += 1
            return True

        changed = False
        for node in list(graph.node):
            if node.op_type == "Range":
                # Range inputs must be FLOAT (rejects fp16); upcast is exact.
                for idx, inp in enumerate(list(node.input)):
                    src = _fp16_base(inp)
                    if src != inp and type_of.get(src) == TensorProto.FLOAT:
                        node.input[idx] = src
                        changed = True
                        continue
                    have = type_of.get(inp)
                    if have != TensorProto.FLOAT16:
                        continue
                    src = _fp16_base(inp)
                    b_out = src + ".fp32bridge"
                    if _ensure_bridge(
                        src,
                        b_out,
                        TensorProto.FLOAT,
                        (node.name or "n") + f"_in{idx}.fp32bridge",
                    ):
                        changed = True
                    node.input[idx] = b_out
                    type_of[b_out] = TensorProto.FLOAT
                continue
            if node.op_type not in _FP16_OP_RULES:
                continue
            rule = _FP16_OP_RULES[node.op_type]
            if node.op_type in _FP16_KEEP_FP32_OPS:
                want = TensorProto.FLOAT
            elif node.op_type in ("Less", "LessOrEqual", "Greater",
                                  "GreaterOrEqual", "Equal", "Min", "Max"):
                legs = [i for i in node.input if i]
                want = (TensorProto.FLOAT if any(
                    type_of.get(i) == TensorProto.FLOAT and _is_anchor(i)
                    for i in legs) else TensorProto.FLOAT16)
            else:
                want = _fp16_node_out_dtype(node, type_of, keep_fp32_nodes)
                legs = [i for i in node.input if i]
                if want == TensorProto.FLOAT16 and any(
                        type_of.get(i) == TensorProto.FLOAT and _is_anchor(i)
                        for i in legs):
                    want = TensorProto.FLOAT
            for idx, inp in enumerate(list(node.input)):
                if rule is not None and not isinstance(rule, str):
                    r = rule[idx] if idx < len(rule) else None
                    if r == "bool":
                        continue
                src = _fp16_base(inp)
                if src != inp:
                    base_t = type_of.get(src)
                    if base_t == want:
                        node.input[idx] = src
                        changed = True
                        continue
                have = type_of.get(inp, type_of.get(src))
                if have is None or have == want or want is None:
                    continue
                if want == TensorProto.FLOAT16 and have == TensorProto.FLOAT:
                    b_out, elem, suffix = src + "_fp16bridge", TensorProto.FLOAT16, "_fp16bridge"
                elif want == TensorProto.FLOAT and have == TensorProto.FLOAT16:
                    b_out, elem, suffix = src + ".fp32bridge", TensorProto.FLOAT, ".fp32bridge"
                else:
                    continue
                if _ensure_bridge(
                    src,
                    b_out,
                    elem,
                    (node.name or "n") + f"_in{idx}{suffix}",
                ):
                    changed = True
                node.input[idx] = b_out
                type_of[b_out] = elem
        if not changed:
            break
    return total_bridges


def _quantize_webgpu_int4(
    fp32_path: Path,
    out_path: Path,
    block_size: int = 32,
    is_symmetric: bool = False,
    compress_conv_int8: bool = False,
) -> None:
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    quantizer = MatMulNBitsQuantizer(
        model=str(fp32_path),
        bits=4,
        block_size=block_size,
        is_symmetric=is_symmetric,
        accuracy_level=4,
    )
    quantizer.process()
    if compress_conv_int8:
        _compress_weights_int8_dequant(quantizer.model.model, op_types=("Conv",), min_elems=1024)
    quantizer.model.save_model_to_file(str(out_path))


def _quantize_npu_int8_dequant(fp32_path: Path, out_path: Path) -> int:
    """Quantize Conv/MatMul/Gemm weights to opset-17 INT8 DequantizeLinear (zero contrib ops)."""
    import onnx

    proto = onnx.load(str(fp32_path))
    n_comp = _compress_weights_int8_dequant(proto, op_types=("Conv", "MatMul", "Gemm"), min_elems=256)
    onnx.save(proto, str(out_path))
    return n_comp


def _quantize_cpu_dynamic_int8(
    fp32_path: Path,
    out_path: Path,
    op_types: Sequence[str],
) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(out_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=list(op_types),
    )


# ---------------------------------------------------------------------------
# Model Loading & Vocab JSON
# ---------------------------------------------------------------------------

def build_tiny_test_model(seed: int = 42) -> Tuple[uni_omr_v2.UniOMRv2Net, uni_omr_v2.UniOMRv2Config]:
    """Deterministic tiny UniOMRv2Net for fast CPU export & parity unit tests."""
    torch.manual_seed(seed)
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        dropout=0.0,
        backbone_channels=(16, 24, 32, 48),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=32,
        max_mem_tokens=64,
        n_bg_summary=4,
        mtp_k=2,
        irope_nope_every=2,
        n_register_tokens=2,
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    return model, cfg


_AUX_HEAD_PREFIXES = (
    "sys_y_head.",
    "sys_count_head.",
    "sys_staff_bar_head.",
    "staff_seg_head.",
    "stroke_hog_head.",
)


def _is_auxiliary_key(key: str, cfg: uni_omr_v2.UniOMRv2Config) -> bool:
    if key.startswith(_AUX_HEAD_PREFIXES):
        return True
    if not bool(getattr(cfg, "bekern_full", False)) and key.startswith("lm_head_text."):
        return True
    return False


def load_v2_model(
    ckpt_path: Optional[Path] = None,
    preset: Optional[str] = None,
    tiny_test: bool = False,
    keep_sys_count_head: bool = True,
) -> Tuple[uni_omr_v2.UniOMRv2Net, uni_omr_v2.UniOMRv2Config, Dict[str, Any]]:
    if tiny_test:
        model, cfg = build_tiny_test_model()
        return model, cfg, {"source": "tiny_test", "vocab": None}

    if ckpt_path is not None:
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        raw_cfg = (ck.get("config") or ck.get("cfg") or {}) if isinstance(ck, dict) else {}
        if is_dataclass(raw_cfg) and not isinstance(raw_cfg, type):
            cfg_dict = asdict(raw_cfg)
        elif isinstance(raw_cfg, dict):
            cfg_dict = raw_cfg
        else:
            cfg_dict = dict(vars(raw_cfg)) if hasattr(raw_cfg, "__dict__") else {}
        if isinstance(ck, dict) and "model" in ck and isinstance(ck["model"], dict):
            sd = ck["model"]
        elif isinstance(ck, dict) and "state_dict" in ck and isinstance(ck["state_dict"], dict):
            sd = ck["state_dict"]
        else:
            sd = ck
        if isinstance(sd, dict):
            sd = {
                (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                for k, v in sd.items()
            }
        valid_fields = {f.name for f in fields(uni_omr_v2.UniOMRv2Config)}
        filtered: Dict[str, Any] = {}
        for k, v in cfg_dict.items():
            if k in valid_fields:
                if k in ("backbone_channels", "backbone_blocks", "yoco_cross_banks") and isinstance(v, list):
                    v = tuple(int(x) for x in v)
                filtered[k] = v
        # Legacy v2 checkpoints trained before adaptive_ink_target existed used fixed 0.04 threshold.
        if "adaptive_ink_target" not in filtered:
            filtered["adaptive_ink_target"] = False
        if "aniso_patch_merger" not in filtered and isinstance(sd, dict):
            pm_w = sd.get("encoder.patch_merger.fc1.weight")
            if isinstance(pm_w, torch.Tensor) and pm_w.ndim == 2 and pm_w.shape[1] == 2 * pm_w.shape[0]:
                filtered["aniso_patch_merger"] = True
        # Auto-detect bekern-full (746/747-vocab + Layer 3 UTF-8 text head) from config or tok_emb shape.
        _tok_w = sd.get("tok_emb.weight") if isinstance(sd, dict) else None
        _sd_vocab = int(_tok_w.shape[0]) if isinstance(_tok_w, torch.Tensor) and _tok_w.ndim == 2 else 0
        _cfg_vocab = int(filtered.get("vocab_size", 0) or 0)
        if (
            bool(filtered.get("bekern_full", False))
            or bekern_full.is_bekern_full_vocab_size(_cfg_vocab)
            or bekern_full.is_bekern_full_vocab_size(_sd_vocab)
        ):
            filtered["bekern_full"] = True
            if bekern_full.is_bekern_full_vocab_size(_sd_vocab):
                filtered["vocab_size"] = _sd_vocab
            elif bekern_full.is_bekern_full_vocab_size(_cfg_vocab):
                filtered["vocab_size"] = _cfg_vocab
            else:
                filtered["vocab_size"] = bekern_full.FULL_VOCAB_SIZE
            filtered.setdefault("pad_id", bekern_full.PAD_ID)
            filtered.setdefault("bos_id", bekern_full.BOS_ID)
            filtered.setdefault("eos_id", bekern_full.EOS_ID)
            filtered.setdefault("sys_id", bekern_full.SYS_ID)
            filtered.setdefault("music_vocab_end", bekern_full.MUSIC_VOCAB_END)
            if isinstance(sd, dict) and ("lm_head_text.weight" in sd or "tok_emb_text.weight" in sd):
                filtered.setdefault("text_vocab_size", bekern_full.TEXT_VOCAB_SIZE)
                filtered.setdefault("text_aux_vocab_size", bekern_full.TEXT_VOCAB_SIZE)
        cfg = uni_omr_v2.UniOMRv2Config(**filtered)
        model = uni_omr_v2.UniOMRv2Net(cfg)
        inc = model.load_state_dict(sd, strict=False)
        non_aux_missing = [k for k in inc.missing_keys if not _is_auxiliary_key(k, cfg)]
        if non_aux_missing:
            raise RuntimeError(
                f"Checkpoint {ckpt_path} is missing {len(non_aux_missing)} non-auxiliary weight(s): "
                f"{non_aux_missing[:10]}"
            )
        sys_count_missing = any(k.startswith("sys_count_head.") for k in inc.missing_keys)
        saved_sys_count_head = (
            model.sys_count_head
            if (keep_sys_count_head and model.sys_count_head is not None and not sys_count_missing)
            else None
        )
        model.strip_aux_heads(strip_mtp=False)
        if saved_sys_count_head is not None:
            model.sys_count_head = saved_sys_count_head
        model.eval()
        return model, cfg, {
            "source": str(ckpt_path),
            "step": ck.get("step") if isinstance(ck, dict) else None,
            "val_ser": ck.get("val_ser") if isinstance(ck, dict) else None,
            "vocab": ck.get("vocab") if isinstance(ck, dict) else None,
            "missing_keys": list(inc.missing_keys),
            "unexpected_keys": list(inc.unexpected_keys),
        }

    if preset == "edge85m":
        cfg = uni_omr_v2.UniOMRv2Config.edge85m()
    else:
        cfg = uni_omr_v2.UniOMRv2Config.small_45m()
    model = uni_omr_v2.UniOMRv2Net(cfg)
    saved_sys_count_head = model.sys_count_head if keep_sys_count_head else None
    model.strip_aux_heads(strip_mtp=False)
    if saved_sys_count_head is not None:
        model.sys_count_head = saved_sys_count_head
    model.eval()
    return model, cfg, {"source": f"preset:{preset or 'small_45m'}", "vocab": None}


def build_vocab_json_v2(
    cfg: uni_omr_v2.UniOMRv2Config,
    ckpt_vocab: Optional[List[str]] = None,
    text_decoder_exported: bool = False,
) -> Dict[str, Any]:
    vocab_size = int(cfg.vocab_size)
    is_full_vocab = bool(getattr(cfg, "bekern_full", False)) or bekern_full.is_bekern_full_vocab_size(vocab_size)
    if is_full_vocab:
        full_vocab = (
            list(ckpt_vocab)
            if (ckpt_vocab and len(ckpt_vocab) == vocab_size)
            else list(bekern_full.FULL_VOCAB[:vocab_size])
        )
        pad_id = cfg.resolved_pad_id()
        bos_id = cfg.resolved_bos_id()
        eos_id = cfg.resolved_eos_id()
        sys_id = cfg.resolved_sys_id()
    else:
        n_base = vocab_size - 4
        base_vocab = list(ckpt_vocab) if ckpt_vocab and len(ckpt_vocab) == n_base else list(data.VOCAB[:n_base])
        pad_id = vocab_size - 4
        bos_id = vocab_size - 3
        eos_id = vocab_size - 2
        sys_id = vocab_size - 1
        full_vocab = base_vocab + ["<pad>", "<bos>", "<eos>", uni_omr_v2.SYS_TOKEN]
    assert len(full_vocab) == vocab_size
    self_kv_heads = _yoco_self_kv_heads(cfg)
    cross_kv_heads = _yoco_cross_kv_heads(cfg)
    cross_k_pack_heads, cross_k_pack_width = _cross_k_pack_dims(cfg)
    return {
        "arch": "uni_omr_v2",
        "vocab": full_vocab,
        "pad_id": pad_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "sys_id": sys_id,
        "vocab_size": vocab_size,
        "bekern_full": is_full_vocab,
        "has_text_span_decoder": bool(text_decoder_exported),
        "music_vocab_end": int(cfg.resolved_music_vocab_end()),
        "mode_gate_conf_thresh": float(getattr(cfg, "mode_gate_conf_thresh", 0.75)),
        "max_dim": 1536,
        "d_model": int(cfg.d_model),
        "n_axial_layers": int(cfg.n_axial_layers),
        "n_global_layers": int(cfg.n_global_layers),
        "n_dec_layers": int(cfg.n_dec_layers),
        "n_heads": int(cfg.n_heads),
        "n_kv_heads": int(self_kv_heads),
        "self_kv_heads": int(self_kv_heads),
        "cross_kv_heads": int(cross_kv_heads),
        "cross_k_pack_heads": int(cross_k_pack_heads),
        "cross_k_pack_width": int(cross_k_pack_width),
        "use_yoco_cla": bool(getattr(cfg, "use_yoco_cla", False)),
        "use_diff_cross_attn": bool(getattr(cfg, "use_diff_cross_attn", False)),
        "use_coordkey_ca": bool(getattr(cfg, "use_coordkey_ca", False)),
        "use_chained_mtp": bool(getattr(cfg, "use_chained_mtp", False)),
        "head_dim": int(cfg.d_model) // int(cfg.n_heads),
        "mtp_k": int(cfg.mtp_k),
        "max_mem_tokens": int(cfg.max_mem_tokens),
    }


# ---------------------------------------------------------------------------
# Target Export Functions
# ---------------------------------------------------------------------------

def _export_dynamic_target(
    model: uni_omr_v2.UniOMRv2Net,
    cfg: uni_omr_v2.UniOMRv2Config,
    target_dir: Path,
    target_name: str,
    opset: int = 17,
    use_chunked_sdpa: bool = False,
    attn_chunk_q: int = 256,
    quantize: bool = True,
    quant_mode: str = "int4",
    block_size: int = 32,
    is_symmetric: bool = False,
    dummy_hw: Tuple[int, int] = (128, 128),
    export_sys_count_head: bool = True,
    exclude_encoder_conv_from_int8: bool = False,
) -> Dict[str, Any]:
    target_dir.mkdir(parents=True, exist_ok=True)
    n_dec = int(cfg.n_dec_layers)
    n_heads = int(cfg.n_heads)
    n_kv_heads = int(cfg.n_kv_heads)
    head_dim = int(cfg.d_model) // n_heads
    n_mtp_heads = len(model.mtp_heads)
    mtp_k = n_mtp_heads + 1
    self_kv_heads = _yoco_self_kv_heads(cfg)
    cross_kv_heads = _yoco_cross_kv_heads(cfg)
    cross_k_pack_heads, cross_k_pack_width = _cross_k_pack_dims(cfg)

    if quantize and quant_mode == "fp16" and use_chunked_sdpa:
        print(
            f"[export-v2] Disabling chunked SDPA (attn_chunk_q={attn_chunk_q}) "
            f"for {target_name} FP16 export: onnxconverter_common float16 Loop "
            "subgraphs are unsupported and would fall back to FP32.",
            flush=True,
        )
        use_chunked_sdpa = False

    enc_wrapper = UniOMRv2EncoderONNX(
        model,
        use_chunked_sdpa=use_chunked_sdpa,
        attn_chunk_q=attn_chunk_q,
        static_hw=None,
        static_k_mem=None,
        export_sys_count_head=export_sys_count_head,
    ).eval()
    dec_wrapper = UniOMRv2DecoderDynamicONNX(model).eval()

    enc_fp32_path = target_dir / "uni_omr_v2_encoder_fp32.onnx"
    dec_fp32_path = target_dir / "uni_omr_v2_decoder_fp32.onnx"
    enc_final_path = target_dir / "uni_omr_v2_encoder.onnx"
    dec_final_path = target_dir / "uni_omr_v2_decoder.onnx"
    enc_tmp_path = target_dir / "uni_omr_v2_encoder.onnx.tmp"
    dec_tmp_path = target_dir / "uni_omr_v2_decoder.onnx.tmp"

    has_sys_count_head = enc_wrapper.sys_count_head is not None
    has_text_mode_gate = dec_wrapper.text_mode_gate is not None
    quant_format = "fp32"
    try:
        # 1. Export Encoder
        dummy_img = torch.rand(1, 3, dummy_hw[0], dummy_hw[1], dtype=torch.float32)
        enc_kv_out_names = [f"cross_k_{i}" for i in range(n_dec)] + [f"cross_v_{i}" for i in range(n_dec)]
        enc_out_names = enc_kv_out_names + (["sys_count_pred"] if has_sys_count_head else [])
        enc_dyn_axes: Dict[str, Dict[int, str]] = {"image": {2: "height", 3: "width"}}
        for name in enc_kv_out_names:
            enc_dyn_axes[name] = {2: "n_mem"}

        with torch.no_grad():
            torch.onnx.export(
                enc_wrapper,
                (dummy_img,),
                str(enc_fp32_path),
                input_names=["image"],
                output_names=enc_out_names,
                dynamic_axes=enc_dyn_axes,
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
            )

        # 2. Export Dynamic-KV All-T MTP Decoder
        # Trace with past_len=3, step_pos=2, T=4 so both dynamic seq_len and KV slicing stay dynamic!
        bos_id = cfg.resolved_bos_id()
        dummy_toks = torch.full((1, 4), bos_id, dtype=torch.long)
        dummy_pos = torch.tensor([2], dtype=torch.long)
        dummy_past_ks = [torch.zeros(1, self_kv_heads, 3, head_dim, dtype=torch.float32) for _ in range(n_dec)]
        dummy_past_vs = [torch.zeros(1, self_kv_heads, 3, head_dim, dtype=torch.float32) for _ in range(n_dec)]
        dummy_cross_ks = [torch.zeros(1, cross_k_pack_heads, 16, cross_k_pack_width, dtype=torch.float32) for _ in range(n_dec)]
        dummy_cross_vs = [torch.zeros(1, cross_kv_heads, 16, head_dim, dtype=torch.float32) for _ in range(n_dec)]

        dec_in_names = (
            ["token_ids", "step_pos"]
            + [f"past_k_{i}" for i in range(n_dec)]
            + [f"past_v_{i}" for i in range(n_dec)]
            + [f"cross_k_{i}" for i in range(n_dec)]
            + [f"cross_v_{i}" for i in range(n_dec)]
        )
        mtp_out_names = [f"mtp_logits_{i}" for i in range(n_mtp_heads)]
        dec_out_names = (
            ["logits"]
            + mtp_out_names
            + [f"present_k_{i}" for i in range(n_dec)]
            + [f"present_v_{i}" for i in range(n_dec)]
            + (["text_gate_prob"] if has_text_mode_gate else [])
        )
        dec_dyn_axes: Dict[str, Dict[int, str]] = {
            "token_ids": {1: "seq_len"},
            "logits": {1: "seq_len"},
        }
        if has_text_mode_gate:
            dec_dyn_axes["text_gate_prob"] = {1: "seq_len"}
        for m_name in mtp_out_names:
            dec_dyn_axes[m_name] = {1: "seq_len"}
        for i in range(n_dec):
            dec_dyn_axes[f"past_k_{i}"] = {2: "past_len"}
            dec_dyn_axes[f"past_v_{i}"] = {2: "past_len"}
            dec_dyn_axes[f"cross_k_{i}"] = {2: "n_mem"}
            dec_dyn_axes[f"cross_v_{i}"] = {2: "n_mem"}
            dec_dyn_axes[f"present_k_{i}"] = {2: "total_len"}
            dec_dyn_axes[f"present_v_{i}"] = {2: "total_len"}

        with torch.no_grad():
            torch.onnx.export(
                dec_wrapper,
                (dummy_toks, dummy_pos, *dummy_past_ks, *dummy_past_vs, *dummy_cross_ks, *dummy_cross_vs),
                str(dec_fp32_path),
                input_names=dec_in_names,
                output_names=dec_out_names,
                dynamic_axes=dec_dyn_axes,
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
            )

        # 3. Quantization (write to .onnx.tmp siblings; atomically swap both on success)
        if quantize:
            if quant_mode == "int4":
                _quantize_webgpu_int4(
                    enc_fp32_path,
                    enc_tmp_path,
                    block_size=block_size,
                    is_symmetric=is_symmetric,
                    compress_conv_int8=not exclude_encoder_conv_from_int8,
                )
                _quantize_webgpu_int4(
                    dec_fp32_path,
                    dec_tmp_path,
                    block_size=block_size,
                    is_symmetric=is_symmetric,
                    compress_conv_int8=False,
                )
                os.replace(enc_tmp_path, enc_final_path)
                os.replace(dec_tmp_path, dec_final_path)
                quant_format = f"int4_sym_b{block_size}" if is_symmetric else f"int4_matmul_nbits_b{block_size}"
            elif quant_mode == "fp16":
                ok_e = _convert_fp16_mixed(enc_fp32_path, enc_tmp_path)
                ok_d = _convert_fp16_mixed(dec_fp32_path, dec_tmp_path)
                if ok_e and ok_d:
                    os.replace(enc_tmp_path, enc_final_path)
                    os.replace(dec_tmp_path, dec_final_path)
                    quant_format = "fp16_mixed"
                else:
                    os.replace(enc_fp32_path, enc_final_path)
                    os.replace(dec_fp32_path, dec_final_path)
            elif quant_mode == "int8_dynamic":
                enc_int8_ops = ("MatMul", "Gemm") if exclude_encoder_conv_from_int8 else ("MatMul", "Gemm", "Conv")
                _quantize_cpu_dynamic_int8(enc_fp32_path, enc_tmp_path, op_types=enc_int8_ops)
                _quantize_cpu_dynamic_int8(dec_fp32_path, dec_tmp_path, op_types=("MatMul", "Gemm"))
                os.replace(enc_tmp_path, enc_final_path)
                os.replace(dec_tmp_path, dec_final_path)
                quant_format = "int8_dynamic_quint8"
            else:
                os.replace(enc_fp32_path, enc_final_path)
                os.replace(dec_fp32_path, dec_final_path)
        else:
            os.replace(enc_fp32_path, enc_final_path)
            os.replace(dec_fp32_path, dec_final_path)
    finally:
        enc_fp32_path.unlink(missing_ok=True)
        dec_fp32_path.unlink(missing_ok=True)
        enc_tmp_path.unlink(missing_ok=True)
        dec_tmp_path.unlink(missing_ok=True)

    enc_bytes = enc_final_path.stat().st_size
    dec_bytes = dec_final_path.stat().st_size
    return {
        "target": target_name,
        "encoder_file": f"{target_name}/{enc_final_path.name}",
        "decoder_file": f"{target_name}/{dec_final_path.name}",
        "encoder_bytes": enc_bytes,
        "decoder_bytes": dec_bytes,
        "total_bytes": enc_bytes + dec_bytes,
        "d_model": int(cfg.d_model),
        "n_heads": n_heads,
        "n_kv_heads": int(self_kv_heads),
        "self_kv_heads": int(self_kv_heads),
        "cross_kv_heads": int(cross_kv_heads),
        "cross_k_pack_heads": int(cross_k_pack_heads),
        "cross_k_pack_width": int(cross_k_pack_width),
        "use_yoco_cla": bool(getattr(cfg, "use_yoco_cla", False)),
        "use_diff_cross_attn": bool(getattr(cfg, "use_diff_cross_attn", False)),
        "use_coordkey_ca": bool(getattr(cfg, "use_coordkey_ca", False)),
        "use_chained_mtp": bool(getattr(cfg, "use_chained_mtp", False)),
        "head_dim": head_dim,
        "n_dec_layers": n_dec,
        "mtp_k": mtp_k,
        "static_hw": None,
        "static_k_mem": None,
        "static_dec_t": None,
        "kv_max_len": None,
        "kv_mode": "dynamic_slice",
        "quant_format": quant_format,
        "is_symmetric": bool(quantize and quant_mode == "int4" and is_symmetric),
        "chunked_sdpa_q": attn_chunk_q if use_chunked_sdpa else None,
        "has_text_mode_gate": has_text_mode_gate,
        "has_text_span_decoder": False,
        "has_sys_count_head": has_sys_count_head,
        "exclude_encoder_conv_from_int8": bool(exclude_encoder_conv_from_int8),
    }


def _export_npu_target(
    model: uni_omr_v2.UniOMRv2Net,
    cfg: uni_omr_v2.UniOMRv2Config,
    target_dir: Path,
    opset: int = 17,
    npu_hw: Tuple[int, int] = (1280, 960),
    npu_k_mem: int = 2048,
    npu_kv_max_len: int = 2048,
    npu_dec_t: int = 1,
    quantize: bool = True,
    export_sys_count_head: bool = True,
) -> Dict[str, Any]:
    target_dir.mkdir(parents=True, exist_ok=True)
    h_st, w_st = int(npu_hw[0]), int(npu_hw[1])
    if h_st % 16 != 0 or w_st % 16 != 0:
        raise ValueError(f"--npu-hw must be multiples of 16, got {h_st}x{w_st}")

    n_dec = int(cfg.n_dec_layers)
    n_heads = int(cfg.n_heads)
    n_kv_heads = int(cfg.n_kv_heads)
    head_dim = int(cfg.d_model) // n_heads
    n_mtp_heads = len(model.mtp_heads)
    mtp_k = n_mtp_heads + 1
    self_kv_heads = _yoco_self_kv_heads(cfg)
    cross_kv_heads = _yoco_cross_kv_heads(cfg)
    cross_k_pack_heads, cross_k_pack_width = _cross_k_pack_dims(cfg)

    # Compute exact static k_mem produced by encoder for this bucket.
    patch_stride_h = 8 if bool(getattr(cfg, "aniso_patch_merger", False)) else 16
    n_grid = (h_st // patch_stride_h) * (w_st // 16)
    n_bg = int(model.encoder.router.n_bg_summary)
    eff_k_kept = max(1, min(n_grid - 1 if n_grid > 1 else 1, int(npu_k_mem) - n_bg))
    eff_k_mem = eff_k_kept + n_bg

    enc_wrapper = UniOMRv2EncoderONNX(
        model,
        use_chunked_sdpa=False,
        static_hw=(h_st, w_st),
        static_k_mem=eff_k_mem,
        export_sys_count_head=export_sys_count_head,
    ).eval()
    dec_wrapper = UniOMRv2DecoderNPUONNX(
        model,
        kv_max_len=npu_kv_max_len,
        static_t=npu_dec_t,
    ).eval()

    enc_fp32_path = target_dir / "uni_omr_v2_encoder_fp32.onnx"
    dec_fp32_path = target_dir / "uni_omr_v2_decoder_fp32.onnx"
    enc_final_path = target_dir / "uni_omr_v2_encoder.onnx"
    dec_final_path = target_dir / "uni_omr_v2_decoder.onnx"
    enc_tmp_path = target_dir / "uni_omr_v2_encoder.onnx.tmp"
    dec_tmp_path = target_dir / "uni_omr_v2_decoder.onnx.tmp"

    has_sys_count_head = enc_wrapper.sys_count_head is not None
    has_text_mode_gate = dec_wrapper.text_mode_gate is not None
    quant_format = "fp32"
    try:
        # 1. Export 100% Static Encoder (NO dynamic_axes!)
        dummy_img = torch.rand(1, 3, h_st, w_st, dtype=torch.float32)
        enc_out_names = (
            [f"cross_k_{i}" for i in range(n_dec)]
            + [f"cross_v_{i}" for i in range(n_dec)]
            + (["sys_count_pred"] if has_sys_count_head else [])
        )
        with torch.no_grad():
            torch.onnx.export(
                enc_wrapper,
                (dummy_img,),
                str(enc_fp32_path),
                input_names=["image"],
                output_names=enc_out_names,
                dynamic_axes=None,
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
            )

        # 2. Export 100% Static Ring-Buffer KV Decoder (NO dynamic_axes!)
        bos_id = cfg.resolved_bos_id()
        dummy_toks = torch.full((1, npu_dec_t), bos_id, dtype=torch.long)
        dummy_pos = torch.tensor([0], dtype=torch.long)
        dummy_past_ks = [torch.zeros(1, self_kv_heads, npu_kv_max_len, head_dim, dtype=torch.float32) for _ in range(n_dec)]
        dummy_past_vs = [torch.zeros(1, self_kv_heads, npu_kv_max_len, head_dim, dtype=torch.float32) for _ in range(n_dec)]
        dummy_cross_ks = [torch.zeros(1, cross_k_pack_heads, eff_k_mem, cross_k_pack_width, dtype=torch.float32) for _ in range(n_dec)]
        dummy_cross_vs = [torch.zeros(1, cross_kv_heads, eff_k_mem, head_dim, dtype=torch.float32) for _ in range(n_dec)]

        dec_in_names = (
            ["token_ids", "step_pos"]
            + [f"past_k_{i}" for i in range(n_dec)]
            + [f"past_v_{i}" for i in range(n_dec)]
            + [f"cross_k_{i}" for i in range(n_dec)]
            + [f"cross_v_{i}" for i in range(n_dec)]
        )
        mtp_out_names = [f"mtp_logits_{i}" for i in range(n_mtp_heads)]
        dec_out_names = (
            ["logits"]
            + mtp_out_names
            + [f"present_k_{i}" for i in range(n_dec)]
            + [f"present_v_{i}" for i in range(n_dec)]
            + (["text_gate_prob"] if has_text_mode_gate else [])
        )
        with torch.no_grad():
            torch.onnx.export(
                dec_wrapper,
                (dummy_toks, dummy_pos, *dummy_past_ks, *dummy_past_vs, *dummy_cross_ks, *dummy_cross_vs),
                str(dec_fp32_path),
                input_names=dec_in_names,
                output_names=dec_out_names,
                dynamic_axes=None,
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
            )

        # 3. Quantize with standard opset-17 DequantizeLinear (zero MatMulNBits contrib ops!)
        if quantize:
            _quantize_npu_int8_dequant(enc_fp32_path, enc_tmp_path)
            _quantize_npu_int8_dequant(dec_fp32_path, dec_tmp_path)
            os.replace(enc_tmp_path, enc_final_path)
            os.replace(dec_tmp_path, dec_final_path)
            quant_format = "int8_dequantize_linear"
        else:
            os.replace(enc_fp32_path, enc_final_path)
            os.replace(dec_fp32_path, dec_final_path)
    finally:
        enc_fp32_path.unlink(missing_ok=True)
        dec_fp32_path.unlink(missing_ok=True)
        enc_tmp_path.unlink(missing_ok=True)
        dec_tmp_path.unlink(missing_ok=True)

    enc_bytes = enc_final_path.stat().st_size
    dec_bytes = dec_final_path.stat().st_size
    return {
        "target": "npu",
        "encoder_file": f"npu/{enc_final_path.name}",
        "decoder_file": f"npu/{dec_final_path.name}",
        "encoder_bytes": enc_bytes,
        "decoder_bytes": dec_bytes,
        "total_bytes": enc_bytes + dec_bytes,
        "d_model": int(cfg.d_model),
        "n_heads": n_heads,
        "n_kv_heads": int(self_kv_heads),
        "self_kv_heads": int(self_kv_heads),
        "cross_kv_heads": int(cross_kv_heads),
        "cross_k_pack_heads": int(cross_k_pack_heads),
        "cross_k_pack_width": int(cross_k_pack_width),
        "use_yoco_cla": bool(getattr(cfg, "use_yoco_cla", False)),
        "use_diff_cross_attn": bool(getattr(cfg, "use_diff_cross_attn", False)),
        "use_coordkey_ca": bool(getattr(cfg, "use_coordkey_ca", False)),
        "use_chained_mtp": bool(getattr(cfg, "use_chained_mtp", False)),
        "head_dim": head_dim,
        "n_dec_layers": n_dec,
        "mtp_k": mtp_k,
        "static_hw": [h_st, w_st],
        "static_k_mem": eff_k_mem,
        "static_dec_t": int(npu_dec_t),
        "kv_max_len": int(npu_kv_max_len),
        "kv_mode": "static_ring_buffer",
        "quant_format": quant_format,
        "has_text_mode_gate": has_text_mode_gate,
        "has_text_span_decoder": False,
        "has_sys_count_head": has_sys_count_head,
    }


def parse_hw(spec: str) -> Tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid HW spec '{spec}' (expected HxW, e.g. 1280x960)")
    return int(parts[0]), int(parts[1])


def parse_targets(spec: str) -> List[str]:
    raw = spec.strip().lower()
    if raw == "all":
        return list(VALID_TARGETS)
    out: List[str] = []
    for item in raw.split(","):
        t = item.strip()
        if not t:
            continue
        if t not in VALID_TARGETS:
            raise ValueError(f"Unknown target '{t}' (valid: {', '.join(VALID_TARGETS)}, all)")
        if t not in out:
            out.append(t)
    if not out:
        raise ValueError("At least one target must be specified")
    return out


def _write_json_atomic(path: Path, payload: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def export_all_targets(
    model: uni_omr_v2.UniOMRv2Net,
    cfg: uni_omr_v2.UniOMRv2Config,
    out_dir: Path,
    targets: Sequence[str] = VALID_TARGETS,
    opset: int = 17,
    quantize: bool = True,
    attn_chunk_q: int = 256,
    block_size: int = 32,
    is_symmetric: bool = False,
    fp16: bool = False,
    cpu_quant: str = "int8_dynamic",
    npu_hw: Tuple[int, int] = (1280, 960),
    npu_k_mem: int = 2048,
    npu_kv_max_len: int = 2048,
    npu_dec_t: int = 1,
    dummy_hw: Tuple[int, int] = (128, 128),
    ckpt_vocab: Optional[List[str]] = None,
    webgpu_chunked_sdpa_q: int = 256,
    export_sys_count_head: bool = True,
    exclude_encoder_conv_from_int8: bool = False,
) -> Dict[str, Any]:
    _assert_no_unsupported_iter15_flags(cfg, model=model)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    target_entries: Dict[str, Any] = {}
    for target in targets:
        t0 = time.perf_counter()
        if target == "webgpu":
            wg_chunk_q = int(webgpu_chunked_sdpa_q)
            use_wg_chunked = wg_chunk_q > 0
            entry = _export_dynamic_target(
                model,
                cfg,
                out_dir / "webgpu",
                target_name="webgpu",
                opset=opset,
                use_chunked_sdpa=use_wg_chunked,
                attn_chunk_q=wg_chunk_q if use_wg_chunked else attn_chunk_q,
                quantize=quantize,
                quant_mode="fp16" if fp16 else "int4",
                block_size=block_size,
                is_symmetric=is_symmetric,
                dummy_hw=dummy_hw,
                export_sys_count_head=export_sys_count_head,
                exclude_encoder_conv_from_int8=exclude_encoder_conv_from_int8,
            )
        elif target == "npu":
            entry = _export_npu_target(
                model,
                cfg,
                out_dir / "npu",
                opset=opset,
                npu_hw=npu_hw,
                npu_k_mem=npu_k_mem,
                npu_kv_max_len=npu_kv_max_len,
                npu_dec_t=npu_dec_t,
                quantize=quantize,
                export_sys_count_head=export_sys_count_head,
            )
        elif target == "cpu":
            entry = _export_dynamic_target(
                model,
                cfg,
                out_dir / "cpu",
                target_name="cpu",
                opset=opset,
                use_chunked_sdpa=True,
                attn_chunk_q=attn_chunk_q,
                quantize=quantize,
                quant_mode=cpu_quant,
                block_size=block_size,
                is_symmetric=is_symmetric,
                dummy_hw=dummy_hw,
                export_sys_count_head=export_sys_count_head,
                exclude_encoder_conv_from_int8=exclude_encoder_conv_from_int8,
            )
        else:
            raise ValueError(f"Unsupported target: {target}")
        dt = time.perf_counter() - t0
        print(
            f"[export-v2] target={target} quant={entry['quant_format']} "
            f"enc={entry['encoder_bytes'] / (1024 * 1024):.2f}MB "
            f"dec={entry['decoder_bytes'] / (1024 * 1024):.2f}MB ({dt:.1f}s)",
            flush=True,
        )
        target_entries[target] = entry

    text_decoder_exported = False
    vocab_meta = build_vocab_json_v2(
        cfg,
        ckpt_vocab=ckpt_vocab,
        text_decoder_exported=text_decoder_exported,
    )
    vocab_path = out_dir / "vocab.json"
    _write_json_atomic(vocab_path, vocab_meta)

    has_sys_count_head = bool(export_sys_count_head) and (getattr(model, "sys_count_head", None) is not None)
    cross_k_pack_heads, cross_k_pack_width = _cross_k_pack_dims(cfg)
    manifest: Dict[str, Any] = {
        "schema_version": 2,
        "arch": "uni_omr_v2",
        "opset": int(opset),
        "vocab_file": "vocab.json",
        "model": {
            "d_model": int(cfg.d_model),
            "n_heads": int(cfg.n_heads),
            "n_kv_heads": int(_yoco_self_kv_heads(cfg)),
            "self_kv_heads": int(_yoco_self_kv_heads(cfg)),
            "cross_kv_heads": int(_yoco_cross_kv_heads(cfg)),
            "cross_k_pack_heads": int(cross_k_pack_heads),
            "cross_k_pack_width": int(cross_k_pack_width),
            "use_yoco_cla": bool(getattr(cfg, "use_yoco_cla", False)),
            "use_diff_cross_attn": bool(getattr(cfg, "use_diff_cross_attn", False)),
            "use_coordkey_ca": bool(getattr(cfg, "use_coordkey_ca", False)),
            "use_chained_mtp": bool(getattr(cfg, "use_chained_mtp", False)),
            "head_dim": int(cfg.d_model) // int(cfg.n_heads),
            "n_axial_layers": int(cfg.n_axial_layers),
            "n_global_layers": int(cfg.n_global_layers),
            "n_dec_layers": int(cfg.n_dec_layers),
            "vocab_size": int(cfg.vocab_size),
            "bekern_full": bool(getattr(cfg, "bekern_full", False)),
            "has_text_mode_gate": bool(getattr(cfg, "bekern_full", False))
            and (getattr(model, "text_mode_gate", None) is not None),
            "has_text_span_decoder": bool(text_decoder_exported),
            "has_sys_count_head": has_sys_count_head,
            "mode_gate_conf_thresh": float(getattr(cfg, "mode_gate_conf_thresh", 0.75)),
            "music_vocab_end": int(cfg.resolved_music_vocab_end()),
            "text_vocab_size": int(getattr(cfg, "text_vocab_size", 0))
            if bool(getattr(cfg, "bekern_full", False))
            else 0,
            "mtp_k": int(cfg.mtp_k),
            "max_mem_tokens": int(cfg.max_mem_tokens),
            "aniso_patch_merger": bool(getattr(cfg, "aniso_patch_merger", False)),
        },
        "targets": target_entries,
    }
    manifest_path = out_dir / "manifest.json"
    _write_json_atomic(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export UniOMR v2 to WebGPU, NPU, and CPU ONNX targets.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Path to UniOMRv2Net checkpoint (.pt).")
    parser.add_argument("--preset", choices=("small_45m", "edge85m"), default="small_45m")
    parser.add_argument("--tiny-test", action="store_true", help="Export tiny UniOMRv2Net for fast CPU verification.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--targets", type=str, default="all", help="Comma-separated targets: webgpu,npu,cpu or all.")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-quantize", action="store_true", help="Export pure FP32 models (for parity testing).")
    parser.add_argument("--attn-chunk-q", type=int, default=256, help="Q-chunk size for CPU/WASM tiled SDPA.")
    parser.add_argument(
        "--webgpu-chunked-sdpa-q",
        type=int,
        default=256,
        help="Q-chunk size for WebGPU tiled SDPA (default 256 for full maxDim=1536; 0 disables chunked SDPA).",
    )
    parser.add_argument(
        "--export-sys-count-head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Emit scalar sys_count_pred from UniOMRv2EncoderONNX when model.sys_count_head exists (default: True).",
    )
    parser.add_argument(
        "--exclude-encoder-conv-from-int8",
        action="store_true",
        help="Exclude encoder Conv ops from INT8 quantization (CPU QUInt8 / WebGPU Conv INT8) to preserve thin-glyph acuity.",
    )
    parser.add_argument("--nbits-block-size", type=int, default=32, help="Block size for WebGPU INT4 MatMulNBits.")
    parser.add_argument("--nbits-symmetric", action="store_true")
    parser.add_argument("--fp16", action="store_true", help="Use FP16 mixed precision (with FP32 norms/softmax) for WebGPU.")
    parser.add_argument("--cpu-quant", choices=("int8_dynamic", "int4", "fp32"), default="int8_dynamic")
    parser.add_argument("--npu-hw", type=str, default="1280x960", help="Static HxW bucket for NPU encoder.")
    parser.add_argument("--npu-k-mem", type=int, default=2048, help="Static memory token count for NPU encoder.")
    parser.add_argument("--npu-kv-max-len", type=int, default=2048, help="Static KV ring-buffer length for NPU decoder.")
    parser.add_argument("--npu-dec-t", type=int, default=1, help="Static decode step length T for NPU decoder (1 or 4).")
    args = parser.parse_args()

    targets = parse_targets(args.targets)
    npu_hw = parse_hw(args.npu_hw)
    model, cfg, meta = load_v2_model(
        ckpt_path=args.ckpt,
        preset=args.preset,
        tiny_test=args.tiny_test,
        keep_sys_count_head=args.export_sys_count_head,
    )
    print(
        f"[export-v2] source={meta['source']} d_model={cfg.d_model} "
        f"heads={cfg.n_heads}Q/{cfg.n_kv_heads}KV dec={cfg.n_dec_layers} "
        f"mtp_k={cfg.mtp_k} targets={targets}",
        flush=True,
    )
    export_all_targets(
        model=model,
        cfg=cfg,
        out_dir=args.out_dir,
        targets=targets,
        opset=args.opset,
        quantize=(not args.no_quantize),
        attn_chunk_q=args.attn_chunk_q,
        block_size=args.nbits_block_size,
        is_symmetric=args.nbits_symmetric,
        fp16=args.fp16,
        cpu_quant=args.cpu_quant,
        npu_hw=npu_hw,
        npu_k_mem=args.npu_k_mem,
        npu_kv_max_len=args.npu_kv_max_len,
        npu_dec_t=args.npu_dec_t,
        ckpt_vocab=meta.get("vocab"),
        webgpu_chunked_sdpa_q=args.webgpu_chunked_sdpa_q,
        export_sys_count_head=args.export_sys_count_head,
        exclude_encoder_conv_from_int8=args.exclude_encoder_conv_from_int8,
    )


if __name__ == "__main__":
    main()

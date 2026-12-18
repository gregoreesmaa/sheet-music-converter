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
from tag_insert_editor import export_tag_insert_editor_onnx  # noqa: E402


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


def _sys_count_head_onnx(
    head: nn.Module,
    memory: torch.Tensor,
    enc_valid_len: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Opset-17 ONNX-safe mirror of ``uni_omr_v2.SysCountHead.forward``.

    Args: ``(1, L, D)`` -> returns ``(1,)`` positive predicted system count.
    When ``enc_valid_len`` is provided (static NPU), applies ``-1e4`` masking
    strictly to ``max_pool`` while ``mean_pool`` uses zero-masking and exact
    valid-length division.
    """
    if enc_valid_len is not None:
        l_len = memory.shape[1]
        idx = torch.arange(l_len, device=memory.device, dtype=torch.int64).view(1, l_len, 1)
        valid_len_i64 = enc_valid_len.to(torch.int64).view(1, 1, 1)
        valid_mask = (idx < valid_len_i64).to(memory.dtype)
        denom = enc_valid_len.to(memory.dtype).clamp(min=1.0).view(1, 1)
        mean_pool = (memory * valid_mask).sum(dim=1) / denom
        masked_neg_mem = memory + (1.0 - valid_mask) * (-1e4)
        max_pool = masked_neg_mem.amax(dim=1)
    else:
        mean_pool = memory.mean(dim=1)
        max_pool = memory.amax(dim=1)
    pooled = torch.cat([mean_pool, max_pool], dim=-1)
    norm_layer = head.net[0]
    lin1 = head.net[1]
    lin2 = head.net[3]
    h = _rms_norm_onnx(pooled, norm_layer.weight, norm_layer.eps)
    h = F.silu(lin1(h))
    return F.softplus(lin2(h).squeeze(-1))


PROSE_LAYOUT_OUTPUT_NAMES: Tuple[str, str, str] = (
    "prose_heatmap",
    "prose_boxes_norm",
    "prose_orient_logits",
)


def _prose_layout_head_meta(enabled: bool) -> Dict[str, Any]:
    """Manifest metadata describing exported ``ProseLayoutHead`` outputs & classes."""
    if not enabled:
        return {
            "prose_layout_head": False,
            "prose_layout_outputs": [],
            "prose_layout_classes": [],
            "prose_layout_orientations": [],
        }
    from prose_layout_head import ORIENTATION_CLASSES, PROSE_CLASSES

    return {
        "prose_layout_head": True,
        "prose_layout_outputs": list(PROSE_LAYOUT_OUTPUT_NAMES),
        "prose_layout_classes": list(PROSE_CLASSES),
        "prose_layout_orientations": [int(o) for o in ORIENTATION_CLASSES],
    }


def _prose_layout_head_onnx(
    head: nn.Module,
    p3: torch.Tensor,
    static_hw: Optional[Tuple[int, int]] = None,
    content_hw_px: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opset-17/19 ONNX-safe mirror of ``ProseLayoutHead.forward_onnx_tuple`` (strictly <= 4D).

    Avoids TorchScript constant-baking of dynamic ``(H8, W8)`` dimensions when
    ``static_hw is None``, and applies exact ``ceil(content_hw_px / 8)`` masking
    with INT32 grid indices when ``content_hw_px`` is provided (static NPU stem).
    """
    x = p3.detach() if bool(getattr(head, "detach_input", True)) else p3
    device = x.device
    dtype = x.dtype

    feat = head.stem(x)
    feat = head.block1(feat)
    feat = head.block2(feat)
    feat = head.block3(feat)
    block4 = getattr(head, "block4", None)
    if block4 is not None:
        feat = block4(feat)

    hm_tower = getattr(head, "hm_tower", None)
    reg_tower = getattr(head, "reg_tower", None)
    hm_feat = hm_tower(feat) if hm_tower is not None else feat
    reg_feat = reg_tower(feat) if reg_tower is not None else feat

    raw_heatmap = head.heatmap_head(hm_feat)  # [1, 11, H8, W8]
    if hm_tower is not None or block4 is not None:
        raw_ltrb = torch.exp(head.box_head(reg_feat).float().clamp(-4.0, 4.5)) * 8.0  # [1, 4, H8, W8]
    else:
        raw_ltrb = F.softplus(head.box_head(reg_feat).float()) * 8.0  # [1, 4, H8, W8]
    orient_logits = head.orient_head(reg_feat).permute(0, 2, 3, 1).contiguous()  # [1, H8, W8, 3]

    if static_hw is not None:
        h8 = int(static_hw[0]) // 8
        w8 = int(static_hw[1]) // 8
        cx_px = (torch.arange(w8, device=device, dtype=torch.float32).view(1, 1, w8) + 0.5) * 8.0
        cy_px = (torch.arange(h8, device=device, dtype=torch.float32).view(1, h8, 1) + 0.5) * 8.0
        if content_hw_px is not None:
            content_hw = content_hw_px.to(device=device, dtype=torch.float32)
            h_content_px = content_hw[:, 0].clamp(min=1.0)
            w_content_px = content_hw[:, 1].clamp(min=1.0)
            h_denom = h_content_px.view(1, 1, 1)
            w_denom = w_content_px.view(1, 1, 1)
            h_valid = (
                torch.ceil(h_content_px / 8.0)
                .clamp(min=1.0, max=float(h8))
                .to(torch.int32)
                .view(1, 1, 1, 1)
            )
            w_valid = (
                torch.ceil(w_content_px / 8.0)
                .clamp(min=1.0, max=float(w8))
                .to(torch.int32)
                .view(1, 1, 1, 1)
            )
            y_idx = torch.arange(h8, device=device, dtype=torch.int32).view(1, 1, h8, 1)
            x_idx = torch.arange(w8, device=device, dtype=torch.int32).view(1, 1, 1, w8)
            valid_f: Optional[torch.Tensor] = ((y_idx < h_valid) & (x_idx < w_valid)).to(torch.float32)
        else:
            h_denom = torch.tensor(float(max(1, h8 * 8)), device=device, dtype=torch.float32).view(1, 1, 1)
            w_denom = torch.tensor(float(max(1, w8 * 8)), device=device, dtype=torch.float32).view(1, 1, 1)
            valid_f = None
    else:
        p3_shape = torch._shape_as_tensor(x)
        h8_dyn = x.shape[2]
        w8_dyn = x.shape[3]
        cx_px = (torch.arange(w8_dyn, device=device, dtype=torch.float32).view(1, 1, -1) + 0.5) * 8.0
        cy_px = (torch.arange(h8_dyn, device=device, dtype=torch.float32).view(1, -1, 1) + 0.5) * 8.0
        if content_hw_px is not None:
            content_hw = content_hw_px.to(device=device, dtype=torch.float32)
            h_content_px = content_hw[:, 0].clamp(min=1.0)
            w_content_px = content_hw[:, 1].clamp(min=1.0)
            h_denom = h_content_px.view(1, 1, 1)
            w_denom = w_content_px.view(1, 1, 1)
            h8_f = p3_shape[2].to(torch.float32)
            w8_f = p3_shape[3].to(torch.float32)
            h_valid = (
                torch.minimum(torch.ceil(h_content_px / 8.0).clamp(min=1.0), h8_f)
                .to(torch.int64)
                .view(1, 1, 1, 1)
            )
            w_valid = (
                torch.minimum(torch.ceil(w_content_px / 8.0).clamp(min=1.0), w8_f)
                .to(torch.int64)
                .view(1, 1, 1, 1)
            )
            y_idx = torch.arange(h8_dyn, device=device, dtype=torch.int64).view(1, 1, -1, 1)
            x_idx = torch.arange(w8_dyn, device=device, dtype=torch.int64).view(1, 1, 1, -1)
            valid_f = ((y_idx < h_valid) & (x_idx < w_valid)).to(torch.float32)
        else:
            h_denom = (p3_shape[2].to(torch.float32) * 8.0).clamp(min=1.0).view(1, 1, 1)
            w_denom = (p3_shape[3].to(torch.float32) * 8.0).clamp(min=1.0).view(1, 1, 1)
            valid_f = None

    x0 = ((cx_px - raw_ltrb[:, 0, :, :]) / w_denom).clamp(0.0, 1.0)
    y0 = ((cy_px - raw_ltrb[:, 1, :, :]) / h_denom).clamp(0.0, 1.0)
    x1 = ((cx_px + raw_ltrb[:, 2, :, :]) / w_denom).clamp(0.0, 1.0)
    y1 = ((cy_px + raw_ltrb[:, 3, :, :]) / h_denom).clamp(0.0, 1.0)
    boxes_norm = torch.stack((x0, y0, x1, y1), dim=-1).to(dtype=dtype)  # [1, H8, W8, 4]

    if valid_f is not None:
        vf_hm = valid_f.to(raw_heatmap.dtype)
        heatmap = raw_heatmap * vf_hm + (1.0 - vf_hm) * (-1e4)
        boxes_norm = boxes_norm * valid_f.squeeze(1).unsqueeze(-1).to(boxes_norm.dtype)
    else:
        heatmap = raw_heatmap

    return heatmap, boxes_norm, orient_logits


def _system_ribbon_head_onnx(
    head: nn.Module,
    p3: torch.Tensor,
    static_hw: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Dynamic/static opset-17 ONNX mirror of ``SystemRibbonHead.forward`` (rank <= 4)."""
    x = p3.detach() if bool(getattr(head, "detach_input", True)) else p3
    device = x.device
    dtype = x.dtype

    feat = head.stem(x)
    feat = head.dw_block(feat)
    feat = head.strip_block(feat)

    slot_logits = head.slot_attn(feat)  # (1, S, H3, W3)
    attn = F.softmax(slot_logits.flatten(2).float(), dim=-1)  # (1, S, H3*W3)
    feat_flat = feat.flatten(2).transpose(1, 2).float()
    slot_feat = torch.bmm(attn, feat_flat) + head.slot_pos_emb.float()

    if static_hw is not None:
        h3 = int(static_hw[0]) // 8
        w3 = int(static_hw[1]) // 8
        h_px: Any = float(max(1, h3 * 8))
        w_px: Any = float(max(1, w3 * 8))
        cy_px = (torch.arange(h3, device=device, dtype=torch.float32).view(1, h3, 1) + 0.5) * 8.0
        cx_px = (torch.arange(w3, device=device, dtype=torch.float32).view(1, 1, w3) + 0.5) * 8.0
    else:
        p3_shape = torch._shape_as_tensor(x)
        h3_dyn = x.shape[2]
        w3_dyn = x.shape[3]
        h_px = (p3_shape[2].to(torch.float32) * 8.0).clamp(min=1.0).view(1, 1, 1)
        w_px = (p3_shape[3].to(torch.float32) * 8.0).clamp(min=1.0).view(1, 1, 1)
        cy_px = (torch.arange(h3_dyn, device=device, dtype=torch.float32).view(1, -1, 1) + 0.5) * 8.0
        cx_px = (torch.arange(w3_dyn, device=device, dtype=torch.float32).view(1, 1, -1) + 0.5) * 8.0

    zeros_spatial = feat[:, :1, :, :].squeeze(1).float() * 0.0
    y_grid = ((cy_px / h_px).clamp(0.0, 1.0) + zeros_spatial).reshape(1, 1, -1)
    x_grid = ((cx_px / w_px).clamp(0.0, 1.0) + zeros_spatial).reshape(1, 1, -1)

    y_mean = (attn * y_grid).sum(dim=-1)
    y_var = (attn * (y_grid - y_mean.unsqueeze(-1)).pow(2)).sum(dim=-1)
    y_std = torch.sqrt(y_var + 1e-6)

    w_L = torch.sigmoid((1.0 / 3.0 - x_grid) * 12.0)
    w_R = torch.sigmoid((x_grid - 2.0 / 3.0) * 12.0)
    w_M = (1.0 - w_L - w_R).clamp(min=0.0)

    aw_L = attn * w_L
    aw_M = attn * w_M
    aw_R = attn * w_R
    y_L_soft = ((aw_L * y_grid).sum(dim=-1) + 1e-4 * y_mean) / (aw_L.sum(dim=-1) + 1e-4)
    y_M_soft = ((aw_M * y_grid).sum(dim=-1) + 1e-4 * y_mean) / (aw_M.sum(dim=-1) + 1e-4)
    y_R_soft = ((aw_R * y_grid).sum(dim=-1) + 1e-4 * y_mean) / (aw_R.sum(dim=-1) + 1e-4)

    moments = torch.stack((y_L_soft, y_M_soft, y_R_soft, y_std), dim=-1)
    slot_in = torch.cat((slot_feat, moments), dim=-1).to(dtype=dtype)

    raw = head.head_mlp(slot_in).float()
    y_L = torch.sigmoid(raw[..., 0])
    y_R = torch.sigmoid(raw[..., 1])
    curve_mid = 0.25 * torch.tanh(raw[..., 2])
    half_h = 0.04 * torch.exp(raw[..., 3].clamp(-3.0, 2.5))
    active_logit = raw[..., 4]
    mode_a_flag = raw[..., 5]
    return torch.stack((y_L, y_R, curve_mid, half_h, active_logit, mode_a_flag), dim=-1).to(dtype=dtype)


def _upgear_p3_summary_onnx(head: nn.Module, p3: torch.Tensor) -> torch.Tensor:
    """Opset-17 ONNX-safe ``UpgearHead.encode_p3_summary`` without shape baking."""
    x = p3.detach() if bool(getattr(head, "detach_p3", True)) else p3
    feat = head.p3_proj(x)
    p3_mean = feat.mean(dim=(2, 3))
    p3_max = feat.flatten(2).amax(dim=-1)
    return torch.cat((p3_mean, p3_max), dim=-1)


def _upgear_from_summary_onnx(
    head: nn.Module,
    p3_summary: torch.Tensor,
    mem_final: torch.Tensor,
    enc_valid_len: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Opset-17 ONNX-safe ``UpgearHead.forward_from_summary`` using ``amax``."""
    dtype = mem_final.dtype
    if enc_valid_len is not None:
        l_len = mem_final.shape[1]
        idx = torch.arange(l_len, device=mem_final.device, dtype=torch.int64).view(1, l_len, 1)
        valid_len_i64 = enc_valid_len.to(torch.int64).view(1, 1, 1)
        valid_mask = (idx < valid_len_i64).to(dtype)
        denom = enc_valid_len.to(dtype).clamp(min=1.0).view(1, 1)
        mem_mean = (mem_final * valid_mask).sum(dim=1) / denom
        mem_max = (mem_final + (1.0 - valid_mask) * (-1e4)).amax(dim=1)
    else:
        mem_mean = mem_final.mean(dim=1)
        mem_max = mem_final.amax(dim=1)
    mem_pool = torch.cat((mem_mean, mem_max), dim=-1)
    mem_feat = head.mem_proj(head.mem_norm(mem_pool))
    fused = torch.cat((p3_summary.to(dtype=dtype), mem_feat), dim=-1)
    raw = head.head_mlp(fused).float()
    sp_px_pred = 12.0 * torch.exp(raw[:, 0].clamp(-2.5, 2.5))
    gear_logit = raw[:, 1]
    tilt_rad = 0.25 * torch.tanh(raw[:, 2])
    music_conf = raw[:, 3]
    return torch.stack((sp_px_pred, gear_logit, tilt_rad, music_conf), dim=-1).to(dtype=dtype)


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
    cross_pad_bias: Optional[torch.Tensor] = None,
    mem_y_norm: Optional[torch.Tensor] = None,
    return_probs1: bool = False,
) -> Any:
    """One cross-attention layer matching ``GroupedQueryAttention`` inference (strictly <= 4D).

    Covers the stock GQA path, the Differential path (with or without
    CoordKey, batched 2H 4D Q-fold SDPA + SubLN tail + per-layer lambda scalar),
    and the CoordKey-only path (content+spatial concatenated Q/K). Mode-gate,
    per-head temperature, and ``QueryBoundedSpatialBias`` are applied when the
    modules carry them; all are absent (None) on earlier models.
    """
    n_kv = int(ca.n_kv_heads)  # type: ignore[attr-defined]
    n_rep = n_heads // n_kv
    use_diff = bool(getattr(ca, "use_diff_attn", False))
    use_coord = bool(getattr(ca, "use_coordkey", False))

    eff_cross_bias = cross_pad_bias
    qsb = getattr(ca, "query_spatial_bias", None)
    if qsb is not None and mem_y_norm is not None:
        q_bias = qsb(h2, mem_y_norm)
        if use_diff:
            q_bias = q_bias.repeat(1, 2, 1, 1)
        eff_cross_bias = (
            q_bias if eff_cross_bias is None else (q_bias + eff_cross_bias.to(q_bias.dtype))
        )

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
        # Strictly 4D split: (1, T, 2*n_heads, half_dim) -> even/odd slices
        q_c_4d = ca.q_proj(q_mod).reshape(1, -1, 2 * n_heads, half_dim)  # type: ignore[attr-defined]
        q1 = ca.q1_norm(q_c_4d[:, :, 0::2, :]).transpose(1, 2)  # type: ignore[attr-defined]
        q2 = ca.q2_norm(q_c_4d[:, :, 1::2, :]).transpose(1, 2)  # type: ignore[attr-defined]
        if use_coord:
            hcd = int(ca.half_coord_dim)  # type: ignore[attr-defined]
            q_s_4d = ca.q_coord_proj(q_mod).reshape(1, -1, 2 * n_heads, hcd)  # type: ignore[attr-defined]
            q_s1 = ca.q_s1_norm(q_s_4d[:, :, 0::2, :]).transpose(1, 2)  # type: ignore[attr-defined]
            q_s2 = ca.q_s2_norm(q_s_4d[:, :, 1::2, :]).transpose(1, 2)  # type: ignore[attr-defined]
            get_ck = getattr(ca, "_get_coordkey_scale", None)
            ck_scale = get_ck(q_s1.dtype) if callable(get_ck) else None
            if ck_scale is not None:
                q_s1 = q_s1 * ck_scale
                q_s2 = q_s2 * ck_scale
            q1 = torch.cat([q1, q_s1], dim=-1)
            q2 = torch.cat([q2, q_s2], dim=-1)
        ht = getattr(ca, "head_temp", None)
        if ht is not None:
            ht_f = ht.to(q1.dtype)
            q1 = q1 * ht_f
            q2 = q2 * ht_f
        # Strictly 4D Q-folded GQA against unexpanded k (1, 2*n_kv, K, kd) and v12 (1, 2*n_kv, K, hd).
        q12 = torch.cat([q1, q2], dim=1)
        v12 = v.repeat(1, 2, 1, 1)
        if return_probs1:
            attn12, probs12 = _gqa_sdpa_qfold(
                q12, k, v12, 2 * n_kv, n_rep, causal_bias=eff_cross_bias, return_probs=True
            )
            t_len = q1.shape[2]
            k_mem = k.shape[2]
            probs1 = probs12[:, :n_kv, :, :].reshape(1, n_heads, t_len, k_mem)
        else:
            attn12 = _gqa_sdpa_qfold(
                q12, k, v12, 2 * n_kv, n_rep, causal_bias=eff_cross_bias
            )
            probs1 = None
        attn1, attn2 = attn12.chunk(2, dim=1)
        lam = ca._compute_lambda(q1.dtype)  # type: ignore[attr-defined]
        lam_init = float(ca.lambda_init)  # type: ignore[attr-defined]
        out = ca.subln(attn1 - lam * attn2) * (1.0 - lam_init)  # type: ignore[attr-defined]
        proj_out = ca.o_proj(out.transpose(1, 2).reshape(1, -1, ca.d_model))  # type: ignore[attr-defined]
        return (proj_out, probs1) if return_probs1 else proj_out

    q = ca.q_norm(ca.q_proj(q_mod).reshape(1, -1, n_heads, head_dim)).transpose(1, 2)  # type: ignore[attr-defined]
    if use_coord:
        q_s = ca.q_coord_norm(  # type: ignore[attr-defined]
            ca.q_coord_proj(q_mod).reshape(1, -1, n_heads, int(ca.coord_dim))  # type: ignore[attr-defined]
        ).transpose(1, 2)
        get_ck = getattr(ca, "_get_coordkey_scale", None)
        ck_scale = get_ck(q_s.dtype) if callable(get_ck) else None
        if ck_scale is not None:
            q_s = q_s * ck_scale
        q = torch.cat([q, q_s], dim=-1)
    ht = getattr(ca, "head_temp", None)
    if ht is not None:
        q = q * ht.to(q.dtype)
    if return_probs1:
        out, probs = _gqa_sdpa_qfold(q, k, v, n_kv, n_rep, causal_bias=eff_cross_bias, return_probs=True)
        probs1 = probs.reshape(1, n_heads, q.shape[2], k.shape[2])
        return ca.o_proj(out.transpose(1, 2).reshape(1, -1, ca.d_model)), probs1  # type: ignore[attr-defined]
    out = _gqa_sdpa_qfold(q, k, v, n_kv, n_rep, causal_bias=eff_cross_bias)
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
    return_probs: bool = False,
) -> Any:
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
        out = torch.matmul(attn, v)
        return (out, attn) if return_probs else out

    q_fold = q.reshape(1, n_kv_heads, n_rep * t_len, hd)
    scores = torch.matmul(q_fold, k.transpose(-2, -1)) * scale
    if causal_bias is not None:
        # Per-head (1, n_kv_heads * n_rep, t_len, Lk) bias folds cleanly across dim=1/2;
        # shared (1, 1, t_len, Lk) causal masks replicate across n_rep; (1, 1, 1, Lk) broadcasts.
        if int(causal_bias.shape[1]) == n_kv_heads * n_rep:
            bias_fold = causal_bias.reshape(1, n_kv_heads, n_rep * t_len, causal_bias.shape[3])
            scores = scores + bias_fold
        elif causal_bias.shape[2] == t_len and causal_bias.shape[2] != 1:
            bias_rep = torch.cat([causal_bias] * n_rep, dim=2)
            scores = scores + bias_rep
        else:
            scores = scores + causal_bias
    attn = F.softmax(scores, dim=-1)
    out_fold = torch.matmul(attn, v)  # (1, n_kv_heads, n_rep * T, v_hd)
    out = out_fold.reshape(1, n_kv_heads * n_rep, t_len, v_hd)
    return (out, attn) if return_probs else out


def _static_chunked_sdpa_onnx(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    chunk_q: int = 256,
    key_pad_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Python-unrolled Q-chunked SDPA for static-shape graphs (zero ONNX Loop ops)."""
    lq = int(q.shape[2])
    d = int(q.shape[3])
    scale = 1.0 / math.sqrt(float(d))
    k_t = k.transpose(-2, -1)
    chunks: List[torch.Tensor] = []
    for i in range(0, lq, chunk_q):
        end = min(lq, i + chunk_q)
        q_chunk = q[:, :, i:end, :]
        scores = torch.matmul(q_chunk, k_t) * scale
        if key_pad_bias is not None:
            scores = scores + key_pad_bias
        probs = F.softmax(scores, dim=-1)
        chunks.append(torch.matmul(probs, v))
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)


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
        export_prose_head: Optional[bool] = None,
        export_upgear_head: Optional[bool] = None,
        export_system_ribbon_head: Optional[bool] = None,
    ) -> None:
        super().__init__()
        _assert_no_unsupported_iter15_flags(model.cfg, model=model)
        self.cfg = model.cfg
        self.use_chunked_sdpa = bool(use_chunked_sdpa)
        self.attn_chunk_q = int(attn_chunk_q)
        self.static_hw = static_hw
        self.static_k_mem = static_k_mem
        self.deepstack_bank_map = tuple(
            getattr(model, "deepstack_bank_map", None)
            or getattr(model.cfg, "deepstack_bank_map", ())
            or ()
        )
        raw_sys_count_head = getattr(model, "sys_count_head", None)
        want_sys_count = (raw_sys_count_head is not None) if export_sys_count_head is None else (
            bool(export_sys_count_head) and (raw_sys_count_head is not None)
        )
        self.sys_count_head: Optional[nn.Module] = raw_sys_count_head if want_sys_count else None
        raw_prose_head = getattr(getattr(model, "encoder", None), "prose_layout_head", None)
        want_prose = (raw_prose_head is not None) if export_prose_head is None else (
            bool(export_prose_head) and (raw_prose_head is not None)
        )
        self.prose_layout_head: Optional[nn.Module] = raw_prose_head if want_prose else None
        raw_upgear_head = getattr(model, "upgear_head", None)
        want_upgear = (raw_upgear_head is not None) if export_upgear_head is None else (
            bool(export_upgear_head) and (raw_upgear_head is not None)
        )
        self.upgear_head: Optional[nn.Module] = raw_upgear_head if want_upgear else None
        raw_ribbon_head = getattr(model, "system_ribbon_head", None)
        want_ribbon = (raw_ribbon_head is not None) if export_system_ribbon_head is None else (
            bool(export_system_ribbon_head) and (raw_ribbon_head is not None)
        )
        self.system_ribbon_head: Optional[nn.Module] = raw_ribbon_head if want_ribbon else None
        self.use_query_spatial_bias: bool = bool(getattr(model.cfg, "use_query_spatial_bias", False))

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
        self.scale_id_emb: Optional[nn.Module] = getattr(enc, "scale_id_emb", None) or getattr(
            model, "scale_id_emb", None
        )
        self.scale_id_coord_emb: Optional[nn.Module] = getattr(enc, "scale_id_coord_emb", None) or getattr(
            model, "scale_id_coord_emb", None
        )
        self.has_scale_id: bool = (self.scale_id_emb is not None) or (self.scale_id_coord_emb is not None)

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

    def _backbone_onnx(
        self,
        images: torch.Tensor,
        return_p3: bool = False,
        return_p2: bool = False,
    ) -> Any:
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
        out = self.bb_out_norm(self.bb_proj(p4))
        if return_p3 and return_p2:
            return out, p3, p2
        if return_p3:
            return out, p3
        if return_p2:
            return out, p2
        return out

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
        sa_ht = getattr(sa, "head_temp", None)
        if sa_ht is not None:
            q = q * sa_ht.to(q.dtype)
        if use_chunked:
            if self.static_hw is not None:
                out = _static_chunked_sdpa_onnx(q, k, v, self.attn_chunk_q)
            else:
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

    def _patch_merger_4d_onnx(self, x: torch.Tensor, h_m: Any, w_m: Any, p2: Optional[torch.Tensor] = None) -> torch.Tensor:
        """4D PatchMerger2x2 or PatchMerger1x2 for B=1 (zero 6D permute, Safari-safe even/odd RMSNorm)."""
        pm = self.patch_merger
        if self.aniso_patch_merger:
            # Split even/odd columns before RMSNorm to cut FP32 Pow/ReduceMean buffer in half (<= 51.19 MiB on B4p).
            x_even = _rms_norm_onnx(x[:, :, 0::2, :], pm.norm.weight, pm.norm.eps)
            x_odd = _rms_norm_onnx(x[:, :, 1::2, :], pm.norm.weight, pm.norm.eps)
            x = torch.cat([x_even, x_odd], dim=-1)
        else:
            x = _rms_norm_onnx(x, pm.norm.weight, pm.norm.eps)
            x = x.reshape(h_m, 2, w_m, 2 * self.d_model).transpose(1, 2).reshape(1, h_m, w_m, 4 * self.d_model)
        out = pm.fc2(F.silu(pm.fc1(x)))
        p2_proj = getattr(pm, "p2_proj", None)
        if p2_proj is not None and p2 is not None:
            # Strictly 4D p2_subpatch_pack lowering (zero 5D reshape, zero FP32 AveragePool).
            p2_h = 0.25 * (
                (p2[:, :, :, 0::4] + p2[:, :, :, 1::4])
                + (p2[:, :, :, 2::4] + p2[:, :, :, 3::4])
            )
            p2_packed = torch.cat([p2_h[:, :, 0::2, :], p2_h[:, :, 1::2, :]], dim=1).permute(0, 2, 3, 1)
            p2_norm = getattr(pm, "p2_norm", None)
            if p2_norm is not None:
                p2_packed = _rms_norm_onnx(p2_packed, p2_norm.weight, p2_norm.eps)
            out = out + p2_proj(p2_packed)
        return out

    def _compute_ink_and_paper_gate_f32(
        self,
        images: torch.Tensor,
        content_hw_px: Optional[torch.Tensor] = None,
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

        in_content_px: Optional[torch.Tensor] = None
        luma_for_p90 = luma
        if content_hw_px is not None:
            chw_i64 = content_hw_px.to(device=images.device, dtype=torch.int64).reshape(-1, 2)
            h_img_i64 = torch._shape_as_tensor(images)[2].to(torch.int64)
            w_img_i64 = torch._shape_as_tensor(images)[3].to(torch.int64)
            h_c_px = torch.minimum(torch.clamp(chw_i64[0, 0], min=4), h_img_i64)
            w_c_px = torch.minimum(torch.clamp(chw_i64[0, 1], min=4), w_img_i64)
            if self.static_hw is None:
                luma_for_p90 = luma[:, :, :h_c_px, :w_c_px]
            ys_px = torch.arange(images.shape[2], device=images.device, dtype=torch.int64).view(1, 1, -1, 1)
            xs_px = torch.arange(images.shape[3], device=images.device, dtype=torch.int64).view(1, 1, 1, -1)
            in_content_px = (
                (ys_px < chw_i64[0:1, 0:1].view(1, 1, 1, 1))
                & (xs_px < chw_i64[0:1, 1:2].view(1, 1, 1, 1))
            ).to(torch.float32)

        # Per-image adaptive dark-border thresholds from 90th-percentile luma (4x downsampled).
        luma_ds = F.avg_pool2d(luma_for_p90, kernel_size=4, stride=4)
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
        if in_content_px is not None:
            bright_f = bright_f * in_content_px
        cs_y = bright_f.cumsum(dim=2)
        cs_x = bright_f.cumsum(dim=3)
        top_dark = (cs_y < 0.5).to(torch.float32)
        bot_dark = ((cs_y[:, :, -1:, :] - cs_y) < 0.5).to(torch.float32)
        left_dark = (cs_x < 0.5).to(torch.float32)
        right_dark = ((cs_x[:, :, :, -1:] - cs_x) < 0.5).to(torch.float32)
        edge_dark_f = (top_dark + bot_dark + left_dark + right_dark).clamp(0.0, 1.0)
        border_px = edge_dark_f * (luma < dark_thr).to(torch.float32)
        if in_content_px is not None:
            border_px = border_px * in_content_px

        border_dilated_px = F.max_pool2d(
            F.max_pool2d(border_px, kernel_size=(1, 13), stride=1, padding=(0, 6)),
            kernel_size=(13, 1),
            stride=1,
            padding=(6, 0),
        )
        paper_px = (1.0 - border_dilated_px).clamp(0.0, 1.0)
        if in_content_px is not None:
            paper_px = paper_px * in_content_px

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
        w_max = getattr(self.router, "ink_max_weight", 0.5)
        if isinstance(w_max, torch.Tensor):
            w_max = w_max.to(ink_max.dtype)
        else:
            w_max = float(max(0.0, min(1.0, w_max)))
        local_ink_grid = w_max * ink_max + (1.0 - w_max) * ink_avg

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
        content_hw_px: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Pure float32 InkTokenRouterV2 forward (dynamic or static k_mem)."""
        r = self.router
        saliency_logits = r.saliency_net(merged_2d)
        vrfm_alpha_val = (
            float(r.effective_vrfm_band_alpha())
            if hasattr(r, "effective_vrfm_band_alpha")
            else float(r.vrfm_band_alpha)
        )
        if vrfm_alpha_val > 0.0 and merged_2d.shape[2] >= 3:
            row_mean = saliency_logits.mean(dim=3, keepdim=True)
            row_smooth = F.avg_pool2d(
                row_mean,
                kernel_size=(3, 1),
                stride=1,
                padding=(1, 0),
                count_include_pad=False,
            )
            alpha_t = r.vrfm_band_alpha
            if isinstance(alpha_t, torch.Tensor):
                alpha_t = alpha_t.to(saliency_logits.dtype)
            saliency_logits = saliency_logits + alpha_t * row_smooth
        r_log_tau = getattr(r, "router_log_tau", None)
        r_thresh_bias = getattr(r, "router_thresh_bias", None)
        if r_log_tau is not None and r_thresh_bias is not None:
            _r_tau = torch.exp(r_log_tau.clamp(-1.386, 1.386)).to(saliency_logits.dtype)
            _r_bias = r_thresh_bias.clamp(-0.5, 0.5).to(saliency_logits.dtype)
            saliency_logits = (saliency_logits + _r_bias) / _r_tau
        saliency_prob = torch.sigmoid(saliency_logits)

        local_ink_grid, paper_gate, effective_paper_f = self._compute_ink_and_paper_gate_f32(
            images, content_hw_px=content_hw_px
        )
        saliency_prob = saliency_prob * paper_gate

        h_c_grid: Optional[torch.Tensor] = None
        w_c_grid: Optional[torch.Tensor] = None
        valid_grid_flat: Optional[torch.Tensor] = None
        if content_hw_px is not None:
            chw_i64 = content_hw_px.to(device=images.device, dtype=torch.int64).reshape(-1, 2)
            if self.static_hw is not None:
                hm_lim = torch.tensor(self.static_hw[0] // self.patch_stride_h, device=images.device, dtype=torch.int64)
                wm_lim = torch.tensor(self.static_hw[1] // self.patch_stride_w, device=images.device, dtype=torch.int64)
            else:
                assert h_m_t is not None and w_m_t is not None
                hm_lim = h_m_t.to(torch.int64)
                wm_lim = w_m_t.to(torch.int64)
            h_c_grid = torch.minimum(
                torch.clamp(
                    torch.div(chw_i64[0, 0] + self.patch_stride_h - 1, self.patch_stride_h, rounding_mode="floor"),
                    min=1,
                ),
                hm_lim,
            )
            w_c_grid = torch.minimum(
                torch.clamp(
                    torch.div(chw_i64[0, 1] + self.patch_stride_w - 1, self.patch_stride_w, rounding_mode="floor"),
                    min=1,
                ),
                wm_lim,
            )
            gy = torch.arange(merged_2d.shape[2], device=images.device, dtype=torch.int64).view(1, 1, -1, 1)
            gx = torch.arange(merged_2d.shape[3], device=images.device, dtype=torch.int64).view(1, 1, 1, -1)
            valid_grid_flat = ((gy < h_c_grid) & (gx < w_c_grid)).to(torch.float32).flatten(1)

        if r.use_ink_prior:
            # Sort-free mean + 2.5*std normalization (exact parity with uni_omr_v2.py).
            flat_f = local_ink_grid.flatten(1)
            if valid_grid_flat is not None:
                n_c = valid_grid_flat.sum(dim=-1, keepdim=True).clamp(min=1.0)
                mean_f = (flat_f * valid_grid_flat).sum(dim=-1, keepdim=True) / n_c
                var_f = (((flat_f - mean_f) * valid_grid_flat) ** 2).sum(dim=-1, keepdim=True) / n_c
            else:
                mean_f = flat_f.mean(dim=-1, keepdim=True)
                var_f = ((flat_f - mean_f) * (flat_f - mean_f)).mean(dim=-1, keepdim=True)
            std_f = torch.sqrt(var_f.clamp(min=0.0))
            denom = (mean_f + 2.5 * std_f).clamp(min=1e-4).view(1, 1, 1, 1)
            local_ink_norm = (local_ink_grid / denom).clamp(0.0, 1.0)
            score = saliency_prob + torch.sigmoid(r.ink_prior_scale) * local_ink_norm
        else:
            score = saliency_prob

        score_flat = score.flatten(1)  # (1, N)
        if valid_grid_flat is not None:
            score_flat = score_flat * valid_grid_flat + (1.0 - valid_grid_flat) * (-1e4)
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
            if h_c_grid is not None and w_c_grid is not None:
                cy = (h_c_grid.to(torch.float32) - 1.0) * 0.5
                cx = (w_c_grid.to(torch.float32) - 1.0) * 0.5
            else:
                cy = torch.tensor((h_m - 1) * 0.5, dtype=torch.float32)
                cx = torch.tensor((w_m - 1) * 0.5, dtype=torch.float32)
        else:
            assert h_m_t is not None and w_m_t is not None
            n_t = (h_c_grid * w_c_grid) if (h_c_grid is not None and w_c_grid is not None) else (h_m_t * w_m_t)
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
            if h_c_grid is not None and w_c_grid is not None:
                cy = (h_c_grid.to(torch.float32) - 1.0) * 0.5
                cx = (w_c_grid.to(torch.float32) - 1.0) * 0.5
            else:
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
        if valid_grid_flat is not None:
            bg_logits = bg_logits + (1.0 - valid_grid_flat.unsqueeze(1)) * (-1e4)
        bg_attn = F.softmax(bg_logits, dim=-1)
        pooled = torch.bmm(bg_attn, tokens_flat)
        bg_tokens = _rms_norm_onnx(
            r.bg_val_proj(pooled), r.bg_out_norm.weight, r.bg_out_norm.eps
        )

        center_coord = torch.stack([cy, cx]).view(1, 1, 2).expand(1, r.n_bg_summary, 2)
        out_tokens = torch.cat([kept_tokens, bg_tokens], dim=1)
        out_coords = torch.cat([kept_coords, center_coord], dim=1)
        return out_tokens, out_coords, kept_idx, h_c_grid, w_c_grid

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

    def forward(
        self,
        image: torch.Tensor,
        scale_id: Optional[torch.Tensor] = None,
        content_hw_px: Optional[torch.Tensor] = None,
        y_range_norm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, ...]:
        need_p2 = getattr(self.patch_merger, "p2_proj", None) is not None
        need_p3 = (
            (self.prose_layout_head is not None)
            or (self.upgear_head is not None)
            or (self.system_ribbon_head is not None)
        )
        p2_feat: Optional[torch.Tensor] = None
        p3: Optional[torch.Tensor] = None
        if need_p3:
            if need_p2:
                feat_2d, p3, p2_feat = self._backbone_onnx(image, return_p3=True, return_p2=True)
            else:
                feat_2d, p3 = self._backbone_onnx(image, return_p3=True)  # (1, D, H/8, W/8), (1, C3, H/8, W/8)
            prose_outs: List[torch.Tensor] = (
                list(_prose_layout_head_onnx(self.prose_layout_head, p3, static_hw=self.static_hw, content_hw_px=content_hw_px))
                if self.prose_layout_head is not None
                else []
            )
        else:
            if need_p2:
                feat_2d, p2_feat = self._backbone_onnx(image, return_p2=True)
            else:
                feat_2d = self._backbone_onnx(image)  # (1, D, H/8, W/8)
            prose_outs = []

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

        merged = self._patch_merger_4d_onnx(x, h_m, w_m, p2=p2_feat)  # (1, H/16, W/16, D)
        merged_2d = merged.permute(0, 3, 1, 2).contiguous()

        routed_tokens, routed_coords, kept_idx, h_c_grid, w_c_grid = self._route_v2_onnx(
            merged_2d, image, h_m_t, w_m_t, content_hw_px=content_hw_px
        )
        if h_c_grid is not None and w_c_grid is not None:
            y_denom = torch.clamp(h_c_grid.to(torch.float32) - 1.0, min=1.0)
            x_denom = torch.clamp(w_c_grid.to(torch.float32) - 1.0, min=1.0)
        if y_range_norm is not None:
            yr = y_range_norm.to(device=routed_coords.device, dtype=torch.float32).reshape(-1, 2)
            y0 = yr[:1, 0:1]
            y1 = yr[:1, 1:2]
            y_norm_page = y0 + (routed_coords[..., 0] / y_denom) * (y1 - y0)
        else:
            y_norm_page = routed_coords[..., 0] / y_denom
        x_norm_page = routed_coords[..., 1] / x_denom
        routed_coords_page = torch.stack([y_norm_page, x_norm_page], dim=-1)

        if self.scale_id_emb is not None:
            if scale_id is not None:
                sid = scale_id.to(torch.long).reshape(1)
                routed_tokens = routed_tokens + F.embedding(sid, self.scale_id_emb.weight).to(routed_tokens.dtype).view(1, 1, -1)
            else:
                routed_tokens = routed_tokens + self.scale_id_emb.weight[0].to(routed_tokens.dtype).view(1, 1, -1)
        mem_post_merger = routed_tokens

        # Shared Fourier coordinate features for CoordKey-CA (kept_idx path of
        # FourierCoordMLP, exact when n_bg_summary > 0, which all lowered
        # models satisfy). Inlined (not a coord_mlp call) because Python
        # int()/float()/max() on shape-derived ints BAKE the dummy size under
        # torchscript tracing (verified by probe); tensor denominators and
        # aten ops stay dynamic, matching the stock encoder convention.
        coord_feat: Optional[torch.Tensor] = None
        if self.use_coordkey and self.coord_mlp is not None:
            if y_range_norm is not None or content_hw_px is not None:
                y_norm = y_norm_page
                x_norm = x_norm_page
            else:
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
            if self.scale_id_coord_emb is not None:
                if scale_id is not None:
                    sid_c = scale_id.to(torch.long).reshape(1)
                    coord_feat = coord_feat + F.embedding(sid_c, self.scale_id_coord_emb.weight).to(coord_feat.dtype).view(1, 1, -1)
                else:
                    coord_feat = coord_feat + self.scale_id_coord_emb.weight[0].to(coord_feat.dtype).view(1, 1, -1)

        pos2d = self.pos2d_proj(self._sinusoidal_pos2d_onnx(routed_coords_page, 1.0, 1.0))
        cos2d, sin2d = self._rope2d_onnx(routed_coords_page, 1.0, 1.0)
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
        if prose_outs:
            extra_outs.extend(prose_outs)
        if self.upgear_head is not None and p3 is not None:
            p3_sum_ug = _upgear_p3_summary_onnx(self.upgear_head, p3)
            extra_outs.append(_upgear_from_summary_onnx(self.upgear_head, p3_sum_ug, mem_final))
        if self.system_ribbon_head is not None and p3 is not None:
            extra_outs.append(_system_ribbon_head_onnx(self.system_ribbon_head, p3, static_hw=self.static_hw))
        if self.use_query_spatial_bias:
            extra_outs.append(y_norm_page.clamp(0.0, 1.0))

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
                ds_idx = (
                    int(self.deepstack_bank_map[u])
                    if (self.deepstack_bank_map and u < len(self.deepstack_bank_map))
                    else (u if u < len(self.deepstack_fusions) else -1)
                )
                if 0 <= ds_idx < len(self.deepstack_fusions):
                    ds = self.deepstack_fusions[ds_idx]
                    layer_mem = mem_final + torch.tanh(ds.gate) * ds.proj(
                        _rms_norm_onnx(level_mems[ds_idx], ds.norm.weight, ds.norm.eps)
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
        self.use_query_spatial_bias = bool(getattr(model.cfg, "use_query_spatial_bias", False))
        self.use_xattn_branch = (
            self.use_diff_attn
            or self.use_coordkey
            or int(model.cfg.mode_gate_layers) > 0
            or bool(model.cfg.use_quantvla_head_temp)
            or self.use_query_spatial_bias
        )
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
        mem_y_norm: Optional[torch.Tensor] = None,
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
                    v_res_scale = float(getattr(sa, "v_res_scale", 1.0))
                    if v_res_scale != 1.0:
                        g = g * v_res_scale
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
                    ca, h2, cross_ks[idx], cross_vs[idx], self.n_heads, self.head_dim,
                    mem_y_norm=mem_y_norm,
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
        mem_y_norm = kv_tensors[4 * L] if self.use_query_spatial_bias else None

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
        causal_bias = (col_pos_i > row_pos_i).to(torch.float32) * (-1e4)

        if self.use_yoco:
            return self._forward_yoco(
                x, t_len, pos0, cos1d, sin1d, causal_bias,
                past_ks, past_vs, cross_ks, cross_vs,
                mem_y_norm=mem_y_norm,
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
                v_res_scale = float(getattr(sa, "v_res_scale", 1.0))
                if v_res_scale != 1.0:
                    g = g * v_res_scale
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
                    ca, h2, cross_ks[idx], cross_vs[idx], self.n_heads, self.head_dim,
                    mem_y_norm=mem_y_norm,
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


class UniOMRv2TextDecoderDynamicONNX(UniOMRv2DecoderDynamicONNX):
    """Variable-T GQA KV-cached Layer-3 UTF-8 byte text-span decoder.

    Reuses the shared ``dec_layers`` + ``dec_norm`` trunk with
    ``tok_emb_text`` and ``lm_head_text`` (no MTP heads, no ``text_mode_gate``).

    Inputs:
      - ``text_tok_id``: int64 ``(1, T)``
      - ``step_pos``: int64 ``(1,)``
      - ``past_k_0..L-1``, ``past_v_0..L-1``: float32 ``(1, self_kv_heads, past_len, head_dim)``
      - ``cross_k_0..L-1``, ``cross_v_0..L-1``: float32
      - ``mem_y_norm`` (optional, when ``use_query_spatial_bias=True``): float32 ``(1, n_mem)``
    Outputs:
      - ``text_logits``: float32 ``(1, T, text_vocab_size)``
      - ``present_k_0..L-1``, ``present_v_0..L-1``: float32 ``(1, self_kv_heads, step_pos + T, head_dim)``
    """

    def __init__(self, model: uni_omr_v2.UniOMRv2Net) -> None:
        if getattr(model, "tok_emb_text", None) is None or getattr(model, "lm_head_text", None) is None:
            raise ValueError("Model does not have tok_emb_text / lm_head_text for text_decoder export")
        super().__init__(model)
        self.tok_emb = model.tok_emb_text
        self.lm_head = model.lm_head_text
        self.mtp_heads = nn.ModuleList()
        self.use_chained_mtp = False
        self.text_mode_gate = None


def export_text_decoder_onnx(
    model: uni_omr_v2.UniOMRv2Net,
    cfg: uni_omr_v2.UniOMRv2Config,
    out_path: Path,
    *,
    opset: int = 17,
    quantize: bool = True,
    quant_mode: str = "int4",
    block_size: int = 64,
    is_symmetric: bool = True,
) -> Dict[str, Any]:
    """Export the shared-trunk Layer-3 UTF-8 byte ``text_decoder.onnx``."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text_wrapper = UniOMRv2TextDecoderDynamicONNX(model).eval()

    n_dec = int(cfg.n_dec_layers)
    n_heads = int(cfg.n_heads)
    head_dim = int(cfg.d_model) // n_heads
    self_kv_heads = _yoco_self_kv_heads(cfg)
    cross_kv_heads = _yoco_cross_kv_heads(cfg)
    cross_k_pack_heads, cross_k_pack_width = _cross_k_pack_dims(cfg)
    has_query_spatial_bias = bool(text_wrapper.use_query_spatial_bias)

    # Trace with past_len=3, step_pos=2, T=2 so seq_len, past_len, and total_len all stay dynamic.
    text_bos_id = min(256, int(text_wrapper.lm_head.out_features) - 1)
    dummy_toks = torch.full((1, 2), text_bos_id, dtype=torch.long)
    dummy_pos = torch.tensor([2], dtype=torch.long)
    dummy_past_ks = [torch.zeros(1, self_kv_heads, 3, head_dim, dtype=torch.float32) for _ in range(n_dec)]
    dummy_past_vs = [torch.zeros(1, self_kv_heads, 3, head_dim, dtype=torch.float32) for _ in range(n_dec)]
    dummy_cross_ks = [torch.zeros(1, cross_k_pack_heads, 16, cross_k_pack_width, dtype=torch.float32) for _ in range(n_dec)]
    dummy_cross_vs = [torch.zeros(1, cross_kv_heads, 16, head_dim, dtype=torch.float32) for _ in range(n_dec)]

    in_names = (
        ["text_tok_id", "step_pos"]
        + [f"past_k_{i}" for i in range(n_dec)]
        + [f"past_v_{i}" for i in range(n_dec)]
        + [f"cross_k_{i}" for i in range(n_dec)]
        + [f"cross_v_{i}" for i in range(n_dec)]
        + (["mem_y_norm"] if has_query_spatial_bias else [])
    )
    out_names = (
        ["text_logits"]
        + [f"present_k_{i}" for i in range(n_dec)]
        + [f"present_v_{i}" for i in range(n_dec)]
    )
    dyn_axes: Dict[str, Dict[int, str]] = {
        "text_tok_id": {1: "seq_len"},
        "text_logits": {1: "seq_len"},
    }
    if has_query_spatial_bias:
        dyn_axes["mem_y_norm"] = {1: "n_mem"}
    for i in range(n_dec):
        dyn_axes[f"past_k_{i}"] = {2: "past_len"}
        dyn_axes[f"past_v_{i}"] = {2: "past_len"}
        dyn_axes[f"cross_k_{i}"] = {2: "n_mem"}
        dyn_axes[f"cross_v_{i}"] = {2: "n_mem"}
        dyn_axes[f"present_k_{i}"] = {2: "total_len"}
        dyn_axes[f"present_v_{i}"] = {2: "total_len"}

    fp32_path = out_path.with_name(f".{out_path.stem}_fp32.onnx")
    tmp_path = out_path.with_name(f".{out_path.stem}.onnx.tmp")
    quant_format = "fp32"
    try:
        args_dyn: Tuple[torch.Tensor, ...] = (
            dummy_toks,
            dummy_pos,
            *dummy_past_ks,
            *dummy_past_vs,
            *dummy_cross_ks,
            *dummy_cross_vs,
            *([torch.zeros(1, 16, dtype=torch.float32)] if has_query_spatial_bias else []),
        )
        with torch.no_grad():
            torch.onnx.export(
                text_wrapper,
                args_dyn,
                str(fp32_path),
                input_names=in_names,
                output_names=out_names,
                dynamic_axes=dyn_axes,
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
            )
        if quantize:
            if quant_mode == "int4":
                _quantize_webgpu_int4(
                    fp32_path,
                    tmp_path,
                    block_size=block_size,
                    is_symmetric=is_symmetric,
                    compress_conv_int8=False,
                )
                os.replace(tmp_path, out_path)
                quant_format = f"int4_sym_b{block_size}" if is_symmetric else f"int4_matmul_nbits_b{block_size}"
            elif quant_mode == "fp16":
                if _convert_fp16_mixed(fp32_path, tmp_path):
                    os.replace(tmp_path, out_path)
                    quant_format = "fp16_mixed"
                else:
                    os.replace(fp32_path, out_path)
            elif quant_mode == "int8_dynamic":
                _quantize_cpu_dynamic_int8(fp32_path, tmp_path, op_types=("MatMul", "Gemm"))
                os.replace(tmp_path, out_path)
                quant_format = "int8_dynamic_quint8"
            else:
                os.replace(fp32_path, out_path)
        else:
            os.replace(fp32_path, out_path)
    finally:
        fp32_path.unlink(missing_ok=True)
        tmp_path.unlink(missing_ok=True)

    return {
        "file": out_path.name,
        "bytes": int(out_path.stat().st_size),
        "quant_format": quant_format,
        "text_vocab_size": int(text_wrapper.lm_head.out_features),
        "use_query_spatial_bias": has_query_spatial_bias,
    }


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
        cross_k_max: Optional[int] = None,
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
        self.use_query_spatial_bias = bool(getattr(model.cfg, "use_query_spatial_bias", False))
        self.use_xattn_branch = (
            self.use_diff_attn
            or self.use_coordkey
            or int(model.cfg.mode_gate_layers) > 0
            or bool(model.cfg.use_quantvla_head_temp)
            or self.use_query_spatial_bias
        )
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
        self.cross_k_max: Optional[int] = int(cross_k_max) if cross_k_max is not None else None
        if self.cross_k_max is not None:
            self.register_buffer(
                "cross_k_pos_idx",
                torch.arange(self.cross_k_max, dtype=torch.long).view(1, 1, 1, self.cross_k_max),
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
        cross_pad_bias: Optional[torch.Tensor] = None,
        mem_y_norm: Optional[torch.Tensor] = None,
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
                    v_res_scale = float(getattr(sa, "v_res_scale", 1.0))
                    if v_res_scale != 1.0:
                        g = g * v_res_scale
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
                    ca, h2, cross_ks[idx], cross_vs[idx], self.n_heads, self.head_dim,
                    cross_pad_bias=cross_pad_bias,
                    mem_y_norm=mem_y_norm,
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
                    _gqa_sdpa_qfold(cq, ck, cv, self.cross_kv_heads, self.n_rep_cross, causal_bias=cross_pad_bias)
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
        if self.cross_k_max is not None:
            cross_valid_len = kv_tensors[0]
            kv_list = kv_tensors[1:]
        else:
            cross_valid_len = None
            kv_list = kv_tensors
        past_ks = kv_list[0:L]
        past_vs = kv_list[L : 2 * L]
        cross_ks = kv_list[2 * L : 3 * L]
        cross_vs = kv_list[3 * L : 4 * L]
        mem_y_norm = kv_list[4 * L] if self.use_query_spatial_bias else None

        x = self.tok_emb(token_ids)  # (1, T, D)

        # 1D RoPE for positions [step_pos .. step_pos + T - 1].
        pos = step_pos.to(torch.float32).view(1, 1) + self.t_arange_f.view(1, T)  # (1, T)
        freqs = pos.unsqueeze(-1) * self.rope1d_inv_freq.view(1, 1, -1)          # (1, T, hd // 2)
        emb = torch.cat([freqs, freqs], dim=-1)                                  # (1, T, hd)
        cos1d = emb.cos().unsqueeze(1)                                           # (1, 1, T, hd)
        sin1d = emb.sin().unsqueeze(1)                                           # (1, 1, T, hd)

        # Static FP16-safe causal + valid-ring-buffer mask:
        # Allowed iff kv_pos_idx <= step_pos + t (masks future tokens AND unwritten slots >= step_pos + T).
        row_pos = pos.view(1, 1, T, 1)
        causal_bias = torch.clamp(self.kv_pos_idx - row_pos, min=0.0, max=1.0) * (-1e4)
        cross_pad_bias: Optional[torch.Tensor] = None
        if cross_valid_len is not None:
            cross_pad_bias = (
                self.cross_k_pos_idx >= cross_valid_len.to(torch.long).view(1, 1, 1, 1)
            ).to(x.dtype) * (-1e4)

        # Static ScatterElements write indices for slots [step_pos .. step_pos + T - 1].
        write_n_kv = self.self_kv_heads if self.use_yoco else self.n_kv_heads
        write_idx = (step_pos.view(1, 1, 1, 1) + self.t_arange_i).expand(
            1, write_n_kv, T, self.head_dim
        )

        if self.use_yoco:
            return self._forward_yoco_npu(
                x, T, step_pos, cos1d, sin1d, causal_bias, write_idx,
                past_ks, past_vs, cross_ks, cross_vs, cross_pad_bias=cross_pad_bias,
                mem_y_norm=mem_y_norm,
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
                v_res_scale = float(getattr(sa, "v_res_scale", 1.0))
                if v_res_scale != 1.0:
                    g = g * v_res_scale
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
                    ca, h2, cross_ks[idx], cross_vs[idx], self.n_heads, self.head_dim,
                    cross_pad_bias=cross_pad_bias,
                    mem_y_norm=mem_y_norm,
                )
            else:
                cq = _rms_norm_onnx(
                    ca.q_proj(h2).reshape(1, T, self.n_heads, self.head_dim),
                    ca.q_norm.weight,
                    ca.q_norm.eps,
                ).transpose(1, 2)
                ca_out = (
                    _gqa_sdpa_qfold(cq, cross_ks[idx], cross_vs[idx], self.n_kv_heads, self.n_rep, causal_bias=cross_pad_bias)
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
    exclude_name_substrings: Sequence[str] = ("prose_layout_head",),
) -> int:
    """Compress FP32 weight initializers of ``op_types`` to per-channel INT8 + opset-17 DequantizeLinear.

    Produces 100% standard ONNX opset-17 nodes (zero ``com.microsoft`` contrib ops)
    so every NPU compiler (WebNN, CoreML ANE, QNN, OpenVINO, XDNA) and WebGPU EP
    can ingest it cleanly. Nodes or initializers matching ``exclude_name_substrings``
    (default: ``("prose_layout_head",)``) remain unquantized in FP16/FP32.
    """
    import onnx
    from onnx import helper, numpy_helper

    op_set = set(op_types)
    exclude_tags = tuple(s.lower() for s in exclude_name_substrings if s)
    init_map = {init.name: idx for idx, init in enumerate(model_proto.graph.initializer)}
    compressed = 0
    new_inits: List[Any] = []
    new_nodes: List[Any] = []
    replaced_init_names: set[str] = set()
    dq_cache: Dict[str, str] = {}

    for node in model_proto.graph.node:
        if node.op_type in op_set and len(node.input) >= 2:
            w_name = node.input[1]
            node_l = (node.name or "").lower()
            w_l = (w_name or "").lower()
            if exclude_tags and any(tag in node_l or tag in w_l for tag in exclude_tags):
                new_nodes.append(node)
                continue
            if w_name in dq_cache:
                node.input[1] = dq_cache[w_name]
            elif w_name in init_map and w_name not in replaced_init_names:
                init = model_proto.graph.initializer[init_map[w_name]]
                if init.data_type in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
                    is_f16 = init.data_type == onnx.TensorProto.FLOAT16
                    w = numpy_helper.to_array(init).astype(np.float32)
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
                            if is_f16:
                                # IEEE 754 float16 min normal is 2^-14 ~= 6.1035e-5; clamp >= 6.12e-5
                                # so the rounded float16 value is strictly >= 6.11e-5 and
                                # DequantizeLinear-19 never sees 0.0 scale (w / 0.0 -> NaN).
                                scale = np.maximum(max_abs / 127.0, 6.12e-5).astype(np.float16)
                                scale_f32 = scale.astype(np.float32)
                            else:
                                scale = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
                                scale_f32 = scale
                            w_q = np.clip(
                                np.round(w / scale_f32.reshape(bcast_shape)), -127, 127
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


def _collect_rmsnorm_fp32_nodes(proto) -> List[str]:
    """Collect full RMSNorm/variance-norm chains (Pow..Mul) to keep fused in FLOAT32.

    Keeping only ``Pow``, ``ReduceMean``, and ``Sqrt`` in ``op_block_list`` is
    insufficient because ``Add``/``Div``/``Mul`` stay FP16 and any
    ``Cast(to=FLOAT16)`` inserted after ``Pow`` overflows ``x^2 > 65504`` to
    ``+inf`` -> ``1/sqrt(inf) = 0.0`` -> all-zero logits.
    """
    producers = {}
    consumers: Dict[str, List[Any]] = {}
    for n in proto.graph.node:
        for o in n.output:
            producers[o] = n
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(n)
    init_names = {init.name for init in proto.graph.initializer}

    def _is_param_or_const(tname: str) -> bool:
        if not tname:
            return False
        if tname in init_names or "norm" in tname.lower() or "weight" in tname.lower():
            return True
        p = producers.get(tname)
        return p is not None and p.op_type == "Constant"

    def _next_non_cast(node: Any) -> Optional[Tuple[Any, List[Any]]]:
        skipped: List[Any] = []
        cur = node
        for _ in range(4):
            if len(cur.output) != 1:
                return None
            nxts = consumers.get(cur.output[0], [])
            if len(nxts) != 1:
                return None
            nxt = nxts[0]
            if nxt.op_type in ("Cast", "Identity"):
                skipped.append(nxt)
                cur = nxt
                continue
            return nxt, skipped
        return None

    keep_nodes: List[Any] = []
    seen_ids = set()

    def _add_node(n: Any) -> None:
        if id(n) not in seen_ids:
            seen_ids.add(id(n))
            keep_nodes.append(n)

    for node in proto.graph.node:
        if node.op_type in ("Pow", "ReduceMean", "Add", "Sub", "Sqrt", "Rsqrt", "Div", "Mul"):
            lname = (node.name or "").lower()
            if any(pat in lname for pat in ("rmsnorm", "rms_norm", "dec_norm")):
                _add_node(node)
        if node.op_type != "Pow":
            continue
        rm_res = _next_non_cast(node)
        if rm_res is None or rm_res[0].op_type != "ReduceMean":
            continue
        rm_node, rm_skip = rm_res
        add_res = _next_non_cast(rm_node)
        if add_res is None or add_res[0].op_type != "Add":
            continue
        add_node, add_skip = add_res
        inv_res = _next_non_cast(add_node)
        if inv_res is None:
            continue
        inv_node, inv_skip = inv_res
        chain: List[Any] = [node, *rm_skip, rm_node, *add_skip, add_node, *inv_skip, inv_node]
        tail: Optional[Any] = None
        if inv_node.op_type == "Sqrt":
            div_res = _next_non_cast(inv_node)
            if div_res is None or div_res[0].op_type != "Div":
                continue
            div_node, div_skip = div_res
            chain.extend([*div_skip, div_node])
            tail = div_node
            mul_res = _next_non_cast(div_node)
            if mul_res is not None and mul_res[0].op_type == "Mul":
                mul_node, mul_skip = mul_res
                chain.extend([*mul_skip, mul_node])
                tail = mul_node
        elif inv_node.op_type == "Rsqrt":
            mul_res = _next_non_cast(inv_node)
            if mul_res is None or mul_res[0].op_type != "Mul":
                continue
            mul_node, mul_skip = mul_res
            chain.extend([*mul_skip, mul_node])
            tail = mul_node
        else:
            continue

        # Include optional affine norm scale Mul(normed, weight)
        if tail is not None:
            scale_res = _next_non_cast(tail)
            if scale_res is not None and scale_res[0].op_type == "Mul":
                scale_node, scale_skip = scale_res
                tail_out = (scale_skip[-1].output[0] if scale_skip else tail.output[0])
                other_inputs = [inp for inp in scale_node.input if inp != tail_out]
                if other_inputs and all(_is_param_or_const(inp) for inp in other_inputs):
                    chain.extend([*scale_skip, scale_node])

        for ch_node in chain:
            _add_node(ch_node)

    # Keep Constant producers (e.g. pow=2.0, eps=1e-6, div=1.0) in FP32 when all
    # their consumers are already inside the FP32 norm chain.
    keep_id_set = {id(n) for n in keep_nodes}
    for n in list(keep_nodes):
        for inp in n.input:
            p = producers.get(inp)
            if p is not None and p.op_type == "Constant":
                c_list = consumers.get(inp, [])
                if c_list and all(id(c) in keep_id_set for c in c_list):
                    _add_node(p)

    return [n.name for n in keep_nodes if n.name]


def _remove_redundant_fp16_fp32_casts(graph_proto) -> int:
    """Safely eliminate ``Cast(to=FLOAT16) -> Cast(to=FLOAT)`` roundtrips.

    Replaces ``onnxconverter_common.float16.remove_unnecessary_cast_node`` which
    crashes with ``AttributeError`` on multi-consumer Cast fan-out and leaves
    FP16 casts inside FP32-blocked chains (e.g. ``Pow -> Cast(FP16) ->
    Cast(FP32) -> ReduceMean``).
    """
    from onnx import TensorProto

    elem_types: Dict[str, int] = {}
    for init in graph_proto.initializer:
        elem_types[init.name] = init.data_type
    for vi in list(graph_proto.input) + list(graph_proto.value_info) + list(graph_proto.output):
        if vi.type.HasField("tensor_type"):
            elem_types[vi.name] = vi.type.tensor_type.elem_type
    for n in graph_proto.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value" and a.HasField("t"):
                    for o in n.output:
                        elem_types[o] = a.t.data_type

    graph_outputs = {o.name for o in graph_proto.output}
    producers = {o: n for n in graph_proto.node for o in n.output}

    # Build map of Cast(to=FLOAT16) nodes whose input is known FLOAT
    fp16_casts: Dict[str, Any] = {}
    for n in graph_proto.node:
        if n.op_type == "Cast" and len(n.input) == 1 and len(n.output) == 1:
            to_attr = next((a for a in n.attribute if a.name == "to"), None)
            if to_attr is not None and to_attr.i == TensorProto.FLOAT16:
                src = n.input[0]
                if elem_types.get(src) == TensorProto.FLOAT:
                    fp16_casts[n.output[0]] = n

    # Rewire every Cast(mid -> out, to=FLOAT) fed by such Cast(src -> mid, to=FLOAT16)
    rewire: Dict[str, str] = {}
    drop_c2: List[Any] = []
    for n in graph_proto.node:
        if n.op_type == "Cast" and len(n.input) == 1 and len(n.output) == 1:
            to_attr = next((a for a in n.attribute if a.name == "to"), None)
            if to_attr is not None and to_attr.i == TensorProto.FLOAT:
                c1 = fp16_casts.get(n.input[0])
                out = n.output[0]
                if c1 is not None and out not in graph_outputs:
                    rewire[out] = c1.input[0]
                    drop_c2.append(n)

    if not rewire:
        return 0

    for n in graph_proto.node:
        for idx, inp in enumerate(n.input):
            while inp in rewire:
                inp = rewire[inp]
            n.input[idx] = inp

    for n in drop_c2:
        graph_proto.node.remove(n)

    # Drop any now-unused Cast(src -> mid, to=FLOAT16) and restore clean tensor name
    used_inputs = {inp for n in graph_proto.node for inp in n.input if inp}
    vi_by_name = {vi.name: vi for vi in list(graph_proto.value_info) + list(graph_proto.output)}
    removed = len(drop_c2)
    for mid, c1 in list(fp16_casts.items()):
        if mid in used_inputs or mid in graph_outputs:
            continue
        src = c1.input[0]
        prod = producers.get(src)
        graph_proto.node.remove(c1)
        producers.pop(mid, None)
        removed += 1
        # If producer is unique and mid is free, rename src back to mid (e.g. /Pow_36_output_0)
        if prod is not None and src not in graph_outputs and mid not in producers:
            for oi, o in enumerate(prod.output):
                if o == src:
                    prod.output[oi] = mid
            for n in graph_proto.node:
                for idx, inp in enumerate(n.input):
                    if inp == src:
                        n.input[idx] = mid
            producers[mid] = prod
            producers.pop(src, None)
            if mid in vi_by_name and vi_by_name[mid].type.HasField("tensor_type"):
                vi_by_name[mid].type.tensor_type.elem_type = TensorProto.FLOAT
            if src in vi_by_name and src in list(vi_by_name.keys()):
                try:
                    graph_proto.value_info.remove(vi_by_name[src])
                except ValueError:
                    pass
    return removed


def _retype_io_to_fp16(fp16_proto, io_names: Sequence[str]) -> int:
    """Retype selected graph input/output ValueInfoProtos to FLOAT16 and strip boundary Casts."""
    from onnx import TensorProto

    target_set = set(io_names)
    if not target_set:
        return 0
    changed = 0
    in_names = set()
    out_names = set()
    for vi in fp16_proto.graph.input:
        if vi.name in target_set and vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16
            in_names.add(vi.name)
            changed += 1
    for vi in fp16_proto.graph.output:
        if vi.name in target_set and vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16
            out_names.add(vi.name)
            changed += 1
    if not changed:
        return 0

    # Strip boundary Cast(FLOAT -> FLOAT16) on newly-FLOAT16 inputs
    if in_names:
        remap_in: Dict[str, str] = {}
        drop_nodes = []
        for n in fp16_proto.graph.node:
            if n.op_type == "Cast" and n.input and n.output and n.input[0] in in_names:
                to_attr = next((a for a in n.attribute if a.name == "to"), None)
                if to_attr is not None and to_attr.i == TensorProto.FLOAT16 and n.output[0] not in out_names:
                    remap_in[n.output[0]] = n.input[0]
                    drop_nodes.append(n)
        if remap_in:
            for n in fp16_proto.graph.node:
                for idx, inp in enumerate(n.input):
                    if inp in remap_in:
                        n.input[idx] = remap_in[inp]
            for n in drop_nodes:
                fp16_proto.graph.node.remove(n)

    # Strip boundary Cast(FLOAT16 -> FLOAT) feeding newly-FLOAT16 outputs
    if out_names:
        prod_by_out = {o: n for n in fp16_proto.graph.node for o in n.output}
        all_inputs = {inp for n in fp16_proto.graph.node for inp in n.input}
        for out_name in out_names:
            n = prod_by_out.get(out_name)
            if n is not None and n.op_type == "Cast" and n.input:
                to_attr = next((a for a in n.attribute if a.name == "to"), None)
                if to_attr is not None and to_attr.i == TensorProto.FLOAT:
                    # Only strip if the cast output is not consumed as FLOAT internally
                    if out_name not in all_inputs:
                        src = n.input[0]
                        src_prod = prod_by_out.get(src)
                        if src_prod is not None and src not in all_inputs - {src}:
                            # Rename producer output directly to out_name
                            for oi, o in enumerate(src_prod.output):
                                if o == src:
                                    src_prod.output[oi] = out_name
                            fp16_proto.graph.node.remove(n)
                        else:
                            # Rewrite Cast target to FLOAT16 (becomes Identity-like or kept safe)
                            to_attr.i = TensorProto.FLOAT16
    return changed


def _convert_fp16_mixed(
    fp32_path: Path,
    out_path: Path,
    *,
    fp16_io_names: Optional[Sequence[str]] = None,
    extra_keep_fp32_nodes: Optional[Sequence[str]] = None,
    ir_version: int = 9,
) -> bool:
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
        rmsnorm_fp32_nodes = _collect_rmsnorm_fp32_nodes(proto)
        keep_nodes = list(dict.fromkeys([*rope_fp32_nodes, *rmsnorm_fp32_nodes, *(extra_keep_fp32_nodes or ())]))
        _orig_remove_cast = getattr(float16, "remove_unnecessary_cast_node", None)

        def _safe_remove_unnecessary_cast_node(graph_proto):
            if _orig_remove_cast is not None:
                try:
                    _orig_remove_cast(graph_proto)
                except AttributeError:
                    # Upstream onnxconverter_common bug: step 5 assumes downstream_node
                    # is a single NodeProto instead of a list when a Cast fans out to >1 consumer.
                    pass
            # Always clean up any remaining Cast(FLOAT -> FLOAT16) -> Cast(FLOAT16 -> FLOAT)
            # roundtrips inside FP32-blocked chains (e.g. Pow -> ReduceMean -> Add -> Sqrt -> Div -> Mul).
            _remove_redundant_fp16_fp32_casts(graph_proto)

        if _orig_remove_cast is not None:
            float16.remove_unnecessary_cast_node = _safe_remove_unnecessary_cast_node
        try:
            fp16_proto = float16.convert_float_to_float16(
                proto,
                keep_io_types=True,
                op_block_list=[
                    "Softmax",
                    "ReduceMean",
                    "Pow",
                    "Sqrt",
                    "Rsqrt",
                    "LayerNormalization",
                    "TopK",
                    "DequantizeLinear",
                    "Round",
                    "Floor",
                    "Ceil",
                    "AveragePool",
                    "MaxPool",
                    "CumSum",
                ],
                node_block_list=keep_nodes,
            )
        finally:
            if _orig_remove_cast is not None:
                float16.remove_unnecessary_cast_node = _orig_remove_cast
        if fp16_io_names:
            _retype_io_to_fp16(fp16_proto, fp16_io_names)
        _repair_fp16_range_inputs(fp16_proto, proto)
        _repair_fp16_types(fp16_proto, proto, keep_fp32_nodes=set(keep_nodes))
        _repair_fp16_int64_casts(fp16_proto)
        fp16_proto.ir_version = int(ir_version)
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
    "LayerNormalization", "TopK", "DequantizeLinear",
    "Round", "Floor", "Ceil", "AveragePool", "MaxPool",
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
    "ScatterElements", "ScatterND", "EyeLike", "ReduceSum", "ReduceMin", "ReduceMax",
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
                type_of[v.name] = v.type.tensor_type.elem_type
        for v in graph.output:
            if v.type.HasField("tensor_type"):
                type_of[v.name] = v.type.tensor_type.elem_type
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
        graph_io_fp32 = {
            v.name
            for v in list(graph.input) + list(graph.output)
            if v.type.HasField("tensor_type") and v.type.tensor_type.elem_type == TensorProto.FLOAT
        }
        anchor: set = set(graph_io_fp32)
        for n in graph.node:
            # Exclude DequantizeLinear from anchor so DequantizeLinear-17(FLOAT) -> Cast(FLOAT16)
            # bridges down into FLOAT16 Conv/MatMul/Gemm rather than pulling activations to FP32.
            if n.op_type == "Range" or (n.op_type in _FP16_KEEP_FP32_OPS and n.op_type != "DequantizeLinear"):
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
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    proto = onnx.load(str(fp32_path))
    nodes_to_exclude = [
        n.name
        for n in proto.graph.node
        if n.name and "prose_layout_head" in n.name.lower()
    ]
    quantizer = MatMulNBitsQuantizer(
        model=str(fp32_path),
        bits=4,
        block_size=block_size,
        is_symmetric=is_symmetric,
        accuracy_level=4,
        nodes_to_exclude=nodes_to_exclude or None,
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
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    proto = onnx.load(str(fp32_path))
    nodes_to_exclude = [
        n.name
        for n in proto.graph.node
        if n.name and "prose_layout_head" in n.name.lower()
    ]
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(out_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=list(op_types),
        nodes_to_exclude=nodes_to_exclude or None,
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
    keep_prose_head: bool = True,
) -> Tuple[uni_omr_v2.UniOMRv2Net, uni_omr_v2.UniOMRv2Config, Dict[str, Any]]:
    if tiny_test:
        model, cfg = build_tiny_test_model()
        if not keep_prose_head and hasattr(model.encoder, "prose_layout_head"):
            model.encoder.prose_layout_head = None
        return model, cfg, {"source": "tiny_test", "vocab": None}

    if ckpt_path is not None:
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        raw_cfg = (ck.get("config") or ck.get("cfg") or {}) if isinstance(ck, dict) else {}
        if is_dataclass(raw_cfg) and not isinstance(raw_cfg, type):
            cfg_dict = asdict(raw_cfg)
            if hasattr(raw_cfg, "stage_expand") and "stage_expand" not in cfg_dict:
                cfg_dict["stage_expand"] = getattr(raw_cfg, "stage_expand")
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
        extra_stage_expand: Optional[Tuple[float, ...]] = None
        for k, v in cfg_dict.items():
            if k == "stage_expand" and isinstance(v, (list, tuple)):
                extra_stage_expand = tuple(float(x) for x in v)
            if k in valid_fields:
                if k in ("backbone_channels", "backbone_blocks", "yoco_cross_banks", "deepstack_bank_map") and isinstance(v, list):
                    v = tuple(int(x) for x in v)
                elif k == "stage_expand" and isinstance(v, list):
                    v = tuple(float(x) for x in v)
                filtered[k] = v
        # Legacy v2 checkpoints trained before adaptive_ink_target existed used fixed 0.04 threshold.
        if "adaptive_ink_target" not in filtered:
            filtered["adaptive_ink_target"] = False
        if "aniso_patch_merger" not in filtered and isinstance(sd, dict):
            pm_w = sd.get("encoder.patch_merger.fc1.weight")
            if isinstance(pm_w, torch.Tensor) and pm_w.ndim == 2 and pm_w.shape[1] == 2 * pm_w.shape[0]:
                filtered["aniso_patch_merger"] = True
        if "use_prose_layout_head" not in filtered and isinstance(sd, dict):
            if any(k.startswith("encoder.prose_layout_head.") for k in sd.keys()):
                filtered["use_prose_layout_head"] = True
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
        if extra_stage_expand is not None and not hasattr(cfg, "stage_expand"):
            setattr(cfg, "stage_expand", extra_stage_expand)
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
        if not keep_prose_head and hasattr(model.encoder, "prose_layout_head"):
            model.encoder.prose_layout_head = None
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
    export_prose_head: bool = True,
    exclude_encoder_conv_from_int8: bool = False,
    export_tag_insert_editor: bool = True,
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
        export_prose_head=export_prose_head,
    ).eval()
    dec_wrapper = UniOMRv2DecoderDynamicONNX(model).eval()

    enc_fp32_path = target_dir / "uni_omr_v2_encoder_fp32.onnx"
    dec_fp32_path = target_dir / "uni_omr_v2_decoder_fp32.onnx"
    enc_final_path = target_dir / "uni_omr_v2_encoder.onnx"
    dec_final_path = target_dir / "uni_omr_v2_decoder.onnx"
    enc_tmp_path = target_dir / "uni_omr_v2_encoder.onnx.tmp"
    dec_tmp_path = target_dir / "uni_omr_v2_decoder.onnx.tmp"

    has_sys_count_head = enc_wrapper.sys_count_head is not None
    has_prose_layout_head = enc_wrapper.prose_layout_head is not None
    has_upgear_head = enc_wrapper.upgear_head is not None
    has_system_ribbon_head = enc_wrapper.system_ribbon_head is not None
    has_query_spatial_bias = dec_wrapper.use_query_spatial_bias
    has_text_mode_gate = dec_wrapper.text_mode_gate is not None
    quant_format = "fp32"
    try:
        # 1. Export Encoder
        dummy_img = torch.rand(1, 3, dummy_hw[0], dummy_hw[1], dtype=torch.float32)
        enc_kv_out_names = [f"cross_k_{i}" for i in range(n_dec)] + [f"cross_v_{i}" for i in range(n_dec)]
        enc_out_names = (
            enc_kv_out_names
            + (["sys_count_pred"] if has_sys_count_head else [])
            + (list(PROSE_LAYOUT_OUTPUT_NAMES) if has_prose_layout_head else [])
            + (["upgear_pred"] if has_upgear_head else [])
            + (["system_ribbons"] if has_system_ribbon_head else [])
            + (["mem_y_norm"] if has_query_spatial_bias else [])
        )
        enc_dyn_axes: Dict[str, Dict[int, str]] = {"image": {2: "height", 3: "width"}}
        for name in enc_kv_out_names:
            enc_dyn_axes[name] = {2: "n_mem"}
        if has_prose_layout_head:
            enc_dyn_axes["prose_heatmap"] = {2: "h8", 3: "w8"}
            enc_dyn_axes["prose_boxes_norm"] = {1: "h8", 2: "w8"}
            enc_dyn_axes["prose_orient_logits"] = {1: "h8", 2: "w8"}
        if has_query_spatial_bias:
            enc_dyn_axes["mem_y_norm"] = {1: "n_mem"}

        has_scale_id = bool(getattr(enc_wrapper, "has_scale_id", False))
        enc_args: Tuple[torch.Tensor, ...] = (
            (dummy_img, torch.zeros(1, dtype=torch.long)) if has_scale_id else (dummy_img,)
        )
        enc_in_names = ["image", "scale_id"] if has_scale_id else ["image"]
        with torch.no_grad():
            torch.onnx.export(
                enc_wrapper,
                enc_args,
                str(enc_fp32_path),
                input_names=enc_in_names,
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
            + (["mem_y_norm"] if has_query_spatial_bias else [])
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
        if has_query_spatial_bias:
            dec_dyn_axes["mem_y_norm"] = {1: "n_mem"}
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

        dec_args_dyn: Tuple[torch.Tensor, ...] = (
            dummy_toks, dummy_pos, *dummy_past_ks, *dummy_past_vs, *dummy_cross_ks, *dummy_cross_vs,
            *([torch.zeros(1, 16, dtype=torch.float32)] if has_query_spatial_bias else []),
        )
        with torch.no_grad():
            torch.onnx.export(
                dec_wrapper,
                dec_args_dyn,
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
        "has_prose_layout_head": has_prose_layout_head,
        "prose_layout_outputs": list(PROSE_LAYOUT_OUTPUT_NAMES) if has_prose_layout_head else [],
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
    export_prose_head: bool = True,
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
        export_prose_head=export_prose_head,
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
    has_prose_layout_head = enc_wrapper.prose_layout_head is not None
    has_upgear_head = enc_wrapper.upgear_head is not None
    has_system_ribbon_head = enc_wrapper.system_ribbon_head is not None
    has_query_spatial_bias = dec_wrapper.use_query_spatial_bias
    has_text_mode_gate = dec_wrapper.text_mode_gate is not None
    quant_format = "fp32"
    try:
        # 1. Export 100% Static Encoder (NO dynamic_axes!)
        dummy_img = torch.rand(1, 3, h_st, w_st, dtype=torch.float32)
        enc_out_names = (
            [f"cross_k_{i}" for i in range(n_dec)]
            + [f"cross_v_{i}" for i in range(n_dec)]
            + (["sys_count_pred"] if has_sys_count_head else [])
            + (list(PROSE_LAYOUT_OUTPUT_NAMES) if has_prose_layout_head else [])
            + (["upgear_pred"] if has_upgear_head else [])
            + (["system_ribbons"] if has_system_ribbon_head else [])
            + (["mem_y_norm"] if has_query_spatial_bias else [])
        )
        has_scale_id_npu = bool(getattr(enc_wrapper, "has_scale_id", False))
        enc_args_npu: Tuple[torch.Tensor, ...] = (
            (dummy_img, torch.zeros(1, dtype=torch.long)) if has_scale_id_npu else (dummy_img,)
        )
        enc_in_names_npu = ["image", "scale_id"] if has_scale_id_npu else ["image"]
        with torch.no_grad():
            torch.onnx.export(
                enc_wrapper,
                enc_args_npu,
                str(enc_fp32_path),
                input_names=enc_in_names_npu,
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
            + (["mem_y_norm"] if has_query_spatial_bias else [])
        )
        mtp_out_names = [f"mtp_logits_{i}" for i in range(n_mtp_heads)]
        dec_out_names = (
            ["logits"]
            + mtp_out_names
            + [f"present_k_{i}" for i in range(n_dec)]
            + [f"present_v_{i}" for i in range(n_dec)]
            + (["text_gate_prob"] if has_text_mode_gate else [])
        )
        dec_args_npu: Tuple[torch.Tensor, ...] = (
            dummy_toks, dummy_pos, *dummy_past_ks, *dummy_past_vs, *dummy_cross_ks, *dummy_cross_vs,
            *([torch.zeros(1, eff_k_mem, dtype=torch.float32)] if has_query_spatial_bias else []),
        )
        with torch.no_grad():
            torch.onnx.export(
                dec_wrapper,
                dec_args_npu,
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
        "has_prose_layout_head": has_prose_layout_head,
        "prose_layout_outputs": list(PROSE_LAYOUT_OUTPUT_NAMES) if has_prose_layout_head else [],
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
        if t not in VALID_TARGETS and t != "webgpu_fp16":
            raise ValueError(f"Unknown target '{t}' (valid: {', '.join(VALID_TARGETS)}, webgpu_fp16, all)")
        if t not in out:
            out.append(t)
    if not out:
        raise ValueError("At least one target must be specified")
    return out


UNIOMR_ONNX_METADATA_PROPS: Dict[str, str] = {
    "model_author": "Gregor Eesmaa",
    "model_license": "Proprietary-All-Rights-Reserved (https://bigband.eesmaa.eu/omr/LICENSE.txt)",
    "license": "Proprietary-All-Rights-Reserved",
    "license_url": "https://bigband.eesmaa.eu/omr/LICENSE.txt",
    "copyright": "Copyright (c) 2026 Gregor Eesmaa. All Rights Reserved.",
    "tdm_reservation": "1; EU CDSM Art. 4(3), AutÕS § 19²(2), EU AI Act Art. 53(1)(c)",
    "usage_restriction": (
        "Interactive on-site browser use at https://bigband.eesmaa.eu/omr/ only. "
        "Zero copying, downloading, redistribution, re-hosting, derivative works, "
        "fine-tuning, distillation, or AI/ML training (commercial or non-commercial) "
        "without prior written permission. Converted .mscz/MusicXML user outputs are unrestricted."
    ),
    "eu.eesmaa.uniomr.copyright": "Copyright (c) 2026 Gregor Eesmaa. All Rights Reserved.",
    "eu.eesmaa.uniomr.notice": (
        "Proprietary — All Rights Reserved (https://bigband.eesmaa.eu/omr/LICENSE.txt). "
        "No copying, redistribution, derivatives, or commercial/non-commercial off-site use. "
        "Interactive on-site use at https://bigband.eesmaa.eu/omr/ and user-converted "
        ".mscz/MusicXML outputs are permitted."
    ),
    "eu.eesmaa.uniomr.terms_url": "https://bigband.eesmaa.eu/omr/TERMS.txt",
    "eu.eesmaa.uniomr.contact": "https://bigband.eesmaa.eu",
}

UNIOMR_MANIFEST_LICENSE_FIELDS: Dict[str, Any] = {
    "license": "Proprietary-All-Rights-Reserved",
    "license_url": "https://bigband.eesmaa.eu/omr/LICENSE.txt",
    "terms_url": "https://bigband.eesmaa.eu/omr/TERMS.txt",
    "author": "Gregor Eesmaa",
    "copyright": "Copyright (c) 2026 Gregor Eesmaa. All Rights Reserved.",
    "tdm_reservation": True,
    "usage_restriction": (
        "Interactive on-site browser use at https://bigband.eesmaa.eu/omr/ only; "
        "zero copying, redistribution, derivatives, or AI/TDM training (commercial or non-commercial); "
        "converted .mscz/MusicXML outputs unrestricted."
    ),
    "copying_allowed": False,
    "redistribution_allowed": False,
    "derivatives_allowed": False,
    "contact": "https://bigband.eesmaa.eu",
}

_UNIOMR_LICENSE_TEXT_FALLBACK: str = (
    "License: Proprietary-All-Rights-Reserved (https://bigband.eesmaa.eu/omr/LICENSE.txt)\n"
    "Copyright (c) 2026 Gregor Eesmaa. All Rights Reserved. (https://bigband.eesmaa.eu)\n"
    "\n"
    "UniOMR Model Assets are proprietary and all rights are reserved:\n"
    "  - Interactive on-site browser use strictly on https://bigband.eesmaa.eu/omr/\n"
    "    is permitted (no uptime or availability warranty).\n"
    "  - No copying, downloading, redistribution, re-hosting, derivative works,\n"
    "    fine-tuning, pruning, re-quantization, or distillation without prior\n"
    "    written permission.\n"
    "  - Converted .mscz/MusicXML user outputs are 100% unrestricted (including\n"
    "    commercial sale, zero attribution required).\n"
    "  - TDM & AI-training rights expressly reserved (EU CDSM Art. 4(3),\n"
    "    AutÕS § 19²(2), EU AI Act Art. 53(1)(c)).\n"
    "\n"
    "Terms: https://bigband.eesmaa.eu/omr/TERMS.txt\n"
    "Contact: Gregor Eesmaa — https://bigband.eesmaa.eu\n"
)


def _load_uniomr_license_text() -> str:
    """Load canonical MODEL_LICENSE.txt from repo root, falling back if unavailable or stale."""
    model_license_path = REPO_ROOT / "MODEL_LICENSE.txt"
    if model_license_path.is_file():
        text = model_license_path.read_text(encoding="utf-8")
        low = text.lower()
        if text.strip() and not any(
            stale in low for stale in ("cc-by-nc-nd", "cc by-nc-nd", "creativecommons", "polyform")
        ):
            return text if text.endswith("\n") else text + "\n"
    return _UNIOMR_LICENSE_TEXT_FALLBACK


UNIOMR_LICENSE_TEXT: str = _load_uniomr_license_text()


_STALE_ONNX_LICENSE_KEYS = frozenset(
    {
        "commercial_use",
        "additional_permissions_url",
        "attribution_required",
        "commercial_license_contact",
    }
)


def stamp_onnx_license_metadata(
    onnx_path: Path,
    props: Optional[Dict[str, str]] = None,
) -> None:
    """Stamp CMI/license ``metadata_props`` onto an ONNX file atomically.

    Loads with ``load_external_data=False`` so both self-contained and
    external-data (e.g., NPU ``*.bin``) models preserve their weights verbatim.
    """
    import onnx

    target_props = UNIOMR_ONNX_METADATA_PROPS if props is None else props
    proto = onnx.load(str(onnx_path), load_external_data=False)
    kept = [
        (entry.key, entry.value)
        for entry in proto.metadata_props
        if not (
            (entry.key.startswith("eu.eesmaa.uniomr.") or entry.key in _STALE_ONNX_LICENSE_KEYS)
            and entry.key not in target_props
        )
    ]
    del proto.metadata_props[:]
    seen = set()
    for key, val in kept:
        if key in seen:
            continue
        entry = proto.metadata_props.add()
        entry.key = key
        entry.value = str(target_props[key]) if key in target_props else val
        seen.add(key)
    for key, val in target_props.items():
        if key not in seen:
            entry = proto.metadata_props.add()
            entry.key = str(key)
            entry.value = str(val)
    tmp_path = onnx_path.with_name(onnx_path.name + ".tmp")
    onnx.save(proto, str(tmp_path))
    os.replace(tmp_path, onnx_path)


def write_license_txt_atomic(out_dir: Path, text: Optional[str] = None) -> Path:
    """Write ``LICENSE.txt`` beside ``manifest.json`` atomically."""
    resolved_text = _load_uniomr_license_text() if text is None else text
    license_path = out_dir / "LICENSE.txt"
    tmp_path = license_path.with_suffix(license_path.suffix + ".tmp")
    tmp_path.write_text(resolved_text, encoding="utf-8")
    os.replace(tmp_path, license_path)
    return license_path


def _refresh_target_entry_bytes(out_dir: Path, target_entries: Dict[str, Any]) -> None:
    """Re-sync ``encoder_bytes`` / ``decoder_bytes`` / ``total_bytes`` / ``size_bytes`` after metadata stamping."""
    for entry in target_entries.values():
        if not isinstance(entry, dict):
            continue
        enc_rel = entry.get("encoder_file")
        dec_rel = entry.get("decoder_file")
        file_rel = entry.get("file")
        enc_bytes = (out_dir / enc_rel).stat().st_size if isinstance(enc_rel, str) and (out_dir / enc_rel).is_file() else None
        dec_bytes = (out_dir / dec_rel).stat().st_size if isinstance(dec_rel, str) and (out_dir / dec_rel).is_file() else None
        file_bytes = (out_dir / file_rel).stat().st_size if isinstance(file_rel, str) and (out_dir / file_rel).is_file() else None
        if enc_bytes is not None and "encoder_bytes" in entry:
            entry["encoder_bytes"] = enc_bytes
        if dec_bytes is not None and "decoder_bytes" in entry:
            entry["decoder_bytes"] = dec_bytes
        if enc_bytes is not None and dec_bytes is not None and "total_bytes" in entry:
            entry["total_bytes"] = enc_bytes + dec_bytes
        if "size_bytes" in entry:
            if file_bytes is not None:
                entry["size_bytes"] = file_bytes
            elif enc_bytes is not None and dec_bytes is not None:
                entry["size_bytes"] = enc_bytes + dec_bytes


def _compute_bundle_content_version(out_dir: Path) -> str:
    """Compute deterministic ``b<sha256[:12]>`` over sorted ``(relpath, sha256)`` of ``*.onnx`` + ``LICENSE.txt``."""
    import hashlib

    files: List[Path] = sorted(out_dir.rglob("*.onnx"))
    license_path = out_dir / "LICENSE.txt"
    if license_path.is_file():
        files.append(license_path)
    entries: List[Tuple[str, str]] = []
    for p in files:
        if not p.is_file():
            continue
        file_hash = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                file_hash.update(chunk)
        entries.append((p.relative_to(out_dir).as_posix(), file_hash.hexdigest()))
    entries.sort(key=lambda item: item[0])
    agg = hashlib.sha256()
    for rel, file_sha in entries:
        agg.update(f"{rel}:{file_sha}\n".encode("utf-8"))
    return f"b{agg.hexdigest()[:12]}"


def stamp_bundle_license_metadata(
    out_dir: Path,
    *,
    update_manifest: bool = False,
) -> List[Path]:
    """Stamp ``metadata_props`` on all ``*.onnx`` files in ``out_dir`` and write ``LICENSE.txt``.

    When ``update_manifest=True`` and ``out_dir/manifest.json`` exists, also
    injects ``UNIOMR_MANIFEST_LICENSE_FIELDS``, prunes stale license keys,
    updates ``manifest["version"]`` with a deterministic content hash, and
    refreshes target byte counts.
    """
    out_dir = Path(out_dir)
    stamped: List[Path] = []
    for onnx_path in sorted(out_dir.rglob("*.onnx")):
        stamp_onnx_license_metadata(onnx_path)
        stamped.append(onnx_path)
    write_license_txt_atomic(out_dir)
    if update_manifest:
        manifest_path = out_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest, dict):
                for stale_key in (
                    "commercial_use",
                    "additional_permissions_url",
                    "attribution_required",
                    "commercial_license_contact",
                ):
                    manifest.pop(stale_key, None)
                for k, v in UNIOMR_MANIFEST_LICENSE_FIELDS.items():
                    manifest[k] = v
                manifest["version"] = _compute_bundle_content_version(out_dir)
                if isinstance(manifest.get("targets"), dict):
                    _refresh_target_entry_bytes(out_dir, manifest["targets"])
                _write_json_atomic(manifest_path, manifest)
    return stamped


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
    export_prose_head: bool = True,
    exclude_encoder_conv_from_int8: bool = False,
    export_tag_insert_editor: bool = True,
    export_text_decoder: bool = True,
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
                export_prose_head=export_prose_head,
                exclude_encoder_conv_from_int8=exclude_encoder_conv_from_int8,
            )
        elif target == "webgpu_fp16":
            wg_chunk_q = int(webgpu_chunked_sdpa_q)
            use_wg_chunked = wg_chunk_q > 0
            entry = _export_dynamic_target(
                model,
                cfg,
                out_dir / "webgpu_fp16",
                target_name="webgpu_fp16",
                opset=opset,
                use_chunked_sdpa=use_wg_chunked,
                attn_chunk_q=wg_chunk_q if use_wg_chunked else attn_chunk_q,
                quantize=quantize,
                quant_mode="fp16",
                block_size=block_size,
                is_symmetric=is_symmetric,
                dummy_hw=dummy_hw,
                export_sys_count_head=export_sys_count_head,
                export_prose_head=export_prose_head,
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
                export_prose_head=export_prose_head,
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
                export_prose_head=export_prose_head,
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

    text_decoder_meta: Optional[Dict[str, Any]] = None
    if (
        bool(export_text_decoder)
        and bool(getattr(cfg, "bekern_full", False))
        and getattr(model, "tok_emb_text", None) is not None
        and getattr(model, "lm_head_text", None) is not None
    ):
        t_td0 = time.perf_counter()
        td_quant_mode = "fp16" if fp16 else ("int4" if quantize else "fp32")
        text_decoder_meta = export_text_decoder_onnx(
            model,
            cfg,
            out_dir / "text_decoder.onnx",
            opset=int(opset),
            quantize=bool(quantize),
            quant_mode=td_quant_mode,
            block_size=int(block_size),
            is_symmetric=bool(is_symmetric),
        )
        dt_td = time.perf_counter() - t_td0
        print(
            f"[export-v2] text_decoder quant={text_decoder_meta['quant_format']} "
            f"size={text_decoder_meta['bytes'] / (1024 * 1024):.2f}MB ({dt_td:.1f}s)",
            flush=True,
        )
    text_decoder_exported = text_decoder_meta is not None
    for _t_name, _t_entry in target_entries.items():
        if isinstance(_t_entry, dict) and _t_name in ("webgpu", "webgpu_fp16", "cpu"):
            _t_entry["has_text_span_decoder"] = bool(text_decoder_exported)
    vocab_meta = build_vocab_json_v2(
        cfg,
        ckpt_vocab=ckpt_vocab,
        text_decoder_exported=text_decoder_exported,
    )
    vocab_path = out_dir / "vocab.json"
    _write_json_atomic(vocab_path, vocab_meta)

    has_sys_count_head = bool(export_sys_count_head) and (getattr(model, "sys_count_head", None) is not None)
    has_prose_layout_head = bool(export_prose_head) and (
        getattr(getattr(model, "encoder", None), "prose_layout_head", None) is not None
    )
    has_upgear_head = getattr(model, "upgear_head", None) is not None
    has_system_ribbon_head = getattr(model, "system_ribbon_head", None) is not None
    has_query_spatial_bias = bool(getattr(cfg, "use_query_spatial_bias", False))
    tag_editor_mod = getattr(model, "tag_insert_editor", None)
    tag_editor_meta: Optional[Dict[str, Any]] = None
    if bool(export_tag_insert_editor) and tag_editor_mod is not None:
        tag_editor_meta = export_tag_insert_editor_onnx(
            tag_editor_mod,
            model.tok_emb,
            model.lm_head,
            out_dir / "tag_insert_editor.onnx",
            static_k_mem=int(npu_k_mem),
            opset=int(opset),
            verify_parity=False,
        )
    stamp_bundle_license_metadata(out_dir)
    _refresh_target_entry_bytes(out_dir, target_entries)
    cross_k_pack_heads, cross_k_pack_width = _cross_k_pack_dims(cfg)
    manifest: Dict[str, Any] = {
        "schema_version": 2,
        "arch": "uni_omr_v2",
        "opset": int(opset),
        "vocab_file": "vocab.json",
        **UNIOMR_MANIFEST_LICENSE_FIELDS,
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
            "text_decoder_file": "text_decoder.onnx" if text_decoder_exported else None,
            "has_sys_count_head": has_sys_count_head,
            "has_upgear_head": has_upgear_head,
            "has_system_ribbon_head": has_system_ribbon_head,
            "use_query_spatial_bias": has_query_spatial_bias,
            "has_tag_insert_editor": tag_editor_meta is not None,
            "tag_insert_editor_file": "tag_insert_editor.onnx" if tag_editor_meta is not None else None,
            **_prose_layout_head_meta(has_prose_layout_head),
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


class UniOMRv2NpuStemRouterONNX(nn.Module):
    """TopK/Loop-free static NPU stem + router scoring wrapper.

    Inputs (static shapes):
      - ``image``: float32 ``(1, 3, H, W)``
      - ``p90_luma``: float32 ``(1,)`` (host-computed uint8 histogram quantile)
      - ``content_hw_px``: int32 ``(1, 2)`` (exact unpadded ``[h_content_px, w_content_px]``)
    Outputs:
      - ``tokens_flat``: float32/float16 ``(1, N, D)``
      - ``score_flat``: float32 ``(1, N)``
      - ``bg_logits_all``: float32 ``(1, M, N)``
      - ``effective_paper``: float32/float16 ``(1, N)``
    """

    def __init__(
        self,
        enc_onnx: UniOMRv2EncoderONNX,
        static_hw: Tuple[int, int],
        *,
        tokens_4d: bool = False,
    ) -> None:
        super().__init__()
        self.enc = enc_onnx
        self.static_hw = (int(static_hw[0]), int(static_hw[1]))
        self.tokens_4d = bool(tokens_4d)

    def forward(
        self,
        image: torch.Tensor,
        p90_luma: torch.Tensor,
        content_hw_px: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        enc = self.enc
        h_st, w_st = self.static_hw
        h_p = h_st // 8
        w_p = w_st // 8
        h_m = h_st // enc.patch_stride_h
        w_m = w_st // enc.patch_stride_w

        need_p2 = getattr(enc.patch_merger, "p2_proj", None) is not None
        p2_feat: Optional[torch.Tensor] = None
        if enc.prose_layout_head is not None:
            if need_p2:
                feat_2d, p3, p2_feat = enc._backbone_onnx(image, return_p3=True, return_p2=True)
            else:
                feat_2d, p3 = enc._backbone_onnx(image, return_p3=True)
            prose_outs: Tuple[torch.Tensor, ...] = _prose_layout_head_onnx(
                enc.prose_layout_head,
                p3,
                static_hw=self.static_hw,
                content_hw_px=content_hw_px,
            )
        else:
            if need_p2:
                feat_2d, p2_feat = enc._backbone_onnx(image, return_p2=True)
            else:
                feat_2d = enc._backbone_onnx(image)
            prose_outs = ()
        row_cos, row_sin = enc._axial_rope_onnx(w_p, None)
        col_cos, col_sin = enc._axial_rope_onnx(h_p, None)
        x = feat_2d.permute(0, 2, 3, 1).contiguous()
        for layer in enc.axial_layers:
            x = enc._axial_layer_onnx(layer, x, h_p, w_p, row_cos, row_sin, col_cos, col_sin)
        merged = enc._patch_merger_4d_onnx(x, h_m, w_m, p2=p2_feat)
        merged_2d = merged.permute(0, 3, 1, 2).contiguous()

        # Host-supplied p90_luma -> zero TopK/Sort in dark-border detector!
        luma = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        p90 = p90_luma.view(1, 1, 1, 1)
        bright_thr = (0.85 * p90).clamp(min=0.05, max=0.35)
        dark_thr = (0.65 * p90).clamp(min=0.05, max=0.22)

        # Pre-cumsum content mask so 1.0-white right/bottom bucket padding never disables bot/right dark detection.
        ys_px = torch.arange(h_st, device=image.device, dtype=torch.int32).view(1, 1, h_st, 1)
        xs_px = torch.arange(w_st, device=image.device, dtype=torch.int32).view(1, 1, 1, w_st)
        in_content_px = (
            (ys_px < content_hw_px[:, 0:1].view(1, 1, 1, 1))
            & (xs_px < content_hw_px[:, 1:2].view(1, 1, 1, 1))
        ).to(torch.float32)

        bright_f = (luma >= bright_thr).to(torch.float32) * in_content_px
        cs_y = bright_f.cumsum(dim=2)
        cs_x = bright_f.cumsum(dim=3)
        top_dark = (cs_y < 0.5).to(torch.float32)
        bot_dark = ((cs_y[:, :, -1:, :] - cs_y) < 0.5).to(torch.float32)
        left_dark = (cs_x < 0.5).to(torch.float32)
        right_dark = ((cs_x[:, :, :, -1:] - cs_x) < 0.5).to(torch.float32)
        edge_dark_f = (top_dark + bot_dark + left_dark + right_dark).clamp(0.0, 1.0)
        border_px = edge_dark_f * (luma < dark_thr).to(torch.float32) * in_content_px
        border_dilated_px = F.max_pool2d(
            F.max_pool2d(border_px, kernel_size=(1, 13), stride=1, padding=(0, 6)),
            kernel_size=(13, 1),
            stride=1,
            padding=(6, 0),
        )
        paper_px = (1.0 - border_dilated_px).clamp(0.0, 1.0) * in_content_px
        local_bg = F.avg_pool2d(
            F.avg_pool2d(luma, kernel_size=(1, 31), stride=1, padding=(0, 15), count_include_pad=False),
            kernel_size=(31, 1),
            stride=1,
            padding=(15, 0),
            count_include_pad=False,
        )
        local_ink = ((local_bg - luma) / local_bg.clamp(min=0.15)).clamp(0.0, 1.0) * paper_px

        r = enc.router
        ks = (enc.patch_stride_h, enc.patch_stride_w)
        ink_max = F.max_pool2d(local_ink, kernel_size=ks, stride=ks)
        ink_avg = F.avg_pool2d(local_ink, kernel_size=ks, stride=ks)
        w_max = getattr(r, "ink_max_weight", 0.5)
        if isinstance(w_max, torch.Tensor):
            w_max = w_max.to(ink_max.dtype)
        else:
            w_max = float(max(0.0, min(1.0, w_max)))
        local_ink_grid = w_max * ink_max + (1.0 - w_max) * ink_avg
        paper_grid_f = F.avg_pool2d(paper_px, kernel_size=ks, stride=ks)
        effective_paper_f = (paper_grid_f > 0.5).to(torch.float32)
        local_ink_grid = local_ink_grid * effective_paper_f
        paper_gate = 0.05 + 0.95 * effective_paper_f

        saliency_logits = r.saliency_net(merged_2d)
        vrfm_alpha_val = (
            float(r.effective_vrfm_band_alpha())
            if hasattr(r, "effective_vrfm_band_alpha")
            else float(r.vrfm_band_alpha)
        )
        if vrfm_alpha_val > 0.0 and h_m >= 3:
            row_mean = saliency_logits.mean(dim=3, keepdim=True)
            row_smooth = F.avg_pool2d(
                row_mean, kernel_size=(3, 1), stride=1, padding=(1, 0), count_include_pad=False
            )
            alpha_t = r.vrfm_band_alpha
            if isinstance(alpha_t, torch.Tensor):
                alpha_t = alpha_t.to(saliency_logits.dtype)
            saliency_logits = saliency_logits + alpha_t * row_smooth
        r_log_tau = getattr(r, "router_log_tau", None)
        r_thresh_bias = getattr(r, "router_thresh_bias", None)
        if r_log_tau is not None and r_thresh_bias is not None:
            _r_tau = torch.exp(r_log_tau.clamp(-1.386, 1.386)).to(saliency_logits.dtype)
            _r_bias = r_thresh_bias.clamp(-0.5, 0.5).to(saliency_logits.dtype)
            saliency_logits = (saliency_logits + _r_bias) / _r_tau
        saliency_prob = torch.sigmoid(saliency_logits) * paper_gate

        if r.use_ink_prior:
            # 2D spatial mean/std avoids creating any (1, H_m*W_m) tensor (ANE <= 16,384 single-axis safe for B4p/B4l).
            mean_f = local_ink_grid.mean(dim=(2, 3), keepdim=True)
            var_f = ((local_ink_grid - mean_f) * (local_ink_grid - mean_f)).mean(dim=(2, 3), keepdim=True)
            std_f = torch.sqrt(var_f.clamp(min=0.0))
            denom = (mean_f + 2.5 * std_f).clamp(min=1e-4)
            local_ink_norm = (local_ink_grid / denom).clamp(0.0, 1.0)
            score = saliency_prob + torch.sigmoid(r.ink_prior_scale) * local_ink_norm
        else:
            score = saliency_prob

        bg_q_proj = F.linear(r.bg_queries, r.bg_key_proj.weight.t())  # (1, M, D)
        if self.tokens_4d:
            # 4D outputs keep every axis <= max(H_m, W_m, D) << 16,384 (ANE-safe on B4p/B4l).
            tokens_out = merged  # (1, h_m, w_m, D)
            score_out = score.squeeze(1)  # (1, h_m, w_m)
            bg_w = bg_q_proj.squeeze(0).unsqueeze(-1).unsqueeze(-1)  # (M, D, 1, 1)
            bg_logits_all = F.conv2d(merged_2d, bg_w) / math.sqrt(enc.d_model) - score  # (1, M, h_m, w_m)
            eff_paper_out = effective_paper_f.squeeze(1)  # (1, h_m, w_m)
        else:
            score_out = score.flatten(1)  # (1, N)
            tokens_out = merged_2d.permute(0, 2, 3, 1).reshape(1, h_m * w_m, enc.d_model)
            bg_logits_all = torch.bmm(bg_q_proj, tokens_out.transpose(1, 2)) / math.sqrt(enc.d_model)
            bg_logits_all = bg_logits_all - score_out.unsqueeze(1)
            eff_paper_out = effective_paper_f.flatten(1)
        if prose_outs:
            return (tokens_out, score_out, bg_logits_all, eff_paper_out, *prose_outs)
        return tokens_out, score_out, bg_logits_all, eff_paper_out


class UniOMRv2NpuGlobalEncoderONNX(nn.Module):
    """Grid-independent, TopK/Loop-free static NPU global encoder wrapper.

    Inputs (ALL static shapes):
      - ``routed_tokens``: float32/float16 ``(1, K_bucket, D)``
      - ``routed_coords_page``: float32 ``(1, K_bucket, 2)`` (normalized ``[0, 1]`` page coords)
      - ``pooled``: float32/float16 ``(1, n_bg, D)`` (host 4-row masked-softmax background summaries)
      - ``enc_valid_len``: int32 ``(1,)`` (``k_actual + n_bg``)
      - ``scale_id``: int32 ``(1,)`` (``0`` global/thumb, ``1`` band)
    Outputs:
      - ``cross_k_0..L-1``, ``cross_v_0..L-1`` (and optional ``sys_count_pred``)
    """

    def __init__(self, enc_onnx: UniOMRv2EncoderONNX, k_bucket: int, attn_chunk_q: int = 256) -> None:
        super().__init__()
        self.enc = enc_onnx
        self.k_bucket = int(k_bucket)
        self.attn_chunk_q = int(attn_chunk_q)
        self.n_bg = int(enc_onnx.router.n_bg_summary)
        if self.n_bg > 0:
            self.register_buffer(
                "bg_arange_i",
                torch.arange(self.n_bg, dtype=torch.long).view(1, self.n_bg, 1),
                persistent=False,
            )

    def forward(
        self,
        routed_tokens: torch.Tensor,
        routed_coords_page: torch.Tensor,
        pooled: torch.Tensor,
        enc_valid_len: torch.Tensor,
        scale_id: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        enc = self.enc
        r = enc.router
        # Apply bg_val_proj + bg_out_norm inside ONNX (weights shared in enc_weights.bin)
        bg_tokens = _rms_norm_onnx(
            r.bg_val_proj(pooled), r.bg_out_norm.weight, r.bg_out_norm.eps
        )
        # Scatter bg_tokens into routed_tokens at [enc_valid_len - n_bg .. enc_valid_len - 1]
        # (matching web/v2_runtime.js:npuHostRouteAndPool so bg_tokens sit inside valid_limit).
        if self.n_bg > 0:
            bg_start = (enc_valid_len.to(torch.long) - self.n_bg).clamp(
                min=0, max=max(0, self.k_bucket - self.n_bg)
            )
            bg_idx = (bg_start.view(1, 1, 1) + self.bg_arange_i).expand(1, self.n_bg, enc.d_model)
            tokens_in = routed_tokens.scatter(1, bg_idx, bg_tokens.to(routed_tokens.dtype))
        else:
            tokens_in = routed_tokens
        scale_emb = getattr(enc, "scale_id_emb", None)
        if scale_emb is not None:
            tokens_in = tokens_in + scale_emb(scale_id.to(torch.long)).view(1, 1, enc.d_model).to(tokens_in.dtype)
        else:
            # Keep scale_id input live with zero numerical effect for pre-scale_id checkpoints
            tokens_in = tokens_in + (scale_id.to(tokens_in.dtype) * 0.0).view(1, 1, 1)

        mem_post_merger = tokens_in
        y_denom: Any = 1.0
        x_denom: Any = 1.0
        pos2d = enc.pos2d_proj(enc._sinusoidal_pos2d_onnx(routed_coords_page, y_denom, x_denom))
        cos2d, sin2d = enc._rope2d_onnx(routed_coords_page, y_denom, x_denom)

        coord_feat: Optional[torch.Tensor] = None
        if enc.use_coordkey and enc.coord_mlp is not None:
            y_norm = routed_coords_page[..., 0]
            x_norm = routed_coords_page[..., 1]
            f = enc.coord_mlp.freqs
            fy = y_norm.unsqueeze(-1) * f
            fx = x_norm.unsqueeze(-1) * f
            feats = torch.cat(
                [y_norm.unsqueeze(-1), x_norm.unsqueeze(-1), fy.sin(), fy.cos(), fx.sin(), fx.cos()],
                dim=-1,
            ).to(mem_post_merger.dtype)
            coord_feat = enc.coord_mlp.fc2(F.silu(enc.coord_mlp.fc1(feats)))
            scale_coord_emb = getattr(enc, "scale_id_coord_emb", None)
            if scale_coord_emb is not None:
                coord_feat = coord_feat + scale_coord_emb(scale_id.to(torch.long)).view(1, 1, -1).to(coord_feat.dtype)

        mem = tokens_in + pos2d
        n_reg = enc.n_register_tokens
        if n_reg > 0 and enc.register_tokens is not None:
            reg = enc.register_tokens.to(mem.dtype)
            mem = torch.cat([reg, mem], dim=1)
            ones_c = torch.ones((1, 1, n_reg, enc.head_dim), dtype=cos2d.dtype)
            zeros_s = torch.zeros((1, 1, n_reg, enc.head_dim), dtype=sin2d.dtype)
            cos2d = torch.cat([ones_c, cos2d], dim=2)
            sin2d = torch.cat([zeros_s, sin2d], dim=2)

        total_l = n_reg + self.k_bucket
        col_idx = torch.arange(total_l, device=mem.device, dtype=torch.int64).view(1, 1, 1, total_l)
        valid_limit = (enc_valid_len.to(torch.int64) + n_reg).view(1, 1, 1, 1)
        key_pad_bias = (col_idx >= valid_limit).to(mem.dtype) * (-1e4)

        n_global = len(enc.global_layers)
        mid_idx = max(0, (n_global // 2) - 1)
        mem_global_mid = mem_post_merger
        for i, layer in enumerate(enc.global_layers):
            h = _rms_norm_onnx(mem, layer.norm1.weight, layer.norm1.eps)
            sa = layer.self_attn
            q, k, v = sa.qkv_proj(h).chunk(3, dim=-1)
            q = _rms_norm_onnx(
                q.reshape(1, total_l, enc.n_heads, enc.head_dim), sa.q_norm.weight, sa.q_norm.eps
            ).transpose(1, 2)
            k = _rms_norm_onnx(
                k.reshape(1, total_l, enc.n_heads, enc.head_dim), sa.k_norm.weight, sa.k_norm.eps
            ).transpose(1, 2)
            v = v.reshape(1, total_l, enc.n_heads, enc.head_dim).transpose(1, 2)
            q, k = _apply_rope(q, k, cos2d, sin2d)
            sa_ht = getattr(sa, "head_temp", None)
            if sa_ht is not None:
                q = q * sa_ht.to(q.dtype)
            sa_out = _static_chunked_sdpa_onnx(q, k, v, chunk_q=self.attn_chunk_q, key_pad_bias=key_pad_bias)
            sa_out = sa_out.transpose(1, 2).contiguous().reshape(1, total_l, enc.d_model)
            mem = mem + sa.o_proj(sa_out)
            h2 = _rms_norm_onnx(mem, layer.norm2.weight, layer.norm2.eps)
            gate, up = layer.ffn.w_gate_up(h2).chunk(2, dim=-1)
            mem = mem + layer.ffn.w_down(F.silu(gate) * up)
            if i == mid_idx:
                mem_global_mid = mem[:, n_reg:, :] if n_reg > 0 else mem

        if n_reg > 0:
            mem = mem[:, n_reg:, :]
        mem_final = _rms_norm_onnx(mem, enc.enc_norm.weight, enc.enc_norm.eps) + pos2d
        extra_outs: List[torch.Tensor] = (
            [_sys_count_head_onnx(enc.sys_count_head, mem_final, enc_valid_len=enc_valid_len)]
            if enc.sys_count_head is not None
            else []
        )

        level_mems = (mem_post_merger, mem_global_mid)
        cross_ks: List[torch.Tensor] = []
        cross_vs: List[torch.Tensor] = []
        if enc.use_kv_route:
            n_units = len(enc.yoco_cross_banks) if enc.use_yoco else enc.n_dec_layers
            bank_ks: List[torch.Tensor] = []
            bank_vs: List[torch.Tensor] = []
            cross_v0: Optional[torch.Tensor] = None
            for u in range(n_units):
                ds_idx = (
                    int(enc.deepstack_bank_map[u])
                    if (enc.deepstack_bank_map and u < len(enc.deepstack_bank_map))
                    else (u if u < len(enc.deepstack_fusions) else -1)
                )
                if 0 <= ds_idx < len(enc.deepstack_fusions):
                    ds = enc.deepstack_fusions[ds_idx]
                    layer_mem = mem_final + torch.tanh(ds.gate) * ds.proj(
                        _rms_norm_onnx(level_mems[ds_idx], ds.norm.weight, ds.norm.eps)
                    )
                else:
                    layer_mem = mem_final
                ca = enc.unit_cross_attns[u]
                k_o, v_o = ca.compute_kv(layer_mem, coord_feat=coord_feat, v0=cross_v0)
                if u == 0:
                    cross_v0 = v_o
                bank_ks.append(k_o)
                bank_vs.append(v_o)
            if enc.use_yoco:
                for b in enc.cross_bank_of_layer:
                    cross_ks.append(bank_ks[b])
                    cross_vs.append(bank_vs[b])
            else:
                cross_ks = bank_ks
                cross_vs = bank_vs
            return tuple(cross_ks + cross_vs + extra_outs)

        for idx in range(enc.n_dec_layers):
            if idx < len(enc.deepstack_fusions):
                ds = enc.deepstack_fusions[idx]
                delta = ds.proj(_rms_norm_onnx(level_mems[idx], ds.norm.weight, ds.norm.eps))
                layer_mem = mem_final + torch.tanh(ds.gate) * delta
            else:
                layer_mem = mem_final
            ck = _rms_norm_onnx(
                enc.cross_k_projs[idx](layer_mem).reshape(1, self.k_bucket, enc.n_kv_heads, enc.head_dim),
                enc.cross_k_norms[idx].weight,
                enc.cross_k_norms[idx].eps,
            ).transpose(1, 2)
            cv = enc.cross_v_projs[idx](layer_mem).reshape(1, self.k_bucket, enc.n_kv_heads, enc.head_dim).transpose(1, 2)
            cross_ks.append(ck)
            cross_vs.append(cv)
        return tuple(cross_ks + cross_vs + extra_outs)


def _narrow_npu_int64_to_int32(proto: Any) -> int:
    """Narrow INT64 graph inputs (e.g. token_ids, step_pos) to INT32 for CoreML ANE / QNN HTP."""
    from onnx import TensorProto, helper

    changed = 0
    new_casts = []
    for vi in proto.graph.input:
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.INT64:
            vi.type.tensor_type.elem_type = TensorProto.INT32
            i64_name = f"{vi.name}__i64_internal"
            for n in proto.graph.node:
                for idx, inp in enumerate(n.input):
                    if inp == vi.name:
                        n.input[idx] = i64_name
            new_casts.append(
                helper.make_node(
                    "Cast",
                    [vi.name],
                    [i64_name],
                    name=f"Cast_{vi.name}_i32_to_i64",
                    to=TensorProto.INT64,
                )
            )
            changed += 1
    if new_casts:
        for idx, c in enumerate(new_casts):
            proto.graph.node.insert(idx, c)
    return changed


def _pack_deduplicated_external_data(
    onnx_paths: Sequence[Path],
    bin_path: Path,
    *,
    min_bytes: int = 1024,
    ir_version: int = 9,
) -> int:
    """Pack weight initializers across ``onnx_paths`` into one deduplicated ``bin_path``."""
    import hashlib
    import onnx
    from onnx import TensorProto, numpy_helper

    bin_name = bin_path.name
    seen_offsets: Dict[str, Tuple[int, int]] = {}
    chunks: List[bytes] = []
    cursor = 0
    dedup_count = 0

    for p in onnx_paths:
        proto = onnx.load(str(p))
        for init in proto.graph.initializer:
            raw = init.raw_data if init.raw_data else numpy_helper.to_array(init).tobytes()
            if len(raw) < min_bytes:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen_offsets:
                offset, length = seen_offsets[digest]
                dedup_count += 1
            else:
                offset = cursor
                length = len(raw)
                seen_offsets[digest] = (offset, length)
                chunks.append(raw)
                cursor += length
            init.ClearField("raw_data")
            init.ClearField("float_data")
            init.ClearField("int32_data")
            init.ClearField("int64_data")
            init.ClearField("double_data")
            init.ClearField("uint64_data")
            init.data_location = TensorProto.EXTERNAL
            del init.external_data[:]
            for k, v in (("location", bin_name), ("offset", str(offset)), ("length", str(length))):
                entry = init.external_data.add()
                entry.key = k
                entry.value = v
        proto.ir_version = int(ir_version)
        onnx.save(proto, str(p))

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = bin_path.with_name(bin_path.name + ".tmp")
    with tmp_bin.open("wb") as f:
        for ch in chunks:
            f.write(ch)
    os.replace(tmp_bin, bin_path)
    return dedup_count


def _quantize_webgpu_fp16_int4(
    fp32_path: Path,
    out_path: Path,
    *,
    block_size: int = 64,
    is_symmetric: bool = True,
    compress_conv_int8: bool = True,
    fp16_io_names: Optional[Sequence[str]] = None,
    ir_version: int = 9,
) -> None:
    """Safari-safe opset-19 W4A16 WebGPU quantization (FP16 mixed + symmetric INT4 MatMulNBits + FP16-scale Conv INT8)."""
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    fp16_tmp = out_path.with_name(out_path.name + ".fp16.tmp")
    try:
        ok = _convert_fp16_mixed(fp32_path, fp16_tmp, fp16_io_names=fp16_io_names, ir_version=ir_version)
        src_for_q = fp16_tmp if ok else fp32_path

        proto = onnx.load(str(src_for_q))
        nodes_to_exclude = [
            n.name
            for n in proto.graph.node
            if n.name
            and any(
                tag in n.name.lower()
                for tag in ("lm_head", "router", "coord_mlp", "prose_layout_head")
            )
        ]

        quantizer = MatMulNBitsQuantizer(
            model=str(src_for_q),
            bits=4,
            block_size=int(block_size),
            is_symmetric=bool(is_symmetric),
            accuracy_level=4,
            nodes_to_exclude=nodes_to_exclude,
        )
        quantizer.process()
        if compress_conv_int8:
            _compress_weights_int8_dequant(quantizer.model.model, op_types=("Conv",), min_elems=256)
        quantizer.model.model.ir_version = int(ir_version)
        quantizer.model.save_model_to_file(str(out_path))
    finally:
        fp16_tmp.unlink(missing_ok=True)


def calibrate_head_temp(
    model: uni_omr_v2.UniOMRv2Net,
    *,
    steps: int = 40,
    device: Optional[str] = None,
) -> int:
    """Populate encoder & decoder ``head_temp`` buffers (defaulting missing encoder keys to 1.0)."""
    calibrated = 0
    for name, mod in model.named_modules():
        if hasattr(mod, "qkv_proj") and hasattr(mod, "q_norm") and not hasattr(mod, "head_temp"):
            n_heads = int(getattr(mod, "n_heads", getattr(model.cfg, "n_heads", 1)))
            mod.register_buffer("head_temp", torch.ones(1, n_heads, 1, 1, dtype=torch.float32))
            calibrated += 1
        elif getattr(mod, "head_temp", None) is not None:
            calibrated += 1
    return calibrated


def export_v2_bundle(
    ckpt_path: Optional[Path],
    out_dir: Path,
    *,
    targets: Sequence[str] = ("webgpu", "npu"),
    opset_webgpu: int = 19,
    opset_npu: int = 17,
    calibrate_head_temp_flag: bool = False,
    strip_bd3: bool = True,
    block_size: int = 64,
    is_symmetric: bool = True,
    npu_buckets: Optional[Dict[str, Tuple[int, int]]] = None,
    npu_k_buckets: Sequence[int] = (512, 1024, 3072, 4096),
    npu_kv_max_len: int = 4224,
    npu_dec_t: int = 4,
    npu_attn_chunk_q: int = 64,
    npu_dec_buckets: Optional[Dict[str, Tuple[int, int]]] = None,
    npu_export_dec_s: bool = False,
    npu_tokens_4d: bool = False,
    dummy_hw: Tuple[int, int] = (128, 128),
    use_chunked_sdpa: bool = True,
    export_sys_count_head: bool = True,
    export_prose_head: bool = True,
) -> Dict[str, Any]:
    """Export schema_version=3 unified bundle (opset-19 W4A16 WebGPU + opset-17 TopK/Loop-free INT8 NPU)."""
    import onnx

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, cfg, meta = load_v2_model(
        ckpt_path=Path(ckpt_path) if ckpt_path is not None else None,
        tiny_test=(ckpt_path is None),
        keep_sys_count_head=export_sys_count_head,
        keep_prose_head=export_prose_head,
    )
    if strip_bd3 and hasattr(model, "bd3_repair_head"):
        model.bd3_repair_head = None
    if calibrate_head_temp_flag:
        calibrate_head_temp(model)
    model.eval()

    n_dec = int(cfg.n_dec_layers)
    n_heads = int(cfg.n_heads)
    head_dim = int(cfg.d_model) // n_heads
    self_kv_heads = _yoco_self_kv_heads(cfg)
    cross_kv_heads = _yoco_cross_kv_heads(cfg)
    cross_k_pack_heads, cross_k_pack_width = _cross_k_pack_dims(cfg)
    n_mtp_heads = len(model.mtp_heads)
    mtp_k = n_mtp_heads + 1
    yoco_cross_banks = list(getattr(model, "yoco_cross_banks", ()) or getattr(cfg, "yoco_cross_banks", ()) or ())
    n_self_banks = int(getattr(model, "_n_self_banks", n_dec))
    n_cross_banks = len(yoco_cross_banks) if yoco_cross_banks else n_dec

    stage_expand_raw = getattr(cfg, "stage_expand", None)
    if stage_expand_raw is not None:
        stage_expand = [float(x) for x in stage_expand_raw]
    else:
        bexp = float(getattr(cfg, "backbone_expand", 2.0))
        stage_expand = [bexp, bexp, bexp, bexp]

    kv_io_names = (
        [f"cross_k_{i}" for i in range(n_dec)]
        + [f"cross_v_{i}" for i in range(n_dec)]
        + [f"past_k_{i}" for i in range(n_dec)]
        + [f"past_v_{i}" for i in range(n_dec)]
        + [f"present_k_{i}" for i in range(n_dec)]
        + [f"present_v_{i}" for i in range(n_dec)]
    )

    target_entries: Dict[str, Any] = {}

    for target in targets:
        if target == "webgpu":
            wg_dir = out_dir / "webgpu"
            wg_dir.mkdir(parents=True, exist_ok=True)
            enc_wrapper = UniOMRv2EncoderONNX(
                model,
                use_chunked_sdpa=bool(use_chunked_sdpa),
                attn_chunk_q=256,
                static_hw=None,
                static_k_mem=None,
                export_sys_count_head=export_sys_count_head,
                export_prose_head=export_prose_head,
            ).eval()
            dec_wrapper = UniOMRv2DecoderDynamicONNX(model).eval()
            has_sys_count_head = enc_wrapper.sys_count_head is not None
            has_prose_layout_head_wg = enc_wrapper.prose_layout_head is not None
            has_upgear_head_wg = enc_wrapper.upgear_head is not None
            has_system_ribbon_head_wg = enc_wrapper.system_ribbon_head is not None
            has_query_spatial_bias_wg = dec_wrapper.use_query_spatial_bias
            has_text_mode_gate = dec_wrapper.text_mode_gate is not None

            enc_fp32 = wg_dir / "encoder_fp32.onnx"
            dec_fp32 = wg_dir / "decoder_fp32.onnx"
            enc_final = wg_dir / "encoder.onnx"
            dec_final = wg_dir / "decoder.onnx"
            try:
                dummy_img = torch.rand(1, 3, dummy_hw[0], dummy_hw[1], dtype=torch.float32)
                enc_kv_out = [f"cross_k_{i}" for i in range(n_dec)] + [f"cross_v_{i}" for i in range(n_dec)]
                enc_out_names = (
                    enc_kv_out
                    + (["sys_count_pred"] if has_sys_count_head else [])
                    + (list(PROSE_LAYOUT_OUTPUT_NAMES) if has_prose_layout_head_wg else [])
                    + (["upgear_pred"] if has_upgear_head_wg else [])
                    + (["system_ribbons"] if has_system_ribbon_head_wg else [])
                    + (["mem_y_norm"] if has_query_spatial_bias_wg else [])
                )
                enc_dyn: Dict[str, Dict[int, str]] = {
                    "image": {2: "height", 3: "width"},
                    **{k: {2: "n_mem"} for k in enc_kv_out},
                }
                if has_prose_layout_head_wg:
                    enc_dyn["prose_heatmap"] = {2: "h8", 3: "w8"}
                    enc_dyn["prose_boxes_norm"] = {1: "h8", 2: "w8"}
                    enc_dyn["prose_orient_logits"] = {1: "h8", 2: "w8"}
                if has_query_spatial_bias_wg:
                    enc_dyn["mem_y_norm"] = {1: "n_mem"}
                has_scale_id_wg = bool(getattr(enc_wrapper, "has_scale_id", False))
                enc_args_wg: Tuple[torch.Tensor, ...] = (
                    (dummy_img, torch.zeros(1, dtype=torch.long)) if has_scale_id_wg else (dummy_img,)
                )
                enc_in_names_wg = ["image", "scale_id"] if has_scale_id_wg else ["image"]
                with torch.no_grad():
                    torch.onnx.export(
                        enc_wrapper, enc_args_wg, str(enc_fp32),
                        input_names=enc_in_names_wg, output_names=enc_out_names,
                        dynamic_axes=enc_dyn, opset_version=int(opset_webgpu),
                        do_constant_folding=True, dynamo=False,
                    )

                bos_id = cfg.resolved_bos_id()
                dummy_toks = torch.full((1, 4), bos_id, dtype=torch.long)
                dummy_pos = torch.tensor([2], dtype=torch.long)
                dummy_past_ks = [torch.zeros(1, self_kv_heads, 3, head_dim, dtype=torch.float32) for _ in range(n_dec)]
                dummy_past_vs = [torch.zeros(1, self_kv_heads, 3, head_dim, dtype=torch.float32) for _ in range(n_dec)]
                dummy_cross_ks = [torch.zeros(1, cross_k_pack_heads, 16, cross_k_pack_width, dtype=torch.float32) for _ in range(n_dec)]
                dummy_cross_vs = [torch.zeros(1, cross_kv_heads, 16, head_dim, dtype=torch.float32) for _ in range(n_dec)]
                dec_in_names = (
                    ["token_ids", "step_pos"]
                    + [f"past_k_{i}" for i in range(n_dec)] + [f"past_v_{i}" for i in range(n_dec)]
                    + [f"cross_k_{i}" for i in range(n_dec)] + [f"cross_v_{i}" for i in range(n_dec)]
                    + (["mem_y_norm"] if has_query_spatial_bias_wg else [])
                )
                mtp_out_names = [f"mtp_logits_{i}" for i in range(n_mtp_heads)]
                dec_out_names = (
                    ["logits"] + mtp_out_names
                    + [f"present_k_{i}" for i in range(n_dec)] + [f"present_v_{i}" for i in range(n_dec)]
                    + (["text_gate_prob"] if has_text_mode_gate else [])
                )
                dec_dyn: Dict[str, Dict[int, str]] = {"token_ids": {1: "seq_len"}, "logits": {1: "seq_len"}}
                if has_query_spatial_bias_wg:
                    dec_dyn["mem_y_norm"] = {1: "n_mem"}
                if has_text_mode_gate:
                    dec_dyn["text_gate_prob"] = {1: "seq_len"}
                for mn in mtp_out_names:
                    dec_dyn[mn] = {1: "seq_len"}
                for i in range(n_dec):
                    dec_dyn[f"past_k_{i}"] = {2: "past_len"}
                    dec_dyn[f"past_v_{i}"] = {2: "past_len"}
                    dec_dyn[f"cross_k_{i}"] = {2: "n_mem"}
                    dec_dyn[f"cross_v_{i}"] = {2: "n_mem"}
                    dec_dyn[f"present_k_{i}"] = {2: "total_len"}
                    dec_dyn[f"present_v_{i}"] = {2: "total_len"}
                dec_args_wg: Tuple[torch.Tensor, ...] = (
                    dummy_toks, dummy_pos, *dummy_past_ks, *dummy_past_vs, *dummy_cross_ks, *dummy_cross_vs,
                    *([torch.zeros(1, 16, dtype=torch.float32)] if has_query_spatial_bias_wg else []),
                )
                with torch.no_grad():
                    torch.onnx.export(
                        dec_wrapper,
                        dec_args_wg,
                        str(dec_fp32), input_names=dec_in_names, output_names=dec_out_names,
                        dynamic_axes=dec_dyn, opset_version=int(opset_webgpu),
                        do_constant_folding=True, dynamo=False,
                    )

                _quantize_webgpu_fp16_int4(
                    enc_fp32, enc_final, block_size=block_size, is_symmetric=is_symmetric,
                    compress_conv_int8=True, fp16_io_names=kv_io_names, ir_version=9,
                )
                _quantize_webgpu_fp16_int4(
                    dec_fp32, dec_final, block_size=block_size, is_symmetric=is_symmetric,
                    compress_conv_int8=False, fp16_io_names=kv_io_names, ir_version=9,
                )
            finally:
                enc_fp32.unlink(missing_ok=True)
                dec_fp32.unlink(missing_ok=True)

            enc_bytes = enc_final.stat().st_size
            dec_bytes = dec_final.stat().st_size
            target_entries["webgpu"] = {
                "target": "webgpu",
                "encoder_file": "webgpu/encoder.onnx",
                "decoder_file": "webgpu/decoder.onnx",
                "encoder_bytes": enc_bytes,
                "decoder_bytes": dec_bytes,
                "total_bytes": enc_bytes + dec_bytes,
                "opset": int(opset_webgpu),
                "ir_version": 9,
                "int_dtype": "int64",
                "kv_dtype": "float16",
                "quant_format": "fp16_int4",
                "is_symmetric": bool(is_symmetric),
                "kv_mode": "dynamic_slice",
                "chunked_sdpa_q": 256 if enc_wrapper.use_chunked_sdpa else 0,
                "mtp_k": mtp_k,
                "n_dec_layers": n_dec,
                "d_model": int(cfg.d_model),
                "n_heads": n_heads,
                "n_kv_heads": int(self_kv_heads),
                "self_kv_heads": int(self_kv_heads),
                "cross_kv_heads": int(cross_kv_heads),
                "head_dim": head_dim,
                "has_text_mode_gate": has_text_mode_gate,
                "has_sys_count_head": has_sys_count_head,
                "has_prose_layout_head": has_prose_layout_head_wg,
                "prose_layout_outputs": list(PROSE_LAYOUT_OUTPUT_NAMES) if has_prose_layout_head_wg else [],
            }

        elif target == "webgpu_fp16":
            wg_chunk_q = int(webgpu_chunked_sdpa_q)
            use_wg_chunked = wg_chunk_q > 0
            entry = _export_dynamic_target(
                model,
                cfg,
                out_dir / "webgpu_fp16",
                target_name="webgpu_fp16",
                opset=opset,
                use_chunked_sdpa=use_wg_chunked,
                attn_chunk_q=wg_chunk_q if use_wg_chunked else attn_chunk_q,
                quantize=quantize,
                quant_mode="fp16",
                block_size=block_size,
                is_symmetric=is_symmetric,
                dummy_hw=dummy_hw,
                export_sys_count_head=export_sys_count_head,
                export_prose_head=export_prose_head,
                exclude_encoder_conv_from_int8=exclude_encoder_conv_from_int8,
            )
        elif target == "npu":
            npu_dir = out_dir / "npu"
            npu_dir.mkdir(parents=True, exist_ok=True)
            buckets = npu_buckets or {
                "S_1024x768": (1024, 768),
                "B1": (1408, 1024),
                "B2": (1664, 1152),
                "B3": (1152, 1664),
                "Thumb": (512, 512),
                "B4p": (896, 2496),
                "B4l": (704, 3072),
            }
            stem_routers_map: Dict[str, str] = {}
            stem_paths: List[Path] = []
            has_prose_layout_head_npu = False
            for bname, (bh, bw) in buckets.items():
                enc_base = UniOMRv2EncoderONNX(
                    model, use_chunked_sdpa=True, static_hw=(bh, bw),
                    static_k_mem=max(npu_k_buckets), export_sys_count_head=export_sys_count_head,
                    export_prose_head=export_prose_head,
                ).eval()
                has_prose_layout_head_npu = enc_base.prose_layout_head is not None
                stem_mod = UniOMRv2NpuStemRouterONNX(
                    enc_base, static_hw=(bh, bw), tokens_4d=bool(npu_tokens_4d)
                ).eval()
                stem_out_names = (
                    ["tokens_flat", "score_flat", "bg_logits_all", "effective_paper"]
                    + (list(PROSE_LAYOUT_OUTPUT_NAMES) if has_prose_layout_head_npu else [])
                )
                raw_p = npu_dir / f"npu_stem_router_{bname}_fp32.onnx"
                q_p = npu_dir / f"npu_stem_router_{bname}_q.onnx"
                out_p = npu_dir / f"npu_stem_router_{bname}.onnx"
                try:
                    with torch.no_grad():
                        torch.onnx.export(
                            stem_mod,
                            (
                                torch.rand(1, 3, bh, bw, dtype=torch.float32),
                                torch.tensor([0.9], dtype=torch.float32),
                                torch.tensor([[bh, bw]], dtype=torch.int32),
                            ),
                            str(raw_p),
                            input_names=["image", "p90_luma", "content_hw_px"],
                            output_names=stem_out_names,
                            dynamic_axes=None,
                            opset_version=int(opset_npu),
                            do_constant_folding=True,
                            dynamo=False,
                        )
                    _quantize_npu_int8_dequant(raw_p, q_p)
                    ok = _convert_fp16_mixed(
                        q_p, out_p,
                        fp16_io_names=["tokens_flat", "effective_paper"],
                        ir_version=9,
                    )
                    if not ok:
                        proto = onnx.load(str(q_p))
                        proto.ir_version = 9
                        onnx.save(proto, str(out_p))
                finally:
                    raw_p.unlink(missing_ok=True)
                    q_p.unlink(missing_ok=True)
                stem_routers_map[bname] = f"npu/{out_p.name}"
                stem_paths.append(out_p)

            _pack_deduplicated_external_data(stem_paths, npu_dir / "stem_weights.bin", ir_version=9)

            global_encoders_map: Dict[str, str] = {}
            enc_paths: List[Path] = []
            has_sys_count_head = False
            n_bg = int(model.encoder.router.n_bg_summary)
            for kb in npu_k_buckets:
                kb_int = int(kb)
                enc_base = UniOMRv2EncoderONNX(
                    model, use_chunked_sdpa=True, static_hw=next(iter(buckets.values())),
                    static_k_mem=kb_int, export_sys_count_head=export_sys_count_head,
                ).eval()
                has_sys_count_head = enc_base.sys_count_head is not None
                genc_mod = UniOMRv2NpuGlobalEncoderONNX(
                    enc_base, k_bucket=kb_int, attn_chunk_q=int(npu_attn_chunk_q)
                ).eval()
                raw_p = npu_dir / f"npu_global_enc_K{kb_int}_fp32.onnx"
                q_p = npu_dir / f"npu_global_enc_K{kb_int}_q.onnx"
                out_p = npu_dir / f"npu_global_enc_K{kb_int}.onnx"
                enc_out_names = (
                    [f"cross_k_{i}" for i in range(n_dec)]
                    + [f"cross_v_{i}" for i in range(n_dec)]
                    + (["sys_count_pred"] if has_sys_count_head else [])
                )
                try:
                    with torch.no_grad():
                        torch.onnx.export(
                            genc_mod,
                            (
                                torch.zeros(1, kb_int, int(cfg.d_model), dtype=torch.float32),
                                torch.zeros(1, kb_int, 2, dtype=torch.float32),
                                torch.zeros(1, n_bg, int(cfg.d_model), dtype=torch.float32),
                                torch.tensor([kb_int], dtype=torch.int32),
                                torch.tensor([0], dtype=torch.int32),
                            ),
                            str(raw_p),
                            input_names=["routed_tokens", "routed_coords_page", "pooled", "enc_valid_len", "scale_id"],
                            output_names=enc_out_names,
                            dynamic_axes=None,
                            opset_version=int(opset_npu),
                            do_constant_folding=True,
                            dynamo=False,
                        )
                    _quantize_npu_int8_dequant(raw_p, q_p)
                    ok = _convert_fp16_mixed(
                        q_p, out_p,
                        fp16_io_names=["routed_tokens", "pooled"] + kv_io_names,
                        ir_version=9,
                    )
                    if not ok:
                        proto = onnx.load(str(q_p))
                        proto.ir_version = 9
                        onnx.save(proto, str(out_p))
                finally:
                    raw_p.unlink(missing_ok=True)
                    q_p.unlink(missing_ok=True)
                global_encoders_map[f"K{kb_int}"] = f"npu/{out_p.name}"
                enc_paths.append(out_p)

            _pack_deduplicated_external_data(enc_paths, npu_dir / "enc_weights.bin", ir_version=9)

            max_k_dec = max(int(k) for k in npu_k_buckets)
            bos_id = cfg.resolved_bos_id()
            dec_in_names = (
                ["token_ids", "step_pos", "cross_valid_len"]
                + [f"past_k_{i}" for i in range(n_dec)] + [f"past_v_{i}" for i in range(n_dec)]
                + [f"cross_k_{i}" for i in range(n_dec)] + [f"cross_v_{i}" for i in range(n_dec)]
            )
            mtp_out_names = [f"mtp_logits_{i}" for i in range(n_mtp_heads)]
            has_text_mode_gate = False

            def _export_npu_decoder_bucket(
                out_path: Path,
                cross_k_cap: int,
                kv_len_cap: int,
            ) -> bool:
                dec_wrapper = UniOMRv2DecoderNPUONNX(
                    model, kv_max_len=int(kv_len_cap), static_t=int(npu_dec_t),
                    cross_k_max=int(cross_k_cap),
                ).eval()
                has_tmg = dec_wrapper.text_mode_gate is not None
                dec_raw = out_path.with_name(out_path.stem + "_fp32.onnx")
                dec_q = out_path.with_name(out_path.stem + "_q.onnx")
                dummy_toks = torch.full((1, int(npu_dec_t)), bos_id, dtype=torch.long)
                dummy_pos = torch.tensor([0], dtype=torch.long)
                dummy_cross_valid_len = torch.tensor([int(cross_k_cap)], dtype=torch.long)
                dummy_past_ks = [torch.zeros(1, self_kv_heads, int(kv_len_cap), head_dim, dtype=torch.float32) for _ in range(n_dec)]
                dummy_past_vs = [torch.zeros(1, self_kv_heads, int(kv_len_cap), head_dim, dtype=torch.float32) for _ in range(n_dec)]
                dummy_cross_ks = [torch.zeros(1, cross_k_pack_heads, int(cross_k_cap), cross_k_pack_width, dtype=torch.float32) for _ in range(n_dec)]
                dummy_cross_vs = [torch.zeros(1, cross_kv_heads, int(cross_k_cap), head_dim, dtype=torch.float32) for _ in range(n_dec)]
                dec_out_names = (
                    ["logits"] + mtp_out_names
                    + [f"present_k_{i}" for i in range(n_dec)] + [f"present_v_{i}" for i in range(n_dec)]
                    + (["text_gate_prob"] if has_tmg else [])
                )
                try:
                    with torch.no_grad():
                        torch.onnx.export(
                            dec_wrapper,
                            (dummy_toks, dummy_pos, dummy_cross_valid_len, *dummy_past_ks, *dummy_past_vs, *dummy_cross_ks, *dummy_cross_vs),
                            str(dec_raw), input_names=dec_in_names, output_names=dec_out_names,
                            dynamic_axes=None, opset_version=int(opset_npu),
                            do_constant_folding=True, dynamo=False,
                        )
                    _quantize_npu_int8_dequant(dec_raw, dec_q)
                    ok = _convert_fp16_mixed(dec_q, out_path, fp16_io_names=kv_io_names, ir_version=9)
                    dec_proto = onnx.load(str(out_path if ok else dec_q))
                    _narrow_npu_int64_to_int32(dec_proto)
                    dec_proto.ir_version = 9
                    onnx.save(dec_proto, str(out_path))
                finally:
                    dec_raw.unlink(missing_ok=True)
                    dec_q.unlink(missing_ok=True)
                return has_tmg

            dec_final = npu_dir / f"npu_decoder_K{max_k_dec}_T{int(npu_dec_t)}.onnx"
            has_text_mode_gate = _export_npu_decoder_bucket(dec_final, max_k_dec, int(npu_kv_max_len))

            extra_dec_buckets: Optional[Dict[str, Tuple[int, int]]] = (
                dict(npu_dec_buckets)
                if npu_dec_buckets is not None
                else ({"dec_S": (1024, 1024)} if npu_export_dec_s else None)
            )
            dec_buckets_map: Dict[str, str] = {}
            npu_external_data: List[str] = ["stem_weights.bin", "enc_weights.bin"]
            if extra_dec_buckets:
                dec_paths: List[Path] = [dec_final]
                for dname, (dk, dkv) in extra_dec_buckets.items():
                    dp = npu_dir / f"npu_decoder_{dname}_K{int(dk)}_KV{int(dkv)}_T{int(npu_dec_t)}.onnx"
                    _export_npu_decoder_bucket(dp, int(dk), int(dkv))
                    dec_buckets_map[dname] = f"npu/{dp.name}"
                    dec_paths.append(dp)
                _pack_deduplicated_external_data(dec_paths, npu_dir / "dec_weights.bin", ir_version=9)
                npu_external_data.append("dec_weights.bin")

            target_entries["npu"] = {
                "target": "npu",
                "stem_routers": stem_routers_map,
                "global_encoders": global_encoders_map,
                "decoder_file": f"npu/{dec_final.name}",
                "external_data": npu_external_data,
                "opset": int(opset_npu),
                "ir_version": 9,
                "int_dtype": "int32",
                "kv_dtype": "float16",
                "quant_format": "int8_dequantize_linear",
                "kv_mode": "static_ring_buffer",
                "static_k_mem": max_k_dec,
                "static_dec_t": int(npu_dec_t),
                "kv_max_len": int(npu_kv_max_len),
                "attn_chunk_q": int(npu_attn_chunk_q),
                "tokens_4d": bool(npu_tokens_4d),
                "mtp_k": mtp_k,
                "n_dec_layers": n_dec,
                "d_model": int(cfg.d_model),
                "n_heads": n_heads,
                "n_kv_heads": int(self_kv_heads),
                "self_kv_heads": int(self_kv_heads),
                "cross_kv_heads": int(cross_kv_heads),
                "head_dim": head_dim,
                "has_text_mode_gate": has_text_mode_gate,
                "has_sys_count_head": has_sys_count_head,
                "has_prose_layout_head": has_prose_layout_head_npu,
                "prose_layout_outputs": list(PROSE_LAYOUT_OUTPUT_NAMES) if has_prose_layout_head_npu else [],
            }
            if dec_buckets_map:
                target_entries["npu"]["decoders"] = dec_buckets_map

    vocab_meta = build_vocab_json_v2(cfg, ckpt_vocab=meta.get("vocab"), text_decoder_exported=False)
    _write_json_atomic(out_dir / "vocab.json", vocab_meta)

    stamp_bundle_license_metadata(out_dir)
    _refresh_target_entry_bytes(out_dir, target_entries)
    has_prose_layout_head = bool(export_prose_head) and (
        getattr(getattr(model, "encoder", None), "prose_layout_head", None) is not None
    )
    manifest: Dict[str, Any] = {
        "schema_version": 3,
        "arch": "uni_omr_v2",
        "opset": int(opset_webgpu if "webgpu" in targets else opset_npu),
        "vocab_file": "vocab.json",
        **UNIOMR_MANIFEST_LICENSE_FIELDS,
        "model": {
            "backbone_channels": [int(c) for c in cfg.backbone_channels],
            "stage_expand": stage_expand,
            "c1": int(cfg.backbone_channels[0]),
            "yoco_cross_banks": yoco_cross_banks,
            "n_self_banks": n_self_banks,
            "n_cross_banks": n_cross_banks,
            "d_model": int(cfg.d_model),
            "n_heads": n_heads,
            "n_kv_heads": int(self_kv_heads),
            "self_kv_heads": int(self_kv_heads),
            "cross_kv_heads": int(cross_kv_heads),
            "cross_k_pack_heads": int(cross_k_pack_heads),
            "cross_k_pack_width": int(cross_k_pack_width),
            "head_dim": head_dim,
            "n_axial_layers": int(cfg.n_axial_layers),
            "n_global_layers": int(cfg.n_global_layers),
            "n_dec_layers": n_dec,
            "vocab_size": int(cfg.vocab_size),
            "mtp_k": mtp_k,
            "max_mem_tokens": int(cfg.max_mem_tokens),
            "aniso_patch_merger": bool(getattr(cfg, "aniso_patch_merger", False)),
            **_prose_layout_head_meta(has_prose_layout_head),
        },
        "targets": target_entries,
    }
    _write_json_atomic(out_dir / "manifest.json", manifest)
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
        "--export-prose-head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Emit ProseLayoutHead outputs (prose_heatmap, prose_boxes_norm, prose_orient_logits) when model.encoder.prose_layout_head exists (default: True).",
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
    parser.add_argument(
        "--calibrate-head-temp",
        action="store_true",
        help="Run 40-step head_temp calibration (defaulting missing encoder head_temp to 1.0) before export.",
    )
    parser.add_argument(
        "--strip-bd3",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strip training-only bd3_repair_head before export (default: True).",
    )
    args = parser.parse_args()

    targets = parse_targets(args.targets)
    npu_hw = parse_hw(args.npu_hw)
    model, cfg, meta = load_v2_model(
        ckpt_path=args.ckpt,
        preset=args.preset,
        tiny_test=args.tiny_test,
        keep_sys_count_head=args.export_sys_count_head,
        keep_prose_head=args.export_prose_head,
    )
    if args.strip_bd3 and hasattr(model, "bd3_repair_head"):
        model.bd3_repair_head = None
    if args.calibrate_head_temp:
        calibrate_head_temp(model)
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
        export_prose_head=args.export_prose_head,
        exclude_encoder_conv_from_int8=args.exclude_encoder_conv_from_int8,
    )


if __name__ == "__main__":
    main()

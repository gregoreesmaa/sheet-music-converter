"""Surgical Structured-Neuron & Orthogonal Procrustes Warm-Start Projector.

Projects a trained ``iter29_s2`` (``pro200m``, ~198.8M params, 12 decoder layers,
12 cross-KV heads, 747-token vocab, 4 register tokens) checkpoint into
``UniOMRv2Config.v3_rebalanced_140m()`` (~144M params, 8 decoder layers, 6 cross-KV
heads, 750-token vocab, 8 register tokens, Two-Gear ``scale_id`` embeddings,
``p2_subpatch_pack=True``, and optional ``ProseLayoutHead`` weights) while
preserving Step-0 functional subspaces (``cos_sim = 0.81..0.99``).

Usage::

    python -u tmp-train/mvd/project_iter29_to_v3_140m.py \\
        --src D:\\tmp\\iter29-milestones\\step_004000_ema.pt \\
        --out D:\\tmp\\v3_140m_step0.pt \\
        [--prose-head-ckpt D:\\tmp\\prose_head.pt]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net, _diff_lambda_init  # noqa: E402


# Pair-aligned 12 -> 8 decoder layer map preserving:
#   - 100% owns_self_kv parity (even layers own self-KV)
#   - 100% (RoPE, NoPE) parity (NoPE at layers 3, 7 <-> teacher 3, 11)
#   - 100% ModeGate parity (last 4 layers 4..7 <-> teacher 8..11)
DECODER_LAYER_MAP: Tuple[int, ...] = (0, 1, 2, 3, 8, 9, 10, 11)

# Student cross-KV bank owner -> Teacher cross-KV bank owner (100% Q-KV subspace parity)
STUDENT_BANK_TO_TEACHER_BANK: Dict[int, int] = {
    0: 0,
    1: 0,
    3: 3,
    4: 7,
    6: 7,
    7: 7,
}

# Which student cross-KV bank each student decoder layer consumes
STUDENT_LAYER_TO_BANK: Dict[int, int] = {
    0: 0,
    1: 1,
    2: 1,
    3: 3,
    4: 4,
    5: 4,
    6: 6,
    7: 7,
}


def _extract_state_dict(ckpt: Any, path: Path) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Extract cleaned state_dict and raw metadata dict from a checkpoint."""
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected checkpoint dict at {path}, got {type(ckpt).__name__}")
    raw_sd: Optional[Dict[str, torch.Tensor]] = None
    for key in ("model", "ema_model", "state_dict", "model_state_dict"):
        cand = ckpt.get(key)
        if isinstance(cand, dict) and cand:
            raw_sd = cand
            break
    if raw_sd is None:
        # Allow bare state_dict
        if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            raw_sd = ckpt
        else:
            raise ValueError(f"No state_dict found in checkpoint {path}")
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        nk = k[10:] if k.startswith("_orig_mod.") else k
        cleaned[nk] = v.detach().cpu()
    return cleaned, ckpt


def _group_indices(c_old: int, c_new: int, groups: int = 16) -> torch.Tensor:
    """Per-GroupNorm channel placement preserving all 4 InceptionNeXt quarter-branches."""
    if c_old % groups != 0 or c_new % groups != 0:
        raise ValueError(f"Channel counts ({c_old}, {c_new}) must be divisible by groups={groups}")
    g_old = c_old // groups
    g_new = c_new // groups
    idx: List[int] = []
    for g in range(groups):
        base = g * g_new
        for i in range(g_old):
            idx.append(base + i)
    return torch.tensor(idx, dtype=torch.long)


def _pixel_unshuffle_indices(c_idx: torch.Tensor, r: int = 2) -> torch.Tensor:
    """Map channel indices through ``nn.PixelUnshuffle(r)`` (4x strided offsets for r=2)."""
    stride = r * r
    out: List[int] = []
    for c in c_idx.tolist():
        base = c * stride
        for off in range(stride):
            out.append(base + off)
    return torch.tensor(out, dtype=torch.long)


def _complement_indices(total: int, kept: torch.Tensor) -> torch.Tensor:
    """Return sorted indices in ``[0, total)`` not present in ``kept``."""
    mask = torch.ones(int(total), dtype=torch.bool)
    mask[kept] = False
    return torch.nonzero(mask, as_tuple=False).squeeze(-1)


WIDENED_OUTGOING_INIT_STD: float = 1e-4


def _orthogonal_procrustes(w_target: torch.Tensor, w_source: torch.Tensor) -> torch.Tensor:
    """Return orthogonal ``R`` maximizing ``tr(w_target^T R w_source)`` (aligns ``R @ w_source`` to ``w_target``)."""
    m = w_target.float() @ w_source.float().T
    u, _, vh = torch.linalg.svd(m, full_matrices=False)
    return u @ vh


def _proximal_ridge_update(
    h_sub: torch.Tensor,
    y_full: torch.Tensor,
    w_sub: torch.Tensor,
    ridge_scale: float = 0.05,
) -> torch.Tensor:
    """Solve ``min_W ||h_sub @ W.T - y_full||_F^2 + lam * ||W - w_sub||_F^2`` in float32."""
    h = h_sub.float()
    y = y_full.float()
    w0 = w_sub.float()
    residual = y - h @ w0.T  # (N, D_out)
    gram = h.T @ h  # (D_sub, D_sub)
    diag_mean = float(gram.diagonal().mean().item())
    lam = max(1e-4, ridge_scale * diag_mean)
    gram.diagonal().add_(lam)
    rhs = h.T @ residual  # (D_sub, D_out)
    try:
        l_chol = torch.linalg.cholesky(gram)
        delta_w_t = torch.cholesky_solve(rhs, l_chol)
    except RuntimeError:
        delta_w_t = torch.linalg.lstsq(gram, rhs).solution
    return (w0 + delta_w_t.T).to(w_sub.dtype)


def _project_pointwise_topk(
    pw1_src: torch.Tensor,
    pw2_src: torch.Tensor,
    k_hidden: int,
    seed: int = 0,
    ridge_scale: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Structured channel-importance top-k selection for ``pw1 -> GELU -> pw2`` + proximal ridge ``pw2``."""
    # pw1_src: (H_old, C_old, 1, 1), pw2_src: (C_old, H_old, 1, 1)
    w1 = pw1_src.squeeze(-1).squeeze(-1).float()  # (H_old, C_old)
    w2 = pw2_src.squeeze(-1).squeeze(-1).float()  # (C_old, H_old)
    imp = w2.norm(dim=0) * w1.norm(dim=1)
    top_idx = torch.topk(imp, k=k_hidden, largest=True).indices.sort().values

    w1_sub = w1[top_idx]  # (k_hidden, C_old)
    w2_sub = w2[:, top_idx]  # (C_old, k_hidden)

    # Synthetic unit-RMSNorm calibration batch for proximal ridge & cosine telemetry
    gen = torch.Generator().manual_seed(seed)
    c_in = w1.shape[1]
    n_cal = max(512, 4 * k_hidden)
    x_cal = torch.randn((n_cal, c_in), generator=gen, dtype=torch.float32)
    x_cal = x_cal * torch.rsqrt(x_cal.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    h_full = F.gelu(x_cal @ w1.T)
    y_full = h_full @ w2.T
    h_sub = h_full[:, top_idx]

    w2_new = _proximal_ridge_update(h_sub, y_full, w2_sub, ridge_scale=ridge_scale)

    # Evaluate on held-out probe batch
    x_probe = torch.randn((512, c_in), generator=gen, dtype=torch.float32)
    x_probe = x_probe * torch.rsqrt(x_probe.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    y_ref = F.gelu(x_probe @ w1.T) @ w2.T
    y_est = F.gelu(x_probe @ w1_sub.T) @ w2_new.T
    cos_val = float(F.cosine_similarity(y_ref.reshape(-1), y_est.reshape(-1), dim=0).item())

    return (
        w1_sub.unsqueeze(-1).unsqueeze(-1).to(pw1_src.dtype),
        w2_new.unsqueeze(-1).unsqueeze(-1).to(pw2_src.dtype),
        cos_val,
    )


def _project_swiglu_topk(
    w_gate_up_src: torch.Tensor,
    w_down_src: torch.Tensor,
    k_ff: int,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Structured neuron-importance top-k selection for SwiGLU + norm-preserving ``w_down`` rescale."""
    w1, w3 = w_gate_up_src.float().chunk(2, dim=0)  # each (d_ff_old, d_model)
    w2 = w_down_src.float()  # (d_model, d_ff_old)

    imp = w2.norm(dim=0) * torch.sqrt(w1.norm(dim=1) * w3.norm(dim=1) + 1e-12)
    top_idx = torch.topk(imp, k=k_ff, largest=True).indices.sort().values

    w1_sub = w1[top_idx]
    w3_sub = w3[top_idx]
    w2_sub = w2[:, top_idx]

    gen = torch.Generator().manual_seed(seed)
    d_model = w1.shape[1]
    x_cal = torch.randn((512, d_model), generator=gen, dtype=torch.float32)
    x_cal = x_cal * torch.rsqrt(x_cal.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

    h_full = F.silu(x_cal @ w1.T) * (x_cal @ w3.T)
    y_full = h_full @ w2.T
    y_sub = h_full[:, top_idx] @ w2_sub.T

    # Optimal scalar norm rescale (zero overfitting, preserves exact top-k direction)
    alpha = float(((y_full * y_sub).sum() / (y_sub.pow(2).sum() + 1e-8)).clamp(0.5, 2.0).item())
    w2_new = w2_sub * alpha

    # Evaluate on held-out probe batch
    x_probe = torch.randn((512, d_model), generator=gen, dtype=torch.float32)
    x_probe = x_probe * torch.rsqrt(x_probe.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    y_ref = (F.silu(x_probe @ w1.T) * (x_probe @ w3.T)) @ w2.T
    y_est = (F.silu(x_probe @ w1_sub.T) * (x_probe @ w3_sub.T)) @ w2_new.T
    cos_val = float(F.cosine_similarity(y_ref.reshape(-1), y_est.reshape(-1), dim=0).item())

    w_gate_up_new = torch.cat([w1_sub, w3_sub], dim=0).to(w_gate_up_src.dtype)
    return w_gate_up_new, w2_new.to(w_down_src.dtype), cos_val


def _place_gn(
    dst_w: torch.Tensor,
    dst_b: torch.Tensor,
    src_w: torch.Tensor,
    src_b: torch.Tensor,
    idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Place GroupNorm weight/bias at per-group indices with ``sqrt(C_old/C_new)`` variance compensation."""
    c_old = int(src_w.shape[0])
    c_new = int(dst_w.shape[0])
    scale = math.sqrt(float(c_old) / float(c_new))
    out_w = torch.zeros_like(dst_w)
    out_b = torch.zeros_like(dst_b)
    out_w[idx] = src_w.to(dst_w.dtype) * scale
    out_b[idx] = src_b.to(dst_b.dtype)
    return out_w, out_b


def _project_backbone(
    src_sd: Dict[str, torch.Tensor],
    dst_sd: Dict[str, torch.Tensor],
    dst_cfg: UniOMRv2Config,
) -> Dict[str, float]:
    """Project AnisotropicMusicBackbone (64,128,240,448) -> (64,192,320,512) with per-GroupNorm(16) placement."""
    metrics: Dict[str, float] = {}
    c1_old = int(src_sd["backbone.stage1.down.0.weight"].shape[0])
    c2_old = int(src_sd["backbone.stage2.down.0.weight"].shape[0])
    c3_old = int(src_sd["backbone.stage3.down.0.weight"].shape[0])
    c4_old = int(src_sd["backbone.stage4.down.0.weight"].shape[0])

    c1_new, c2_new, c3_new, c4_new = [int(c) for c in dst_cfg.backbone_channels]

    idx_c1 = _group_indices(c1_old, c1_new, groups=16)
    idx_c2 = _group_indices(c2_old, c2_new, groups=16)
    idx_c3 = _group_indices(c3_old, c3_new, groups=16)
    idx_c4 = _group_indices(c4_old, c4_new, groups=16)
    idx_p2u = _pixel_unshuffle_indices(idx_c2, r=2)

    new_c1 = _complement_indices(c1_new, idx_c1)
    new_c2 = _complement_indices(c2_new, idx_c2)
    new_c3 = _complement_indices(c3_new, idx_c3)
    new_c4 = _complement_indices(c4_new, idx_c4)
    new_p2u = _complement_indices(c2_new * 4, idx_p2u)

    # Deterministic tiny N(0, 1e-4) init for outgoing weights reading newly widened channels
    # (and newly widened pw2 hidden neurons). Because incoming weights/GroupNorm gammas on
    # those channels are 0.0, Step-0 forward activations remain bit-exact while Step-1
    # backward receives non-zero gradients instead of being trapped at a 0.0 saddle point.
    out_gen = torch.Generator().manual_seed(140)

    def _tiny_outgoing(shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return (torch.randn(shape, generator=out_gen, dtype=torch.float32) * WIDENED_OUTGOING_INIT_STD).to(dtype)

    stage_specs = [
        ("stage1", None, None, idx_c1, new_c1, c1_old, c1_new, int(dst_cfg.backbone_blocks[0])),
        ("stage2", idx_c1, new_c1, idx_c2, new_c2, c2_old, c2_new, int(dst_cfg.backbone_blocks[1])),
        ("stage3", idx_c2, new_c2, idx_c3, new_c3, c3_old, c3_new, int(dst_cfg.backbone_blocks[2])),
        ("stage4", idx_c3, new_c3, idx_c4, new_c4, c4_old, c4_new, int(dst_cfg.backbone_blocks[3])),
    ]

    for s_idx, (sname, in_idx, in_new_idx, out_idx, out_new_idx, c_old, c_new, n_blocks) in enumerate(stage_specs):
        # Downsample conv + GroupNorm
        k_dw = f"backbone.{sname}.down.0.weight"
        sw = src_sd[k_dw]
        dw = torch.zeros_like(dst_sd[k_dw])
        if in_idx is None:
            dw[out_idx] = sw.to(dw.dtype)
        else:
            dw[out_idx[:, None], in_idx[None, :]] = sw.to(dw.dtype)
            if in_new_idx is not None and in_new_idx.numel() > 0:
                dw[out_idx[:, None], in_new_idx[None, :]] = _tiny_outgoing(
                    (int(out_idx.numel()), int(in_new_idx.numel()), int(dw.shape[2]), int(dw.shape[3])),
                    dw.dtype,
                )
        dst_sd[k_dw] = dw

        k_gw = f"backbone.{sname}.down.1.weight"
        k_gb = f"backbone.{sname}.down.1.bias"
        dst_sd[k_gw], dst_sd[k_gb] = _place_gn(dst_sd[k_gw], dst_sd[k_gb], src_sd[k_gw], src_sd[k_gb], out_idx)

        branch_idx = _group_indices(c_old // 4, c_new // 4, groups=4)
        pw_cos_list: List[float] = []

        for b in range(n_blocks):
            bp = f"backbone.{sname}.blocks.{b}"
            # Depthwise branches (quarter-group aligned)
            for dw_name in ("dw_horiz", "dw_vert", "dw_local"):
                k = f"{bp}.{dw_name}.weight"
                w_new = torch.zeros_like(dst_sd[k])
                w_new[branch_idx] = src_sd[k].to(w_new.dtype)
                dst_sd[k] = w_new

            # gn1 & gn2
            for gn_name in ("gn1", "gn2"):
                kw = f"{bp}.{gn_name}.weight"
                kb = f"{bp}.{gn_name}.bias"
                dst_sd[kw], dst_sd[kb] = _place_gn(dst_sd[kw], dst_sd[kb], src_sd[kw], src_sd[kb], out_idx)

            # pw1 & pw2
            k_pw1 = f"{bp}.pw1.weight"
            k_pw2 = f"{bp}.pw2.weight"
            pw1_s = src_sd[k_pw1]  # (H_old, C_old, 1, 1)
            pw2_s = src_sd[k_pw2]  # (C_old, H_old, 1, 1)
            h_old = int(pw1_s.shape[0])
            h_new = int(dst_sd[k_pw1].shape[0])

            if h_new < h_old:
                pw1_sel, pw2_sel, pw_cos = _project_pointwise_topk(
                    pw1_s, pw2_s, k_hidden=h_new, seed=100 + s_idx * 10 + b
                )
                pw_cos_list.append(pw_cos)
                w1_dst = torch.zeros_like(dst_sd[k_pw1])
                w2_dst = torch.zeros_like(dst_sd[k_pw2])
                w1_dst[:, out_idx] = pw1_sel.to(w1_dst.dtype)
                if out_new_idx.numel() > 0:
                    w1_dst[:, out_new_idx] = _tiny_outgoing(
                        (h_new, int(out_new_idx.numel()), 1, 1), w1_dst.dtype
                    )
                w2_dst[out_idx, :] = pw2_sel.to(w2_dst.dtype)
                dst_sd[k_pw1] = w1_dst
                dst_sd[k_pw2] = w2_dst
            else:
                w1_dst = torch.zeros_like(dst_sd[k_pw1])
                w2_dst = torch.zeros_like(dst_sd[k_pw2])
                w1_dst[:h_old, out_idx] = pw1_s.to(w1_dst.dtype)
                if out_new_idx.numel() > 0:
                    w1_dst[:h_old, out_new_idx] = _tiny_outgoing(
                        (h_old, int(out_new_idx.numel()), 1, 1), w1_dst.dtype
                    )
                w2_dst[out_idx, :h_old] = pw2_s.to(w2_dst.dtype)
                if h_new > h_old:
                    w2_dst[out_idx, h_old:] = _tiny_outgoing(
                        (int(out_idx.numel()), h_new - h_old, 1, 1), w2_dst.dtype
                    )
                dst_sd[k_pw1] = w1_dst
                dst_sd[k_pw2] = w2_dst
                pw_cos_list.append(1.0)

        if pw_cos_list:
            metrics[f"pw_{sname}_cos"] = float(sum(pw_cos_list) / len(pw_cos_list))

    # P2 lateral skips (4x PixelUnshuffle offsets)
    for lat_name, target_idx in (("p2_to_p3", idx_c3), ("p2_to_p4", idx_c4)):
        kp = f"backbone.{lat_name}.proj.weight"
        w_new = torch.zeros_like(dst_sd[kp])
        w_new[target_idx[:, None], idx_p2u[None, :]] = src_sd[kp].to(w_new.dtype)
        if new_p2u.numel() > 0:
            w_new[target_idx[:, None], new_p2u[None, :]] = _tiny_outgoing(
                (int(target_idx.numel()), int(new_p2u.numel()), 1, 1), w_new.dtype
            )
        dst_sd[kp] = w_new

        knw = f"backbone.{lat_name}.norm.weight"
        knb = f"backbone.{lat_name}.norm.bias"
        dst_sd[knw], dst_sd[knb] = _place_gn(dst_sd[knw], dst_sd[knb], src_sd[knw], src_sd[knb], target_idx)

    # Final backbone projection (448 -> 512 placed at per-group indices g*32:g*32+28)
    w_proj = torch.zeros_like(dst_sd["backbone.proj.weight"])
    w_proj[:, idx_c4] = src_sd["backbone.proj.weight"].to(w_proj.dtype)
    if new_c4.numel() > 0:
        w_proj[:, new_c4] = _tiny_outgoing((int(w_proj.shape[0]), int(new_c4.numel()), 1, 1), w_proj.dtype)
    dst_sd["backbone.proj.weight"] = w_proj

    # out_norm (768 -> 768)
    dst_sd["backbone.out_norm.weight"] = src_sd["backbone.out_norm.weight"].clone()
    dst_sd["backbone.out_norm.bias"] = src_sd["backbone.out_norm.bias"].clone()

    return metrics


def _compensate_diff_lambda(
    lq1: torch.Tensor,
    lk1: torch.Tensor,
    lq2: torch.Tensor,
    lk2: torch.Tensor,
    t_layer: int,
    s_layer: int,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Shift ``lambda_q1`` so ``_compute_lambda`` is invariant under ``t_layer -> s_layer``,
    and return ``(lq1_new, lk1_new, o_proj_scale)`` for ``(1 - lambda_init)`` parity.
    """
    lam_init_t = _diff_lambda_init(t_layer)
    lam_init_s = _diff_lambda_init(s_layer)
    o_scale = (1.0 - lam_init_t) / max(1e-6, (1.0 - lam_init_s))

    if t_layer == s_layer:
        return lq1.clone(), lk1.clone(), 1.0

    q1_f = lq1.float().clone()
    k1_f = lk1.float().clone()
    dot1 = float(torch.sum(q1_f * k1_f).clamp(-20.0, 20.0).item())
    lam1_old = math.exp(dot1)
    target_lam1 = max(1e-6, lam1_old + (lam_init_t - lam_init_s))
    delta_dot = math.log(target_lam1) - dot1
    k1_norm_sq = float(torch.sum(k1_f * k1_f).item())
    if k1_norm_sq > 1e-6:
        q1_f = q1_f + (delta_dot / k1_norm_sq) * k1_f
    else:
        # Degenerate zero k1 vector: add symmetric shift along dim 0
        shift = math.sqrt(abs(delta_dot))
        q1_f[0] = q1_f[0] + (shift if delta_dot >= 0 else -shift)
        k1_f[0] = k1_f[0] + shift
    return q1_f.to(lq1.dtype), k1_f.to(lk1.dtype), o_scale


def _project_decoder(
    src_sd: Dict[str, torch.Tensor],
    dst_sd: Dict[str, torch.Tensor],
    dst_cfg: UniOMRv2Config,
    probe_q_in: Optional[torch.Tensor] = None,
    probe_kv_in: Optional[torch.Tensor] = None,
    probe_coord_feat: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Project 12-layer (12 cross-KV heads, d_ff=2688) decoder -> 8-layer (6 cross-KV heads, d_ff=1536)."""
    d_model = int(dst_cfg.d_model)
    n_heads = int(dst_cfg.n_heads)
    n_kv_s = int(dst_cfg.yoco_cross_kv_heads)
    head_dim = d_model // n_heads
    half_dim = head_dim // 2
    coord_dim = int(dst_cfg.coord_dim)
    half_coord_dim = coord_dim // 2
    coord_in_dim = int(dst_cfg.coord_mlp_hidden)
    d_ff_new = int(dst_sd["dec_layers.0.ffn.w_down.weight"].shape[1])

    # 1. Compute Orthogonal Procrustes rotations & compressed cross-KV for each teacher bank tb in (0, 3, 7)
    # Teacher bank 0 effective V is raw W_{V,0}
    w_v0_t = src_sd["dec_layers.0.cross_attn.v_proj.weight"].float().view(n_heads, head_dim, d_model)

    bank_rotations: Dict[int, Dict[str, torch.Tensor]] = {}
    bank_compressed_kv: Dict[int, Dict[str, torch.Tensor]] = {}
    w_v0_s_avg: Optional[torch.Tensor] = None

    for tb in (0, 3, 7):
        tp = f"dec_layers.{tb}.cross_attn"
        w_k_t = src_sd[f"{tp}.k_proj.weight"].float().view(n_heads, 2, half_dim, d_model)
        w_v_t = src_sd[f"{tp}.v_proj.weight"].float().view(n_heads, head_dim, d_model)
        w_ks_t = src_sd[f"{tp}.k_coord_proj.weight"].float().view(n_heads, 2, half_coord_dim, coord_in_dim)

        v_res_key = f"{tp}.v_res_alpha"
        if v_res_key in src_sd:
            alpha_t = src_sd[v_res_key].float().view(n_heads)
            g_t = torch.sigmoid(alpha_t)
            w_v_eff = (1.0 - g_t).view(n_heads, 1, 1) * w_v_t + g_t.view(n_heads, 1, 1) * w_v0_t
        else:
            g_t = None
            w_v_eff = w_v_t

        r_k1 = torch.zeros(n_kv_s, half_dim, half_dim, dtype=torch.float32)
        r_k2 = torch.zeros(n_kv_s, half_dim, half_dim, dtype=torch.float32)
        r_ks1 = torch.zeros(n_kv_s, half_coord_dim, half_coord_dim, dtype=torch.float32)
        r_ks2 = torch.zeros(n_kv_s, half_coord_dim, half_coord_dim, dtype=torch.float32)
        r_v = torch.zeros(n_kv_s, head_dim, head_dim, dtype=torch.float32)

        w_k_s = torch.zeros(n_kv_s, 2, half_dim, d_model, dtype=torch.float32)
        w_ks_s = torch.zeros(n_kv_s, 2, half_coord_dim, coord_in_dim, dtype=torch.float32)
        w_v_eff_s = torch.zeros(n_kv_s, head_dim, d_model, dtype=torch.float32)

        for h in range(n_kv_s):
            h0, h1 = 2 * h, 2 * h + 1
            r_k1[h] = _orthogonal_procrustes(w_k_t[h0, 0], w_k_t[h1, 0])
            r_k2[h] = _orthogonal_procrustes(w_k_t[h0, 1], w_k_t[h1, 1])
            r_ks1[h] = _orthogonal_procrustes(w_ks_t[h0, 0], w_ks_t[h1, 0])
            r_ks2[h] = _orthogonal_procrustes(w_ks_t[h0, 1], w_ks_t[h1, 1])
            r_v[h] = _orthogonal_procrustes(w_v_eff[h0], w_v_eff[h1])

            w_k_s[h, 0] = 0.5 * (w_k_t[h0, 0] + r_k1[h] @ w_k_t[h1, 0])
            w_k_s[h, 1] = 0.5 * (w_k_t[h0, 1] + r_k2[h] @ w_k_t[h1, 1])
            w_ks_s[h, 0] = 0.5 * (w_ks_t[h0, 0] + r_ks1[h] @ w_ks_t[h1, 0])
            w_ks_s[h, 1] = 0.5 * (w_ks_t[h0, 1] + r_ks2[h] @ w_ks_t[h1, 1])
            w_v_eff_s[h] = 0.5 * (w_v_eff[h0] + r_v[h] @ w_v_eff[h1])

        if tb == 0:
            w_v0_s_avg = w_v_eff_s.clone()
            w_v_s = w_v_eff_s
            v_res_s: Optional[torch.Tensor] = None
        else:
            assert w_v0_s_avg is not None and g_t is not None
            g_s = 0.5 * (g_t[0::2] + g_t[1::2]).clamp(1e-5, 1.0 - 1e-5)
            v_res_s = torch.logit(g_s).view(1, n_kv_s, 1, 1)
            # Invert ResFormer blend so (1 - g_s) * w_v_s + g_s * w_v0_s_avg == w_v_eff_s exactly!
            denom = (1.0 - g_s).clamp(min=1e-4).view(n_kv_s, 1, 1)
            w_v_s = (w_v_eff_s - g_s.view(n_kv_s, 1, 1) * w_v0_s_avg) / denom

        bank_rotations[tb] = {
            "r_k1": r_k1,
            "r_k2": r_k2,
            "r_ks1": r_ks1,
            "r_ks2": r_ks2,
            "r_v": r_v,
        }
        bank_compressed_kv[tb] = {
            "k_proj.weight": w_k_s.reshape(n_kv_s * head_dim, d_model),
            "v_proj.weight": w_v_s.reshape(n_kv_s * head_dim, d_model),
            "k_coord_proj.weight": w_ks_s.reshape(n_kv_s * coord_dim, coord_in_dim),
            "k1_norm.weight": src_sd[f"{tp}.k1_norm.weight"].clone(),
            "k2_norm.weight": src_sd[f"{tp}.k2_norm.weight"].clone(),
            "k_s1_norm.weight": src_sd[f"{tp}.k_s1_norm.weight"].clone(),
            "k_s2_norm.weight": src_sd[f"{tp}.k_s2_norm.weight"].clone(),
        }
        if v_res_s is not None:
            bank_compressed_kv[tb]["v_res_alpha"] = v_res_s

    # 2. Populate all 8 student decoder layers
    swiglu_cos_list: List[float] = []
    ca_out_cos_list: List[float] = []
    ca_kv_procrustes_cos_list: List[float] = []

    # Measure Procrustes K/V subspace alignment on probe visual memory across all 3 teacher banks
    if probe_kv_in is not None and probe_coord_feat is not None:
        kv_f = probe_kv_in.float()
        cf_f = probe_coord_feat.float()
        for tb in (0, 3, 7):
            tp = f"dec_layers.{tb}.cross_attn"
            rots = bank_rotations[tb]
            bkv = bank_compressed_kv[tb]
            k_t = F.linear(kv_f, src_sd[f"{tp}.k_proj.weight"].float()).view(1, -1, n_heads, 2, half_dim)
            k_s = F.linear(kv_f, bkv["k_proj.weight"].float()).view(1, -1, n_kv_s, 2, half_dim)
            ks_t = F.linear(cf_f, src_sd[f"{tp}.k_coord_proj.weight"].float()).view(1, -1, n_heads, 2, half_coord_dim)
            ks_s = F.linear(cf_f, bkv["k_coord_proj.weight"].float()).view(1, -1, n_kv_s, 2, half_coord_dim)
            v_t = F.linear(kv_f, src_sd[f"{tp}.v_proj.weight"].float()).view(1, -1, n_heads, head_dim)
            v_s = F.linear(kv_f, bkv["v_proj.weight"].float()).view(1, -1, n_kv_s, head_dim)
            if f"{tp}.v_res_alpha" in src_sd:
                v0_t_act = F.linear(kv_f, src_sd["dec_layers.0.cross_attn.v_proj.weight"].float()).view(1, -1, n_heads, head_dim)
                v0_s_act = F.linear(kv_f, bank_compressed_kv[0]["v_proj.weight"].float()).view(1, -1, n_kv_s, head_dim)
                g_t = torch.sigmoid(src_sd[f"{tp}.v_res_alpha"].float()).view(1, 1, n_heads, 1)
                g_s = torch.sigmoid(bkv["v_res_alpha"].float()).view(1, 1, n_kv_s, 1)
                v_t = (1.0 - g_t) * v_t + g_t * v0_t_act
                v_s = (1.0 - g_s) * v_s + g_s * v0_s_act

            pair_cos: List[float] = []
            for h in range(n_kv_s):
                h0, h1 = 2 * h, 2 * h + 1
                # Compare both head 2h and Procrustes-rotated head 2h+1 against compressed student KV head h
                k1_h0 = k_t[:, :, h0, 0, :]
                k1_h1 = k_t[:, :, h1, 0, :] @ rots["r_k1"][h].T
                k1_sh = k_s[:, :, h, 0, :]
                k2_h0 = k_t[:, :, h0, 1, :]
                k2_h1 = k_t[:, :, h1, 1, :] @ rots["r_k2"][h].T
                k2_sh = k_s[:, :, h, 1, :]
                ks1_h0 = ks_t[:, :, h0, 0, :]
                ks1_h1 = ks_t[:, :, h1, 0, :] @ rots["r_ks1"][h].T
                ks1_sh = ks_s[:, :, h, 0, :]
                v_h0 = v_t[:, :, h0, :]
                v_h1 = v_t[:, :, h1, :] @ rots["r_v"][h].T
                v_sh = v_s[:, :, h, :]
                c_k1 = 0.5 * (
                    float(F.cosine_similarity(k1_h0.reshape(-1), k1_sh.reshape(-1), dim=0).item())
                    + float(F.cosine_similarity(k1_h1.reshape(-1), k1_sh.reshape(-1), dim=0).item())
                )
                c_k2 = 0.5 * (
                    float(F.cosine_similarity(k2_h0.reshape(-1), k2_sh.reshape(-1), dim=0).item())
                    + float(F.cosine_similarity(k2_h1.reshape(-1), k2_sh.reshape(-1), dim=0).item())
                )
                c_ks = 0.5 * (
                    float(F.cosine_similarity(ks1_h0.reshape(-1), ks1_sh.reshape(-1), dim=0).item())
                    + float(F.cosine_similarity(ks1_h1.reshape(-1), ks1_sh.reshape(-1), dim=0).item())
                )
                c_v = 0.5 * (
                    float(F.cosine_similarity(v_h0.reshape(-1), v_sh.reshape(-1), dim=0).item())
                    + float(F.cosine_similarity(v_h1.reshape(-1), v_sh.reshape(-1), dim=0).item())
                )
                pair_cos.append(0.25 * (c_k1 + c_k2 + c_ks + c_v))
            ca_kv_procrustes_cos_list.append(float(sum(pair_cos) / len(pair_cos)))

    for s_idx, t_idx in enumerate(DECODER_LAYER_MAP):
        sp = f"dec_layers.{s_idx}"
        tp = f"dec_layers.{t_idx}"

        # 1-to-1 copy of norms & self_attn (exact owns_self_kv and RoPE/NoPE parity)
        for k_suffix in ("norm1.weight", "norm2.weight", "norm3.weight"):
            dst_sd[f"{sp}.{k_suffix}"] = src_sd[f"{tp}.{k_suffix}"].clone()

        for k in list(dst_sd.keys()):
            if k.startswith(f"{sp}.self_attn."):
                src_k = f"{tp}." + k[len(sp) + 1 :]
                dst_sd[k] = src_sd[src_k].to(dst_sd[k].dtype).clone()

        # Copy 1-to-1 cross_attn parameters (ModeGate, norms, head_temp, subln, lambdas)
        ca_direct_suffixes = (
            "q1_norm.weight",
            "q2_norm.weight",
            "q_s1_norm.weight",
            "q_s2_norm.weight",
            "subln.weight",
            "head_temp",
            "lambda_q2",
            "lambda_k2",
            "mode_gate.weight",
            "mode_gate.bias",
            "film_gamma",
            "film_beta",
            "q_down.weight",
            "q_up.weight",
        )
        for suf in ca_direct_suffixes:
            dk = f"{sp}.cross_attn.{suf}"
            sk = f"{tp}.cross_attn.{suf}"
            if dk in dst_sd and sk in src_sd:
                dst_sd[dk] = src_sd[sk].to(dst_sd[dk].dtype).clone()

        # DiffCrossAttn lambda shift compensation & (1 - lambda_init) o_proj rescale
        lq1_new, lk1_new, o_scale = _compensate_diff_lambda(
            src_sd[f"{tp}.cross_attn.lambda_q1"],
            src_sd[f"{tp}.cross_attn.lambda_k1"],
            src_sd[f"{tp}.cross_attn.lambda_q2"],
            src_sd[f"{tp}.cross_attn.lambda_k2"],
            t_layer=t_idx,
            s_layer=s_idx,
        )
        dst_sd[f"{sp}.cross_attn.lambda_q1"] = lq1_new.to(dst_sd[f"{sp}.cross_attn.lambda_q1"].dtype)
        dst_sd[f"{sp}.cross_attn.lambda_k1"] = lk1_new.to(dst_sd[f"{sp}.cross_attn.lambda_k1"].dtype)

        # Cross-KV bank owner weights (if this student layer owns a cross-KV bank)
        s_bank = STUDENT_LAYER_TO_BANK[s_idx]
        t_bank = STUDENT_BANK_TO_TEACHER_BANK[s_bank]
        rots = bank_rotations[t_bank]

        if s_idx in STUDENT_BANK_TO_TEACHER_BANK:
            bkv = bank_compressed_kv[t_bank]
            for suf in (
                "k_proj.weight",
                "v_proj.weight",
                "k_coord_proj.weight",
                "k1_norm.weight",
                "k2_norm.weight",
                "k_s1_norm.weight",
                "k_s2_norm.weight",
            ):
                dk = f"{sp}.cross_attn.{suf}"
                dst_sd[dk] = bkv[suf].to(dst_sd[dk].dtype).clone()

            v_res_dk = f"{sp}.cross_attn.v_res_alpha"
            if v_res_dk in dst_sd:
                if s_idx == 1:
                    # S[1] inherits from T[0] (which has no v_res_alpha): set -20.0 so sigmoid ≈ 0
                    dst_sd[v_res_dk] = torch.full_like(dst_sd[v_res_dk], -20.0)
                elif "v_res_alpha" in bkv:
                    dst_sd[v_res_dk] = bkv["v_res_alpha"].to(dst_sd[v_res_dk].dtype).clone()

        # Rotate consumer head 2h+1 Q_proj, Q_coord_proj, and O_proj into head 2h's basis
        w_q = src_sd[f"{tp}.cross_attn.q_proj.weight"].float().view(n_heads, 2, half_dim, d_model).clone()
        w_qs = src_sd[f"{tp}.cross_attn.q_coord_proj.weight"].float().view(n_heads, 2, half_coord_dim, d_model).clone()
        w_o = src_sd[f"{tp}.cross_attn.o_proj.weight"].float().view(d_model, n_heads, head_dim).clone()

        for h in range(n_kv_s):
            h1 = 2 * h + 1
            w_q[h1, 0] = rots["r_k1"][h] @ w_q[h1, 0]
            w_q[h1, 1] = rots["r_k2"][h] @ w_q[h1, 1]
            w_qs[h1, 0] = rots["r_ks1"][h] @ w_qs[h1, 0]
            w_qs[h1, 1] = rots["r_ks2"][h] @ w_qs[h1, 1]
            w_o[:, h1, :] = w_o[:, h1, :] @ rots["r_v"][h].T

        w_o = w_o * o_scale
        dst_sd[f"{sp}.cross_attn.q_proj.weight"] = w_q.reshape(d_model, d_model).to(
            dst_sd[f"{sp}.cross_attn.q_proj.weight"].dtype
        )
        dst_sd[f"{sp}.cross_attn.q_coord_proj.weight"] = w_qs.reshape(n_heads * coord_dim, d_model).to(
            dst_sd[f"{sp}.cross_attn.q_coord_proj.weight"].dtype
        )
        dst_sd[f"{sp}.cross_attn.o_proj.weight"] = w_o.reshape(d_model, d_model).to(
            dst_sd[f"{sp}.cross_attn.o_proj.weight"].dtype
        )

        # Measure end-to-end cross-attention output cosine similarity on this layer
        ca_out_cos_list.append(
            _measure_procrustes_ca_cos(
                src_sd,
                dst_sd,
                t_idx,
                t_bank,
                s_idx,
                s_bank,
                dst_cfg,
                probe_q_in=probe_q_in,
                probe_kv_in=probe_kv_in,
                probe_coord_feat=probe_coord_feat,
            )
        )

        # SwiGLU structured top-k neuron selection (2688 -> 1536) + norm-preserving w_down rescale
        w_gu_new, w_dn_new, ffn_cos = _project_swiglu_topk(
            src_sd[f"{tp}.ffn.w_gate_up.weight"],
            src_sd[f"{tp}.ffn.w_down.weight"],
            k_ff=d_ff_new,
            seed=200 + s_idx,
        )
        dst_sd[f"{sp}.ffn.w_gate_up.weight"] = w_gu_new.to(dst_sd[f"{sp}.ffn.w_gate_up.weight"].dtype)
        dst_sd[f"{sp}.ffn.w_down.weight"] = w_dn_new.to(dst_sd[f"{sp}.ffn.w_down.weight"].dtype)
        swiglu_cos_list.append(ffn_cos)

    ca_kv_mean = (
        float(sum(ca_kv_procrustes_cos_list) / len(ca_kv_procrustes_cos_list))
        if ca_kv_procrustes_cos_list
        else float(sum(ca_out_cos_list) / len(ca_out_cos_list))
    )
    return {
        "ca_procrustes_cos": ca_kv_mean,
        "ca_out_cos": float(sum(ca_out_cos_list) / len(ca_out_cos_list)),
        "ca_out_cos_min": float(min(ca_out_cos_list)),
        "swiglu_topk_cos": float(sum(swiglu_cos_list) / len(swiglu_cos_list)),
        "swiglu_topk_cos_min": float(min(swiglu_cos_list)),
    }


def _measure_procrustes_ca_cos(
    src_sd: Dict[str, torch.Tensor],
    dst_sd: Dict[str, torch.Tensor],
    t_idx: int,
    t_bank: int,
    s_idx: int,
    s_bank: int,
    dst_cfg: UniOMRv2Config,
    probe_q_in: Optional[torch.Tensor] = None,
    probe_kv_in: Optional[torch.Tensor] = None,
    probe_coord_feat: Optional[torch.Tensor] = None,
) -> float:
    """Measure Step-0 cross-attention output cosine similarity between teacher and Procrustes-projected student."""
    d_model = int(dst_cfg.d_model)
    n_heads = int(dst_cfg.n_heads)
    n_kv_s = int(dst_cfg.yoco_cross_kv_heads)
    head_dim = d_model // n_heads
    half_dim = head_dim // 2
    coord_dim = int(dst_cfg.coord_dim)
    half_coord_dim = coord_dim // 2
    coord_in_dim = int(dst_cfg.coord_mlp_hidden)

    if probe_q_in is not None and probe_kv_in is not None and probe_coord_feat is not None:
        q_in = probe_q_in.float()
        kv_in = probe_kv_in.float()
        coord_feat = probe_coord_feat.float()
        B, Lq, _ = q_in.shape
        Lk = kv_in.shape[1]
    else:
        gen = torch.Generator().manual_seed(900 + s_idx)
        B, Lq, Lk = 1, 16, 32
        q_in = torch.randn((B, Lq, d_model), generator=gen, dtype=torch.float32)
        kv_in = torch.randn((B, Lk, d_model), generator=gen, dtype=torch.float32)
        coord_feat = torch.randn((B, Lk, coord_in_dim), generator=gen, dtype=torch.float32)

    def _run_ca(sd: Dict[str, torch.Tensor], layer_i: int, bank_i: int, n_kv: int) -> torch.Tensor:
        lp = f"dec_layers.{layer_i}.cross_attn"
        bp = f"dec_layers.{bank_i}.cross_attn"
        b0 = "dec_layers.0.cross_attn"

        q_c = F.linear(q_in, sd[f"{lp}.q_proj.weight"].float()).view(B, Lq, n_heads, 2, half_dim)
        q_s = F.linear(q_in, sd[f"{lp}.q_coord_proj.weight"].float()).view(B, Lq, n_heads, 2, half_coord_dim)
        k_c = F.linear(kv_in, sd[f"{bp}.k_proj.weight"].float()).view(B, Lk, n_kv, 2, half_dim)
        k_s = F.linear(coord_feat, sd[f"{bp}.k_coord_proj.weight"].float()).view(B, Lk, n_kv, 2, half_coord_dim)
        v = F.linear(kv_in, sd[f"{bp}.v_proj.weight"].float()).view(B, Lk, n_kv, head_dim).transpose(1, 2)

        v_res_k = f"{bp}.v_res_alpha"
        if v_res_k in sd and bank_i > 0:
            v0 = F.linear(kv_in, sd[f"{b0}.v_proj.weight"].float()).view(B, Lk, n_kv, head_dim).transpose(1, 2)
            g = torch.sigmoid(sd[v_res_k].float())
            v = (1.0 - g) * v + g * v0

        def _rn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()

        q1 = torch.cat([_rn(q_c[:, :, :, 0, :], sd[f"{lp}.q1_norm.weight"]), _rn(q_s[:, :, :, 0, :], sd[f"{lp}.q_s1_norm.weight"])], dim=-1).transpose(1, 2)
        q2 = torch.cat([_rn(q_c[:, :, :, 1, :], sd[f"{lp}.q2_norm.weight"]), _rn(q_s[:, :, :, 1, :], sd[f"{lp}.q_s2_norm.weight"])], dim=-1).transpose(1, 2)
        k1 = torch.cat([_rn(k_c[:, :, :, 0, :], sd[f"{bp}.k1_norm.weight"]), _rn(k_s[:, :, :, 0, :], sd[f"{bp}.k_s1_norm.weight"])], dim=-1).transpose(1, 2)
        k2 = torch.cat([_rn(k_c[:, :, :, 1, :], sd[f"{bp}.k2_norm.weight"]), _rn(k_s[:, :, :, 1, :], sd[f"{bp}.k_s2_norm.weight"])], dim=-1).transpose(1, 2)

        if n_kv != n_heads:
            rep = n_heads // n_kv
            k1 = k1.repeat_interleave(rep, dim=1)
            k2 = k2.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        scale = 1.0 / math.sqrt(float(q1.shape[-1]))
        a1 = F.softmax(torch.matmul(q1, k1.transpose(-2, -1)) * scale, dim=-1) @ v
        a2 = F.softmax(torch.matmul(q2, k2.transpose(-2, -1)) * scale, dim=-1) @ v

        lam_init = _diff_lambda_init(layer_i)
        lam1 = torch.exp(torch.sum(sd[f"{lp}.lambda_q1"].float() * sd[f"{lp}.lambda_k1"].float()).clamp(-20.0, 20.0))
        lam2 = torch.exp(torch.sum(sd[f"{lp}.lambda_q2"].float() * sd[f"{lp}.lambda_k2"].float()).clamp(-20.0, 20.0))
        lam = lam1 - lam2 + lam_init

        out = _rn(a1 - lam * a2, sd[f"{lp}.subln.weight"]) * (1.0 - lam_init)
        out = out.transpose(1, 2).reshape(B, Lq, d_model)
        return F.linear(out, sd[f"{lp}.o_proj.weight"].float())

    y_t = _run_ca(src_sd, t_idx, t_bank, n_heads)
    y_s = _run_ca(dst_sd, s_idx, s_bank, n_kv_s)
    return float(F.cosine_similarity(y_t.reshape(-1), y_s.reshape(-1), dim=0).item())


def _load_prose_head_weights(
    dst_sd: Dict[str, torch.Tensor],
    prose_head_ckpt: Optional[str | Path],
) -> int:
    """Load optional ProseLayoutHead weights into ``encoder.prose_layout_head.*``."""
    if prose_head_ckpt is None:
        return 0
    prose_path = Path(prose_head_ckpt)
    try:
        ck = torch.load(str(prose_path), map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(str(prose_path), map_location="cpu", weights_only=False)
    prose_sd, _ = _extract_state_dict(ck, prose_path)

    loaded = 0
    for k, v in prose_sd.items():
        if k.startswith("encoder.prose_layout_head."):
            dk = k
        elif k.startswith("prose_layout_head."):
            dk = "encoder." + k
        else:
            dk = "encoder.prose_layout_head." + k
        if dk in dst_sd and tuple(dst_sd[dk].shape) == tuple(v.shape):
            dst_sd[dk] = v.to(dst_sd[dk].dtype).clone()
            loaded += 1
    if loaded == 0:
        raise ValueError(f"No matching ProseLayoutHead tensors found in {prose_path}")
    return loaded


def project_checkpoint(
    src_ckpt: str | Path,
    prose_head_ckpt: Optional[str | Path],
    out_ckpt: str | Path,
) -> Dict[str, float]:
    """Project ``iter29_s2`` (199M) checkpoint into ``v3_rebalanced_140m`` (144M) Step-0 checkpoint.

    Returns:
        Dict of Step-0 cosine-similarity & transfer telemetry metrics.
    """
    src_path = Path(src_ckpt)
    out_path = Path(out_ckpt)
    try:
        ck = torch.load(str(src_path), map_location="cpu", weights_only=True)
    except Exception:
        ck = torch.load(str(src_path), map_location="cpu", weights_only=False)
    src_sd, src_meta = _extract_state_dict(ck, src_path)

    dst_cfg = UniOMRv2Config.v3_rebalanced_140m()
    dst_model = UniOMRv2Net(dst_cfg)
    dst_sd: Dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in dst_model.state_dict().items()}

    # 1. Copy all shape-identical non-backbone, non-decoder tensors 1-to-1
    #    (8 encoder global layers, router, patch_merger.{norm,fc1,fc2}, pos2d_proj,
    #     final_norm, coord_mlp, sys_y_head, sys_count_head, dec_norm, mtp_heads,
    #     text_aux_head, bd3_repair_head, deepstack_fusions)
    copied_exact = 0
    for k, dv in list(dst_sd.items()):
        if k.startswith("backbone.") or k.startswith("dec_layers."):
            continue
        if k in src_sd and tuple(src_sd[k].shape) == tuple(dv.shape):
            dst_sd[k] = src_sd[k].to(dv.dtype).clone()
            copied_exact += 1

    # 2. Expand encoder.register_tokens: (1, 4, 768) -> (1, 8, 768) ([0:4] exact + jittered [4:8])
    if "encoder.register_tokens" in src_sd and "encoder.register_tokens" in dst_sd:
        src_reg = src_sd["encoder.register_tokens"]
        dst_reg = dst_sd["encoder.register_tokens"]
        n_src_reg = int(src_reg.shape[1])
        n_dst_reg = int(dst_reg.shape[1])
        gen = torch.Generator().manual_seed(42)
        out_reg = torch.empty_like(dst_reg)
        out_reg[:, :n_src_reg, :] = src_reg.to(dst_reg.dtype)
        for i in range(n_src_reg, n_dst_reg):
            base = src_reg[:, i % n_src_reg, :].float()
            noise = torch.randn(base.shape, generator=gen, dtype=torch.float32) * 1e-3
            out_reg[:, i, :] = (base + noise).to(dst_reg.dtype)
        dst_sd["encoder.register_tokens"] = out_reg

    # 3. Zero-init Two-Gear scale_id embeddings & P2 subpatch projection
    if "encoder.scale_id_emb.weight" in dst_sd:
        dst_sd["encoder.scale_id_emb.weight"] = torch.zeros_like(dst_sd["encoder.scale_id_emb.weight"])
    if "encoder.scale_id_coord_emb.weight" in dst_sd:
        dst_sd["encoder.scale_id_coord_emb.weight"] = torch.zeros_like(dst_sd["encoder.scale_id_coord_emb.weight"])
    if "encoder.patch_merger.p2_proj.weight" in dst_sd:
        dst_sd["encoder.patch_merger.p2_proj.weight"] = torch.zeros_like(dst_sd["encoder.patch_merger.p2_proj.weight"])

    # 4. Expand vocab embeddings & lm_head (747 -> 750; clean init for 747..749)
    gen_emb = torch.Generator().manual_seed(747)
    for vk in ("tok_emb.weight", "lm_head.weight"):
        if vk in src_sd and vk in dst_sd:
            sv = src_sd[vk]
            dv = dst_sd[vk]
            n_old = int(sv.shape[0])
            n_new = int(dv.shape[0])
            out_v = torch.zeros_like(dv)
            out_v[:n_old] = sv.to(dv.dtype)
            if n_new > n_old:
                mean_vec = sv.float().mean(dim=0, keepdim=True)
                if vk == "lm_head.weight":
                    # 747 (<prev_state>) & 748 (</prev_state>) are prompt-only: keep zero in lm_head
                    # 749 (<partial_bar>) initialized to mean_vec + small noise
                    if n_new > 749:
                        noise = torch.randn((1, dv.shape[1]), generator=gen_emb, dtype=torch.float32) * 1e-3
                        out_v[749:750] = (mean_vec + noise).to(dv.dtype)
                else:
                    noise = torch.randn((n_new - n_old, dv.shape[1]), generator=gen_emb, dtype=torch.float32) * 1e-2
                    out_v[n_old:n_new] = (mean_vec + noise).to(dv.dtype)
            dst_sd[vk] = out_v

    # 5. Optional ProseLayoutHead weights
    prose_loaded = _load_prose_head_weights(dst_sd, prose_head_ckpt)

    # 6. Project AnisotropicMusicBackbone
    bb_metrics = _project_backbone(src_sd, dst_sd, dst_cfg)

    # Build realistic encoder memory probe on a tiny synthetic staff-line image for CA Procrustes telemetry
    dst_model.load_state_dict(dst_sd, strict=True)
    dst_model.eval()
    with torch.no_grad():
        probe_img = torch.ones((1, 3, 192, 192), dtype=torch.float32)
        for y0 in (32, 88, 144):
            for s in range(5):
                probe_img[:, :, y0 + s * 4, 16:176] = 0.1
        probe_img[:, :, 36:44, 48:56] = 0.05
        probe_img[:, :, 92:100, 96:104] = 0.05
        p_feat, p_p2, _ = dst_model.backbone(probe_img, return_pyramid=True)
        p_mems, p_info = dst_model.encoder(p_feat, images=probe_img, p2=p_p2)
        probe_kv_in = dst_model.deepstack_fusions[0](p_mems[-1], p_mems[0])
        probe_coord_feat = dst_model.coord_mlp(
            p_info["kept_idx"], p_info["grid_hw"], p_info["n_bg_summary"], probe_kv_in.dtype
        )
        probe_toks = torch.tensor([[262, 264, 10, 20, 30, 40, 50, 60]], dtype=torch.long)
        probe_q_in = dst_model.dec_layers[0].norm2(dst_model.tok_emb(probe_toks))

    # 7. Project Decoder (layer map + Orthogonal Procrustes cross-KV + DiffAttn shift + SwiGLU top-k)
    dec_metrics = _project_decoder(
        src_sd,
        dst_sd,
        dst_cfg,
        probe_q_in=probe_q_in,
        probe_kv_in=probe_kv_in,
        probe_coord_feat=probe_coord_feat,
    )

    # 8. Strict verification load into fresh UniOMRv2Net(v3_rebalanced_140m)
    dst_model.load_state_dict(dst_sd, strict=True)

    metrics: Dict[str, float] = {
        **bb_metrics,
        **dec_metrics,
        "copied_exact_tensors": float(copied_exact),
        "prose_head_tensors": float(prose_loaded),
        "total_tensors": float(len(dst_sd)),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    vocab = list(bekern_full.FULL_VOCAB[: dst_cfg.vocab_size])
    cfg_dict = dataclasses.asdict(dst_cfg)
    payload = {
        "cfg": cfg_dict,
        "config": cfg_dict,
        "vocab": vocab,
        "step": 0,
        "preset": "v3_rebalanced_140m",
        "iteration": int(dst_cfg.iteration),
        "projected_from": str(src_path),
        "projection_metrics": metrics,
        "model": dst_sd,
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    tmp_path.replace(out_path)
    return metrics


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Surgical structured-neuron + Orthogonal Procrustes iter29 (199M) -> v3_rebalanced_140m (144M) warm-start projector."
    )
    p.add_argument("--src", type=str, required=True, help="Source iter29 199M checkpoint (.pt)")
    p.add_argument("--out", type=str, required=True, help="Output Step-0 144M checkpoint (.pt)")
    p.add_argument("--prose-head-ckpt", type=str, default=None, help="Optional trained ProseLayoutHead checkpoint (.pt)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    metrics = project_checkpoint(args.src, args.prose_head_ckpt, args.out)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

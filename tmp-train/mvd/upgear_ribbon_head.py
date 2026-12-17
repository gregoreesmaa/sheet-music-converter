"""Upgear router, SystemRibbonHead, QueryBoundedSpatialBias, and oracle losses.

Clean, self-contained, rank <= 4, TopK/Loop-free, ONNX opset-17/19 safe
PyTorch modules for Two-Gear page routing, quadratic system-ribbon geometry
prediction, and bounded query-conditioned spatial attention bias:

1. ``SystemRibbonHead`` (~66K params): consumes detached ``/8`` backbone
   features ``p3`` + ``content_hw_px`` and predicts ``S_max=16`` static system
   ribbons ``(y_L, y_R, curve_mid, half_h, active_logit, mode_a_flag)``.
2. ``UpgearHead`` (~252K params; combined ~0.32M <= 0.40M): split cleanly into
   ``encode_p3_summary`` and ``forward_from_summary`` for both single-session
   WebGPU and split NPU execution, predicting
   ``(sp_px_pred, gear_logit, tilt_rad, music_conf)``.
3. ``compute_upgear_loss`` & ``compute_system_ribbon_loss``: branchless,
   zero-sync supervised oracle losses safe on negative-control batches.
4. ``QueryBoundedSpatialBias`` (~1.55K params/layer): query-conditioned spatial
   attention bias strictly bounded in ``[-0.357, 0.0]`` (``exp(q_bias) >= 0.70``),
   bit-exact ``0.0`` at ``alpha == 0`` with non-zero gradient on ``alpha`` at step 0,
   and zero KV cache mutation.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "SystemRibbonHead",
    "UpgearHead",
    "QueryBoundedSpatialBias",
    "evaluate_ribbon_centerline",
    "compute_upgear_loss",
    "compute_system_ribbon_loss",
]


class _ChannelLayerNorm2d(nn.Module):
    """Per-pixel channel LayerNorm (rank-4 ONNX-safe, invariant to spatial padding)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, int(channels), 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, int(channels), 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class _RMSNorm(nn.Module):
    """ONNX opset-17 safe RMSNorm (uses F.rms_norm outside ONNX export)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))
        self._normalized_shape: Tuple[int, ...] = (int(dim),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm") and not torch.onnx.is_in_onnx_export():
            if x.dtype in (torch.bfloat16, torch.float16):
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    return F.rms_norm(x, self._normalized_shape, self.weight.to(x.dtype), self.eps)
            return F.rms_norm(x, self._normalized_shape, self.weight, self.eps)
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class _DWResBlock(nn.Module):
    """Lightweight depthwise-separable residual block (rank <= 4 ONNX-safe)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = _ChannelLayerNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.norm(self.pw(self.dw(x))))


class _AnisoStripResBlock(nn.Module):
    """Anisotropic horizontal + vertical strip residual block (rank <= 4 ONNX-safe)."""

    def __init__(self, channels: int, kernel_size: int = 9, dilation: int = 2) -> None:
        super().__init__()
        pad = ((kernel_size - 1) // 2) * dilation
        self.dw_h = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_size),
            padding=(0, pad),
            dilation=(1, dilation),
            groups=channels,
            bias=False,
        )
        self.dw_v = nn.Conv2d(
            channels,
            channels,
            kernel_size=(kernel_size, 1),
            padding=(pad, 0),
            dilation=(dilation, 1),
            groups=channels,
            bias=False,
        )
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = _ChannelLayerNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.norm(self.pw(self.dw_h(x) + self.dw_v(x))))


def _compute_p3_valid_grid(
    bsz: int,
    h3: int,
    w3: int,
    content_hw_px: Optional[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``/8`` valid cell mask ``[B, 1, H3, W3]`` and ``h_content_px, w_content_px``."""
    if content_hw_px is None:
        h_content_px = torch.full((bsz,), float(h3 * 8), device=device, dtype=torch.float32)
        w_content_px = torch.full((bsz,), float(w3 * 8), device=device, dtype=torch.float32)
        valid_mask = torch.ones((bsz, 1, h3, w3), device=device, dtype=dtype)
        return valid_mask, h_content_px, w_content_px

    content_hw = content_hw_px.to(device=device, dtype=torch.float32)
    if content_hw.ndim == 1:
        content_hw = content_hw.unsqueeze(0).expand(bsz, 2)
    h_content_px = content_hw[:, 0].clamp(min=1.0)
    w_content_px = content_hw[:, 1].clamp(min=1.0)

    h_valid = torch.ceil(h_content_px / 8.0).clamp(min=1.0).view(bsz, 1, 1, 1)
    w_valid = torch.ceil(w_content_px / 8.0).clamp(min=1.0).view(bsz, 1, 1, 1)
    y_idx = torch.arange(h3, device=device, dtype=torch.float32).view(1, 1, h3, 1)
    x_idx = torch.arange(w3, device=device, dtype=torch.float32).view(1, 1, 1, w3)
    valid_mask = (y_idx < h_valid).to(dtype=dtype) * (x_idx < w_valid).to(dtype=dtype)
    return valid_mask, h_content_px, w_content_px


def evaluate_ribbon_centerline(
    y_L: torch.Tensor,
    y_R: torch.Tensor,
    curve_mid: torch.Tensor,
    x_norm: Union[float, torch.Tensor],
) -> torch.Tensor:
    """Evaluate quadratic system centerline ``y(x) = (1-x)*y_L + x*y_R + 4*x*(1-x)*curve_mid``."""
    return (1.0 - x_norm) * y_L + x_norm * y_R + 4.0 * x_norm * (1.0 - x_norm) * curve_mid


class SystemRibbonHead(nn.Module):
    """Detached static-slot quadratic system-ribbon detector (~66K params).

    Consumes ``/8`` backbone feature map ``p3`` (``[B, in_ch, H3, W3]``) and
    optional ``content_hw_px`` (``[B, 2]``), outputting ``S_max=16`` ribbons:
    ``(y_L, y_R, curve_mid, half_h, active_logit, mode_a_flag)``.
    """

    def __init__(
        self,
        in_ch: int = 320,
        hidden_ch: int = 96,
        s_max: int = 16,
        detach_input: bool = True,
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.hidden_ch = int(hidden_ch)
        self.s_max = int(s_max)
        self.detach_input = bool(detach_input)

        self.stem = nn.Sequential(
            nn.Conv2d(self.in_ch, self.hidden_ch, kernel_size=1, bias=False),
            _ChannelLayerNorm2d(self.hidden_ch),
            nn.SiLU(inplace=True),
        )
        self.dw_block = _DWResBlock(self.hidden_ch, kernel_size=3, dilation=1)
        self.strip_block = _AnisoStripResBlock(self.hidden_ch, kernel_size=9, dilation=2)
        self.slot_attn = nn.Conv2d(self.hidden_ch, self.s_max, kernel_size=1)
        self.slot_pos_emb = nn.Parameter(torch.randn(1, self.s_max, self.hidden_ch) * 0.02)

        self.head_mlp = nn.Sequential(
            nn.Linear(self.hidden_ch + 4, self.hidden_ch),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden_ch, 6),
        )
        nn.init.zeros_(self.head_mlp[2].weight)
        nn.init.zeros_(self.head_mlp[2].bias)

    def forward(
        self,
        p3: torch.Tensor,
        content_hw_px: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = p3.detach() if self.detach_input else p3
        bsz, _, h3, w3 = x.shape
        device = x.device
        dtype = x.dtype

        valid_mask, h_content_px, w_content_px = _compute_p3_valid_grid(
            bsz, h3, w3, content_hw_px, device, dtype
        )

        feat = self.stem(x)
        feat = self.dw_block(feat)
        feat = self.strip_block(feat)

        slot_logits = self.slot_attn(feat)  # [B, S, H3, W3]
        slot_logits = slot_logits * valid_mask + (1.0 - valid_mask) * (-1e4)
        attn = F.softmax(slot_logits.flatten(2).float(), dim=-1)  # [B, S, H3*W3]

        feat_flat = feat.flatten(2).transpose(1, 2).float()  # [B, H3*W3, hidden_ch]
        slot_feat = torch.bmm(attn, feat_flat) + self.slot_pos_emb.float()  # [B, S, hidden_ch]

        # Explicit 3-zone spatial moment priors (y_L_soft, y_M_soft, y_R_soft, y_std)
        cy_px = (torch.arange(h3, device=device, dtype=torch.float32).view(1, h3, 1) + 0.5) * 8.0
        cx_px = (torch.arange(w3, device=device, dtype=torch.float32).view(1, 1, w3) + 0.5) * 8.0
        y_grid = (cy_px / h_content_px.view(bsz, 1, 1)).clamp(0.0, 1.0).expand(bsz, h3, w3).reshape(bsz, 1, h3 * w3)
        x_grid = (cx_px / w_content_px.view(bsz, 1, 1)).clamp(0.0, 1.0).expand(bsz, h3, w3).reshape(bsz, 1, h3 * w3)

        y_mean = (attn * y_grid).sum(dim=-1)  # [B, S]
        y_var = (attn * (y_grid - y_mean.unsqueeze(-1)).pow(2)).sum(dim=-1)
        y_std = torch.sqrt(y_var + 1e-6)  # [B, S]

        # Smooth positive partition of unity across Left / Middle / Right horizontal thirds
        w_L = torch.sigmoid((1.0 / 3.0 - x_grid) * 12.0)
        w_R = torch.sigmoid((x_grid - 2.0 / 3.0) * 12.0)
        w_M = (1.0 - w_L - w_R).clamp(min=0.0)

        aw_L = attn * w_L
        aw_M = attn * w_M
        aw_R = attn * w_R
        y_L_soft = ((aw_L * y_grid).sum(dim=-1) + 1e-4 * y_mean) / (aw_L.sum(dim=-1) + 1e-4)
        y_M_soft = ((aw_M * y_grid).sum(dim=-1) + 1e-4 * y_mean) / (aw_M.sum(dim=-1) + 1e-4)
        y_R_soft = ((aw_R * y_grid).sum(dim=-1) + 1e-4 * y_mean) / (aw_R.sum(dim=-1) + 1e-4)

        moments = torch.stack((y_L_soft, y_M_soft, y_R_soft, y_std), dim=-1)  # [B, S, 4]
        slot_in = torch.cat((slot_feat, moments), dim=-1).to(dtype=dtype)  # [B, S, hidden_ch + 4]

        raw = self.head_mlp(slot_in).float()  # [B, S, 6]
        y_L = torch.sigmoid(raw[..., 0])
        y_R = torch.sigmoid(raw[..., 1])
        curve_mid = 0.25 * torch.tanh(raw[..., 2])
        half_h = 0.04 * torch.exp(raw[..., 3].clamp(-3.0, 2.5))
        active_logit = raw[..., 4]
        mode_a_flag = raw[..., 5]
        return torch.stack((y_L, y_R, curve_mid, half_h, active_logit, mode_a_flag), dim=-1).to(dtype=dtype)


class UpgearHead(nn.Module):
    """Two-Gear routing and global geometry head (~252K params).

    Split cleanly into ``encode_p3_summary`` (stem/router stage) and
    ``forward_from_summary`` (global-encoder stage) so both single-session
    WebGPU and split NPU graphs share identical weights and outputs.
    """

    def __init__(
        self,
        p3_ch: int = 320,
        d_model: int = 768,
        hidden_ch: int = 128,
        detach_p3: bool = True,
        detach_mem: bool = True,
    ) -> None:
        super().__init__()
        self.p3_ch = int(p3_ch)
        self.d_model = int(d_model)
        self.hidden_ch = int(hidden_ch)
        self.p3_branch_ch = max(1, self.hidden_ch // 2)
        self.detach_p3 = bool(detach_p3)
        self.detach_mem = bool(detach_mem)

        self.p3_proj = nn.Sequential(
            nn.Conv2d(self.p3_ch, self.p3_branch_ch, kernel_size=1, bias=False),
            _ChannelLayerNorm2d(self.p3_branch_ch),
            nn.SiLU(inplace=True),
        )
        self.mem_norm = _RMSNorm(2 * self.d_model)
        self.mem_proj = nn.Linear(2 * self.d_model, self.hidden_ch, bias=False)

        fused_dim = 2 * self.p3_branch_ch + self.hidden_ch
        self.head_mlp = nn.Sequential(
            nn.Linear(fused_dim, self.hidden_ch),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden_ch, 4),
        )
        nn.init.zeros_(self.head_mlp[2].weight)
        nn.init.zeros_(self.head_mlp[2].bias)

    def encode_p3_summary(
        self,
        p3: torch.Tensor,
        content_hw_px: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pool ``p3`` inside valid ``/8`` bounds into ``Tensor[B, 128]``."""
        x = p3.detach() if self.detach_p3 else p3
        bsz, _, h3, w3 = x.shape
        valid_mask, _, _ = _compute_p3_valid_grid(
            bsz, h3, w3, content_hw_px, x.device, x.dtype
        )
        feat = self.p3_proj(x)  # [B, 64, H3, W3]
        denom = valid_mask.sum(dim=(2, 3)).clamp(min=1.0)  # [B, 1]
        p3_mean = (feat * valid_mask).sum(dim=(2, 3)) / denom
        feat_masked = feat * valid_mask + (1.0 - valid_mask) * (-1e4)
        p3_max = feat_masked.flatten(2).max(dim=-1).values
        return torch.cat((p3_mean, p3_max), dim=-1)

    def forward_from_summary(
        self,
        p3_summary: torch.Tensor,
        mem_final: torch.Tensor,
        enc_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict ``(sp_px_pred, gear_logit, tilt_rad, music_conf)`` from ``p3_summary`` + ``mem_final``."""
        mem_final = mem_final.detach() if self.detach_mem else mem_final
        dtype = mem_final.dtype
        if enc_valid_mask is None:
            mem_mean = mem_final.mean(dim=1)
            mem_max = mem_final.max(dim=1).values
        else:
            m = enc_valid_mask.to(device=mem_final.device, dtype=dtype)
            if m.ndim == 2:
                m = m.unsqueeze(-1)
            denom = m.sum(dim=1).clamp(min=1.0)
            mem_mean = (mem_final * m).sum(dim=1) / denom
            mem_masked = mem_final * m + (1.0 - m) * (-1e4)
            mem_max = mem_masked.max(dim=1).values

        mem_pool = torch.cat((mem_mean, mem_max), dim=-1)  # [B, 2*d_model]
        mem_feat = self.mem_proj(self.mem_norm(mem_pool))  # [B, hidden_ch]
        fused = torch.cat((p3_summary.to(dtype=dtype), mem_feat), dim=-1)  # [B, 256]

        raw = self.head_mlp(fused).float()  # [B, 4]
        sp_px_pred = 12.0 * torch.exp(raw[:, 0].clamp(-2.5, 2.5))
        gear_logit = raw[:, 1]
        tilt_rad = 0.25 * torch.tanh(raw[:, 2])
        music_conf = raw[:, 3]
        return torch.stack((sp_px_pred, gear_logit, tilt_rad, music_conf), dim=-1).to(dtype=dtype)

    def forward(
        self,
        p3: torch.Tensor,
        mem_final: torch.Tensor,
        content_hw_px: Optional[torch.Tensor] = None,
        enc_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p3_summary = self.encode_p3_summary(p3, content_hw_px=content_hw_px)
        return self.forward_from_summary(p3_summary, mem_final, enc_valid_mask=enc_valid_mask)


def compute_upgear_loss(
    upgear_pred: torch.Tensor,
    *,
    oracle_sp_px: torch.Tensor,
    oracle_needs_gear2: torch.Tensor,
    oracle_tilt_rad: torch.Tensor,
    has_music: torch.Tensor,
    sp_weight: float = 1.0,
    gear_weight: float = 1.0,
    tilt_weight: float = 1.0,
    music_weight: float = 1.0,
) -> torch.Tensor:
    """Branchless supervised oracle loss for ``UpgearHead`` outputs."""
    pred = upgear_pred.float()
    device = pred.device

    sp_pred = pred[:, 0]
    gear_logit = pred[:, 1]
    tilt_pred = pred[:, 2]
    music_logit = pred[:, 3]

    music_t = has_music.to(device=device, dtype=torch.float32).reshape(-1).clamp(0.0, 1.0)
    music_mask = (music_t > 0.5).float()

    sp_tgt = oracle_sp_px.to(device=device, dtype=torch.float32).reshape(-1)
    sp_mask = ((music_t > 0.5) & (sp_tgt > 0.0)).float()
    log_sp_pred = torch.log(sp_pred.clamp(min=1e-3))
    log_sp_tgt = torch.log(sp_tgt.clamp(min=1e-3))
    sp_loss = (
        F.smooth_l1_loss(log_sp_pred, log_sp_tgt, beta=0.1, reduction="none") * sp_mask
    ).sum() / sp_mask.sum().clamp(min=1.0)

    gear_t = oracle_needs_gear2.to(device=device, dtype=torch.float32).reshape(-1).clamp(0.0, 1.0)
    gear_loss = F.binary_cross_entropy_with_logits(gear_logit, gear_t)

    tilt_t = oracle_tilt_rad.to(device=device, dtype=torch.float32).reshape(-1)
    tilt_loss = (
        F.smooth_l1_loss(tilt_pred, tilt_t, beta=0.02, reduction="none") * music_mask
    ).sum() / music_mask.sum().clamp(min=1.0)

    music_loss = F.binary_cross_entropy_with_logits(music_logit, music_t)

    total = (
        float(sp_weight) * sp_loss
        + float(gear_weight) * gear_loss
        + float(tilt_weight) * tilt_loss
        + float(music_weight) * music_loss
    )
    return total.to(dtype=upgear_pred.dtype)


def compute_system_ribbon_loss(
    system_ribbons: torch.Tensor,
    *,
    gt_ribbons: torch.Tensor,
    gt_active: torch.Tensor,
    gt_mode_a: torch.Tensor,
    geom_weight: float = 5.0,
    active_weight: float = 1.0,
    mode_a_weight: float = 0.5,
) -> torch.Tensor:
    """Branchless supervised oracle loss for ``SystemRibbonHead`` outputs."""
    pred = system_ribbons.float()
    device = pred.device

    pred_geom = pred[..., :3]  # (y_L, y_R, curve_mid)
    pred_half_h = pred[..., 3]
    pred_active = pred[..., 4]
    pred_mode_a = pred[..., 5]

    gt_r = gt_ribbons.to(device=device, dtype=torch.float32)
    gt_geom = gt_r[..., :3]
    gt_half_h = gt_r[..., 3]

    active_f = gt_active.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    mode_a_f = gt_mode_a.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    active_denom = active_f.sum().clamp(min=1.0)

    center_err = F.smooth_l1_loss(pred_geom, gt_geom, beta=0.02, reduction="none").mean(dim=-1)
    half_h_err = F.smooth_l1_loss(
        torch.log(pred_half_h.clamp(min=1e-4)),
        torch.log(gt_half_h.clamp(min=1e-4)),
        beta=0.1,
        reduction="none",
    )
    geom_loss = ((center_err + half_h_err) * active_f).sum() / active_denom

    active_loss = F.binary_cross_entropy_with_logits(pred_active, active_f)
    mode_a_loss = (
        F.binary_cross_entropy_with_logits(pred_mode_a, mode_a_f, reduction="none") * active_f
    ).sum() / active_denom

    total = (
        float(geom_weight) * geom_loss
        + float(active_weight) * active_loss
        + float(mode_a_weight) * mode_a_loss
    )
    return total.to(dtype=system_ribbons.dtype)


class QueryBoundedSpatialBias(nn.Module):
    """Query-conditioned bounded spatial attention bias (~1.55K params/layer).

    Adds a strictly bounded negative attention bias in ``[-0.357, 0.0]`` so
    relative attention weights satisfy ``exp(q_bias) >= floor_weight`` (``0.70``)
    always, without mutating KV tensors. At initialization (``alpha == 0``),
    the output bias is bit-exact ``0.0`` while retaining a non-zero gradient on
    ``spatial_bias_alpha``.
    """

    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        floor_weight: float = 0.70,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.floor_weight = float(floor_weight)
        self.max_neg = min(-math.log(self.floor_weight), 0.357)

        self.q_spatial_proj = nn.Linear(self.d_model, 2, bias=True)
        nn.init.normal_(self.q_spatial_proj.weight, std=0.02)
        nn.init.zeros_(self.q_spatial_proj.bias)

        self.spatial_bias_alpha = nn.Parameter(torch.zeros(self.n_heads))

    def forward(
        self,
        q_in: torch.Tensor,
        mem_y_norm: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ``[B, n_heads, T, Lk]`` spatial bias in ``[-0.357, 0.0]``."""
        proj = self.q_spatial_proj(q_in).float()  # [B, T, 2]
        y_pred = torch.sigmoid(proj[..., 0]).unsqueeze(-1)  # [B, T, 1]
        inv_two_sigma2 = (0.5 + 8.0 * torch.sigmoid(proj[..., 1])).unsqueeze(-1)  # [B, T, 1]

        mem_y = mem_y_norm.float().unsqueeze(1)  # [B, 1, Lk]
        dist_sq = (y_pred - mem_y).pow(2)  # [B, T, Lk]
        penalty = (1.0 - torch.exp(-dist_sq * inv_two_sigma2)).clamp(0.0, 1.0)  # [B, T, Lk]

        alpha_f = self.spatial_bias_alpha.float()
        zeros_a = torch.zeros_like(alpha_f)
        # torch.maximum matches clamp(min=0.0) in forward while yielding non-zero subgrad at 0.0
        alpha_pos = torch.maximum(F.softplus(alpha_f) - F.softplus(zeros_a), zeros_a)
        scale = (self.max_neg * torch.tanh(alpha_pos)).view(1, self.n_heads, 1, 1)

        bias = 0.0 - scale * penalty.unsqueeze(1)
        return bias.to(dtype=q_in.dtype)

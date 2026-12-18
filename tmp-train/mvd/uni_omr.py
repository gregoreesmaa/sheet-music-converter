"""UniOMR — True Unified Full-Page OMR Experiment Harness.

Single-model architecture capable of reading both single-staff strips
(e.g. 256x1024) and full pages (e.g. 1024x768, 1280x960) natively without
fixed-resolution distortion, designed to fit < 55 MB quantized (INT8/INT4)
for client-side in-browser WASM/WebGPU execution.

Key components:
  - ``DynamicConvBackbone``: Stride-16 GroupNorm residual conv stem + stages
    accepting arbitrary ``(B, 3, H, W)`` inputs.
  - ``RoPE2D``: 2D Rotary Position Embeddings on the native ``(H', W')``
    feature grid, preserving aspect ratio and spatial coordinates.
  - ``InkTokenRouter``: Lightweight conv/MLP saliency router (optionally
    guided by ink darkness ``1 - luma``) that keeps top-k ink-rich visual
    tokens (``keep_ratio=0.40``) and pools background paper tokens into 4
    global summary tokens (~2.5x fewer visual tokens).
  - ``UVFlowHead``: Auxiliary 3-channel ``(u, v, valid)`` dewarping head
    supervised by ``photo-degrade --export-masks`` UV maps during training,
    completely skipped at inference (0% inference cost).
  - ``MTPDecoder``: Causal Transformer decoder over ``data.VOCAB`` + ``<sys>``
    with Multi-Token Prediction (``mtp_k=4``) for richer training signal and
    optional speculative 4-token decoding (0% extra cost in standard decode).
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import sys
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
try:
    import cv2 as _cv2
except Exception:
    _cv2 = None  # type: ignore[assignment]
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt
from torch.utils.data import DataLoader, Dataset, Subset

try:
    from torch.nn.attention import SDPBackend as _SDPBackend, sdpa_kernel as _sdpa_kernel
    _SDPA_HAS_SET_PRIORITY: bool = "set_priority" in inspect.signature(_sdpa_kernel).parameters
    # Base safe ordering (CUTLASS -> MATH). On Windows (and pre-Ampere GPUs), prefer
    # EFFICIENT_ATTENTION (CUTLASS) over CUDNN_ATTENTION: cuDNN 9.10 SDPA compiles a new
    # execution plan on CPU (~640 ms/shape) whenever (mem, T) changes, causing a 49x slowdown
    # under dynamic routing + multi-scale + variable seq len. On Linux Ampere+ (cc >= 8),
    # _get_cuda_sdpa_backends() lazily promotes FLASH_ATTENTION without initializing CUDA at import.
    _CUDA_SDPA_BACKENDS = [
        _SDPBackend.EFFICIENT_ATTENTION,
        _SDPBackend.MATH,
    ]
except Exception:
    _SDPBackend = None  # type: ignore[assignment]
    _sdpa_kernel = None  # type: ignore[assignment]
    _SDPA_HAS_SET_PRIORITY = False
    _CUDA_SDPA_BACKENDS = []

_CUDA_SDPA_BACKENDS_CACHE: Dict[int, List[Any]] = {}


def _get_cuda_sdpa_backends(device: torch.device) -> List[Any]:
    idx = int(device.index) if device.index is not None else 0
    cached = _CUDA_SDPA_BACKENDS_CACHE.get(idx)
    if cached is not None:
        return cached
    backends = list(_CUDA_SDPA_BACKENDS)
    if (
        sys.platform != "win32"
        and _SDPBackend is not None
        and hasattr(_SDPBackend, "FLASH_ATTENTION")
    ):
        try:
            cc_maj, _ = torch.cuda.get_device_capability(device)
            if cc_maj >= 9 and hasattr(_SDPBackend, "CUDNN_ATTENTION"):
                backends = [
                    _SDPBackend.CUDNN_ATTENTION,
                    _SDPBackend.FLASH_ATTENTION,
                    _SDPBackend.EFFICIENT_ATTENTION,
                    _SDPBackend.MATH,
                ]
            elif cc_maj >= 8:
                backends = [
                    _SDPBackend.FLASH_ATTENTION,
                    _SDPBackend.EFFICIENT_ATTENTION,
                    _SDPBackend.MATH,
                ]
        except Exception:
            pass
    _CUDA_SDPA_BACKENDS_CACHE[idx] = backends
    return backends

# Ensure sibling imports (e.g. ``data.py``) resolve regardless of CWD.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import data  # noqa: E402
try:
    import grammar  # noqa: E402
except Exception:
    grammar = None  # type: ignore[assignment]
try:
    import bekern_canon  # noqa: E402
except Exception:
    bekern_canon = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Vocabulary: preserves all data.VOCAB + PAD/BOS/EOS IDs verbatim, and appends
# <sys> (multi-system full-page separator) at the end.
# ---------------------------------------------------------------------------

PAD_ID: int = data.PAD_ID
BOS_ID: int = data.BOS_ID
EOS_ID: int = data.EOS_ID
SYS_TOKEN: str = "<sys>"
SYS_ID: int = len(data.VOCAB) + 3
VOCAB_SIZE: int = len(data.VOCAB) + 4

UNI_TOKEN_TO_ID: Dict[str, int] = dict(data.TOKEN_TO_ID)
UNI_TOKEN_TO_ID[SYS_TOKEN] = SYS_ID
UNI_ID_TO_TOKEN: Dict[int, str] = {i: t for i, t in enumerate(data.VOCAB)}
UNI_ID_TO_TOKEN[PAD_ID] = "<pad>"
UNI_ID_TO_TOKEN[BOS_ID] = "<bos>"
UNI_ID_TO_TOKEN[EOS_ID] = "<eos>"
UNI_ID_TO_TOKEN[SYS_ID] = SYS_TOKEN


def encode_uni(tokens: Sequence[str], add_bos_eos: bool = True) -> List[int]:
    """Encode a bekern + ``<sys>`` token sequence into integer IDs."""
    ids = [UNI_TOKEN_TO_ID[t] for t in tokens]
    if add_bos_eos:
        return [BOS_ID] + ids + [EOS_ID]
    return ids


def decode_uni(ids: Sequence[int], skip_special: bool = True) -> List[str]:
    """Decode integer IDs back into bekern + ``<sys>`` tokens."""
    out: List[str] = []
    for idx in ids:
        i = int(idx)
        if skip_special and i in (PAD_ID, BOS_ID, EOS_ID):
            if i == EOS_ID:
                break
            continue
        tok = UNI_ID_TO_TOKEN.get(i)
        if tok is not None:
            out.append(tok)
    return out


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def normalize_backbone_stride(stride: Any) -> Any:
    """Normalize backbone stride to ``8``, ``16``, or ``'4x8'``."""
    if isinstance(stride, int):
        if stride in (8, 16):
            return stride
        raise ValueError(f"Unsupported backbone_stride={stride!r}; expected 8, 16, or '4x8'")
    s = str(stride).strip().lower()
    if s in ("8", "8x8"):
        return 8
    if s in ("16", "16x16"):
        return 16
    if s == "4x8":
        return "4x8"
    raise ValueError(f"Unsupported backbone_stride={stride!r}; expected 8, 16, or '4x8'")


@dataclass
class UniOMRConfig:
    d_model: int = 384
    n_enc_layers: int = 4
    n_dec_layers: int = 6
    n_heads: int = 6
    ffn_mult: float = 4.0
    dropout: float = 0.1
    vocab_size: int = VOCAB_SIZE
    keep_ratio: float = 0.40
    dynamic_routing: bool = False
    min_keep_ratio: float = 0.15
    max_keep_ratio: float = 0.75
    saliency_thr: float = 0.05
    n_bg_summary: int = 4
    use_ink_prior: bool = True
    use_uv_aux: bool = True
    backbone_stride: Any = 16
    mixstyle_prob: float = 0.0
    tok_dropout: float = 0.0
    mtp_k: int = 4
    max_dec_len: int = 4096
    rope_base: float = 10000.0
    grad_checkpoint: bool = False
    ckpt_enc_tokens: int = 20000
    ckpt_dec_tokens: int = 8000

    def __post_init__(self) -> None:
        self.backbone_stride = normalize_backbone_stride(self.backbone_stride)
        self.mixstyle_prob = float(max(0.0, min(1.0, self.mixstyle_prob)))


# ---------------------------------------------------------------------------
# Normalization & Feed-Forward Building Blocks
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self._normalized_shape: Tuple[int, ...] = (int(dim),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            if x.dtype in (torch.bfloat16, torch.float16):
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    return F.rms_norm(x, self._normalized_shape, self.weight.to(x.dtype), self.eps)
            return F.rms_norm(x, self._normalized_shape, self.weight, self.eps)
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


# ---------------------------------------------------------------------------
# 1D & 2D Rotary Position Embeddings (RoPE1D / RoPE2D)
# ---------------------------------------------------------------------------

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings using half-dim slicing (zero _rotate_half allocations).

    q, k: ``(B, H, L, D)``
    cos, sin: ``(B, 1, L, D)`` or ``(1, 1, L, D)`` with symmetric halves ``[c, c]`` / ``[s, s]``.
    """
    half = q.shape[-1] // 2
    c = cos[..., :half]
    s = sin[..., :half]
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q_rot = torch.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1)
    k_rot = torch.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1)
    return q_rot, k_rot


class RoPE1D(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache: Dict[Tuple[torch.device, torch.dtype], Tuple[int, torch.Tensor, torch.Tensor]] = {}

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        entry = self._cache.get(key)
        if entry is None or entry[0] < seq_len:
            pos = torch.arange(seq_len, device=device, dtype=torch.float32)
            freqs = torch.outer(pos, self.inv_freq.to(device))  # (L, D/2)
            emb = torch.cat([freqs, freqs], dim=-1)  # (L, D)
            cos = emb.cos().to(dtype)[None, None, :, :]
            sin = emb.sin().to(dtype)[None, None, :, :]
            self._cache[key] = (seq_len, cos, sin)
            return cos, sin
        _, cos, sin = entry
        return cos[:, :, :seq_len, :], sin[:, :, :seq_len, :]


class RoPE2D(nn.Module):
    """2D Rotary Position Embeddings over arbitrary ``(y, x)`` coordinates.

    Splits ``head_dim`` equally between Y (row) and X (col) frequencies so
    arbitrary aspect ratios and sparse routed visual tokens retain exact 2D
    spatial geometry.
    """

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"RoPE2D requires head_dim % 4 == 0, got {head_dim}")
        half_dim = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, coords: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute 2D rotary cos/sin tables.

        Args:
            coords: ``(B, L, 2)`` float tensor of ``(y, x)`` coordinates.
            dtype: target tensor dtype.

        Returns:
            ``cos, sin`` each of shape ``(B, 1, L, head_dim)``.
        """
        inv_f = self.inv_freq.to(coords.device, dtype=torch.float32)  # (D/4,)
        y = coords[..., 0].to(torch.float32)  # (B, L)
        x = coords[..., 1].to(torch.float32)  # (B, L)

        fy = y.unsqueeze(-1) * inv_f  # (B, L, D/4)
        fx = x.unsqueeze(-1) * inv_f  # (B, L, D/4)

        # Interleave half-blocks to match _rotate_half: [fy, fx, fy, fx]
        emb_half = torch.cat([fy, fx], dim=-1)  # (B, L, D/2)
        emb = torch.cat([emb_half, emb_half], dim=-1)  # (B, L, D)

        cos = emb.cos().to(dtype).unsqueeze(1)  # (B, 1, L, D)
        sin = emb.sin().to(dtype).unsqueeze(1)  # (B, 1, L, D)
        return cos, sin


# ---------------------------------------------------------------------------
# Native Dynamic Resolution Conv Stem + Stages (stride 16)
# ---------------------------------------------------------------------------

class ResConvBlock(nn.Module):
    def __init__(self, channels: int, groups: int = 16) -> None:
        super().__init__()
        g = min(groups, channels)
        while channels % g != 0:
            g -= 1
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(x + h)


class ConvDownStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, n_blocks: int, groups: int = 16, stride: Any = 2) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResConvBlock(out_ch, groups=g) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.down(x))


class MixStyle2d(nn.Module):
    """Lightweight early-layer MixStyle (0 extra params, 0% inference cost).

    During training with ``p > 0`` and ``B >= 2``, mixes per-channel instance
    mean/std across shuffled batch items using ``Beta(alpha, alpha)`` weights
    to improve OOD phone-photo and handwriting generalization.
    """

    def __init__(self, p: float = 0.0, alpha: float = 0.1, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = float(max(0.0, min(1.0, p)))
        self.alpha = float(alpha)
        self.eps = float(eps)
        self._alpha_cache: Dict[torch.device, torch.Tensor] = {}

    def _sample_beta(self, shape: Tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        alpha_t = self._alpha_cache.get(device)
        if alpha_t is None:
            alpha_t = torch.tensor(self.alpha, device=device, dtype=torch.float32)
            self._alpha_cache[device] = alpha_t
        return torch.distributions.Beta(alpha_t, alpha_t).sample(shape).to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.p <= 0.0:
            return x
        B = x.shape[0]
        mu = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), unbiased=False, keepdim=True)
        sig = (var + self.eps).sqrt()
        mu_d, sig_d = mu.detach(), sig.detach()

        if B < 2:
            c = int(x.shape[1])
            cache = getattr(self, "_prev_stats", None)
            if cache is None:
                cache = {}
                self._prev_stats = cache
            prev = cache.get(c)
            cache[c] = (mu_d.clone(), sig_d.clone())
            if prev is None or prev[0].device != mu_d.device or random.random() >= self.p:
                return x
            lmda = self._sample_beta((1, 1, 1, 1), device=x.device, dtype=x.dtype)
            mu_mix = mu_d * lmda + prev[0].to(dtype=x.dtype) * (1.0 - lmda)
            sig_mix = sig_d * lmda + prev[1].to(dtype=x.dtype) * (1.0 - lmda)
            return ((x - mu_d) / sig_d) * sig_mix + mu_mix

        if random.random() >= self.p:
            return x

        x_normed = (x - mu_d) / sig_d

        lmda = self._sample_beta((B, 1, 1, 1), device=x.device, dtype=x.dtype)
        if B == 2:
            perm = torch.tensor([1, 0], device=x.device, dtype=torch.long)
        else:
            perm = torch.randperm(B, device=x.device)
        mu_mix = mu_d * lmda + mu_d[perm] * (1.0 - lmda)
        sig_mix = sig_d * lmda + sig_d[perm] * (1.0 - lmda)
        return x_normed * sig_mix + mu_mix


class DynamicConvBackbone(nn.Module):
    """Dynamic-resolution convolutional feature extractor (stride 16, 8, or '4x8')."""

    STRIDE: int = 16

    def __init__(self, d_model: int = 384, stride: Any = 16, mixstyle_prob: float = 0.0) -> None:
        super().__init__()
        self.stride = normalize_backbone_stride(stride)
        s3_stride: Any = (1, 2) if self.stride == "4x8" else 2
        s4_stride: Any = 2 if self.stride == 16 else 1
        self.stage1 = ConvDownStage(3, 64, n_blocks=1, stride=2)             # /2
        self.stage2 = ConvDownStage(64, 128, n_blocks=2, stride=2)           # /4
        self.stage3 = ConvDownStage(128, 256, n_blocks=3, stride=s3_stride)  # /8 or /(4,8)
        self.stage4 = ConvDownStage(256, 512, n_blocks=2, stride=s4_stride)  # /16, /8, or /(4,8)
        self.mixstyle = MixStyle2d(p=mixstyle_prob, alpha=0.1)
        self.proj = nn.Conv2d(512, d_model, kernel_size=1, bias=False)
        self.out_norm = nn.GroupNorm(16 if d_model % 16 == 0 else 8, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mixstyle(self.stage1(x))
        h = self.mixstyle(self.stage2(h))
        h = self.stage3(h)
        h = self.stage4(h)
        return self.out_norm(self.proj(h))


# ---------------------------------------------------------------------------
# Ink-Saliency Visual Token Router
# ---------------------------------------------------------------------------

class InkTokenRouter(nn.Module):
    """Selects top-k ink-rich visual tokens and pools background into summary tokens.

    - Deterministic top-k selection sorted in row-major reading order.
    - Differentiable gating on kept tokens + soft background pooling so
      gradients flow cleanly to both the router and backbone.
    - Preserves exact 2D ``(y, x)`` coordinates for downstream ``RoPE2D``.
    """

    def __init__(
        self,
        d_model: int,
        keep_ratio: float = 0.40,
        n_bg_summary: int = 4,
        use_ink_prior: bool = True,
        dynamic_routing: bool = False,
        min_keep_ratio: float = 0.15,
        max_keep_ratio: float = 0.75,
        saliency_thr: float = 0.05,
        max_kept_tokens: int = 10240,
        percentile_border_thr: bool = False,
    ) -> None:
        super().__init__()
        if not (0.0 < keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
        self.d_model = d_model
        self.keep_ratio = float(keep_ratio)
        self.dynamic_routing = bool(dynamic_routing)
        self.min_keep_ratio = float(min_keep_ratio)
        self.max_keep_ratio = float(max_keep_ratio)
        self.saliency_thr = float(saliency_thr)
        self.max_kept_tokens = int(max_kept_tokens)
        self.n_bg_summary = int(n_bg_summary)
        self.use_ink_prior = bool(use_ink_prior)
        self.percentile_border_thr = bool(percentile_border_thr)

        hidden = max(64, d_model // 4)
        self.saliency_net = nn.Sequential(
            nn.Conv2d(d_model, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )
        # Learnable weight on the local high-pass ink prior (bounded via sigmoid).
        self.ink_prior_scale = nn.Parameter(torch.tensor(1.0))

        # Learned queries that pool background paper tokens into n_bg_summary tokens.
        self.bg_queries = nn.Parameter(torch.randn(1, n_bg_summary, d_model) * 0.02)
        self.bg_key_proj = nn.Linear(d_model, d_model, bias=False)
        self.bg_val_proj = nn.Linear(d_model, d_model, bias=False)
        self.bg_out_norm = RMSNorm(d_model)
        self._grid_cache: Dict[Tuple[int, int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}

    def reset_saliency(self) -> None:
        """Re-initialize saliency_net weights and reset ink_prior_scale to 1.0."""
        for m in self.saliency_net.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
        with torch.no_grad():
            self.ink_prior_scale.fill_(1.0)

    @staticmethod
    def _compute_ink_and_paper_gate(
        images: torch.Tensor,
        h_p: int,
        w_p: int,
        percentile_border_thr: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute edge-connected dark-border-masked high-pass ink map and soft paper_gate.

        Uses a fast vectorized 4-edge inward scan stopping at the first bright
        pixel (``luma >= 0.45``) to isolate only dark exterior desk/scanner
        borders (``luma < 0.30`` connected to the outer boundary), dilates that
        outer border mask by 16px in pixel space (separable 1x33 + 33x1 max-pool)
        to eliminate the paper-to-desk transition halo, and pools to the feature
        grid. Interior shadows and dense dark ink are NEVER masked out.

        When ``percentile_border_thr=True`` (``EXP-V3-10 Phase A``), replaces
        the fixed ``0.30/0.45`` thresholds with ``0.35 * p75_interior`` and
        ``0.45 * p75_interior`` (clamped to ``[0.05, 0.45]`` / ``[0.08, 0.45]``).
        """
        # Standard Rec.601 luma for RGB in [0, 1], computed in float32 for precision.
        img_f = images.float()
        if img_f.shape[1] == 3:
            luma = (
                0.299 * img_f[:, 0:1]
                + 0.587 * img_f[:, 1:2]
                + 0.114 * img_f[:, 2:3]
            )
        else:
            luma = img_f.mean(dim=1, keepdim=True)

        if percentile_border_thr:
            _, _, _lh, _lw = luma.shape
            luma_ds = F.avg_pool2d(luma, kernel_size=4, stride=4) if (_lh >= 4 and _lw >= 4) else luma
            _, _, _dh, _dw = luma_ds.shape
            iy0 = int(_dh * 0.20)
            iy1 = max(iy0 + 1, int(_dh * 0.80))
            ix0 = int(_dw * 0.20)
            ix1 = max(ix0 + 1, int(_dw * 0.80))
            interior_flat = luma_ds[:, :, iy0:iy1, ix0:ix1].flatten(1)
            n_int = interior_flat.shape[1]
            k75 = max(1, min(n_int, int(round(0.75 * max(0, n_int - 1))) + 1))
            p75_int = torch.kthvalue(interior_flat, k=k75, dim=1).values.view(-1, 1, 1, 1)
            dark_thr: Any = torch.clamp(0.35 * p75_int, min=0.05, max=0.45)
            bright_thr: Any = torch.clamp(0.45 * p75_int, min=0.08, max=0.45)
        else:
            dark_thr = 0.30
            bright_thr = 0.45

        # Edge-connected dark-border mask: 4-edge inward scan stopping at first bright pixel
        bright_i = (luma >= bright_thr).to(torch.int32)
        top_dark = bright_i.cumsum(dim=2) == 0
        bot_dark = bright_i.flip(dims=(2,)).cumsum(dim=2).flip(dims=(2,)) == 0
        left_dark = bright_i.cumsum(dim=3) == 0
        right_dark = bright_i.flip(dims=(3,)).cumsum(dim=3).flip(dims=(3,)) == 0
        border_px = ((top_dark | bot_dark | left_dark | right_dark) & (luma < dark_thr)).to(luma.dtype)

        # Dilate ONLY the outer border mask by 16px in pixel space (separable 1x33 + 33x1)
        border_dilated_px = F.max_pool2d(
            F.max_pool2d(border_px, kernel_size=(1, 33), stride=1, padding=(0, 16)),
            kernel_size=(33, 1),
            stride=1,
            padding=(16, 0),
        )
        paper_px = (1.0 - border_dilated_px).clamp(0.0, 1.0)

        local_bg = F.avg_pool2d(
            F.avg_pool2d(luma, kernel_size=(1, 31), stride=1, padding=(0, 15), count_include_pad=False),
            kernel_size=(31, 1),
            stride=1,
            padding=(15, 0),
            count_include_pad=False,
        )
        local_ink = ((local_bg - luma) / local_bg.clamp(min=0.15)).clamp(0.0, 1.0) * paper_px
        ink_max = F.adaptive_max_pool2d(local_ink, (h_p, w_p))
        ink_avg = F.adaptive_avg_pool2d(local_ink, (h_p, w_p))
        local_ink_grid = 0.5 * ink_max + 0.5 * ink_avg

        paper_grid_f = F.adaptive_avg_pool2d(paper_px, (h_p, w_p))
        effective_paper = (paper_grid_f > 0.5).detach()

        local_ink_grid = local_ink_grid * effective_paper.to(local_ink_grid.dtype)
        paper_gate = torch.where(
            effective_paper,
            torch.ones_like(paper_grid_f),
            torch.full_like(paper_grid_f, 0.05),
        ).detach()
        return local_ink_grid, paper_gate, effective_paper

    @staticmethod
    def _compute_ink_darkness(images: torch.Tensor, h_p: int, w_p: int) -> torch.Tensor:
        """Compute border-masked relative high-pass ink map ``(B, 1, H', W')``."""
        local_ink_grid, _, _ = InkTokenRouter._compute_ink_and_paper_gate(images, h_p, w_p)
        return local_ink_grid

    def forward(
        self,
        feat_2d: torch.Tensor,
        images: Optional[torch.Tensor] = None,
        keep_ratio_override: Optional[float] = None,
        compute_ink_recall: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Route 2D feature grid into compact token sequence.

        Args:
            feat_2d: ``(B, D, H', W')`` encoder feature map.
            images: optional ``(B, 3, H, W)`` input images for local high-pass ink prior.
            keep_ratio_override: optional runtime keep_ratio in ``(0, 1]``.
            compute_ink_recall: if False, skip ``has_ink.any()`` / ``.item()`` syncs and
                return ``ink_recall = 0.0``.

        Returns:
            tokens: ``(B, K + n_bg_summary, D)`` (or ``(B, N, D)`` if ``keep_ratio == 1``).
            coords: ``(B, L_out, 2)`` float ``(y, x)`` coordinates for RoPE2D.
            info: metadata dict (``n_in``, ``n_out``, ``k_kept``, ``kept_idx``, ``saliency_map``,
                ``saliency_logits``, ``ink_target``, ``ink_recall``).
        """
        B, D, H_p, W_p = feat_2d.shape
        N = H_p * W_p
        ratio = self.keep_ratio if keep_ratio_override is None else float(keep_ratio_override)
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {ratio}")

        saliency_logits = self.saliency_net(feat_2d)  # (B, 1, H', W')
        saliency_prob = torch.sigmoid(saliency_logits)

        ink_target: Optional[torch.Tensor] = None
        if images is not None:
            local_ink_grid, paper_gate, paper_mask_grid = self._compute_ink_and_paper_gate(
                images,
                H_p,
                W_p,
                percentile_border_thr=bool(getattr(self, "percentile_border_thr", False)),
            )
            local_ink_grid = local_ink_grid.to(saliency_logits.dtype)
            paper_gate = paper_gate.to(saliency_logits.dtype)
            saliency_prob = saliency_prob * paper_gate
            ink_target = ((local_ink_grid > 0.04) & paper_mask_grid).to(saliency_logits.dtype)
            if self.use_ink_prior:
                flat = local_ink_grid.flatten(1)
                k_q99 = max(1, flat.shape[-1] // 100)
                denom = (
                    torch.topk(flat.float(), k=k_q99, dim=-1, sorted=False)
                    .values.amin(dim=-1)
                    .clamp(min=1e-4)
                    .view(B, 1, 1, 1)
                    .to(local_ink_grid.dtype)
                )
                local_ink_norm = (local_ink_grid / denom).clamp(0.0, 1.0)
                score = saliency_prob + torch.sigmoid(self.ink_prior_scale).to(saliency_logits.dtype) * local_ink_norm
            else:
                score = saliency_prob
        else:
            score = saliency_prob

        score_flat = score.flatten(1)  # (B, N), bounded in [0, 2]
        tokens_flat = feat_2d.permute(0, 2, 3, 1).reshape(B, N, D)  # (B, N, D) zero-copy for NHWC

        # Build (or reuse cached) 2D spatial coordinate grid (y, x).
        gkey = (H_p, W_p, feat_2d.device)
        cached_grid = self._grid_cache.get(gkey)
        if cached_grid is None:
            ys = torch.arange(H_p, device=feat_2d.device, dtype=torch.float32)
            xs = torch.arange(W_p, device=feat_2d.device, dtype=torch.float32)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            base_coords = torch.stack([grid_y.reshape(-1), grid_x.reshape(-1)], dim=-1).unsqueeze(0)  # (1, N, 2)
            base_center = torch.tensor(
                [[[(H_p - 1) * 0.5, (W_p - 1) * 0.5]]],
                device=feat_2d.device,
                dtype=torch.float32,
            )  # (1, 1, 2)
            if not torch.is_inference_mode_enabled():
                self._grid_cache[gkey] = (base_coords, base_center)
        else:
            base_coords, base_center = cached_grid
        grid_coords = base_coords.expand(B, -1, -1)  # (B, N, 2)

        if self.dynamic_routing and keep_ratio_override is None:
            # Strips are narrow and ink-dense; raise max_keep_ratio headroom cleanly so ink isn't dropped.
            eff_max_keep = max(self.max_keep_ratio, 0.95) if (W_p >= 2 * H_p and N <= 4096) else self.max_keep_ratio
            k_min = max(1, int(math.ceil(N * self.min_keep_ratio)))
            k_max = max(k_min, min(N, int(math.ceil(N * eff_max_keep)), self.max_kept_tokens))
            if self.training:
                if ink_target is not None:
                    with torch.no_grad():
                        ink_n = float(ink_target.flatten(1).float().sum(dim=-1).max().item())
                    k_ink = int(math.ceil(ink_n * random.uniform(1.15, 1.45)))
                    k = max(k_min, min(k_max, k_ink))
                else:
                    r_dyn = random.uniform(self.min_keep_ratio, eff_max_keep)
                    k = max(k_min, min(k_max, int(math.ceil(N * r_dyn))))
            else:
                with torch.no_grad():
                    # Threshold relative to per-image paper baseline (median bounded score in [0, 2]) so
                    # sparse pages drop to min_keep_ratio (~15%) while dense pages expand up to eff_max_keep.
                    med = score_flat.median(dim=1, keepdim=True).values
                    above = (score_flat > (med + self.saliency_thr)).sum(dim=1)
                    k_dyn = int(above.max().item())
                    k = max(k_min, min(k_max, k_dyn))
        else:
            k = max(1, min(N, int(math.ceil(N * ratio))))
            if self.max_kept_tokens > 0:
                k = min(k, self.max_kept_tokens)

        if k >= N:
            gate = (0.5 + 0.5 * torch.sigmoid(score_flat)).unsqueeze(-1)
            out_tokens = tokens_flat * gate
            kept_idx = torch.arange(N, device=feat_2d.device).unsqueeze(0).expand(B, -1)
            info = {
                "n_in": N,
                "n_out": N,
                "k_kept": N,
                "n_bg_summary": 0,
                "kept_idx": kept_idx,
                "saliency_map": score,
                "saliency_logits": saliency_logits,
                "ink_target": ink_target,
                "ink_recall": 1.0 if compute_ink_recall else 0.0,
                "grid_hw": (H_p, W_p),
            }
            return out_tokens, grid_coords, info

        # Deterministic top-k selection, then sort ascending to preserve reading order.
        _, topk_idx = torch.topk(score_flat, k=k, dim=1, largest=True, sorted=False)
        kept_idx, _ = torch.sort(topk_idx, dim=1)  # (B, k)

        kept_scores = torch.gather(score_flat, 1, kept_idx)  # (B, k)
        kept_gate = (0.5 + 0.5 * torch.sigmoid(kept_scores)).unsqueeze(-1)  # (B, k, 1)

        idx_feat = kept_idx.unsqueeze(-1).expand(-1, -1, D)
        kept_tokens = torch.gather(tokens_flat, 1, idx_feat) * kept_gate  # (B, k, D)

        idx_coords = kept_idx.unsqueeze(-1).expand(-1, -1, 2)
        kept_coords = torch.gather(grid_coords, 1, idx_coords)  # (B, k, 2)

        # Pool background tokens into n_bg_summary global summary tokens.
        kept_mask = torch.zeros(B, N, device=feat_2d.device, dtype=torch.bool)
        kept_mask.scatter_(1, kept_idx, True)

        if not compute_ink_recall:
            ink_recall = 0.0
        elif ink_target is not None and not self.training:
            with torch.no_grad():
                tgt_mask = ink_target.flatten(1) > 0.5  # (B, N)
                n_ink = tgt_mask.sum(dim=1)  # (B,)
                kept_ink = (tgt_mask & kept_mask).sum(dim=1)
                has_ink = n_ink > 0
                if bool(has_ink.any()):
                    per_sample = torch.where(
                        has_ink,
                        kept_ink.float() / n_ink.clamp(min=1).float(),
                        torch.ones_like(n_ink, dtype=torch.float32),
                    )
                    ink_recall = float(per_sample.mean().item())
                else:
                    ink_recall = 1.0
        else:
            ink_recall = 1.0

        bg_q = self.bg_queries.expand(B, -1, -1)  # (B, M, D)
        # Algebraic transpose: Q @ (X @ W_k^T)^T == (Q @ W_k) @ X^T, and (A @ X) @ W_v^T == A @ (X @ W_v^T).
        # Avoids O(N * D^2) projections over all visual tokens while staying mathematically identical.
        bg_q_proj = F.linear(bg_q, self.bg_key_proj.weight.t()).to(tokens_flat.dtype)  # (B, M, D)

        # Soft background affinity biases attention toward non-kept, low-score tokens.
        bg_logits = torch.bmm(bg_q_proj, tokens_flat.transpose(1, 2)) / math.sqrt(D)  # (B, M, N)
        bg_logits = bg_logits - score_flat.unsqueeze(1)  # prefer background
        bg_logits = bg_logits.masked_fill(kept_mask.unsqueeze(1), -1e4)
        bg_attn = F.softmax(bg_logits, dim=-1)
        pooled = torch.bmm(bg_attn, tokens_flat)  # (B, M, D)
        bg_tokens = self.bg_out_norm(self.bg_val_proj(pooled))  # (B, M, D)

        # Assign center-of-page coordinates to background summary tokens.
        center_coord = base_center.expand(B, self.n_bg_summary, 2)

        out_tokens = torch.cat([kept_tokens, bg_tokens], dim=1)  # (B, k + M, D)
        out_coords = torch.cat([kept_coords, center_coord], dim=1)  # (B, k + M, 2)

        info = {
            "n_in": N,
            "n_out": k + self.n_bg_summary,
            "k_kept": k,
            "n_bg_summary": self.n_bg_summary,
            "kept_idx": kept_idx,
            "saliency_map": score,
            "saliency_logits": saliency_logits,
            "ink_target": ink_target,
            "ink_recall": ink_recall,
            "grid_hw": (H_p, W_p),
        }
        return out_tokens, out_coords, info


# ---------------------------------------------------------------------------
# Transformer Encoder (with RoPE2D) & Decoder (with RoPE1D + Cross-Attention)
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: Optional[torch.Tensor],
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        is_cross: bool = False,
    ) -> Any:
        B, Lq, _ = q_in.shape
        q = self.q_proj(q_in).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)

        if is_cross and past_kv is not None:
            k, v = past_kv
        else:
            if kv_in is None:
                raise ValueError("kv_in must be provided when past_kv is None")
            Lk = kv_in.shape[1]
            k = self.k_proj(kv_in).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(kv_in).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
            if rope_cos is not None and rope_sin is not None:
                q, k = apply_rope(q, k, rope_cos, rope_sin)
            if not is_cross and past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)

        present_kv = (k, v) if use_cache else None

        use_causal_flag = is_causal and (attn_mask is None)
        eff_mask = attn_mask
        if use_causal_flag and not is_cross and past_kv is not None:
            past_len = past_kv[0].shape[2]
            if Lq == 1:
                # Single new query attends to all past + current keys.
                use_causal_flag = False
            else:
                total_k = past_len + Lq
                row_idx = torch.arange(Lq, device=q.device).unsqueeze(1) + past_len
                col_idx = torch.arange(total_k, device=q.device).unsqueeze(0)
                eff_mask = col_idx <= row_idx
                use_causal_flag = False

        # Pass dropout_p=0.0 to SDPA (keeping FFN/residual dropout at cfg.dropout) so
        # cuDNN 9.10 Flash/CUDNN_ATTENTION is never disqualified by attention dropout.
        if q.device.type == "cuda" and _sdpa_kernel is not None:
            cuda_backends = _get_cuda_sdpa_backends(q.device)
            if _SDPA_HAS_SET_PRIORITY:
                with _sdpa_kernel(cuda_backends, set_priority=True):
                    out = F.scaled_dot_product_attention(
                        q, k, v,
                        attn_mask=eff_mask,
                        dropout_p=0.0,
                        is_causal=use_causal_flag,
                    )
            elif eff_mask is None:
                with _sdpa_kernel(cuda_backends):
                    out = F.scaled_dot_product_attention(
                        q, k, v,
                        attn_mask=None,
                        dropout_p=0.0,
                        is_causal=use_causal_flag,
                    )
            else:
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=eff_mask,
                    dropout_p=0.0,
                    is_causal=use_causal_flag,
                )
        else:
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=eff_mask,
                dropout_p=0.0,
                is_causal=use_causal_flag,
            )
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        out = self.o_proj(out)
        if use_cache:
            return out, present_kv
        return out


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop(self.self_attn(h, h, rope_cos=rope_cos, rope_sin=rope_sin))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor],
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_kv: Optional[Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        use_cache: bool = False,
    ) -> Any:
        h = self.norm1(x)
        if use_cache:
            self_past = past_kv[0] if past_kv is not None else None
            cross_past = past_kv[1] if past_kv is not None else None
            sa_out, new_self_kv = self.self_attn(
                h, h,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                is_causal=True,
                past_kv=self_past,
                use_cache=True,
                is_cross=False,
            )
            x = x + self.drop(sa_out)
            ca_out, new_cross_kv = self.cross_attn(
                self.norm2(x), memory,
                past_kv=cross_past,
                use_cache=True,
                is_cross=True,
            )
            x = x + self.drop(ca_out)
            x = x + self.drop(self.ffn(self.norm3(x)))
            return x, (new_self_kv, new_cross_kv)

        x = x + self.drop(self.self_attn(h, h, rope_cos=rope_cos, rope_sin=rope_sin, is_causal=True))
        x = x + self.drop(self.cross_attn(self.norm2(x), memory))
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x


# ---------------------------------------------------------------------------
# Auxiliary UV-Flow Dewarping Head (0% Inference Cost)
# ---------------------------------------------------------------------------

class UVFlowHead(nn.Module):
    """Predicts dense 3-channel ``(u, v, valid_logit)`` map from encoder features.

    Supervised during training by ``photo-degrade --export-masks`` UV maps;
    completely bypassed when ``use_uv_aux=False`` or in inference mode.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        mid = max(128, d_model // 2)
        self.net = nn.Sequential(
            nn.Conv2d(d_model, mid, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, mid // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid // 2, 3, kernel_size=1, bias=True),
        )

    def forward(self, feat_2d: torch.Tensor) -> torch.Tensor:
        """Returns ``(B, 3, H', W')`` where ``[0:2]`` are sigmoid ``(u, v)`` and ``[2]`` is ``valid_logit``."""
        raw = self.net(feat_2d)
        uv = torch.sigmoid(raw[:, 0:2])
        valid_logit = raw[:, 2:3]
        return torch.cat([uv, valid_logit], dim=1)


def compute_uv_flow_loss(
    uv_pred: torch.Tensor,
    uv_target: torch.Tensor,
) -> torch.Tensor:
    """Compute masked Smooth-L1 loss on ``(u, v)`` + BCE loss on ``valid`` channel.

    Args:
        uv_pred: ``(B, 3, H', W')`` from ``UVFlowHead`` (channels 0..1 in [0,1], ch 2 logit).
        uv_target: ``(B, 3, H_t, W_t)`` float tensor with ``(u, v, valid)`` in ``[0, 1]``.
    """
    if uv_target.shape[-2:] != uv_pred.shape[-2:]:
        uv_target = F.interpolate(
            uv_target.to(uv_pred.dtype),
            size=uv_pred.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    else:
        uv_target = uv_target.to(uv_pred.dtype)

    pred_uv = uv_pred[:, 0:2]
    pred_valid_logit = uv_pred[:, 2:3]
    tgt_uv = uv_target[:, 0:2]
    tgt_valid = uv_target[:, 2:3].clamp(0.0, 1.0)

    valid_mask = (tgt_valid > 0.5).to(uv_pred.dtype)
    denom = valid_mask.sum().clamp(min=1.0) * 2.0
    uv_l1 = (F.smooth_l1_loss(pred_uv, tgt_uv, reduction="none") * valid_mask).sum() / denom
    valid_bce = F.binary_cross_entropy_with_logits(pred_valid_logit, tgt_valid)
    return uv_l1 + 0.5 * valid_bce


def load_uv_flow_mask(path: Path) -> np.ndarray:
    """Load a ``photo-degrade --export-masks`` UV flow mask (``.npy`` or 16-bit PNG).

    Returns a float32 ``(3, H, W)`` array with channels ``(u, v, valid)`` in ``[0, 1]``.
    """
    p = Path(path)
    if p.suffix.lower() == ".npy":
        arr = np.load(p).astype(np.float32)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return np.transpose(arr, (2, 0, 1))
        if arr.ndim == 3 and arr.shape[0] == 3:
            return arr
        raise ValueError(f"Unexpected UV .npy shape {arr.shape} in {p}")
    # 16-bit PNG (or 8-bit fallback)
    img = Image.open(p)
    arr = np.asarray(img)
    if arr.dtype == np.uint16:
        arr = arr.astype(np.float32) / 65535.0
    else:
        arr = arr.astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, np.ones_like(arr)], axis=-1)
    return np.transpose(arr[..., :3], (2, 0, 1))


# ---------------------------------------------------------------------------
# Multi-Token Prediction (MTP) Head
# ---------------------------------------------------------------------------

class MTPHead(nn.Module):
    """Lightweight parallel Multi-Token Prediction projection head.

    Maps decoder hidden state ``h_t`` to a latent state for predicting token
    ``t + offset`` via the shared ``lm_head`` weights.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + F.silu(self.proj(self.norm(h)))


# ---------------------------------------------------------------------------
# Native Symmetric Group-Wise INT4 QAT (Zero Schema Change)
# ---------------------------------------------------------------------------

def fake_quant_int4_ste(w: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Symmetric group-wise INT4 weight fake-quantization with Straight-Through Estimator (STE).

    Matches ONNX Runtime ``MatMulNBits`` symmetric INT4 (``[-8, 7]`` per group of
    ``block_size`` along ``in_features``), padding non-multiples of ``block_size``
    with zeros before grouping and slicing back to the original shape.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    orig_shape = w.shape
    in_f = orig_shape[-1]
    pad = (block_size - (in_f % block_size)) % block_size
    w_f = w.float()
    if pad:
        w_f = F.pad(w_f, (0, pad))
    w_g = w_f.reshape(-1, block_size)
    scale = (w_g.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
    q = torch.round(w_g / scale).clamp(-8.0, 7.0)
    w_dq = (q * scale).reshape(*orig_shape[:-1], -1)
    if pad:
        w_dq = w_dq[..., :in_f]
    w_dq = w_dq.to(w.dtype)
    return w + (w_dq - w).detach()


@torch.no_grad()
def _fake_quant_int4_delta(w: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Compute detached quantization residual ``(w_dq - w)`` for cached STE forward."""
    orig_shape = w.shape
    in_f = orig_shape[-1]
    pad = (block_size - (in_f % block_size)) % block_size
    w_f = w.detach().float()
    if pad:
        w_f = F.pad(w_f, (0, pad))
    w_g = w_f.reshape(-1, block_size)
    scale = (w_g.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
    q = torch.round(w_g / scale).clamp(-8.0, 7.0)
    w_dq = (q * scale).reshape(*orig_shape[:-1], -1)
    if pad:
        w_dq = w_dq[..., :in_f]
    return (w_dq.to(w.dtype) - w.detach()).detach()


class QATInt4Controller:
    """Zero-schema-change symmetric group-wise INT4 QAT controller for ``UniOMRNet``.

    Monkey-patches ``forward`` on Transformer ``nn.Linear`` layers inside
    ``enc_layers``, ``dec_layers``, and ``mtp_heads`` (skipping ``lm_head``,
    ``backbone``, ``router``, ``tok_emb``, ``pos2d_proj``, and norms) without
    adding parameters or buffers, preserving 100% ``state_dict()`` compatibility
    (``strict=True``). Caches detached fake-quantization deltas per optimizer
    step so repeated micro-batches / CASS passes / grad-checkpoint recomputes
    cost only a single elementwise add (bit-identical STE gradients).
    """

    TARGET_ROOTS: Tuple[str, ...] = ("enc_layers", "dec_layers", "mtp_heads")

    def __init__(self, model: nn.Module, block_size: int = 32, enabled: bool = False) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.model = model
        self.block_size = int(block_size)
        self.enabled = bool(enabled)
        self._orig_forwards: Dict[nn.Linear, Any] = {}
        self._cached_deltas: Dict[nn.Linear, Tuple[int, torch.Tensor]] = {}
        self.target_names: List[str] = []
        self._attach()
        if self.enabled:
            self.refresh_cache()

    def _attach(self) -> None:
        for root_name in self.TARGET_ROOTS:
            root_mod = getattr(self.model, root_name, None)
            if root_mod is None:
                continue
            for sub_name, mod in root_mod.named_modules():
                if isinstance(mod, nn.Linear) and mod not in self._orig_forwards:
                    full_name = f"{root_name}.{sub_name}" if sub_name else root_name
                    self._orig_forwards[mod] = mod.forward
                    self.target_names.append(full_name)
                    self._patch_linear(mod)

    def _patch_linear(self, mod: nn.Linear) -> None:
        controller = self

        def _qat_forward(x: torch.Tensor) -> torch.Tensor:
            if controller.enabled:
                w = mod.weight
                entry = controller._cached_deltas.get(mod)
                if (
                    entry is None
                    or entry[0] != w._version
                    or entry[1].device != w.device
                    or entry[1].dtype != w.dtype
                ):
                    delta = _fake_quant_int4_delta(w, block_size=controller.block_size)
                    controller._cached_deltas[mod] = (w._version, delta)
                else:
                    delta = entry[1]
                return F.linear(x, w + delta, mod.bias)
            return F.linear(x, mod.weight, mod.bias)

        mod._qat_enabled = self.enabled  # type: ignore[attr-defined]
        mod.forward = _qat_forward  # type: ignore[method-assign]

    @property
    def num_layers(self) -> int:
        return len(self.target_names)

    def refresh_cache(self) -> None:
        """Recompute cached detached INT4 deltas for all patched Linear weights."""
        self._cached_deltas.clear()
        for mod in self._orig_forwards:
            w = mod.weight
            self._cached_deltas[mod] = (
                w._version,
                _fake_quant_int4_delta(w, block_size=self.block_size),
            )

    def invalidate_cache(self) -> None:
        """Clear cached INT4 deltas so the next forward recomputes them."""
        self._cached_deltas.clear()

    def enable(self) -> None:
        self.enabled = True
        for mod in self._orig_forwards:
            mod._qat_enabled = True  # type: ignore[attr-defined]
        self.refresh_cache()

    def disable(self) -> None:
        self.enabled = False
        for mod in self._orig_forwards:
            mod._qat_enabled = False  # type: ignore[attr-defined]
        self.invalidate_cache()

    def detach(self) -> None:
        """Restore original ``forward`` methods on all patched ``nn.Linear`` modules."""
        for mod, orig_fwd in self._orig_forwards.items():
            mod.forward = orig_fwd  # type: ignore[method-assign]
            mod._qat_enabled = False  # type: ignore[attr-defined]
        self._orig_forwards.clear()
        self._cached_deltas.clear()
        self.target_names.clear()


# ---------------------------------------------------------------------------
# UniOMRNet — Full Unified Model
# ---------------------------------------------------------------------------

class UniOMRNet(nn.Module):
    """Unified Full-Page & Single-Staff OMR Network."""

    def __init__(self, cfg: Optional[UniOMRConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else UniOMRConfig()
        c = self.cfg
        d_ff = int(c.d_model * c.ffn_mult)
        head_dim = c.d_model // c.n_heads

        # 1. Native dynamic-resolution conv backbone (stride 16, 8, or 4x8)
        self.backbone = DynamicConvBackbone(
            d_model=c.d_model,
            stride=c.backbone_stride,
            mixstyle_prob=c.mixstyle_prob,
        )

        # 2. Ink-saliency visual token router
        self.router = InkTokenRouter(
            d_model=c.d_model,
            keep_ratio=c.keep_ratio,
            n_bg_summary=c.n_bg_summary,
            use_ink_prior=c.use_ink_prior,
            dynamic_routing=c.dynamic_routing,
            min_keep_ratio=c.min_keep_ratio,
            max_keep_ratio=c.max_keep_ratio,
            saliency_thr=c.saliency_thr,
        )

        # 3. 2D RoPE Transformer Encoder + explicit 2D sinusoidal coords into memory
        #    (RoPE2D only rotates Q/K inside encoder self-attention; adding explicit 2D
        #    Fourier/sinusoidal (y, x) embeddings directly into routed_tokens and mem
        #    ensures decoder cross-attention knows exact reading order (x) & pitch height (y)
        #    of every sparse routed token!)
        self.rope2d = RoPE2D(head_dim=head_dim, base=c.rope_base)
        self.pos2d_proj = nn.Linear(c.d_model, c.d_model, bias=False)
        nn.init.zeros_(self.pos2d_proj.weight)
        self.enc_layers = nn.ModuleList([
            EncoderLayer(c.d_model, c.n_heads, d_ff, dropout=c.dropout)
            for _ in range(c.n_enc_layers)
        ])
        self.enc_norm = RMSNorm(c.d_model)

        # 4. Auxiliary UV-flow head (training-only, 0% infer cost when skipped/stripped)
        self.uv_head: Optional[UVFlowHead] = UVFlowHead(c.d_model) if c.use_uv_aux else None

        # 5. Causal Transformer Decoder with 1D RoPE + MTP-k heads
        pad_idx = PAD_ID if PAD_ID < c.vocab_size else (c.vocab_size - 4 if c.vocab_size >= 4 else None)
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model, padding_idx=pad_idx)
        self.rope1d = RoPE1D(head_dim=head_dim, base=c.rope_base)
        self.dec_layers = nn.ModuleList([
            DecoderLayer(c.d_model, c.n_heads, d_ff, dropout=c.dropout)
            for _ in range(c.n_dec_layers)
        ])
        self.dec_norm = RMSNorm(c.d_model)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)

        # MTP auxiliary heads for offsets +2 .. +mtp_k (shared lm_head projection)
        n_extra_mtp = max(0, int(c.mtp_k) - 1)
        self.mtp_heads = nn.ModuleList([MTPHead(c.d_model) for _ in range(n_extra_mtp)])
        self._struct_weight_cache: Dict[Tuple[int, float, torch.device, torch.dtype], torch.Tensor] = {}

    def _sinusoidal_pos2d(
        self,
        coords: torch.Tensor,
        dtype: torch.dtype,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Build (B, L, D) 2D sinusoidal positional embeddings from normalized (y, x) coords."""
        d = self.cfg.d_model
        q = d // 4
        device = coords.device
        freqs = torch.exp(
            torch.arange(0, q, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / max(1, q))
        )
        y_raw = coords[..., 0].to(torch.float32)
        x_raw = coords[..., 1].to(torch.float32)
        if grid_hw is not None:
            h_p, w_p = int(grid_hw[0]), int(grid_hw[1])
            y_norm = y_raw / float(max(1, h_p - 1))
            x_norm = x_raw / float(max(1, w_p - 1))
        else:
            y_norm = y_raw
            x_norm = x_raw
        # Scale normalized [0, 1] coords to [0, 128] so multi-scale sin/cos resolve fine pitch & measure x
        y = y_norm * 128.0
        x = x_norm * 128.0
        fy = y.unsqueeze(-1) * freqs
        fx = x.unsqueeze(-1) * freqs
        pe = torch.cat([fy.sin(), fy.cos(), fx.sin(), fx.cos()], dim=-1)
        if pe.shape[-1] < d:
            pe = F.pad(pe, (0, d - pe.shape[-1]))
        return pe.to(dtype)

    def encode_image(
        self,
        images: torch.Tensor,
        keep_ratio_override: Optional[float] = None,
        return_aux: Optional[bool] = None,
        compute_ink_recall: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
        """Encode arbitrary-resolution ``(B, 3, H, W)`` images into routed memory tokens."""
        backbone_in = (
            images.to(memory_format=torch.channels_last)
            if self.backbone.stage1.down[0].weight.is_contiguous(memory_format=torch.channels_last)
            else images
        )
        feat_2d = self.backbone(backbone_in)  # (B, D, H', W')
        routed_tokens, routed_coords, router_info = self.router(
            feat_2d,
            images=images,
            keep_ratio_override=keep_ratio_override,
            compute_ink_recall=compute_ink_recall,
        )

        pos2d = self.pos2d_proj(
            self._sinusoidal_pos2d(
                routed_coords,
                dtype=routed_tokens.dtype,
                grid_hw=router_info["grid_hw"],
            )
        )
        cos2d, sin2d = self.rope2d(routed_coords, dtype=routed_tokens.dtype)
        mem = routed_tokens + pos2d
        if (
            self.training
            and self.cfg.grad_checkpoint
            and torch.is_grad_enabled()
            and (mem.shape[0] * mem.shape[1] > self.cfg.ckpt_enc_tokens)
        ):
            for layer in self.enc_layers:
                mem = _grad_ckpt(
                    lambda _m, _c, _s, _l=layer: _l(_m, rope_cos=_c, rope_sin=_s),
                    mem, cos2d, sin2d,
                    use_reentrant=False,
                )
        else:
            for layer in self.enc_layers:
                mem = layer(mem, rope_cos=cos2d, rope_sin=sin2d)
        mem = self.enc_norm(mem) + pos2d

        # Auxiliary UV-flow head: skipped at inference unless explicitly requested.
        want_aux = self.training if return_aux is None else bool(return_aux)
        uv_pred: Optional[torch.Tensor] = None
        if want_aux and self.uv_head is not None:
            B, D, H_p, W_p = feat_2d.shape
            k_kept = int(router_info["k_kept"])
            kept_idx = router_info["kept_idx"]  # (B, k_kept)
            # Scatter encoder-refined kept tokens back onto the dense 2D grid.
            dense_flat = feat_2d.permute(0, 2, 3, 1).reshape(B, H_p * W_p, D).clone()  # (B, N, D)
            idx_exp = kept_idx.unsqueeze(-1).expand(-1, -1, D)
            dense_flat.scatter_add_(1, idx_exp, mem[:, :k_kept, :])
            dense_2d = dense_flat.transpose(1, 2).view(B, D, H_p, W_p)
            uv_pred = self.uv_head(dense_2d)

        return mem, uv_pred, router_info

    def decode_tokens(
        self,
        tgt_ids: torch.Tensor,
        memory: Optional[torch.Tensor],
        return_mtp: Optional[bool] = None,
        past_kvs: Optional[List[Any]] = None,
        use_cache: bool = False,
        apply_tok_dropout: bool = True,
    ) -> Any:
        """Run causal decoder over ``tgt_ids`` ``(B, T)`` conditioned on ``memory``.

        When ``use_cache=False`` (default), returns ``(logits, mtp_logits)``.
        When ``use_cache=True``, returns ``(logits, mtp_logits, new_past_kvs)``.
        """
        _, T = tgt_ids.shape
        inp_ids = tgt_ids
        if self.training and apply_tok_dropout and self.cfg.tok_dropout > 0.0 and not use_cache:
            drop_mask = (
                (torch.rand_like(inp_ids, dtype=torch.float32) < self.cfg.tok_dropout)
                & (inp_ids != PAD_ID)
                & (inp_ids != BOS_ID)
            )
            rand_toks = torch.randint(0, len(data.VOCAB), inp_ids.shape, device=inp_ids.device, dtype=inp_ids.dtype)
            inp_ids = torch.where(drop_mask, rand_toks, inp_ids)
        x = self.tok_emb(inp_ids)
        past_len = 0
        if past_kvs is not None and len(past_kvs) > 0 and past_kvs[0] is not None and past_kvs[0][0] is not None:
            past_len = int(past_kvs[0][0][0].shape[2])

        cos_all, sin_all = self.rope1d(past_len + T, device=x.device, dtype=x.dtype)
        cos1d = cos_all[:, :, past_len : past_len + T, :]
        sin1d = sin_all[:, :, past_len : past_len + T, :]

        use_dec_ckpt = (
            self.training
            and self.cfg.grad_checkpoint
            and torch.is_grad_enabled()
            and (x.shape[0] * x.shape[1] > self.cfg.ckpt_dec_tokens)
        )
        new_past_kvs: List[Any] = []
        for idx, layer in enumerate(self.dec_layers):
            layer_past = past_kvs[idx] if past_kvs is not None else None
            if use_cache:
                x, layer_kv = layer(
                    x, memory=memory, rope_cos=cos1d, rope_sin=sin1d,
                    past_kv=layer_past, use_cache=True,
                )
                new_past_kvs.append(layer_kv)
            elif use_dec_ckpt:
                x = _grad_ckpt(
                    lambda _x, _m, _c, _s, _l=layer: _l(_x, memory=_m, rope_cos=_c, rope_sin=_s),
                    x, memory, cos1d, sin1d,
                    use_reentrant=False,
                )
            else:
                x = layer(x, memory=memory, rope_cos=cos1d, rope_sin=sin1d)
        h = self.dec_norm(x)

        logits = self.lm_head(h)
        want_mtp = self.training if return_mtp is None else bool(return_mtp)
        mtp_logits: List[torch.Tensor] = []
        if want_mtp and len(self.mtp_heads) > 0:
            for head in self.mtp_heads:
                mtp_logits.append(self.lm_head(head(h)))
        if use_cache:
            return logits, mtp_logits, new_past_kvs
        return logits, mtp_logits

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        max_len: int = 256,
        keep_ratio_override: Optional[float] = None,
        return_info: bool = False,
        return_conf: bool = False,
    ) -> Any:
        """Fast KV-cached greedy autoregressive decoding (0% aux/MTP overhead).

        Args:
            images: ``(B, 3, H, W)`` float tensor in ``[0, 1]``.
            max_len: maximum number of generated tokens after ``BOS_ID``.
            keep_ratio_override: optional runtime keep_ratio for ``InkTokenRouter``.
            return_info: if True, include ``router_info`` in the return tuple.
            return_conf: if True, include ``(mean_conf, reached_eos)`` in the return tuple.

        Returns:
            ``seq_ids`` of shape ``(B, L)`` starting with ``BOS_ID`` (or tuple when
            ``return_info`` / ``return_conf`` are enabled).
        """
        mem, _, router_info = self.encode_image(
            images,
            keep_ratio_override=keep_ratio_override,
            return_aux=False,
        )
        B = images.shape[0]
        device = images.device
        cur_ids = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
        past_kvs: Optional[List[Any]] = None
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        out_tokens: List[torch.Tensor] = [cur_ids]
        prob_sum = torch.zeros(B, dtype=torch.float32, device=device) if return_conf else None
        tok_cnt = torch.zeros(B, dtype=torch.float32, device=device) if return_conf else None

        for _ in range(max_len):
            logits, _, past_kvs = self.decode_tokens(
                cur_ids,
                memory=mem if past_kvs is None else None,
                return_mtp=False,
                past_kvs=past_kvs,
                use_cache=True,
            )
            step_logits = logits[:, -1, :]
            if return_conf:
                step_probs = F.softmax(step_logits.float(), dim=-1)
                next_prob, next_tok = step_probs.max(dim=-1)
                active_f = (~finished).to(torch.float32)
                assert prob_sum is not None and tok_cnt is not None
                prob_sum = prob_sum + next_prob * active_f
                tok_cnt = tok_cnt + active_f
            else:
                next_tok = step_logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok)
            out_tokens.append(next_tok.unsqueeze(1))
            finished = finished | (next_tok == EOS_ID)
            if bool(finished.all()):
                break
            cur_ids = next_tok.unsqueeze(1)

        seq = torch.cat(out_tokens, dim=1)
        if return_conf:
            assert prob_sum is not None and tok_cnt is not None
            mean_conf = prob_sum / tok_cnt.clamp(min=1.0)
            if return_info:
                return seq, router_info, mean_conf, finished
            return seq, mean_conf, finished
        if return_info:
            return seq, router_info
        return seq

    def forward(
        self,
        images: torch.Tensor,
        tgt_ids: torch.Tensor,
        keep_ratio_override: Optional[float] = None,
        return_aux: Optional[bool] = None,
        return_mtp: Optional[bool] = None,
        compute_ink_recall: bool = True,
    ) -> Dict[str, Any]:
        """Full encoder-decoder forward pass.

        Returns a dict with:
          - ``logits``: ``(B, T, V)`` next-token logits
          - ``mtp_logits``: list of ``(B, T, V)`` auxiliary lookahead logits (empty at infer)
          - ``uv_pred``: ``(B, 3, H', W')`` or ``None`` (skipped at infer)
          - ``router_info``: token compression metadata
        """
        mem, uv_pred, router_info = self.encode_image(
            images,
            keep_ratio_override=keep_ratio_override,
            return_aux=return_aux,
            compute_ink_recall=compute_ink_recall,
        )
        logits, mtp_logits = self.decode_tokens(tgt_ids, mem, return_mtp=return_mtp)
        return {
            "logits": logits,
            "mtp_logits": mtp_logits,
            "uv_pred": uv_pred,
            "router_info": router_info,
        }

    def _get_struct_token_weights(
        self,
        vocab_size: int,
        weight: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build and cache 1D per-token CE weights upweighting header/structural and micro-rhythm tokens."""
        w_val = float(weight)
        key = (int(vocab_size), w_val, device, dtype)
        cached = self._struct_weight_cache.get(key)
        if cached is not None:
            return cached
        tok_w = torch.ones(int(vocab_size), device=device, dtype=dtype)
        if w_val <= 1.0:
            self._struct_weight_cache[key] = tok_w
            return tok_w
        micro_w = 0.5 * (1.0 + w_val)
        for tok, tid in UNI_TOKEN_TO_ID.items():
            if tid >= vocab_size:
                continue
            if (
                tok.startswith("clef-")
                or tok.startswith("key")
                or tok.startswith("time-")
                or tok == SYS_TOKEN
                or tok == "<staff>"
                or tok.startswith("voice-")
                or tok == "grace"
                or tok == "bar"
                or (tok.startswith("bar-") and tok != "bar-rest")
            ):
                tok_w[tid] = w_val
            elif (
                tok.startswith("tuplet-start-")
                or tok == "tuplet-stop"
                or tok in ("32nd", "64th", "a2", "a-2")
            ):
                tok_w[tid] = micro_w
        if vocab_size != VOCAB_SIZE and vocab_size >= 4:
            # Ensure tail <sys> token is upweighted even on legacy vocab sizes (e.g. 182)
            tok_w[vocab_size - 1] = w_val
        self._struct_weight_cache[key] = tok_w
        return tok_w

    def compute_loss(
        self,
        out: Dict[str, Any],
        targets: torch.Tensor,
        uv_target: Optional[torch.Tensor] = None,
        mtp_loss_weight: float = 0.30,
        uv_loss_weight: float = 0.20,
        saliency_loss_weight: float = 0.10,
        struct_tok_weight: float = 1.0,
        label_smoothing: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Compute combined CE + MTP-k + auxiliary UV-flow + router saliency BCE losses.

        Args:
            out: dict returned by ``forward(images, tgt_ids)`` where ``tgt_ids``
                is ``seq[:, :-1]`` and ``targets`` is ``seq[:, 1:]`` of shape ``(B, T)``.
            targets: ``(B, T)`` next-token target IDs (with ``PAD_ID`` ignored).
            uv_target: optional ``(B, 3, H, W)`` ground-truth ``(u, v, valid)`` map.
            saliency_loss_weight: weight on lightweight BCE supervision of ``saliency_logits``.
            struct_tok_weight: optional loss multiplier (> 1.0) on header/structural tokens
                (``clef-*``, ``key*``, ``time-*``, ``<sys>``, ``grace``, ``bar*``).
            label_smoothing: optional label smoothing factor in ``[0, 1)`` for main CE loss.
        """
        logits: torch.Tensor = out["logits"]
        V = logits.shape[-1]
        ce_weight: Optional[torch.Tensor] = None
        if float(struct_tok_weight) > 1.0:
            ce_weight = self._get_struct_token_weights(
                V, float(struct_tok_weight), logits.device, logits.dtype
            )
        ce_loss = F.cross_entropy(
            logits.reshape(-1, V),
            targets.reshape(-1),
            weight=ce_weight,
            ignore_index=PAD_ID,
            label_smoothing=float(label_smoothing),
        )

        # Multi-Token Prediction auxiliary losses for offsets +2 .. +mtp_k
        mtp_logits: List[torch.Tensor] = out.get("mtp_logits", [])
        T = targets.shape[1]
        mtp_terms: List[torch.Tensor] = []
        for idx, m_logits in enumerate(mtp_logits):
            shift = idx + 1  # shift=1 -> predicts targets[:, 1:] from pos t (i.e. t+2)
            if T > shift:
                m_pred = m_logits[:, :-shift, :].reshape(-1, V)
                m_tgt = targets[:, shift:].reshape(-1)
                m_loss = F.cross_entropy(m_pred, m_tgt, ignore_index=PAD_ID)
                mtp_terms.append(torch.nan_to_num(m_loss, nan=0.0))
        if mtp_terms:
            mtp_loss = torch.stack(mtp_terms).mean()
        else:
            mtp_loss = logits.new_zeros(())

        # Auxiliary UV-flow dewarping loss
        uv_pred: Optional[torch.Tensor] = out.get("uv_pred")
        if uv_pred is not None and uv_target is not None and uv_loss_weight > 0.0:
            uv_loss = compute_uv_flow_loss(uv_pred, uv_target)
        else:
            uv_loss = logits.new_zeros(())

        # Auxiliary InkTokenRouter saliency BCE loss (0% inference cost)
        rinfo = out.get("router_info") or {}
        sal_logits: Optional[torch.Tensor] = rinfo.get("saliency_logits")
        ink_target: Optional[torch.Tensor] = rinfo.get("ink_target")
        if sal_logits is not None and ink_target is not None and saliency_loss_weight > 0.0:
            saliency_loss = F.binary_cross_entropy_with_logits(
                sal_logits.float(), ink_target.float()
            ).to(logits.dtype)
        else:
            saliency_loss = logits.new_zeros(())

        total_loss = (
            ce_loss
            + mtp_loss_weight * mtp_loss
            + uv_loss_weight * uv_loss
            + saliency_loss_weight * saliency_loss
        )
        return {
            "loss": total_loss,
            "ce_loss": ce_loss,
            "mtp_loss": mtp_loss,
            "uv_loss": uv_loss,
            "saliency_loss": saliency_loss,
        }

    def param_summary(self) -> Dict[str, Any]:
        """Return exact parameter counts and quantized byte sizes (FP16/INT8/INT4)."""
        total_params = sum(p.numel() for p in self.parameters())
        uv_params = sum(p.numel() for p in self.uv_head.parameters()) if self.uv_head is not None else 0
        mtp_params = sum(p.numel() for p in self.mtp_heads.parameters())
        infer_params = total_params - uv_params - mtp_params
        infer_with_mtp_params = total_params - uv_params

        def _mb(n_params: int, bytes_per_param: float) -> float:
            return (n_params * bytes_per_param) / 1_000_000.0

        return {
            "total_params": total_params,
            "infer_params": infer_params,
            "infer_with_mtp_params": infer_with_mtp_params,
            "uv_aux_params": uv_params,
            "mtp_aux_params": mtp_params,
            "fp32_mb": _mb(infer_params, 4.0),
            "fp16_mb": _mb(infer_params, 2.0),
            "int8_mb": _mb(infer_params, 1.0),
            "int4_mb": _mb(infer_params, 0.5),
            "total_fp16_mb": _mb(total_params, 2.0),
            "total_int8_mb": _mb(total_params, 1.0),
            "total_int4_mb": _mb(total_params, 0.5),
        }


# ---------------------------------------------------------------------------
# Real Strip & Full-Page Data Loaders + Online Degradation
# ---------------------------------------------------------------------------

_STRIP_SYS_RE = re.compile(r"^(.+)_s(\d+)-bekern\.txt$")
_IMG_EXTS = (".png", ".jpg", ".jpeg")


def _round_mult16(val: float, min_val: int = 16, max_val: Optional[int] = None) -> int:
    r = max(min_val, int(round(val / 16.0)) * 16)
    if max_val is not None:
        max_m16 = max(min_val, (int(max_val) // 16) * 16)
        r = min(r, max_m16)
    return r


def _find_matching_image(directory: Path, stem: str) -> Optional[Path]:
    for ext in _IMG_EXTS:
        cand = directory / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def _strip_group_key(stem: str) -> str:
    m = re.match(r"^(.+)_s\d+$", stem)
    base = m.group(1) if m else stem
    return data.piece_key(base)


def discover_strip_pairs(
    strip_dirs: Sequence[str | Path],
    max_samples: Optional[int] = None,
) -> List[Tuple[Path, Path]]:
    """Discover ``(image_path, bekern_path)`` strip pairs in ``strip_dirs``."""
    pairs: List[Tuple[Path, Path]] = []
    for raw_dir in strip_dirs:
        d = Path(raw_dir)
        if not d.is_dir():
            continue
        scan_dir = d
        # Convenience: allow passing dataset root containing stage2_strips/
        if (d / "stage2_strips").is_dir():
            has_direct = any(
                e.name.endswith("-bekern.txt") for _, e in zip(range(32), os.scandir(d))
            )
            if not has_direct:
                scan_dir = d / "stage2_strips"

        found: List[Tuple[Path, Path]] = []
        with os.scandir(scan_dir) as it:
            for entry in it:
                if not entry.is_file() or not entry.name.endswith("-bekern.txt"):
                    continue
                stem = entry.name[: -len("-bekern.txt")]
                img_path = _find_matching_image(scan_dir, stem)
                if img_path is not None:
                    found.append((img_path, Path(entry.path)))
                    if max_samples is not None and len(pairs) + len(found) >= max_samples:
                        break
        found.sort(key=lambda p: p[0].name)
        pairs.extend(found)
        if max_samples is not None and len(pairs) >= max_samples:
            pairs = pairs[:max_samples]
            break
    return pairs


def filter_fullpage_pairs_by_systems(
    fp_pairs: Sequence[Tuple[Any, ...]],
    max_systems_per_page: int = 16,
) -> Tuple[List[Tuple[Any, ...]], int]:
    """Drop full-page rows with more than ``max_systems_per_page`` systems (0 disables)."""
    limit = int(max_systems_per_page)
    if limit <= 0:
        return list(fp_pairs), 0
    kept = [p for p in fp_pairs if len(p[1]) <= limit]
    return kept, len(fp_pairs) - len(kept)


def discover_fullpage_pairs(
    fullpage_dirs: Sequence[str | Path],
    max_samples: Optional[int] = None,
) -> List[Tuple[Path, List[Path]]]:
    """Discover ``(page_image_path, [ordered_system_bekern_paths])`` full-page pairs.

    Accepts either dataset roots containing ``pages/`` + ``stage2_strips/``,
    or ``pages/`` directories directly (resolving sibling ``stage2_strips/``
    or direct ``<stem>-bekern.txt`` files).
    """
    pairs: List[Tuple[Path, List[Path]]] = []
    for raw_dir in fullpage_dirs:
        d = Path(raw_dir)
        if not d.is_dir():
            continue
        pages_dir = (d / "pages") if (d / "pages").is_dir() else d
        strips_dir: Optional[Path] = None
        for cand in (
            pages_dir.parent / "stage2_strips",
            d / "stage2_strips",
            pages_dir.parent / "strips",
            d / "strips",
        ):
            if cand.is_dir():
                strips_dir = cand
                break

        if max_samples is not None:
            # Fast bounded discovery for smoke tests: probe page images directly.
            found_fast: List[Tuple[Path, List[Path]]] = []
            with os.scandir(pages_dir) as it:
                for entry in it:
                    if not entry.is_file():
                        continue
                    ext = os.path.splitext(entry.name)[1].lower()
                    if ext not in _IMG_EXTS:
                        continue
                    stem = os.path.splitext(entry.name)[0]
                    sys_files: List[Tuple[int, Path]] = []
                    if strips_dir is not None:
                        for k in range(24):
                            cand_b = strips_dir / f"{stem}_s{k}-bekern.txt"
                            if cand_b.is_file():
                                sys_files.append((k, cand_b))
                    if not sys_files:
                        direct_b = pages_dir / f"{stem}-bekern.txt"
                        if direct_b.is_file():
                            sys_files.append((0, direct_b))
                    if sys_files:
                        sys_files.sort(key=lambda t: t[0])
                        found_fast.append((Path(entry.path), [p for _, p in sys_files]))
                        if len(pairs) + len(found_fast) >= max_samples:
                            break
            found_fast.sort(key=lambda t: t[0].name)
            pairs.extend(found_fast)
            if len(pairs) >= max_samples:
                pairs = pairs[:max_samples]
                break
            continue

        # Full directory scan: index all <stem>_s<k>-bekern.txt once.
        by_stem: Dict[str, List[Tuple[int, Path]]] = {}
        if strips_dir is not None:
            with os.scandir(strips_dir) as it:
                for entry in it:
                    if not entry.is_file() or not entry.name.endswith("-bekern.txt"):
                        continue
                    m = _STRIP_SYS_RE.match(entry.name)
                    if m is not None:
                        by_stem.setdefault(m.group(1), []).append((int(m.group(2)), Path(entry.path)))

        found_full: List[Tuple[Path, List[Path]]] = []
        with os.scandir(pages_dir) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                ext = os.path.splitext(entry.name)[1].lower()
                if ext not in _IMG_EXTS:
                    continue
                stem = os.path.splitext(entry.name)[0]
                sys_list = by_stem.get(stem)
                if sys_list:
                    sys_list_sorted = sorted(sys_list, key=lambda t: t[0])
                    found_full.append((Path(entry.path), [p for _, p in sys_list_sorted]))
                else:
                    direct_b = pages_dir / f"{stem}-bekern.txt"
                    if direct_b.is_file():
                        found_full.append((Path(entry.path), [direct_b]))
        found_full.sort(key=lambda t: t[0].name)
        pairs.extend(found_full)

    return pairs


def _bekern_source_keys(item: Any) -> List[str]:
    """Extract normalized underlying bekern source piece keys if bekern Path(s) are present."""
    if not (isinstance(item, (tuple, list)) and len(item) >= 2):
        return []
    bek = item[1]
    paths: List[Path] = []
    if isinstance(bek, Path):
        paths = [bek]
    elif isinstance(bek, (list, tuple)):
        paths = [p for p in bek if isinstance(p, Path)]
    out: List[str] = []
    for bp in paths:
        stem = bp.stem
        if stem.endswith("-bekern"):
            stem = stem[: -len("-bekern")]
        out.append(_strip_group_key(stem))
    return out


def split_train_val(
    items: Sequence[Any],
    key_fn: Any,
    val_count: int = 100,
    seed: int = 42,
) -> Tuple[List[Any], List[Any]]:
    """Deterministic group-aware train/val split with image-path dedup and bekern-stem grouping."""
    # 1. Deduplicate pairs by resolved image path first (preserving order).
    deduped: List[Any] = []
    seen_paths: set[str] = set()
    for item in items:
        if isinstance(item, (tuple, list)) and len(item) >= 1 and isinstance(item[0], Path):
            try:
                norm_p = str(item[0].resolve()).lower()
            except OSError:
                norm_p = str(item[0]).lower()
            if norm_p in seen_paths:
                continue
            seen_paths.add(norm_p)
        deduped.append(item)

    n = len(deduped)
    if n <= 1 or val_count <= 0:
        return list(deduped), []

    target_val = min(val_count, max(1, n // 5)) if n >= 2 else 0

    # 2. Group by key_fn AND any underlying bekern source stems via union-find so
    # items sharing either an image piece key or a bekern source stem never split.
    parent: Dict[str, str] = {}

    def _find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    item_primary_keys: List[str] = []
    for item in deduped:
        pk = str(key_fn(item))
        parent.setdefault(pk, pk)
        for bk in _bekern_source_keys(item):
            parent.setdefault(bk, bk)
            _union(pk, bk)
        item_primary_keys.append(pk)

    groups: Dict[str, List[Any]] = {}
    for item, pk in zip(deduped, item_primary_keys):
        groups.setdefault(_find(pk), []).append(item)

    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    val_items: List[Any] = []
    train_items: List[Any] = []
    for k in keys:
        grp = groups[k]
        if len(val_items) < target_val and (len(train_items) > 0 or len(keys) > 1):
            # Ensure train stays non-empty even when n == 2.
            if len(val_items) + len(grp) <= n - 1:
                val_items.extend(grp)
                continue
        train_items.extend(grp)

    if not train_items and val_items:
        train_items.append(val_items.pop())
    return train_items, val_items


def discover_unlabeled_images(
    unlabeled_dirs: Sequence[str | Path],
    max_samples: Optional[int] = None,
) -> List[Path]:
    """Recursively discover unlabeled ``.png/.jpg/.jpeg`` images."""
    found: List[Path] = []
    for raw_dir in unlabeled_dirs:
        d = Path(raw_dir)
        if not d.is_dir():
            continue
        dir_imgs: List[Path] = []
        for root_str, dirs, files in os.walk(d):
            dirs.sort()
            for fname in sorted(files):
                if os.path.splitext(fname)[1].lower() in _IMG_EXTS:
                    dir_imgs.append(Path(root_str) / fname)
                    if max_samples is not None and len(found) + len(dir_imgs) >= max_samples:
                        break
            if max_samples is not None and len(found) + len(dir_imgs) >= max_samples:
                break
        found.extend(dir_imgs)
        if max_samples is not None and len(found) >= max_samples:
            found = found[:max_samples]
            break
    return found


def apply_weak_augment(img: Image.Image, rng: Optional[random.Random] = None) -> Image.Image:
    """Mild brightness/contrast perturbation for EMA teacher weak view."""
    r = rng if rng is not None else random
    out = img
    if r.random() < 0.50:
        out = ImageEnhance.Brightness(out).enhance(r.uniform(0.94, 1.06))
    if r.random() < 0.50:
        out = ImageEnhance.Contrast(out).enhance(r.uniform(0.94, 1.06))
    return out


def _find_perspective_coeffs(
    dst_pts: Sequence[Tuple[float, float]],
    src_pts: Sequence[Tuple[float, float]],
) -> List[float]:
    """Solve 8-DOF homography coefficients mapping output ``dst_pts`` -> input ``src_pts`` for PIL."""
    rows: List[List[float]] = []
    rhs: List[float] = []
    for (x, y), (u, v) in zip(dst_pts, src_pts):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.append(v)
    A = np.asarray(rows, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    coeffs = np.linalg.solve(A, b)
    return [float(c) for c in coeffs]


def _fast_resize_rgb(img: Image.Image, size: Tuple[int, int]) -> Image.Image:
    """Fast RGB resize using OpenCV (INTER_AREA downscale / INTER_LINEAR upscale) when available."""
    tw, th = int(size[0]), int(size[1])
    if img.size == (tw, th):
        return img if img.mode == "RGB" else img.convert("RGB")
    if _cv2 is not None:
        if img.mode == "RGB":
            arr = np.asarray(img, dtype=np.uint8)
        elif img.mode == "RGBA":
            arr = _cv2.cvtColor(np.asarray(img, dtype=np.uint8), _cv2.COLOR_RGBA2RGB)
        else:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        h, w = arr.shape[:2]
        interp = _cv2.INTER_AREA if (tw < w * 0.75 or th < h * 0.75) else _cv2.INTER_LINEAR
        resized = _cv2.resize(arr, (tw, th), interpolation=interp)
        return Image.fromarray(resized, mode="RGB")
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    return rgb.resize((tw, th), Image.Resampling.BILINEAR)


def _fast_jpeg_roundtrip(img: Union[Image.Image, np.ndarray], quality: int) -> Union[Image.Image, np.ndarray]:
    """Fast JPEG compression round-trip using OpenCV when available, else PIL (preserves input type)."""
    is_pil = isinstance(img, Image.Image)
    q = int(quality)
    if _cv2 is not None:
        rgb_arr = (
            np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)
            if is_pil
            else np.asarray(img, dtype=np.uint8)
        )
        bgr = _cv2.cvtColor(rgb_arr, _cv2.COLOR_RGB2BGR)
        ok, enc = _cv2.imencode(".jpg", bgr, [int(_cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = _cv2.imdecode(enc, _cv2.IMREAD_COLOR)
            if dec is not None:
                out_rgb = _cv2.cvtColor(dec, _cv2.COLOR_BGR2RGB)
                return Image.fromarray(out_rgb, mode="RGB") if is_pil else out_rgb
    pil_in = img if is_pil else Image.fromarray(np.asarray(img, dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil_in.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    out_pil = Image.open(buf).convert("RGB")
    return out_pil if is_pil else np.asarray(out_pil, dtype=np.uint8)


def apply_clean_scale_jitter(
    img: Union[Image.Image, np.ndarray],
    rng: Optional[random.Random] = None,
) -> Union[Image.Image, np.ndarray]:
    """Mild clean-page scale jitter (0.90-1.00x) with white paper padding.

    Matches photo scale variation on clean unbordered pages without introducing
    dark borders. Preserves exact ``(W, H)`` dimensions and input type (PIL or uint8 ndarray).
    """
    r = rng if rng is not None else random
    is_pil = isinstance(img, Image.Image)
    if is_pil:
        out_pil = img if img.mode == "RGB" else img.convert("RGB")
        orig_w, orig_h = out_pil.size
    else:
        arr_in = np.asarray(img, dtype=np.uint8)
        orig_h, orig_w = arr_in.shape[:2]
    if orig_w < 32 or orig_h < 32:
        return out_pil if is_pil else arr_in
    scale = r.uniform(0.90, 1.00)
    new_w = max(16, int(round(orig_w * scale)))
    new_h = max(16, int(round(orig_h * scale)))
    if new_w >= orig_w and new_h >= orig_h:
        return out_pil if is_pil else arr_in
    bg_v = r.randint(246, 255)
    paper_fill = (bg_v, max(242, bg_v - r.randint(0, 3)), max(238, bg_v - r.randint(0, 6)))
    dx = r.randint(0, max(0, orig_w - new_w))
    dy = r.randint(0, max(0, orig_h - new_h))
    if _cv2 is not None:
        arr = np.asarray(out_pil, dtype=np.uint8) if is_pil else arr_in
        # Mild 0.90-1.00x downscale: INTER_LINEAR is ~5.7x faster than non-integer INTER_AREA with zero aliasing
        resized = _cv2.resize(arr, (new_w, new_h), interpolation=_cv2.INTER_LINEAR)
        canvas = np.empty((orig_h, orig_w, 3), dtype=np.uint8)
        canvas[:, :] = paper_fill
        canvas[dy : dy + new_h, dx : dx + new_w] = resized
        return Image.fromarray(canvas, mode="RGB") if is_pil else canvas
    pil_src = out_pil if is_pil else Image.fromarray(arr_in, mode="RGB")
    resized_pil = pil_src.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas_pil = Image.new("RGB", (orig_w, orig_h), paper_fill)
    canvas_pil.paste(resized_pil, (dx, dy))
    return canvas_pil if is_pil else np.asarray(canvas_pil, dtype=np.uint8)


def apply_offline_photo_rejit(
    img: Union[Image.Image, np.ndarray],
    rng: Optional[random.Random] = None,
) -> Union[Image.Image, np.ndarray]:
    """Light online photometric, micro-geometric, and border re-jitter for offline ``*_photo.jpg`` rows.

    Prevents static pixel memorization across epochs WITHOUT double heavy warping or aging:
      - Mild +/-15% brightness/contrast/gamma jitter via fast 256-entry LUT.
      - Micro-rotation (+/-2 deg), mild scale/shift, and diverse random border fill/crop
        (breaking the static ``DESK_BG=[25, 25, 30]`` border shortcut).
      - Light anisotropic blur or mild JPEG round-trip (``q in [75, 92]``).
    Preserves exact ``(H, W)`` dimensions and input type (PIL or uint8 ndarray).
    """
    r = rng if rng is not None else random
    is_pil = isinstance(img, Image.Image)
    if is_pil:
        pil_rgb = img if img.mode == "RGB" else img.convert("RGB")
        arr = np.array(pil_rgb, dtype=np.uint8, copy=True)
    else:
        arr = np.array(img, dtype=np.uint8, copy=True)
    orig_h, orig_w = arr.shape[:2]
    if orig_w < 32 or orig_h < 32:
        return Image.fromarray(arr, mode="RGB") if is_pil else arr

    # 1. Mild +/-15% brightness/contrast/gamma via 256-entry LUT
    contrast = r.uniform(0.85, 1.15)
    gain = r.uniform(0.88, 1.12)
    gamma = r.uniform(0.85, 1.15)
    beta = r.uniform(-14.0, 14.0)
    lut_x = np.arange(256, dtype=np.float32) / 255.0
    lut_y = np.power(np.clip(lut_x, 0.0, 1.0), gamma) * 255.0
    lut_y = (lut_y - 127.5) * contrast + 127.5
    lut_y = lut_y * gain + beta
    lut = np.clip(np.rint(lut_y), 0, 255).astype(np.uint8)
    if _cv2 is not None:
        arr = _cv2.LUT(arr, lut)
    else:
        arr = lut[arr]

    # 2. +/-2 deg micro-rotation + mild scale/shift + diverse non-DESK_BG border fill
    tone_kind = r.randrange(3)
    if tone_kind == 0:
        # Bright paper / off-white
        v = r.randint(220, 252)
        border_fill = (v, max(210, v - r.randint(0, 8)), max(200, v - r.randint(0, 16)))
    elif tone_kind == 1:
        # Warm wood / desk / table
        br = r.randint(95, 195)
        bg = r.randint(75, min(br, 175))
        bb = r.randint(50, min(bg, 150))
        border_fill = (br, bg, bb)
    else:
        # Neutral mid-gray / cool surface (avoids static [25, 25, 30])
        v = r.randint(60, 205)
        border_fill = (
            max(45, min(225, v + r.randint(-10, 10))),
            max(45, min(225, v + r.randint(-10, 10))),
            max(45, min(225, v + r.randint(-10, 10))),
        )

    angle_deg = r.uniform(-2.0, 2.0)
    if abs(angle_deg) < 0.2:
        angle_deg = 0.4 if angle_deg >= 0.0 else -0.4
    scale = r.uniform(0.96, 1.03)
    tx = r.uniform(-0.015, 0.015) * orig_w
    ty = r.uniform(-0.015, 0.015) * orig_h

    if _cv2 is not None:
        mat = _cv2.getRotationMatrix2D((orig_w * 0.5, orig_h * 0.5), angle_deg, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        arr = _cv2.warpAffine(
            arr,
            mat,
            (orig_w, orig_h),
            flags=_cv2.INTER_LINEAR,
            borderMode=_cv2.BORDER_CONSTANT,
            borderValue=border_fill,
        )
    else:
        pil_rot = Image.fromarray(arr, mode="RGB").rotate(
            angle_deg,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=border_fill,
        )
        arr = np.array(pil_rot, dtype=np.uint8, copy=True)

    # Optional light border strip replacement/pad (1-2.5% on 1-2 random edges) to break DESK_BG shortcut
    if r.random() < 0.50:
        for _ in range(r.randint(1, 2)):
            side = r.randrange(4)
            bw = max(1, int(round(orig_w * r.uniform(0.008, 0.025))))
            bh = max(1, int(round(orig_h * r.uniform(0.008, 0.025))))
            if side == 0:
                arr[:bh, :, :] = border_fill
            elif side == 1:
                arr[orig_h - bh :, :, :] = border_fill
            elif side == 2:
                arr[:, :bw, :] = border_fill
            else:
                arr[:, orig_w - bw :, :] = border_fill

    # 3. Light anisotropic blur OR mild JPEG round-trip (q in [75, 92])
    if r.random() < 0.50:
        if _cv2 is not None:
            sx = r.uniform(0.25, 0.85)
            sy = r.uniform(0.25, 0.85)
            arr = _cv2.GaussianBlur(arr, (3, 3), sigmaX=sx, sigmaY=sy)
        else:
            arr = _fast_jpeg_roundtrip(arr, quality=r.randint(75, 92))  # type: ignore[assignment]
    else:
        arr = _fast_jpeg_roundtrip(arr, quality=r.randint(75, 92))  # type: ignore[assignment]

    return Image.fromarray(arr, mode="RGB") if is_pil else arr


def _add_archival_empty_staves(arr: np.ndarray, r: Any) -> None:
    """Draw 1-2 faint empty pre-ruled 5-line staves in quiet top/bottom margins or inter-system gaps (in-place)."""
    h, w = arr.shape[:2]
    if h < 128 or w < 64:
        return
    spacing = max(2, int(round(h * r.uniform(0.0045, 0.0075))))
    staff_h = spacing * 4 + 1
    x0 = int(round(w * r.uniform(0.06, 0.12)))
    x1 = int(round(w * r.uniform(0.88, 0.94)))
    if x1 <= x0 + 16:
        return

    candidates: List[int] = []
    # Top quiet margin band
    top_y0 = max(2, int(round(h * 0.025)))
    top_y1 = min(h - staff_h - 2, int(round(h * 0.12)) - staff_h)
    if top_y1 >= top_y0:
        band = arr[top_y0 : top_y1 + staff_h, x0:x1]
        if float(band.mean()) > 0.85:
            candidates.append(r.randint(top_y0, top_y1))
    # Bottom quiet margin band
    bot_y0 = max(2, int(round(h * 0.88)))
    bot_y1 = min(h - staff_h - 2, int(round(h * 0.975)) - staff_h)
    if bot_y1 >= bot_y0:
        band = arr[bot_y0 : bot_y1 + staff_h, x0:x1]
        if float(band.mean()) > 0.85:
            candidates.append(r.randint(bot_y0, bot_y1))
    # Inter-system quiet gaps (between 14% and 86% of page height)
    mid_y0 = max(2, int(round(h * 0.14)))
    mid_y1 = min(h - staff_h - 2, int(round(h * 0.86)) - staff_h)
    if mid_y1 >= mid_y0:
        row_means = arr[mid_y0 : mid_y1 + staff_h, x0:x1].mean(axis=1)
        pad_gap = max(3, spacing)
        min_gap = staff_h + 2 * pad_gap
        quiet = row_means > 0.94
        run_start: Optional[int] = None
        inter_cands: List[int] = []
        for idx_q, is_q in enumerate(quiet):
            if is_q:
                if run_start is None:
                    run_start = idx_q
            else:
                if run_start is not None:
                    if (idx_q - run_start) >= min_gap:
                        lo_y = mid_y0 + run_start + pad_gap
                        hi_y = mid_y0 + idx_q - staff_h - pad_gap
                        if hi_y >= lo_y:
                            inter_cands.append(r.randint(lo_y, hi_y))
                    run_start = None
        if run_start is not None and (len(quiet) - run_start) >= min_gap:
            lo_y = mid_y0 + run_start + pad_gap
            hi_y = mid_y0 + len(quiet) - staff_h - pad_gap
            if hi_y >= lo_y:
                inter_cands.append(r.randint(lo_y, hi_y))
        if inter_cands:
            r.shuffle(inter_cands)
            candidates.extend(inter_cands[:2])

    if not candidates:
        return
    r.shuffle(candidates)
    n_draw = 1 if (len(candidates) == 1 or r.random() < 0.55) else 2
    line_luma = r.uniform(0.62, 0.82)
    for y_start in candidates[:n_draw]:
        for k in range(5):
            y = y_start + k * spacing
            if 0 <= y < h:
                arr[y, x0:x1] = np.minimum(arr[y, x0:x1], line_luma)


def _apply_system1_left_indent(
    img: Union[Image.Image, np.ndarray],
    rng: Any,
    paper_fill: Optional[Tuple[int, int, int]] = None,
    *,
    in_place: bool = False,
) -> Union[Image.Image, np.ndarray]:
    """Apply 15-35% left indentation to System 1 (compressing horizontally so 0 notes are clipped)."""
    is_pil = isinstance(img, Image.Image)
    if _cv2 is not None:
        if is_pil:
            src_pil = img if img.mode == "RGB" else img.convert("RGB")
            arr = np.asarray(src_pil, dtype=np.uint8)
        else:
            arr = np.asarray(img, dtype=np.uint8)
        h, w = arr.shape[:2]
        if w < 128 or h < 256:
            if is_pil:
                return src_pil if in_place else src_pil.copy()
            return arr if (in_place and arr.flags.writeable) else arr.copy()
        gray_u8 = _cv2.cvtColor(arr, _cv2.COLOR_RGB2GRAY)
        row_means = _cv2.reduce(gray_u8, 1, _cv2.REDUCE_AVG, dtype=_cv2.CV_32F).reshape(-1) * np.float32(1.0 / 255.0)
        paper_level = float(np.percentile(row_means, 90.0))
        ink_thr = paper_level - 0.025
        ink_rows = np.where(row_means < ink_thr)[0]
        if len(ink_rows) == 0:
            if is_pil:
                return src_pil if in_place else src_pil.copy()
            return arr if (in_place and arr.flags.writeable) else arr.copy()
        y0 = int(ink_rows[0])
        if y0 > int(h * 0.35):
            if is_pil:
                return src_pil if in_place else src_pil.copy()
            return arr if (in_place and arr.flags.writeable) else arr.copy()
        min_gap = max(14, int(round(h * 0.035)))
        max_y1 = min(h, y0 + int(round(h * 0.36)))
        quiet_run = 0
        y1 = max_y1
        found_gap = False
        for y in range(y0, max_y1):
            if row_means[y] >= ink_thr:
                quiet_run += 1
                if quiet_run >= min_gap:
                    y1 = y - quiet_run + 1
                    found_gap = True
                    break
            else:
                quiet_run = 0
        band_h = y1 - y0
        if not found_gap or band_h < max(12, int(round(h * 0.03))):
            if is_pil:
                return src_pil if in_place else src_pil.copy()
            return arr if (in_place and arr.flags.writeable) else arr.copy()
        pad_y = max(2, min(4, y0))
        crop_y0 = max(0, y0 - pad_y)
        crop_y1 = min(h, y1 + pad_y)
        crop_h = crop_y1 - crop_y0
        indent_px = max(8, int(round(w * rng.uniform(0.15, 0.35))))
        new_band_w = w - indent_px
        if new_band_w < 32:
            if is_pil:
                return src_pil if in_place else src_pil.copy()
            return arr if (in_place and arr.flags.writeable) else arr.copy()
        band_arr = _cv2.resize(arr[crop_y0:crop_y1, :], (new_band_w, crop_h), interpolation=_cv2.INTER_LINEAR)
        if paper_fill is None:
            top_strip = arr[: max(2, crop_y0), :]
            if top_strip.size >= 3:
                med = np.median(top_strip.reshape(-1, 3), axis=0)
                paper_fill = (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))
            else:
                paper_fill = (248, 246, 240)
        out_arr = arr if ((not is_pil) and in_place and arr.flags.writeable) else arr.copy()
        out_arr[crop_y0:crop_y1, :indent_px] = paper_fill
        out_arr[crop_y0:crop_y1, indent_px:] = band_arr
        return Image.fromarray(out_arr, mode="RGB") if is_pil else out_arr

    pil_in = img if is_pil else Image.fromarray(np.asarray(img, dtype=np.uint8), mode="RGB")
    out = pil_in if (in_place and is_pil and pil_in.mode == "RGB") else (pil_in.copy() if pil_in.mode == "RGB" else pil_in.convert("RGB"))
    w, h = out.size
    if w < 128 or h < 256:
        return out if is_pil else np.asarray(out, dtype=np.uint8)
    gray = np.asarray(out.convert("L"), dtype=np.float32) * (1.0 / 255.0)
    row_means = gray.mean(axis=1)
    # Use relative paper-baseline threshold so off-white / cream paper works cleanly
    paper_level = float(np.percentile(row_means, 90.0))
    ink_thr = paper_level - 0.025
    # Locate the first ink band (System 1) in the upper half of the page
    ink_rows = np.where(row_means < ink_thr)[0]
    if len(ink_rows) == 0:
        return out if is_pil else np.asarray(out, dtype=np.uint8)
    y0 = int(ink_rows[0])
    if y0 > int(h * 0.35):
        return out if is_pil else np.asarray(out, dtype=np.uint8)
    min_gap = max(14, int(round(h * 0.035)))
    max_y1 = min(h, y0 + int(round(h * 0.36)))
    quiet_run = 0
    y1 = max_y1
    found_gap = False
    for y in range(y0, max_y1):
        if row_means[y] >= ink_thr:
            quiet_run += 1
            if quiet_run >= min_gap:
                y1 = y - quiet_run + 1
                found_gap = True
                break
        else:
            quiet_run = 0
    band_h = y1 - y0
    if not found_gap or band_h < max(12, int(round(h * 0.03))):
        return out if is_pil else np.asarray(out, dtype=np.uint8)
    pad_y = max(2, min(4, y0))
    crop_y0 = max(0, y0 - pad_y)
    crop_y1 = min(h, y1 + pad_y)
    crop_h = crop_y1 - crop_y0
    indent_px = max(8, int(round(w * rng.uniform(0.15, 0.35))))
    new_band_w = w - indent_px
    if new_band_w < 32:
        return out if is_pil else np.asarray(out, dtype=np.uint8)
    band = out.crop((0, crop_y0, w, crop_y1)).resize((new_band_w, crop_h), Image.Resampling.BILINEAR)
    if paper_fill is None:
        # Estimate paper tone from top margin
        top_strip = np.asarray(out.crop((0, 0, w, max(2, crop_y0))), dtype=np.float32)
        if top_strip.size >= 3:
            med = np.median(top_strip.reshape(-1, 3), axis=0)
            paper_fill = (int(round(med[0])), int(round(med[1])), int(round(med[2])))
        else:
            paper_fill = (248, 246, 240)
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, crop_y0, indent_px, crop_y1 - 1], fill=paper_fill)
    out.paste(band, (indent_px, crop_y0))
    return out if is_pil else np.asarray(out, dtype=np.uint8)


def _is_region_quiet(
    img: Union[Image.Image, np.ndarray],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    min_luma: float = 0.95,
) -> bool:
    """Return True iff the candidate box has mean luma > min_luma (strict quiet zone)."""
    if isinstance(img, np.ndarray):
        h, w = img.shape[:2]
        cx0 = max(0, min(w - 1, int(x0)))
        cy0 = max(0, min(h - 1, int(y0)))
        cx1 = max(cx0 + 1, min(w, int(x1)))
        cy1 = max(cy0 + 1, min(h, int(y1)))
        roi = img[cy0:cy1, cx0:cx1]
        if roi.size == 0:
            return False
        if roi.ndim == 3 and roi.shape[2] >= 3:
            if _cv2 is not None:
                gray = _cv2.cvtColor(roi, _cv2.COLOR_RGB2GRAY)
                return float(gray.mean()) * (1.0 / 255.0) > min_luma
            luma = (
                roi[..., 0].astype(np.float32) * np.float32(0.299)
                + roi[..., 1].astype(np.float32) * np.float32(0.587)
                + roi[..., 2].astype(np.float32) * np.float32(0.114)
            )
            return float(luma.mean()) * (1.0 / 255.0) > min_luma
        return float(roi.mean()) * (1.0 / 255.0) > min_luma
    w, h = img.size
    cx0 = max(0, min(w - 1, int(x0)))
    cy0 = max(0, min(h - 1, int(y0)))
    cx1 = max(cx0 + 1, min(w, int(x1)))
    cy1 = max(cy0 + 1, min(h, int(y1)))
    crop = img.crop((cx0, cy0, cx1, cy1)).convert("L")
    arr = np.asarray(crop, dtype=np.float32) * (1.0 / 255.0)
    if arr.size == 0:
        return False
    return float(arr.mean()) > min_luma


def _apply_corner_sticky_note(
    img: Union[Image.Image, np.ndarray],
    rng: Any,
    *,
    in_place: bool = False,
) -> Union[Image.Image, np.ndarray]:
    """Draw a small opaque corner sticky-note / archival label occlusion (5-12% W x H) only on quiet corners."""
    is_pil = isinstance(img, Image.Image)
    if is_pil:
        out_pil = img if (in_place and img.mode == "RGB") else (img.copy() if img.mode == "RGB" else img.convert("RGB"))
        w, h = out_pil.size
        if w < 64 or h < 64:
            return out_pil
    else:
        arr = np.asarray(img, dtype=np.uint8)
        h, w = arr.shape[:2]
        if w < 64 or h < 64:
            return arr if (in_place and arr.flags.writeable) else arr.copy()

    nw = max(6, int(round(w * rng.uniform(0.05, 0.12))))
    nh = max(6, int(round(h * rng.uniform(0.05, 0.12))))
    margin_x = int(round(w * rng.uniform(0.0, 0.025)))
    margin_y = int(round(h * rng.uniform(0.0, 0.025)))
    corner = rng.randint(0, 3)
    x0 = margin_x if corner in (0, 2) else max(0, w - nw - margin_x)
    y0 = margin_y if corner in (0, 1) else max(0, h - nh - margin_y)
    x1 = min(w - 1, x0 + nw)
    y1 = min(h - 1, y0 + nh)

    src_check: Union[Image.Image, np.ndarray] = out_pil if is_pil else arr
    if not _is_region_quiet(src_check, x0, y0, x1 + 1, y1 + 1, min_luma=0.95):
        if is_pil:
            return out_pil
        return arr if (in_place and arr.flags.writeable) else arr.copy()

    # Pale yellow, pale pink, or pale kraft/brown archival label
    palette = (
        (246, 236, 168),
        (240, 202, 210),
        (214, 188, 150),
    )
    br, bg, bb = rng.choice(palette)
    fill = (
        max(0, min(255, br + rng.randint(-8, 8))),
        max(0, min(255, bg + rng.randint(-8, 8))),
        max(0, min(255, bb + rng.randint(-8, 8))),
    )
    edge = (max(0, fill[0] - 28), max(0, fill[1] - 28), max(0, fill[2] - 28))
    if is_pil:
        draw = ImageDraw.Draw(out_pil)
        draw.rectangle([x0, y0, x1, y1], fill=fill, outline=edge, width=1)
        return out_pil

    out_arr = arr if (in_place and arr.flags.writeable) else arr.copy()
    roi = out_arr[y0 : y1 + 1, x0 : x1 + 1]
    roi[:] = fill
    roi[0, :] = edge
    roi[-1, :] = edge
    roi[:, 0] = edge
    roi[:, -1] = edge
    return out_arr


def _fast_gaussian_blur(img: Union[Image.Image, np.ndarray], radius: float) -> Union[Image.Image, np.ndarray]:
    """Fast Gaussian blur using OpenCV when available, falling back to PIL (preserves input type)."""
    is_pil = isinstance(img, Image.Image)
    if _cv2 is not None:
        arr = (
            np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)
            if is_pil
            else np.asarray(img, dtype=np.uint8)
        )
        sig = max(1e-3, float(radius))
        blurred = _cv2.GaussianBlur(arr, (0, 0), sigmaX=sig, sigmaY=sig)
        return Image.fromarray(blurred, mode="RGB") if is_pil else blurred
    pil_in = img if is_pil else Image.fromarray(np.asarray(img, dtype=np.uint8), mode="RGB")
    out_pil = pil_in.filter(ImageFilter.GaussianBlur(radius=radius))
    return out_pil if is_pil else np.asarray(out_pil, dtype=np.uint8)


def _rotation_affine_matrix(w: int, h: int, angle: float, expand: bool = False) -> np.ndarray:
    """Build 2x3 OpenCV rotation affine matrix (single-pass scaled into (w, h) when expand=True)."""
    M = _cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(angle), 1.0)
    if expand:
        cos_a = abs(float(M[0, 0]))
        sin_a = abs(float(M[0, 1]))
        new_w = max(w, int(math.ceil(h * sin_a + w * cos_a)))
        new_h = max(h, int(math.ceil(h * cos_a + w * sin_a)))
        M[0, 2] += (new_w * 0.5) - (w * 0.5)
        M[1, 2] += (new_h * 0.5) - (h * 0.5)
        if new_w != w:
            M[0, :] *= float(w) / float(new_w)
        if new_h != h:
            M[1, :] *= float(h) / float(new_h)
    return M


def _fast_rotate(
    img: Union[Image.Image, np.ndarray],
    angle: float,
    fillcolor: Tuple[int, int, int],
    expand: bool = False,
) -> Union[Image.Image, np.ndarray]:
    """Fast single-pass rotation using OpenCV warpAffine when available, falling back to PIL.

    When ``expand=True``, composes the bounding-box shrink directly into the affine
    matrix so it avoids clipping corner notation in a single ``warpAffine`` pass
    (3x faster than warp + INTER_AREA resize). Preserves input type (PIL or uint8 ndarray).
    """
    is_pil = isinstance(img, Image.Image)
    if _cv2 is not None:
        arr = (
            np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)
            if is_pil
            else np.asarray(img, dtype=np.uint8)
        )
        h, w = arr.shape[:2]
        M = _rotation_affine_matrix(w, h, angle, expand=expand)
        warped = _cv2.warpAffine(
            arr,
            M,
            (w, h),
            flags=_cv2.INTER_LINEAR,
            borderMode=_cv2.BORDER_CONSTANT,
            borderValue=(int(fillcolor[0]), int(fillcolor[1]), int(fillcolor[2])),
        )
        return Image.fromarray(warped, mode="RGB") if is_pil else warped
    pil_in = img if is_pil else Image.fromarray(np.asarray(img, dtype=np.uint8), mode="RGB")
    if expand:
        orig_w, orig_h = pil_in.size
        rot = pil_in.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=fillcolor)
        out_pil = rot.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
        return out_pil if is_pil else np.asarray(out_pil, dtype=np.uint8)
    out_pil = pil_in.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=fillcolor)
    return out_pil if is_pil else np.asarray(out_pil, dtype=np.uint8)


def _fast_perspective(
    img: Union[Image.Image, np.ndarray],
    src_pts: Sequence[Tuple[float, float]],
    dst_pts: Sequence[Tuple[float, float]],
    fillcolor: Tuple[int, int, int],
) -> Union[Image.Image, np.ndarray]:
    """Fast bilinear perspective warp using OpenCV warpPerspective when available, falling back to PIL."""
    is_pil = isinstance(img, Image.Image)
    if _cv2 is not None:
        arr = (
            np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)
            if is_pil
            else np.asarray(img, dtype=np.uint8)
        )
        h, w = arr.shape[:2]
        M = _cv2.getPerspectiveTransform(
            np.asarray(src_pts, dtype=np.float32),
            np.asarray(dst_pts, dtype=np.float32),
        )
        warped = _cv2.warpPerspective(
            arr,
            M,
            (w, h),
            flags=_cv2.INTER_LINEAR,
            borderMode=_cv2.BORDER_CONSTANT,
            borderValue=(int(fillcolor[0]), int(fillcolor[1]), int(fillcolor[2])),
        )
        return Image.fromarray(warped, mode="RGB") if is_pil else warped
    pil_in = img if is_pil else Image.fromarray(np.asarray(img, dtype=np.uint8), mode="RGB")
    coeffs = _find_perspective_coeffs(dst_pts, src_pts)
    out_pil = pil_in.transform(
        pil_in.size,
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
        fillcolor=fillcolor,
    )
    return out_pil if is_pil else np.asarray(out_pil, dtype=np.uint8)


def _apply_hw_lowres_defocus_compress(
    img: Union[Image.Image, np.ndarray],
    rng: Any,
) -> Union[Image.Image, np.ndarray]:
    """Low-res downscale round-trip + mild defocus blur + contrast compression (works at any resolution >= 32px)."""
    is_pil = isinstance(img, Image.Image)
    if is_pil:
        is_gray = img.mode == "L"
        out = img if img.mode == "RGB" else img.convert("RGB")
        orig_w, orig_h = out.size
    else:
        arr_in = np.asarray(img, dtype=np.uint8)
        is_gray = arr_in.ndim == 2
        orig_h, orig_w = arr_in.shape[:2]
    max_side = max(orig_w, orig_h)
    if orig_w < 32 or orig_h < 32:
        return img
    scale = float(rng.uniform(0.55, 0.85))
    if max_side > 1350:
        rt_max = min(int(round(max_side * scale)), 1150)
        scale = float(rt_max) / float(max_side)
    dw = max(24, int(round(orig_w * scale)))
    dh = max(24, int(round(orig_h * scale)))
    sigma = float(rng.uniform(0.5, 1.1))
    c_fac = float(rng.uniform(0.48, 0.74))
    if _cv2 is not None:
        arr = np.asarray(out, dtype=np.uint8) if is_pil else (
            _cv2.cvtColor(arr_in, _cv2.COLOR_GRAY2RGB) if is_gray else arr_in
        )
        if (dw, dh) != (orig_w, orig_h):
            arr = _cv2.resize(arr, (dw, dh), interpolation=_cv2.INTER_LINEAR)
            arr = _cv2.resize(arr, (orig_w, orig_h), interpolation=_cv2.INTER_LINEAR)
        arr = _cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma)
        sub = arr[::8, ::8].reshape(-1, 3)
        if sub.shape[0] < 16:
            sub = arr.reshape(-1, 3)
        paper_ref = np.percentile(sub, 85.0, axis=0).astype(np.float32)  # (3,)
        vals = np.arange(256, dtype=np.float32)[:, None]
        lut = np.clip(paper_ref[None, :] + (vals - paper_ref[None, :]) * c_fac, 0.0, 255.0).astype(np.uint8)
        arr = _cv2.LUT(arr, lut.reshape(256, 1, 3))
        if is_pil:
            res = Image.fromarray(arr, mode="RGB")
            return res.convert("L") if is_gray else res
        return _cv2.cvtColor(arr, _cv2.COLOR_RGB2GRAY) if is_gray else arr
    pil_src = out if is_pil else Image.fromarray(arr_in, mode="L" if is_gray else "RGB").convert("RGB")
    if (dw, dh) != (orig_w, orig_h):
        pil_src = pil_src.resize((dw, dh), Image.Resampling.BILINEAR).resize(
            (orig_w, orig_h), Image.Resampling.BILINEAR
        )
    pil_src = pil_src.filter(ImageFilter.GaussianBlur(radius=sigma))
    # Compress ink-to-paper contrast toward page paper tone (targeting faint InkMn ~ 0.06-0.10)
    arr_f = np.asarray(pil_src, dtype=np.float32) * (1.0 / 255.0)
    sub_f = arr_f[::8, ::8].reshape(-1, 3)
    if sub_f.shape[0] < 16:
        sub_f = arr_f.reshape(-1, 3)
    paper_ref_f = np.percentile(sub_f, 85.0, axis=0).reshape(1, 1, 3)
    arr_f = paper_ref_f + (arr_f - paper_ref_f) * c_fac
    np.clip(arr_f, 0.0, 1.0, out=arr_f)
    out_u8 = (arr_f * 255.0).astype(np.uint8)
    if is_pil:
        res = Image.fromarray(out_u8, mode="RGB")
        return res.convert("L") if is_gray else res
    return out_u8.mean(axis=2).astype(np.uint8) if is_gray else out_u8


def _apply_archival_border_and_colorbar(
    img: Image.Image,
    r: Any,
    dark_fill: Tuple[int, int, int],
) -> Image.Image:
    """Add archival black scan border + small colorbar strip inside the dark margin."""
    orig_w, orig_h = img.size
    if orig_w < 48 or orig_h < 48:
        return img
    pad_l = max(4, int(round(orig_w * r.uniform(0.025, 0.085))))
    pad_r = max(4, int(round(orig_w * r.uniform(0.025, 0.085))))
    pad_t = max(4, int(round(orig_h * r.uniform(0.025, 0.085))))
    pad_b = max(4, int(round(orig_h * r.uniform(0.025, 0.085))))
    cw = orig_w + pad_l + pad_r
    ch = orig_h + pad_t + pad_b

    # Paint a small archival colorbar strip strictly inside one padded border
    swatches = (
        (20, 20, 20),
        (120, 120, 120),
        (235, 235, 230),
        (195, 50, 45),
        (55, 145, 70),
        (45, 80, 175),
        (215, 190, 50),
    )
    side = r.choice(("left", "right", "bottom"))
    bar_rects: List[Tuple[int, int, int, int, Tuple[int, int, int]]] = []
    if side in ("left", "right"):
        margin_w = pad_l if side == "left" else pad_r
        bar_w = max(2, min(margin_w - 2, int(round(margin_w * 0.60))))
        if bar_w >= 2:
            bar_h = max(len(swatches) * 3, int(round(ch * r.uniform(0.18, 0.36))))
            y0 = r.randint(pad_t, max(pad_t, ch - pad_b - bar_h))
            x0 = (max(1, (pad_l - bar_w) // 2)) if side == "left" else (cw - pad_r + max(1, (pad_r - bar_w) // 2))
            x1 = min(cw - 1, x0 + bar_w)
            step_h = max(1, bar_h // len(swatches))
            for idx, col in enumerate(swatches):
                sy0 = y0 + idx * step_h
                sy1 = min(ch - 1, sy0 + step_h)
                if sy1 > sy0:
                    bar_rects.append((x0, sy0, x1, sy1, col))
    else:
        bar_h = max(2, min(pad_b - 2, int(round(pad_b * 0.60))))
        if bar_h >= 2:
            bar_w = max(len(swatches) * 3, int(round(cw * r.uniform(0.18, 0.36))))
            x0 = r.randint(pad_l, max(pad_l, cw - pad_r - bar_w))
            y0 = ch - pad_b + max(1, (pad_b - bar_h) // 2)
            y1 = min(ch - 1, y0 + bar_h)
            step_w = max(1, bar_w // len(swatches))
            for idx, col in enumerate(swatches):
                sx0 = x0 + idx * step_w
                sx1 = min(cw - 1, sx0 + step_w)
                if sx1 > sx0:
                    bar_rects.append((sx0, y0, sx1, y1, col))

    if _cv2 is not None:
        arr = np.asarray(img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8)
        canvas_arr = _cv2.copyMakeBorder(
            arr,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            _cv2.BORDER_CONSTANT,
            value=(int(dark_fill[0]), int(dark_fill[1]), int(dark_fill[2])),
        )
        for rx0, ry0, rx1, ry1, col in bar_rects:
            canvas_arr[ry0 : ry1 + 1, rx0 : rx1 + 1] = col
        resized = _cv2.resize(canvas_arr, (orig_w, orig_h), interpolation=_cv2.INTER_LINEAR)
        return Image.fromarray(resized, mode="RGB")

    canvas = Image.new("RGB", (cw, ch), dark_fill)
    canvas.paste(img, (pad_l, pad_t))
    draw = ImageDraw.Draw(canvas)
    for rx0, ry0, rx1, ry1, col in bar_rects:
        draw.rectangle([rx0, ry0, rx1, ry1], fill=col)
    return _fast_resize_rgb(canvas, (orig_w, orig_h))


def _apply_composer_scratchouts(
    img: Union[Image.Image, np.ndarray],
    rng: Any,
    is_hw: bool = True,
    *,
    in_place: bool = False,
) -> Union[Image.Image, np.ndarray]:
    """Simulate compact composer/copyist deletions (phantom ink + heavy cancellation).

    Draws 1-3 compact (15-55 x 12-35 px) phantom notehead/stem fragments and cancels
    them with diagonal cross-hatching, zig-zag strikethroughs, or smudged ink blotches.
    When given a uint8 ``np.ndarray``, draws onto a tiny ROI PIL buffer instead of copying
    the full 5+ MB RGB frame (bit-exact with full-frame PIL draw).
    """
    is_pil = isinstance(img, Image.Image)
    if is_pil:
        out_pil = img if (in_place and img.mode == "RGB") else (img.copy() if img.mode == "RGB" else img.convert("RGB"))
        w, h = out_pil.size
        if w < 48 or h < 48:
            return out_pil
        full_draw: Optional[ImageDraw.ImageDraw] = ImageDraw.Draw(out_pil, "RGBA")
        out_arr: Optional[np.ndarray] = None
    else:
        src_arr = np.asarray(img, dtype=np.uint8)
        h, w = src_arr.shape[:2]
        if w < 48 or h < 48:
            return src_arr if (in_place and src_arr.flags.writeable) else src_arr.copy()
        full_draw = None
        out_arr = src_arr if (in_place and src_arr.flags.writeable) else None

    n_patches = rng.randint(1, 3)
    max_bw = min(55, max(16, w // 4))
    max_bh = min(35, max(13, h // 4))
    min_bw = min(15, max_bw)
    min_bh = min(12, max_bh)

    def _sample_ink(alpha_lo: int = 185, alpha_hi: int = 245) -> Tuple[int, int, int, int]:
        if is_hw:
            ir = rng.randint(36, 98)
            ig = max(18, ir - rng.randint(6, 22))
            ib = max(10, ig - rng.randint(6, 20))
        else:
            base = rng.randint(14, 64)
            ir = max(0, min(85, base + rng.randint(-4, 6)))
            ig = max(0, min(85, base + rng.randint(-4, 6)))
            ib = max(0, min(95, base + rng.randint(-4, 16)))
        return (ir, ig, ib, rng.randint(alpha_lo, alpha_hi))

    for _ in range(n_patches):
        bw = rng.randint(min_bw, max_bw)
        bh = rng.randint(min_bh, max_bh)
        # Prefer quiet margins or inter-staff bands without covering large page areas
        zone = rng.random()
        if zone < 0.25:
            # Top or bottom margin
            x0 = rng.randint(max(2, int(w * 0.04)), max(3, w - bw - max(2, int(w * 0.04))))
            if rng.random() < 0.5:
                y0 = rng.randint(2, max(2, min(h - bh - 2, int(h * 0.14))))
            else:
                y_lo = max(2, int(h * 0.84) - bh)
                y0 = rng.randint(min(y_lo, h - bh - 2), max(2, h - bh - 2))
        elif zone < 0.45:
            # Left or right margin
            y0 = rng.randint(max(2, int(h * 0.06)), max(3, h - bh - max(2, int(h * 0.06))))
            if rng.random() < 0.5:
                x0 = rng.randint(2, max(2, min(w - bw - 2, int(w * 0.12))))
            else:
                x_lo = max(2, int(w * 0.86) - bw)
                x0 = rng.randint(min(x_lo, w - bw - 2), max(2, w - bw - 2))
        else:
            # Interior inter-staff / near-ink area
            x0 = rng.randint(max(2, int(w * 0.06)), max(3, w - bw - max(2, int(w * 0.06))))
            y0 = rng.randint(max(2, int(h * 0.10)), max(3, h - bh - max(2, int(h * 0.10))))
        x1 = x0 + bw
        y1 = y0 + bh

        # Strict quiet-zone check: never occlude real musical ink
        src_check: Union[Image.Image, np.ndarray] = out_pil if is_pil else (out_arr if out_arr is not None else src_arr)
        if not _is_region_quiet(src_check, x0, y0, x1, y1, min_luma=0.95):
            continue

        if is_pil:
            assert full_draw is not None
            draw = full_draw
            ox, oy = 0, 0
            roi_pil: Optional[Image.Image] = None
            rx0 = ry0 = rx1 = ry1 = 0
        else:
            if out_arr is None:
                out_arr = src_arr.copy()
            pad_x = max(6, bw // 3 + 6)
            pad_y = 6
            rx0 = max(0, x0 - pad_x)
            ry0 = max(0, y0 - pad_y)
            rx1 = min(w, x1 + pad_x + 1)
            ry1 = min(h, y1 + pad_y + 1)
            roi_pil = Image.fromarray(out_arr[ry0:ry1, rx0:rx1], mode="RGB")
            draw = ImageDraw.Draw(roi_pil, "RGBA")
            ox, oy = rx0, ry0

        # 1. Phantom ink cluster: 1-3 tiny noteheads + stems + optional beam/scribble
        ink_phantom = _sample_ink(170, 230)
        n_notes = rng.randint(1, 3)
        stem_tops: List[Tuple[int, int]] = []
        for ni in range(n_notes):
            nx = x0 + max(3, int(round((ni + 0.5) * bw / max(1, n_notes)))) + rng.randint(-2, 2)
            nx = max(x0 + 3, min(x1 - 3, nx))
            ny = rng.randint(y0 + max(3, bh // 3), max(y0 + max(3, bh // 3), y1 - 3))
            rx = rng.randint(2, 4)
            ry = rng.randint(2, 3)
            draw.ellipse([nx - rx - ox, ny - ry - oy, nx + rx - ox, ny + ry - oy], fill=ink_phantom)
            stem_x = min(x1 - 1, nx + rx)
            stem_y = max(y0 + 1, ny - rng.randint(max(6, bh // 2), max(7, bh - 2)))
            draw.line([(stem_x - ox, ny - oy), (stem_x - ox, stem_y - oy)], fill=ink_phantom, width=rng.randint(1, 2))
            stem_tops.append((stem_x - ox, stem_y - oy))
        if len(stem_tops) >= 2:
            draw.line([stem_tops[0], stem_tops[-1]], fill=ink_phantom, width=2)

        # 2. Heavy cancellation stroke pattern
        style = rng.choice(("crosshatch", "zigzag", "blotch_smudge"))
        if style == "crosshatch":
            n_fwd = rng.randint(4, 8)
            for k in range(n_fwd):
                frac = (k + 0.5) / n_fwd
                cx = x0 + int(round(frac * bw))
                dx = rng.randint(max(3, bw // 6), max(4, bw // 3))
                draw.line(
                    [
                        (max(0, cx - dx) - ox, y1 + rng.randint(-2, 2) - oy),
                        (min(w - 1, cx + dx) - ox, y0 + rng.randint(-2, 2) - oy),
                    ],
                    fill=_sample_ink(190, 245),
                    width=rng.randint(1, 3),
                )
            n_bwd = rng.randint(3, 6)
            for k in range(n_bwd):
                frac = (k + 0.5) / n_bwd
                cx = x0 + int(round(frac * bw))
                dx = rng.randint(max(3, bw // 6), max(4, bw // 3))
                draw.line(
                    [
                        (max(0, cx - dx) - ox, y0 + rng.randint(-2, 2) - oy),
                        (min(w - 1, cx + dx) - ox, y1 + rng.randint(-2, 2) - oy),
                    ],
                    fill=_sample_ink(185, 240),
                    width=rng.randint(1, 2),
                )
        elif style == "zigzag":
            n_pts = rng.randint(7, 13)
            pts: List[Tuple[int, int]] = []
            for k in range(n_pts):
                px = x0 + int(round((k / max(1, n_pts - 1)) * bw)) + rng.randint(-2, 2)
                py = (y0 + rng.randint(0, max(1, bh // 4))) if (k % 2 == 0) else (y1 - rng.randint(0, max(1, bh // 4)))
                pts.append((max(0, min(w - 1, px)) - ox, max(0, min(h - 1, py)) - oy))
            draw.line(pts, fill=_sample_ink(200, 250), width=rng.randint(2, 3))
            # Reinforcing horizontal cancel slash
            ym = (y0 + y1) // 2
            draw.line(
                [
                    (max(0, x0 - 2) - ox, ym + rng.randint(-3, 3) - oy),
                    (min(w - 1, x1 + 2) - ox, ym + rng.randint(-3, 3) - oy),
                ],
                fill=_sample_ink(190, 245),
                width=rng.randint(2, 3),
            )
        else:
            # Smudged erasure / ink blotch + heavy scribble strokes
            n_blobs = rng.randint(2, 4)
            for _ in range(n_blobs):
                bx0 = rng.randint(x0, max(x0, x1 - max(6, bw // 3)))
                by0 = rng.randint(y0, max(y0, y1 - max(5, bh // 3)))
                bx1 = min(x1, bx0 + rng.randint(max(6, bw // 3), max(7, int(bw * 0.75))))
                by1 = min(y1, by0 + rng.randint(max(5, bh // 3), max(6, int(bh * 0.75))))
                draw.ellipse([bx0 - ox, by0 - oy, bx1 - ox, by1 - oy], fill=_sample_ink(105, 175))
            for _ in range(rng.randint(3, 5)):
                sx0 = rng.randint(x0, x1)
                sy0 = rng.randint(y0, y1)
                sx1 = rng.randint(x0, x1)
                sy1 = rng.randint(y0, y1)
                draw.line([(sx0 - ox, sy0 - oy), (sx1 - ox, sy1 - oy)], fill=_sample_ink(200, 250), width=rng.randint(2, 4))

        if roi_pil is not None and out_arr is not None:
            out_arr[ry0:ry1, rx0:rx1] = np.asarray(roi_pil, dtype=np.uint8)

    if is_pil:
        return out_pil
    return out_arr if out_arr is not None else (src_arr if (in_place and src_arr.flags.writeable) else src_arr.copy())


def _detect_staff_bands_row_luma(
    img_or_arr: Union[Image.Image, np.ndarray],
) -> Tuple[List[Tuple[int, int]], Tuple[int, int]]:
    """Detect horizontal staff bands ``[(y0, y1), ...]`` and horizontal ink span ``(x_lo, x_hi)`` via row-luma projection."""
    arr = np.asarray(img_or_arr, dtype=np.uint8)
    if arr.ndim == 2:
        h, w = arr.shape
        step_x = max(1, w // 256)
        sub = arr[:, ::step_x].astype(np.float32)
    else:
        h, w = arr.shape[:2]
        step_x = max(1, w // 256)
        sub_rgb = arr[:, ::step_x]
        sub = (
            sub_rgb[:, :, 0].astype(np.float32) * 0.299
            + sub_rgb[:, :, 1].astype(np.float32) * 0.587
            + sub_rgb[:, :, 2].astype(np.float32) * 0.114
        )
    if h < 32 or w < 32:
        return [], (0, max(0, w - 1))

    row_luma = sub.mean(axis=1)
    bg = float(np.percentile(row_luma, 85))
    min_luma = float(row_luma.min())
    dyn = bg - min_luma
    if dyn < 4.0:
        return [], (int(w * 0.08), int(w * 0.92))

    # Row is considered ink-bearing when mean luma drops noticeably below paper background
    thresh = max(3.5, 0.16 * dyn)
    ink_rows = (bg - row_luma) >= thresh
    idx = np.flatnonzero(ink_rows)
    if idx.size == 0:
        return [], (int(w * 0.08), int(w * 0.92))

    # Merge adjacent ink rows across staff spaces (up to ~2.2% of page height)
    max_gap = max(6, int(round(h * 0.022)))
    bands: List[Tuple[int, int]] = []
    start = int(idx[0])
    prev = int(idx[0])
    for y in idx[1:]:
        yi = int(y)
        if yi - prev <= max_gap:
            prev = yi
        else:
            bands.append((start, prev))
            start = yi
            prev = yi
    bands.append((start, prev))

    min_bh = max(6, int(round(h * 0.012)))
    max_bh = max(min_bh + 4, int(round(h * 0.35)))
    filtered = [(y0, y1) for (y0, y1) in bands if min_bh <= (y1 - y0 + 1) <= max_bh]

    # Estimate horizontal ink span across detected bands
    x_lo, x_hi = int(w * 0.08), int(w * 0.92)
    if filtered:
        band_mask = np.zeros(h, dtype=bool)
        for y0, y1 in filtered:
            band_mask[y0 : y1 + 1] = True
        col_luma = sub[band_mask].mean(axis=0)
        col_bg = float(np.percentile(col_luma, 90))
        col_dyn = col_bg - float(col_luma.min())
        if col_dyn >= 4.0:
            c_idx = np.flatnonzero((col_bg - col_luma) >= max(3.0, 0.15 * col_dyn))
            if c_idx.size >= 4:
                est_lo = int(c_idx[0]) * step_x
                est_hi = min(w - 1, int(c_idx[-1]) * step_x)
                if est_hi - est_lo >= max(32, int(w * 0.25)):
                    x_lo, x_hi = est_lo, est_hi

    return filtered, (x_lo, x_hi)


def _apply_performer_pencil_markup(
    img: Image.Image,
    rng: Any,
    *,
    in_place: bool = False,
) -> Image.Image:
    """Simulate realistic musicians' pencil (graphite/blue/red) & highlighter markings near staves.

    Detects horizontal staff bands via row-luma projection and places realistic non-GT
    performer annotations near staves while keeping underlying notation legible and GT unchanged:
    handwritten fingering digits (``1``–``5``), circled dynamics (``f``/``p``), curved phrasing
    arcs, cautionary accidentals (``#``/``b``), diagonal bar cross-out ``X``, bowing marks
    (``V``/``Π``), breath commas, ovals, underlines/brackets/arrows, and translucent highlighter bands.
    """
    out = img if (in_place and img.mode == "RGB") else (img.copy() if img.mode == "RGB" else img.convert("RGB"))
    w, h = out.size
    if w < 48 or h < 48:
        return out

    bands, (x_lo, x_hi) = _detect_staff_bands_row_luma(out)
    if not bands:
        # Graceful fallback for blank/uniform test canvases
        fb_h = max(14, int(round(h * 0.06)))
        bands = [
            (max(8, int(round(h * f)) - fb_h // 2), min(h - 9, int(round(h * f)) + fb_h // 2))
            for f in (0.22, 0.45, 0.68, 0.85)
        ]
    x_min = max(8, min(w - 24, x_lo))
    x_max = max(x_min + 16, min(w - 8, x_hi))

    draw = ImageDraw.Draw(out, "RGBA")
    drew_any = False

    def _sample_pencil(alpha_lo: int = 115, alpha_hi: int = 185, allow_color: bool = True) -> Tuple[int, int, int, int]:
        u = rng.random() if allow_color else 0.0
        if u < 0.65:
            # Graphite pencil
            g = rng.randint(72, 134)
            gr = max(68, min(140, g + rng.randint(-5, 5)))
            gg = max(68, min(140, g + rng.randint(-4, 4)))
            gb = max(68, min(142, g + rng.randint(-5, 7)))
            return (gr, gg, gb, rng.randint(alpha_lo, alpha_hi))
        if u < 0.83:
            # Blue conductor/musician pencil
            return (
                rng.randint(32, 74),
                rng.randint(72, 128),
                rng.randint(168, 222),
                rng.randint(alpha_lo, alpha_hi),
            )
        # Red conductor/musician pencil
        return (
            rng.randint(176, 224),
            rng.randint(38, 78),
            rng.randint(38, 76),
            rng.randint(alpha_lo, alpha_hi),
        )

    def _pick_band() -> Tuple[int, int]:
        return bands[rng.randint(0, len(bands) - 1)]

    def _clamp_pt(px: float, py: float) -> Tuple[int, int]:
        return (max(0, min(w - 1, int(round(px)))), max(0, min(h - 1, int(round(py)))))

    def _draw_jitter_poly(pts: Sequence[Tuple[float, float]], col: Tuple[int, int, int, int], width: int) -> None:
        jpts = [_clamp_pt(px + rng.uniform(-0.8, 0.8), py + rng.uniform(-0.8, 0.8)) for (px, py) in pts]
        if len(jpts) >= 2:
            draw.line(jpts, fill=col, width=width)

    def _draw_hand_oval_at(cx: int, cy: int, rx: int, ry: int, col: Tuple[int, int, int, int], width: int) -> None:
        n_seg = rng.randint(12, 16)
        pts: List[Tuple[int, int]] = []
        phase = rng.uniform(0.0, 2.0 * math.pi)
        for k in range(n_seg + 2):
            ang = phase + (2.0 * math.pi * k) / n_seg
            jr = rng.uniform(0.88, 1.12)
            pts.append(_clamp_pt(cx + rx * jr * math.cos(ang), cy + ry * jr * math.sin(ang)))
        draw.line(pts, fill=col, width=width)

    def _draw_hand_oval() -> None:
        y0, y1 = _pick_band()
        bh = max(10, y1 - y0 + 1)
        rx = rng.randint(max(6, min(10, w // 16)), max(8, min(26, w // 8)))
        ry = rng.randint(max(5, min(8, bh // 2)), max(7, min(20, max(8, bh))))
        cx = rng.randint(max(rx + 4, x_min), max(rx + 4, min(w - rx - 4, x_max)))
        cy = rng.randint(max(ry + 4, y0 - 4), max(ry + 4, min(h - ry - 4, y1 + 4)))
        _draw_hand_oval_at(cx, cy, rx, ry, _sample_pencil(), rng.randint(1, 2))

    def _draw_fingering_digit(cx: int, cy: int, sz: int, digit: str, col: Tuple[int, int, int, int]) -> None:
        s = float(max(8, sz))
        hw = s * 0.34
        hh = s * 0.50
        lw = 1 if sz < 14 else rng.randint(1, 2)
        if digit == "1":
            _draw_jitter_poly([(cx - hw * 0.55, cy - hh * 0.55), (cx + hw * 0.05, cy - hh), (cx + hw * 0.05, cy + hh)], col, lw)
            if rng.random() < 0.45:
                _draw_jitter_poly([(cx - hw * 0.65, cy + hh), (cx + hw * 0.70, cy + hh)], col, lw)
        elif digit == "2":
            _draw_jitter_poly(
                [
                    (cx - hw * 0.75, cy - hh * 0.55),
                    (cx - hw * 0.20, cy - hh),
                    (cx + hw * 0.55, cy - hh * 0.85),
                    (cx + hw * 0.75, cy - hh * 0.30),
                    (cx - hw * 0.75, cy + hh),
                    (cx + hw * 0.80, cy + hh),
                ],
                col,
                lw,
            )
        elif digit == "3":
            _draw_jitter_poly(
                [
                    (cx - hw * 0.65, cy - hh * 0.80),
                    (cx + hw * 0.45, cy - hh),
                    (cx + hw * 0.70, cy - hh * 0.35),
                    (cx - hw * 0.10, cy),
                    (cx + hw * 0.75, cy + hh * 0.40),
                    (cx + hw * 0.35, cy + hh),
                    (cx - hw * 0.70, cy + hh * 0.80),
                ],
                col,
                lw,
            )
        elif digit == "4":
            _draw_jitter_poly(
                [
                    (cx + hw * 0.20, cy - hh),
                    (cx - hw * 0.75, cy + hh * 0.20),
                    (cx + hw * 0.85, cy + hh * 0.20),
                ],
                col,
                lw,
            )
            _draw_jitter_poly([(cx + hw * 0.30, cy - hh * 0.90), (cx + hw * 0.30, cy + hh)], col, lw)
        else:  # "5"
            _draw_jitter_poly(
                [
                    (cx + hw * 0.70, cy - hh),
                    (cx - hw * 0.65, cy - hh),
                    (cx - hw * 0.65, cy - hh * 0.05),
                    (cx + hw * 0.45, cy - hh * 0.05),
                    (cx + hw * 0.75, cy + hh * 0.45),
                    (cx + hw * 0.25, cy + hh),
                    (cx - hw * 0.70, cy + hh * 0.85),
                ],
                col,
                lw,
            )

    def _draw_circled_dynamic(cx: int, cy: int, sz: int, sym: str, col: Tuple[int, int, int, int]) -> None:
        s = float(max(10, sz))
        lw = rng.randint(1, 2)
        if sym == "f":
            # Slanted cursive-like f: top hook -> stem -> bottom hook + crossbar
            _draw_jitter_poly(
                [
                    (cx + s * 0.32, cy - s * 0.48),
                    (cx + s * 0.14, cy - s * 0.54),
                    (cx + s * 0.02, cy - s * 0.15),
                    (cx - s * 0.10, cy + s * 0.42),
                    (cx - s * 0.28, cy + s * 0.50),
                ],
                col,
                lw,
            )
            _draw_jitter_poly([(cx - s * 0.24, cy - s * 0.06), (cx + s * 0.26, cy - s * 0.08)], col, lw)
        else:
            # Slanted p: descender stem + rounded bowl
            _draw_jitter_poly([(cx - s * 0.16, cy - s * 0.26), (cx - s * 0.28, cy + s * 0.50)], col, lw)
            _draw_jitter_poly(
                [
                    (cx - s * 0.16, cy - s * 0.22),
                    (cx + s * 0.18, cy - s * 0.28),
                    (cx + s * 0.30, cy - s * 0.02),
                    (cx + s * 0.10, cy + s * 0.18),
                    (cx - s * 0.20, cy + s * 0.14),
                ],
                col,
                lw,
            )
        _draw_hand_oval_at(cx, cy, int(round(s * 0.72)), int(round(s * 0.68)), col, lw)

    def _draw_cautionary_accidental(cx: int, cy: int, sz: int, sym: str, col: Tuple[int, int, int, int]) -> None:
        s = float(max(9, sz))
        lw = 1 if sz < 15 else rng.randint(1, 2)
        if sym == "#":
            _draw_jitter_poly([(cx - s * 0.16, cy - s * 0.46), (cx - s * 0.22, cy + s * 0.46)], col, lw)
            _draw_jitter_poly([(cx + s * 0.20, cy - s * 0.48), (cx + s * 0.14, cy + s * 0.44)], col, lw)
            _draw_jitter_poly([(cx - s * 0.40, cy - s * 0.12), (cx + s * 0.40, cy - s * 0.22)], col, lw)
            _draw_jitter_poly([(cx - s * 0.42, cy + s * 0.22), (cx + s * 0.38, cy + s * 0.12)], col, lw)
        else:  # "b"
            _draw_jitter_poly([(cx - s * 0.18, cy - s * 0.52), (cx - s * 0.20, cy + s * 0.44)], col, lw)
            _draw_jitter_poly(
                [
                    (cx - s * 0.19, cy + s * 0.02),
                    (cx + s * 0.18, cy - s * 0.06),
                    (cx + s * 0.26, cy + s * 0.18),
                    (cx - s * 0.20, cy + s * 0.42),
                ],
                col,
                lw,
            )
        if rng.random() < 0.38:
            # Optional cautionary parentheses (#) / (b)
            _draw_jitter_poly(
                [(cx - s * 0.50, cy - s * 0.38), (cx - s * 0.62, cy), (cx - s * 0.50, cy + s * 0.38)],
                col,
                1,
            )
            _draw_jitter_poly(
                [(cx + s * 0.50, cy - s * 0.38), (cx + s * 0.62, cy), (cx + s * 0.50, cy + s * 0.38)],
                col,
                1,
            )

    # 1. Translucent yellow/pink/green highlighter bands aligned near staff bands (1-2 bands, alpha 0.18-0.30)
    if rng.random() < 0.40:
        palette = ((255, 245, 70), (255, 135, 190), (120, 240, 130))
        for _ in range(rng.randint(1, 2)):
            hr, hg, hb = rng.choice(palette)
            ha = int(round(rng.uniform(0.18, 0.30) * 255.0))
            y0_b, y1_b = _pick_band()
            band_len = rng.randint(max(24, int(w * 0.08)), max(28, int(w * 0.26)))
            band_h = rng.randint(max(8, min(12, h // 24)), max(10, min(24, h // 12)))
            x0 = rng.randint(x_min, max(x_min, min(w - band_len - 4, x_max - band_len)))
            y0 = rng.randint(max(4, y0_b - band_h // 2), max(4, min(h - band_h - 4, y1_b - band_h // 2)))
            dy = rng.randint(-4, 4)
            poly = [
                (x0, y0),
                (x0 + band_len, max(0, min(h - 1, y0 + dy))),
                (x0 + band_len, max(0, min(h - 1, y0 + band_h + dy))),
                (x0, min(h - 1, y0 + band_h)),
            ]
            draw.polygon(poly, fill=(hr, hg, hb, ha))
        drew_any = True

    # 2. Handwritten fingering digits (1-5) above/below detected staff bands (1-3)
    if rng.random() < 0.72:
        for _ in range(rng.randint(1, 3)):
            y0_b, y1_b = _pick_band()
            bh = max(10, y1_b - y0_b + 1)
            sz = max(9, min(18, int(round(bh * rng.uniform(0.32, 0.55)))))
            above = rng.random() < 0.70
            cy = (y0_b - max(5, sz // 2 + 2)) if above else (y1_b + max(5, sz // 2 + 2))
            if cy < sz or cy > h - sz:
                cy = max(sz, min(h - sz, (y0_b + y1_b) // 2))
            cx = rng.randint(x_min + 8, max(x_min + 8, x_max - 8))
            _draw_fingering_digit(cx, cy, sz, rng.choice(("1", "2", "3", "4", "5")), _sample_pencil())
        drew_any = True

    # 3. Circled dynamics (f / p) below a staff band (1-2)
    if rng.random() < 0.55:
        for _ in range(rng.randint(1, 2)):
            y0_b, y1_b = _pick_band()
            bh = max(10, y1_b - y0_b + 1)
            sz = max(11, min(20, int(round(bh * rng.uniform(0.38, 0.62)))))
            cy = y1_b + max(8, int(round(sz * 0.75)))
            if cy > h - sz - 4:
                cy = max(sz + 4, y0_b - max(8, int(round(sz * 0.75))))
            cx = rng.randint(x_min + 14, max(x_min + 14, x_max - 14))
            _draw_circled_dynamic(cx, cy, sz, rng.choice(("f", "p")), _sample_pencil())
        drew_any = True

    # 4. Curved phrasing arcs above/below a staff band (1-2)
    if rng.random() < 0.58:
        for _ in range(rng.randint(1, 2)):
            y0_b, y1_b = _pick_band()
            bh = max(10, y1_b - y0_b + 1)
            span = rng.randint(max(32, min(48, w // 8)), max(40, min(150, w // 3)))
            x0 = rng.randint(x_min, max(x_min, min(w - span - 6, x_max - span)))
            above = rng.random() < 0.62
            y_base = (y0_b - rng.randint(3, max(4, min(14, bh // 2)))) if above else (y1_b + rng.randint(3, max(4, min(14, bh // 2))))
            y_base = max(10, min(h - 10, y_base))
            arch = rng.uniform(7.0, min(22.0, max(9.0, bh * 0.55))) * (-1.0 if above else 1.0)
            n_seg = 12
            pts: List[Tuple[float, float]] = []
            for k in range(n_seg + 1):
                t = k / float(n_seg)
                px = x0 + t * span
                py = y_base + arch * (4.0 * t * (1.0 - t))
                pts.append((px, py))
            _draw_jitter_poly(pts, _sample_pencil(), rng.randint(1, 2))
        drew_any = True

    # 5. Cautionary accidentals (# / b) near staff bands (1-2)
    if rng.random() < 0.52:
        for _ in range(rng.randint(1, 2)):
            y0_b, y1_b = _pick_band()
            bh = max(10, y1_b - y0_b + 1)
            sz = max(10, min(18, int(round(bh * rng.uniform(0.32, 0.52)))))
            cy = rng.randint(max(sz + 2, y0_b - sz // 2), max(sz + 2, min(h - sz - 2, y1_b + sz // 2)))
            cx = rng.randint(x_min + 10, max(x_min + 10, x_max - 10))
            _draw_cautionary_accidental(cx, cy, sz, rng.choice(("#", "b")), _sample_pencil())
        drew_any = True

    # 6. Diagonal bar cross-out X across a narrow measure slice of a staff band (translucent so GT stays legible)
    if rng.random() < 0.35:
        y0_b, y1_b = _pick_band()
        bh = max(12, y1_b - y0_b + 1)
        bw = rng.randint(max(18, min(28, w // 12)), max(22, min(58, w // 6)))
        bx0 = rng.randint(x_min + 4, max(x_min + 4, min(w - bw - 4, x_max - bw)))
        by0 = max(4, y0_b - 2)
        by1 = min(h - 5, y1_b + 2)
        col = _sample_pencil(alpha_lo=95, alpha_hi=150)
        lw = rng.randint(1, 2)
        _draw_jitter_poly([(bx0, by0), (bx0 + bw, by1)], col, lw)
        _draw_jitter_poly([(bx0 + bw, by0), (bx0, by1)], col, lw)
        drew_any = True

    # 7. Graphite/colored hand-drawn ovals/circles near staves (1-2)
    if rng.random() < 0.55:
        for _ in range(rng.randint(1, 2)):
            _draw_hand_oval()
        drew_any = True

    # 8. Underlines, brackets, or cut arrows near staves (1-2)
    if rng.random() < 0.45:
        for _ in range(rng.randint(1, 2)):
            y0_b, y1_b = _pick_band()
            col = _sample_pencil()
            kind = rng.choice(("underline", "bracket", "arrow"))
            if kind == "underline":
                ulen = rng.randint(max(20, min(35, w // 6)), max(25, min(130, w // 3)))
                ux0 = rng.randint(x_min, max(x_min, min(w - ulen - 4, x_max - ulen)))
                uy0 = max(8, min(h - 8, y1_b + rng.randint(2, 8)))
                n_u = rng.randint(5, 8)
                pts_u = [
                    (
                        ux0 + int(round(ulen * k / (n_u - 1))),
                        max(0, min(h - 1, uy0 + rng.randint(-2, 2))),
                    )
                    for k in range(n_u)
                ]
                draw.line(pts_u, fill=col, width=rng.randint(1, 2))
            elif kind == "bracket":
                bh_br = max(14, min(42, y1_b - y0_b + 6))
                bw_br = rng.randint(5, 10)
                bx = rng.randint(x_min + 6, max(x_min + 6, x_max - 6))
                by = max(6, min(h - bh_br - 6, y0_b - 2))
                sgn = 1 if rng.random() < 0.5 else -1
                draw.line(
                    [(bx + sgn * bw_br, by), (bx, by), (bx, by + bh_br), (bx + sgn * bw_br, by + bh_br)],
                    fill=col,
                    width=rng.randint(1, 2),
                )
            else:
                ax0 = rng.randint(x_min + 8, max(x_min + 8, x_max - 16))
                ay0 = max(12, min(h - 14, y0_b - rng.randint(2, 12)))
                adx = rng.choice((-1, 1)) * rng.randint(12, 26)
                ady = rng.choice((-1, 1)) * rng.randint(8, 18)
                ax1 = max(2, min(w - 3, ax0 + adx))
                ay1 = max(2, min(h - 3, ay0 + ady))
                draw.line([(ax0, ay0), (ax1, ay1)], fill=col, width=rng.randint(1, 2))
                sx = -1 if ax1 >= ax0 else 1
                sy = -1 if ay1 >= ay0 else 1
                draw.line([(ax1, ay1), (max(0, min(w - 1, ax1 + sx * 6)), ay1)], fill=col, width=1)
                draw.line([(ax1, ay1), (ax1, max(0, min(h - 1, ay1 + sy * 6)))], fill=col, width=1)
        drew_any = True

    # 9. Bowing symbols (V, Π) and breath commas near staves (1-2)
    if rng.random() < 0.50:
        for _ in range(rng.randint(1, 2)):
            y0_b, y1_b = _pick_band()
            col = _sample_pencil()
            sym = rng.choice(("upbow", "downbow", "comma"))
            mx = rng.randint(x_min + 8, max(x_min + 8, x_max - 10))
            my = max(10, min(h - 14, y0_b - rng.randint(4, 12)))
            if sym == "upbow":
                draw.line([(mx - 5, my - 6), (mx, my + 6), (mx + 5, my - 6)], fill=col, width=rng.randint(1, 2))
            elif sym == "downbow":
                draw.line([(mx - 5, my - 5), (mx + 5, my - 5)], fill=col, width=3)
                draw.line([(mx - 5, my - 5), (mx - 5, my + 5)], fill=col, width=1)
                draw.line([(mx + 5, my - 5), (mx + 5, my + 5)], fill=col, width=1)
            else:
                draw.line([(mx + 1, my - 4), (mx + 2, my), (mx - 2, my + 5)], fill=col, width=rng.randint(1, 2))
        drew_any = True

    if not drew_any:
        _draw_hand_oval()

    return out


def _apply_archival_verse_block(
    img: Image.Image,
    rng: Any,
    ink_rgb_u8: Tuple[int, int, int],
    *,
    in_place: bool = False,
) -> Image.Image:
    """Draw a fast handwritten-style verse/prose cursive squiggle block in bottom/top margin."""
    out = img if (in_place and img.mode == "RGB") else (img.copy() if img.mode == "RGB" else img.convert("RGB"))
    w, h = out.size
    if w < 64 or h < 64:
        return out
    draw = ImageDraw.Draw(out, "RGBA")
    place_bottom = rng.random() < 0.78
    n_lines = rng.randint(2, 5)
    line_gap = max(5, min(14, int(round(h * rng.uniform(0.014, 0.024)))))
    block_h = n_lines * line_gap
    if place_bottom:
        y_start = max(int(h * 0.76), h - block_h - max(6, int(h * rng.uniform(0.02, 0.07))))
    else:
        y_start = max(4, int(h * rng.uniform(0.02, 0.06)))
    x_left = int(w * rng.uniform(0.10, 0.28))
    max_span = max(32, int(w * rng.uniform(0.30, 0.62)))
    if not _is_region_quiet(out, x_left, y_start, min(w, x_left + max_span), min(h, y_start + block_h + 2), min_luma=0.95):
        return out
    ir, ig, ib = ink_rgb_u8
    alpha = rng.randint(120, 195)
    col = (ir, ig, ib, alpha)
    step_x = max(4, min(7, w // 120))
    amp = max(1.5, min(3.5, line_gap * 0.28))

    for li in range(n_lines):
        y0 = y_start + li * line_gap
        if y0 < 3 or y0 >= h - 3:
            continue
        x_end = min(w - 6, x_left + int(max_span * rng.uniform(0.65, 1.0)))
        x = x_left + rng.randint(-4, 6)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        while x < x_end - 8:
            word_len = rng.randint(max(12, step_x * 3), max(22, step_x * 9))
            wx_end = min(x_end, x + word_len)
            pts: List[Tuple[int, int]] = []
            cx = x
            k = 0
            while cx <= wx_end:
                dy = math.sin(phase + k * 1.15) * amp + rng.uniform(-1.0, 1.0)
                pts.append((max(0, min(w - 1, cx)), max(0, min(h - 1, int(round(y0 + dy))))))
                cx += step_x
                k += 1
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=1)
            x = wx_end + rng.randint(5, 12)
    return out


def _apply_archival_watermark_stain(
    img: Image.Image,
    rng: Any,
    ink_rgb_u8: Tuple[int, int, int],
    *,
    in_place: bool = False,
) -> Image.Image:
    """Draw a faint semi-transparent archival watermark or corner botanical/ink-stain blob."""
    out = img if (in_place and img.mode == "RGB") else (img.copy() if img.mode == "RGB" else img.convert("RGB"))
    w, h = out.size
    if w < 64 or h < 64:
        return out
    draw = ImageDraw.Draw(out, "RGBA")
    alpha = int(round(rng.uniform(0.12, 0.22) * 255.0))
    ir, ig, ib = ink_rgb_u8
    # Warm sepia/amber stain or faint archival stamp tint
    sr = max(40, min(195, ir + rng.randint(10, 45)))
    sg = max(35, min(175, ig + rng.randint(5, 35)))
    sb = max(25, min(145, ib + rng.randint(-5, 25)))
    col = (sr, sg, sb, alpha)

    if rng.random() < 0.55:
        # Corner botanical / ink-stain cluster (2-4 soft overlapping ellipses)
        corner = rng.randint(0, 3)
        rx_base = max(12, int(w * rng.uniform(0.05, 0.13)))
        ry_base = max(12, int(h * rng.uniform(0.05, 0.13)))
        cx = int(w * rng.uniform(0.06, 0.20)) if corner in (0, 2) else int(w * rng.uniform(0.80, 0.94))
        cy = int(h * rng.uniform(0.06, 0.20)) if corner in (0, 1) else int(h * rng.uniform(0.80, 0.94))
        for _ in range(rng.randint(2, 4)):
            ox = rng.randint(-rx_base // 2, rx_base // 2)
            oy = rng.randint(-ry_base // 2, ry_base // 2)
            rx = max(6, int(rx_base * rng.uniform(0.55, 1.15)))
            ry = max(6, int(ry_base * rng.uniform(0.55, 1.15)))
            draw.ellipse([cx + ox - rx, cy + oy - ry, cx + ox + rx, cy + oy + ry], fill=col)
    else:
        # Faint semi-transparent library watermark oval/ring + inner cross-bar
        rx = max(18, int(w * rng.uniform(0.08, 0.18)))
        ry = max(14, int(h * rng.uniform(0.06, 0.14)))
        cx = rng.randint(rx + 6, max(rx + 6, w - rx - 6))
        cy = rng.randint(ry + 6, max(ry + 6, h - ry - 6))
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=col, width=max(2, min(4, w // 220)))
        irx, iry = int(rx * 0.72), int(ry * 0.72)
        draw.ellipse([cx - irx, cy - iry, cx + irx, cy + iry], outline=col, width=1)
        draw.line([(cx - irx, cy), (cx + irx, cy)], fill=col, width=1)
    return out


def _apply_page_curl(
    img: Union[Image.Image, np.ndarray],
    rng: Any,
    border_fill: Optional[Tuple[int, int, int]] = None,
) -> Union[Image.Image, np.ndarray]:
    """Fast cylindrical / book-gutter page curl via separable 1D cv2.remap + matched gutter shading."""
    is_pil = isinstance(img, Image.Image)
    if is_pil:
        is_gray = img.mode == "L"
        src_img = img if img.mode in ("L", "RGB") else img.convert("RGB")
        w, h = src_img.size
        if w < 32 or h < 32:
            return src_img
        arr = np.asarray(src_img, dtype=np.uint8)
    else:
        arr = np.asarray(img, dtype=np.uint8)
        is_gray = arr.ndim == 2
        h, w = arr.shape[:2]
        if w < 32 or h < 32:
            return arr

    u = np.linspace(0.0, 1.0, w, dtype=np.float32)
    mode = rng.choice(("gutter_left", "gutter_right", "arch"))
    amp_y = float(h) * rng.uniform(0.008, 0.025) * rng.choice((-1.0, 1.0))
    amp_x = float(w) * rng.uniform(0.004, 0.016)
    shade_strength = rng.uniform(0.10, 0.30)

    if mode == "gutter_left":
        power = rng.uniform(2.0, 3.5)
        curve = np.power(1.0 - u, power).astype(np.float32)
        dy_1d = amp_y * curve
        dx_1d = amp_x * curve
        shade_1d = 1.0 - shade_strength * curve
    elif mode == "gutter_right":
        power = rng.uniform(2.0, 3.5)
        curve = np.power(u, power).astype(np.float32)
        dy_1d = amp_y * curve
        dx_1d = -amp_x * curve
        shade_1d = 1.0 - shade_strength * curve
    else:
        curve = np.sin(np.pi * u).astype(np.float32)
        dy_1d = amp_y * (curve - 0.5)
        dx_1d = amp_x * np.cos(np.pi * u).astype(np.float32) * (1.0 - curve)
        shade_1d = 1.0 - shade_strength * (1.0 - curve)

    xs = np.arange(w, dtype=np.float32) + dx_1d
    ys = np.arange(h, dtype=np.float32)
    if _cv2 is not None:
        map_x = np.broadcast_to(xs[None, :], (h, w))
        map_y = ys[:, None] + dy_1d[None, :]
        if border_fill is not None:
            bval: Any = int(round(sum(border_fill) / 3.0)) if is_gray else (
                int(border_fill[0]), int(border_fill[1]), int(border_fill[2])
            )
            warped = _cv2.remap(
                arr, map_x, map_y, interpolation=_cv2.INTER_LINEAR,
                borderMode=_cv2.BORDER_CONSTANT, borderValue=bval,
            )
        else:
            warped = _cv2.remap(
                arr, map_x, map_y, interpolation=_cv2.INTER_LINEAR,
                borderMode=_cv2.BORDER_REPLICATE,
            )
        if shade_strength > 0.01:
            u64 = np.linspace(0.0, 1.0, 64, dtype=np.float32)
            if mode == "gutter_left":
                s64 = 1.0 - shade_strength * np.power(1.0 - u64, power).astype(np.float32)
            elif mode == "gutter_right":
                s64 = 1.0 - shade_strength * np.power(u64, power).astype(np.float32)
            else:
                s64 = 1.0 - shade_strength * (1.0 - np.sin(np.pi * u64).astype(np.float32))
            s64_u8 = np.clip(np.round(s64 * 255.0), 0.0, 255.0).astype(np.uint8).reshape(1, 64)
            if not is_gray:
                s64_u8 = _cv2.cvtColor(s64_u8, _cv2.COLOR_GRAY2RGB)
            shade_full = _cv2.resize(s64_u8, (w, h), interpolation=_cv2.INTER_LINEAR)
            warped = _cv2.multiply(warped, shade_full, scale=1.0 / 255.0)
        return Image.fromarray(warped, mode="L" if is_gray else "RGB") if is_pil else warped

    # PIL/NumPy fallback
    ix = np.clip(np.round(xs).astype(np.int32), 0, w - 1)
    iy = np.clip(np.round(ys[:, None] + dy_1d[None, :]).astype(np.int32), 0, h - 1)
    warped = arr[iy, ix[None, :]]
    shade_u16 = np.clip(np.round(shade_1d * 256.0), 0.0, 256.0).astype(np.uint16)
    if is_gray:
        warped = ((warped.astype(np.uint16) * shade_u16[None, :]) >> 8).astype(np.uint8)
    else:
        warped = ((warped.astype(np.uint16) * shade_u16[None, :, None]) >> 8).astype(np.uint8)
    return Image.fromarray(warped, mode="L" if is_gray else "RGB") if is_pil else warped


def _apply_cast_shadow(
    img: Union[Image.Image, np.ndarray],
    rng: Any,
    *,
    min_mult_range: Tuple[float, float] = (0.45, 0.78),
) -> Union[Image.Image, np.ndarray]:
    """Fast soft-edged cast shadow (hand/phone/music-stand) via low-res 64x64 mask upsample."""
    is_pil = isinstance(img, Image.Image)
    if is_pil:
        is_gray = img.mode == "L"
        src_img = img if img.mode in ("L", "RGB") else img.convert("RGB")
        w, h = src_img.size
        if w < 32 or h < 32:
            return src_img
        arr = np.asarray(src_img, dtype=np.uint8)
    else:
        arr = np.asarray(img, dtype=np.uint8)
        is_gray = arr.ndim == 2
        h, w = arr.shape[:2]
        if w < 32 or h < 32:
            return arr

    mw, mh = 64, 64
    xs = np.linspace(0.0, 1.0, mw, dtype=np.float32).reshape(1, mw)
    ys = np.linspace(0.0, 1.0, mh, dtype=np.float32).reshape(mh, 1)
    cx = rng.uniform(0.15, 0.85)
    cy = rng.uniform(0.15, 0.85)
    theta = rng.uniform(0.0, 2.0 * math.pi)
    ct = np.float32(math.cos(theta))
    st = np.float32(math.sin(theta))
    signed_d = (xs - cx) * ct + (ys - cy) * st
    penumbra = np.float32(rng.uniform(0.05, 0.18))

    if rng.random() < 0.55:
        # Half-plane cast shadow across one side/corner of the page
        mask = np.clip(0.5 - signed_d / penumbra, 0.0, 1.0)
    else:
        # Linear darkened band across part of the page
        half_w = np.float32(rng.uniform(0.08, 0.24))
        mask = np.clip(0.5 - (np.abs(signed_d) - half_w) / penumbra, 0.0, 1.0)

    m_lo = max(0.25, min(0.95, float(min_mult_range[0])))
    m_hi = max(m_lo, min(0.95, float(min_mult_range[1])))
    dark_depth = np.float32(1.0 - rng.uniform(m_lo, m_hi))
    if is_gray:
        mult_small = np.clip((1.0 - dark_depth * mask) * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        # Slight cool blue-gray shadow tint (warm light blocked -> R drops slightly more than B)
        tint = np.array([1.04, 1.00, 0.94], dtype=np.float32).reshape(1, 1, 3)
        mult_small = np.clip((1.0 - dark_depth * mask[..., None] * tint) * 255.0, 0.0, 255.0).astype(np.uint8)

    if _cv2 is not None:
        mult_full = _cv2.resize(mult_small, (w, h), interpolation=_cv2.INTER_LINEAR)
        out_arr = _cv2.multiply(arr, mult_full, scale=1.0 / 255.0)
    else:
        mult_pil = Image.fromarray(mult_small, mode="L" if is_gray else "RGB").resize(
            (w, h), Image.Resampling.BILINEAR
        )
        mult_u16 = np.asarray(mult_pil, dtype=np.uint16)
        out_arr = ((arr.astype(np.uint16) * (mult_u16 + 1)) >> 8).astype(np.uint8)
    return Image.fromarray(out_arr, mode="L" if is_gray else "RGB") if is_pil else out_arr


def _apply_diagonal_fold_crease(img: Union[Image.Image, np.ndarray], rng: Any) -> Union[Image.Image, np.ndarray]:
    """Fast diagonal paper-fold crease (shadow valley + specular ridge) via 96x96 mask upsample."""
    is_pil = isinstance(img, Image.Image)
    if is_pil:
        is_gray = img.mode == "L"
        src_img = img if img.mode in ("L", "RGB") else img.convert("RGB")
        w, h = src_img.size
        if w < 32 or h < 32:
            return src_img
        arr = np.asarray(src_img, dtype=np.uint8)
    else:
        arr = np.asarray(img, dtype=np.uint8)
        is_gray = arr.ndim == 2
        h, w = arr.shape[:2]
        if w < 32 or h < 32:
            return arr

    mw, mh = 96, 96
    xs = np.linspace(0.0, 1.0, mw, dtype=np.float32).reshape(1, mw)
    ys = np.linspace(0.0, 1.0, mh, dtype=np.float32).reshape(mh, 1)
    cx = rng.uniform(0.20, 0.80)
    cy = rng.uniform(0.20, 0.80)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    theta = sign * rng.uniform(0.25, 1.32)  # ~14..76 deg diagonal crease
    ct = np.float32(math.cos(theta))
    st = np.float32(math.sin(theta))
    d = (xs - cx) * ct + (ys - cy) * st

    width = np.float32(rng.uniform(0.008, 0.022))
    shadow_depth = np.float32(rng.uniform(0.14, 0.34))
    ridge_gain = np.float32(rng.uniform(0.05, 0.14))
    plane_step = np.float32(rng.uniform(0.02, 0.06))

    inv_w = np.float32(1.0) / width
    valley = np.exp(-((d - np.float32(0.55) * width) * inv_w) ** 2)
    ridge = np.exp(-((d + np.float32(0.55) * width) * inv_w) ** 2)
    half_plane = np.clip(d * (inv_w * np.float32(0.5)), -1.0, 1.0)
    gain_small = np.clip(1.0 - shadow_depth * valley + ridge_gain * ridge + plane_step * half_plane, 0.45, 1.35)

    # Map gain in [0, 2.0) to uint8 via scale=1/128.0 for zero float32 full-res alloc
    mult_u8 = np.clip(np.round(gain_small * 128.0), 0.0, 255.0).astype(np.uint8)
    if not is_gray:
        mult_u8 = np.repeat(mult_u8[..., None], 3, axis=2)

    if _cv2 is not None:
        mult_full = _cv2.resize(mult_u8, (w, h), interpolation=_cv2.INTER_LINEAR)
        out_arr = _cv2.multiply(arr, mult_full, scale=1.0 / 128.0)
    else:
        mult_pil = Image.fromarray(mult_u8, mode="L" if is_gray else "RGB").resize(
            (w, h), Image.Resampling.BILINEAR
        )
        mult_u16 = np.asarray(mult_pil, dtype=np.uint16)
        out_arr = np.minimum((arr.astype(np.uint16) * mult_u16 + 64) >> 7, 255).astype(np.uint8)
    return Image.fromarray(out_arr, mode="L" if is_gray else "RGB") if is_pil else out_arr


def _apply_translucent_highlighter_band(img: Union[Image.Image, np.ndarray], rng: Any) -> Union[Image.Image, np.ndarray]:
    """Fast translucent neon highlighter band via multiply-blend on a small ROI (preserves ink legibility)."""
    is_pil = isinstance(img, Image.Image)
    if is_pil:
        is_gray = img.mode == "L"
        src_img = img if img.mode in ("L", "RGB") else img.convert("RGB")
        w, h = src_img.size
        if w < 32 or h < 32 or is_gray:
            return src_img
        out_arr = np.array(src_img, dtype=np.uint8, copy=True)
    else:
        src_arr = np.asarray(img, dtype=np.uint8)
        if src_arr.ndim != 3 or src_arr.shape[2] != 3:
            return src_arr
        h, w = src_arr.shape[:2]
        if w < 32 or h < 32:
            return src_arr
        out_arr = src_arr.copy()

    palette = (
        (255.0, 250.0, 120.0),  # yellow
        (165.0, 255.0, 145.0),  # green
        (255.0, 175.0, 215.0),  # pink
        (150.0, 240.0, 255.0),  # cyan
        (255.0, 205.0, 130.0),  # orange
    )
    n_bands = 1 if rng.random() < 0.75 else 2
    for _ in range(n_bands):
        col = rng.choice(palette)
        alpha = rng.uniform(0.28, 0.52)
        bh = max(4, int(round(h * rng.uniform(0.015, 0.045))))
        y0 = rng.randint(max(0, int(h * 0.06)), max(0, h - bh - max(1, int(h * 0.06))))
        y1 = min(h, y0 + bh)
        x0 = rng.randint(int(w * 0.04), max(int(w * 0.04), int(w * 0.55)))
        bw = max(8, int(round(w * rng.uniform(0.18, 0.55))))
        x1 = min(w, x0 + bw)
        if y1 <= y0 or x1 <= x0:
            continue
        # Soft vertical feather at top/bottom 2px so band edges look natural
        band_h = y1 - y0
        v_prof = np.ones((band_h, 1, 1), dtype=np.float32)
        if band_h >= 6:
            v_prof[0, 0, 0] = 0.45
            v_prof[1, 0, 0] = 0.80
            v_prof[-2, 0, 0] = 0.80
            v_prof[-1, 0, 0] = 0.45
        eff_alpha = v_prof * np.float32(alpha)
        color_norm = np.array([col[0] / 255.0, col[1] / 255.0, col[2] / 255.0], dtype=np.float32).reshape(1, 1, 3)
        mult = 1.0 - eff_alpha * (1.0 - color_norm)
        roi = out_arr[y0:y1, x0:x1].astype(np.float32) * mult
        out_arr[y0:y1, x0:x1] = np.clip(roi, 0.0, 255.0).astype(np.uint8)

    return Image.fromarray(out_arr, mode="RGB") if is_pil else out_arr


def _apply_tilt_shift_defocus(img: Union[Image.Image, np.ndarray], rng: Any) -> Union[Image.Image, np.ndarray]:
    """Spatially-varying tilt-shift defocus blur (top/bottom/band, sigma=1.2..2.6) for phone-photo HW."""
    is_pil = isinstance(img, Image.Image)
    if is_pil:
        src_img = img if img.mode == "RGB" else img.convert("RGB")
        w, h = src_img.size
        if w < 32 or h < 32:
            return src_img
        arr = np.asarray(src_img, dtype=np.uint8)
    else:
        arr = np.asarray(img, dtype=np.uint8)
        h, w = arr.shape[:2]
        if w < 32 or h < 32:
            return arr

    sigma = rng.uniform(1.2, 2.6)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    mode = rng.choice(("top", "bottom", "band"))
    ramp = max(0.08, rng.uniform(0.10, 0.22))
    if mode == "top":
        cut = rng.uniform(0.22, 0.46)
        alpha = np.clip((cut + ramp * 0.5 - ys) / ramp, 0.0, 1.0)
    elif mode == "bottom":
        cut = rng.uniform(0.54, 0.78)
        alpha = np.clip((ys - (cut - ramp * 0.5)) / ramp, 0.0, 1.0)
    else:
        # Sharp focus band in the middle; top & bottom out of focus
        center = rng.uniform(0.28, 0.72)
        half_band = rng.uniform(0.15, 0.28)
        dist = np.abs(ys - center)
        alpha = np.clip((dist - half_band) / ramp, 0.0, 1.0)

    a_1d = np.clip(np.round(alpha * 256.0), 0.0, 256.0).astype(np.uint16)
    out_arr = arr.copy()
    active = a_1d > 0
    if np.any(active):
        pad = math.ceil(3.0 * sigma) + 2
        padded_mask = np.empty(h + 2, dtype=np.bool_)
        padded_mask[0] = False
        padded_mask[1:-1] = active
        padded_mask[-1] = False
        edges = np.flatnonzero(padded_mask[1:] != padded_mask[:-1])
        merged_segs: List[Tuple[int, int]] = []
        for idx in range(0, len(edges), 2):
            y0, y1 = int(edges[idx]), int(edges[idx + 1])
            if merged_segs and y0 - pad <= merged_segs[-1][1] + pad:
                merged_segs[-1] = (merged_segs[-1][0], y1)
            else:
                merged_segs.append((y0, y1))

        is_2d = arr.ndim == 2
        for y0, y1 in merged_segs:
            crop0 = max(0, y0 - pad)
            crop1 = min(h, y1 + pad)
            blurred_crop = _fast_gaussian_blur(arr[crop0:crop1], sigma)
            assert isinstance(blurred_crop, np.ndarray)
            sub_blur = blurred_crop[y0 - crop0 : y1 - crop0]
            sub_a = a_1d[y0:y1]

            full_idx = np.flatnonzero(sub_a == 256)
            if full_idx.size > 0:
                f0, f1 = int(full_idx[0]), int(full_idx[-1]) + 1
                if full_idx.size == f1 - f0:
                    out_arr[y0 + f0 : y0 + f1] = sub_blur[f0:f1]
                else:
                    out_arr[y0 + full_idx] = sub_blur[full_idx]

            ramp_idx = np.flatnonzero((sub_a > 0) & (sub_a < 256))
            if ramp_idx.size > 0:
                r0, r1 = int(ramp_idx[0]), int(ramp_idx[-1]) + 1
                if ramp_idx.size == r1 - r0:
                    a_r = sub_a[r0:r1].reshape(-1, 1) if is_2d else sub_a[r0:r1].reshape(-1, 1, 1)
                    out_arr[y0 + r0 : y0 + r1] = (
                        (
                            arr[y0 + r0 : y0 + r1].astype(np.uint16) * (256 - a_r)
                            + sub_blur[r0:r1].astype(np.uint16) * a_r
                            + 128
                        )
                        >> 8
                    ).astype(np.uint8)
                else:
                    a_r = sub_a[ramp_idx].reshape(-1, 1) if is_2d else sub_a[ramp_idx].reshape(-1, 1, 1)
                    out_arr[y0 + ramp_idx] = (
                        (
                            arr[y0 + ramp_idx].astype(np.uint16) * (256 - a_r)
                            + sub_blur[ramp_idx].astype(np.uint16) * a_r
                            + 128
                        )
                        >> 8
                    ).astype(np.uint8)

    return Image.fromarray(out_arr, mode="RGB") if is_pil else out_arr


def _apply_thin_ink_dropout(img: Union[Image.Image, np.ndarray], rng: Any) -> Union[Image.Image, np.ndarray]:
    """Fast thin-ink / staff-line dropout & faint pencil erosion via masked morphological dilation."""
    is_pil = isinstance(img, Image.Image)
    if is_pil:
        is_gray = img.mode == "L"
        src_img = img if img.mode in ("L", "RGB") else img.convert("RGB")
        w, h = src_img.size
        if w < 32 or h < 32:
            return src_img
        arr = np.asarray(src_img, dtype=np.uint8)
    else:
        arr = np.asarray(img, dtype=np.uint8)
        is_gray = arr.ndim == 2
        h, w = arr.shape[:2]
        if w < 32 or h < 32:
            return arr

    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    # Patchy or whole-page blend mask in [0, 255]
    if rng.random() < 0.55:
        # Patchy thin-ink dropout (random low-res field)
        raw_m = np_rng.uniform(-0.35, 0.85, size=(24, 24)).astype(np.float32)
        mask_small = np.clip(raw_m * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        # Subtle whole-page faint pencil / dry toner lightening
        alpha = rng.uniform(0.22, 0.58)
        raw_m = np.clip(
            alpha + np_rng.uniform(-0.12, 0.12, size=(16, 16)).astype(np.float32),
            0.0,
            0.85,
        )
        mask_small = (raw_m * 255.0).astype(np.uint8)

    if _cv2 is not None:
        kshape = rng.choice(((2, 2), (3, 3), (1, 3), (3, 1)))
        kernel = np.ones(kshape, dtype=np.uint8)
        dilated = _cv2.dilate(arr, kernel, iterations=1)
        if rng.random() < 0.45:
            # Fast whole-page faint pencil / dry toner blend (~1.4 ms at 1280x960)
            a = float(rng.uniform(0.22, 0.58))
            out_arr = _cv2.addWeighted(arr, 1.0 - a, dilated, a, 0.0)
            return Image.fromarray(out_arr, mode="L" if is_gray else "RGB") if is_pil else out_arr
        # Patchy thin-ink dropout using OpenCV SIMD multiply + add (~3 ms at 1280x960)
        diff = _cv2.subtract(dilated, arr)
        mask_full = _cv2.resize(mask_small, (w, h), interpolation=_cv2.INTER_LINEAR)
        if not is_gray:
            mask_full = _cv2.cvtColor(mask_full, _cv2.COLOR_GRAY2RGB)
        delta = _cv2.multiply(diff, mask_full, scale=1.0 / 255.0)
        out_arr = _cv2.add(arr, delta)
        return Image.fromarray(out_arr, mode="L" if is_gray else "RGB") if is_pil else out_arr

    pil_src = src_img if is_pil else Image.fromarray(arr, mode="L" if is_gray else "RGB")
    dilated = np.asarray(pil_src.filter(ImageFilter.MaxFilter(3)), dtype=np.uint8)
    mask_full = np.asarray(
        Image.fromarray(mask_small, mode="L").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    # dilated >= arr everywhere for morphological dilation, so diff is exact non-negative uint8
    diff = dilated - arr
    if is_gray:
        delta = ((diff.astype(np.uint16) * mask_full.astype(np.uint16)) >> 8).astype(np.uint8)
    else:
        delta = ((diff.astype(np.uint16) * mask_full.astype(np.uint16)[..., None]) >> 8).astype(np.uint8)
    out_arr = arr + delta
    return Image.fromarray(out_arr, mode="L" if is_gray else "RGB") if is_pil else out_arr


class RismStylePool:
    """Lightweight, thread-safe in-RAM pool of unpaired archival style references.

    Pre-loads up to ``max_cached`` RGB images resized to ``(ref_size, ref_size)``
    ``uint8`` (~50 MB for 256x256x256x3) so sampling a style reference during
    training takes <0.1 ms with zero disk I/O and zero lock contention.
    """

    _IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")

    def __init__(
        self,
        style_dir: Union[str, Path],
        max_cached: int = 256,
        ref_size: int = 256,
        seed: int = 42,
    ) -> None:
        self.style_dir = Path(style_dir)
        self.max_cached = max(0, int(max_cached))
        self.ref_size = max(16, int(ref_size))
        self.seed = int(seed)
        self._refs: Tuple[np.ndarray, ...] = ()
        self._stats: Tuple[Tuple[np.ndarray, np.ndarray], ...] = ()
        self._rfft_amps: Tuple[Tuple[torch.Tensor, torch.Tensor, int, int, int], ...] = ()

        if self.max_cached <= 0 or not self.style_dir.is_dir():
            return

        paths = sorted(
            p
            for p in self.style_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in self._IMG_EXTS
        )
        if not paths:
            return

        if len(paths) > self.max_cached:
            sel_rng = random.Random(self.seed)
            paths = sel_rng.sample(paths, self.max_cached)

        sz = self.ref_size
        max_b = max(1, min(64, sz // 2 - 1))

        def _load_one_ref(
            p: Path,
        ) -> Optional[
            Tuple[
                np.ndarray,
                Tuple[np.ndarray, np.ndarray],
                Tuple[torch.Tensor, torch.Tensor, int, int, int],
            ]
        ]:
            try:
                with Image.open(p) as raw:
                    arr = _load_and_resize_rgb_array(p, sz, sz, raw)
                arr = np.ascontiguousarray(arr, dtype=np.uint8)
                arr.setflags(write=False)
                # Pre-cache per-channel (mean, std) for apply_color_adain
                if _cv2 is not None:
                    t_m, t_s = _cv2.meanStdDev(arr)
                    t_mean = t_m.reshape(3).astype(np.float32)
                    t_std = np.maximum(t_s.reshape(3).astype(np.float32), np.float32(1e-2))
                else:
                    sty_f = arr.astype(np.float32)
                    t_mean = sty_f.mean(axis=(0, 1))
                    t_std = np.maximum(sty_f.std(axis=(0, 1)), np.float32(1e-2))
                t_mean.setflags(write=False)
                t_std.setflags(write=False)
                # Pre-cache low-frequency rfft2 amplitudes for apply_fda_transfer
                sh, sw, _ = arr.shape
                sty_t = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)).permute(2, 0, 1)
                fft_sty = torch.fft.rfft2(sty_t, dim=(-2, -1))
                pos_amp = torch.abs(fft_sty[:, : max_b + 1, : max_b + 1]).contiguous()
                neg_amp = torch.abs(fft_sty[:, sh - max_b :, : max_b + 1]).contiguous()
                return arr, (t_mean, t_std), (pos_amp, neg_amp, max_b, sh, sw)
            except Exception:
                return None

        n_workers = min(8, max(1, os.cpu_count() or 4), len(paths))
        if n_workers > 1 and len(paths) >= 4:
            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="rism_pool") as ex:
                results = list(ex.map(_load_one_ref, paths))
        else:
            results = [_load_one_ref(p) for p in paths]

        loaded: List[np.ndarray] = []
        stats_list: List[Tuple[np.ndarray, np.ndarray]] = []
        rfft_list: List[Tuple[torch.Tensor, torch.Tensor, int, int, int]] = []
        for item in results:
            if item is not None:
                loaded.append(item[0])
                stats_list.append(item[1])
                rfft_list.append(item[2])
        self._refs = tuple(loaded)
        self._stats = tuple(stats_list)
        self._rfft_amps = tuple(rfft_list)

    def __len__(self) -> int:
        return len(self._refs)

    def __bool__(self) -> bool:
        return len(self._refs) > 0

    def sample(self, rng: Optional[random.Random] = None) -> Optional[np.ndarray]:
        """Return a cached ``(ref_size, ref_size, 3)`` RGB ``uint8`` style reference."""
        refs = self._refs
        n = len(refs)
        if n == 0:
            return None
        r = rng if rng is not None else random
        return refs[r.randrange(n)]

    def sample_with_cache(
        self, rng: Optional[random.Random] = None
    ) -> Optional[
        Tuple[
            np.ndarray,
            Tuple[np.ndarray, np.ndarray],
            Tuple[torch.Tensor, torch.Tensor, int, int, int],
        ]
    ]:
        """Return ``(ref_rgb, (mean, std), (pos_amp, neg_amp, max_b, sh, sw))``."""
        refs = self._refs
        n = len(refs)
        if n == 0:
            return None
        r = rng if rng is not None else random
        idx = r.randrange(n)
        return refs[idx], self._stats[idx], self._rfft_amps[idx]


def apply_fda_transfer(
    img_rgb: Union[np.ndarray, Image.Image],
    style_rgb: Union[np.ndarray, Image.Image],
    beta: float = 0.02,
    style_amp_cache: Optional[Tuple[torch.Tensor, torch.Tensor, int, int, int]] = None,
) -> Union[np.ndarray, Image.Image]:
    """Fourier Domain Adaptation (Yang & Soatto, i13-05 winning ``beta=0.02``).

    Swaps only the lowest-frequency 2D-FFT amplitude envelope from an unpaired
    archival reference onto ``img_rgb`` while preserving 100% of ``img_rgb``'s
    phase and high-frequency ink/staff edges. Preserves input type, shape,
    ``uint8`` dtype, and ``[0, 255]`` bounds.
    """
    is_pil = isinstance(img_rgb, Image.Image)
    src_u8 = (
        np.asarray(img_rgb if img_rgb.mode == "RGB" else img_rgb.convert("RGB"), dtype=np.uint8)
        if is_pil
        else np.asarray(img_rgb, dtype=np.uint8)
    )
    if src_u8.ndim != 3 or src_u8.shape[2] != 3:
        raise ValueError(f"apply_fda_transfer expects (H, W, 3) RGB input, got shape {src_u8.shape}")
    h, w, _ = src_u8.shape
    b_val = float(beta)
    if b_val <= 0.0 or h < 4 or w < 4:
        return Image.fromarray(src_u8.copy(), mode="RGB") if is_pil else src_u8.copy()

    b = max(1, int(math.floor(min(h, w) * b_val)))
    b_y = min(b, max(1, h // 2 - 1))
    b_x = min(b, max(1, w // 2))

    use_cached_amp = (
        style_amp_cache is not None
        and b_y <= style_amp_cache[2]
        and b_x <= style_amp_cache[2]
        and style_amp_cache[3] > 2 * b_y
        and (style_amp_cache[4] // 2 + 1) > b_x
    )

    # Fast low-frequency residual FDA for large pages (max(h, w) > 256):
    # Because FDA modifies ONLY the tiny low-frequency band (|ky| <= b_y, kx <= b_x),
    # linearity of the 2D DFT gives irfft2(F + dF_low) == src + irfft2(dF_low).
    # Computing the strictly bandlimited residual dF_low at 256x256 and upsampling
    # onto uint8 src preserves 100% of high-frequency ink/staff edges while cutting
    # full-page FDA latency by >10x (97 ms -> ~7 ms at 1536x1184).
    if _cv2 is not None and max(h, w) > 256 and use_cached_amp:
        pos_cached, neg_cached, max_b, sh, sw = style_amp_cache  # type: ignore[misc]
        src_for_small = src_u8[::2, ::2] if (h >= 2 * sh and w >= 2 * sw) else src_u8
        src_small = _cv2.resize(src_for_small, (sw, sh), interpolation=_cv2.INTER_AREA)
        src_t = torch.from_numpy(src_small).to(torch.float32).permute(2, 0, 1)
        fft_src = torch.fft.rfft2(src_t, dim=(-2, -1))
        pos_src = fft_src[:, : b_y + 1, : b_x + 1]
        neg_src = fft_src[:, sh - b_y :, : b_x + 1]
        pos_new = torch.polar(pos_cached[:, : b_y + 1, : b_x + 1], torch.angle(pos_src))
        neg_new = torch.polar(neg_cached[:, max_b - b_y :, : b_x + 1], torch.angle(neg_src))
        delta_fft = torch.zeros_like(fft_src)
        delta_fft[:, : b_y + 1, : b_x + 1] = pos_new - pos_src
        delta_fft[:, sh - b_y :, : b_x + 1] = neg_new - neg_src
        delta = torch.fft.irfft2(delta_fft, s=(sh, sw), dim=(-2, -1)).permute(1, 2, 0).numpy()
        pos_u8 = np.clip(np.round(delta), 0.0, 255.0).astype(np.uint8)
        neg_u8 = np.clip(np.round(-delta), 0.0, 255.0).astype(np.uint8)
        pos_full = _cv2.resize(pos_u8, (w, h), interpolation=_cv2.INTER_LINEAR)
        neg_full = _cv2.resize(neg_u8, (w, h), interpolation=_cv2.INTER_LINEAR)
        out_u8 = _cv2.subtract(_cv2.add(src_u8, pos_full), neg_full)
        return Image.fromarray(out_u8, mode="RGB") if is_pil else out_u8

    # Real 2D-FFT on (3, H, W) float32 via torch.fft.rfft2 (2x faster than complex fft2).
    # Page-relative low-frequency bin k in a (sh, sw) DFT matches bin k in (h, w) up to
    # the area scale factor (h * w) / (sh * sw), avoiding full-res FFT on the style ref.
    src_t = torch.from_numpy(np.array(src_u8, dtype=np.float32, copy=True)).permute(2, 0, 1)
    fft_src = torch.fft.rfft2(src_t, dim=(-2, -1))

    if use_cached_amp:
        pos_cached, neg_cached, max_b, sh, sw = style_amp_cache  # type: ignore[misc]
        area_scale = float(h * w) / float(sh * sw)
        pos_sty_amp = pos_cached[:, : b_y + 1, : b_x + 1] * area_scale
        neg_sty_amp = neg_cached[:, max_b - b_y :, : b_x + 1] * area_scale
    else:
        sty_u8 = (
            np.asarray(style_rgb if style_rgb.mode == "RGB" else style_rgb.convert("RGB"), dtype=np.uint8)
            if isinstance(style_rgb, Image.Image)
            else np.asarray(style_rgb, dtype=np.uint8)
        )
        if sty_u8.ndim != 3 or sty_u8.shape[2] != 3:
            raise ValueError(f"apply_fda_transfer expects (H, W, 3) RGB style, got shape {sty_u8.shape}")
        sh, sw, _ = sty_u8.shape
        if sh > 2 * b_y and (sw // 2 + 1) > b_x:
            sty_for_fft = sty_u8
            area_scale = float(h * w) / float(sh * sw)
        else:
            if _cv2 is not None:
                sty_for_fft = _cv2.resize(sty_u8, (w, h), interpolation=_cv2.INTER_LINEAR)
            else:
                sty_for_fft = np.asarray(
                    Image.fromarray(sty_u8, mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
            area_scale = 1.0
        sty_t = torch.from_numpy(np.array(sty_for_fft, dtype=np.float32, copy=True)).permute(2, 0, 1)
        fft_sty = torch.fft.rfft2(sty_t, dim=(-2, -1))
        pos_sty_amp = torch.abs(fft_sty[:, : b_y + 1, : b_x + 1]) * area_scale
        neg_sty_amp = torch.abs(fft_sty[:, sty_t.shape[1] - b_y :, : b_x + 1]) * area_scale

    # Replace amplitude ONLY in the tiny low-frequency bands (0..b_y and -b_y..-1, x in 0..b_x)
    # while leaving high-frequency bins and all phase angles untouched.
    pos_src = fft_src[:, : b_y + 1, : b_x + 1]
    fft_src[:, : b_y + 1, : b_x + 1] = torch.polar(pos_sty_amp, torch.angle(pos_src))

    neg_src = fft_src[:, h - b_y :, : b_x + 1]
    fft_src[:, h - b_y :, : b_x + 1] = torch.polar(neg_sty_amp, torch.angle(neg_src))

    out_t = torch.fft.irfft2(fft_src, s=(h, w), dim=(-2, -1))
    out_u8 = out_t.clamp_(0.0, 255.0).round_().to(torch.uint8).permute(1, 2, 0).contiguous().numpy()
    return Image.fromarray(out_u8, mode="RGB") if is_pil else out_u8


def apply_color_adain(
    img_rgb: Union[np.ndarray, Image.Image],
    style_rgb: Union[np.ndarray, Image.Image],
    alpha: float = 0.85,
    style_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Union[np.ndarray, Image.Image]:
    """Fast per-channel RGB mean/std moment transfer (AdaIN, i13-05 ``arm_color_adain``).

    Matches per-channel mean/std of ``img_rgb`` toward ``style_rgb`` with blend
    weight ``alpha`` via an exact 256-entry per-channel LUT (<0.5 ms at 1280x960).
    Preserves input type, shape, ``uint8`` dtype, and ``[0, 255]`` bounds.
    """
    is_pil = isinstance(img_rgb, Image.Image)
    src_u8 = (
        np.asarray(img_rgb if img_rgb.mode == "RGB" else img_rgb.convert("RGB"), dtype=np.uint8)
        if is_pil
        else np.asarray(img_rgb, dtype=np.uint8)
    )
    if src_u8.ndim != 3 or src_u8.shape[2] != 3:
        raise ValueError(f"apply_color_adain expects (H, W, 3) RGB input, got shape {src_u8.shape}")
    a = float(max(0.0, min(1.0, alpha)))
    if a <= 0.0:
        return Image.fromarray(src_u8.copy(), mode="RGB") if is_pil else src_u8.copy()

    if _cv2 is not None:
        s_m, s_s = _cv2.meanStdDev(src_u8)
        s_mean = s_m.reshape(3).astype(np.float32)
        s_std = np.maximum(s_s.reshape(3).astype(np.float32), np.float32(1e-2))
    else:
        src_f = src_u8.astype(np.float32)
        s_mean = src_f.mean(axis=(0, 1))
        s_std = np.maximum(src_f.std(axis=(0, 1)), np.float32(1e-2))

    if style_stats is not None:
        t_mean, t_std = style_stats
    else:
        sty_u8 = (
            np.asarray(style_rgb if style_rgb.mode == "RGB" else style_rgb.convert("RGB"), dtype=np.uint8)
            if isinstance(style_rgb, Image.Image)
            else np.asarray(style_rgb, dtype=np.uint8)
        )
        if sty_u8.ndim != 3 or sty_u8.shape[2] != 3:
            raise ValueError(f"apply_color_adain expects (H, W, 3) RGB style, got shape {sty_u8.shape}")
        if _cv2 is not None:
            t_m, t_s = _cv2.meanStdDev(sty_u8)
            t_mean = t_m.reshape(3).astype(np.float32)
            t_std = np.maximum(t_s.reshape(3).astype(np.float32), np.float32(1e-2))
        else:
            sty_f = sty_u8.astype(np.float32)
            t_mean = sty_f.mean(axis=(0, 1))
            t_std = np.maximum(sty_f.std(axis=(0, 1)), np.float32(1e-2))

    # Build exact 256-entry per-channel LUT: (1 - a) * v + a * ((v - s_mean)/s_std * t_std + t_mean)
    vals = np.arange(256, dtype=np.float32)[:, None]  # (256, 1)
    matched = (vals - s_mean[None, :]) * (t_std / s_std)[None, :] + t_mean[None, :]
    blended = (1.0 - a) * vals + a * matched
    lut = np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)  # (256, 3)

    if _cv2 is not None:
        out_u8 = _cv2.LUT(src_u8, lut.reshape(256, 1, 3))
    else:
        out_u8 = np.empty_like(src_u8)
        for c in range(3):
            out_u8[:, :, c] = lut[src_u8[:, :, c], c]
    return Image.fromarray(out_u8, mode="RGB") if is_pil else out_u8


def compute_aug_curriculum_state(
    step_frac: float,
    base_aug_prob: float,
    *,
    stage: str = "fullpage",
    ramp_start_frac: float = 0.20,
    cooldown_start_frac: float = 0.85,
    cooldown_scale: float = 0.50,
    min_clean_frac: float = 0.35,
    offline_photo_frac: float = 0.0,
) -> Dict[str, float]:
    """Compute VARIANCE.md §4.4 step-based augmentation curriculum state.

    - Stage 1 (``stage == "strip"``): clean/mild only (``severity = 0.0``),
      ``aug_prob <= 0.50`` and clean share ``>= min_clean_frac``.
    - Stage 2 (``stage == "fullpage"``):
      - ``step_frac <= ramp_start_frac`` (0..20%): ``severity = 0.0`` (mild).
      - ``ramp_start_frac < step_frac <= cooldown_start_frac`` (20..85%):
        linear ramp ``severity: 0.0 -> 1.0``.
      - ``step_frac > cooldown_start_frac`` (final 15% cooldown):
        linear decay ``severity: 1.0 -> cooldown_scale`` (0.5x at 100%).
      - ``aug_prob`` is capped at ``1.0 - min_clean_frac`` (<= 0.65 so clean >= 35%)
        and ramps smoothly from ``min(cap, 0.50)`` to ``cap`` with ``severity``.
    """
    sf = max(0.0, min(1.0, float(step_frac)))
    base_p = max(0.0, min(1.0, float(base_aug_prob)))
    min_clean = max(0.0, min(1.0, float(min_clean_frac)))
    max_photo_prob = max(0.0, 1.0 - min_clean)
    cap_prob = min(base_p, max_photo_prob)
    warmup_prob = min(cap_prob, 0.50)

    if str(stage).strip().lower() == "strip":
        severity = 0.0
        eff_prob = warmup_prob
    else:
        r_start = max(0.0, min(1.0, float(ramp_start_frac)))
        c_start = max(r_start, min(1.0, float(cooldown_start_frac)))
        c_scale = max(0.0, min(1.0, float(cooldown_scale)))
        if sf <= r_start:
            severity = 0.0
        elif sf <= c_start:
            span = max(1e-9, c_start - r_start)
            severity = (sf - r_start) / span
        else:
            span = max(1e-9, 1.0 - c_start)
            t = (sf - c_start) / span
            severity = 1.0 - (1.0 - c_scale) * t
        severity = max(0.0, min(1.0, float(severity)))
        eff_prob = warmup_prob + (cap_prob - warmup_prob) * severity

    eff_prob = max(0.0, min(max_photo_prob, float(eff_prob)))
    off_p = max(0.0, min(1.0, float(offline_photo_frac)))
    if off_p > 0.0:
        # Solve off_p + (1 - off_p) * online_p = eff_prob so total photo share <= max_photo_prob
        rem_clean = max(1e-6, 1.0 - off_p)
        online_prob = max(0.0, min(1.0, (eff_prob - off_p) / rem_clean))
        online_max_photo = max(0.0, min(1.0, (max_photo_prob - off_p) / rem_clean))
        total_clean = (1.0 - off_p) * (1.0 - online_prob)
    else:
        online_prob = eff_prob
        online_max_photo = max_photo_prob
        total_clean = 1.0 - eff_prob
    return {
        "step_frac": sf,
        "severity": float(severity),
        "aug_prob": online_prob,
        "target_total_photo_prob": eff_prob,
        "clean_frac": total_clean,
        "max_photo_prob": online_max_photo,
        "offline_photo_frac": off_p,
    }


def sample_jpeg_quality(
    *,
    aug_severity: Optional[float] = None,
    rng: Any = None,
) -> int:
    """Sample VARIANCE.md v5 compliant JPEG quality.

    - ``aug_severity == 0.0`` (Stage-1 / severity=0): uniform integer in ``[72, 92]``.
    - ``aug_severity is None or aug_severity > 0``: 95/3/2 piecewise distribution:
        * 95% in ``[70, 92]``
        *  3% in ``[65, 69]``
        *  2% in ``[55, 64]``
      Guarantees ``P(q < 70) = 5.0% <= 6%`` and ``P(q < 65) = 2.0% <= 3%``.
    """
    r = rng if rng is not None else random
    u = float(r.random())

    def _randint_inclusive(lo: int, hi: int) -> int:
        if hasattr(r, "integers"):
            return int(r.integers(lo, hi + 1))
        return int(r.randint(lo, hi))

    if aug_severity is not None and float(aug_severity) <= 0.0:
        return _randint_inclusive(72, 92)
    if u < 0.95:
        return _randint_inclusive(70, 92)
    if u < 0.98:
        return _randint_inclusive(65, 69)
    return _randint_inclusive(55, 64)


def apply_online_augment(
    img: Union[Image.Image, np.ndarray],
    rng: Optional[random.Random] = None,
    is_hw: bool = False,
    hw_archival_prob: Optional[float] = None,
    is_strip: bool = False,
    rism_style_pool: Optional[RismStylePool] = None,
    rism_fda_prob: float = 0.0,
    rism_adain_prob: float = 0.0,
    rism_fda_beta: float = 0.02,
    postwarp_1bit_prob: Optional[float] = None,
    aug_severity: Optional[float] = None,
) -> Union[Image.Image, np.ndarray]:
    """Online phone-photo, scanner, and historical manuscript degradation.

    Supports dark/wood desk borders (4-sided & asymmetric 1-3 sided), cylindrical
    page curl, perspective (1-9%), rotation (+/-7 deg), cast shadows, specular
    glare, thin-ink dropout, uneven illumination/vignette/parchment, brightness/
    contrast, 1-bit scanner threshold, low-res defocus (all resolutions), blur,
    JPEG, sensor noise, Historical Manuscript / Archival Mode, and optional
    unpaired RISM-5707 FDA (``beta=0.02``) / Color-AdaIN domain transfer.

    Preserves exact ``(W, H)`` dimensions, input type (PIL or uint8 RGB ndarray),
    and is deterministic per ``rng`` seed.
    """
    r = rng if rng is not None else random
    is_pil = isinstance(img, Image.Image)
    if _cv2 is not None:
        if is_pil:
            out: Union[Image.Image, np.ndarray] = np.asarray(
                img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8
            )
        else:
            out = np.asarray(img, dtype=np.uint8)
        orig_h, orig_w = out.shape[:2]
    else:
        if is_pil:
            out = img if img.mode == "RGB" else img.convert("RGB")
        else:
            out = Image.fromarray(np.asarray(img, dtype=np.uint8), mode="RGB")
        orig_w, orig_h = out.size

    def _as_pil(x: Union[Image.Image, np.ndarray]) -> Image.Image:
        return x if isinstance(x, Image.Image) else Image.fromarray(x, mode="RGB")

    def _as_arr(x: Union[Image.Image, np.ndarray]) -> np.ndarray:
        return np.asarray(x, dtype=np.uint8) if isinstance(x, Image.Image) else x

    sev: Optional[float] = (
        max(0.0, min(1.0, float(aug_severity))) if aug_severity is not None else None
    )
    clutter_scale = 1.0 if sev is None else (0.25 + 0.75 * sev)
    extreme_scale = 1.0 if sev is None else sev

    has_dark_border = False
    dark_fill = (25, 22, 20)

    did_rism_transfer = False
    fda_p = float(max(0.0, rism_fda_prob))
    adain_p = float(max(0.0, rism_adain_prob))
    if rism_style_pool is not None and len(rism_style_pool) > 0 and (fda_p > 0.0 or adain_p > 0.0):
        u_rism = r.random()
        if u_rism < fda_p:
            sampled = rism_style_pool.sample_with_cache(r)
            if sampled is not None:
                style_ref, _, style_amp_cache = sampled
                out = apply_fda_transfer(
                    out, style_ref, beta=float(rism_fda_beta), style_amp_cache=style_amp_cache
                )
                did_rism_transfer = True
        elif u_rism < fda_p + adain_p:
            sampled = rism_style_pool.sample_with_cache(r)
            if sampled is not None:
                style_ref, style_stats, _ = sampled
                out = apply_color_adain(
                    out, style_ref, alpha=r.uniform(0.4, 0.85), style_stats=style_stats
                )
                did_rism_transfer = True

    archival_p = (0.0 if is_hw else 0.12) if hw_archival_prob is None else float(hw_archival_prob)
    do_archival = (not did_rism_transfer) and (r.random() < archival_p)
    do_1bit = (not did_rism_transfer) and (not do_archival) and (r.random() < 0.15)
    pw_1bit_p = (0.08 if (not is_hw and not is_strip) else 0.0) if postwarp_1bit_prob is None else float(postwarp_1bit_prob)
    do_postwarp_1bit = (
        (not did_rism_transfer)
        and (not do_archival)
        and (not do_1bit)
        and (pw_1bit_p > 0.0)
        and (r.random() < pw_1bit_p)
    )

    def _sample_dark_desk() -> Tuple[int, int, int]:
        if r.random() < 0.40:
            # Warm wood-tone desk surface
            wr = r.randint(40, 108)
            wg = min(wr - r.randint(6, 26), r.randint(28, 76))
            wb = min(wg - r.randint(6, 22), r.randint(18, 54))
            return (wr, max(16, wg), max(10, wb))
        base = r.randint(4, 62)
        dr = max(0, min(70, base + r.randint(-5, 8)))
        dg = max(0, min(70, base + r.randint(-5, 6)))
        db = max(0, min(70, base + r.randint(-6, 5)))
        return (dr, dg, db)

    def _sample_paper_fill() -> Tuple[int, int, int]:
        bg_v = r.randint(235, 255)
        return (bg_v, max(225, bg_v - r.randint(0, 5)), max(215, bg_v - r.randint(0, 12)))

    page_fill = _sample_paper_fill()

    # Random top/bottom white margin padding (p=0.25): pad 2-8% white margin on top/bottom
    # so top-aligned clean scores don't behave differently from bordered photos.
    if r.random() < 0.25 and orig_w >= 32 and orig_h >= 32:
        pad_t = max(2, int(round(orig_h * r.uniform(0.02, 0.08))))
        pad_b = max(2, int(round(orig_h * r.uniform(0.02, 0.08))))
        p_fill = _sample_paper_fill()
        if _cv2 is not None:
            arr_p = _as_arr(out)
            padded = _cv2.copyMakeBorder(
                arr_p, pad_t, pad_b, 0, 0, _cv2.BORDER_CONSTANT, value=p_fill
            )
            out = _cv2.resize(padded, (orig_w, orig_h), interpolation=_cv2.INTER_LINEAR)
        else:
            canvas = Image.new("RGB", (orig_w, orig_h + pad_t + pad_b), p_fill)
            canvas.paste(_as_pil(out), (0, pad_t))
            out = canvas.resize((orig_w, orig_h), Image.Resampling.BILINEAR)

    # A. Paper-surface / ink-style transforms (archival parchment OR 1-bit scanner OR standard markup)
    if do_archival:
        # Historical Manuscript / Archival Mode (continues into geometry, desk border & lighting below!)
        if (not is_strip) and r.random() < 0.10 and orig_w >= 128 and orig_h >= 256:
            out = _apply_system1_left_indent(out, r, in_place=(out is not img))

        # Sample warm parchment/amber paper RGB ~(195..245, 165..232, 115..210) with R > G > B
        pr = r.uniform(195.0, 245.0)
        pg = min(pr - r.uniform(5.0, 20.0), r.uniform(165.0, 232.0))
        pb = min(pg - r.uniform(12.0, 38.0), r.uniform(115.0, 210.0))
        pg = max(155.0, pg)
        pb = max(105.0, pb)
        paper_rgb = np.array([pr, pg, pb], dtype=np.float32).reshape(1, 1, 3) / 255.0
        page_fill = (int(round(pr)), int(round(pg)), int(round(pb)))

        # Sample brown iron-gall ink RGB ~(70..140, 60..125, 45..105)
        ir = r.uniform(70.0, 140.0)
        ig = min(ir - r.uniform(3.0, 15.0), r.uniform(60.0, 125.0))
        ib = min(ig - r.uniform(5.0, 20.0), r.uniform(45.0, 105.0))
        ink_rgb = np.array([ir, max(50.0, ig), max(35.0, ib)], dtype=np.float32).reshape(1, 1, 3) / 255.0

        # Faint low-contrast sepia ink (p=0.25): compress ink-to-paper contrast for faint autographs
        if r.random() < 0.25:
            fade = r.uniform(0.35, 0.62)
            ink_rgb = ink_rgb * (1.0 - fade) + paper_rgb * fade

        ink_rgb_u8 = (
            int(round(float(ink_rgb[0, 0, 0]) * 255.0)),
            int(round(float(ink_rgb[0, 0, 1]) * 255.0)),
            int(round(float(ink_rgb[0, 0, 2]) * 255.0)),
        )

        do_empty_staves = r.random() < 0.25
        do_bleed = r.random() < 0.65
        bleed_alpha = r.uniform(0.06, 0.14) if do_bleed else 0.0
        np_rng = np.random.default_rng(r.randint(0, 2**31 - 1))
        mottle_std = r.uniform(16.0, 32.0)
        mottle_amp = r.uniform(0.04, 0.11)

        if _cv2 is not None and not do_empty_staves:
            # Fast OpenCV uint8 LUT + multiply archival transfer (~3.5 ms vs ~22 ms float32 at 1280x960)
            luma_u8 = _cv2.cvtColor(_as_arr(out), _cv2.COLOR_RGB2GRAY)
            h, w = luma_u8.shape
            if do_bleed:
                bleed_u8 = _cv2.flip(luma_u8, 1)
                vals_b = np.arange(256, dtype=np.float32)
                lut_b = np.clip(
                    np.round(255.0 * (1.0 - bleed_alpha * (1.0 - vals_b * (1.0 / 255.0)))),
                    0.0,
                    255.0,
                ).astype(np.uint8)
                luma_u8 = _cv2.multiply(luma_u8, _cv2.LUT(bleed_u8, lut_b), scale=1.0 / 255.0)
            vals = np.arange(256, dtype=np.float32)[:, None] * (1.0 / 255.0)
            lut_rgb = np.clip(
                np.round((ink_rgb.reshape(1, 3) + vals * (paper_rgb - ink_rgb).reshape(1, 3)) * 255.0),
                0.0,
                255.0,
            ).astype(np.uint8).reshape(256, 1, 3)
            rgb_u8 = _cv2.LUT(_cv2.cvtColor(luma_u8, _cv2.COLOR_GRAY2RGB), lut_rgb)
            mottle_f = 1.0 + np.clip(
                np_rng.standard_normal((16, 16), dtype=np.float32) * mottle_std, -128.0, 127.0
            ) * (mottle_amp / 128.0)
            mottle_u8 = np.clip(np.round(mottle_f * 128.0), 0.0, 255.0).astype(np.uint8)
            mottle_full = _cv2.cvtColor(
                _cv2.resize(mottle_u8, (w, h), interpolation=_cv2.INTER_LINEAR), _cv2.COLOR_GRAY2RGB
            )
            out = _cv2.multiply(rgb_u8, mottle_full, scale=1.0 / 128.0)
        else:
            if _cv2 is not None:
                luma = _cv2.cvtColor(_as_arr(out), _cv2.COLOR_RGB2GRAY).astype(np.float32)
                luma *= (1.0 / 255.0)
            else:
                luma = np.asarray(_as_pil(out).convert("L"), dtype=np.float32) * (1.0 / 255.0)
            if do_empty_staves:
                _add_archival_empty_staves(luma, r)
            h, w = luma.shape
            if do_bleed:
                bleed_luma = luma[:, ::-1]
                luma = luma * (1.0 - bleed_alpha * (1.0 - bleed_luma))
            mottle_small = np.clip(
                128.0 + np_rng.standard_normal((16, 16), dtype=np.float32) * mottle_std,
                0.0,
                255.0,
            ).astype(np.uint8)
            mottle_scale = np.float32(mottle_amp / 128.0)
            if _cv2 is not None:
                mottle = _cv2.resize(mottle_small, (w, h), interpolation=_cv2.INTER_LINEAR).astype(np.float32)
            else:
                mottle = np.asarray(
                    Image.fromarray(mottle_small, mode="L").resize((w, h), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
            mottle -= 128.0
            mottle *= mottle_scale
            mottle += 1.0
            luma *= mottle
            diff_255 = (paper_rgb - ink_rgb) * np.float32(255.0)
            ink_255 = ink_rgb * np.float32(255.0)
            arr = luma[..., None] * diff_255
            arr += mottle[..., None] * ink_255
            np.clip(arr, 0.0, 255.0, out=arr)
            arr_u8 = arr.astype(np.uint8)
            out = arr_u8 if _cv2 is not None else Image.fromarray(arr_u8, mode="RGB")

        # Composer/copyist scratch-outs on archival pages (p=0.22 HW, p=0.06 printed)
        if r.random() < (0.22 if is_hw else 0.06) * extreme_scale:
            out = _apply_composer_scratchouts(out, r, is_hw=True, in_place=(out is not img))

        # Handwritten-style verse/prose text block in bottom/top margin quiet area (p=0.20, disabled on strips)
        if (not is_strip) and r.random() < 0.20 * clutter_scale and orig_w >= 64 and orig_h >= 64:
            pil_out = _as_pil(out)
            out = _apply_archival_verse_block(pil_out, r, ink_rgb_u8, in_place=(pil_out is not img))

        # Faint semi-transparent watermark or corner botanical/ink-stain blob (p=0.15)
        if r.random() < 0.15 * clutter_scale and orig_w >= 64 and orig_h >= 64:
            pil_out = _as_pil(out)
            out = _apply_archival_watermark_stain(pil_out, r, ink_rgb_u8, in_place=(pil_out is not img))

        # Corner opaque sticky-note / archival label occlusion (p=0.12, disabled on strips)
        if (not is_strip) and r.random() < 0.12 * extreme_scale and orig_w >= 64 and orig_h >= 64:
            out = _apply_corner_sticky_note(out, r, in_place=(out is not img))

        if r.random() < 0.25 * clutter_scale and orig_w >= 48 and orig_h >= 48:
            has_dark_border = True
            base_d = r.randint(6, 36)
            dark_fill = (base_d, max(4, base_d - 1), max(4, base_d - 2))
            out = _apply_archival_border_and_colorbar(_as_pil(out), r, dark_fill)
        if _cv2 is not None and isinstance(out, Image.Image):
            out = np.asarray(out, dtype=np.uint8)
    else:
        # Pre-warp paper-surface manual corrections, HW layout/sticky-note, & performer markup
        if is_hw and (not is_strip) and r.random() < 0.10 and orig_w >= 128 and orig_h >= 256:
            out = _apply_system1_left_indent(out, r, in_place=(out is not img))
        if r.random() < (0.22 if is_hw else 0.06) * extreme_scale:
            out = _apply_composer_scratchouts(out, r, is_hw=is_hw, in_place=(out is not img))
        if is_hw and (not is_strip) and r.random() < 0.12 * extreme_scale and orig_w >= 64 and orig_h >= 64:
            out = _apply_corner_sticky_note(out, r, in_place=(out is not img))
        if not is_hw and r.random() < 0.18 * clutter_scale:
            pil_out = _as_pil(out)
            out = _apply_performer_pencil_markup(pil_out, r, in_place=(pil_out is not img))
        if _cv2 is not None and isinstance(out, Image.Image):
            out = np.asarray(out, dtype=np.uint8)

        # 1-bit / clean scanner adaptive threshold BEFORE geometry & photo framing
        # so crisp 1-bit ink is preserved prior to perspective, rotation, desk border & lighting.
        if do_1bit:
            if _cv2 is not None:
                luma_u8 = _cv2.cvtColor(_as_arr(out), _cv2.COLOR_RGB2GRAY)
                local_bg = _cv2.blur(luma_u8, (31, 31))
                delta_u8 = int(round(r.uniform(0.10, 0.22) * 255.0))
                bw = np.where(
                    luma_u8.astype(np.int16) >= (local_bg.astype(np.int16) - delta_u8),
                    np.uint8(255),
                    np.uint8(0),
                )
                out = _cv2.cvtColor(bw, _cv2.COLOR_GRAY2RGB)
            else:
                pil_l = _as_pil(out).convert("L")
                luma_f = np.asarray(pil_l, dtype=np.float32) * (1.0 / 255.0)
                local_bg_f = np.asarray(
                    pil_l.filter(ImageFilter.BoxBlur(15)), dtype=np.float32
                ) * (1.0 / 255.0)
                delta = r.uniform(0.10, 0.22)
                bw = np.where(luma_f >= (local_bg_f - delta), np.uint8(255), np.uint8(0))
                out = Image.fromarray(np.repeat(bw[..., None], 3, axis=2), mode="RGB")

    # B. Thin-ink dropout / faint pencil (p=0.18; skip on pure 1-bit before framing half the time)
    if (not (do_1bit or do_postwarp_1bit) or r.random() < 0.45) and r.random() < 0.18 and orig_w >= 32 and orig_h >= 32:
        out = _apply_thin_ink_dropout(out, r)

    # C. Asymmetric & 4-sided dark/wood desk border framing (p=0.45 full page, p=0.15 strip, p=0.70 post-warp 1-bit)
    border_p = 0.70 if do_postwarp_1bit else (0.15 if is_strip else 0.45)
    if (not has_dark_border) and r.random() < border_p and orig_w >= 32 and orig_h >= 32:
        has_dark_border = True
        dark_fill = (0, 0, 0) if do_postwarp_1bit else _sample_dark_desk()
        if r.random() < 0.55:
            # 4-sided dark/wood desk border (1-12% per side)
            sides = [True, True, True, True]
        else:
            # Asymmetric 1-3 sided desk border (common in handheld phone crops)
            n_sides = r.randint(1, 3)
            sides = [False, False, False, False]
            for idx in r.sample((0, 1, 2, 3), n_sides):
                sides[idx] = True
        pad_l = max(1, int(round(orig_w * r.uniform(0.01, 0.12)))) if sides[0] else 0
        pad_r = max(1, int(round(orig_w * r.uniform(0.01, 0.12)))) if sides[1] else 0
        pad_t = max(1, int(round(orig_h * r.uniform(0.01, 0.12)))) if sides[2] else 0
        pad_b = max(1, int(round(orig_h * r.uniform(0.01, 0.12)))) if sides[3] else 0
        cw = orig_w + pad_l + pad_r
        ch = orig_h + pad_t + pad_b
        if _cv2 is not None:
            arr_in = _as_arr(out)
            if (not do_postwarp_1bit) and r.random() < 0.55:
                np_rng = np.random.default_rng(r.randint(0, 2**31 - 1))
                gw, gh = 32, 32
                base_arr = np.array(dark_fill, dtype=np.float32).reshape(1, 1, 3)
                gx = r.uniform(-12.0, 12.0)
                gy = r.uniform(-12.0, 12.0)
                xs = np.linspace(-0.5, 0.5, gw, dtype=np.float32).reshape(1, gw, 1)
                ys = np.linspace(-0.5, 0.5, gh, dtype=np.float32).reshape(gh, 1, 1)
                noise = np_rng.uniform(-5.0, 5.0, size=(gh, gw, 3)).astype(np.float32)
                desk_small = np.clip(base_arr + gx * xs + gy * ys + noise, 0.0, 120.0).astype(np.uint8)
                canvas_arr = _cv2.resize(desk_small, (cw, ch), interpolation=_cv2.INTER_LINEAR)
                canvas_arr[pad_t : pad_t + orig_h, pad_l : pad_l + orig_w] = arr_in
            else:
                canvas_arr = _cv2.copyMakeBorder(
                    arr_in, pad_t, pad_b, pad_l, pad_r, _cv2.BORDER_CONSTANT, value=dark_fill
                )
            out = _cv2.resize(canvas_arr, (orig_w, orig_h), interpolation=_cv2.INTER_LINEAR)
        else:
            canvas = Image.new("RGB", (cw, ch), dark_fill)
            if (not do_postwarp_1bit) and r.random() < 0.55:
                np_rng = np.random.default_rng(r.randint(0, 2**31 - 1))
                gw, gh = 32, 32
                base_arr = np.array(dark_fill, dtype=np.float32).reshape(1, 1, 3)
                gx = r.uniform(-12.0, 12.0)
                gy = r.uniform(-12.0, 12.0)
                xs = np.linspace(-0.5, 0.5, gw, dtype=np.float32).reshape(1, gw, 1)
                ys = np.linspace(-0.5, 0.5, gh, dtype=np.float32).reshape(gh, 1, 1)
                noise = np_rng.uniform(-5.0, 5.0, size=(gh, gw, 3)).astype(np.float32)
                desk_small = np.clip(base_arr + gx * xs + gy * ys + noise, 0.0, 120.0).astype(np.uint8)
                canvas = Image.fromarray(desk_small, mode="RGB").resize((cw, ch), Image.Resampling.BILINEAR)
            canvas.paste(_as_pil(out), (pad_l, pad_t))
            out = canvas.resize((orig_w, orig_h), Image.Resampling.BILINEAR)

    # D1. Cylindrical / book-gutter page curl (p=0.25 full page, p=0.10 strip)
    if r.random() < (0.10 if is_strip else 0.25) and orig_w >= 32 and orig_h >= 32:
        curl_fill = (0, 0, 0) if do_postwarp_1bit else (dark_fill if has_dark_border else page_fill)
        out = _apply_page_curl(out, r, border_fill=curl_fill)

    # D2. Perspective quad warp (p=0.45 full page, 1-9% keystone; p=0.20 strip, 1-4%)
    # D3. Rotation (p=0.55 full page +/-7.0 deg with expand=True; p=0.35 strip +/-1.5 deg)
    # Sample both parameters in exact original RNG order; fuse into a single warpPerspective
    # when both trigger with matching border fill on OpenCV (2x faster + sharper).
    persp_p = 0.20 if is_strip else 0.45
    do_persp = (r.random() < persp_p) and orig_w >= 32 and orig_h >= 32
    src_pts_d2: Optional[List[Tuple[float, float]]] = None
    dst_pts_d2: Optional[List[Tuple[float, float]]] = None
    p_fill_d2: Tuple[int, int, int] = page_fill
    if do_persp:
        w_f, h_f = float(orig_w), float(orig_h)
        if sev is None:
            max_jit = 0.04 if is_strip else 0.09
        else:
            max_jit = (0.02 + 0.02 * sev) if is_strip else (0.03 + 0.06 * sev)
        src_pts_d2 = [(0.0, 0.0), (w_f, 0.0), (w_f, h_f), (0.0, h_f)]
        dst_pts_d2 = [
            (w_f * r.uniform(0.01, max_jit), h_f * r.uniform(0.01, max_jit)),
            (w_f * (1.0 - r.uniform(0.01, max_jit)), h_f * r.uniform(0.01, max_jit)),
            (w_f * (1.0 - r.uniform(0.01, max_jit)), h_f * (1.0 - r.uniform(0.01, max_jit))),
            (w_f * r.uniform(0.01, max_jit), h_f * (1.0 - r.uniform(0.01, max_jit))),
        ]
        p_fill_d2 = (0, 0, 0) if do_postwarp_1bit else (dark_fill if (has_dark_border or r.random() < 0.50) else page_fill)

    rot_p = 0.35 if is_strip else 0.55
    do_rot = r.random() < rot_p
    angle_d3 = 0.0
    rot_fill_d3: Tuple[int, int, int] = page_fill
    if do_rot:
        if sev is None:
            max_ang = 1.5 if is_strip else 7.0
        else:
            max_ang = (0.75 + 0.75 * sev) if is_strip else (2.5 + 4.5 * sev)
        angle_d3 = r.uniform(-max_ang, max_ang)
        if do_postwarp_1bit:
            rot_fill_d3 = (0, 0, 0)
        elif has_dark_border and r.random() < 0.70:
            rot_fill_d3 = dark_fill
        else:
            rot_fill_d3 = page_fill

    if do_persp and do_rot and _cv2 is not None and p_fill_d2 == rot_fill_d3:
        arr_geo = _as_arr(out)
        h_g, w_g = arr_geo.shape[:2]
        H_p = _cv2.getPerspectiveTransform(
            np.asarray(src_pts_d2, dtype=np.float32),
            np.asarray(dst_pts_d2, dtype=np.float32),
        )
        M_r = _rotation_affine_matrix(w_g, h_g, angle_d3, expand=(not is_strip))
        H_r = np.eye(3, dtype=np.float64)
        H_r[:2, :] = M_r
        H_comb = H_r @ H_p
        out = _cv2.warpPerspective(
            arr_geo,
            H_comb,
            (w_g, h_g),
            flags=_cv2.INTER_LINEAR,
            borderMode=_cv2.BORDER_CONSTANT,
            borderValue=(int(rot_fill_d3[0]), int(rot_fill_d3[1]), int(rot_fill_d3[2])),
        )
    else:
        if do_persp and src_pts_d2 is not None and dst_pts_d2 is not None:
            out = _fast_perspective(out, src_pts_d2, dst_pts_d2, p_fill_d2)
        if do_rot:
            out = _fast_rotate(out, angle_d3, rot_fill_d3, expand=(not is_strip))

    # D4. Post-warp 1-bit B&W scanner adaptive threshold (p=0.08 on printed full pages):
    # Runs AFTER perspective + rotation + solid-black border padding so training sees
    # crisp 1-bit (0/255) staircase-aliased staff lines + solid-black scanner borders,
    # skipping downstream photometric/blur/JPEG/noise smoothing.
    if do_postwarp_1bit:
        dark_floor = r.randint(25, 55)
        if _cv2 is not None:
            luma_u8 = _cv2.cvtColor(_as_arr(out), _cv2.COLOR_RGB2GRAY)
            local_bg = _cv2.blur(luma_u8, (31, 31))
            delta_u8 = int(round(r.uniform(0.08, 0.20) * 255.0))
            bw = np.where(
                (luma_u8.astype(np.int16) >= (local_bg.astype(np.int16) - delta_u8)) & (luma_u8 > dark_floor),
                np.uint8(255),
                np.uint8(0),
            )
            out = _cv2.cvtColor(bw, _cv2.COLOR_GRAY2RGB)
        else:
            pil_l = _as_pil(out).convert("L")
            luma_u8 = np.asarray(pil_l, dtype=np.uint8)
            luma_f = luma_u8.astype(np.float32) * (1.0 / 255.0)
            local_bg_f = np.asarray(
                pil_l.filter(ImageFilter.BoxBlur(15)), dtype=np.float32
            ) * (1.0 / 255.0)
            delta = r.uniform(0.08, 0.20)
            bw = np.where((luma_f >= (local_bg_f - delta)) & (luma_u8 > dark_floor), np.uint8(255), np.uint8(0))
            out = Image.fromarray(np.repeat(bw[..., None], 3, axis=2), mode="RGB")
        return _as_pil(out) if is_pil else _as_arr(out)

    # E1. Photometric pass (fast OpenCV 64x64 uint8 shading + LUT contrast, or NumPy fallback):
    # uneven shadows/vignette/tint + brightness/contrast.
    # Applies to ALL paths (standard, archival, and 1-bit photocopy) so archival & 1-bit see strong illumination!
    illum_roll = r.random()
    do_bright = r.random() < (0.50 if do_archival else 0.70)
    do_contrast = r.random() < (0.45 if do_archival else 0.70)
    if illum_roll < 0.72 or do_bright or do_contrast:
        bright_fac = r.uniform(0.82, 1.14) if do_bright else 1.0
        c_fac = r.uniform(0.78, 1.22) if do_contrast else 1.0
        if _cv2 is not None:
            arr_u8 = _as_arr(out)
            h, w = arr_u8.shape[:2]
            can_inplace = (out is not img) and arr_u8.flags.writeable
            do_illum_e1 = illum_roll < 0.72
            if do_illum_e1:
                mw, mh = 64, 64
                xs = np.linspace(-0.5, 0.5, mw, dtype=np.float32).reshape(1, mw, 1)
                ys = np.linspace(-0.5, 0.5, mh, dtype=np.float32).reshape(mh, 1, 1)
                if illum_roll < 0.38:
                    tint = (
                        np.ones((1, 1, 3), dtype=np.float32)
                        if do_archival
                        else np.array(
                            [r.uniform(0.92, 1.02), r.uniform(0.86, 0.98), r.uniform(0.72, 0.94)],
                            dtype=np.float32,
                        ).reshape(1, 1, 3)
                    )
                    gx = r.uniform(-0.45, 0.45)
                    gy = r.uniform(-0.45, 0.45)
                    vig = r.uniform(0.0, 0.35)
                    r2 = (xs * xs + ys * ys) * 2.0
                    illum_small = np.clip(1.0 + gx * xs + gy * ys - vig * r2, 0.40, 1.15) * tint * np.float32(bright_fac)
                else:
                    tint = (
                        np.ones((1, 1, 3), dtype=np.float32)
                        if do_archival
                        else np.array(
                            [r.uniform(0.95, 1.02), r.uniform(0.93, 1.00), r.uniform(0.87, 0.99)],
                            dtype=np.float32,
                        ).reshape(1, 1, 3)
                    )
                    gx = r.uniform(-0.20, 0.20)
                    gy = r.uniform(-0.20, 0.20)
                    illum_small = np.clip(1.0 + gx * xs + gy * ys, 0.72, 1.15) * tint * np.float32(bright_fac)
                # Map gain in [0, 2.0) to uint8 via scale=1/128.0 so gain > 1.0 works with zero float32 full-res alloc
                mult_small = np.clip(np.round(illum_small * 128.0), 0.0, 255.0).astype(np.uint8)
                mult_full = _cv2.resize(mult_small, (w, h), interpolation=_cv2.INTER_LINEAR)
                if can_inplace:
                    _cv2.multiply(arr_u8, mult_full, dst=arr_u8, scale=1.0 / 128.0)
                else:
                    arr_u8 = _cv2.multiply(arr_u8, mult_full, scale=1.0 / 128.0)
                    can_inplace = True
                if do_contrast:
                    vals = np.arange(256, dtype=np.float32)
                    lut = np.clip(vals * np.float32(c_fac) + np.float32(127.5 * (1.0 - c_fac)), 0.0, 255.0).astype(np.uint8)
                    _cv2.LUT(arr_u8, lut, dst=arr_u8)
            else:
                # Uniform brightness and/or contrast -> single fused 256-entry LUT (bit-exact with cv2.multiply + cv2.LUT)
                lut: Optional[np.ndarray] = None
                if do_bright:
                    m_u8 = int(np.clip(np.round(bright_fac * 128.0), 0.0, 255.0))
                    lut = _cv2.multiply(
                        np.arange(256, dtype=np.uint8).reshape(1, 256),
                        np.full((1, 256), m_u8, dtype=np.uint8),
                        scale=1.0 / 128.0,
                    ).reshape(256)
                if do_contrast:
                    vals = np.arange(256, dtype=np.float32)
                    c_lut = np.clip(vals * np.float32(c_fac) + np.float32(127.5 * (1.0 - c_fac)), 0.0, 255.0).astype(np.uint8)
                    lut = c_lut[lut] if lut is not None else c_lut
                if lut is not None:
                    if can_inplace:
                        _cv2.LUT(arr_u8, lut, dst=arr_u8)
                    else:
                        arr_u8 = _cv2.LUT(arr_u8, lut)
            out = arr_u8
        else:
            arr = np.array(_as_pil(out), dtype=np.float32)
            h, w = arr.shape[:2]
            illum: Optional[np.ndarray] = None
            tint_fb: Optional[np.ndarray] = None
            if illum_roll < 0.38:
                if not do_archival:
                    tint_fb = np.array(
                        [r.uniform(0.92, 1.02), r.uniform(0.86, 0.98), r.uniform(0.72, 0.94)],
                        dtype=np.float32,
                    ).reshape(1, 1, 3)
                gx = r.uniform(-0.45, 0.45)
                gy = r.uniform(-0.45, 0.45)
                vig = r.uniform(0.0, 0.35)
                xs = np.linspace(-0.5, 0.5, w, dtype=np.float32).reshape(1, w, 1)
                ys = np.linspace(-0.5, 0.5, h, dtype=np.float32).reshape(h, 1, 1)
                r2 = (xs * xs + ys * ys) * 2.0
                illum = np.clip(1.0 + gx * xs + gy * ys - vig * r2, 0.40, 1.15)
            elif illum_roll < 0.72:
                if not do_archival:
                    tint_fb = np.array(
                        [r.uniform(0.95, 1.02), r.uniform(0.93, 1.00), r.uniform(0.87, 0.99)],
                        dtype=np.float32,
                    ).reshape(1, 1, 3)
                gx = r.uniform(-0.20, 0.20)
                gy = r.uniform(-0.20, 0.20)
                xs = np.linspace(-0.5, 0.5, w, dtype=np.float32).reshape(1, w, 1)
                ys = np.linspace(-0.5, 0.5, h, dtype=np.float32).reshape(h, 1, 1)
                illum = np.clip(1.0 + gx * xs + gy * ys, 0.72, 1.15)

            gain = np.float32(bright_fac * c_fac)
            if tint_fb is not None:
                tint_fb *= gain
                arr *= tint_fb
            elif gain != 1.0:
                arr *= gain
            if illum is not None:
                arr *= illum
            if do_contrast:
                arr += np.float32(127.5 * (1.0 - c_fac))
            np.clip(arr, 0.0, 255.0, out=arr)
            out = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    # E2. Cast shadow (hand/phone/stand shadow band or half-plane, p=0.25)
    if r.random() < 0.25 * clutter_scale and orig_w >= 32 and orig_h >= 32:
        out = _apply_cast_shadow(out, r)

    # E3. Specular glare / flash hotspot (p=0.15)
    if r.random() < 0.15 * clutter_scale and orig_w >= 32 and orig_h >= 32:
        out = _apply_specular_glare(out, r)

    # E4. Diagonal paper-fold crease (p=0.12)
    if r.random() < 0.12 * clutter_scale and orig_w >= 32 and orig_h >= 32:
        out = _apply_diagonal_fold_crease(out, r)

    # E5. Translucent neon highlighter band (p=0.08)
    if r.random() < 0.08 * clutter_scale and orig_w >= 32 and orig_h >= 32:
        out = _apply_translucent_highlighter_band(out, r)

    # F1. Low-res round-trip + defocus + contrast compression (no >=1280px gate; both HW & printed)
    lowres_p = (0.25 if orig_w > orig_h else 0.15) if is_hw else 0.12
    if r.random() < lowres_p * clutter_scale and orig_w >= 32 and orig_h >= 32:
        out = _apply_hw_lowres_defocus_compress(out, r)
    elif r.random() < 0.28:
        out = _fast_gaussian_blur(out, r.uniform(0.3, 1.0))

    # F1b. Spatially-varying tilt-shift defocus blur on HW phone photos (p=0.18, sigma=1.2..2.6)
    if is_hw and r.random() < 0.18 * clutter_scale and orig_w >= 32 and orig_h >= 32:
        out = _apply_tilt_shift_defocus(out, r)

    # F2. JPEG compression artifacts (VARIANCE.md v5: 95/3/2 when sev is None or >0; [72,92] when sev==0)
    if r.random() < 0.40:
        out = _fast_jpeg_roundtrip(out, sample_jpeg_quality(aug_severity=sev, rng=r))

    # F3. Additive Gaussian sensor noise (tile-in-place uint8 cv2.add/subtract, bit-exact)
    if r.random() < 0.45:
        sigma = r.uniform(2.5, 9.0)
        np_rng = np.random.default_rng(r.randint(0, 2**31 - 1))
        if _cv2 is not None:
            out = _apply_tiled_u8_noise_cv2(_as_arr(out), np_rng, sigma, in_place=(out is not img))
        else:
            arr = np.array(_as_pil(out), dtype=np.float32)
            noise = np_rng.standard_normal((arr.shape[0], arr.shape[1], 1), dtype=np.float32) * np.float32(sigma)
            arr += noise
            np.clip(arr, 0.0, 255.0, out=arr)
            out = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    return _as_pil(out) if is_pil else _as_arr(out)


def _apply_tiled_u8_noise_cv2(
    arr_u8: np.ndarray,
    np_rng: Any,
    sigma: float,
    *,
    in_place: bool = False,
) -> np.ndarray:
    """Apply non-periodic Gaussian sensor noise via randomized-crop/flip cv2.add/subtract."""
    dst = arr_u8 if (in_place and arr_u8.flags.writeable) else arr_u8.copy()
    h, w = dst.shape[:2]
    th, tw = min(256, h), min(256, w)
    # Oversized noise pool (up to 384x384) + per-tile random offset & flip eliminates 256px periodic grid artifacts
    pool_h = min(max(th + 128, th), max(h, th))
    pool_w = min(max(tw + 128, tw), max(w, tw))
    if pool_h > 384:
        pool_h = 384
    if pool_w > 384:
        pool_w = 384
    pool = np_rng.standard_normal((pool_h, pool_w), dtype=np.float32) * np.float32(sigma)
    pos_pool = _cv2.cvtColor(np.clip(pool, 0.0, 255.0).astype(np.uint8), _cv2.COLOR_GRAY2RGB)
    neg_pool = _cv2.cvtColor(np.clip(-pool, 0.0, 255.0).astype(np.uint8), _cv2.COLOR_GRAY2RGB)
    max_oy = max(0, pool_h - th)
    max_ox = max(0, pool_w - tw)
    for y0 in range(0, h, th):
        y1 = min(h, y0 + th)
        ph = y1 - y0
        for x0 in range(0, w, tw):
            x1 = min(w, x0 + tw)
            pw = x1 - x0
            oy = int(np_rng.integers(0, max_oy + 1)) if max_oy > 0 else 0
            ox = int(np_rng.integers(0, max_ox + 1)) if max_ox > 0 else 0
            p_crop = pos_pool[oy : oy + ph, ox : ox + pw]
            n_crop = neg_pool[oy : oy + ph, ox : ox + pw]
            flip_code = int(np_rng.integers(0, 4))
            if flip_code == 1:
                p_crop = p_crop[:, ::-1]
                n_crop = n_crop[:, ::-1]
            elif flip_code == 2:
                p_crop = p_crop[::-1, :]
                n_crop = n_crop[::-1, :]
            elif flip_code == 3:
                p_crop = p_crop[::-1, ::-1]
                n_crop = n_crop[::-1, ::-1]
            roi = dst[y0:y1, x0:x1]
            _cv2.add(roi, np.ascontiguousarray(p_crop), dst=roi)
            _cv2.subtract(roi, np.ascontiguousarray(n_crop), dst=roi)
    return dst


_REAL_HW_PHOTO_AUG_DOMAINS = frozenset(
    (
        "real_hw_archival",
        "real_hw_stitched",
        "real_hw_pseudo",
        "real_hw_gold",
        "real_hw",
        "rism_pseudo",
        "pseudo_hw",
    )
)
_SYNTH_HW_DOMAINS = frozenset(("synth_hw", "synth_hw_8plus", "synth_hw_3plus", "synth_hw_1_2", "hw_sim", "hw"))
_ALL_HW_DOMAINS = _REAL_HW_PHOTO_AUG_DOMAINS | _SYNTH_HW_DOMAINS
# Historical metal-plate pre_engraved scans receive the same non-destructive phone-photo
# online augmentations as real_hw_gold (rotation/skew/lighting/camera-photo without double-aging).
_ARCHIVAL_PHOTO_AUG_DOMAINS = _REAL_HW_PHOTO_AUG_DOMAINS | frozenset(("pre_engraved",))


def _estimate_page_edge_fill(arr: np.ndarray) -> Tuple[int, int, int]:
    """Estimate paper-edge RGB fill from subsampled 1-px border strips."""
    h, w = arr.shape[:2]
    if h < 4 or w < 4:
        return (240, 236, 228)
    sx = max(1, w // 64)
    sy = max(1, h // 64)
    samples = np.concatenate(
        [
            arr[0, ::sx],
            arr[h - 1, ::sx],
            arr[::sy, 0],
            arr[::sy, w - 1],
        ],
        axis=0,
    )
    med = np.median(samples, axis=0)
    return (int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2]))))


def _apply_verso_bleed_through(
    img: Union[Image.Image, np.ndarray],
    rng: Any,
    *,
    strength_range: Tuple[float, float] = (0.05, 0.13),
    in_place: bool = False,
) -> Union[Image.Image, np.ndarray]:
    """Subtle horizontally-flipped faint verso bleed-through ghosting (bounded so recto stays legible)."""
    is_pil = isinstance(img, Image.Image)
    arr = np.asarray(img if (not is_pil or img.mode == "RGB") else img.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 32 or w < 32:
        return img

    alpha = float(rng.uniform(max(0.02, strength_range[0]), min(0.18, strength_range[1])))
    flip_v = rng.random() < 0.15
    max_dx = max(2, int(round(w * 0.02)))
    max_dy = max(2, int(round(h * 0.02)))
    dx = rng.randint(-max_dx, max_dx)
    dy = rng.randint(-max_dy, max_dy)
    # Warm sepia-brown paper bleed weighting (blue channel attenuated slightly more than red)
    tint = np.array([0.92, 1.00, 1.12], dtype=np.float32).reshape(1, 1, 3)

    hw, hh = max(16, w // 2), max(16, h // 2)
    if _cv2 is not None:
        gray_small = _cv2.resize(_cv2.cvtColor(arr, _cv2.COLOR_RGB2GRAY), (hw, hh), interpolation=_cv2.INTER_AREA)
        flipped = _cv2.flip(gray_small, -1 if flip_v else 1)
        flipped = _cv2.GaussianBlur(flipped, (3, 3), 0.9)
    else:
        pil_g = (img if is_pil else Image.fromarray(arr, mode="RGB")).convert("L").resize((hw, hh), Image.Resampling.BILINEAR)
        pil_g = pil_g.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if flip_v:
            pil_g = pil_g.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        pil_g = pil_g.filter(ImageFilter.GaussianBlur(radius=0.9))
        flipped = np.asarray(pil_g, dtype=np.uint8)

    paper_ref = float(np.percentile(flipped, 85))
    ink_def = np.clip(paper_ref - flipped.astype(np.float32), 0.0, 255.0)
    # Shift without wraparound (zero-pad vacated edge)
    sdx = int(round(dx * 0.5))
    sdy = int(round(dy * 0.5))
    if sdx != 0 or sdy != 0:
        shifted = np.zeros_like(ink_def)
        sx0, sx1 = max(0, -sdx), min(hw, hw - sdx)
        sy0, sy1 = max(0, -sdy), min(hh, hh - sdy)
        tx0, tx1 = max(0, sdx), min(hw, hw + sdx)
        ty0, ty1 = max(0, sdy), min(hh, hh + sdy)
        if sx1 > sx0 and sy1 > sy0:
            shifted[ty0:ty1, tx0:tx1] = ink_def[sy0:sy1, sx0:sx1]
        ink_def = shifted

    sub_small = np.clip(ink_def[:, :, None] * np.float32(alpha) * tint, 0.0, 48.0).astype(np.uint8)
    if _cv2 is not None:
        sub_full = _cv2.resize(sub_small, (w, h), interpolation=_cv2.INTER_LINEAR)
        dst = arr if (in_place and arr.flags.writeable) else arr.copy()
        _cv2.subtract(dst, sub_full, dst=dst)
        return Image.fromarray(dst, mode="RGB") if is_pil else dst

    sub_full = np.asarray(
        Image.fromarray(sub_small, mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    dst = np.clip(arr.astype(np.int16) - sub_full.astype(np.int16), 0, 255).astype(np.uint8)
    return Image.fromarray(dst, mode="RGB") if is_pil else dst


def _apply_pencil_lift(
    img: Union[Image.Image, np.ndarray],
    rng: Any,
    *,
    floor_range: Tuple[float, float] = (24.0, 66.0),
    ceil_range: Tuple[float, float] = (222.0, 250.0),
    in_place: bool = False,
) -> Union[Image.Image, np.ndarray]:
    """Low-contrast graphite/pencil black-level lift via bounded 256-entry LUT."""
    is_pil = isinstance(img, Image.Image)
    arr = np.asarray(img if (not is_pil or img.mode == "RGB") else img.convert("RGB"), dtype=np.uint8)
    floor_v = float(rng.uniform(max(10.0, floor_range[0]), min(80.0, floor_range[1])))
    ceil_v = float(rng.uniform(max(floor_v + 145.0, ceil_range[0]), min(255.0, ceil_range[1])))
    gamma = float(rng.uniform(0.84, 1.08))
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.clip(np.round(floor_v + (ceil_v - floor_v) * np.power(x, gamma)), 0.0, 255.0).astype(np.uint8)

    if _cv2 is not None:
        dst = arr if (in_place and arr.flags.writeable) else arr.copy()
        _cv2.LUT(dst, lut, dst=dst)
        return Image.fromarray(dst, mode="RGB") if is_pil else dst
    dst = lut[arr]
    return Image.fromarray(dst, mode="RGB") if is_pil else dst


def _apply_specular_glare(
    img: Union[Image.Image, np.ndarray],
    rng: Any,
    *,
    alpha_range: Tuple[float, float] = (0.20, 0.50),
    in_place: bool = False,
) -> Union[Image.Image, np.ndarray]:
    """Randomized soft elliptical specular glare blobs (bounded alpha <= 0.52 so notation stays legible)."""
    is_pil = isinstance(img, Image.Image)
    orig_mode = img.mode if is_pil else None
    arr = np.asarray(img if (not is_pil or img.mode == "RGB") else img.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 32 or w < 32:
        return img

    mw, mh = 64, 64
    xs = np.linspace(0.0, 1.0, mw, dtype=np.float32).reshape(1, mw)
    ys = np.linspace(0.0, 1.0, mh, dtype=np.float32).reshape(mh, 1)
    n_blobs = rng.randint(1, 2)
    a_lo = max(0.10, min(0.50, float(alpha_range[0])))
    a_hi = max(a_lo, min(0.52, float(alpha_range[1])))

    mask = np.zeros((mh, mw), dtype=np.float32)
    for _ in range(n_blobs):
        cx = np.float32(rng.uniform(0.14, 0.86))
        cy = np.float32(rng.uniform(0.14, 0.86))
        rx = np.float32(rng.uniform(0.08, 0.26))
        ry = np.float32(rng.uniform(0.07, 0.24))
        theta = rng.uniform(0.0, math.pi)
        ct = np.float32(math.cos(theta))
        st = np.float32(math.sin(theta))
        dx = xs - cx
        dy = ys - cy
        u = (dx * ct + dy * st) / rx
        v = (-dx * st + dy * ct) / ry
        peak = np.float32(rng.uniform(a_lo, a_hi))
        blob = peak * np.exp(np.float32(-0.5) * (u * u + v * v))
        mask = np.maximum(mask, blob)
    np.clip(mask, 0.0, 0.52, out=mask)

    glare_rgb = np.array(
        [rng.randint(245, 255), rng.randint(244, 255), rng.randint(238, 255)],
        dtype=np.float32,
    ).reshape(1, 1, 3)

    # Blend: out = arr * (1 - mask) + glare_rgb * mask via fast uint8 scale + add
    keep_small = np.clip(np.round((1.0 - mask) * 255.0), 0.0, 255.0).astype(np.uint8)
    add_small = np.clip(np.round(mask[:, :, None] * glare_rgb), 0.0, 255.0).astype(np.uint8)
    if _cv2 is not None:
        keep_full = _cv2.resize(keep_small, (w, h), interpolation=_cv2.INTER_LINEAR)
        keep_rgb = _cv2.cvtColor(keep_full, _cv2.COLOR_GRAY2RGB)
        add_full = _cv2.resize(add_small, (w, h), interpolation=_cv2.INTER_LINEAR)
        dst = arr if (in_place and arr.flags.writeable) else arr.copy()
        _cv2.multiply(dst, keep_rgb, dst=dst, scale=1.0 / 255.0)
        _cv2.add(dst, add_full, dst=dst)
        if is_pil:
            out_im = Image.fromarray(dst, mode="RGB")
            return out_im.convert(orig_mode) if (orig_mode is not None and orig_mode != "RGB") else out_im
        return dst

    keep_full = np.asarray(
        Image.fromarray(keep_small, mode="L").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )[:, :, None] * np.float32(1.0 / 255.0)
    add_full = np.asarray(
        Image.fromarray(add_small, mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    dst = np.clip(arr.astype(np.float32) * keep_full + add_full, 0.0, 255.0).astype(np.uint8)
    if is_pil:
        out_im = Image.fromarray(dst, mode="RGB")
        return out_im.convert(orig_mode) if (orig_mode is not None and orig_mode != "RGB") else out_im
    return dst


def _apply_usm_hdr_halo(
    img: Union[Image.Image, np.ndarray],
    rng: Any,
    *,
    amount_range: Tuple[float, float] = (0.35, 0.80),
    sigma_range: Tuple[float, float] = (1.0, 2.2),
    in_place: bool = False,
) -> Union[Image.Image, np.ndarray]:
    """Subtle smartphone ISP unsharp-mask / local HDR haloing around high-contrast ink strokes."""
    is_pil = isinstance(img, Image.Image)
    arr = np.asarray(img if (not is_pil or img.mode == "RGB") else img.convert("RGB"), dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 16 or w < 16:
        return img

    amount = float(rng.uniform(max(0.15, amount_range[0]), min(0.95, amount_range[1])))
    sigma = float(rng.uniform(max(0.6, sigma_range[0]), min(3.0, sigma_range[1])))
    if _cv2 is not None:
        blurred = _cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma)
        dst = arr if (in_place and arr.flags.writeable) else np.empty_like(arr)
        _cv2.addWeighted(arr, 1.0 + amount, blurred, -amount, 0.0, dst=dst)
        return Image.fromarray(dst, mode="RGB") if is_pil else dst

    pil_src = img if (is_pil and img.mode == "RGB") else Image.fromarray(arr, mode="RGB")
    blurred = np.asarray(pil_src.filter(ImageFilter.GaussianBlur(radius=sigma)), dtype=np.float32)
    dst = np.clip(arr.astype(np.float32) * (1.0 + amount) - blurred * amount, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(dst, mode="RGB") if is_pil else dst


def _apply_clean_phone_photo_augment(
    img: Union[Image.Image, np.ndarray],
    rng: Optional[random.Random] = None,
    *,
    desk_border_p: float = 0.35,
    persp_p: float = 0.65,
    persp_max_jit: float = 0.045,
    rot_p: float = 0.70,
    rot_max_deg: float = 3.5,
    verso_bleed_p: float = 0.0,
    pencil_lift_p: float = 0.0,
    illum_p: float = 0.85,
    contrast_p: float = 0.75,
    cast_shadow_p: float = 0.30,
    cast_shadow_min_mult_range: Tuple[float, float] = (0.45, 0.78),
    specular_glare_p: float = 0.0,
    defocus_p: float = 0.60,
    tilt_shift_share: float = 0.50,
    usm_halo_p: float = 0.0,
    jpeg_p: float = 0.80,
    jpeg_q_range: Optional[Tuple[int, int]] = None,
    aug_severity: Optional[float] = None,
    noise_p: float = 0.50,
    noise_sigma_range: Tuple[float, float] = (2.0, 6.5),
) -> Union[Image.Image, np.ndarray]:
    """Staff-preserving phone-photo camera augmentation (no synthetic archival/1-bit/markup).

    Simulates handheld phone capture of real archival manuscripts or blank-staff
    negative controls: optional subtle desk border, gentle perspective + rotation
    (<= 3.5 deg), uneven illumination/shadow gradient & vignette, exposure/contrast
    shift, cast shadow, tilt-shift or Gaussian defocus, JPEG (q in [55, 88])
    recompression, and mild sensor noise.
    """
    r = rng if rng is not None else random
    is_pil = isinstance(img, Image.Image)
    if _cv2 is not None:
        if is_pil:
            out: Union[Image.Image, np.ndarray] = np.asarray(
                img if img.mode == "RGB" else img.convert("RGB"), dtype=np.uint8
            )
        else:
            out = np.asarray(img, dtype=np.uint8)
        orig_h, orig_w = out.shape[:2]
    else:
        if is_pil:
            out = img if img.mode == "RGB" else img.convert("RGB")
        else:
            out = Image.fromarray(np.asarray(img, dtype=np.uint8), mode="RGB")
        orig_w, orig_h = out.size

    def _as_pil(x: Union[Image.Image, np.ndarray]) -> Image.Image:
        return x if isinstance(x, Image.Image) else Image.fromarray(x, mode="RGB")

    def _as_arr(x: Union[Image.Image, np.ndarray]) -> np.ndarray:
        return np.asarray(x, dtype=np.uint8) if isinstance(x, Image.Image) else x

    page_fill = _estimate_page_edge_fill(_as_arr(out))
    has_dark_border = False
    dark_fill = (25, 22, 20)

    # 1. Optional subtle dark/wood desk border framing (1-6% on 1-4 sides)
    if r.random() < desk_border_p and orig_w >= 32 and orig_h >= 32:
        has_dark_border = True
        if r.random() < 0.40:
            wr = r.randint(40, 108)
            wg = min(wr - r.randint(6, 24), r.randint(28, 76))
            wb = min(wg - r.randint(6, 20), r.randint(18, 54))
            dark_fill = (wr, max(16, wg), max(10, wb))
        else:
            base = r.randint(8, 58)
            dark_fill = (
                max(0, min(70, base + r.randint(-5, 8))),
                max(0, min(70, base + r.randint(-5, 6))),
                max(0, min(70, base + r.randint(-6, 5))),
            )
        if r.random() < 0.50:
            sides = [True, True, True, True]
        else:
            n_sides = r.randint(1, 3)
            sides = [False, False, False, False]
            for idx in r.sample((0, 1, 2, 3), n_sides):
                sides[idx] = True
        pad_l = max(1, int(round(orig_w * r.uniform(0.01, 0.06)))) if sides[0] else 0
        pad_r = max(1, int(round(orig_w * r.uniform(0.01, 0.06)))) if sides[1] else 0
        pad_t = max(1, int(round(orig_h * r.uniform(0.01, 0.06)))) if sides[2] else 0
        pad_b = max(1, int(round(orig_h * r.uniform(0.01, 0.06)))) if sides[3] else 0
        cw = orig_w + pad_l + pad_r
        ch = orig_h + pad_t + pad_b
        if _cv2 is not None:
            canvas_arr = _cv2.copyMakeBorder(
                _as_arr(out), pad_t, pad_b, pad_l, pad_r, _cv2.BORDER_CONSTANT, value=dark_fill
            )
            out = _cv2.resize(canvas_arr, (orig_w, orig_h), interpolation=_cv2.INTER_LINEAR)
        else:
            canvas = Image.new("RGB", (cw, ch), dark_fill)
            canvas.paste(_as_pil(out), (pad_l, pad_t))
            out = canvas.resize((orig_w, orig_h), Image.Resampling.BILINEAR)

    # 2. Gentle perspective keystone + rotation (+/-3.5 deg), fused on OpenCV when fills match
    do_persp = (r.random() < persp_p) and orig_w >= 32 and orig_h >= 32
    src_pts: Optional[List[Tuple[float, float]]] = None
    dst_pts: Optional[List[Tuple[float, float]]] = None
    p_fill: Tuple[int, int, int] = page_fill
    if do_persp:
        w_f, h_f = float(orig_w), float(orig_h)
        min_jit = min(0.008, persp_max_jit * 0.5)
        src_pts = [(0.0, 0.0), (w_f, 0.0), (w_f, h_f), (0.0, h_f)]
        dst_pts = [
            (w_f * r.uniform(min_jit, persp_max_jit), h_f * r.uniform(min_jit, persp_max_jit)),
            (w_f * (1.0 - r.uniform(min_jit, persp_max_jit)), h_f * r.uniform(min_jit, persp_max_jit)),
            (w_f * (1.0 - r.uniform(min_jit, persp_max_jit)), h_f * (1.0 - r.uniform(min_jit, persp_max_jit))),
            (w_f * r.uniform(min_jit, persp_max_jit), h_f * (1.0 - r.uniform(min_jit, persp_max_jit))),
        ]
        p_fill = dark_fill if (has_dark_border or r.random() < 0.35) else page_fill

    do_rot = (r.random() < rot_p) and orig_w >= 32 and orig_h >= 32
    angle = 0.0
    rot_fill: Tuple[int, int, int] = page_fill
    if do_rot:
        angle = r.uniform(-rot_max_deg, rot_max_deg)
        rot_fill = dark_fill if (has_dark_border and r.random() < 0.70) else page_fill

    if do_persp and do_rot and _cv2 is not None and p_fill == rot_fill:
        arr_geo = _as_arr(out)
        h_g, w_g = arr_geo.shape[:2]
        H_p = _cv2.getPerspectiveTransform(
            np.asarray(src_pts, dtype=np.float32),
            np.asarray(dst_pts, dtype=np.float32),
        )
        M_r = _rotation_affine_matrix(w_g, h_g, angle, expand=True)
        H_r = np.eye(3, dtype=np.float64)
        H_r[:2, :] = M_r
        out = _cv2.warpPerspective(
            arr_geo,
            H_r @ H_p,
            (w_g, h_g),
            flags=_cv2.INTER_LINEAR,
            borderMode=_cv2.BORDER_CONSTANT,
            borderValue=(int(rot_fill[0]), int(rot_fill[1]), int(rot_fill[2])),
        )
    else:
        if do_persp and src_pts is not None and dst_pts is not None:
            out = _fast_perspective(out, src_pts, dst_pts, p_fill)
        if do_rot:
            out = _fast_rotate(out, angle, rot_fill, expand=True)

    # 2b. Subtle flipped verso bleed-through ghosting
    if verso_bleed_p > 0.0 and r.random() < verso_bleed_p and orig_w >= 32 and orig_h >= 32:
        out = _apply_verso_bleed_through(out, r, in_place=(out is not img))

    # 2c. Low-contrast graphite/pencil black-level lift
    if pencil_lift_p > 0.0 and r.random() < pencil_lift_p:
        out = _apply_pencil_lift(out, r, in_place=(out is not img))

    # 3. Uneven illumination / vignette / white-balance tint + exposure & contrast shift
    do_illum = r.random() < illum_p
    do_bright = r.random() < 0.75
    do_contrast = r.random() < contrast_p
    if do_illum or do_bright or do_contrast:
        bright_fac = r.uniform(0.80, 1.16) if do_bright else 1.0
        c_fac = r.uniform(0.78, 1.24) if do_contrast else 1.0
        if _cv2 is not None:
            arr_u8 = _as_arr(out)
            h, w = arr_u8.shape[:2]
            can_inplace = (out is not img) and arr_u8.flags.writeable
            if do_illum:
                mw, mh = 64, 64
                xs = np.linspace(-0.5, 0.5, mw, dtype=np.float32).reshape(1, mw, 1)
                ys = np.linspace(-0.5, 0.5, mh, dtype=np.float32).reshape(mh, 1, 1)
                tint = np.array(
                    [r.uniform(0.94, 1.04), r.uniform(0.92, 1.02), r.uniform(0.84, 1.02)],
                    dtype=np.float32,
                ).reshape(1, 1, 3)
                gx = r.uniform(-0.38, 0.38)
                gy = r.uniform(-0.38, 0.38)
                vig = r.uniform(0.05, 0.32)
                r2 = (xs * xs + ys * ys) * 2.0
                illum_small = (
                    np.clip(1.0 + gx * xs + gy * ys - vig * r2, 0.45, 1.15)
                    * tint
                    * np.float32(bright_fac)
                )
                mult_small = np.clip(np.round(illum_small * 128.0), 0.0, 255.0).astype(np.uint8)
                mult_full = _cv2.resize(mult_small, (w, h), interpolation=_cv2.INTER_LINEAR)
                if can_inplace:
                    _cv2.multiply(arr_u8, mult_full, dst=arr_u8, scale=1.0 / 128.0)
                else:
                    arr_u8 = _cv2.multiply(arr_u8, mult_full, scale=1.0 / 128.0)
                    can_inplace = True
                if do_contrast:
                    vals = np.arange(256, dtype=np.float32)
                    lut = np.clip(
                        vals * np.float32(c_fac) + np.float32(127.5 * (1.0 - c_fac)), 0.0, 255.0
                    ).astype(np.uint8)
                    _cv2.LUT(arr_u8, lut, dst=arr_u8)
            else:
                lut: Optional[np.ndarray] = None
                if do_bright:
                    m_u8 = int(np.clip(np.round(bright_fac * 128.0), 0.0, 255.0))
                    lut = _cv2.multiply(
                        np.arange(256, dtype=np.uint8).reshape(1, 256),
                        np.full((1, 256), m_u8, dtype=np.uint8),
                        scale=1.0 / 128.0,
                    ).reshape(256)
                if do_contrast:
                    vals = np.arange(256, dtype=np.float32)
                    c_lut = np.clip(
                        vals * np.float32(c_fac) + np.float32(127.5 * (1.0 - c_fac)), 0.0, 255.0
                    ).astype(np.uint8)
                    lut = c_lut[lut] if lut is not None else c_lut
                if lut is not None:
                    if can_inplace:
                        _cv2.LUT(arr_u8, lut, dst=arr_u8)
                    else:
                        arr_u8 = _cv2.LUT(arr_u8, lut)
            out = arr_u8
        else:
            arr_f = np.array(_as_pil(out), dtype=np.float32)
            h, w = arr_f.shape[:2]
            if do_illum:
                xs = np.linspace(-0.5, 0.5, w, dtype=np.float32).reshape(1, w, 1)
                ys = np.linspace(-0.5, 0.5, h, dtype=np.float32).reshape(h, 1, 1)
                tint = np.array(
                    [r.uniform(0.94, 1.04), r.uniform(0.92, 1.02), r.uniform(0.84, 1.02)],
                    dtype=np.float32,
                ).reshape(1, 1, 3)
                gx = r.uniform(-0.38, 0.38)
                gy = r.uniform(-0.38, 0.38)
                vig = r.uniform(0.05, 0.32)
                r2 = (xs * xs + ys * ys) * 2.0
                illum = np.clip(1.0 + gx * xs + gy * ys - vig * r2, 0.45, 1.15)
                arr_f *= illum * tint * np.float32(bright_fac)
            elif bright_fac != 1.0:
                arr_f *= np.float32(bright_fac)
            if do_contrast:
                arr_f = arr_f * np.float32(c_fac) + np.float32(127.5 * (1.0 - c_fac))
            np.clip(arr_f, 0.0, 255.0, out=arr_f)
            out = Image.fromarray(arr_f.astype(np.uint8), mode="RGB")

    # 4. Cast shadow (hand/phone/music-stand shadow)
    if r.random() < cast_shadow_p and orig_w >= 32 and orig_h >= 32:
        out = _apply_cast_shadow(out, r, min_mult_range=cast_shadow_min_mult_range)

    # 4b. Randomized specular glare blobs (glossy/overhead-lamp reflection)
    if specular_glare_p > 0.0 and r.random() < specular_glare_p and orig_w >= 32 and orig_h >= 32:
        out = _apply_specular_glare(out, r, in_place=(out is not img))

    # 5. Tilt-shift or gentle Gaussian defocus
    if r.random() < defocus_p and orig_w >= 32 and orig_h >= 32:
        if r.random() < tilt_shift_share:
            out = _apply_tilt_shift_defocus(out, r)
        else:
            out = _fast_gaussian_blur(out, r.uniform(0.35, 1.15))

    # 5b. Subtle phone ISP unsharp-mask / local HDR haloing
    if usm_halo_p > 0.0 and r.random() < usm_halo_p and orig_w >= 32 and orig_h >= 32:
        out = _apply_usm_hdr_halo(out, r, in_place=(out is not img))

    # 6. JPEG recompression (VARIANCE.md v5: 95/3/2 when aug_severity is None or >0; [72,92] when 0.0)
    if r.random() < jpeg_p:
        if jpeg_q_range is None:
            q_val = sample_jpeg_quality(aug_severity=aug_severity, rng=r)
        else:
            q_lo, q_hi = int(jpeg_q_range[0]), int(jpeg_q_range[1])
            q_val = r.randint(q_lo, q_hi)
        out = _fast_jpeg_roundtrip(out, q_val)

    # 7. Mild Gaussian sensor noise
    if r.random() < noise_p:
        sigma = r.uniform(float(noise_sigma_range[0]), float(noise_sigma_range[1]))
        np_rng = np.random.default_rng(r.randint(0, 2**31 - 1))
        if _cv2 is not None:
            out = _apply_tiled_u8_noise_cv2(_as_arr(out), np_rng, sigma, in_place=(out is not img))
        else:
            arr_n = np.array(_as_pil(out), dtype=np.float32)
            noise = np_rng.standard_normal((arr_n.shape[0], arr_n.shape[1], 1), dtype=np.float32) * np.float32(sigma)
            arr_n += noise
            np.clip(arr_n, 0.0, 255.0, out=arr_n)
            out = Image.fromarray(arr_n.astype(np.uint8), mode="RGB")

    return _as_pil(out) if is_pil else _as_arr(out)


def apply_real_hw_phone_photo_augment(
    img: Union[Image.Image, np.ndarray],
    rng: Optional[random.Random] = None,
    *,
    aug_severity: Optional[float] = None,
) -> Union[Image.Image, np.ndarray]:
    """Online phone-photo augmentation for clean real-HW archival/gold/stitched/pseudo scans."""
    if aug_severity is None:
        return _apply_clean_phone_photo_augment(
            img,
            rng=rng,
            desk_border_p=0.35,
            persp_p=0.65,
            persp_max_jit=0.045,
            rot_p=0.70,
            rot_max_deg=3.5,
            verso_bleed_p=0.0,
            pencil_lift_p=0.0,
            illum_p=0.85,
            contrast_p=0.75,
            cast_shadow_p=0.38,
            cast_shadow_min_mult_range=(0.35, 0.55),
            specular_glare_p=0.35,
            defocus_p=0.60,
            tilt_shift_share=0.50,
            usm_halo_p=0.35,
            jpeg_p=0.80,
            jpeg_q_range=None,
            aug_severity=None,
            noise_p=0.50,
            noise_sigma_range=(2.0, 6.5),
        )
    sev = max(0.0, min(1.0, float(aug_severity)))
    scale = 0.25 + 0.75 * sev
    sh_lo = 0.55 - 0.20 * sev
    sh_hi = 0.75 - 0.20 * sev
    return _apply_clean_phone_photo_augment(
        img,
        rng=rng,
        desk_border_p=0.35 * scale,
        persp_p=0.65 * scale,
        persp_max_jit=0.015 + 0.030 * sev,
        rot_p=0.70,
        rot_max_deg=1.5 + 2.0 * sev,
        verso_bleed_p=0.0,
        pencil_lift_p=0.0,
        illum_p=0.85,
        contrast_p=0.75,
        cast_shadow_p=0.38 * scale,
        cast_shadow_min_mult_range=(sh_lo, sh_hi),
        specular_glare_p=0.35 * scale,
        defocus_p=0.60 * scale,
        tilt_shift_share=0.50 * sev,
        usm_halo_p=0.35 * scale,
        jpeg_p=0.80,
        jpeg_q_range=None,
        aug_severity=sev,
        noise_p=0.50,
        noise_sigma_range=(1.5, 3.0 + 3.5 * sev),
    )


def apply_neg_control_photo_augment(
    img: Union[Image.Image, np.ndarray],
    rng: Optional[random.Random] = None,
    *,
    aug_severity: Optional[float] = None,
) -> Union[Image.Image, np.ndarray]:
    """Online paper/lighting/camera augmentation for blank-staff negative controls."""
    if aug_severity is None:
        return _apply_clean_phone_photo_augment(
            img,
            rng=rng,
            desk_border_p=0.30,
            persp_p=0.55,
            persp_max_jit=0.045,
            rot_p=0.60,
            rot_max_deg=3.5,
            illum_p=0.85,
            contrast_p=0.70,
            cast_shadow_p=0.25,
            defocus_p=0.50,
            tilt_shift_share=0.40,
            jpeg_p=0.75,
            jpeg_q_range=None,
            aug_severity=None,
            noise_p=0.45,
            noise_sigma_range=(2.0, 6.5),
        )
    sev = max(0.0, min(1.0, float(aug_severity)))
    scale = 0.25 + 0.75 * sev
    return _apply_clean_phone_photo_augment(
        img,
        rng=rng,
        desk_border_p=0.30 * scale,
        persp_p=0.55 * scale,
        persp_max_jit=0.015 + 0.030 * sev,
        rot_p=0.60,
        rot_max_deg=1.5 + 2.0 * sev,
        illum_p=0.85,
        contrast_p=0.70,
        cast_shadow_p=0.25 * scale,
        defocus_p=0.50 * scale,
        tilt_shift_share=0.40 * sev,
        jpeg_p=0.75,
        jpeg_q_range=None,
        aug_severity=sev,
        noise_p=0.45,
        noise_sigma_range=(1.5, 3.0 + 3.5 * sev),
    )


def _resize_strip_pil(img: Image.Image, strip_height: int = 192, max_strip_width: int = 1024) -> Image.Image:
    orig_w, orig_h = img.size
    target_h = _round_mult16(strip_height, min_val=16)
    scale = target_h / max(1, orig_h)
    target_w = _round_mult16(orig_w * scale, min_val=16, max_val=max_strip_width)
    if (orig_w, orig_h) != (target_w, target_h):
        return _fast_resize_rgb(img, (target_w, target_h))
    return img if img.mode == "RGB" else img.convert("RGB")


def compute_area_budget_dims(
    orig_w: int,
    orig_h: int,
    max_dim: int = 1536,
    *,
    max_edge: int = 2048,
    min_max_dim: int = 0,
) -> tuple[int, int]:
    """Compute aspect-preserving area-budget target dimensions (multiples of 16).

    Keeps `target_w * target_h <= max_dim * max_dim` while capping the longest
    edge at `max(max_dim, max_edge)`. Mirrors `web/v2_runtime.js:computeAreaBudgetDims`
    so landscape/portrait dense pages avoid short-axis resolution crush at
    identical encoder pixel budget.
    """
    w = max(1, int(orig_w))
    h = max(1, int(orig_h))
    eff_max_dim = max(16, int(max_dim))
    eff_max_edge = max(eff_max_dim, int(max_edge))
    eff_min_long = max(0, int(min_max_dim))
    max_pixels = eff_max_dim * eff_max_dim

    long_edge = max(w, h)
    area_scale = math.sqrt(float(max_pixels) / float(w * h))
    edge_scale = float(eff_max_edge) / float(long_edge)
    upper_scale = min(area_scale, edge_scale)

    if eff_min_long > 0 and long_edge < eff_min_long:
        scale = min(float(eff_min_long) / float(long_edge), upper_scale)
    else:
        scale = min(1.0, upper_scale)

    raw_w = w * scale
    raw_h = h * scale
    target_w = _round_mult16(raw_w, min_val=16, max_val=eff_max_edge)
    target_h = _round_mult16(raw_h, min_val=16, max_val=eff_max_edge)

    while target_w * target_h > max_pixels and (target_w > 16 or target_h > 16):
        err_w = target_w - raw_w
        err_h = target_h - raw_h
        if target_w > 16 and (target_h <= 16 or err_w > err_h or (err_w == err_h and target_w >= target_h)):
            target_w -= 16
        elif target_h > 16:
            target_h -= 16
        else:
            break

    return target_w, target_h


def _resize_fullpage_pil(
    img: Image.Image,
    fullpage_max_dim: int = 768,
    min_max_dim: int = 0,
    *,
    area_budget: bool = False,
    max_edge: int = 2048,
) -> Image.Image:
    orig_w, orig_h = img.size
    if area_budget:
        target_w, target_h = compute_area_budget_dims(
            orig_w,
            orig_h,
            max_dim=int(fullpage_max_dim),
            max_edge=int(max_edge),
            min_max_dim=int(min_max_dim),
        )
        if (orig_w, orig_h) == (target_w, target_h):
            return img if img.mode == "RGB" else img.convert("RGB")
        if target_w > orig_w or target_h > orig_h:
            rgb = img if img.mode == "RGB" else img.convert("RGB")
            return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
        return _fast_resize_rgb(img, (target_w, target_h))
    max_side = max(orig_w, orig_h, 1)
    if int(min_max_dim) > 0 and max_side < int(min_max_dim):
        target_max = min(int(min_max_dim), int(fullpage_max_dim))
        if target_max > max_side:
            scale = float(target_max) / float(max_side)
            target_w = _round_mult16(int(round(orig_w * scale)), min_val=16, max_val=int(fullpage_max_dim))
            target_h = _round_mult16(int(round(orig_h * scale)), min_val=16, max_val=int(fullpage_max_dim))
            rgb = img if img.mode == "RGB" else img.convert("RGB")
            return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
    scale = min(1.0, float(fullpage_max_dim) / float(max_side))
    target_w = _round_mult16(orig_w * scale, min_val=16, max_val=fullpage_max_dim)
    target_h = _round_mult16(orig_h * scale, min_val=16, max_val=fullpage_max_dim)
    if (orig_w, orig_h) != (target_w, target_h):
        return _fast_resize_rgb(img, (target_w, target_h))
    return img if img.mode == "RGB" else img.convert("RGB")


def _open_rgb_white_bg(path_or_img: Union[str, Path, Image.Image]) -> Image.Image:
    """Convert any PIL image (or file path) to RGB, compositing transparency onto pure white.

    Prevents transparent-background RGBA/LA/PA/P+tRNS PNGs (e.g. MuseScore/Verovio renders)
    from turning pitch black ``(0, 0, 0)`` under raw ``.convert("RGB")`` or ``cv2.COLOR_RGBA2RGB``.
    """
    if isinstance(path_or_img, (str, Path)):
        with Image.open(path_or_img) as opened:
            out = _open_rgb_white_bg(opened)
            return out.copy() if out is opened else out
    img = path_or_img
    if img.mode == "RGB":
        return img
    has_transparency = img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_transparency:
        rgba = img if img.mode == "RGBA" else img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert("RGB")


def _load_and_resize_rgb_array(
    img_path: Path,
    target_w: int,
    target_h: int,
    raw: Image.Image,
) -> np.ndarray:
    """Train-vs-eval parity RGB/L decode + single-shot INTER_AREA downscale / INTER_CUBIC upscale to uint8 (H, W, 3)."""
    orig_w, orig_h = raw.size
    if raw.format == "JPEG" and target_w < orig_w and target_h < orig_h:
        raw.draft("RGB", (target_w, target_h))
    if _cv2 is not None:
        is_gray = raw.mode == "L"
        if is_gray or raw.mode == "RGB":
            arr = np.asarray(raw, dtype=np.uint8)
        else:
            arr = np.asarray(_open_rgb_white_bg(raw), dtype=np.uint8)
        h, w = arr.shape[:2]
        if (w, h) != (target_w, target_h):
            # Single-shot INTER_AREA on all downscales (matching eval _fast_resize_rgb);
            # INTER_CUBIC on upscales (matching eval LANCZOS/CUBIC parity).
            interp = (
                _cv2.INTER_AREA
                if (target_w < w or target_h < h)
                else _cv2.INTER_CUBIC
            )
            arr = _cv2.resize(arr, (target_w, target_h), interpolation=interp)
        if is_gray:
            arr = _cv2.cvtColor(arr, _cv2.COLOR_GRAY2RGB)
        elif not arr.flags.writeable:
            arr = arr.copy()
        return arr
    rgb = _open_rgb_white_bg(raw)
    if rgb.size != (target_w, target_h):
        pil_resamp = (
            Image.Resampling.LANCZOS
            if (target_w > orig_w or target_h > orig_h)
            else Image.Resampling.BOX
        )
        rgb = rgb.resize((target_w, target_h), pil_resamp)
    return np.array(rgb, dtype=np.uint8, copy=True)


def _load_and_resize_fullpage_array(
    img_path: Path,
    fullpage_max_dim: int = 768,
    min_max_dim: int = 1280,
) -> np.ndarray:
    with Image.open(img_path) as raw:
        orig_w, orig_h = raw.size
        max_side = max(orig_w, orig_h, 1)
        if (
            int(min_max_dim) > 0
            and int(fullpage_max_dim) >= int(min_max_dim)
            and max_side < int(min_max_dim)
        ):
            target_max = min(int(min_max_dim), int(fullpage_max_dim))
            scale = float(target_max) / float(max_side)
            target_w = _round_mult16(int(round(orig_w * scale)), min_val=16, max_val=int(fullpage_max_dim))
            target_h = _round_mult16(int(round(orig_h * scale)), min_val=16, max_val=int(fullpage_max_dim))
            return _load_and_resize_rgb_array(img_path, target_w, target_h, raw)
        scale = min(1.0, float(fullpage_max_dim) / float(max_side))
        target_w = _round_mult16(orig_w * scale, min_val=16, max_val=fullpage_max_dim)
        target_h = _round_mult16(orig_h * scale, min_val=16, max_val=fullpage_max_dim)
        return _load_and_resize_rgb_array(img_path, target_w, target_h, raw)


def _load_native_rgb_array(img_path: Path) -> np.ndarray:
    """Load ``img_path`` into a writeable uint8 ``(H, W, 3)`` RGB array at native resolution."""
    rgb = _open_rgb_white_bg(img_path)
    arr = np.asarray(rgb, dtype=np.uint8)
    return arr if arr.flags.writeable else arr.copy()


def _resize_gear2_crop_to_budget(
    arr: np.ndarray,
    target_dim: int,
    *,
    sp_px: Optional[float] = None,
    sp_conf: float = 0.0,
    target_sp: float = 14.5,
    max_aspect_w_mult: float = 2.4,
) -> np.ndarray:
    """Resize a Gear-2 Mode-A/Mode-B crop to fit ``target_dim * target_dim`` area budget.

    Preserves native ``12..16 px/sp`` acuity whenever the crop already fits inside
    ``target_dim * target_dim`` area and ``(max_w, max_h)`` bounds, downscales to
    ``target_sp`` or the area cap when larger, and keeps exact mult-16 dimensions.
    """
    arr_u8 = np.asarray(arr, dtype=np.uint8)
    orig_h, orig_w = arr_u8.shape[:2]
    eff_dim = max(16, int(target_dim))
    area_budget = eff_dim * eff_dim
    max_w = _round_mult16(
        min(4096, max(eff_dim, int(round(float(eff_dim) * float(max_aspect_w_mult))))),
        min_val=16,
    )
    max_h = _round_mult16(eff_dim, min_val=16)

    area_scale = math.sqrt(float(area_budget) / float(max(1, orig_w * orig_h)))
    w_scale = float(max_w) / float(max(1, orig_w))
    h_scale = float(max_h) / float(max(1, orig_h))

    if (
        sp_px is not None
        and float(sp_conf) >= 0.25
        and math.isfinite(float(sp_px))
        and float(sp_px) > 1.0
    ):
        sp_f = float(sp_px)
        desired_scale = (float(target_sp) / sp_f) if (sp_f > 16.0 or sp_f < 12.0) else 1.0
    else:
        desired_scale = 1.0

    scale = min(desired_scale, area_scale, w_scale, h_scale)
    raw_w = float(orig_w) * scale
    raw_h = float(orig_h) * scale
    target_w = _round_mult16(raw_w, min_val=16, max_val=max_w)
    target_h = _round_mult16(raw_h, min_val=16, max_val=max_h)

    while target_w * target_h > area_budget and (target_w > 16 or target_h > 16):
        err_w = target_w - raw_w
        err_h = target_h - raw_h
        if target_w > 16 and (target_h <= 16 or err_w > err_h or (err_w == err_h and target_w >= target_h)):
            target_w -= 16
        elif target_h > 16:
            target_h -= 16

    if (orig_w, orig_h) == (target_w, target_h):
        return arr_u8 if arr_u8.flags.writeable else arr_u8.copy()
    if _cv2 is not None:
        interp = (
            _cv2.INTER_AREA
            if (target_w < orig_w or target_h < orig_h)
            else _cv2.INTER_CUBIC
        )
        return _cv2.resize(arr_u8, (target_w, target_h), interpolation=interp)
    pil_im = Image.fromarray(arr_u8, mode="RGB")
    pil_resamp = (
        Image.Resampling.LANCZOS
        if (target_w > orig_w or target_h > orig_h)
        else Image.Resampling.BOX
    )
    return np.array(pil_im.resize((target_w, target_h), pil_resamp), dtype=np.uint8, copy=True)


def _resize_fullpage_rgb_array(
    arr: np.ndarray,
    fullpage_max_dim: int = 768,
    min_max_dim: int = 1280,
) -> np.ndarray:
    """Resize an in-memory uint8 RGB ``(H, W, 3)`` array with exact fullpage mult-16 parity."""
    arr_u8 = np.asarray(arr, dtype=np.uint8)
    orig_h, orig_w = arr_u8.shape[:2]
    max_side = max(orig_w, orig_h, 1)
    if (
        int(min_max_dim) > 0
        and int(fullpage_max_dim) >= int(min_max_dim)
        and max_side < int(min_max_dim)
    ):
        target_max = min(int(min_max_dim), int(fullpage_max_dim))
        scale = float(target_max) / float(max_side)
        target_w = _round_mult16(int(round(orig_w * scale)), min_val=16, max_val=int(fullpage_max_dim))
        target_h = _round_mult16(int(round(orig_h * scale)), min_val=16, max_val=int(fullpage_max_dim))
    else:
        scale = min(1.0, float(fullpage_max_dim) / float(max_side))
        target_w = _round_mult16(orig_w * scale, min_val=16, max_val=fullpage_max_dim)
        target_h = _round_mult16(orig_h * scale, min_val=16, max_val=fullpage_max_dim)
    if (orig_w, orig_h) == (target_w, target_h):
        return arr_u8 if arr_u8.flags.writeable else arr_u8.copy()
    if _cv2 is not None:
        interp = (
            _cv2.INTER_AREA
            if (target_w < orig_w or target_h < orig_h)
            else _cv2.INTER_CUBIC
        )
        return _cv2.resize(arr_u8, (target_w, target_h), interpolation=interp)
    pil_im = Image.fromarray(arr_u8, mode="RGB")
    pil_resamp = (
        Image.Resampling.LANCZOS
        if (target_w > orig_w or target_h > orig_h)
        else Image.Resampling.BOX
    )
    return np.array(pil_im.resize((target_w, target_h), pil_resamp), dtype=np.uint8, copy=True)


def _load_and_resize_strip_array(
    img_path: Path, strip_height: int = 192, max_strip_width: int = 1024
) -> np.ndarray:
    with Image.open(img_path) as raw:
        orig_w, orig_h = raw.size
        target_h = _round_mult16(strip_height, min_val=16)
        scale = target_h / max(1, orig_h)
        target_w = _round_mult16(orig_w * scale, min_val=16, max_val=max_strip_width)
        return _load_and_resize_rgb_array(img_path, target_w, target_h, raw)


def _hwc_u8_to_chw_tensor(arr: np.ndarray, return_uint8: bool) -> torch.Tensor:
    if return_uint8 and _cv2 is not None and arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8:
        h, w, _ = arr.shape
        out = torch.empty((3, h, w), dtype=torch.uint8)
        out_np = out.numpy()
        _cv2.split(np.ascontiguousarray(arr), (out_np[0], out_np[1], out_np[2]))
        return out
    t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
    if return_uint8:
        return t.contiguous()
    return t.to(torch.float32).mul_(1.0 / 255.0)


def _pil_to_chw_tensor(img: Image.Image) -> torch.Tensor:
    rgb = _open_rgb_white_bg(img)
    arr = np.array(rgb, dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1).to(torch.float32).mul_(1.0 / 255.0)


def _pil_to_chw_uint8(img: Image.Image) -> torch.Tensor:
    rgb = _open_rgb_white_bg(img)
    arr = np.array(rgb, dtype=np.uint8, copy=True)
    return torch.from_numpy(arr).permute(2, 0, 1)


_SEQ_CACHE_DTYPE = np.int16 if VOCAB_SIZE <= 32767 else np.int32


def _images_to_device_float(
    images: torch.Tensor,
    device: torch.device,
    non_blocking: bool = True,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    src = images
    if (
        device.type == "cuda"
        and src.device.type == "cpu"
        and src.dtype == torch.uint8
        and (not src.is_pinned())
        and threading.current_thread() is threading.main_thread()
    ):
        # Use PyTorch's CachingHostAllocator (event-tracked, race-free across
        # consecutive non_blocking H2D copies) instead of manual buffer reuse.
        try:
            src = src.pin_memory()
        except Exception:
            pass
    t = src.to(device, non_blocking=non_blocking)
    target_dtype = dtype if dtype is not None else torch.float32
    if t.dtype == torch.uint8:
        return t.to(dtype=target_dtype).div_(255.0)
    if dtype is not None and t.dtype != dtype:
        return t.to(dtype=dtype)
    return t


_CAP_TRUNC_LOCK = threading.Lock()
_CAP_TRUNCATED_COUNT: int = 0
_CAP_EOS_TRUNCATED_COUNT: int = 0


def get_cap_truncation_stats() -> Dict[str, int]:
    """Return cumulative sequence truncation counts recorded by ``_cap_token_ids``."""
    with _CAP_TRUNC_LOCK:
        return {
            "cap_truncated_count": int(_CAP_TRUNCATED_COUNT),
            "eos_truncated_count": int(_CAP_EOS_TRUNCATED_COUNT),
        }


def reset_cap_truncation_stats() -> None:
    """Reset module-level sequence truncation counters (for tests & per-run telemetry)."""
    global _CAP_TRUNCATED_COUNT, _CAP_EOS_TRUNCATED_COUNT
    with _CAP_TRUNC_LOCK:
        _CAP_TRUNCATED_COUNT = 0
        _CAP_EOS_TRUNCATED_COUNT = 0


def _cap_token_ids(ids: List[int], max_seq_len: int) -> List[int]:
    """Cap token ID sequence to ``max_seq_len`` without fabricating premature ``EOS_ID``.

    - If ``len(ids) <= max_seq_len``: returns ``ids`` unchanged.
    - If ``len(ids) == max_seq_len + 1`` and ``ids[-1] == EOS_ID``: preserves the
      trailing ``EOS_ID`` intact (since decoder input ``tgt_in = seq[:-1]`` still has
      length ``max_seq_len`` and never overflows) rather than silently dropping EOS.
    - Otherwise (genuine content truncation): slices ``ids[:max(2, max_seq_len)]``
      without appending a fake ``EOS_ID`` (which would teach premature stopping on
      incomplete pages) and increments ``cap_truncated_count`` / ``eos_truncated_count``
      telemetry counters so any over-length truncation is immediately observable.
    """
    global _CAP_TRUNCATED_COUNT, _CAP_EOS_TRUNCATED_COUNT
    cap = max(2, int(max_seq_len))
    n = len(ids)
    if n <= cap:
        return ids
    if n == cap + 1 and int(ids[-1]) == int(EOS_ID):
        return ids
    eos_dropped = int(ids[-1]) == int(EOS_ID)
    with _CAP_TRUNC_LOCK:
        _CAP_TRUNCATED_COUNT += 1
        if eos_dropped:
            _CAP_EOS_TRUNCATED_COUNT += 1
    return ids[:cap]


_PRE_DEGRADED_RE = re.compile(r"(?:degraded|photo|_d\d+)", re.IGNORECASE)
_PRE_DEGRADED_DIR_RE = re.compile(r"(?:photo[-_]?degrade|degraded\d*)", re.IGNORECASE)


def _is_pre_degraded_path(path: Any) -> bool:
    """Return True if path indicates an already photo-degraded image.

    Matches ``_PRE_DEGRADED_RE`` against the **filename** (so parent directory
    experiment tags like ``exp_d2_hwsim_v098`` / ``exp_d3_hwsim_v0104`` do NOT
    falsely bypass online augmentation), while still catching explicit
    photo-degradation directories (``photo_degrade*``, ``degraded*``).
    """
    norm = str(path).replace("\\", "/")
    slash = norm.rfind("/")
    if slash >= 0:
        parent, name = norm[:slash], norm[slash + 1 :]
    else:
        parent, name = "", norm
    if _PRE_DEGRADED_RE.search(name):
        return True
    if parent and _PRE_DEGRADED_DIR_RE.search(parent):
        return True
    return False


def _maybe_canonicalize_voices(tokens: List[str], enabled: bool) -> List[str]:
    """Optionally canonicalize multi-voice measure ordering via ``grammar.canonicalize_measure_voices``."""
    if enabled and grammar is not None and hasattr(grammar, "canonicalize_measure_voices"):
        return grammar.canonicalize_measure_voices(tokens)
    return tokens


def _maybe_canonicalize_bekern(tokens: List[str], enabled: bool) -> List[str]:
    """Optionally apply full deterministic ``bekern_canon.canonicalize_bekern`` normalization."""
    if enabled and bekern_canon is not None and hasattr(bekern_canon, "canonicalize_bekern"):
        return list(bekern_canon.canonicalize_bekern(tokens))
    return tokens


_NEG_CONTROL_MARKERS: Tuple[str, ...] = ("neg_control", "neg-control", "negative_control")


def _bekern_entry_starts_with_schema_full(entry: Any) -> bool:
    """Fast check whether a bekern file path or inline string begins with ``<schema:full>``."""
    if isinstance(entry, Path):
        try:
            with entry.open("rb") as fh:
                head = fh.read(64).decode("utf-8", errors="replace").lstrip()
            return head.startswith("<schema:full>")
        except Exception:
            return False
    if isinstance(entry, str):
        s = entry.strip()
        if not s:
            return False
        if s.startswith("<schema:full>"):
            return True
        if os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    head = fh.read(64).decode("utf-8", errors="replace").lstrip()
                return head.startswith("<schema:full>")
            except Exception:
                return False
    return False


def _is_neg_control_fullpage_entry(img_path: Any, domain: str) -> bool:
    dom = str(domain or "").strip().lower()
    p_str = str(img_path).replace("\\", "/").lower()
    return dom in _NEG_CONTROL_MARKERS or any(
        tok in p_str or tok in dom for tok in _NEG_CONTROL_MARKERS
    )


_TAIL_BUCKET_TO_JIT_SUBQUEUE: Dict[str, str] = {
    "orchestral_8plus": "printed_orch_8plus",
    "printed_tails_perc_tab": "printed_perc_tab",
    "synth_hw_8plus": "hw_sim_8plus",
}


def _detect_specialized_tail_bucket(
    img_path: Any,
    domain: str,
    entry_meta: Optional[Dict[str, Any]] = None,
    bekern_paths: Sequence[Any] = (),
) -> Optional[str]:
    """Detect whether a disk row belongs to a specialized tail bucket that must NEVER be diluted by generic JIT."""
    dom = str(domain or "").strip().lower()
    p_str = str(img_path).replace("\\", "/").lower()
    meta = entry_meta if isinstance(entry_meta, dict) else {}
    bucket_meta = str(meta.get("bucket") or meta.get("stratified_bucket") or "").strip().lower()
    tier_meta = str(meta.get("tier") or "").strip().lower()
    try:
        n_staves_meta = int(meta.get("n_staves") or meta.get("n_parts") or 0)
    except Exception:
        n_staves_meta = 0
    is_hw_row = (dom in _ALL_HW_DOMAINS) or (dom == "synth_hw_8plus")

    if not is_hw_row:
        if (
            dom in ("printed_tails", "printed_tails_perc_tab")
            or bucket_meta in ("printed_tails", "printed_tails_perc_tab")
            or bool(meta.get("has_perc_tab", False))
            or "iter24_printed_tails" in p_str
            or "printed_tails" in p_str
            or "cutaway" in p_str
        ):
            return "printed_tails_perc_tab"
        if (
            dom == "orchestral_8plus"
            or bucket_meta == "orchestral_8plus"
            or tier_meta == "t6_large_band_orch"
            or n_staves_meta >= 8
            or "iter24_orchestral_boost" in p_str
            or "orchestral_8plus" in p_str
        ):
            return "orchestral_8plus"
    else:
        if (
            dom == "synth_hw_8plus"
            or bucket_meta == "synth_hw_8plus"
            or tier_meta == "t6_large_band_orch"
            or n_staves_meta >= 8
            or "synth_hw_8plus" in p_str
            or "t6_large_band_orch" in p_str
        ):
            return "synth_hw_8plus"

    # Lightweight header peek on bekern[0] for rows whose domain is generic 'printed' / 'hw_sim'
    if dom in ("printed", "hw_sim") and bekern_paths:
        first_bp = bekern_paths[0]
        if first_bp:
            try:
                p_bp = Path(first_bp)
                if p_bp.is_file():
                    with p_bp.open("r", encoding="utf-8", errors="ignore") as f:
                        head = f.read(8192)
                    head_lo = head.lower()
                    if not is_hw_row and any(
                        tok in head_lo for tok in ("clef-p-", "clef-t-", "clef-perc", "clef-tab", "fret-")
                    ):
                        return "printed_tails_perc_tab"
                    n_sd = head.count("<staff-def>")
                    first_sys = head.split("<sys>")[1] if "<sys>" in head else head
                    if max(n_sd, first_sys.count("<staff>")) >= 8:
                        return "synth_hw_8plus" if is_hw_row else "orchestral_8plus"
            except Exception:
                pass
    return None


def filter_require_bekern_full_pairs(
    pairs: Sequence[Any],
    *,
    domains: Optional[Sequence[str]] = None,
    log_prefix: str = "[UniOMR data]",
) -> Tuple[List[Any], Optional[List[str]], Dict[str, int]]:
    """Drop non-``neg_control`` full-page rows lacking ``<schema:full>`` on ``bekerns[0]`` or ``bekern_version=='full'``.

    Returns ``(kept_pairs, kept_domains, dropped_counts_by_source)`` and logs exact dropped counts by source.
    """
    kept: List[Any] = []
    kept_domains: Optional[List[str]] = [] if domains is not None else None
    dropped_by_source: Dict[str, int] = {}

    for idx, entry in enumerate(pairs):
        if isinstance(entry, dict):
            img_path = entry["image"]
            bekern_paths = entry.get("bekerns", ())
            if "domain" in entry and entry["domain"] is not None:
                domain = str(entry["domain"]).strip().lower()
            elif domains is not None:
                domain = str(domains[idx]).strip().lower()
            else:
                domain = ""
            bekern_version = str(entry.get("bekern_version", "v2a")).strip().lower()
            src_label = str(entry.get("source_id") or "").strip()
        else:
            img_path, bekern_paths = entry[0], entry[1]
            if len(entry) > 2:
                domain = str(entry[2]).strip().lower()
            elif domains is not None:
                domain = str(domains[idx]).strip().lower()
            else:
                domain = ""
            bekern_version = str(entry[3]).strip().lower() if len(entry) > 3 else "v2a"
            src_label = ""

        if not src_label:
            src_label = f"{domain or 'unknown'}:{Path(img_path).parent.name}"

        if not bekern_paths and _is_neg_control_fullpage_entry(img_path, domain):
            kept.append(entry)
            if kept_domains is not None and domains is not None:
                kept_domains.append(str(domains[idx]).strip().lower())
            continue

        is_full_ver = bekern_version in ("full", "bekern-full")
        has_s0_full = bool(bekern_paths) and _bekern_entry_starts_with_schema_full(bekern_paths[0])
        if is_full_ver and has_s0_full:
            kept.append(entry)
            if kept_domains is not None and domains is not None:
                kept_domains.append(str(domains[idx]).strip().lower())
        else:
            dropped_by_source[src_label] = dropped_by_source.get(src_label, 0) + 1

    total_dropped = sum(dropped_by_source.values())
    if total_dropped > 0:
        print(
            f"[WARN] {log_prefix} --require-bekern-full-gt dropped {total_dropped} pre-bekern-full rows "
            f"({len(kept)} kept); dropped_by_source={dropped_by_source}",
            flush=True,
        )
    return kept, kept_domains, dropped_by_source


class UniStripDataset(Dataset):
    """Real single-staff strip dataset ``(png, *-bekern.txt)``."""

    def __init__(
        self,
        pairs: Sequence[Tuple[Path, Path]],
        strip_height: int = 192,
        max_strip_width: int = 1024,
        max_seq_len: int = 1024,
        augment: bool = False,
        aug_prob: float = 0.75,
        kind: str = "strip",
        return_uint8: bool = False,
        is_hw: Optional[bool] = None,
        rism_style_pool: Optional[RismStylePool] = None,
        rism_fda_prob: float = 0.0,
        rism_adain_prob: float = 0.0,
        rism_fda_beta: float = 0.02,
        canonicalize_voices: bool = True,
        canonicalize_strips: bool = False,
        bekern_version: str = "v1",
        aug_curriculum_ramp: bool = False,
        require_bekern_full_gt: bool = False,
    ) -> None:
        self.bekern_version = str(bekern_version).strip().lower()
        self.require_bekern_full_gt = bool(require_bekern_full_gt)
        self.dropped_non_bekern_full_counts: Dict[str, int] = {}
        raw_pairs = list(pairs)
        if self.require_bekern_full_gt:
            kept_strips: List[Tuple[Path, Path]] = []
            dropped_src: Dict[str, int] = {}
            is_full_ver = self.bekern_version in ("full", "bekern-full")
            for img_p, bek_p in raw_pairs:
                if is_full_ver and _bekern_entry_starts_with_schema_full(bek_p):
                    kept_strips.append((img_p, bek_p))
                else:
                    src_k = f"{kind}:{Path(img_p).parent.name}"
                    dropped_src[src_k] = dropped_src.get(src_k, 0) + 1
            self.pairs = kept_strips
            self.dropped_non_bekern_full_counts = dropped_src
            if dropped_src:
                print(
                    f"[WARN] [UniStripDataset:{kind}] --require-bekern-full-gt dropped "
                    f"{sum(dropped_src.values())} pre-bekern-full strips ({len(kept_strips)} kept); "
                    f"dropped_by_source={dropped_src}",
                    flush=True,
                )
        else:
            self.pairs = raw_pairs
        self.strip_height = int(strip_height)
        self.max_strip_width = int(max_strip_width)
        self.max_seq_len = int(max_seq_len)
        self.augment = bool(augment)
        self.aug_prob = float(max(0.0, min(1.0, aug_prob)))
        self._base_aug_prob = self.aug_prob
        self.aug_curriculum_ramp = bool(aug_curriculum_ramp)
        self._aug_step_frac_shared: Optional[torch.Tensor] = (
            torch.tensor([0.0], dtype=torch.float32).share_memory_()
            if self.aug_curriculum_ramp
            else None
        )
        self._aug_severity: Optional[float] = 0.0 if self.aug_curriculum_ramp else None
        self.kind = str(kind)
        self.return_uint8 = bool(return_uint8)
        self.is_hw = bool(is_hw) if is_hw is not None else (self.kind == "hw_strip")
        self.rism_style_pool = rism_style_pool
        self.rism_fda_prob = float(max(0.0, min(1.0, rism_fda_prob)))
        self.rism_adain_prob = float(max(0.0, min(1.0, rism_adain_prob)))
        self.rism_fda_beta = float(rism_fda_beta)
        self.canonicalize_voices = bool(canonicalize_voices)
        self.canonicalize_strips = bool(canonicalize_strips)
        self.bekern_version = str(bekern_version).strip().lower()
        self._seq_cache: Dict[int, np.ndarray] = {}
        self._sample_id_cache: Dict[int, str] = {}

    def set_aug_curriculum_step(self, step_frac: float) -> Dict[str, float]:
        """Update VARIANCE.md §4.4 Stage-1 strip curriculum state (thread & worker safe)."""
        st = compute_aug_curriculum_state(step_frac, self._base_aug_prob, stage="strip")
        if self._aug_step_frac_shared is not None:
            self._aug_step_frac_shared[0] = float(st["step_frac"])
        if self.aug_curriculum_ramp:
            self.aug_prob = float(st["aug_prob"])
            self._aug_severity = float(st["severity"])
        return st

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample_idx = int(idx)
        img_path, bekern_path = self.pairs[sample_idx]
        arr = _load_and_resize_strip_array(img_path, self.strip_height, self.max_strip_width)
        if self.aug_curriculum_ramp and self._aug_step_frac_shared is not None:
            cur_st = compute_aug_curriculum_state(
                float(self._aug_step_frac_shared[0].item()),
                self._base_aug_prob,
                stage="strip",
            )
            eff_aug_prob = float(cur_st["aug_prob"])
            eff_aug_sev: Optional[float] = float(cur_st["severity"])
        else:
            eff_aug_prob = self.aug_prob
            eff_aug_sev = None
        if self.augment and eff_aug_prob > 0.0:
            if (not _is_pre_degraded_path(img_path)) and random.random() < eff_aug_prob:
                p_low = str(img_path).lower()
                use_pool = None if ("real_hw" in p_low or "real-hw" in p_low or "debussy" in p_low) else self.rism_style_pool
                arr = apply_online_augment(
                    arr,
                    is_hw=self.is_hw,
                    hw_archival_prob=0.0,
                    is_strip=True,
                    rism_style_pool=use_pool,
                    rism_fda_prob=self.rism_fda_prob,
                    rism_adain_prob=self.rism_adain_prob,
                    rism_fda_beta=self.rism_fda_beta,
                    aug_severity=eff_aug_sev,
                )  # type: ignore[assignment]
            elif random.random() < 0.25:
                arr = apply_clean_scale_jitter(arr)  # type: ignore[assignment]
        img_t = _hwc_u8_to_chw_tensor(arr, self.return_uint8)

        cached_seq = self._seq_cache.get(sample_idx)
        if cached_seq is None:
            raw_toks = data.load_bekern(bekern_path)
            if self.canonicalize_strips:
                toks = _maybe_canonicalize_bekern(raw_toks, enabled=True)
            else:
                toks = _maybe_canonicalize_voices(raw_toks, self.canonicalize_voices)
            ids = _cap_token_ids([BOS_ID] + data.encode(toks) + [EOS_ID], self.max_seq_len)
            cached_seq = np.asarray(ids, dtype=_SEQ_CACHE_DTYPE)
            self._seq_cache[sample_idx] = cached_seq
        sample_id = self._sample_id_cache.get(sample_idx)
        if sample_id is None:
            sample_id = make_sample_id(img_path)
            self._sample_id_cache[sample_idx] = sample_id
        return {
            "image": img_t,
            "seq": torch.from_numpy(cached_seq).to(torch.long),
            "sample_id": sample_id,
            "kind": self.kind,
            "domain": "hw" if self.is_hw else "printed",
            "bekern_version": self.bekern_version,
        }


def make_sample_id(img_path: Union[str, Path]) -> str:
    """Return a deterministic collision-free sample ID preserving stem readability.

    Uses ``f"{path.stem}_{blake2b(resolved_path, digest_size=8)}"`` so identically
    named files in different directories (e.g. ``page_001.png``) never collide in
    ``TopKTeacherCache``, while preserving HW stem markers for ``_is_hw_sample_id``.
    """
    p = Path(img_path)
    try:
        norm = str(p.resolve())
    except Exception:
        norm = str(p)
    h8 = hashlib.blake2b(norm.encode("utf-8"), digest_size=8).hexdigest()
    return f"{p.stem}_{h8}"


def _sample_weighted_fullpage_dim(
    base_dim: int,
    rng: Optional[random.Random] = None,
    fixed_hw_buckets: bool = False,
) -> int:
    """Weighted realistic multi-scale max_dim (multiple of 16):
    20% (1024..1152px), 30% (1280..1408px), 50% (1536px), capped by base_dim.
    When ``fixed_hw_buckets=True``, drops 1088/1344 so sampled max_dims match
    canonical ``FIXED_HW_BUCKETS`` long sides (1024, 1152, 1280, 1408, 1536).
    """
    r = rng if rng is not None else random
    u = r.random()
    if fixed_hw_buckets:
        if u < 0.20:
            choices: Tuple[int, ...] = (1024, 1152)
        elif u < 0.50:
            choices = (1280, 1408)
        else:
            choices = (1536,)
        all_choices: Tuple[int, ...] = (1024, 1152, 1280, 1408, 1536)
    else:
        if u < 0.20:
            choices = (1024, 1088, 1152)
        elif u < 0.50:
            choices = (1280, 1344, 1408)
        else:
            choices = (1536,)
        all_choices = (1024, 1088, 1152, 1280, 1344, 1408, 1536)
    hi = max(16, int(base_dim))
    valid = [c for c in choices if c <= hi]
    if valid:
        return int(r.choice(valid))
    valid_all = [c for c in all_choices if c <= hi]
    if valid_all:
        return int(valid_all[-1]) if u >= 0.50 else int(r.choice(valid_all))
    return _round_mult16(hi, min_val=16)


_JIT_PHOTO_STEM_RE = re.compile(r"(_photo|_degraded|_phone|_deg)(?:_v\d+)?$", re.IGNORECASE)


def _entry_meta_dict(entry: Any) -> Dict[str, Any]:
    """Return the metadata dict attached to a fullpage dataset entry (dict or 6-tuple)."""
    if isinstance(entry, dict):
        return entry
    if isinstance(entry, (tuple, list)) and len(entry) > 5 and isinstance(entry[5], dict):
        return entry[5]
    return {}


def _entry_image_bekerns_domain(
    entry: Any,
    fallback_domain: str = "",
) -> Tuple[Any, Sequence[Any], str]:
    if isinstance(entry, dict):
        img = entry["image"]
        beks = entry.get("bekerns", ())
        dom = str(entry.get("domain") or fallback_domain or "").strip().lower()
    else:
        img = entry[0]
        beks = entry[1] if len(entry) > 1 else ()
        dom = str((entry[2] if len(entry) > 2 and entry[2] is not None else fallback_domain) or "").strip().lower()
    return img, beks, dom


def _entry_is_offline_photo(entry: Any, img_path: Any) -> bool:
    meta = _entry_meta_dict(entry)
    if meta.get("photo_degraded") is True or meta.get("is_photo") is True:
        return True
    if str(meta.get("capture", "") or "").strip().lower() == "photo":
        return True
    if str(meta.get("capture_mode", "") or "").strip().lower().startswith("photo"):
        return True
    return _is_pre_degraded_path(img_path)


def _classify_entry_is_already_aged(entry: Any, img_path: Any, domain: str) -> bool:
    """Classify whether a fullpage entry already has real or baked-in paper aging.

    - ``False``: clean printed sheets and ``hw_sim``/``synth_hw`` masters with
      ``substrate_mode == "clean_for_degrade"`` -> full ``doc-photo-degrade`` mix.
    - ``True``: real HW archival scans (``real_hw_*``, ``pre_engraved``) and legacy already-aged
      ``hw_sim`` sheets -> ``camera_only`` phone-photo JIT (no double-yellowing/foxing).
    """
    meta = _entry_meta_dict(entry)
    if meta.get("is_already_aged") is not None:
        return bool(meta["is_already_aged"])
    dom = str(domain or "").strip().lower()
    if dom in _ARCHIVAL_PHOTO_AUG_DOMAINS or classify_fullpage_bucket(img_path, dom) == "real_hw":
        return True
    if dom in _SYNTH_HW_DOMAINS or classify_fullpage_bucket(img_path, dom) == "synth_hw":
        sm = meta.get("substrate_mode")
        if sm is None and isinstance(meta.get("hw_meta"), dict):
            sm = meta["hw_meta"].get("substrate_mode")
        return str(sm or "").strip().lower() != "clean_for_degrade"
    return False


def _replace_entry_image(entry: Any, new_img: Path) -> Any:
    """Return a shallow copy of ``entry`` pointing its image path at ``new_img``."""
    if isinstance(entry, dict):
        out = dict(entry)
        out["image"] = new_img
        out["capture"] = "clean"
        if "is_photo" in out:
            out["is_photo"] = False
        if "photo_degraded" in out:
            out["photo_degraded"] = False
        return out
    lst = list(entry)
    lst[0] = new_img
    if len(lst) > 5 and isinstance(lst[5], dict):
        m = dict(lst[5])
        m["capture"] = "clean"
        if "is_photo" in m:
            m["is_photo"] = False
        if "photo_degraded" in m:
            m["photo_degraded"] = False
        lst[5] = m
    return tuple(lst)


def dedup_offline_photo_pairs(
    pairs: Sequence[Any],
    domains: Optional[Sequence[str]] = None,
    *,
    check_disk: bool = True,
) -> Tuple[List[Any], Optional[List[str]], Dict[str, int]]:
    """Collapse offline ``*_photo.jpg`` duplicate rows back to unique clean/source sheets in memory.

    - Leaves ``neg_control`` rows untouched.
    - When a sheet has both clean and offline-photo rows (matched by ``bekern_sha256``,
      ``bekerns``, ``clean_image``, or stripped stem), drops the offline-photo duplicate(s).
    - When a sheet has ONLY offline-photo row(s) with a valid ``clean_image`` / ``orig_path``,
      reverts the kept row to that clean source path.
    - When a sheet has ONLY orphan offline-photo row(s) with no clean source, keeps 1 row
      (zero data loss).
    """
    groups: Dict[Tuple[Any, ...], List[Tuple[int, Any, Optional[str], bool]]] = {}
    group_order: List[Tuple[Any, ...]] = []
    neg_items: List[Tuple[int, Any, Optional[str]]] = []

    for i, entry in enumerate(pairs):
        fb_dom = domains[i] if domains is not None else ""
        img_p, beks, dom = _entry_image_bekerns_domain(entry, fallback_domain=fb_dom)
        dom_val = domains[i] if domains is not None else None
        if _is_neg_control_fullpage_entry(img_p, dom):
            neg_items.append((i, entry, dom_val))
            continue
        meta = _entry_meta_dict(entry)
        is_ph = _entry_is_offline_photo(entry, img_p)
        bsha = str(meta.get("bekern_sha256", "") or "").strip().lower()
        if bsha:
            key: Tuple[Any, ...] = ("bsha", bsha)
        elif beks:
            key = ("bekerns", tuple(str(b).replace("\\", "/").lower() for b in beks))
        elif meta.get("clean_image"):
            key = ("clean_image", str(meta["clean_image"]).replace("\\", "/").lower())
        else:
            stem = _JIT_PHOTO_STEM_RE.sub("", Path(str(img_p)).stem).lower()
            key = ("stem", dom, stem)
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append((i, entry, dom_val, is_ph))

    kept_indexed: List[Tuple[int, Any, Optional[str]]] = []
    dropped_dups = 0
    reverted_to_clean = 0
    orphan_kept = 0

    for key in group_order:
        items = groups[key]
        cleans = [(i, e, d) for (i, e, d, ph) in items if not ph]
        photos = [(i, e, d) for (i, e, d, ph) in items if ph]
        if cleans:
            kept_indexed.append(cleans[0])
            dropped_dups += len(photos)
            continue
        # Only offline photo row(s) exist for this sheet
        idx0, ent0, dom0 = photos[0]
        clean_src: Optional[Path] = None
        chosen = (idx0, ent0, dom0)
        for cand_i, cand_e, cand_d in photos:
            meta = _entry_meta_dict(cand_e)
            for k in ("clean_image", "orig_path"):
                v = meta.get(k)
                if not v:
                    continue
                cp = Path(str(v))
                if not _is_pre_degraded_path(cp) and (not check_disk or cp.is_file()):
                    clean_src = cp
                    chosen = (cand_i, cand_e, cand_d)
                    break
            if clean_src is not None:
                break
        if clean_src is not None:
            kept_indexed.append((chosen[0], _replace_entry_image(chosen[1], clean_src), chosen[2]))
            reverted_to_clean += 1
        else:
            kept_indexed.append(chosen)
            orphan_kept += 1
        if len(photos) > 1:
            dropped_dups += len(photos) - 1

    kept_indexed.extend(neg_items)
    kept_indexed.sort(key=lambda x: x[0])

    kept_pairs = [e for (_, e, _) in kept_indexed]
    kept_domains = [str(d) for (_, _, d) in kept_indexed] if domains is not None else None
    stats = {
        "rows_before": len(pairs),
        "rows_after": len(kept_pairs),
        "offline_photo_duplicates_dropped": dropped_dups,
        "offline_photo_rows_reverted_to_clean": reverted_to_clean,
        "orphan_offline_photo_rows_kept": orphan_kept,
        "neg_control_rows": len(neg_items),
    }
    return kept_pairs, kept_domains, stats


def compute_effective_jit_render_prob(
    target_prob: float,
    pool: Any,
    bucket: Optional[str] = None,
) -> float:
    """Queue-depth-aware JIT pop probability throttle.

    Scales ``target_prob`` down by ``min(target_prob, qsize / max(1, 0.25 * max_qsize))``
    whenever queue depth drops below 25% of capacity so slow LilyPond/MuseScore renders
    never starve GPU workers. Falls back cleanly to ``target_prob`` if ``pool`` does not
    expose queue-depth introspection.
    """
    p = float(max(0.0, min(1.0, float(target_prob))))
    if p <= 0.0 or pool is None:
        return 0.0
    qsize: Optional[int] = None
    max_qsize: Optional[int] = None
    qdepth_fn = getattr(pool, "queue_depth", None)
    if callable(qdepth_fn):
        try:
            q_val, max_val = qdepth_fn(bucket)
            qsize = int(q_val)
            max_qsize = int(max_val)
        except Exception:
            qsize = None
            max_qsize = None
    if qsize is None:
        qsize_fn = getattr(pool, "qsize", None)
        mq = getattr(pool, "max_queue_size", None)
        if callable(qsize_fn) and mq is not None:
            try:
                qsize = int(qsize_fn())
                max_qsize = int(mq)
            except Exception:
                qsize = None
                max_qsize = None
    if qsize is None or max_qsize is None or max_qsize <= 0:
        return p
    denom = max(1.0, 0.25 * float(max_qsize))
    return float(max(0.0, min(1.0, min(p, float(max(0, qsize)) / denom))))


def estimate_sys_y_norms_np(arr: np.ndarray, n_systems: int) -> List[float]:
    """Fast numpy 1D horizontal ink-profile k-means estimating normalized system y-centroids in (0, 1)."""
    n_sys = int(n_systems)
    if n_sys <= 0:
        return []
    uniform = [(float(k) + 0.5) / float(n_sys) for k in range(n_sys)]
    if arr is None or arr.ndim < 2 or arr.shape[0] < 16 or arr.shape[1] < 16:
        return uniform
    try:
        H = int(arr.shape[0])
        step_y = max(1, H // 128)
        step_x = max(1, int(arr.shape[1]) // 128)
        sub = arr[::step_y, ::step_x]
        if sub.ndim == 3:
            gray = sub.astype(np.float32).mean(axis=2) / 255.0
        else:
            gray = sub.astype(np.float32) / 255.0
        p95 = float(np.percentile(gray, 95))
        p05 = float(np.percentile(gray, 5))
        dyn = p95 - p05
        if dyn <= 1e-3:
            return uniform
        row_p90 = np.percentile(gray, 90, axis=1)
        is_paper = row_p90 >= (p95 - 0.35 * dyn)
        ink = np.maximum(0.0, row_p90[:, None] - gray).mean(axis=1) * is_paper.astype(np.float32)
        if ink.size >= 5:
            kernel = np.ones(5, dtype=np.float32) / 5.0
            ink = np.convolve(ink, kernel, mode="same")
        p_max = float(ink.max())
        if p_max <= 1e-3:
            return uniform
        ink = np.where(ink >= 0.08 * p_max, ink, 0.0).astype(np.float32)
        p_sum = float(ink.sum())
        if p_sum <= 1e-4:
            return uniform
        hp = int(ink.shape[0])
        w = ink / p_sum
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        y_grid = (np.arange(hp, dtype=np.float32) + 0.5) / float(hp)
        q = np.array(uniform, dtype=np.float32)
        init_idx = np.clip(np.searchsorted(cdf, q), 0, hp - 1)
        centroids = (init_idx.astype(np.float32) + 0.5) / float(hp)
        for _ in range(8):
            dist = np.abs(y_grid[:, None] - centroids[None, :])
            assign = np.argmin(dist, axis=1)
            for k in range(n_sys):
                m = assign == k
                ws = float(w[m].sum())
                if ws > 1e-6:
                    centroids[k] = float((w[m] * y_grid[m]).sum() / ws)
        centroids = np.sort(np.clip(centroids, 0.01, 0.99))
        if n_sys >= 2:
            min_gap = float(np.min(np.diff(centroids)))
            if min_gap < 0.30 / float(max(n_sys, 2)):
                return uniform
        return [float(c) for c in centroids]
    except Exception:
        return uniform


def _detect_staff_centers_np(arr: np.ndarray, sp_px: float) -> List[float]:
    """Fast baseline-subtracted 5-line comb staff center detector on an RGB/gray ndarray."""
    if arr is None or arr.ndim < 2 or float(sp_px) <= 1.0:
        return []
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h < max(32, int(round(6.0 * float(sp_px)))) or w < 16:
        return []
    try:
        x0 = int(round(w * 0.08))
        x1 = max(x0 + 1, int(round(w * 0.92)))
        sub = arr[:, x0:x1]
        if sub.ndim == 3:
            gray = sub.astype(np.float32).mean(axis=2)
        else:
            gray = sub.astype(np.float32)
        proj = gray.mean(axis=1)
        # Subtract local vertical paper baseline so uneven lighting/shadows never hide staves
        win = max(11, int(round(2.5 * float(sp_px))) | 1)
        if win >= h:
            win = max(3, (h // 2) | 1)
        pad = win // 2
        padded = np.pad(proj, (pad, pad), mode="edge")
        csum = np.empty(padded.shape[0] + 1, dtype=np.float32)
        csum[0] = 0.0
        np.cumsum(padded, out=csum[1:])
        local_bg = (csum[win:] - csum[:-win]) * (1.0 / float(win))
        hp = np.maximum(0.0, local_bg - proj)

        r2 = int(round(2.0 * float(sp_px)))
        r1 = int(round(1.0 * float(sp_px)))
        if r2 <= 0 or h <= 2 * r2 + 1:
            return []
        ys = np.arange(r2, h - r2)
        comb = (
            hp[ys - r2]
            + hp[ys - r1]
            + hp[ys]
            + hp[ys + r1]
            + hp[ys + r2]
        ) * 0.2
        c_max = float(comb.max())
        if c_max <= 1.0:
            return []
        thr = max(0.15 * c_max, float(np.mean(comb) + 0.75 * np.std(comb)))
        min_sep = max(int(round(4.5 * float(sp_px))), 8)
        peaks: List[float] = []
        order = np.argsort(comb)[::-1]
        for idx in order:
            val = float(comb[idx])
            if val < thr:
                break
            y_pos = float(ys[idx])
            if all(abs(y_pos - p) >= min_sep for p in peaks):
                peaks.append(y_pos)
        peaks.sort()
        return peaks
    except Exception:
        return []


def _round_crop_rows_mult16(
    r0: int,
    r1: int,
    min_bound: int,
    max_bound: int,
    H: int,
) -> Tuple[int, int]:
    """Round ``[r0, r1)`` height to a multiple of 16 while respecting bounds."""
    lo_b = max(0, int(min_bound))
    hi_b = min(int(H), int(max_bound))
    if hi_b - lo_b < 16:
        lo_b, hi_b = 0, int(H)
    span = max(16, hi_b - lo_b)
    max_mult16_h = max(16, (span // 16) * 16)
    raw_h = max(16, r1 - r0)
    target_h = min(max_mult16_h, max(16, ((raw_h + 15) // 16) * 16))
    r0_c = max(lo_b, min(hi_b - target_h, int(r0)))
    r1_c = r0_c + target_h
    if r1_c > hi_b:
        r1_c = hi_b
        r0_c = max(lo_b, r1_c - target_h)
    return int(r0_c), int(r1_c)


def _remap_prose_boxes_y_crop(
    prose_gt_boxes: Optional[List[Dict[str, Any]]],
    y0_exact: float,
    y1_exact: float,
) -> Optional[List[Dict[str, Any]]]:
    """Remap normalized prose bounding boxes from full-page Y into a vertical crop."""
    if prose_gt_boxes is None:
        return None
    span_y = max(1e-6, float(y1_exact) - float(y0_exact))
    remapped: List[Dict[str, Any]] = []
    for bx in prose_gt_boxes:
        if not isinstance(bx, dict):
            continue
        nb = dict(bx)
        if "y0" in nb and "y1" in nb:
            by0, by1 = float(nb["y0"]), float(nb["y1"])
            if by1 <= y0_exact or by0 >= y1_exact:
                continue
            nb["y0"] = max(0.0, min(1.0, (by0 - y0_exact) / span_y))
            nb["y1"] = max(0.0, min(1.0, (by1 - y0_exact) / span_y))
        elif "cy" in nb and "h" in nb:
            bcy, bh = float(nb["cy"]), float(nb["h"])
            if (bcy + 0.5 * bh) <= y0_exact or (bcy - 0.5 * bh) >= y1_exact:
                continue
            nb["cy"] = max(0.0, min(1.0, (bcy - y0_exact) / span_y))
            nb["h"] = max(1e-4, min(1.0, bh / span_y))
        remapped.append(nb)
    return remapped


_GEAR2_SCHEMA_PREFIXES = frozenset(("<schema:v1>", "<schema:v2>", "<schema:v2a>", "<schema:full>"))


def _extract_gear2_sys_parts(
    jit_bekern_text: Optional[str],
    bekern_paths: Sequence[Any],
) -> Tuple[Optional[str], List[str]]:
    """Extract ``(schema_tok, sys_parts)`` from inline JIT text or on-disk bekern paths."""
    schema_tok: Optional[str] = None
    sys_parts: List[str] = []
    if jit_bekern_text is not None:
        txt = jit_bekern_text.strip()
        while True:
            sp = txt.split(None, 1)
            if not sp or sp[0] not in _GEAR2_SCHEMA_PREFIXES:
                break
            if schema_tok is None:
                schema_tok = "<schema:v2a>" if sp[0] == "<schema:v2>" else sp[0]
            txt = sp[1].strip() if len(sp) > 1 else ""
        if txt:
            sys_parts = [s.strip() for s in txt.split(SYS_TOKEN) if s.strip()]
        return schema_tok, sys_parts

    for bp in bekern_paths:
        pt = Path(bp).read_text(encoding="utf-8").strip()
        if not pt:
            continue
        while True:
            sp = pt.split(None, 1)
            if not sp or sp[0] not in _GEAR2_SCHEMA_PREFIXES:
                break
            if schema_tok is None and not sys_parts:
                schema_tok = "<schema:v2a>" if sp[0] == "<schema:v2>" else sp[0]
            pt = sp[1].strip() if len(sp) > 1 else ""
        if pt:
            for sub in pt.split(SYS_TOKEN):
                sub_s = sub.strip()
                if sub_s:
                    sys_parts.append(sub_s)
    return schema_tok, sys_parts


def _check_gear2_mode_a_eligibility(
    sys_parts: Sequence[str],
    *,
    schema_tok: Optional[str] = None,
) -> List[Tuple[int, int]]:
    """Return ``[(sys_idx, n_staves), ...]`` for 1-2 system pages eligible for Mode-A slicing."""
    if not (1 <= len(sys_parts) <= 2):
        return []
    try:
        import band_tiler  # type: ignore

        full_body = f" {SYS_TOKEN} ".join(sys_parts)
        full_str = f"{schema_tok} {full_body}".strip() if schema_tok else full_body
        toks = band_tiler._clean_band_tokens(full_str)
        if not toks:
            return []
        _, body = band_tiler._split_stream_wrappers(toks)
        systems: List[List[str]] = []
        cur: List[str] = []
        for t in body:
            if t == SYS_TOKEN:
                systems.append(cur)
                cur = []
            else:
                cur.append(t)
        if cur:
            systems.append(cur)
        if len(systems) != len(sys_parts):
            return []
        eligible: List[Tuple[int, int]] = []
        for s_idx, s_toks in enumerate(systems):
            hdr_blocks, sys_body, _ = band_tiler._split_system_header_and_body(s_toks)
            n_st = len(hdr_blocks)
            if n_st < 8 or "<brest>" in sys_body:
                continue
            measures = band_tiler._split_body_into_measures(sys_body)
            if not measures or any(len(staves) != n_st for staves, _ in measures):
                continue
            eligible.append((s_idx, n_st))
        return eligible
    except Exception:
        return []


def apply_gear2_system_crop(
    arr: np.ndarray,
    sys_parts: Sequence[str],
    *,
    sys_y_norms: Optional[Sequence[float]] = None,
    rng: Optional[Any] = None,
    prose_gt_boxes: Optional[List[Dict[str, Any]]] = None,
    pad_frac: float = 0.02,
    schema_tok: Optional[str] = None,
    target_dim: Optional[int] = None,
    staff_centers_y: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, List[str], Tuple[float, float], Tuple[int, int], Tuple[int, int], Optional[List[Dict[str, Any]]]]:
    """Crop a Gear-2 ``scale_id=1`` band at native acuity for Two-Gear co-training.

    Supports both:
      - **Mode-B** (``n_sys >= 3``): crops ``1..2`` contiguous whole systems.
      - **Mode-A** (``n_sys <= 2`` and ``n_staves >= 8``): vertically slices a
        contiguous ``6..10``-staff band via ``band_tiler.slice_gt_for_band`` at
        native ``>= 12 px/sp`` acuity (within ``target_dim * target_dim`` area budget).

    Safely falls back to the unmodified input page if GT is incompatible or
    vertical slicing fails.

    Returns ``(cropped_arr, sliced_sys_parts, (y0_norm, y1_norm), (s_start, s_end), (r0, r1), remapped_prose_boxes)``.
    """
    n_sys = len(sys_parts)
    if n_sys <= 0 or arr is None or arr.ndim < 2 or int(arr.shape[0]) < 32 or int(arr.shape[1]) < 16:
        H = int(arr.shape[0]) if (arr is not None and arr.ndim >= 2) else 0
        return arr, list(sys_parts), (0.0, 1.0), (0, n_sys), (0, H), prose_gt_boxes

    H = int(arr.shape[0])
    r = rng if rng is not None else random

    # --- Mode-A: 1-2 systems with >= 8 staves (orchestral / band vertical staff-group slice) ---
    if n_sys <= 2:
        eligible = _check_gear2_mode_a_eligibility(sys_parts, schema_tok=schema_tok)
        if not eligible:
            return arr, list(sys_parts), (0.0, 1.0), (0, n_sys), (0, H), prose_gt_boxes
        try:
            import band_tiler  # type: ignore
            import staff_space_norm  # type: ignore

            full_body = f" {SYS_TOKEN} ".join(sys_parts)
            eff_schema = schema_tok or "<schema:full>"
            full_bekern_str = f"{eff_schema} {full_body}".strip()

            toks = band_tiler._clean_band_tokens(full_bekern_str)
            _, body = band_tiler._split_stream_wrappers(toks)
            parsed_systems: List[List[str]] = []
            cur_s: List[str] = []
            for t in body:
                if t == SYS_TOKEN:
                    parsed_systems.append(cur_s)
                    cur_s = []
                else:
                    cur_s.append(t)
            if cur_s:
                parsed_systems.append(cur_s)

            sys_idx, n_staves = eligible[int(r.randrange(len(eligible)))]
            per_sys_staves = [
                len(band_tiler._split_system_header_and_body(ps)[0])
                for ps in parsed_systems
            ]
            total_staves_page = sum(per_sys_staves)

            sp_px, sp_conf = staff_space_norm.estimate_staff_space_px(arr, min_notation_ink=0.0)

            # Determine system pixel bounds [sys_y0, sys_y1)
            if n_sys == 1:
                sys_y0, sys_y1 = 0, H
            else:
                sys_centers_norm: Optional[List[float]] = None
                if sys_y_norms is not None and len(sys_y_norms) == 2:
                    try:
                        cand_sy = [float(v) for v in sys_y_norms]
                        if 0.0 < cand_sy[0] < cand_sy[1] < 1.0:
                            sys_centers_norm = cand_sy
                    except Exception:
                        sys_centers_norm = None
                if sys_centers_norm is None:
                    sys_centers_norm = estimate_sys_y_norms_np(arr, 2)
                split_y = max(16, min(H - 16, int(round(0.5 * (sys_centers_norm[0] + sys_centers_norm[1]) * H))))
                sys_y0, sys_y1 = (0, split_y) if sys_idx == 0 else (split_y, H)

            # Resolve pixel y-centers for the staves in system `sys_idx`
            sys_staff_centers: Optional[List[float]] = None
            if staff_centers_y is not None and len(staff_centers_y) == total_staves_page:
                cand_sc = sorted(float(v) for v in staff_centers_y)
                if all(0.0 <= v < float(H) for v in cand_sc):
                    offset = sum(per_sys_staves[:sys_idx])
                    sys_staff_centers = cand_sc[offset : offset + n_staves]

            if sys_staff_centers is None:
                det_centers = (
                    _detect_staff_centers_np(arr, sp_px)
                    if (sp_conf >= 0.25 and sp_px > 1.0)
                    else []
                )
                if n_sys == 1 and len(det_centers) == n_staves:
                    sys_staff_centers = det_centers
                elif n_sys == 2 and len(det_centers) == total_staves_page:
                    offset = sum(per_sys_staves[:sys_idx])
                    sys_staff_centers = det_centers[offset : offset + n_staves]
                else:
                    in_sys = [c for c in det_centers if float(sys_y0) <= c < float(sys_y1)]
                    if len(in_sys) == n_staves:
                        sys_staff_centers = in_sys
                    elif len(in_sys) >= 2:
                        sys_staff_centers = [
                            float(v) for v in np.linspace(in_sys[0], in_sys[-1], n_staves)
                        ]
                    else:
                        # Ink-span fallback inside [sys_y0, sys_y1)
                        span_h = max(32, sys_y1 - sys_y0)
                        top_f = float(sys_y0) + 0.06 * float(span_h)
                        bot_f = float(sys_y1) - 0.06 * float(span_h)
                        sys_staff_centers = [
                            float(v) for v in np.linspace(top_f, bot_f, n_staves)
                        ]

            diffs = [
                sys_staff_centers[i + 1] - sys_staff_centers[i]
                for i in range(len(sys_staff_centers) - 1)
                if sys_staff_centers[i + 1] > sys_staff_centers[i]
            ]
            staff_pitch = (
                float(np.median(diffs))
                if diffs
                else float(max(32.0, (sys_staff_centers[-1] - sys_staff_centers[0]) / max(1, n_staves - 1)))
            )
            eff_sp = (
                float(sp_px)
                if (sp_conf >= 0.25 and math.isfinite(float(sp_px)) and float(sp_px) > 1.0)
                else max(4.0, staff_pitch / 8.5)
            )
            margin_px = max(int(round(0.65 * staff_pitch)), int(round(4.5 * eff_sp)))

            min_k = 6
            max_k = min(10, (n_staves - 1) if n_sys == 1 else n_staves)
            if max_k < min_k:
                return arr, list(sys_parts), (0.0, 1.0), (0, n_sys), (0, H), prose_gt_boxes

            cand_ks = list(range(min_k, max_k + 1))
            if target_dim is not None and eff_sp >= 12.0:
                area_budget = float(max(16, int(target_dim)) ** 2)
                W_img = float(arr.shape[1])
                acuity_ks: List[int] = []
                for k_cand in cand_ks:
                    est_h = float(k_cand - 1) * staff_pitch + 2.0 * float(margin_px)
                    est_scale = min(1.0, math.sqrt(area_budget / max(1.0, W_img * est_h)))
                    if eff_sp * est_scale >= 12.0:
                        acuity_ks.append(k_cand)
                if acuity_ks:
                    cand_ks = acuity_ks
                else:
                    # Pick smallest k (6 staves) to maximize effective staff-space acuity
                    cand_ks = [min_k]

            band_staves = int(cand_ks[int(r.randrange(len(cand_ks)))])
            staff_a = int(r.randint(0, n_staves - band_staves))
            staff_b = staff_a + band_staves

            raw_r0 = max(sys_y0, int(math.floor(sys_staff_centers[staff_a] - margin_px)))
            raw_r1 = min(sys_y1, int(math.ceil(sys_staff_centers[staff_b - 1] + margin_px)))
            r0, r1 = _round_crop_rows_mult16(raw_r0, raw_r1, sys_y0, sys_y1, H)
            if r1 - r0 < 16:
                return arr, list(sys_parts), (0.0, 1.0), (0, n_sys), (0, H), prose_gt_boxes

            y0_exact = float(r0) / float(H)
            y1_exact = float(r1) / float(H)

            band_spec = band_tiler.TwoModeBandSpec(
                band_idx=(0 if (sys_idx == 0 and staff_a == 0) else 1),
                y0=r0,
                y1=r1,
                mode="mode_a",
                sys_indices=(sys_idx,),
                staff_start=staff_a,
                staff_end=staff_b,
                is_last=(sys_idx == n_sys - 1 and staff_b == n_staves),
                y0_norm=y0_exact,
                y1_norm=y1_exact,
            )
            sliced_gt = band_tiler.slice_gt_for_band(full_bekern_str, band_spec).strip()
            if not sliced_gt:
                return arr, list(sys_parts), (0.0, 1.0), (0, n_sys), (0, H), prose_gt_boxes

            # Strip leading <schema:*> token so caller joining with schema_tok never duplicates it
            sp_gt = sliced_gt.split(None, 1)
            if sp_gt and sp_gt[0] in _GEAR2_SCHEMA_PREFIXES:
                sliced_body = sp_gt[1].strip() if len(sp_gt) > 1 else ""
            else:
                sliced_body = sliced_gt
            if not sliced_body:
                return arr, list(sys_parts), (0.0, 1.0), (0, n_sys), (0, H), prose_gt_boxes

            cropped = np.ascontiguousarray(arr[r0:r1, :, :]) if arr.ndim == 3 else np.ascontiguousarray(arr[r0:r1, :])
            if target_dim is not None:
                cropped = _resize_gear2_crop_to_budget(
                    cropped,
                    int(target_dim),
                    sp_px=sp_px,
                    sp_conf=sp_conf,
                )
            remapped_boxes = _remap_prose_boxes_y_crop(prose_gt_boxes, y0_exact, y1_exact)
            return cropped, [sliced_body], (y0_exact, y1_exact), (sys_idx, sys_idx + 1), (r0, r1), remapped_boxes
        except Exception:
            return arr, list(sys_parts), (0.0, 1.0), (0, n_sys), (0, H), prose_gt_boxes

    # --- Mode-B: >= 3 systems -> crop 1..2 contiguous systems at native acuity ---
    k_len = int(r.randint(1, min(2, max(1, n_sys // 2))))
    s_start = int(r.randint(0, n_sys - k_len))
    s_end = s_start + k_len

    centers: Optional[List[float]] = None
    if sys_y_norms is not None and len(sys_y_norms) == n_sys:
        try:
            cand = [float(v) for v in sys_y_norms]
            if all(0.0 < v < 1.0 for v in cand) and all(cand[i] < cand[i + 1] for i in range(n_sys - 1)):
                centers = cand
        except Exception:
            centers = None
    if centers is None:
        centers = estimate_sys_y_norms_np(arr, n_sys)

    avg_gap = (centers[-1] - centers[0]) / float(max(1, n_sys - 1)) if n_sys >= 2 else 0.5
    top_y = (
        max(0.0, centers[0] - 0.65 * avg_gap)
        if s_start == 0
        else 0.5 * (centers[s_start - 1] + centers[s_start])
    )
    bot_y = (
        min(1.0, centers[-1] + 0.65 * avg_gap)
        if s_end == n_sys
        else 0.5 * (centers[s_end - 1] + centers[s_end])
    )
    pad = max(0.0, float(pad_frac))
    y0_f = max(0.0, top_y - pad)
    y1_f = min(1.0, bot_y + pad)
    r0 = max(0, min(H - 16, int(round(y0_f * H))))
    r1 = max(r0 + 16, min(H, int(round(y1_f * H))))
    # Keep cropped height a multiple of 16 so collate_uni_batch (_round_mult16) never truncates rows.
    r0, r1 = _round_crop_rows_mult16(r0, r1, 0, H, H)
    y0_exact = float(r0) / float(H)
    y1_exact = float(r1) / float(H)
    cropped = np.ascontiguousarray(arr[r0:r1, :, :]) if arr.ndim == 3 else np.ascontiguousarray(arr[r0:r1, :])
    if target_dim is not None:
        try:
            import staff_space_norm  # type: ignore

            sp_b, sp_b_conf = staff_space_norm.estimate_staff_space_px(cropped, min_notation_ink=0.0)
        except Exception:
            sp_b, sp_b_conf = 0.0, 0.0
        cropped = _resize_gear2_crop_to_budget(
            cropped,
            int(target_dim),
            sp_px=sp_b,
            sp_conf=sp_b_conf,
        )

    remapped_boxes = _remap_prose_boxes_y_crop(prose_gt_boxes, y0_exact, y1_exact)
    return cropped, list(sys_parts[s_start:s_end]), (y0_exact, y1_exact), (s_start, s_end), (r0, r1), remapped_boxes


class UniFullPageDataset(Dataset):
    """Real full-page dataset stitching ordered systems with ``<sys>``."""

    def __init__(
        self,
        pairs: Sequence[Tuple[Any, ...]],
        fullpage_max_dim: int = 768,
        max_seq_len: int = 1024,
        augment: bool = False,
        aug_prob: float = 0.75,
        multi_scale: bool = False,
        return_uint8: bool = False,
        domains: Optional[Sequence[str]] = None,
        rism_style_pool: Optional[RismStylePool] = None,
        rism_fda_prob: float = 0.0,
        rism_adain_prob: float = 0.0,
        rism_fda_beta: float = 0.02,
        canonicalize_voices: bool = True,
        bekern_full: bool = False,
        real_hw_photo_aug_prob: Optional[float] = None,
        neg_control_aug_prob: float = 0.50,
        aug_curriculum_ramp: bool = False,
        require_bekern_full_gt: bool = False,
        real_substrate_dir: Optional[Union[str, Path]] = None,
        real_substrate_prob: float = 0.0,
        auto_photo_balance: bool = True,
        offline_photo_rejit_prob: float = 0.50,
        online_rust_degrade: bool = False,
        online_rust_degrade_prob: float = 0.65,
        online_rust_degrade_real_prob: float = 0.50,
        online_rust_degrade_bin: Optional[str] = None,
        online_rust_degrade_seed: int = 42,
        online_rust_degrade_pool: Optional[Any] = None,
        online_rust_degrade_profile_mix: str = "variance_v4",
        real_sheet_jit_mode: str = "camera_only",
        real_sheet_jit_strength: float = 0.40,
        dedup_offline_photos: bool = False,
        online_jit_render_pool: Optional[Any] = None,
        online_jit_render_prob: float = 0.50,
        enable_g6_visual_aug: bool = False,
        enable_g9_loader_parity: bool = False,
        g6_aug_prob: float = 0.50,
        g9_parity_prob: float = 0.50,
        load_paired_images: bool = False,
        gear2_cotrain_prob: float = 0.0,
    ) -> None:
        self.require_bekern_full_gt = bool(require_bekern_full_gt)
        self.dropped_non_bekern_full_counts: Dict[str, int] = {}
        self.dedup_offline_photos: bool = bool(dedup_offline_photos)
        self.dedup_offline_photo_stats: Dict[str, int] = {}
        self._l3_poison_clamped_count: int = 0
        self._l3_poison_clamped_logged: int = 0
        self._cap_truncated_count: int = 0
        self._eos_truncated_count: int = 0
        self._cap_truncated_logged: int = 0
        raw_pairs = list(pairs)
        raw_domains = [str(d).strip().lower() for d in domains] if domains is not None else None
        if self.require_bekern_full_gt:
            kept_p, kept_d, dropped_src = filter_require_bekern_full_pairs(
                raw_pairs, domains=raw_domains, log_prefix="[UniFullPageDataset]"
            )
            self.pairs = kept_p
            self.domains = kept_d
            self.dropped_non_bekern_full_counts = dropped_src
        else:
            self.pairs = raw_pairs
            self.domains = raw_domains
        if self.dedup_offline_photos:
            self.pairs, self.domains, self.dedup_offline_photo_stats = dedup_offline_photo_pairs(
                self.pairs, domains=self.domains
            )
        self._fullpage_max_dim_shared: torch.Tensor = torch.tensor(
            [int(fullpage_max_dim)], dtype=torch.int64
        ).share_memory_()
        self.max_seq_len = int(max_seq_len)
        self.augment = bool(augment)
        self.aug_prob = float(max(0.0, min(1.0, aug_prob)))
        self._base_aug_prob = self.aug_prob
        self.aug_curriculum_ramp = bool(aug_curriculum_ramp)
        self._aug_step_frac_shared: Optional[torch.Tensor] = (
            torch.tensor([0.0], dtype=torch.float32).share_memory_()
            if self.aug_curriculum_ramp
            else None
        )
        self._aug_severity: Optional[float] = 0.0 if self.aug_curriculum_ramp else None
        self.multi_scale = bool(multi_scale)
        self.return_uint8 = bool(return_uint8)
        self.rism_style_pool = rism_style_pool
        self.rism_fda_prob = float(max(0.0, min(1.0, rism_fda_prob)))
        self.rism_adain_prob = float(max(0.0, min(1.0, rism_adain_prob)))
        self.rism_fda_beta = float(rism_fda_beta)
        self.canonicalize_voices = bool(canonicalize_voices)
        self.bekern_full = bool(bekern_full)
        self.real_hw_photo_aug_prob: Optional[float] = (
            float(max(0.0, min(1.0, real_hw_photo_aug_prob)))
            if real_hw_photo_aug_prob is not None
            else None
        )
        self.neg_control_aug_prob = float(max(0.0, min(1.0, neg_control_aug_prob)))
        self.real_substrate_prob = float(max(0.0, min(1.0, real_substrate_prob)))
        self.auto_photo_balance = bool(auto_photo_balance)
        self.offline_photo_rejit_prob = float(max(0.0, min(1.0, offline_photo_rejit_prob)))
        self.online_rust_degrade: bool = bool(online_rust_degrade)
        self.online_rust_degrade_prob: float = float(max(0.0, min(1.0, online_rust_degrade_prob)))
        self.online_rust_degrade_real_prob: float = float(max(0.0, min(1.0, online_rust_degrade_real_prob)))
        self.online_rust_degrade_bin: Optional[str] = (
            str(online_rust_degrade_bin) if online_rust_degrade_bin else None
        )
        self.online_rust_degrade_seed: int = int(online_rust_degrade_seed)
        self.online_rust_degrade_profile_mix: str = str(online_rust_degrade_profile_mix or "").strip()
        _rmode = str(real_sheet_jit_mode or "camera_only").strip().lower()
        if _rmode not in ("camera_only", "full", "off"):
            raise ValueError(f"real_sheet_jit_mode must be camera_only|full|off, got {_rmode!r}")
        self.real_sheet_jit_mode: str = _rmode
        self.real_sheet_jit_strength: float = float(max(0.0, min(1.0, real_sheet_jit_strength)))
        self._rust_draw_counts: List[int] = [0] * len(self.pairs)
        self._rust_draw_lock = threading.Lock()
        self._rust_degrade_pool: Optional[Any] = online_rust_degrade_pool
        self._owns_rust_degrade_pool: bool = online_rust_degrade_pool is None
        self.online_jit_render_pool: Optional[Any] = online_jit_render_pool
        self.online_jit_render_prob: float = float(max(0.0, min(1.0, online_jit_render_prob)))
        self.enable_g6_visual_aug: bool = bool(enable_g6_visual_aug)
        self.enable_g9_loader_parity: bool = bool(enable_g9_loader_parity)
        self.g6_aug_prob: float = float(max(0.0, min(1.0, g6_aug_prob)))
        self.g9_parity_prob: float = float(max(0.0, min(1.0, g9_parity_prob)))
        self.load_paired_images: bool = bool(load_paired_images)
        self.gear2_cotrain_prob: float = float(max(0.0, min(1.0, gear2_cotrain_prob)))
        # Measure offline pre-degraded (*_photo.jpg) share globally and per domain so online
        # augmentation preserves VARIANCE.md v5 65/35 parity instead of starving clean rows (91/9 bug).
        _dom_tot: Dict[str, int] = {}
        _dom_off: Dict[str, int] = {}
        _all_off = 0
        for _i, _e in enumerate(self.pairs):
            if isinstance(_e, dict):
                _p = _e["image"]
                _d = str(_e.get("domain") or (self.domains[_i] if self.domains is not None else "")).strip().lower()
            else:
                _p = _e[0]
                _d = str(_e[2] if len(_e) > 2 else (self.domains[_i] if self.domains is not None else "")).strip().lower()
            _is_off = 1 if _is_pre_degraded_path(_p) else 0
            _all_off += _is_off
            _dom_tot[_d] = _dom_tot.get(_d, 0) + 1
            _dom_off[_d] = _dom_off.get(_d, 0) + _is_off
        self.offline_photo_frac: float = float(_all_off) / float(max(1, len(self.pairs)))
        self.domain_offline_photo_frac: Dict[str, float] = {
            _d: float(_dom_off.get(_d, 0)) / float(max(1, _n))
            for _d, _n in _dom_tot.items()
        }
        self._real_substrate_paths: List[Path] = []
        self._blend_ink_on_real_substrate: Any = None
        if self.real_substrate_prob > 0.0:
            try:
                from build_real_substrate_bank import blend_ink_on_real_substrate as _blend_sub_fn  # type: ignore

                self._blend_ink_on_real_substrate = _blend_sub_fn
            except Exception as exc:
                raise ImportError(
                    f"[UniFullPageDataset] real_substrate_prob={self.real_substrate_prob} > 0 "
                    f"requires build_real_substrate_bank.blend_ink_on_real_substrate: {exc}"
                ) from exc
            if real_substrate_dir:
                sdir = Path(real_substrate_dir)
                if sdir.is_dir():
                    self._real_substrate_paths = sorted(
                        p for p in sdir.iterdir()
                        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
                    )
        self._batch_target_dim: Optional[int] = None
        self._seq_cache: Dict[int, np.ndarray] = {}
        self._bf_extra_cache: Dict[int, Tuple[int, np.ndarray, np.ndarray]] = {}
        self._sample_id_cache: Dict[int, str] = {}

    @property
    def fullpage_max_dim(self) -> int:
        return int(self._fullpage_max_dim_shared[0].item())

    @fullpage_max_dim.setter
    def fullpage_max_dim(self, value: int) -> None:
        self._fullpage_max_dim_shared[0] = int(value)

    def set_aug_curriculum_step(self, step_frac: float) -> Dict[str, float]:
        """Update VARIANCE.md §4.4 Stage-2 full-page curriculum state (thread & worker safe)."""
        st = compute_aug_curriculum_state(step_frac, self._base_aug_prob, stage="fullpage")
        if self._aug_step_frac_shared is not None:
            self._aug_step_frac_shared[0] = float(st["step_frac"])
        if self.aug_curriculum_ramp:
            self.aug_prob = float(st["aug_prob"])
            self._aug_severity = float(st["severity"])
        return st

    def set_target_dim(self, dim: Optional[int]) -> None:
        """Set a shared per-batch target max_dim (pass None to clear)."""
        self._batch_target_dim = int(dim) if dim is not None else None

    def _get_rust_degrade_pool(self) -> Any:
        if self._rust_degrade_pool is None:
            with self._rust_draw_lock:
                if self._rust_degrade_pool is None:
                    from rust_degrade_worker import RustPhotoDegradeWorkerPool  # type: ignore

                    self._rust_degrade_pool = RustPhotoDegradeWorkerPool(
                        bin_path=self.online_rust_degrade_bin
                    )
                    self._owns_rust_degrade_pool = True
        return self._rust_degrade_pool

    def close(self) -> None:
        """Close any dataset-owned persistent Rust photo-degrade worker pool."""
        if self._rust_degrade_pool is not None and self._owns_rust_degrade_pool:
            try:
                self._rust_degrade_pool.close()
            finally:
                self._rust_degrade_pool = None

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: Union[int, Tuple[int, int]]) -> Dict[str, Any]:
        if isinstance(idx, tuple):
            sample_idx, target_dim = int(idx[0]), int(idx[1])
        else:
            sample_idx = int(idx)
            if self._batch_target_dim is not None:
                target_dim = self._batch_target_dim
            elif self.multi_scale:
                target_dim = _sample_weighted_fullpage_dim(self.fullpage_max_dim)
            else:
                target_dim = self.fullpage_max_dim

        entry = self.pairs[sample_idx]
        row_layer_mask: Optional[int] = None
        row_trust_meta: Optional[Dict[str, Any]] = None
        row_soft_meta: Optional[Dict[str, Any]] = None
        row_mask_expr: bool = False
        row_prose_gt_boxes: Optional[List[Dict[str, Any]]] = None
        clean_img_path: Optional[Any] = None
        _soft_keys = ("soft_token_weights", "token_weights", "soft_measure_weights", "measure_scores", "token_logprobs")
        if isinstance(entry, dict):
            img_path = entry["image"]
            clean_img_path = entry.get("clean_image")
            bekern_paths = entry.get("bekerns", ())
            if "domain" in entry and entry["domain"] is not None:
                domain = str(entry["domain"]).strip().lower()
            elif self.domains is not None:
                domain = self.domains[sample_idx]
            else:
                domain = ""
            bekern_version = str(entry.get("bekern_version", "v2a")).strip().lower()
            if entry.get("layer_mask") is not None:
                row_layer_mask = int(entry["layer_mask"])
            if entry.get("trust_mask") is not None or entry.get("trusted_measures") is not None:
                row_trust_meta = entry
            if any(entry.get(k) is not None for k in _soft_keys):
                row_soft_meta = entry
            row_mask_expr = bool(entry.get("mask_expressive_ce", False))
            if entry.get("prose_gt_boxes") is not None:
                row_prose_gt_boxes = list(entry["prose_gt_boxes"])
        else:
            img_path, bekern_paths = entry[0], entry[1]
            if len(entry) > 2:
                domain = str(entry[2]).strip().lower()
            elif self.domains is not None:
                domain = self.domains[sample_idx]
            else:
                domain = ""
            bekern_version = str(entry[3]).strip().lower() if len(entry) > 3 else "v2a"
            if len(entry) > 4 and entry[4] is not None:
                row_layer_mask = int(entry[4])
            if len(entry) > 5 and isinstance(entry[5], dict):
                if entry[5].get("trust_mask") is not None or entry[5].get("trusted_measures") is not None:
                    row_trust_meta = entry[5]
                if any(entry[5].get(k) is not None for k in _soft_keys):
                    row_soft_meta = entry[5]
                row_mask_expr = bool(entry[5].get("mask_expressive_ce", False))
                if entry[5].get("prose_gt_boxes") is not None:
                    row_prose_gt_boxes = list(entry[5]["prose_gt_boxes"])
                if entry[5].get("clean_image") is not None:
                    clean_img_path = entry[5]["clean_image"]
        is_hw = (domain in _ALL_HW_DOMAINS) or (
            classify_fullpage_bucket(img_path, domain) in ("real_hw", "synth_hw")
        )

        jit_item: Optional[Dict[str, Any]] = None
        jit_bekern_text: Optional[str] = None
        jit_fallback_flag = False
        _pre_entry_meta = _entry_meta_dict(entry)
        _tail_bucket = _detect_specialized_tail_bucket(img_path, domain, _pre_entry_meta, bekern_paths)
        _jit_pop_bucket: Optional[str] = None
        if _tail_bucket is not None:
            _jit_pop_bucket = _TAIL_BUCKET_TO_JIT_SUBQUEUE.get(_tail_bucket)
        elif domain in ("printed", "hw_sim"):
            _jit_pop_bucket = domain
        _eff_jit_prob = (
            compute_effective_jit_render_prob(
                self.online_jit_render_prob,
                self.online_jit_render_pool,
                _jit_pop_bucket,
            )
            if (self.online_jit_render_pool is not None and self.online_jit_render_prob > 0.0 and _jit_pop_bucket is not None)
            else 0.0
        )
        if (
            _eff_jit_prob > 0.0
            and not _is_neg_control_fullpage_entry(img_path, domain)
            and random.random() < _eff_jit_prob
        ):
            _cand_jit = self.online_jit_render_pool.try_pop(_jit_pop_bucket)
            if _cand_jit is not None:
                jit_item = _cand_jit
                if bool(jit_item.get("jit_fallback", False)):
                    jit_fallback_flag = True
                img_path = Path(jit_item["image_path"])
                clean_img_path = img_path
                jit_bekern_text = str(jit_item["bekern"])
                bekern_version = str(jit_item.get("bekern_version", "full")).strip().lower()
                row_layer_mask = int(jit_item.get("layer_mask", 15))
                row_trust_meta = None
                row_soft_meta = None
                row_mask_expr = False
                row_prose_gt_boxes = (
                    list(jit_item["prose_gt_boxes"])
                    if jit_item.get("prose_gt_boxes") is not None
                    else None
                )
                _jit_meta = dict(jit_item.get("meta") or {})
                _jit_meta["is_already_aged"] = False
                _jit_meta["jit_eligible"] = True
                if domain == "hw_sim" or _tail_bucket == "synth_hw_8plus":
                    _jit_meta.setdefault("substrate_mode", "clean_for_degrade")
                entry = {
                    "image": img_path,
                    "clean_image": img_path,
                    "domain": domain,
                    "bekern_version": bekern_version,
                    "layer_mask": row_layer_mask,
                    **_jit_meta,
                }
                is_hw = (domain == "hw_sim") or (_tail_bucket == "synth_hw_8plus")
            else:
                jit_fallback_flag = True

        rust_degrade_handled = False
        degrade_applied = False
        capture_profile = "clean"
        entry_meta = _entry_meta_dict(entry)
        explicit_jit_eligible = entry_meta.get("jit_eligible")

        # Opt-in Two-Gear scale_id=1 crop-first co-training (default 0.0 = 100% disabled)
        gear2_scale_id: int = 0
        gear2_y_range: Tuple[float, float] = (0.0, 1.0)
        gear2_crop_rows: Optional[Tuple[int, int]] = None
        gear2_sliced_bekern_text: Optional[str] = None
        _g2_schema_tok: Optional[str] = None
        _g2_sys_parts: List[str] = []
        _g2_can_crop: bool = False
        if (
            self.gear2_cotrain_prob > 0.0
            and not _is_neg_control_fullpage_entry(img_path, domain)
            and row_trust_meta is None
            and row_soft_meta is None
            and random.random() < self.gear2_cotrain_prob
        ):
            _g2_schema_tok, _g2_sys_parts = _extract_gear2_sys_parts(jit_bekern_text, bekern_paths)
            _g2_can_crop = (len(_g2_sys_parts) >= 3) or bool(
                _check_gear2_mode_a_eligibility(_g2_sys_parts, schema_tok=_g2_schema_tok)
            )

        def _maybe_crop_first_native(native_arr: np.ndarray) -> np.ndarray:
            nonlocal gear2_scale_id, gear2_y_range, gear2_crop_rows, gear2_sliced_bekern_text, row_prose_gt_boxes
            _sc_raw = entry_meta.get("staff_centers_y")
            if _sc_raw is None and entry_meta.get("staff_y_norms") is not None:
                try:
                    _h_nat = float(native_arr.shape[0])
                    _sc_raw = [float(v) * _h_nat for v in entry_meta["staff_y_norms"]]
                except Exception:
                    _sc_raw = None
            _nat_h = int(native_arr.shape[0])
            _c_arr, _g2_sliced, _cand_yr, _, _cand_rows, _cand_boxes = apply_gear2_system_crop(
                native_arr,
                _g2_sys_parts,
                sys_y_norms=entry_meta.get("sys_y_norms"),
                rng=random,
                prose_gt_boxes=row_prose_gt_boxes,
                schema_tok=_g2_schema_tok,
                target_dim=target_dim,
                staff_centers_y=_sc_raw,
            )
            _did_crop = (
                (_cand_yr != (0.0, 1.0))
                or (_cand_rows != (0, _nat_h))
                or (_g2_sliced != list(_g2_sys_parts))
            )
            if _did_crop:
                gear2_scale_id = 1
                gear2_y_range = _cand_yr
                gear2_crop_rows = _cand_rows
                row_prose_gt_boxes = _cand_boxes
                _joined = f" {SYS_TOKEN} ".join(_g2_sliced)
                gear2_sliced_bekern_text = (
                    f"{_g2_schema_tok} {_joined}".strip() if _g2_schema_tok is not None else _joined
                )
                return _c_arr
            return _resize_fullpage_rgb_array(native_arr, target_dim)

        try:
            if (
                self.online_rust_degrade
                and self.augment
                and not _is_neg_control_fullpage_entry(img_path, domain)
                and explicit_jit_eligible is not False
            ):
                clean_source: Optional[Path] = None
                if clean_img_path:
                    cand = Path(clean_img_path)
                    if cand.is_file():
                        clean_source = cand
                if clean_source is None and entry_meta.get("orig_path"):
                    cand_orig = Path(str(entry_meta["orig_path"]))
                    if not _is_pre_degraded_path(cand_orig) and cand_orig.is_file():
                        clean_source = cand_orig
                if clean_source is None and not _is_pre_degraded_path(img_path):
                    clean_source = Path(img_path)

                if clean_source is not None:
                    from rust_degrade_worker import (  # type: ignore
                        derive_draw_decision_u01,
                        derive_draw_seed,
                    )

                    is_already_aged = _classify_entry_is_already_aged(entry, img_path, domain)
                    if is_already_aged:
                        if self.real_sheet_jit_mode == "off":
                            eff_prob = 0.0
                            degrade_kwargs: Dict[str, Any] = {}
                        elif self.real_sheet_jit_mode == "camera_only":
                            eff_prob = self.online_rust_degrade_real_prob
                            degrade_kwargs = {
                                "profile": "camera-only",
                                "fast_banks": True,
                                "strength": self.real_sheet_jit_strength,
                            }
                        else:
                            eff_prob = self.online_rust_degrade_real_prob
                            degrade_kwargs = {
                                "profile_mix": self.online_rust_degrade_profile_mix or None,
                                "fast_banks": True,
                            }
                    else:
                        eff_prob = self.online_rust_degrade_prob
                        degrade_kwargs = {
                            "profile_mix": self.online_rust_degrade_profile_mix or None,
                            "fast_banks": True,
                        }

                    with self._rust_draw_lock:
                        dc = self._rust_draw_counts[sample_idx]
                        self._rust_draw_counts[sample_idx] = dc + 1
                    u_draw = derive_draw_decision_u01(self.online_rust_degrade_seed, sample_idx, dc)
                    draw_seed = derive_draw_seed(self.online_rust_degrade_seed, sample_idx, dc)
                    if u_draw < eff_prob:
                        pool = self._get_rust_degrade_pool()
                        if _g2_can_crop:
                            with Image.open(clean_source) as _im_sz:
                                _nw, _nh = _im_sz.size
                            _req_w = min(4096, max(int(target_dim), int(_nw), int(_nh)))
                        else:
                            _req_w = target_dim
                        degraded_arr = pool.degrade(
                            clean_source,
                            seed=draw_seed,
                            max_width=_req_w,
                            **degrade_kwargs,
                        )
                        if _g2_can_crop:
                            arr = _maybe_crop_first_native(degraded_arr)
                        else:
                            arr = _resize_fullpage_rgb_array(degraded_arr, target_dim)
                        degrade_applied = True
                        capture_profile = str(
                            degrade_kwargs.get("profile")
                            or degrade_kwargs.get("profile_mix")
                            or "rust_degrade"
                        )
                    else:
                        if _g2_can_crop:
                            arr = _maybe_crop_first_native(_load_native_rgb_array(clean_source))
                        else:
                            arr = _load_and_resize_fullpage_array(clean_source, target_dim)
                        clean_rng = random.Random(draw_seed)
                        if clean_rng.random() < 0.25:
                            arr = apply_clean_scale_jitter(arr, rng=clean_rng)  # type: ignore[assignment]
                        degrade_applied = False
                        capture_profile = "clean"
                    rust_degrade_handled = True

            if not rust_degrade_handled:
                if _g2_can_crop:
                    arr = _maybe_crop_first_native(_load_native_rgb_array(img_path))
                else:
                    arr = _load_and_resize_fullpage_array(img_path, target_dim)
                # EXP-U02: opt-in online real-archival Beer-Lambert substrate transplanting on clean synth_hw
                if (
                    self.real_substrate_prob > 0.0
                    and self._real_substrate_paths
                    and self._blend_ink_on_real_substrate is not None
                    and domain in _SYNTH_HW_DOMAINS
                    and not _is_pre_degraded_path(img_path)
                    and random.random() < self.real_substrate_prob
                ):
                    sub_path = self._real_substrate_paths[random.randrange(len(self._real_substrate_paths))]
                    sub_rgb = np.asarray(_open_rgb_white_bg(sub_path), dtype=np.uint8)
                    blended, _ = self._blend_ink_on_real_substrate(
                        arr,
                        sub_rgb,
                        alpha=random.uniform(0.75, 1.0),
                        gamma=random.uniform(0.85, 1.25),
                        rng=random,
                        bg_flatten=True,
                    )
                    arr = blended
                dom_off_frac = (
                    float(self.domain_offline_photo_frac.get(domain, self.offline_photo_frac))
                    if self.auto_photo_balance
                    else 0.0
                )
                if self.aug_curriculum_ramp and self._aug_step_frac_shared is not None:
                    cur_st = compute_aug_curriculum_state(
                        float(self._aug_step_frac_shared[0].item()),
                        self._base_aug_prob,
                        stage="fullpage",
                        offline_photo_frac=dom_off_frac,
                    )
                    eff_aug_prob = float(cur_st["aug_prob"])
                    eff_aug_sev: Optional[float] = float(cur_st["severity"])
                    max_photo_p = float(cur_st["max_photo_prob"])
                else:
                    if dom_off_frac > 0.0:
                        eff_aug_prob = max(0.0, min(1.0, (self.aug_prob - dom_off_frac) / max(1e-6, 1.0 - dom_off_frac)))
                    else:
                        eff_aug_prob = self.aug_prob
                    eff_aug_sev = None
                    max_photo_p = 1.0

                # Enforce a 0.20 floor on clean rows when augment=True (respecting explicitly lower aug_prob < 0.20)
                # so high offline_photo_frac domains never collapse clean online augmentation to 0.
                if self.augment:
                    clean_aug_floor = min(float(self._base_aug_prob if self.aug_curriculum_ramp else self.aug_prob), 0.20)
                    if eff_aug_prob < clean_aug_floor:
                        eff_aug_prob = clean_aug_floor

                if self.augment:
                    if not _is_pre_degraded_path(img_path):
                        if domain in _ARCHIVAL_PHOTO_AUG_DOMAINS:
                            # Respect eff_aug_prob directly (no hard 0.60 floor that overrides low --aug-prob
                            # or starves clean rows); explicit real_hw_photo_aug_prob still takes precedence.
                            hw_photo_p = (
                                self.real_hw_photo_aug_prob
                                if self.real_hw_photo_aug_prob is not None
                                else eff_aug_prob
                            )
                            if self.aug_curriculum_ramp:
                                hw_photo_p = min(hw_photo_p, max_photo_p)
                            if hw_photo_p > 0.0 and random.random() < hw_photo_p:
                                arr = (
                                    apply_real_hw_phone_photo_augment(arr, aug_severity=eff_aug_sev)
                                    if eff_aug_sev is not None
                                    else apply_real_hw_phone_photo_augment(arr)
                                )  # type: ignore[assignment]
                                degrade_applied = True
                                capture_profile = "real_hw_phone_photo"
                            elif random.random() < 0.25:
                                arr = apply_clean_scale_jitter(arr)  # type: ignore[assignment]
                        elif _is_neg_control_fullpage_entry(img_path, domain):
                            if self.neg_control_aug_prob > 0.0 and random.random() < self.neg_control_aug_prob:
                                arr = (
                                    apply_neg_control_photo_augment(arr, aug_severity=eff_aug_sev)
                                    if eff_aug_sev is not None
                                    else apply_neg_control_photo_augment(arr)
                                )  # type: ignore[assignment]
                                degrade_applied = True
                                capture_profile = "neg_control_photo"
                            elif random.random() < 0.25:
                                arr = apply_clean_scale_jitter(arr)  # type: ignore[assignment]
                        elif eff_aug_prob > 0.0 and random.random() < eff_aug_prob:
                            arr = apply_online_augment(
                                arr,
                                is_hw=is_hw,
                                hw_archival_prob=(0.0 if is_hw else None),
                                is_strip=False,
                                rism_style_pool=self.rism_style_pool,
                                rism_fda_prob=self.rism_fda_prob,
                                rism_adain_prob=self.rism_adain_prob,
                                rism_fda_beta=self.rism_fda_beta,
                                aug_severity=eff_aug_sev,
                            )  # type: ignore[assignment]
                            degrade_applied = True
                            capture_profile = "online_aug"
                        elif random.random() < 0.25:
                            arr = apply_clean_scale_jitter(arr)  # type: ignore[assignment]
                    else:
                        degrade_applied = True
                        capture_profile = str(entry_meta.get("capture_profile") or "offline_photo")
                        if self.offline_photo_rejit_prob > 0.0 and random.random() < self.offline_photo_rejit_prob:
                            arr = apply_offline_photo_rejit(arr)  # type: ignore[assignment]
                        elif random.random() < 0.25:
                            arr = apply_clean_scale_jitter(arr)  # type: ignore[assignment]
                elif _is_pre_degraded_path(img_path):
                    degrade_applied = True
                    capture_profile = str(entry_meta.get("capture_profile") or "offline_photo")

            # Opt-in G6 Online Visual Aug & G9 Loader Anti-Fingerprint Parity (default False)
            if self.augment and (self.enable_g6_visual_aug or self.enable_g9_loader_parity):
                import online_visual_aug as _ova

                _is_nc_row = _is_neg_control_fullpage_entry(img_path, domain)
                _sp_px_val = entry_meta.get("staff_space_px")
                _sp_at_1024: Optional[float] = None
                if _sp_px_val is not None:
                    try:
                        _sp_f = float(_sp_px_val)
                        _max_d = float(max(1, arr.shape[0], arr.shape[1]))
                        _sp_at_1024 = _sp_f * (1024.0 / _max_d)
                    except Exception:
                        _sp_at_1024 = None
                if self.enable_g6_visual_aug and self.g6_aug_prob > 0.0 and random.random() < self.g6_aug_prob:
                    _style_ref: Optional[np.ndarray] = None
                    if self.rism_style_pool is not None and len(self.rism_style_pool) > 0:
                        try:
                            _ref_cand = self.rism_style_pool.sample()
                            if isinstance(_ref_cand, np.ndarray) and _ref_cand.ndim == 3 and _ref_cand.shape[2] == 3:
                                _style_ref = _ref_cand
                        except Exception:
                            _style_ref = None
                    arr, row_prose_gt_boxes, _ = _ova.apply_g6_online_visual_aug(
                        arr,
                        prose_gt_boxes=row_prose_gt_boxes,
                        sp_at_1024=_sp_at_1024,
                        staff_space_px=float(_sp_px_val) if _sp_px_val is not None else 8.0,
                        is_neg_control=_is_nc_row,
                        style_ref_rgb=_style_ref,
                    )
                if self.enable_g9_loader_parity and self.g9_parity_prob > 0.0 and random.random() < self.g9_parity_prob:
                    arr, row_prose_gt_boxes, _ = _ova.apply_g9_loader_parity(
                        arr,
                        prose_gt_boxes=row_prose_gt_boxes,
                        sp_at_1024=_sp_at_1024,
                    )
        finally:
            if jit_item is not None and self.online_jit_render_pool is not None:
                _rel = getattr(self.online_jit_render_pool, "release_item", None)
                if callable(_rel):
                    _rel(jit_item)

        img_t = _hwc_u8_to_chw_tensor(arr, self.return_uint8)
        paired_img_t: Optional[torch.Tensor] = None
        if self.load_paired_images:
            _paired_cand: Optional[Path] = None
            _p_single = entry_meta.get("paired_image")
            _p_list = entry_meta.get("paired_images")
            if isinstance(_p_single, (str, Path)) and str(_p_single).strip():
                _cand = Path(str(_p_single))
                if _cand.is_file():
                    _paired_cand = _cand
            elif isinstance(_p_list, (list, tuple)) and len(_p_list) > 0:
                _valid_p = [Path(str(x)) for x in _p_list if isinstance(x, (str, Path)) and Path(str(x)).is_file()]
                if _valid_p:
                    _paired_cand = _valid_p[random.randrange(len(_valid_p))]
            elif clean_img_path is not None and str(clean_img_path) != str(img_path):
                _cand = Path(str(clean_img_path))
                if _cand.is_file():
                    _paired_cand = _cand
            if _paired_cand is not None:
                if gear2_scale_id == 1 and gear2_crop_rows is not None:
                    _p_arr = _load_native_rgb_array(_paired_cand)
                    _ph = int(_p_arr.shape[0])
                    _pr0 = max(0, min(_ph - 1, int(round(float(gear2_y_range[0]) * float(_ph)))))
                    _pr1 = max(_pr0 + 1, min(_ph, int(round(float(gear2_y_range[1]) * float(_ph)))))
                    _p_arr = np.ascontiguousarray(_p_arr[_pr0:_pr1, :, :])
                else:
                    _p_arr = _load_and_resize_fullpage_array(_paired_cand, target_dim)
                if _p_arr.shape[:2] != arr.shape[:2]:
                    _p_arr = np.asarray(
                        Image.fromarray(_p_arr, mode="RGB").resize(
                            (int(arr.shape[1]), int(arr.shape[0])), Image.BILINEAR
                        ),
                        dtype=np.uint8,
                    )
                paired_img_t = _hwc_u8_to_chw_tensor(_p_arr, self.return_uint8)
        if jit_item is not None:
            sample_id = f"jit_{jit_item.get('renderer', domain)}_{jit_item.get('work_id', sample_idx)}"
            _jit_item_meta = jit_item.get("meta") if isinstance(jit_item.get("meta"), dict) else {}
            _telem_jit_engine = str(jit_item.get("renderer") or _jit_item_meta.get("renderer") or domain or "jit")
            _telem_micro_v6 = (
                jit_item.get("micro_v6")
                if isinstance(jit_item.get("micro_v6"), dict)
                else (_jit_item_meta.get("micro_v6") if isinstance(_jit_item_meta.get("micro_v6"), dict) else None)
            )
            _telem_work_id = str(jit_item.get("work_id") or _jit_item_meta.get("work_id") or "")
            _telem_source_stem = str(
                jit_item.get("source_stem")
                or _jit_item_meta.get("source_stem")
                or _telem_work_id
                or Path(str(jit_item.get("image_path", ""))).stem
            )
            _telem_source = str(jit_item.get("source") or _jit_item_meta.get("source") or domain or "jit")
        else:
            sample_id = self._sample_id_cache.get(sample_idx)
            if sample_id is None:
                sample_id = make_sample_id(img_path)
                self._sample_id_cache[sample_idx] = sample_id
            _telem_jit_engine = str(entry_meta.get("jit_engine") or entry_meta.get("renderer") or "disk")
            _telem_micro_v6 = (
                entry_meta.get("micro_v6") if isinstance(entry_meta.get("micro_v6"), dict) else None
            )
            _telem_work_id = str(entry_meta.get("work_id") or "")
            _telem_source_stem = str(
                entry_meta.get("source_stem") or _telem_work_id or Path(img_path).stem
            )
            _telem_source = str(entry_meta.get("source") or domain or "fullpage")
        _telem_var10 = entry_meta.get("var10") if isinstance(entry_meta.get("var10"), dict) else None
        _sample_stream_telemetry: Dict[str, Any] = {
            "source": _telem_source,
            "jit_engine": _telem_jit_engine,
            "jit_fallback": bool(jit_fallback_flag),
            "source_stem": _telem_source_stem,
            "work_id": _telem_work_id,
            "degrade_applied": bool(degrade_applied),
            "capture_profile": capture_profile,
            "micro_v6": _telem_micro_v6,
            "var10": _telem_var10,
            "jpeg_q": entry_meta.get("jpeg_q"),
            "staff_space_px": entry_meta.get("staff_space_px"),
        }

        if self.bekern_full:
            import bekern_full as _bf

            _inline_bf_text = gear2_sliced_bekern_text if gear2_sliced_bekern_text is not None else jit_bekern_text
            if _inline_bf_text is not None:
                _jit_txt = _inline_bf_text.strip()
                if _jit_txt and not _jit_txt.startswith("<schema:"):
                    _jit_txt = f"<schema:full> {_jit_txt}"
                enc = _bf.encode_bekern_full_sequence(
                    _jit_txt,
                    add_bos_eos=True,
                )
                raw_ids = enc["music_ids"]
                ids = _cap_token_ids(raw_ids, self.max_seq_len)
                if len(ids) < len(raw_ids):
                    self._cap_truncated_count += 1
                    _eos_drop = bool(raw_ids and int(raw_ids[-1]) == int(EOS_ID))
                    if _eos_drop:
                        self._eos_truncated_count += 1
                    _sample_stream_telemetry["seq_truncated"] = True
                    _sample_stream_telemetry["eos_truncated"] = _eos_drop
                    if self._cap_truncated_logged < 10 or (self._cap_truncated_count % 500 == 0):
                        self._cap_truncated_logged += 1
                        print(
                            f"[WARN] [UniFullPageDataset] sequence truncated "
                            f"(orig_len={len(raw_ids)} > max_seq_len={self.max_seq_len}, "
                            f"eos_dropped={_eos_drop}, domain={domain or 'unknown'}, "
                            f"img={Path(img_path).name}, total_truncated={self._cap_truncated_count}, "
                            f"total_eos_truncated={self._eos_truncated_count})",
                            flush=True,
                        )
                else:
                    _sample_stream_telemetry["seq_truncated"] = False
                    _sample_stream_telemetry["eos_truncated"] = False
                max_open_pos = max(0, len(ids) - 1)
                tb_in_list: List[int] = []
                tb_tgt_list: List[int] = []
                for span, meta in zip(enc["text_spans"], enc["text_span_meta"]):
                    if int(meta.get("music_open_idx", -1)) >= max_open_pos:
                        continue
                    if len(span) >= 2:
                        tb_in_list.extend(span[:-1])
                        tb_tgt_list.extend(span[1:])
                cached_seq = np.asarray(ids, dtype=_SEQ_CACHE_DTYPE)
                if row_layer_mask is not None:
                    _inline_lm = int(row_layer_mask) & 0b1111
                elif gear2_sliced_bekern_text is not None and _g2_schema_tok in _bf.SCHEMA_TOKEN_TO_BITS:
                    _inline_lm = int(_bf.SCHEMA_TOKEN_TO_BITS[_g2_schema_tok])
                else:
                    _inline_lm = 15
                if gear2_sliced_bekern_text is not None and _g2_schema_tok != "<schema:full>":
                    _inline_lm = int(_inline_lm) & ~int(_bf.LAYER_BIT_L3)
                cached_extra = (
                    _inline_lm,
                    np.asarray(tb_in_list, dtype=_SEQ_CACHE_DTYPE),
                    np.asarray(tb_tgt_list, dtype=_SEQ_CACHE_DTYPE),
                )
            else:
                cached_seq = self._seq_cache.get(sample_idx)
                cached_extra = self._bf_extra_cache.get(sample_idx)
            if _inline_bf_text is None and (cached_seq is None or cached_extra is None):
                _schema_prefixes = frozenset(
                    ("<schema:v1>", "<schema:v2>", "<schema:v2a>", "<schema:full>")
                )
                raw_parts: List[str] = []
                detected_schema_tok: Optional[str] = None
                for b_path in bekern_paths:
                    p_txt = Path(b_path).read_text(encoding="utf-8").strip()
                    if not p_txt:
                        continue
                    # Strip any leading <schema:*> token from every per-system file so
                    # multi-system pages (s00..sK) never emit duplicate <schema:*> after <sys>.
                    while True:
                        split_p = p_txt.split(None, 1)
                        if not split_p or split_p[0] not in _schema_prefixes:
                            break
                        if detected_schema_tok is None and not raw_parts:
                            detected_schema_tok = (
                                "<schema:v2a>" if split_p[0] == "<schema:v2>" else split_p[0]
                            )
                        p_txt = split_p[1].strip() if len(split_p) > 1 else ""
                    if p_txt:
                        raw_parts.append(p_txt)
                full_text = f" {SYS_TOKEN} ".join(raw_parts)

                if row_layer_mask is not None:
                    layer_mask = int(row_layer_mask) & 0b1111
                elif detected_schema_tok in _bf.SCHEMA_TOKEN_TO_BITS:
                    layer_mask = int(_bf.SCHEMA_TOKEN_TO_BITS[detected_schema_tok])
                elif bekern_version == "v1":
                    layer_mask = int(_bf.SCHEMA_LAYER_BITS["v1"])
                elif bekern_version in ("full", "bekern-full"):
                    layer_mask = int(_bf.SCHEMA_LAYER_BITS["full"])
                else:
                    layer_mask = int(_bf.SCHEMA_LAYER_BITS["v2a"])

                # Always-on defense-in-depth: NEVER allow a pre-bekern-full music row
                # (lacking <schema:full> on bekerns[0]) to train with Layer-3 enabled (layer_mask == 15).
                if raw_parts and detected_schema_tok != "<schema:full>" and (layer_mask & _bf.LAYER_BIT_L3):
                    orig_lm = layer_mask
                    layer_mask = int(layer_mask) & ~int(_bf.LAYER_BIT_L3)  # <= 14 (clears L3 bit0)
                    self._l3_poison_clamped_count += 1
                    if self._l3_poison_clamped_logged < 20 or (self._l3_poison_clamped_count % 500 == 0):
                        self._l3_poison_clamped_logged += 1
                        print(
                            f"[WARN] [UniFullPageDataset] pre-bekern-full L3 poison guard auto-clamped "
                            f"layer_mask {orig_lm}->{layer_mask} for non-<schema:full> music row "
                            f"(domain={domain or 'unknown'}, bv={bekern_version}, detected={detected_schema_tok}, "
                            f"img={Path(img_path).name}, total_clamped={self._l3_poison_clamped_count})",
                            flush=True,
                        )

                if not raw_parts:
                    text_to_enc = ""
                else:
                    if detected_schema_tok in _bf.SCHEMA_TOKEN_TO_BITS:
                        schema_tok = detected_schema_tok
                    elif bekern_version == "v1" or layer_mask == _bf.SCHEMA_LAYER_BITS["v1"]:
                        schema_tok = "<schema:v1>"
                    else:
                        schema_tok = "<schema:v2a>"
                    text_to_enc = f"{schema_tok} {full_text}".strip()

                enc = _bf.encode_bekern_full_sequence(
                    text_to_enc,
                    add_bos_eos=True,
                )
                raw_ids = enc["music_ids"]
                ids = _cap_token_ids(raw_ids, self.max_seq_len)
                if len(ids) < len(raw_ids):
                    self._cap_truncated_count += 1
                    _eos_drop = bool(raw_ids and int(raw_ids[-1]) == int(EOS_ID))
                    if _eos_drop:
                        self._eos_truncated_count += 1
                    _sample_stream_telemetry["seq_truncated"] = True
                    _sample_stream_telemetry["eos_truncated"] = _eos_drop
                    if self._cap_truncated_logged < 10 or (self._cap_truncated_count % 500 == 0):
                        self._cap_truncated_logged += 1
                        print(
                            f"[WARN] [UniFullPageDataset] sequence truncated "
                            f"(orig_len={len(raw_ids)} > max_seq_len={self.max_seq_len}, "
                            f"eos_dropped={_eos_drop}, domain={domain or 'unknown'}, "
                            f"img={Path(img_path).name}, total_truncated={self._cap_truncated_count}, "
                            f"total_eos_truncated={self._eos_truncated_count})",
                            flush=True,
                        )
                else:
                    _sample_stream_telemetry["seq_truncated"] = False
                    _sample_stream_telemetry["eos_truncated"] = False
                max_open_pos = max(0, len(ids) - 1)
                tb_in_list: List[int] = []
                tb_tgt_list: List[int] = []
                for span, meta in zip(enc["text_spans"], enc["text_span_meta"]):
                    if int(meta.get("music_open_idx", -1)) >= max_open_pos:
                        continue
                    if len(span) >= 2:
                        tb_in_list.extend(span[:-1])
                        tb_tgt_list.extend(span[1:])
                # Span-granular L_text <= 1536 sampling is enforced in pack_l3_text_spans_cpu
                # without raw byte-level pre-slicing so (open_positions[k], spans_b[k]) stay 1:1.

                cached_seq = np.asarray(ids, dtype=_SEQ_CACHE_DTYPE)
                cached_extra = (
                    layer_mask,
                    np.asarray(tb_in_list, dtype=_SEQ_CACHE_DTYPE),
                    np.asarray(tb_tgt_list, dtype=_SEQ_CACHE_DTYPE),
                )
                self._seq_cache[sample_idx] = cached_seq
                self._bf_extra_cache[sample_idx] = cached_extra

            cached_lm, cached_tbi, cached_tbt = cached_extra
            out_sample: Dict[str, Any] = {
                "image": img_t,
                "seq": torch.from_numpy(cached_seq).to(torch.long),
                "sample_id": sample_id,
                "kind": "fullpage",
                "domain": domain,
                "bekern_version": bekern_version,
                "layer_mask": int(cached_lm),
                "text_byte_in": torch.from_numpy(cached_tbi).to(torch.long),
                "text_byte_tgt": torch.from_numpy(cached_tbt).to(torch.long),
                "stream_telemetry": _sample_stream_telemetry,
            }
            if row_trust_meta is not None:
                tm = build_mplm_trust_mask(
                    out_sample["seq"],
                    trust_mask=row_trust_meta.get("trust_mask"),
                    trusted_measures=row_trust_meta.get("trusted_measures"),
                    bekern_full=True,
                )
                if tm is not None:
                    out_sample["trust_mask"] = tm
            if row_soft_meta is not None:
                stw = build_soft_mplm_token_weights(
                    out_sample["seq"],
                    soft_token_weights=row_soft_meta.get("soft_token_weights", row_soft_meta.get("token_weights")),
                    soft_measure_weights=row_soft_meta.get("soft_measure_weights", row_soft_meta.get("measure_scores")),
                    token_logprobs=row_soft_meta.get("token_logprobs"),
                    prefix_ok=bool(row_soft_meta.get("prefix_ok", True)),
                    bekern_full=True,
                )
                if stw is not None:
                    out_sample["soft_token_weights"] = stw
            if row_mask_expr:
                out_sample["mask_expressive_ce"] = True
            if row_prose_gt_boxes is not None:
                out_sample["prose_gt_boxes"] = row_prose_gt_boxes
            if paired_img_t is not None:
                out_sample["paired_image"] = paired_img_t
            if self.gear2_cotrain_prob > 0.0:
                out_sample["scale_id"] = int(gear2_scale_id)
                out_sample["y_range_norm"] = [float(gear2_y_range[0]), float(gear2_y_range[1])]
            return out_sample

        _inline_v2_text = gear2_sliced_bekern_text if gear2_sliced_bekern_text is not None else jit_bekern_text
        if _inline_v2_text is not None:
            _toks = [t for t in _inline_v2_text.split() if not t.startswith("<schema:")]
            _toks = _maybe_canonicalize_voices(_toks, self.canonicalize_voices)
            raw_ids = encode_uni(_toks, add_bos_eos=True)
            ids = _cap_token_ids(raw_ids, self.max_seq_len)
            if len(ids) < len(raw_ids):
                self._cap_truncated_count += 1
                _eos_drop = bool(raw_ids and int(raw_ids[-1]) == int(EOS_ID))
                if _eos_drop:
                    self._eos_truncated_count += 1
                _sample_stream_telemetry["seq_truncated"] = True
                _sample_stream_telemetry["eos_truncated"] = _eos_drop
                if self._cap_truncated_logged < 10 or (self._cap_truncated_count % 500 == 0):
                    self._cap_truncated_logged += 1
                    print(
                        f"[WARN] [UniFullPageDataset] sequence truncated "
                        f"(orig_len={len(raw_ids)} > max_seq_len={self.max_seq_len}, "
                        f"eos_dropped={_eos_drop}, domain={domain or 'unknown'}, "
                        f"img={Path(img_path).name}, total_truncated={self._cap_truncated_count}, "
                        f"total_eos_truncated={self._eos_truncated_count})",
                        flush=True,
                    )
            else:
                _sample_stream_telemetry["seq_truncated"] = False
                _sample_stream_telemetry["eos_truncated"] = False
            cached_seq = np.asarray(ids, dtype=_SEQ_CACHE_DTYPE)
        else:
            cached_seq = self._seq_cache.get(sample_idx)
            if cached_seq is None:
                stitched: List[str] = []
                for s_idx, b_path in enumerate(bekern_paths):
                    if s_idx > 0:
                        stitched.append(SYS_TOKEN)
                    stitched.extend(data.load_bekern(b_path))
                stitched = _maybe_canonicalize_voices(stitched, self.canonicalize_voices)
                raw_ids = encode_uni(stitched, add_bos_eos=True)
                ids = _cap_token_ids(raw_ids, self.max_seq_len)
                if len(ids) < len(raw_ids):
                    self._cap_truncated_count += 1
                    _eos_drop = bool(raw_ids and int(raw_ids[-1]) == int(EOS_ID))
                    if _eos_drop:
                        self._eos_truncated_count += 1
                    _sample_stream_telemetry["seq_truncated"] = True
                    _sample_stream_telemetry["eos_truncated"] = _eos_drop
                    if self._cap_truncated_logged < 10 or (self._cap_truncated_count % 500 == 0):
                        self._cap_truncated_logged += 1
                        print(
                            f"[WARN] [UniFullPageDataset] sequence truncated "
                            f"(orig_len={len(raw_ids)} > max_seq_len={self.max_seq_len}, "
                            f"eos_dropped={_eos_drop}, domain={domain or 'unknown'}, "
                            f"img={Path(img_path).name}, total_truncated={self._cap_truncated_count}, "
                            f"total_eos_truncated={self._eos_truncated_count})",
                            flush=True,
                        )
                else:
                    _sample_stream_telemetry["seq_truncated"] = False
                    _sample_stream_telemetry["eos_truncated"] = False
                cached_seq = np.asarray(ids, dtype=_SEQ_CACHE_DTYPE)
                self._seq_cache[sample_idx] = cached_seq
        out_sample = {
            "image": img_t,
            "seq": torch.from_numpy(cached_seq).to(torch.long),
            "sample_id": sample_id,
            "kind": "fullpage",
            "domain": domain,
            "bekern_version": bekern_version,
            "stream_telemetry": _sample_stream_telemetry,
        }
        if row_trust_meta is not None:
            tm = build_mplm_trust_mask(
                out_sample["seq"],
                trust_mask=row_trust_meta.get("trust_mask"),
                trusted_measures=row_trust_meta.get("trusted_measures"),
                bekern_full=False,
            )
            if tm is not None:
                out_sample["trust_mask"] = tm
        if row_soft_meta is not None:
            stw = build_soft_mplm_token_weights(
                out_sample["seq"],
                soft_token_weights=row_soft_meta.get("soft_token_weights", row_soft_meta.get("token_weights")),
                soft_measure_weights=row_soft_meta.get("soft_measure_weights", row_soft_meta.get("measure_scores")),
                token_logprobs=row_soft_meta.get("token_logprobs"),
                prefix_ok=bool(row_soft_meta.get("prefix_ok", True)),
                bekern_full=False,
            )
            if stw is not None:
                out_sample["soft_token_weights"] = stw
        if row_mask_expr:
            out_sample["mask_expressive_ce"] = True
        if row_prose_gt_boxes is not None:
            out_sample["prose_gt_boxes"] = row_prose_gt_boxes
        if paired_img_t is not None:
            out_sample["paired_image"] = paired_img_t
        if self.gear2_cotrain_prob > 0.0:
            out_sample["scale_id"] = int(gear2_scale_id)
            out_sample["y_range_norm"] = [float(gear2_y_range[0]), float(gear2_y_range[1])]
        return out_sample


STRATIFIED_FULLPAGE_WEIGHTS: Dict[str, float] = {
    "legacy_printed": 0.34,
    "multi_renderer_printed": 0.28,
    "rare_printed": 0.06,
    "synth_hw": 0.26,
    "real_hw": 0.06,
}


def classify_fullpage_bucket(img_path: Any, domain: str = "") -> str:
    """Classify a full-page sample into one of the 5 domain/renderer stratification buckets."""
    dom = str(domain or "").strip().lower()
    p_str = str(img_path).replace("\\", "/").lower()
    if (
        dom in ("real_hw", "real_hw_archival", "real_hw_stitched", "real_hw_gold")
        or "real_hw" in p_str
        or "debussy" in p_str
    ):
        return "real_hw"
    if (
        dom in ("hw", "synth_hw", "synth_hw_8plus", "synth_hw_3plus", "synth_hw_1_2", "hw_sim")
        or "hw-sim-v04" in p_str
        or "hw-sim-v05" in p_str
        or "hw-sim" in p_str
        or "hw_sim" in p_str
    ):
        return "synth_hw"
    if "c-8vb" in p_str or "c_8vb" in p_str or "rare" in p_str or dom == "rare_printed":
        return "rare_printed"
    if (
        "verovio" in p_str
        or "osmd" in p_str
        or "spacing" in p_str
        or "corpus100k" in p_str
        or dom == "multi_renderer_printed"
    ):
        return "multi_renderer_printed"
    return "legacy_printed"


def compute_epoch_repeat_stats(indices: Sequence[int]) -> Dict[str, Any]:
    """Compute per-image repeat statistics for an epoch index stream (VARIANCE.md §5.1)."""
    if not indices:
        return {
            "total_draws": 0,
            "unique_images": 0,
            "max_repeats": 0,
            "mean_repeats": 0.0,
            "over_4x_images": 0,
        }
    counts: Dict[int, int] = {}
    for idx in indices:
        i = int(idx)
        counts[i] = counts.get(i, 0) + 1
    vals = list(counts.values())
    max_r = max(vals)
    over_4 = sum(1 for v in vals if v > 4)
    return {
        "total_draws": len(indices),
        "unique_images": len(counts),
        "max_repeats": int(max_r),
        "mean_repeats": float(len(indices)) / float(len(counts)),
        "over_4x_images": int(over_4),
    }


def _extract_work_key(entry: Any) -> str:
    """Extract canonical work key for inverse-frequency sampling.

    Priority: ``xml_ref.sha256`` || ``source_sha256`` || ``piece_key`` || image stem.
    """
    meta: Optional[Dict[str, Any]] = None
    img_p: Any = ""
    if isinstance(entry, dict):
        meta = entry
        img_p = entry.get("image", "")
    elif isinstance(entry, (tuple, list)) and len(entry) > 0:
        img_p = entry[0]
        if len(entry) > 5 and isinstance(entry[5], dict):
            meta = entry[5]
    if meta is not None:
        xml_ref = meta.get("xml_ref")
        if isinstance(xml_ref, dict):
            sha = str(xml_ref.get("sha256") or "").strip()
            if sha:
                return f"xml_sha256:{sha}"
        for k in ("source_sha256", "piece_key"):
            val = str(meta.get(k) or "").strip()
            if val:
                return f"{k}:{val}"
    stem = Path(str(img_p)).stem if img_p else ""
    return f"stem:{stem}"


class StratifiedFullPageSampler:
    """5-bucket domain/renderer-stratified epoch index sampler for ``UniFullPageDataset``."""

    def __init__(
        self,
        pairs: Sequence[Tuple[Any, ...]],
        weights: Optional[Dict[str, float]] = None,
        epoch_size: Optional[int] = None,
        max_image_repeats: int = 0,
        repeat_cap_exempt_buckets: Optional[Sequence[str]] = None,
        work_freq_alpha: float = 0.5,
    ) -> None:
        self.num_samples = len(pairs)
        self.raw_epoch_size = int(epoch_size) if epoch_size is not None else self.num_samples
        self.max_image_repeats = max(0, int(max_image_repeats))
        self.repeat_cap_exempt_buckets: frozenset[str] = frozenset(repeat_cap_exempt_buckets or ())
        self.work_freq_alpha: float = max(0.0, float(work_freq_alpha))
        self._bucket_decks: Dict[str, List[int]] = {}
        self._bucket_cursors: Dict[str, int] = {}
        raw_weights = dict(STRATIFIED_FULLPAGE_WEIGHTS if weights is None else weights)
        self.buckets: Dict[str, List[int]] = {k: [] for k in raw_weights}
        self._row_work_keys: List[str] = []
        work_counts: Dict[str, int] = {}
        for idx, entry in enumerate(pairs):
            if isinstance(entry, dict):
                img_p = entry["image"]
                dom = str(entry.get("domain", "") or "")
            else:
                img_p = entry[0]
                dom = str(entry[2]) if len(entry) > 2 else ""
            bname = classify_fullpage_bucket(img_p, dom)
            self.buckets.setdefault(bname, []).append(idx)
            wkey = _extract_work_key(entry)
            self._row_work_keys.append(wkey)
            work_counts[wkey] = work_counts.get(wkey, 0) + 1
        if self.work_freq_alpha > 0.0:
            self._row_weights: List[float] = [
                float(work_counts[wkey]) ** (-self.work_freq_alpha)
                for wkey in self._row_work_keys
            ]
        else:
            self._row_weights = [1.0] * len(pairs)
        active = {k: raw_weights.get(k, 0.0) for k, idxs in self.buckets.items() if idxs and raw_weights.get(k, 0.0) > 0.0}
        w_sum = sum(active.values())
        if w_sum <= 0.0:
            non_empty = [k for k, idxs in self.buckets.items() if idxs]
            self.active_weights: Dict[str, float] = {k: 1.0 / max(1, len(non_empty)) for k in non_empty}
        else:
            self.active_weights = {k: v / w_sum for k, v in active.items()}
        self._finalize_epoch_size()

    def _finalize_epoch_size(self) -> None:
        quotas = self._compute_quotas(apply_repeat_cap=True)
        self.epoch_size = int(sum(quotas.values()))

    def bucket_counts(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self.buckets.items()}

    def _compute_quotas(self, *, apply_repeat_cap: bool = True) -> Dict[str, int]:
        raw_es = int(getattr(self, "raw_epoch_size", getattr(self, "epoch_size", 0)))
        if raw_es <= 0 or not self.active_weights:
            return {}
        quotas: Dict[str, int] = {}
        for k, w in self.active_weights.items():
            quotas[k] = max(1, int(round(raw_es * w))) if raw_es >= len(self.active_weights) else 0
        diff = raw_es - sum(quotas.values())
        if diff != 0:
            order = sorted(self.active_weights.keys(), key=lambda b: self.active_weights[b], reverse=True)
            step = 1 if diff > 0 else -1
            rem = abs(diff)
            i = 0
            while rem > 0:
                bk = order[i % len(order)]
                if step > 0 or quotas[bk] > 1:
                    quotas[bk] += step
                    rem -= 1
                i += 1
                if i > len(order) * (rem + 2):
                    break
        cap = int(getattr(self, "max_image_repeats", 0))
        exempt = getattr(self, "repeat_cap_exempt_buckets", ()) or ()
        if apply_repeat_cap and cap > 0:
            for k in list(quotas.keys()):
                if k in exempt:
                    continue
                n_pool = len(self.buckets.get(k, ()))
                if n_pool > 0:
                    quotas[k] = min(quotas[k], n_pool * cap)
                else:
                    quotas[k] = 0
        return quotas

    def compute_repeat_stats(self) -> Dict[str, Any]:
        """Compute per-bucket and overall repeat statistics (VARIANCE.md §5.1)."""
        raw_quotas = self._compute_quotas(apply_repeat_cap=False)
        eff_quotas = self._compute_quotas(apply_repeat_cap=True)
        per_bucket: Dict[str, Dict[str, Any]] = {}
        capped_buckets: Dict[str, Dict[str, Any]] = {}
        max_uncapped = 0
        max_eff = 0
        total_eff = 0
        total_unique = 0
        for k, q_raw in raw_quotas.items():
            n_pool = len(self.buckets.get(k, ()))
            q_eff = eff_quotas.get(k, 0)
            if n_pool <= 0:
                continue
            r_raw = (q_raw + n_pool - 1) // n_pool if q_raw > 0 else 0
            r_eff = (q_eff + n_pool - 1) // n_pool if q_eff > 0 else 0
            max_uncapped = max(max_uncapped, r_raw)
            max_eff = max(max_eff, r_eff)
            total_eff += q_eff
            total_unique += min(n_pool, q_eff)
            info = {
                "pool_size": int(n_pool),
                "uncapped_quota": int(q_raw),
                "effective_quota": int(q_eff),
                "uncapped_max_repeats": int(r_raw),
                "effective_max_repeats": int(r_eff),
            }
            per_bucket[k] = info
            if q_eff < q_raw:
                capped_buckets[k] = info
        return {
            "max_image_repeats_cap": int(getattr(self, "max_image_repeats", 0)),
            "raw_epoch_size": int(getattr(self, "raw_epoch_size", self.epoch_size)),
            "effective_epoch_size": int(total_eff),
            "unique_images_sampled": int(total_unique),
            "uncapped_max_repeats": int(max_uncapped),
            "effective_max_repeats": int(max_eff),
            "per_bucket": per_bucket,
            "capped_buckets": capped_buckets,
        }

    def reset_decks(self) -> None:
        """Reset persistent per-bucket cyclic decks and cursors."""
        self._bucket_decks = {}
        self._bucket_cursors = {}

    def _draw_from_deck(self, bucket_name: str, q: int, rng: random.Random) -> List[int]:
        """Draw ``q`` indices from ``bucket_name``.

        When ``work_freq_alpha > 0`` and rows in the bucket have non-uniform work
        frequencies (``w_row = n_work ** (-work_freq_alpha)``), uses low-variance
        systematic weighted resampling (water-fill capped at ``max_image_repeats``
        when active) to lift Kish ESS without discarding multi-style renders.
        Otherwise uses a persistent shuffled cyclic deck (``max - min <= 1``).
        """
        pool = self.buckets.get(bucket_name, ())
        n_pool = len(pool)
        if q <= 0 or n_pool == 0:
            return []

        alpha = float(getattr(self, "work_freq_alpha", 0.0))
        row_weights = getattr(self, "_row_weights", None)
        if alpha > 0.0 and row_weights is not None and len(row_weights) > 0:
            pool_w = [float(row_weights[idx]) if idx < len(row_weights) else 1.0 for idx in pool]
            w_min = min(pool_w)
            w_max = max(pool_w)
            if w_max > w_min * (1.0 + 1e-9):
                order = list(range(n_pool))
                rng.shuffle(order)
                ordered_idx = [pool[i] for i in order]
                ordered_w = [pool_w[i] for i in order]
                w_total = sum(ordered_w)
                if w_total > 0.0:
                    targets = [float(q) * (w / w_total) for w in ordered_w]
                    cap = int(getattr(self, "max_image_repeats", 0))
                    exempt = getattr(self, "repeat_cap_exempt_buckets", ()) or ()
                    if cap > 0 and bucket_name not in exempt:
                        cap_f = float(cap)
                        # Water-filling redistribution so every target_i <= cap while sum(targets) == q.
                        for _ in range(8):
                            excess = 0.0
                            free_w = 0.0
                            for i, t in enumerate(targets):
                                if t > cap_f:
                                    excess += t - cap_f
                                    targets[i] = cap_f
                                elif t < cap_f - 1e-9:
                                    free_w += ordered_w[i]
                            if excess <= 1e-9 or free_w <= 0.0:
                                break
                            for i, t in enumerate(targets):
                                if t < cap_f - 1e-9:
                                    targets[i] = t + excess * (ordered_w[i] / free_w)
                    # Low-variance 1D systematic resampling
                    u = rng.random()
                    out: List[int] = []
                    cum = targets[0]
                    cursor = 0
                    for step in range(int(q)):
                        pos_val = float(step) + u
                        while cursor + 1 < n_pool and cum <= pos_val:
                            cursor += 1
                            cum += targets[cursor]
                        out.append(ordered_idx[cursor])
                    return out

        decks = getattr(self, "_bucket_decks", None)
        if decks is None:
            decks = {}
            self._bucket_decks = decks
        cursors = getattr(self, "_bucket_cursors", None)
        if cursors is None:
            cursors = {}
            self._bucket_cursors = cursors

        out = []
        need = int(q)
        deck = decks.get(bucket_name)
        pos = cursors.get(bucket_name, 0)
        while need > 0:
            if not deck or pos >= len(deck):
                deck = list(pool)
                rng.shuffle(deck)
                decks[bucket_name] = deck
                pos = 0
            avail = len(deck) - pos
            take = need if need <= avail else avail
            out.extend(deck[pos : pos + take])
            pos += take
            need -= take
        cursors[bucket_name] = pos
        return out

    def sample_epoch(self, rng: random.Random) -> List[int]:
        quotas = self._compute_quotas(apply_repeat_cap=True)
        if not quotas:
            return []
        out: List[int] = []
        for k, q in quotas.items():
            if q <= 0:
                continue
            out.extend(self._draw_from_deck(k, q, rng))
        rng.shuffle(out)
        return out


_CANONICAL_PORTRAIT_ASPECT_THRESHOLDS: Tuple[float, ...] = (0.65, 0.74, 0.79)
_CANONICAL_LANDSCAPE_ASPECT_THRESHOLDS: Tuple[float, ...] = (1.0 / 0.79, 1.0 / 0.74, 1.0 / 0.65)


def _canonical_aspect_bin(aspect: float, is_land: bool) -> int:
    """Map ``(aspect=W/H, is_land)`` to a canonical aspect bin matching ``FIXED_HW_BUCKETS``."""
    if not is_land:
        for b, thr in enumerate(_CANONICAL_PORTRAIT_ASPECT_THRESHOLDS):
            if aspect <= thr:
                return b
        return len(_CANONICAL_PORTRAIT_ASPECT_THRESHOLDS)
    offset = len(_CANONICAL_PORTRAIT_ASPECT_THRESHOLDS) + 1
    for b, thr in enumerate(_CANONICAL_LANDSCAPE_ASPECT_THRESHOLDS):
        if aspect < thr:
            return offset + b
    return offset + len(_CANONICAL_LANDSCAPE_ASPECT_THRESHOLDS)


def build_aspect_len_buckets(
    pairs: Sequence[Tuple[Any, ...]],
    batch_size: int,
) -> Tuple[List[int], List[int], int]:
    """Compute 2D ``(aspect_bucket_id, bekern_bytes, n_buckets)`` metadata for full-page pairs.

    Probes image headers and bekern byte sizes in parallel (preserving exact deterministic
    ``0..n-1`` order via ``ThreadPoolExecutor.map``) and assigns samples to canonical
    aspect bins aligned with ``FIXED_HW_BUCKETS`` (narrow / A4 / US-Letter / wide for both
    portrait and landscape), compacted to contiguous bucket IDs.
    """
    n_samples = len(pairs)
    if n_samples == 0:
        return [], [], 1

    def _probe_one(entry: Any) -> Tuple[int, int]:
        if isinstance(entry, dict):
            img_p = entry["image"]
            bek_p = entry.get("bekerns", ())
        else:
            img_p = entry[0]
            bek_p = entry[1]
        sz = _fast_image_size(img_p)
        if sz is not None and sz[1] > 0:
            w_i, h_i = sz
            aspect = float(w_i) / float(h_i)
            is_land = w_i > h_i
        else:
            aspect = 0.75
            is_land = False
        raw_bin = _canonical_aspect_bin(aspect, is_land)
        b_sz = _fast_bekern_bytes(bek_p)
        return raw_bin, b_sz

    n_workers = min(16, max(1, os.cpu_count() or 4), n_samples)
    if n_workers > 1 and n_samples >= 32:
        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="aspect_probe") as ex:
            probed = list(ex.map(_probe_one, pairs))
    else:
        probed = [_probe_one(entry) for entry in pairs]

    raw_bins = [r_bin for r_bin, _ in probed]
    sample_bytes = [b_sz for _, b_sz in probed]
    unique_bins = sorted(set(raw_bins))
    bin_remap = {rb: cid for cid, rb in enumerate(unique_bins)}
    sample_bucket_id = [bin_remap[rb] for rb in raw_bins]
    return sample_bucket_id, sample_bytes, max(1, len(unique_bins))


def _normalize_aspect_len_buckets(
    aspect_len_buckets: Any,
    batch_size: int,
) -> Tuple[List[int], List[int], int]:
    """Normalize ``aspect_len_buckets`` (dataset, pairs, dict, or tuple) to ``(bucket_ids, bytes, n_buckets)``."""
    if isinstance(aspect_len_buckets, dict):
        b_ids = list(aspect_len_buckets["sample_bucket_id"])
        s_bytes = list(aspect_len_buckets["sample_bytes"])
        n_b = int(aspect_len_buckets.get("n_buckets", (max(b_ids) + 1) if b_ids else 1))
        return b_ids, s_bytes, max(1, n_b)
    if isinstance(aspect_len_buckets, (tuple, list)) and len(aspect_len_buckets) in (2, 3) and (
        len(aspect_len_buckets[0]) == 0 or isinstance(aspect_len_buckets[0][0], int)
    ):
        b_ids = list(aspect_len_buckets[0])
        s_bytes = list(aspect_len_buckets[1])
        n_b = int(aspect_len_buckets[2]) if len(aspect_len_buckets) == 3 else ((max(b_ids) + 1) if b_ids else 1)
        return b_ids, s_bytes, max(1, n_b)
    pairs = getattr(aspect_len_buckets, "pairs", aspect_len_buckets)
    return build_aspect_len_buckets(pairs, batch_size=batch_size)


def build_2d_batches_with_neg_guard(
    epoch_indices: Sequence[int],
    sample_bucket_id: Sequence[int],
    sample_bytes: Sequence[int],
    n_buckets: int,
    batch_size: int,
    length_window: int = 64,
    shuffle: bool = True,
    rng: Optional[random.Random] = None,
) -> List[List[int]]:
    """Build 2D (aspect, length)-bucketed batches with a ``neg_control`` spread guard.

    Guarantees at most 1 zero-byte (``sample_bytes[idx] == 0``) ``neg_control`` row per
    batch whenever mathematically feasible (``n_neg <= ceil(n_pos / (batch_size - 1))``),
    so optimizers like ``BatchedMuon`` never take a full-strength step on an all-``<eos>`` batch.
    """
    r = rng if rng is not None else random.Random()
    bs = max(1, int(batch_size))
    mega_w = max(bs, int(length_window))
    nb = max(1, int(n_buckets))

    pos_per_bucket: List[List[int]] = [[] for _ in range(nb)]
    neg_per_bucket: List[List[int]] = [[] for _ in range(nb)]
    for idx in epoch_indices:
        bid = int(sample_bucket_id[idx])
        if bid < 0 or bid >= nb:
            bid = 0
        if int(sample_bytes[idx]) <= 0:
            neg_per_bucket[bid].append(idx)
        else:
            pos_per_bucket[bid].append(idx)

    # Balance excess zero-byte neg_control rows across buckets so each bucket stays
    # within its <=1-neg-per-batch capacity whenever total positive items allow it.
    overflow_neg: List[int] = []
    if bs >= 2:
        max_neg_cap = [
            ((len(pos_per_bucket[b]) + bs - 2) // (bs - 1)) if pos_per_bucket[b] else 0
            for b in range(nb)
        ]
        for b in range(nb):
            if shuffle and len(neg_per_bucket[b]) > 1:
                r.shuffle(neg_per_bucket[b])
            if len(neg_per_bucket[b]) > max_neg_cap[b]:
                overflow_neg.extend(neg_per_bucket[b][max_neg_cap[b] :])
                neg_per_bucket[b] = neg_per_bucket[b][: max_neg_cap[b]]
        if overflow_neg:
            if shuffle:
                r.shuffle(overflow_neg)
            for b in range(nb):
                spare = max_neg_cap[b] - len(neg_per_bucket[b])
                if spare > 0 and overflow_neg:
                    take = min(spare, len(overflow_neg))
                    neg_per_bucket[b].extend(overflow_neg[:take])
                    del overflow_neg[:take]

    batches: List[List[int]] = []
    for b in range(nb):
        pos_b = pos_per_bucket[b]
        neg_b = neg_per_bucket[b]
        if not pos_b and not neg_b:
            continue
        if shuffle:
            r.shuffle(pos_b)
            r.shuffle(neg_b)
        # Mega-window length sort on positive (non-empty notation) rows.
        sorted_pos: List[int] = []
        for start in range(0, len(pos_b), mega_w):
            chunk = pos_b[start : start + mega_w]
            chunk.sort(key=lambda i: sample_bytes[i])
            sorted_pos.extend(chunk)

        k_neg = len(neg_b)
        if k_neg == 0 or bs == 1:
            combined = sorted_pos + neg_b
            for j in range(0, len(combined), bs):
                batches.append(combined[j : j + bs])
            continue

        # Distribute k_neg zero-byte rows at <= 1 per batch across n_b batches,
        # placing them on the lowest-sample_bytes positive slots to minimize decoder padding.
        n_b = max(k_neg, (len(sorted_pos) + k_neg + bs - 1) // bs)
        if sorted_pos:
            n_pos = len(sorted_pos)
            slot_scores: List[Tuple[int, int]] = []
            for s in range(n_b):
                lo = (s * n_pos) // n_b
                hi = max(lo + 1, ((s + 1) * n_pos) // n_b)
                s_max_b = max(sample_bytes[sorted_pos[p]] for p in range(lo, min(hi, n_pos)))
                slot_scores.append((s_max_b, s))
            slot_scores.sort()
            neg_slots = set(s for _, s in slot_scores[:k_neg])
        else:
            neg_slots = set(range(k_neg))
        pos_budgets = [(bs - 1) if (slot in neg_slots) else bs for slot in range(n_b)]
        excess = sum(pos_budgets) - len(sorted_pos)
        for slot in range(n_b - 1, -1, -1):
            if excess <= 0:
                break
            min_pos = 1 if (slot in neg_slots and len(sorted_pos) >= k_neg) else 0
            reducible = max(0, pos_budgets[slot] - min_pos)
            dec = min(reducible, excess)
            pos_budgets[slot] -= dec
            excess -= dec

        pos_cursor = 0
        neg_cursor = 0
        for slot in range(n_b):
            take_pos = pos_budgets[slot]
            batch = sorted_pos[pos_cursor : pos_cursor + take_pos]
            pos_cursor += take_pos
            if slot in neg_slots and neg_cursor < k_neg:
                batch.append(neg_b[neg_cursor])
                neg_cursor += 1
            if batch:
                batches.append(batch)

    # Fallback only if mathematically total_neg > ceil(total_pos / (bs - 1)).
    if overflow_neg:
        for j in range(0, len(overflow_neg), bs):
            batches.append(overflow_neg[j : j + bs])

    if shuffle:
        r.shuffle(batches)
    return batches


def _dl_worker_init_fn(worker_id: int, base_seed: int = 42) -> None:
    """Per-worker DataLoader init: cap OpenMP to 1, disable OpenCV thread pool (0), and set RNG seeds."""
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    if _cv2 is not None:
        try:
            _cv2.setNumThreads(0)
        except Exception:
            pass
    w_seed = (int(base_seed) + int(worker_id)) % (2**32)
    random.seed(w_seed)
    np.random.seed(w_seed)
    torch.manual_seed(w_seed)


class MultiScaleBatchSampler:
    """Batch sampler that assigns one shared ``target_dim`` to every item in a batch.

    Yields lists of ``(sample_idx, target_dim)`` tuples so ``UniFullPageDataset``
    resizes all batch items to the exact same resolution with zero white-pad waste
    and full thread/worker safety. When ``aspect_len_buckets`` metadata is provided
    (dataset with ``.pairs``, dict, or ``(bucket_ids, sample_bytes[, n_buckets])``),
    groups batches in 2D ``(aspect, length)`` buckets with a ``neg_control`` spread
    guard (``<= 1`` zero-byte row per batch).
    """

    def __init__(
        self,
        num_samples: int,
        batch_size: int,
        base_dim: int,
        shuffle: bool = True,
        seed: Optional[int] = None,
        stratified_sampler: Optional[StratifiedFullPageSampler] = None,
        aspect_len_buckets: Optional[Any] = None,
        length_window: Optional[int] = None,
        fixed_hw_buckets: bool = False,
    ) -> None:
        self.num_samples = int(num_samples)
        self.batch_size = max(1, int(batch_size))
        self.base_dim = int(base_dim)
        self.shuffle = bool(shuffle)
        self.fixed_hw_buckets = bool(fixed_hw_buckets)
        self._rng = random.Random(seed) if seed is not None else None
        self.stratified_sampler = stratified_sampler
        eff_window = (
            max(256, 32 * self.batch_size)
            if length_window is None
            else int(length_window)
        )
        self._length_window = max(self.batch_size, eff_window)
        self._use_2d_buckets = False
        self._sample_bucket_id: List[int] = []
        self._sample_bytes: List[int] = []
        self._n_buckets: int = 1
        if aspect_len_buckets is not None and self.batch_size >= 2:
            b_ids, s_bytes, n_b = _normalize_aspect_len_buckets(aspect_len_buckets, self.batch_size)
            if len(b_ids) >= self.num_samples and len(s_bytes) >= self.num_samples:
                self._sample_bucket_id = b_ids
                self._sample_bytes = s_bytes
                self._n_buckets = n_b
                self._use_2d_buckets = True

    def __len__(self) -> int:
        n = self.stratified_sampler.epoch_size if self.stratified_sampler is not None else self.num_samples
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[List[Tuple[int, int]]]:
        r = self._rng if self._rng is not None else random.Random()
        if self.stratified_sampler is not None:
            indices = self.stratified_sampler.sample_epoch(r)
        else:
            indices = list(range(self.num_samples))
            if self.shuffle and not self._use_2d_buckets:
                r.shuffle(indices)
        if self._use_2d_buckets:
            batches = build_2d_batches_with_neg_guard(
                indices,
                self._sample_bucket_id,
                self._sample_bytes,
                self._n_buckets,
                batch_size=self.batch_size,
                length_window=self._length_window,
                shuffle=self.shuffle,
                rng=r,
            )
            for batch_idx in batches:
                batch_dim = _sample_weighted_fullpage_dim(
                    self.base_dim, rng=self._rng, fixed_hw_buckets=self.fixed_hw_buckets
                )
                yield [(idx, batch_dim) for idx in batch_idx]
        else:
            for i in range(0, len(indices), self.batch_size):
                batch_idx = indices[i : i + self.batch_size]
                batch_dim = _sample_weighted_fullpage_dim(
                    self.base_dim, rng=self._rng, fixed_hw_buckets=self.fixed_hw_buckets
                )
                yield [(idx, batch_dim) for idx in batch_idx]


FIXED_HW_BUCKETS: Tuple[Tuple[int, int], ...] = (
    # Portrait (H >= W)
    (896, 640),
    (1024, 768),
    (1024, 832),
    (1152, 832),
    (1152, 896),
    (1280, 960),
    (1280, 1024),
    (1408, 1024),
    (1408, 1152),
    (1536, 896),
    (1536, 1088),
    (1536, 1152),
    (1536, 1280),
    # Landscape (W > H)
    (640, 896),
    (768, 1024),
    (832, 1024),
    (832, 1152),
    (896, 1152),
    (960, 1280),
    (1024, 1280),
    (1024, 1408),
    (1152, 1408),
    (896, 1536),
    (1088, 1536),
    (1152, 1536),
    (1280, 1536),
)

FIXED_STRIP_W_BUCKETS: Tuple[int, ...] = (512, 768, 1024, 1280, 1536, 2048)


def _snap_to_fixed_hw_bucket(h: int, w: int) -> Tuple[int, int]:
    """Snap ``(h, w)`` up to the smallest enclosing canonical bucket.

    For strip batches (``h <= 256``), preserves mult-16 height and snaps width to
    ``FIXED_STRIP_W_BUCKETS`` (avoiding 3x+ vertical padding waste). For full pages,
    snaps to the smallest enclosing ``FIXED_HW_BUCKETS`` entry; if ``(h, w)`` exceeds
    every canonical bucket, falls back to multiple-of-64 ceiling padding.
    """
    if int(h) <= 256:
        pad_h = _round_mult16(int(h), min_val=16)
        for bw in FIXED_STRIP_W_BUCKETS:
            if bw >= int(w):
                return pad_h, bw
        pad_w = max(64, ((int(w) + 63) // 64) * 64)
        return pad_h, pad_w
    is_portrait = h >= w
    enclosing = [
        (bh, bw) for bh, bw in FIXED_HW_BUCKETS if bh >= h and bw >= w
    ]
    if enclosing:
        enclosing.sort(
            key=lambda hw: (
                hw[0] * hw[1],
                0 if (hw[0] >= hw[1]) == is_portrait else 1,
                hw[0],
                hw[1],
            )
        )
        return enclosing[0]
    pad_h = max(64, ((int(h) + 63) // 64) * 64)
    pad_w = max(64, ((int(w) + 63) // 64) * 64)
    return pad_h, pad_w


def _split_text_byte_spans_cpu(
    in_list: Sequence[int],
    tgt_list: Sequence[int],
    pad_id: int,
    bos_id: int,
    eos_id: int,
) -> List[Tuple[List[int], List[int]]]:
    """Split flat concatenated ``[TEXT_BOS, b1..., TEXT_BOS, c1...]`` into per-span ``(in, tgt)`` lists."""
    n = min(len(in_list), len(tgt_list))
    spans: List[Tuple[List[int], List[int]]] = []
    cur_start: Optional[int] = None
    for idx in range(n):
        iv = int(in_list[idx])
        tv = int(tgt_list[idx])
        if iv == pad_id or tv == pad_id:
            if cur_start is not None and idx > cur_start:
                spans.append((list(in_list[cur_start:idx]), list(tgt_list[cur_start:idx])))
                cur_start = None
            break
        if iv == bos_id:
            if cur_start is not None and idx > cur_start:
                spans.append((list(in_list[cur_start:idx]), list(tgt_list[cur_start:idx])))
            cur_start = idx
        if tv == eos_id and cur_start is not None:
            spans.append((list(in_list[cur_start : idx + 1]), list(tgt_list[cur_start : idx + 1])))
            cur_start = None
    if cur_start is not None and n > cur_start:
        spans.append((list(in_list[cur_start:n]), list(tgt_list[cur_start:n])))
    return spans


def pack_l3_text_spans_cpu(
    tgt_ids_cpu: torch.Tensor,
    lm_vals: Optional[Sequence[int]],
    samples_tbi: Sequence[Any],
    samples_tbt: Sequence[Any],
    max_text_len: int = 1536,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], List[int], int]:
    """Pre-pack Layer-3 UTF-8 text spans on CPU inside ``collate_uni_batch``.

    Matches ``UniOMRv2Net.compute_loss``'s on-the-fly span packer bit-for-bit so
    ``compute_loss`` runs with zero GPU->CPU syncs and zero mid-forward H2D copies.
    """
    import bekern_full as _bf

    open_ids = _bf.TEXT_SPAN_OPEN_TOKEN_IDS
    text_pad = _bf.TEXT_PAD_ID
    text_bos = _bf.TEXT_BOS_ID
    text_eos = _bf.TEXT_EOS_ID
    l3_bit = _bf.LAYER_BIT_L3

    bsz_tb = min(int(tgt_ids_cpu.shape[0]), len(samples_tbi), len(samples_tbt))
    l3_indices: List[int] = []
    rows_in: List[List[int]] = []
    rows_tgt: List[List[int]] = []
    rows_rope: List[List[int]] = []
    rows_open: List[List[int]] = []
    rows_span: List[List[int]] = []
    rows_off: List[List[int]] = []
    max_rope_pos = 0

    for b in range(bsz_tb):
        if lm_vals is not None:
            if (int(lm_vals[b]) & l3_bit) == 0:
                continue
        raw_in = samples_tbi[b]
        raw_tgt = samples_tbt[b]
        if raw_in is None or raw_tgt is None:
            continue
        in_list = raw_in.tolist() if isinstance(raw_in, torch.Tensor) else list(raw_in)
        tgt_list = raw_tgt.tolist() if isinstance(raw_tgt, torch.Tensor) else list(raw_tgt)
        if not in_list or not tgt_list:
            continue
        spans_b = _split_text_byte_spans_cpu(in_list, tgt_list, text_pad, text_bos, text_eos)
        if not spans_b:
            continue
        tgt_row = tgt_ids_cpu[b].tolist()
        open_positions = [pos for pos, tid in enumerate(tgt_row) if tid in open_ids]
        n_pairs = min(len(open_positions), len(spans_b))
        if n_pairs <= 0:
            continue
        # Span-granular L_text <= max_text_len (default 1536) sampling preserving exact
        # (open_positions[k], spans_b[k]) pairing without mid-span byte truncation.
        eff_max_text = int(max_text_len)
        total_span_bytes = sum(len(spans_b[k][0]) for k in range(n_pairs))
        if eff_max_text > 0 and total_span_bytes > eff_max_text:
            order = list(range(n_pairs))
            random.shuffle(order)
            chosen_ks: List[int] = []
            used_bytes = 0
            for k in order:
                lk = len(spans_b[k][0])
                if used_bytes + lk <= eff_max_text:
                    chosen_ks.append(k)
                    used_bytes += lk
            if not chosen_ks:
                # Single span exceeds max_text_len; keep the shortest span truncated cleanly.
                shortest_k = min(range(n_pairs), key=lambda kk: len(spans_b[kk][0]))
                chosen_ks = [shortest_k]
            chosen_ks.sort()
        else:
            chosen_ks = list(range(n_pairs))
        r_in: List[int] = []
        r_tgt: List[int] = []
        r_rope: List[int] = []
        r_open: List[int] = []
        r_span: List[int] = []
        r_off: List[int] = []
        for out_span_idx, k in enumerate(chosen_ks):
            op = int(open_positions[k])
            s_in, s_tgt = spans_b[k]
            if eff_max_text > 0 and len(chosen_ks) == 1 and len(s_in) > eff_max_text:
                s_in = s_in[:eff_max_text]
                s_tgt = s_tgt[:eff_max_text]
            lk = len(s_in)
            base = op + 1
            if base + lk > max_rope_pos:
                max_rope_pos = base + lk
            r_in.extend(s_in)
            r_tgt.extend(s_tgt)
            r_rope.extend(range(base, base + lk))
            r_open.extend([op] * lk)
            r_span.extend([out_span_idx] * lk)
            r_off.extend(range(lk))
        if r_in:
            l3_indices.append(b)
            rows_in.append(r_in)
            rows_tgt.append(r_tgt)
            rows_rope.append(r_rope)
            rows_open.append(r_open)
            rows_span.append(r_span)
            rows_off.append(r_off)

    if not l3_indices:
        return None, None, [], 0

    b_l3 = len(l3_indices)
    l_max = max(len(r) for r in rows_in)
    l_pad = ((l_max + 7) // 8) * 8 if b_l3 > 1 else l_max
    in_mat: List[List[int]] = []
    tgt_mat: List[List[int]] = []
    rope_mat: List[List[int]] = []
    open_mat: List[List[int]] = []
    span_mat: List[List[int]] = []
    off_mat: List[List[int]] = []
    for i in range(b_l3):
        pad_n = l_pad - len(rows_in[i])
        if pad_n > 0:
            in_mat.append(rows_in[i] + [text_pad] * pad_n)
            tgt_mat.append(rows_tgt[i] + [text_pad] * pad_n)
            rope_mat.append(rows_rope[i] + [0] * pad_n)
            open_mat.append(rows_open[i] + [0] * pad_n)
            span_mat.append(rows_span[i] + [-1] * pad_n)
            off_mat.append(rows_off[i] + [0] * pad_n)
        else:
            in_mat.append(rows_in[i])
            tgt_mat.append(rows_tgt[i])
            rope_mat.append(rows_rope[i])
            open_mat.append(rows_open[i])
            span_mat.append(rows_span[i])
            off_mat.append(rows_off[i])

    meta_t = torch.tensor(
        [in_mat, tgt_mat, rope_mat, open_mat, span_mat, off_mat],
        dtype=torch.long,
    )
    idx_t = torch.tensor(l3_indices, dtype=torch.long)
    return meta_t, idx_t, l3_indices, max_rope_pos


_MPLM_BAR_TOK_NAMES = frozenset({
    "bar",
    "bar-double",
    "bar-light-heavy",
    "bar-repeat-left",
    "bar-repeat-right",
    "=",
    "==",
})


def build_mplm_trust_mask(
    seq_ids: Union[torch.Tensor, Sequence[int]],
    *,
    trust_mask: Optional[Union[torch.Tensor, Sequence[Any]]] = None,
    trusted_measures: Optional[Sequence[Any]] = None,
    bekern_full: bool = False,
) -> Optional[torch.Tensor]:
    """Build a boolean per-token trust mask aligned to ``seq_ids`` (``<bos> ... <eos>``) for EXP-U05 M-PLM.

    Returns ``None`` when neither ``trust_mask`` nor ``trusted_measures`` is provided.
    Untrusted tokens (``False``) remain in ``tgt_in`` for full autoregressive prefix context
    while their ``tgt_out`` targets are masked to ``PAD_ID`` during CE loss computation.
    """
    if trust_mask is None and trusted_measures is None:
        return None
    seq_t = seq_ids if isinstance(seq_ids, torch.Tensor) else torch.as_tensor(seq_ids, dtype=torch.long)
    t_len = int(seq_t.shape[0])
    if t_len == 0:
        return torch.empty(0, dtype=torch.bool)

    if trust_mask is not None:
        raw = (
            trust_mask.to(dtype=torch.bool)
            if isinstance(trust_mask, torch.Tensor)
            else torch.tensor([bool(v) for v in trust_mask], dtype=torch.bool)
        )
        out = torch.zeros(t_len, dtype=torch.bool)
        out[0] = True  # <bos> position
        if int(raw.shape[0]) == t_len:
            out.copy_(raw)
        elif int(raw.shape[0]) == t_len - 1:
            out[1:] = raw
        else:
            n_copy = min(t_len, int(raw.shape[0]))
            out[:n_copy] = raw[:n_copy]
        return out

    # Derive token-level trust mask from 0-based `trusted_measures` indices or `[lo, hi]` inclusive spans
    allowed_measures: Set[int] = set()
    for item in trusted_measures or ():
        if isinstance(item, int):
            allowed_measures.add(int(item))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            lo, hi = int(item[0]), int(item[1])
            for m_i in range(lo, hi + 1):
                allowed_measures.add(m_i)
        elif isinstance(item, dict) and "start" in item and "end" in item:
            for m_i in range(int(item["start"]), int(item["end"]) + 1):
                allowed_measures.add(m_i)

    if bekern_full:
        import bekern_full as _bf

        tok2id = _bf.FULL_TOKEN_TO_ID
        bos_id, eos_id, sys_id, pad_id = _bf.BOS_ID, _bf.EOS_ID, _bf.SYS_ID, _bf.PAD_ID
        schema_ids = set(_bf.SCHEMA_TOKEN_IDS)
    else:
        tok2id = data.TOKEN_TO_ID
        bos_id, eos_id, sys_id, pad_id = BOS_ID, EOS_ID, SYS_ID, PAD_ID
        schema_ids = set()

    bar_ids = {int(tok2id[name]) for name in _MPLM_BAR_TOK_NAMES if name in tok2id}
    out = torch.zeros(t_len, dtype=torch.bool)
    cur_meas = 0
    seq_list = seq_t.tolist()
    for pos, tid in enumerate(seq_list):
        if tid == bos_id or tid == eos_id or tid == sys_id or tid in schema_ids:
            out[pos] = True
            continue
        if tid == pad_id:
            out[pos] = False
            continue
        if cur_meas in allowed_measures:
            out[pos] = True
        if tid in bar_ids:
            cur_meas += 1
    return out


def build_soft_mplm_token_weights(
    seq: torch.Tensor,
    *,
    soft_token_weights: Optional[Sequence[float]] = None,
    soft_measure_weights: Optional[Sequence[float]] = None,
    token_logprobs: Optional[Sequence[float]] = None,
    prefix_ok: bool = True,
    bekern_full: bool = True,
) -> Optional[torch.Tensor]:
    """Build a 1D float32 ``[T]`` soft M-PLM token weight tensor aligned to ``seq`` (incl. ``<bos>``)."""
    t_len = int(seq.shape[0])
    if t_len <= 0:
        return None
    if soft_token_weights is not None:
        raw = (
            soft_token_weights.to(dtype=torch.float32)
            if isinstance(soft_token_weights, torch.Tensor)
            else torch.tensor([float(v) for v in soft_token_weights], dtype=torch.float32)
        ).clamp(0.0, 1.0)
        out = torch.zeros(t_len, dtype=torch.float32)
        out[0] = 1.0
        if int(raw.shape[0]) == t_len:
            out.copy_(raw)
        elif int(raw.shape[0]) == t_len - 1:
            out[1:] = raw
        else:
            n_copy = min(t_len, int(raw.shape[0]))
            out[:n_copy] = raw[:n_copy]
        return out
    if soft_measure_weights is None and token_logprobs is None:
        return None
    import soft_mplm_weights as _mplm

    id2tok: Optional[Dict[int, str]] = None
    if bekern_full:
        import bekern_full as _bf
        id2tok = _bf.FULL_ID_TO_TOKEN
    else:
        id2tok = {int(v): str(k) for k, v in data.TOKEN_TO_ID.items()}
    seq_list = seq.tolist()
    if token_logprobs is not None:
        lp_len = len(token_logprobs)
        if lp_len == t_len:
            w_list = _mplm.compute_soft_mplm_weights(
                seq_list, token_logprobs=token_logprobs, prefix_ok=prefix_ok, id2tok=id2tok
            )
            return torch.tensor(w_list, dtype=torch.float32).clamp(0.0, 1.0)
        elif lp_len == t_len - 1:
            w_tail = _mplm.compute_soft_mplm_weights(
                seq_list[1:], token_logprobs=token_logprobs, prefix_ok=prefix_ok, id2tok=id2tok
            )
            return torch.tensor([1.0] + list(w_tail), dtype=torch.float32).clamp(0.0, 1.0)
        else:
            n_m = min(t_len - 1, lp_len)
            w_tail = _mplm.compute_soft_mplm_weights(
                seq_list[1 : 1 + n_m], token_logprobs=list(token_logprobs)[:n_m], prefix_ok=prefix_ok, id2tok=id2tok
            )
            out = torch.zeros(t_len, dtype=torch.float32)
            out[0] = 1.0
            out[1 : 1 + len(w_tail)] = torch.tensor(w_tail, dtype=torch.float32).clamp(0.0, 1.0)
            return out
    w_tail = _mplm.compute_soft_mplm_weights(
        seq_list[1:], measure_scores=soft_measure_weights, prefix_ok=prefix_ok, id2tok=id2tok
    )
    return torch.tensor([1.0] + list(w_tail), dtype=torch.float32).clamp(0.0, 1.0)


def collate_uni_batch(
    samples: Sequence[Dict[str, Any]],
    fixed_hw_buckets: bool = False,
    max_seq_len: Optional[int] = None,
) -> Dict[str, Any]:
    """Pad variable-resolution images (white paper=1.0 or 255) and sequences (``PAD_ID``)."""
    B = len(samples)
    raw_max_h = max(int(s["image"].shape[1]) for s in samples)
    raw_max_w = max(int(s["image"].shape[2]) for s in samples)
    if fixed_hw_buckets:
        max_h, max_w = _snap_to_fixed_hw_bucket(raw_max_h, raw_max_w)
    else:
        max_h = _round_mult16(raw_max_h, min_val=16)
        max_w = _round_mult16(raw_max_w, min_val=16)
    raw_max_t = max(int(s["seq"].shape[0]) for s in samples)
    if fixed_hw_buckets:
        t_dec = max(1, raw_max_t - 1)
        t_pad = ((t_dec + 63) // 64) * 64
        if max_seq_len is not None and int(max_seq_len) >= 2:
            t_pad = min(t_pad, max(1, int(max_seq_len) - 1))
        max_t = max(raw_max_t, t_pad + 1)
    else:
        max_t = raw_max_t

    is_u8 = B > 0 and samples[0]["image"].dtype == torch.uint8
    fast_single_img = (
        B == 1
        and int(samples[0]["image"].shape[1]) == max_h
        and int(samples[0]["image"].shape[2]) == max_w
        and samples[0]["image"].dtype in (torch.uint8, torch.float32)
    )
    if fast_single_img:
        images = samples[0]["image"].unsqueeze(0)
        pad_val: Any = 255 if is_u8 else 1.0
    elif is_u8:
        images = torch.empty((B, 3, max_h, max_w), dtype=torch.uint8)
        pad_val = 255
    else:
        images = torch.empty((B, 3, max_h, max_w), dtype=torch.float32)
        pad_val = 1.0
    has_bekern_full = any("layer_mask" in s for s in samples)
    seq_pad_id = PAD_ID
    if has_bekern_full:
        import bekern_full as _bf

        seq_pad_id = _bf.PAD_ID
    seqs = torch.empty((B, max_t), dtype=torch.long)
    sample_ids: List[str] = []
    domains: List[str] = []
    bekern_versions: List[str] = []
    orig_hw: List[Tuple[int, int]] = []
    orig_seq_len: List[int] = []
    for i, s in enumerate(samples):
        im = s["image"]
        _, h, w = im.shape
        if not fast_single_img:
            images[i, :, :h, :w] = im
            if w < max_w:
                images[i, :, :h, w:] = pad_val
            if h < max_h:
                images[i, :, h:, :] = pad_val
        orig_hw.append((int(h), int(w)))
        sq = s["seq"]
        t_len = int(sq.shape[0])
        seqs[i, :t_len] = sq
        if t_len < max_t:
            seqs[i, t_len:] = seq_pad_id
        orig_seq_len.append(t_len)
        sample_ids.append(str(s.get("sample_id", i)))
        domains.append(str(s.get("domain") or ("hw" if s.get("kind") == "hw_strip" else "printed")))
        bekern_versions.append(str(s.get("bekern_version", "v2a")).strip().lower())

    is_v1_schema = torch.tensor([bv == "v1" for bv in bekern_versions], dtype=torch.bool)
    out_batch: Dict[str, Any] = {
        "images": images,
        "seq": seqs,
        "sample_ids": sample_ids,
        "domains": domains,
        "bekern_versions": bekern_versions,
        "is_v1_schema": is_v1_schema,
        "orig_hw": orig_hw,
        "content_hw_px": torch.tensor(orig_hw, dtype=torch.float32) if orig_hw else torch.zeros((0, 2), dtype=torch.float32),
        "orig_seq_len": orig_seq_len,
        "kind": samples[0].get("kind", "unknown") if B > 0 else "empty",
    }
    if any(s.get("prose_gt_boxes") is not None for s in samples):
        out_batch["prose_gt_boxes"] = [list(s.get("prose_gt_boxes") or []) for s in samples]
    if any(s.get("paired_image") is not None for s in samples):
        paired_imgs = torch.empty((B, 3, max_h, max_w), dtype=images.dtype)
        has_paired = torch.zeros((B,), dtype=torch.bool)
        for i, s in enumerate(samples):
            pim = s.get("paired_image")
            if pim is None:
                pim = s["image"]
            else:
                has_paired[i] = True
            _, ph, pw = pim.shape
            ch = min(max_h, int(ph))
            cw = min(max_w, int(pw))
            paired_imgs[i, :, :ch, :cw] = pim[:, :ch, :cw]
            if cw < max_w:
                paired_imgs[i, :, :ch, cw:] = pad_val
            if ch < max_h:
                paired_imgs[i, :, ch:, :] = pad_val
        out_batch["paired_images"] = paired_imgs
        out_batch["has_paired_image"] = has_paired
    if any(s.get("stream_telemetry") is not None for s in samples):
        out_batch["stream_telemetry"] = [s.get("stream_telemetry") for s in samples]
    if any(s.get("trust_mask") is not None for s in samples):
        trust_masks = torch.ones((B, max_t), dtype=torch.bool)
        for i, s in enumerate(samples):
            t_len = orig_seq_len[i]
            tm = s.get("trust_mask")
            if tm is not None:
                tm_t = tm.to(dtype=torch.bool) if isinstance(tm, torch.Tensor) else torch.as_tensor(tm, dtype=torch.bool)
                n_copy = min(t_len, int(tm_t.shape[0]))
                trust_masks[i, :t_len] = False
                trust_masks[i, :n_copy] = tm_t[:n_copy]
            if t_len < max_t:
                trust_masks[i, t_len:] = False
        out_batch["trust_masks"] = trust_masks
    if any(s.get("soft_token_weights") is not None for s in samples):
        soft_w = torch.ones((B, max_t), dtype=torch.float32)
        for i, s in enumerate(samples):
            t_len = orig_seq_len[i]
            stw = s.get("soft_token_weights")
            if stw is not None:
                stw_t = (
                    stw.to(dtype=torch.float32)
                    if isinstance(stw, torch.Tensor)
                    else torch.as_tensor(stw, dtype=torch.float32)
                ).clamp(0.0, 1.0)
                n_copy = min(t_len, int(stw_t.shape[0]))
                soft_w[i, :t_len] = 0.0
                soft_w[i, :n_copy] = stw_t[:n_copy]
            if t_len < max_t:
                soft_w[i, t_len:] = 0.0
        out_batch["soft_token_weights"] = soft_w
    if any("mask_expressive_ce" in s for s in samples):
        out_batch["mask_expressive_ce"] = torch.tensor(
            [bool(s.get("mask_expressive_ce", False)) for s in samples],
            dtype=torch.bool,
        )
    if any("scale_id" in s for s in samples):
        out_batch["scale_id"] = torch.tensor(
            [int(s.get("scale_id", 0)) for s in samples],
            dtype=torch.long,
        )
        out_batch["y_range_norm"] = torch.tensor(
            [list(s.get("y_range_norm", (0.0, 1.0))) for s in samples],
            dtype=torch.float32,
        )
    if has_bekern_full:
        lm_vals: List[int] = []
        for i, s in enumerate(samples):
            if "layer_mask" in s and s["layer_mask"] is not None:
                lm_vals.append(int(s["layer_mask"]))
            else:
                bv = bekern_versions[i]
                lm_vals.append(
                    int(_bf.SCHEMA_LAYER_BITS.get(bv, _bf.SCHEMA_LAYER_BITS["v2a"]))
                )
        out_batch["layer_masks"] = torch.tensor(lm_vals, dtype=torch.long)

        max_txt = 0
        for s in samples:
            tbi = s.get("text_byte_in")
            if tbi is not None:
                max_txt = max(max_txt, int(len(tbi)))
        if max_txt > 0:
            tb_inputs = torch.full((B, max_txt), _bf.TEXT_PAD_ID, dtype=torch.long)
            tb_targets = torch.full((B, max_txt), _bf.TEXT_PAD_ID, dtype=torch.long)
            for i, s in enumerate(samples):
                tbi = s.get("text_byte_in")
                tbt = s.get("text_byte_tgt")
                if tbi is not None and len(tbi) > 0:
                    t_in = tbi if isinstance(tbi, torch.Tensor) else torch.as_tensor(tbi, dtype=torch.long)
                    tb_inputs[i, : int(t_in.shape[0])] = t_in
                if tbt is not None and len(tbt) > 0:
                    t_tg = tbt if isinstance(tbt, torch.Tensor) else torch.as_tensor(tbt, dtype=torch.long)
                    tb_targets[i, : int(t_tg.shape[0])] = t_tg
            out_batch["text_byte_inputs"] = tb_inputs
            out_batch["text_byte_targets"] = tb_targets
            l3_meta, l3_idx, l3_idx_list, l3_max_rope = pack_l3_text_spans_cpu(
                seqs[:, :-1],
                lm_vals,
                [s.get("text_byte_in") for s in samples],
                [s.get("text_byte_tgt") for s in samples],
            )
            out_batch["l3_packed_meta"] = l3_meta
            out_batch["l3_packed_indices"] = l3_idx
            out_batch["l3_packed_indices_list"] = l3_idx_list
            out_batch["l3_max_rope_pos"] = l3_max_rope
        else:
            out_batch["text_byte_inputs"] = None
            out_batch["text_byte_targets"] = None
            out_batch["l3_packed_meta"] = None
            out_batch["l3_packed_indices"] = None
            out_batch["l3_packed_indices_list"] = []
            out_batch["l3_max_rope_pos"] = 0
    return out_batch


def unpack_collated_batch(batch: Dict[str, Any], fallback_kind: str) -> List[Dict[str, Any]]:
    """Unpack a collated batch back into unpadded per-sample dicts (prevents double-padding)."""
    B_loc = int(batch["images"].shape[0])
    orig_hw = batch.get("orig_hw")
    orig_seq_len = batch.get("orig_seq_len")
    domains = batch.get("domains")
    bekern_versions = batch.get("bekern_versions")
    layer_masks = batch.get("layer_masks")
    tb_inputs = batch.get("text_byte_inputs")
    tb_targets = batch.get("text_byte_targets")
    trust_masks = batch.get("trust_masks")
    soft_token_weights = batch.get("soft_token_weights")
    mask_expr_ce = batch.get("mask_expressive_ce")
    prose_gt_boxes = batch.get("prose_gt_boxes")
    paired_images = batch.get("paired_images")
    has_paired_image = batch.get("has_paired_image")
    stream_telemetry = batch.get("stream_telemetry")
    out: List[Dict[str, Any]] = []
    for i in range(B_loc):
        im = batch["images"][i]
        if orig_hw is not None and i < len(orig_hw):
            oh, ow = orig_hw[i]
            im = im[:, : int(oh), : int(ow)]
        sq = batch["seq"][i]
        if orig_seq_len is not None and i < len(orig_seq_len):
            sq = sq[: int(orig_seq_len[i])]
        else:
            non_pad = (sq != PAD_ID).nonzero(as_tuple=False)
            if non_pad.numel() > 0:
                sq = sq[: int(non_pad[-1].item()) + 1]
        item: Dict[str, Any] = {
            "image": im,
            "seq": sq,
            "sample_id": batch["sample_ids"][i],
            "kind": fallback_kind,
            "domain": domains[i] if (domains is not None and i < len(domains)) else ("hw" if fallback_kind == "hw_strip" else "printed"),
            "bekern_version": bekern_versions[i] if (bekern_versions is not None and i < len(bekern_versions)) else "v2a",
        }
        if isinstance(trust_masks, torch.Tensor) and i < int(trust_masks.shape[0]):
            item["trust_mask"] = trust_masks[i, : int(sq.shape[0])]
        if isinstance(soft_token_weights, torch.Tensor) and i < int(soft_token_weights.shape[0]):
            item["soft_token_weights"] = soft_token_weights[i, : int(sq.shape[0])]
        if isinstance(mask_expr_ce, torch.Tensor) and i < int(mask_expr_ce.shape[0]):
            if bool(mask_expr_ce[i].item()):
                item["mask_expressive_ce"] = True
        if prose_gt_boxes is not None and i < len(prose_gt_boxes):
            item["prose_gt_boxes"] = prose_gt_boxes[i]
        if (
            isinstance(paired_images, torch.Tensor)
            and isinstance(has_paired_image, torch.Tensor)
            and i < int(paired_images.shape[0])
            and bool(has_paired_image[i].item())
        ):
            pim = paired_images[i]
            if orig_hw is not None and i < len(orig_hw):
                oh, ow = orig_hw[i]
                pim = pim[:, : int(oh), : int(ow)]
            item["paired_image"] = pim
        if stream_telemetry is not None and i < len(stream_telemetry) and stream_telemetry[i] is not None:
            item["stream_telemetry"] = stream_telemetry[i]
        if layer_masks is not None and i < int(layer_masks.shape[0]):
            import bekern_full as _bf

            item["layer_mask"] = int(layer_masks[i].item())
            if isinstance(tb_inputs, torch.Tensor) and isinstance(tb_targets, torch.Tensor):
                tbi_row = tb_inputs[i]
                tbt_row = tb_targets[i]
                non_tpad = (tbi_row != _bf.TEXT_PAD_ID).nonzero(as_tuple=False)
                t_end = int(non_tpad[-1].item()) + 1 if non_tpad.numel() > 0 else 0
                item["text_byte_in"] = tbi_row[:t_end]
                item["text_byte_tgt"] = tbt_row[:t_end]
            else:
                item["text_byte_in"] = torch.empty(0, dtype=torch.long)
                item["text_byte_tgt"] = torch.empty(0, dtype=torch.long)
        out.append(item)
    return out


def _fast_image_size(path: Any) -> Optional[Tuple[int, int]]:
    """Header-only ``(W, H)`` image dimension probe (None on failure)."""
    try:
        with Image.open(path) as im:
            w, h = im.size
            return int(w), int(h)
    except Exception:
        return None


def _fast_image_is_landscape(path: Any) -> Optional[bool]:
    """Header-only orientation probe (True if W > H, False if H >= W, None on failure)."""
    sz = _fast_image_size(path)
    if sz is None:
        return None
    return bool(sz[0] > sz[1])


def _fast_bekern_bytes(bek_part: Any) -> int:
    """Fast stat-only total byte size of a sample's bekern file(s) for sequence-length bucketing."""
    total = 0
    paths = bek_part if isinstance(bek_part, (list, tuple)) else (bek_part,)
    for p in paths:
        try:
            total += int(os.path.getsize(p))
        except OSError:
            pass
    return total


class AsyncThreadPrefetcher:
    """Lightweight infinite multi-threaded batch prefetcher (zero Windows spawn overhead).

    Prefetches ``prefetch_batches`` (default 3) batches ahead using a background
    ``ThreadPoolExecutor``. Because PIL/OpenCV image decode/resize and NumPy augmentation
    release the Python GIL, this overlaps CPU I/O + augmentation with GPU compute
    without duplicating dataset state across spawned processes. For ``multi_scale``
    ``UniFullPageDataset``, samples a single shared ``target_dim`` per batch.
    When ``batch_size >= 2`` on ``UniFullPageDataset``, uses 2D Aspect (up to 4
    quantile bins per orientation) + ``bekern_bytes`` length-sorted mega-batches
    (``window=64``) to minimize both image and decoder token padding waste.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        shuffle: bool = True,
        pin_memory: bool = False,
        max_workers: int = 6,
        prefetch_batches: int = 3,
        collate_fn: Any = collate_uni_batch,
        seed: Optional[int] = None,
        stratified_sampler: Optional[StratifiedFullPageSampler] = None,
        length_window: int = 64,
        fixed_hw_buckets: bool = False,
    ) -> None:
        self.dataset = dataset
        self.n_samples = len(dataset)  # type: ignore[arg-type]
        if self.n_samples <= 0:
            raise ValueError("AsyncThreadPrefetcher requires a non-empty dataset")
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.pin_memory = bool(pin_memory)
        self.max_workers = max(1, int(max_workers))
        self.prefetch_batches = max(6, min(16, max(int(prefetch_batches), self.max_workers * 2)))
        self.fixed_hw_buckets = bool(fixed_hw_buckets)
        ds_max_seq = getattr(dataset, "max_seq_len", None)
        if self.fixed_hw_buckets and collate_fn is collate_uni_batch:
            self.collate_fn = lambda batch_samples: collate_uni_batch(
                batch_samples, fixed_hw_buckets=True, max_seq_len=ds_max_seq
            )
        else:
            self.collate_fn = collate_fn
        self._rng = random.Random(seed) if seed is not None else random.Random()
        self._stratified_sampler = stratified_sampler
        self._length_window = max(self.batch_size, int(length_window))
        self._is_multiscale_fp = bool(
            getattr(dataset, "multi_scale", False)
            and hasattr(dataset, "fullpage_max_dim")
        )
        self._use_2d_buckets = bool(
            self.batch_size >= 2
            and isinstance(dataset, UniFullPageDataset)
            and hasattr(dataset, "pairs")
            and len(dataset.pairs) >= 2  # type: ignore[attr-defined]
        )
        self._sample_bucket_id: List[int] = [0] * self.n_samples
        self._sample_bytes: List[int] = [0] * self.n_samples
        self._n_buckets: int = 1
        self._batches: List[List[int]] = []
        self._batch_pos: int = 0
        if self._use_2d_buckets:
            (
                self._sample_bucket_id,
                self._sample_bytes,
                self._n_buckets,
            ) = build_aspect_len_buckets(dataset.pairs, batch_size=self.batch_size)  # type: ignore[attr-defined]
        self._order: List[int] = []
        self._pos: int = 0
        self._closed: bool = False
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="uni_prefetch",
        )
        self._queue: deque[Future[Dict[str, Any]]] = deque()
        for _ in range(self.prefetch_batches):
            self._enqueue_one()

    def _build_2d_batches(self, epoch_indices: List[int]) -> List[List[int]]:
        return build_2d_batches_with_neg_guard(
            epoch_indices,
            self._sample_bucket_id,
            self._sample_bytes,
            self._n_buckets,
            batch_size=self.batch_size,
            length_window=self._length_window,
            shuffle=self.shuffle,
            rng=self._rng,
        )

    def _next_batch_spec(self) -> List[Any]:
        if self._use_2d_buckets:
            if self._batch_pos >= len(self._batches):
                if self._stratified_sampler is not None:
                    epoch_indices = self._stratified_sampler.sample_epoch(self._rng)
                else:
                    epoch_indices = list(range(self.n_samples))
                self._batches = self._build_2d_batches(epoch_indices)
                self._batch_pos = 0
            idxs = self._batches[self._batch_pos]
            self._batch_pos += 1
        else:
            if self._pos >= len(self._order):
                if self._stratified_sampler is not None:
                    self._order = self._stratified_sampler.sample_epoch(self._rng)
                else:
                    self._order = list(range(self.n_samples))
                    if self.shuffle:
                        self._rng.shuffle(self._order)
                self._pos = 0
            end = min(self._pos + self.batch_size, len(self._order))
            idxs = self._order[self._pos : end]
            self._pos = end
        if self._is_multiscale_fp:
            batch_dim = _sample_weighted_fullpage_dim(
                int(getattr(self.dataset, "fullpage_max_dim")),
                rng=self._rng,
                fixed_hw_buckets=self.fixed_hw_buckets,
            )
            return [(i, batch_dim) for i in idxs]
        return idxs

    def _load_batch(self, spec: List[Any]) -> Dict[str, Any]:
        samples = [self.dataset[item] for item in spec]
        # Never call .pin_memory() from background threads on Windows WDDM:
        # cudaHostAlloc takes a global CUDA driver lock and stalls the main GPU thread.
        return self.collate_fn(samples)

    def _enqueue_one(self) -> None:
        if not self._closed:
            spec = self._next_batch_spec()
            self._queue.append(self._executor.submit(self._load_batch, spec))

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return self

    def __next__(self) -> Dict[str, Any]:
        if self._closed:
            raise StopIteration
        if not self._queue:
            self._enqueue_one()
        fut = self._queue.popleft()
        self._enqueue_one()
        return fut.result()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.clear()
            self._executor.shutdown(wait=False, cancel_futures=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _make_synthetic_batch(
    curriculum: str,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    step: int = 0,
    with_uv: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Generate deterministic synthetic strip/fullpage batch for dry-run & smoke tests."""
    g = torch.Generator(device="cpu").manual_seed(1337 + step)
    if curriculum == "strip":
        H, W = 128, 384
    elif curriculum == "fullpage":
        H, W = 384, 288
    else:  # mixed
        H, W = (128, 384) if (step % 2 == 0) else (384, 288)

    images = torch.rand((batch_size, 3, H, W), generator=g).to(device)
    # Valid bekern token IDs in [0, len(data.VOCAB)-1], plus occasional <sys> on fullpage
    max_tok = len(data.VOCAB)
    body = torch.randint(0, max_tok, (batch_size, seq_len - 2), generator=g)
    if curriculum in ("fullpage", "mixed") and seq_len > 6:
        body[:, seq_len // 2] = SYS_ID
    bos = torch.full((batch_size, 1), BOS_ID, dtype=torch.long)
    eos = torch.full((batch_size, 1), EOS_ID, dtype=torch.long)
    seq = torch.cat([bos, body, eos], dim=1).to(device)

    uv_target: Optional[torch.Tensor] = None
    if with_uv:
        ys = torch.linspace(0.0, 1.0, H // 16).view(1, 1, H // 16, 1).expand(batch_size, 1, H // 16, W // 16)
        xs = torch.linspace(0.0, 1.0, W // 16).view(1, 1, 1, W // 16).expand(batch_size, 1, H // 16, W // 16)
        valid = torch.ones((batch_size, 1, H // 16, W // 16))
        uv_target = torch.cat([xs, ys, valid], dim=1).to(device)
    return images, seq, uv_target


# ---------------------------------------------------------------------------
# Evaluation Metrics (Levenshtein Token SER, Token F1, System Count, Speed)
# ---------------------------------------------------------------------------

def levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Exact Levenshtein edit distance between two token sequences."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        ref, hyp = hyp, ref
        n, m = m, n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            a = prev[j] + 1
            b = curr[j - 1] + 1
            c = prev[j - 1] + cost
            curr[j] = a if a <= b and a <= c else (b if b <= c else c)
        prev, curr = curr, prev
    return prev[m]


def compute_token_f1(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[float, float, float]:
    """Multiset precision, recall, and F1 over token sequences."""
    c_ref = Counter(ref)
    c_hyp = Counter(hyp)
    overlap = sum((c_ref & c_hyp).values())
    n_hyp = len(hyp)
    n_ref = len(ref)
    if n_hyp == 0 and n_ref == 0:
        return 1.0, 1.0, 1.0
    prec = overlap / n_hyp if n_hyp > 0 else 0.0
    rec = overlap / n_ref if n_ref > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return prec, rec, f1


@torch.no_grad()
def eval_dataset(
    model: UniOMRNet,
    val_samples: Any,
    device: torch.device,
    max_len: int = 256,
    batch_size: int = 4,
    use_bf16: bool = False,
) -> Dict[str, Any]:
    """Evaluate ``model`` with KV-cached ``generate()`` on held-out strips or full pages.

    Computes Levenshtein Token SER, multiset Token F1, exact ``<sys>`` count
    accuracy, mean tokens/sec, and mean ``InkTokenRouter`` compression.
    """
    was_training = model.training
    model.eval()

    if isinstance(val_samples, Dataset):
        eval_ds: Dataset = val_samples
        if batch_size > 1 and hasattr(val_samples, "pairs") and len(val_samples) > 1:  # type: ignore[arg-type]
            sort_keys: List[Tuple[int, int, int]] = []
            for idx, entry in enumerate(val_samples.pairs):  # type: ignore[attr-defined]
                is_land = 1 if _fast_image_is_landscape(entry[0]) else 0
                bek_part = entry[1]
                try:
                    if isinstance(bek_part, (list, tuple)):
                        seq_len_est = sum(len(data.load_bekern(p)) for p in bek_part)
                    else:
                        seq_len_est = len(data.load_bekern(bek_part))
                except Exception:
                    seq_len_est = 0
                sort_keys.append((is_land, seq_len_est, idx))
            sort_keys.sort()
            eval_ds = Subset(val_samples, [idx for _, _, idx in sort_keys])
        loader = DataLoader(
            eval_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_uni_batch,
            pin_memory=(device.type == "cuda"),
        )
    elif isinstance(val_samples, DataLoader):
        loader = val_samples
    else:
        sample_list = list(val_samples)
        if not sample_list:
            if was_training:
                model.train()
            return {
                "n_samples": 0,
                "ser": 0.0,
                "mean_sample_ser": 0.0,
                "token_f1": 0.0,
                "token_precision": 0.0,
                "token_recall": 0.0,
                "sys_count_exact": 0.0,
                "tokens_per_sec": 0.0,
                "mean_compression_x": 0.0,
                "ink_recall": 0.0,
            }
        if batch_size > 1 and len(sample_list) > 1:
            sample_list = sorted(
                sample_list,
                key=lambda s: (
                    1 if int(s["image"].shape[2]) > int(s["image"].shape[1]) else 0,
                    int(s["seq"].shape[0]),
                ),
            )
        loader = [
            collate_uni_batch(sample_list[i : i + batch_size])
            for i in range(0, len(sample_list), batch_size)
        ]

    total_edits = 0
    total_ref_toks = 0
    total_pred_toks = 0
    total_gen_steps = 0
    sample_sers: List[float] = []
    f1s: List[float] = []
    precs: List[float] = []
    recs: List[float] = []
    sys_exact_hits = 0
    n_samples = 0
    compressions: List[float] = []
    ink_recalls: List[float] = []

    use_cuda_bf16 = bool(use_bf16 and device.type == "cuda")
    t_start = time.perf_counter()
    for batch in loader:
        images = _images_to_device_float(
            batch["images"], device, non_blocking=(device.type == "cuda")
        )
        seqs = batch["seq"]
        if use_cuda_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_ids, rinfo = model.generate(images, max_len=max_len, return_info=True)
        else:
            pred_ids, rinfo = model.generate(images, max_len=max_len, return_info=True)
        if device.type == "cuda":
            torch.cuda.synchronize()

        n_in = int(rinfo["n_in"])
        n_out = int(rinfo["n_out"])
        comp = n_in / max(1, n_out)
        ink_rec = float(rinfo.get("ink_recall", 1.0))

        pred_cpu = pred_ids.detach().cpu().tolist()
        ref_cpu = seqs.detach().cpu().tolist()
        for p_row, r_row in zip(pred_cpu, ref_cpu):
            pred_toks = decode_uni(p_row, skip_special=True)
            ref_toks = decode_uni(r_row, skip_special=True)
            edits = levenshtein_distance(ref_toks, pred_toks)
            total_edits += edits
            total_ref_toks += len(ref_toks)
            total_pred_toks += len(pred_toks)
            total_gen_steps += max(1, len(pred_toks) + 1)
            sample_sers.append(edits / max(1, len(ref_toks)))

            p, r, f1 = compute_token_f1(ref_toks, pred_toks)
            precs.append(p)
            recs.append(r)
            f1s.append(f1)

            if pred_toks.count(SYS_TOKEN) == ref_toks.count(SYS_TOKEN):
                sys_exact_hits += 1
            compressions.append(comp)
            ink_recalls.append(ink_rec)
            n_samples += 1

    elapsed = max(1e-6, time.perf_counter() - t_start)
    if was_training:
        model.train()

    return {
        "n_samples": n_samples,
        "ser": round(total_edits / max(1, total_ref_toks), 6),
        "mean_sample_ser": round(float(np.mean(sample_sers)) if sample_sers else 0.0, 6),
        "token_f1": round(float(np.mean(f1s)) if f1s else 0.0, 6),
        "token_precision": round(float(np.mean(precs)) if precs else 0.0, 6),
        "token_recall": round(float(np.mean(recs)) if recs else 0.0, 6),
        "sys_count_exact": round(sys_exact_hits / max(1, n_samples), 6),
        "tokens_per_sec": round(total_gen_steps / elapsed, 2),
        "mean_compression_x": round(float(np.mean(compressions)) if compressions else 0.0, 3),
        "ink_recall": round(float(np.mean(ink_recalls)) if ink_recalls else 0.0, 4),
        "total_edits": total_edits,
        "total_ref_tokens": total_ref_toks,
        "total_pred_tokens": total_pred_toks,
    }


# ---------------------------------------------------------------------------
# Browser Deployment Benchmark
# ---------------------------------------------------------------------------

def run_bench_browser(
    cfg: UniOMRConfig,
    device_str: str = "cpu",
    warmup: int = 1,
    iters: int = 3,
    dec_len: int = 64,
    ar_tokens: int = 32,
) -> Dict[str, Any]:
    """Benchmark parameter counts, quantized sizes, token compression, and latency.

    Includes both parallel teacher-forced latency and real KV-cached
    autoregressive ``ms/token`` on CPU/GPU for honest browser estimates.
    """
    device = torch.device(device_str)
    model = UniOMRNet(cfg).to(device)
    model.eval()

    summary = model.param_summary()
    shapes = [
        ("strip_256x1024", (1, 3, 256, 1024)),
        ("fullpage_1024x768", (1, 3, 1024, 768)),
    ]
    benchmarks: Dict[str, Dict[str, Any]] = {}

    with torch.no_grad():
        tgt = torch.full((1, dec_len), BOS_ID, dtype=torch.long, device=device)
        for name, shape in shapes:
            x = torch.rand(shape, device=device)
            # Warmup parallel forward
            for _ in range(warmup):
                out = model(x, tgt, return_aux=False, return_mtp=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                out = model(x, tgt, return_aux=False, return_mtp=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, iters)

            # Separate encode + KV-cached autoregressive decode timing
            t_enc0 = time.perf_counter()
            mem, _, rinfo_enc = model.encode_image(x, return_aux=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            encode_ms = (time.perf_counter() - t_enc0) * 1000.0

            cur_ids = torch.full((1, 1), BOS_ID, dtype=torch.long, device=device)
            past_kvs: Optional[List[Any]] = None
            t_ar0 = time.perf_counter()
            for _ in range(ar_tokens):
                logits, _, past_kvs = model.decode_tokens(
                    cur_ids,
                    memory=mem if past_kvs is None else None,
                    return_mtp=False,
                    past_kvs=past_kvs,
                    use_cache=True,
                )
                cur_ids = logits[:, -1:, :].argmax(dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ar_total_ms = (time.perf_counter() - t_ar0) * 1000.0
            ar_ms_per_tok = ar_total_ms / max(1, ar_tokens)
            ar_toks_per_sec = 1000.0 / max(1e-6, ar_ms_per_tok)

            rinfo = out["router_info"]
            n_in = int(rinfo["n_in"])
            n_out = int(rinfo["n_out"])
            ratio = n_in / max(1, n_out)
            benchmarks[name] = {
                "input_shape": list(shape),
                "grid_hw": list(rinfo["grid_hw"]),
                "tokens_in": n_in,
                "tokens_out": n_out,
                "compression_x": round(ratio, 3),
                "latency_ms": round(dt_ms, 2),
                "encode_ms": round(encode_ms, 2),
                "ar_ms_per_token": round(ar_ms_per_tok, 3),
                "ar_tokens_per_sec": round(ar_toks_per_sec, 2),
                "uv_skipped": out["uv_pred"] is None,
                "mtp_skipped": len(out["mtp_logits"]) == 0,
            }

    result = {
        "device": str(device),
        "config": asdict(cfg),
        "params": summary,
        "benchmarks": benchmarks,
    }

    print("=" * 78)
    print("UniOMR Browser Deployment Benchmark")
    print("=" * 78)
    print(f"Device              : {device}")
    print(f"Vocab size          : {cfg.vocab_size} (data.VOCAB={len(data.VOCAB)} + PAD/BOS/EOS/<sys>)")
    print(f"Total params (train): {summary['total_params']:,} ({summary['total_params'] / 1e6:.2f}M)")
    print(f"Infer params (core) : {summary['infer_params']:,} ({summary['infer_params'] / 1e6:.2f}M)")
    print(f"  UV aux head       : {summary['uv_aux_params']:,} (0% infer cost)")
    print(f"  MTP-{cfg.mtp_k} aux heads   : {summary['mtp_aux_params']:,} (0% std infer cost)")
    print("-" * 78)
    print(f"Inference Weight Sizes (core {summary['infer_params'] / 1e6:.2f}M params):")
    print(f"  FP32 : {summary['fp32_mb']:6.2f} MB")
    print(f"  FP16 : {summary['fp16_mb']:6.2f} MB")
    print(f"  INT8 : {summary['int8_mb']:6.2f} MB  ({'PASS < 55 MB' if summary['int8_mb'] < 55.0 else 'OVER 55 MB'})")
    print(f"  INT4 : {summary['int4_mb']:6.2f} MB  ({'PASS < 55 MB' if summary['int4_mb'] < 55.0 else 'OVER 55 MB'})")
    print("-" * 78)
    print(
        f"InkTokenRouter (keep_ratio={cfg.keep_ratio:.2f}, bg_summary={cfg.n_bg_summary}, "
        f"dec_len={dec_len}, ar_tokens={ar_tokens}):"
    )
    for name, b in benchmarks.items():
        print(
            f"  {name:18s} | grid {b['grid_hw'][0]:2d}x{b['grid_hw'][1]:2d} | "
            f"tokens {b['tokens_in']:4d} -> {b['tokens_out']:4d} ({b['compression_x']:.2f}x) | "
            f"fwd {b['latency_ms']:7.2f} ms | enc {b['encode_ms']:6.1f} ms | "
            f"KV-AR {b['ar_ms_per_token']:5.2f} ms/tok ({b['ar_tokens_per_sec']:5.1f} tok/s)"
        )
    print("=" * 78)
    return result


# ---------------------------------------------------------------------------
# Training Loop (Real Data + Cosine Schedule + Eval + --dry-run)
# ---------------------------------------------------------------------------

def wsd_decay_bounds(
    total_steps: int,
    warmup_steps: int,
    wsd_decay_frac: float = 0.25,
) -> Tuple[int, int]:
    """Return ``(decay_start, decay_steps)`` for WSD cooldown.

    Steps ``<= decay_start`` stay on the plateau; steps ``decay_start + 1 .. total_steps``
    decay over ``decay_steps`` steps. Returns ``(total_steps, 0)`` if ``wsd_decay_frac <= 0``.
    """
    decay_frac = max(0.0, min(1.0, float(wsd_decay_frac)))
    if decay_frac <= 0.0 or int(total_steps) <= 0:
        return int(total_steps), 0
    post_warmup = max(1, int(total_steps) - int(warmup_steps))
    decay_steps = max(1, int(round(int(total_steps) * decay_frac)))
    decay_steps = min(decay_steps, post_warmup)
    decay_start = int(total_steps) - decay_steps
    return decay_start, decay_steps


def _lr_for_step(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
    schedule: str = "cosine",
    wsd_decay_frac: float = 0.25,
    wsd_decay_shape: str = "cosine",
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (float(step) / float(max(1, warmup_steps)))
    if str(schedule).lower() == "wsd":
        decay_start, decay_steps = wsd_decay_bounds(total_steps, warmup_steps, wsd_decay_frac)
        if decay_steps <= 0 or step <= decay_start:
            return base_lr
        d_prog = float(step - decay_start) / float(max(1, decay_steps))
        d_prog = min(1.0, max(0.0, d_prog))
        shape = str(wsd_decay_shape).strip().lower()
        if shape == "1-sqrt":
            decay_factor = 1.0 - math.sqrt(d_prog)
        elif shape == "cosine":
            decay_factor = 0.5 * (1.0 + math.cos(math.pi * d_prog))
        elif shape == "linear":
            decay_factor = 1.0 - d_prog
        else:
            raise ValueError(f"Unsupported wsd_decay_shape={wsd_decay_shape!r} (expected '1-sqrt', 'cosine', or 'linear')")
        return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * decay_factor)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


# Interleaved 70% strip (0) / 30% fullpage (1) schedule for --curriculum mixed.
_MIXED_SCHEDULE_10 = (0, 0, 1, 0, 0, 1, 0, 0, 0, 1)


class StripDomainMixer:
    """Deterministic fractional scheduler guaranteeing exact printed vs. HW strip ratio."""

    def __init__(self, hw_frac: float = 0.30) -> None:
        self.hw_frac = float(max(0.0, min(1.0, hw_frac)))
        self._acc: float = 0.0

    def next_is_hw(self) -> bool:
        if self.hw_frac <= 0.0:
            return False
        if self.hw_frac >= 1.0:
            return True
        self._acc += self.hw_frac
        if self._acc >= 1.0 - 1e-9:
            self._acc -= 1.0
            return True
        return False


class CPUEmaTeacher:
    """CPU-offloaded Exponential Moving Average teacher (0 MB VRAM between unsup rounds)."""

    def __init__(self, model: UniOMRNet, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.cfg = model.cfg
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().to(device="cpu", dtype=torch.float32 if v.is_floating_point() else v.dtype).clone()
            for k, v in model.state_dict().items()
        }
        self._teacher: Optional[UniOMRNet] = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k not in self.shadow:
                continue
            tgt = self.shadow[k]
            src = v.detach().to(device="cpu", dtype=tgt.dtype)
            if tgt.is_floating_point():
                tgt.mul_(d).add_(src, alpha=1.0 - d)
            else:
                tgt.copy_(src)

    def load_to_device(self, device: torch.device) -> UniOMRNet:
        if self._teacher is None:
            self._teacher = UniOMRNet(self.cfg)
        self._teacher.load_state_dict(self.shadow, strict=True)
        self._teacher.to(device)
        self._teacher.eval()
        return self._teacher

    def offload_to_cpu(self) -> None:
        if self._teacher is not None:
            self._teacher.to("cpu")


class GPUEmaShadow:
    """Lightweight device-resident EMA shadow state_dict updated every ``update_every`` steps."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.997,
        update_every: int = 5,
        use_warmup: bool = False,
    ) -> None:
        self.decay = float(decay)
        self.update_every = max(1, int(update_every))
        self.use_warmup = bool(use_warmup)
        self.decay_eff = self.decay ** self.update_every
        self._last_step: Optional[int] = None
        self.last_decay: float = self.decay
        self.last_decay_eff: float = self.decay_eff
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
        }
        self._model_id: int = -1
        self._float_shadow: List[torch.Tensor] = []
        self._float_model: List[torch.Tensor] = []
        self._nonfloat_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._bind_model(model)

    def _bind_model(self, model: nn.Module) -> None:
        self._model_id = id(model)
        self._float_shadow.clear()
        self._float_model.clear()
        self._nonfloat_pairs.clear()
        for k, v in model.state_dict().items():
            if k not in self.shadow:
                continue
            tgt = self.shadow[k]
            src = v.detach()
            if tgt.is_floating_point() and src.dtype == tgt.dtype and src.device == tgt.device:
                self._float_shadow.append(tgt)
                self._float_model.append(src)
            else:
                self._nonfloat_pairs.append((tgt, src))

    @torch.no_grad()
    def update(self, model: nn.Module, step: int, decay: Optional[float] = None) -> bool:
        if step % self.update_every != 0:
            return False
        if id(model) != self._model_id:
            self._bind_model(model)
        base_d = self.decay if decay is None else float(max(0.0, min(0.99999, decay)))
        d_step = min(base_d, (1.0 + float(step)) / (10.0 + float(step))) if self.use_warmup else base_d
        delta = self.update_every if self._last_step is None else max(1, int(step) - int(self._last_step))
        d = d_step ** delta
        self._last_step = int(step)
        self.last_decay = float(d_step)
        self.last_decay_eff = float(d)
        if self._float_shadow:
            torch._foreach_lerp_(self._float_shadow, self._float_model, 1.0 - d)
        for tgt, src in self._nonfloat_pairs:
            if tgt.is_floating_point():
                tgt.mul_(d).add_(src.to(device=tgt.device, dtype=tgt.dtype), alpha=1.0 - d)
            else:
                tgt.copy_(src)
        return True

    def cpu_state_dict(self, model: Optional[nn.Module] = None) -> Dict[str, torch.Tensor]:
        """Return a detached CPU copy of the EMA shadow state_dict."""
        return {k: v.detach().cpu() for k, v in self.shadow.items()}

    @torch.no_grad()
    def load_state_dict(self, sd: Dict[str, torch.Tensor], step: Optional[int] = None) -> None:
        """Restore EMA shadow weights onto each shadow tensor's target device and dtype."""
        for k, tgt in self.shadow.items():
            if k in sd:
                src = sd[k].detach().to(device=tgt.device, dtype=tgt.dtype)
                if src.shape == tgt.shape:
                    tgt.copy_(src)
        self._model_id = -1
        self._last_step = int(step) if step is not None else None

    @contextlib.contextmanager
    def swap_into(self, model: nn.Module, qat_ctrl: Optional[QATInt4Controller] = None) -> Iterator[None]:
        """Temporarily swap EMA weights into ``model`` for evaluation (0 extra GPU VRAM)."""
        backup = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        if qat_ctrl is not None and qat_ctrl.enabled:
            qat_ctrl.refresh_cache()
        try:
            yield
        finally:
            model.load_state_dict(backup, strict=True)
            if qat_ctrl is not None and qat_ctrl.enabled:
                qat_ctrl.refresh_cache()


def run_unsup_ema_round(
    student: UniOMRNet,
    ema_teacher: CPUEmaTeacher,
    opt: torch.optim.Optimizer,
    unlabeled_paths: Sequence[Path],
    device: torch.device,
    curriculum: str = "mixed",
    strip_height: int = 192,
    max_strip_width: int = 1024,
    fullpage_max_dim: int = 768,
    unsup_steps: int = 25,
    unsup_conf_thr: float = 0.85,
    unsup_weight: float = 0.5,
    max_gen_len: int = 256,
    mtp_loss_weight: float = 0.30,
    use_bf16: bool = False,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Run confidence-gated weak->strong EMA self-training on unlabeled images."""
    if not unlabeled_paths or unsup_steps <= 0:
        return {
            "accepted": 0,
            "total": 0,
            "accept_rate": 0.0,
            "unsup_loss": 0.0,
            "mean_conf": 0.0,
        }

    r = rng if rng is not None else random
    was_training = student.training
    teacher = ema_teacher.load_to_device(device)
    accepted = 0
    total = 0
    loss_sum = 0.0
    conf_sum = 0.0

    try:
        student.train()
        for _ in range(int(unsup_steps)):
            img_path = unlabeled_paths[r.randrange(len(unlabeled_paths))]
            raw_rgb = _open_rgb_white_bg(img_path)
            if curriculum == "strip":
                base_img = _resize_strip_pil(raw_rgb, strip_height, max_strip_width)
            else:
                base_img = _resize_fullpage_pil(raw_rgb, fullpage_max_dim)

            weak_img = apply_weak_augment(base_img, rng=r)
            weak_t = _pil_to_chw_tensor(weak_img).unsqueeze(0).to(device, non_blocking=True)

            with torch.no_grad():
                if use_bf16:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        pred_seq, mean_conf_t, reached_eos_t = teacher.generate(
                            weak_t, max_len=max_gen_len, return_conf=True
                        )
                else:
                    pred_seq, mean_conf_t, reached_eos_t = teacher.generate(
                        weak_t, max_len=max_gen_len, return_conf=True
                    )

            total += 1
            mean_conf = float(mean_conf_t[0].item())
            hit_eos = bool(reached_eos_t[0].item())
            conf_sum += mean_conf

            if not hit_eos or mean_conf < float(unsup_conf_thr):
                continue

            row = pred_seq[0]
            eos_pos = (row == EOS_ID).nonzero(as_tuple=False)
            if eos_pos.numel() == 0:
                continue
            end_idx = int(eos_pos[0].item()) + 1
            pseudo_seq = pred_seq[:, :end_idx]
            if pseudo_seq.shape[1] < 6:
                continue

            accepted += 1
            strong_img = apply_online_augment(base_img, rng=r, hw_archival_prob=0.0)
            strong_t = _pil_to_chw_tensor(strong_img).unsqueeze(0).to(device, non_blocking=True)
            tgt_in = pseudo_seq[:, :-1]
            tgt_out = pseudo_seq[:, 1:]

            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    out = student(strong_t, tgt_in, return_aux=False, return_mtp=(student.cfg.mtp_k > 1))
                    losses = student.compute_loss(
                        out,
                        tgt_out,
                        uv_target=None,
                        mtp_loss_weight=mtp_loss_weight,
                        uv_loss_weight=0.0,
                    )
                    u_loss = losses["loss"] * float(unsup_weight)
            else:
                out = student(strong_t, tgt_in, return_aux=False, return_mtp=(student.cfg.mtp_k > 1))
                losses = student.compute_loss(
                    out,
                    tgt_out,
                    uv_target=None,
                    mtp_loss_weight=mtp_loss_weight,
                    uv_loss_weight=0.0,
                )
                u_loss = losses["loss"] * float(unsup_weight)

            u_loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            loss_sum += float(u_loss.detach().item())
    finally:
        ema_teacher.offload_to_cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if was_training:
            student.train()
        else:
            student.eval()

    return {
        "accepted": accepted,
        "total": total,
        "accept_rate": round(accepted / max(1, total), 4),
        "unsup_loss": round(loss_sum / max(1, accepted), 6) if accepted > 0 else 0.0,
        "mean_conf": round(conf_sum / max(1, total), 4),
    }


def average_checkpoints(ckpt_paths: Sequence[Path]) -> Dict[str, torch.Tensor]:
    """Average floating-point state_dict tensors across checkpoints on CPU (SWAD / Model Soup)."""
    if not ckpt_paths:
        raise ValueError("average_checkpoints requires at least one checkpoint path")
    acc: Dict[str, torch.Tensor] = {}
    orig_dtypes: Dict[str, torch.dtype] = {}
    n = len(ckpt_paths)
    for idx, p in enumerate(ckpt_paths):
        ck = torch.load(str(p), map_location="cpu", weights_only=True)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        for k, v in sd.items():
            if idx == 0:
                orig_dtypes[k] = v.dtype
                if v.is_floating_point():
                    acc[k] = v.detach().to(dtype=torch.float32).clone()
                else:
                    acc[k] = v.detach().clone()
            else:
                if v.is_floating_point():
                    acc[k].add_(v.detach().to(dtype=torch.float32))
                else:
                    acc[k] = v.detach().clone()
    out: Dict[str, torch.Tensor] = {}
    for k, v in acc.items():
        if v.is_floating_point():
            out[k] = (v / float(n)).to(dtype=orig_dtypes[k])
        else:
            out[k] = v
    return out


def load_uni_weights_compat(
    model: nn.Module,
    sd: Dict[str, torch.Tensor],
) -> Any:
    """Load checkpoint weights with lossless tail-relocating vocab expansion.

    When ``tok_emb.weight`` or ``lm_head.weight`` has ``old_V < new_V``:
      - Copies base music token rows ``0 .. old_V - 5`` verbatim.
      - Relocates the 4 tail specials (``PAD, BOS, EOS, <sys>``) from
        ``old_V - 4 .. old_V - 1`` to ``new_V - 4 .. new_V - 1``.
      - Initializes newly appended middle rows ``old_V - 4 .. new_V - 5``
        with small normal init (``std=0.02``).
    """
    model_sd = model.state_dict()
    adapted_sd: Dict[str, torch.Tensor] = dict(sd)
    logged_expand: Optional[Tuple[int, int]] = None

    for key in ("tok_emb.weight", "lm_head.weight"):
        if key not in adapted_sd or key not in model_sd:
            continue
        old_w = adapted_sd[key]
        target_w = model_sd[key]
        if old_w.ndim == 2 and target_w.ndim == 2 and old_w.shape[1] == target_w.shape[1]:
            old_v, new_v = int(old_w.shape[0]), int(target_w.shape[0])
            if 4 <= old_v < new_v:
                expanded = torch.empty_like(target_w, device=old_w.device, dtype=old_w.dtype)
                nn.init.normal_(expanded, mean=0.0, std=0.02)
                n_base = old_v - 4
                if n_base > 0:
                    expanded[:n_base].copy_(old_w[:n_base])
                expanded[new_v - 4 :].copy_(old_w[old_v - 4 :])
                adapted_sd[key] = expanded
                logged_expand = (old_v, new_v)

    if logged_expand is not None:
        print(
            f"[UniOMR init-from] expanded vocab rows {logged_expand[0]} -> {logged_expand[1]} "
            f"(tail 4 specials relocated)",
            flush=True,
        )
    return model.load_state_dict(adapted_sd, strict=False)


def run_train(args: argparse.Namespace, cfg: UniOMRConfig) -> Dict[str, Any]:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model = UniOMRNet(cfg).to(device)
    if getattr(args, "init_from", None):
        ck = torch.load(str(args.init_from), map_location="cpu", weights_only=True)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        inc = load_uni_weights_compat(model, sd)
        print(
            f"[UniOMR init-from] loaded {args.init_from} "
            f"(missing={len(inc.missing_keys)}, unexpected={len(inc.unexpected_keys)})",
            flush=True,
        )
        if getattr(args, "reset_router", False):
            model.router.reset_saliency()
            print(
                "[UniOMR reset-router] re-initialized router.saliency_net and reset ink_prior_scale=1.0",
                flush=True,
            )
    if getattr(args, "channels_last", False):
        model.backbone.to(memory_format=torch.channels_last)
    model.train()
    if device.type == "cuda":
        try:
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
        except (RuntimeError, TypeError):
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    steps = min(args.steps, 2) if args.dry_run else args.steps
    grad_accum = max(1, int(args.grad_accum))
    strip_batch_size_arg = getattr(args, "strip_batch_size", None)
    strip_batch_size = (
        max(1, int(strip_batch_size_arg))
        if strip_batch_size_arg is not None
        else max(1, int(args.batch_size))
    )
    strip_grad_accum = max(1, (max(1, int(args.batch_size)) * grad_accum) // strip_batch_size)
    log_every = max(1, int(getattr(args, "log_every", 10)))
    gpu_ema_decay = float(max(0.0, min(0.99999, getattr(args, "gpu_ema_decay", 0.0))))
    use_bf16 = bool(args.bf16 and (device.type == "cuda" or hasattr(torch, "bfloat16")))
    prefetch_threads_arg = getattr(args, "prefetch_threads", None)
    if prefetch_threads_arg is None:
        prefetch_threads = 6 if (device.type == "cuda" and not args.dry_run) else 0
    else:
        prefetch_threads = max(0, int(prefetch_threads_arg))
    eval_batch_size_arg = getattr(args, "eval_batch_size", None)
    if eval_batch_size_arg is None:
        eval_batch_size = 8 if (device.type == "cuda" and not args.dry_run) else max(1, int(args.batch_size))
    else:
        eval_batch_size = max(1, int(eval_batch_size_arg))
    aug_prob = float(getattr(args, "aug_prob", 0.75))
    hw_frac = float(getattr(args, "hw_frac", 0.30))
    fullpage_frac = float(max(0.0, min(1.0, getattr(args, "fullpage_frac", 0.65))))
    saliency_loss_weight = float(getattr(args, "saliency_loss_weight", 0.10))
    label_smoothing = float(max(0.0, min(0.5, getattr(args, "label_smoothing", 0.0))))
    hw_strip_dirs = list(getattr(args, "hw_strip_dirs", []) or [])
    unlabeled_dirs = list(getattr(args, "unlabeled_dirs", []) or [])
    unsup_every = int(getattr(args, "unsup_every", 250))
    unsup_steps = int(getattr(args, "unsup_steps", 25))
    unsup_conf_thr = float(getattr(args, "unsup_conf_thr", 0.85))
    unsup_weight = float(getattr(args, "unsup_weight", 0.5))
    ema_decay = float(getattr(args, "ema_decay", 0.995))
    cass_prob = float(max(0.0, min(1.0, getattr(args, "cass_prob", 0.0))))
    soup_last_k = max(0, int(getattr(args, "soup_last_k", 0)))
    qat_int4 = bool(getattr(args, "qat_int4", False))
    qat_int4_last_frac = float(max(0.0, min(1.0, getattr(args, "qat_int4_last_frac", 0.15))))
    qat_int4_block_size = max(1, int(getattr(args, "qat_int4_block_size", 32)))
    qat_ctrl: Optional[QATInt4Controller] = (
        QATInt4Controller(model, block_size=qat_int4_block_size, enabled=False)
        if qat_int4
        else None
    )
    qat_start_step = (
        steps + 1
        if qat_int4_last_frac <= 0.0
        else max(1, int(steps * (1.0 - qat_int4_last_frac)))
    )

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None and not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Build real datasets when --strip-dirs / --hw-strip-dirs / --fullpage-dirs are supplied and not --dry-run.
    strip_train_iter = None
    hw_strip_train_iter = None
    fullpage_train_iter = None
    strip_val_ds: Optional[UniStripDataset] = None
    hw_strip_val_ds: Optional[UniStripDataset] = None
    fullpage_val_ds: Optional[UniFullPageDataset] = None
    strip_train_ds: Optional[UniStripDataset] = None
    hw_train_ds: Optional[UniStripDataset] = None
    fp_train_ds: Optional[UniFullPageDataset] = None
    aug_curr_ramp = bool(getattr(args, "aug_curriculum_ramp", False))
    prefetchers: List[AsyncThreadPrefetcher] = []

    use_real_data = (not args.dry_run) and (
        bool(args.strip_dirs) or bool(hw_strip_dirs) or bool(args.fullpage_dirs) or bool(args.fullpage_manifest)
    )
    if use_real_data:
        st_tr: List[Tuple[Path, Path]] = []
        st_va: List[Tuple[Path, Path]] = []
        hw_tr: List[Tuple[Path, Path]] = []
        hw_va: List[Tuple[Path, Path]] = []
        fp_tr: List[Tuple[Path, List[Path]]] = []
        fp_va: List[Tuple[Path, List[Path]]] = []

        if args.strip_dirs:
            strip_pairs = discover_strip_pairs(args.strip_dirs)
            if strip_pairs:
                st_tr, st_va = split_train_val(
                    strip_pairs,
                    key_fn=lambda p: _strip_group_key(p[0].stem),
                    val_count=args.val_count,
                    seed=args.seed,
                )

        if hw_strip_dirs:
            hw_pairs = discover_strip_pairs(hw_strip_dirs)
            if hw_pairs:
                hw_tr, hw_va = split_train_val(
                    hw_pairs,
                    key_fn=lambda p: _strip_group_key(p[0].stem),
                    val_count=args.val_count,
                    seed=args.seed,
                )

        if args.fullpage_dirs or args.fullpage_manifest:
            fp_pairs: List[Tuple[Any, ...]] = []
            if args.fullpage_dirs:
                fp_pairs.extend(discover_fullpage_pairs(args.fullpage_dirs))
            if args.fullpage_manifest:
                mp = Path(args.fullpage_manifest)
                if mp.is_file():
                    base_dir = mp.resolve().parent
                    _neg_markers = ("neg_control", "neg-control", "negative_control")
                    for raw_line in mp.read_text(encoding="utf-8").splitlines():
                        raw_line = raw_line.strip()
                        if not raw_line:
                            continue
                        rec = json.loads(raw_line)
                        img_p = Path(rec["image"])
                        if not img_p.is_absolute():
                            img_p = base_dir / img_p
                        beks: List[Path] = []
                        for b in rec.get("bekerns", []):
                            bp = Path(b)
                            if not bp.is_absolute():
                                bp = base_dir / bp
                            beks.append(bp)
                        domain = str(rec.get("domain", "")).strip().lower()
                        bekern_version = str(rec.get("bekern_version", "v2a")).strip().lower()
                        p_str = str(img_p).replace("\\", "/").lower()
                        is_neg = domain in _neg_markers or any(
                            tok in p_str or tok in domain for tok in _neg_markers
                        )
                        has_valid_beks = bool(beks) and all(b.is_file() for b in beks)
                        if img_p.is_file() and (has_valid_beks or (not beks and is_neg)):
                            if rec.get("layer_mask") is not None:
                                fp_pairs.append((img_p, beks, domain, bekern_version, int(rec["layer_mask"])))
                            else:
                                fp_pairs.append((img_p, beks, domain, bekern_version))
            require_bekern_full_gt = bool(getattr(args, "require_bekern_full_gt", False))
            if fp_pairs and require_bekern_full_gt:
                fp_pairs, _, _ = filter_require_bekern_full_pairs(
                    fp_pairs, log_prefix="[UniOMR data]"
                )
            max_sys_cap = int(getattr(args, "max_systems_per_page", 16))
            if fp_pairs and max_sys_cap > 0:
                fp_pairs, n_dropped_sys = filter_fullpage_pairs_by_systems(
                    fp_pairs, max_systems_per_page=max_sys_cap
                )
                if n_dropped_sys > 0:
                    print(
                        f"[data] filtered {n_dropped_sys} full-page rows with > {max_sys_cap} systems "
                        f"({len(fp_pairs)} kept)",
                        flush=True,
                    )
            if fp_pairs:
                fp_tr, fp_va = split_train_val(
                    fp_pairs,
                    key_fn=lambda p: data.piece_key(p[0].stem),
                    val_count=args.val_count,
                    seed=args.seed,
                )

        # Shared piece-level val split: union of held-out val_keys across all modalities
        # (including underlying bekern source stems) so NO piece held out in any val set
        # can leak into any other modality's train set.
        shared_val_keys: set[str] = set()
        for p in st_va:
            shared_val_keys.add(_strip_group_key(p[0].stem))
            shared_val_keys.update(_bekern_source_keys(p))
        for p in hw_va:
            shared_val_keys.add(_strip_group_key(p[0].stem))
            shared_val_keys.update(_bekern_source_keys(p))
        for p in fp_va:
            shared_val_keys.add(data.piece_key(p[0].stem))
            shared_val_keys.update(_bekern_source_keys(p))

        if shared_val_keys:
            leaked_st = leaked_hw = leaked_fp = 0
            if st_tr:
                filtered_st = [
                    p
                    for p in st_tr
                    if _strip_group_key(p[0].stem) not in shared_val_keys
                    and not any(bk in shared_val_keys for bk in _bekern_source_keys(p))
                ]
                if filtered_st:
                    leaked_st = len(st_tr) - len(filtered_st)
                    st_tr = filtered_st
            if hw_tr:
                filtered_hw = [
                    p
                    for p in hw_tr
                    if _strip_group_key(p[0].stem) not in shared_val_keys
                    and not any(bk in shared_val_keys for bk in _bekern_source_keys(p))
                ]
                if filtered_hw:
                    leaked_hw = len(hw_tr) - len(filtered_hw)
                    hw_tr = filtered_hw
            if fp_tr:
                filtered_fp = [
                    p
                    for p in fp_tr
                    if data.piece_key(p[0].stem) not in shared_val_keys
                    and not any(bk in shared_val_keys for bk in _bekern_source_keys(p))
                ]
                if filtered_fp:
                    leaked_fp = len(fp_tr) - len(filtered_fp)
                    fp_tr = filtered_fp
            if leaked_st or leaked_hw or leaked_fp:
                print(
                    f"[UniOMR data] shared val_keys={len(shared_val_keys)} | "
                    f"removed cross-modality leaks: printed_strips={leaked_st}, hw_strips={leaked_hw}, fullpage={leaked_fp}"
                )

        canon_voices = bool(getattr(args, "canonicalize_voices", True))
        aug_curr_ramp = bool(getattr(args, "aug_curriculum_ramp", False))
        require_bf_gt = bool(getattr(args, "require_bekern_full_gt", False))
        strip_train_ds: Optional[UniStripDataset] = None
        hw_train_ds: Optional[UniStripDataset] = None
        fp_train_ds: Optional[UniFullPageDataset] = None
        if st_tr or st_va:
            strip_train_ds = UniStripDataset(
                st_tr,
                strip_height=args.strip_height,
                max_strip_width=args.max_strip_width,
                max_seq_len=args.max_seq_len,
                augment=args.augment,
                aug_prob=aug_prob,
                kind="strip",
                return_uint8=True,
                canonicalize_voices=canon_voices,
                aug_curriculum_ramp=aug_curr_ramp,
                require_bekern_full_gt=require_bf_gt,
            )
            strip_val_ds = UniStripDataset(
                st_va,
                strip_height=args.strip_height,
                max_strip_width=args.max_strip_width,
                max_seq_len=args.max_seq_len,
                augment=False,
                kind="strip",
                return_uint8=True,
                canonicalize_voices=canon_voices,
            ) if st_va else None
            if prefetch_threads > 0 and args.num_workers == 0 and len(st_tr) > 0:
                pf_st = AsyncThreadPrefetcher(
                    strip_train_ds,
                    batch_size=strip_batch_size,
                    shuffle=True,
                    pin_memory=(device.type == "cuda"),
                    max_workers=prefetch_threads,
                    prefetch_batches=3,
                    collate_fn=collate_uni_batch,
                    seed=args.seed + 101,
                )
                prefetchers.append(pf_st)
                strip_train_iter = pf_st
            else:
                strip_loader = DataLoader(
                    strip_train_ds,
                    batch_size=strip_batch_size,
                    shuffle=True,
                    num_workers=args.num_workers,
                    collate_fn=collate_uni_batch,
                    pin_memory=(device.type == "cuda"),
                    drop_last=False,
                )
                strip_train_iter = _infinite_loader(strip_loader)
            print(
                f"[UniOMR data] printed_strips: {len(st_tr)} train / {len(st_va)} val "
                f"(H={args.strip_height}, maxW={args.max_strip_width}, bs={strip_batch_size}, aug={args.augment}, aug_prob={aug_prob:.2f})"
            )

        if hw_tr or hw_va:
            hw_train_ds = UniStripDataset(
                hw_tr,
                strip_height=args.strip_height,
                max_strip_width=args.max_strip_width,
                max_seq_len=args.max_seq_len,
                augment=args.augment,
                aug_prob=aug_prob,
                kind="hw_strip",
                return_uint8=True,
                canonicalize_voices=canon_voices,
                aug_curriculum_ramp=aug_curr_ramp,
                require_bekern_full_gt=require_bf_gt,
            )
            hw_strip_val_ds = UniStripDataset(
                hw_va,
                strip_height=args.strip_height,
                max_strip_width=args.max_strip_width,
                max_seq_len=args.max_seq_len,
                augment=False,
                kind="hw_strip",
                return_uint8=True,
                canonicalize_voices=canon_voices,
            ) if hw_va else None
            if prefetch_threads > 0 and args.num_workers == 0 and len(hw_tr) > 0:
                pf_hw = AsyncThreadPrefetcher(
                    hw_train_ds,
                    batch_size=strip_batch_size,
                    shuffle=True,
                    pin_memory=(device.type == "cuda"),
                    max_workers=prefetch_threads,
                    prefetch_batches=3,
                    collate_fn=collate_uni_batch,
                    seed=args.seed + 202,
                )
                prefetchers.append(pf_hw)
                hw_strip_train_iter = pf_hw
            else:
                hw_loader = DataLoader(
                    hw_train_ds,
                    batch_size=strip_batch_size,
                    shuffle=True,
                    num_workers=args.num_workers,
                    collate_fn=collate_uni_batch,
                    pin_memory=(device.type == "cuda"),
                    drop_last=False,
                )
                hw_strip_train_iter = _infinite_loader(hw_loader)
            print(
                f"[UniOMR data] hw_strips: {len(hw_tr)} train / {len(hw_va)} val "
                f"(hw_frac={hw_frac:.2f}, H={args.strip_height}, maxW={args.max_strip_width}, "
                f"aug={args.augment}, aug_prob={aug_prob:.2f})"
            )

        if fp_tr or fp_va:
            fp_multi_scale = bool(getattr(args, "multi_scale", False))
            fp_stratified = bool(getattr(args, "stratified_fullpage", False))
            max_img_repeats = int(getattr(args, "max_image_repeats", 0))
            fp_strat_sampler: Optional[StratifiedFullPageSampler] = (
                StratifiedFullPageSampler(fp_tr, max_image_repeats=max_img_repeats)
                if (fp_stratified and len(fp_tr) > 0)
                else None
            )
            fp_train_ds = UniFullPageDataset(
                fp_tr,
                fullpage_max_dim=args.fullpage_max_dim,
                max_seq_len=args.max_seq_len,
                augment=args.augment,
                aug_prob=aug_prob,
                multi_scale=fp_multi_scale,
                return_uint8=True,
                canonicalize_voices=canon_voices,
                aug_curriculum_ramp=aug_curr_ramp,
                require_bekern_full_gt=require_bf_gt,
            )
            fullpage_val_ds = UniFullPageDataset(
                fp_va,
                fullpage_max_dim=args.fullpage_max_dim,
                max_seq_len=args.max_seq_len,
                augment=False,
                return_uint8=True,
                canonicalize_voices=canon_voices,
            ) if fp_va else None
            if prefetch_threads > 0 and args.num_workers == 0 and len(fp_tr) > 0:
                pf_fp = AsyncThreadPrefetcher(
                    fp_train_ds,
                    batch_size=args.batch_size,
                    shuffle=True,
                    pin_memory=(device.type == "cuda"),
                    max_workers=prefetch_threads,
                    prefetch_batches=3,
                    collate_fn=collate_uni_batch,
                    seed=args.seed + 303,
                    stratified_sampler=fp_strat_sampler,
                )
                prefetchers.append(pf_fp)
                fullpage_train_iter = pf_fp
            elif fp_multi_scale and len(fp_tr) > 0:
                fp_batch_sampler = MultiScaleBatchSampler(
                    num_samples=len(fp_train_ds),
                    batch_size=args.batch_size,
                    base_dim=args.fullpage_max_dim,
                    shuffle=True,
                    seed=args.seed + 303,
                    stratified_sampler=fp_strat_sampler,
                )
                fp_loader = DataLoader(
                    fp_train_ds,
                    batch_sampler=fp_batch_sampler,
                    num_workers=args.num_workers,
                    collate_fn=collate_uni_batch,
                    pin_memory=(device.type == "cuda"),
                )
                fullpage_train_iter = _infinite_loader(fp_loader)
            elif fp_strat_sampler is not None and len(fp_tr) > 0:
                class _StratifiedEpochSampler(torch.utils.data.Sampler[int]):
                    def __init__(self, strat: StratifiedFullPageSampler, seed: int) -> None:
                        self._strat = strat
                        self._rng = random.Random(seed)

                    def __iter__(self) -> Iterator[int]:
                        return iter(self._strat.sample_epoch(self._rng))

                    def __len__(self) -> int:
                        return self._strat.epoch_size

                fp_loader = DataLoader(
                    fp_train_ds,
                    batch_size=args.batch_size,
                    sampler=_StratifiedEpochSampler(fp_strat_sampler, args.seed + 303),
                    num_workers=args.num_workers,
                    collate_fn=collate_uni_batch,
                    pin_memory=(device.type == "cuda"),
                    drop_last=False,
                )
                fullpage_train_iter = _infinite_loader(fp_loader)
            else:
                fp_loader = DataLoader(
                    fp_train_ds,
                    batch_size=args.batch_size,
                    shuffle=True,
                    num_workers=args.num_workers,
                    collate_fn=collate_uni_batch,
                    pin_memory=(device.type == "cuda"),
                    drop_last=False,
                )
                fullpage_train_iter = _infinite_loader(fp_loader)
            strat_msg = (
                f" | stratified={fp_strat_sampler.bucket_counts()} "
                f"weights={ {k: round(v, 3) for k, v in fp_strat_sampler.active_weights.items()} }"
                if fp_strat_sampler is not None
                else ""
            )
            print(
                f"[UniOMR data] fullpage: {len(fp_tr)} train / {len(fp_va)} val "
                f"(maxDim={args.fullpage_max_dim}, maxSeq={args.max_seq_len}, "
                f"aug={args.augment}, aug_prob={aug_prob:.2f}){strat_msg}"
            )

        if strip_train_iter is None and hw_strip_train_iter is None and fullpage_train_iter is None:
            raise FileNotFoundError(
                f"No valid training pairs found in strip_dirs={args.strip_dirs}, "
                f"hw_strip_dirs={hw_strip_dirs}, or fullpage_dirs={args.fullpage_dirs}"
            )

    # Unsupervised EMA self-training setup (CPU-offloaded teacher between unsup rounds)
    unlabeled_paths: List[Path] = []
    ema_teacher: Optional[CPUEmaTeacher] = None
    unsup_rng = random.Random(args.seed + 7919)
    if (not args.dry_run) and unlabeled_dirs and unsup_every > 0 and unsup_steps > 0:
        unlabeled_paths = discover_unlabeled_images(unlabeled_dirs)
        if unlabeled_paths:
            ema_teacher = CPUEmaTeacher(model, decay=ema_decay)
            print(
                f"[UniOMR unsup] unlabeled={len(unlabeled_paths)} images | "
                f"every={unsup_every} steps | unsup_steps={unsup_steps} | "
                f"conf_thr={unsup_conf_thr:.2f} | weight={unsup_weight:.2f} | ema_decay={ema_decay}"
            )

    strip_mixer = StripDomainMixer(hw_frac=hw_frac)
    has_any_strip = (strip_train_iter is not None) or (hw_strip_train_iter is not None)
    mix_strip_domains = (
        strip_train_iter is not None
        and hw_strip_train_iter is not None
        and strip_batch_size >= 2
        and cfg.mixstyle_prob > 0.0
    )
    pr_strip_pool: deque[Dict[str, Any]] = deque()
    hw_strip_pool: deque[Dict[str, Any]] = deque()

    def _pop_strip_sample(pool: deque[Dict[str, Any]], it: Any, fallback_kind: str) -> Dict[str, Any]:
        if not pool:
            b = next(it)
            for item in unpack_collated_batch(b, fallback_kind):
                pool.append(item)
        return pool.popleft()

    def _step_is_fullpage(step_idx: int) -> bool:
        if not use_real_data:
            return args.curriculum == "fullpage" or (args.curriculum == "mixed" and (step_idx % 2 == 1))
        if args.curriculum == "fullpage":
            return fullpage_train_iter is not None
        if args.curriculum == "strip":
            return not has_any_strip
        if has_any_strip and fullpage_train_iter is not None:
            return (
                int(math.floor(step_idx * fullpage_frac + 1e-9))
                > int(math.floor((step_idx - 1) * fullpage_frac + 1e-9))
            )
        return fullpage_train_iter is not None

    def _next_batch(
        step_idx: int,
        micro_idx: int,
        want_fp: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], str]:
        is_fp = _step_is_fullpage(step_idx) if want_fp is None else bool(want_fp)
        if not use_real_data:
            bs_syn = args.batch_size if is_fp else strip_batch_size
            imgs, sq, uv = _make_synthetic_batch(
                curriculum=args.curriculum,
                batch_size=bs_syn,
                seq_len=args.seq_len,
                device=device,
                step=step_idx * grad_accum + micro_idx,
                with_uv=cfg.use_uv_aux,
            )
            return imgs, sq, uv, args.curriculum

        if is_fp and fullpage_train_iter is not None:
            b = next(fullpage_train_iter)
            return _images_to_device_float(b["images"], device, non_blocking=True), b["seq"].to(device, non_blocking=True), None, "fullpage"

        # Strip step: balance Printed anchor replay (>= 1 - hw_frac) vs Labeled HW (hw_frac).
        # When MixStyle2d is enabled with B >= 2 and both strip domains exist, mix printed + HW
        # inside the same mini-batch so MixStyle crosses printed <-> HW styles directly.
        if mix_strip_domains:
            picked: List[Dict[str, Any]] = []
            n_hw_in_batch = 0
            for _ in range(strip_batch_size):
                if strip_mixer.next_is_hw():
                    picked.append(_pop_strip_sample(hw_strip_pool, hw_strip_train_iter, "hw_strip"))
                    n_hw_in_batch += 1
                else:
                    picked.append(_pop_strip_sample(pr_strip_pool, strip_train_iter, "strip"))
            b = collate_uni_batch(picked)
            batch_kind = "mixed_strip" if (0 < n_hw_in_batch < strip_batch_size) else ("hw_strip" if n_hw_in_batch > 0 else "strip")
            return _images_to_device_float(b["images"], device, non_blocking=True), b["seq"].to(device, non_blocking=True), None, batch_kind

        if strip_train_iter is not None and hw_strip_train_iter is not None:
            if strip_mixer.next_is_hw():
                b = next(hw_strip_train_iter)
                return _images_to_device_float(b["images"], device, non_blocking=True), b["seq"].to(device, non_blocking=True), None, "hw_strip"
            b = next(strip_train_iter)
            return _images_to_device_float(b["images"], device, non_blocking=True), b["seq"].to(device, non_blocking=True), None, "strip"
        if hw_strip_train_iter is not None:
            b = next(hw_strip_train_iter)
            return _images_to_device_float(b["images"], device, non_blocking=True), b["seq"].to(device, non_blocking=True), None, "hw_strip"
        assert strip_train_iter is not None
        b = next(strip_train_iter)
        return _images_to_device_float(b["images"], device, non_blocking=True), b["seq"].to(device, non_blocking=True), None, "strip"

    history: List[Dict[str, Any]] = []
    eval_history: List[Dict[str, Any]] = []
    ema_eval_history: List[Dict[str, Any]] = []
    unsup_history: List[Dict[str, Any]] = []
    soup_ckpts: List[Path] = []
    soup_eval: Optional[Dict[str, Any]] = None
    best_val_ser: float = float("inf")
    best_ema_ser: float = float("inf")
    gpu_ema: Optional[GPUEmaShadow] = (
        GPUEmaShadow(model, decay=gpu_ema_decay, update_every=5) if gpu_ema_decay > 0.0 else None
    )

    def _run_eval_suite(step_label: Any) -> Dict[str, Any]:
        eval_rec: Dict[str, Any] = {"step": step_label}
        val_sers: List[float] = []
        if strip_val_ds is not None:
            st_metrics = eval_dataset(
                model,
                strip_val_ds,
                device=device,
                max_len=args.eval_max_len,
                batch_size=eval_batch_size,
                use_bf16=use_bf16,
            )
            eval_rec["printed_strip_val"] = st_metrics
            eval_rec["strip_val"] = st_metrics
            val_sers.append(float(st_metrics["ser"]))
            val_tag = "printed_strip_val" if hw_strip_val_ds is not None else "strip_val"
            print(
                f"  [eval {val_tag} @ {step_label}] SER={st_metrics['ser']:.4f} "
                f"F1={st_metrics['token_f1']:.4f} sys_exact={st_metrics['sys_count_exact']:.3f} "
                f"speed={st_metrics['tokens_per_sec']:.1f} tok/s "
                f"comp={st_metrics['mean_compression_x']:.2f}x "
                f"ink_rec={st_metrics['ink_recall']:.3f}"
            )
        if hw_strip_val_ds is not None:
            hw_metrics = eval_dataset(
                model,
                hw_strip_val_ds,
                device=device,
                max_len=args.eval_max_len,
                batch_size=eval_batch_size,
                use_bf16=use_bf16,
            )
            eval_rec["hw_strip_val"] = hw_metrics
            val_sers.append(float(hw_metrics["ser"]))
            print(
                f"  [eval hw_strip_val @ {step_label}] SER={hw_metrics['ser']:.4f} "
                f"F1={hw_metrics['token_f1']:.4f} sys_exact={hw_metrics['sys_count_exact']:.3f} "
                f"speed={hw_metrics['tokens_per_sec']:.1f} tok/s "
                f"comp={hw_metrics['mean_compression_x']:.2f}x "
                f"ink_rec={hw_metrics['ink_recall']:.3f}"
            )
        if fullpage_val_ds is not None:
            fp_metrics = eval_dataset(
                model,
                fullpage_val_ds,
                device=device,
                max_len=args.eval_max_len,
                batch_size=min(eval_batch_size, 2),
                use_bf16=use_bf16,
            )
            eval_rec["fullpage_val"] = fp_metrics
            val_sers.append(float(fp_metrics["ser"]))
            print(
                f"  [eval fullpage_val @ {step_label}] SER={fp_metrics['ser']:.4f} "
                f"F1={fp_metrics['token_f1']:.4f} sys_exact={fp_metrics['sys_count_exact']:.3f} "
                f"speed={fp_metrics['tokens_per_sec']:.1f} tok/s "
                f"comp={fp_metrics['mean_compression_x']:.2f}x "
                f"ink_rec={fp_metrics['ink_recall']:.3f}"
            )
        mean_ser = float(np.mean(val_sers)) if val_sers else float("inf")
        eval_rec["mean_val_ser"] = round(mean_ser, 6)
        return eval_rec

    log_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    log_ce_t = torch.zeros((), device=device, dtype=torch.float32)
    log_mtp_t = torch.zeros((), device=device, dtype=torch.float32)
    log_uv_t = torch.zeros((), device=device, dtype=torch.float32)
    log_sal_t = torch.zeros((), device=device, dtype=torch.float32)
    log_count = 0
    pending_rows: List[Dict[str, Any]] = []

    def _flush_log_window(print_step: bool = True) -> None:
        nonlocal log_count
        if log_count <= 0 or not pending_rows:
            return
        inv_cnt = 1.0 / float(log_count)
        avg_loss, avg_ce, avg_mtp, avg_uv, avg_sal = (
            (torch.stack([log_loss_t, log_ce_t, log_mtp_t, log_uv_t, log_sal_t]) * inv_cnt).cpu().tolist()
        )
        for prow in pending_rows:
            prow["loss"] = float(avg_loss)
            prow["ce_loss"] = float(avg_ce)
            prow["mtp_loss"] = float(avg_mtp)
            prow["uv_loss"] = float(avg_uv)
            prow["saliency_loss"] = float(avg_sal)
        last_row = pending_rows[-1]
        history.extend(pending_rows)
        pending_rows.clear()
        log_loss_t.zero_()
        log_ce_t.zero_()
        log_mtp_t.zero_()
        log_uv_t.zero_()
        log_sal_t.zero_()
        log_count = 0
        if print_step:
            print(
                f"[UniOMR {'dry-run' if args.dry_run else 'train'} | {last_row['kind']}] "
                f"step {last_row['step']}/{steps} | lr={last_row['lr']:.2e} | loss={last_row['loss']:.4f} "
                f"(ce={last_row['ce_loss']:.4f}, mtp={last_row['mtp_loss']:.4f}, uv={last_row['uv_loss']:.4f}, sal={last_row['saliency_loss']:.4f}) | "
                f"tokens {last_row['n_in']}->{last_row['n_out']}"
            )

    ema_only_eval = bool(getattr(args, "ema_only_eval", False))
    lr_schedule = str(getattr(args, "lr_schedule", "cosine"))
    wsd_decay_frac = float(getattr(args, "wsd_decay_frac", 0.25))
    min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.05))
    save_every_sec = max(0.0, float(getattr(args, "save_every_minutes", 5.0)) * 60.0)
    last_time_save = time.perf_counter()
    last_empty_cache_step = -25

    try:
        for step in range(1, steps + 1):
            if aug_curr_ramp:
                step_frac = float(step) / float(max(1, steps))
                if fp_train_ds is not None:
                    fp_train_ds.set_aug_curriculum_step(step_frac)
                if strip_train_ds is not None:
                    strip_train_ds.set_aug_curriculum_step(step_frac)
                if hw_train_ds is not None:
                    hw_train_ds.set_aug_curriculum_step(step_frac)

            if qat_ctrl is not None and (not qat_ctrl.enabled) and step >= qat_start_step:
                qat_ctrl.enable()
                print(
                    f"[UniOMR QAT-INT4] enabled on {qat_ctrl.num_layers} Linear layers "
                    f"(block_size={qat_ctrl.block_size}) at step {step}/{steps}",
                    flush=True,
                )

            cur_lr = _lr_for_step(
                step,
                steps,
                args.lr,
                args.warmup_steps,
                min_lr_ratio=min_lr_ratio,
                schedule=lr_schedule,
                wsd_decay_frac=wsd_decay_frac,
            )
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            step_is_fp = _step_is_fullpage(step)
            step_ga = grad_accum if step_is_fp else strip_grad_accum
            inv_ga = 1.0 / float(step_ga)

            opt.zero_grad(set_to_none=True)
            acc_loss_t = torch.zeros((), device=device, dtype=torch.float32)
            acc_ce_t = torch.zeros((), device=device, dtype=torch.float32)
            acc_mtp_t = torch.zeros((), device=device, dtype=torch.float32)
            acc_uv_t = torch.zeros((), device=device, dtype=torch.float32)
            acc_sal_t = torch.zeros((), device=device, dtype=torch.float32)
            last_n_in = 0
            last_n_out = 0
            last_kind = args.curriculum

            oom_hit = False
            for micro in range(step_ga):
                images, seq, uv_target, kind = _next_batch(step, micro, want_fp=step_is_fp)
                tgt_in = seq[:, :-1]
                tgt_out = seq[:, 1:]

                want_aux = bool(cfg.use_uv_aux and (uv_target is not None))
                amp_ctx = (
                    torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                    if use_bf16
                    else contextlib.nullcontext()
                )
                try:
                    with amp_ctx:
                        if cass_prob > 0.0 and kind == "fullpage" and tgt_in.shape[1] > 1:
                            # Two-pass parallel scheduled sampling (CASS): encode image ONCE,
                            # run a no-grad draft decode (without tok_dropout to avoid double-corruption),
                            # replace cass_prob of non-BOS/non-PAD tgt_in[:, 1:] with non-EOS/non-PAD
                            # pred_ids[:, :-1], then run the real gradient-enabled decoder pass reusing mem
                            # with apply_tok_dropout=False (preventing double corruption).
                            mem, uv_pred, router_info = model.encode_image(images, return_aux=want_aux)
                            with torch.no_grad():
                                draft_logits, _ = model.decode_tokens(
                                    tgt_in, mem.detach(), return_mtp=False, apply_tok_dropout=False
                                )
                                pred_ids = draft_logits.argmax(dim=-1)
                                tail_in = tgt_in[:, 1:]
                                pred_prev = pred_ids[:, :-1]
                                cass_mask = (
                                    (torch.rand_like(tail_in, dtype=torch.float32) < cass_prob)
                                    & (tail_in != PAD_ID)
                                    & (tail_in != BOS_ID)
                                    & (pred_prev != EOS_ID)
                                    & (pred_prev != PAD_ID)
                                )
                                dec_in = torch.cat(
                                    [tgt_in[:, :1], torch.where(cass_mask, pred_prev, tail_in)],
                                    dim=1,
                                )
                            logits, mtp_logits = model.decode_tokens(
                                dec_in, mem, return_mtp=(cfg.mtp_k > 1), apply_tok_dropout=False
                            )
                            out = {
                                "logits": logits,
                                "mtp_logits": mtp_logits,
                                "uv_pred": uv_pred,
                                "router_info": router_info,
                            }
                        else:
                            out = model(images, tgt_in, return_aux=want_aux, return_mtp=(cfg.mtp_k > 1))
                        losses = model.compute_loss(
                            out,
                            tgt_out,
                            uv_target=uv_target,
                            mtp_loss_weight=args.mtp_loss_weight,
                            uv_loss_weight=args.uv_loss_weight,
                            saliency_loss_weight=saliency_loss_weight,
                            struct_tok_weight=args.struct_tok_weight,
                            label_smoothing=label_smoothing,
                        )

                    (losses["loss"] * inv_ga).backward()
                    acc_loss_t.add_(losses["loss"].detach().float(), alpha=inv_ga)
                    acc_ce_t.add_(losses["ce_loss"].detach().float(), alpha=inv_ga)
                    acc_mtp_t.add_(losses["mtp_loss"].detach().float(), alpha=inv_ga)
                    acc_uv_t.add_(losses["uv_loss"].detach().float(), alpha=inv_ga)
                    acc_sal_t.add_(losses["saliency_loss"].detach().float(), alpha=inv_ga)
                    last_n_in = int(out["router_info"]["n_in"])
                    last_n_out = int(out["router_info"]["n_out"])
                    last_kind = kind
                except Exception as e:
                    if device.type == "cuda" and "out of memory" in str(e).lower():
                        print(
                            f"  [WARN OOM skip] step {step} micro {micro} kind={kind} "
                            f"img={tuple(images.shape)} seq={tuple(seq.shape)} "
                            f"alloc={torch.cuda.memory_allocated(device)/1e9:.2f}GB "
                            f"resv={torch.cuda.memory_reserved(device)/1e9:.2f}GB"
                        )
                        oom_hit = True
                        mem = uv_pred = router_info = logits = mtp_logits = dec_in = draft_logits = pred_ids = None
                        del images, seq, uv_target, tgt_in, tgt_out
                        opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        break
                    raise
                del images, seq, uv_target, tgt_in, tgt_out, out, losses
                mem = uv_pred = router_info = logits = mtp_logits = dec_in = draft_logits = pred_ids = None

            if oom_hit:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if qat_ctrl is not None and qat_ctrl.enabled:
                qat_ctrl.refresh_cache()
            if (
                device.type == "cuda"
                and (step - last_empty_cache_step) >= 25
                and torch.cuda.memory_reserved(device) > int(0.86 * torch.cuda.get_device_properties(device).total_memory)
            ):
                torch.cuda.empty_cache()
                last_empty_cache_step = step

            if ema_teacher is not None:
                ema_teacher.update(model)
            if gpu_ema is not None:
                gpu_ema.update(model, step)

            # Accumulate GPU scalars over log_every steps; sync GPU->CPU only on log steps.
            log_loss_t.add_(acc_loss_t)
            log_ce_t.add_(acc_ce_t)
            log_mtp_t.add_(acc_mtp_t)
            log_uv_t.add_(acc_uv_t)
            log_sal_t.add_(acc_sal_t)
            log_count += 1
            pending_rows.append({
                "step": step,
                "kind": last_kind,
                "lr": cur_lr,
                "n_in": last_n_in,
                "n_out": last_n_out,
            })
            if step == 1 or (step % log_every == 0) or step == steps:
                _flush_log_window(print_step=True)

            # Time-based atomic rolling checkpoint save (never lose > save_every_minutes of training).
            if save_every_sec > 0.0 and (not args.dry_run) and (time.perf_counter() - last_time_save) >= save_every_sec:
                last_time_save = time.perf_counter()
                latest_path = out_dir / "uni_omr_latest.pt"
                latest_tmp = out_dir / "uni_omr_latest.pt.tmp"
                torch.save(
                    {
                        "cfg": asdict(cfg),
                        "model": model.state_dict(),
                        "step": step,
                        "best_val_ser": best_val_ser,
                    },
                    latest_tmp,
                )
                os.replace(latest_tmp, latest_path)
                ema_note = ""
                if gpu_ema is not None:
                    ema_latest_path = out_dir / "uni_omr_ema_latest.pt"
                    ema_latest_tmp = out_dir / "uni_omr_ema_latest.pt.tmp"
                    torch.save(
                        {
                            "cfg": asdict(cfg),
                            "model": gpu_ema.cpu_state_dict(model),
                            "step": step,
                            "best_val_ser": best_ema_ser,
                            "ema_decay": gpu_ema.decay,
                        },
                        ema_latest_tmp,
                    )
                    os.replace(ema_latest_tmp, ema_latest_path)
                    ema_note = " + uni_omr_ema_latest.pt"
                print(f"  [autosave @ step {step}] saved {latest_path.name}{ema_note}")

            # Periodic confidence-gated EMA unsupervised self-training round.
            if (
                ema_teacher is not None
                and unlabeled_paths
                and unsup_every > 0
                and (step % unsup_every == 0)
            ):
                u_stats = run_unsup_ema_round(
                    student=model,
                    ema_teacher=ema_teacher,
                    opt=opt,
                    unlabeled_paths=unlabeled_paths,
                    device=device,
                    curriculum=args.curriculum,
                    strip_height=args.strip_height,
                    max_strip_width=args.max_strip_width,
                    fullpage_max_dim=args.fullpage_max_dim,
                    unsup_steps=unsup_steps,
                    unsup_conf_thr=unsup_conf_thr,
                    unsup_weight=unsup_weight,
                    max_gen_len=args.eval_max_len,
                    mtp_loss_weight=args.mtp_loss_weight,
                    use_bf16=use_bf16,
                    rng=unsup_rng,
                )
                u_rec = {"step": step, **u_stats}
                unsup_history.append(u_rec)
                print(
                    f"  [unsup EMA @ {step}] accepted={u_stats['accepted']}/{u_stats['total']} "
                    f"({u_stats['accept_rate'] * 100.0:.1f}%) | mean_conf={u_stats['mean_conf']:.3f} | "
                    f"unsup_loss={u_stats['unsup_loss']:.4f}"
                )

            # Periodic validation on held-out printed strips, HW strips, and/or full pages.
            should_eval = (
                use_real_data
                and args.eval_every > 0
                and (step % args.eval_every == 0 or step == steps)
                and (strip_val_ds is not None or hw_strip_val_ds is not None or fullpage_val_ds is not None)
            )
            if should_eval:
                ema_mean_ser = float("inf")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if ema_only_eval and gpu_ema is not None and step < steps:
                    with gpu_ema.swap_into(model, qat_ctrl=qat_ctrl):
                        ema_eval_rec = _run_eval_suite(f"{step} EMA")
                    ema_mean_ser = float(ema_eval_rec["mean_val_ser"])
                    eval_rec = {
                        "step": step,
                        "ema_only": True,
                        "mean_val_ser": ema_mean_ser,
                        "ema_eval": ema_eval_rec,
                    }
                    ema_eval_history.append(ema_eval_rec)
                    if out_dir is not None and ema_mean_ser < best_ema_ser:
                        best_ema_ser = ema_mean_ser
                        torch.save(
                            {
                                "step": step,
                                "val_ser": best_ema_ser,
                                "ema_decay": gpu_ema_decay,
                                "config": asdict(cfg),
                                "vocab": list(data.VOCAB),
                                "model": {k: v.detach().cpu() for k, v in gpu_ema.shadow.items()},
                            },
                            out_dir / "uni_omr_ema_best.pt",
                        )
                    eval_history.append(eval_rec)
                    mean_ser = float("inf")
                else:
                    eval_rec = _run_eval_suite(step)
                    mean_ser = float(eval_rec["mean_val_ser"])

                    if gpu_ema is not None:
                        with gpu_ema.swap_into(model, qat_ctrl=qat_ctrl):
                            ema_eval_rec = _run_eval_suite(f"{step} EMA")
                        ema_mean_ser = float(ema_eval_rec["mean_val_ser"])
                        eval_rec["ema_eval"] = ema_eval_rec
                        ema_eval_history.append(ema_eval_rec)
                        if out_dir is not None and ema_mean_ser < best_ema_ser:
                            best_ema_ser = ema_mean_ser
                            torch.save(
                                {
                                    "step": step,
                                    "val_ser": best_ema_ser,
                                    "ema_decay": gpu_ema_decay,
                                    "config": asdict(cfg),
                                    "vocab": list(data.VOCAB),
                                    "model": {k: v.detach().cpu() for k, v in gpu_ema.shadow.items()},
                                },
                                out_dir / "uni_omr_ema_best.pt",
                            )

                    eval_history.append(eval_rec)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                if out_dir is not None and mean_ser < best_val_ser:
                    best_val_ser = mean_ser
                    torch.save(
                        {
                            "step": step,
                            "val_ser": best_val_ser,
                            "config": asdict(cfg),
                            "vocab": list(data.VOCAB),
                            "model": model.state_dict(),
                        },
                        out_dir / "uni_omr_best.pt",
                    )
                if out_dir is not None and soup_last_k > 0:
                    step_ckpt = out_dir / f"uni_omr_step{step}.pt"
                    use_ema_for_soup = bool(ema_only_eval and gpu_ema is not None)
                    soup_step_sd = gpu_ema.cpu_state_dict(model) if use_ema_for_soup else model.state_dict()
                    soup_step_ser = ema_mean_ser if use_ema_for_soup else mean_ser
                    torch.save(
                        {
                            "step": step,
                            "val_ser": soup_step_ser,
                            "ema": use_ema_for_soup,
                            "config": asdict(cfg),
                            "vocab": list(data.VOCAB),
                            "model": soup_step_sd,
                        },
                        step_ckpt,
                    )
                    soup_ckpts.append(step_ckpt)
                    while len(soup_ckpts) > soup_last_k:
                        old_ckpt = soup_ckpts.pop(0)
                        try:
                            if old_ckpt.is_file():
                                old_ckpt.unlink()
                        except OSError:
                            pass
                if out_dir is not None:
                    periodic_payload: Dict[str, Any] = {
                        "best_val_ser": best_val_ser,
                        "evals": eval_history,
                        "unsup": unsup_history,
                    }
                    if ema_eval_history:
                        periodic_payload["best_ema_ser"] = best_ema_ser
                    (out_dir / "eval_summary.json").write_text(
                        json.dumps(periodic_payload, indent=2),
                        encoding="utf-8",
                    )
    finally:
        _flush_log_window(print_step=False)
        for pf in prefetchers:
            pf.close()

    if qat_ctrl is not None:
        qat_ctrl.detach()

    if out_dir is not None and not args.dry_run:
        ckpt_path = out_dir / "uni_omr_last.pt"
        torch.save(
            {
                "step": steps,
                "config": asdict(cfg),
                "vocab": list(data.VOCAB),
                "model": model.state_dict(),
            },
            ckpt_path,
        )
        (out_dir / "train_log.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        if soup_last_k > 0 and soup_ckpts:
            soup_sd = average_checkpoints(soup_ckpts)
            model.load_state_dict(soup_sd, strict=True)
            if strip_val_ds is not None or hw_strip_val_ds is not None or fullpage_val_ds is not None:
                soup_eval = _run_eval_suite(f"soup(k={len(soup_ckpts)})")
                soup_eval["soup_ckpts"] = [p.name for p in soup_ckpts]
                print(
                    f"  [eval soup(k={len(soup_ckpts)})] mean_val_ser={soup_eval['mean_val_ser']:.4f} "
                    f"(from {[p.name for p in soup_ckpts]})"
                )
            torch.save(
                {
                    "step": steps,
                    "soup_ckpts": [p.name for p in soup_ckpts],
                    "val_ser": soup_eval["mean_val_ser"] if soup_eval is not None else None,
                    "config": asdict(cfg),
                    "vocab": list(data.VOCAB),
                    "model": soup_sd,
                },
                out_dir / "uni_omr_soup.pt",
            )

        if eval_history or unsup_history or soup_eval is not None:
            summary_payload: Dict[str, Any] = {
                "best_val_ser": best_val_ser if eval_history else None,
                "evals": eval_history,
                "unsup": unsup_history,
            }
            if ema_eval_history:
                summary_payload["best_ema_ser"] = best_ema_ser
            if soup_eval is not None:
                summary_payload["soup_eval"] = soup_eval
            (out_dir / "eval_summary.json").write_text(
                json.dumps(summary_payload, indent=2),
                encoding="utf-8",
            )

    return {
        "steps": steps,
        "history": history,
        "eval_history": eval_history,
        "ema_eval_history": ema_eval_history,
        "unsup_history": unsup_history,
        "soup_eval": soup_eval,
        "best_val_ser": best_val_ser if eval_history else None,
        "best_ema_ser": best_ema_ser if ema_eval_history else None,
        "params": model.param_summary(),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UniOMR — Unified Full-Page OMR Experiment Harness")
    p.add_argument("--mode", choices=["train", "bench_browser"], default="bench_browser")
    p.add_argument("--curriculum", choices=["strip", "mixed", "fullpage"], default="mixed")
    p.add_argument("--strip-dirs", nargs="*", default=[], help="Directories of printed strip training pairs")
    p.add_argument("--hw-strip-dirs", nargs="*", default=[], help="Directories of labeled HW strip training pairs")
    p.add_argument("--hw-frac", type=float, default=0.30, help="Fraction of strip steps sampled from --hw-strip-dirs (default: 0.30)")
    p.add_argument("--fullpage-frac", type=float, default=0.65, help="Fraction of mixed-curriculum steps sampled from fullpage data when both strips and fullpage exist (default: 0.65)")
    p.add_argument("--fullpage-dirs", nargs="*", default=[], help="Directories of full-page training pairs")
    p.add_argument("--fullpage-manifest", type=str, default=None, help="Path to full-page manifest.jsonl")
    p.add_argument(
        "--require-bekern-full-gt",
        action="store_true",
        default=False,
        help="Strictly drop any non-neg_control row whose bekerns[0] does not start with <schema:full> or bekern_version != 'full', logging dropped counts by source.",
    )
    p.add_argument("--max-systems-per-page", type=int, default=16, help="Drop full-page rows with more than this many systems (default: 16; 0 disables)")
    p.add_argument("--stratified-fullpage", action="store_true", help="Enable 5-bucket domain/renderer-stratified full-page sampling (legacy_printed 26%%, multi_renderer_printed 22%%, rare_printed 7%%, synth_hw 27%%, real_hw 18%%)")
    p.add_argument("--uv-mask-dir", type=str, default=None, help="Directory of photo-degrade UV flow masks")

    # Data preprocessing & augmentation
    p.add_argument("--strip-height", type=int, default=192, help="Target strip height (multiple of 16)")
    p.add_argument("--max-strip-width", type=int, default=1024, help="Max strip width cap (multiple of 16)")
    p.add_argument("--fullpage-max-dim", type=int, default=768, help="Max full-page dimension (multiple of 16)")
    p.add_argument("--multi-scale", action="store_true", help="Weighted random full-page resolutions (20%% 1024-1152, 30%% 1280-1408, 50%% 1536, capped by --fullpage-max-dim)")
    p.add_argument("--max-seq-len", type=int, default=1024, help="Max token sequence length")
    p.add_argument("--augment", action="store_true", help="Enable online phone-photo degradation on train")
    p.add_argument("--aug-prob", type=float, default=0.75, help="Probability of applying online augmentation when --augment is set (default: 0.75)")
    p.add_argument(
        "--aug-curriculum-ramp",
        action="store_true",
        default=False,
        help="Opt-in VARIANCE.md §4.4 step-based augmentation curriculum ramp (mild 0-20%%, linear ramp 20-85%%, 0.5x cooldown 85-100%%, clean >= 35%%)",
    )
    p.add_argument(
        "--max-image-repeats",
        type=int,
        default=0,
        help="Opt-in VARIANCE.md §5.1 post-sampler per-epoch unique-image repeat cap (0 = off; 4 for VARIANCE.md v3)",
    )
    p.add_argument(
        "--canonicalize-voices",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Canonicalize per-measure voice ordering to voice-major on target load via grammar.canonicalize_measure_voices (default: True)",
    )
    p.add_argument("--val-count", type=int, default=100, help="Held-out validation sample count per modality")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    p.add_argument("--prefetch-threads", type=int, default=None, help="Background threads for async batch prefetching (default: 6 on CUDA, 0 on CPU/dry-run)")

    # Confidence-gated unsupervised EMA self-training
    p.add_argument("--unlabeled-dirs", nargs="*", default=[], help="Directories of unlabeled images (recursive .png/.jpg/.jpeg) for EMA self-training")
    p.add_argument("--unsup-every", type=int, default=250, help="Run EMA unsupervised self-training every N steps (default: 250)")
    p.add_argument("--unsup-steps", type=int, default=25, help="Unlabeled samples evaluated per EMA unsup round (default: 25)")
    p.add_argument("--unsup-conf-thr", type=float, default=0.85, help="Minimum mean token probability to accept pseudo-label (default: 0.85)")
    p.add_argument("--unsup-weight", type=float, default=0.5, help="Loss weight for accepted unsupervised consistency samples (default: 0.5)")
    p.add_argument("--ema-decay", type=float, default=0.995, help="EMA teacher decay rate (default: 0.995)")

    # Architecture
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-enc-layers", type=int, default=4)
    p.add_argument("--n-dec-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--backbone-stride", type=str, choices=["8", "16", "4x8"], default="16", help="Conv backbone spatial stride ('4x8' for 2x vertical pitch resolution, '8' for 4x finer, '16' default)")
    p.add_argument("--mixstyle-prob", type=float, default=0.0, help="Early-layer MixStyle probability after stage1/stage2 during training (e.g. 0.30; 0 extra params, 0%% infer cost)")
    p.add_argument("--tok-dropout", type=float, default=0.0, help="Decoder input token dropout probability during training (e.g. 0.15 to prevent repetition loops)")
    p.add_argument("--cass-prob", type=float, default=0.0, help="Two-pass parallel scheduled sampling (CASS) replacement prob on tgt_in[:, 1:] during training (e.g. 0.25)")
    p.add_argument("--soup-last-k", type=int, default=0, help="SWAD / checkpoint souping: average last K periodic eval checkpoints into uni_omr_soup.pt (default: 0)")
    p.add_argument("--keep-ratio", type=float, default=0.40)
    p.add_argument("--dynamic-routing", action="store_true", help="Enable saliency-thresholded adaptive token routing [min_keep_ratio..max_keep_ratio]")
    p.add_argument("--min-keep-ratio", type=float, default=0.15)
    p.add_argument("--max-keep-ratio", type=float, default=0.75)
    p.add_argument("--saliency-thr", type=float, default=0.05)
    p.add_argument("--n-bg-summary", type=int, default=4)
    p.add_argument("--mtp-k", type=int, default=4)
    p.add_argument("--mtp-loss-weight", type=float, default=0.30)
    p.add_argument("--uv-loss-weight", type=float, default=0.20)
    p.add_argument("--saliency-loss-weight", type=float, default=0.10, help="BCE auxiliary supervision weight on InkTokenRouter saliency_logits (default: 0.10)")
    p.add_argument("--struct-tok-weight", type=float, default=1.0, help="Main CE loss multiplier (>1.0) on header/structural tokens: clef-*, key*, time-*, <sys>, grace, bar* (default: 1.0)")
    p.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing factor for main CE loss (default: 0.0)")
    p.add_argument("--no-uv-aux", action="store_true", help="Disable auxiliary UV-flow head")

    # Runtime / training
    p.add_argument("--bf16", action="store_true", help="Enable bfloat16 autocast")
    p.add_argument("--qat-int4", action="store_true", help="Enable symmetric group-wise INT4 QAT on Transformer Linear layers during the final fraction of training steps")
    p.add_argument("--qat-int4-last-frac", type=float, default=0.15, help="Final fraction of training steps to enable INT4 QAT when --qat-int4 is set (default: 0.15)")
    p.add_argument("--qat-int4-block-size", type=int, default=32, help="Group block size for symmetric INT4 QAT weight quantization (default: 32, matching MatMulNBits)")
    p.add_argument("--channels-last", action="store_true", help="Convert DynamicConvBackbone to channels_last (NHWC) memory format for faster Conv2d")
    p.add_argument("--grad-checkpoint", action="store_true", help="Enable selective gradient checkpointing on large encoder/decoder transformer tensors")
    p.add_argument("--ckpt-enc-tokens", type=int, default=20000, help="Encoder B*L token threshold above which --grad-checkpoint activates (default: 20000)")
    p.add_argument("--ckpt-dec-tokens", type=int, default=8000, help="Decoder B*T token threshold above which --grad-checkpoint activates (default: 8000)")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--strip-batch-size", type=int, default=None, help="Optional separate batch size for strip steps (default: --batch-size); auto-scales strip grad-accum to preserve effective batch size")
    p.add_argument("--eval-batch-size", type=int, default=None, help="Batch size for eval_dataset (default: 8 on CUDA, falls back to --batch-size on CPU/dry-run)")
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps")
    p.add_argument("--log-every", type=int, default=10, help="Sync GPU scalars and print training log every N steps (default: 10; always logs step 1 and final step)")
    p.add_argument("--gpu-ema-decay", type=float, default=0.0, help="Always-on device-resident EMA shadow decay updated every 5 steps (default: 0.0 = off; e.g. 0.997); saves uni_omr_ema_best.pt")
    p.add_argument("--ema-only-eval", action="store_true", help="Skip redundant student eval during mid-run when --gpu-ema-decay > 0 (evaluates EMA only mid-run, both on final step)")
    p.add_argument("--warmup-steps", type=int, default=100, help="Linear LR warmup steps")
    p.add_argument("--lr-schedule", choices=["cosine", "wsd"], default="cosine", help="Learning rate schedule: cosine (default) or wsd (Warmup-Stable-Decay)")
    p.add_argument("--wsd-decay-frac", type=float, default=0.25, help="Final fraction of steps spent decaying under --lr-schedule wsd (default: 0.25)")
    p.add_argument("--min-lr-ratio", type=float, default=0.05, help="Minimum LR ratio relative to --lr at end of schedule (default: 0.05)")
    p.add_argument("--eval-every", type=int, default=250, help="Evaluate on held-out val every N steps")
    p.add_argument("--save-every-minutes", type=float, default=5.0, help="Atomically save rolling uni_omr_latest.pt (+ EMA) every N minutes (default: 5.0; 0 disables)")
    p.add_argument("--eval-max-len", type=int, default=256, help="Max autoregressive decode tokens during eval")
    p.add_argument("--seq-len", type=int, default=32, help="Synthetic sequence length for --dry-run")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-from", type=str, default=None, help="Warm-start model weights from checkpoint")
    p.add_argument("--reset-router", action="store_true", help="When used with --init-from, re-initialize router.saliency_net and reset ink_prior_scale=1.0 after loading checkpoint")
    p.add_argument("--device", type=str, default="cpu", help="cpu or cuda (default: cpu)")
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--dry-run", action="store_true", help="Run 2 synthetic steps and exit")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = UniOMRConfig(
        d_model=args.d_model,
        n_enc_layers=args.n_enc_layers,
        n_dec_layers=args.n_dec_layers,
        n_heads=args.n_heads,
        keep_ratio=args.keep_ratio,
        dynamic_routing=bool(args.dynamic_routing),
        min_keep_ratio=args.min_keep_ratio,
        max_keep_ratio=args.max_keep_ratio,
        saliency_thr=args.saliency_thr,
        n_bg_summary=args.n_bg_summary,
        use_uv_aux=not args.no_uv_aux,
        backbone_stride=args.backbone_stride,
        mixstyle_prob=args.mixstyle_prob,
        tok_dropout=args.tok_dropout,
        mtp_k=args.mtp_k,
        grad_checkpoint=bool(args.grad_checkpoint),
        ckpt_enc_tokens=args.ckpt_enc_tokens,
        ckpt_dec_tokens=args.ckpt_dec_tokens,
    )

    if args.mode == "bench_browser":
        run_bench_browser(cfg, device_str=args.device)
        return 0

    run_train(args, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

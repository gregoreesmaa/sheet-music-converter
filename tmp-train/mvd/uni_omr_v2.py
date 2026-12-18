"""UniOMR v2 — Bleeding-Edge Full-Page & Handwritten OMR Architecture.

Combines Frontiers 2, 3, and 5 into a single WebGPU-ready (< 55 MB Hybrid
FP16/INT4-QAT) encoder-decoder architecture:

  1. ``AnisotropicMusicBackbone``:
     Lightweight depthwise-separable inverted-bottleneck blocks with parallel
     anisotropic strips (``1x9`` horizontal staff/beam + ``9x1`` vertical
     chord/stem + ``3x3`` local glyph) + GroupNorm/SiLU, plus a lossless
     ``P2 (/4)`` PixelUnshuffle lateral FPN skip fused into stages 3 and 4
     so tiny accidentals, augmentation dots, and ledger lines are never erased.
     (~5-6M params vs 15.4M in v1 ResNet).

  2. ``HybridAxialMergerEncoder`` (DeepSeek-OCR / Qwen3-VL inspired):
     - 2 layers of Row-then-Column Axial Attention (``O(N*(H'+W'))``) on the
       high-res ``/8`` grid with aspect-normalized 1D RoPE + QK-Norm.
     - 2x2 MLP Patch Merger (``/8 -> /16``) + ``InkTokenRouterV2`` (reusing
       v1's 2-patch eroded ``paper_gate``) capping dense memory tokens at
       ``k <= 3,072`` (25-50x fewer global attention FLOPs).
     - 4 layers of Global Interleaved ``[y, x]`` Aspect-Normalized 2D-RoPE
       Attention + QK-Norm (``(y, x)`` normalized to ``[0, 1]`` so 1280px and
       1536px share identical rotary phases).
     - Qwen3-VL DeepStack multi-level visual memory export: returns
       ``mem_levels = (mem_post_merger, mem_global_mid, mem_final)`` sharing
       the exact same routed spatial indices ``K <= 3,072``.

  3. Training-Only Zero-Inference-Cost Layout Aux Heads:
     - ``SysYHead``: predicts normalized ``y_center`` on ``<sys>`` decoder
       hidden states (eliminates ``<sys>`` vertical pointer skips).
     - ``SysCountHead``: predicts ``N_sys`` from pooled encoder memory
       (eliminates early ``<eos>``).
     - ``StaffSegHead``: predicts staff-line / ink band mask from high-res
       ``P2/P3`` features.
     - All 3 heads are bypassed at inference and stripped cleanly via
       ``strip_aux_heads()`` for ONNX/WebGPU export (0% browser cost).

  4. GQA Decoder + QK-Norm + DeepStack + MTP-4 + Hybrid FP16/INT4-QAT (``UniOMRv2Net``):
     - Grouped-Query Attention (``8 Q-heads / 2 KV-heads``) with ``RMSNorm(head_dim)``
       QK-Norm in both decoder self-attention and cross-attention (4x smaller
       WebGPU KV-cache RAM & bandwidth).
     - DeepStack early-layer visual fusion (layer 0 fuses ``mem_post_merger``,
       layer 1 fuses ``mem_global_mid``, layers >= 2 use ``mem_final`` directly)
       with 0% extra KV cache and < 0.5M params.
     - Preserves ``MTP-4`` (``mtp_k=4``) and reuses ``QATInt4Controller`` /
       ``fake_quant_int4_ste`` from ``uni_omr.py``.
     - Presets: ``UniOMRv2Config.small_45m()`` (~43M, <25 MB INT4) and
       ``UniOMRv2Config.edge85m()`` (d_model=512, ~81M, ~50 MB Hybrid
       FP16/INT4-QAT, <55 MB including group-32 FP16 scales).
"""

from __future__ import annotations

import math
import sys
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt


def _ckpt_call(mod: nn.Module, fn: Any, *args: Any) -> Any:
    """Invoke ``_grad_ckpt`` while pinning ``mod``'s ``.training`` mode across backward recomputation."""
    fwd_training = mod.training

    def _wrapped(*w_args: Any) -> Any:
        if mod.training == fwd_training:
            return fn(*w_args)
        prev = mod.training
        mod.train(fwd_training)
        try:
            return fn(*w_args)
        finally:
            mod.train(prev)

    return _grad_ckpt(_wrapped, *args, use_reentrant=False)

# Ensure sibling imports resolve regardless of CWD.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import data  # noqa: E402
import text_decode_guards  # noqa: E402
from uni_omr import (  # noqa: E402
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SYS_ID,
    SYS_TOKEN,
    UNI_ID_TO_TOKEN,
    UNI_TOKEN_TO_ID,
    VOCAB_SIZE,
    InkTokenRouter,
    MixStyle2d,
    MTPHead as _BaseMTPHead,
    QATInt4Controller,
    RMSNorm as _BaseRMSNorm,
    RoPE1D,
    SwiGLU,
    _CUDA_SDPA_BACKENDS,
    _SDPA_HAS_SET_PRIORITY,
    _SDPBackend,
    _sdpa_kernel,
    apply_rope,
    decode_uni,
    encode_uni,
    fake_quant_int4_ste,
)

__all__ = [
    "PAD_ID",
    "BOS_ID",
    "EOS_ID",
    "SYS_ID",
    "SYS_TOKEN",
    "VOCAB_SIZE",
    "UNI_TOKEN_TO_ID",
    "UNI_ID_TO_TOKEN",
    "encode_uni",
    "decode_uni",
    "UniOMRv2Config",
    "AnisotropicMusicBlock",
    "AnisotropicMusicBackbone",
    "AspectNormalizedRoPE1D",
    "AspectNormalizedRoPE2D",
    "AxialEncoderLayer",
    "PatchMerger2x2",
    "PatchMerger1x2",
    "warm_start_patch_merger_2x2_to_1x2",
    "InkTokenRouterV2",
    "GlobalEncoderLayer",
    "HybridAxialMergerEncoder",
    "SysYHead",
    "SysCountHead",
    "StaffSegHead",
    "StrokeHogHead",
    "FourierCoordMLP",
    "ChainedMTPHead",
    "BD3ReMDMRepairHead",
    "GroupedQueryAttention",
    "DeepStackFusion",
    "GQADecoderLayer",
    "LearnableTaskWeights",
    "chunked_lm_head_active_ce",
    "chunked_active_ce_from_logits",
    "chunked_mtp_active_ce",
    "QATInt4ControllerV2",
    "UniOMRv2Net",
    "compute_sys_y_loss",
    "compute_sys_count_loss",
    "compute_staff_seg_loss",
    "compute_stroke_hog_target",
    "compute_stroke_hog_loss",
    "build_text_aux_targets",
    "sample_bd3_complementary_views",
    "compute_bd3_repair_loss",
    "warm_start_from_v265_checkpoint",
    "set_bekern_full_stage",
    "restore_bekern_full_stage1_frozen_slices",
    "fake_quant_int4_ste",
    "QATInt4Controller",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HAS_F_RMS_NORM: bool = hasattr(F, "rms_norm")


def _active_compute_dtype(x: torch.Tensor) -> torch.dtype:
    """Return active autocast dtype for ``x.device.type`` when enabled, else ``x.dtype``."""
    if torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type)
    return x.dtype


def _is_qat_linear_active(mod: nn.Linear) -> bool:
    """Return True if ``mod`` has an active QAT-INT4 monkey-patch (zero state_dict change)."""
    return bool(getattr(mod, "_qat_enabled", False))


class RMSNorm(_BaseRMSNorm):
    """ONNX-safe fused RMSNorm using native PyTorch ``F.rms_norm`` (zero state_dict change)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__(dim, eps=eps)
        self._normalized_shape: Tuple[int, ...] = (int(dim),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_F_RMS_NORM and not torch.onnx.is_in_onnx_export():
            if x.dtype in (torch.bfloat16, torch.float16):
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    return F.rms_norm(x, self._normalized_shape, self.weight.to(x.dtype), self.eps)
            return F.rms_norm(x, self._normalized_shape, self.weight, self.eps)
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class GroupNorm(nn.GroupNorm):
    """BF16/FP16-preserving GroupNorm under AMP autocast (zero state_dict change)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_autocast_enabled(x.device.type) and not torch.onnx.is_in_onnx_export():
            dt = torch.get_autocast_dtype(x.device.type)
            if dt in (torch.bfloat16, torch.float16):
                w = self.weight.to(dt) if self.weight is not None else None
                b = self.bias.to(dt) if self.bias is not None else None
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    return F.group_norm(x.to(dt), self.num_groups, w, b, self.eps)
        return super().forward(x)


def _fused_unit_rms_norm(x: torch.Tensor, dim: int, eps: float) -> torch.Tensor:
    """Apply weightless ``F.rms_norm`` preserving BF16/FP16 under autocast."""
    if x.dtype in (torch.bfloat16, torch.float16):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return F.rms_norm(x, (dim,), None, eps)
    return F.rms_norm(x, (dim,), None, eps)


class _UniqueIndexSelect(torch.autograd.Function):
    """Non-atomic backward for unique-index row gather via ``index_copy_``."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(idx)
        ctx.num_rows = int(x.shape[0])
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (idx,) = ctx.saved_tensors
        grad_x = grad_out.new_zeros((ctx.num_rows,) + tuple(grad_out.shape[1:]))
        grad_x.index_copy_(0, idx, grad_out)
        return grad_x, None


class MTPHead(_BaseMTPHead):
    """ONNX-safe MTP projection head using v2 fused ``RMSNorm`` (zero state_dict change)."""

    def __init__(self, d_model: int) -> None:
        nn.Module.__init__(self)
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)


def _group_count(channels: int, max_groups: int = 16) -> int:
    g = min(max_groups, channels)
    while g > 1 and (channels % g != 0):
        g -= 1
    return g


def _lru_get(cache: "OrderedDict[Any, Any]", key: Any) -> Any:
    val = cache.get(key)
    if val is not None:
        cache.move_to_end(key)
    return val


def _lru_put(cache: "OrderedDict[Any, Any]", key: Any, value: Any, max_size: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)


_SOBEL_KXY_CACHE: Dict[torch.device, torch.Tensor] = {}
_CAUSAL_MASK_CACHE: "OrderedDict[Tuple[int, int, torch.device], torch.Tensor]" = OrderedDict()
_CAUSAL_MASK_CACHE_MAX: int = 32


def _get_sobel_kxy(device: torch.device) -> torch.Tensor:
    kxy = _SOBEL_KXY_CACHE.get(device)
    if kxy is None:
        kxy = (
            torch.tensor(
                [
                    [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]],
                    [[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]],
                ],
                device=device,
                dtype=torch.float32,
            )
            * 0.25
        )
        _SOBEL_KXY_CACHE[device] = kxy
    return kxy


def _get_causal_offset_mask(lq: int, past_len: int, device: torch.device) -> torch.Tensor:
    if torch.compiler.is_compiling():
        total_k = past_len + lq
        row_idx = torch.arange(lq, device=device).unsqueeze(1) + past_len
        col_idx = torch.arange(total_k, device=device).unsqueeze(0)
        return col_idx <= row_idx
    key = (lq, past_len, device)
    mask = _lru_get(_CAUSAL_MASK_CACHE, key)
    if mask is None:
        total_k = past_len + lq
        row_idx = torch.arange(lq, device=device).unsqueeze(1) + past_len
        col_idx = torch.arange(total_k, device=device).unsqueeze(0)
        mask = col_idx <= row_idx
        _lru_put(_CAUSAL_MASK_CACHE, key, mask, _CAUSAL_MASK_CACHE_MAX)
    return mask


def _apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to a single tensor ``(B, H, L, D)`` (avoids double rotation in CLA consumers)."""
    half = x.shape[-1] // 2
    c = cos[..., :half]
    s = sin[..., :half]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)


_CUDA_SDPA_BACKENDS_CACHE: Dict[int, List[Any]] = {}
_DEVICE_VRAM_GB_CACHE: Dict[int, float] = {}
_VALID_MUSIC_BODY_CACHE: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
_TEXT_OPEN_LUT_CACHE: Dict[Tuple[int, torch.device], torch.Tensor] = {}
_POS_WEIGHT_CACHE: Dict[Tuple[float, torch.device], torch.Tensor] = {}
_PLAUSIBLE_TOK_LUT_CACHE: Dict[
    Tuple[int, torch.device],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}
_TOK_DROPOUT_PROTECTED_LUT_CACHE: Dict[Tuple[int, bool, torch.device], torch.Tensor] = {}
_TOK_DROPOUT_PROTECTED_EXACT: Tuple[str, ...] = ("a-2", "a-1", "a1", "a2")
_TOK_DROPOUT_PROTECTED_PREFIXES: Tuple[str, ...] = ("dyn-", "art-")


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    """Per-sample stochastic depth (DropPath) with zero parameters and zero eval overhead."""
    if (not training) or drop_prob <= 0.0:
        return x
    keep_prob = 1.0 - float(drop_prob)
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        mask.div_(keep_prob)
    return x * mask


def _get_plausible_tok_luts(
    vocab_size: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return device-cached LUTs for class-preserving plausible pitch/duration perturbations."""
    key = (int(vocab_size), device)
    cached = _PLAUSIBLE_TOK_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    v = int(vocab_size)
    ident = torch.arange(v, device=device, dtype=torch.long)
    is_pitch = torch.zeros(v, device=device, dtype=torch.bool)
    pitch_prev = ident.clone()
    pitch_next = ident.clone()
    is_dur = torch.zeros(v, device=device, dtype=torch.bool)
    dur_prev = ident.clone()
    dur_next = ident.clone()

    t2i = bekern_full.FULL_TOKEN_TO_ID
    step_ids = [t2i[s] for s in ("A", "B", "C", "D", "E", "F", "G") if s in t2i and t2i[s] < v]
    if len(step_ids) >= 2:
        n_s = len(step_ids)
        for i, tid in enumerate(step_ids):
            is_pitch[tid] = True
            pitch_prev[tid] = step_ids[(i - 1) % n_s]
            pitch_next[tid] = step_ids[(i + 1) % n_s]
    oct_ids = [t2i[str(o)] for o in range(9) if str(o) in t2i and t2i[str(o)] < v]
    if len(oct_ids) >= 2:
        n_o = len(oct_ids)
        for i, tid in enumerate(oct_ids):
            is_pitch[tid] = True
            pitch_prev[tid] = oct_ids[i - 1] if i > 0 else oct_ids[1]
            pitch_next[tid] = oct_ids[i + 1] if i + 1 < n_o else oct_ids[n_o - 2]
    dur_names = ("breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th")
    dur_ids = [t2i[d] for d in dur_names if d in t2i and t2i[d] < v]
    if len(dur_ids) >= 2:
        n_d = len(dur_ids)
        for i, tid in enumerate(dur_ids):
            is_dur[tid] = True
            dur_prev[tid] = dur_ids[i - 1] if i > 0 else dur_ids[1]
            dur_next[tid] = dur_ids[i + 1] if i + 1 < n_d else dur_ids[n_d - 2]

    val = (is_pitch, pitch_prev, pitch_next, is_dur, dur_prev, dur_next)
    _PLAUSIBLE_TOK_LUT_CACHE[key] = val
    return val


def _get_tok_dropout_protected_lut(
    vocab_size: int, device: torch.device, *, is_bekern_full: bool = True
) -> torch.Tensor:
    """Return cached 1D bool LUT of tokens protected from ``tok_dropout`` / span-overwrite.

    Protects accidentals (``a-2``, ``a-1``, ``a1``, ``a2``), dynamics (``dyn-*``),
    and articulations (``art-*``) so rare expressive/accidental ink cues are never
    corrupted or overwritten during input token perturbation.
    """
    v = int(vocab_size)
    bf = bool(is_bekern_full) or bekern_full.is_bekern_full_vocab_size(v)
    key = (v, bf, device)
    cached = _TOK_DROPOUT_PROTECTED_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    id_to_tok = bekern_full.FULL_ID_TO_TOKEN if bf else UNI_ID_TO_TOKEN
    lut = torch.zeros(v, device=device, dtype=torch.bool)
    prot_ids = [
        int(tid)
        for tid, tok in id_to_tok.items()
        if 0 <= int(tid) < v
        and (
            tok in _TOK_DROPOUT_PROTECTED_EXACT
            or tok.startswith(_TOK_DROPOUT_PROTECTED_PREFIXES)
        )
    ]
    if prot_ids:
        lut[torch.tensor(prot_ids, device=device, dtype=torch.long)] = True
    _TOK_DROPOUT_PROTECTED_LUT_CACHE[key] = lut
    return lut


def _get_valid_music_body_pool(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    pool = _VALID_MUSIC_BODY_CACHE.get(key)
    if pool is None:
        pool = torch.tensor(bekern_full.VALID_MUSIC_BODY_TOKEN_IDS, device=device, dtype=dtype)
        _VALID_MUSIC_BODY_CACHE[key] = pool
    return pool


def _get_text_open_lut(vocab_size: int, device: torch.device) -> torch.Tensor:
    key = (int(vocab_size), device)
    lut = _TEXT_OPEN_LUT_CACHE.get(key)
    if lut is None:
        lut = torch.zeros(int(vocab_size), device=device, dtype=torch.bool)
        valid_ids = [int(tid) for tid in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS if 0 <= int(tid) < int(vocab_size)]
        if valid_ids:
            lut[torch.tensor(valid_ids, device=device, dtype=torch.long)] = True
        _TEXT_OPEN_LUT_CACHE[key] = lut
    return lut


def _get_pos_weight_tensor(val: float, device: torch.device) -> torch.Tensor:
    key = (float(val), device)
    t = _POS_WEIGHT_CACHE.get(key)
    if t is None:
        t = torch.tensor(float(val), device=device, dtype=torch.float32)
        _POS_WEIGHT_CACHE[key] = t
    return t


def _get_cuda_sdpa_backends(device: torch.device) -> List[Any]:
    idx = int(device.index) if device.index is not None else 0
    cached = _CUDA_SDPA_BACKENDS_CACHE.get(idx)
    if cached is not None:
        return cached
    backends = list(_CUDA_SDPA_BACKENDS)
    if (
        sys.platform.startswith("linux")
        and _SDPBackend is not None
        and hasattr(_SDPBackend, "FLASH_ATTENTION")
        and _SDPA_HAS_SET_PRIORITY
    ):
        try:
            major, _ = torch.cuda.get_device_capability(device)
            if major >= 8:
                backends = [
                    _SDPBackend.FLASH_ATTENTION,
                    _SDPBackend.EFFICIENT_ATTENTION,
                    _SDPBackend.MATH,
                ]
                if major >= 9 and hasattr(_SDPBackend, "CUDNN_ATTENTION"):
                    backends = [
                        _SDPBackend.FLASH_ATTENTION,
                        _SDPBackend.CUDNN_ATTENTION,
                        _SDPBackend.EFFICIENT_ATTENTION,
                        _SDPBackend.MATH,
                    ]
        except Exception:
            pass
    _CUDA_SDPA_BACKENDS_CACHE[idx] = backends
    return backends


def _should_pad_diff_qk(device: torch.device, in_onnx: bool) -> bool:
    """Return True when FlashAttention-2 / cuDNN SDPA is active and benefits from d_qk == d_v."""
    if in_onnx or device.type != "cuda" or _SDPBackend is None:
        return False
    backends = _get_cuda_sdpa_backends(device)
    return (
        (hasattr(_SDPBackend, "FLASH_ATTENTION") and _SDPBackend.FLASH_ATTENTION in backends)
        or (hasattr(_SDPBackend, "CUDNN_ATTENTION") and _SDPBackend.CUDNN_ATTENTION in backends)
    )


def _get_device_vram_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    idx = int(device.index) if device.index is not None else 0
    vram_gb = _DEVICE_VRAM_GB_CACHE.get(idx)
    if vram_gb is None:
        try:
            props = torch.cuda.get_device_properties(device)
            vram_gb = float(props.total_memory) / (1024.0 ** 3)
        except Exception:
            vram_gb = 0.0
        _DEVICE_VRAM_GB_CACHE[idx] = vram_gb
    return vram_gb


def _get_grad_ckpt_thresholds(device: torch.device) -> Tuple[int, int, int]:
    """Return ``(global_thr, dec_full_thr, dec_ffn_thr)`` scaled by total GPU VRAM."""
    vram_gb = _get_device_vram_gb(device)
    if vram_gb >= 64.0:
        return (24576, 16384, 8192)
    if vram_gb >= 32.0:
        return (12288, 8192, 4096)
    if vram_gb >= 20.0:
        return (6400, 4096, 2048)
    return (2048, 1024, 512)


def _sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    enable_gqa: bool = False,
    scale: Optional[float] = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """SDPA wrapper: cuDNN (Hopper+) -> FlashAttention-2 -> CUTLASS on Linux, CUTLASS on Windows."""
    sdpa_kwargs: Dict[str, Any] = dict(attn_mask=attn_mask, dropout_p=float(dropout_p), is_causal=is_causal)
    if enable_gqa:
        sdpa_kwargs["enable_gqa"] = True
    if scale is not None:
        sdpa_kwargs["scale"] = scale
    if q.device.type == "cuda" and _sdpa_kernel is not None and not torch.compiler.is_compiling():
        backends = _get_cuda_sdpa_backends(q.device)
        if _SDPA_HAS_SET_PRIORITY:
            with _sdpa_kernel(backends, set_priority=True):
                return F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
        if attn_mask is None:
            with _sdpa_kernel(backends):
                return F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
    return F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class UniOMRv2Config:
    d_model: int = 384
    n_heads: int = 8
    n_kv_heads: int = 2
    n_axial_layers: int = 2
    n_global_layers: int = 4
    n_dec_layers: int = 8
    ffn_mult: float = 4.0
    axial_ffn_mult: float = 2.0
    dropout: float = 0.1
    vocab_size: int = VOCAB_SIZE
    pad_id: Optional[int] = None
    bos_id: Optional[int] = None
    eos_id: Optional[int] = None
    sys_id: Optional[int] = None
    music_vocab_end: Optional[int] = None

    # Backbone channels & blocks (stages 1..4: /2, /4, /8, /8)
    backbone_channels: Tuple[int, int, int, int] = (64, 128, 240, 448)
    backbone_blocks: Tuple[int, int, int, int] = (1, 2, 3, 3)
    backbone_expand: float = 2.0
    stage_expand: Optional[Tuple[float, float, float, float]] = None
    mixstyle_prob: float = 0.0

    # Router & token budget
    keep_ratio: float = 0.40
    dynamic_routing: bool = True
    min_keep_ratio: float = 0.15
    max_keep_ratio: float = 0.75
    saliency_thr: float = 0.05
    router_eval_thr: Optional[float] = None
    max_mem_tokens: int = 10240
    n_bg_summary: int = 4
    use_ink_prior: bool = True
    adaptive_ink_target: bool = True
    router_hidden: int = 64
    vrfm_band_alpha: float = 0.30

    # Training-only layout & stroke-gradient auxiliary heads (0% inference cost)
    use_sys_y_aux: bool = True
    use_sys_count_aux: bool = True
    use_staff_seg_aux: bool = True
    use_stroke_hog_head: bool = True

    # Frontier 2025-2026 visual upgrades (iRoPE, RoPE-exempt registers, V2PE RoPE jitter)
    irope_nope_every: int = 4
    n_register_tokens: int = 4
    rope_jitter: float = 0.08

    # Decoder / MTP / RoPE
    mtp_k: int = 4
    tok_dropout: float = 0.0
    max_dec_len: int = 4096
    rope_base: float = 10000.0
    dec_rope_base: float = 10000.0
    rope_coord_scale: float = 128.0
    grad_checkpoint: bool = False

    # Iter 15 promoted upgrades (ALL default False/None/0 for 100% backward compatibility)
    dec_ffn_mult: Optional[float] = None
    use_yoco_cla: bool = False
    yoco_cross_banks: Tuple[int, ...] = (0, 3, 7)
    deepstack_bank_map: Optional[Tuple[int, ...]] = None
    yoco_cross_kv_heads: Optional[int] = None
    yoco_self_kv_heads: Optional[int] = None
    use_resformer_v_res: bool = False
    use_diff_cross_attn: bool = False
    use_coordkey_ca: bool = False
    coord_dim: int = 16
    coord_mlp_hidden: int = 128
    coord_n_freqs: int = 16
    mode_gate_layers: int = 0
    mode_gate_rank: int = 32
    use_chained_mtp: bool = False
    text_aux_vocab_size: int = 0
    text_aux_loss_weight: float = 0.0
    use_quantvla_head_temp: bool = False
    use_bd3_repair_head: bool = False
    bd3_d_rep: int = 256
    bd3_n_heads: int = 4
    bd3_d_ff: int = 512
    bd3_n_layers: int = 2
    bd3_block_size: int = 32

    # Iter 16 bekern-full upgrades (ALL default False/0/0.75 for 100% backward compatibility)
    bekern_full: bool = False
    use_text_aux_head: bool = False
    text_vocab_size: int = 0
    mode_gate_conf_thresh: float = 0.75
    text_mode_gate_pos_weight: float = 8.0

    # Iter 17 EXP-ARCH-02: opt-in anisotropic 1x2 patch merger (/8 vertical x /16 horizontal)
    aniso_patch_merger: bool = False
    # EXP-V3-01: Pack 2x1 vertical P2 (/4) sub-bands into PatchMerger1x2 (0 extra memory tokens).
    p2_subpatch_pack: bool = False
    # EXP-V3-04: Opt-in SystemLayout / SysStaffBarHead / VerticalConvSysCount / Soft Gaussian Band Bias.
    sys_staff_bar_head: bool = False
    vertical_conv_sys_count: bool = False
    soft_band_cross_attn: bool = False
    # EXP-V3-05: Opt-in zero-init Visual-Evidence-Gated Cross-Attention Residual.
    visual_gated_xattn: bool = False
    # EXP-V3-03: Opt-in anisotropic Y-RoPE scale & inference-active StaffGeometryField + zero-init FiLM.
    rope_coord_scale_y: Optional[float] = None
    staff_geometry_field: bool = False

    # Wave-A EXP-A01: opt-in zero-init ColumnarStaffRectifier (+0.08M, default False)
    enable_staff_rectifier: bool = False
    rectifier_hidden: int = 64
    rectifier_max_disp: float = 0.06
    rectifier_smooth_weight: float = 0.05

    # Wave-A EXP-A12: opt-in Vertical-Profile StructureVerifyHead + zero-init EosProgressGate (+0.55M, default False)
    enable_vprofile_struct_head: bool = False
    vprofile_struct_loss_weight: float = 0.20
    vprofile_hidden: int = 128
    eos_gate_hidden: int = 256

    # EXP-Z0 Arm C (Option C2): opt-in SigLIP2-SO400M-NaFlex dynamic-aspect ViT encoder
    # (zero InkTokenRouter, zero custom conv stem; default "aniso_hybrid" = 100% legacy parity)
    vision_backbone: str = "aniso_hybrid"
    siglip2_model_id: str = "google/siglip2-so400m-patch16-naflex"
    siglip2_max_patches: int = 1536
    siglip2_pretrained: bool = True
    siglip2_vision_config: Optional[Dict[str, Any]] = None

    # Opt-in interior-percentile dark-border thresholding in InkTokenRouterV2 (default False for parity)
    percentile_border_thr: bool = False
    # EXP-U04 (Idea 15): opt-in thin-symbol saliency pooling, bg percentile, and jittered adaptive k_train
    router_ink_max_weight: float = 0.5
    router_bg_percentile: float = 0.10
    adaptive_k_train: bool = False
    adaptive_k_train_jitter: Tuple[float, float] = (0.85, 1.25)
    # Phase 4: opt-in 11-class ProseLayoutHead on encoder p3.detach() + Two-Gear scale embeddings (default False for parity)
    use_prose_layout_head: bool = False
    use_scale_id_emb: bool = False

    # Anti-overfitting training-only regularizers (zero state_dict change, zero eval/ONNX overhead)
    coord_dropout: float = 0.10
    backbone_drop_path: float = 0.10
    p2_pack_drop_prob: float = 0.20
    p2_lateral_drop_prob: float = 0.10
    sa_attn_dropout: float = 0.10
    detach_text_aux_kvs: bool = True
    part_name_drop_prob: float = 0.0

    # EXP-DIFF-01..03: Live differentiable hyperparameters (ALL default False for 100% backward parity)
    learnable_task_weights: bool = False
    learnable_coordkey_scale: bool = False
    learnable_router_temp: bool = False
    learnable_router_blend: bool = False

    # G11 GPU Model Visual Invariance (ALL default 0.0 / False for 100% checkpoint & eval parity)
    g11_batch_fda_prob: float = 0.0
    g11_batch_fda_beta_min: float = 0.01
    g11_batch_fda_beta_max: float = 0.12
    g11_local_band_mixstyle_prob: float = 0.0
    g11_local_band_mixstyle_bands: Tuple[int, int] = (2, 6)
    g11_style_norm_drop_prob: float = 0.0
    g11_polarity_aug_prob: float = 0.0
    g11_enc_patch_drop_prob: float = 0.0
    g11_enable_style_adv_head: bool = False
    g11_style_adv_num_classes: int = 16
    g11_style_adv_hidden_dim: int = 256
    g11_style_adv_lambda: float = 1.0

    # Iter 37 upgrades (ALL default False/48 for 100% backward & iter36 checkpoint parity)
    use_upgear_head: bool = False
    use_system_ribbon_head: bool = False
    use_query_spatial_bias: bool = False
    use_tag_insert_editor: bool = False
    tag_insert_canvas_len: int = 48
    # Iter 39 Unified Spatial Layout Spine (default False for 100% iter38 state_dict parity)
    use_vertical_spatial_layout_head: bool = False

    # Model iteration number: bump on EVERY model change. Stamped into every
    # checkpoint; --resume refuses cross-iteration continuation (warm-start
    # across iterations via --init-from instead). Legacy presets leave 0.
    # Kept LAST so positional construction of older fields never shifts.
    iteration: int = 0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        head_dim = self.d_model // self.n_heads
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be divisible by 4 for RoPE2D")
        if self.max_mem_tokens < max(1, self.n_bg_summary + 1):
            raise ValueError(f"max_mem_tokens ({self.max_mem_tokens}) must exceed n_bg_summary ({self.n_bg_summary})")
        if self.n_register_tokens < 0:
            raise ValueError(f"n_register_tokens ({self.n_register_tokens}) must be >= 0")
        if self.irope_nope_every < 0:
            raise ValueError(f"irope_nope_every ({self.irope_nope_every}) must be >= 0")
        self.rope_jitter = float(max(0.0, self.rope_jitter))
        self.dec_rope_base = float(self.dec_rope_base)
        if self.dec_rope_base <= 0.0:
            raise ValueError(f"dec_rope_base ({self.dec_rope_base}) must be > 0")
        self.mixstyle_prob = float(max(0.0, min(1.0, self.mixstyle_prob)))
        self.vrfm_band_alpha = float(max(0.0, self.vrfm_band_alpha))
        if self.stage_expand is not None:
            se = tuple(float(x) for x in self.stage_expand)
            if len(se) != 4:
                raise ValueError(f"stage_expand must have length 4, got {se}")
            self.stage_expand = se
        if self.deepstack_bank_map is not None:
            self.deepstack_bank_map = tuple(int(x) for x in self.deepstack_bank_map)
        if self.yoco_cross_kv_heads is not None:
            if self.n_heads % int(self.yoco_cross_kv_heads) != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by yoco_cross_kv_heads ({self.yoco_cross_kv_heads})"
                )
            self.yoco_cross_kv_heads = int(self.yoco_cross_kv_heads)
        if self.yoco_self_kv_heads is not None:
            if self.n_heads % int(self.yoco_self_kv_heads) != 0:
                raise ValueError(
                    f"n_heads ({self.n_heads}) must be divisible by yoco_self_kv_heads ({self.yoco_self_kv_heads})"
                )
            self.yoco_self_kv_heads = int(self.yoco_self_kv_heads)
        if self.use_resformer_v_res and not self.use_yoco_cla:
            raise ValueError("use_resformer_v_res=True requires use_yoco_cla=True")
        if self.use_yoco_cla:
            banks = tuple(sorted(set(int(b) for b in self.yoco_cross_banks if 0 <= int(b) < self.n_dec_layers)))
            if not banks or banks[0] != 0:
                banks = (0,) + tuple(b for b in banks if b != 0)
            self.yoco_cross_banks = banks
        if self.use_diff_cross_attn and (head_dim % 2 != 0):
            raise ValueError(f"head_dim ({head_dim}) must be even when use_diff_cross_attn=True")
        if self.use_diff_cross_attn and self.use_coordkey_ca and (int(self.coord_dim) % 2 != 0):
            raise ValueError(f"coord_dim ({self.coord_dim}) must be even when combining Diff + CoordKey")
        if self.use_bd3_repair_head and (int(self.bd3_d_rep) % int(self.bd3_n_heads) != 0):
            raise ValueError(
                f"bd3_d_rep ({self.bd3_d_rep}) must be divisible by bd3_n_heads ({self.bd3_n_heads})"
            )
        for _name in ("pad_id", "bos_id", "eos_id", "sys_id"):
            _val = getattr(self, _name)
            if _val is not None:
                _ival = int(_val)
                if not (0 <= _ival < self.vocab_size):
                    raise ValueError(f"{_name} ({_ival}) must be in [0, vocab_size={self.vocab_size})")
                setattr(self, _name, _ival)
        if self.music_vocab_end is not None:
            _mve = int(self.music_vocab_end)
            if not (1 <= _mve <= self.vocab_size):
                raise ValueError(
                    f"music_vocab_end ({_mve}) must be in [1, vocab_size={self.vocab_size}]"
                )
            self.music_vocab_end = _mve
        self.vision_backbone = str(self.vision_backbone).strip().lower()
        if self.vision_backbone not in ("aniso_hybrid", "siglip2_naflex"):
            raise ValueError(
                f"vision_backbone ({self.vision_backbone!r}) must be 'aniso_hybrid' or 'siglip2_naflex'"
            )
        if int(self.siglip2_max_patches) < 1:
            raise ValueError(f"siglip2_max_patches ({self.siglip2_max_patches}) must be >= 1")
        self.mode_gate_conf_thresh = float(max(0.0, min(1.0, self.mode_gate_conf_thresh)))
        self.aniso_patch_merger = bool(self.aniso_patch_merger)
        self.p2_subpatch_pack = bool(self.p2_subpatch_pack)
        self.sys_staff_bar_head = bool(self.sys_staff_bar_head)
        self.vertical_conv_sys_count = bool(self.vertical_conv_sys_count)
        self.soft_band_cross_attn = bool(self.soft_band_cross_attn)
        self.visual_gated_xattn = bool(self.visual_gated_xattn)
        self.rope_coord_scale_y = (
            float(self.rope_coord_scale_y) if self.rope_coord_scale_y is not None else None
        )
        self.staff_geometry_field = bool(self.staff_geometry_field)
        self.percentile_border_thr = bool(self.percentile_border_thr)
        self.router_ink_max_weight = float(max(0.0, min(1.0, self.router_ink_max_weight)))
        self.router_bg_percentile = float(max(0.0, min(0.5, self.router_bg_percentile)))
        self.adaptive_k_train = bool(self.adaptive_k_train)
        _j_lo, _j_hi = (float(self.adaptive_k_train_jitter[0]), float(self.adaptive_k_train_jitter[1]))
        if _j_lo <= 0.0 or _j_hi < _j_lo:
            raise ValueError(f"adaptive_k_train_jitter must satisfy 0 < lo <= hi, got {self.adaptive_k_train_jitter}")
        self.adaptive_k_train_jitter = (_j_lo, _j_hi)
        self.coord_dropout = float(max(0.0, min(1.0, self.coord_dropout)))
        self.backbone_drop_path = float(max(0.0, min(1.0, self.backbone_drop_path)))
        self.p2_pack_drop_prob = float(max(0.0, min(1.0, self.p2_pack_drop_prob)))
        self.p2_lateral_drop_prob = float(max(0.0, min(1.0, self.p2_lateral_drop_prob)))
        self.sa_attn_dropout = float(max(0.0, min(1.0, self.sa_attn_dropout)))
        self.detach_text_aux_kvs = bool(self.detach_text_aux_kvs)
        self.part_name_drop_prob = float(max(0.0, min(1.0, self.part_name_drop_prob)))
        self.learnable_task_weights = bool(self.learnable_task_weights)
        self.learnable_coordkey_scale = bool(self.learnable_coordkey_scale)
        self.learnable_router_temp = bool(self.learnable_router_temp)
        self.learnable_router_blend = bool(self.learnable_router_blend)
        self.g11_batch_fda_prob = float(max(0.0, min(1.0, self.g11_batch_fda_prob)))
        self.g11_batch_fda_beta_min = float(max(0.005, min(0.12, self.g11_batch_fda_beta_min)))
        self.g11_batch_fda_beta_max = float(max(self.g11_batch_fda_beta_min, min(0.12, self.g11_batch_fda_beta_max)))
        self.g11_local_band_mixstyle_prob = float(max(0.0, min(1.0, self.g11_local_band_mixstyle_prob)))
        self.g11_local_band_mixstyle_bands = (
            max(2, int(self.g11_local_band_mixstyle_bands[0])),
            max(2, int(self.g11_local_band_mixstyle_bands[1])),
        )
        self.g11_style_norm_drop_prob = float(max(0.0, min(1.0, self.g11_style_norm_drop_prob)))
        self.g11_polarity_aug_prob = float(max(0.0, min(0.02, self.g11_polarity_aug_prob)))
        self.g11_enc_patch_drop_prob = float(max(0.0, min(0.5, self.g11_enc_patch_drop_prob)))
        self.g11_enable_style_adv_head = bool(self.g11_enable_style_adv_head)
        self.g11_style_adv_num_classes = max(2, int(self.g11_style_adv_num_classes))
        self.g11_style_adv_hidden_dim = max(32, int(self.g11_style_adv_hidden_dim))
        self.g11_style_adv_lambda = float(max(0.0, self.g11_style_adv_lambda))
        self.use_upgear_head = bool(self.use_upgear_head)
        self.use_system_ribbon_head = bool(self.use_system_ribbon_head)
        self.use_query_spatial_bias = bool(self.use_query_spatial_bias)
        self.use_tag_insert_editor = bool(self.use_tag_insert_editor)
        self.tag_insert_canvas_len = max(1, int(self.tag_insert_canvas_len))
        self.use_vertical_spatial_layout_head = bool(self.use_vertical_spatial_layout_head)

    def resolved_pad_id(self) -> int:
        """Return explicit ``pad_id`` if set, else bekern-full/legacy fallback."""
        if self.pad_id is not None:
            return int(self.pad_id)
        v = int(self.vocab_size)
        if self.bekern_full or bekern_full.is_bekern_full_vocab_size(v):
            return bekern_full.PAD_ID
        return PAD_ID if v == VOCAB_SIZE else (v - 4)

    def resolved_bos_id(self) -> int:
        """Return explicit ``bos_id`` if set, else bekern-full/legacy fallback."""
        if self.bos_id is not None:
            return int(self.bos_id)
        v = int(self.vocab_size)
        if self.bekern_full or bekern_full.is_bekern_full_vocab_size(v):
            return bekern_full.BOS_ID
        return BOS_ID if v == VOCAB_SIZE else (v - 3)

    def resolved_eos_id(self) -> int:
        """Return explicit ``eos_id`` if set, else bekern-full/legacy fallback."""
        if self.eos_id is not None:
            return int(self.eos_id)
        v = int(self.vocab_size)
        if self.bekern_full or bekern_full.is_bekern_full_vocab_size(v):
            return bekern_full.EOS_ID
        return EOS_ID if v == VOCAB_SIZE else (v - 2)

    def resolved_sys_id(self) -> int:
        """Return explicit ``sys_id`` if set, else bekern-full/legacy fallback."""
        if self.sys_id is not None:
            return int(self.sys_id)
        v = int(self.vocab_size)
        if self.bekern_full or bekern_full.is_bekern_full_vocab_size(v):
            return bekern_full.SYS_ID
        return SYS_ID if v == VOCAB_SIZE else (v - 1)

    def resolved_music_vocab_end(self) -> int:
        """Return exclusive upper bound for random music tokens in ``tok_dropout``."""
        if self.music_vocab_end is not None:
            return int(self.music_vocab_end)
        v = int(self.vocab_size)
        if self.bekern_full or bekern_full.is_bekern_full_vocab_size(v):
            return bekern_full.MUSIC_VOCAB_END
        if v == VOCAB_SIZE:
            return len(data.VOCAB)
        pad_id = self.resolved_pad_id()
        if (v // 2) < pad_id <= v:
            return pad_id
        return max(1, v)

    @classmethod
    def small_45m(cls, **overrides: Any) -> "UniOMRv2Config":
        """~43M total params (~42M infer), < 25 MB pure INT4, ~32 MB Hybrid FP16/INT4-QAT."""
        params: Dict[str, Any] = dict(
            d_model=384,
            n_heads=8,
            n_kv_heads=2,
            n_axial_layers=2,
            n_global_layers=4,
            n_dec_layers=8,
            ffn_mult=4.0,
            axial_ffn_mult=2.0,
            backbone_channels=(64, 128, 240, 448),
            backbone_blocks=(1, 2, 3, 3),
            backbone_expand=2.0,
            router_hidden=64,
            max_mem_tokens=3072,
            mtp_k=4,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def edge85m(cls, **overrides: Any) -> "UniOMRv2Config":
        """d_model=512, ~81M total params (~80M infer), ~50 MB Hybrid FP16/INT4-QAT (< 55 MB w/ scales)."""
        params: Dict[str, Any] = dict(
            d_model=512,
            n_heads=8,
            n_kv_heads=2,
            n_axial_layers=2,
            n_global_layers=4,
            n_dec_layers=10,
            ffn_mult=4.0,
            axial_ffn_mult=2.0,
            backbone_channels=(64, 128, 240, 448),
            backbone_blocks=(1, 2, 3, 3),
            backbone_expand=2.0,
            router_hidden=64,
            max_mem_tokens=3072,
            mtp_k=4,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def pro200m(cls, **overrides: Any) -> "UniOMRv2Config":
        """d_model=768, ~195M infer params, ~120 MB Hybrid FP16/INT4-QAT (< 135 MB w/ scales)."""
        params: Dict[str, Any] = dict(
            d_model=768,
            n_heads=12,
            n_kv_heads=4,
            n_axial_layers=0,
            n_global_layers=8,
            n_dec_layers=12,
            ffn_mult=3.5,
            axial_ffn_mult=2.0,
            backbone_channels=(64, 128, 240, 448),
            backbone_blocks=(1, 2, 3, 3),
            backbone_expand=2.0,
            router_hidden=64,
            max_mem_tokens=3072,
            mtp_k=4,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def iter15_pro200m(cls, **overrides: Any) -> "UniOMRv2Config":
        """Iter 15 flagship pro200m (d=768) with all 7+1 promoted upgrades enabled (< 135 MB INT4)."""
        params: Dict[str, Any] = dict(
            iteration=15,
            d_model=768,
            n_heads=12,
            n_kv_heads=6,
            n_axial_layers=0,
            n_global_layers=8,
            n_dec_layers=12,
            ffn_mult=3.5,
            dec_ffn_mult=3.5,
            axial_ffn_mult=2.0,
            backbone_channels=(64, 128, 240, 448),
            backbone_blocks=(1, 2, 3, 3),
            backbone_expand=2.0,
            router_hidden=64,
            max_mem_tokens=3072,
            mtp_k=4,
            # Promoted Iter 15 winners (frozen; new winners like n_register_tokens=8 go to Iter 16):
            use_yoco_cla=True,
            yoco_cross_banks=(0, 3, 7),
            yoco_cross_kv_heads=12,
            yoco_self_kv_heads=6,
            use_resformer_v_res=True,
            use_diff_cross_attn=True,
            use_coordkey_ca=True,
            coord_dim=16,
            coord_mlp_hidden=128,
            coord_n_freqs=16,
            mode_gate_layers=4,
            mode_gate_rank=32,
            use_chained_mtp=True,
            text_aux_vocab_size=129,
            text_aux_loss_weight=0.25,
            use_quantvla_head_temp=True,
            use_bd3_repair_head=True,
            bd3_d_rep=256,
            bd3_n_heads=4,
            bd3_d_ff=512,
            bd3_n_layers=2,
            bd3_block_size=32,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def iter16_pro200m(cls, **overrides: Any) -> "UniOMRv2Config":
        """Iter 16 flagship bekern-full pro200m (d=768, 8 registers, 446-vocab + 259-byte text head)."""
        params: Dict[str, Any] = dict(
            iteration=16,
            d_model=768,
            n_heads=12,
            n_kv_heads=6,
            n_axial_layers=0,
            n_global_layers=8,
            n_dec_layers=12,
            ffn_mult=3.5,
            dec_ffn_mult=3.5,
            axial_ffn_mult=2.0,
            backbone_channels=(64, 128, 240, 448),
            backbone_blocks=(1, 2, 3, 3),
            backbone_expand=2.0,
            router_hidden=64,
            max_mem_tokens=3072,
            mtp_k=4,
            # Promoted ov-17 winner:
            n_register_tokens=8,
            # Iter 15 promoted winners:
            use_yoco_cla=True,
            yoco_cross_banks=(0, 3, 7),
            yoco_cross_kv_heads=12,
            yoco_self_kv_heads=6,
            use_resformer_v_res=True,
            use_diff_cross_attn=True,
            use_coordkey_ca=True,
            coord_dim=16,
            coord_mlp_hidden=128,
            coord_n_freqs=16,
            mode_gate_layers=4,
            mode_gate_rank=32,
            use_chained_mtp=True,
            use_quantvla_head_temp=True,
            use_bd3_repair_head=True,
            bd3_d_rep=256,
            bd3_n_heads=4,
            bd3_d_ff=512,
            bd3_n_layers=2,
            bd3_block_size=32,
            # Iter 16 bekern-full 4-layer vocab + Layer 3 UTF-8 text head:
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
            text_aux_loss_weight=0.25,
            mode_gate_conf_thresh=0.75,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def v3_rebalanced_140m(cls, **overrides: Any) -> "UniOMRv2Config":
        """EXP-V3-01 rebalanced vision-heavy UniOMR v3 preset (<= 145M infer params).

        Reallocates ~57M from the over-provisioned 12L FFN-3.5x decoder into:
          - Wider P2/P3 conv vision front-end: ``backbone_channels=(96, 192, 320, 512)``
          - ``PatchMerger1x2`` + ``p2_subpatch_pack=True`` (2x1 vertical /4 packing, 0 extra tokens)
          - Slimmed 8-layer FFN-2.0x decoder with 6 YOCO cross-attn banks ``(0, 1, 2, 4, 6, 7)``
            and ``yoco_cross_kv_heads=6``.
        """
        params: Dict[str, Any] = dict(
            iteration=27,
            d_model=768,
            n_heads=12,
            n_kv_heads=6,
            n_axial_layers=0,
            n_global_layers=8,
            n_dec_layers=8,
            ffn_mult=3.5,
            dec_ffn_mult=2.0,
            axial_ffn_mult=2.0,
            backbone_channels=(64, 192, 320, 512),
            backbone_blocks=(1, 2, 3, 3),
            backbone_expand=2.0,
            stage_expand=(1.0, 1.25, 2.0, 2.0),
            router_hidden=64,
            max_mem_tokens=4096,
            aniso_patch_merger=True,
            p2_subpatch_pack=True,
            mtp_k=4,
            n_register_tokens=8,
            use_yoco_cla=True,
            yoco_cross_banks=(0, 1, 3, 4, 6, 7),
            deepstack_bank_map=(0, 0, 1, -1, -1, -1),
            yoco_cross_kv_heads=6,
            yoco_self_kv_heads=6,
            use_prose_layout_head=True,
            use_scale_id_emb=True,
            use_resformer_v_res=True,
            use_diff_cross_attn=True,
            use_coordkey_ca=True,
            coord_dim=16,
            coord_mlp_hidden=128,
            coord_n_freqs=16,
            mode_gate_layers=4,
            mode_gate_rank=32,
            use_chained_mtp=True,
            use_quantvla_head_temp=True,
            use_bd3_repair_head=True,
            bd3_d_rep=256,
            bd3_n_heads=4,
            bd3_d_ff=512,
            bd3_n_layers=2,
            bd3_block_size=32,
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
            text_aux_loss_weight=0.25,
            mode_gate_conf_thresh=0.75,
        )
        params.update(overrides)
        return cls(**params)

    @classmethod
    def iter16_edge85m(cls, **overrides: Any) -> "UniOMRv2Config":
        """Iter 16 WebGPU bekern-full edge85m (d=512, 8 registers, 446-vocab + 259-byte text head, < 55 MB INT4)."""
        params: Dict[str, Any] = dict(
            iteration=16,
            d_model=512,
            n_heads=8,
            n_kv_heads=2,
            n_axial_layers=2,
            n_global_layers=4,
            n_dec_layers=10,
            ffn_mult=4.0,
            dec_ffn_mult=4.0,
            axial_ffn_mult=2.0,
            backbone_channels=(64, 128, 240, 448),
            backbone_blocks=(1, 2, 3, 3),
            backbone_expand=2.0,
            router_hidden=64,
            max_mem_tokens=3072,
            mtp_k=4,
            # Promoted ov-17 winner:
            n_register_tokens=8,
            # Iter 15 promoted winners (YOCO-CLA keeps KV-cache & INT4 size < 55 MB):
            use_yoco_cla=True,
            yoco_cross_banks=(0, 3, 7),
            yoco_cross_kv_heads=4,
            yoco_self_kv_heads=2,
            use_resformer_v_res=True,
            use_diff_cross_attn=True,
            use_coordkey_ca=True,
            coord_dim=16,
            coord_mlp_hidden=128,
            coord_n_freqs=16,
            mode_gate_layers=4,
            mode_gate_rank=32,
            use_chained_mtp=True,
            use_quantvla_head_temp=True,
            use_bd3_repair_head=True,
            bd3_d_rep=256,
            bd3_n_heads=4,
            bd3_d_ff=512,
            bd3_n_layers=2,
            bd3_block_size=32,
            # Iter 16 bekern-full 4-layer vocab + Layer 3 UTF-8 text head:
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
            text_aux_loss_weight=0.25,
            mode_gate_conf_thresh=0.75,
        )
        params.update(overrides)
        return cls(**params)


# ---------------------------------------------------------------------------
# 1. Anisotropic ConvNeXt / InceptionNeXt Music Backbone (~5-6M params)
# ---------------------------------------------------------------------------

class AnisotropicMusicBlock(nn.Module):
    """InceptionNeXt 1/4-channel-split inverted-bottleneck block with parallel anisotropic strips.

    Splits channels into 4 groups (``c4 = channels // 4``, remainder on identity):
      - ``1x9`` horizontal strip on ``c4`` (staff lines, beams, slurs, hairpins)
      - ``9x1`` vertical strip on ``c4`` (stems, chords, barlines, braces)
      - ``3x3`` local kernel on ``c4`` (noteheads, accidentals, dots, flags)
      - identity pass-through on remaining ``channels - 3 * c4`` channels
    Concatenated before GroupNorm + pointwise ``pw1 -> GELU -> pw2`` inverted bottleneck.
    """

    def __init__(
        self,
        channels: int,
        expand_ratio: float = 2.0,
        max_groups: int = 16,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        if channels < 4:
            raise ValueError(f"AnisotropicMusicBlock requires channels >= 4, got {channels}")
        g = _group_count(channels, max_groups)
        hidden = max(channels, int(round(channels * expand_ratio)))
        c4 = channels // 4
        self.split_sizes: Tuple[int, int, int, int] = (c4, c4, c4, channels - 3 * c4)
        self.drop_path: float = float(max(0.0, min(1.0, drop_path)))

        self.dw_horiz = nn.Conv2d(c4, c4, kernel_size=(1, 9), padding=(0, 4), groups=c4, bias=False)
        self.dw_vert = nn.Conv2d(c4, c4, kernel_size=(9, 1), padding=(4, 0), groups=c4, bias=False)
        self.dw_local = nn.Conv2d(c4, c4, kernel_size=(3, 3), padding=(1, 1), groups=c4, bias=False)
        self.gn1 = GroupNorm(g, channels)

        self.pw1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.pw2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.gn2 = GroupNorm(g, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_h, x_v, x_l, x_id = torch.split(x, self.split_sizes, dim=1)
        h = torch.cat([self.dw_horiz(x_h), self.dw_vert(x_v), self.dw_local(x_l), x_id], dim=1)
        h = self.gn1(h)
        h = self.pw2(F.gelu(self.pw1(h)))
        h = self.gn2(h)
        if self.training and self.drop_path > 0.0:
            h = _drop_path(h, self.drop_path, True)
        return F.silu(x + h, inplace=True)


class _AnisoStage(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        n_blocks: int,
        stride: int = 2,
        expand_ratio: float = 2.0,
        drop_path_rates: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        g = _group_count(out_ch, 16)
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        )
        rates = list(drop_path_rates) if drop_path_rates is not None else [0.0] * n_blocks
        self.blocks = nn.Sequential(
            *[
                AnisotropicMusicBlock(out_ch, expand_ratio=expand_ratio, drop_path=rates[i])
                for i in range(n_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.down(x))


class _P2LateralFuse(nn.Module):
    """Lateral projection from pre-unshuffled P2 (/4 -> /8) into /8 stages."""

    def __init__(self, p2_ch: int, target_ch: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(p2_ch * 4, target_ch, kernel_size=1, bias=False)
        self.norm = GroupNorm(_group_count(target_ch, 16), target_ch)

    def forward(self, p2_unshuffled: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        out = F.silu(self.norm(self.proj(p2_unshuffled)), inplace=True)
        if out.shape[-2:] != target_hw:
            out = F.interpolate(out, size=target_hw, mode="bilinear", align_corners=False)
        return out


class ColumnarStaffRectifier(nn.Module):
    """EXP-A01: Zero-init smooth columnar `/8` staff-curvature unwarping module (+0.08M params).

    Downsamples `/8` features `4x` -> 2-layer DW-separable conv (`c3 -> hidden -> 1`) ->
    bilinear upsample back to `/8` -> `dy = max_disp * tanh(...)` with zero-init final `1x1` conv
    so `dy == 0` at step 0 (bit-exact warm-start identity).
    """

    def __init__(
        self,
        in_ch: int,
        hidden_ch: int = 64,
        max_disp: float = 0.06,
    ) -> None:
        super().__init__()
        self.max_disp = float(max_disp)
        self.dw1 = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False)
        self.pw1 = nn.Conv2d(in_ch, hidden_ch, kernel_size=1, bias=False)
        self.gn1 = GroupNorm(_group_count(hidden_ch, 8), hidden_ch)
        self.dw2 = nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1, groups=hidden_ch, bias=False)
        self.pw2 = nn.Conv2d(hidden_ch, hidden_ch, kernel_size=1, bias=False)
        self.gn2 = GroupNorm(_group_count(hidden_ch, 8), hidden_ch)
        self.out_conv = nn.Conv2d(hidden_ch, 1, kernel_size=1, bias=True)
        # Exact step-0 identity warm-start guarantee: dy === 0
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)
        self._base_grid_cache: "OrderedDict[Tuple[int, int, torch.device, torch.dtype], torch.Tensor]" = OrderedDict()
        self._base_grid_cache_max: int = 16

    def _get_base_grid(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            return self._build_base_grid(h, w, device, dtype)
        key = (int(h), int(w), device, dtype)
        cached = _lru_get(self._base_grid_cache, key)
        if cached is not None:
            return cached
        grid = self._build_base_grid(h, w, device, dtype)
        if not torch.is_inference_mode_enabled():
            _lru_put(self._base_grid_cache, key, grid, self._base_grid_cache_max)
        return grid

    @staticmethod
    def _build_base_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0 + 1.0 / max(1, h), 1.0 - 1.0 / max(1, h), h, device=device, dtype=dtype)
        xs = torch.linspace(-1.0 + 1.0 / max(1, w), 1.0 - 1.0 / max(1, w), w, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack((gx, gy), dim=-1)  # (H, W, 2)

    def _warp_y(self, feat: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feat.shape
        dy_hw = dy if (dy.shape[2] == h and dy.shape[3] == w) else F.interpolate(
            dy, size=(h, w), mode="bilinear", align_corners=False
        )
        grid_dtype = feat.dtype if feat.dtype in (torch.float32, torch.float16, torch.bfloat16) else torch.float32
        base_grid = self._get_base_grid(h, w, feat.device, grid_dtype).unsqueeze(0).expand(b, -1, -1, -1)
        delta = torch.zeros_like(base_grid)
        delta[..., 1] = dy_hw.squeeze(1).to(grid_dtype)
        warped = F.grid_sample(
            feat, base_grid + delta, mode="bilinear", padding_mode="border", align_corners=False
        )
        with torch.no_grad():
            ident = F.grid_sample(
                feat.detach(), base_grid, mode="bilinear", padding_mode="border", align_corners=False
            )
        # Residual identity ensures bit-exact 0.0 diff when dy === 0 at step 0 with exact 1.0x d(warped)/d(feat) backward
        return feat.detach() + (warped - ident)

    @staticmethod
    def smoothness_loss(dy: torch.Tensor) -> torch.Tensor:
        """Anisotropic geometric smoothness: ||d2(dy)/dx2||_1 + ||d(dy)/dy||_1."""
        loss = dy.new_zeros(())
        if dy.shape[3] >= 3:
            d2x = dy[:, :, :, 2:] - 2.0 * dy[:, :, :, 1:-1] + dy[:, :, :, :-2]
            loss = loss + d2x.abs().mean()
        if dy.shape[2] >= 2:
            d1y = dy[:, :, 1:, :] - dy[:, :, :-1, :]
            loss = loss + d1y.abs().mean()
        return loss

    def forward(
        self,
        p3: torch.Tensor,
        p2_unshuffled: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h3, w3 = int(p3.shape[2]), int(p3.shape[3])
        coarse = F.avg_pool2d(p3, kernel_size=4, stride=4, ceil_mode=True) if (h3 >= 4 and w3 >= 4) else p3
        x = F.silu(self.gn1(self.pw1(self.dw1(coarse))), inplace=True)
        x = F.silu(self.gn2(self.pw2(self.dw2(x))), inplace=True)
        dy_coarse = self.out_conv(x)
        dy_up = F.interpolate(dy_coarse, size=(h3, w3), mode="bilinear", align_corners=False)
        dy = self.max_disp * torch.tanh(dy_up)
        p3_w = self._warp_y(p3, dy)
        p2u_w = self._warp_y(p2_unshuffled, dy)
        return p3_w, p2u_w, dy


class StructureVerifyHead(nn.Module):
    """EXP-A12: Vertical-Profile 1D-Conv head (+0.35M) predicting (sys_count, staves_per_sys).

    Horizontally pools `p3 (/8, c3)` (mean + max) and `StaffSegHead` logits (mean + max + std)
    along `W/8`, then runs 3 dilated 1D-Conv residual blocks (`k=7, dilation=1,2,4`) across `H/8`.
    """

    def __init__(self, p3_ch: int = 240, hidden_ch: int = 128) -> None:
        super().__init__()
        in_ch = 2 * int(p3_ch) + 3
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_ch, hidden_ch, kernel_size=1, bias=False),
            GroupNorm(_group_count(hidden_ch, 8), hidden_ch),
            nn.SiLU(inplace=True),
        )
        blocks: List[nn.Module] = []
        for dil in (1, 2, 4):
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(hidden_ch, hidden_ch, kernel_size=7, padding=3 * dil, dilation=dil, bias=False),
                    GroupNorm(_group_count(hidden_ch, 8), hidden_ch),
                    nn.SiLU(inplace=True),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.sys_head = nn.Linear(2 * hidden_ch, 1)
        self.staves_head = nn.Linear(2 * hidden_ch, 1)

    def forward(
        self,
        p3: torch.Tensor,
        staff_seg_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h3, w3 = p3.shape
        p3_mean = p3.mean(dim=-1)
        p3_max = p3.amax(dim=-1)
        if staff_seg_logits is not None:
            seg = staff_seg_logits
            if seg.shape[2] != h3 or seg.shape[3] != w3:
                seg = F.interpolate(seg, size=(h3, w3), mode="bilinear", align_corners=False)
            seg = seg.to(dtype=p3.dtype)
            seg_mean = seg.mean(dim=-1)
            seg_max = seg.amax(dim=-1)
            seg_std = seg.std(dim=-1, unbiased=False)
        else:
            zeros = p3.new_zeros((b, 1, h3))
            seg_mean = seg_max = seg_std = zeros
        prof = torch.cat((p3_mean, p3_max, seg_mean, seg_max, seg_std), dim=1)  # (B, 2*c3+3, H/8)
        x = self.in_proj(prof)
        for blk in self.blocks:
            x = x + blk(x)
        pooled = torch.cat((x.mean(dim=-1), x.amax(dim=-1)), dim=1)  # (B, 2*hidden_ch)
        sys_hat = F.softplus(self.sys_head(pooled)).squeeze(-1)
        staves_hat = F.softplus(self.staves_head(pooled)).squeeze(-1)
        return sys_hat, staves_hat


class VerticalSpatialLayoutHead(nn.Module):
    """JEPA-shielded vertical spatial layout spine on ``p3.detach()``.

    Runs 2D horizontal strip conv (``1x9``) + ``3x3`` conv on ``p3.detach()``,
    adaptively pools to ``n_bins=128`` vertical rows ``[mean_x, max_x]``, applies
    3 dilated ``Conv1d`` residual blocks (``k=5, d=1,2,4``), and predicts:
      - ``sys_count_pred``: ``[B]`` (softplus)
      - ``staves_per_sys_pred``: ``[B]`` (softplus)
      - ``sys_y_bands_logits``: ``[B, 128, 3]``
    """

    def __init__(
        self,
        p3_ch: int = 320,
        hidden_ch: int = 128,
        n_bins: int = 128,
        detach_input: bool = True,
    ) -> None:
        super().__init__()
        self.n_bins = int(n_bins)
        self.hidden_ch = int(hidden_ch)
        self.detach_input = bool(detach_input)
        hch = self.hidden_ch
        self.strip_conv = nn.Sequential(
            nn.Conv2d(int(p3_ch), hch, kernel_size=(1, 9), padding=(0, 4), bias=False),
            GroupNorm(_group_count(hch, 8), hch),
            nn.SiLU(inplace=True),
        )
        self.refine_conv = nn.Sequential(
            nn.Conv2d(hch, hch, kernel_size=3, padding=1, bias=False),
            GroupNorm(_group_count(hch, 8), hch),
            nn.SiLU(inplace=True),
        )
        self.in_proj = nn.Sequential(
            nn.Conv1d(2 * hch, hch, kernel_size=1, bias=False),
            GroupNorm(_group_count(hch, 8), hch),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(hch, hch, kernel_size=5, padding=2 * dil, dilation=dil, bias=False),
                    GroupNorm(_group_count(hch, 8), hch),
                    nn.SiLU(inplace=True),
                )
                for dil in (1, 2, 4)
            ]
        )
        self.sys_head = nn.Linear(2 * hch, 1)
        self.staves_head = nn.Linear(2 * hch, 1)
        self.bands_head = nn.Conv1d(hch, 3, kernel_size=1)

    def forward(
        self,
        p3: torch.Tensor,
        content_hw_px: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        _ = content_hw_px  # reserved for callers passing (B, 2) content bounds
        feat_in = p3.detach() if self.detach_input else p3
        feat2d = self.refine_conv(self.strip_conv(feat_in))
        x_mean = feat2d.mean(dim=-1)
        x_max = feat2d.amax(dim=-1)
        if x_mean.shape[-1] != self.n_bins:
            x_mean = F.adaptive_avg_pool1d(x_mean, self.n_bins)
            x_max = F.adaptive_max_pool1d(x_max, self.n_bins)
        prof = torch.cat((x_mean, x_max), dim=1)  # (B, 2*hidden_ch, n_bins)
        x = self.in_proj(prof)
        for blk in self.blocks:
            x = x + blk(x)
        pooled = torch.cat((x.mean(dim=-1), x.amax(dim=-1)), dim=1)  # (B, 2*hidden_ch)
        sys_count_pred = F.softplus(self.sys_head(pooled)).squeeze(-1)
        staves_per_sys_pred = F.softplus(self.staves_head(pooled)).squeeze(-1)
        sys_y_bands_logits = self.bands_head(x).transpose(1, 2).contiguous()  # (B, n_bins, 3)
        return {
            "sys_count_pred": sys_count_pred,
            "staves_per_sys_pred": staves_per_sys_pred,
            "sys_y_bands_logits": sys_y_bands_logits,
        }


class EosProgressGate(nn.Module):
    """EXP-A12: Zero-init closed-loop progress gate (+0.20M) feeding `(sys_emitted - sys_hat)` into `<eos>` logit."""

    def __init__(self, d_model: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(int(d_model) + 3, int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), 1)
        # Exact step-0 identity guarantee: delta_eos === 0.0
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        h: torch.Tensor,
        tgt_ids: torch.Tensor,
        sys_hat: torch.Tensor,
        staves_hat: torch.Tensor,
        *,
        sys_id: int,
        staff_id: Optional[int] = None,
        sys_emitted_offset: Optional[torch.Tensor] = None,
        staves_emitted_offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return scalar bias `delta_eos` of shape `(B, T)` to add onto `logits[..., eos_id]`."""
        b, t, _ = h.shape
        sys_emitted = (tgt_ids == int(sys_id)).cumsum(dim=1).to(dtype=h.dtype)
        if sys_emitted_offset is not None:
            sys_emitted = sys_emitted + sys_emitted_offset.to(device=h.device, dtype=h.dtype).view(b, 1)
        if staff_id is not None:
            staves_emitted = (tgt_ids == int(staff_id)).cumsum(dim=1).to(dtype=h.dtype)
            if staves_emitted_offset is not None:
                staves_emitted = staves_emitted + staves_emitted_offset.to(device=h.device, dtype=h.dtype).view(b, 1)
        else:
            staves_emitted = torch.zeros((b, t), device=h.device, dtype=h.dtype)
        sh = sys_hat.to(device=h.device, dtype=h.dtype).view(b, 1)
        sth = staves_hat.to(device=h.device, dtype=h.dtype).view(b, 1)
        f0 = (sys_emitted - sh).clamp(-10.0, 10.0)
        f1 = (sys_emitted / (sh + 1e-4)).clamp(0.0, 10.0)
        f2 = (staves_emitted - sth).clamp(-10.0, 10.0)
        prog = torch.stack((f0, f1, f2), dim=-1)  # (B, T, 3)
        inp = torch.cat((h, prog), dim=-1)
        return self.fc2(F.silu(self.fc1(inp))).squeeze(-1)


class AnisotropicMusicBackbone(nn.Module):
    """Anisotropic music feature extractor outputting ``/8`` features + high-res ``P2/P3``.

    Stages:
      - ``stage1``: ``/2``
      - ``stage2``: ``/4`` (``P2`` — preserved via lossless PixelUnshuffle lateral skip)
      - ``stage3``: ``/8`` (``P3`` — fused with ``P2`` lateral skip)
      - ``stage4``: ``/8`` (stride 1, fused with ``P2`` lateral skip, projected to ``d_model``)
    """

    STRIDE: int = 8

    def __init__(
        self,
        d_model: int = 384,
        channels: Tuple[int, int, int, int] = (64, 128, 240, 448),
        blocks: Tuple[int, int, int, int] = (1, 2, 3, 3),
        expand_ratio: float = 2.0,
        stage_expand: Optional[Tuple[float, float, float, float]] = None,
        mixstyle_prob: float = 0.0,
        enable_staff_rectifier: bool = False,
        rectifier_hidden: int = 64,
        rectifier_max_disp: float = 0.06,
        grad_checkpoint: bool = False,
        drop_path_rate: float = 0.0,
        p2_lateral_drop_prob: float = 0.0,
        local_band_mixstyle_prob: float = 0.0,
        local_band_mixstyle_bands: Tuple[int, int] = (2, 6),
        style_norm_drop_prob: float = 0.0,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        n1, n2, n3, n4 = blocks
        se = (
            tuple(float(x) for x in stage_expand)
            if stage_expand is not None
            else (float(expand_ratio),) * 4
        )
        self.p2_ch = c2
        self.p3_ch = c3
        self.grad_checkpoint = bool(grad_checkpoint)
        self.p2_lateral_drop_prob: float = float(max(0.0, min(1.0, p2_lateral_drop_prob)))

        dp_max = float(max(0.0, min(1.0, drop_path_rate)))
        n_deep = n2 + n3 + n4
        if dp_max > 0.0 and n_deep > 0:
            dp_start = min(0.02, dp_max)
            if n_deep == 1:
                deep_rates = [dp_max]
            else:
                deep_rates = [dp_start + (dp_max - dp_start) * (i / (n_deep - 1)) for i in range(n_deep)]
        else:
            deep_rates = [0.0] * n_deep

        self.stage1 = _AnisoStage(3, c1, n_blocks=n1, stride=2, expand_ratio=se[0], drop_path_rates=[0.0] * n1)
        self.stage2 = _AnisoStage(c1, c2, n_blocks=n2, stride=2, expand_ratio=se[1], drop_path_rates=deep_rates[:n2])
        self.stage3 = _AnisoStage(
            c2, c3, n_blocks=n3, stride=2, expand_ratio=se[2], drop_path_rates=deep_rates[n2 : n2 + n3]
        )
        self.stage4 = _AnisoStage(
            c3, c4, n_blocks=n4, stride=1, expand_ratio=se[3], drop_path_rates=deep_rates[n2 + n3 :]
        )

        self.p2_unshuffle = nn.PixelUnshuffle(2)
        self.p2_to_p3 = _P2LateralFuse(c2, c3)
        self.p2_to_p4 = _P2LateralFuse(c2, c4)
        self.staff_rectifier: Optional[ColumnarStaffRectifier] = (
            ColumnarStaffRectifier(c3, hidden_ch=rectifier_hidden, max_disp=rectifier_max_disp)
            if enable_staff_rectifier
            else None
        )
        self._last_rect_dy: Optional[torch.Tensor] = None

        self.mixstyle = MixStyle2d(p=mixstyle_prob, alpha=0.1)
        if float(local_band_mixstyle_prob) > 0.0 or float(style_norm_drop_prob) > 0.0:
            from visual_invariance_g11 import LocalBandMixStyle, StochasticStyleNormDrop2d

            self.local_band_mixstyle: Optional[nn.Module] = (
                LocalBandMixStyle(p=float(local_band_mixstyle_prob), band_range=local_band_mixstyle_bands)
                if float(local_band_mixstyle_prob) > 0.0
                else None
            )
            self.style_norm_drop: Optional[nn.Module] = (
                StochasticStyleNormDrop2d(p=float(style_norm_drop_prob))
                if float(style_norm_drop_prob) > 0.0
                else None
            )
        else:
            self.local_band_mixstyle = None
            self.style_norm_drop = None
        self.proj = nn.Conv2d(c4, d_model, kernel_size=1, bias=False)
        self.out_norm = GroupNorm(_group_count(d_model, 16), d_model)

    def forward(
        self,
        x: torch.Tensor,
        return_pyramid: bool = False,
    ) -> Any:
        use_ckpt = self.grad_checkpoint and torch.is_grad_enabled() and (not torch.onnx.is_in_onnx_export())
        h1 = self.mixstyle(self.stage1(x))
        if self.training:
            if self.style_norm_drop is not None:
                h1 = self.style_norm_drop(h1)
            if self.local_band_mixstyle is not None:
                h1 = self.local_band_mixstyle(h1)
        p2 = self.mixstyle(_ckpt_call(self.stage2, self.stage2, h1) if use_ckpt else self.stage2(h1))  # /4
        if self.training and self.local_band_mixstyle is not None:
            p2 = self.local_band_mixstyle(p2)
        _, _, h2, w2 = p2.shape
        pad_h = h2 % 2
        pad_w = w2 % 2
        p2_padded = F.pad(p2, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else p2
        p2_unshuffled = self.p2_unshuffle(p2_padded)
        p3 = _ckpt_call(self.stage3, self.stage3, p2) if use_ckpt else self.stage3(p2)                 # /8
        if self.staff_rectifier is not None:
            p3, p2_unshuffled, rect_dy = self.staff_rectifier(p3, p2_unshuffled)
            self._last_rect_dy = rect_dy
        else:
            self._last_rect_dy = None
        lat_p3 = self.p2_to_p3(p2_unshuffled, (p3.shape[2], p3.shape[3]))
        if self.training and self.p2_lateral_drop_prob > 0.0:
            lat_p3 = _drop_path(lat_p3, self.p2_lateral_drop_prob, True)
        p3 = p3 + lat_p3
        p4 = _ckpt_call(self.stage4, self.stage4, p3) if use_ckpt else self.stage4(p3)                 # /8
        lat_p4 = self.p2_to_p4(p2_unshuffled, (p4.shape[2], p4.shape[3]))
        if self.training and self.p2_lateral_drop_prob > 0.0:
            lat_p4 = _drop_path(lat_p4, self.p2_lateral_drop_prob, True)
        p4 = p4 + lat_p4
        out = self.out_norm(self.proj(p4))
        if return_pyramid:
            return out, p2, p3
        return out


# ---------------------------------------------------------------------------
# 2. Aspect-Normalized RoPE + Hybrid Axial-Merger-Global Encoder
# ---------------------------------------------------------------------------

class AspectNormalizedRoPE1D(nn.Module):
    """1D RoPE over coordinates normalized to ``[0, 1] * coord_scale``.

    Ensures identical rotary phases across different image resolutions
    (e.g. 1280px vs 1536px). Supports training-only V2PE box jitter.
    """

    def __init__(
        self,
        head_dim: int,
        base: float = 10000.0,
        coord_scale: float = 128.0,
        rope_jitter: float = 0.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        self.coord_scale = float(coord_scale)
        self.rope_jitter = float(max(0.0, rope_jitter))
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos_sin_cache: "OrderedDict[Tuple[int, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
        self._pos_cache: "OrderedDict[Tuple[int, torch.device], torch.Tensor]" = OrderedDict()
        self._max_cache_size: int = 64

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        use_jitter = self.training and self.rope_jitter > 0.0
        if not use_jitter:
            cached = _lru_get(self._cos_sin_cache, (seq_len, device, dtype))
            if cached is not None:
                return cached

        pos_norm = _lru_get(self._pos_cache, (seq_len, device))
        if pos_norm is None:
            if seq_len <= 1:
                pos_norm = torch.zeros(seq_len, device=device, dtype=torch.float32)
            else:
                pos_norm = torch.linspace(0.0, 1.0, steps=seq_len, device=device, dtype=torch.float32)
            if not torch.is_inference_mode_enabled():
                _lru_put(self._pos_cache, (seq_len, device), pos_norm, self._max_cache_size)

        if use_jitter:
            j = self.rope_jitter
            scale = 1.0 + (torch.rand((), device=device, dtype=torch.float32) * 2.0 - 1.0) * j
            shift = (torch.rand((), device=device, dtype=torch.float32) * 2.0 - 1.0) * (0.5 * j)
            pos_norm = pos_norm * scale + shift
        pos = pos_norm * self.coord_scale
        inv_f = self.inv_freq if self.inv_freq.device == device else self.inv_freq.to(device)
        freqs = torch.outer(pos, inv_f)  # (L, D/2)
        cos_h = freqs.cos().to(dtype)
        sin_h = freqs.sin().to(dtype)
        cos = torch.cat([cos_h, cos_h], dim=-1)[None, None, :, :]
        sin = torch.cat([sin_h, sin_h], dim=-1)[None, None, :, :]
        if not use_jitter and not torch.is_inference_mode_enabled():
            _lru_put(self._cos_sin_cache, (seq_len, device, dtype), (cos, sin), self._max_cache_size)
        return cos, sin


class AspectNormalizedRoPE2D(nn.Module):
    """Interleaved ``[y0, x0, y1, x1, ...]`` Aspect-Normalized 2D RoPE (Qwen3-VL MRoPE style).

    Maps ``(y, x)`` into ``[0, 1] * coord_scale`` and interleaves ``y`` and ``x``
    rotary frequencies across the full spectrum so both spatial axes share high
    and low frequency bands while preserving exact resolution invariance across
    e.g. 1280px and 1536px pages. Supports training-only V2PE box jitter.
    """

    def __init__(
        self,
        head_dim: int,
        base: float = 10000.0,
        coord_scale: float = 128.0,
        rope_jitter: float = 0.0,
        coord_scale_y: Optional[float] = None,
    ) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"AspectNormalizedRoPE2D requires head_dim % 4 == 0, got {head_dim}")
        self.coord_scale = float(coord_scale)
        self.coord_scale_y = float(coord_scale_y) if coord_scale_y is not None else float(coord_scale)
        self.rope_jitter = float(max(0.0, rope_jitter))
        half_dim = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._grid_cache: "OrderedDict[Tuple[int, int, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
        self._max_cache_size: int = 32

    def _get_grid_cos_sin(
        self,
        h_p: int,
        w_p: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (h_p, w_p, device, dtype)
        cached = _lru_get(self._grid_cache, key)
        if cached is not None:
            return cached
        with torch.no_grad():
            inv_f = (
                self.inv_freq
                if (self.inv_freq.device == device and self.inv_freq.dtype == torch.float32)
                else self.inv_freq.to(device, dtype=torch.float32)
            )
            ys = torch.arange(h_p, device=device, dtype=torch.float32)
            xs = torch.arange(w_p, device=device, dtype=torch.float32)
            y_norm = ys / float(max(1, h_p - 1))
            x_norm = xs / float(max(1, w_p - 1))
            fy = (y_norm * self.coord_scale_y).unsqueeze(-1) * inv_f
            fx = (x_norm * self.coord_scale).unsqueeze(-1) * inv_f
            fy_2d = fy[:, None, :].expand(h_p, w_p, -1)
            fx_2d = fx[None, :, :].expand(h_p, w_p, -1)
            emb_half = torch.stack([fy_2d, fx_2d], dim=-1).flatten(-2).reshape(h_p * w_p, -1)
            cos_h = emb_half.cos().to(dtype)
            sin_h = emb_half.sin().to(dtype)
            cos_grid = torch.cat([cos_h, cos_h], dim=-1)
            sin_grid = torch.cat([sin_h, sin_h], dim=-1)

            cy = torch.tensor([(h_p - 1) * 0.5], device=device, dtype=torch.float32) / float(max(1, h_p - 1))
            cx = torch.tensor([(w_p - 1) * 0.5], device=device, dtype=torch.float32) / float(max(1, w_p - 1))
            fyc = (cy * self.coord_scale_y).unsqueeze(-1) * inv_f
            fxc = (cx * self.coord_scale).unsqueeze(-1) * inv_f
            emb_c_half = torch.stack([fyc, fxc], dim=-1).flatten(-2)
            cos_ch = emb_c_half.cos().to(dtype)
            sin_ch = emb_c_half.sin().to(dtype)
            cos_center = torch.cat([cos_ch, cos_ch], dim=-1)
            sin_center = torch.cat([sin_ch, sin_ch], dim=-1)

            cos_ext = torch.cat([cos_grid, cos_center], dim=0)
            sin_ext = torch.cat([sin_grid, sin_center], dim=0)
            val = (cos_ext, sin_ext)
            if not torch.is_inference_mode_enabled():
                _lru_put(self._grid_cache, key, val, self._max_cache_size)
            return val

    def forward_indexed(
        self,
        kept_idx: torch.Tensor,
        grid_hw: Tuple[int, int],
        n_bg_summary: int,
        dtype: torch.dtype,
        coords: Optional[torch.Tensor] = None,
        is_full_grid: bool = False,
        kept_idx_ext: Optional[torch.Tensor] = None,
        y_range_norm: Optional[torch.Tensor] = None,
        coord_jitter: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast cached 2D-RoPE lookup for router-indexed grid tokens (exact parity with ``forward``)."""
        if (self.training and self.rope_jitter > 0.0) or (y_range_norm is not None) or (coord_jitter is not None):
            if coords is None:
                raise ValueError("coords must be provided when rope_jitter > 0, y_range_norm, or coord_jitter is set")
            return self.forward(
                coords, grid_hw=grid_hw, dtype=dtype, y_range_norm=y_range_norm, coord_jitter=coord_jitter
            )
        h_p, w_p = int(grid_hw[0]), int(grid_hw[1])
        cos_ext, sin_ext = self._get_grid_cos_sin(h_p, w_p, kept_idx.device, dtype)
        B = kept_idx.shape[0]
        if is_full_grid and n_bg_summary == 0:
            n_grid = h_p * w_p
            cos = cos_ext[:n_grid].unsqueeze(0).expand(B, -1, -1)
            sin = sin_ext[:n_grid].unsqueeze(0).expand(B, -1, -1)
        else:
            if kept_idx_ext is None:
                if n_bg_summary > 0:
                    bg_idx = torch.full(
                        (B, n_bg_summary), h_p * w_p, device=kept_idx.device, dtype=kept_idx.dtype
                    )
                    kept_idx_ext = torch.cat([kept_idx, bg_idx], dim=1)
                else:
                    kept_idx_ext = kept_idx
            cos = F.embedding(kept_idx_ext, cos_ext)
            sin = F.embedding(kept_idx_ext, sin_ext)
        return cos.unsqueeze(1), sin.unsqueeze(1)

    def forward(
        self,
        coords: torch.Tensor,
        grid_hw: Tuple[int, int],
        dtype: torch.dtype,
        y_range_norm: Optional[torch.Tensor] = None,
        coord_jitter: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_p, w_p = int(grid_hw[0]), int(grid_hw[1])
        inv_f = (
            self.inv_freq
            if (self.inv_freq.device == coords.device and self.inv_freq.dtype == torch.float32)
            else self.inv_freq.to(coords.device, dtype=torch.float32)
        )
        coords_f = coords if coords.dtype == torch.float32 else coords.to(torch.float32)
        y_norm = coords_f[..., 0] / float(max(1, h_p - 1))
        x_norm = coords_f[..., 1] / float(max(1, w_p - 1))
        if y_range_norm is not None:
            yr = y_range_norm.to(device=coords.device, dtype=torch.float32)
            if yr.ndim == 1:
                y0 = yr[0]
                y1 = yr[1]
            else:
                y0 = yr[:, 0].view((-1,) + (1,) * (y_norm.ndim - 1))
                y1 = yr[:, 1].view((-1,) + (1,) * (y_norm.ndim - 1))
            y_norm = y0 + y_norm * (y1 - y0)
        if coord_jitter is not None:
            scale_y, scale_x, shift_y, shift_x = coord_jitter
            y_norm = y_norm * scale_y + shift_y
            x_norm = x_norm * scale_x + shift_x
        elif self.training and self.rope_jitter > 0.0:
            j = self.rope_jitter
            if y_norm.ndim >= 2:
                bcast_shape = (y_norm.shape[0],) + (1,) * (y_norm.ndim - 1)
            else:
                bcast_shape = ()
            scale_y = 1.0 + (torch.rand(bcast_shape, device=coords.device, dtype=torch.float32) * 2.0 - 1.0) * j
            scale_x = 1.0 + (torch.rand(bcast_shape, device=coords.device, dtype=torch.float32) * 2.0 - 1.0) * j
            shift_y = (torch.rand(bcast_shape, device=coords.device, dtype=torch.float32) * 2.0 - 1.0) * (0.5 * j)
            shift_x = (torch.rand(bcast_shape, device=coords.device, dtype=torch.float32) * 2.0 - 1.0) * (0.5 * j)
            y_norm = y_norm * scale_y + shift_y
            x_norm = x_norm * scale_x + shift_x
        fy = (y_norm * self.coord_scale_y).unsqueeze(-1) * inv_f
        fx = (x_norm * self.coord_scale).unsqueeze(-1) * inv_f
        # Interleaved [y0, x0, y1, x1, ...] across rotary frequencies
        emb_half = torch.stack([fy, fx], dim=-1).flatten(-2)
        cos_h = emb_half.cos().to(dtype)
        sin_h = emb_half.sin().to(dtype)
        cos = torch.cat([cos_h, cos_h], dim=-1).unsqueeze(1)
        sin = torch.cat([sin_h, sin_h], dim=-1).unsqueeze(1)
        return cos, sin


class _SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, L, self.n_heads, self.head_dim))
        k = self.k_norm(k.view(B, L, self.n_heads, self.head_dim))
        # Apply RoPE in contiguous (B, L, H, Dh) layout before transposing to (B, H, L, Dh)
        q, k = apply_rope(q, k, rope_cos.transpose(1, 2), rope_sin.transpose(1, 2))
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        out = _sdpa(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).reshape(B, L, self.d_model)
        return self.o_proj(out)


class AxialEncoderLayer(nn.Module):
    """Row-then-Column Axial Attention layer with ``O(N*(H'+W'))`` complexity."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_row = RMSNorm(d_model)
        self.row_attn = _SelfAttention(d_model, n_heads)
        self.norm_col = RMSNorm(d_model)
        self.col_attn = _SelfAttention(d_model, n_heads)
        self.norm_ffn = RMSNorm(d_model)
        # Residual self.drop already wraps self.ffn(...); pass dropout=0.0 to avoid double-dropout.
        self.ffn = SwiGLU(d_model, d_ff, dropout=0.0)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        row_cos: torch.Tensor,
        row_sin: torch.Tensor,
        col_cos: torch.Tensor,
        col_sin: torch.Tensor,
    ) -> torch.Tensor:
        """Args: x of shape ``(B, H', W', D)``."""
        B, H, W, D = x.shape

        # 1. Row attention: (B * H, W, D)
        x_row = self.norm_row(x).reshape(B * H, W, D)
        x = x + self.drop(self.row_attn(x_row, row_cos, row_sin).reshape(B, H, W, D))

        # 2. Column attention: (B * W, H, D)
        x_col = self.norm_col(x).permute(0, 2, 1, 3).reshape(B * W, H, D)
        col_out = self.col_attn(x_col, col_cos, col_sin).reshape(B, W, H, D).permute(0, 2, 1, 3)
        x = x + self.drop(col_out)

        # 3. FFN
        x = x + self.drop(self.ffn(self.norm_ffn(x)))
        return x


class PatchMerger2x2(nn.Module):
    """Qwen2.5-VL style 2x2 MLP Patch Merger (4x token compression)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model * 4, d_model, bias=False)
        self.fc2 = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args: ``(B, H, W, D)`` -> returns ``(B, ceil(H/2), ceil(W/2), D)``."""
        x = self.norm(x)
        B, H, W, D = x.shape
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            # Pad in NCHW so replicate mode works cleanly.
            x = F.pad(x.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h), mode="replicate").permute(0, 2, 3, 1)
            H += pad_h
            W += pad_w
        h_m, w_m = H // 2, W // 2
        x = x.reshape(B, h_m, 2, w_m, 2, D).permute(0, 1, 3, 2, 4, 5).reshape(B, h_m, w_m, 4 * D)
        return self.fc2(F.silu(self.fc1(x), inplace=True))


class PatchMerger1x2(nn.Module):
    """Anisotropic 1x2 MLP Patch Merger (2x horizontal compression, preserves ``/8`` vertical acuity).

    When ``p2_channels > 0`` (``EXP-V3-01`` ``p2_subpatch_pack=True``), also packs
    ``2x1`` vertical sub-bands from the ``/4`` ``P2`` feature map into channels and
    fuses them into the merged ``/8 x /16`` tokens with **0 extra memory tokens**.
    """

    def __init__(self, d_model: int, p2_channels: int = 0, p2_pack_drop_prob: float = 0.0) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model * 2, d_model, bias=False)
        self.fc2 = nn.Linear(d_model, d_model, bias=False)
        self.p2_channels = int(p2_channels)
        self.p2_pack_drop_prob: float = float(max(0.0, min(1.0, p2_pack_drop_prob)))
        if self.p2_channels > 0:
            self.p2_norm: Optional[RMSNorm] = RMSNorm(self.p2_channels * 2)
            self.p2_proj: Optional[nn.Linear] = nn.Linear(self.p2_channels * 2, d_model, bias=False)
            nn.init.zeros_(self.p2_proj.weight)
        else:
            self.p2_norm = None
            self.p2_proj = None

    def forward(
        self,
        x: torch.Tensor,
        p2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Args: ``x`` ``(B, H, W, D)`` at ``/8`` -> returns ``(B, H, ceil(W/2), D)``."""
        x = self.norm(x)
        B, H, W, D = x.shape
        pad_w = W % 2
        if pad_w:
            x = F.pad(x.permute(0, 3, 1, 2), (0, pad_w, 0, 0), mode="replicate").permute(0, 2, 3, 1)
            W += pad_w
        w_m = W // 2
        x = x.reshape(B, H, w_m, 2 * D)
        out = self.fc2(F.silu(self.fc1(x), inplace=True))
        if self.p2_proj is not None and self.p2_norm is not None and p2 is not None:
            # p2 is (B, C2, H_p2, W_p2) at /4; align to (2*H, w_m) strictly in <= 4D (zero 5D reshapes).
            p2_f = p2.to(dtype=out.dtype)
            target_h, target_w = 2 * H, w_m
            if p2_f.shape[2] == target_h and p2_f.shape[3] == 4 * target_w:
                p2_aligned = 0.25 * (
                    (p2_f[:, :, :, 0::4] + p2_f[:, :, :, 1::4])
                    + (p2_f[:, :, :, 2::4] + p2_f[:, :, :, 3::4])
                )
            else:
                p2_aligned = F.adaptive_avg_pool2d(p2_f, (target_h, target_w))
            # 4D vertical 2x packing: (B, C2, 2*H, w_m) -> (B, H, w_m, 2*C2)
            p2_packed = torch.cat(
                [p2_aligned[:, :, 0::2, :], p2_aligned[:, :, 1::2, :]], dim=1
            ).permute(0, 2, 3, 1)
            p2_delta = self.p2_proj(self.p2_norm(p2_packed))
            if self.training and self.p2_pack_drop_prob > 0.0:
                p2_delta = _drop_path(p2_delta, self.p2_pack_drop_prob, True)
            out = out + p2_delta
        return out


def warm_start_patch_merger_2x2_to_1x2(w_2x2: torch.Tensor) -> torch.Tensor:
    """Project ``PatchMerger2x2.fc1.weight`` ``(D_out, 4*D_in)`` -> ``PatchMerger1x2.fc1.weight`` ``(D_out, 2*D_in)``.

    ``PatchMerger2x2.forward`` flattens each ``2x2`` patch in ``(vert, horiz, D)`` order:
    ``[tl, tr, bl, br] = [w[:, :2*D], w[:, 2*D:]]``. Summing top and bottom halves
    ``w[:, :2*D] + w[:, 2*D:]`` yields exact output parity on vertically constant
    features with zero initialization shock.
    """
    if w_2x2.ndim != 2 or (w_2x2.shape[1] % 4 != 0):
        raise ValueError(
            f"Expected PatchMerger2x2 fc1.weight of shape (D_out, 4*D_in), got {tuple(w_2x2.shape)}"
        )
    half = w_2x2.shape[1] // 2
    return w_2x2[:, :half] + w_2x2[:, half:]


class InkTokenRouterV2(nn.Module):
    """Ink-saliency router with v1's 2-patch eroded ``paper_gate`` + hard ``max_mem_tokens`` cap."""

    def __init__(
        self,
        d_model: int,
        keep_ratio: float = 0.40,
        n_bg_summary: int = 4,
        use_ink_prior: bool = True,
        dynamic_routing: bool = True,
        min_keep_ratio: float = 0.15,
        max_keep_ratio: float = 0.75,
        saliency_thr: float = 0.05,
        eval_saliency_thr: Optional[float] = None,
        max_mem_tokens: int = 10240,
        router_hidden: int = 64,
        vrfm_band_alpha: float = 0.30,
        adaptive_ink_target: bool = True,
        patch_stride_hw: Tuple[int, int] = (16, 16),
        percentile_border_thr: bool = False,
        ink_max_weight: float = 0.5,
        bg_percentile: float = 0.10,
        adaptive_k_train: bool = False,
        adaptive_k_train_jitter: Tuple[float, float] = (0.85, 1.25),
        learnable_router_temp: bool = False,
        learnable_router_blend: bool = False,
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
        self.eval_saliency_thr: Optional[float] = (
            float(eval_saliency_thr) if eval_saliency_thr is not None else None
        )
        self.last_active_eval_saliency_thr: float = self.active_eval_saliency_thr
        self.last_train_keep_ratio: float = float(self.max_keep_ratio if self.dynamic_routing else self.keep_ratio)
        self.last_eval_keep_ratio: Optional[float] = None
        self._logged_eval_thr: bool = False
        self.n_bg_summary = int(n_bg_summary)
        self.use_ink_prior = bool(use_ink_prior)
        self.max_mem_tokens = int(max_mem_tokens)
        self._vrfm_band_alpha: float = float(max(0.0, vrfm_band_alpha))
        self.adaptive_ink_target = bool(adaptive_ink_target)
        self.patch_stride_hw: Tuple[int, int] = (int(patch_stride_hw[0]), int(patch_stride_hw[1]))
        self.percentile_border_thr: bool = bool(percentile_border_thr)
        self._ink_max_weight: float = float(max(0.0, min(1.0, ink_max_weight)))
        self.bg_percentile: float = float(max(0.0, min(0.5, bg_percentile)))
        self.adaptive_k_train: bool = bool(adaptive_k_train)
        self.adaptive_k_train_jitter: Tuple[float, float] = (
            float(adaptive_k_train_jitter[0]),
            float(adaptive_k_train_jitter[1]),
        )

        hidden = max(32, int(router_hidden))
        self.saliency_net = nn.Sequential(
            nn.Conv2d(d_model, hidden, kernel_size=3, padding=1, bias=False),
            GroupNorm(_group_count(hidden, 8), hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )
        self.ink_prior_scale = nn.Parameter(torch.tensor(1.0))

        # EXP-DIFF-03: Optional learnable router temperature & threshold bias (default None -> 0 legacy params)
        self.learnable_router_temp: bool = bool(learnable_router_temp)
        if self.learnable_router_temp:
            self.router_log_tau: Optional[nn.Parameter] = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.router_thresh_bias: Optional[nn.Parameter] = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            self.router_log_tau = None
            self.router_thresh_bias = None

        # Optional learnable router blend knobs (vrfm_band_alpha & ink_max_weight via bounded sigmoid; default None -> 0 legacy params)
        self.learnable_router_blend: bool = bool(learnable_router_blend)
        if self.learnable_router_blend:
            _a0 = min(max(self._vrfm_band_alpha, 1e-4), 1.0 - 1e-4)
            _w0 = min(max(self._ink_max_weight, 1e-4), 1.0 - 1e-4)
            self.vrfm_band_alpha_logit: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(math.log(_a0 / (1.0 - _a0)), dtype=torch.float32)
            )
            self.ink_max_weight_logit: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(math.log(_w0 / (1.0 - _w0)), dtype=torch.float32)
            )
        else:
            self.vrfm_band_alpha_logit = None
            self.ink_max_weight_logit = None

        self.bg_queries = nn.Parameter(torch.randn(1, n_bg_summary, d_model) * 0.02)
        self.bg_key_proj = nn.Linear(d_model, d_model, bias=False)
        self.bg_val_proj = nn.Linear(d_model, d_model, bias=False)
        self.bg_out_norm = RMSNorm(d_model)
        self._inv_sqrt_d: float = 1.0 / math.sqrt(d_model)
        self._grid_cache: "OrderedDict[Tuple[int, int, torch.device], torch.Tensor]" = OrderedDict()
        self._grid_cache_max: int = 64

    @property
    def active_eval_saliency_thr(self) -> float:
        """Exact saliency threshold used at eval (no silent 0.15 override)."""
        if self.eval_saliency_thr is not None:
            return float(self.eval_saliency_thr)
        return float(self.saliency_thr)

    def effective_tau(self) -> float:
        """Return clamped router temperature ``tau = exp(clamp(log_tau, -1.386, 1.386)) in [0.25, 4.0]``."""
        if self.router_log_tau is None:
            return 1.0
        with torch.no_grad():
            return float(torch.exp(self.router_log_tau.clamp(-1.386, 1.386)).item())

    def effective_thresh_bias(self) -> float:
        """Return clamped router threshold bias in ``[-0.5, 0.5]``."""
        if self.router_thresh_bias is None:
            return 0.0
        with torch.no_grad():
            return float(self.router_thresh_bias.clamp(-0.5, 0.5).item())

    @property
    def vrfm_band_alpha(self) -> Union[float, torch.Tensor]:
        """Differentiable bounded ``sigmoid`` tensor when ``learnable_router_blend=True``, else float."""
        if self.vrfm_band_alpha_logit is not None:
            return torch.sigmoid(self.vrfm_band_alpha_logit)
        return self._vrfm_band_alpha

    @vrfm_band_alpha.setter
    def vrfm_band_alpha(self, value: float) -> None:
        v = float(max(0.0, value))
        self._vrfm_band_alpha = v
        if self.vrfm_band_alpha_logit is not None:
            a = min(max(v, 1e-4), 1.0 - 1e-4)
            with torch.no_grad():
                self.vrfm_band_alpha_logit.fill_(math.log(a / (1.0 - a)))

    def effective_vrfm_band_alpha(self) -> float:
        """Return Python float value of ``vrfm_band_alpha``."""
        if self.vrfm_band_alpha_logit is None:
            return float(self._vrfm_band_alpha)
        with torch.no_grad():
            return float(torch.sigmoid(self.vrfm_band_alpha_logit).item())

    @property
    def ink_max_weight(self) -> Union[float, torch.Tensor]:
        """Differentiable bounded ``sigmoid`` tensor when ``learnable_router_blend=True``, else float."""
        if self.ink_max_weight_logit is not None:
            return torch.sigmoid(self.ink_max_weight_logit)
        return self._ink_max_weight

    @ink_max_weight.setter
    def ink_max_weight(self, value: float) -> None:
        v = float(max(0.0, min(1.0, value)))
        self._ink_max_weight = v
        if self.ink_max_weight_logit is not None:
            w = min(max(v, 1e-4), 1.0 - 1e-4)
            with torch.no_grad():
                self.ink_max_weight_logit.fill_(math.log(w / (1.0 - w)))

    def effective_ink_max_weight(self) -> float:
        """Return Python float value of ``ink_max_weight``."""
        if self.ink_max_weight_logit is None:
            return float(self._ink_max_weight)
        with torch.no_grad():
            return float(torch.sigmoid(self.ink_max_weight_logit).item())

    @staticmethod
    @torch.no_grad()
    def _compute_ink_and_paper_gate(
        images: torch.Tensor,
        h_p: int,
        w_p: int,
        patch_stride_hw: Tuple[int, int] = (16, 16),
        percentile_border_thr: bool = False,
        content_hw_px: Optional[torch.Tensor] = None,
        ink_max_weight: float = 0.5,
        return_components: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """Compute edge-connected dark-border-masked high-pass ink map and soft paper_gate.

        Uses a fast vectorized 4-edge inward scan stopping at the first bright
        pixel (``luma >= 0.35``) to isolate only dark exterior desk/scanner
        borders (``luma < 0.22`` connected to the outer boundary), dilates that
        outer border mask by 6px in pixel space (separable 1x13 + 13x1 max-pool)
        to eliminate the paper-to-desk transition halo without eroding tight
        left clefs, and pools to the feature grid. Interior shadows and dense
        dark ink on aged/shadowed real HW photos are NEVER masked out.

        When ``percentile_border_thr=True`` (``EXP-V3-10 Phase A``), replaces
        the fixed ``0.22/0.35`` caps with interior-relative thresholds derived
        from the 75th-percentile luma of the central ``[20%:80%, 20%:80%]``
        interior paper crop: ``dark_thr = clamp(0.35 * p75_interior, 0.05, 0.22)``
        and ``bright_thr = clamp(0.45 * p75_interior, 0.08, 0.35)`` (capped at the
        default ceiling so bright parchment notation is never crushed).

        When ``content_hw_px`` ``(B, 2)`` is provided for right/bottom-padded batches,
        zeroes ``bright_i`` outside ``[0:h_c, 0:w_c)`` *before* ``cumsum`` and scopes
        border thresholds, box-filter ``local_bg``, and grid validity strictly to each
        sample's unpadded content rectangle for exact ``B > 1`` vs ``B == 1`` parity.
        """
        if images.shape[1] == 3:
            luma = images[:, 0:1].to(torch.float32) * 0.299
            luma.add_(images[:, 1:2], alpha=0.587).add_(images[:, 2:3], alpha=0.114)
        else:
            luma = images.to(torch.float32).mean(dim=1, keepdim=True)

        # Per-image adaptive dark-border thresholds (downsampled 4x for ~0 overhead).
        # Handles underexposed/dim aged paper while floor >= 0.05 keeps all-black images dark.
        B_img, _, _lh, _lw = luma.shape
        valid_px: Optional[torch.Tensor] = None
        hc_t: Optional[torch.Tensor] = None
        wc_t: Optional[torch.Tensor] = None
        hc_list: Optional[List[int]] = None
        wc_list: Optional[List[int]] = None
        has_px_pad = False
        if content_hw_px is not None:
            chw_cpu = (
                content_hw_px.detach().to(device="cpu", dtype=torch.long)
                if isinstance(content_hw_px, torch.Tensor)
                else torch.as_tensor(content_hw_px, dtype=torch.long)
            )
            if chw_cpu.ndim == 1:
                chw_cpu = chw_cpu.unsqueeze(0).expand(B_img, -1)
            hc_cpu = chw_cpu[:, 0].clamp(min=1, max=_lh)
            wc_cpu = chw_cpu[:, 1].clamp(min=1, max=_lw)
            hc_list = [int(v) for v in hc_cpu.tolist()]
            wc_list = [int(v) for v in wc_cpu.tolist()]
            has_px_pad = any(h < _lh for h in hc_list) or any(w < _lw for w in wc_list)
            if has_px_pad:
                nb_chw = luma.device.type == "cuda"
                hc_t = hc_cpu.to(device=luma.device, non_blocking=nb_chw)
                wc_t = wc_cpu.to(device=luma.device, non_blocking=nb_chw)
                yy = torch.arange(_lh, device=luma.device, dtype=torch.long).view(1, 1, _lh, 1)
                xx = torch.arange(_lw, device=luma.device, dtype=torch.long).view(1, 1, 1, _lw)
                valid_px = (yy < hc_t.view(B_img, 1, 1, 1)) & (xx < wc_t.view(B_img, 1, 1, 1))

        def _compute_thresholds(luma_crop: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            _, _, ch, cw = luma_crop.shape
            lds = F.avg_pool2d(luma_crop, kernel_size=4, stride=4) if (ch >= 4 and cw >= 4) else luma_crop
            if percentile_border_thr:
                _, _, dh, dw = lds.shape
                iy0 = int(dh * 0.20)
                iy1 = max(iy0 + 1, int(dh * 0.80))
                ix0 = int(dw * 0.20)
                ix1 = max(ix0 + 1, int(dw * 0.80))
                int_flat = lds[:, :, iy0:iy1, ix0:ix1].flatten(1)
                n_int = int_flat.shape[1]
                if torch.onnx.is_in_onnx_export():
                    k75_top = max(1, min(n_int, n_int - int(round(0.75 * max(0, n_int - 1)))))
                    p75 = torch.topk(int_flat, k=k75_top, dim=1, largest=True, sorted=True).values[:, -1:].view(-1, 1, 1, 1)
                else:
                    k75 = max(1, min(n_int, int(round(0.75 * max(0, n_int - 1))) + 1))
                    p75 = torch.kthvalue(int_flat, k=k75, dim=1).values.view(-1, 1, 1, 1)
                return torch.clamp(0.35 * p75, min=0.05, max=0.22), torch.clamp(0.45 * p75, min=0.08, max=0.35)
            lflat = lds.flatten(1)
            n_ds = lflat.shape[1]
            if torch.onnx.is_in_onnx_export():
                k90_top = max(1, min(n_ds, n_ds - int(round(0.90 * max(0, n_ds - 1)))))
                p90 = torch.topk(lflat, k=k90_top, dim=1, largest=True, sorted=True).values[:, -1:].view(-1, 1, 1, 1)
            else:
                k90 = max(1, min(n_ds, int(round(0.90 * max(0, n_ds - 1))) + 1))
                p90 = torch.kthvalue(lflat, k=k90, dim=1).values.view(-1, 1, 1, 1)
            return torch.clamp(0.65 * p90, min=0.05, max=0.22), torch.clamp(0.85 * p90, min=0.05, max=0.35)

        if has_px_pad and hc_list is not None and wc_list is not None:
            d_list: List[torch.Tensor] = []
            b_list: List[torch.Tensor] = []
            for bi in range(B_img):
                dt_b, bt_b = _compute_thresholds(luma[bi : bi + 1, :, : hc_list[bi], : wc_list[bi]])
                d_list.append(dt_b)
                b_list.append(bt_b)
            dark_thr = torch.cat(d_list, dim=0)
            bright_thr = torch.cat(b_list, dim=0)
        else:
            dark_thr, bright_thr = _compute_thresholds(luma)

        # Edge-connected dark-border mask: 2 cumsums (0 flips) — bit-identical to 4-edge scan.
        # Since (luma < dark_thr) implies bright_i == 0 (dark_thr <= bright_thr),
        # cs_y == cs_y[:, :, -1:, :] iff no bright pixel at y..H-1.
        # Pre-cumsum zeroing of bright_i outside valid_px ensures padded borders never corrupt bottom/right scans.
        in_onnx = torch.onnx.is_in_onnx_export()
        cs_dtype = torch.int16 if (max(_lh, _lw) < 32767 and not in_onnx) else torch.int32
        bright_mask = luma >= bright_thr
        if valid_px is not None:
            bright_mask = bright_mask & valid_px
        bright_i = bright_mask.to(cs_dtype)
        cs_y = bright_i.cumsum(dim=2, dtype=cs_dtype)
        cs_x = bright_i.cumsum(dim=3, dtype=cs_dtype)
        edge_dark = (
            (cs_y == 0)
            | (cs_y == cs_y[:, :, -1:, :])
            | (cs_x == 0)
            | (cs_x == cs_x[:, :, :, -1:])
        )
        dil_dtype = torch.float16 if (luma.is_cuda and not in_onnx) else luma.dtype
        border_mask = edge_dark & (luma < dark_thr)
        if valid_px is not None:
            border_mask = border_mask & valid_px
        border_px = border_mask.to(dil_dtype)

        # Dilate ONLY the outer border mask by 6px in pixel space (separable 1x13 + 13x1)
        border_dilated_px = F.max_pool2d(
            F.max_pool2d(border_px, kernel_size=(1, 13), stride=1, padding=(0, 6)),
            kernel_size=(13, 1),
            stride=1,
            padding=(6, 0),
        ).to(luma.dtype)
        paper_px = (1.0 - border_dilated_px).clamp_(0.0, 1.0)
        if valid_px is not None:
            vf_px = valid_px.to(luma.dtype)
            paper_px = paper_px * vf_px
            luma_m = luma * vf_px
            bg_h = F.avg_pool2d(luma_m, kernel_size=(1, 31), stride=1, padding=(0, 15), count_include_pad=False) / (
                F.avg_pool2d(vf_px, kernel_size=(1, 31), stride=1, padding=(0, 15), count_include_pad=False).clamp(min=1e-6)
            )
            local_bg = F.avg_pool2d(bg_h * vf_px, kernel_size=(31, 1), stride=1, padding=(15, 0), count_include_pad=False) / (
                F.avg_pool2d(vf_px, kernel_size=(31, 1), stride=1, padding=(15, 0), count_include_pad=False).clamp(min=1e-6)
            )
        else:
            local_bg = F.avg_pool2d(
                F.avg_pool2d(luma, kernel_size=(1, 31), stride=1, padding=(0, 15), count_include_pad=False),
                kernel_size=(31, 1),
                stride=1,
                padding=(15, 0),
                count_include_pad=False,
            )
        local_ink = local_bg.sub(luma).div_(local_bg.clamp(min=0.15)).clamp_(0.0, 1.0).mul_(paper_px)
        _, _, H, W = local_ink.shape
        stride_h, stride_w = int(patch_stride_hw[0]), int(patch_stride_hw[1])
        target_h, target_w = stride_h * h_p, stride_w * w_p
        k_hw = (stride_h, stride_w)
        if H == target_h and W == target_w:
            ink_max = F.max_pool2d(local_ink, kernel_size=k_hw, stride=k_hw)
            ink_avg = F.avg_pool2d(local_ink, kernel_size=k_hw, stride=k_hw)
            paper_grid_f = F.avg_pool2d(paper_px, kernel_size=k_hw, stride=k_hw)
        elif H <= target_h and W <= target_w:
            pad_b = target_h - H
            pad_r = target_w - W
            local_ink_pad = F.pad(local_ink, (0, pad_r, 0, pad_b), mode="constant", value=0.0)
            paper_px_pad = F.pad(paper_px, (0, pad_r, 0, pad_b), mode="constant", value=0.0)
            ink_max = F.max_pool2d(local_ink_pad, kernel_size=k_hw, stride=k_hw)
            ink_avg = F.avg_pool2d(local_ink_pad, kernel_size=k_hw, stride=k_hw)
            paper_grid_f = F.avg_pool2d(paper_px_pad, kernel_size=k_hw, stride=k_hw)
        else:
            ink_max = F.adaptive_max_pool2d(local_ink, (h_p, w_p))
            ink_avg = F.adaptive_avg_pool2d(local_ink, (h_p, w_p))
            paper_grid_f = F.adaptive_avg_pool2d(paper_px, (h_p, w_p))
        effective_paper = (paper_grid_f > 0.5).detach()
        if has_px_pad and hc_t is not None and wc_t is not None:
            hp_t = ((hc_t + stride_h - 1) // stride_h).clamp(min=1, max=h_p)
            wp_t = ((wc_t + stride_w - 1) // stride_w).clamp(min=1, max=w_p)
            gy = torch.arange(h_p, device=luma.device, dtype=torch.long).view(1, 1, h_p, 1)
            gx = torch.arange(w_p, device=luma.device, dtype=torch.long).view(1, 1, 1, w_p)
            valid_g = (gy < hp_t.view(B_img, 1, 1, 1)) & (gx < wp_t.view(B_img, 1, 1, 1))
            effective_paper = (effective_paper & valid_g).detach()

        paper_gate = torch.where(effective_paper, 1.0, 0.05).to(paper_grid_f.dtype).detach()
        if return_components:
            ep_f = effective_paper.to(ink_max.dtype)
            return ink_max.mul(ep_f), ink_avg.mul(ep_f), paper_gate, effective_paper

        w_max = float(max(0.0, min(1.0, ink_max_weight)))
        local_ink_grid = ink_max.mul_(w_max).add_(ink_avg, alpha=(1.0 - w_max))
        local_ink_grid = local_ink_grid.mul_(effective_paper.to(local_ink_grid.dtype))
        return local_ink_grid, paper_gate, effective_paper

    def forward(
        self,
        feat_2d: torch.Tensor,
        images: Optional[torch.Tensor] = None,
        keep_ratio_override: Optional[float] = None,
        feat_nhwc: Optional[torch.Tensor] = None,
        content_hw_px: Optional[torch.Tensor] = None,
        forced_kept_idx: Optional[torch.Tensor] = None,
        forced_paper_gate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        B, D, H_p, W_p = feat_2d.shape
        N = H_p * W_p
        ratio = self.keep_ratio if keep_ratio_override is None else float(keep_ratio_override)
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {ratio}")

        # Optional per-sample content_hw_px (B, 2) for exact B > 1 padded-canvas parity.
        valid_grid: Optional[torch.Tensor] = None
        hp_list: Optional[List[int]] = None
        wp_list: Optional[List[int]] = None
        has_grid_pad = False
        if content_hw_px is not None and not torch.onnx.is_in_onnx_export():
            chw_cpu = (
                content_hw_px.detach().to(device="cpu", dtype=torch.long)
                if isinstance(content_hw_px, torch.Tensor)
                else torch.as_tensor(content_hw_px, dtype=torch.long)
            )
            if chw_cpu.ndim == 1:
                chw_cpu = chw_cpu.unsqueeze(0).expand(B, -1)
            sh, sw = self.patch_stride_hw
            hp_cpu = ((chw_cpu[:, 0] + sh - 1) // sh).clamp(min=1, max=H_p)
            wp_cpu = ((chw_cpu[:, 1] + sw - 1) // sw).clamp(min=1, max=W_p)
            hp_list = [int(v) for v in hp_cpu.tolist()]
            wp_list = [int(v) for v in wp_cpu.tolist()]
            has_grid_pad = any(hp < H_p for hp in hp_list) or any(wp < W_p for wp in wp_list)
            if has_grid_pad:
                nb_chw = feat_2d.device.type == "cuda"
                hp_t = hp_cpu.to(device=feat_2d.device, non_blocking=nb_chw)
                wp_t = wp_cpu.to(device=feat_2d.device, non_blocking=nb_chw)
                gy = torch.arange(H_p, device=feat_2d.device, dtype=torch.long).view(1, 1, H_p, 1)
                gx = torch.arange(W_p, device=feat_2d.device, dtype=torch.long).view(1, 1, 1, W_p)
                valid_grid = (gy < hp_t.view(B, 1, 1, 1)) & (gx < wp_t.view(B, 1, 1, 1))

        _vrfm_alpha_active = (self.vrfm_band_alpha_logit is not None) or (self._vrfm_band_alpha > 0.0)
        if has_grid_pad and hp_list is not None and wp_list is not None and valid_grid is not None:
            # Per-sample saliency_net over unpadded [0:hp_b, 0:wp_b] so GroupNorm stats are bit-exact.
            saliency_logits = feat_2d.new_zeros((B, 1, H_p, W_p))
            for b in range(B):
                hp_b, wp_b = hp_list[b], wp_list[b]
                saliency_logits[b : b + 1, :, :hp_b, :wp_b] = self.saliency_net(
                    feat_2d[b : b + 1, :, :hp_b, :wp_b]
                )
            if _vrfm_alpha_active and H_p >= 3:
                vf = valid_grid.to(saliency_logits.dtype)
                row_mean = (saliency_logits * vf).sum(dim=3, keepdim=True) / vf.sum(dim=3, keepdim=True).clamp(min=1.0)
                row_valid = (vf.sum(dim=3, keepdim=True) > 0).to(saliency_logits.dtype)
                row_smooth = F.avg_pool2d(
                    row_mean * row_valid,
                    kernel_size=(3, 1),
                    stride=1,
                    padding=(1, 0),
                    count_include_pad=False,
                ) / F.avg_pool2d(
                    row_valid,
                    kernel_size=(3, 1),
                    stride=1,
                    padding=(1, 0),
                    count_include_pad=False,
                ).clamp(min=1e-6)
                _alpha = self.vrfm_band_alpha
                if isinstance(_alpha, torch.Tensor):
                    _alpha = _alpha.to(saliency_logits.dtype)
                saliency_logits = (saliency_logits + _alpha * row_smooth) * vf
        else:
            saliency_logits = self.saliency_net(feat_2d)
            if _vrfm_alpha_active and H_p >= 3:
                row_mean = saliency_logits.mean(dim=3, keepdim=True)
                row_smooth = F.avg_pool2d(
                    row_mean,
                    kernel_size=(3, 1),
                    stride=1,
                    padding=(1, 0),
                    count_include_pad=False,
                )
                _alpha = self.vrfm_band_alpha
                if isinstance(_alpha, torch.Tensor):
                    _alpha = _alpha.to(saliency_logits.dtype)
                saliency_logits = saliency_logits + _alpha * row_smooth
        if self.router_log_tau is not None and self.router_thresh_bias is not None:
            _r_tau = torch.exp(self.router_log_tau.clamp(-1.386, 1.386)).to(saliency_logits.dtype)
            _r_bias = self.router_thresh_bias.clamp(-0.5, 0.5).to(saliency_logits.dtype)
            saliency_logits = (saliency_logits + _r_bias) / _r_tau
        saliency_prob = torch.sigmoid(saliency_logits)

        ink_target: Optional[torch.Tensor] = None
        paper_mask_grid: Optional[torch.Tensor] = None
        paper_gate_out: Optional[torch.Tensor] = None
        if images is not None:
            if self.ink_max_weight_logit is not None:
                ink_max_f32, ink_avg_f32, paper_gate, paper_mask_grid = self._compute_ink_and_paper_gate(
                    images,
                    H_p,
                    W_p,
                    patch_stride_hw=self.patch_stride_hw,
                    percentile_border_thr=bool(getattr(self, "percentile_border_thr", False)),
                    content_hw_px=content_hw_px,
                    return_components=True,
                )
                w_max_t = torch.sigmoid(self.ink_max_weight_logit).to(ink_max_f32.dtype)
                local_ink_grid_f32 = w_max_t * ink_max_f32 + (1.0 - w_max_t) * ink_avg_f32
            else:
                local_ink_grid_f32, paper_gate, paper_mask_grid = self._compute_ink_and_paper_gate(
                    images,
                    H_p,
                    W_p,
                    patch_stride_hw=self.patch_stride_hw,
                    percentile_border_thr=bool(getattr(self, "percentile_border_thr", False)),
                    content_hw_px=content_hw_px,
                    ink_max_weight=self.effective_ink_max_weight(),
                )
            local_ink_grid = local_ink_grid_f32.to(saliency_logits.dtype)
            if forced_paper_gate is not None:
                paper_gate = forced_paper_gate.to(device=saliency_logits.device, dtype=saliency_logits.dtype)
            else:
                paper_gate = paper_gate.to(saliency_logits.dtype)
            paper_gate_out = paper_gate
            saliency_prob = saliency_prob * paper_gate
            flat_ink: Optional[torch.Tensor] = None
            if getattr(self, "adaptive_ink_target", False):
                flat_ink = local_ink_grid_f32.flatten(1)
                flat_paper = paper_mask_grid.flatten(1)
                if torch.onnx.is_in_onnx_export():
                    k30 = max(1, min(N, int(round(0.30 * max(0, N - 1))) + 1))
                    bg_p30 = torch.topk(flat_ink, k=k30, dim=1, largest=False, sorted=True).values[:, -1:]
                else:
                    # Sync-free exact linear-interpolation 30th percentile over valid paper tokens
                    sorted_ink, _ = flat_ink.masked_fill(~flat_paper, float("inf")).sort(dim=1)
                    n_valid = flat_paper.sum(dim=1)
                    pos = (n_valid - 1).clamp(min=0).to(torch.float32) * 0.30
                    lo = pos.floor().to(torch.long)
                    hi = pos.ceil().to(torch.long)
                    frac = (pos - lo.to(torch.float32)).unsqueeze(1)
                    v_lo = sorted_ink.gather(1, lo.unsqueeze(1))
                    v_hi = sorted_ink.gather(1, hi.unsqueeze(1))
                    q30 = v_lo + frac * (v_hi - v_lo)
                    bg_p30 = torch.where(n_valid.unsqueeze(1) > 0, q30, torch.zeros_like(q30))
                ink_thr = (
                    (bg_p30 + 0.045)
                    .clamp(min=0.045, max=0.10)
                    .view(B, 1, 1, 1)
                    .to(local_ink_grid.dtype)
                )
                ink_target = ((local_ink_grid > ink_thr) & paper_mask_grid).to(saliency_logits.dtype)
            else:
                ink_target = ((local_ink_grid > 0.04) & paper_mask_grid).to(saliency_logits.dtype)
            if self.use_ink_prior:
                flat_f = flat_ink if flat_ink is not None else local_ink_grid_f32.flatten(1)
                if valid_grid is not None:
                    v_flat_f = valid_grid.flatten(1).to(torch.float32)
                    n_c = v_flat_f.sum(dim=1, keepdim=True).clamp(min=1.0)
                    mean_c = (flat_f * v_flat_f).sum(dim=1, keepdim=True) / n_c
                    var_c = (((flat_f - mean_c) * v_flat_f) ** 2).sum(dim=1, keepdim=True) / n_c
                    denom = (mean_c + 2.5 * var_c.clamp(min=0.0).sqrt()).clamp(min=1e-4).view(B, 1, 1, 1).to(local_ink_grid.dtype)
                else:
                    denom = (
                        (flat_f.mean(dim=-1) + 2.5 * flat_f.std(dim=-1, unbiased=False))
                        .clamp(min=1e-4)
                        .view(B, 1, 1, 1)
                        .to(local_ink_grid.dtype)
                    )
                local_ink_norm = (local_ink_grid / denom).clamp(0.0, 1.0)
                score = saliency_prob + torch.sigmoid(self.ink_prior_scale).to(saliency_logits.dtype) * local_ink_norm
            else:
                score = saliency_prob
        else:
            if forced_paper_gate is not None:
                paper_gate_out = forced_paper_gate.to(device=saliency_logits.device, dtype=saliency_logits.dtype)
                score = saliency_prob * paper_gate_out
            else:
                score = saliency_prob

        score_flat = score.flatten(1)
        tokens_flat = (
            feat_nhwc.reshape(B, N, D)
            if feat_nhwc is not None
            else feat_2d.permute(0, 2, 3, 1).reshape(B, N, D)
        )

        gkey = (H_p, W_p, feat_2d.device)
        base_coords_ext = _lru_get(self._grid_cache, gkey)
        if base_coords_ext is None:
            ys = torch.arange(H_p, device=feat_2d.device, dtype=torch.float32)
            xs = torch.arange(W_p, device=feat_2d.device, dtype=torch.float32)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            base_coords = torch.stack([grid_y.reshape(-1), grid_x.reshape(-1)], dim=-1)
            base_center = torch.tensor(
                [[(H_p - 1) * 0.5, (W_p - 1) * 0.5]],
                device=feat_2d.device,
                dtype=torch.float32,
            )
            base_coords_ext = torch.cat([base_coords, base_center], dim=0)
            if not torch.is_inference_mode_enabled():
                _lru_put(self._grid_cache, gkey, base_coords_ext, self._grid_cache_max)
        grid_coords = base_coords_ext[:N].unsqueeze(0).expand(B, -1, -1)

        # Per-sample N_content[b] routing when batch contains right/bottom-padded canvases (exact B>1 vs B=1 parity).
        if has_grid_pad and valid_grid is not None and hp_list is not None and wp_list is not None and forced_kept_idx is None:
            v_flat = valid_grid.flatten(1)  # (B, N)
            score_sel = score_flat.masked_fill(~v_flat, float("-inf"))
            active_thr = self.active_eval_saliency_thr
            q_bg = float(getattr(self, "bg_percentile", 0.10))
            use_adaptive_k = self.dynamic_routing and keep_ratio_override is None and (
                (not self.training) or bool(getattr(self, "adaptive_k_train", False))
            )
            train_keep_ratio = float(self.max_keep_ratio if self.dynamic_routing else self.keep_ratio)

            if use_adaptive_k:
                with torch.no_grad():
                    if paper_mask_grid is not None:
                        sf = score_flat.float()
                        flat_paper_p = paper_mask_grid.flatten(1)
                        sorted_sc, _ = sf.masked_fill(~flat_paper_p, float("inf")).sort(dim=1)
                        n_valid_p = flat_paper_p.sum(dim=1)
                        pos_p = (n_valid_p - 1).clamp(min=0).to(torch.float32) * q_bg
                        lo_p = pos_p.floor().to(torch.long)
                        hi_p = pos_p.ceil().to(torch.long)
                        frac_p = (pos_p - lo_p.to(torch.float32)).unsqueeze(1)
                        v_lo_p = sorted_sc.gather(1, lo_p.unsqueeze(1))
                        v_hi_p = sorted_sc.gather(1, hi_p.unsqueeze(1))
                        q_masked = v_lo_p + frac_p * (v_hi_p - v_lo_p)
                        p_bg_all = q_masked.to(score_flat.dtype)
                    else:
                        p_bg_list = [
                            torch.quantile(score_flat[b][v_flat[b]].float(), q_bg).view(1, 1).to(score_flat.dtype)
                            for b in range(B)
                        ]
                        p_bg_all = torch.cat(p_bg_list, dim=0)
                    above_all = ((score_flat > (p_bg_all + active_thr)) & v_flat).sum(dim=1)
            else:
                above_all = None

            per_tok: List[torch.Tensor] = []
            per_coords: List[torch.Tensor] = []
            per_kidx: List[torch.Tensor] = []
            per_kidx_ext: List[torch.Tensor] = []
            valid_lens: List[int] = []
            k_kept_list: List[int] = []
            ink_rec_tensors: List[torch.Tensor] = []
            bg_q_proj_1 = (
                F.linear(self.bg_queries, self.bg_key_proj.weight.t()).to(tokens_flat.dtype) * self._inv_sqrt_d
            )
            max_kept_cap = max(1, self.max_mem_tokens - self.n_bg_summary)

            for b in range(B):
                hp_b, wp_b = hp_list[b], wp_list[b]
                n_b = hp_b * wp_b
                if self.dynamic_routing and keep_ratio_override is None:
                    if use_adaptive_k:
                        assert above_all is not None
                        k_min_b = max(1, int(math.ceil(n_b * self.min_keep_ratio)))
                        k_max_b = max(k_min_b, min(n_b, int(math.ceil(n_b * self.max_keep_ratio))))
                        k_raw_b = int(above_all[b].item())
                        if self.training:
                            j_lo, j_hi = self.adaptive_k_train_jitter
                            j_b = float(torch.empty((), device="cpu").uniform_(j_lo, j_hi).item())
                            k_raw_b = int(round(k_raw_b * j_b))
                            k_b = min(max(k_min_b, min(k_max_b, k_raw_b)), min(n_b, max_kept_cap))
                        else:
                            k_b = max(k_min_b, min(k_max_b, k_raw_b))
                    else:
                        k_b = min(max(int(math.ceil(n_b * self.max_keep_ratio)), 1), min(n_b, max_kept_cap))
                else:
                    k_b = max(1, min(n_b, int(math.ceil(n_b * ratio))))

                # Extract compact valid-only slice for sample b (exact match to unpadded B=1)
                valid_pos_b = torch.nonzero(v_flat[b], as_tuple=False).squeeze(-1)  # (n_b,)
                toks_b = tokens_flat[b].index_select(0, valid_pos_b)  # (n_b, D)
                sc_b = score_flat[b].index_select(0, valid_pos_b)  # (n_b,)
                coords_b = base_coords_ext.index_select(0, valid_pos_b)  # (n_b, 2)

                if k_b >= n_b and n_b <= self.max_mem_tokens:
                    gate_b = (0.5 + 0.5 * torch.sigmoid(sc_b)).unsqueeze(-1)
                    out_b = toks_b * gate_b
                    per_tok.append(out_b)
                    per_coords.append(coords_b)
                    per_kidx.append(valid_pos_b)
                    per_kidx_ext.append(valid_pos_b)
                    valid_lens.append(n_b)
                    k_kept_list.append(n_b)
                    ink_rec_tensors.append(feat_2d.new_ones((), dtype=torch.float32))
                else:
                    kb_eff = max(1, min(k_b, n_b - 1 if n_b > 1 else 1, max_kept_cap))
                    _, topk_local = torch.topk(sc_b.detach(), k=kb_eff, dim=0, largest=True, sorted=False)
                    kept_local = torch.sort(topk_local.to(torch.int32), dim=0).values.to(torch.long)
                    kept_sc_b = sc_b.index_select(0, kept_local)
                    kept_gate_b = (0.5 + 0.5 * torch.sigmoid(kept_sc_b)).unsqueeze(-1)
                    kept_tok_b = toks_b.index_select(0, kept_local) * kept_gate_b
                    kept_coords_b = coords_b.index_select(0, kept_local)
                    kept_global_b = valid_pos_b.index_select(0, kept_local)

                    k_mask_b = torch.zeros(n_b, device=feat_2d.device, dtype=torch.bool)
                    k_mask_b.scatter_(0, kept_local, True)
                    if ink_target is not None:
                        with torch.no_grad():
                            tgt_b = ink_target[b].flatten().index_select(0, valid_pos_b) > 0.5
                            n_ink_b = tgt_b.sum()
                            kept_ink_b = (tgt_b & k_mask_b).sum()
                            ink_rec_tensors.append(
                                torch.where(
                                    n_ink_b > 0,
                                    kept_ink_b.float() / n_ink_b.clamp(min=1).float(),
                                    feat_2d.new_ones((), dtype=torch.float32),
                                )
                            )
                    else:
                        ink_rec_tensors.append(feat_2d.new_ones((), dtype=torch.float32))

                    if self.n_bg_summary > 0:
                        bg_logits_b = torch.bmm(bg_q_proj_1, toks_b.unsqueeze(0).transpose(1, 2))
                        bg_logits_b = bg_logits_b - sc_b.view(1, 1, n_b)
                        bg_logits_b = bg_logits_b.masked_fill(k_mask_b.view(1, 1, n_b), -1e4)
                        bg_attn_b = F.softmax(bg_logits_b, dim=-1)
                        pooled_b = torch.bmm(bg_attn_b, toks_b.unsqueeze(0))
                        bg_tok_b = self.bg_out_norm(self.bg_val_proj(pooled_b)).squeeze(0)
                        center_b = torch.tensor(
                            [[(hp_b - 1) * 0.5, (wp_b - 1) * 0.5]],
                            device=feat_2d.device,
                            dtype=torch.float32,
                        ).expand(self.n_bg_summary, -1)
                        bg_idx_b = torch.full((self.n_bg_summary,), N, device=feat_2d.device, dtype=torch.long)
                        out_b = torch.cat([kept_tok_b, bg_tok_b], dim=0)
                        out_c_b = torch.cat([kept_coords_b, center_b], dim=0)
                        kidx_ext_b = torch.cat([kept_global_b, bg_idx_b], dim=0)
                    else:
                        out_b = kept_tok_b
                        out_c_b = kept_coords_b
                        kidx_ext_b = kept_global_b

                    per_tok.append(out_b)
                    per_coords.append(out_c_b)
                    per_kidx.append(kept_global_b)
                    per_kidx_ext.append(kidx_ext_b)
                    valid_lens.append(int(out_b.shape[0]))
                    k_kept_list.append(kb_eff)

            l_max = max(valid_lens)
            k_max_out = max(k_kept_list)
            out_tokens = tokens_flat.new_zeros((B, l_max, D))
            out_coords = base_coords_ext.new_zeros((B, l_max, 2))
            kept_idx_pad = torch.zeros((B, k_max_out), device=feat_2d.device, dtype=torch.long)
            kept_idx_ext_pad = torch.zeros((B, l_max), device=feat_2d.device, dtype=torch.long)
            enc_valid_mask = torch.zeros((B, l_max), device=feat_2d.device, dtype=torch.bool)
            for b in range(B):
                vl = valid_lens[b]
                kk = k_kept_list[b]
                out_tokens[b, :vl] = per_tok[b]
                out_coords[b, :vl] = per_coords[b]
                kept_idx_pad[b, :kk] = per_kidx[b]
                kept_idx_ext_pad[b, :vl] = per_kidx_ext[b]
                enc_valid_mask[b, :vl] = True

            ink_recall_t = torch.stack(ink_rec_tensors).mean().detach()
            ink_recall_val = float(ink_recall_t.item()) if (not self.training) else 1.0
            enc_valid_len = torch.tensor(valid_lens, device=feat_2d.device, dtype=torch.long)
            info = {
                "n_in": N,
                "n_out": l_max,
                "k_kept": k_max_out,
                "n_bg_summary": self.n_bg_summary,
                "kept_idx": kept_idx_pad,
                "kept_idx_ext": kept_idx_ext_pad,
                "enc_valid_len": enc_valid_len,
                "enc_valid_mask": enc_valid_mask,
                "valid_grid": valid_grid,
                "content_grid_hw": list(zip(hp_list, wp_list)),
                "saliency_map": score,
                "saliency_logits": saliency_logits,
                "ink_target": ink_target,
                "ink_recall": ink_recall_val,
                "ink_recall_tensor": ink_recall_t,
                "grid_hw": (H_p, W_p),
                "is_full_grid": False,
                "active_eval_saliency_thr": float(active_thr),
                "configured_saliency_thr": float(self.saliency_thr),
                "eval_saliency_thr_override": self.eval_saliency_thr,
                "train_keep_ratio": train_keep_ratio,
                "eval_keep_ratio": float(l_max) / float(max(1, N)),
            }
            return out_tokens, out_coords, info

        if forced_kept_idx is not None:
            k = int(forced_kept_idx.shape[1])
        elif self.dynamic_routing and keep_ratio_override is None:
            if self.training and not bool(getattr(self, "adaptive_k_train", False)):
                max_k = min(N, max(1, self.max_mem_tokens - self.n_bg_summary))
                k = min(max(int(math.ceil(N * self.max_keep_ratio)), 1), max_k)
            else:
                q_bg = float(getattr(self, "bg_percentile", 0.10))
                with torch.no_grad():
                    if torch.onnx.is_in_onnx_export():
                        k_q = max(1, min(N, int(round(q_bg * max(0, N - 1))) + 1))
                        p_bg = torch.topk(score_flat, k=k_q, dim=1, largest=False, sorted=True).values[:, -1:]
                    elif paper_mask_grid is not None:
                        # Sync-free exact bg_percentile (p10/p15) over valid paper tokens only so dark
                        # exterior borders cannot collapse p_bg and bloat k_dyn.
                        sf = score_flat.float()
                        flat_paper_p = paper_mask_grid.flatten(1)
                        sorted_sc, _ = sf.masked_fill(~flat_paper_p, float("inf")).sort(dim=1)
                        n_valid_p = flat_paper_p.sum(dim=1)
                        pos_p = (n_valid_p - 1).clamp(min=0).to(torch.float32) * q_bg
                        lo_p = pos_p.floor().to(torch.long)
                        hi_p = pos_p.ceil().to(torch.long)
                        frac_p = (pos_p - lo_p.to(torch.float32)).unsqueeze(1)
                        v_lo_p = sorted_sc.gather(1, lo_p.unsqueeze(1))
                        v_hi_p = sorted_sc.gather(1, hi_p.unsqueeze(1))
                        q_masked = v_lo_p + frac_p * (v_hi_p - v_lo_p)
                        if bool((n_valid_p == 0).any()):
                            q_fallback = torch.quantile(sf, q_bg, dim=1, keepdim=True)
                            p_bg = torch.where(n_valid_p.unsqueeze(1) > 0, q_masked, q_fallback).to(score_flat.dtype)
                        else:
                            p_bg = q_masked.to(score_flat.dtype)
                    else:
                        p_bg = torch.quantile(score_flat.float(), q_bg, dim=1, keepdim=True).to(score_flat.dtype)
                    thr = self.active_eval_saliency_thr
                    above = (score_flat > (p_bg + thr)).sum(dim=1)
                    k_dyn = int(above.max().item())
                    k_min = max(1, int(math.ceil(N * self.min_keep_ratio)))
                    k_max = max(k_min, min(N, int(math.ceil(N * self.max_keep_ratio))))
                    if self.training:
                        j_lo, j_hi = self.adaptive_k_train_jitter
                        j_val = float(torch.empty((), device="cpu").uniform_(j_lo, j_hi).item())
                        max_k = min(N, max(1, self.max_mem_tokens - self.n_bg_summary))
                        k = min(max(k_min, min(k_max, int(round(k_dyn * j_val)))), max_k)
                    else:
                        k = max(k_min, min(k_max, k_dyn))
                        train_kr = float(self.max_keep_ratio)
                        eval_kr = float(k) / float(max(1, N))
                        self.last_active_eval_saliency_thr = float(thr)
                        self.last_train_keep_ratio = train_kr
                        self.last_eval_keep_ratio = eval_kr
                        if (not self._logged_eval_thr) and (not torch.onnx.is_in_onnx_export()):
                            self._logged_eval_thr = True
                            print(
                                f"[InkTokenRouterV2] eval dynamic_routing: active_eval_saliency_thr={thr:.4f} "
                                f"(configured saliency_thr={self.saliency_thr:.4f}, override={self.eval_saliency_thr}, "
                                f"bg_p={q_bg:.2f}) | train_keep_ratio={train_kr:.3f} vs eval_keep_ratio={eval_kr:.3f} (k={k}/{N})",
                                flush=True,
                            )
        else:
            k = max(1, min(N, int(math.ceil(N * ratio))))

        active_thr = self.active_eval_saliency_thr
        train_keep_ratio = float(self.max_keep_ratio if self.dynamic_routing else self.keep_ratio)
        eval_keep_ratio = float(k) / float(max(1, N))

        # Hard memory cap: guarantees n_out <= max_mem_tokens (<= 3,072) on arbitrary resolutions!
        if k >= N and N <= self.max_mem_tokens:
            gate = (0.5 + 0.5 * torch.sigmoid(score_flat)).unsqueeze(-1)
            out_tokens = tokens_flat * gate
            kept_idx = torch.arange(N, device=feat_2d.device).unsqueeze(0).expand(B, -1)
            info = {
                "n_in": N,
                "n_out": N,
                "k_kept": N,
                "n_bg_summary": 0,
                "kept_idx": kept_idx,
                "kept_idx_ext": kept_idx,
                "enc_valid_len": torch.full((B,), N, device=feat_2d.device, dtype=torch.long),
                "saliency_map": score,
                "saliency_logits": saliency_logits,
                "ink_target": ink_target,
                "ink_recall": 1.0,
                "ink_recall_tensor": feat_2d.new_ones((), dtype=torch.float32),
                "valid_grid": valid_grid,
                "grid_hw": (H_p, W_p),
                "is_full_grid": True,
                "active_eval_saliency_thr": float(active_thr),
                "configured_saliency_thr": float(self.saliency_thr),
                "eval_saliency_thr_override": self.eval_saliency_thr,
                "train_keep_ratio": train_keep_ratio,
                "eval_keep_ratio": 1.0,
                "paper_gate": paper_gate_out,
            }
            return out_tokens, grid_coords, info

        max_kept = max(1, self.max_mem_tokens - self.n_bg_summary)
        k = max(1, min(k, N - 1 if N > 1 else 1, max_kept))

        in_onnx = torch.onnx.is_in_onnx_export()
        if forced_kept_idx is not None:
            kept_idx = forced_kept_idx.to(device=feat_2d.device, dtype=torch.long)
            k = int(kept_idx.shape[1])
        else:
            _, topk_idx = torch.topk(score_flat.detach(), k=k, dim=1, largest=True, sorted=False)
            if (not in_onnx) and N <= 2_147_483_647:
                kept_idx = torch.sort(topk_idx.to(torch.int32), dim=1).values.to(torch.long)
            else:
                kept_idx, _ = torch.sort(topk_idx, dim=1)

        kept_scores = torch.gather(score_flat, 1, kept_idx)
        kept_gate = (0.5 + 0.5 * torch.sigmoid(kept_scores)).unsqueeze(-1)

        if not in_onnx:
            batch_off = (torch.arange(B, device=kept_idx.device, dtype=kept_idx.dtype) * N).unsqueeze(1)
            flat_idx = (kept_idx + batch_off).reshape(-1)
            kept_tokens = (
                _UniqueIndexSelect.apply(tokens_flat.reshape(B * N, D), flat_idx).view(B, k, D) * kept_gate
            )
        else:
            idx_feat = kept_idx.unsqueeze(-1).expand(-1, -1, D)
            kept_tokens = torch.gather(tokens_flat, 1, idx_feat) * kept_gate

        if self.n_bg_summary > 0:
            bg_idx = torch.full((B, self.n_bg_summary), N, device=kept_idx.device, dtype=kept_idx.dtype)
            kept_idx_ext = torch.cat([kept_idx, bg_idx], dim=1)
        else:
            kept_idx_ext = kept_idx

        out_coords = F.embedding(kept_idx_ext, base_coords_ext)

        kept_mask = torch.zeros(B, N, device=feat_2d.device, dtype=torch.bool)
        kept_mask.scatter_(1, kept_idx, True)

        if ink_target is not None and not in_onnx:
            with torch.no_grad():
                tgt_mask = ink_target.flatten(1) > 0.5
                n_ink = tgt_mask.sum(dim=1)
                kept_ink = (tgt_mask & kept_mask).sum(dim=1)
                has_ink = n_ink > 0
                per_sample = torch.where(
                    has_ink,
                    kept_ink.float() / n_ink.clamp(min=1).float(),
                    torch.ones_like(n_ink, dtype=torch.float32),
                )
                ink_recall_t = per_sample.mean().detach()
                ink_recall = float(ink_recall_t.item()) if (not self.training) else 1.0
        else:
            ink_recall_t = feat_2d.new_ones((), dtype=torch.float32)
            ink_recall = 1.0

        bg_q_proj = (
            F.linear(self.bg_queries, self.bg_key_proj.weight.t()).to(tokens_flat.dtype) * self._inv_sqrt_d
        ).expand(B, -1, -1)
        bg_logits = torch.bmm(bg_q_proj, tokens_flat.transpose(1, 2))
        bg_logits = bg_logits - score_flat.unsqueeze(1)
        bg_logits = bg_logits.masked_fill(kept_mask.unsqueeze(1), -1e4)
        bg_attn = F.softmax(bg_logits, dim=-1)
        pooled = torch.bmm(bg_attn, tokens_flat)
        bg_tokens = self.bg_out_norm(self.bg_val_proj(pooled))

        out_tokens = torch.cat([kept_tokens, bg_tokens], dim=1)

        info = {
            "n_in": N,
            "n_out": k + self.n_bg_summary,
            "k_kept": k,
            "n_bg_summary": self.n_bg_summary,
            "kept_idx": kept_idx,
            "kept_idx_ext": kept_idx_ext,
            "enc_valid_len": torch.full((B,), k + self.n_bg_summary, device=feat_2d.device, dtype=torch.long),
            "saliency_map": score,
            "saliency_logits": saliency_logits,
            "ink_target": ink_target,
            "ink_recall": ink_recall,
            "ink_recall_tensor": ink_recall_t,
            "valid_grid": valid_grid,
            "grid_hw": (H_p, W_p),
            "is_full_grid": False,
            "active_eval_saliency_thr": float(active_thr),
            "configured_saliency_thr": float(self.saliency_thr),
            "eval_saliency_thr_override": self.eval_saliency_thr,
            "train_keep_ratio": train_keep_ratio,
            "eval_keep_ratio": float(k) / float(max(1, N)),
            "paper_gate": paper_gate_out,
        }
        return out_tokens, out_coords, info


class GlobalEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = _SelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        # Residual self.drop already wraps self.ffn(...); pass dropout=0.0 to avoid double-dropout.
        self.ffn = SwiGLU(d_model, d_ff, dropout=0.0)
        self.drop = nn.Dropout(dropout, inplace=True)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.drop(
            self.self_attn(self.norm1(x), rope_cos=rope_cos, rope_sin=rope_sin, attn_mask=attn_mask)
        )
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class HybridAxialMergerEncoder(nn.Module):
    """DeepSeek-OCR / Qwen2.5-VL inspired Hybrid Encoder.

    Pipeline:
      1. 2 layers of Row-then-Column Axial Attention on high-res ``/8`` grid.
      2. 2x2 MLP Patch Merger (``/8 -> /16``) + ``InkTokenRouterV2`` (``k <= 3,072``).
      3. 4 layers of Global Aspect-Normalized 2D-RoPE Attention.
    """

    def __init__(self, cfg: UniOMRv2Config) -> None:
        super().__init__()
        self.cfg = cfg
        d_model = cfg.d_model
        d_ff = int(round(d_model * cfg.ffn_mult))
        axial_d_ff = int(round(d_model * cfg.axial_ffn_mult))
        head_dim = d_model // cfg.n_heads

        self.axial_rope = AspectNormalizedRoPE1D(
            head_dim=head_dim,
            base=cfg.rope_base,
            coord_scale=cfg.rope_coord_scale,
            rope_jitter=cfg.rope_jitter,
        )
        self.axial_layers = nn.ModuleList([
            AxialEncoderLayer(d_model, cfg.n_heads, axial_d_ff, dropout=cfg.dropout)
            for _ in range(cfg.n_axial_layers)
        ])

        aniso_merger = bool(getattr(cfg, "aniso_patch_merger", False))
        p2_pack = bool(getattr(cfg, "p2_subpatch_pack", False))
        p2_ch = int(cfg.backbone_channels[1]) if (aniso_merger and p2_pack) else 0
        self.coord_dropout: float = float(max(0.0, min(1.0, getattr(cfg, "coord_dropout", 0.0))))
        self.patch_merger: nn.Module = (
            PatchMerger1x2(
                d_model,
                p2_channels=p2_ch,
                p2_pack_drop_prob=float(getattr(cfg, "p2_pack_drop_prob", 0.0)),
            )
            if aniso_merger
            else PatchMerger2x2(d_model)
        )
        self.router = InkTokenRouterV2(
            d_model=d_model,
            keep_ratio=cfg.keep_ratio,
            n_bg_summary=cfg.n_bg_summary,
            use_ink_prior=cfg.use_ink_prior,
            dynamic_routing=cfg.dynamic_routing,
            min_keep_ratio=cfg.min_keep_ratio,
            max_keep_ratio=cfg.max_keep_ratio,
            saliency_thr=cfg.saliency_thr,
            eval_saliency_thr=getattr(cfg, "router_eval_thr", None),
            max_mem_tokens=cfg.max_mem_tokens,
            router_hidden=cfg.router_hidden,
            vrfm_band_alpha=cfg.vrfm_band_alpha,
            adaptive_ink_target=bool(getattr(cfg, "adaptive_ink_target", False)),
            patch_stride_hw=(8, 16) if aniso_merger else (16, 16),
            percentile_border_thr=bool(getattr(cfg, "percentile_border_thr", False)),
            ink_max_weight=float(getattr(cfg, "router_ink_max_weight", 0.5)),
            bg_percentile=float(getattr(cfg, "router_bg_percentile", 0.10)),
            adaptive_k_train=bool(getattr(cfg, "adaptive_k_train", False)),
            adaptive_k_train_jitter=tuple(getattr(cfg, "adaptive_k_train_jitter", (0.85, 1.25))),
            learnable_router_temp=bool(getattr(cfg, "learnable_router_temp", False)),
            learnable_router_blend=bool(getattr(cfg, "learnable_router_blend", False)),
        )

        self.rope2d = AspectNormalizedRoPE2D(
            head_dim=head_dim,
            base=cfg.rope_base,
            coord_scale=cfg.rope_coord_scale,
            rope_jitter=cfg.rope_jitter,
            coord_scale_y=getattr(cfg, "rope_coord_scale_y", None),
        )
        # EXP-V3-03: Zero-init FiLM modulation from StaffGeometryField (4ch -> gamma, beta)
        if bool(getattr(cfg, "staff_geometry_field", False)):
            self.geom_film: Optional[nn.Linear] = nn.Linear(4, 2 * d_model, bias=True)
            nn.init.zeros_(self.geom_film.weight)
            nn.init.zeros_(self.geom_film.bias)
        else:
            self.geom_film = None
        self.register_tokens: Optional[nn.Parameter] = (
            nn.Parameter(torch.randn(1, cfg.n_register_tokens, d_model) * 0.02)
            if cfg.n_register_tokens > 0
            else None
        )
        self.pos2d_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.pos2d_proj.weight)
        # Phase 4 Two-Gear zero-init scale embeddings (scale_id=0 global whole-page, 1 high-res band)
        if bool(getattr(cfg, "use_scale_id_emb", False)):
            self.scale_id_emb: Optional[nn.Embedding] = nn.Embedding(2, d_model)
            nn.init.zeros_(self.scale_id_emb.weight)
            self.scale_id_coord_emb: Optional[nn.Embedding] = nn.Embedding(
                2, int(getattr(cfg, "coord_mlp_hidden", 128))
            )
            nn.init.zeros_(self.scale_id_coord_emb.weight)
        else:
            self.scale_id_emb = None
            self.scale_id_coord_emb = None
        # Phase 4 optional 11-class ProseLayoutHead on p3.detach() (lazy import so standalone tests stay green)
        if bool(getattr(cfg, "use_prose_layout_head", False)):
            try:
                from prose_layout_head import ProseLayoutHead  # type: ignore

                self.prose_layout_head: Optional[nn.Module] = ProseLayoutHead(int(cfg.backbone_channels[2]))
            except Exception:
                self.prose_layout_head = None
        else:
            self.prose_layout_head = None
        self.global_layers = nn.ModuleList([
            GlobalEncoderLayer(d_model, cfg.n_heads, d_ff, dropout=cfg.dropout)
            for _ in range(cfg.n_global_layers)
        ])
        if float(getattr(cfg, "g11_enc_patch_drop_prob", 0.0)) > 0.0:
            from visual_invariance_g11 import EncPatchDrop

            self.enc_patch_drop: Optional[nn.Module] = EncPatchDrop(
                drop_prob=float(getattr(cfg, "g11_enc_patch_drop_prob", 0.0))
            )
        else:
            self.enc_patch_drop = None
        self.enc_norm = RMSNorm(d_model)
        self._pos2d_grid_cache: "OrderedDict[Tuple[int, int, torch.device, torch.dtype], torch.Tensor]" = OrderedDict()
        self._pos2d_cache_max: int = 32
        self._reg_rope_cache: "OrderedDict[Tuple[torch.device, torch.dtype, int], Tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
        self._reg_rope_cache_max: int = 8

    def _get_pos2d_grid(
        self,
        h_p: int,
        w_p: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = (h_p, w_p, device, dtype)
        cached = _lru_get(self._pos2d_grid_cache, key)
        if cached is not None:
            return cached
        with torch.no_grad():
            d = self.cfg.d_model
            q = d // 4
            freqs = torch.exp(
                torch.arange(0, q, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(1, q))
            )
            ys = torch.arange(h_p, device=device, dtype=torch.float32)
            xs = torch.arange(w_p, device=device, dtype=torch.float32)
            y_norm = ys / float(max(1, h_p - 1))
            x_norm = xs / float(max(1, w_p - 1))
            fy = (y_norm * self.cfg.rope_coord_scale).unsqueeze(-1) * freqs
            fx = (x_norm * self.cfg.rope_coord_scale).unsqueeze(-1) * freqs
            fy_2d = fy[:, None, :].expand(h_p, w_p, -1)
            fx_2d = fx[None, :, :].expand(h_p, w_p, -1)
            pe = torch.cat([fy_2d.sin(), fy_2d.cos(), fx_2d.sin(), fx_2d.cos()], dim=-1).reshape(h_p * w_p, -1)
            if pe.shape[-1] < d:
                pe = F.pad(pe, (0, d - pe.shape[-1]))
            pe_grid = pe.to(dtype)

            cy = torch.tensor([(h_p - 1) * 0.5], device=device, dtype=torch.float32) / float(max(1, h_p - 1))
            cx = torch.tensor([(w_p - 1) * 0.5], device=device, dtype=torch.float32) / float(max(1, w_p - 1))
            fyc = (cy * self.cfg.rope_coord_scale).unsqueeze(-1) * freqs
            fxc = (cx * self.cfg.rope_coord_scale).unsqueeze(-1) * freqs
            pe_c = torch.cat([fyc.sin(), fyc.cos(), fxc.sin(), fxc.cos()], dim=-1)
            if pe_c.shape[-1] < d:
                pe_c = F.pad(pe_c, (0, d - pe_c.shape[-1]))
            pe_center = pe_c.to(dtype)

            pe_ext = torch.cat([pe_grid, pe_center], dim=0)
            if not torch.is_inference_mode_enabled():
                _lru_put(self._pos2d_grid_cache, key, pe_ext, self._pos2d_cache_max)
            return pe_ext

    def _sinusoidal_pos2d_indexed(
        self,
        kept_idx: torch.Tensor,
        grid_hw: Tuple[int, int],
        n_bg_summary: int,
        dtype: torch.dtype,
        is_full_grid: bool = False,
        kept_idx_ext: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_p, w_p = int(grid_hw[0]), int(grid_hw[1])
        pe_ext = self._get_pos2d_grid(h_p, w_p, kept_idx.device, dtype)
        B = kept_idx.shape[0]
        if is_full_grid and n_bg_summary == 0:
            return pe_ext[: h_p * w_p].unsqueeze(0).expand(B, -1, -1)
        if kept_idx_ext is None:
            if n_bg_summary > 0:
                bg_idx = torch.full(
                    (B, n_bg_summary), h_p * w_p, device=kept_idx.device, dtype=kept_idx.dtype
                )
                kept_idx_ext = torch.cat([kept_idx, bg_idx], dim=1)
            else:
                kept_idx_ext = kept_idx
        return F.embedding(kept_idx_ext, pe_ext)

    def _sinusoidal_pos2d(
        self,
        coords: torch.Tensor,
        grid_hw: Tuple[int, int],
        dtype: torch.dtype,
        y_range_norm: Optional[torch.Tensor] = None,
        coord_jitter: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        d = self.cfg.d_model
        q = d // 4
        device = coords.device
        freqs = torch.exp(
            torch.arange(0, q, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(1, q))
        )
        h_p, w_p = int(grid_hw[0]), int(grid_hw[1])
        y_norm = coords[..., 0].to(torch.float32) / float(max(1, h_p - 1))
        x_norm = coords[..., 1].to(torch.float32) / float(max(1, w_p - 1))
        if y_range_norm is not None:
            yr = y_range_norm.to(device=device, dtype=torch.float32)
            if yr.ndim == 1:
                y0, y1 = yr[0], yr[1]
            else:
                y0 = yr[:, 0].view((-1,) + (1,) * (y_norm.ndim - 1))
                y1 = yr[:, 1].view((-1,) + (1,) * (y_norm.ndim - 1))
            y_norm = y0 + y_norm * (y1 - y0)
        if coord_jitter is not None:
            scale_y, scale_x, shift_y, shift_x = coord_jitter
            y_norm = y_norm * scale_y + shift_y
            x_norm = x_norm * scale_x + shift_x
        fy = (y_norm * self.cfg.rope_coord_scale).unsqueeze(-1) * freqs
        fx = (x_norm * self.cfg.rope_coord_scale).unsqueeze(-1) * freqs
        pe = torch.cat([fy.sin(), fy.cos(), fx.sin(), fx.cos()], dim=-1)
        if pe.shape[-1] < d:
            pe = F.pad(pe, (0, d - pe.shape[-1]))
        return pe.to(dtype)

    def forward(
        self,
        feat_2d: torch.Tensor,
        images: Optional[torch.Tensor] = None,
        keep_ratio_override: Optional[float] = None,
        p2: Optional[torch.Tensor] = None,
        geom_4ch: Optional[torch.Tensor] = None,
        scale_id: Optional[torch.Tensor] = None,
        y_range_norm: Optional[torch.Tensor] = None,
        content_hw_px: Optional[torch.Tensor] = None,
        forced_router_state: Optional[Mapping[str, Any]] = None,
        jepa_fg_mask: Optional[torch.Tensor] = None,
        jepa_mask_token: Optional[torch.Tensor] = None,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Dict[str, Any]]:
        """Encode ``(B, D, H', W')`` into DeepStack multi-level memory
        ``mem_levels = (mem_post_merger, mem_global_mid, mem_final)``, each
        ``(B, L_mem, D)`` sharing the exact same routed spatial indices
        ``L_mem <= max_mem_tokens``.
        """
        _, _, H_p, W_p = feat_2d.shape
        compute_dtype = _active_compute_dtype(feat_2d)
        x = feat_2d.permute(0, 2, 3, 1).to(
            dtype=compute_dtype, memory_format=torch.contiguous_format
        )  # (B, H', W', D)

        use_ckpt = self.cfg.grad_checkpoint and torch.is_grad_enabled()
        if len(self.axial_layers) > 0:
            row_cos, row_sin = self.axial_rope(W_p, device=x.device, dtype=compute_dtype)
            col_cos, col_sin = self.axial_rope(H_p, device=x.device, dtype=compute_dtype)
            for layer in self.axial_layers:
                if use_ckpt:
                    x = _ckpt_call(layer, layer, x, row_cos, row_sin, col_cos, col_sin)
                else:
                    x = layer(x, row_cos, row_sin, col_cos, col_sin)

        # 2x2 or 1x2 MLP Patch Merger (with optional 2x1 vertical P2 /4 sub-patch packing)
        if isinstance(self.patch_merger, PatchMerger1x2) and self.patch_merger.p2_channels > 0:
            merged = self.patch_merger(x, p2=p2)  # (B, H_m, W_m, D)
        else:
            merged = self.patch_merger(x)  # (B, H_m, W_m, D)
        merged_2d = merged.permute(0, 3, 1, 2)

        # InkTokenRouter with 2-patch eroded paper_gate + max_mem_tokens cap
        forced_kept_idx = (
            forced_router_state.get("kept_idx") if forced_router_state is not None else None
        )
        forced_paper_gate = (
            forced_router_state.get("paper_gate") if forced_router_state is not None else None
        )
        routed_tokens, routed_coords, router_info = self.router(
            merged_2d,
            images=images,
            keep_ratio_override=keep_ratio_override,
            feat_nhwc=merged,
            content_hw_px=content_hw_px,
            forced_kept_idx=forced_kept_idx,
            forced_paper_gate=forced_paper_gate,
        )
        router_info["routed_coords"] = routed_coords
        router_info["axial_grid_hw"] = (H_p, W_p)

        # G11 opt-in EncPatchDrop (5-15% routed foreground token drop before global_layers; 0 eval cost)
        if (
            self.training
            and self.enc_patch_drop is not None
            and (not torch.onnx.is_in_onnx_export())
            and (jepa_fg_mask is None)
            and (forced_router_state is None)
        ):
            n_bg_d = int(router_info["n_bg_summary"])
            routed_tokens, drop_keep_idx = self.enc_patch_drop(routed_tokens, n_bg_summary=n_bg_d)
            if drop_keep_idx is not None:
                from visual_invariance_g11 import EncPatchDrop as _EPD

                routed_coords = _EPD.gather_seq(routed_coords, drop_keep_idx)
                router_info["routed_coords"] = routed_coords
                n_fg_kept = int(drop_keep_idx.shape[1]) - n_bg_d
                router_info["kept_idx"] = router_info["kept_idx"].gather(1, drop_keep_idx[:, :n_fg_kept])
                router_info["kept_idx_ext"] = None
                router_info["is_full_grid"] = False
                if router_info.get("enc_valid_mask") is not None:
                    router_info["enc_valid_mask"] = _EPD.gather_seq(router_info["enc_valid_mask"], drop_keep_idx)
                router_info["enc_patch_drop_keep_idx"] = drop_keep_idx

        # Phase 4 Two-Gear zero-init scale_id_emb (added to routed_tokens BEFORE mem_post_merger)
        if hasattr(self, "scale_id_emb") and self.scale_id_emb is not None:
            if scale_id is not None:
                sid = (
                    scale_id.to(device=routed_tokens.device, dtype=torch.long)
                    if isinstance(scale_id, torch.Tensor)
                    else torch.as_tensor(scale_id, device=routed_tokens.device, dtype=torch.long)
                )
                if sid.ndim == 0:
                    sid = sid.expand(routed_tokens.shape[0])
                routed_tokens = routed_tokens + self.scale_id_emb(sid).to(routed_tokens.dtype).unsqueeze(1)
                router_info["scale_id"] = sid
            else:
                routed_tokens = routed_tokens + self.scale_id_emb.weight[0].to(routed_tokens.dtype).view(1, 1, -1)

        # DeepStack Level 0: post-merger fine-grained visual tokens (same routed indices K <= 3,072)
        if self.geom_film is not None and geom_4ch is not None:
            gh, gw = int(router_info["grid_hw"][0]), int(router_info["grid_hw"][1])
            g_pool = F.adaptive_avg_pool2d(geom_4ch.to(routed_tokens.dtype), (gh, gw))  # (B, 4, gh, gw)
            g_flat = g_pool.flatten(2).transpose(1, 2)  # (B, gh*gw, 4)
            k_idx = router_info["kept_idx"]
            g_routed = g_flat.gather(1, k_idx.unsqueeze(-1).expand(-1, -1, 4))
            n_bg_g = int(router_info["n_bg_summary"])
            if n_bg_g > 0:
                g_routed = torch.cat(
                    (g_routed, g_routed.new_zeros((g_routed.shape[0], n_bg_g, 4))), dim=1
                )
            gamma_g, beta_g = self.geom_film(g_routed.to(self.geom_film.weight.dtype)).chunk(2, dim=-1)
            routed_tokens = routed_tokens * (1.0 + gamma_g.to(routed_tokens.dtype)) + beta_g.to(routed_tokens.dtype)
        mem_post_merger = routed_tokens

        # Aspect-Normalized Interleaved 2D-RoPE Global Attention
        # Prepend RoPE-exempt ViT-5 / DINOv3 register tokens (cos=1, sin=0 -> identity rotation)
        # and slice them off after global layers so DeepStack/decoder shapes remain identical.
        grid_hw = router_info["grid_hw"]
        kept_idx = router_info["kept_idx"]
        kept_idx_ext = router_info.get("kept_idx_ext")
        n_bg = int(router_info["n_bg_summary"])
        is_full_grid = bool(router_info.get("is_full_grid", False))
        coord_jitter: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        if (
            self.training
            and self.rope2d.rope_jitter > 0.0
            and (jepa_fg_mask is None)
            and (forced_router_state is None)
        ):
            j = self.rope2d.rope_jitter
            bcast_shape = (routed_coords.shape[0],) + (1,) * max(0, routed_coords.ndim - 2)
            scale_y = 1.0 + (torch.rand(bcast_shape, device=routed_coords.device, dtype=torch.float32) * 2.0 - 1.0) * j
            scale_x = 1.0 + (torch.rand(bcast_shape, device=routed_coords.device, dtype=torch.float32) * 2.0 - 1.0) * j
            shift_y = (torch.rand(bcast_shape, device=routed_coords.device, dtype=torch.float32) * 2.0 - 1.0) * (0.5 * j)
            shift_x = (torch.rand(bcast_shape, device=routed_coords.device, dtype=torch.float32) * 2.0 - 1.0) * (0.5 * j)
            coord_jitter = (scale_y, scale_x, shift_y, shift_x)
            router_info["coord_jitter"] = coord_jitter
        if y_range_norm is not None or router_info.get("enc_valid_mask") is not None or coord_jitter is not None:
            pos2d = self.pos2d_proj(
                self._sinusoidal_pos2d(
                    routed_coords,
                    grid_hw=grid_hw,
                    dtype=routed_tokens.dtype,
                    y_range_norm=y_range_norm,
                    coord_jitter=coord_jitter,
                )
            )
            cos2d, sin2d = self.rope2d(
                routed_coords,
                grid_hw=grid_hw,
                dtype=routed_tokens.dtype,
                y_range_norm=y_range_norm,
                coord_jitter=coord_jitter,
            )
        else:
            pos2d = self.pos2d_proj(
                self._sinusoidal_pos2d_indexed(
                    kept_idx,
                    grid_hw=grid_hw,
                    n_bg_summary=n_bg,
                    dtype=routed_tokens.dtype,
                    is_full_grid=is_full_grid,
                    kept_idx_ext=kept_idx_ext,
                )
            )
            cos2d, sin2d = self.rope2d.forward_indexed(
                kept_idx,
                grid_hw=grid_hw,
                n_bg_summary=n_bg,
                dtype=routed_tokens.dtype,
                coords=routed_coords,
                is_full_grid=is_full_grid,
                kept_idx_ext=kept_idx_ext,
                y_range_norm=y_range_norm,
                coord_jitter=coord_jitter,
            )
        if self.training and self.coord_dropout > 0.0 and (jepa_fg_mask is None) and (forced_router_state is None):
            pos2d = F.dropout(pos2d, p=self.coord_dropout, training=True)
        if jepa_fg_mask is not None and jepa_mask_token is not None:
            _k_m = int(jepa_fg_mask.shape[1])
            _j_mask = jepa_fg_mask.to(device=routed_tokens.device, dtype=torch.bool).unsqueeze(-1)
            _mtok = (
                jepa_mask_token.to(device=routed_tokens.device, dtype=routed_tokens.dtype)
                .reshape(1, 1, -1)
                .expand(routed_tokens.shape[0], _k_m, -1)
            )
            _fg_masked = torch.where(_j_mask, _mtok, routed_tokens[:, :_k_m, :])
            if routed_tokens.shape[1] > _k_m:
                routed_tokens = torch.cat((_fg_masked, routed_tokens[:, _k_m:, :]), dim=1)
            else:
                routed_tokens = _fg_masked
        mem = routed_tokens + pos2d

        n_reg = int(self.cfg.n_register_tokens) if self.register_tokens is not None else 0
        if n_reg > 0 and self.register_tokens is not None:
            B = mem.shape[0]
            reg = self.register_tokens.expand(B, -1, -1).to(mem.dtype)
            mem = torch.cat([reg, mem], dim=1)
            rkey = (cos2d.device, cos2d.dtype, cos2d.shape[-1])
            reg_cs = _lru_get(self._reg_rope_cache, rkey)
            if reg_cs is None:
                ones_c = torch.ones((1, 1, n_reg, cos2d.shape[-1]), device=cos2d.device, dtype=cos2d.dtype)
                zeros_s = torch.zeros((1, 1, n_reg, sin2d.shape[-1]), device=sin2d.device, dtype=sin2d.dtype)
                reg_cs = (ones_c, zeros_s)
                if not torch.is_inference_mode_enabled():
                    _lru_put(self._reg_rope_cache, rkey, reg_cs, self._reg_rope_cache_max)
            else:
                ones_c, zeros_s = reg_cs
            cos2d = torch.cat([ones_c.expand(B, -1, -1, -1), cos2d], dim=2)
            sin2d = torch.cat([zeros_s.expand(B, -1, -1, -1), sin2d], dim=2)

        enc_attn_mask: Optional[torch.Tensor] = None
        enc_valid_mask = router_info.get("enc_valid_mask")
        if enc_valid_mask is not None and not bool(enc_valid_mask.all().item()):
            if n_reg > 0:
                reg_valid = torch.ones((enc_valid_mask.shape[0], n_reg), device=enc_valid_mask.device, dtype=torch.bool)
                full_valid = torch.cat([reg_valid, enc_valid_mask], dim=1)
            else:
                full_valid = enc_valid_mask
            enc_attn_mask = full_valid[:, None, None, :]

        n_global = len(self.global_layers)
        mid_idx = max(0, (n_global // 2) - 1)
        mem_global_mid = mem_post_merger
        global_ckpt_thr = _get_grad_ckpt_thresholds(mem.device)[0]
        for i, layer in enumerate(self.global_layers):
            if enc_attn_mask is not None:
                mem = layer(mem, cos2d, sin2d, attn_mask=enc_attn_mask)
            elif use_ckpt and (mem.shape[0] * (mem.shape[1] - n_reg) > global_ckpt_thr):
                mem = _ckpt_call(layer, layer, mem, cos2d, sin2d)
            else:
                mem = layer(mem, cos2d, sin2d)
            if i == mid_idx:
                mem_global_mid = mem[:, n_reg:, :] if n_reg > 0 else mem

        if n_reg > 0:
            mem = mem[:, n_reg:, :]
        mem_final = self.enc_norm(mem) + pos2d
        mem_levels = (mem_post_merger, mem_global_mid, mem_final)
        return mem_levels, router_info


# ---------------------------------------------------------------------------
# 3. Training-Only Zero-Inference-Cost Layout Auxiliary Heads
# ---------------------------------------------------------------------------

class SysYHead(nn.Module):
    """Predicts normalized ``y_center in [0, 1]`` on ``<sys>`` decoder hidden states."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        mid = max(64, d_model // 2)
        self.net = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(mid, 1, bias=True),
        )

    def forward(self, dec_hidden: torch.Tensor) -> torch.Tensor:
        """Args: ``(B, T, D)`` -> returns ``(B, T)`` in ``[0, 1]``."""
        return torch.sigmoid(self.net(dec_hidden).squeeze(-1))


class SysCountHead(nn.Module):
    """Predicts system count ``N_sys >= 0`` from pooled encoder memory."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        mid = max(64, d_model // 2)
        self.net = nn.Sequential(
            RMSNorm(d_model * 2),
            nn.Linear(d_model * 2, mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(mid, 1, bias=True),
        )

    def forward(
        self,
        memory: torch.Tensor,
        routed_coords: Optional[torch.Tensor] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Args: ``(B, L, D)`` -> returns ``(B,)`` positive predicted system count."""
        mean_pool = memory.mean(dim=1)
        max_pool = memory.amax(dim=1)
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return F.softplus(self.net(pooled).squeeze(-1))


class VerticalConvSysCountHead(nn.Module):
    """EXP-V3-04: 1D vertical Conv1d + attention system-count head over row-pooled encoder features."""

    def __init__(self, d_model: int, n_bins: int = 32) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_bins = int(n_bins)
        mid = max(64, min(256, d_model // 2))
        self.in_norm = RMSNorm(d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, mid, kernel_size=5, padding=2, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv1d(mid, mid, kernel_size=5, padding=4, dilation=2, bias=False),
            nn.SiLU(inplace=True),
        )
        self.attn_score = nn.Linear(mid, 1, bias=True)
        self.out_proj = nn.Linear(mid, 1, bias=True)

    def forward(
        self,
        memory: torch.Tensor,
        routed_coords: Optional[torch.Tensor] = None,
        grid_hw: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Row-pools ``memory (B, L, D)`` into a 1D vertical profile -> ``(B,)`` predicted ``N_sys``."""
        B, L, D = memory.shape
        x = self.in_norm(memory)
        n_bins = self.n_bins
        if routed_coords is not None and grid_hw is not None and int(grid_hw[0]) > 0:
            h_g = max(1, int(grid_hw[0]))
            y_norm = (routed_coords[:, :L, 0].to(torch.float32) / float(max(1, h_g - 1))).clamp(0.0, 1.0)
            bin_idx = (y_norm * float(n_bins - 1)).round().to(torch.long).clamp(0, n_bins - 1)
            row_sum = x.new_zeros((B, n_bins, D))
            row_cnt = x.new_zeros((B, n_bins, 1))
            row_sum.scatter_add_(1, bin_idx.unsqueeze(-1).expand(B, L, D), x)
            row_cnt.scatter_add_(1, bin_idx.unsqueeze(-1), torch.ones((B, L, 1), device=x.device, dtype=x.dtype))
            profile = row_sum / row_cnt.clamp(min=1.0)
        else:
            # Fallback: uniform 1D adaptive pool along token sequence
            profile = F.adaptive_avg_pool1d(x.transpose(1, 2), n_bins).transpose(1, 2)
        h = self.conv(profile.transpose(1, 2)).transpose(1, 2)  # (B, n_bins, mid)
        w = torch.softmax(self.attn_score(h), dim=1)  # (B, n_bins, 1)
        pooled = (h * w).sum(dim=1)  # (B, mid)
        return F.softplus(self.out_proj(pooled).squeeze(-1))


class SysStaffBarHead(nn.Module):
    """EXP-V3-04: Training-only aux head on ``<sys>`` hidden states predicting ``(n_staves, n_bars)``.

    Zero inference cost: skipped at eval/cache and stripped cleanly by ``strip_aux_heads()``.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        mid = max(64, d_model // 2)
        self.net = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(mid, 2, bias=True),
        )

    def forward(self, dec_hidden: torch.Tensor) -> torch.Tensor:
        """Args: ``(B, T, D)`` -> returns ``(B, T, 2)`` positive ``(n_staves, n_bars)``."""
        return F.softplus(self.net(dec_hidden))


class StaffSegHead(nn.Module):
    """Predicts dense staff-line / ink band mask logits from high-res ``P2 (/4)`` + ``P3 (/8)``."""

    def __init__(self, p2_ch: int, p3_ch: int, mid_ch: int = 96) -> None:
        super().__init__()
        g = _group_count(mid_ch, 8)
        self.p2_proj = nn.Conv2d(p2_ch, mid_ch // 2, kernel_size=1, bias=False)
        self.p3_proj = nn.Conv2d(p3_ch, mid_ch // 2, kernel_size=1, bias=False)
        self.head = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            GroupNorm(g, mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, 1, kernel_size=1, bias=True),
        )

    def forward(self, p2: torch.Tensor, p3: torch.Tensor) -> torch.Tensor:
        """Returns ``(B, 1, H/4, W/4)`` raw segmentation logits."""
        p3_up = F.interpolate(self.p3_proj(p3), size=p2.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([self.p2_proj(p2), p3_up], dim=1)
        return self.head(fused)


class StaffGeometryField(nn.Module):
    """EXP-V3-03: Inference-active ``~0.33M`` 4-channel staff geometry field on ``P2 (/4) + P3 (/8)``.

    Predicts ``(staff_logit, sin_phase, cos_phase, log_sp)`` at ``H/4 x W/4``.
    Preserved across ``strip_aux_heads()`` when ``cfg.staff_geometry_field=True``.
    """

    def __init__(self, p2_ch: int, p3_ch: int, mid_ch: int = 128) -> None:
        super().__init__()
        g = _group_count(mid_ch, 8)
        self.p2_proj = nn.Conv2d(p2_ch, mid_ch // 2, kernel_size=1, bias=False)
        self.p3_proj = nn.Conv2d(p3_ch, mid_ch // 2, kernel_size=1, bias=False)
        self.block1 = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            GroupNorm(g, mid_ch),
            nn.SiLU(inplace=True),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            GroupNorm(g, mid_ch),
            nn.SiLU(inplace=True),
        )
        self.out_conv = nn.Conv2d(mid_ch, 4, kernel_size=1, bias=True)

    def forward(self, p2: torch.Tensor, p3: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(staff_seg_logits (B, 1, H/4, W/4), geom_4ch (B, 4, H/4, W/4))``."""
        p3_up = F.interpolate(self.p3_proj(p3), size=p2.shape[-2:], mode="bilinear", align_corners=False)
        h = torch.cat([self.p2_proj(p2), p3_up], dim=1)
        h = h + self.block1(h)
        h = h + self.block2(h)
        raw = self.out_conv(h)
        staff_logits = raw[:, 0:1]
        sin_cos = F.normalize(raw[:, 1:3], dim=1, eps=1e-4)
        log_sp = raw[:, 3:4]
        geom_4ch = torch.cat([torch.sigmoid(staff_logits), sin_cos, log_sp], dim=1)
        return staff_logits, geom_4ch


class StrokeHogHead(nn.Module):
    """Training-only MonkeyOCRv2 / MaskFeat Sobel-HOG stroke-gradient aux head on ``P2 (/4)``.

    Zero inference cost: skipped at inference and stripped cleanly by ``strip_aux_heads()``.
    """

    def __init__(self, in_ch: int, n_bins: int = 8, mid_ch: int = 64) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.n_bins = int(n_bins)
        g = _group_count(mid_ch, 8)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            GroupNorm(g, mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, self.n_bins, kernel_size=1, bias=True),
        )

    def forward(self, p2: torch.Tensor) -> torch.Tensor:
        """Returns ``(B, n_bins, H/4, W/4)`` predicted Sobel-HOG orientation histogram."""
        return self.net(p2)


def compute_stroke_hog_target(
    img: torch.Tensor,
    target_hw: Tuple[int, int],
    n_bins: int = 8,
) -> torch.Tensor:
    """Fast pure-PyTorch Sobel-HOG unsigned orientation histogram pooled to ``target_hw``.

    Zero CUDA-CPU syncs; outputs L2-normalized ``(B, n_bins, H_t, W_t)`` float32 targets.
    """
    device = img.device
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
        if img.shape[1] == 3:
            luma_f = img[:, 0:1].to(torch.float32) * 0.299
            luma_f.add_(img[:, 1:2], alpha=0.587).add_(img[:, 2:3], alpha=0.114)
        else:
            luma_f = img.to(torch.float32).mean(dim=1, keepdim=True)

        kxy = _get_sobel_kxy(device)
        gxy = F.conv2d(luma_f, kxy, padding=1)
        gx = gxy[:, 0:1]
        gy = gxy[:, 1:2]
        mag = gx.mul(gx).addcmul_(gy, gy).add_(1e-8).sqrt_()
        bin_f = torch.atan2(gy, gx).remainder_(math.pi).mul_(float(n_bins) / math.pi)
        bin_floor = torch.floor(bin_f)
        bin_lo = bin_floor.to(torch.long) % n_bins
        bin_hi = (bin_lo + 1) % n_bins
        w_hi = bin_f.sub_(bin_floor)
        w_lo = 1.0 - w_hi

        B, _, H, W = luma_f.shape
        h_t, w_t = int(target_hw[0]), int(target_hw[1])
        if H == 4 * h_t and W == 4 * w_t:
            # Direct /4-pooled scatter_add_: 16x less memory than full-res (B, n_bins, H, W)
            v_lo = (mag * w_lo).view(B, h_t, 4, w_t, 4).permute(0, 1, 3, 2, 4).reshape(B, h_t, w_t, 16)
            v_hi = mag.mul_(w_hi).view(B, h_t, 4, w_t, 4).permute(0, 1, 3, 2, 4).reshape(B, h_t, w_t, 16)
            b_lo = bin_lo.view(B, h_t, 4, w_t, 4).permute(0, 1, 3, 2, 4).reshape(B, h_t, w_t, 16)
            b_hi = bin_hi.view(B, h_t, 4, w_t, 4).permute(0, 1, 3, 2, 4).reshape(B, h_t, w_t, 16)
            hog_4d = luma_f.new_zeros((B, h_t, w_t, n_bins), dtype=torch.float32)
            hog_4d.scatter_add_(3, b_lo, v_lo)
            hog_4d.scatter_add_(3, b_hi, v_hi)
            hog_pooled = hog_4d.permute(0, 3, 1, 2).mul_(1.0 / 16.0)
        else:
            hog_full = luma_f.new_zeros((B, n_bins, H, W), dtype=torch.float32)
            if n_bins >= 2:
                hog_full.scatter_(1, bin_lo, mag * w_lo)
                hog_full.scatter_(1, bin_hi, mag.mul_(w_hi))
            else:
                hog_full.scatter_add_(1, bin_lo, mag * w_lo)
                hog_full.scatter_add_(1, bin_hi, mag.mul_(w_hi))
            hog_pooled = F.adaptive_avg_pool2d(hog_full, (h_t, w_t))
        norm = hog_pooled.pow(2).sum(dim=1, keepdim=True).add_(1e-4).sqrt_()
        return hog_pooled.div_(norm)


def compute_stroke_hog_loss(
    pred_hog: torch.Tensor,
    img: torch.Tensor,
) -> torch.Tensor:
    """Smooth-L1 loss between predicted ``StrokeHogHead`` output and Sobel-HOG target (0 syncs)."""
    n_bins = int(pred_hog.shape[1])
    target_hw = (int(pred_hog.shape[2]), int(pred_hog.shape[3]))
    with torch.no_grad():
        target = compute_stroke_hog_target(img, target_hw=target_hw, n_bins=n_bins)
    loss = F.smooth_l1_loss(pred_hog.float(), target.float(), beta=0.1)
    return loss.to(pred_hog.dtype)


def compute_sys_y_loss(
    sys_y_pred: torch.Tensor,
    sys_y_target: torch.Tensor,
    sys_y_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Branchless masked Smooth-L1 loss on ``<sys>`` normalized vertical center predictions.

    Positions with ``sys_y_target < 0`` (or ``sys_y_mask == False``) are ignored
    with zero CUDA-CPU synchronization.
    """
    valid = sys_y_target >= 0.0
    if sys_y_mask is not None:
        valid = valid & sys_y_mask.to(torch.bool)
    valid_f = valid.float()
    tgt = sys_y_target.float().clamp(0.0, 1.0)
    per_elem = F.smooth_l1_loss(sys_y_pred.float(), tgt, beta=0.05, reduction="none")
    loss = (per_elem * valid_f).sum() / valid_f.sum().clamp(min=1.0)
    return loss.to(sys_y_pred.dtype)


def compute_sys_count_loss(
    sys_count_pred: torch.Tensor,
    sys_count_target: torch.Tensor,
    neg_control_weight: float = 4.0,
) -> torch.Tensor:
    """Branchless Smooth-L1 loss on per-page system count ``N_sys`` (ignores ``target < 0``).

    Negative-control pages (``target == 0.0``) have their per-sample loss multiplied by
    ``neg_control_weight`` (default ``4.0``) while positive pages stay at ``1.0``.
    """
    valid = sys_count_target >= 0.0
    valid_f = valid.float()
    is_neg = valid & (sys_count_target == 0.0)
    sample_w = torch.where(is_neg, valid_f * float(neg_control_weight), valid_f)
    tgt = sys_count_target.float().clamp(min=0.0)
    per_elem = F.smooth_l1_loss(sys_count_pred.float(), tgt, beta=0.5, reduction="none")
    loss = (per_elem * sample_w).sum() / valid_f.sum().clamp(min=1.0)
    return loss.to(sys_count_pred.dtype)


_TEXT_BYTE_BASE_LUT_CACHE: Dict[Tuple[torch.device, float], torch.Tensor] = {}
_TEXT_SCAFFOLD_MARKERS: Tuple[Tuple[bytes, bool], ...] = (
    # (ascii_bytes, require_right_delim)
    (b"v=", False),
    (b"lyr-beg", True),
    (b"lyr-mid", True),
    (b"lyr-end", True),
    (b"lyr-ext", True),
    (b"dir", True),
    (b"dyn", True),
    (b"tmp", True),
    (b"txt", True),
)
_TEXT_SCAFFOLD_PAT_CACHE: Dict[Tuple[torch.device, bytes], torch.Tensor] = {}


def _get_text_byte_base_lut(device: torch.device, payload_weight: float) -> torch.Tensor:
    key = (device, float(payload_weight))
    lut = _TEXT_BYTE_BASE_LUT_CACHE.get(key)
    if lut is None:
        w = torch.ones(bekern_full.TEXT_VOCAB_SIZE, dtype=torch.float32)
        pw = float(payload_weight)
        # ASCII letters A-Z (65..90), a-z (97..122), and UTF-8 non-ASCII bytes (128..255)
        w[65:91] = pw
        w[97:123] = pw
        w[128:256] = pw
        # TEXT_BOS_ID (256) and TEXT_EOS_ID (257) stay at 1.0; TEXT_PAD_ID (258) -> 0.0
        if bekern_full.TEXT_PAD_ID < bekern_full.TEXT_VOCAB_SIZE:
            w[bekern_full.TEXT_PAD_ID] = 0.0
        lut = w.to(device=device)
        _TEXT_BYTE_BASE_LUT_CACHE[key] = lut
    return lut


def compute_text_byte_payload_weights(
    targets: torch.Tensor,
    payload_weight: float = 3.0,
) -> torch.Tensor:
    """Vectorized per-byte weights for Layer-3 UTF-8 text CE loss (zero CPU-GPU sync).

    - ``TEXT_PAD_ID`` -> ``0.0``
    - ASCII scaffolding bytes (``@``, digits ``0-9``, spaces, ``=``, ``:``, ``-``, control IDs,
      and scaffolding markers ``v=``, ``lyr-beg``, ``lyr-mid``, ``lyr-end``, ``lyr-ext``,
      ``dir``, ``dyn``, ``tmp``, ``txt``) -> ``1.0``
    - Text payload bytes (ASCII letters and UTF-8 non-ASCII bytes ``>= 0x80``) -> ``payload_weight`` (3.0)
    """
    orig_shape = targets.shape
    tgt = targets.reshape(1, -1) if targets.ndim == 1 else targets.reshape(-1, targets.shape[-1])
    dev = tgt.device
    safe_tgt = tgt.clamp(0, bekern_full.TEXT_VOCAB_SIZE - 1)
    weights = _get_text_byte_base_lut(dev, float(payload_weight))[safe_tgt]

    L = int(tgt.shape[1])
    if L >= 2 and float(payload_weight) != 1.0:
        is_delim = (
            (tgt == ord(" "))
            | (tgt == ord("\t"))
            | (tgt == ord("\n"))
            | (tgt == ord("="))
            | (tgt == ord(":"))
            | (tgt == bekern_full.TEXT_BOS_ID)
            | (tgt == bekern_full.TEXT_EOS_ID)
            | (tgt == bekern_full.TEXT_PAD_ID)
        )
        ones_col = torch.ones((tgt.shape[0], 1), device=dev, dtype=torch.bool)
        is_delim_pad = torch.cat((ones_col, is_delim, ones_col), dim=1)  # (B, L + 2)
        scaff = torch.zeros_like(tgt, dtype=torch.bool)
        for pat_bytes, req_right in _TEXT_SCAFFOLD_MARKERS:
            m = len(pat_bytes)
            if L < m:
                continue
            pkey = (dev, pat_bytes)
            pat_t = _TEXT_SCAFFOLD_PAT_CACHE.get(pkey)
            if pat_t is None:
                pat_t = torch.tensor(list(pat_bytes), device=dev, dtype=tgt.dtype)
                _TEXT_SCAFFOLD_PAT_CACHE[pkey] = pat_t
            windows = tgt.unfold(1, m, 1)  # (B, L - m + 1, m)
            match = (windows == pat_t).all(dim=-1)  # (B, L - m + 1)
            n_win = int(match.shape[1])
            # Left boundary: pos == 0 or preceded by delimiter/control byte
            match = match & is_delim_pad[:, :n_win]
            # Right boundary (for word-bounded markers): pos + m == L or followed by delimiter/control byte
            if req_right:
                match = match & is_delim_pad[:, m + 1 : m + 1 + n_win]
            for off in range(m):
                scaff[:, off : off + n_win] |= match
        weights = weights.masked_fill(scaff & (tgt != bekern_full.TEXT_PAD_ID), 1.0)

    return weights.reshape(orig_shape)


def compute_staff_seg_loss(
    staff_seg_logits: torch.Tensor,
    staff_seg_target: torch.Tensor,
) -> torch.Tensor:
    """BCE-with-logits + soft Dice loss on high-res staff-line / ink band mask."""
    tgt = staff_seg_target.float()
    if tgt.ndim == 3:
        tgt = tgt.unsqueeze(1)
    if tgt.shape[-2:] != staff_seg_logits.shape[-2:]:
        tgt = F.interpolate(tgt, size=staff_seg_logits.shape[-2:], mode="bilinear", align_corners=False)
    tgt = tgt.clamp(0.0, 1.0)
    logits_f = staff_seg_logits.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, tgt)
    probs = torch.sigmoid(logits_f)
    inter = (probs * tgt).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + tgt.sum(dim=(1, 2, 3)) + 1.0
    dice = 1.0 - ((2.0 * inter + 1.0) / denom).mean()
    return (bce + 0.5 * dice).to(staff_seg_logits.dtype)


# ---------------------------------------------------------------------------
# 3b. Iter 15 Modules: FourierCoordMLP, ChainedMTPHead, BD3ReMDMRepairHead
# ---------------------------------------------------------------------------

class FourierCoordMLP(nn.Module):
    """Shared 2D Fourier coordinate encoder: (y_norm, x_norm) -> (2 + 4*n_freqs) -> hidden -> out."""

    def __init__(
        self,
        n_freqs: int = 16,
        hidden_dim: int = 128,
        out_dim: int = 128,
        coord_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_freqs = int(n_freqs)
        self.coord_dropout: float = float(max(0.0, min(1.0, coord_dropout)))
        in_dim = 2 + 4 * self.n_freqs
        freqs = (2.0 ** torch.linspace(0.0, 6.0, self.n_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, out_dim, bias=True)
        self._feat_grid_cache: "OrderedDict[Tuple[int, int, torch.device, torch.dtype], torch.Tensor]" = OrderedDict()
        self._feat_grid_cache_max: int = 32

    def _get_feat_grid(
        self,
        h_p: int,
        w_p: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = (h_p, w_p, device, dtype)
        cached = _lru_get(self._feat_grid_cache, key)
        if cached is not None:
            return cached
        with torch.no_grad():
            ys = torch.arange(h_p, device=device, dtype=torch.float32) / float(max(1, h_p - 1))
            xs = torch.arange(w_p, device=device, dtype=torch.float32) / float(max(1, w_p - 1))
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            y_all = torch.cat([gy.reshape(-1), torch.tensor([0.5], device=device, dtype=torch.float32)], dim=0)
            x_all = torch.cat([gx.reshape(-1), torch.tensor([0.5], device=device, dtype=torch.float32)], dim=0)
            f = self.freqs if self.freqs.device == device else self.freqs.to(device)
            fy = y_all.unsqueeze(-1) * f
            fx = x_all.unsqueeze(-1) * f
            feat_ext = torch.cat(
                [y_all.unsqueeze(-1), x_all.unsqueeze(-1), fy.sin(), fy.cos(), fx.sin(), fx.cos()],
                dim=-1,
            ).to(dtype)
            if not torch.is_inference_mode_enabled():
                _lru_put(self._feat_grid_cache, key, feat_ext, self._feat_grid_cache_max)
            return feat_ext

    def forward(
        self,
        kept_idx: torch.Tensor,
        grid_hw: Tuple[int, int],
        n_bg_summary: int,
        dtype: torch.dtype,
        is_full_grid: bool = False,
        kept_idx_ext: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        y_range_norm: Optional[torch.Tensor] = None,
        coord_jitter: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Return shared spatial coordinate features ``(B, Lk, out_dim)``."""
        h_p, w_p = int(grid_hw[0]), int(grid_hw[1])
        device = kept_idx.device
        B = kept_idx.shape[0]
        if (y_range_norm is not None or coord_jitter is not None) and coords is not None:
            y_all = coords[..., 0].to(torch.float32) / float(max(1, h_p - 1))
            x_all = coords[..., 1].to(torch.float32) / float(max(1, w_p - 1))
            if y_range_norm is not None:
                yr = y_range_norm.to(device=device, dtype=torch.float32)
                if yr.ndim == 1:
                    y0, y1 = yr[0], yr[1]
                else:
                    y0 = yr[:, 0].view((-1,) + (1,) * (y_all.ndim - 1))
                    y1 = yr[:, 1].view((-1,) + (1,) * (y_all.ndim - 1))
                y_all = y0 + y_all * (y1 - y0)
            if coord_jitter is not None:
                scale_y, scale_x, shift_y, shift_x = coord_jitter
                y_all = y_all * scale_y + shift_y
                x_all = x_all * scale_x + shift_x
            f = self.freqs if self.freqs.device == device else self.freqs.to(device)
            fy = y_all.unsqueeze(-1) * f
            fx = x_all.unsqueeze(-1) * f
            feats = torch.cat(
                [y_all.unsqueeze(-1), x_all.unsqueeze(-1), fy.sin(), fy.cos(), fx.sin(), fx.cos()],
                dim=-1,
            ).to(dtype)
            out = self.fc2(F.silu(self.fc1(feats)))
            if self.training and self.coord_dropout > 0.0:
                out = F.dropout(out, p=self.coord_dropout, training=True)
            return out

        feat_ext = self._get_feat_grid(h_p, w_p, device, dtype)

        if is_full_grid and n_bg_summary == 0:
            feats = feat_ext[: h_p * w_p].unsqueeze(0).expand(B, -1, -1)
        else:
            if kept_idx_ext is None:
                if n_bg_summary > 0:
                    bg_idx = torch.full(
                        (B, n_bg_summary), h_p * w_p, device=device, dtype=kept_idx.dtype
                    )
                    kept_idx_ext = torch.cat([kept_idx, bg_idx], dim=1)
                else:
                    kept_idx_ext = kept_idx
            feats = F.embedding(kept_idx_ext, feat_ext)
        out = self.fc2(F.silu(self.fc1(feats)))
        if self.training and self.coord_dropout > 0.0:
            out = F.dropout(out, p=self.coord_dropout, training=True)
        return out


class ChainedMTPHead(nn.Module):
    """DeepSeek-V3 sequential Chained MTP projection:
    ``h_k = h_{k-1} + SiLU(W_k([RMSNorm(h_{k-1}); RMSNorm(tok_emb(y_{t+k}))]))``.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm_h = RMSNorm(d_model)
        self.norm_e = RMSNorm(d_model)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)

    def forward(self, h_prev: torch.Tensor, next_tok_emb: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([self.norm_h(h_prev), self.norm_e(next_tok_emb)], dim=-1)
        return h_prev + F.silu(self.proj(fused))


_TEXT_AUX_PREFIXES: Tuple[str, ...] = (
    "dyn-",
    "hairpin-",
    "art-",
    "clef-",
    "time-",
    "key",
    "ottava-",
    "volta-",
)


_TEXT_AUX_LUT_CACHE: Dict[Tuple[int, int, torch.device], torch.Tensor] = {}


def _get_text_aux_lut(vocab_size: int, text_vocab_size: int, device: torch.device) -> torch.Tensor:
    key = (int(vocab_size), int(text_vocab_size), device)
    lut = _TEXT_AUX_LUT_CACHE.get(key)
    if lut is not None:
        return lut
    other_id = max(0, int(text_vocab_size) - 1)
    lut = torch.full((int(vocab_size),), other_id, dtype=torch.long)
    if other_id > 0:
        idx = 0
        for tid in sorted(UNI_ID_TO_TOKEN.keys()):
            tok = UNI_ID_TO_TOKEN[tid]
            if 0 <= tid < int(vocab_size) and any(tok.startswith(p) for p in _TEXT_AUX_PREFIXES):
                lut[tid] = min(other_id - 1, idx)
                idx += 1
    lut = lut.to(device)
    _TEXT_AUX_LUT_CACHE[key] = lut
    return lut


def build_text_aux_targets(
    targets: torch.Tensor,
    vocab_size: int,
    pad_id: int = PAD_ID,
    text_vocab_size: int = 129,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map structural/expressive text-like tokens into ``0..text_vocab_size-2`` and others to ``text_vocab_size-1``."""
    device = targets.device
    other_id = max(0, int(text_vocab_size) - 1)
    lut = _get_text_aux_lut(int(vocab_size), int(text_vocab_size), device)
    safe_t = targets.clamp(0, vocab_size - 1)
    text_tgt = lut[safe_t]
    valid = targets != pad_id
    text_tgt = torch.where(valid, text_tgt, torch.full_like(text_tgt, -100))
    is_text = (text_tgt >= 0) & (text_tgt < other_id)
    return text_tgt, is_text


class _BD3RepairLayer(nn.Module):
    """Lightweight bidirectional intra-cell self-attn + visual cross-attn + SwiGLU."""

    def __init__(self, d_rep: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_rep = int(d_rep)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_rep // self.n_heads

        self.norm1 = RMSNorm(d_rep)
        self.qkv_proj = nn.Linear(d_rep, 3 * d_rep, bias=False)
        self.sa_o_proj = nn.Linear(d_rep, d_rep, bias=False)
        self.sa_q_norm = RMSNorm(self.head_dim)
        self.sa_k_norm = RMSNorm(self.head_dim)

        self.norm2 = RMSNorm(d_rep)
        self.ca_q_proj = nn.Linear(d_rep, d_rep, bias=False)
        self.ca_kv_proj = nn.Linear(d_rep, 2 * d_rep, bias=False)
        self.ca_o_proj = nn.Linear(d_rep, d_rep, bias=False)
        self.ca_q_norm = RMSNorm(self.head_dim)
        self.ca_k_norm = RMSNorm(self.head_dim)

        self.norm3 = RMSNorm(d_rep)
        # Residual self.drop already wraps self.ffn(...); pass dropout=0.0 to avoid double-dropout.
        self.ffn = SwiGLU(d_rep, d_ff, dropout=0.0)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mem_rep: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        block_size: int = 32,
        block_attn_mask: Optional[torch.Tensor] = None,
        n_views: int = 1,
    ) -> torch.Tensor:
        BV, T, D = x.shape

        # 1. Bidirectional intra-cell (block-local) self-attention (BD3-LM style)
        h = self.norm1(x)
        pad_t = (block_size - (T % block_size)) % block_size
        h_pad = F.pad(h, (0, 0, 0, pad_t)) if pad_t > 0 else h

        T_pad = h_pad.shape[1]
        n_blk = T_pad // block_size
        h_blk = h_pad.view(BV * n_blk, block_size, D)
        q, k, v = self.qkv_proj(h_blk).chunk(3, dim=-1)
        q = self.sa_q_norm(q.view(BV * n_blk, block_size, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.sa_k_norm(k.view(BV * n_blk, block_size, self.n_heads, self.head_dim)).transpose(1, 2)
        v = v.view(BV * n_blk, block_size, self.n_heads, self.head_dim).transpose(1, 2)

        c_blk = rope_cos[:, :, :block_size, :]
        s_blk = rope_sin[:, :, :block_size, :]
        q, k = apply_rope(q, k, c_blk, s_blk)

        sa_out = _sdpa(q, k, v, attn_mask=block_attn_mask, is_causal=False, enable_gqa=False)
        sa_out = sa_out.transpose(1, 2).reshape(BV, T_pad, D)[:, :T, :]
        x = x + self.drop(self.sa_o_proj(sa_out))

        # 2. Visual cross-attention to projected encoder memory (shared ca_kv across n_views)
        h2 = self.norm2(x)
        B_mem, Lk, _ = mem_rep.shape
        cq = self.ca_q_norm(self.ca_q_proj(h2).view(BV, T, self.n_heads, self.head_dim)).transpose(1, 2)
        ck, cv = self.ca_kv_proj(mem_rep).chunk(2, dim=-1)
        ck = self.ca_k_norm(ck.view(B_mem, Lk, self.n_heads, self.head_dim)).transpose(1, 2)
        cv = cv.view(B_mem, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        if n_views > 1 and BV == n_views * B_mem:
            cq_b = (
                cq.view(n_views, B_mem, self.n_heads, T, self.head_dim)
                .permute(1, 2, 0, 3, 4)
                .reshape(B_mem, self.n_heads, n_views * T, self.head_dim)
            )
            ca_out_b = _sdpa(cq_b, ck, cv, attn_mask=None, is_causal=False, enable_gqa=False)
            ca_out = (
                ca_out_b.view(B_mem, self.n_heads, n_views, T, self.head_dim)
                .permute(2, 0, 3, 1, 4)
                .reshape(BV, T, D)
            )
        else:
            ca_out = _sdpa(cq, ck, cv, attn_mask=None, is_causal=False, enable_gqa=False)
            ca_out = ca_out.transpose(1, 2).reshape(BV, T, D)
        x = x + self.drop(self.ca_o_proj(ca_out))

        # 3. SwiGLU FFN
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x


class BD3ReMDMRepairHead(nn.Module):
    """Lightweight 2-layer bidirectional intra-cell masked-diffusion / remasking repair head.

    Shares ``model.tok_emb`` and ``model.lm_head`` (zero extra vocab table params).
    """

    def __init__(
        self,
        d_model: int,
        d_rep: int = 256,
        n_heads: int = 4,
        d_ff: int = 512,
        n_layers: int = 2,
        block_size: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_rep = int(d_rep)
        self.block_size = int(block_size)
        head_dim = self.d_rep // int(n_heads)

        self.in_proj = nn.Linear(self.d_model, self.d_rep, bias=False)
        self.mem_proj = nn.Linear(self.d_model, self.d_rep, bias=False)
        self.mask_emb = nn.Parameter(torch.randn(1, 1, self.d_rep) * 0.02)
        self.rope1d = _CachedRoPE1D(head_dim=head_dim, base=10000.0)
        self.layers = nn.ModuleList([
            _BD3RepairLayer(self.d_rep, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.out_norm = RMSNorm(self.d_rep)
        self.out_proj = nn.Linear(self.d_rep, self.d_model, bias=False)

    def forward(
        self,
        tok_embeds: torch.Tensor,
        mask_flags: torch.Tensor,
        mem_final: torch.Tensor,
        lm_head: nn.Linear,
        key_valid_mask: Optional[torch.Tensor] = None,
        n_views: int = 1,
    ) -> torch.Tensor:
        compute_dtype = _active_compute_dtype(tok_embeds)
        x = self.in_proj(tok_embeds.to(compute_dtype))
        m_emb = self.mask_emb.to(dtype=x.dtype).expand_as(x)
        x = torch.where(mask_flags.unsqueeze(-1), m_emb, x)

        mem_rep = self.mem_proj(mem_final.to(compute_dtype))
        BV, T, _ = x.shape
        cos1d, sin1d = self.rope1d(self.block_size, device=x.device, dtype=x.dtype)
        cos1d = cos1d[:, :, : self.block_size, :]
        sin1d = sin1d[:, :, : self.block_size, :]

        pad_t = (self.block_size - (T % self.block_size)) % self.block_size
        block_attn_mask: Optional[torch.Tensor] = None
        if key_valid_mask is not None or pad_t > 0:
            if key_valid_mask is None:
                kv_mask = torch.ones((BV, T), device=x.device, dtype=torch.bool)
            else:
                kv_mask = key_valid_mask.to(device=x.device, dtype=torch.bool)
                if n_views > 1 and kv_mask.shape[0] * n_views == BV:
                    kv_mask = kv_mask.unsqueeze(0).expand(n_views, -1, -1).reshape(BV, T)
            if pad_t > 0:
                kv_mask = F.pad(kv_mask, (0, pad_t), value=False)
            n_blk = (T + pad_t) // self.block_size
            kv_blk = kv_mask.reshape(BV * n_blk, self.block_size)
            all_false = ~kv_blk.any(dim=1, keepdim=True)
            first_slot = torch.zeros((1, self.block_size), device=x.device, dtype=torch.bool)
            first_slot[:, 0] = True
            kv_blk = kv_blk | (all_false & first_slot)
            block_attn_mask = kv_blk.reshape(BV * n_blk, 1, 1, self.block_size)

        for layer in self.layers:
            x = layer(
                x,
                mem_rep,
                cos1d,
                sin1d,
                block_size=self.block_size,
                block_attn_mask=block_attn_mask,
                n_views=n_views,
            )

        h_out = self.out_proj(self.out_norm(x))
        return lm_head(h_out)


def sample_bd3_complementary_views(
    tgt_y: torch.Tensor,
    vocab_size: int,
    pad_id: int = PAD_ID,
    bos_id: int = BOS_ID,
    eos_id: int = EOS_ID,
    n_views: int = 2,
    music_vocab_end: Optional[int] = None,
    bekern_full_mode: bool = False,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build complementary masked/corrupted views (15-40% mask + 10% single-token corruption).

    When ``bekern_full_mode=True`` (Mitigation #7), ``valid`` is strictly intersected
    with ``bekern_full.compute_is_music_body_mask(tgt_y)`` so ``<bos>``, ``<schema:*>``,
    ``<sys>``, and Layer 3 text spans are never masked or corrupted by BD3-LM.
    """
    valid = (tgt_y != pad_id) & (tgt_y != bos_id) & (tgt_y != eos_id)
    if bekern_full_mode:
        body_mask = bekern_full.compute_is_music_body_mask(tgt_y).to(device=tgt_y.device, dtype=torch.bool)
        valid = valid & body_mask
    p_mask = 0.15 + 0.25 * float(torch.rand(()))
    u = torch.rand(tgt_y.shape, device=tgt_y.device)
    hi_vocab = (
        max(1, min(int(vocab_size), int(music_vocab_end)))
        if music_vocab_end is not None
        else max(1, int(vocab_size))
    )
    lo_vocab = 0

    n_v = max(1, int(n_views))
    masks: List[torch.Tensor] = [(u < p_mask) & valid]
    if n_v >= 2:
        masks.append(((1.0 - u) < p_mask) & valid)
    for _ in range(2, n_v):
        masks.append((torch.rand(tgt_y.shape, device=tgt_y.device) < p_mask) & valid)

    views: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    valid_body_pool: Optional[torch.Tensor] = (
        _get_valid_music_body_pool(tgt_y.device, tgt_y.dtype) if bekern_full_mode else None
    )
    for m in masks:
        corrupt_unmasked = (torch.rand(tgt_y.shape, device=tgt_y.device) < 0.10) & valid & (~m)
        if valid_body_pool is not None and valid_body_pool.numel() > 0:
            rand_idx = torch.randint(0, int(valid_body_pool.numel()), tgt_y.shape, device=tgt_y.device)
            rand_toks = valid_body_pool[rand_idx]
        else:
            rand_toks = torch.randint(lo_vocab, hi_vocab, tgt_y.shape, device=tgt_y.device, dtype=tgt_y.dtype)
        corrupt_ids = torch.where(corrupt_unmasked, rand_toks, tgt_y)
        supervise = m | corrupt_unmasked
        has_sup = supervise.any()
        supervise = torch.where(has_sup, supervise, valid)
        m = torch.where(has_sup, m, valid)
        views.append((corrupt_ids, m, supervise))
    return views


def compute_bd3_repair_loss(
    model: "UniOMRv2Net",
    mem_final: torch.Tensor,
    tgt_y: torch.Tensor,
    n_views: int = 2,
    is_v1_schema: Optional[torch.Tensor] = None,
    v2a_token_ids: Optional[Sequence[int]] = None,
    has_v1_schema: Optional[bool] = None,
    layer_masks: Optional[torch.Tensor] = None,
    layer_target_mask: Optional[torch.Tensor] = None,
    layer_suppress_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Complementary masked-diffusion + single-token corruption repair loss (vectorized across views)."""
    bd3_head = getattr(model, "bd3_repair_head", None)
    if bd3_head is None:
        return mem_final.new_zeros(())
    pad_id = model.cfg.resolved_pad_id()
    bos_id = model.cfg.resolved_bos_id()
    eos_id = model.cfg.resolved_eos_id()
    V = int(model.cfg.vocab_size)
    views = sample_bd3_complementary_views(
        tgt_y,
        vocab_size=V,
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        n_views=n_views,
        music_vocab_end=model.cfg.resolved_music_vocab_end(),
        bekern_full_mode=bool(getattr(model.cfg, "bekern_full", False)),
    )
    if layer_masks is not None and (layer_target_mask is None or layer_suppress_mask is None):
        layer_target_mask, layer_suppress_mask = bekern_full.build_layer_ce_masks(
            tgt_y, layer_masks, vocab_size=V
        )
    v1_v2a_mask: Optional[torch.Tensor] = None
    if (
        layer_suppress_mask is None
        and is_v1_schema is not None
        and v2a_token_ids is not None
        and (has_v1_schema is not False)
    ):
        v2a_idx = (
            v2a_token_ids.to(device=tgt_y.device, dtype=torch.long)
            if isinstance(v2a_token_ids, torch.Tensor)
            else torch.as_tensor(list(v2a_token_ids), device=tgt_y.device, dtype=torch.long)
        )
        if v2a_idx.numel() > 0:
            is_v1_bool = is_v1_schema.to(device=tgt_y.device, dtype=torch.bool)
            v2a_col_mask = torch.zeros(V, device=tgt_y.device, dtype=torch.bool)
            v2a_col_mask[v2a_idx] = True
            v1_v2a_mask = is_v1_bool[:, None, None] & v2a_col_mask[None, None, :]

    n_v = len(views)
    B, T = tgt_y.shape
    corrupt_all = torch.cat([v[0] for v in views], dim=0)
    mask_all = torch.cat([v[1] for v in views], dim=0)
    sup_all = torch.stack([v[2] for v in views], dim=0)  # (n_v, B, T)
    key_valid_mask = tgt_y != pad_id

    tok_emb_all = model.tok_emb(corrupt_all)
    logits_all = bd3_head(
        tok_emb_all,
        mask_all,
        mem_final,
        model.lm_head,
        key_valid_mask=key_valid_mask,
        n_views=n_v,
    )
    logits_v = logits_all.view(n_v, B, T, V)

    eff_sup = sup_all & layer_target_mask.unsqueeze(0) if layer_target_mask is not None else sup_all
    safe_targets = tgt_y.clamp(0, V - 1).unsqueeze(0).expand(n_v, -1, -1)
    masked_targets = torch.where(
        eff_sup,
        safe_targets,
        torch.full_like(safe_targets, -100),
    )
    if layer_suppress_mask is not None:
        masked_cols = layer_suppress_mask.unsqueeze(0).unsqueeze(2)
    elif v1_v2a_mask is not None:
        masked_cols = v1_v2a_mask.unsqueeze(0)
    else:
        masked_cols = torch.zeros((1, 1, 1, V), device=logits_v.device, dtype=torch.bool)

    loss = _active_class_label_smoothed_ce(
        logits_v,
        masked_targets,
        masked_cols,
        label_smoothing=0.0,
        pad_id=-100,
        reduce_per_head=True,
    )
    return loss.to(mem_final.dtype)


# ---------------------------------------------------------------------------
# 4. Grouped-Query Attention (GQA) Decoder (8 Q-heads / 2 KV-heads -> 4x smaller KV cache)
# ---------------------------------------------------------------------------

def _diff_lambda_init(layer_idx: int) -> float:
    return 0.8 - 0.6 * math.exp(-0.3 * float(layer_idx))


class StaticSelfKVCache:
    """Pre-allocated in-place self-attention KV buffer for zero-cat, O(1)-truncate decoding.

    Holds contiguous ``(B, n_kv_heads, capacity, head_dim)`` buffers ``k_buf`` and ``v_buf``
    plus a mutable integer ``seq_len``. Appending ``T_new`` tokens writes in-place into
    ``[:, :, seq_len : seq_len + T_new, :]`` and returns zero-copy slice views
    ``(k_buf[:, :, :new_len, :], v_buf[:, :, :new_len, :])`` for SDPA.
    """

    __slots__ = ("k_buf", "v_buf", "seq_len")

    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int,
        capacity: int,
        head_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        cap = max(1, int(capacity))
        self.k_buf = torch.empty((int(batch_size), int(n_kv_heads), cap, int(head_dim)), device=device, dtype=dtype)
        self.v_buf = torch.empty((int(batch_size), int(n_kv_heads), cap, int(head_dim)), device=device, dtype=dtype)
        self.seq_len: int = 0

    @property
    def capacity(self) -> int:
        return int(self.k_buf.shape[2])

    @property
    def batch_size(self) -> int:
        return int(self.k_buf.shape[0])

    def _ensure_capacity(self, needed: int) -> None:
        cap = int(self.k_buf.shape[2])
        if needed <= cap:
            return
        new_cap = max(cap * 2, needed + 64)
        new_k = torch.empty(
            (self.k_buf.shape[0], self.k_buf.shape[1], new_cap, self.k_buf.shape[3]),
            device=self.k_buf.device,
            dtype=self.k_buf.dtype,
        )
        new_v = torch.empty_like(new_k)
        if self.seq_len > 0:
            new_k[:, :, : self.seq_len, :].copy_(self.k_buf[:, :, : self.seq_len, :])
            new_v[:, :, : self.seq_len, :].copy_(self.v_buf[:, :, : self.seq_len, :])
        self.k_buf = new_k
        self.v_buf = new_v

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Write ``(B, n_kv_heads, T_new, head_dim)`` in-place and return zero-copy prefix views."""
        if self.seq_len == 0 and k_new.dtype != self.k_buf.dtype:
            self.k_buf = torch.empty(self.k_buf.shape, device=k_new.device, dtype=k_new.dtype)
            self.v_buf = torch.empty(self.v_buf.shape, device=v_new.device, dtype=v_new.dtype)
        t_new = int(k_new.shape[2])
        end = self.seq_len + t_new
        self._ensure_capacity(end)
        self.k_buf[:, :, self.seq_len : end, :].copy_(k_new)
        self.v_buf[:, :, self.seq_len : end, :].copy_(v_new)
        self.seq_len = end
        return self.k_buf[:, :, :end, :], self.v_buf[:, :, :end, :]

    def view(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return zero-copy ``(k, v)`` views of the active ``[:seq_len]`` prefix."""
        return self.k_buf[:, :, : self.seq_len, :], self.v_buf[:, :, : self.seq_len, :]

    def truncate(self, new_len: int) -> None:
        """O(1) zero-copy truncation: simply rewind ``seq_len``."""
        new_l = int(new_len)
        if new_l < 0 or new_l > self.seq_len:
            raise ValueError(f"Invalid StaticSelfKVCache truncate: new_len={new_l}, seq_len={self.seq_len}")
        self.seq_len = new_l


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention for decoder self-attention & cross-attention.

    Supports legacy stock GQA (default, zero extra params/buffers) as well as
    Iter 15 native upgrades with zero wrapper indirection:
      - ``owns_kv=False`` (YOCO / CLA consumer reusing shared K/V bank)
      - ``use_v_res=True`` (ResFormer value residual on KV producers)
      - ``use_diff_attn=True`` (Differential Attention, Ye et al. 2024)
      - ``use_coordkey=True`` (Decoupled 2D Fourier spatial Q/K subspace;
        combines with ``use_diff_attn`` via Split-Spatial Geometry ``32+8=40``)
      - ``use_mode_gate=True`` (Modality-Gated FiLM + low-rank Q modulation)
      - ``use_head_temp=True`` (QuantVLA per-head temperature buffer ``(1, H, 1, 1)``)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        use_native_gqa: bool = True,
        use_rope: bool = True,
        *,
        owns_kv: bool = True,
        use_v_res: bool = False,
        v_res_init: float = -2.0,
        use_diff_attn: bool = False,
        layer_idx: int = 0,
        use_coordkey: bool = False,
        coord_in_dim: int = 128,
        coord_dim: int = 16,
        learnable_coordkey_scale: bool = False,
        use_mode_gate: bool = False,
        mode_gate_rank: int = 32,
        use_head_temp: bool = False,
        attn_dropout: float = 0.0,
        v_res_scale: float = 1.0,
        use_query_spatial_bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = n_kv_heads * self.head_dim
        self.use_native_gqa = bool(use_native_gqa)
        self.use_rope = bool(use_rope)
        self.owns_kv = bool(owns_kv)
        self.use_v_res = bool(use_v_res and owns_kv)
        self.v_res_scale: float = float(v_res_scale)
        self.attn_dropout: float = float(max(0.0, min(1.0, attn_dropout)))
        self.use_diff_attn = bool(use_diff_attn)
        self.layer_idx = int(layer_idx)
        self.use_coordkey = bool(use_coordkey)
        self.coord_dim = int(coord_dim) if self.use_coordkey else 0
        self.use_mode_gate = bool(use_mode_gate)
        self.use_head_temp = bool(use_head_temp)

        if self.use_diff_attn:
            if self.head_dim % 2 != 0:
                raise ValueError(f"head_dim ({self.head_dim}) must be even for DiffAttention")
            self.half_dim = self.head_dim // 2
            self.lambda_init = float(_diff_lambda_init(self.layer_idx))
            if self.use_coordkey and (self.coord_dim % 2 != 0):
                raise ValueError(f"coord_dim ({self.coord_dim}) must be even for Diff+CoordKey")
            self.half_coord_dim = self.coord_dim // 2 if self.use_coordkey else 0
        else:
            self.half_dim = 0
            self.lambda_init = 0.0
            self.half_coord_dim = 0

        # Core projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        if self.owns_kv:
            self.k_proj: Optional[nn.Linear] = nn.Linear(d_model, self.kv_dim, bias=False)
            self.v_proj: Optional[nn.Linear] = nn.Linear(d_model, self.kv_dim, bias=False)
        else:
            self.k_proj = None
            self.v_proj = None
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Q/K content norms (legacy path creates exact q_norm/k_norm)
        if self.use_diff_attn:
            self.q_norm: Optional[RMSNorm] = None
            self.k_norm: Optional[RMSNorm] = None
            self.q1_norm: Optional[RMSNorm] = RMSNorm(self.half_dim)
            self.q2_norm: Optional[RMSNorm] = RMSNorm(self.half_dim)
            if self.owns_kv:
                self.k1_norm: Optional[RMSNorm] = RMSNorm(self.half_dim)
                self.k2_norm: Optional[RMSNorm] = RMSNorm(self.half_dim)
            else:
                self.k1_norm = None
                self.k2_norm = None
            self.lambda_q1 = nn.Parameter(torch.zeros(self.half_dim, dtype=torch.float32).normal_(mean=0.0, std=0.1))
            self.lambda_k1 = nn.Parameter(torch.zeros(self.half_dim, dtype=torch.float32).normal_(mean=0.0, std=0.1))
            self.lambda_q2 = nn.Parameter(torch.zeros(self.half_dim, dtype=torch.float32).normal_(mean=0.0, std=0.1))
            self.lambda_k2 = nn.Parameter(torch.zeros(self.half_dim, dtype=torch.float32).normal_(mean=0.0, std=0.1))
            self.subln: Optional[RMSNorm] = RMSNorm(self.head_dim)
        else:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim) if self.owns_kv else None

        # ResFormer value residual
        if self.use_v_res:
            self.v_res_alpha: Optional[nn.Parameter] = nn.Parameter(
                torch.full((1, n_kv_heads, 1, 1), float(v_res_init))
            )
        else:
            self.v_res_alpha = None

        # CoordKey-CA spatial projections & norms
        if self.use_coordkey:
            self.q_coord_proj: Optional[nn.Linear] = nn.Linear(d_model, n_heads * self.coord_dim, bias=False)
            self.k_coord_proj: Optional[nn.Linear] = (
                nn.Linear(coord_in_dim, n_kv_heads * self.coord_dim, bias=False) if self.owns_kv else None
            )
            if self.use_diff_attn:
                self.q_s1_norm: Optional[RMSNorm] = RMSNorm(self.half_coord_dim)
                self.q_s2_norm: Optional[RMSNorm] = RMSNorm(self.half_coord_dim)
                if self.owns_kv:
                    self.k_s1_norm: Optional[RMSNorm] = RMSNorm(self.half_coord_dim)
                    self.k_s2_norm: Optional[RMSNorm] = RMSNorm(self.half_coord_dim)
                else:
                    self.k_s1_norm = None
                    self.k_s2_norm = None
            else:
                self.q_coord_norm: Optional[RMSNorm] = RMSNorm(self.coord_dim)
                self.k_coord_norm: Optional[RMSNorm] = RMSNorm(self.coord_dim) if self.owns_kv else None
            # EXP-DIFF-02: Per-layer learnable spatial CoordKey scale (default None -> 0 legacy params)
            self.learnable_coordkey_scale: bool = bool(learnable_coordkey_scale)
            if self.learnable_coordkey_scale:
                self.coordkey_log_scale: Optional[nn.Parameter] = nn.Parameter(torch.zeros((), dtype=torch.float32))
            else:
                self.coordkey_log_scale = None
        else:
            self.learnable_coordkey_scale = False
            self.coordkey_log_scale = None

        # ModeGate (FiLM + low-rank Q modulation BEFORE q_proj and q_coord_proj)
        if self.use_mode_gate:
            self.mode_gate = nn.Linear(d_model, 1, bias=True)
            nn.init.zeros_(self.mode_gate.weight)
            nn.init.constant_(self.mode_gate.bias, -2.0)
            self.film_gamma = nn.Parameter(torch.zeros(1, 1, d_model))
            self.film_beta = nn.Parameter(torch.zeros(1, 1, d_model))
            self.q_down = nn.Linear(d_model, int(mode_gate_rank), bias=False)
            self.q_up = nn.Linear(int(mode_gate_rank), d_model, bias=False)
            nn.init.zeros_(self.q_up.weight)

        # QuantVLA per-head attention temperature buffer (registered ONLY when enabled)
        if self.use_head_temp:
            self.register_buffer("head_temp", torch.ones(1, n_heads, 1, 1))
        else:
            self.head_temp: Optional[torch.Tensor] = None
        self._ht_ver: Optional[Tuple[int, int]] = None
        self._ht_is_unit: bool = True

        # Iter 37 opt-in QueryBoundedSpatialBias (cross-attention only; 0 legacy params when False)
        self.use_query_spatial_bias: bool = bool(use_query_spatial_bias)
        if self.use_query_spatial_bias:
            from upgear_ribbon_head import QueryBoundedSpatialBias

            self.query_spatial_bias: Optional[QueryBoundedSpatialBias] = QueryBoundedSpatialBias(
                d_model=d_model, n_heads=n_heads, floor_weight=0.70
            )
        else:
            self.query_spatial_bias = None
        self._last_ca_xy_stats: Optional[torch.Tensor] = None

    _COORDKEY_LOG_SCALE_MIN: float = math.log(0.1)
    _COORDKEY_LOG_SCALE_MAX: float = math.log(4.0)

    def _get_coordkey_scale(self, dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Return clamped per-layer CoordKey spatial multiplier in ``[0.1, 4.0]`` (or None if disabled)."""
        if self.coordkey_log_scale is None:
            return None
        return torch.exp(
            self.coordkey_log_scale.clamp(
                min=self._COORDKEY_LOG_SCALE_MIN,
                max=self._COORDKEY_LOG_SCALE_MAX,
            )
        ).to(dtype)

    def effective_coordkey_scale(self) -> float:
        """Return Python float value of the clamped CoordKey spatial multiplier in ``[0.1, 4.0]``."""
        if self.coordkey_log_scale is None:
            return 1.0
        with torch.no_grad():
            return float(
                torch.exp(
                    self.coordkey_log_scale.clamp(
                        min=self._COORDKEY_LOG_SCALE_MIN,
                        max=self._COORDKEY_LOG_SCALE_MAX,
                    )
                ).item()
            )

    def _head_temp_is_unit(self) -> bool:
        """Return True if ``head_temp`` is absent or all-ones (cached by tensor id + ``_version``)."""
        if self.head_temp is None:
            return True
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            return False
        ver = (id(self.head_temp), int(self.head_temp._version))
        if ver != self._ht_ver:
            self._ht_is_unit = bool(torch.all(self.head_temp == 1.0).item())
            self._ht_ver = ver
        return self._ht_is_unit

    def _compute_ca_xy_stats(
        self,
        q_heads: torch.Tensor,
        k_kv_heads: torch.Tensor,
        coord_moments_fg: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute FP32 foreground-masked spatial moments ``(B, Lq, 4) = [E_x, E_y, std_x, std_y]``."""
        with torch.no_grad():
            q_f = q_heads.float()
            k_f = self._expand_kv(k_kv_heads).float()
            scale = 1.0 / math.sqrt(float(max(1, q_f.shape[-1])))
            scores = torch.matmul(q_f, k_f.transpose(-2, -1)) * scale
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~attn_mask, -1e9)
                else:
                    scores = scores + attn_mask.float()
            probs = F.softmax(scores, dim=-1)  # (B, H, Lq, Lk) float32
            probs_mean = probs.mean(dim=1)  # (B, Lq, Lk)
            cm = coord_moments_fg.to(device=probs_mean.device, dtype=torch.float32)
            if cm.ndim == 2:
                cm = cm.unsqueeze(0)
            if cm.shape[0] == 1 and probs_mean.shape[0] > 1:
                cm = cm.expand(probs_mean.shape[0], -1, -1)
            moments = torch.matmul(probs_mean, cm)  # (B, Lq, 5)
            z_m = moments[..., 4:5].clamp(min=1e-6)
            e_xy = moments[..., 0:2] / z_m
            std_xy = (moments[..., 2:4] / z_m - e_xy * e_xy).clamp(min=0.0).sqrt()
            return torch.cat((e_xy, std_xy), dim=-1)

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        B, n_kv, L, hd = x.shape
        return x.unsqueeze(2).expand(B, n_kv, self.n_rep, L, hd).reshape(B, self.n_heads, L, hd)

    def _get_or_build_v12(
        self,
        v: torch.Tensor,
        shared_v12: Optional[torch.Tensor] = None,
        *,
        gqa_unexpanded: bool = False,
    ) -> torch.Tensor:
        """Return pre-expanded DiffAttn value tensor ``(B, 2*H_kv_or_H, Lk, hd)``, caching on detached KV tensors."""
        if shared_v12 is not None:
            return shared_v12
        exp_h = 2 * self.n_kv_heads if gqa_unexpanded else 2 * self.n_heads
        cache_attr = "_uni_v12_gqa_cache" if gqa_unexpanded else "_uni_v12_cache"
        if (not torch.onnx.is_in_onnx_export()) and (not v.requires_grad) and (not torch.compiler.is_compiling()):
            cached = getattr(v, cache_attr, None)
            if (
                isinstance(cached, torch.Tensor)
                and cached.device == v.device
                and cached.dtype == v.dtype
                and cached.shape[0] == v.shape[0]
                and cached.shape[1] == exp_h
                and cached.shape[2] == v.shape[2]
                and cached.shape[3] == v.shape[3]
            ):
                return cached
            v12 = v.repeat(1, 2, 1, 1) if gqa_unexpanded else self._expand_kv(v).repeat(1, 2, 1, 1)
            try:
                setattr(v, cache_attr, v12)
            except Exception:
                pass
            return v12
        return v.repeat(1, 2, 1, 1) if gqa_unexpanded else self._expand_kv(v).repeat(1, 2, 1, 1)

    def _get_or_build_k12_pad(
        self,
        k_packed: torch.Tensor,
        *,
        pad_qk: int,
        shared_k12_pad: Optional[torch.Tensor] = None,
        gqa_unexpanded: bool = False,
    ) -> torch.Tensor:
        """Return padded DiffAttn key tensor ``(B, 2*H_kv_or_H, Lk, d_qk+pad_qk)``, caching on detached KV tensors."""
        if shared_k12_pad is not None:
            return shared_k12_pad
        exp_h = k_packed.shape[1] if (self.n_rep == 1 or gqa_unexpanded) else k_packed.shape[1] * self.n_rep
        exp_d = k_packed.shape[3] + pad_qk
        cache_attr = "_uni_k12_pad_gqa_cache" if gqa_unexpanded else "_uni_k12_pad_cache"
        can_cache = (
            (not torch.onnx.is_in_onnx_export())
            and (not k_packed.requires_grad)
            and (not torch.compiler.is_compiling())
        )
        if can_cache:
            cached = getattr(k_packed, cache_attr, None)
            if (
                isinstance(cached, torch.Tensor)
                and cached.device == k_packed.device
                and cached.dtype == k_packed.dtype
                and cached.shape[0] == k_packed.shape[0]
                and cached.shape[1] == exp_h
                and cached.shape[2] == k_packed.shape[2]
                and cached.shape[3] == exp_d
            ):
                return cached
        if self.n_rep == 1 or gqa_unexpanded:
            k12_exp = k_packed
        else:
            Bk, nk2, Lk_p, dk = k_packed.shape
            k12_exp = (
                k_packed.unsqueeze(2)
                .expand(Bk, nk2, self.n_rep, Lk_p, dk)
                .reshape(Bk, nk2 * self.n_rep, Lk_p, dk)
            )
        k12_pad = F.pad(k12_exp, (0, pad_qk))
        if can_cache:
            try:
                setattr(k_packed, cache_attr, k12_pad)
            except Exception:
                pass
        return k12_pad

    def _compute_lambda(self, dtype: torch.dtype) -> torch.Tensor:
        lam_1 = torch.exp(torch.sum(self.lambda_q1.float() * self.lambda_k1.float()).clamp(-20.0, 20.0))
        lam_2 = torch.exp(torch.sum(self.lambda_q2.float() * self.lambda_k2.float()).clamp(-20.0, 20.0))
        return (lam_1 - lam_2 + self.lambda_init).to(dtype)

    def compute_kv(
        self,
        kv_in: torch.Tensor,
        *,
        coord_feat: Optional[torch.Tensor] = None,
        v0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project K (packed if Diff/CoordKey) and V (with optional ResFormer v_res)."""
        assert self.owns_kv and self.k_proj is not None and self.v_proj is not None
        B, Lk, _ = kv_in.shape
        in_onnx = torch.onnx.is_in_onnx_export()
        can_fuse_kv = (
            (not in_onnx)
            and (self.k_proj.bias is None and self.v_proj.bias is None)
            and (not _is_qat_linear_active(self.k_proj))
            and (not _is_qat_linear_active(self.v_proj))
        )
        if can_fuse_kv:
            w_kv = torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)
            k_raw_flat, v_raw_flat = F.linear(kv_in, w_kv).split((self.kv_dim, self.kv_dim), dim=-1)
        else:
            k_raw_flat = self.k_proj(kv_in)
            v_raw_flat = self.v_proj(kv_in)

        v = v_raw_flat.view(B, Lk, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.use_v_res and v0 is not None and self.v_res_alpha is not None:
            g = torch.sigmoid(self.v_res_alpha).to(v.dtype)
            if self.v_res_scale != 1.0:
                g = g * self.v_res_scale
            v = (1.0 - g) * v + g * v0

        if self.use_diff_attn:
            assert self.k1_norm is not None and self.k2_norm is not None
            k_c_raw = k_raw_flat.view(B, Lk, self.n_kv_heads, 2, self.half_dim)
            use_fused_diff_rms = (
                _HAS_F_RMS_NORM
                and (not in_onnx)
                and (float(self.k1_norm.eps) == float(self.k2_norm.eps))
            )
            if self.use_coordkey:
                if coord_feat is None:
                    raise RuntimeError("coord_feat must be provided for CoordKey cross-attention")
                assert self.k_coord_proj is not None and self.k_s1_norm is not None and self.k_s2_norm is not None
                k_s_raw = self.k_coord_proj(coord_feat.to(kv_in.dtype)).view(
                    B, Lk, self.n_kv_heads, 2, self.half_coord_dim
                )
                if use_fused_diff_rms and (float(self.k_s1_norm.eps) == float(self.k_s2_norm.eps)):
                    w_kc = torch.stack((self.k1_norm.weight, self.k2_norm.weight), dim=0).to(k_c_raw.dtype)
                    w_ks = torch.stack((self.k_s1_norm.weight, self.k_s2_norm.weight), dim=0).to(k_s_raw.dtype)
                    k_c_norm = _fused_unit_rms_norm(k_c_raw, self.half_dim, self.k1_norm.eps) * w_kc
                    k_s_norm = _fused_unit_rms_norm(k_s_raw, self.half_coord_dim, self.k_s1_norm.eps) * w_ks
                    k_both = torch.cat((k_c_norm, k_s_norm), dim=-1)
                    k_out = k_both.permute(0, 3, 2, 1, 4).reshape(B, 2 * self.n_kv_heads, Lk, -1)
                else:
                    k1 = self.k1_norm(k_c_raw[:, :, :, 0, :]).transpose(1, 2)
                    k2 = self.k2_norm(k_c_raw[:, :, :, 1, :]).transpose(1, 2)
                    k_s1 = self.k_s1_norm(k_s_raw[:, :, :, 0, :]).transpose(1, 2)
                    k_s2 = self.k_s2_norm(k_s_raw[:, :, :, 1, :]).transpose(1, 2)
                    k1 = torch.cat([k1, k_s1], dim=-1)
                    k2 = torch.cat([k2, k_s2], dim=-1)
                    k_out = torch.cat([k1, k2], dim=1)
            else:
                if use_fused_diff_rms:
                    w_kc = torch.stack((self.k1_norm.weight, self.k2_norm.weight), dim=0).to(k_c_raw.dtype)
                    k_c_norm = _fused_unit_rms_norm(k_c_raw, self.half_dim, self.k1_norm.eps) * w_kc
                    k_out = k_c_norm.permute(0, 3, 2, 1, 4).reshape(B, 2 * self.n_kv_heads, Lk, self.half_dim)
                else:
                    k1 = self.k1_norm(k_c_raw[:, :, :, 0, :]).transpose(1, 2)
                    k2 = self.k2_norm(k_c_raw[:, :, :, 1, :]).transpose(1, 2)
                    k_out = torch.cat([k1, k2], dim=1)
        else:
            assert self.k_norm is not None
            k_c = self.k_norm(k_raw_flat.view(B, Lk, self.n_kv_heads, self.head_dim)).transpose(1, 2)
            if self.use_coordkey:
                if coord_feat is None:
                    raise RuntimeError("coord_feat must be provided for CoordKey cross-attention")
                assert self.k_coord_proj is not None and self.k_coord_norm is not None
                k_s = self.k_coord_norm(
                    self.k_coord_proj(coord_feat.to(kv_in.dtype)).view(B, Lk, self.n_kv_heads, self.coord_dim)
                ).transpose(1, 2)
                k_out = torch.cat([k_c, k_s], dim=-1)
            else:
                k_out = k_c
        return k_out, v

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
        *,
        coord_feat: Optional[torch.Tensor] = None,
        shared_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        v0: Optional[torch.Tensor] = None,
        return_v_cur: bool = False,
        mem_y_norm: Optional[torch.Tensor] = None,
        coord_moments_fg: Optional[torch.Tensor] = None,
    ) -> Any:
        B, Lq, _ = q_in.shape

        if self.query_spatial_bias is not None and is_cross and mem_y_norm is not None:
            q_bias = self.query_spatial_bias(q_in, mem_y_norm)
            if attn_mask is None:
                attn_mask = q_bias
            elif attn_mask.dtype == torch.bool:
                attn_mask = (
                    torch.zeros(q_bias.shape, device=q_bias.device, dtype=q_bias.dtype).masked_fill(
                        ~attn_mask, float("-inf")
                    )
                    + q_bias
                )
            else:
                attn_mask = attn_mask.to(dtype=q_bias.dtype) + q_bias

        # ModeGate modulates q_in -> q_mod BEFORE both q_proj and q_coord_proj
        if self.use_mode_gate:
            alpha = torch.sigmoid(self.mode_gate(q_in)).to(q_in.dtype)
            gamma = self.film_gamma.to(q_in.dtype)
            beta = self.film_beta.to(q_in.dtype)
            q_delta = self.q_up(F.silu(self.q_down(q_in)))
            q_mod = q_in * (1.0 + alpha * gamma) + alpha * (beta + q_delta)
        else:
            q_mod = q_in

        v_raw_cur: Optional[torch.Tensor] = None
        in_onnx = torch.onnx.is_in_onnx_export()

        # --- Special path: Differential Attention (with or without CoordKey / YOCO) ---
        if self.use_diff_attn:
            assert not is_causal, "Differential Attention does not support causal masking"
            assert self.q1_norm is not None and self.q2_norm is not None and self.subln is not None
            use_fused_diff_rms = (
                _HAS_F_RMS_NORM
                and (not in_onnx)
                and (float(self.q1_norm.eps) == float(self.q2_norm.eps))
            )
            if self.use_coordkey:
                assert self.q_coord_proj is not None and self.q_s1_norm is not None and self.q_s2_norm is not None
                can_fuse_qc = (
                    (B * Lq > 1)
                    and (not in_onnx)
                    and (self.q_proj.bias is None and self.q_coord_proj.bias is None)
                    and (not _is_qat_linear_active(self.q_proj))
                    and (not _is_qat_linear_active(self.q_coord_proj))
                )
                if can_fuse_qc:
                    d_qc = self.n_heads * self.head_dim
                    d_qs = self.n_heads * self.coord_dim
                    w_q = torch.cat((self.q_proj.weight, self.q_coord_proj.weight), dim=0)
                    q_c_flat, q_s_flat = F.linear(q_mod, w_q).split((d_qc, d_qs), dim=-1)
                    q_c_raw = q_c_flat.view(B, Lq, self.n_heads, 2, self.half_dim)
                    q_s_raw = q_s_flat.view(B, Lq, self.n_heads, 2, self.half_coord_dim)
                else:
                    q_c_raw = self.q_proj(q_mod).view(B, Lq, self.n_heads, 2, self.half_dim)
                    q_s_raw = self.q_coord_proj(q_mod).view(B, Lq, self.n_heads, 2, self.half_coord_dim)
                if use_fused_diff_rms and (float(self.q_s1_norm.eps) == float(self.q_s2_norm.eps)):
                    w_qc = torch.stack((self.q1_norm.weight, self.q2_norm.weight), dim=0).to(q_c_raw.dtype)
                    w_qs = torch.stack((self.q_s1_norm.weight, self.q_s2_norm.weight), dim=0).to(q_s_raw.dtype)
                    q_c_norm = _fused_unit_rms_norm(q_c_raw, self.half_dim, self.q1_norm.eps) * w_qc
                    q_s_norm = _fused_unit_rms_norm(q_s_raw, self.half_coord_dim, self.q_s1_norm.eps) * w_qs
                    ck_scale = self._get_coordkey_scale(q_s_norm.dtype)
                    if ck_scale is not None:
                        q_s_norm = q_s_norm * ck_scale
                    q_both = torch.cat((q_c_norm, q_s_norm), dim=-1)
                    q12 = q_both.permute(0, 3, 2, 1, 4).reshape(B, 2 * self.n_heads, Lq, -1)
                else:
                    q1 = self.q1_norm(q_c_raw[:, :, :, 0, :]).transpose(1, 2)
                    q2 = self.q2_norm(q_c_raw[:, :, :, 1, :]).transpose(1, 2)
                    q_s1 = self.q_s1_norm(q_s_raw[:, :, :, 0, :]).transpose(1, 2)
                    q_s2 = self.q_s2_norm(q_s_raw[:, :, :, 1, :]).transpose(1, 2)
                    ck_scale = self._get_coordkey_scale(q_s1.dtype)
                    if ck_scale is not None:
                        q_s1 = q_s1 * ck_scale
                        q_s2 = q_s2 * ck_scale
                    q1 = torch.cat([q1, q_s1], dim=-1)  # (B, H, Lq, 40)
                    q2 = torch.cat([q2, q_s2], dim=-1)  # (B, H, Lq, 40)
                    q12 = torch.cat([q1, q2], dim=1)
            else:
                q_c_raw = self.q_proj(q_mod).view(B, Lq, self.n_heads, 2, self.half_dim)
                if use_fused_diff_rms:
                    w_qc = torch.stack((self.q1_norm.weight, self.q2_norm.weight), dim=0).to(q_c_raw.dtype)
                    q_c_norm = _fused_unit_rms_norm(q_c_raw, self.half_dim, self.q1_norm.eps) * w_qc
                    q12 = q_c_norm.permute(0, 3, 2, 1, 4).reshape(B, 2 * self.n_heads, Lq, self.half_dim)
                else:
                    q1 = self.q1_norm(q_c_raw[:, :, :, 0, :]).transpose(1, 2)
                    q2 = self.q2_norm(q_c_raw[:, :, :, 1, :]).transpose(1, 2)
                    q12 = torch.cat([q1, q2], dim=1)

            if not self._head_temp_is_unit():
                assert self.head_temp is not None
                ht = self.head_temp.to(q12.dtype)
                q12 = q12 * ht.repeat(1, 2, 1, 1)

            shared_v12: Optional[torch.Tensor] = None
            shared_k12_pad: Optional[torch.Tensor] = None
            if shared_kv is not None:
                if len(shared_kv) == 4:
                    k_packed, v, shared_v12, shared_k12_pad = shared_kv
                elif len(shared_kv) == 3:
                    k_packed, v, shared_v12 = shared_kv
                else:
                    k_packed, v = shared_kv
            elif is_cross and past_kv is not None:
                k_packed, v = past_kv
            else:
                if kv_in is None:
                    raise ValueError("kv_in must be provided when past_kv and shared_kv are None")
                k_packed, v = self.compute_kv(kv_in, coord_feat=coord_feat, v0=v0)
                v_raw_cur = v

            present_kv = (k_packed, v)
            use_diff_gqa = self.use_native_gqa and (self.n_rep > 1) and (not in_onnx)
            v12 = self._get_or_build_v12(v, shared_v12=shared_v12, gqa_unexpanded=use_diff_gqa)
            attn_mask_12 = (
                attn_mask.repeat(1, 2, 1, 1)
                if (attn_mask is not None and attn_mask.ndim == 4 and attn_mask.shape[1] == self.n_heads)
                else attn_mask
            )
            if attn_mask_12 is not None and attn_mask_12.is_floating_point() and attn_mask_12.dtype != q12.dtype:
                attn_mask_12 = attn_mask_12.to(dtype=q12.dtype)

            d_qk = int(q12.shape[-1])
            d_v = int(v12.shape[-1])
            k12_pad_out: Optional[torch.Tensor] = None
            if d_qk < d_v and _should_pad_diff_qk(q12.device, in_onnx):
                pad_qk = d_v - d_qk
                q12_sdpa = F.pad(q12, (0, pad_qk))
                k12_sdpa = self._get_or_build_k12_pad(
                    k_packed,
                    pad_qk=pad_qk,
                    shared_k12_pad=shared_k12_pad,
                    gqa_unexpanded=use_diff_gqa,
                )
                k12_pad_out = k12_sdpa
                attn12 = _sdpa(
                    q12_sdpa,
                    k12_sdpa,
                    v12,
                    attn_mask=attn_mask_12,
                    is_causal=False,
                    enable_gqa=use_diff_gqa,
                    scale=1.0 / math.sqrt(d_qk),
                )
            else:
                # Batch (q1, q2) and (k1, k2) along head dim -> 1 SDPA call instead of 2
                if self.n_rep == 1 or use_diff_gqa:
                    k12_exp = k_packed
                else:
                    Bk, nk2, Lk_p, dk = k_packed.shape
                    k12_exp = (
                        k_packed.unsqueeze(2)
                        .expand(Bk, nk2, self.n_rep, Lk_p, dk)
                        .reshape(Bk, nk2 * self.n_rep, Lk_p, dk)
                    )
                attn12 = _sdpa(q12, k12_exp, v12, attn_mask=attn_mask_12, is_causal=False, enable_gqa=use_diff_gqa)

            attn1, attn2 = attn12.chunk(2, dim=1)
            if is_cross and coord_moments_fg is not None:
                self._last_ca_xy_stats = self._compute_ca_xy_stats(
                    q12[:, : self.n_heads, :, :],
                    k_packed[:, : self.n_kv_heads, :, :],
                    coord_moments_fg,
                    attn_mask=(
                        attn_mask[:, : self.n_heads, :, :]
                        if (attn_mask is not None and attn_mask.ndim == 4 and attn_mask.shape[1] == 2 * self.n_heads)
                        else attn_mask
                    ),
                )
            lam = self._compute_lambda(q12.dtype)
            out = self.subln(attn1 - lam * attn2) * (1.0 - self.lambda_init)
            out = self.o_proj(out.transpose(1, 2).reshape(B, Lq, self.d_model))
            if return_v_cur:
                bank_tuple: Any = (
                    (k_packed, v, v12, k12_pad_out) if k12_pad_out is not None else (k_packed, v, v12)
                )
                return out, bank_tuple, v_raw_cur
            if use_cache:
                return out, present_kv
            return out

        # --- Standard GQA path (supports legacy, CoordKey-only, YOCO/CLA, ResFormer, ModeGate, QuantVLA) ---
        can_fuse_qkv = (
            (B * Lq > 1)
            and self.owns_kv
            and (shared_kv is None)
            and (not is_cross)
            and (kv_in is q_mod)
            and (not self.use_coordkey)
            and (not in_onnx)
            and self.k_proj is not None
            and self.v_proj is not None
            and (self.q_proj.bias is None and self.k_proj.bias is None and self.v_proj.bias is None)
            and (not _is_qat_linear_active(self.q_proj))
            and (not _is_qat_linear_active(self.k_proj))
            and (not _is_qat_linear_active(self.v_proj))
        )
        if can_fuse_qkv:
            assert self.q_norm is not None and self.k_norm is not None
            w_qkv = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0)
            qkv = F.linear(q_mod, w_qkv)
            d_q = self.n_heads * self.head_dim
            d_kv = self.n_kv_heads * self.head_dim
            q_raw, k_raw, v_raw = qkv.split((d_q, d_kv, d_kv), dim=-1)
            q = self.q_norm(q_raw.view(B, Lq, self.n_heads, self.head_dim)).transpose(1, 2)
            k = self.k_norm(k_raw.view(B, Lq, self.n_kv_heads, self.head_dim)).transpose(1, 2)
            v = v_raw.view(B, Lq, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.use_v_res and v0 is not None and self.v_res_alpha is not None:
                g = torch.sigmoid(self.v_res_alpha).to(v.dtype)
                if self.v_res_scale != 1.0:
                    g = g * self.v_res_scale
                v = (1.0 - g) * v + g * v0
            if return_v_cur:
                v_raw_cur = v
            if self.use_rope and rope_cos is not None and rope_sin is not None:
                q, k = apply_rope(q, k, rope_cos, rope_sin)
            if past_kv is not None:
                if isinstance(past_kv, StaticSelfKVCache):
                    k, v = past_kv.append(k, v)
                else:
                    k = torch.cat([past_kv[0], k], dim=2)
                    v = torch.cat([past_kv[1], v], dim=2)
        else:
            assert self.q_norm is not None
            if self.use_coordkey:
                assert self.q_coord_proj is not None and self.q_coord_norm is not None
                can_fuse_qc = (
                    (B * Lq > 1)
                    and (not in_onnx)
                    and (self.q_proj.bias is None and self.q_coord_proj.bias is None)
                    and (not _is_qat_linear_active(self.q_proj))
                    and (not _is_qat_linear_active(self.q_coord_proj))
                )
                if can_fuse_qc:
                    d_qc = self.n_heads * self.head_dim
                    d_qs = self.n_heads * self.coord_dim
                    w_q = torch.cat((self.q_proj.weight, self.q_coord_proj.weight), dim=0)
                    q_c_flat, q_s_flat = F.linear(q_mod, w_q).split((d_qc, d_qs), dim=-1)
                    q = self.q_norm(q_c_flat.view(B, Lq, self.n_heads, self.head_dim)).transpose(1, 2)
                    q_s = self.q_coord_norm(q_s_flat.view(B, Lq, self.n_heads, self.coord_dim)).transpose(1, 2)
                else:
                    q = self.q_norm(self.q_proj(q_mod).view(B, Lq, self.n_heads, self.head_dim)).transpose(1, 2)
                    q_s = self.q_coord_norm(
                        self.q_coord_proj(q_mod).view(B, Lq, self.n_heads, self.coord_dim)
                    ).transpose(1, 2)
                ck_scale = self._get_coordkey_scale(q_s.dtype)
                if ck_scale is not None:
                    q_s = q_s * ck_scale
                q = torch.cat([q, q_s], dim=-1)
            else:
                q = self.q_norm(self.q_proj(q_mod).view(B, Lq, self.n_heads, self.head_dim)).transpose(1, 2)

            if shared_kv is not None:
                if self.use_rope and rope_cos is not None and rope_sin is not None and not is_cross:
                    q = _apply_rope_single(q, rope_cos, rope_sin)
                k, v = shared_kv
            elif is_cross and past_kv is not None:
                k, v = past_kv
            else:
                if kv_in is None:
                    raise ValueError("kv_in must be provided when past_kv and shared_kv are None")
                if self.use_coordkey or self.use_v_res or return_v_cur:
                    k, v = self.compute_kv(kv_in, coord_feat=coord_feat, v0=v0)
                    v_raw_cur = v
                else:
                    assert self.k_proj is not None and self.v_proj is not None and self.k_norm is not None
                    Lk = kv_in.shape[1]
                    can_fuse_kv = (
                        (not in_onnx)
                        and (self.k_proj.bias is None and self.v_proj.bias is None)
                        and (not _is_qat_linear_active(self.k_proj))
                        and (not _is_qat_linear_active(self.v_proj))
                    )
                    if can_fuse_kv:
                        w_kv = torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)
                        kv = F.linear(kv_in, w_kv)
                        d_kv = self.n_kv_heads * self.head_dim
                        k_raw, v_raw = kv.split((d_kv, d_kv), dim=-1)
                        k = self.k_norm(k_raw.view(B, Lk, self.n_kv_heads, self.head_dim)).transpose(1, 2)
                        v = v_raw.view(B, Lk, self.n_kv_heads, self.head_dim).transpose(1, 2)
                    else:
                        k = self.k_norm(self.k_proj(kv_in).view(B, Lk, self.n_kv_heads, self.head_dim)).transpose(1, 2)
                        v = self.v_proj(kv_in).view(B, Lk, self.n_kv_heads, self.head_dim).transpose(1, 2)
                if self.use_rope and rope_cos is not None and rope_sin is not None:
                    q, k = apply_rope(q, k, rope_cos, rope_sin)
                if not is_cross and past_kv is not None:
                    if isinstance(past_kv, StaticSelfKVCache):
                        k, v = past_kv.append(k, v)
                    else:
                        k = torch.cat([past_kv[0], k], dim=2)
                        v = torch.cat([past_kv[1], v], dim=2)

        if not self._head_temp_is_unit():
            assert self.head_temp is not None
            q = q * self.head_temp.to(q.dtype)

        present_kv = (k, v) if (use_cache or return_v_cur) else None

        use_causal_flag = is_causal and (attn_mask is None)
        eff_mask = attn_mask
        if eff_mask is not None and eff_mask.is_floating_point() and eff_mask.dtype != q.dtype:
            eff_mask = eff_mask.to(dtype=q.dtype)
        if use_causal_flag and not is_cross and k.shape[2] > Lq:
            past_len = k.shape[2] - Lq
            if Lq == 1:
                use_causal_flag = False
            else:
                eff_mask = _get_causal_offset_mask(Lq, past_len, q.device)
                use_causal_flag = False

        eff_drop_p = (
            self.attn_dropout
            if (self.training and (not is_cross) and self.attn_dropout > 0.0 and not in_onnx)
            else 0.0
        )
        if self.use_native_gqa and self.n_rep > 1 and (not self.use_coordkey):
            out = _sdpa(
                q,
                k,
                v,
                attn_mask=eff_mask,
                is_causal=use_causal_flag,
                enable_gqa=True,
                dropout_p=eff_drop_p,
            )
        else:
            k_exp = self._expand_kv(k)
            v_exp = self._expand_kv(v)
            out = _sdpa(
                q,
                k_exp,
                v_exp,
                attn_mask=eff_mask,
                is_causal=use_causal_flag,
                enable_gqa=False,
                dropout_p=eff_drop_p,
            )
        if is_cross and coord_moments_fg is not None:
            self._last_ca_xy_stats = self._compute_ca_xy_stats(
                q,
                k,
                coord_moments_fg,
                attn_mask=eff_mask,
            )
        out = out.transpose(1, 2).reshape(B, Lq, self.d_model)
        out = self.o_proj(out)
        if return_v_cur:
            return out, present_kv, v_raw_cur
        if use_cache:
            return out, present_kv
        return out


class DeepStackFusion(nn.Module):
    """Qwen3-VL DeepStack multi-level visual memory injector.

    Fuses an earlier encoder level into ``mem_final`` via
    ``mem_final + tanh(gate) * proj(norm(mem_level))`` using a compact
    bottleneck (< 0.5M total params across early decoder layers) with 0% extra
    KV-cache storage (fused once before step-0 cross-attention K/V projection).
    """

    def __init__(self, d_model: int, bottleneck_ratio: float = 0.25, init_gate: float = 0.1) -> None:
        super().__init__()
        raw_mid = max(32, int(round(d_model * bottleneck_ratio)))
        d_mid = max(32, ((raw_mid + 15) // 32) * 32)
        self.norm = RMSNorm(d_model)
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(d_mid, d_model, bias=False),
        )
        self.gate = nn.Parameter(torch.tensor(float(init_gate)))

    def forward(self, mem_final: torch.Tensor, mem_level: torch.Tensor) -> torch.Tensor:
        delta = self.proj(self.norm(mem_level))
        return mem_final + torch.tanh(self.gate).to(mem_final.dtype) * delta


class GQADecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        use_rope: bool = True,
        *,
        n_cross_kv_heads: Optional[int] = None,
        owns_self_kv: bool = True,
        owns_cross_kv: bool = True,
        use_self_v_res: bool = False,
        use_cross_v_res: bool = False,
        use_diff_cross_attn: bool = False,
        layer_idx: int = 0,
        use_coordkey: bool = False,
        coord_in_dim: int = 128,
        coord_dim: int = 16,
        learnable_coordkey_scale: bool = False,
        use_mode_gate: bool = False,
        mode_gate_rank: int = 32,
        use_head_temp: bool = False,
        visual_gated_xattn: bool = False,
        sa_attn_dropout: float = 0.0,
        use_query_spatial_bias: bool = False,
    ) -> None:
        super().__init__()
        self.use_rope = bool(use_rope)
        self.owns_self_kv = bool(owns_self_kv)
        self.owns_cross_kv = bool(owns_cross_kv)
        cross_kv = int(n_cross_kv_heads) if n_cross_kv_heads is not None else int(n_kv_heads)
        self.norm1 = RMSNorm(d_model)
        self.self_attn = GroupedQueryAttention(
            d_model,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            use_rope=self.use_rope,
            owns_kv=self.owns_self_kv,
            use_v_res=use_self_v_res,
            use_head_temp=use_head_temp,
            attn_dropout=sa_attn_dropout,
            v_res_scale=0.25,
        )
        self.norm2 = RMSNorm(d_model)
        self.cross_attn = GroupedQueryAttention(
            d_model,
            n_heads=n_heads,
            n_kv_heads=cross_kv,
            use_rope=False,
            owns_kv=self.owns_cross_kv,
            use_v_res=use_cross_v_res,
            use_diff_attn=use_diff_cross_attn,
            layer_idx=layer_idx,
            use_coordkey=use_coordkey,
            coord_in_dim=coord_in_dim,
            coord_dim=coord_dim,
            learnable_coordkey_scale=learnable_coordkey_scale,
            use_mode_gate=use_mode_gate,
            mode_gate_rank=mode_gate_rank,
            use_head_temp=use_head_temp,
            use_query_spatial_bias=use_query_spatial_bias,
        )
        self.norm3 = RMSNorm(d_model)
        # Residual self.drop already wraps self.ffn(...); pass dropout=0.0 to avoid double-dropout.
        self.ffn = SwiGLU(d_model, d_ff, dropout=0.0)
        self.drop = nn.Dropout(dropout)
        # EXP-V3-05: Zero-init SDPA-safe Visual-Evidence-Gated residual (6 params/layer)
        self.visual_gated_xattn = bool(visual_gated_xattn)
        if self.visual_gated_xattn:
            self.visual_gate: Optional[nn.Linear] = nn.Linear(2, 2, bias=True)
            nn.init.zeros_(self.visual_gate.weight)
            nn.init.zeros_(self.visual_gate.bias)
        else:
            self.visual_gate = None

    def _apply_visual_gated_residual(
        self,
        x_in: torch.Tensor,
        sa_drop: torch.Tensor,
        ca_drop: torch.Tensor,
    ) -> torch.Tensor:
        if self.visual_gate is None:
            return x_in + sa_drop + ca_drop
        ca_f = ca_drop.float()
        x_f = x_in.float()
        ca_l2 = ca_f.norm(dim=-1, keepdim=True)
        x_l2 = x_f.norm(dim=-1, keepdim=True)
        f_rel_norm = ca_l2 / (x_l2 + 1e-5)
        ca_inf = ca_f.abs().amax(dim=-1, keepdim=True)
        ca_rms = ca_l2 * (1.0 / math.sqrt(float(ca_drop.shape[-1])))
        f_peak = ca_inf / (ca_rms + 1e-5)
        ev = torch.cat((f_rel_norm, f_peak), dim=-1).to(self.visual_gate.weight.dtype)
        raw = self.visual_gate(ev)
        sa_gate = (1.0 + 0.5 * torch.tanh(raw[..., 0:1])).to(x_in.dtype)
        ca_gate = (1.0 + 0.5 * torch.tanh(raw[..., 1:2])).to(x_in.dtype)
        return x_in + sa_gate * sa_drop + ca_gate * ca_drop

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor],
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_kv: Optional[Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
        use_cache: bool = False,
        checkpoint_ffn: bool = False,
        coord_feat: Optional[torch.Tensor] = None,
        shared_self_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        shared_cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        self_v0: Optional[torch.Tensor] = None,
        cross_v0: Optional[torch.Tensor] = None,
        return_bank_state: bool = False,
        self_attn_mask: Optional[torch.Tensor] = None,
        cross_attn_mask: Optional[torch.Tensor] = None,
        mem_y_norm: Optional[torch.Tensor] = None,
        coord_moments_fg: Optional[torch.Tensor] = None,
    ) -> Any:
        h = self.norm1(x)
        r_cos = rope_cos if self.use_rope else None
        r_sin = rope_sin if self.use_rope else None
        sa_is_causal = self_attn_mask is None

        if return_bank_state:
            self_past = past_kv[0] if past_kv is not None else None
            cross_past = past_kv[1] if past_kv is not None else None
            sa_out, self_kv_out, self_v_cur = self.self_attn(
                h,
                h if self.owns_self_kv else None,
                rope_cos=r_cos,
                rope_sin=r_sin,
                is_causal=sa_is_causal,
                attn_mask=self_attn_mask,
                past_kv=self_past if self.owns_self_kv else None,
                use_cache=use_cache,
                is_cross=False,
                shared_kv=None if self.owns_self_kv else shared_self_kv,
                v0=self_v0,
                return_v_cur=True,
            )
            sa_drop = self.drop(sa_out)
            x_sa = x + sa_drop
            ca_out, cross_kv_out, cross_v_cur = self.cross_attn(
                self.norm2(x_sa),
                memory if self.owns_cross_kv else None,
                attn_mask=cross_attn_mask,
                past_kv=cross_past if self.owns_cross_kv else None,
                use_cache=use_cache,
                is_cross=True,
                coord_feat=coord_feat,
                shared_kv=None if self.owns_cross_kv else shared_cross_kv,
                v0=cross_v0,
                return_v_cur=True,
                mem_y_norm=mem_y_norm,
                coord_moments_fg=coord_moments_fg,
            )
            ca_drop = self.drop(ca_out)
            x = self._apply_visual_gated_residual(x, sa_drop, ca_drop) if self.visual_gate is not None else (x_sa + ca_drop)
            if checkpoint_ffn and torch.is_grad_enabled():
                x = x + self.drop(_ckpt_call(self.ffn, self.ffn, self.norm3(x)))
            else:
                x = x + self.drop(self.ffn(self.norm3(x)))
            return x, self_kv_out, cross_kv_out, self_v_cur, cross_v_cur

        if use_cache:
            self_past = past_kv[0] if past_kv is not None else None
            cross_past = past_kv[1] if past_kv is not None else None
            sa_out, new_self_kv = self.self_attn(
                h, h,
                rope_cos=r_cos,
                rope_sin=r_sin,
                is_causal=sa_is_causal,
                attn_mask=self_attn_mask,
                past_kv=self_past,
                use_cache=True,
                is_cross=False,
            )
            sa_drop = self.drop(sa_out)
            x_sa = x + sa_drop
            ca_out, new_cross_kv = self.cross_attn(
                self.norm2(x_sa), memory,
                attn_mask=cross_attn_mask,
                past_kv=cross_past,
                use_cache=True,
                is_cross=True,
                coord_feat=coord_feat,
                mem_y_norm=mem_y_norm,
                coord_moments_fg=coord_moments_fg,
            )
            ca_drop = self.drop(ca_out)
            x = self._apply_visual_gated_residual(x, sa_drop, ca_drop) if self.visual_gate is not None else (x_sa + ca_drop)
            x = x + self.drop(self.ffn(self.norm3(x)))
            return x, (new_self_kv, new_cross_kv)

        self_past = past_kv[0] if past_kv is not None else None
        cross_past = past_kv[1] if past_kv is not None else None
        sa_drop = self.drop(
            self.self_attn(
                h, h,
                rope_cos=r_cos,
                rope_sin=r_sin,
                is_causal=sa_is_causal,
                attn_mask=self_attn_mask,
                past_kv=self_past,
                is_cross=False,
            )
        )
        x_sa = x + sa_drop
        ca_drop = self.drop(
            self.cross_attn(
                self.norm2(x_sa), memory,
                attn_mask=cross_attn_mask,
                past_kv=cross_past,
                is_cross=True,
                coord_feat=coord_feat,
                mem_y_norm=mem_y_norm,
                coord_moments_fg=coord_moments_fg,
            )
        )
        x = self._apply_visual_gated_residual(x, sa_drop, ca_drop) if self.visual_gate is not None else (x_sa + ca_drop)
        if checkpoint_ffn and torch.is_grad_enabled():
            x = x + self.drop(_ckpt_call(self.ffn, self.ffn, self.norm3(x)))
        else:
            x = x + self.drop(self.ffn(self.norm3(x)))
        return x


# ---------------------------------------------------------------------------
# Hybrid FP16/INT4-QAT Controller (reuses uni_omr.QATInt4Controller + fake_quant_int4_ste)
# ---------------------------------------------------------------------------

class QATInt4ControllerV2(QATInt4Controller):
    """Zero-schema-change Hybrid FP16/INT4 QAT controller for ``UniOMRv2Net``.

    Quantizes Transformer ``nn.Linear`` layers inside ``encoder.axial_layers``,
    ``encoder.patch_merger``, ``encoder.global_layers``, ``deepstack_fusions``,
    ``dec_layers``, ``mtp_heads``, ``bd3_repair_head``, and ``lm_head`` via
    ``fake_quant_int4_ste`` while keeping ``backbone``, ``encoder.router``,
    ``encoder.pos2d_proj``, ``coord_mlp``, ``tok_emb``, norms, and aux heads in FP16.
    """

    TARGET_ROOTS: Tuple[str, ...] = (
        "encoder.axial_layers",
        "encoder.patch_merger",
        "encoder.global_layers",
        "deepstack_fusions",
        "dec_layers",
        "mtp_heads",
        "bd3_repair_head",
        "lm_head",
    )

    def _resolve_root(self, dotted: str) -> Optional[nn.Module]:
        cur: Any = self.model
        for part in dotted.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                return None
        return cur if isinstance(cur, nn.Module) else None

    def _attach(self) -> None:
        for root_name in self.TARGET_ROOTS:
            root_mod = self._resolve_root(root_name)
            if root_mod is None:
                continue
            for sub_name, mod in root_mod.named_modules():
                if isinstance(mod, nn.Linear) and mod.out_features > 1 and mod not in self._orig_forwards:
                    full_name = f"{root_name}.{sub_name}" if sub_name else root_name
                    self._orig_forwards[mod] = mod.forward
                    self.target_names.append(full_name)
                    self._patch_linear(mod)


# ---------------------------------------------------------------------------
# 5. UniOMRv2Net — Full Unified Model
# ---------------------------------------------------------------------------

class _CachedRoPE1D(RoPE1D):
    """RoPE1D with power-of-2 cache pre-allocation (min 512) to avoid O(T^2) rebuilds in generate()."""

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        entry = self._cache.get(key)
        if entry is None or entry[0] < seq_len:
            alloc_len = max(512, 1 << (seq_len - 1).bit_length()) if seq_len > 0 else 512
            pos = torch.arange(alloc_len, device=device, dtype=torch.float32)
            freqs = torch.outer(pos, self.inv_freq.to(device))  # (L, D/2)
            cos_h = freqs.cos().to(dtype)
            sin_h = freqs.sin().to(dtype)
            cos = torch.cat([cos_h, cos_h], dim=-1)[None, None, :, :]
            sin = torch.cat([sin_h, sin_h], dim=-1)[None, None, :, :]
            if not torch.is_inference_mode_enabled():
                self._cache[key] = (alloc_len, cos, sin)
            return cos[:, :, :seq_len, :], sin[:, :, :seq_len, :]
        _, cos, sin = entry
        return cos[:, :, :seq_len, :], sin[:, :, :seq_len, :]


try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    _HAS_TRITON: bool = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _triton_active_ce_fwd_bwd_kernel(
        logits_ptr,
        targets_ptr,
        scale_ptr,
        mc_ptr,
        out_loss_ptr,
        grad_ptr,
        stride_l_row,
        stride_g_row,
        stride_mc_row,
        T_len,
        B_len,
        V: tl.constexpr,
        LS: tl.constexpr,
        NEED_GRAD: tl.constexpr,
        MC_PER_ROW: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_V)
        in_v = cols < V

        s_i = tl.load(scale_ptr + row)
        if s_i == 0.0:
            tl.store(out_loss_ptr + row, 0.0)
            if NEED_GRAD:
                tl.store(
                    grad_ptr + row * stride_g_row + cols,
                    tl.zeros([BLOCK_V], dtype=tl.float32),
                    mask=in_v,
                )
        else:
            if MC_PER_ROW:
                mc_row = row
            else:
                mc_row = (row // T_len) % B_len

            mc = tl.load(mc_ptr + mc_row * stride_mc_row + cols, mask=in_v, other=True)
            active = in_v & (mc == 0)

            z = tl.load(logits_ptr + row * stride_l_row + cols, mask=in_v, other=-1e30).to(tl.float32)
            z_m = tl.where(active, z, -1e30)
            z_max = tl.max(z_m, axis=0)
            exp_z = tl.where(active, tl.exp(z_m - z_max), 0.0)
            sum_exp = tl.sum(exp_z, axis=0)
            lse = z_max + tl.log(tl.maximum(sum_exp, 1e-38))

            lp = tl.where(active, z - lse, 0.0)
            n_act = tl.maximum(tl.sum(active.to(tl.float32), axis=0), 1.0)

            t_i = tl.load(targets_ptr + row)

            is_tgt = (cols == t_i) & in_v
            nll = -tl.sum(tl.where(is_tgt, lp, 0.0), axis=0)
            smooth = -tl.sum(lp, axis=0) / n_act
            row_loss = ((1.0 - LS) * nll + LS * smooth) * s_i
            tl.store(out_loss_ptr + row, row_loss)

            if NEED_GRAD:
                p = tl.where(active, exp_z / tl.maximum(sum_exp, 1e-38), 0.0)
                tgt_act = tl.sum(tl.where(is_tgt, active.to(tl.float32), 0.0), axis=0)
                p_scale = (1.0 - LS) * tgt_act + LS
                g = tl.where(active, p * p_scale - (LS / n_act), 0.0)
                g = g - tl.where(is_tgt, (1.0 - LS) * tgt_act, 0.0)
                g = g * s_i
                tl.store(grad_ptr + row * stride_g_row + cols, g, mask=in_v)


_MASK_EXPR_CE_PREFIXES: Tuple[str, ...] = (
    "dyn-",
    "hairpin-",
    "wedge-",
    "slur-",
)
_EXPR_CE_COL_MASK_CACHE: Dict[Tuple[int, torch.device], torch.Tensor] = {}


def _get_expr_ce_mask_col(vocab_size: int, device: torch.device) -> torch.Tensor:
    """Return cached ``(vocab_size,)`` bool mask for wedge/hairpin/dyn/slur tokens (zero GPU sync)."""
    v_int = int(vocab_size)
    key = (v_int, device)
    cached = _EXPR_CE_COL_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    id_to_tok = (
        bekern_full.FULL_ID_TO_TOKEN
        if v_int > bekern_full.LEGACY_VOCAB_SIZE
        else data.ID_TO_TOKEN
    )
    col = torch.zeros((v_int,), dtype=torch.bool)
    for tid, tok in id_to_tok.items():
        if int(tid) < v_int and str(tok).startswith(_MASK_EXPR_CE_PREFIXES):
            col[int(tid)] = True
    col = col.to(device=device)
    _EXPR_CE_COL_MASK_CACHE[key] = col
    return col


class _ActiveClassLabelSmoothedCE(torch.autograd.Function):
    """Fused analytic active-class-only label-smoothed CE (1 in-place FP32 buffer, saves only grad in logits.dtype).

    Supports both 3D ``(B, T, V)`` (``reduce_per_head=False``) and 4D ``(M, B, T, V)``
    batched MTP heads (``reduce_per_head=True``, normalizing each head by its own valid
    weight sum and averaging over ``M`` — bit-exact to calling per head and dividing by ``M``).
    Uses a single-pass Triton kernel on CUDA when ``triton`` is available and ``V <= 1024``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        targets: torch.Tensor,
        masked_cols: torch.Tensor,
        label_smoothing: float,
        pad_id: int,
        weight: Optional[torch.Tensor],
        reduce_per_head: bool,
        precomputed_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ls = float(label_smoothing)
        need_grad = bool(ctx.needs_input_grad[0])
        V = int(logits.shape[-1])

        with torch.no_grad():
            valid = targets != pad_id
            safe_t = targets.clamp(min=0, max=V - 1)
            if precomputed_scale is not None:
                scale = precomputed_scale.detach().to(device=logits.device, dtype=torch.float32)
            else:
                if weight is not None:
                    w = weight.detach().to(device=logits.device, dtype=torch.float32)[safe_t] * valid.to(torch.float32)
                else:
                    w = valid.to(torch.float32)

                if reduce_per_head:
                    M = int(logits.shape[0])
                    reduce_dims = tuple(range(1, w.ndim))
                    denom = w.sum(dim=reduce_dims, keepdim=True).clamp(min=1e-8)
                    scale = w / (denom * float(M))
                else:
                    denom = w.sum().clamp(min=1e-8)
                    scale = w / denom

            use_triton = (
                _HAS_TRITON
                and logits.is_cuda
                and (V <= 1024)
                and (not torch.onnx.is_in_onnx_export())
                and (logits.ndim in (3, 4))
            )
            if use_triton:
                logits_2d = logits.detach().reshape(-1, V).contiguous()
                n_rows = int(logits_2d.shape[0])
                safe_t_1d = safe_t.reshape(-1).contiguous()
                scale_1d = scale.reshape(-1).contiguous()
                B_len = int(logits.shape[-3])
                T_len = int(logits.shape[-2])

                # Check if masked_cols depends only on (B, V) (shape (B, 1, V) or (1, B, 1, V) or (1, 1, 1, V))
                mc_per_row = False
                if masked_cols.ndim == logits.ndim and masked_cols.shape[-2] == 1 and (
                    masked_cols.ndim == 3 or masked_cols.shape[0] == 1
                ):
                    mc_2d = masked_cols.expand(
                        *((1,) * (masked_cols.ndim - 3)), B_len, 1, V
                    ).reshape(B_len, V).contiguous()
                else:
                    mc_2d = masked_cols.expand(logits.shape).reshape(n_rows, V).contiguous()
                    mc_per_row = True

                out_loss = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
                if need_grad:
                    grad_2d = torch.empty_like(logits_2d)
                else:
                    grad_2d = logits_2d  # unused dummy ptr when NEED_GRAD=False

                block_v = int(triton.next_power_of_2(V))
                _triton_active_ce_fwd_bwd_kernel[(n_rows,)](
                    logits_2d,
                    safe_t_1d,
                    scale_1d,
                    mc_2d,
                    out_loss,
                    grad_2d,
                    logits_2d.stride(0),
                    grad_2d.stride(0),
                    mc_2d.stride(0),
                    T_len,
                    B_len,
                    V=V,
                    LS=ls,
                    NEED_GRAD=need_grad,
                    MC_PER_ROW=mc_per_row,
                    BLOCK_V=block_v,
                )
                loss = out_loss.sum()
                grad_logits = grad_2d.view(logits.shape) if need_grad else None
            else:
                # Compute active class counts on the unexpanded mask (e.g. (B, 1, V) instead of (M, B, T, V)).
                active_small = ~masked_cols
                n_act = active_small.sum(dim=-1, keepdim=True).clamp(min=1).to(torch.float32)

                # Fused log_softmax + in-place reuse of lp buffer for smooth & analytic grad
                buf = logits.detach().to(torch.float32, copy=True)
                buf.masked_fill_(masked_cols, -1e30)
                lp = F.log_softmax(buf, dim=-1)
                del buf

                safe_t_idx = safe_t.unsqueeze(-1)
                lp.masked_fill_(masked_cols, 0.0)
                nll = -lp.gather(-1, safe_t_idx).squeeze(-1)
                smooth = -lp.sum(dim=-1) / n_act.squeeze(-1)
                per_tok = (1.0 - ls) * nll + ls * smooth
                loss = (per_tok * scale).sum()

                if need_grad:
                    # Analytic gradient wrt z_v:
                    #   a_v * (p_v * ((1 - ls) * a_{y_i} + ls) - ls / n_act) - (1 - ls) * a_{y_i} * 1_{v == y_i}
                    tgt_active = active_small.expand(lp.shape).gather(-1, safe_t_idx).to(torch.float32)
                    p_scale = tgt_active * (1.0 - ls) + ls
                    lp.exp_()
                    lp.mul_(p_scale)
                    lp.sub_(ls / n_act)
                    lp.masked_fill_(masked_cols, 0.0)
                    lp.scatter_add_(-1, safe_t_idx, tgt_active.mul_(-(1.0 - ls)))
                    lp.mul_(scale.unsqueeze(-1))
                    grad_logits = lp.to(logits.dtype)
                else:
                    grad_logits = None
                del lp

        if need_grad:
            ctx.save_for_backward(grad_logits)
        return loss

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], None, None, None, None, None, None, None]:
        (grad_logits,) = ctx.saved_tensors
        g_scale = grad_output.to(grad_logits.dtype)
        return grad_logits * g_scale, None, None, None, None, None, None, None


def _active_class_label_smoothed_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masked_cols: torch.Tensor,
    *,
    label_smoothing: float,
    pad_id: int,
    weight: Optional[torch.Tensor] = None,
    reduce_per_head: bool = False,
    precomputed_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Label-smoothed CE that spreads smoothing mass over ACTIVE classes only.

    ``masked_cols`` (bool, broadcastable to ``logits``) marks schema-masked logit columns.
    Plain ``F.cross_entropy(label_smoothing=...)`` averages ``-logp`` over all V classes,
    which gives masked columns a term ``lse + 1e4`` whose ``lse`` part is unbounded
    below (the optimiser drifts all logits negative). Here masked columns contribute 0.
    """
    return _ActiveClassLabelSmoothedCE.apply(
        logits,
        targets,
        masked_cols,
        float(label_smoothing),
        int(pad_id),
        weight,
        bool(reduce_per_head),
        precomputed_scale,
    )


def _compute_global_ce_scale(
    targets: torch.Tensor,
    *,
    vocab_size: int,
    pad_id: int,
    weight: Optional[torch.Tensor] = None,
    per_token_weight: Optional[torch.Tensor] = None,
    token_weights: Optional[torch.Tensor] = None,
    token_weight_denom_uses_token_weights: bool = True,
) -> torch.Tensor:
    """Compute exact global per-token CE normalization scale in FP32 (tiny ``(B, T)`` tensor)."""
    with torch.no_grad():
        valid = (targets != int(pad_id)) & (targets >= 0) & (targets < int(vocab_size))
        if per_token_weight is not None:
            w = per_token_weight.detach().to(device=targets.device, dtype=torch.float32) * valid.to(torch.float32)
        elif weight is not None:
            safe_t = targets.clamp(min=0, max=max(0, int(vocab_size) - 1))
            w = weight.detach().to(device=targets.device, dtype=torch.float32)[safe_t] * valid.to(torch.float32)
        else:
            w = valid.to(torch.float32)
        if token_weights is not None:
            tw = token_weights.detach().to(device=targets.device, dtype=torch.float32)
            if tw.ndim == 1 and w.ndim == 2:
                tw = tw.unsqueeze(1)
            if token_weight_denom_uses_token_weights:
                w_num = w * tw
                denom = w_num.sum().clamp(min=1e-8)
                return w_num / denom
            denom = w.sum().clamp(min=1e-8)
            return (w * tw) / denom
        denom = w.sum().clamp(min=1e-8)
        return w / denom


def _slice_masked_cols_chunk(
    masked_cols: Optional[torch.Tensor],
    t0: int,
    t1: int,
    T: int,
    V: int,
    device: torch.device,
) -> torch.Tensor:
    if masked_cols is None:
        return torch.zeros((1, 1, V), dtype=torch.bool, device=device)
    if masked_cols.ndim >= 2 and masked_cols.shape[-2] == T and T > 1:
        return masked_cols[..., t0:t1, :]
    return masked_cols


def chunked_lm_head_active_ce(
    h: torch.Tensor,
    lm_head: nn.Module,
    targets: torch.Tensor,
    masked_cols: Optional[torch.Tensor] = None,
    *,
    chunk_tokens: int = 512,
    label_smoothing: float = 0.0,
    pad_id: int = 0,
    weight: Optional[torch.Tensor] = None,
    per_token_weight: Optional[torch.Tensor] = None,
    token_weights: Optional[torch.Tensor] = None,
    token_weight_denom_uses_token_weights: bool = True,
    delta_eos: Optional[torch.Tensor] = None,
    eos_id: Optional[int] = None,
    logit_z_loss_weight: float = 0.0,
    z_masked_cols: Optional[torch.Tensor] = None,
    z_valid_mask: Optional[torch.Tensor] = None,
    return_z_loss: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute ``lm_head(h)`` + ``_ActiveClassLabelSmoothedCE`` in ``chunk_tokens`` slices.

    Uses per-chunk gradient checkpointing when ``T > chunk_tokens`` and grad is enabled
    so peak logit & log_softmax VRAM never exceeds a single ``(B, chunk_tokens, V)`` slice,
    while preserving exact global normalization parity with unchunked CE.
    """
    B, T, _ = h.shape
    V = int(lm_head.weight.shape[0]) if hasattr(lm_head, "weight") else int(getattr(lm_head, "out_features"))
    ls = float(max(0.0, min(0.5, label_smoothing)))
    scale = _compute_global_ce_scale(
        targets,
        vocab_size=V,
        pad_id=int(pad_id),
        weight=weight,
        per_token_weight=per_token_weight,
        token_weights=token_weights,
        token_weight_denom_uses_token_weights=token_weight_denom_uses_token_weights,
    )

    lz_w = float(logit_z_loss_weight)
    want_z = bool(return_z_loss or lz_w > 0.0)
    z_scale: Optional[torch.Tensor] = None
    if want_z:
        zv = (
            z_valid_mask.to(device=h.device, dtype=torch.bool)
            if z_valid_mask is not None
            else ((targets != int(pad_id)) & (targets != -100))
        )
        z_denom = zv.to(torch.float32).sum().clamp(min=1.0)
        z_scale = zv.to(torch.float32) / z_denom

    eff_chunk = int(chunk_tokens) if int(chunk_tokens) > 0 else max(1, int(T))
    lm_head_has_grad = any(p.requires_grad for p in lm_head.parameters())
    need_ckpt = bool(torch.is_grad_enabled() and (h.requires_grad or lm_head_has_grad) and T > eff_chunk)
    empty_mc = torch.zeros((1, 1, V), dtype=torch.bool, device=h.device) if masked_cols is None else None
    eos_idx = (
        torch.tensor([int(eos_id)], device=h.device, dtype=torch.long)
        if (delta_eos is not None and eos_id is not None)
        else None
    )

    use_weighted_torch_ls = bool(
        masked_cols is None
        and ls > 0.0
        and weight is not None
        and per_token_weight is None
        and token_weights is None
    )
    weighted_torch_denom: Optional[torch.Tensor] = None
    weighted_torch_cls_w: Optional[torch.Tensor] = None
    if use_weighted_torch_ls:
        assert weight is not None
        weighted_torch_cls_w = weight.to(device=h.device, dtype=h.dtype)
        with torch.no_grad():
            valid_wt = (targets != int(pad_id)) & (targets >= 0) & (targets < V)
            safe_wt = targets.clamp(min=0, max=V - 1)
            weighted_torch_denom = (
                (weighted_torch_cls_w.float()[safe_wt] * valid_wt.float()).sum().clamp(min=1e-8)
            )

    def _run_chunk(
        h_c: torch.Tensor,
        tgt_c: torch.Tensor,
        scale_c: torch.Tensor,
        mc_c: torch.Tensor,
        deos_c: Optional[torch.Tensor],
        z_scale_c: Optional[torch.Tensor],
        z_mc_c: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:
        logits_c = lm_head(h_c)
        if deos_c is not None and eos_idx is not None:
            logits_c = logits_c.index_add(-1, eos_idx, deos_c.unsqueeze(-1).to(logits_c.dtype))
        if use_weighted_torch_ls:
            assert weighted_torch_cls_w is not None and weighted_torch_denom is not None
            ce_c = (
                F.cross_entropy(
                    logits_c.reshape(-1, V),
                    tgt_c.reshape(-1).to(dtype=torch.long),
                    weight=weighted_torch_cls_w.to(dtype=logits_c.dtype),
                    ignore_index=int(pad_id),
                    label_smoothing=ls,
                    reduction="sum",
                ).float()
                / weighted_torch_denom
            )
        else:
            ce_c = _ActiveClassLabelSmoothedCE.apply(
                logits_c,
                tgt_c,
                mc_c,
                ls,
                int(pad_id),
                None,
                False,
                scale_c,
            )
        if want_z:
            assert z_scale_c is not None
            z_logits_c = logits_c.float()
            if z_mc_c is not None:
                z_logits_c = z_logits_c.masked_fill(z_mc_c, -1e30)
            lse_c = torch.logsumexp(z_logits_c, dim=-1)
            z_c = (lse_c * lse_c * z_scale_c).sum()
            return (ce_c + lz_w * z_c, ce_c.detach(), z_c.detach())
        return (ce_c,)

    if T == 0:
        zero_ce = h.new_zeros((), dtype=h.dtype)
        return (zero_ce, zero_ce, h.new_zeros((), dtype=torch.float32)) if return_z_loss else zero_ce

    total_obj = h.new_zeros((), dtype=torch.float32)
    total_ce_det = h.new_zeros((), dtype=torch.float32)
    total_z_det = h.new_zeros((), dtype=torch.float32)

    for t0 in range(0, T, eff_chunk):
        t1 = min(T, t0 + eff_chunk)
        h_c = h[:, t0:t1, :]
        tgt_c = targets[:, t0:t1]
        scale_c = scale[:, t0:t1]
        mc_c = empty_mc if empty_mc is not None else _slice_masked_cols_chunk(masked_cols, t0, t1, T, V, h.device)
        deos_c = delta_eos[:, t0:t1] if delta_eos is not None else None
        z_scale_c = z_scale[:, t0:t1] if z_scale is not None else None
        z_mc_c = (
            _slice_masked_cols_chunk(z_masked_cols, t0, t1, T, V, h.device)
            if (want_z and z_masked_cols is not None)
            else None
        )
        if need_ckpt:
            out_c = _grad_ckpt(
                _run_chunk,
                h_c,
                tgt_c,
                scale_c,
                mc_c,
                deos_c,
                z_scale_c,
                z_mc_c,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            out_c = _run_chunk(h_c, tgt_c, scale_c, mc_c, deos_c, z_scale_c, z_mc_c)
        total_obj = total_obj + out_c[0].float()
        if want_z:
            total_ce_det = total_ce_det + out_c[1].float()
            total_z_det = total_z_det + out_c[2].float()

    if return_z_loss:
        return total_obj, total_ce_det.to(dtype=h.dtype), total_z_det
    return total_obj.to(dtype=h.dtype)


def chunked_active_ce_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masked_cols: Optional[torch.Tensor] = None,
    *,
    chunk_tokens: int = 512,
    label_smoothing: float = 0.0,
    pad_id: int = 0,
    weight: Optional[torch.Tensor] = None,
    per_token_weight: Optional[torch.Tensor] = None,
    token_weights: Optional[torch.Tensor] = None,
    token_weight_denom_uses_token_weights: bool = True,
) -> torch.Tensor:
    """Chunked active-class CE over pre-materialized ``logits`` ``(B, T, V)``."""
    _, T, V = logits.shape
    ls = float(max(0.0, min(0.5, label_smoothing)))
    scale = _compute_global_ce_scale(
        targets,
        vocab_size=V,
        pad_id=int(pad_id),
        weight=weight,
        per_token_weight=per_token_weight,
        token_weights=token_weights,
        token_weight_denom_uses_token_weights=token_weight_denom_uses_token_weights,
    )
    eff_chunk = int(chunk_tokens) if int(chunk_tokens) > 0 else max(1, int(T))
    if T == 0:
        return logits.new_zeros(())
    empty_mc = torch.zeros((1, 1, V), dtype=torch.bool, device=logits.device) if masked_cols is None else None
    use_weighted_torch_ls = bool(
        masked_cols is None
        and ls > 0.0
        and weight is not None
        and per_token_weight is None
        and token_weights is None
    )
    weighted_torch_denom: Optional[torch.Tensor] = None
    weighted_torch_cls_w: Optional[torch.Tensor] = None
    if use_weighted_torch_ls:
        assert weight is not None
        weighted_torch_cls_w = weight.to(device=logits.device, dtype=logits.dtype)
        with torch.no_grad():
            valid_wt = (targets != int(pad_id)) & (targets >= 0) & (targets < V)
            safe_wt = targets.clamp(min=0, max=V - 1)
            weighted_torch_denom = (
                (weighted_torch_cls_w.float()[safe_wt] * valid_wt.float()).sum().clamp(min=1e-8)
            )
    total_ce = logits.new_zeros((), dtype=torch.float32)
    for t0 in range(0, T, eff_chunk):
        t1 = min(T, t0 + eff_chunk)
        if use_weighted_torch_ls:
            assert weighted_torch_cls_w is not None and weighted_torch_denom is not None
            ce_c = (
                F.cross_entropy(
                    logits[:, t0:t1, :].reshape(-1, V),
                    targets[:, t0:t1].reshape(-1).to(dtype=torch.long),
                    weight=weighted_torch_cls_w,
                    ignore_index=int(pad_id),
                    label_smoothing=ls,
                    reduction="sum",
                ).float()
                / weighted_torch_denom
            )
        else:
            mc_c = empty_mc if empty_mc is not None else _slice_masked_cols_chunk(masked_cols, t0, t1, T, V, logits.device)
            ce_c = _ActiveClassLabelSmoothedCE.apply(
                logits[:, t0:t1, :],
                targets[:, t0:t1],
                mc_c,
                ls,
                int(pad_id),
                None,
                False,
                scale[:, t0:t1],
            )
        total_ce = total_ce + ce_c.float()
    return total_ce.to(dtype=logits.dtype)


def chunked_mtp_active_ce(
    h: torch.Tensor,
    mtp_heads: nn.ModuleList,
    lm_head: nn.Module,
    tok_emb: Optional[nn.Embedding],
    targets: torch.Tensor,
    shifted_tgts: torch.Tensor,
    masked_cols: Optional[torch.Tensor] = None,
    *,
    use_chained_mtp: bool = False,
    chunk_tokens: int = 512,
    label_smoothing: float = 0.0,
    pad_id: int = 0,
    token_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Chunked MTP-k CE directly from ``dec_h`` without materializing ``(M, B, T, V)``."""
    n_mtp = int(len(mtp_heads))
    B, T, _ = h.shape
    V = int(lm_head.weight.shape[0]) if hasattr(lm_head, "weight") else int(getattr(lm_head, "out_features"))
    if n_mtp == 0 or T <= 1:
        return h.new_zeros((), dtype=torch.float32)
    ls = float(max(0.0, min(0.5, label_smoothing)))

    scales_list: List[torch.Tensor] = []
    with torch.no_grad():
        for k_idx in range(n_mtp):
            st_k = shifted_tgts[k_idx]
            valid_k = (st_k != int(pad_id)) & (st_k >= 0) & (st_k < V)
            w_k = valid_k.to(torch.float32)
            denom_k = w_k.sum().clamp(min=1e-8)
            if token_weights is not None:
                sh = k_idx + 1
                tw_k = torch.zeros_like(w_k)
                if T > sh:
                    tw_k[:, :-sh] = token_weights.detach().to(device=h.device, dtype=torch.float32)[:, sh:]
                scales_list.append((w_k * tw_k) / (denom_k * float(n_mtp)))
            else:
                scales_list.append(w_k / (denom_k * float(n_mtp)))
    scales_mbt = torch.stack(scales_list, dim=0)  # (M, B, T)

    targets_ext: Optional[torch.Tensor] = None
    if use_chained_mtp:
        targets_ext = F.pad(targets, (0, max(0, n_mtp - 1)), value=int(pad_id))

    eff_chunk = int(chunk_tokens) if int(chunk_tokens) > 0 else max(1, int(T))
    has_grad = bool(
        torch.is_grad_enabled()
        and (
            h.requires_grad
            or any(p.requires_grad for p in lm_head.parameters())
            or any(p.requires_grad for p in mtp_heads.parameters())
        )
    )
    need_ckpt = bool(has_grad and T > eff_chunk)
    empty_mc = torch.zeros((1, 1, V), dtype=torch.bool, device=h.device) if masked_cols is None else None

    def _run_mtp_chunk(
        h_c: torch.Tensor,
        tgt_ext_c: Optional[torch.Tensor],
        sh_tgt_c: torch.Tensor,
        sc_c: torch.Tensor,
        mc_c: torch.Tensor,
    ) -> torch.Tensor:
        chunk_loss = h_c.new_zeros((), dtype=torch.float32)
        if use_chained_mtp:
            assert tok_emb is not None and tgt_ext_c is not None
            c_len = int(h_c.shape[1])
            ext_emb_c = tok_emb(tgt_ext_c).to(h_c.dtype)
            h_prev_c = h_c
            for k_idx, head in enumerate(mtp_heads):
                h_k_c = head(h_prev_c, ext_emb_c[:, k_idx : k_idx + c_len, :])
                logits_k_c = lm_head(h_k_c)
                chunk_loss = chunk_loss + _ActiveClassLabelSmoothedCE.apply(
                    logits_k_c,
                    sh_tgt_c[k_idx],
                    mc_c,
                    ls,
                    int(pad_id),
                    None,
                    False,
                    sc_c[k_idx],
                ).float()
                h_prev_c = h_k_c
        else:
            for k_idx, head in enumerate(mtp_heads):
                h_k_c = head(h_c)
                logits_k_c = lm_head(h_k_c)
                chunk_loss = chunk_loss + _ActiveClassLabelSmoothedCE.apply(
                    logits_k_c,
                    sh_tgt_c[k_idx],
                    mc_c,
                    ls,
                    int(pad_id),
                    None,
                    False,
                    sc_c[k_idx],
                ).float()
        return chunk_loss

    total_mtp = h.new_zeros((), dtype=torch.float32)
    for t0 in range(0, T, eff_chunk):
        t1 = min(T, t0 + eff_chunk)
        h_c = h[:, t0:t1, :]
        tgt_ext_c = targets_ext[:, t0 : t1 + max(0, n_mtp - 1)] if targets_ext is not None else None
        sh_tgt_c = shifted_tgts[:, :, t0:t1]
        sc_c = scales_mbt[:, :, t0:t1]
        mc_c = empty_mc if empty_mc is not None else _slice_masked_cols_chunk(masked_cols, t0, t1, T, V, h.device)
        if need_ckpt:
            loss_c = _grad_ckpt(
                _run_mtp_chunk,
                h_c,
                tgt_ext_c,
                sh_tgt_c,
                sc_c,
                mc_c,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            loss_c = _run_mtp_chunk(h_c, tgt_ext_c, sh_tgt_c, sc_c, mc_c)
        total_mtp = total_mtp + loss_c.float()
    return total_mtp


class LearnableTaskWeights(nn.Module):
    """EXP-DIFF-01: Clamped Kendall homoscedastic task-loss weights.

    Stores a 1D ``task_log_vars`` parameter vector (initialized to ``0.0``) over
    all auxiliary loss terms. Each ``s_i = clamp(task_log_vars[i], min=-0.5, max=1.5)``
    guarantees ``exp(-s_i) in [0.223, 1.649]`` so no aux head can blow up or
    scale-collapse, plus a mild L2 prior ``prior_weight * (s_i ** 2)`` (default ``1e-3``).

    Contribution for an active aux loss ``L_i`` with fixed ``base_weight_i``:
        ``exp(-s_i) * base_weight_i * L_i + 0.5 * base_weight_i * s_i + prior_weight * s_i^2``
    At step 0 (``task_log_vars == 0.0``), ``s_i == 0.0`` and ``exp(-s_i) == 1.0``,
    so this is bit-identical to fixed ``base_weight_i * L_i``.
    """

    TASK_NAMES: Tuple[str, ...] = (
        "mtp",
        "router_sal",
        "sys_y",
        "sys_count",
        "staff_seg",
        "stroke_hog",
        "text_aux",
        "mode_gate",
        "bd3_repair",
        "rect_smooth",
        "vprofile_struct",
    )

    # Tasks excluded from learnable Kendall homoscedastic weighting.
    # iter32 forensic fix (NorthStar Scout 4/6): mode_gate (tiny BCE ~0.004-0.018)
    # slammed to s=-1.0 (2.73x up-weight) while text_aux (CE ~0.38-1.80) moved to
    # s>0 (0.89-0.91x down-weight), causing a 3x inversion that collapsed s_expr_text
    # by -57%. Keeping task_log_vars shape unchanged (len=11) preserves 100% strict=True
    # checkpoint compatibility when warm-starting from iter32 checkpoints.
    FIXED_UNIT_TASKS: Tuple[str, ...] = ("text_aux", "mode_gate")

    def __init__(
        self,
        task_names: Sequence[str] = TASK_NAMES,
        log_var_min: float = -0.5,
        log_var_max: float = 1.5,
        fixed_unit_tasks: Sequence[str] = FIXED_UNIT_TASKS,
        prior_weight: float = 1e-3,
    ) -> None:
        super().__init__()
        self.task_names: Tuple[str, ...] = tuple(str(n) for n in task_names)
        self._name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(self.task_names)}
        self.fixed_unit_tasks: frozenset[str] = frozenset(str(n) for n in fixed_unit_tasks)
        self.log_var_min: float = float(log_var_min)
        self.log_var_max: float = float(log_var_max)
        self.prior_weight: float = float(max(0.0, prior_weight))
        self.task_log_vars = nn.Parameter(torch.zeros(len(self.task_names), dtype=torch.float32))

    def clamped_log_vars(self) -> torch.Tensor:
        return self.task_log_vars.clamp(min=self.log_var_min, max=self.log_var_max)

    def weight_for(self, name: str) -> float:
        """Return effective multiplier for ``name`` (always ``1.0`` for ``fixed_unit_tasks``)."""
        if name in self.fixed_unit_tasks:
            return 1.0
        idx = self._name_to_idx[name]
        with torch.no_grad():
            s_i = self.task_log_vars[idx].clamp(min=self.log_var_min, max=self.log_var_max)
            return float(torch.exp(-s_i).detach().cpu().item())

    def multipliers(self) -> Dict[str, float]:
        """Return ``{task_name: multiplier}`` as Python floats (``1.0`` for ``fixed_unit_tasks``)."""
        with torch.no_grad():
            vals = torch.exp(-self.clamped_log_vars()).detach().cpu().tolist()
        return {
            name: (1.0 if name in self.fixed_unit_tasks else float(v))
            for name, v in zip(self.task_names, vals)
        }

    def weight_loss(
        self,
        name: str,
        loss: torch.Tensor,
        base_weight: float,
        active: bool = True,
    ) -> torch.Tensor:
        bw = float(base_weight)
        if (not active) or bw <= 0.0:
            return loss.new_zeros(())
        if name in self.fixed_unit_tasks:
            return bw * loss
        idx = self._name_to_idx[name]
        s_i = self.task_log_vars[idx].clamp(min=self.log_var_min, max=self.log_var_max).to(dtype=loss.dtype)
        weighted = torch.exp(-s_i) * (bw * loss) + (0.5 * bw) * s_i
        if self.prior_weight > 0.0:
            weighted = weighted + self.prior_weight * (s_i * s_i)
        return weighted


class UniOMRv2Net(nn.Module):
    """UniOMR v2: Anisotropic FPN + Hybrid Axial/Merger/2D-RoPE Encoder + GQA MTP-4 Decoder."""

    def __init__(self, cfg: Optional[UniOMRv2Config] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else UniOMRv2Config.small_45m()
        c = self.cfg
        dec_ffn_mult = c.dec_ffn_mult if c.dec_ffn_mult is not None else c.ffn_mult
        d_ff = int(round(c.d_model * dec_ffn_mult))
        head_dim = c.d_model // c.n_heads

        if c.vision_backbone == "siglip2_naflex":
            # EXP-Z0 Arm C (Option C2): SigLIP2-NaFlex dynamic-aspect ViT (zero InkTokenRouter, zero conv stem)
            from siglip2_naflex_omr import Siglip2NaFlexOmrEncoder

            self.backbone: Optional[AnisotropicMusicBackbone] = None
            self.encoder: nn.Module = Siglip2NaFlexOmrEncoder(
                d_model=c.d_model,
                model_id=c.siglip2_model_id,
                max_num_patches=int(c.siglip2_max_patches),
                pretrained=bool(c.siglip2_pretrained),
                vision_config=c.siglip2_vision_config,
                grad_checkpoint=bool(c.grad_checkpoint),
            )
            # Cache resolved Siglip2VisionConfig into cfg and flip pretrained=False so saved
            # checkpoints reload 100% offline with zero Hugging Face Hub calls.
            c.siglip2_vision_config = self.encoder.vision_config_dict()
            c.siglip2_pretrained = False
        else:
            # 1. Anisotropic ConvNeXt/InceptionNeXt backbone with P2 (/4) FPN lateral skip
            self.backbone = AnisotropicMusicBackbone(
                d_model=c.d_model,
                channels=c.backbone_channels,
                blocks=c.backbone_blocks,
                expand_ratio=c.backbone_expand,
                stage_expand=c.stage_expand,
                mixstyle_prob=c.mixstyle_prob,
                enable_staff_rectifier=bool(c.enable_staff_rectifier),
                rectifier_hidden=int(c.rectifier_hidden),
                rectifier_max_disp=float(c.rectifier_max_disp),
                grad_checkpoint=bool(c.grad_checkpoint),
                drop_path_rate=float(c.backbone_drop_path),
                p2_lateral_drop_prob=float(c.p2_lateral_drop_prob),
                local_band_mixstyle_prob=float(c.g11_local_band_mixstyle_prob),
                local_band_mixstyle_bands=tuple(c.g11_local_band_mixstyle_bands),
                style_norm_drop_prob=float(c.g11_style_norm_drop_prob),
            )

            # 2. DeepSeek-OCR / Qwen2.5-VL Hybrid Encoder (Axial -> 2x2 Merger + Router -> Global 2D-RoPE)
            self.encoder = HybridAxialMergerEncoder(c)

        # 2b. Optional shared 2D Fourier CoordMLP for CoordKey-CA (None by default)
        self.coord_mlp: Optional[FourierCoordMLP] = (
            FourierCoordMLP(
                n_freqs=c.coord_n_freqs,
                hidden_dim=c.coord_mlp_hidden,
                out_dim=c.coord_mlp_hidden,
                coord_dropout=float(c.coord_dropout),
            )
            if c.use_coordkey_ca
            else None
        )

        # 3. Training-Only Zero-Inference-Cost Layout & Stroke-Gradient Aux Heads
        self.sys_y_head: Optional[SysYHead] = SysYHead(c.d_model) if c.use_sys_y_aux else None
        if c.vertical_conv_sys_count:
            self.sys_count_head: Optional[nn.Module] = VerticalConvSysCountHead(c.d_model)
        elif c.use_sys_count_aux:
            self.sys_count_head = SysCountHead(c.d_model)
        else:
            self.sys_count_head = None
        self.sys_staff_bar_head: Optional[SysStaffBarHead] = (
            SysStaffBarHead(c.d_model) if c.sys_staff_bar_head else None
        )
        # EXP-V3-04: Near-zero-init soft Gaussian vertical band bias (+n_dec_layers * n_heads params)
        # Initialized to -6.0 so F.softplus(-6.0) ≈ 0.00248 with smooth nonzero grad everywhere (no dead half-space).
        self.band_bias_alpha: Optional[nn.Parameter] = (
            nn.Parameter(torch.full((c.n_dec_layers, c.n_heads), -6.0))
            if c.soft_band_cross_attn
            else None
        )
        if self.backbone is not None and c.staff_geometry_field:
            self.staff_seg_head: Optional[nn.Module] = StaffGeometryField(
                self.backbone.p2_ch, self.backbone.p3_ch
            )
        elif self.backbone is not None and c.use_staff_seg_aux:
            self.staff_seg_head = StaffSegHead(self.backbone.p2_ch, self.backbone.p3_ch)
        else:
            self.staff_seg_head = None
        self.stroke_hog_head: Optional[StrokeHogHead] = (
            StrokeHogHead(self.backbone.p2_ch, n_bins=8)
            if (self.backbone is not None and c.use_stroke_hog_head)
            else None
        )
        # Wave-A EXP-A12: opt-in Vertical-Profile StructureVerifyHead + zero-init EosProgressGate
        self.vprofile_struct_head: Optional[StructureVerifyHead] = (
            StructureVerifyHead(self.backbone.p3_ch, hidden_ch=int(c.vprofile_hidden))
            if (self.backbone is not None and c.enable_vprofile_struct_head)
            else None
        )
        self.eos_progress_gate: Optional[EosProgressGate] = (
            EosProgressGate(c.d_model, hidden_dim=int(c.eos_gate_hidden))
            if (self.backbone is not None and c.enable_vprofile_struct_head)
            else None
        )
        # Iter 37 opt-in UpgearHead & SystemRibbonHead (inference-capable; None by default)
        if self.backbone is not None and (c.use_upgear_head or c.use_system_ribbon_head):
            from upgear_ribbon_head import SystemRibbonHead, UpgearHead

            self.upgear_head: Optional[nn.Module] = (
                UpgearHead(p3_ch=int(self.backbone.p3_ch), d_model=c.d_model, hidden_ch=128)
                if c.use_upgear_head
                else None
            )
            self.system_ribbon_head: Optional[nn.Module] = (
                SystemRibbonHead(in_ch=int(self.backbone.p3_ch))
                if c.use_system_ribbon_head
                else None
            )
        else:
            self.upgear_head = None
            self.system_ribbon_head = None
        self.vertical_spatial_layout_head: Optional[VerticalSpatialLayoutHead] = (
            VerticalSpatialLayoutHead(int(self.backbone.p3_ch), hidden_ch=128, n_bins=128)
            if (self.backbone is not None and bool(getattr(c, "use_vertical_spatial_layout_head", False)))
            else None
        )

        # 4. GQA Causal Decoder (Llama 4 iRoPE / YOCO-3Bank + CLA-2:1 + ResFormer + Diff/CoordKey/ModeGate)
        _resolved_pad = c.resolved_pad_id()
        pad_idx = _resolved_pad if (0 <= _resolved_pad < c.vocab_size) else None
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model, padding_idx=pad_idx)
        self.rope1d = _CachedRoPE1D(head_dim=head_dim, base=c.dec_rope_base)
        self.deepstack_fusions = nn.ModuleList([
            DeepStackFusion(c.d_model) for _ in range(min(2, c.n_dec_layers))
        ])

        self_kv_heads = c.yoco_self_kv_heads if c.yoco_self_kv_heads is not None else c.n_kv_heads
        cross_kv_heads = c.yoco_cross_kv_heads if c.yoco_cross_kv_heads is not None else c.n_kv_heads

        if c.use_yoco_cla:
            self.yoco_cross_banks: Tuple[int, ...] = tuple(c.yoco_cross_banks)
            if c.deepstack_bank_map is not None:
                self.deepstack_bank_map: Tuple[int, ...] = tuple(int(x) for x in c.deepstack_bank_map)
            else:
                self.deepstack_bank_map = tuple(
                    bi if bi < len(self.deepstack_fusions) else -1
                    for bi in range(len(self.yoco_cross_banks))
                )
            bank_of_layer: List[int] = []
            for i in range(c.n_dec_layers):
                b_idx = 0
                for bi, prod in enumerate(self.yoco_cross_banks):
                    if prod <= i:
                        b_idx = bi
                bank_of_layer.append(b_idx)
            self._cross_bank_of_layer: Tuple[int, ...] = tuple(bank_of_layer)
            self._n_self_banks: int = (c.n_dec_layers + 1) // 2
        else:
            self.yoco_cross_banks = ()
            self.deepstack_bank_map = ()
            self._cross_bank_of_layer = ()
            self._n_self_banks = c.n_dec_layers

        dec_layers: List[GQADecoderLayer] = []
        for i in range(c.n_dec_layers):
            if c.use_yoco_cla:
                owns_self = (i % 2 == 0)
                owns_cross = i in self.yoco_cross_banks
                pair_idx = i // 2
                use_rope = (c.irope_nope_every <= 0) or (
                    ((pair_idx + 1) % max(1, c.irope_nope_every // 2)) != 0
                )
            else:
                owns_self = True
                owns_cross = True
                use_rope = (c.irope_nope_every <= 0) or (((i + 1) % c.irope_nope_every) != 0)
            dec_layers.append(
                GQADecoderLayer(
                    d_model=c.d_model,
                    n_heads=c.n_heads,
                    n_kv_heads=self_kv_heads,
                    d_ff=d_ff,
                    dropout=c.dropout,
                    use_rope=use_rope,
                    n_cross_kv_heads=cross_kv_heads,
                    owns_self_kv=owns_self,
                    owns_cross_kv=owns_cross,
                    use_self_v_res=bool(c.use_resformer_v_res and owns_self and i > 0),
                    use_cross_v_res=bool(c.use_resformer_v_res and owns_cross and i > 0),
                    use_diff_cross_attn=c.use_diff_cross_attn,
                    layer_idx=i,
                    use_coordkey=c.use_coordkey_ca,
                    coord_in_dim=c.coord_mlp_hidden,
                    coord_dim=c.coord_dim,
                    learnable_coordkey_scale=c.learnable_coordkey_scale,
                    use_mode_gate=(i < c.mode_gate_layers),
                    mode_gate_rank=c.mode_gate_rank,
                    use_head_temp=c.use_quantvla_head_temp,
                    visual_gated_xattn=c.visual_gated_xattn,
                    sa_attn_dropout=float(c.sa_attn_dropout),
                    use_query_spatial_bias=bool(c.use_query_spatial_bias),
                )
            )
        self.dec_layers = nn.ModuleList(dec_layers)
        self.dec_norm = RMSNorm(c.d_model)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        eff_text_vocab = (
            int(c.text_vocab_size)
            if (c.bekern_full or c.use_text_aux_head) and int(c.text_vocab_size) > 0
            else int(c.text_aux_vocab_size)
        )
        self.lm_head_text: Optional[nn.Linear] = (
            nn.Linear(c.d_model, eff_text_vocab, bias=False)
            if eff_text_vocab > 0
            else None
        )
        # Iter 16 bekern-full Layer 3 UTF-8 byte embedding + text mode gate (None when bekern_full=False -> 0 legacy params)
        if c.bekern_full and eff_text_vocab > 0:
            _text_pad_idx = bekern_full.TEXT_PAD_ID if bekern_full.TEXT_PAD_ID < eff_text_vocab else None
            self.tok_emb_text: Optional[nn.Embedding] = nn.Embedding(
                eff_text_vocab,
                c.d_model,
                padding_idx=_text_pad_idx,
            )
            nn.init.normal_(self.tok_emb_text.weight, mean=0.0, std=0.02)
            if _text_pad_idx is not None:
                with torch.no_grad():
                    self.tok_emb_text.weight[_text_pad_idx].zero_()
        else:
            self.tok_emb_text = None
        if c.bekern_full:
            self.text_mode_gate: Optional[nn.Linear] = nn.Linear(c.d_model, 1, bias=True)
            nn.init.zeros_(self.text_mode_gate.weight)
            nn.init.constant_(self.text_mode_gate.bias, -2.0)
        else:
            self.text_mode_gate = None
        self._last_text_gate_prob: Optional[torch.Tensor] = None
        self._bekern_stage1_hooks: List[Any] = []
        self._stage1_frozen_slices: Dict[str, Tuple[int, int, torch.Tensor]] = {}
        self._warm_start_old_registers: int = 0

        n_extra_mtp = max(0, int(c.mtp_k) - 1)
        if c.use_chained_mtp:
            self.mtp_heads = nn.ModuleList([ChainedMTPHead(c.d_model) for _ in range(n_extra_mtp)])
        else:
            self.mtp_heads = nn.ModuleList([MTPHead(c.d_model) for _ in range(n_extra_mtp)])

        # 5. Optional BD3-LM + ReMDM-conf bidirectional intra-cell repair head (inference-capable)
        self.bd3_repair_head: Optional[BD3ReMDMRepairHead] = (
            BD3ReMDMRepairHead(
                d_model=c.d_model,
                d_rep=c.bd3_d_rep,
                n_heads=c.bd3_n_heads,
                d_ff=c.bd3_d_ff,
                n_layers=c.bd3_n_layers,
                block_size=c.bd3_block_size,
                dropout=c.dropout,
            )
            if c.use_bd3_repair_head
            else None
        )

        # 5b. Iter 37 opt-in 1-pass TagInsertEditorHead (inference-capable; None by default)
        if c.use_tag_insert_editor:
            from tag_insert_editor import TagInsertEditorHead

            self.tag_insert_editor: Optional[nn.Module] = TagInsertEditorHead(
                d_model=c.d_model,
                canvas_len=int(c.tag_insert_canvas_len),
                dropout=float(c.dropout),
            )
        else:
            self.tag_insert_editor = None

        # 6. EXP-DIFF-01: Optional clamped Kendall homoscedastic task-loss weights (training-only, 0% infer cost)
        self.task_weights: Optional[LearnableTaskWeights] = (
            LearnableTaskWeights() if c.learnable_task_weights else None
        )

        # 7. G11 GPU Model Visual Invariance (training-only, 0% infer/ONNX cost, all default None)
        if (
            float(c.g11_batch_fda_prob) > 0.0
            or float(c.g11_polarity_aug_prob) > 0.0
            or bool(c.g11_enable_style_adv_head)
        ):
            from visual_invariance_g11 import BatchFDA2d, OnlinePolarityAug, StyleAdversarialHead

            self.batch_fda: Optional[nn.Module] = (
                BatchFDA2d(
                    p=float(c.g11_batch_fda_prob),
                    beta_range=(float(c.g11_batch_fda_beta_min), float(c.g11_batch_fda_beta_max)),
                )
                if float(c.g11_batch_fda_prob) > 0.0
                else None
            )
            self.polarity_aug: Optional[nn.Module] = (
                OnlinePolarityAug(p_inv_on=float(c.g11_polarity_aug_prob))
                if float(c.g11_polarity_aug_prob) > 0.0
                else None
            )
            self.style_adv_head: Optional[nn.Module] = (
                StyleAdversarialHead(
                    d_model=c.d_model,
                    num_styles=int(c.g11_style_adv_num_classes),
                    hidden_dim=int(c.g11_style_adv_hidden_dim),
                    lambd=float(c.g11_style_adv_lambda),
                )
                if bool(c.g11_enable_style_adv_head)
                else None
            )
        else:
            self.batch_fda = None
            self.polarity_aug = None
            self.style_adv_head = None

    def strip_aux_heads(
        self,
        strip_mtp: bool = False,
        strip_text_head: Optional[bool] = None,
        strip_bd3: bool = False,
    ) -> "UniOMRv2Net":
        """Strip training-only layout, stroke-HOG, BD3, and text aux heads (and optionally MTP heads) for 0%-cost export."""
        self.sys_y_head = None
        keep_sys_count = (
            (not strip_mtp and bool(getattr(self.cfg, "use_prose_layout_head", False)))
            or (self.band_bias_alpha is not None and self.vprofile_struct_head is None)
        )
        if not keep_sys_count:
            self.sys_count_head = None
        self.sys_staff_bar_head = None
        if not (
            bool(getattr(self.cfg, "staff_geometry_field", False))
            or bool(getattr(self.cfg, "enable_vprofile_struct_head", False))
        ):
            self.staff_seg_head = None
        self.stroke_hog_head = None
        if hasattr(self, "task_weights"):
            self.task_weights = None
        if hasattr(self, "style_adv_head"):
            self.style_adv_head = None
        if hasattr(self, "batch_fda"):
            self.batch_fda = None
        if hasattr(self, "polarity_aug"):
            self.polarity_aug = None
        if strip_bd3 and hasattr(self, "bd3_repair_head"):
            delattr(self, "bd3_repair_head")
        do_strip_text = (not bool(self.cfg.bekern_full)) if strip_text_head is None else bool(strip_text_head)
        if do_strip_text:
            self.lm_head_text = None
        if strip_mtp:
            self.mtp_heads = nn.ModuleList()
            if hasattr(self.encoder, "prose_layout_head"):
                self.encoder.prose_layout_head = None
            self.upgear_head = None
            self.system_ribbon_head = None
            self.vertical_spatial_layout_head = None
            self.tag_insert_editor = None
        return self

    def attach_qat_int4(self, block_size: int = 32, enabled: bool = False) -> QATInt4ControllerV2:
        """Attach zero-schema-change Hybrid FP16/INT4 QAT controller."""
        return QATInt4ControllerV2(self, block_size=block_size, enabled=enabled)

    def _build_coord_moments_fg(
        self,
        router_info: Mapping[str, Any],
        y_range_norm: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Build FP32 foreground-masked spatial moments ``(B, K_mem, 5)`` = ``[x*m, y*m, x^2*m, y^2*m, m]``."""
        grid_hw = router_info.get("grid_hw")
        if grid_hw is None:
            return None
        h_p, w_p = max(1, int(grid_hw[0])), max(1, int(grid_hw[1]))
        rc = router_info.get("routed_coords")
        if rc is None:
            kept_idx = router_info.get("kept_idx")
            if kept_idx is None:
                return None
            dev = kept_idx.device
            ys = (kept_idx // w_p).to(torch.float32)
            xs = (kept_idx % w_p).to(torch.float32)
            rc = torch.stack((ys, xs), dim=-1)
            n_bg_fb = int(router_info.get("n_bg_summary", 0) or 0)
            if n_bg_fb > 0 and bool(router_info.get("kept_idx_ext") is not None):
                k_ext = router_info["kept_idx_ext"]
                if int(k_ext.shape[1]) > int(kept_idx.shape[1]):
                    pad_c = rc.new_zeros((rc.shape[0], int(k_ext.shape[1]) - int(kept_idx.shape[1]), 2))
                    rc = torch.cat((rc, pad_c), dim=1)
        rc_f = rc.to(torch.float32)
        B_rc, K_mem, _ = rc_f.shape
        y_norm = rc_f[..., 0] / float(max(1, h_p - 1))
        x_norm = rc_f[..., 1] / float(max(1, w_p - 1))
        if y_range_norm is not None:
            yr = y_range_norm.to(device=rc_f.device, dtype=torch.float32)
            if yr.ndim == 1:
                y0, y1 = yr[0], yr[1]
            else:
                y0 = yr[:, 0].view((-1,) + (1,) * (y_norm.ndim - 1))
                y1 = yr[:, 1].view((-1,) + (1,) * (y_norm.ndim - 1))
            y_norm = y0 + y_norm * (y1 - y0)
        x_norm = x_norm.clamp(0.0, 1.0)
        y_norm = y_norm.clamp(0.0, 1.0)

        n_bg = int(router_info.get("n_bg_summary", 0) or 0)
        enc_valid_len = router_info.get("enc_valid_len")
        pos = torch.arange(K_mem, device=rc_f.device, dtype=torch.long).unsqueeze(0)
        if enc_valid_len is not None:
            evl = enc_valid_len.to(device=rc_f.device, dtype=torch.long).view(B_rc, 1)
            k_fg = (evl - n_bg).clamp(min=0)
            m = (pos < k_fg).to(torch.float32)
        else:
            k_kept = int(router_info.get("k_kept", max(0, K_mem - n_bg)))
            m = (pos < k_kept).to(torch.float32).expand(B_rc, -1)

        xm = x_norm * m
        ym = y_norm * m
        return torch.stack((xm, ym, x_norm * xm, y_norm * ym, m), dim=-1)

    def encode_image(
        self,
        images: torch.Tensor,
        keep_ratio_override: Optional[float] = None,
        return_aux: Optional[bool] = None,
        scale_id: Optional[torch.Tensor] = None,
        y_range_norm: Optional[torch.Tensor] = None,
        content_hw_px: Optional[torch.Tensor] = None,
        return_prose: Optional[bool] = None,
        is_neg_control: Optional[torch.Tensor] = None,
        offline_polarity: Optional[torch.Tensor] = None,
        forced_router_state: Optional[Mapping[str, Any]] = None,
        jepa_fg_mask: Optional[torch.Tensor] = None,
        jepa_mask_token: Optional[torch.Tensor] = None,
        want_ca_xy_stats: bool = False,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Dict[str, Optional[torch.Tensor]], Dict[str, Any]]:
        """Encode arbitrary-resolution ``(B, 3, H, W)`` images into DeepStack ``mem_levels``."""
        want_aux = self.training if return_aux is None else bool(return_aux)
        if self.training and (not torch.onnx.is_in_onnx_export()):
            if getattr(self, "batch_fda", None) is not None:
                images = self.batch_fda(images, is_neg_control=is_neg_control)
            if getattr(self, "polarity_aug", None) is not None:
                images = self.polarity_aug(images, offline_polarity=offline_polarity)
        if self.backbone is None:
            # SigLIP2-NaFlex path: direct full-grid dynamic-aspect ViT encoding (zero InkTokenRouter)
            mem_levels, router_info = self.encoder(
                images, keep_ratio_override=keep_ratio_override
            )
            mem_final = mem_levels[-1]
            if self.coord_mlp is not None:
                coord_feat = self.coord_mlp(
                    router_info["kept_idx"],
                    grid_hw=router_info["grid_hw"],
                    n_bg_summary=int(router_info["n_bg_summary"]),
                    dtype=mem_final.dtype,
                    is_full_grid=bool(router_info.get("is_full_grid", True)),
                    kept_idx_ext=router_info.get("kept_idx_ext"),
                )
                router_info["coord_feat"] = coord_feat
            aux_enc: Dict[str, Optional[torch.Tensor]] = {
                "sys_count_pred": self.sys_count_head(mem_final) if (want_aux and self.sys_count_head is not None) else None,
                "staff_seg_logits": None,
                "stroke_hog_pred": None,
                "rect_dy": None,
                "vprofile_sys_pred": None,
                "vprofile_staves_pred": None,
            }
            if want_ca_xy_stats:
                cm_fg = self._build_coord_moments_fg(router_info, y_range_norm=y_range_norm)
                if cm_fg is not None:
                    router_info["coord_moments_fg"] = cm_fg
            return mem_levels, aux_enc, router_info

        need_vprofile = self.vprofile_struct_head is not None
        need_p2_pack = bool(getattr(self.cfg, "p2_subpatch_pack", False))
        need_geom_field = bool(getattr(self.cfg, "staff_geometry_field", False)) and isinstance(
            self.staff_seg_head, StaffGeometryField
        )
        need_upgear = getattr(self, "upgear_head", None) is not None
        need_sys_ribbon = getattr(self, "system_ribbon_head", None) is not None
        need_vertical_spatial = getattr(self, "vertical_spatial_layout_head", None) is not None
        prose_head = getattr(self.encoder, "prose_layout_head", None)
        want_prose = (not self.training) if return_prose is None else bool(return_prose)
        need_prose = (prose_head is not None) and want_prose
        need_pyramid = (
            need_vprofile
            or need_p2_pack
            or need_geom_field
            or need_prose
            or need_upgear
            or need_sys_ribbon
            or need_vertical_spatial
            or (
                want_aux and ((self.staff_seg_head is not None) or (self.stroke_hog_head is not None))
            )
        )

        if need_pyramid:
            feat_2d, p2, p3 = self.backbone(images, return_pyramid=True)
        else:
            feat_2d = self.backbone(images, return_pyramid=False)
            p2 = p3 = None

        seg_logits_for_vp: Optional[torch.Tensor] = None
        geom_4ch: Optional[torch.Tensor] = None
        if need_geom_field and p2 is not None and p3 is not None and isinstance(self.staff_seg_head, StaffGeometryField):
            seg_logits_for_vp, geom_4ch = self.staff_seg_head(p2, p3)

        mem_levels, router_info = self.encoder(
            feat_2d,
            images=images,
            keep_ratio_override=keep_ratio_override,
            p2=p2 if need_p2_pack else None,
            geom_4ch=geom_4ch,
            scale_id=scale_id,
            y_range_norm=y_range_norm,
            content_hw_px=content_hw_px,
            forced_router_state=forced_router_state,
            jepa_fg_mask=jepa_fg_mask,
            jepa_mask_token=jepa_mask_token,
        )
        mem_final = mem_levels[-1]

        if self.coord_mlp is not None:
            coord_feat = self.coord_mlp(
                router_info["kept_idx"],
                grid_hw=router_info["grid_hw"],
                n_bg_summary=int(router_info["n_bg_summary"]),
                dtype=mem_final.dtype,
                is_full_grid=bool(router_info.get("is_full_grid", False)),
                kept_idx_ext=router_info.get("kept_idx_ext"),
                coords=router_info.get("routed_coords"),
                y_range_norm=y_range_norm,
                coord_jitter=router_info.get("coord_jitter"),
            )
            if hasattr(self.encoder, "scale_id_coord_emb") and self.encoder.scale_id_coord_emb is not None:
                if scale_id is not None:
                    sid_c = (
                        scale_id.to(device=coord_feat.device, dtype=torch.long)
                        if isinstance(scale_id, torch.Tensor)
                        else torch.as_tensor(scale_id, device=coord_feat.device, dtype=torch.long)
                    )
                    if sid_c.ndim == 0:
                        sid_c = sid_c.expand(coord_feat.shape[0])
                    coord_feat = coord_feat + self.encoder.scale_id_coord_emb(sid_c).to(coord_feat.dtype).unsqueeze(1)
                else:
                    coord_feat = coord_feat + self.encoder.scale_id_coord_emb.weight[0].to(coord_feat.dtype).view(1, 1, -1)
            router_info["coord_feat"] = coord_feat

        aux_enc: Dict[str, Any] = {
            "sys_count_pred": None,
            "staff_seg_logits": None,
            "stroke_hog_pred": None,
            "rect_dy": self.backbone._last_rect_dy,
            "vprofile_sys_pred": None,
            "vprofile_staves_pred": None,
            "upgear_pred": None,
            "system_ribbons": None,
            "vertical_spatial_layout": None,
        }
        if seg_logits_for_vp is not None:
            if want_aux:
                aux_enc["staff_seg_logits"] = seg_logits_for_vp
        elif (want_aux or need_vprofile) and self.staff_seg_head is not None and p2 is not None and p3 is not None:
            seg_logits_for_vp = self.staff_seg_head(p2, p3)
            if want_aux:
                aux_enc["staff_seg_logits"] = seg_logits_for_vp
        if need_vprofile and p3 is not None:
            vp_sys, vp_staves = self.vprofile_struct_head(p3, seg_logits_for_vp)
            aux_enc["vprofile_sys_pred"] = vp_sys
            aux_enc["vprofile_staves_pred"] = vp_staves
            router_info["vprofile_sys_pred"] = vp_sys
            router_info["vprofile_staves_pred"] = vp_staves
        if (
            self.band_bias_alpha is not None
            or bool(getattr(self.cfg, "use_query_spatial_bias", False))
        ) and router_info.get("routed_coords") is not None:
            rc = router_info["routed_coords"]
            gh = max(1, int((router_info.get("grid_hw") or (1, 1))[0]))
            router_info["mem_y_norm"] = (
                rc[:, : mem_final.shape[1], 0].to(torch.float32) / float(max(1, gh - 1))
            ).clamp(0.0, 1.0)
        if p3 is not None:
            if getattr(self, "upgear_head", None) is not None:
                upgear_pred = self.upgear_head(
                    p3,
                    mem_final,
                    content_hw_px=content_hw_px,
                    enc_valid_mask=router_info.get("enc_valid_mask"),
                )
                aux_enc["upgear_pred"] = upgear_pred
                router_info["upgear_pred"] = upgear_pred
            if getattr(self, "system_ribbon_head", None) is not None:
                sys_ribbons = self.system_ribbon_head(p3, content_hw_px=content_hw_px)
                aux_enc["system_ribbons"] = sys_ribbons
                router_info["system_ribbons"] = sys_ribbons
            if getattr(self, "vertical_spatial_layout_head", None) is not None:
                vsl_out = self.vertical_spatial_layout_head(p3.detach(), content_hw_px=content_hw_px)
                aux_enc["vertical_spatial_layout"] = vsl_out
                router_info["vertical_spatial_layout"] = vsl_out
        if want_aux or (self.band_bias_alpha is not None and router_info.get("vprofile_sys_pred") is None):
            if self.sys_count_head is not None:
                sc_pred = self.sys_count_head(
                    mem_final,
                    routed_coords=router_info.get("routed_coords"),
                    grid_hw=router_info.get("grid_hw"),
                )
                router_info["sys_count_pred"] = sc_pred
                if want_aux:
                    aux_enc["sys_count_pred"] = sc_pred
        if want_aux:
            if self.stroke_hog_head is not None and p2 is not None:
                aux_enc["stroke_hog_pred"] = self.stroke_hog_head(p2)
            if (
                self.training
                and getattr(self, "style_adv_head", None) is not None
                and (not torch.onnx.is_in_onnx_export())
            ):
                aux_enc["style_adv_logits"] = self.style_adv_head(
                    mem_final, valid_mask=router_info.get("enc_valid_mask")
                )
        if need_prose and p3 is not None and prose_head is not None:
            eff_content_hw_px = content_hw_px
            if eff_content_hw_px is None:
                eff_content_hw_px = torch.tensor(
                    [[float(images.shape[2]), float(images.shape[3])]],
                    device=p3.device,
                    dtype=torch.float32,
                ).expand(p3.shape[0], 2)
            prose_out = prose_head(p3.detach(), content_hw_px=eff_content_hw_px)
            if not self.training:
                router_info["prose_layout_out"] = {
                    "heatmap": prose_out["heatmap"].detach().cpu(),
                    "boxes_norm": prose_out["boxes_norm"].detach().cpu(),
                    "orient_logits": prose_out["orient_logits"].detach().cpu(),
                    "content_hw_px": (int(images.shape[2]), int(images.shape[3])),
                }
            else:
                router_info["prose_layout_out"] = prose_out

        if want_ca_xy_stats:
            cm_fg = self._build_coord_moments_fg(router_info, y_range_norm=y_range_norm)
            if cm_fg is not None:
                router_info["coord_moments_fg"] = cm_fg

        return mem_levels, aux_enc, router_info

    def precompute_cross_kv(
        self,
        mem_levels: Any,
        coord_feat: Optional[torch.Tensor] = None,
        static_self_kv_capacity: Optional[int] = None,
    ) -> Any:
        """Precompute DeepStackFusion + cross-attention K/V once per page for cached decoding.

        When ``static_self_kv_capacity`` is provided (> 0 and not exporting ONNX), also
        pre-allocates ``StaticSelfKVCache`` buffers for every self-attention KV bank so
        decoding runs with zero ``torch.cat`` allocations and O(1) KV truncation.
        """
        if isinstance(mem_levels, (tuple, list)):
            mem_post_merger, mem_global_mid, mem_final = mem_levels
            level_mems: Optional[Tuple[torch.Tensor, torch.Tensor]] = (mem_post_merger, mem_global_mid)
        else:
            mem_final = mem_levels
            level_mems = None

        use_static_self = (
            static_self_kv_capacity is not None
            and int(static_self_kv_capacity) > 0
            and (not torch.onnx.is_in_onnx_export())
        )
        kv_dtype = _active_compute_dtype(self.tok_emb.weight) if use_static_self else mem_final.dtype
        B_kv = int(mem_final.shape[0])
        dev_kv = mem_final.device

        if self.cfg.use_yoco_cla:
            cross_banks: List[Tuple[torch.Tensor, torch.Tensor]] = []
            cross_v0: Optional[torch.Tensor] = None
            for bank_idx, prod_idx in enumerate(self.yoco_cross_banks):
                ds_idx = (
                    self.deepstack_bank_map[bank_idx]
                    if bank_idx < len(self.deepstack_bank_map)
                    else -1
                )
                if level_mems is not None and 0 <= ds_idx < len(self.deepstack_fusions):
                    bank_mem = self.deepstack_fusions[ds_idx](mem_final, level_mems[ds_idx])
                else:
                    bank_mem = mem_final
                ca = self.dec_layers[prod_idx].cross_attn
                k, v = ca.compute_kv(bank_mem, coord_feat=coord_feat, v0=cross_v0)
                if ca.use_diff_attn and (not torch.onnx.is_in_onnx_export()) and (not v.requires_grad):
                    ca._get_or_build_v12(v, gqa_unexpanded=(ca.use_native_gqa and ca.n_rep > 1))
                if bank_idx == 0:
                    cross_v0 = v
                cross_banks.append((k, v))
            if use_static_self:
                cap = int(static_self_kv_capacity)  # type: ignore[arg-type]
                self_banks_init: List[Any] = [
                    StaticSelfKVCache(
                        B_kv,
                        self.dec_layers[2 * bi].self_attn.n_kv_heads,
                        cap,
                        self.dec_layers[2 * bi].self_attn.head_dim,
                        device=dev_kv,
                        dtype=kv_dtype,
                    )
                    for bi in range(self._n_self_banks)
                ]
            else:
                self_banks_init = [None] * self._n_self_banks
            return {
                "self_banks": self_banks_init,
                "cross_banks": cross_banks,
            }

        past_kvs: List[Tuple[Any, Tuple[torch.Tensor, torch.Tensor]]] = []
        cross_v0_std: Optional[torch.Tensor] = None
        for idx, layer in enumerate(self.dec_layers):
            if level_mems is not None and idx < len(self.deepstack_fusions):
                layer_mem = self.deepstack_fusions[idx](mem_final, level_mems[idx])
            else:
                layer_mem = mem_final
            ca = layer.cross_attn
            k, v = ca.compute_kv(layer_mem, coord_feat=coord_feat, v0=cross_v0_std)
            if ca.use_diff_attn and (not torch.onnx.is_in_onnx_export()) and (not v.requires_grad):
                ca._get_or_build_v12(v, gqa_unexpanded=(ca.use_native_gqa and ca.n_rep > 1))
            if idx == 0:
                cross_v0_std = v
            if use_static_self:
                sa = layer.self_attn
                s_init: Any = StaticSelfKVCache(
                    B_kv,
                    sa.n_kv_heads,
                    int(static_self_kv_capacity),  # type: ignore[arg-type]
                    sa.head_dim,
                    device=dev_kv,
                    dtype=kv_dtype,
                )
            else:
                s_init = None
            past_kvs.append((s_init, (k, v)))
        return past_kvs

    def _decode_tokens_impl(
        self,
        tgt_ids: torch.Tensor,
        memory: Optional[Any],
        return_mtp: Optional[bool] = None,
        return_aux: Optional[bool] = None,
        past_kvs: Optional[Any] = None,
        use_cache: bool = False,
        apply_tok_dropout: bool = True,
        coord_feat: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        greedy_chain_mtp: bool = False,
        use_text_emb: bool = False,
        out_extra: Optional[Dict[str, Any]] = None,
        rope_positions: Optional[torch.Tensor] = None,
        rope_max_pos: Optional[int] = None,
        self_attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        List[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[Any],
    ]:
        _, T = tgt_ids.shape
        inp_ids = tgt_ids
        p_pn_drop = float(getattr(self.cfg, "part_name_drop_prob", 0.0))
        if (
            self.training
            and apply_tok_dropout
            and (self.cfg.tok_dropout > 0.0 or p_pn_drop > 0.0)
            and not use_cache
            and not use_text_emb
        ):
            pad_id = self.cfg.resolved_pad_id()
            bos_id = self.cfg.resolved_bos_id()
            eos_id = self.cfg.resolved_eos_id()
            sys_id = self.cfg.resolved_sys_id()
            if self.cfg.bekern_full:
                B_td, T_td = inp_ids.shape
                dev_td = inp_ids.device
                perturbed = inp_ids
                if self.cfg.tok_dropout > 0.0:
                    p_td = float(self.cfg.tok_dropout)
                    body_mask = bekern_full.compute_is_music_body_mask(inp_ids).to(
                        device=dev_td, dtype=torch.bool
                    )
                    is_pitch_lut, pitch_prev_lut, pitch_next_lut, is_dur_lut, dur_prev_lut, dur_next_lut = (
                        _get_plausible_tok_luts(int(self.cfg.vocab_size), dev_td)
                    )
                    clamped_ids = inp_ids.clamp(0, int(self.cfg.vocab_size) - 1)
                    prot_lut = _get_tok_dropout_protected_lut(
                        int(self.cfg.vocab_size), dev_td, is_bekern_full=True
                    )
                    is_protected = (
                        (inp_ids >= 0)
                        & (inp_ids < int(self.cfg.vocab_size))
                        & prot_lut[clamped_ids]
                    )
                    is_pitch = is_pitch_lut[clamped_ids]
                    is_dur = is_dur_lut[clamped_ids]
                    coin_dir = torch.rand((B_td, T_td), device=dev_td) < 0.5
                    pitch_repl = torch.where(coin_dir, pitch_next_lut[clamped_ids], pitch_prev_lut[clamped_ids])
                    dur_repl = torch.where(coin_dir, dur_next_lut[clamped_ids], dur_prev_lut[clamped_ids])
                    u_tok = torch.rand((B_td, T_td), device=dev_td)
                    pitch_drop = (u_tok < p_td) & body_mask & (~is_protected) & is_pitch
                    dur_drop = (u_tok < p_td) & body_mask & (~is_protected) & is_dur
                    perturbed = torch.where(pitch_drop, pitch_repl, perturbed)
                    perturbed = torch.where(dur_drop, dur_repl, perturbed)
                    # 25% budget: vectorized 2..6 token contiguous span copy from earlier in same sequence (0 CPU sync)
                    if T_td >= 4:
                        min_shift = min(6, max(2, T_td // 2))
                        max_shift = max(min_shift + 1, min(T_td, 49))
                        span_len = torch.randint(2, min(7, min_shift + 1), (B_td, 1), device=dev_td)
                        span_shift = torch.randint(min_shift, max_shift, (B_td, 1), device=dev_td)
                        pos = torch.arange(T_td, device=dev_td).unsqueeze(0)
                        p_start = min(0.5, (0.25 * p_td) / 4.0)
                        starts = (torch.rand((B_td, T_td), device=dev_td) < p_start) & (pos >= span_shift) & body_mask
                        span_mask = torch.zeros((B_td, T_td), device=dev_td, dtype=torch.bool)
                        for off in range(min(6, T_td)):
                            active_off = span_len > off
                            if off == 0:
                                span_mask = span_mask | (starts & active_off)
                            else:
                                shifted = F.pad(starts[:, :-off], (off, 0), value=False)
                                span_mask = span_mask | (shifted & active_off)
                        src_pos = (pos - span_shift).clamp(min=0)
                        src_toks = inp_ids.gather(1, src_pos)
                        src_body = body_mask.gather(1, src_pos)
                        span_mask = span_mask & body_mask & src_body & (~is_protected)
                        perturbed = torch.where(span_mask, src_toks, perturbed)
                # Optional <part_name> ... </text_span> payload masking (breaks "Clarinet" -> <transpose> shortcut; 0 CPU sync)
                if p_pn_drop > 0.0 and T_td >= 2:
                    pn_id = bekern_full.FULL_TOKEN_TO_ID.get("<part_name>", -1)
                    ts_close_id = int(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID)
                    if pn_id >= 0:
                        _, open_lut = bekern_full._get_body_luts(dev_td)
                        in_range = (inp_ids >= 0) & (inp_ids < int(bekern_full.FULL_VOCAB_SIZE))
                        safe_ids = inp_ids.clamp(0, int(bekern_full.FULL_VOCAB_SIZE) - 1)
                        pn_open = inp_ids == pn_id
                        any_open = in_range & open_lut[safe_ids]
                        ts_close = inp_ids == ts_close_id
                        ev = any_open | ts_close
                        pos_pn = torch.arange(T_td, device=dev_td, dtype=torch.long).unsqueeze(0).expand(B_td, T_td)
                        ev_pos = torch.where(ev, pos_pn, torch.full_like(pos_pn, -1)).cummax(dim=1).values
                        has_ev = ev_pos >= 0
                        ev_idx = ev_pos.clamp(min=0)
                        last_ev_is_pn = has_ev & pn_open.gather(1, ev_idx)
                        pn_payload = last_ev_is_pn & (~pn_open) & (~ts_close)
                        span_drop = (torch.rand((B_td, T_td), device=dev_td) < p_pn_drop).gather(1, ev_idx)
                        perturbed = torch.where(pn_payload & span_drop, torch.full_like(perturbed, pad_id), perturbed)
                inp_ids = perturbed
            elif self.cfg.tok_dropout > 0.0:
                music_end = self.cfg.resolved_music_vocab_end()
                v_td = int(self.cfg.vocab_size)
                prot_lut = _get_tok_dropout_protected_lut(
                    v_td, inp_ids.device, is_bekern_full=bool(self.cfg.bekern_full)
                )
                in_v_td = (inp_ids >= 0) & (inp_ids < v_td)
                is_prot_td = in_v_td & prot_lut[inp_ids.clamp(0, max(0, v_td - 1))]
                rand_toks = torch.randint(0, music_end, inp_ids.shape, device=inp_ids.device, dtype=inp_ids.dtype)
                drop_mask = (
                    (torch.rand_like(inp_ids, dtype=torch.float32) < self.cfg.tok_dropout)
                    & (~is_prot_td)
                    & (inp_ids != pad_id)
                    & (inp_ids != bos_id)
                    & (inp_ids != eos_id)
                    & (inp_ids != sys_id)
                    & (rand_toks != pad_id)
                    & (rand_toks != bos_id)
                    & (rand_toks != eos_id)
                    & (rand_toks != sys_id)
                )
                inp_ids = torch.where(drop_mask, rand_toks, inp_ids)

        if use_text_emb and self.tok_emb_text is not None:
            x = self.tok_emb_text(inp_ids)
        else:
            x = self.tok_emb(inp_ids)
        compute_dtype = _active_compute_dtype(x)
        if x.dtype != compute_dtype:
            x = x.to(dtype=compute_dtype)

        past_len = 0
        if isinstance(past_kvs, dict):
            sb0 = past_kvs["self_banks"][0] if past_kvs.get("self_banks") else None
            if sb0 is not None:
                past_len = sb0.seq_len if isinstance(sb0, StaticSelfKVCache) else int(sb0[0].shape[2])
        elif past_kvs is not None and len(past_kvs) > 0 and past_kvs[0] is not None and past_kvs[0][0] is not None:
            skv0 = past_kvs[0][0]
            past_len = skv0.seq_len if isinstance(skv0, StaticSelfKVCache) else int(skv0[0].shape[2])

        if rope_positions is not None:
            req_len = int(rope_max_pos) if rope_max_pos is not None else (int(rope_positions.max().item()) + 1)
            cos_all, sin_all = self.rope1d(req_len, device=x.device, dtype=compute_dtype)
            if rope_positions.ndim == 2:
                cos1d = cos_all[0, 0, rope_positions, :].unsqueeze(1)
                sin1d = sin_all[0, 0, rope_positions, :].unsqueeze(1)
            else:
                cos1d = cos_all[:, :, rope_positions, :]
                sin1d = sin_all[:, :, rope_positions, :]
        else:
            cos_all, sin_all = self.rope1d(past_len + T, device=x.device, dtype=compute_dtype)
            cos1d = cos_all[:, :, past_len : past_len + T, :]
            sin1d = sin_all[:, :, past_len : past_len + T, :]

        mem_final: Optional[torch.Tensor] = None
        level_mems: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if memory is not None:
            if isinstance(memory, (tuple, list)):
                mem_post_merger, mem_global_mid, mem_final = memory
                level_mems = (mem_post_merger, mem_global_mid)
            else:
                mem_final = memory

        bt = int(x.shape[0] * x.shape[1])
        _, dec_full_thr, dec_ffn_thr = _get_grad_ckpt_thresholds(x.device)
        can_dec_ckpt = self.cfg.grad_checkpoint and torch.is_grad_enabled() and (past_kvs is None) and (self_attn_mask is None)
        use_dec_full_ckpt = can_dec_ckpt and (bt > dec_full_thr)
        use_dec_ffn_ckpt = can_dec_ckpt and (dec_ffn_thr < bt <= dec_full_thr)

        new_past_kvs_out: Optional[Any] = None

        # EXP-V3-04: Precompute strictly causal normalized vertical distance^2 (B, 1, T, Lk) for soft band bias.
        # Uses detached encoder system-count estimate (NEVER future target sys_idx[:, -1:]!).
        band_d2: Optional[torch.Tensor] = None
        if (
            self.band_bias_alpha is not None
            and not use_text_emb
            and out_extra is not None
            and out_extra.get("mem_y_norm") is not None
        ):
            mem_y = out_extra["mem_y_norm"].to(device=x.device, dtype=torch.float32)  # (B, Lk)
            sys_id = self.cfg.resolved_sys_id()
            sys_idx = (tgt_ids == sys_id).cumsum(dim=1).to(torch.float32)  # (B, T)
            sys_off = out_extra.get("sys_emitted_offset")
            if sys_off is not None:
                sys_idx = sys_idx + sys_off.to(device=x.device, dtype=torch.float32).view(x.shape[0], 1)
            n_sys_src = out_extra.get("band_n_sys_est")
            if n_sys_src is None and out_extra.get("vprofile_struct") is not None:
                n_sys_src = out_extra["vprofile_struct"][0]
            if n_sys_src is not None:
                n_sys_est = n_sys_src.detach().to(device=x.device, dtype=torch.float32).view(x.shape[0], 1).clamp(min=1.0)
            else:
                n_sys_est = torch.full((x.shape[0], 1), 4.0, device=x.device, dtype=torch.float32)
            y_q = ((sys_idx + 0.5) / n_sys_est).clamp(0.0, 1.0)  # (B, T)
            sigma_y = (0.5 / n_sys_est).clamp(min=0.08, max=0.50).unsqueeze(-1)  # (B, 1, 1)
            band_d2 = ((y_q.unsqueeze(-1) - mem_y.unsqueeze(1)) / sigma_y).pow(2).unsqueeze(1)  # (B, 1, T, Lk)

        enc_valid_bool_4d: Optional[torch.Tensor] = None
        if out_extra is not None and out_extra.get("enc_valid_mask") is not None:
            evm = out_extra["enc_valid_mask"].to(device=x.device, dtype=torch.bool)
            if not bool(evm.all().item()):
                enc_valid_bool_4d = evm[:, None, None, :]  # (B, 1, 1, Lk)

        mem_y_norm_t: Optional[torch.Tensor] = None
        if (
            not use_text_emb
            and out_extra is not None
            and out_extra.get("mem_y_norm") is not None
        ):
            mem_y_norm_t = out_extra["mem_y_norm"].to(device=x.device, dtype=torch.float32)

        coord_moments_fg_t: Optional[torch.Tensor] = (
            out_extra.get("coord_moments_fg")
            if (not use_text_emb and out_extra is not None)
            else None
        )
        last_dec_idx = len(self.dec_layers) - 1

        def _combine_cross_mask(
            _bd2: Optional[torch.Tensor],
            _balpha: Optional[torch.Tensor],
            _ev_bool: Optional[torch.Tensor],
            _dtype: torch.dtype,
        ) -> Optional[torch.Tensor]:
            if _bd2 is not None and _balpha is not None:
                cm = (-(F.softplus(_balpha).view(1, -1, 1, 1) * _bd2)).to(_dtype)
                if _ev_bool is not None:
                    cm = cm.masked_fill(~_ev_bool, -1e4)
                return cm
            return _ev_bool

        def _band_cross_mask(layer_idx: int) -> Optional[torch.Tensor]:
            balpha = (
                self.band_bias_alpha[layer_idx]
                if (band_d2 is not None and self.band_bias_alpha is not None)
                else None
            )
            return _combine_cross_mask(band_d2, balpha, enc_valid_bool_4d, x.dtype)

        if self.cfg.use_yoco_cla:
            n_cross_banks = len(self.yoco_cross_banks)
            bank_mems: Optional[List[torch.Tensor]] = None
            if mem_final is not None:
                bank_mems = []
                for bi in range(n_cross_banks):
                    ds_idx = (
                        self.deepstack_bank_map[bi]
                        if bi < len(self.deepstack_bank_map)
                        else -1
                    )
                    if level_mems is not None and 0 <= ds_idx < len(self.deepstack_fusions):
                        bank_mems.append(self.deepstack_fusions[ds_idx](mem_final, level_mems[ds_idx]))
                    else:
                        bank_mems.append(mem_final)

            self_banks_in = past_kvs["self_banks"] if isinstance(past_kvs, dict) else [None] * self._n_self_banks
            cross_banks_in = past_kvs["cross_banks"] if isinstance(past_kvs, dict) else [None] * n_cross_banks
            new_self_banks: List[Any] = [None] * self._n_self_banks
            new_cross_banks: List[Any] = list(cross_banks_in)
            cur_self_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
            cur_cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
            self_v0: Optional[torch.Tensor] = None
            cross_v0: Optional[torch.Tensor] = None

            for idx, layer in enumerate(self.dec_layers):
                self_bank_idx = idx // 2
                cross_bank_idx = self._cross_bank_of_layer[idx]
                past_c = cross_banks_in[cross_bank_idx]
                layer_mem = None
                if layer.owns_cross_kv and past_c is None and bank_mems is not None:
                    layer_mem = bank_mems[cross_bank_idx]
                if use_cache:
                    layer_cross_mask = _band_cross_mask(idx)
                    x, self_kv_out, cross_kv_out, self_v_cur, cross_v_cur = layer(
                        x,
                        memory=layer_mem,
                        rope_cos=cos1d,
                        rope_sin=sin1d,
                        past_kv=(
                            self_banks_in[self_bank_idx] if layer.owns_self_kv else None,
                            past_c if layer.owns_cross_kv else None,
                        ),
                        use_cache=True,
                        coord_feat=coord_feat,
                        shared_self_kv=None if layer.owns_self_kv else cur_self_kv,
                        shared_cross_kv=None if layer.owns_cross_kv else cur_cross_kv,
                        self_v0=self_v0,
                        cross_v0=cross_v0,
                        return_bank_state=True,
                        self_attn_mask=self_attn_mask,
                        cross_attn_mask=layer_cross_mask,
                        mem_y_norm=mem_y_norm_t,
                        coord_moments_fg=(coord_moments_fg_t if idx == last_dec_idx else None),
                    )
                elif use_dec_full_ckpt:
                    ss_k = None if (layer.owns_self_kv or cur_self_kv is None) else cur_self_kv[0]
                    ss_v = None if (layer.owns_self_kv or cur_self_kv is None) else cur_self_kv[1]
                    sc_k = None if (layer.owns_cross_kv or cur_cross_kv is None) else cur_cross_kv[0]
                    sc_v = None if (layer.owns_cross_kv or cur_cross_kv is None) else cur_cross_kv[1]
                    sc_v12 = (
                        None
                        if (layer.owns_cross_kv or cur_cross_kv is None or len(cur_cross_kv) < 3)
                        else cur_cross_kv[2]
                    )
                    sc_k12_pad = (
                        None
                        if (layer.owns_cross_kv or cur_cross_kv is None or len(cur_cross_kv) < 4)
                        else cur_cross_kv[3]
                    )
                    band_alpha_l = self.band_bias_alpha[idx] if (band_d2 is not None and self.band_bias_alpha is not None) else None

                    def _run_yoco_layer(
                        _x: torch.Tensor,
                        _mem: Optional[torch.Tensor],
                        _c1d: torch.Tensor,
                        _s1d: torch.Tensor,
                        _cf: Optional[torch.Tensor],
                        _ssk: Optional[torch.Tensor],
                        _ssv: Optional[torch.Tensor],
                        _sck: Optional[torch.Tensor],
                        _scv: Optional[torch.Tensor],
                        _scv12: Optional[torch.Tensor],
                        _sck12p: Optional[torch.Tensor],
                        _sv0: Optional[torch.Tensor],
                        _cv0: Optional[torch.Tensor],
                        _bd2: Optional[torch.Tensor],
                        _balpha: Optional[torch.Tensor],
                        _ev_bool: Optional[torch.Tensor],
                        _myn: Optional[torch.Tensor],
                        _layer: GQADecoderLayer = layer,
                    ) -> Any:
                        _ss = (_ssk, _ssv) if (_ssk is not None and _ssv is not None) else None
                        if _sck is not None and _scv is not None:
                            if _scv12 is not None and _sck12p is not None:
                                _sc: Any = (_sck, _scv, _scv12, _sck12p)
                            elif _scv12 is not None:
                                _sc = (_sck, _scv, _scv12)
                            else:
                                _sc = (_sck, _scv)
                        else:
                            _sc = None
                        _cmask = _combine_cross_mask(_bd2, _balpha, _ev_bool, _x.dtype)
                        return _layer(
                            _x,
                            _mem,
                            _c1d,
                            _s1d,
                            coord_feat=_cf,
                            shared_self_kv=_ss,
                            shared_cross_kv=_sc,
                            self_v0=_sv0,
                            cross_v0=_cv0,
                            return_bank_state=True,
                            cross_attn_mask=_cmask,
                            mem_y_norm=_myn,
                        )

                    x, self_kv_out, cross_kv_out, self_v_cur, cross_v_cur = _ckpt_call(
                        layer,
                        _run_yoco_layer,
                        x,
                        layer_mem,
                        cos1d,
                        sin1d,
                        coord_feat,
                        ss_k,
                        ss_v,
                        sc_k,
                        sc_v,
                        sc_v12,
                        sc_k12_pad,
                        self_v0,
                        cross_v0,
                        band_d2,
                        band_alpha_l,
                        enc_valid_bool_4d,
                        mem_y_norm_t,
                    )
                else:
                    layer_cross_mask = _band_cross_mask(idx)
                    x, self_kv_out, cross_kv_out, self_v_cur, cross_v_cur = layer(
                        x,
                        memory=layer_mem,
                        rope_cos=cos1d,
                        rope_sin=sin1d,
                        past_kv=(
                            (
                                self_banks_in[self_bank_idx] if layer.owns_self_kv else None,
                                past_c if layer.owns_cross_kv else None,
                            )
                            if past_kvs is not None
                            else None
                        ),
                        checkpoint_ffn=use_dec_ffn_ckpt,
                        coord_feat=coord_feat,
                        shared_self_kv=None if layer.owns_self_kv else cur_self_kv,
                        shared_cross_kv=None if layer.owns_cross_kv else cur_cross_kv,
                        self_v0=self_v0,
                        cross_v0=cross_v0,
                        return_bank_state=True,
                        self_attn_mask=self_attn_mask,
                        cross_attn_mask=layer_cross_mask,
                        mem_y_norm=mem_y_norm_t,
                        coord_moments_fg=(coord_moments_fg_t if idx == last_dec_idx else None),
                    )

                if layer.owns_self_kv:
                    cur_self_kv = self_kv_out
                    sb_in = self_banks_in[self_bank_idx]
                    new_self_banks[self_bank_idx] = (
                        sb_in if (use_cache and isinstance(sb_in, StaticSelfKVCache)) else self_kv_out
                    )
                    if idx == 0:
                        self_v0 = self_v_cur
                if layer.owns_cross_kv:
                    cur_cross_kv = cross_kv_out
                    new_cross_banks[cross_bank_idx] = (
                        (cross_kv_out[0], cross_kv_out[1]) if cross_kv_out is not None else None
                    )
                    if idx == 0:
                        cross_v0 = cross_v_cur

            if use_cache:
                new_past_kvs_out = {"self_banks": new_self_banks, "cross_banks": new_cross_banks}
            elif out_extra is not None and self.cfg.bekern_full and not use_text_emb:
                out_extra["music_past_kvs"] = {
                    "self_banks": [
                        (kv[0].detach(), kv[1].detach()) if kv is not None else None
                        for kv in new_self_banks
                    ],
                    # Keep cross_banks attached so Layer-3 text gradients flow to vision encoder & router.
                    "cross_banks": [
                        (kv[0], kv[1]) if kv is not None else None
                        for kv in new_cross_banks
                    ],
                }
        else:
            new_past_kvs: List[Any] = []
            want_music_kv = (
                (not use_cache)
                and (out_extra is not None)
                and self.cfg.bekern_full
                and (not use_text_emb)
            )
            for idx, layer in enumerate(self.dec_layers):
                layer_past = past_kvs[idx] if past_kvs is not None else None
                need_cross_kv = (layer_past is None) or (layer_past[1] is None)
                if (not need_cross_kv) or (mem_final is None):
                    layer_mem = None
                elif level_mems is not None and idx < len(self.deepstack_fusions):
                    layer_mem = self.deepstack_fusions[idx](mem_final, level_mems[idx])
                else:
                    layer_mem = mem_final
                if use_cache:
                    layer_cross_mask = _band_cross_mask(idx)
                    x, layer_kv = layer(
                        x, memory=layer_mem, rope_cos=cos1d, rope_sin=sin1d,
                        past_kv=layer_past, use_cache=True, coord_feat=coord_feat,
                        self_attn_mask=self_attn_mask,
                        cross_attn_mask=layer_cross_mask,
                        mem_y_norm=mem_y_norm_t,
                        coord_moments_fg=(coord_moments_fg_t if idx == last_dec_idx else None),
                    )
                    if layer_past is not None and isinstance(layer_past[0], StaticSelfKVCache):
                        new_past_kvs.append((layer_past[0], layer_kv[1]))
                    else:
                        new_past_kvs.append(layer_kv)
                elif use_dec_full_ckpt:
                    band_alpha_l = self.band_bias_alpha[idx] if (band_d2 is not None and self.band_bias_alpha is not None) else None
                    if want_music_kv:
                        def _run_std_layer_kv(
                            _x: torch.Tensor,
                            _m: Optional[torch.Tensor],
                            _c: torch.Tensor,
                            _s: torch.Tensor,
                            _cf: Optional[torch.Tensor],
                            _bd2: Optional[torch.Tensor],
                            _balpha: Optional[torch.Tensor],
                            _ev_bool: Optional[torch.Tensor],
                            _myn: Optional[torch.Tensor],
                            _l: GQADecoderLayer = layer,
                        ) -> Any:
                            _cmask = _combine_cross_mask(_bd2, _balpha, _ev_bool, _x.dtype)
                            _out, (_skv, _ckv) = _l(
                                _x,
                                memory=_m,
                                rope_cos=_c,
                                rope_sin=_s,
                                use_cache=True,
                                coord_feat=_cf,
                                cross_attn_mask=_cmask,
                                mem_y_norm=_myn,
                            )
                            return _out, _skv[0], _skv[1], _ckv[0], _ckv[1]

                        x, _sk, _sv, _ck, _cv = _ckpt_call(
                            layer,
                            _run_std_layer_kv,
                            x,
                            layer_mem,
                            cos1d,
                            sin1d,
                            coord_feat,
                            band_d2,
                            band_alpha_l,
                            enc_valid_bool_4d,
                            mem_y_norm_t,
                        )
                        new_past_kvs.append(((_sk.detach(), _sv.detach()), (_ck, _cv)))
                    else:
                        def _run_std_layer(
                            _x: torch.Tensor,
                            _m: Optional[torch.Tensor],
                            _c: torch.Tensor,
                            _s: torch.Tensor,
                            _cf: Optional[torch.Tensor],
                            _bd2: Optional[torch.Tensor],
                            _balpha: Optional[torch.Tensor],
                            _ev_bool: Optional[torch.Tensor],
                            _myn: Optional[torch.Tensor],
                            _l: GQADecoderLayer = layer,
                        ) -> Any:
                            _cmask = _combine_cross_mask(_bd2, _balpha, _ev_bool, _x.dtype)
                            return _l(_x, _m, _c, _s, coord_feat=_cf, cross_attn_mask=_cmask, mem_y_norm=_myn)

                        x = _ckpt_call(
                            layer,
                            _run_std_layer,
                            x,
                            layer_mem,
                            cos1d,
                            sin1d,
                            coord_feat,
                            band_d2,
                            band_alpha_l,
                            enc_valid_bool_4d,
                            mem_y_norm_t,
                        )
                elif want_music_kv:
                    layer_cross_mask = _band_cross_mask(idx)
                    x, layer_kv = layer(
                        x, memory=layer_mem, rope_cos=cos1d, rope_sin=sin1d,
                        past_kv=layer_past, use_cache=True, coord_feat=coord_feat,
                        self_attn_mask=self_attn_mask,
                        cross_attn_mask=layer_cross_mask,
                        mem_y_norm=mem_y_norm_t,
                        coord_moments_fg=(coord_moments_fg_t if idx == last_dec_idx else None),
                    )
                    if layer_past is not None and isinstance(layer_past[0], StaticSelfKVCache):
                        new_past_kvs.append((layer_past[0], layer_kv[1]))
                    else:
                        new_past_kvs.append(layer_kv)
                else:
                    layer_cross_mask = _band_cross_mask(idx)
                    x = layer(
                        x, memory=layer_mem, rope_cos=cos1d, rope_sin=sin1d,
                        past_kv=layer_past,
                        checkpoint_ffn=use_dec_ffn_ckpt, coord_feat=coord_feat,
                        self_attn_mask=self_attn_mask,
                        cross_attn_mask=layer_cross_mask,
                        mem_y_norm=mem_y_norm_t,
                        coord_moments_fg=(coord_moments_fg_t if idx == last_dec_idx else None),
                    )
            if use_cache:
                new_past_kvs_out = new_past_kvs
            elif want_music_kv:
                out_extra["music_past_kvs"] = [
                    (
                        (entry[0][0].detach(), entry[0][1].detach()) if entry[0] is not None else None,
                        (entry[1][0], entry[1][1]) if entry[1] is not None else None,
                    )
                    if entry is not None
                    else None
                    for entry in new_past_kvs
                ]

        if coord_moments_fg_t is not None and out_extra is not None and last_dec_idx >= 0:
            out_extra["ca_xy_stats"] = getattr(self.dec_layers[last_dec_idx].cross_attn, "_last_ca_xy_stats", None)

        h = self.dec_norm(x)
        defer_lm_head = bool(out_extra is not None and out_extra.get("defer_lm_head", False))
        if out_extra is not None and (bool(out_extra.get("want_dec_h", False)) or defer_lm_head):
            out_extra["dec_h"] = h

        want_mtp = self.training if return_mtp is None else bool(return_mtp)
        mtp_logits_stacked: Optional[torch.Tensor] = None
        if defer_lm_head:
            logits = None  # type: ignore[assignment]
            mtp_logits = []
        elif want_mtp and len(self.mtp_heads) > 0:
            if self.cfg.use_chained_mtp:
                B_t, T_t = tgt_ids.shape
                pad_id = self.cfg.resolved_pad_id()
                if (not greedy_chain_mtp) and (targets is not None):
                    n_mtp_h = len(self.mtp_heads)
                    targets_ext = (
                        F.pad(targets, (0, n_mtp_h - 1), value=pad_id)
                        if n_mtp_h > 1
                        else targets
                    )
                    ext_emb = self.tok_emb(targets_ext).to(h.dtype)
                    h_states: List[torch.Tensor] = [h]
                    h_prev = h
                    for k_idx, head in enumerate(self.mtp_heads):
                        next_emb = ext_emb[:, k_idx : k_idx + T_t, :]
                        h_k = head(h_prev, next_emb)
                        h_states.append(h_k)
                        h_prev = h_k
                    all_logits_4d = self.lm_head(torch.cat(h_states, dim=0)).view(1 + n_mtp_h, B_t, T_t, -1)
                    logits = all_logits_4d[0]
                    mtp_logits_stacked = all_logits_4d[1:]
                    mtp_logits = list(mtp_logits_stacked.unbind(0))
                else:
                    logits = self.lm_head(h)
                    mtp_logits = []
                    h_prev = h
                    prev_logits = logits
                    for head in self.mtp_heads:
                        next_tok = prev_logits.detach().argmax(dim=-1)
                        next_emb = self.tok_emb(next_tok).to(h_prev.dtype)
                        h_k = head(h_prev, next_emb)
                        logits_k = self.lm_head(h_k)
                        mtp_logits.append(logits_k)
                        h_prev = h_k
                        prev_logits = logits_k
            else:
                can_fuse_mtp = (
                    _HAS_F_RMS_NORM
                    and (not torch.onnx.is_in_onnx_export())
                    and all(
                        (head.proj.bias is None) and (not _is_qat_linear_active(head.proj))
                        for head in self.mtp_heads
                    )
                )
                if can_fuse_mtp:
                    eps0 = float(self.mtp_heads[0].norm.eps)
                    if all(float(head.norm.eps) == eps0 for head in self.mtp_heads):
                        B_h, T_h, D_h = h.shape
                        if h.dtype in (torch.bfloat16, torch.float16):
                            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                                h_unit = F.rms_norm(h, (D_h,), None, eps0)
                        else:
                            h_unit = F.rms_norm(h, (D_h,), None, eps0)
                        w_mtp = torch.cat(
                            [head.proj.weight * head.norm.weight.unsqueeze(0) for head in self.mtp_heads],
                            dim=0,
                        )
                        mtp_h = h.unsqueeze(0) + F.silu(
                            F.linear(h_unit, w_mtp)
                            .view(B_h, T_h, len(self.mtp_heads), D_h)
                            .permute(2, 0, 1, 3)
                        )
                        all_h = torch.cat((h.unsqueeze(0), mtp_h), dim=0)
                    else:
                        all_h = torch.stack([h, *(head(h) for head in self.mtp_heads)], dim=0)
                else:
                    all_h = torch.stack([h, *(head(h) for head in self.mtp_heads)], dim=0)
                all_logits = self.lm_head(all_h)
                logits = all_logits[0]
                mtp_logits_stacked = all_logits[1:]
                mtp_logits = list(mtp_logits_stacked.unbind(0))
        else:
            logits = self.lm_head(h)
            mtp_logits = []

        if out_extra is not None and mtp_logits_stacked is not None:
            out_extra["mtp_logits_stacked"] = mtp_logits_stacked

        want_aux = self.training if return_aux is None else bool(return_aux)
        sys_y_pred: Optional[torch.Tensor] = None
        text_logits: Optional[torch.Tensor] = None
        if self.cfg.bekern_full and self.text_mode_gate is not None and not use_text_emb:
            if use_cache:
                with torch.no_grad():
                    _gate_seq = torch.sigmoid(self.text_mode_gate(h.detach())).squeeze(-1)
                    self._last_text_gate_probs_seq = _gate_seq
                    self._last_text_gate_prob = _gate_seq[:, -1]
            elif out_extra is not None:
                out_extra["text_gate_logits"] = self.text_mode_gate(h.detach()).squeeze(-1)
        if out_extra is not None:
            out_extra["h_last"] = h[:, -1:, :]
        if use_text_emb and self.lm_head_text is not None:
            text_logits = self.lm_head_text(h)
        elif want_aux or (out_extra is not None and bool(out_extra.get("want_sys_y", False))):
            if self.sys_y_head is not None:
                sys_y_pred = self.sys_y_head(h)
            if want_aux and not use_cache:
                if self.sys_staff_bar_head is not None and out_extra is not None:
                    out_extra["sys_staff_bar_pred"] = self.sys_staff_bar_head(h)
                if self.lm_head_text is not None and not self.cfg.bekern_full:
                    text_logits = self.lm_head_text(h)

        if (
            self.eos_progress_gate is not None
            and not use_text_emb
            and out_extra is not None
            and out_extra.get("vprofile_struct") is not None
        ):
            vp_sys_hat, vp_staves_hat = out_extra["vprofile_struct"]
            eos_id = self.cfg.resolved_eos_id()
            sys_id = self.cfg.resolved_sys_id()
            staff_tok_id = (
                bekern_full.FULL_TOKEN_TO_ID.get("<staff-def>")
                if self.cfg.bekern_full
                else None
            )
            delta_eos = self.eos_progress_gate(
                h,
                tgt_ids,
                vp_sys_hat,
                vp_staves_hat,
                sys_id=sys_id,
                staff_id=staff_tok_id,
                sys_emitted_offset=out_extra.get("sys_emitted_offset"),
                staves_emitted_offset=out_extra.get("staves_emitted_offset"),
            )
            if defer_lm_head:
                out_extra["delta_eos"] = delta_eos
            else:
                eos_idx = torch.tensor([int(eos_id)], device=logits.device, dtype=torch.long)
                logits = logits.index_add(-1, eos_idx, delta_eos.unsqueeze(-1).to(logits.dtype))

        return logits, mtp_logits, sys_y_pred, text_logits, new_past_kvs_out

    def decode_tokens(
        self,
        tgt_ids: torch.Tensor,
        memory: Optional[Any],
        return_mtp: Optional[bool] = None,
        return_aux: Optional[bool] = None,
        past_kvs: Optional[Any] = None,
        use_cache: bool = False,
        apply_tok_dropout: bool = True,
        coord_feat: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        greedy_chain_mtp: bool = False,
    ) -> Any:
        """Run causal GQA decoder over ``tgt_ids`` ``(B, T)`` conditioned on DeepStack ``mem_levels`` or tensor ``memory``."""
        logits, mtp_logits, sys_y_pred, _text_logits, new_past_kvs = self._decode_tokens_impl(
            tgt_ids,
            memory,
            return_mtp=return_mtp,
            return_aux=return_aux,
            past_kvs=past_kvs,
            use_cache=use_cache,
            apply_tok_dropout=apply_tok_dropout,
            coord_feat=coord_feat,
            targets=targets,
            greedy_chain_mtp=greedy_chain_mtp,
        )
        if use_cache:
            return logits, mtp_logits, new_past_kvs
        return logits, mtp_logits, sys_y_pred

    def should_emit_text(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(emit_mask, p_text)`` using ``text_mode_gate`` and ``mode_gate_conf_thresh`` (Mitigation #5)."""
        if self.text_mode_gate is not None:
            p_text = torch.sigmoid(self.text_mode_gate(h.detach())).squeeze(-1)
        else:
            p_text = torch.ones(h.shape[:-1], device=h.device, dtype=h.dtype)
        emit_mask = p_text >= float(self.cfg.mode_gate_conf_thresh)
        return emit_mask, p_text

    @torch.no_grad()
    def draft_mtp_tokens(self, h_last: torch.Tensor, cur_tok_id: int) -> List[int]:
        """Speculatively draft up to ``len(mtp_heads)`` tokens with MTP-4 mode-switch guard (Mitigation #6).

        When ``cfg.bekern_full`` is True, speculative drafting is immediately disabled if
        ``cur_tok_id`` is a Layer 3 mode-switch token, and stops before emitting any drafted
        token that satisfies ``bekern_full.is_mode_switch_token(tok)``.
        """
        if len(self.mtp_heads) == 0:
            return []
        cur_id = int(cur_tok_id)
        if self.cfg.bekern_full and bekern_full.is_mode_switch_token(cur_id):
            return []

        if h_last.ndim == 1:
            h_cur = h_last.unsqueeze(0).unsqueeze(0)
        elif h_last.ndim == 2:
            h_cur = h_last.unsqueeze(1)
        else:
            h_cur = h_last[:, -1:, :]

        drafted: List[int] = []
        h_prev = h_cur
        prev_tok = torch.tensor([[cur_id]], device=h_cur.device, dtype=torch.long)
        for head in self.mtp_heads:
            if self.cfg.use_chained_mtp:
                next_emb = self.tok_emb(prev_tok).to(h_prev.dtype)
                h_k = head(h_prev, next_emb)
            else:
                h_k = head(h_cur)
            logits_k = self.lm_head(h_k)
            tok_k = int(logits_k[0, -1, :].argmax(dim=-1).item())
            if self.cfg.bekern_full and bekern_full.is_mode_switch_token(tok_k):
                break
            drafted.append(tok_k)
            h_prev = h_k
            prev_tok = torch.tensor([[tok_k]], device=h_cur.device, dtype=torch.long)
        return drafted

    def _slice_mem_batch(self, mem: Any, b: int) -> Any:
        if isinstance(mem, tuple):
            return tuple(m[b : b + 1] for m in mem)
        if isinstance(mem, list):
            return [m[b : b + 1] for m in mem]
        return mem[b : b + 1]

    _UTF8_INVALID_MASK_CACHE: Dict[Tuple[int, int, bool, int, int], torch.Tensor] = {}

    def _slice_past_kvs_batch(self, past_kvs: Any, b: int) -> Any:
        """Return zero-copy single-sample ``b`` view of ``past_kvs``.

        Safe for both standard ``(k, v)`` caches (strictly functional ``torch.cat``)
        and ``StaticSelfKVCache`` caches:
          - For ``B == 1`` (``b == 0``), returns the live ``StaticSelfKVCache``
            objects directly; ``_decode_utf8_text_span`` records ``seq_len`` on
            entry and resets it in a ``finally:`` block on exit (O(1), zero copy).
          - For ``B > 1``, slices ``StaticSelfKVCache`` into read-only zero-copy
            ``(k_b, v_b)`` tensor views so single-row text decoding never mutates
            other batch rows.
        """
        if past_kvs is None:
            return None
        if isinstance(past_kvs, dict):
            self_banks = past_kvs["self_banks"]
            cross_banks = past_kvs["cross_banks"]
            if b == 0:
                ref_kv = next((kv for kv in cross_banks if kv is not None), None)
                if ref_kv is None:
                    ref_kv = next((kv for kv in self_banks if kv is not None), None)
                ref_b = (
                    ref_kv.batch_size
                    if isinstance(ref_kv, StaticSelfKVCache)
                    else (int(ref_kv[0].shape[0]) if ref_kv is not None else 0)
                )
                if ref_b == 1:
                    return {
                        "self_banks": list(self_banks),
                        "cross_banks": cross_banks,
                    }
            return {
                "self_banks": [
                    (
                        kv.k_buf[b : b + 1, :, : kv.seq_len, :],
                        kv.v_buf[b : b + 1, :, : kv.seq_len, :],
                    )
                    if isinstance(kv, StaticSelfKVCache)
                    else ((kv[0][b : b + 1], kv[1][b : b + 1]) if kv is not None else None)
                    for kv in self_banks
                ],
                "cross_banks": [
                    (kv[0][b : b + 1], kv[1][b : b + 1]) if kv is not None else None
                    for kv in cross_banks
                ],
            }
        if b == 0:
            ref_b_std = 0
            for entry in past_kvs:
                if entry is not None:
                    skv, ckv = entry
                    if ckv is not None:
                        ref_b_std = int(ckv[0].shape[0])
                        break
                    if skv is not None:
                        ref_b_std = skv.batch_size if isinstance(skv, StaticSelfKVCache) else int(skv[0].shape[0])
                        break
            if ref_b_std == 1:
                return list(past_kvs)
        sliced: List[Any] = []
        for entry in past_kvs:
            if entry is None:
                sliced.append(None)
            else:
                skv, ckv = entry
                if isinstance(skv, StaticSelfKVCache):
                    s_out: Any = (
                        skv.k_buf[b : b + 1, :, : skv.seq_len, :],
                        skv.v_buf[b : b + 1, :, : skv.seq_len, :],
                    )
                else:
                    s_out = (skv[0][b : b + 1], skv[1][b : b + 1]) if skv is not None else None
                c_out = (ckv[0][b : b + 1], ckv[1][b : b + 1]) if ckv is not None else None
                sliced.append((s_out, c_out))
        return sliced

    def _slice_music_kvs_batch(self, past_kvs: Any, b: int) -> Tuple[Any, int]:
        """Return zero-copy single-sample ``b`` view of ``music_past_kvs`` and its ``T_music`` length."""
        if past_kvs is None:
            return None, 0
        if isinstance(past_kvs, dict):
            sb0 = past_kvs["self_banks"][0] if past_kvs.get("self_banks") else None
            t_music = int(sb0[0].shape[2]) if sb0 is not None else 0
            return (
                {
                    "self_banks": [
                        (kv[0][b : b + 1], kv[1][b : b + 1]) if kv is not None else None
                        for kv in past_kvs["self_banks"]
                    ],
                    "cross_banks": [
                        (kv[0][b : b + 1], kv[1][b : b + 1]) if kv is not None else None
                        for kv in past_kvs["cross_banks"]
                    ],
                },
                t_music,
            )
        t_music = 0
        sliced: List[Any] = []
        for entry in past_kvs:
            if entry is None:
                sliced.append(None)
            else:
                skv, ckv = entry
                if skv is not None and t_music == 0:
                    t_music = int(skv[0].shape[2])
                s_out = (skv[0][b : b + 1], skv[1][b : b + 1]) if skv is not None else None
                c_out = (ckv[0][b : b + 1], ckv[1][b : b + 1]) if ckv is not None else None
                sliced.append((s_out, c_out))
        return sliced, t_music

    @staticmethod
    def _detach_past_kvs(past_kvs: Any) -> Any:
        """Detach all tensor leaves in YOCO-dict or per-layer-list ``past_kvs``."""
        if past_kvs is None:
            return None
        if isinstance(past_kvs, dict):
            return {
                k: [
                    tuple(t.detach() if isinstance(t, torch.Tensor) else t for t in kv)
                    if kv is not None
                    else None
                    for kv in v
                ]
                for k, v in past_kvs.items()
            }
        out: List[Any] = []
        for entry in past_kvs:
            if entry is None:
                out.append(None)
            else:
                skv, ckv = entry
                s_det = tuple(t.detach() if isinstance(t, torch.Tensor) else t for t in skv) if skv is not None else None
                c_det = tuple(t.detach() if isinstance(t, torch.Tensor) else t for t in ckv) if ckv is not None else None
                out.append((s_det, c_det))
        return out

    def _select_music_kvs_batch(
        self,
        past_kvs: Any,
        indices: List[int],
        idx_t: Optional[torch.Tensor] = None,
    ) -> Tuple[Any, int]:
        """Select batch rows ``indices`` from ``music_past_kvs`` (zero-copy when full or single-row)."""
        if past_kvs is None:
            return None, 0
        if isinstance(past_kvs, dict):
            sb0 = past_kvs["self_banks"][0] if past_kvs.get("self_banks") else None
            total_b = int(sb0[0].shape[0]) if sb0 is not None else 0
            t_music = int(sb0[0].shape[2]) if sb0 is not None else 0
            if len(indices) == total_b and indices == list(range(total_b)):
                return past_kvs, t_music
            if len(indices) == 1:
                return self._slice_music_kvs_batch(past_kvs, indices[0])
            if idx_t is None:
                ref = sb0[0] if sb0 is not None else past_kvs["cross_banks"][0][0]
                idx_t = torch.tensor(indices, device=ref.device, dtype=torch.long)
            return (
                {
                    "self_banks": [
                        (kv[0].index_select(0, idx_t), kv[1].index_select(0, idx_t)) if kv is not None else None
                        for kv in past_kvs["self_banks"]
                    ],
                    "cross_banks": [
                        (kv[0].index_select(0, idx_t), kv[1].index_select(0, idx_t)) if kv is not None else None
                        for kv in past_kvs["cross_banks"]
                    ],
                },
                t_music,
            )
        total_b = 0
        t_music = 0
        ref_t: Optional[torch.Tensor] = None
        for entry in past_kvs:
            if entry is not None and entry[0] is not None:
                ref_t = entry[0][0]
                total_b = int(ref_t.shape[0])
                t_music = int(ref_t.shape[2])
                break
        if len(indices) == total_b and indices == list(range(total_b)):
            return past_kvs, t_music
        if len(indices) == 1:
            return self._slice_music_kvs_batch(past_kvs, indices[0])
        if idx_t is None:
            assert ref_t is not None
            idx_t = torch.tensor(indices, device=ref_t.device, dtype=torch.long)
        selected: List[Any] = []
        for entry in past_kvs:
            if entry is None:
                selected.append(None)
            else:
                skv, ckv = entry
                s_out = (skv[0].index_select(0, idx_t), skv[1].index_select(0, idx_t)) if skv is not None else None
                c_out = (ckv[0].index_select(0, idx_t), ckv[1].index_select(0, idx_t)) if ckv is not None else None
                selected.append((s_out, c_out))
        return selected, t_music

    def _slice_music_prefix_kvs(self, past_kvs: Any, b: int, end_pos: int) -> Any:
        """Slice single-sample ``b`` music-stream KV prefix through ``[:end_pos]`` (inclusive of open_tok_id)."""
        if past_kvs is None:
            return None
        if isinstance(past_kvs, dict):
            return {
                "self_banks": [
                    (kv[0][b : b + 1, :, :end_pos, :], kv[1][b : b + 1, :, :end_pos, :])
                    if kv is not None
                    else None
                    for kv in past_kvs["self_banks"]
                ],
                "cross_banks": [
                    (kv[0][b : b + 1], kv[1][b : b + 1]) if kv is not None else None
                    for kv in past_kvs["cross_banks"]
                ],
            }
        sliced: List[Any] = []
        for entry in past_kvs:
            if entry is None:
                sliced.append(None)
            else:
                skv, ckv = entry
                s_out = (
                    (skv[0][b : b + 1, :, :end_pos, :], skv[1][b : b + 1, :, :end_pos, :])
                    if skv is not None
                    else None
                )
                c_out = (ckv[0][b : b + 1], ckv[1][b : b + 1]) if ckv is not None else None
                sliced.append((s_out, c_out))
        return sliced

    @staticmethod
    def _split_text_byte_spans_lists(
        in_list: List[int],
        tgt_list: List[int],
    ) -> List[Tuple[List[int], List[int]]]:
        """Split already-extracted Python int lists into per-span ``(in, tgt)`` lists (0 device syncs)."""
        n = min(len(in_list), len(tgt_list))
        spans: List[Tuple[List[int], List[int]]] = []
        cur_start: Optional[int] = None
        for idx in range(n):
            iv = int(in_list[idx])
            tv = int(tgt_list[idx])
            if iv == bekern_full.TEXT_PAD_ID or tv == bekern_full.TEXT_PAD_ID:
                if cur_start is not None and idx > cur_start:
                    spans.append((in_list[cur_start:idx], tgt_list[cur_start:idx]))
                    cur_start = None
                break
            if iv == bekern_full.TEXT_BOS_ID:
                if cur_start is not None and idx > cur_start:
                    spans.append((in_list[cur_start:idx], tgt_list[cur_start:idx]))
                cur_start = idx
            if tv == bekern_full.TEXT_EOS_ID and cur_start is not None:
                spans.append((in_list[cur_start : idx + 1], tgt_list[cur_start : idx + 1]))
                cur_start = None
        if cur_start is not None and n > cur_start:
            spans.append((in_list[cur_start:n], tgt_list[cur_start:n]))
        return spans

    @staticmethod
    def _split_text_byte_spans(
        tbi_row: torch.Tensor,
        tbt_row: torch.Tensor,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Split flat concatenated ``[TEXT_BOS, b1..., TEXT_BOS, c1...]`` into per-span ``(in, tgt)`` pairs."""
        in_list = tbi_row.detach().cpu().tolist()
        tgt_list = tbt_row.detach().cpu().tolist()
        n = min(len(in_list), len(tgt_list))
        spans: List[Tuple[torch.Tensor, torch.Tensor]] = []
        cur_start: Optional[int] = None
        for idx in range(n):
            iv = int(in_list[idx])
            tv = int(tgt_list[idx])
            if iv == bekern_full.TEXT_PAD_ID or tv == bekern_full.TEXT_PAD_ID:
                if cur_start is not None and idx > cur_start:
                    spans.append((tbi_row[cur_start:idx], tbt_row[cur_start:idx]))
                    cur_start = None
                break
            if iv == bekern_full.TEXT_BOS_ID:
                if cur_start is not None and idx > cur_start:
                    spans.append((tbi_row[cur_start:idx], tbt_row[cur_start:idx]))
                cur_start = idx
            if tv == bekern_full.TEXT_EOS_ID and cur_start is not None:
                spans.append((tbi_row[cur_start : idx + 1], tbt_row[cur_start : idx + 1]))
                cur_start = None
        if cur_start is not None and n > cur_start:
            spans.append((tbi_row[cur_start:n], tbt_row[cur_start:n]))
        return spans

    @staticmethod
    def resolve_text_span_max_len(
        open_tok_id: Optional[int],
        *,
        default_max_len: int = 512,
        sys_lyr_max_len: int = 640,
    ) -> int:
        """Learn23-05: 62.4% of `<sys_lyr>` spans exceed 128 bytes; use 640 for `<sys_lyr>`, 512 otherwise."""
        if open_tok_id is not None:
            sys_lyr_id = bekern_full.FULL_TOKEN_TO_ID.get("<sys_lyr>")
            if sys_lyr_id is not None and int(open_tok_id) == int(sys_lyr_id):
                return int(sys_lyr_max_len)
        return int(default_max_len)

    @torch.no_grad()
    def _decode_utf8_text_span(
        self,
        mem_b: Any,
        coord_b: Optional[torch.Tensor],
        max_len: Optional[int] = None,
        past_kvs_b: Optional[Any] = None,
        open_tok_id: Optional[int] = None,
        disable_cycle_guard: bool = False,
    ) -> List[int]:
        """Decode one Layer 3 UTF-8 byte span conditioned on the live music-stream ``past_kvs``."""
        if self.tok_emb_text is None or self.lm_head_text is None:
            return [bekern_full.TEXT_BOS_ID, bekern_full.TEXT_EOS_ID]
        eff_disable_cycle_guard = bool(
            disable_cycle_guard or getattr(self, "_raw_decode_bypass_text_cycle_guard", False)
        )
        eff_disable_utf8_mask = bool(getattr(self, "_raw_decode_bypass_utf8_mask", False))
        sys_lyr_open_id = bekern_full.FULL_TOKEN_TO_ID.get("<sys_lyr>")
        use_sys_lyr_struct_mask = bool(
            open_tok_id is not None
            and sys_lyr_open_id is not None
            and int(open_tok_id) == int(sys_lyr_open_id)
        )
        eff_max_len = (
            int(max_len)
            if max_len is not None
            else self.resolve_text_span_max_len(open_tok_id)
        )
        ref_t = mem_b[-1] if isinstance(mem_b, (tuple, list)) else mem_b
        device = ref_t.device
        cur = torch.empty((1, 1), dtype=torch.long, device=device)
        # If past_kvs_b uses StaticSelfKVCache (B == 1), record music seq_len and
        # rewind in O(1) on exit so temporary text-span tokens never leak into the
        # caller's live music KV cache.
        saved_static_lens: List[Tuple[StaticSelfKVCache, int]] = []
        if isinstance(past_kvs_b, dict):
            for sb in past_kvs_b.get("self_banks") or ():
                if isinstance(sb, StaticSelfKVCache):
                    saved_static_lens.append((sb, sb.seq_len))
        elif isinstance(past_kvs_b, (list, tuple)):
            for entry in past_kvs_b:
                if entry is not None and isinstance(entry[0], StaticSelfKVCache):
                    saved_static_lens.append((entry[0], entry[0].seq_len))
        try:
            if past_kvs_b is not None:
                text_kvs: Any = past_kvs_b
                if open_tok_id is not None:
                    cur.fill_(int(open_tok_id))
                    _, _, _, _, text_kvs = self._decode_tokens_impl(
                        cur,
                        memory=None,
                        return_mtp=False,
                        return_aux=False,
                        past_kvs=text_kvs,
                        use_cache=True,
                        apply_tok_dropout=False,
                        use_text_emb=False,
                    )
            else:
                text_kvs = self.precompute_cross_kv(mem_b, coord_feat=coord_b)
            cur.fill_(bekern_full.TEXT_BOS_ID)
            out_bytes: List[int] = [bekern_full.TEXT_BOS_ID]
            mask_cache = getattr(self, "_UTF8_INVALID_MASK_CACHE", UniOMRv2Net._UTF8_INVALID_MASK_CACHE)
            for _ in range(max(1, eff_max_len)):
                _, _, _, txt_logits, text_kvs = self._decode_tokens_impl(
                    cur,
                    memory=None,
                    return_mtp=False,
                    return_aux=False,
                    past_kvs=text_kvs,
                    use_cache=True,
                    apply_tok_dropout=False,
                    use_text_emb=True,
                )
                assert txt_logits is not None
                # Move tiny [V_text] (~259 floats = 1 KB) logits to CPU once and apply
                # the cached UTF-8 validity mask on CPU (0 H2D copies, 0 list rebuilds,
                # bit-exact argmax tie-breaking).
                step_logits_cpu = txt_logits[0, -1, :].float().cpu()
                v_text = int(step_logits_cpu.shape[0])
                # Arch-V3-4 / Lyrics-Free Always-OCR: Byte-level FSA mask.
                # For `<sys_lyr>`, UNCONDITIONALLY enforce the exact structural byte FSA
                # (`v=N`, `@N`, `lyr-{beg,mid,end,ext}`) regardless of `eff_disable_utf8_mask`
                # so no lyric characters can ever be emitted. All other spans use the
                # RFC 3629 UTF-8 automaton mask unless bypassed.
                if use_sys_lyr_struct_mask:
                    struct_mask = text_decode_guards.sys_lyr_structural_next_byte_mask(
                        out_bytes,
                        vocab_size=v_text,
                        eos_id=bekern_full.TEXT_EOS_ID,
                    )
                    invalid_mask = ~torch.tensor(struct_mask, dtype=torch.bool)
                    masked_logits = step_logits_cpu.masked_fill(invalid_mask, float("-inf"))
                elif not eff_disable_utf8_mask:
                    rem_cont, next_lo, next_hi = text_decode_guards._utf8_automaton_state(out_bytes)
                    in_cont = rem_cont > 0
                    cache_key = (
                        v_text,
                        bekern_full.TEXT_EOS_ID,
                        in_cont,
                        next_lo if in_cont else 0,
                        next_hi if in_cont else 0,
                    )
                    invalid_mask = mask_cache.get(cache_key)
                    if invalid_mask is None:
                        utf8_mask = text_decode_guards.utf8_valid_next_byte_mask(
                            out_bytes,
                            vocab_size=v_text,
                            eos_id=bekern_full.TEXT_EOS_ID,
                        )
                        invalid_mask = ~torch.tensor(utf8_mask, dtype=torch.bool)
                        mask_cache[cache_key] = invalid_mask
                    masked_logits = step_logits_cpu.masked_fill(invalid_mask, float("-inf"))
                else:
                    masked_logits = step_logits_cpu.clone()
                    # Never emit TEXT_BOS or TEXT_PAD inside a decoded UTF-8 byte span
                    if bekern_full.TEXT_BOS_ID < v_text:
                        masked_logits[bekern_full.TEXT_BOS_ID] = float("-inf")
                    if bekern_full.TEXT_PAD_ID < v_text:
                        masked_logits[bekern_full.TEXT_PAD_ID] = float("-inf")
                nxt = int(masked_logits.argmax(dim=-1).item())
                out_bytes.append(nxt)
                if nxt == bekern_full.TEXT_EOS_ID:
                    break
                if not eff_disable_cycle_guard:
                    # Arch-V3-4: Hard anti-loop guard (1..8-byte periods, @onset chord/lyric
                    # spam, and 1..8-word lyric phrase loops).
                    broke, trimmed_body = text_decode_guards.detect_and_trim_text_loop(out_bytes)
                    if broke:
                        out_bytes = [bekern_full.TEXT_BOS_ID] + trimmed_body
                        break
                cur.fill_(nxt)
            if out_bytes[-1] != bekern_full.TEXT_EOS_ID:
                if not eff_disable_utf8_mask:
                    clean_body = text_decode_guards.strip_incomplete_utf8_tail(out_bytes[1:])
                    out_bytes = [bekern_full.TEXT_BOS_ID] + clean_body
                out_bytes.append(bekern_full.TEXT_EOS_ID)
            return out_bytes
        finally:
            for cache_obj, saved_len in saved_static_lens:
                cache_obj.truncate(saved_len)

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        max_len: int = 256,
        keep_ratio_override: Optional[float] = None,
        return_info: bool = False,
        return_text_spans: bool = False,
        max_text_span_len: Optional[int] = None,
        use_mtp_draft: bool = False,
        disable_cycle_guard: bool = False,
        scale_id: Optional[torch.Tensor] = None,
        y_range_norm: Optional[torch.Tensor] = None,
        want_ca_xy_stats: bool = False,
    ) -> Any:
        """Fast KV-cached GQA greedy decoding (with optional bekern-full UTF-8 text span decoding)."""
        if use_mtp_draft:
            warnings.warn(
                "use_mtp_draft=True is not yet wired to speculative drafting in UniOMRv2Net.generate(); "
                "falling back to standard KV-cached greedy decoding.",
                UserWarning,
                stacklevel=2,
            )
        mem, _, router_info = self.encode_image(
            images,
            keep_ratio_override=keep_ratio_override,
            return_aux=False,
            scale_id=scale_id,
            y_range_norm=y_range_norm,
            want_ca_xy_stats=want_ca_xy_stats,
        )
        coord_feat = router_info.get("coord_feat")
        B = images.shape[0]
        device = images.device
        pad_id = self.cfg.resolved_pad_id()
        bos_id = self.cfg.resolved_bos_id()
        eos_id = self.cfg.resolved_eos_id()
        cur_ids = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        past_kvs: Any = self.precompute_cross_kv(mem, coord_feat=coord_feat)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        out_tokens: List[torch.Tensor] = [cur_ids]
        _valid_text_open_ids = (
            [tid for tid in sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS) if tid < int(self.cfg.vocab_size)]
            if (self.cfg.bekern_full and self.text_mode_gate is not None)
            else []
        )
        text_open_ids: Optional[torch.Tensor] = (
            torch.tensor(_valid_text_open_ids, dtype=torch.long, device=device)
            if _valid_text_open_ids
            else None
        )
        _dead_gen_ids_list: List[int] = []
        if self.cfg.bekern_full:
            for _tid in (pad_id, bekern_full.PREV_STATE_OPEN_ID, bekern_full.PREV_STATE_CLOSE_ID):
                if 0 <= int(_tid) < int(self.cfg.vocab_size) and int(_tid) not in _dead_gen_ids_list:
                    _dead_gen_ids_list.append(int(_tid))
        dead_gen_ids: Optional[torch.Tensor] = (
            torch.tensor(_dead_gen_ids_list, dtype=torch.long, device=device)
            if _dead_gen_ids_list
            else None
        )
        text_spans_per_batch: List[List[List[int]]] = [[] for _ in range(B)]
        pending_close = torch.zeros(B, dtype=torch.bool, device=device)
        can_decode_text = (
            bool(self.cfg.bekern_full)
            and (self.tok_emb_text is not None)
            and (self.lm_head_text is not None)
        )

        sys_id = self.cfg.resolved_sys_id()
        staff_def_id = (
            bekern_full.FULL_TOKEN_TO_ID.get("<staff-def>")
            if self.cfg.bekern_full
            else None
        )
        gen_extra: Optional[Dict[str, Any]] = None
        sys_emitted_offset: Optional[torch.Tensor] = None
        staves_emitted_offset: Optional[torch.Tensor] = None
        if (
            self.eos_progress_gate is not None
            or self.band_bias_alpha is not None
            or bool(getattr(self.cfg, "use_query_spatial_bias", False))
        ):
            sys_emitted_offset = torch.zeros(B, dtype=torch.float32, device=device)
            staves_emitted_offset = torch.zeros(B, dtype=torch.float32, device=device)
            gen_extra = {
                "sys_emitted_offset": sys_emitted_offset,
                "staves_emitted_offset": staves_emitted_offset,
            }
            if (
                router_info.get("vprofile_sys_pred") is not None
                and router_info.get("vprofile_staves_pred") is not None
            ):
                gen_extra["vprofile_struct"] = (
                    router_info["vprofile_sys_pred"],
                    router_info["vprofile_staves_pred"],
                )
                gen_extra["band_n_sys_est"] = router_info["vprofile_sys_pred"].detach()
            elif router_info.get("sys_count_pred") is not None:
                gen_extra["band_n_sys_est"] = router_info["sys_count_pred"].detach()
            if router_info.get("mem_y_norm") is not None:
                gen_extra["mem_y_norm"] = router_info["mem_y_norm"]
        if router_info.get("enc_valid_mask") is not None and not bool(router_info["enc_valid_mask"].all().item()):
            if gen_extra is None:
                gen_extra = {}
            gen_extra["enc_valid_mask"] = router_info["enc_valid_mask"]
        want_ca = bool(want_ca_xy_stats and router_info.get("coord_moments_fg") is not None)
        if want_ca:
            if gen_extra is None:
                gen_extra = {}
            gen_extra["coord_moments_fg"] = router_info["coord_moments_fg"]

        want_sys_y = bool(return_info and getattr(self, "sys_y_head", None) is not None)
        sys_y_traces: Optional[List[List[Optional[float]]]] = (
            [[] for _ in range(B)] if want_sys_y else None
        )
        ca_xy_traces: Optional[List[torch.Tensor]] = [] if want_ca else None
        step = 0
        while step < max_len:
            logits, _, sys_y_step, _, past_kvs = self._decode_tokens_impl(
                cur_ids,
                memory=None,
                return_mtp=False,
                return_aux=want_sys_y,
                past_kvs=past_kvs,
                use_cache=True,
                apply_tok_dropout=False,
                out_extra=gen_extra,
            )
            if ca_xy_traces is not None and gen_extra is not None:
                _ca_step = gen_extra.get("ca_xy_stats")
                if isinstance(_ca_step, torch.Tensor):
                    ca_xy_traces.append(_ca_step[:, -1:, :].detach().float().cpu())
                else:
                    ca_xy_traces.append(torch.zeros((B, 1, 4), dtype=torch.float32))
            if sys_y_traces is not None:
                if isinstance(sys_y_step, torch.Tensor) and sys_y_step.ndim == 2:
                    _sy_vals = sys_y_step[:, -1].detach().float().cpu().tolist()
                    for b in range(B):
                        sys_y_traces[b].append(None if bool(finished[b].item()) else float(_sy_vals[b]))
                else:
                    for b in range(B):
                        sys_y_traces[b].append(None)
            if gen_extra is not None and sys_emitted_offset is not None and staves_emitted_offset is not None:
                cur_1d = cur_ids.squeeze(1)
                sys_emitted_offset = sys_emitted_offset + (cur_1d == sys_id).to(torch.float32)
                gen_extra["sys_emitted_offset"] = sys_emitted_offset
                if staff_def_id is not None:
                    staves_emitted_offset = staves_emitted_offset + (cur_1d == int(staff_def_id)).to(torch.float32)
                    gen_extra["staves_emitted_offset"] = staves_emitted_offset
            step_logits = logits[:, -1, :]
            if dead_gen_ids is not None:
                step_logits = step_logits.clone()
                step_logits.index_fill_(1, dead_gen_ids, float("-inf"))
            # Mitigation #5: confidence-gated Layer 3 text span entry (p_text >= mode_gate_conf_thresh)
            if text_open_ids is not None and self._last_text_gate_prob is not None:
                gate_block = self._last_text_gate_prob < float(self.cfg.mode_gate_conf_thresh)
                if bool(gate_block.any()):
                    step_logits = step_logits.clone()
                    mask_open = torch.zeros_like(step_logits, dtype=torch.bool).scatter_(
                        1, text_open_ids.unsqueeze(0).expand(B, -1), True
                    )
                    step_logits[gate_block.unsqueeze(1) & mask_open] = float("-inf")
            next_tok = step_logits.argmax(dim=-1)
            # If previous step opened a Layer 3 text span, close it cleanly in the music stream.
            if can_decode_text and bool(pending_close.any()):
                next_tok = torch.where(
                    pending_close,
                    torch.full_like(next_tok, bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID),
                    next_tok,
                )
                pending_close.zero_()
            next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
            out_tokens.append(next_tok.unsqueeze(1))
            step += 1

            # Dual-head music -> UTF-8 text span decoding when an open tag is emitted.
            if can_decode_text:
                for b in range(B):
                    if not bool(finished[b].item()) and int(next_tok[b].item()) in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
                        if return_text_spans:
                            mem_b = self._slice_mem_batch(mem, b)
                            coord_b = coord_feat[b : b + 1] if coord_feat is not None else None
                            past_kvs_b = self._slice_past_kvs_batch(past_kvs, b)
                            span_bytes = self._decode_utf8_text_span(
                                mem_b,
                                coord_b,
                                max_len=max_text_span_len,
                                past_kvs_b=past_kvs_b,
                                open_tok_id=int(next_tok[b].item()),
                                disable_cycle_guard=disable_cycle_guard,
                            )
                            text_spans_per_batch[b].append(span_bytes)
                        pending_close[b] = True

            finished = finished | (next_tok == eos_id)
            if bool(finished.all()):
                break
            cur_ids = next_tok.unsqueeze(1)

        seq = torch.cat(out_tokens, dim=1)
        if ca_xy_traces is not None and ca_xy_traces:
            router_info["ca_xy_stats"] = torch.cat(ca_xy_traces, dim=1)
        if sys_y_traces is not None:
            import decode_flags as _dflags  # type: ignore

            _vsz = int(self.cfg.vocab_size)
            _id2tok = (
                bekern_full.FULL_ID_TO_TOKEN
                if (self.cfg.bekern_full or bekern_full.is_bekern_full_vocab_size(_vsz))
                else UNI_ID_TO_TOKEN
            )
            _cps_id = bekern_full.PREV_STATE_CLOSE_ID if self.cfg.bekern_full else None
            _seq_lists = seq.detach().cpu().tolist()
            _per_b_sy = [
                _dflags.extract_sys_y_norms_from_trace(
                    _seq_lists[b],
                    sys_y_traces[b],
                    id_to_tok=_id2tok,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    pad_id=pad_id,
                    sys_id=sys_id,
                    close_prev_state_id=_cps_id,
                )
                for b in range(B)
            ]
            if B == 1:
                if _per_b_sy[0] is not None:
                    router_info["sys_y_norms"] = _per_b_sy[0]
            elif any(x is not None for x in _per_b_sy):
                router_info["sys_y_norms"] = _per_b_sy
        if return_text_spans and return_info:
            return seq, text_spans_per_batch, router_info
        if return_text_spans:
            return seq, text_spans_per_batch
        if return_info:
            return seq, router_info
        return seq

    def forward(
        self,
        images: torch.Tensor,
        tgt_ids: Optional[torch.Tensor] = None,
        keep_ratio_override: Optional[float] = None,
        return_aux: Optional[bool] = None,
        return_mtp: Optional[bool] = None,
        targets: Optional[torch.Tensor] = None,
        coord_feat: Optional[torch.Tensor] = None,
        scale_id: Optional[torch.Tensor] = None,
        y_range_norm: Optional[torch.Tensor] = None,
        content_hw_px: Optional[torch.Tensor] = None,
        is_neg_control: Optional[torch.Tensor] = None,
        offline_polarity: Optional[torch.Tensor] = None,
        return_prose: Optional[bool] = None,
        return_dec_h: bool = False,
        defer_lm_head: bool = False,
        encode_only: bool = False,
        forced_router_state: Optional[Mapping[str, Any]] = None,
        jepa_fg_mask: Optional[torch.Tensor] = None,
        jepa_mask_token: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        mem, aux_enc, router_info = self.encode_image(
            images,
            keep_ratio_override=keep_ratio_override,
            return_aux=return_aux,
            scale_id=scale_id,
            y_range_norm=y_range_norm,
            content_hw_px=content_hw_px,
            return_prose=return_prose,
            is_neg_control=is_neg_control,
            offline_polarity=offline_polarity,
            forced_router_state=forced_router_state,
            jepa_fg_mask=jepa_fg_mask,
            jepa_mask_token=jepa_mask_token,
        )
        if encode_only:
            enc_out: Dict[str, Any] = {
                "mem_levels": mem,
                "mem_final": mem[-1],
                "aux_enc": aux_enc,
                "router_info": router_info,
                "stroke_hog_pred": aux_enc.get("stroke_hog_pred"),
            }
            if aux_enc.get("upgear_pred") is not None:
                enc_out["upgear_pred"] = aux_enc["upgear_pred"]
            if aux_enc.get("system_ribbons") is not None:
                enc_out["system_ribbons"] = aux_enc["system_ribbons"]
            if aux_enc.get("vertical_spatial_layout") is not None:
                enc_out["vertical_spatial_layout"] = aux_enc["vertical_spatial_layout"]
            if router_info.get("prose_layout_out") is not None:
                enc_out["prose_layout_out"] = router_info["prose_layout_out"]
            return enc_out
        if tgt_ids is None:
            raise ValueError("tgt_ids must be provided when encode_only=False")
        eff_coord_feat = coord_feat if coord_feat is not None else router_info.get("coord_feat")
        extra: Dict[str, Any] = {}
        if defer_lm_head and (not torch.onnx.is_in_onnx_export()):
            extra["defer_lm_head"] = True
            extra["want_dec_h"] = True
        elif return_dec_h and self.training and (not torch.onnx.is_in_onnx_export()):
            extra["want_dec_h"] = True
        if aux_enc.get("vprofile_sys_pred") is not None and aux_enc.get("vprofile_staves_pred") is not None:
            extra["vprofile_struct"] = (aux_enc["vprofile_sys_pred"], aux_enc["vprofile_staves_pred"])
        if aux_enc.get("vprofile_sys_pred") is not None:
            extra["band_n_sys_est"] = aux_enc["vprofile_sys_pred"].detach()
        elif aux_enc.get("sys_count_pred") is not None:
            extra["band_n_sys_est"] = aux_enc["sys_count_pred"].detach()
        elif router_info.get("sys_count_pred") is not None:
            extra["band_n_sys_est"] = router_info["sys_count_pred"].detach()
        if router_info.get("mem_y_norm") is not None:
            extra["mem_y_norm"] = router_info["mem_y_norm"]
        if router_info.get("enc_valid_mask") is not None:
            extra["enc_valid_mask"] = router_info["enc_valid_mask"]
        logits, mtp_logits, sys_y_pred, text_logits, _ = self._decode_tokens_impl(
            tgt_ids,
            mem,
            return_mtp=return_mtp,
            return_aux=return_aux,
            coord_feat=eff_coord_feat,
            targets=targets,
            out_extra=extra,
        )
        out: Dict[str, Any] = {
            "logits": logits,
            "mtp_logits": mtp_logits,
            "sys_y_pred": sys_y_pred,
            "sys_staff_bar_pred": extra.get("sys_staff_bar_pred"),
            "sys_count_pred": aux_enc["sys_count_pred"],
            "staff_seg_logits": aux_enc["staff_seg_logits"],
            "stroke_hog_pred": aux_enc["stroke_hog_pred"],
            "router_info": router_info,
        }
        if aux_enc.get("rect_dy") is not None:
            out["rect_dy"] = aux_enc["rect_dy"]
        if aux_enc.get("style_adv_logits") is not None:
            out["style_adv_logits"] = aux_enc["style_adv_logits"]
        if aux_enc.get("vprofile_sys_pred") is not None:
            out["vprofile_sys_pred"] = aux_enc["vprofile_sys_pred"]
            out["vprofile_staves_pred"] = aux_enc["vprofile_staves_pred"]
        if aux_enc.get("upgear_pred") is not None:
            out["upgear_pred"] = aux_enc["upgear_pred"]
        if aux_enc.get("system_ribbons") is not None:
            out["system_ribbons"] = aux_enc["system_ribbons"]
        if aux_enc.get("vertical_spatial_layout") is not None:
            out["vertical_spatial_layout"] = aux_enc["vertical_spatial_layout"]
        if router_info.get("prose_layout_out") is not None:
            out["prose_layout_out"] = router_info["prose_layout_out"]
        if "mtp_logits_stacked" in extra:
            out["mtp_logits_stacked"] = extra["mtp_logits_stacked"]
        if text_logits is not None:
            out["text_logits"] = text_logits
        if "text_gate_logits" in extra:
            out["text_gate_logits"] = extra["text_gate_logits"]
        if "dec_h" in extra:
            out["dec_h"] = extra["dec_h"]
        if "delta_eos" in extra:
            out["delta_eos"] = extra["delta_eos"]
        if (
            getattr(self, "bd3_repair_head", None) is not None
            or getattr(self, "tag_insert_editor", None) is not None
            or self.cfg.bekern_full
            or ("dec_h" in extra)
        ):
            out["mem_final"] = mem[-1]
        if self.cfg.bekern_full:
            out["mem_levels"] = mem
            out["tgt_ids"] = tgt_ids
            if "music_past_kvs" in extra:
                out["music_past_kvs"] = extra["music_past_kvs"]
        return out

    def compute_loss(
        self,
        out: Dict[str, Any],
        targets: torch.Tensor,
        sys_y_target: Optional[torch.Tensor] = None,
        sys_y_mask: Optional[torch.Tensor] = None,
        sys_count_target: Optional[torch.Tensor] = None,
        staff_seg_target: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        mtp_loss_weight: float = 0.30,
        saliency_loss_weight: float = 0.10,
        sys_y_loss_weight: float = 0.25,
        sys_count_loss_weight: float = 0.15,
        staff_seg_loss_weight: float = 0.20,
        stroke_hog_loss_weight: float = 0.15,
        label_smoothing: float = 0.0,
        ce_token_weights: Optional[torch.Tensor] = None,
        text_aux_loss_weight: Optional[float] = None,
        bd3_repair_weight: float = 0.0,
        bd3_n_views: int = 2,
        is_v1_schema: Optional[torch.Tensor] = None,
        v2a_token_ids: Optional[Any] = None,
        has_v1_schema: Optional[bool] = None,
        layer_masks: Optional[torch.Tensor] = None,
        text_byte_targets: Optional[torch.Tensor] = None,
        text_byte_inputs: Optional[torch.Tensor] = None,
        text_gate_loss_weight: float = 0.1,
        l3_packed: Optional[Dict[str, Any]] = None,
        mask_expressive_ce: Optional[torch.Tensor] = None,
        close_prev_state_idx: Optional[torch.Tensor] = None,
        chunked_ce_tokens: int = 0,
        skip_ce: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Compute combined CE + MTP-4 + router saliency + layout & stroke-HOG + optional text/BD3 losses."""
        logits: Optional[torch.Tensor] = out.get("logits")
        dec_h_opt: Optional[torch.Tensor] = out.get("dec_h")
        ref_t: Optional[torch.Tensor] = logits if logits is not None else dec_h_opt
        if ref_t is None:
            raise ValueError("compute_loss requires either out['logits'] or out['dec_h']")
        V = int(logits.shape[-1]) if logits is not None else int(self.cfg.vocab_size)
        out_dtype = logits.dtype if logits is not None else ref_t.dtype
        ls = float(max(0.0, min(0.5, label_smoothing)))
        ce_w = (
            ce_token_weights.to(device=ref_t.device, dtype=out_dtype)
            if ce_token_weights is not None
            else None
        )
        eff_chunk_ce = int(chunked_ce_tokens)
        pad_id = self.cfg.resolved_pad_id()
        # Per-row <prev_state>...</prev_state> prefix masking (Phase 4 carryover parity):
        # Mask CE, MTP, BD3, and text_gate_loss on all positions <= close_prev_state_idx[b],
        # and derive layer_masks strictly from the first token AFTER </prev_state>.
        post_prefix_mask: Optional[torch.Tensor] = None
        eff_close_ps_idx: Optional[torch.Tensor] = None
        if bool(getattr(self.cfg, "bekern_full", False)) and targets.shape[1] > 0:
            bsz_ps, seq_ps = int(targets.shape[0]), int(targets.shape[1])
            if close_prev_state_idx is not None:
                eff_close_ps_idx = (
                    close_prev_state_idx.to(device=targets.device, dtype=torch.long)
                    if isinstance(close_prev_state_idx, torch.Tensor)
                    else torch.as_tensor(close_prev_state_idx, device=targets.device, dtype=torch.long)
                ).view(-1)
            else:
                is_ps_close = targets == bekern_full.PREV_STATE_CLOSE_ID
                has_ps_close = is_ps_close.any(dim=1)
                eff_close_ps_idx = torch.where(
                    has_ps_close,
                    is_ps_close.to(torch.long).argmax(dim=1),
                    torch.full((bsz_ps,), -1, device=targets.device, dtype=torch.long),
                )
            pos_grid = torch.arange(seq_ps, device=targets.device, dtype=torch.long).unsqueeze(0)
            post_prefix_mask = pos_grid > eff_close_ps_idx.unsqueeze(1)

        # HARD P0 INVARIANT (Layer-3 Non-Poisoning): when bekern_full=True, NEVER fall through to
        # unmasked CE/MTP/BD3/text_mode_gate on legacy v1/v2a rows. Auto-derive 4-bit layer_masks
        # defaulting to v2a (0b0110: L3=0, L0=0) unless <schema:full> explicitly enables L3!
        if bool(getattr(self.cfg, "bekern_full", False)) and layer_masks is None:
            bsz_lm = int(targets.shape[0])
            eff_lm = torch.full(
                (bsz_lm,),
                bekern_full.SCHEMA_LAYER_BITS["v2a"],
                device=targets.device,
                dtype=torch.long,
            )
            if is_v1_schema is not None:
                v1_b = is_v1_schema.to(device=targets.device, dtype=torch.bool)
                eff_lm = torch.where(
                    v1_b,
                    torch.full_like(eff_lm, bekern_full.SCHEMA_LAYER_BITS["v1"]),
                    eff_lm,
                )
            if targets.shape[1] > 0:
                if eff_close_ps_idx is not None:
                    schema_pos = (eff_close_ps_idx + 1).clamp(min=0, max=targets.shape[1] - 1)
                    first_toks = targets.gather(1, schema_pos.unsqueeze(1)).squeeze(1)
                else:
                    first_toks = targets[:, 0]
                for s_tok, s_bits in bekern_full.SCHEMA_TOKEN_TO_BITS.items():
                    s_tid = bekern_full.FULL_TOKEN_TO_ID[s_tok]
                    eff_lm = torch.where(
                        first_toks == s_tid,
                        torch.full_like(eff_lm, s_bits),
                        eff_lm,
                    )
            layer_masks = eff_lm

        expr_suppress_bv: Optional[torch.Tensor] = None
        expr_tgt_drop: Optional[torch.Tensor] = None
        if mask_expressive_ce is not None:
            m_expr = (
                mask_expressive_ce.to(device=targets.device, dtype=torch.bool)
                if isinstance(mask_expressive_ce, torch.Tensor)
                else torch.as_tensor(mask_expressive_ce, device=targets.device, dtype=torch.bool)
            ).view(-1)
            expr_col_v = _get_expr_ce_mask_col(V, targets.device)
            expr_suppress_bv = m_expr.unsqueeze(1) & expr_col_v.unsqueeze(0)
            safe_t_expr = targets.clamp(min=0, max=max(0, V - 1))
            is_expr_tgt = (targets >= 0) & (targets < V) & expr_col_v[safe_t_expr]
            expr_tgt_drop = m_expr.unsqueeze(1) & is_expr_tgt

        target_mask: Optional[torch.Tensor] = None
        layer_suppress_mask: Optional[torch.Tensor] = None
        ce_suppress_btv: Optional[torch.Tensor] = None
        masked_targets: Optional[torch.Tensor] = None
        if layer_masks is not None:
            target_mask, layer_suppress_mask = bekern_full.build_layer_ce_masks(
                targets, layer_masks, vocab_size=V
            )
            if post_prefix_mask is not None:
                target_mask = target_mask & post_prefix_mask
            if expr_suppress_bv is not None and expr_tgt_drop is not None:
                target_mask = target_mask & (~expr_tgt_drop)
                layer_suppress_mask = layer_suppress_mask | expr_suppress_bv
            masked_targets = torch.where(
                target_mask,
                targets.to(dtype=torch.long),
                torch.full_like(targets, pad_id, dtype=torch.long),
            )
            ce_suppress_btv = layer_suppress_mask.unsqueeze(1)
            if skip_ce:
                ce_loss = ref_t.new_zeros((), dtype=out_dtype)
            elif logits is None:
                assert dec_h_opt is not None
                ce_loss = chunked_lm_head_active_ce(
                    dec_h_opt,
                    self.lm_head,
                    masked_targets,
                    ce_suppress_btv,
                    chunk_tokens=eff_chunk_ce,
                    label_smoothing=ls,
                    pad_id=pad_id,
                    weight=ce_w,
                    delta_eos=out.get("delta_eos"),
                    eos_id=self.cfg.resolved_eos_id(),
                ).to(out_dtype)
            elif eff_chunk_ce > 0:
                ce_loss = chunked_active_ce_from_logits(
                    logits,
                    masked_targets,
                    ce_suppress_btv,
                    chunk_tokens=eff_chunk_ce,
                    label_smoothing=ls,
                    pad_id=pad_id,
                    weight=ce_w,
                ).to(out_dtype)
            else:
                ce_loss = _active_class_label_smoothed_ce(
                    logits,
                    masked_targets,
                    ce_suppress_btv,
                    label_smoothing=ls,
                    pad_id=pad_id,
                    weight=ce_w,
                ).to(out_dtype)
        elif expr_suppress_bv is not None and expr_tgt_drop is not None:
            target_mask = ~expr_tgt_drop
            layer_suppress_mask = expr_suppress_bv
            masked_targets = torch.where(
                target_mask,
                targets.to(dtype=torch.long),
                torch.full_like(targets, pad_id, dtype=torch.long),
            )
            v1_m = out.get("v1_mask_btv")
            ce_suppress_btv = (
                (v1_m | expr_suppress_bv.unsqueeze(1))
                if v1_m is not None
                else expr_suppress_bv.unsqueeze(1)
            )
            if skip_ce:
                ce_loss = ref_t.new_zeros((), dtype=out_dtype)
            elif logits is None:
                assert dec_h_opt is not None
                ce_loss = chunked_lm_head_active_ce(
                    dec_h_opt,
                    self.lm_head,
                    masked_targets,
                    ce_suppress_btv,
                    chunk_tokens=eff_chunk_ce,
                    label_smoothing=ls,
                    pad_id=pad_id,
                    weight=ce_w,
                    delta_eos=out.get("delta_eos"),
                    eos_id=self.cfg.resolved_eos_id(),
                ).to(out_dtype)
            elif eff_chunk_ce > 0:
                ce_loss = chunked_active_ce_from_logits(
                    logits,
                    masked_targets,
                    ce_suppress_btv,
                    chunk_tokens=eff_chunk_ce,
                    label_smoothing=ls,
                    pad_id=pad_id,
                    weight=ce_w,
                ).to(out_dtype)
            else:
                ce_loss = _active_class_label_smoothed_ce(
                    logits,
                    masked_targets,
                    ce_suppress_btv,
                    label_smoothing=ls,
                    pad_id=pad_id,
                    weight=ce_w,
                ).to(out_dtype)
        elif out.get("v1_mask_btv") is not None and (ls > 0.0 or logits is None):
            if skip_ce:
                ce_loss = ref_t.new_zeros((), dtype=out_dtype)
            elif logits is None:
                assert dec_h_opt is not None
                ce_loss = chunked_lm_head_active_ce(
                    dec_h_opt,
                    self.lm_head,
                    targets,
                    out["v1_mask_btv"],
                    chunk_tokens=eff_chunk_ce,
                    label_smoothing=ls,
                    pad_id=pad_id,
                    weight=ce_w,
                    delta_eos=out.get("delta_eos"),
                    eos_id=self.cfg.resolved_eos_id(),
                ).to(out_dtype)
            elif eff_chunk_ce > 0:
                ce_loss = chunked_active_ce_from_logits(
                    logits,
                    targets,
                    out["v1_mask_btv"],
                    chunk_tokens=eff_chunk_ce,
                    label_smoothing=ls,
                    pad_id=pad_id,
                    weight=ce_w,
                ).to(out_dtype)
            else:
                ce_loss = _active_class_label_smoothed_ce(
                    logits, targets, out["v1_mask_btv"], label_smoothing=ls, pad_id=pad_id, weight=ce_w
                ).to(out_dtype)
        else:
            if skip_ce:
                ce_loss = ref_t.new_zeros((), dtype=out_dtype)
            elif logits is None:
                assert dec_h_opt is not None
                ce_loss = chunked_lm_head_active_ce(
                    dec_h_opt,
                    self.lm_head,
                    targets,
                    None,
                    chunk_tokens=eff_chunk_ce,
                    label_smoothing=ls,
                    pad_id=pad_id,
                    weight=ce_w,
                    delta_eos=out.get("delta_eos"),
                    eos_id=self.cfg.resolved_eos_id(),
                ).to(out_dtype)
            elif eff_chunk_ce > 0:
                ce_loss = chunked_active_ce_from_logits(
                    logits,
                    targets,
                    None,
                    chunk_tokens=eff_chunk_ce,
                    label_smoothing=ls,
                    pad_id=pad_id,
                    weight=ce_w,
                ).to(out_dtype)
            else:
                ce_loss = F.cross_entropy(
                    logits.reshape(-1, V),
                    targets.reshape(-1),
                    weight=ce_w,
                    ignore_index=pad_id,
                    label_smoothing=ls,
                )

        # MTP-4 auxiliary losses (zero-copy mtp_logits_stacked + reused masked_targets)
        mtp_logits: List[torch.Tensor] = out.get("mtp_logits", [])
        mtp_stacked_opt: Optional[torch.Tensor] = out.get("mtp_logits_stacked")
        T = targets.shape[1]
        use_chunked_mtp_from_h = bool(
            logits is None and dec_h_opt is not None and len(self.mtp_heads) > 0 and T > 1 and mtp_loss_weight > 0.0
        )
        mtp_active = bool(
            (mtp_stacked_opt is not None or mtp_logits or use_chunked_mtp_from_h)
            and T > 1
            and mtp_loss_weight > 0.0
        )
        if mtp_active:
            if use_chunked_mtp_from_h:
                assert dec_h_opt is not None
                n_mtp = int(len(self.mtp_heads))
                base_mtp_tgts = masked_targets if masked_targets is not None else targets
                shifted_tgts = torch.full(
                    (n_mtp, targets.shape[0], T),
                    pad_id,
                    device=targets.device,
                    dtype=base_mtp_tgts.dtype,
                )
                for idx in range(n_mtp):
                    shift = idx + 1
                    if T > shift:
                        shifted_tgts[idx, :, :-shift] = base_mtp_tgts[:, shift:]
                eff_mtp_mc = (
                    ce_suppress_btv
                    if ce_suppress_btv is not None
                    else (out.get("v1_mask_btv") if (ls > 0.0 or use_chunked_mtp_from_h) else None)
                )
                mtp_loss = chunked_mtp_active_ce(
                    dec_h_opt,
                    self.mtp_heads,
                    self.lm_head,
                    self.tok_emb,
                    targets,
                    shifted_tgts,
                    eff_mtp_mc,
                    use_chained_mtp=bool(self.cfg.use_chained_mtp),
                    chunk_tokens=eff_chunk_ce,
                    label_smoothing=ls,
                    pad_id=pad_id,
                )
            else:
                if mtp_stacked_opt is not None and not any(ml.retains_grad for ml in mtp_logits):
                    mtp_stacked = mtp_stacked_opt
                else:
                    mtp_stacked = torch.stack(mtp_logits, dim=0)  # (M, B, T, V)
                n_mtp = int(mtp_stacked.shape[0])
                base_mtp_tgts = masked_targets if masked_targets is not None else targets
                shifted_tgts = torch.full(
                    (n_mtp, targets.shape[0], T),
                    pad_id,
                    device=targets.device,
                    dtype=base_mtp_tgts.dtype,
                )
                for idx in range(n_mtp):
                    shift = idx + 1
                    if T > shift:
                        shifted_tgts[idx, :, :-shift] = base_mtp_tgts[:, shift:]
                if ce_suppress_btv is not None:
                    mtp_loss = _active_class_label_smoothed_ce(
                        mtp_stacked,
                        shifted_tgts,
                        ce_suppress_btv.unsqueeze(0),
                        label_smoothing=ls,
                        pad_id=pad_id,
                        reduce_per_head=True,
                    )
                elif out.get("v1_mask_btv") is not None and (ls > 0.0 or logits is None):
                    mtp_loss = _active_class_label_smoothed_ce(
                        mtp_stacked,
                        shifted_tgts,
                        out["v1_mask_btv"].unsqueeze(0),
                        label_smoothing=ls,
                        pad_id=pad_id,
                        reduce_per_head=True,
                    )
                else:
                    shifted_flat = shifted_tgts.reshape(-1)
                    mtp_valid = (shifted_flat != pad_id).to(torch.float32)
                    mtp_per_tok = F.cross_entropy(
                        mtp_stacked.reshape(-1, V),
                        shifted_flat,
                        ignore_index=pad_id,
                        label_smoothing=ls,
                        reduction="none",
                    )
                    mtp_loss = (
                        (mtp_per_tok.float() * mtp_valid).sum() / mtp_valid.sum().clamp(min=1.0)
                    )
        else:
            mtp_loss = ref_t.new_zeros((), dtype=torch.float32)

        # Router saliency BCE loss (valid-grid masked on padded canvases to avoid ln(2) dilution)
        rinfo = out.get("router_info") or {}
        sal_logits: Optional[torch.Tensor] = rinfo.get("saliency_logits")
        ink_target: Optional[torch.Tensor] = rinfo.get("ink_target")
        sal_valid: Optional[torch.Tensor] = rinfo.get("valid_grid")
        saliency_active = bool(sal_logits is not None and ink_target is not None and saliency_loss_weight > 0.0)
        if saliency_active:
            sal_target = ink_target.float() * 0.90 + 0.05
            if sal_valid is not None:
                per_px = F.binary_cross_entropy_with_logits(
                    sal_logits.float(), sal_target, reduction="none"
                )
                vf = sal_valid.to(dtype=torch.float32, device=per_px.device)
                saliency_loss = ((per_px * vf).sum() / vf.sum().clamp(min=1.0)).to(out_dtype)
            else:
                saliency_loss = F.binary_cross_entropy_with_logits(
                    sal_logits.float(), sal_target
                ).to(out_dtype)
        else:
            saliency_loss = ref_t.new_zeros(())
        _rec_t = rinfo.get("ink_recall_tensor")
        train_ink_recall_t = (
            _rec_t.detach().to(device=ref_t.device, dtype=torch.float32)
            if isinstance(_rec_t, torch.Tensor)
            else ref_t.new_ones((), dtype=torch.float32)
        )

        # Training-only layout & stroke-HOG auxiliary losses
        sys_y_pred: Optional[torch.Tensor] = out.get("sys_y_pred")
        sys_y_active = bool(sys_y_pred is not None and sys_y_target is not None and sys_y_loss_weight > 0.0)
        if sys_y_active:
            sys_y_loss = compute_sys_y_loss(sys_y_pred, sys_y_target, sys_y_mask=sys_y_mask)
        else:
            sys_y_loss = ref_t.new_zeros(())

        sys_count_pred: Optional[torch.Tensor] = out.get("sys_count_pred")
        sys_count_active = bool(sys_count_pred is not None and sys_count_target is not None and sys_count_loss_weight > 0.0)
        if sys_count_active:
            sys_count_loss = compute_sys_count_loss(sys_count_pred, sys_count_target)
        else:
            sys_count_loss = ref_t.new_zeros(())

        staff_seg_logits: Optional[torch.Tensor] = out.get("staff_seg_logits")
        staff_seg_active = bool(staff_seg_logits is not None and staff_seg_target is not None and staff_seg_loss_weight > 0.0)
        if staff_seg_active:
            staff_seg_loss = compute_staff_seg_loss(staff_seg_logits, staff_seg_target)
        else:
            staff_seg_loss = ref_t.new_zeros(())

        stroke_hog_pred: Optional[torch.Tensor] = out.get("stroke_hog_pred")
        stroke_hog_active = bool(stroke_hog_pred is not None and images is not None and stroke_hog_loss_weight > 0.0)
        if stroke_hog_active:
            stroke_hog_loss = compute_stroke_hog_loss(stroke_hog_pred, images)
        else:
            stroke_hog_loss = ref_t.new_zeros(())

        # Optional text-aux / Layer 3 UTF-8 byte head loss
        eff_text_aux_w = (
            float(self.cfg.text_aux_loss_weight)
            if text_aux_loss_weight is None
            else float(text_aux_loss_weight)
        )
        text_logits: Optional[torch.Tensor] = out.get("text_logits")
        if self.cfg.bekern_full:
            # bekern-full: NEVER call legacy build_text_aux_targets; supervise lm_head_text strictly on UTF-8 byte targets.
            # Condition each text span on the exact same music-stream prefix KV + open_tok_id used by _decode_utf8_text_span().
            if text_byte_targets is not None and self.lm_head_text is not None and eff_text_aux_w > 0.0:
                mem_for_text = out.get("mem_levels", out.get("mem_final"))
                music_past_kvs = out.get("music_past_kvs")
                tgt_ids_out: Optional[torch.Tensor] = out.get("tgt_ids")
                coord_feat_out: Optional[torch.Tensor] = rinfo.get("coord_feat")
                if (
                    text_byte_inputs is not None
                    and self.tok_emb_text is not None
                    and music_past_kvs is not None
                    and tgt_ids_out is not None
                ):
                    dev = ref_t.device
                    meta_t: Optional[torch.Tensor] = None
                    l3_idx_t: Optional[torch.Tensor] = None
                    l3_indices: List[int] = []
                    max_rope_pos = 0

                    if l3_packed is not None:
                        # Zero-sync pre-packed L3 metadata from collate_uni_batch (CPU worker) + async H2D.
                        l3_indices = list(l3_packed.get("indices_list") or [])
                        meta_t = l3_packed.get("meta")
                        l3_idx_t = l3_packed.get("indices")
                        max_rope_pos = int(l3_packed.get("max_rope_pos", 0))
                        if l3_indices and meta_t is not None:
                            if meta_t.device != dev:
                                meta_t = meta_t.to(device=dev, non_blocking=(dev.type == "cuda"))
                            if l3_idx_t is not None and l3_idx_t.device != dev:
                                l3_idx_t = l3_idx_t.to(device=dev, non_blocking=(dev.type == "cuda"))
                        else:
                            l3_indices = []
                            meta_t = None
                    else:
                        bsz_tb = min(int(text_byte_inputs.shape[0]), int(tgt_ids_out.shape[0]))
                        # Batched CPU extraction fallback (unit tests / external callers without pre-packed L3).
                        is_open = _get_text_open_lut(V, tgt_ids_out.device)[
                            tgt_ids_out[:bsz_tb].clamp(0, V - 1)
                        ]
                        lm_list = (
                            layer_masks[:bsz_tb].detach().cpu().tolist()
                            if layer_masks is not None
                            else None
                        )
                        tbi_rows = text_byte_inputs[:bsz_tb].detach().cpu().tolist()
                        tbt_rows = text_byte_targets[:bsz_tb].detach().cpu().tolist()
                        is_open_rows = is_open.detach().cpu().tolist()

                        rows_in: List[List[int]] = []
                        rows_tgt: List[List[int]] = []
                        rows_rope: List[List[int]] = []
                        rows_open: List[List[int]] = []
                        rows_span: List[List[int]] = []
                        rows_off: List[List[int]] = []

                        for b in range(bsz_tb):
                            if lm_list is not None:
                                lm_b = int(lm_list[b]) if isinstance(lm_list, list) else int(lm_list)
                                if (lm_b & bekern_full.LAYER_BIT_L3) == 0:
                                    continue
                            spans_b = self._split_text_byte_spans_lists(tbi_rows[b], tbt_rows[b])
                            if not spans_b:
                                continue
                            open_positions = [pos for pos, flag in enumerate(is_open_rows[b]) if flag]
                            n_pairs = min(len(open_positions), len(spans_b))
                            if n_pairs <= 0:
                                continue
                            r_in: List[int] = []
                            r_tgt: List[int] = []
                            r_rope: List[int] = []
                            r_open: List[int] = []
                            r_span: List[int] = []
                            r_off: List[int] = []
                            for k in range(n_pairs):
                                op = int(open_positions[k])
                                s_in, s_tgt = spans_b[k]
                                lk = len(s_in)
                                base = op + 1
                                if base + lk > max_rope_pos:
                                    max_rope_pos = base + lk
                                r_in.extend(s_in)
                                r_tgt.extend(s_tgt)
                                r_rope.extend(range(base, base + lk))
                                r_open.extend([op] * lk)
                                r_span.extend([k] * lk)
                                r_off.extend(range(lk))
                            if r_in:
                                l3_indices.append(b)
                                rows_in.append(r_in)
                                rows_tgt.append(r_tgt)
                                rows_rope.append(r_rope)
                                rows_open.append(r_open)
                                rows_span.append(r_span)
                                rows_off.append(r_off)

                        if l3_indices:
                            b_l3_fb = len(l3_indices)
                            l_max = max(len(r) for r in rows_in)
                            l_pad = ((l_max + 7) // 8) * 8 if b_l3_fb > 1 else l_max
                            in_mat: List[List[int]] = []
                            tgt_mat: List[List[int]] = []
                            rope_mat: List[List[int]] = []
                            open_mat: List[List[int]] = []
                            span_mat: List[List[int]] = []
                            off_mat: List[List[int]] = []
                            for i in range(b_l3_fb):
                                pad_n = l_pad - len(rows_in[i])
                                if pad_n > 0:
                                    in_mat.append(rows_in[i] + [bekern_full.TEXT_PAD_ID] * pad_n)
                                    tgt_mat.append(rows_tgt[i] + [bekern_full.TEXT_PAD_ID] * pad_n)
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

                            # Single stacked H2D transfer for all 6 (B_l3, L_pad) int64 tensors.
                            meta_t = torch.tensor(
                                [in_mat, tgt_mat, rope_mat, open_mat, span_mat, off_mat],
                                device=dev,
                                dtype=torch.long,
                            )

                    if l3_indices and meta_t is not None:
                        b_l3 = len(l3_indices)
                        packed_in, packed_tgt, rope_positions, open_pos_t, span_id_t, offset_t = meta_t.unbind(0)

                        total_b = int(tgt_ids_out.shape[0])
                        need_idx_t = (b_l3 > 1) and not (b_l3 == total_b and l3_indices == list(range(total_b)))
                        if need_idx_t and l3_idx_t is None:
                            l3_idx_t = torch.tensor(l3_indices, device=dev, dtype=torch.long)
                        elif not need_idx_t:
                            l3_idx_t = None
                        batch_kvs, t_music = self._select_music_kvs_batch(
                            music_past_kvs, l3_indices, idx_t=l3_idx_t
                        )
                        if bool(getattr(self.cfg, "detach_text_aux_kvs", True)):
                            batch_kvs = self._detach_past_kvs(batch_kvs)
                        if coord_feat_out is None:
                            coord_l3 = None
                        elif b_l3 == int(coord_feat_out.shape[0]) and l3_indices == list(
                            range(int(coord_feat_out.shape[0]))
                        ):
                            coord_l3 = coord_feat_out
                        elif b_l3 == 1:
                            b0 = l3_indices[0]
                            coord_l3 = coord_feat_out[b0 : b0 + 1]
                        else:
                            assert l3_idx_t is not None
                            coord_l3 = coord_feat_out.index_select(0, l3_idx_t)
                        if coord_l3 is not None and bool(getattr(self.cfg, "detach_text_aux_kvs", True)):
                            coord_l3 = coord_l3.detach()

                        valid_q = span_id_t >= 0
                        music_cols = torch.arange(t_music, device=dev, dtype=torch.long).view(1, 1, t_music)
                        prefix_mask = (music_cols <= open_pos_t.unsqueeze(2)) & valid_q.unsqueeze(2)
                        intra_mask = (
                            valid_q.unsqueeze(2)
                            & valid_q.unsqueeze(1)
                            & (span_id_t.unsqueeze(2) == span_id_t.unsqueeze(1))
                            & (offset_t.unsqueeze(1) <= offset_t.unsqueeze(2))
                        )
                        packed_mask = torch.cat((prefix_mask, intra_mask), dim=2)
                        # Padded queries attend ONLY to column 0 (prevents all-False softmax -> NaN in backward).
                        packed_mask[:, :, 0] = packed_mask[:, :, 0] | (~valid_q)
                        packed_mask = packed_mask.unsqueeze(1)

                        _, _, _, span_logits, _ = self._decode_tokens_impl(
                            packed_in,
                            memory=None,
                            return_mtp=False,
                            return_aux=False,
                            past_kvs=batch_kvs,
                            use_cache=False,
                            apply_tok_dropout=False,
                            coord_feat=coord_l3,
                            use_text_emb=True,
                            rope_positions=rope_positions,
                            rope_max_pos=max_rope_pos,
                            self_attn_mask=packed_mask,
                        )
                        assert span_logits is not None
                        per_tb = F.cross_entropy(
                            span_logits.reshape(-1, span_logits.shape[-1]),
                            packed_tgt.reshape(-1),
                            ignore_index=bekern_full.TEXT_PAD_ID,
                            reduction="none",
                        ).float()
                        tb_w = compute_text_byte_payload_weights(packed_tgt, payload_weight=3.0).reshape(-1)
                        w_sum = tb_w.sum()
                        text_aux_loss = torch.where(
                            w_sum > 0.0,
                            (per_tb * tb_w).sum() / w_sum.clamp(min=1.0),
                            per_tb.sum() * 0.0,
                        ).to(out_dtype)
                    else:
                        text_aux_loss = ref_t.new_zeros(())
                elif (
                    text_byte_inputs is not None
                    and self.tok_emb_text is not None
                    and mem_for_text is not None
                ):
                    _, _, _, byte_logits, _ = self._decode_tokens_impl(
                        text_byte_inputs,
                        mem_for_text,
                        return_mtp=False,
                        return_aux=False,
                        use_cache=False,
                        apply_tok_dropout=False,
                        coord_feat=coord_feat_out,
                        use_text_emb=True,
                    )
                    assert byte_logits is not None
                    tbt_2d = text_byte_targets.to(device=byte_logits.device, dtype=torch.long)
                    per_tb = F.cross_entropy(
                        byte_logits.reshape(-1, byte_logits.shape[-1]),
                        tbt_2d.reshape(-1),
                        ignore_index=bekern_full.TEXT_PAD_ID,
                        reduction="none",
                    ).float()
                    tb_w = compute_text_byte_payload_weights(tbt_2d, payload_weight=3.0).reshape(-1)
                    text_aux_loss = ((per_tb * tb_w).sum() / tb_w.sum().clamp(min=1.0)).to(out_dtype)
                elif text_logits is not None and text_logits.shape[:2] == text_byte_targets.shape[:2]:
                    tbt_2d = text_byte_targets.to(device=text_logits.device, dtype=torch.long)
                    per_tb = F.cross_entropy(
                        text_logits.reshape(-1, text_logits.shape[-1]),
                        tbt_2d.reshape(-1),
                        ignore_index=bekern_full.TEXT_PAD_ID,
                        reduction="none",
                    ).float()
                    tb_w = compute_text_byte_payload_weights(tbt_2d, payload_weight=3.0).reshape(-1)
                    text_aux_loss = ((per_tb * tb_w).sum() / tb_w.sum().clamp(min=1.0)).to(out_dtype)
                else:
                    text_aux_loss = ref_t.new_zeros(())
            else:
                text_aux_loss = ref_t.new_zeros(())
            out.pop("music_past_kvs", None)
        elif text_logits is not None and eff_text_aux_w > 0.0:
            text_tgt, _ = build_text_aux_targets(
                targets,
                int(self.cfg.vocab_size),
                pad_id=pad_id,
                text_vocab_size=int(text_logits.shape[-1]),
            )
            text_aux_loss = F.cross_entropy(
                text_logits.reshape(-1, text_logits.shape[-1]),
                text_tgt.reshape(-1),
                ignore_index=-100,
            ).to(out_dtype)
        else:
            text_aux_loss = ref_t.new_zeros(())

        # bekern-full Layer 3 text_mode_gate BCE supervision (predicts text-span open tokens on L3-annotated rows)
        text_gate_logits: Optional[torch.Tensor] = out.get("text_gate_logits")
        eff_text_gate_w = float(text_gate_loss_weight) if self.cfg.bekern_full else 0.0
        text_gate_active = bool(self.cfg.bekern_full and text_gate_logits is not None and eff_text_gate_w > 0.0)
        if text_gate_active:
            open_lut = _get_text_open_lut(V, targets.device)
            in_range = (targets >= 0) & (targets < V)
            is_text_open_target = (in_range & open_lut[targets.clamp(0, max(0, V - 1))]).to(torch.float32)
            gate_valid = targets != pad_id
            if post_prefix_mask is not None:
                gate_valid = gate_valid & post_prefix_mask
            if layer_masks is not None:
                lm_t = (
                    layer_masks.to(device=targets.device, dtype=torch.long)
                    if isinstance(layer_masks, torch.Tensor)
                    else torch.as_tensor(layer_masks, device=targets.device, dtype=torch.long)
                )
                if lm_t.ndim == 0:
                    lm_t = lm_t.expand(targets.shape[0])
                l3_row = ((lm_t & bekern_full.LAYER_BIT_L3) != 0).unsqueeze(1)
                gate_valid = gate_valid & l3_row
            pos_weight_t = _get_pos_weight_tensor(
                float(self.cfg.text_mode_gate_pos_weight), text_gate_logits.device
            )
            per_pos_bce = F.binary_cross_entropy_with_logits(
                text_gate_logits.float(),
                is_text_open_target,
                pos_weight=pos_weight_t,
                reduction="none",
            )
            gv_f = gate_valid.to(torch.float32)
            text_gate_loss = ((per_pos_bce * gv_f).sum() / gv_f.sum().clamp(min=1.0)).to(out_dtype)
        else:
            text_gate_loss = ref_t.new_zeros(())

        # Optional BD3-LM + ReMDM-conf complementary masked-diffusion repair loss
        eff_bd3_w = float(bd3_repair_weight)
        mem_final_bd3: Optional[torch.Tensor] = out.get("mem_final")
        bd3_active = bool(getattr(self, "bd3_repair_head", None) is not None and mem_final_bd3 is not None and eff_bd3_w > 0.0)
        if bd3_active:
            bd3_repair_loss = compute_bd3_repair_loss(
                self,
                mem_final_bd3,
                targets,
                n_views=int(bd3_n_views),
                is_v1_schema=is_v1_schema,
                v2a_token_ids=v2a_token_ids,
                has_v1_schema=has_v1_schema,
                layer_masks=layer_masks,
                layer_target_mask=target_mask,
                layer_suppress_mask=layer_suppress_mask,
            ).to(out_dtype)
        else:
            bd3_repair_loss = ref_t.new_zeros(())

        # Wave-A EXP-A01: smooth columnar staff-rectifier regularization
        rect_dy_t: Optional[torch.Tensor] = out.get("rect_dy")
        eff_rect_w = float(self.cfg.rectifier_smooth_weight) if self.cfg.enable_staff_rectifier else 0.0
        rect_active = bool(rect_dy_t is not None and eff_rect_w > 0.0)
        if rect_active:
            rect_smooth_loss = ColumnarStaffRectifier.smoothness_loss(rect_dy_t).to(out_dtype)
        else:
            rect_smooth_loss = ref_t.new_zeros(())

        # Wave-A EXP-A12: Vertical-Profile StructureVerifyHead supervision
        vp_sys_pred: Optional[torch.Tensor] = out.get("vprofile_sys_pred")
        vp_staves_pred: Optional[torch.Tensor] = out.get("vprofile_staves_pred")
        eff_vp_w = float(self.cfg.vprofile_struct_loss_weight) if self.cfg.enable_vprofile_struct_head else 0.0
        vp_active = bool(vp_sys_pred is not None and eff_vp_w > 0.0)
        if vp_active:
            non_content = (
                (targets == pad_id)
                | (targets == self.cfg.resolved_eos_id())
                | (targets == self.cfg.resolved_bos_id())
            )
            if self.cfg.bekern_full:
                for sid in bekern_full.SCHEMA_TOKEN_IDS:
                    non_content = non_content | (targets == int(sid))
            has_content_bool = (~non_content).any(dim=1)
            if sys_count_target is not None:
                vp_sys_tgt = sys_count_target.to(device=vp_sys_pred.device, dtype=vp_sys_pred.dtype)
            else:
                has_c = has_content_bool.to(vp_sys_pred.dtype)
                vp_sys_tgt = has_c * ((targets == self.cfg.resolved_sys_id()).sum(dim=1).to(vp_sys_pred.dtype) + 1.0)
            vp_sys_loss = compute_sys_count_loss(vp_sys_pred, vp_sys_tgt).to(out_dtype)
            if vp_staves_pred is not None:
                staff_def_id = (
                    bekern_full.FULL_TOKEN_TO_ID.get("<staff-def>")
                    if self.cfg.bekern_full
                    else None
                )
                has_c_staves = has_content_bool
                if sys_count_target is not None:
                    has_c_staves = has_c_staves & (vp_sys_tgt.to(device=vp_staves_pred.device) != 0.0)
                has_c = has_c_staves.to(vp_staves_pred.dtype)
                if staff_def_id is not None:
                    sd_cnt = (targets == int(staff_def_id)).sum(dim=1).to(vp_staves_pred.dtype)
                    staves_tgt = has_c * sd_cnt.clamp(min=1.0)
                else:
                    staves_tgt = has_c
                if layer_masks is not None:
                    l0_active = (
                        (layer_masks.to(device=vp_staves_pred.device) & bekern_full.LAYER_BIT_L0) != 0
                    ).to(vp_staves_pred.dtype)
                    per_s = F.smooth_l1_loss(vp_staves_pred, staves_tgt, reduction="none")
                    l0_sum = l0_active.sum()
                    vp_staves_loss = torch.where(
                        l0_sum > 0.0,
                        (per_s * l0_active).sum() / l0_sum.clamp(min=1.0),
                        per_s.sum() * 0.0,
                    ).to(out_dtype)
                else:
                    vp_staves_loss = F.smooth_l1_loss(vp_staves_pred, staves_tgt).to(out_dtype)
            else:
                vp_staves_loss = ref_t.new_zeros(())
            vprofile_struct_loss = vp_sys_loss + 0.5 * vp_staves_loss
        else:
            vprofile_struct_loss = ref_t.new_zeros(())

        tw = getattr(self, "task_weights", None)
        if tw is not None:
            text_aux_active = bool(eff_text_aux_w > 0.0 and text_aux_loss.requires_grad)
            total_loss = (
                ce_loss
                + tw.weight_loss("mtp", mtp_loss, mtp_loss_weight, active=mtp_active)
                + tw.weight_loss("router_sal", saliency_loss, saliency_loss_weight, active=saliency_active)
                + tw.weight_loss("sys_y", sys_y_loss, sys_y_loss_weight, active=sys_y_active)
                + tw.weight_loss("sys_count", sys_count_loss, sys_count_loss_weight, active=sys_count_active)
                + tw.weight_loss("staff_seg", staff_seg_loss, staff_seg_loss_weight, active=staff_seg_active)
                + tw.weight_loss("stroke_hog", stroke_hog_loss, stroke_hog_loss_weight, active=stroke_hog_active)
                + tw.weight_loss("text_aux", text_aux_loss, eff_text_aux_w, active=text_aux_active)
                + tw.weight_loss("mode_gate", text_gate_loss, eff_text_gate_w, active=text_gate_active)
                + tw.weight_loss("bd3_repair", bd3_repair_loss, eff_bd3_w, active=bd3_active)
                + tw.weight_loss("rect_smooth", rect_smooth_loss, eff_rect_w, active=rect_active)
                + tw.weight_loss("vprofile_struct", vprofile_struct_loss, eff_vp_w, active=vp_active)
            )
        else:
            total_loss = (
                ce_loss
                + mtp_loss_weight * mtp_loss
                + saliency_loss_weight * saliency_loss
                + sys_y_loss_weight * sys_y_loss
                + sys_count_loss_weight * sys_count_loss
                + staff_seg_loss_weight * staff_seg_loss
                + stroke_hog_loss_weight * stroke_hog_loss
                + eff_text_aux_w * text_aux_loss
                + eff_text_gate_w * text_gate_loss
                + eff_bd3_w * bd3_repair_loss
                + eff_rect_w * rect_smooth_loss
                + eff_vp_w * vprofile_struct_loss
            )
        return {
            "loss": total_loss,
            "ce_loss": ce_loss,
            "mtp_loss": mtp_loss,
            "saliency_loss": saliency_loss,
            "sys_y_loss": sys_y_loss,
            "sys_count_loss": sys_count_loss,
            "staff_seg_loss": staff_seg_loss,
            "stroke_hog_loss": stroke_hog_loss,
            "text_aux_loss": text_aux_loss,
            "text_gate_loss": text_gate_loss,
            "bd3_repair_loss": bd3_repair_loss,
            "rect_smooth_loss": rect_smooth_loss,
            "vprofile_struct_loss": vprofile_struct_loss,
            "train_ink_recall": train_ink_recall_t,
        }

    def param_summary(self, int4_block_size: int = 32) -> Dict[str, Any]:
        """Return exact parameter breakdown and WebGPU FP16/INT4/Hybrid byte estimates."""
        def _count(mod: Optional[nn.Module]) -> int:
            return sum(p.numel() for p in mod.parameters()) if mod is not None else 0

        total_params = _count(self)
        backbone_params = _count(self.backbone)
        encoder_params = _count(self.encoder)
        router_params = _count(getattr(self.encoder, "router", None))
        coord_mlp_params = _count(self.coord_mlp)
        deepstack_params = _count(self.deepstack_fusions)
        bd3_params = _count(getattr(self, "bd3_repair_head", None))
        decoder_params = (
            _count(self.tok_emb)
            + _count(self.tok_emb_text)
            + deepstack_params
            + _count(self.dec_layers)
            + _count(self.dec_norm)
            + _count(self.lm_head)
        )
        mtp_params = _count(self.mtp_heads)
        keep_sys_count = bool(self.band_bias_alpha is not None and self.vprofile_struct_head is None)
        keep_staff_seg = bool(
            getattr(self.cfg, "staff_geometry_field", False)
            or getattr(self.cfg, "enable_vprofile_struct_head", False)
        )
        aux_params = (
            _count(self.sys_y_head)
            + (0 if keep_sys_count else _count(self.sys_count_head))
            + _count(self.sys_staff_bar_head)
            + (0 if keep_staff_seg else _count(self.staff_seg_head))
            + _count(self.stroke_hog_head)
            + _count(getattr(self, "task_weights", None))
            + (0 if self.cfg.bekern_full else _count(self.lm_head_text))
        )
        infer_params = total_params - aux_params - mtp_params

        # Exact Hybrid FP16/INT4-QAT split (matching QATInt4ControllerV2 target roots, excluding MTP/aux):
        int4_roots: Tuple[Optional[nn.Module], ...] = (
            getattr(self.encoder, "axial_layers", None),
            getattr(self.encoder, "patch_merger", None),
            getattr(self.encoder, "global_layers", None),
            self.deepstack_fusions,
            self.dec_layers,
            getattr(self, "bd3_repair_head", None),
            self.lm_head,
        )
        int4_weight_params = 0
        for root in int4_roots:
            if root is None:
                continue
            for m in root.modules():
                if isinstance(m, nn.Linear) and m.out_features > 1:
                    int4_weight_params += m.weight.numel()
        fp16_keep_params = infer_params - int4_weight_params

        mtp_int4_weight_params = 0
        for m in self.mtp_heads.modules():
            if isinstance(m, nn.Linear) and m.out_features > 1:
                mtp_int4_weight_params += m.weight.numel()
        mtp_fp16_keep_params = mtp_params - mtp_int4_weight_params

        scale_bytes_per_param = 2.0 / float(int4_block_size)  # FP16 scale per block_size weights
        int4_raw_mb = (infer_params * 0.5) / 1_000_000.0
        int4_scaled_mb = (infer_params * (0.5 + scale_bytes_per_param)) / 1_000_000.0
        hybrid_raw_mb = (fp16_keep_params * 2.0 + int4_weight_params * 0.5) / 1_000_000.0
        hybrid_scaled_mb = (
            fp16_keep_params * 2.0 + int4_weight_params * (0.5 + scale_bytes_per_param)
        ) / 1_000_000.0
        hybrid_with_mtp_mb = (
            (fp16_keep_params + mtp_fp16_keep_params) * 2.0
            + (int4_weight_params + mtp_int4_weight_params) * (0.5 + scale_bytes_per_param)
        ) / 1_000_000.0

        return {
            "total_params": total_params,
            "infer_params": infer_params,
            "backbone_params": backbone_params,
            "encoder_params": encoder_params,
            "router_params": router_params,
            "coord_mlp_params": coord_mlp_params,
            "deepstack_params": deepstack_params,
            "decoder_params": decoder_params,
            "bd3_params": bd3_params,
            "mtp_params": mtp_params,
            "aux_params": aux_params,
            "int4_weight_params": int4_weight_params,
            "fp16_keep_params": fp16_keep_params,
            "fp16_mb": (infer_params * 2.0) / 1_000_000.0,
            "pure_int4_mb": int4_raw_mb,
            "pure_int4_with_scales_mb": int4_scaled_mb,
            "hybrid_fp16_int4_mb": hybrid_raw_mb,
            "hybrid_fp16_int4_with_scales_mb": hybrid_scaled_mb,
            "hybrid_fp16_int4_with_mtp_mb": hybrid_with_mtp_mb,
        }


# ---------------------------------------------------------------------------
# 6. Iter 16 bekern-full Warm-Start & 2-Stage Freeze/Unfreeze Helpers
# ---------------------------------------------------------------------------

def warm_start_from_v265_checkpoint(
    model: UniOMRv2Net,
    ckpt_or_path: Any,
    new_tok_std: float = 0.02,
) -> Dict[str, Any]:
    """Warm-start a ``bekern-full`` model from a legacy ``vocab_size=265`` checkpoint.

    Safely copies:
      - ``tok_emb.weight[:265]``, ``lm_head.weight[:265]`` (and bias if any), and any
        ``mtp_heads`` vocab-axis slices ``[:265]``; newly appended rows ``[265:]`` are
        freshly initialized with small normal std (``new_tok_std=0.02``; biases zeroed).
      - ``encoder.register_tokens`` across ``0 -> 8`` or ``4 -> 8`` (copying ``[:, :min_r, :]``
        and leaving extra register slots freshly initialized with std ``new_tok_std``).
      - Newly added or resized Layer 3 ``tok_emb_text`` / ``lm_head_text`` / ``text_mode_gate``
        weights without failing ``strict=False``.
    """
    if isinstance(ckpt_or_path, (str, Path)):
        try:
            raw_ckpt = torch.load(str(ckpt_or_path), map_location="cpu", weights_only=True)
        except Exception:
            raw_ckpt = torch.load(str(ckpt_or_path), map_location="cpu", weights_only=False)
    else:
        raw_ckpt = ckpt_or_path

    if isinstance(raw_ckpt, dict):
        if "model" in raw_ckpt and isinstance(raw_ckpt["model"], dict):
            raw_sd_in: Dict[str, torch.Tensor] = raw_ckpt["model"]
        elif "state_dict" in raw_ckpt and isinstance(raw_ckpt["state_dict"], dict):
            raw_sd_in = raw_ckpt["state_dict"]
        elif "ema_state_dict" in raw_ckpt and isinstance(raw_ckpt["ema_state_dict"], dict):
            raw_sd_in = raw_ckpt["ema_state_dict"]
        elif "ema_model" in raw_ckpt and isinstance(raw_ckpt["ema_model"], dict):
            raw_sd_in = raw_ckpt["ema_model"]
        else:
            raw_sd_in = raw_ckpt
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(raw_ckpt)!r}")

    # Strip torch.compile / DDP prefixes (_orig_mod., module.) cleanly.
    raw_sd: Dict[str, torch.Tensor] = {}
    for raw_k, raw_v in raw_sd_in.items():
        if not isinstance(raw_v, torch.Tensor):
            continue
        k = str(raw_k)
        while k.startswith("_orig_mod.") or k.startswith("module."):
            if k.startswith("_orig_mod."):
                k = k[len("_orig_mod."):]
            elif k.startswith("module."):
                k = k[len("module."):]
        raw_sd[k] = raw_v

    model_sd = model.state_dict()
    old_v = int(bekern_full.LEGACY_VOCAB_SIZE)  # 265
    if "tok_emb.weight" in raw_sd and raw_sd["tok_emb.weight"].ndim == 2:
        old_v = int(raw_sd["tok_emb.weight"].shape[0])
    new_v = int(model.cfg.vocab_size)

    vocab_key_markers = ("tok_emb", "lm_head", "mtp_head", "mtp_heads")
    filtered_sd: Dict[str, torch.Tensor] = {}
    vocab_expanded: List[str] = []
    register_expanded: List[str] = []
    patch_merger_projected: List[str] = []
    shape_skipped: List[str] = []
    unexpected_keys: List[str] = []

    for k, v in raw_sd.items():
        if k not in model_sd:
            unexpected_keys.append(k)
            continue
        dst = model_sd[k]
        if tuple(v.shape) == tuple(dst.shape):
            filtered_sd[k] = v.to(dtype=dst.dtype)
            continue

        # 1. Append-only vocab expansion: copy [:old_v] verbatim, fresh-init [old_v:] with std=new_tok_std
        if (
            new_v > old_v
            and v.ndim >= 1
            and int(v.shape[0]) == old_v
            and int(dst.shape[0]) == new_v
            and tuple(v.shape[1:]) == tuple(dst.shape[1:])
            and any(marker in k for marker in vocab_key_markers)
            and ("lm_head_text" not in k)
            and ("tok_emb_text" not in k)
        ):
            out = torch.empty_like(dst)
            if out.ndim >= 2:
                nn.init.normal_(out, mean=0.0, std=float(new_tok_std))
            else:
                nn.init.zeros_(out)
            out[:old_v] = v.to(dtype=out.dtype)
            filtered_sd[k] = out
            vocab_expanded.append(k)
            continue

        # 2. Register tokens expansion (e.g. 4 -> 8): copy [:min_r], fresh-init [min_r:]
        if (
            k.endswith("register_tokens")
            and v.ndim == 3
            and dst.ndim == 3
            and int(v.shape[0]) == int(dst.shape[0])
            and int(v.shape[2]) == int(dst.shape[2])
        ):
            out = torch.empty_like(dst)
            nn.init.normal_(out, mean=0.0, std=float(new_tok_std))
            copy_r = min(int(v.shape[1]), int(dst.shape[1]))
            if copy_r > 0:
                out[:, :copy_r, :] = v[:, :copy_r, :].to(dtype=out.dtype)
            filtered_sd[k] = out
            register_expanded.append(f"{k}:{v.shape[1]}->{dst.shape[1]}")
            model._warm_start_old_registers = copy_r
            continue

        # 2b. Zero-shock PatchMerger2x2 -> PatchMerger1x2 projection: (D, 4*D) -> (D, 2*D)
        if (
            k.endswith("patch_merger.fc1.weight")
            and v.ndim == 2
            and dst.ndim == 2
            and int(v.shape[0]) == int(dst.shape[0])
            and int(v.shape[1]) == 2 * int(dst.shape[1])
            and (int(v.shape[1]) % 4 == 0)
        ):
            filtered_sd[k] = warm_start_patch_merger_2x2_to_1x2(v).to(dtype=dst.dtype)
            patch_merger_projected.append(f"{k}:{tuple(v.shape)}->{tuple(dst.shape)}")
            continue

        # 3. Any other shape mismatch (e.g. Iter 15 lm_head_text 129 -> Iter 16 259): leave freshly initialized
        shape_skipped.append(f"{k}:{tuple(v.shape)}!={tuple(dst.shape)}")

    if len(filtered_sd) == 0:
        raise RuntimeError(
            f"warm_start_from_v265_checkpoint loaded 0 matching parameters "
            f"(unexpected={len(unexpected_keys)}, shape_skipped={len(shape_skipped)})"
        )

    inc = model.load_state_dict(filtered_sd, strict=False)
    all_unexpected = list(unexpected_keys) + [
        uk for uk in inc.unexpected_keys if uk not in unexpected_keys
    ]
    return {
        "loaded_count": len(filtered_sd),
        "old_vocab_size": old_v,
        "new_vocab_size": new_v,
        "vocab_expanded": vocab_expanded,
        "register_expanded": register_expanded,
        "patch_merger_projected": patch_merger_projected,
        "missing_keys": list(inc.missing_keys),
        "unexpected_keys": all_unexpected,
        "shape_skipped": shape_skipped,
    }


def _is_bekern_stage1_trainable_name(name: str) -> bool:
    """Return True for parameters kept trainable during Iter 16 Stage-1 freeze (Mitigation #10)."""
    if name in ("tok_emb.weight", "lm_head.weight", "lm_head.bias"):
        return True
    if name.endswith("register_tokens"):
        return True
    if name.startswith("lm_head_text.") or name.startswith("tok_emb_text.") or name.startswith("text_mode_gate."):
        return True
    if (
        ".mode_gate." in name
        or name.endswith(".film_gamma")
        or name.endswith(".film_beta")
        or ".q_down." in name
        or ".q_up." in name
    ):
        return True
    return False


def restore_bekern_full_stage1_frozen_slices(model: UniOMRv2Net) -> int:
    """Restore frozen Stage-1 parameter slices after ``opt.step()`` (protects against AdamW weight decay).

    Keeps legacy ``tok_emb.weight[:265]``, ``lm_head.weight[:265]``, and any copied
    ``register_tokens[:, :old_r, :]`` bit-exact invariant even under ``AdamW(weight_decay > 0)``.
    """
    frozen_slices: Dict[str, Tuple[int, int, torch.Tensor]] = getattr(model, "_stage1_frozen_slices", {})
    if not frozen_slices:
        return 0
    param_map = dict(model.named_parameters())
    restored = 0
    with torch.no_grad():
        for name, (dim, end_idx, snap) in frozen_slices.items():
            p = param_map.get(name)
            if p is None:
                continue
            snap_dev = snap.to(device=p.device, dtype=p.dtype)
            if dim == 0:
                p[:end_idx].copy_(snap_dev)
            elif dim == 1:
                p[:, :end_idx, ...].copy_(snap_dev)
            restored += 1
    return restored


def set_bekern_full_stage(
    model: UniOMRv2Net,
    stage: int,
    legacy_vocab_size: int = bekern_full.LEGACY_VOCAB_SIZE,
    legacy_register_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Configure Iter 16 2-stage freeze/unfreeze schedule (Mitigation #10).

    - ``stage == 1``: freezes encoder + core decoder layers, keeping ONLY:
        * new token rows ``[legacy_vocab_size:]`` in ``tok_emb`` & ``lm_head``
          (enforced via backward gradient hooks zeroing ``grad[:legacy_vocab_size]``
          PLUS frozen snapshots restored by ``restore_bekern_full_stage1_frozen_slices``
          after ``opt.step()`` so AdamW decoupled weight decay never drifts ``[:265]``),
        * ``encoder.register_tokens`` (preserving ``[:, :old_r, :]`` if warm-started),
        * ``ModeGate`` parameters (``mode_gate``, ``film_gamma/beta``, ``q_down/q_up``, ``text_mode_gate``),
        * Layer 3 ``tok_emb_text`` & ``lm_head_text``.
    - ``stage == 2`` (or ``stage == 0``): removes all Stage-1 gradient hooks and
      frozen snapshots, and unfreezes every parameter in ``model`` for joint fine-tuning.
    """
    st = int(stage)
    if st not in (0, 1, 2):
        raise ValueError(f"stage must be 0, 1, or 2, got {stage!r}")

    # Always clear any prior Stage-1 hooks & frozen snapshots first so repeated calls stay idempotent.
    old_hooks = getattr(model, "_bekern_stage1_hooks", None)
    if old_hooks:
        for h in old_hooks:
            try:
                h.remove()
            except Exception:
                pass
    model._bekern_stage1_hooks = []
    model._stage1_frozen_slices = {}

    if st in (0, 2):
        for p in model.parameters():
            p.requires_grad_(True)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {
            "stage": st,
            "trainable_params": trainable,
            "frozen_params": 0,
            "n_hooks": 0,
        }

    # Stage 1: freeze core; train only new vocab rows, register_tokens, ModeGate, and text head.
    cut = int(legacy_vocab_size)
    old_r = (
        int(legacy_register_tokens)
        if legacy_register_tokens is not None
        else int(getattr(model, "_warm_start_old_registers", 0))
    )
    hooks: List[Any] = []
    frozen_slices: Dict[str, Tuple[int, int, torch.Tensor]] = {}
    for name, p in model.named_parameters():
        if _is_bekern_stage1_trainable_name(name):
            p.requires_grad_(True)
            if name in ("tok_emb.weight", "lm_head.weight", "lm_head.bias") and p.shape[0] > cut:
                frozen_slices[name] = (0, cut, p[:cut].detach().clone())

                def _make_zero_prefix_hook(prefix_len: int):
                    def _hook(grad: torch.Tensor) -> torch.Tensor:
                        if grad is None:
                            return grad
                        out = grad.clone()
                        out[:prefix_len].zero_()
                        return out
                    return _hook

                hooks.append(p.register_hook(_make_zero_prefix_hook(cut)))
            elif name.endswith("register_tokens") and old_r > 0 and p.ndim == 3 and p.shape[1] > old_r:
                frozen_slices[name] = (1, old_r, p[:, :old_r, :].detach().clone())

                def _make_zero_reg_hook(prefix_r: int):
                    def _hook(grad: torch.Tensor) -> torch.Tensor:
                        if grad is None:
                            return grad
                        out = grad.clone()
                        out[:, :prefix_r, :].zero_()
                        return out
                    return _hook

                hooks.append(p.register_hook(_make_zero_reg_hook(old_r)))
        else:
            p.requires_grad_(False)

    model._bekern_stage1_hooks = hooks
    model._stage1_frozen_slices = frozen_slices
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {
        "stage": 1,
        "trainable_params": trainable,
        "frozen_params": frozen,
        "n_hooks": len(hooks),
        "n_frozen_slices": len(frozen_slices),
    }

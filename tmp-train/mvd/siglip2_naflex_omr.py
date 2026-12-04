"""SigLIP2-SO400M-NaFlex dynamic-aspect ViT encoder adapter for UniOMR v2 (EXP-Z0 Arm C / Option C2).

Replaces ``AnisotropicMusicBackbone`` + ``HybridAxialMergerEncoder`` (including
``InkTokenRouterV2``) with a pretrained ``Siglip2VisionModel`` (NaFlex native
aspect-ratio dynamic patching, 16px patch acuity) followed by a single
``RMSNorm + Linear(hidden_size -> d_model)`` projection into the warm-started
``UniOMRv2Net`` ``bekern-full`` decoder.

Design invariants:
  - ZERO ``InkTokenRouter`` / pixel-threshold heuristics (100% full patch grid).
  - ZERO custom conv stem / multi-head layout aux heads.
  - Exact patch-layout & normalization parity with ``Siglip2ImageProcessor``
    (``[0, 1] -> [-1, 1]`` and ``(h_p, w_p, P, P, C)`` channels-last patches).
  - Native ``UniOMRv2Net`` contract: returns ``(mem_levels, router_info)`` so
    ``train_uni_v2.py``, ``eval_uni_suite31.py``, ``eval_uni_northstar_infer.py``
    (``--raw-decode``), and ``TopKTeacherCache`` logit-KD to ``< 55 MB``
    ``edge85m`` work without custom eval forks.
  - Offline-safe checkpoints: caches ``vision_config`` dict into ``UniOMRv2Config``
    so reloading fine-tuned checkpoints requires zero Hugging Face Hub calls.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_SIGLIP2_MODEL_ID: str = "google/siglip2-so400m-patch16-naflex"


class _Siglip2RMSNorm(nn.Module):
    """Lightweight RMSNorm for the SigLIP2 -> UniOMR decoder projection."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))
        self._normalized_shape: Tuple[int, ...] = (int(dim),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm") and not torch.onnx.is_in_onnx_export():
            if x.dtype in (torch.bfloat16, torch.float16):
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    return F.rms_norm(
                        x, self._normalized_shape, self.weight.to(x.dtype), self.eps
                    )
            return F.rms_norm(x, self._normalized_shape, self.weight, self.eps)
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight.to(x.dtype)


def compute_naflex_patch_grid(
    height: int,
    width: int,
    patch_size: int = 16,
    max_num_patches: int = 1536,
) -> Tuple[int, int]:
    """Compute aspect-ratio-preserving ``(h_p, w_p)`` patch grid with ``h_p * w_p <= max_num_patches``.

    Never upscales small images beyond their native ``round(dim / patch_size)``
    grid, and preserves the exact aspect ratio ``height / width`` when downscaling
    large pages to fit within ``max_num_patches``.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Expected positive image dims, got ({height}, {width})")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be > 0, got {patch_size}")
    if max_num_patches <= 0:
        raise ValueError(f"max_num_patches must be > 0, got {max_num_patches}")

    h_p = max(1, int(round(float(height) / float(patch_size))))
    w_p = max(1, int(round(float(width) / float(patch_size))))

    if h_p * w_p > max_num_patches:
        scale = math.sqrt(float(max_num_patches) / float(h_p * w_p))
        h_p = max(1, int(math.floor(h_p * scale)))
        w_p = max(1, int(math.floor(w_p * scale)))
        while h_p * w_p > max_num_patches:
            if h_p >= w_p and h_p > 1:
                h_p -= 1
            elif w_p > 1:
                w_p -= 1
            else:
                break

    return h_p, w_p


def patchify_for_siglip2(
    images: torch.Tensor,
    patch_size: int = 16,
    max_num_patches: int = 1536,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """Convert ``(B, C, H, W)`` ``[0, 1]`` images to SigLIP2 NaFlex inputs.

    Matches ``transformers.Siglip2ImageProcessor`` exactly:
      - Normalizes ``[0, 1]`` -> ``[-1, 1]`` (``mean=0.5, std=0.5``).
      - Patchifies into ``(B, h_p * w_p, patch_size * patch_size * 3)`` with
        channels-last order inside each patch: ``(h_p, w_p, P, P, C)``.
      - Produces dense ``pixel_attention_mask`` (all ones, zero padded patches)
        and ``spatial_shapes`` ``(B, 2)`` = ``[[h_p, w_p], ...]``.
    """
    if images.ndim != 4:
        raise ValueError(f"Expected 4D (B, C, H, W) images tensor, got shape {tuple(images.shape)}")
    B, C, H, W = images.shape
    x = images
    if C == 1:
        x = x.expand(B, 3, H, W)
        C = 3
    elif C != 3:
        raise ValueError(f"SigLIP2 expects 3-channel RGB images, got C={C}")

    h_p, w_p = compute_naflex_patch_grid(H, W, patch_size=patch_size, max_num_patches=max_num_patches)
    target_h = h_p * patch_size
    target_w = w_p * patch_size
    if H != target_h or W != target_w:
        x = F.interpolate(
            x.float(),
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).to(dtype=images.dtype)

    # SigLIP2 standard normalization: mean=0.5, std=0.5 on [0, 1] input -> [-1, 1]
    x = x * 2.0 - 1.0

    # Exact Siglip2ImageProcessor.convert_image_to_patches layout:
    # (B, C, h_p, P, w_p, P) -> (B, h_p, w_p, P, P, C) -> (B, h_p * w_p, P * P * C)
    n_patches = h_p * w_p
    patches = (
        x.reshape(B, C, h_p, patch_size, w_p, patch_size)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(B, n_patches, patch_size * patch_size * C)
    )

    device = images.device
    pixel_attention_mask = torch.ones((B, n_patches), device=device, dtype=torch.long)
    spatial_shapes = torch.tensor([[h_p, w_p]], device=device, dtype=torch.long).expand(B, 2).contiguous()
    return patches, pixel_attention_mask, spatial_shapes, (h_p, w_p)


class Siglip2NaFlexOmrEncoder(nn.Module):
    """Pretrained SigLIP2-NaFlex Vision Encoder + RMSNorm/Linear projection for UniOMR v2.

    Exposes the exact ``(mem_levels, router_info)`` interface consumed by
    ``UniOMRv2Net.encode_image`` with ZERO ``InkTokenRouter`` and ZERO custom
    convolutional stem.
    """

    def __init__(
        self,
        d_model: int,
        model_id: str = DEFAULT_SIGLIP2_MODEL_ID,
        max_num_patches: int = 1536,
        pretrained: bool = True,
        vision_config: Optional[Mapping[str, Any]] = None,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        try:
            from transformers import Siglip2VisionConfig, Siglip2VisionModel
        except ImportError as exc:
            raise ImportError(
                "Siglip2NaFlexOmrEncoder requires transformers with Siglip2VisionModel "
                "(e.g. transformers >= 4.49)."
            ) from exc

        self.d_model = int(d_model)
        self.model_id = str(model_id)
        self.max_num_patches = int(max_num_patches)

        if vision_config is not None and not pretrained:
            v_cfg = Siglip2VisionConfig(**dict(vision_config))
            self.vision_model = Siglip2VisionModel(v_cfg)
        elif pretrained:
            self.vision_model = Siglip2VisionModel.from_pretrained(self.model_id)
        else:
            v_cfg = Siglip2VisionConfig.from_pretrained(self.model_id)
            self.vision_model = Siglip2VisionModel(v_cfg)

        if grad_checkpoint:
            self.vision_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        self.patch_size: int = int(self.vision_model.config.patch_size)
        self.hidden_size: int = int(self.vision_model.config.hidden_size)

        # Single clean RMSNorm + Linear projection into UniOMR v2 decoder d_model
        self.proj_norm = _Siglip2RMSNorm(self.hidden_size)
        self.proj = nn.Linear(self.hidden_size, self.d_model, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def vision_config_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable Siglip2VisionConfig dict for offline checkpoint reload."""
        return dict(self.vision_model.config.to_dict())

    def forward(
        self,
        images: torch.Tensor,
        keep_ratio_override: Optional[float] = None,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Dict[str, Any]]:
        """Encode ``(B, 3, H, W)`` images into ``(mem, mem, mem)`` and full-grid ``router_info``."""
        del keep_ratio_override  # Zero InkTokenRouter: all NaFlex patches are kept.

        patches, pixel_attention_mask, spatial_shapes, grid_hw = patchify_for_siglip2(
            images,
            patch_size=self.patch_size,
            max_num_patches=self.max_num_patches,
        )
        vis_out = self.vision_model(
            pixel_values=patches,
            pixel_attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
        )
        hidden = vis_out.last_hidden_state  # (B, N, hidden_size)
        mem = self.proj(self.proj_norm(hidden))  # (B, N, d_model)

        B, n_patches, _ = mem.shape
        kept_idx = (
            torch.arange(n_patches, device=mem.device, dtype=torch.long)
            .unsqueeze(0)
            .expand(B, n_patches)
        )
        router_info: Dict[str, Any] = {
            "kept_idx": kept_idx,
            "kept_idx_ext": kept_idx,
            "grid_hw": grid_hw,
            "n_bg_summary": 0,
            "is_full_grid": True,
            "n_in": int(n_patches),
            "n_out": int(n_patches),
            "keep_ratio_actual": 1.0,
            "saliency_logits": None,
            "ink_target": None,
            "saliency_map": None,
            "ink_recall": 1.0,
            "spatial_shapes": spatial_shapes,
            "vision_backbone": "siglip2_naflex",
        }
        return (mem, mem, mem), router_info


def summarize_siglip2_warm_start(
    model_keys: Sequence[str],
    loaded_keys: Sequence[str],
    missing_keys: Sequence[str],
    unexpected_keys: Sequence[str],
) -> Dict[str, Any]:
    """Categorize state_dict keys when warm-starting a SigLIP2-NaFlex UniOMRv2Net from a legacy checkpoint."""
    model_key_set = set(model_keys)
    loaded_in_model = sorted(k for k in loaded_keys if k in model_key_set)
    decoder_loaded = [
        k for k in loaded_in_model if not k.startswith("encoder.")
    ]
    siglip2_preserved = [
        k for k in missing_keys if k.startswith("encoder.vision_model.")
    ]
    fresh_proj = [
        k for k in missing_keys if k.startswith(("encoder.proj_norm.", "encoder.proj."))
    ]
    other_missing = [
        k
        for k in missing_keys
        if not k.startswith(("encoder.vision_model.", "encoder.proj_norm.", "encoder.proj."))
    ]
    skipped_legacy_enc = [
        k for k in unexpected_keys if k.startswith(("backbone.", "encoder."))
    ]
    return {
        "decoder_loaded_count": len(decoder_loaded),
        "siglip2_preserved_count": len(siglip2_preserved),
        "fresh_proj_keys": list(fresh_proj),
        "other_missing_keys": list(other_missing),
        "skipped_legacy_encoder_count": len(skipped_legacy_enc),
    }


__all__ = [
    "DEFAULT_SIGLIP2_MODEL_ID",
    "compute_naflex_patch_grid",
    "patchify_for_siglip2",
    "Siglip2NaFlexOmrEncoder",
    "summarize_siglip2_warm_start",
]

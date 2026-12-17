"""Encoder-Side Joint-SFT + EMA-Anchored Unlabeled Real-HW JEPA Module.

Train-only external JEPA head (``~1.18M`` params for ``d_model=768``, NEVER
attached inside ``UniOMRv2Net`` so edge inference cost is strictly ``0%``):
  - ``IJEPAPredictor`` & ``JointSFTJEPAHead`` (+ checkpoint & AdamW helpers)
  - ``anisotropic_staff_measure_mask``: 2D staff-segment & measure/chord
    blocking over ``kept_idx`` foreground tokens, strictly bounded in
    ``[mask_min, mask_max]`` with >=1 masked and >=1 visible token per page
    (leaving ``n_bg_summary`` and ``register_tokens`` untouched).
  - ``compute_jepa_vicreg_loss``: hinge variance + off-diagonal covariance
    regularizer preventing dimensional collapse.
  - ``compute_jepa_hw_ssl_loss``: masked L1+cosine predictor loss, visible
    foreground L2 EMA-anchor loss (breaks O(d) rotation drift), VICReg loss,
    and optional Sobel Stroke-HOG loss via ``uni_omr_v2.compute_stroke_hog_loss``.
  - ``UnlabeledRealHWManifestLoader``: multi-JSONL manifest loader with relative
    path resolution, ``PATH_DENYLIST`` & Tier-1 commercial allowlist gates,
    and deterministic mult-16 batch sampling resized to ``<= max_dim``.
"""

from __future__ import annotations

import math
import os
import random
import re
import sys
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from uni_omr import _pil_to_chw_tensor, _resize_fullpage_pil, _round_mult16  # noqa: E402
import uni_omr_v2 as _u2  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Train-Only External JEPA Predictor & Head (~1.18M params at d_model=768)
# ---------------------------------------------------------------------------

class IJEPAPredictor(nn.Sequential):
    """Lightweight LayerNorm + 2-layer GELU MLP predictor (train-only)."""

    def __init__(self, d_model: int = 768) -> None:
        self.d_model = int(d_model)
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        super().__init__(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model, bias=True),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model, bias=True),
        )


class JointSFTJEPAHead(nn.Module):
    """External train-only JEPA head (mask_token + IJEPAPredictor).

    At ``d_model=768`` this holds exactly ``1,183,488`` parameters and lives
    outside ``UniOMRv2Net`` so deployed edge/ONNX models incur ``0%`` cost.
    """

    def __init__(self, d_model: int = 768) -> None:
        super().__init__()
        self.d_model = int(d_model)
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        self.mask_token = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.predictor = IJEPAPredictor(self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.predictor(x)

    def apply_mask_token(
        self,
        tokens: torch.Tensor,
        jepa_fg_mask: torch.Tensor,
        *,
        fg_offset: int = 0,
    ) -> torch.Tensor:
        """Replace masked foreground positions with ``self.mask_token``.

        Leaves any leading register tokens (``:fg_offset``) and trailing
        ``n_bg_summary`` tokens (``fg_offset + k_kept:``) completely untouched.
        """
        if jepa_fg_mask.ndim != 2:
            raise ValueError(f"jepa_fg_mask must be 2D (B, k_kept), got {tuple(jepa_fg_mask.shape)}")
        B, k_kept = jepa_fg_mask.shape
        off = int(fg_offset)
        if off < 0 or tokens.shape[0] != B or tokens.shape[1] < off + k_kept:
            raise ValueError(
                f"tokens shape {tuple(tokens.shape)} incompatible with fg_offset={off}, mask={tuple(jepa_fg_mask.shape)}"
            )
        mask_b = jepa_fg_mask.to(device=tokens.device, dtype=torch.bool).unsqueeze(-1)
        mtok = self.mask_token.to(device=tokens.device, dtype=tokens.dtype).expand(B, k_kept, -1)
        fg_slice = tokens[:, off : off + k_kept, :]
        masked_fg = torch.where(mask_b, mtok, fg_slice)
        if off == 0 and tokens.shape[1] == k_kept:
            return masked_fg
        parts: List[torch.Tensor] = []
        if off > 0:
            parts.append(tokens[:, :off, :])
        parts.append(masked_fg)
        if tokens.shape[1] > off + k_kept:
            parts.append(tokens[:, off + k_kept :, :])
        return torch.cat(parts, dim=1)

    def checkpoint_payload(
        self,
        optimizer: Optional[torch.optim.Optimizer] = None,
        step: int = 0,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "d_model": int(self.d_model),
            "step": int(step),
            "jepa_head": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if extra:
            payload["extra"] = dict(extra)
        return payload

    def load_checkpoint_payload(
        self,
        payload: Mapping[str, Any],
        optimizer: Optional[torch.optim.Optimizer] = None,
        strict: bool = True,
    ) -> Dict[str, Any]:
        sd = payload["jepa_head"] if "jepa_head" in payload else payload
        self.load_state_dict(sd, strict=strict)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return dict(payload)

    def save_checkpoint(
        self,
        path: Union[str, Path],
        optimizer: Optional[torch.optim.Optimizer] = None,
        step: int = 0,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        return save_jepa_checkpoint(path, self, optimizer=optimizer, step=step, extra=extra)

    @classmethod
    def from_checkpoint(
        cls,
        path: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
        strict: bool = True,
    ) -> Tuple["JointSFTJEPAHead", Dict[str, Any]]:
        payload = torch.load(str(path), map_location=map_location, weights_only=False)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Expected mapping checkpoint at {path}, got {type(payload).__name__}")
        d_model = int(payload.get("d_model", 768))
        head = cls(d_model=d_model)
        head.load_checkpoint_payload(payload, strict=strict)
        return head, dict(payload)


def save_jepa_checkpoint(
    path: Union[str, Path],
    jepa_head: JointSFTJEPAHead,
    optimizer: Optional[torch.optim.Optimizer] = None,
    step: int = 0,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically save ``JointSFTJEPAHead`` (+ optional optimizer) via ``.tmp`` + ``os.replace``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    payload = jepa_head.checkpoint_payload(optimizer=optimizer, step=step, extra=extra)
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, out_path)
    return out_path


def load_jepa_checkpoint(
    path: Union[str, Path],
    jepa_head: Optional[JointSFTJEPAHead] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Union[str, torch.device] = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    """Load ``JointSFTJEPAHead`` (+ optional optimizer) from a saved checkpoint."""
    payload = torch.load(str(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected mapping checkpoint at {path}, got {type(payload).__name__}")
    if jepa_head is not None:
        jepa_head.load_checkpoint_payload(payload, optimizer=optimizer, strict=strict)
    return dict(payload)


def build_jepa_optimizer(
    jepa_head: JointSFTJEPAHead,
    lr: float = 1e-4,
    weight_decay: float = 0.04,
    beta2: float = 0.95,
    fused: Optional[bool] = None,
) -> torch.optim.AdamW:
    """Build AdamW optimizer for ``JointSFTJEPAHead`` with safe ``fused`` fallback."""
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    all_params: List[nn.Parameter] = []

    for name, param in jepa_head.named_parameters():
        if not param.requires_grad:
            continue
        all_params.append(param)
        if param.ndim >= 2 and "mask_token" not in name:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups: List[Dict[str, Any]] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})

    on_cuda = bool(all_params) and all(p.is_cuda for p in all_params)
    want_fused = on_cuda if fused is None else (bool(fused) and on_cuda)
    betas = (0.9, float(beta2))

    if want_fused:
        try:
            return torch.optim.AdamW(param_groups, lr=float(lr), betas=betas, fused=True)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(param_groups, lr=float(lr), betas=betas, fused=False)


# ---------------------------------------------------------------------------
# 2. Anisotropic Staff-Segment & Measure/Chord Masking on Routed Foreground
# ---------------------------------------------------------------------------

def _coerce_rng(rng: Optional[Union[random.Random, torch.Generator, int]]) -> random.Random:
    if rng is None:
        return random.Random()
    if isinstance(rng, random.Random):
        return rng
    if isinstance(rng, int):
        return random.Random(rng)
    if isinstance(rng, torch.Generator):
        seed_val = int(torch.randint(0, (1 << 31) - 1, (1,), generator=rng).item())
        return random.Random(seed_val)
    raise TypeError(f"Unsupported rng type: {type(rng).__name__}")


def anisotropic_staff_measure_mask(
    grid_hw: Tuple[int, int],
    kept_idx: torch.Tensor,
    *,
    mask_min: float = 0.30,
    mask_max: float = 0.50,
    rng: Optional[Union[random.Random, torch.Generator, int]] = None,
) -> torch.Tensor:
    """Generate anisotropic 2D staff-segment & measure/chord blocks over ``kept_idx``.

    Args:
        grid_hw: ``(H_m, W_m)`` post-merger spatial grid dimensions.
        kept_idx: ``(B, k_kept)`` integer indices into ``[0, H_m * W_m)``.
        mask_min: Minimum masked foreground fraction per sample (default ``0.30``).
        mask_max: Maximum masked foreground fraction per sample (default ``0.50``).
        rng: Optional ``random.Random``, ``torch.Generator``, or ``int`` seed.

    Returns:
        Boolean tensor of shape ``(B, k_kept)`` on ``kept_idx.device`` with
        masked fraction strictly inside ``[mask_min, mask_max]`` and at least
        1 masked and 1 visible foreground token per sample (leaving
        ``n_bg_summary`` and ``register_tokens`` untouched).
    """
    H_m, W_m = int(grid_hw[0]), int(grid_hw[1])
    if H_m <= 0 or W_m <= 0:
        raise ValueError(f"grid_hw must be positive, got {grid_hw}")
    if kept_idx.ndim != 2:
        raise ValueError(f"kept_idx must be 2D (B, k_kept), got {tuple(kept_idx.shape)}")
    B, k_kept = kept_idx.shape
    if k_kept < 2:
        raise ValueError(f"k_kept must be >= 2 to guarantee >=1 masked and >=1 visible token, got {k_kept}")
    if not (0.0 < float(mask_min) <= float(mask_max) < 1.0):
        raise ValueError(f"mask_min/mask_max must satisfy 0 < mask_min <= mask_max < 1, got {(mask_min, mask_max)}")

    min_count = max(1, math.ceil(float(mask_min) * k_kept - 1e-9))
    max_count = min(k_kept - 1, math.floor(float(mask_max) * k_kept + 1e-9))
    if min_count > max_count:
        target_mid = int(round(0.5 * (float(mask_min) + float(mask_max)) * k_kept))
        min_count = max_count = max(1, min(k_kept - 1, target_mid))

    py_rng = _coerce_rng(rng)
    N = H_m * W_m
    kept_cpu = kept_idx.detach().to("cpu", dtype=torch.long).clamp(0, N - 1)
    out_cpu = torch.zeros((B, k_kept), dtype=torch.bool)

    for b in range(B):
        target_frac = py_rng.uniform(float(mask_min), float(mask_max))
        grid = torch.zeros((H_m, W_m), dtype=torch.bool)
        # Paint alternating horizontal staff-segment blocks & vertical measure/chord blocks
        for draw_idx in range(48):
            cur_fg = grid.reshape(-1)[kept_cpu[b]]
            if float(cur_fg.float().mean().item()) >= target_frac:
                break
            if (draw_idx % 2 == 0) or (py_rng.random() < 0.55):
                # Horizontal staff-segment strip: short vertically, wide horizontally
                bh = py_rng.randint(1, max(1, H_m // 6))
                bw_lo = min(W_m, max(2, W_m // 5))
                bw_hi = min(W_m, max(bw_lo, W_m // 2))
                bw = py_rng.randint(bw_lo, bw_hi)
            else:
                # Vertical measure / chord column: tall vertically, narrow horizontally
                bh_lo = min(H_m, max(2, H_m // 5))
                bh_hi = min(H_m, max(bh_lo, H_m // 2))
                bh = py_rng.randint(bh_lo, bh_hi)
                bw = py_rng.randint(1, max(1, W_m // 8))
            y0 = py_rng.randint(0, max(0, H_m - bh))
            x0 = py_rng.randint(0, max(0, W_m - bw))
            grid[y0 : y0 + bh, x0 : x0 + bw] = True

        fg_mask = grid.reshape(-1)[kept_cpu[b]].clone()
        cur_count = int(fg_mask.sum().item())

        if cur_count < min_count:
            need = min_count - cur_count
            unmasked = torch.nonzero(~fg_mask, as_tuple=False).squeeze(-1).tolist()
            py_rng.shuffle(unmasked)
            for idx in unmasked[:need]:
                fg_mask[idx] = True
        elif cur_count > max_count:
            drop = cur_count - max_count
            masked = torch.nonzero(fg_mask, as_tuple=False).squeeze(-1).tolist()
            py_rng.shuffle(masked)
            for idx in masked[:drop]:
                fg_mask[idx] = False

        out_cpu[b] = fg_mask

    return out_cpu.to(device=kept_idx.device)


# ---------------------------------------------------------------------------
# 3. VICReg & Joint-SFT + EMA-Anchored HW JEPA Losses
# ---------------------------------------------------------------------------

def compute_jepa_vicreg_loss(
    z: torch.Tensor,
    *,
    var_weight: float = 0.10,
    cov_weight: float = 0.004,
    gamma: float = 1.0,
    max_tokens: int = 512,
) -> torch.Tensor:
    """VICReg hinge variance + off-diagonal covariance loss preventing rank collapse."""
    if z.ndim == 3:
        B, K, D = z.shape
        x = z.reshape(B * K, D).float()
    elif z.ndim == 2:
        x = z.float()
        D = int(x.shape[1])
    else:
        raise ValueError(f"z must be 2D or 3D, got {tuple(z.shape)}")

    if max_tokens > 0 and x.shape[0] > int(max_tokens):
        stride = max(1, x.shape[0] // int(max_tokens))
        x = x[::stride][: int(max_tokens)]
    if x.shape[0] < 2:
        return z.new_zeros((), dtype=torch.float32)

    x_centered = x - x.mean(dim=0, keepdim=True)
    loss = z.new_zeros((), dtype=torch.float32)
    if float(var_weight) > 0.0:
        std = torch.sqrt(x_centered.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(float(gamma) - std).mean()
        loss = loss + float(var_weight) * var_loss
    if float(cov_weight) > 0.0:
        cov = (x_centered.transpose(0, 1) @ x_centered) / float(max(1, x_centered.shape[0] - 1))
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = (off_diag * off_diag).sum() / float(max(1, D))
        loss = loss + float(cov_weight) * cov_loss
    return loss


def compute_jepa_hw_ssl_loss(
    jepa_head: JointSFTJEPAHead,
    mem_student: torch.Tensor,
    mem_ema: torch.Tensor,
    jepa_fg_mask: torch.Tensor,
    *,
    vis_anchor_weight: float = 0.15,
    vicreg_var_weight: float = 0.10,
    vicreg_cov_weight: float = 0.004,
    stroke_hog_pred: Optional[torch.Tensor] = None,
    images: Optional[torch.Tensor] = None,
    stroke_hog_weight: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """Compute encoder-side Joint-SFT + EMA-Anchored HW JEPA SSL losses.

    Only foreground tokens ``[:, :k_kept, :]`` (indexed by ``jepa_fg_mask``)
    participate; any trailing ``n_bg_summary`` tokens are untouched.
    """
    if jepa_fg_mask.ndim != 2:
        raise ValueError(f"jepa_fg_mask must be 2D (B, k_kept), got {tuple(jepa_fg_mask.shape)}")
    B, k_kept = jepa_fg_mask.shape
    if mem_student.ndim != 3 or mem_ema.ndim != 3:
        raise ValueError(
            f"mem_student and mem_ema must be 3D (B, L, D), got {tuple(mem_student.shape)} and {tuple(mem_ema.shape)}"
        )
    if mem_student.shape[0] != B or mem_ema.shape[0] != B:
        raise ValueError("Batch size mismatch between mem tensors and jepa_fg_mask")
    if mem_student.shape[1] < k_kept or mem_ema.shape[1] < k_kept:
        raise ValueError("mem_student/mem_ema sequence length shorter than jepa_fg_mask")

    mask_bool = jepa_fg_mask.to(device=mem_student.device, dtype=torch.bool)
    fg_student = mem_student[:, :k_kept, :]
    fg_ema = mem_ema[:, :k_kept, :]

    if mask_bool.any():
        pred_m = jepa_head.predictor(fg_student[mask_bool]).float()
        tgt_m = fg_ema[mask_bool].detach().float()
        l1_m = F.l1_loss(pred_m, tgt_m, reduction="none").mean(dim=-1)
        cos_m = 1.0 - F.cosine_similarity(pred_m, tgt_m, dim=-1, eps=1e-6)
        loss_masked = (l1_m + cos_m).mean()
    else:
        loss_masked = fg_student.new_zeros((), dtype=torch.float32)

    vis_bool = ~mask_bool
    if vis_bool.any():
        loss_vis_l2 = F.mse_loss(fg_student[vis_bool].float(), fg_ema[vis_bool].detach().float())
    else:
        loss_vis_l2 = fg_student.new_zeros((), dtype=torch.float32)

    loss_vicreg = compute_jepa_vicreg_loss(
        fg_student.float(),
        var_weight=float(vicreg_var_weight),
        cov_weight=float(vicreg_cov_weight),
    )

    if stroke_hog_pred is not None and float(stroke_hog_weight) > 0.0:
        if images is None:
            raise ValueError("images must be provided when stroke_hog_pred is set and stroke_hog_weight > 0")
        stroke_hog_loss = _u2.compute_stroke_hog_loss(stroke_hog_pred, images).float()
    else:
        stroke_hog_loss = fg_student.new_zeros((), dtype=torch.float32)

    total_loss = (
        loss_masked
        + float(vis_anchor_weight) * loss_vis_l2
        + loss_vicreg
        + float(stroke_hog_weight) * stroke_hog_loss
    )

    return {
        "loss": total_loss,
        "jepa_masked_loss": loss_masked,
        "jepa_vis_l2_loss": loss_vis_l2,
        "jepa_vicreg_loss": loss_vicreg,
        "stroke_hog_loss": stroke_hog_loss,
    }


# ---------------------------------------------------------------------------
# 4. Unlabeled Real-HW Manifest Loader (Denylist + Tier-1 Commercial Gate)
# ---------------------------------------------------------------------------

PATH_DENYLIST: Tuple[str, ...] = (
    "northstar",
    "omr-northstar",
    "suite31",
    "gate20",
    "openewld",
    "jazzmus",
    "freischutz",
    "dme-mozart",
    "cvc-muscima",
    "cvc_muscima",
    "muscima++",
    "muscima_pp",
    "muscima-pp",
    "muscimapp",
    "corpus10x-nc",
    "gallica",
    "bnf-gallica",
    "bnf.fr",
    "collabscore",
    "beethoven-haus",
    "morgan-library",
    "themorgan.org",
    "musescore-live",
    "rism-pdm-hw-intl",
    "stage2_strips",
)

_BLOCKED_LICENSE_RE = re.compile(
    r"(?:\bnc\b|non[-_\s]?commercial|cc[-_\s]?by[-_\s]?nc|all\s+rights\s+reserved|"
    r"\bin\s+copyright\b|\brestricted\b|\bcopyright\b)",
    re.IGNORECASE,
)

_TIER1_COMMERCIAL_RE = re.compile(
    r"(?:"
    r"\bcc0(?:[-_\s]?1\.0)?\b"
    r"|creativecommons\.org/publicdomain/zero/1\.0"
    r"|\bpdm(?:[-_\s]?1\.0)?\b"
    r"|\bpublic\s+domain\s+mark(?:\s+1\.0)?\b"
    r"|creativecommons\.org/publicdomain/mark/1\.0"
    r"|\bpublic\s+domain\b"
    r"|\bpd\b(?:\s*\([^)]*\))?"
    r"|\beu-popc2-pd-art14\b"
    r"|\bcc[-_\s]?by(?:[-_\s]?(?:sa|3\.0|4\.0))*\b"
    r"|\bmit\b"
    r"|\bbsd(?:[-_\s]?[23][-_\s]?clause)?\b"
    r"|\bapache(?:[-_\s]?2\.0)?\b"
    r")",
    re.IGNORECASE,
)


def _denylist_hit(*values: Any) -> Optional[str]:
    for val in values:
        if val is None:
            continue
        norm = str(val).replace("\\", "/").lower()
        if not norm:
            continue
        for token in PATH_DENYLIST:
            if token in norm:
                return token
    return None


def is_tier1_commercial_record(row: Mapping[str, Any]) -> Tuple[bool, str]:
    """Validate that a manifest row carries an explicit Tier-1 commercial license."""
    if row.get("commercial_use_allowed") is False:
        return False, "commercial_use_disallowed"

    lic_candidates = [
        row.get("license_spdx"),
        row.get("license"),
        row.get("rights"),
        row.get("rights_statement_raw"),
        row.get("license_url"),
    ]
    non_empty = [str(v).strip() for v in lic_candidates if isinstance(v, str) and str(v).strip()]
    if not non_empty:
        return False, "missing_license"

    for text in non_empty:
        if _BLOCKED_LICENSE_RE.search(text):
            return False, f"blocked_license:{text}"

    for text in non_empty:
        if _TIER1_COMMERCIAL_RE.search(text):
            return True, text

    return False, f"non_tier1_license:{non_empty[0]}"


def _collate_p85_tensors(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """Pad variable-aspect ``(3, H, W)`` tensors to shared mult-16 ``(B, 3, max_H, max_W)``."""
    B = len(tensors)
    max_h = _round_mult16(max(int(t.shape[1]) for t in tensors), min_val=16)
    max_w = _round_mult16(max(int(t.shape[2]) for t in tensors), min_val=16)
    batch = torch.empty((B, 3, max_h, max_w), dtype=torch.float32)
    for i, t in enumerate(tensors):
        _, h, w = t.shape
        if h == max_h and w == max_w:
            batch[i].copy_(t)
        else:
            flat = t.reshape(3, -1)
            sub = flat[:, ::64] if flat.shape[1] >= 64 else flat
            fill = torch.quantile(sub, 0.85, dim=-1).view(3, 1, 1)
            batch[i].copy_(fill.expand(3, max_h, max_w))
            batch[i, :, :h, :w].copy_(t)
    return batch


class UnlabeledRealHWManifestLoader:
    """Deterministic multi-JSONL loader for unlabeled commercial-clean real-HW pages."""

    def __init__(
        self,
        manifest_paths: Union[str, Path, Sequence[Union[str, Path]]],
        *,
        max_dim: int = 1280,
        seed: int = 42,
        verify_exists: bool = True,
        strict_denylist: bool = False,
    ) -> None:
        if isinstance(manifest_paths, (str, Path)):
            raw_parts = [p.strip() for p in str(manifest_paths).split(",") if p.strip()]
        else:
            raw_parts = [str(p).strip() for p in manifest_paths if str(p).strip()]
        if not raw_parts:
            raise ValueError("manifest_paths must contain at least one JSONL path")

        self.manifest_paths: List[Path] = [Path(p) for p in raw_parts]
        self.max_dim = max(16, (int(max_dim) // 16) * 16)
        self.seed = int(seed)
        self.verify_exists = bool(verify_exists)
        self.strict_denylist = bool(strict_denylist)
        self._rng = random.Random(self.seed)

        self.records: List[Dict[str, Any]] = []
        self.rejected_counts: Dict[str, int] = {
            "denylist": 0,
            "license": 0,
            "missing_image_field": 0,
            "missing_file": 0,
            "malformed_json": 0,
        }
        self._load_all_manifests()
        if not self.records:
            raise ValueError(
                f"No valid commercial-clean unlabeled records loaded from {self.manifest_paths}; "
                f"rejected={self.rejected_counts}"
            )

        self._order: List[int] = []
        self._cursor: int = 0
        self._refill_epoch()

    def _load_all_manifests(self) -> None:
        seen_paths: set[str] = set()
        for mpath in self.manifest_paths:
            hit = _denylist_hit(mpath)
            if hit is not None:
                raise ValueError(f"Manifest path blocked by PATH_DENYLIST ({hit}): {mpath}")
            if not mpath.is_file():
                raise FileNotFoundError(f"Manifest file not found: {mpath}")

            base_dir = mpath.parent
            with mpath.open("r", encoding="utf-8", errors="ignore") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        self.rejected_counts["malformed_json"] += 1
                        continue
                    if not isinstance(row, Mapping):
                        self.rejected_counts["malformed_json"] += 1
                        continue

                    img_raw = row.get("image_path") or row.get("image") or row.get("img") or row.get("path")
                    if not isinstance(img_raw, str) or not img_raw.strip():
                        self.rejected_counts["missing_image_field"] += 1
                        continue

                    raw_img_str = img_raw.strip()
                    cand_p = Path(raw_img_str)
                    resolved_p = cand_p if cand_p.is_absolute() else (base_dir / cand_p).resolve()

                    row_hit = _denylist_hit(
                        raw_img_str,
                        resolved_p,
                        row.get("source"),
                        row.get("source_repo"),
                        row.get("work_id"),
                        row.get("id"),
                        row.get("page_id"),
                    )
                    if row_hit is not None:
                        self.rejected_counts["denylist"] += 1
                        if self.strict_denylist:
                            raise ValueError(
                                f"Record at {mpath}:{line_no} blocked by PATH_DENYLIST ({row_hit}): {raw_img_str}"
                            )
                        continue

                    lic_ok, lic_label = is_tier1_commercial_record(row)
                    if not lic_ok:
                        self.rejected_counts["license"] += 1
                        continue

                    if self.verify_exists and not resolved_p.is_file():
                        self.rejected_counts["missing_file"] += 1
                        continue

                    dedup_key = str(resolved_p)
                    if dedup_key in seen_paths:
                        continue
                    seen_paths.add(dedup_key)

                    self.records.append(
                        {
                            "image_path": resolved_p,
                            "license": lic_label,
                            "manifest": mpath,
                            "meta": dict(row),
                        }
                    )

    def _refill_epoch(self) -> None:
        self._order = list(range(len(self.records)))
        self._rng.shuffle(self._order)
        self._cursor = 0

    def __len__(self) -> int:
        return len(self.records)

    def _next_indices(self, batch_size: int) -> List[int]:
        bs = max(1, int(batch_size))
        idxs: List[int] = []
        while len(idxs) < bs:
            if self._cursor >= len(self._order):
                self._refill_epoch()
            idxs.append(self._order[self._cursor])
            self._cursor += 1
        return idxs

    def load_image_tensor(self, path: Union[str, Path], *, max_dim: Optional[int] = None) -> torch.Tensor:
        """Load RGB image, resize longest side to mult-16 ``<= max_dim``, return ``(3, H, W)`` float32."""
        eff_max = self.max_dim if max_dim is None else max(16, (int(max_dim) // 16) * 16)
        with Image.open(path) as raw:
            rgb = raw if raw.mode == "RGB" else raw.convert("RGB")
            resized = _resize_fullpage_pil(rgb, fullpage_max_dim=eff_max)
            if resized is raw:
                raw.load()
                resized = raw.copy()
        return _pil_to_chw_tensor(resized)

    def sample_batch(
        self,
        batch_size: int = 1,
        *,
        max_dim: Optional[int] = None,
        return_paths: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[Path]]]:
        """Deterministically sample a collated ``(B, 3, H_m16, W_m16)`` batch."""
        idxs = self._next_indices(batch_size)
        tensors: List[torch.Tensor] = []
        paths: List[Path] = []
        for idx in idxs:
            rec = self.records[idx]
            p = rec["image_path"]
            tensors.append(self.load_image_tensor(p, max_dim=max_dim))
            paths.append(p)
        batch = _collate_p85_tensors(tensors)
        if return_paths:
            return batch, paths
        return batch

    def __iter__(self) -> "UnlabeledRealHWManifestLoader":
        return self

    def __next__(self) -> torch.Tensor:
        return self.sample_batch(1)


__all__ = [
    "IJEPAPredictor",
    "JointSFTJEPAHead",
    "PATH_DENYLIST",
    "UnlabeledRealHWManifestLoader",
    "anisotropic_staff_measure_mask",
    "build_jepa_optimizer",
    "compute_jepa_hw_ssl_loss",
    "compute_jepa_vicreg_loss",
    "is_tier1_commercial_record",
    "load_jepa_checkpoint",
    "save_jepa_checkpoint",
]

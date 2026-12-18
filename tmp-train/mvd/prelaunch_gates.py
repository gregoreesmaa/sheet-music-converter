"""Pre-Launch Meta-Guardrails (v17) for UniOMR-v2 Training & Inference.

Provides two-tier unbypassable guardrails:
  - Gate 1.1: Isolated stop-grad assertions for detached heads.
  - Gate 1.2 / 1.3: Calibrated loss & backbone gradient-norm budgets + dead-head check.
  - Gate 1.4: Optimizer param-group coverage, GPUEmaShadow key coverage, lazy optimizer bytes.
  - Gate 1.5: Checkpoint load integrity (vocab, missing/unexpected/shape-skipped keys),
              teacher cache vocab check, peak-res VRAM guard.
  - Gate 1.7: Zero-sync GPU InLoopCircuitBreaker + checkpoint tensor finiteness guard.
  - Gate 3:   Startup canary manifest verification (LF-normalized SHA-256, 12 rows, hashes, images).
  - Gate 4.1: Programmatic backbone-attached head-bundle guard.
  - Tier B:   ``run_prelaunch_gate()`` live startup orchestrator for ``train_uni_v2.py``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import inspect
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from uni_omr_v2 import UniOMRv2Config  # noqa: E402


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PrelaunchGateError(RuntimeError):
    """Raised when a mandatory pre-launch meta-guardrail fails."""


class CircuitBreakerTripped(RuntimeError):
    """Raised when the in-loop circuit breaker trips during training."""


# ---------------------------------------------------------------------------
# Gate 4.1 & Gate 1.5 Constants
# ---------------------------------------------------------------------------

BACKBONE_ATTACHED_CFG_ATTRS: Tuple[str, ...] = (
    "use_query_spatial_bias",
    "learnable_router_blend",
    "enable_staff_rectifier",
    "enable_vprofile_struct_head",
    "staff_geometry_field",
    "sys_staff_bar_head",
    "soft_band_cross_attn",
    "visual_gated_xattn",
    "use_staff_seg_aux",
    "use_sys_count_aux",
    "use_sys_y_aux",
    "use_text_aux_head",
    "use_stroke_hog_head",
    "use_chained_mtp",
    "g11_enable_style_adv_head",
    "use_bd3_repair_head",
)

# Import-time structural assertion against UniOMRv2Config fields (Gate 4.1).
_UNI_V2_CFG_FIELDS = {f.name for f in dataclasses.fields(UniOMRv2Config)}
_INVALID_BACKBONE_ATTRS = sorted(set(BACKBONE_ATTACHED_CFG_ATTRS) - _UNI_V2_CFG_FIELDS)
assert not _INVALID_BACKBONE_ATTRS, (
    f"BACKBONE_ATTACHED_CFG_ATTRS contains non-existent UniOMRv2Config fields: {_INVALID_BACKBONE_ATTRS}"
)
assert len(BACKBONE_ATTACHED_CFG_ATTRS) == 16, (
    f"Expected exactly 16 BACKBONE_ATTACHED_CFG_ATTRS, got {len(BACKBONE_ATTACHED_CFG_ATTRS)}"
)

# Training-only module prefixes/leaves allowed to be unexpected when loading into an eval/export model
# or stripped from a checkpoint.
ALLOWED_TRAIN_ONLY_KEYS: Tuple[str, ...] = (
    "sys_y_head.",
    "sys_count_head.",
    "sys_staff_bar_head.",
    "staff_seg_head.",
    "stroke_hog_head.",
    "task_weights.",
    "style_adv_head.",
    "batch_fda.",
    "polarity_aug.",
    "bd3_repair_head.",
    "lm_head_text.",
    "text_mode_gate.",
    "vprofile_struct_head.",
    "eos_progress_gate.",
    "jepa_predictor.",
    "jepa_target_proj.",
)

# Newly-added heads and EXP-DIFF learnable scalar hparams allowed in missing_keys on warm-start.
ALLOWED_NEW_HEAD_KEYS: Tuple[str, ...] = (
    "tag_insert_editor.",
    "upgear_head.",
    "system_ribbon_head.",
    "vertical_spatial_layout_head.",
    "encoder.prose_layout_head.",
    "prose_layout_head.",
    "query_spatial_bias.",
    "q_spatial_bias.",
    "style_adv_head.",
    "vprofile_struct_head.",
    "eos_progress_gate.",
    "staff_rectifier.",
    "sys_staff_bar_head.",
    "band_bias_alpha",
    "visual_gate",
    "scale_id_emb.",
    "y_range_proj.",
    "task_weights.",
    "bd3_repair_head.",
    "mtp_heads.",
    "lm_head_text.",
    "sys_y_head.",
    "sys_count_head.",
    "staff_seg_head.",
    "stroke_hog_head.",
    "task_log_vars",
    "coordkey_log_scale",
    "router_log_tau",
    "router_thresh_bias",
    "vrfm_band_alpha_logit",
    "ink_max_weight_logit",
)

# Optional head prefixes allowed in unexpected_keys on --init-from when a warm-start ablation
# disables a head that existed in the parent checkpoint.
OPTIONAL_HEAD_PREFIXES: Tuple[str, ...] = (
    "tag_insert_editor.",
    "upgear_head.",
    "system_ribbon_head.",
    "vertical_spatial_layout_head.",
    "encoder.prose_layout_head.",
    "prose_layout_head.",
    "query_spatial_bias.",
    "q_spatial_bias.",
    "style_adv_head.",
    "vprofile_struct_head.",
    "eos_progress_gate.",
    "staff_rectifier.",
    "sys_staff_bar_head.",
    "band_bias_alpha",
    "visual_gate",
    "scale_id_emb.",
    "y_range_proj.",
    "task_weights.",
    "bd3_repair_head.",
    "mtp_heads.",
    "lm_head_text.",
    "sys_y_head.",
    "sys_count_head.",
    "staff_seg_head.",
    "stroke_hog_head.",
    "batch_fda.",
    "polarity_aug.",
    "text_mode_gate.",
)

WINDOWS_VRAM_LIMIT_GIB: float = 13.8


# ---------------------------------------------------------------------------
# Pure Helpers
# ---------------------------------------------------------------------------


def _unwrap_model(model: nn.Module) -> nn.Module:
    cur: Any = model
    for _ in range(4):
        if hasattr(cur, "_orig_mod"):
            cur = cur._orig_mod
        elif hasattr(cur, "module") and isinstance(cur.module, nn.Module):
            cur = cur.module
        else:
            break
    return cur


def _clean_key(key: str) -> str:
    k = str(key)
    changed = True
    while changed:
        changed = False
        for pfx in ("_orig_mod.", "module.", "base."):
            if k.startswith(pfx):
                k = k[len(pfx) :]
                changed = True
    return k


def _key_matches_patterns(key: str, patterns: Sequence[str]) -> bool:
    """Return True if ``key`` matches any prefix, nested path segment, or leaf in ``patterns``."""
    ck = _clean_key(key)
    leaf = ck.rsplit(".", 1)[-1]
    for pat in patterns:
        if pat.endswith("."):
            seg = pat[:-1]
            if ck.startswith(pat) or f".{pat}" in ck or ck == seg:
                return True
        else:
            if ck == pat or ck.startswith(pat + ".") or leaf == pat or f".{pat}." in ck or ck.endswith(f".{pat}"):
                return True
    return False


def compute_lf_sha256(path: Union[str, Path]) -> str:
    """Compute SHA-256 over file bytes after normalizing CRLF (``\\r\\n``) to LF (``\\n``)."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _cfg_attr_bool(cfg: Any, attr: str) -> bool:
    if isinstance(cfg, Mapping):
        return bool(cfg.get(attr, False))
    return bool(getattr(cfg, attr, False))


def _get_arg_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def compute_effective_sp(
    raw_sp_px: float,
    raw_h: int,
    raw_w: int,
    max_dim: int = 1536,
    two_gear: bool = False,
    target_gear2_sp: float = 14.5,
) -> float:
    """Compute effective staff-space in pixels after Gear-1 full-page or Gear-2 band scaling.

    Gear-1 (``two_gear=False``) fits the full ``(raw_h, raw_w)`` page inside ``max_dim``
    without upscaling (``min(1.0, max_dim / max(raw_h, raw_w))``), matching
    ``_resize_fullpage_pil(..., min_max_dim=0)``.

    Gear-2 (``two_gear=True``) tiles vertically into bands so ``raw_h`` does not crush
    acuity, targeting ``target_gear2_sp`` (clamped to ``max_scale=2.5`` and the banded
    width budget ``max_dim * (3584 / 1536)``, matching ``staff_space_norm.py``).
    """
    sp = float(raw_sp_px)
    h = float(raw_h)
    w = float(raw_w)
    md = float(max_dim)
    if (
        not math.isfinite(sp)
        or sp <= 0.0
        or not math.isfinite(h)
        or h <= 0.0
        or not math.isfinite(w)
        or w <= 0.0
        or not math.isfinite(md)
        or md <= 0.0
    ):
        return 0.0

    if not two_gear:
        scale = min(1.0, md / max(h, w))
        return sp * scale

    t_sp = float(target_gear2_sp)
    if not math.isfinite(t_sp) or t_sp <= 0.0:
        return 0.0
    band_w_cap = md * (3584.0 / 1536.0)
    scale = min(t_sp / sp, 2.5, band_w_cap / w)
    return sp * scale


def check_high_staff_and_acuity_contract(
    args: Any,
    model: Optional[nn.Module] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Enforce the 20+-staff & acuity pre-launch contract on training ``args`` and ``model``.

    Checks:
      1. If ``online_jit_render`` is enabled, ``online_jit_hwsim_max_parts >= 24``.
      2. If ``fullpage_max_dim`` is provided on ``args``, ``fullpage_max_dim >= 1024``.
      3. If ``model`` is provided with ``cfg.use_prose_layout_head=True`` AND either
         ``cotrain_prose_head`` or ``train_prose_head_only`` is enabled on ``args``,
         ``prose_layout_head`` must be present and have trainable parameters.
    """
    failures: List[str] = []

    online_jit = bool(_get_arg_or_key(args, "online_jit_render", False))
    hwsim_max_parts_raw = _get_arg_or_key(args, "online_jit_hwsim_max_parts", None)
    hwsim_max_parts = int(hwsim_max_parts_raw) if hwsim_max_parts_raw is not None else 0
    if online_jit and hwsim_max_parts < 24:
        failures.append(
            f"[Gate High-Staff Contract] online_jit_render=True requires "
            f"online_jit_hwsim_max_parts >= 24 (got {hwsim_max_parts})."
        )

    fp_max_dim_raw = _get_arg_or_key(args, "fullpage_max_dim", None)
    if fp_max_dim_raw is not None:
        fp_max_dim = int(fp_max_dim_raw)
        if fp_max_dim < 1024:
            failures.append(
                f"[Gate High-Staff Contract] fullpage_max_dim={fp_max_dim} < 1024 "
                f"(silent downscale below 1024px is forbidden)."
            )

    cotrain_prose = bool(_get_arg_or_key(args, "cotrain_prose_head", False))
    prose_only = bool(_get_arg_or_key(args, "train_prose_head_only", False))
    prose_checked = False
    if model is not None:
        raw = _unwrap_model(model)
        cfg = getattr(raw, "cfg", None)
        use_prose_cfg = bool(getattr(cfg, "use_prose_layout_head", False)) if cfg is not None else False
        if use_prose_cfg and (cotrain_prose or prose_only):
            prose_checked = True
            enc = getattr(raw, "encoder", None)
            prose_head = getattr(enc, "prose_layout_head", None)
            if prose_head is None:
                prose_head = getattr(raw, "prose_layout_head", None)
            if prose_head is None or not isinstance(prose_head, nn.Module):
                failures.append(
                    "[Gate High-Staff Contract] model.cfg.use_prose_layout_head=True and prose "
                    "training requested, but prose_layout_head is missing."
                )
            else:
                prose_params = list(prose_head.parameters())
                if not prose_params or not any(p.requires_grad for p in prose_params):
                    failures.append(
                        "[Gate High-Staff Contract] prose_layout_head is present but has no "
                        "trainable parameters (requires_grad=True)."
                    )

    if failures and strict:
        raise PrelaunchGateError(" | ".join(failures))

    return {
        "passed": len(failures) == 0,
        "errors": list(failures),
        "online_jit_render": online_jit,
        "online_jit_hwsim_max_parts": hwsim_max_parts_raw,
        "fullpage_max_dim": fp_max_dim_raw,
        "prose_head_checked": prose_checked,
    }


# ---------------------------------------------------------------------------
# VARIANCE.md v6.5 Pre-Launch Contract Gate (iter39+)
# ---------------------------------------------------------------------------

V65_SYMBOL_SOUP_PROB_MIN: float = 0.02
V65_SYMBOL_SOUP_PROB_MAX: float = 0.08
V65_DEFAULT_ORCH_STACK_PROB: float = 0.05
V65_HWSIM_MAX_PARTS_MIN: int = 24
V65_DEFAULT_HWSIM_MAX_PARTS: int = 52
V65_SIM2REAL_RAW_ANCHOR_MIN: float = 0.35


def _has_arg_or_key(obj: Any, name: str) -> bool:
    if obj is None:
        return False
    if isinstance(obj, Mapping):
        return name in obj
    return hasattr(obj, name)


def check_variance_v65_contract(
    cfg_or_args: Any,
    *,
    strict_iter39_plus: bool = False,
    strict: bool = True,
) -> Dict[str, Any]:
    """Enforce VARIANCE.md v6.5 compliance gates on training config/args before iter39+ launch.

    Checks:
      1. ``online_jit_symbol_soup_prob`` (or ``symbol_soup_prob``): when ``> 0`` or
         ``strict_iter39_plus=True``, must satisfy ``0.02 <= p <= 0.08`` (preventing both
         0-coverage starvation and >8% musical-prior dilution).
      2. ``orch_stack_prob`` (or ``online_jit_orch_stack_prob``, default ``0.05`` matching
         ``AsyncJitRenderPool``): must be ``> 0``.
      3. ``hwsim_max_parts`` (or ``online_jit_hwsim_max_parts``, default ``52``): must be ``>= 24``.
      4. Sim2Real anchor guard: when ``sim2real_refined_frac`` (> 0) or refined shards
         (``sim2real_refined_shards`` / ``sim2real_refined_manifests``) are configured,
         the raw ``hw-score-sim`` anchor fraction must stay ``>= 0.35``.
    """
    failures: List[str] = []

    # 1. online_jit_symbol_soup_prob
    if _has_arg_or_key(cfg_or_args, "online_jit_symbol_soup_prob"):
        soup_raw = _get_arg_or_key(cfg_or_args, "online_jit_symbol_soup_prob", 0.0)
    elif _has_arg_or_key(cfg_or_args, "symbol_soup_prob"):
        soup_raw = _get_arg_or_key(cfg_or_args, "symbol_soup_prob", 0.0)
    else:
        soup_raw = 0.0

    try:
        soup_prob = float(0.0 if soup_raw is None else soup_raw)
    except (TypeError, ValueError):
        soup_prob = float("nan")

    if not math.isfinite(soup_prob) or soup_prob < 0.0:
        failures.append(
            f"[Gate VARIANCE v6.5] online_jit_symbol_soup_prob must be finite and >= 0 (got {soup_raw!r})."
        )
    elif soup_prob > 0.0 or strict_iter39_plus:
        if soup_prob < V65_SYMBOL_SOUP_PROB_MIN or soup_prob > V65_SYMBOL_SOUP_PROB_MAX:
            failures.append(
                f"[Gate VARIANCE v6.5] online_jit_symbol_soup_prob={soup_prob:.4f} outside "
                f"[{V65_SYMBOL_SOUP_PROB_MIN:.2f}, {V65_SYMBOL_SOUP_PROB_MAX:.2f}] "
                f"(prevents 0-coverage starvation and >8% musical-prior dilution)."
            )

    # 2. orch_stack_prob (> 0, defaulting to 0.05 matching AsyncJitRenderPool when omitted)
    if _has_arg_or_key(cfg_or_args, "orch_stack_prob"):
        orch_raw = _get_arg_or_key(cfg_or_args, "orch_stack_prob", None)
    elif _has_arg_or_key(cfg_or_args, "online_jit_orch_stack_prob"):
        orch_raw = _get_arg_or_key(cfg_or_args, "online_jit_orch_stack_prob", None)
    else:
        orch_raw = V65_DEFAULT_ORCH_STACK_PROB

    try:
        orch_prob = float(orch_raw) if orch_raw is not None else float("nan")
    except (TypeError, ValueError):
        orch_prob = float("nan")

    if not math.isfinite(orch_prob) or orch_prob <= 0.0:
        failures.append(
            f"[Gate VARIANCE v6.5] orch_stack_prob must be > 0 (got {orch_raw!r}; "
            f"AsyncJitRenderPool default is {V65_DEFAULT_ORCH_STACK_PROB:.2f})."
        )

    # 3. hwsim_max_parts (>= 24)
    if _has_arg_or_key(cfg_or_args, "online_jit_hwsim_max_parts"):
        parts_raw = _get_arg_or_key(cfg_or_args, "online_jit_hwsim_max_parts", None)
    elif _has_arg_or_key(cfg_or_args, "hwsim_max_parts"):
        parts_raw = _get_arg_or_key(cfg_or_args, "hwsim_max_parts", None)
    else:
        parts_raw = V65_DEFAULT_HWSIM_MAX_PARTS

    try:
        hwsim_max_parts = int(parts_raw) if parts_raw is not None else -1
    except (TypeError, ValueError):
        hwsim_max_parts = -1

    if hwsim_max_parts < V65_HWSIM_MAX_PARTS_MIN:
        failures.append(
            f"[Gate VARIANCE v6.5] hwsim_max_parts={parts_raw!r} < {V65_HWSIM_MAX_PARTS_MIN} "
            f"(20+-staff native orchestral/band support requires >= {V65_HWSIM_MAX_PARTS_MIN})."
        )

    # 4. Sim2Real raw hw-score-sim anchor fraction >= 0.35
    refined_frac_present = _has_arg_or_key(cfg_or_args, "sim2real_refined_frac")
    refined_frac_raw = _get_arg_or_key(cfg_or_args, "sim2real_refined_frac", None) if refined_frac_present else None

    raw_anchor_present = _has_arg_or_key(cfg_or_args, "sim2real_raw_anchor_frac") or _has_arg_or_key(
        cfg_or_args, "hwsim_raw_anchor_frac"
    )
    if _has_arg_or_key(cfg_or_args, "sim2real_raw_anchor_frac"):
        raw_anchor_raw = _get_arg_or_key(cfg_or_args, "sim2real_raw_anchor_frac", None)
    elif _has_arg_or_key(cfg_or_args, "hwsim_raw_anchor_frac"):
        raw_anchor_raw = _get_arg_or_key(cfg_or_args, "hwsim_raw_anchor_frac", None)
    else:
        raw_anchor_raw = None

    refined_shards = _get_arg_or_key(cfg_or_args, "sim2real_refined_shards", None)
    if not refined_shards:
        refined_shards = _get_arg_or_key(cfg_or_args, "sim2real_refined_manifests", None)
    has_refined_shards = bool(refined_shards)

    sim2real_active = False
    resolved_raw_anchor_frac: Optional[float] = None
    resolved_refined_frac: Optional[float] = None

    if refined_frac_raw is not None:
        try:
            rf = float(refined_frac_raw)
        except (TypeError, ValueError):
            rf = float("nan")
        if not math.isfinite(rf) or rf < 0.0 or rf > 1.0:
            failures.append(
                f"[Gate VARIANCE v6.5] sim2real_refined_frac must be in [0.0, 1.0] (got {refined_frac_raw!r})."
            )
        else:
            resolved_refined_frac = rf
            if rf > 0.0:
                sim2real_active = True

    if has_refined_shards:
        sim2real_active = True

    if sim2real_active:
        if raw_anchor_raw is not None:
            try:
                raf = float(raw_anchor_raw)
            except (TypeError, ValueError):
                raf = float("nan")
            if not math.isfinite(raf) or raf < 0.0 or raf > 1.0:
                failures.append(
                    f"[Gate VARIANCE v6.5] sim2real_raw_anchor_frac must be in [0.0, 1.0] (got {raw_anchor_raw!r})."
                )
            else:
                resolved_raw_anchor_frac = raf
        elif resolved_refined_frac is not None:
            resolved_raw_anchor_frac = max(0.0, 1.0 - resolved_refined_frac)

        if resolved_raw_anchor_frac is None:
            failures.append(
                "[Gate VARIANCE v6.5] Sim2Real refined shards configured without sim2real_refined_frac "
                "or sim2real_raw_anchor_frac; cannot verify raw hw-score-sim anchor fraction >= 0.35."
            )
        elif resolved_raw_anchor_frac < V65_SIM2REAL_RAW_ANCHOR_MIN - 1e-9:
            failures.append(
                f"[Gate VARIANCE v6.5] Sim2Real raw hw-score-sim anchor fraction "
                f"{resolved_raw_anchor_frac:.4f} < {V65_SIM2REAL_RAW_ANCHOR_MIN:.2f} "
                f"(preserves diversity and prevents refiner-artifact overfitting)."
            )

    if failures and strict:
        raise PrelaunchGateError(" | ".join(failures))

    return {
        "passed": len(failures) == 0,
        "errors": list(failures),
        "strict_iter39_plus": bool(strict_iter39_plus),
        "online_jit_symbol_soup_prob": soup_prob if math.isfinite(soup_prob) else None,
        "orch_stack_prob": orch_prob if math.isfinite(orch_prob) else None,
        "hwsim_max_parts": hwsim_max_parts,
        "sim2real_active": sim2real_active,
        "sim2real_refined_frac": resolved_refined_frac,
        "sim2real_raw_anchor_frac": resolved_raw_anchor_frac,
    }


# ---------------------------------------------------------------------------
# Gate 4.1: Programmatic Head-Bundle Guard
# ---------------------------------------------------------------------------


def check_head_bundle_guard(
    cur_cfg: Any,
    parent_cfg: Any,
    *,
    steps: int,
    allow_multi_head_bundle: bool = False,
) -> Dict[str, Any]:
    """Refuse ``>= 4000``-step warm-start/resume runs adding ``> 1`` backbone-attached head.

    Exempt when ``parent_cfg is None`` (clean from-scratch run) or ``steps < 4000``.
    """
    if parent_cfg is None:
        return {
            "exempt": True,
            "reason": "from_scratch",
            "added_heads": [],
            "allowed_override": bool(allow_multi_head_bundle),
        }
    if int(steps) < 4000:
        return {
            "exempt": True,
            "reason": f"short_run_steps={int(steps)}",
            "added_heads": [],
            "allowed_override": bool(allow_multi_head_bundle),
        }

    added: List[str] = []
    for attr in BACKBONE_ATTACHED_CFG_ATTRS:
        if _cfg_attr_bool(cur_cfg, attr) and not _cfg_attr_bool(parent_cfg, attr):
            added.append(attr)

    if len(added) > 1 and not bool(allow_multi_head_bundle):
        raise PrelaunchGateError(
            f"[Gate 4.1 Head-Bundle Guard] Refusing >=4000-step warm-start/resume run (steps={steps}) "
            f"that enables {len(added)} brand-new backbone-attached heads simultaneously: {added}. "
            f"Split into single-head ablations or pass --allow-multi-head-bundle explicitly."
        )

    return {
        "exempt": False,
        "reason": "ok",
        "added_heads": added,
        "allowed_override": bool(allow_multi_head_bundle),
    }


# ---------------------------------------------------------------------------
# Gate 1.1: Isolated Stop-Grad Assertions
# ---------------------------------------------------------------------------


def _collect_default_shared_params(model: nn.Module) -> List[Tuple[str, nn.Parameter]]:
    """Collect shared parameters in ``(backbone, encoder, tok_emb.weight, lm_head.weight)``."""
    raw = _unwrap_model(model)
    shared: List[Tuple[str, nn.Parameter]] = []
    seen: set[int] = set()

    for mod_name in ("backbone", "encoder"):
        mod = getattr(raw, mod_name, None)
        if isinstance(mod, nn.Module):
            for pname, p in mod.named_parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    shared.append((f"{mod_name}.{pname}", p))

    for mod_name in ("tok_emb", "lm_head"):
        mod = getattr(raw, mod_name, None)
        if isinstance(mod, nn.Module):
            w = getattr(mod, "weight", None)
            if isinstance(w, nn.Parameter) and w.requires_grad and id(w) not in seen:
                seen.add(id(w))
                shared.append((f"{mod_name}.weight", w))

    return shared


def _param_grad_l2_norm(params: Iterable[nn.Parameter]) -> float:
    sq_sum = 0.0
    any_grad = False
    for p in params:
        if not p.requires_grad or p.grad is None:
            continue
        any_grad = True
        g = p.grad.detach().float()
        if not bool(torch.isfinite(g).all().item()):
            return float("nan")
        sq_sum += float(g.pow(2).sum().item())
    if not any_grad:
        return 0.0
    return math.sqrt(sq_sum)


def check_isolated_stop_grad(
    model: nn.Module,
    *,
    head_name: str,
    head_module: nn.Module,
    loss_fn: Callable[[], torch.Tensor],
    shared_named_params: Optional[Sequence[Tuple[str, nn.Parameter]]] = None,
    grad_tol: float = 0.0,
) -> Dict[str, Any]:
    """Run ``aux_loss.backward()`` in isolation and verify strict stop-grad on shared weights.

    Hard-fails if:
      - ``loss`` is non-finite, OR
      - any parameter in ``(backbone, encoder, tok_emb.weight, lm_head.weight) - head_params``
        receives ``grad is not None and grad.abs().max() > grad_tol``, OR
      - the detached head's aggregate grad norm across its trainable params is ``0.0`` or non-finite.
    """
    raw = _unwrap_model(model)
    raw.zero_grad(set_to_none=True)
    try:
        loss = loss_fn()
        if not isinstance(loss, torch.Tensor):
            raise PrelaunchGateError(
                f"[Gate 1.1 Stop-Grad:{head_name}] loss_fn must return a torch.Tensor, got {type(loss)!r}"
            )
        loss_val = float(loss.detach().float().item())
        if not math.isfinite(loss_val):
            raise PrelaunchGateError(
                f"[Gate 1.1 Stop-Grad:{head_name}] Isolated aux loss is non-finite: {loss_val}"
            )

        if not loss.requires_grad:
            raise PrelaunchGateError(
                f"[Gate 1.1 Stop-Grad:{head_name}] Isolated aux loss does not require grad (dead head)."
            )

        loss.backward()

        head_params = [p for p in head_module.parameters() if p.requires_grad]
        if not head_params:
            raise PrelaunchGateError(
                f"[Gate 1.1 Stop-Grad:{head_name}] Detached head has zero trainable parameters."
            )
        head_param_ids = {id(p) for p in head_params}

        shared = (
            list(shared_named_params)
            if shared_named_params is not None
            else _collect_default_shared_params(raw)
        )

        leaks: List[Tuple[str, float]] = []
        max_shared = 0.0
        for pname, p in shared:
            if id(p) in head_param_ids:
                continue
            if p.grad is not None:
                gmax = float(p.grad.detach().float().abs().max().item())
                if not math.isfinite(gmax) or gmax > float(grad_tol):
                    leaks.append((pname, gmax))
                if math.isfinite(gmax):
                    max_shared = max(max_shared, gmax)

        if leaks:
            sample_str = ", ".join(f"{n}={v:.3e}" for n, v in leaks[:5])
            raise PrelaunchGateError(
                f"[Gate 1.1 Stop-Grad:{head_name}] Gradient leak into {len(leaks)} shared "
                f"parameter(s) (expected 0.0): {sample_str}"
            )

        head_gn = _param_grad_l2_norm(head_params)
        if (not math.isfinite(head_gn)) or head_gn <= 0.0:
            raise PrelaunchGateError(
                f"[Gate 1.1 Stop-Grad:{head_name}] Detached head aggregate grad norm is invalid: {head_gn}"
            )

        return {
            "head": head_name,
            "loss": loss_val,
            "head_grad_norm": head_gn,
            "shared_max_grad": max_shared,
        }
    finally:
        raw.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            try:
                p0 = next(raw.parameters(), None)
                if p0 is not None and p0.device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Gate 1.2 & 1.3: Calibrated Loss & Backbone Gradient-Norm Budget
# ---------------------------------------------------------------------------


@dataclass
class AuxHeadProbeSpec:
    """Descriptor for probing an auxiliary head in Gate 1.2 / 1.3."""

    name: str
    loss_fn: Callable[[Any], torch.Tensor]
    weight: float = 1.0
    trigger_prob: float = 1.0
    detached: bool = False
    is_new_head: bool = False
    head_module: Optional[nn.Module] = None
    pre_probe_fn: Optional[Callable[[], None]] = None
    post_probe_fn: Optional[Callable[[], None]] = None


def check_loss_and_grad_budget(
    model: nn.Module,
    microbatches: Sequence[Any],
    *,
    ce_loss_fn: Callable[[Any], torch.Tensor],
    aux_specs: Sequence[AuxHeadProbeSpec] = (),
    is_warm_start: bool = False,
    ce_warm_start_ceiling: float = 2.5,
    enforce_loss_cap: bool = True,
    enforce_grad_budget: bool = True,
    loss_cap_ratio: float = 0.50,
    single_aux_grad_ratio: float = 0.30,
    agg_aux_grad_ratio: float = 0.50,
    backbone_params: Optional[Sequence[nn.Parameter]] = None,
) -> Dict[str, Any]:
    """Run Gate 1.2 & 1.3 calibrated loss/grad budget and dead-head checks over 2 microbatches.

    Uses separate forward+backward passes (never ``retain_graph=True``) and clears grads
    between every probe.
    """
    if not microbatches:
        raise PrelaunchGateError("[Gate 1.2 Budget] At least 1 non-NC microbatch is required.")
    probe_mbs = list(microbatches[:2])
    raw = _unwrap_model(model)

    if backbone_params is None:
        detached_param_ids: set[int] = set()
        for spec in aux_specs:
            if spec.detached and spec.head_module is not None:
                detached_param_ids.update(id(p) for p in spec.head_module.parameters())
        bb_params = [
            p for p in raw.parameters() if p.requires_grad and id(p) not in detached_param_ids
        ]
    else:
        bb_params = [p for p in backbone_params if p.requires_grad]

    if not bb_params:
        raise PrelaunchGateError("[Gate 1.2 Budget] No trainable backbone parameters found.")

    ce_losses: List[float] = []
    ce_grads: List[float] = []

    for mb in probe_mbs:
        raw.zero_grad(set_to_none=True)
        ce = ce_loss_fn(mb)
        ce_val = float(ce.detach().float().item())
        if not math.isfinite(ce_val):
            raw.zero_grad(set_to_none=True)
            raise PrelaunchGateError(f"[Gate 1.2 Budget] Non-finite CE loss: {ce_val}")
        ce.backward()
        gn = _param_grad_l2_norm(bb_params)
        raw.zero_grad(set_to_none=True)
        if not math.isfinite(gn) or gn <= 0.0:
            raise PrelaunchGateError(f"[Gate 1.2 Budget] Invalid CE backbone grad norm: {gn}")
        ce_losses.append(ce_val)
        ce_grads.append(gn)

    mean_ce = sum(ce_losses) / float(len(ce_losses))
    mean_ce_grad = sum(ce_grads) / float(len(ce_grads))
    ce_ref = min(1.0, max(0.25, mean_ce))

    if is_warm_start and mean_ce > float(ce_warm_start_ceiling):
        raise PrelaunchGateError(
            f"[Gate 1.2 Warm-Start Ceiling] Mean step-0 CE loss {mean_ce:.4f} exceeds "
            f"warm-start/resume ceiling {ce_warm_start_ceiling:.2f}."
        )

    per_head: Dict[str, Dict[str, Any]] = {}
    agg_eff_grad = 0.0

    for spec in aux_specs:
        w = float(spec.weight)
        p_i = float(spec.trigger_prob)
        if w <= 0.0 or p_i <= 0.0:
            continue

        aux_weighted_losses: List[float] = []
        aux_bb_grads: List[float] = []
        aux_head_grads: List[float] = []

        if spec.pre_probe_fn is not None:
            spec.pre_probe_fn()
        try:
            for mb in probe_mbs:
                raw.zero_grad(set_to_none=True)
                raw_loss = spec.loss_fn(mb)
                w_loss = raw_loss * w
                w_val = float(w_loss.detach().float().item())
                if not math.isfinite(w_val):
                    raise PrelaunchGateError(
                        f"[Gate 1.2 Budget:{spec.name}] Non-finite weighted aux loss: {w_val}"
                    )
                if not w_loss.requires_grad:
                    raise PrelaunchGateError(
                        f"[Gate 1.3 Dead-Head:{spec.name}] Aux loss does not require grad."
                    )
                w_loss.backward()

                bb_gn = _param_grad_l2_norm(bb_params)
                if not math.isfinite(bb_gn):
                    raise PrelaunchGateError(
                        f"[Gate 1.2 Budget:{spec.name}] Non-finite backbone grad norm."
                    )
                aux_weighted_losses.append(w_val)
                aux_bb_grads.append(bb_gn)

                if spec.head_module is not None:
                    h_params = [p for p in spec.head_module.parameters() if p.requires_grad]
                    h_gn = _param_grad_l2_norm(h_params)
                    if not math.isfinite(h_gn) or h_gn <= 0.0:
                        raise PrelaunchGateError(
                            f"[Gate 1.3 Dead-Head:{spec.name}] Active head aggregate grad norm is {h_gn}."
                        )
                    aux_head_grads.append(h_gn)
                raw.zero_grad(set_to_none=True)
        finally:
            raw.zero_grad(set_to_none=True)
            if spec.post_probe_fn is not None:
                spec.post_probe_fn()

        mean_w_loss = sum(aux_weighted_losses) / float(len(aux_weighted_losses))
        mean_bb_gn = sum(aux_bb_grads) / float(len(aux_bb_grads))
        eff_loss = p_i * mean_w_loss
        eff_grad = p_i * mean_bb_gn

        per_head[spec.name] = {
            "weighted_loss": mean_w_loss,
            "eff_loss": eff_loss,
            "backbone_grad_norm": mean_bb_gn,
            "eff_backbone_grad_norm": eff_grad,
            "head_grad_norm": (
                sum(aux_head_grads) / float(len(aux_head_grads)) if aux_head_grads else None
            ),
            "trigger_prob": p_i,
            "detached": bool(spec.detached),
            "is_new_head": bool(spec.is_new_head),
        }

        if not spec.detached:
            if (
                enforce_loss_cap
                and is_warm_start
                and (not spec.is_new_head)
                and eff_loss > float(loss_cap_ratio) * ce_ref
            ):
                raise PrelaunchGateError(
                    f"[Gate 1.2 Loss Cap:{spec.name}] p_i * weighted_loss = {eff_loss:.4f} > "
                    f"{loss_cap_ratio:.2f} * ce_ref ({loss_cap_ratio * ce_ref:.4f}, mean_ce={mean_ce:.4f})."
                )
            if enforce_grad_budget and eff_grad > float(single_aux_grad_ratio) * mean_ce_grad:
                raise PrelaunchGateError(
                    f"[Gate 1.2 Grad Budget:{spec.name}] p_i * ||grad_aux|| = {eff_grad:.4f} > "
                    f"{single_aux_grad_ratio:.2f} * ||grad_ce|| ({single_aux_grad_ratio * mean_ce_grad:.4f})."
                )
            agg_eff_grad += eff_grad

    if enforce_grad_budget and agg_eff_grad > float(agg_aux_grad_ratio) * mean_ce_grad:
        raise PrelaunchGateError(
            f"[Gate 1.2 Aggregate Grad Budget] sum(p_i * ||grad_aux||) = {agg_eff_grad:.4f} > "
            f"{agg_aux_grad_ratio:.2f} * ||grad_ce|| ({agg_aux_grad_ratio * mean_ce_grad:.4f})."
        )

    return {
        "n_microbatches": len(probe_mbs),
        "mean_ce": mean_ce,
        "ce_ref": ce_ref,
        "mean_ce_grad": mean_ce_grad,
        "agg_eff_aux_grad": agg_eff_grad,
        "per_head": per_head,
    }


# ---------------------------------------------------------------------------
# Gate 1.4: Optimizer & EMA Coverage + Lazy Optimizer Bytes
# ---------------------------------------------------------------------------


def _iter_sub_optimizers(opt: Any) -> List[torch.optim.Optimizer]:
    if opt is None:
        return []
    if hasattr(opt, "optimizers"):
        return list(opt.optimizers)
    if isinstance(opt, torch.optim.Optimizer):
        return [opt]
    raise TypeError(f"Unsupported optimizer object: {type(opt)!r}")


def check_optimizer_and_ema_coverage(
    model: nn.Module,
    opt: Any,
    gpu_ema: Optional[Any] = None,
) -> Dict[str, Any]:
    """Assert every ``requires_grad=True`` param is in exact 1 param group and covered by ``gpu_ema``."""
    raw = _unwrap_model(model)
    sub_opts = _iter_sub_optimizers(opt)

    param_counts: Dict[int, int] = {}
    n_groups = 0
    for sub in sub_opts:
        for pg in sub.param_groups:
            n_groups += 1
            for p in pg["params"]:
                pid = id(p)
                param_counts[pid] = param_counts.get(pid, 0) + 1

    missing_params: List[str] = []
    duplicate_params: List[str] = []
    n_trainable = 0
    for name, p in raw.named_parameters():
        if not p.requires_grad:
            continue
        n_trainable += 1
        cnt = param_counts.get(id(p), 0)
        if cnt == 0:
            missing_params.append(name)
        elif cnt > 1:
            duplicate_params.append(f"{name} (count={cnt})")

    if missing_params:
        raise PrelaunchGateError(
            f"[Gate 1.4 Optimizer Coverage] {len(missing_params)} trainable param(s) missing from "
            f"optimizer: {missing_params[:5]}"
        )
    if duplicate_params:
        raise PrelaunchGateError(
            f"[Gate 1.4 Optimizer Coverage] {len(duplicate_params)} trainable param(s) in >1 "
            f"optimizer group: {duplicate_params[:5]}"
        )

    ema_keys_checked = 0
    if gpu_ema is not None:
        shadow = getattr(gpu_ema, "shadow", None)
        if not isinstance(shadow, Mapping):
            raise PrelaunchGateError("[Gate 1.4 EMA Coverage] gpu_ema.shadow is missing or not a Mapping.")
        shadow_keys = {_clean_key(k) for k in shadow.keys()}
        model_keys = [_clean_key(k) for k in raw.state_dict().keys()]
        missing_ema = [k for k in model_keys if k not in shadow_keys]
        if missing_ema:
            raise PrelaunchGateError(
                f"[Gate 1.4 EMA Coverage] {len(missing_ema)} model state_dict key(s) missing from "
                f"gpu_ema.shadow: {missing_ema[:5]}"
            )
        ema_keys_checked = len(model_keys)

    return {
        "n_trainable_params": n_trainable,
        "n_opt_groups": n_groups,
        "ema_keys_checked": ema_keys_checked,
    }


def estimate_lazy_optimizer_bytes(opt: Any) -> int:
    """Estimate unallocated optimizer state bytes for params missing from ``opt.state``.

    Uses ``4 B/param`` for Muon (1 FP32 momentum buffer) and ``8 B/param`` for AdamW
    (2 FP32 moments: ``exp_avg`` + ``exp_avg_sq``).
    """
    total_bytes = 0
    for sub in _iter_sub_optimizers(opt):
        cls_name = type(sub).__name__.lower()
        is_muon = "muon" in cls_name
        bytes_per_elem = 4 if is_muon else 8
        for pg in sub.param_groups:
            for p in pg["params"]:
                if not p.requires_grad:
                    continue
                st = sub.state.get(p)
                if not st:
                    total_bytes += int(p.numel()) * bytes_per_elem
    return total_bytes


# ---------------------------------------------------------------------------
# Gate 1.5: Checkpoint Load Integrity & Teacher Cache Vocab Check
# ---------------------------------------------------------------------------


def check_ckpt_load_integrity(
    ckpt: Optional[Mapping[str, Any]],
    live_vocab: Optional[Sequence[str]],
    missing_keys: Sequence[str],
    unexpected_keys: Sequence[str],
    shape_skipped: Sequence[str],
    *,
    is_resume: bool,
    is_teacher: bool = False,
) -> Dict[str, Any]:
    """Validate checkpoint vocab, shape_skipped, missing_keys, and unexpected_keys."""
    # 1. Vocab check
    vocab_status = "not_checked"
    if ckpt is not None and live_vocab is not None and "vocab" in ckpt and ckpt["vocab"] is not None:
        ck_vocab = list(ckpt["vocab"])
        lv = list(live_vocab)
        if ck_vocab == lv:
            vocab_status = "exact_match"
        elif (not is_resume) and len(ck_vocab) <= len(lv) and lv[: len(ck_vocab)] == ck_vocab:
            vocab_status = f"prefix_expand({len(ck_vocab)}->{len(lv)})"
        else:
            raise PrelaunchGateError(
                f"[Gate 1.5 Vocab Integrity] Checkpoint vocab (len={len(ck_vocab)}) does not match "
                f"live vocab (len={len(lv)}, is_resume={is_resume})."
            )

    # 2. Shape-skipped check
    skipped = list(shape_skipped)
    if skipped:
        raise PrelaunchGateError(
            f"[Gate 1.5 Shape Integrity] {len(skipped)} shape-mismatched key(s) skipped: {skipped[:5]}"
        )

    # 3. Missing keys check
    missing = list(missing_keys)
    if is_teacher:
        if missing:
            raise PrelaunchGateError(
                f"[Gate 1.5 Teacher Integrity] Teacher checkpoint has {len(missing)} missing key(s): {missing[:5]}"
            )
    else:
        bad_missing = [k for k in missing if not _key_matches_patterns(k, ALLOWED_NEW_HEAD_KEYS)]
        if bad_missing:
            raise PrelaunchGateError(
                f"[Gate 1.5 Missing Keys] {len(bad_missing)} disallowed missing key(s) "
                f"(is_resume={is_resume}): {bad_missing[:5]}"
            )

    # 4. Unexpected keys check
    unexpected = list(unexpected_keys)
    allowed_unexp = (
        ALLOWED_TRAIN_ONLY_KEYS
        if is_resume
        else (ALLOWED_TRAIN_ONLY_KEYS + OPTIONAL_HEAD_PREFIXES)
    )
    bad_unexpected = [k for k in unexpected if not _key_matches_patterns(k, allowed_unexp)]
    if bad_unexpected:
        raise PrelaunchGateError(
            f"[Gate 1.5 Unexpected Keys] {len(bad_unexpected)} disallowed unexpected key(s) "
            f"(is_resume={is_resume}): {bad_unexpected[:5]}"
        )

    return {
        "vocab_status": vocab_status,
        "n_missing": len(missing),
        "n_unexpected": len(unexpected),
        "n_shape_skipped": 0,
    }


def check_teacher_cache_vocab(
    cache_meta: Mapping[str, Any],
    live_vocab: Sequence[str],
) -> Dict[str, Any]:
    """Verify ``TopKTeacherCache`` ``index.json`` ``vocab_size`` (and optional ``vocab``) vs live vocab."""
    lv = list(live_vocab)
    c_vsize = int(cache_meta.get("vocab_size", -1))
    if c_vsize <= 0 or c_vsize > len(lv):
        raise PrelaunchGateError(
            f"[Gate 1.5 TeacherCache Vocab] Cache vocab_size={c_vsize} incompatible with live vocab len={len(lv)}."
        )
    if "vocab" in cache_meta and cache_meta["vocab"] is not None:
        c_vocab = list(cache_meta["vocab"])
        if lv[: len(c_vocab)] != c_vocab:
            raise PrelaunchGateError(
                "[Gate 1.5 TeacherCache Vocab] Cache vocab is not a prefix of live vocab."
            )
    return {"cache_vocab_size": c_vsize, "live_vocab_size": len(lv)}


# ---------------------------------------------------------------------------
# Gate 1.7: Checkpoint Tensor Finiteness & Zero-Sync InLoopCircuitBreaker
# ---------------------------------------------------------------------------


def check_tensors_finite(obj: Any, *, prefix: str = "") -> int:
    """Recursively verify every floating-point tensor in ``obj`` is finite.

    Returns the number of floating-point tensors checked. Raises ``PrelaunchGateError``
    on the first non-finite tensor (used by ``atomic_save_checkpoint``).
    """
    checked = 0
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() or obj.is_complex():
            if not bool(torch.isfinite(obj).all().item()):
                loc = prefix or "<tensor>"
                raise PrelaunchGateError(
                    f"[Gate 1.7 Tensor Finiteness] Non-finite values detected in {loc} "
                    f"(shape={tuple(obj.shape)}, dtype={obj.dtype})."
                )
            return 1
        return 0
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            sub_pfx = f"{prefix}.{k}" if prefix else str(k)
            checked += check_tensors_finite(v, prefix=sub_pfx)
        return checked
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            sub_pfx = f"{prefix}[{i}]"
            checked += check_tensors_finite(v, prefix=sub_pfx)
        return checked
    return 0


@dataclass
class HeadBreakerConfig:
    """Configuration for one auxiliary head monitored by ``InLoopCircuitBreaker``."""

    name: str
    trigger_prob: float = 1.0
    detached: bool = False
    is_new_head: bool = False
    head_start_step: int = 0
    enabled: bool = True


class InLoopCircuitBreaker:
    """Zero-per-step-CUDA-sync circuit breaker for UniOMR-v2 SFT loops (Gate 1.7).

    Maintains all per-step counters on ``device`` (no ``.item()`` / D2H copy in
    ``record_step``), reading them via a single batched D2H copy inside
    ``check_at_log(step)``.
    """

    def __init__(
        self,
        head_configs: Sequence[HeadBreakerConfig],
        *,
        device: torch.device = torch.device("cpu"),
        resume_step: int = 0,
        warmup_steps: int = 0,
        is_warm_start: bool = False,
        loss_breach_streak_limit: int = 20,
        zero_grad_streak_limit: int = 20,
        nonfinite_streak_limit: int = 3,
        loss_cap_ratio: float = 0.50,
        win_vram_limit_gib: float = WINDOWS_VRAM_LIMIT_GIB,
    ) -> None:
        self.head_configs: List[HeadBreakerConfig] = list(head_configs)
        self._name_to_idx: Dict[str, int] = {hc.name: i for i, hc in enumerate(self.head_configs)}
        self.device = torch.device(device)
        self.resume_step = int(resume_step)
        self.warmup_steps = int(warmup_steps)
        self.is_warm_start = bool(is_warm_start)
        self.loss_breach_streak_limit = int(loss_breach_streak_limit)
        self.zero_grad_streak_limit = int(zero_grad_streak_limit)
        self.nonfinite_streak_limit = int(nonfinite_streak_limit)
        self.loss_cap_ratio = float(loss_cap_ratio)
        self.win_vram_limit_gib = float(win_vram_limit_gib)

        n_heads = len(self.head_configs)
        # Columns: [0]=loss_breach_streak, [1]=zero_grad_streak, [2]=active_steps
        self._head_state = torch.zeros((max(1, n_heads), 3), dtype=torch.int64, device=self.device)
        self._nonfinite_streak = torch.zeros((), dtype=torch.int64, device=self.device)
        self._one = torch.ones((), dtype=torch.int64, device=self.device)
        self._zero = torch.zeros((), dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def record_step(
        self,
        *,
        ce_loss: Optional[torch.Tensor],
        head_weighted_losses: Optional[Mapping[str, Optional[torch.Tensor]]] = None,
        head_grad_norms: Optional[Mapping[str, Optional[torch.Tensor]]] = None,
        is_nonfinite_loss: Union[bool, torch.Tensor] = False,
        is_nonfinite_grad: Union[bool, torch.Tensor] = False,
        grad_scaler: Optional[Any] = None,
    ) -> None:
        """Record one optimizer step purely on-device (ZERO CUDA->CPU syncs)."""
        dev = self.device

        # Determine whether FP16 GradScaler overflow exemption applies:
        # exempt ONLY when loss is finite, grad overflowed, and scaler.get_scale() > 1.0.
        scaler_exempt = False
        if grad_scaler is not None:
            try:
                if float(grad_scaler.get_scale()) > 1.0:
                    scaler_exempt = True
            except Exception:
                scaler_exempt = False

        nf_loss_t = (
            is_nonfinite_loss.to(device=dev, dtype=torch.bool)
            if isinstance(is_nonfinite_loss, torch.Tensor)
            else torch.tensor(bool(is_nonfinite_loss), device=dev, dtype=torch.bool)
        )
        nf_grad_t = (
            is_nonfinite_grad.to(device=dev, dtype=torch.bool)
            if isinstance(is_nonfinite_grad, torch.Tensor)
            else torch.tensor(bool(is_nonfinite_grad), device=dev, dtype=torch.bool)
        )
        if ce_loss is not None:
            nf_loss_t = nf_loss_t | (~torch.isfinite(ce_loss.detach()).all())

        effective_nf = nf_loss_t if scaler_exempt else (nf_loss_t | nf_grad_t)
        self._nonfinite_streak = torch.where(
            effective_nf, self._nonfinite_streak + self._one, self._zero
        )

        if not self.head_configs:
            return

        if ce_loss is not None:
            ce_ref = ce_loss.detach().float().clamp(min=0.25, max=1.0).to(device=dev)
        else:
            ce_ref = torch.tensor(1.0, device=dev, dtype=torch.float32)

        hwl = head_weighted_losses or {}
        hgn = head_grad_norms or {}

        for idx, hc in enumerate(self.head_configs):
            if not hc.enabled:
                continue
            w_loss = hwl.get(hc.name)
            if w_loss is not None:
                self._head_state[idx, 2] = self._head_state[idx, 2] + self._one
                if not hc.detached:
                    eff_l = w_loss.detach().float().to(device=dev) * float(hc.trigger_prob)
                    breached = (~torch.isfinite(eff_l)) | (eff_l > (self.loss_cap_ratio * ce_ref))
                    self._head_state[idx, 0] = torch.where(
                        breached, self._head_state[idx, 0] + self._one, self._zero
                    )

                gn = hgn.get(hc.name)
                if gn is not None:
                    gn_f = gn.detach().float().to(device=dev)
                    zero_g = (~torch.isfinite(gn_f)) | (gn_f <= 0.0)
                    self._head_state[idx, 1] = torch.where(
                        zero_g, self._head_state[idx, 1] + self._one, self._zero
                    )

    def check_at_log(
        self,
        step: int,
        *,
        model: Optional[nn.Module] = None,
        gpu_ema: Optional[Any] = None,
        platform: Optional[str] = None,
        vram_bytes_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Single batched D2H read & abort check at ``--log-every``."""
        # Single batched D2H copy for all counters
        packed = torch.cat(
            [self._nonfinite_streak.reshape(1), self._head_state.reshape(-1)], dim=0
        ).detach().cpu().tolist()
        nf_streak = int(packed[0])
        head_flat = packed[1:]

        if nf_streak >= self.nonfinite_streak_limit:
            raise CircuitBreakerTripped(
                f"[Gate 1.7 Circuit Breaker] Aborting at step {step}: "
                f"{nf_streak} consecutive non-finite loss/grad steps (limit={self.nonfinite_streak_limit})."
            )

        head_report: Dict[str, Dict[str, int]] = {}
        for idx, hc in enumerate(self.head_configs):
            if not hc.enabled:
                continue
            base = idx * 3
            breach_streak = int(head_flat[base])
            zgrad_streak = int(head_flat[base + 1])
            active_steps = int(head_flat[base + 2])
            head_report[hc.name] = {
                "loss_breach_streak": breach_streak,
                "zero_grad_streak": zgrad_streak,
                "active_steps": active_steps,
            }

            # 1. Consecutive loss-budget breach abort (attached heads only, after warmup exemption)
            if not hc.detached:
                exempt_warmup = (hc.is_new_head or (not self.is_warm_start)) and (
                    (int(step) - int(hc.head_start_step)) <= max(self.warmup_steps, 200)
                )
                if (not exempt_warmup) and breach_streak >= self.loss_breach_streak_limit:
                    raise CircuitBreakerTripped(
                        f"[Gate 1.7 Circuit Breaker] Head '{hc.name}' hit {breach_streak} consecutive "
                        f"active steps breaching p_i*loss > {self.loss_cap_ratio:.2f}*ce_ref at step {step}."
                    )

            # 2. Consecutive zero-grad abort
            if zgrad_streak >= self.zero_grad_streak_limit:
                raise CircuitBreakerTripped(
                    f"[Gate 1.7 Circuit Breaker] Head '{hc.name}' hit {zgrad_streak} consecutive "
                    f"active steps with zero/non-finite grad at step {step}."
                )

            # 3. Never-active starvation abort
            p_i = max(float(hc.trigger_prob), 1e-6)
            starve_horizon = max(200, int(math.ceil(20.0 / p_i)))
            elapsed_since_start = int(step) - max(self.resume_step, int(hc.head_start_step))
            if active_steps == 0 and elapsed_since_start >= starve_horizon:
                raise CircuitBreakerTripped(
                    f"[Gate 1.7 Circuit Breaker] Head '{hc.name}' starved: active_steps == 0 "
                    f"after {elapsed_since_start} steps (horizon={starve_horizon}, p_i={p_i:.4f})."
                )

        # 4. Full parameter & EMA finiteness sweep at --log-every
        if model is not None:
            raw = _unwrap_model(model)
            for pname, p in raw.named_parameters():
                if p.is_floating_point() and not bool(torch.isfinite(p.detach()).all().item()):
                    raise CircuitBreakerTripped(
                        f"[Gate 1.7 Circuit Breaker] Non-finite model parameter '{pname}' at step {step}."
                    )
        if gpu_ema is not None:
            shadow = getattr(gpu_ema, "shadow", None)
            if isinstance(shadow, Mapping):
                for k, t in shadow.items():
                    if isinstance(t, torch.Tensor) and t.is_floating_point():
                        if not bool(torch.isfinite(t.detach()).all().item()):
                            raise CircuitBreakerTripped(
                                f"[Gate 1.7 Circuit Breaker] Non-finite EMA shadow tensor '{k}' at step {step}."
                            )

        # 5. Windows WDDM VRAM guard (exclusively PyTorch max_memory_allocated)
        eff_platform = sys.platform if platform is None else str(platform)
        vram_gib: Optional[float] = None
        if eff_platform == "win32":
            if vram_bytes_override is not None:
                vram_gib = float(vram_bytes_override) / float(1024 ** 3)
            elif self.device.type == "cuda" and torch.cuda.is_available():
                vram_gib = float(torch.cuda.max_memory_allocated(self.device)) / float(1024 ** 3)
            if vram_gib is not None and vram_gib > self.win_vram_limit_gib:
                raise CircuitBreakerTripped(
                    f"[Gate 1.7 Windows WDDM VRAM Guard] PyTorch peak allocated VRAM "
                    f"{vram_gib:.2f} GiB exceeds {self.win_vram_limit_gib:.1f} GiB at step {step}."
                )

        return {
            "step": int(step),
            "nonfinite_streak": nf_streak,
            "vram_gib": vram_gib,
            "heads": head_report,
        }


# ---------------------------------------------------------------------------
# Gate 3: Startup Canary Manifest Verification (< 1ms)
# ---------------------------------------------------------------------------


PINNED_CANARY12_LF_SHA256: str = (
    "37309ca39fa849c426ba93b60d2490b07a3aba17fb573f161a48d15c5f5e763d"
)


def verify_canary_manifest_at_startup(
    manifest_path: Union[str, Path],
    canary_root: Optional[Union[str, Path]] = None,
    expected_sha256: Optional[str] = None,
    *,
    expected_rows: int = 12,
) -> Dict[str, Any]:
    """Verify the 12-page internal-val canary manifest exists, matches LF SHA-256,
    has valid perceptual hashes, and resolves all image files on disk.
    """
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise PrelaunchGateError(
            f"[Gate 3 Canary Startup] Canary manifest not found: {mpath}"
        )

    eff_expected_sha256 = expected_sha256
    canonical_canary = (Path(__file__).resolve().parent / "internal_canary12.jsonl").resolve()
    try:
        if eff_expected_sha256 is None and mpath.resolve() == canonical_canary:
            eff_expected_sha256 = PINNED_CANARY12_LF_SHA256
    except Exception:
        pass

    actual_sha256 = compute_lf_sha256(mpath)
    if eff_expected_sha256 is not None and actual_sha256 != str(eff_expected_sha256).strip().lower():
        raise PrelaunchGateError(
            f"[Gate 3 Canary Startup] Canary manifest LF SHA-256 mismatch: "
            f"got {actual_sha256}, expected {eff_expected_sha256}."
        )

    if canary_root is not None:
        root = Path(canary_root)
    elif sys.platform == "win32" and mpath.name == "internal_canary12.jsonl" and Path(r"D:\tmp\internal_canary12_images").is_dir():
        root = Path(r"D:\tmp\internal_canary12_images")
    else:
        root = mpath.parent
    raw_lines = mpath.read_text(encoding="utf-8").splitlines()
    rows: List[Dict[str, Any]] = []
    for ln_no, line in enumerate(raw_lines, start=1):
        s = line.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except json.JSONDecodeError as exc:
            raise PrelaunchGateError(
                f"[Gate 3 Canary Startup] Invalid JSON on line {ln_no} of {mpath}: {exc}"
            ) from exc
        if not isinstance(row, dict):
            raise PrelaunchGateError(
                f"[Gate 3 Canary Startup] Line {ln_no} of {mpath} is not a JSON object."
            )
        rows.append(row)

    if len(rows) != int(expected_rows):
        raise PrelaunchGateError(
            f"[Gate 3 Canary Startup] Expected exactly {expected_rows} canary rows in {mpath}, "
            f"got {len(rows)}."
        )

    missing_imgs: List[str] = []
    missing_hashes: List[int] = []
    for idx, row in enumerate(rows):
        dhash = str(row.get("dhash64", "") or "").strip()
        phash = str(row.get("phash_dct", "") or "").strip()
        if not dhash or not phash:
            missing_hashes.append(idx)
        img_rel = row.get("image") or row.get("image_path")
        if not img_rel:
            missing_imgs.append(f"row[{idx}]:<missing image field>")
            continue
        img_p = Path(img_rel)
        if not img_p.is_absolute():
            img_p = root / img_p
        if not img_p.is_file():
            missing_imgs.append(str(img_p))

    if missing_hashes:
        raise PrelaunchGateError(
            f"[Gate 3 Canary Startup] Canary row(s) missing non-empty dhash64/phash_dct: {missing_hashes}"
        )
    if missing_imgs:
        raise PrelaunchGateError(
            f"[Gate 3 Canary Startup] {len(missing_imgs)} canary image file(s) missing under "
            f"{root}: {missing_imgs[:4]}"
        )

    return {
        "manifest_path": str(mpath),
        "canary_root": str(root),
        "sha256": actual_sha256,
        "n_rows": len(rows),
    }


# ---------------------------------------------------------------------------
# Tier B: Live Startup Gate Orchestrator (callable from train_uni_v2.py)
# ---------------------------------------------------------------------------


def run_prelaunch_gate(
    *,
    model: nn.Module,
    opt: Any,
    gpu_ema: Optional[Any] = None,
    steps: int,
    args: Optional[Any] = None,
    train_prose_head_only: bool = False,
    rlvr_grpo: bool = False,
    perf_gate: bool = False,
    dry_run: bool = False,
    unsafe_skip_prelaunch_gate: bool = False,
    unsafe_skip_canary: bool = False,
    allow_multi_head_bundle: bool = False,
    parent_cfg: Optional[Any] = None,
    ckpt: Optional[Mapping[str, Any]] = None,
    live_vocab: Optional[Sequence[str]] = None,
    missing_keys: Sequence[str] = (),
    unexpected_keys: Sequence[str] = (),
    shape_skipped: Sequence[str] = (),
    is_resume: bool = False,
    is_warm_start: bool = False,
    detached_probes: Sequence[Tuple[str, nn.Module, Callable[[], torch.Tensor]]] = (),
    microbatches: Sequence[Any] = (),
    ce_loss_fn: Optional[Callable[[Any], torch.Tensor]] = None,
    aux_specs: Sequence[AuxHeadProbeSpec] = (),
    peak_vram_probe_fn: Optional[Callable[[], None]] = None,
    canary_manifest_path: Optional[Union[str, Path]] = None,
    canary_root: Optional[Union[str, Path]] = None,
    expected_canary_sha256: Optional[str] = None,
    device: Optional[torch.device] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Tier B live startup gate orchestrator invoked automatically by ``train_uni_v2.py``.

    Runs whenever ``steps >= 1000`` on SFT runs (exempting utility/non-SFT modes:
    ``train_prose_head_only``, ``rlvr_grpo``, ``perf_gate``, ``dry_run``).
    """
    t0 = time.perf_counter()
    if not force:
        if train_prose_head_only or rlvr_grpo or perf_gate or dry_run:
            return {"skipped": True, "reason": "exempt_mode"}
        if int(steps) < 1000:
            return {"skipped": True, "reason": f"steps={int(steps)}<1000"}
    if unsafe_skip_prelaunch_gate:
        return {"skipped": True, "reason": "unsafe_skip_prelaunch_gate", "unsafe_skip": True}

    raw = _unwrap_model(model)
    eff_dev = device
    if eff_dev is None:
        p0 = next(raw.parameters(), None)
        eff_dev = p0.device if p0 is not None else torch.device("cpu")

    report: Dict[str, Any] = {"skipped": False}

    # 0. 20+-Staff & Acuity Contract Gate + VARIANCE.md v6.5 Contract Gate
    if args is not None:
        report["high_staff_acuity_contract"] = check_high_staff_and_acuity_contract(
            args,
            model=raw,
            strict=True,
        )
        report["variance_v65_contract"] = check_variance_v65_contract(
            args,
            strict_iter39_plus=bool(_get_arg_or_key(args, "strict_iter39_plus", False)),
            strict=True,
        )

    # 1. Gate 4.1: Head-bundle guard
    if parent_cfg is not None:
        report["head_bundle"] = check_head_bundle_guard(
            raw.cfg,
            parent_cfg,
            steps=int(steps),
            allow_multi_head_bundle=bool(allow_multi_head_bundle),
        )

    # 2. Gate 1.5: Checkpoint load integrity
    if ckpt is not None or missing_keys or unexpected_keys or shape_skipped:
        report["ckpt_integrity"] = check_ckpt_load_integrity(
            ckpt,
            live_vocab,
            missing_keys,
            unexpected_keys,
            shape_skipped,
            is_resume=bool(is_resume),
        )

    # 3. Gate 1.4: Optimizer & EMA coverage
    report["opt_ema_coverage"] = check_optimizer_and_ema_coverage(raw, opt, gpu_ema)

    # 4. Gate 1.1: Isolated stop-grad checks
    sg_reports: List[Dict[str, Any]] = []
    for head_name, head_mod, loss_fn in detached_probes:
        sg_reports.append(
            check_isolated_stop_grad(
                raw,
                head_name=head_name,
                head_module=head_mod,
                loss_fn=loss_fn,
            )
        )
    report["stop_grad"] = sg_reports

    # 5. Gate 1.2 & 1.3: Calibrated loss & backbone grad budget
    if ce_loss_fn is not None and microbatches:
        report["budget"] = check_loss_and_grad_budget(
            raw,
            microbatches,
            ce_loss_fn=ce_loss_fn,
            aux_specs=aux_specs,
            is_warm_start=bool(is_warm_start or is_resume),
        )

    # 6. Gate 1.5: Peak-res live VRAM probe (Windows WDDM 13.8 GiB guard)
    if peak_vram_probe_fn is not None:
        lazy_bytes = estimate_lazy_optimizer_bytes(opt)
        if eff_dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(eff_dev)
        try:
            peak_vram_probe_fn()
            if eff_dev.type == "cuda" and torch.cuda.is_available():
                peak_alloc = int(torch.cuda.max_memory_allocated(eff_dev))
                est_total_gib = float(peak_alloc + lazy_bytes) / float(1024 ** 3)
                report["peak_vram_gib"] = est_total_gib
                report["lazy_opt_bytes"] = lazy_bytes
                if sys.platform == "win32" and est_total_gib > WINDOWS_VRAM_LIMIT_GIB:
                    raise PrelaunchGateError(
                        f"[Gate 1.5 Peak-Res VRAM] Estimated peak VRAM {est_total_gib:.2f} GiB "
                        f"(allocated={peak_alloc / 1024**3:.2f} GiB + lazy_opt={lazy_bytes / 1024**3:.2f} GiB) "
                        f"exceeds Windows WDDM limit {WINDOWS_VRAM_LIMIT_GIB:.1f} GiB."
                    )
        finally:
            raw.zero_grad(set_to_none=True)
            if eff_dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(eff_dev)

    # 7. Gate 3: Startup canary verification
    if canary_manifest_path is not None and not unsafe_skip_canary:
        report["canary"] = verify_canary_manifest_at_startup(
            canary_manifest_path,
            canary_root=canary_root,
            expected_sha256=expected_canary_sha256,
        )

    report["elapsed_s"] = round(time.perf_counter() - t0, 4)
    return report


# ---------------------------------------------------------------------------
# Gate 3b: In-Process OMR-Only 12-Page Canary Runner
# ---------------------------------------------------------------------------

_DEFAULT_WIN_CANARY_IMAGE_DIR = Path(r"D:\tmp\internal_canary12_images")
_CANARY_STOP_OR_SKIP_STR_TOKENS = frozenset({"<bos>", "<pad>"})


def _resolve_canary_image_path(
    img_rel: Union[str, Path],
    canary_path: Path,
    canary_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve a canary image path against ``canary_root``, ``canary_path.parent``, or ``D:\\tmp\\internal_canary12_images``."""
    p = Path(img_rel)
    if p.is_absolute():
        if p.is_file():
            return p
        raise FileNotFoundError(f"[Gate 3 Canary] Absolute canary image not found: {p}")

    if canary_root is not None:
        cand = Path(canary_root) / p
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"[Gate 3 Canary] Canary image not found under canary_root={canary_root}: {cand}")

    candidates: List[Path] = [canary_path.parent / p]
    if _DEFAULT_WIN_CANARY_IMAGE_DIR.is_dir():
        candidates.append(_DEFAULT_WIN_CANARY_IMAGE_DIR / p)
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"[Gate 3 Canary] Canary image not found for {img_rel!r} (checked: {searched})")


def _strip_special_str_tokens(tokens: Sequence[str]) -> List[str]:
    """Normalize token string list by skipping ``<bos>``/``<pad>`` and stopping at ``<eos>``."""
    out: List[str] = []
    for raw_t in tokens:
        t = str(raw_t).strip()
        if not t or t in _CANARY_STOP_OR_SKIP_STR_TOKENS:
            continue
        if t == "<eos>":
            break
        out.append(t)
    return out


def _decode_canary_ids(
    pred_ids: Sequence[int],
    tokenizer: Any,
    *,
    vocab_size: int,
    bekern_full_mod: Any,
    eval_suite_mod: Any,
) -> List[str]:
    """Decode generated token IDs into OMR token strings without any OCR/subprocess dependency."""
    if tokenizer is not None:
        if hasattr(tokenizer, "decode_full") and callable(tokenizer.decode_full):
            return _strip_special_str_tokens(tokenizer.decode_full(pred_ids, skip_special=True))
        if hasattr(tokenizer, "decode") and callable(tokenizer.decode):
            dec_fn = tokenizer.decode
            try:
                sig = inspect.signature(dec_fn)
                if "skip_special" in sig.parameters:
                    res = dec_fn(pred_ids, skip_special=True)
                elif "skip_special_tokens" in sig.parameters:
                    res = dec_fn(pred_ids, skip_special_tokens=True)
                else:
                    res = dec_fn(pred_ids)
            except (TypeError, ValueError):
                res = dec_fn(pred_ids)
            toks = res.split() if isinstance(res, str) else list(res)
            return _strip_special_str_tokens(toks)
        if callable(tokenizer):
            res = tokenizer(pred_ids)
            toks = res.split() if isinstance(res, str) else list(res)
            return _strip_special_str_tokens(toks)
        if isinstance(tokenizer, Mapping):
            id_map = tokenizer.get("id_to_token", tokenizer) if "id_to_token" in tokenizer else tokenizer
            pad_id = tokenizer.get("pad_id")
            bos_id = tokenizer.get("bos_id")
            eos_id = tokenizer.get("eos_id")
            mapped: List[str] = []
            for raw_i in pred_ids:
                i = int(raw_i)
                if eos_id is not None and i == int(eos_id):
                    break
                if (pad_id is not None and i == int(pad_id)) or (bos_id is not None and i == int(bos_id)):
                    continue
                tok = id_map.get(i) if i in id_map else id_map.get(str(i))
                if tok is None:
                    continue
                if tok == "<eos>":
                    break
                if tok not in _CANARY_STOP_OR_SKIP_STR_TOKENS:
                    mapped.append(str(tok))
            return mapped

    if bekern_full_mod.is_bekern_full_vocab_size(vocab_size) or vocab_size <= 0:
        return _strip_special_str_tokens(bekern_full_mod.decode_full(pred_ids, skip_special=True))
    return _strip_special_str_tokens(
        eval_suite_mod.decode_uni_compat(pred_ids, vocab_size=vocab_size, skip_special=True)
    )


def _greedy_decode_canary_image(
    raw_model: nn.Module,
    img_t: torch.Tensor,
    max_new_tokens: int,
) -> List[int]:
    """Run the model's fast KV-cached greedy decode path (with QueryBoundedSpatialBias when enabled)."""
    gen_fn = getattr(raw_model, "generate", None)
    if not callable(gen_fn):
        raise PrelaunchGateError(
            f"[Gate 3 Canary] Model {type(raw_model).__name__} does not expose a callable .generate() method."
        )
    kwargs: Dict[str, Any] = {}
    try:
        params = inspect.signature(gen_fn).parameters
        if "max_len" in params:
            kwargs["max_len"] = int(max_new_tokens)
        elif "max_new_tokens" in params:
            kwargs["max_new_tokens"] = int(max_new_tokens)
        if "return_text_spans" in params:
            kwargs["return_text_spans"] = False
        if "return_info" in params:
            kwargs["return_info"] = False
    except (TypeError, ValueError):
        kwargs["max_len"] = int(max_new_tokens)

    out = gen_fn(img_t, **kwargs) if kwargs else gen_fn(img_t, int(max_new_tokens))
    if isinstance(out, (tuple, list)):
        out = out[0]
    if not isinstance(out, torch.Tensor):
        return [int(x) for x in out]
    if out.ndim >= 2:
        return [int(x) for x in out[0].detach().cpu().tolist()]
    return [int(x) for x in out.detach().cpu().tolist()]


def _write_canary_result_json(out_json: Union[str, Path], report: Mapping[str, Any]) -> None:
    """Write ``report`` atomically to ``.json`` or append a line to ``.jsonl``."""
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.suffix.lower() == ".jsonl":
        with out_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(report), separators=(",", ":")) + "\n")
    else:
        tmp_p = out_p.with_name(out_p.name + ".tmp")
        tmp_p.write_text(json.dumps(dict(report), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_p, out_p)


def run_internal_canary12(
    model: nn.Module,
    tokenizer: Any,
    canary_path: Union[str, Path],
    device: Union[torch.device, str],
    max_new_tokens: int = 2560,
    out_json: Optional[Union[str, Path]] = None,
    *,
    canary_root: Optional[Union[str, Path]] = None,
    amp_dtype: Optional[torch.dtype] = None,
    max_dim: Optional[int] = None,
    step: Optional[int] = None,
    tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Run in-process OMR-only canary evaluation over ``internal_canary12.jsonl``.

    Executes under ``torch.inference_mode()`` and eager stance on the already-swapped
    EMA model (zero OCR, zero ``mscz-rs`` subprocess), decodes each page via the
    fast greedy decode path (preserving ``QueryBoundedSpatialBias`` when enabled on
    ``model``), computes per-page and aggregate health metrics, and checks red-flag
    abort thresholds:
      - ``zero_bar_rate >= 0.50`` (on music pages)
      - ``nc_pass_rate < 0.50`` (on negative-control pages)
      - ``repeat_loop_rate >= 0.50`` (across all pages)
    """
    from PIL import Image
    import bekern_full
    import decode_flags
    import eval_uni_suite31
    import grammar
    import uni_omr

    cpath = Path(canary_path)
    if not cpath.is_file():
        raise FileNotFoundError(f"[Gate 3 Canary] Canary manifest not found: {cpath}")

    rows: List[Dict[str, Any]] = []
    for ln_no, line in enumerate(cpath.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        row = json.loads(s)
        if not isinstance(row, dict):
            raise PrelaunchGateError(f"[Gate 3 Canary] Line {ln_no} in {cpath} is not a JSON object.")
        rows.append(row)
    if not rows:
        raise PrelaunchGateError(f"[Gate 3 Canary] Canary manifest is empty: {cpath}")

    raw = _unwrap_model(model)
    dev = torch.device(device)
    cfg = getattr(raw, "cfg", None)
    eff_max_dim = int(max_dim if max_dim is not None else (getattr(cfg, "fullpage_max_dim", 1280) or 1280))
    vocab_size = int(getattr(cfg, "vocab_size", 0) or 0)
    cfg_max_seq_len = int(getattr(cfg, "max_seq_len", 0) or getattr(cfg, "max_dec_len", 0) or 0)
    eff_max_new_tokens = int(max_new_tokens)
    if cfg_max_seq_len > 0:
        eff_max_new_tokens = min(eff_max_new_tokens, cfg_max_seq_len)

    was_training = bool(model.training)
    raw_was_training = bool(raw.training)

    _compiler_mod = getattr(torch, "compiler", None)
    _eager_ctx = (
        _compiler_mod.set_stance("force_eager")
        if (_compiler_mod is not None and hasattr(_compiler_mod, "set_stance"))
        else contextlib.nullcontext()
    )
    _amp_ctx = (
        torch.autocast("cuda", dtype=amp_dtype)
        if (amp_dtype is not None and dev.type == "cuda")
        else contextlib.nullcontext()
    )

    t0 = time.perf_counter()
    page_results: List[Dict[str, Any]] = []
    try:
        model.eval()
        if raw is not model:
            raw.eval()
        with _eager_ctx, torch.inference_mode(), _amp_ctx:
            for idx, row in enumerate(rows):
                img_rel = row.get("image") or row.get("image_path")
                if not img_rel:
                    raise PrelaunchGateError(f"[Gate 3 Canary] Row {idx} missing 'image' field in {cpath}")
                img_path = _resolve_canary_image_path(img_rel, cpath, canary_root=canary_root)
                with Image.open(img_path) as im:
                    im.load()
                    rgb = uni_omr._open_rgb_white_bg(im)
                    pil_im = uni_omr._resize_fullpage_pil(
                        rgb, fullpage_max_dim=eff_max_dim, min_max_dim=0
                    )
                    img_t = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0).to(
                        device=dev, dtype=torch.float32
                    )

                pred_ids = _greedy_decode_canary_image(raw, img_t, max_new_tokens=eff_max_new_tokens)
                pred_toks = _decode_canary_ids(
                    pred_ids,
                    tokenizer,
                    vocab_size=vocab_size,
                    bekern_full_mod=bekern_full,
                    eval_suite_mod=eval_uni_suite31,
                )

                is_nc = bool(
                    row.get("is_neg_control", False)
                    or str(row.get("domain", "")).lower() == "neg_control"
                    or str(row.get("canary_bucket", "")).lower() == "neg_control"
                )
                ref_raw = "" if is_nc else str(row.get("bekern", "") or "")
                ref_toks = ref_raw.split() if ref_raw else []

                n_bars = sum(
                    1
                    for t in pred_toks
                    if (t in grammar.BAR_LIKES or t in grammar.BAR_LEFT or t.startswith("="))
                )
                n_notes = sum(1 for t in pred_toks if t in decode_flags.NOTEHEAD_TOKENS)
                zero_bar = (not is_nc) and (n_bars == 0)
                has_no_music_tok = any(t in ("<no_music>", "<empty>") for t in pred_toks)
                nc_pass: Optional[bool] = (
                    bool(has_no_music_tok or (n_notes == 0 and n_bars == 0)) if is_nc else None
                )
                repeat_loop = bool(eval_uni_suite31.detect_token_loop(pred_toks))

                if is_nc:
                    edits = 0 if nc_pass else len(pred_toks)
                    norm_edit_sim = 1.0 if nc_pass else 0.0
                else:
                    edits = int(uni_omr.levenshtein_distance(ref_toks, pred_toks))
                    denom = max(len(ref_toks), len(pred_toks), 1)
                    norm_edit_sim = (
                        1.0
                        if (not ref_toks and not pred_toks)
                        else max(0.0, 1.0 - float(edits) / float(denom))
                    )

                page_results.append(
                    {
                        "page_id": str(row.get("page_id") or row.get("id") or f"canary_{idx:02d}"),
                        "canary_bucket": str(row.get("canary_bucket") or ""),
                        "is_neg_control": is_nc,
                        "pred_len": len(pred_toks),
                        "ref_len": len(ref_toks),
                        "edits": edits,
                        "norm_edit_sim": round(norm_edit_sim, 6),
                        "token_acc_proxy": round(norm_edit_sim, 6),
                        "n_barlines": n_bars,
                        "zero_bar": zero_bar,
                        "n_notes": n_notes,
                        "nc_pass": nc_pass,
                        "repeat_loop": repeat_loop,
                    }
                )
    finally:
        model.train(was_training)
        if raw is not model:
            raw.train(raw_was_training)

    elapsed_sec = max(0.0, time.perf_counter() - t0)
    n_pages = len(page_results)
    music_pages = [p for p in page_results if not p["is_neg_control"]]
    nc_pages = [p for p in page_results if p["is_neg_control"]]
    n_music = len(music_pages)
    n_nc = len(nc_pages)

    n_zero_bar = sum(1 for p in music_pages if p["zero_bar"])
    n_nc_pass = sum(1 for p in nc_pages if p["nc_pass"])
    n_repeat_loop = sum(1 for p in page_results if p["repeat_loop"])

    zero_bar_rate = (n_zero_bar / float(n_music)) if n_music > 0 else 0.0
    nc_pass_rate = (n_nc_pass / float(n_nc)) if n_nc > 0 else 1.0
    repeat_loop_rate = (n_repeat_loop / float(n_pages)) if n_pages > 0 else 0.0
    mean_norm_edit_sim = (
        sum(float(p["norm_edit_sim"]) for p in page_results) / float(n_pages)
        if n_pages > 0
        else 0.0
    )
    mean_len = (
        sum(float(p["pred_len"]) for p in page_results) / float(n_pages)
        if n_pages > 0
        else 0.0
    )

    fail_reasons: List[str] = []
    if n_music > 0 and zero_bar_rate >= 0.50:
        fail_reasons.append(f"zero_bar_rate={zero_bar_rate:.3f} ({n_zero_bar}/{n_music}) >= 0.50")
    if n_nc > 0 and nc_pass_rate < 0.50:
        fail_reasons.append(f"nc_pass_rate={nc_pass_rate:.3f} ({n_nc_pass}/{n_nc}) < 0.50")
    if n_pages > 0 and repeat_loop_rate >= 0.50:
        fail_reasons.append(f"repeat_loop_rate={repeat_loop_rate:.3f} ({n_repeat_loop}/{n_pages}) >= 0.50")

    passed = len(fail_reasons) == 0
    reason = "ok" if passed else "; ".join(fail_reasons)

    report: Dict[str, Any] = {
        "passed": passed,
        "reason": reason,
        "n_pages": n_pages,
        "n_music_pages": n_music,
        "n_nc_pages": n_nc,
        "norm_edit_sim": round(mean_norm_edit_sim, 6),
        "token_acc_proxy": round(mean_norm_edit_sim, 6),
        "zero_bar_rate": round(zero_bar_rate, 6),
        "nc_pass_rate": round(nc_pass_rate, 6),
        "repeat_loop_rate": round(repeat_loop_rate, 6),
        "mean_len": round(mean_len, 4),
        "elapsed_sec": round(elapsed_sec, 4),
        "max_new_tokens": int(eff_max_new_tokens),
        "canary_path": str(cpath),
        "step": int(step) if step is not None else None,
        "tag": str(tag) if tag is not None else None,
        "pages": page_results,
    }

    if out_json is not None:
        _write_canary_result_json(out_json, report)

    return report

#!/usr/bin/env python3
"""Multi-Knob Active Online Training HPO Controller for Single-GPU UniOMR v2.

Runs directly inside ``train_uni_v2.py`` every ``--online-hpo-every N`` steps
(default 0 = off) without requiring a multi-GPU cluster, optimizing 6 high-leverage
training knobs with strict safety clamps, max per-step deltas, and zero-regression
guardrails:

  1. **DoReMi Per-Domain / Per-Bucket Sampling Weights (``buckets``):**
     Bounded exponentiated-gradient ascent on per-domain excess val loss
     (``w_d <- clip(w_d * exp(eta * excess_d), min_w, max_w)``, normalized)
     across either the canonical 11-bucket ``v14_iter30`` layout or the 6-domain
     layout (``printed``, ``non_musescore_engraved``, ``hw_sim``,
     ``real_hw_gold``, ``real_hw_pseudo``, ``pre_engraved``), strictly enforcing
     ``VARIANCE.md v5`` floors/caps.

  2. **LR Multiplier (``lr_mult`` in ``[0.70, 1.30]``):**
     Adapts smoothly to validation-loss slope & gradient/loss stability (backs
     off on val-loss rise/plateau/instability, nudges slightly up when strictly
     improving with low variance; frozen during WSD cooldown).

  3. **Anti-Overfit Dropout & Token-Dropout (``dropout`` in ``[0.05, 0.20]``,
     ``tok_dropout`` in ``[0.03, 0.12]``):**
     Closed-loop feedback on ``val_loss - train_loss`` gap: bumps regularization
     up when the train-val gap widens, and gently relaxes if underfitting.

  4. **KD Probability / Weight (``kd_prob`` in ``[0.20, 0.65]``):**
     Adapts to student-vs-teacher loss gap (keeps KD strong when teacher leads,
     gently tapers when student surpasses teacher).

  5. **Label Smoothing (``label_smoothing`` in ``[0.01, 0.06]``):**
     Adapts smoothly to validation NLL / overconfidence gap.

  6. **JIT Rust Degrade Probability (``online_rust_degrade_prob`` in ``[0.35, 0.65]``):**
     Adapts to clean-vs-photo validation gap while staying strictly inside
     ``VARIANCE.md v5`` photo/clean parity bounds.

Also retains the Safe Perturb-and-Keep UCB1 bandit over legacy continuous arms
(``kd_alpha``, ``aug_prob``, ``tok_dropout``, ``lr_mult``) for 100% backwards
compatibility with existing ``train_uni_v2.py`` call sites, full JSONL audit
logging (``online_hpo_history.jsonl`` / ``log_path``), live object application
(``optimizer``, ``model``, ``dataset``, ``sampler``), and bit-exact
``state_dict()`` / ``load_state_dict()`` resume parity.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import hpo_doremi_buckets as hpo_doremi

DEFAULT_HISTORY_FILENAME: str = "online_hpo_history.jsonl"

# Canonical 6-domain sampling weights & safety bounds (VARIANCE.md v5 aligned).
DEFAULT_DOMAIN_WEIGHTS: Dict[str, float] = {
    "printed": 0.22,
    "non_musescore_engraved": 0.18,
    "hw_sim": 0.25,
    "real_hw_gold": 0.14,
    "real_hw_pseudo": 0.11,
    "pre_engraved": 0.10,
}

DEFAULT_DOMAIN_BOUNDS: Dict[str, Tuple[float, float]] = {
    "printed": (0.05, 0.40),
    "non_musescore_engraved": (0.05, 0.40),
    "hw_sim": (0.08, 0.45),
    "real_hw_gold": (0.06, 0.30),
    "real_hw_pseudo": (0.04, 0.25),
    "pre_engraved": (0.04, 0.25),
}

# Canonical continuous knob safety bounds (strict hard clamps).
DEFAULT_KNOB_BOUNDS: Dict[str, Tuple[float, float]] = {
    "kd_alpha": (0.05, 0.35),
    "aug_prob": (0.50, 0.80),
    "tok_dropout": (0.03, 0.12),
    "lr_mult": (0.70, 1.30),
    "dropout": (0.05, 0.20),
    "kd_prob": (0.20, 0.65),
    "label_smoothing": (0.01, 0.06),
    "online_rust_degrade_prob": (0.35, 0.65),
}

# Maximum allowed per-step delta per knob (prevents wild oscillations).
DEFAULT_KNOB_MAX_DELTAS: Dict[str, float] = {
    "kd_alpha": 0.05,
    "aug_prob": 0.05,
    "tok_dropout": 0.015,
    "lr_mult": 0.08,
    "dropout": 0.025,
    "kd_prob": 0.05,
    "label_smoothing": 0.01,
    "online_rust_degrade_prob": 0.05,
}

# Base perturbation step sizes for the Perturb-and-Keep UCB1 bandit.
DEFAULT_KNOB_STEPS: Dict[str, float] = {
    "kd_alpha": 0.05,
    "aug_prob": 0.05,
    "tok_dropout": 0.015,
    "lr_mult": 0.08,
    "dropout": 0.02,
    "kd_prob": 0.05,
    "label_smoothing": 0.01,
    "online_rust_degrade_prob": 0.05,
}

DEFAULT_KNOB_VALUES: Dict[str, float] = {
    "kd_alpha": 0.20,
    "aug_prob": 0.65,
    "tok_dropout": 0.08,
    "lr_mult": 1.00,
    "dropout": 0.10,
    "kd_prob": 0.45,
    "label_smoothing": 0.03,
    "online_rust_degrade_prob": 0.50,
}

ALL_VALID_ARMS: Tuple[str, ...] = (
    "buckets",
    "kd_alpha",
    "aug_prob",
    "tok_dropout",
    "lr_mult",
    "dropout",
    "kd_prob",
    "label_smoothing",
    "online_rust_degrade_prob",
)

CONTINUOUS_ARMS: Tuple[str, ...] = (
    "kd_alpha",
    "aug_prob",
    "tok_dropout",
    "lr_mult",
    "dropout",
    "kd_prob",
    "label_smoothing",
    "online_rust_degrade_prob",
)

LEGACY_BANDIT_ARMS: Tuple[str, ...] = (
    "kd_alpha",
    "kd_prob",
    "aug_prob",
    "tok_dropout",
    "lr_mult",
)


def parse_online_hpo_arms(arms: str | Sequence[str]) -> List[str]:
    """Parse and validate comma-separated or sequence Online HPO arm names."""
    if isinstance(arms, str):
        stripped = arms.strip().lower()
        if stripped == "all":
            return list(ALL_VALID_ARMS)
        raw = [tok.strip().lower() for tok in arms.split(",") if tok.strip()]
    else:
        raw = [str(tok).strip().lower() for tok in arms if str(tok).strip()]
        if raw == ["all"]:
            return list(ALL_VALID_ARMS)
    seen: set[str] = set()
    out: List[str] = []
    for name in raw:
        if name == "domain_weights":
            name = "buckets"
        if name not in ALL_VALID_ARMS:
            raise ValueError(
                f"Unknown Online HPO arm {name!r}; expected subset of {ALL_VALID_ARMS}"
            )
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _clamp(val: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, float(val))))


def _is_finite_number(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def apply_bucket_weights_to_sampler(
    sampler: Any,
    new_weights: Mapping[str, float],
) -> Dict[str, float]:
    """Update a ``StratifiedFullPageSampler`` / ``ArchivalStratifiedFullPageSampler`` in-place.

    Updates ``raw_weights``, re-normalizes ``active_weights`` across non-empty
    buckets, and calls ``_finalize_epoch_size()`` so the next sampled epoch uses
    the new ``VARIANCE.md v5``-compliant weights immediately.
    """
    if sampler is None or not new_weights:
        return {}
    clean_w = {str(k): float(v) for k, v in new_weights.items()}
    if hasattr(sampler, "raw_weights"):
        sampler.raw_weights = dict(clean_w)
    if hasattr(sampler, "domain_weights"):
        sampler.domain_weights = dict(clean_w)
    buckets = getattr(sampler, "buckets", None)
    if isinstance(buckets, Mapping):
        active = {
            k: clean_w.get(k, 0.0)
            for k, idxs in buckets.items()
            if idxs and clean_w.get(k, 0.0) > 0.0
        }
        w_sum = sum(active.values())
        if w_sum > 0.0:
            sampler.active_weights = {k: v / w_sum for k, v in active.items()}
        else:
            non_empty = [k for k, idxs in buckets.items() if idxs]
            sampler.active_weights = {
                k: 1.0 / max(1, len(non_empty)) for k in non_empty
            }
    else:
        w_sum = sum(v for v in clean_w.values() if v > 0.0)
        if w_sum > 0.0:
            sampler.active_weights = {k: v / w_sum for k, v in clean_w.items() if v > 0.0}
    if hasattr(sampler, "_finalize_epoch_size"):
        sampler._finalize_epoch_size()
    return dict(getattr(sampler, "active_weights", clean_w))


def _iter_optimizer_param_groups(optimizer: Any) -> Iterable[Dict[str, Any]]:
    """Yield param_group dicts from a torch Optimizer or HybridOptimizerV2 wrapper."""
    if optimizer is None:
        return
    pgs = getattr(optimizer, "param_groups", None)
    if isinstance(pgs, Sequence):
        for pg in pgs:
            if isinstance(pg, dict):
                yield pg
    sub_opts = getattr(optimizer, "optimizers", None)
    if isinstance(sub_opts, Sequence):
        for sub in sub_opts:
            sub_pgs = getattr(sub, "param_groups", None)
            if isinstance(sub_pgs, Sequence):
                for pg in sub_pgs:
                    if isinstance(pg, dict):
                        yield pg


def apply_knobs_to_live_objects(
    knobs: Mapping[str, float],
    *,
    enabled_arms: Optional[Iterable[str]] = None,
    bucket_weights: Optional[Mapping[str, float]] = None,
    prev_lr_mult: float = 1.0,
    optimizer: Any = None,
    model: Any = None,
    dataset: Any = None,
    datasets: Optional[Sequence[Any]] = None,
    sampler: Any = None,
) -> Dict[str, Any]:
    """Apply updated Online HPO knobs & bucket weights to live training objects in-place.

    Safe to call with any subset of ``optimizer``, ``model``, ``dataset``/``datasets``,
    and ``sampler``; missing attributes or ``None`` objects are skipped gracefully.
    """
    enabled = set(enabled_arms) if enabled_arms is not None else set(ALL_VALID_ARMS)
    applied: Dict[str, Any] = {}

    if sampler is not None and bucket_weights and ("buckets" in enabled):
        applied["sampler_active_weights"] = apply_bucket_weights_to_sampler(
            sampler, bucket_weights
        )

    if optimizer is not None and "lr_mult" in enabled and "lr_mult" in knobs:
        new_mult = float(knobs["lr_mult"])
        old_mult = float(prev_lr_mult) if abs(float(prev_lr_mult)) > 1e-12 else 1.0
        ratio = new_mult / old_mult
        if hasattr(optimizer, "lr_mult"):
            optimizer.lr_mult = new_mult
        updated_lrs: List[float] = []
        for pg in _iter_optimizer_param_groups(optimizer):
            if "lr" in pg and _is_finite_number(pg["lr"]):
                if abs(ratio - 1.0) > 1e-12:
                    pg["lr"] = float(pg["lr"]) * ratio
                updated_lrs.append(float(pg["lr"]))
        applied["optimizer_lr_mult"] = new_mult
        if updated_lrs:
            applied["optimizer_lrs"] = updated_lrs

    if model is not None:
        raw_model = getattr(model, "_orig_mod", model)
        cfg = getattr(raw_model, "cfg", None)
        if "dropout" in enabled and "dropout" in knobs:
            new_drop = float(knobs["dropout"])
            n_drop = 0
            if hasattr(raw_model, "modules") and callable(raw_model.modules):
                for m in raw_model.modules():
                    # Duck-typed check works for torch.nn.Dropout without requiring torch import.
                    cls_name = type(m).__name__
                    if "Dropout" in cls_name and hasattr(m, "p") and _is_finite_number(m.p):
                        if float(m.p) > 0.0 or getattr(m, "_hpo_managed", False):
                            m.p = new_drop
                            setattr(m, "_hpo_managed", True)
                            n_drop += 1
            if cfg is not None and hasattr(cfg, "dropout"):
                cfg.dropout = new_drop
            if hasattr(raw_model, "dropout") and _is_finite_number(getattr(raw_model, "dropout", None)):
                raw_model.dropout = new_drop
            applied["model_dropout"] = new_drop
            applied["model_dropout_layers"] = n_drop

        if "tok_dropout" in enabled and "tok_dropout" in knobs:
            new_td = float(knobs["tok_dropout"])
            if cfg is not None and hasattr(cfg, "tok_dropout"):
                cfg.tok_dropout = new_td
            if hasattr(raw_model, "tok_dropout"):
                raw_model.tok_dropout = new_td
            applied["model_tok_dropout"] = new_td

        if "label_smoothing" in enabled and "label_smoothing" in knobs:
            new_ls = float(knobs["label_smoothing"])
            if cfg is not None and hasattr(cfg, "label_smoothing"):
                cfg.label_smoothing = new_ls
            if hasattr(raw_model, "label_smoothing"):
                raw_model.label_smoothing = new_ls
            applied["model_label_smoothing"] = new_ls

        if "kd_prob" in enabled and "kd_prob" in knobs:
            new_kp = float(knobs["kd_prob"])
            if cfg is not None and hasattr(cfg, "kd_prob"):
                cfg.kd_prob = new_kp
            if hasattr(raw_model, "kd_prob"):
                raw_model.kd_prob = new_kp
            applied["model_kd_prob"] = new_kp

        if "kd_alpha" in enabled and "kd_alpha" in knobs:
            new_ka = float(knobs["kd_alpha"])
            if cfg is not None and hasattr(cfg, "kd_alpha"):
                cfg.kd_alpha = new_ka
            if hasattr(raw_model, "kd_alpha"):
                raw_model.kd_alpha = new_ka
            applied["model_kd_alpha"] = new_ka

    ds_list: List[Any] = []
    if dataset is not None:
        ds_list.append(dataset)
    if datasets:
        ds_list.extend(d for d in datasets if d is not None)

    if ds_list:
        for ds in ds_list:
            if "online_rust_degrade_prob" in enabled and "online_rust_degrade_prob" in knobs:
                new_dp = float(knobs["online_rust_degrade_prob"])
                if hasattr(ds, "online_rust_degrade_prob"):
                    ds.online_rust_degrade_prob = new_dp
                if hasattr(ds, "_base_online_rust_degrade_prob"):
                    ds._base_online_rust_degrade_prob = new_dp
                applied["dataset_online_rust_degrade_prob"] = new_dp
            if "aug_prob" in enabled and "aug_prob" in knobs:
                new_ap = float(knobs["aug_prob"])
                if hasattr(ds, "aug_prob"):
                    ds.aug_prob = new_ap
                if hasattr(ds, "_base_aug_prob"):
                    ds._base_aug_prob = new_ap
                applied["dataset_aug_prob"] = new_ap
            if "kd_prob" in enabled and "kd_prob" in knobs:
                new_kp = float(knobs["kd_prob"])
                if hasattr(ds, "kd_prob"):
                    ds.kd_prob = new_kp
                applied["dataset_kd_prob"] = new_kp

    return applied


def format_hpo_summary(record: Mapping[str, Any]) -> str:
    """Format a concise single-line stdout summary showing old -> new knob values and reasons."""
    step = record.get("step", 0)
    val_loss = record.get("val_loss", float("nan"))
    parts: List[str] = [f"[OnlineHPO @ step {step}] val_loss={float(val_loss):.4f}"]

    knob_updates = record.get("knob_updates") or {}
    if isinstance(knob_updates, Mapping) and knob_updates:
        k_strs: List[str] = []
        for k, info in knob_updates.items():
            if not isinstance(info, Mapping):
                continue
            old_v = float(info.get("old", 0.0))
            new_v = float(info.get("new", 0.0))
            reason = str(info.get("reason", "update"))
            if abs(new_v - old_v) > 1e-12:
                k_strs.append(f"{k}:{old_v:.4f}->{new_v:.4f}({reason})")
        if k_strs:
            parts.append("knobs=[" + ", ".join(k_strs) + "]")

    domain_updates = record.get("domain_updates") or {}
    if isinstance(domain_updates, Mapping) and domain_updates:
        # Show top 2 largest domain shifts concisely.
        ranked = sorted(
            (
                (d, float(info.get("old", 0.0)), float(info.get("new", 0.0)), float(info.get("delta", 0.0)))
                for d, info in domain_updates.items()
                if isinstance(info, Mapping) and abs(float(info.get("delta", 0.0))) > 1e-5
            ),
            key=lambda x: abs(x[3]),
            reverse=True,
        )[:2]
        if ranked:
            d_strs = [f"{d}:{o:.3f}->{n:.3f}" for d, o, n, _ in ranked]
            parts.append("domains=[" + ", ".join(d_strs) + "]")

    verdict = record.get("prev_trial_verdict")
    if verdict and verdict != "none":
        parts.append(f"bandit={verdict}")

    return " | ".join(parts)


class OnlineHPOController:
    """Single-GPU Multi-Knob Online HPO Controller.

    Combines:
      1. Online DoReMi / EXP3 per-domain/per-bucket reweighting with VARIANCE.md v5 bounds.
      2. Closed-loop bounded active feedback for 6 high-leverage training knobs:
         ``lr_mult``, ``dropout``, ``tok_dropout``, ``kd_prob``,
         ``label_smoothing``, and ``online_rust_degrade_prob``.
      3. Backwards-compatible Safe Perturb-and-Keep UCB1 bandit for legacy continuous arms.
    """

    def __init__(
        self,
        *,
        bucket_weights: Optional[Mapping[str, float]] = None,
        domain_weights: Optional[Mapping[str, float]] = None,
        bucket_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        initial_knobs: Optional[Mapping[str, float]] = None,
        arms: str | Sequence[str] = ALL_VALID_ARMS,
        eta: float = 0.35,
        damping: float = 0.0,
        tol: float = 1e-3,
        ucb_c: float = 0.25,
        knob_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        knob_steps: Optional[Mapping[str, float]] = None,
        knob_max_deltas: Optional[Mapping[str, float]] = None,
        log_path: Optional[str | Path] = None,
        history_path: Optional[str | Path] = None,
        out_dir: Optional[str | Path] = None,
        fix_neg_control: bool = False,
        projection: str = "kl",
        enable_bandit: bool = True,
        verbose: bool = False,
        overfit_gap_hi: float = 0.25,
        overfit_gap_lo: float = 0.05,
        kd_gap_tol: float = 0.05,
        overconf_hi: float = 0.20,
        overconf_lo: float = 0.04,
        photo_gap_tol: float = 0.08,
        loss_std_max: float = 0.25,
        grad_norm_max: float = 5.0,
    ) -> None:
        self.arms: List[str] = parse_online_hpo_arms(arms)
        self.enable_buckets: bool = "buckets" in self.arms
        self.continuous_arms: List[str] = [a for a in self.arms if a in CONTINUOUS_ARMS]
        self.enable_bandit: bool = bool(enable_bandit)
        self.verbose: bool = bool(verbose)

        self.eta: float = float(eta)
        self.damping: float = float(damping)
        self.tol: float = max(0.0, float(tol))
        self.ucb_c: float = max(0.0, float(ucb_c))
        self.fix_neg_control: bool = bool(fix_neg_control)
        self.projection: str = str(projection)

        # Closed-loop feedback thresholds.
        self.overfit_gap_hi: float = float(overfit_gap_hi)
        self.overfit_gap_lo: float = float(overfit_gap_lo)
        self.kd_gap_tol: float = max(0.0, float(kd_gap_tol))
        self.overconf_hi: float = float(overconf_hi)
        self.overconf_lo: float = float(overconf_lo)
        self.photo_gap_tol: float = max(0.0, float(photo_gap_tol))
        self.loss_std_max: float = max(0.0, float(loss_std_max))
        self.grad_norm_max: float = max(0.0, float(grad_norm_max))

        # Log paths: preserve log_path backwards-compat AND support online_hpo_history.jsonl.
        self.log_path: Optional[Path] = Path(log_path) if log_path is not None else None
        if history_path is not None:
            self.history_path: Optional[Path] = Path(history_path)
        elif self.log_path is None and out_dir is not None:
            self.history_path = Path(out_dir) / DEFAULT_HISTORY_FILENAME
        else:
            self.history_path = None

        self.knob_bounds: Dict[str, Tuple[float, float]] = {
            k: (float(v[0]), float(v[1])) for k, v in DEFAULT_KNOB_BOUNDS.items()
        }
        if knob_bounds:
            for k, v in knob_bounds.items():
                self.knob_bounds[str(k)] = (float(v[0]), float(v[1]))

        self.knob_steps: Dict[str, float] = {
            k: float(v) for k, v in DEFAULT_KNOB_STEPS.items()
        }
        if knob_steps:
            for k, v in knob_steps.items():
                self.knob_steps[str(k)] = abs(float(v))

        self.knob_max_deltas: Dict[str, float] = {
            k: float(v) for k, v in DEFAULT_KNOB_MAX_DELTAS.items()
        }
        if knob_max_deltas:
            for k, v in knob_max_deltas.items():
                self.knob_max_deltas[str(k)] = abs(float(v))

        # Initialize bucket/domain weights (prefer explicit bucket_weights, then domain_weights, else v14_iter30).
        raw_input_bw = bucket_weights if bucket_weights is not None else domain_weights
        raw_bw = (
            {str(k): float(v) for k, v in raw_input_bw.items()}
            if raw_input_bw
            else dict(hpo_doremi.V14_ITER30_WEIGHTS)
        )
        bw_sum = sum(raw_bw.values())
        if bw_sum <= 0.0:
            raise ValueError("Initial bucket_weights must have positive sum")
        self.bucket_weights: Dict[str, float] = {k: v / bw_sum for k, v in raw_bw.items()}

        self.bucket_bounds: Optional[Dict[str, Tuple[float, float]]] = (
            {str(k): (float(v[0]), float(v[1])) for k, v in bucket_bounds.items()}
            if bucket_bounds is not None
            else None
        )

        # Initialize continuous knobs (clamped into safe bounds if enabled, else kept in valid range).
        defaults = dict(DEFAULT_KNOB_VALUES)
        if initial_knobs:
            for k, v in initial_knobs.items():
                defaults[str(k)] = float(v)
        self.knobs: Dict[str, float] = {}
        for k, v in defaults.items():
            if k in self.continuous_arms and k in self.knob_bounds:
                lo, hi = self.knob_bounds[k]
                self.knobs[k] = _clamp(v, lo, hi)
            else:
                self.knobs[k] = float(v)

        # Bandit arm statistics for UCB1 + damped coordinate exploration.
        self.arm_stats: Dict[str, Dict[str, Any]] = {
            arm: {
                "pulls": 0,
                "keeps": 0,
                "rollbacks": 0,
                "neutrals": 0,
                "total_reward": 0.0,
                "last_direction": 1,
                "step_scale": 1.0,
            }
            for arm in CONTINUOUS_ARMS
        }
        self.total_pulls: int = 0
        self.step_count: int = 0
        self.last_step: int = 0
        self.last_val_loss: Optional[float] = None
        self.val_loss_history: List[float] = []
        self.plateau_count: int = 0
        self.last_train_val_gap: Optional[float] = None
        self.last_applied_lr_mult: float = float(self.knobs.get("lr_mult", 1.0))
        self.active_trial: Optional[Dict[str, Any]] = None

    @property
    def domain_weights(self) -> Dict[str, float]:
        """Alias for ``bucket_weights`` when operating on named training domains."""
        return self.bucket_weights

    def _resolve_doremi_bounds(self) -> Tuple[Optional[Dict[str, Tuple[float, float]]], float, float]:
        """Resolve feasible per-bucket/per-domain bounds for DoReMi projection."""
        if self.bucket_bounds is not None:
            return dict(self.bucket_bounds), 0.0, 1.0
        keys = list(self.bucket_weights.keys())
        # Canonical v14_iter30 / v15_iter38 buckets use VARIANCE_V5_BUCKET_BOUNDS directly.
        if keys and all(k in hpo_doremi.VARIANCE_V5_BUCKET_BOUNDS for k in keys):
            bounds_v5 = {k: hpo_doremi.VARIANCE_V5_BUCKET_BOUNDS[k] for k in keys}
            sum_lo = sum(b[0] for b in bounds_v5.values())
            sum_hi = sum(b[1] for b in bounds_v5.values())
            if sum_lo <= 1.0 + 1e-9 and sum_hi >= 1.0 - 1e-9:
                return None, hpo_doremi.DEFAULT_MIN_WEIGHT, hpo_doremi.DEFAULT_MAX_WEIGHT
        # Canonical 6-domain layout uses DEFAULT_DOMAIN_BOUNDS.
        if keys and all(k in DEFAULT_DOMAIN_BOUNDS for k in keys):
            bounds = {k: DEFAULT_DOMAIN_BOUNDS[k] for k in keys}
            sum_lo = sum(b[0] for b in bounds.values())
            sum_hi = sum(b[1] for b in bounds.values())
            if sum_lo <= 1.0 + 1e-9 and sum_hi >= 1.0 - 1e-9:
                return bounds, 0.0, 1.0
        # Partial VARIANCE_V5_BUCKET_BOUNDS match: look up per-key bounds instead of
        # throwing away the entire dict when one new bucket name appears.
        n = max(1, len(keys))
        fb_lo = min(hpo_doremi.DEFAULT_MIN_WEIGHT, 0.5 / float(n))
        fb_hi = max(hpo_doremi.DEFAULT_MAX_WEIGHT, min(1.0, 2.5 / float(n)))
        if keys and any(k in hpo_doremi.VARIANCE_V5_BUCKET_BOUNDS for k in keys):
            bounds_mixed = {
                k: (
                    hpo_doremi.VARIANCE_V5_BUCKET_BOUNDS[k]
                    if k in hpo_doremi.VARIANCE_V5_BUCKET_BOUNDS
                    else (fb_lo, fb_hi)
                )
                for k in keys
            }
            unknown_keys = [k for k in keys if k not in hpo_doremi.VARIANCE_V5_BUCKET_BOUNDS]
            sum_lo = sum(b[0] for b in bounds_mixed.values())
            sum_hi = sum(b[1] for b in bounds_mixed.values())
            if sum_hi < 1.0 - 1e-9 and unknown_keys:
                for k in unknown_keys:
                    bounds_mixed[k] = (fb_lo, 1.0)
                sum_hi = sum(b[1] for b in bounds_mixed.values())
            if sum_lo <= 1.0 + 1e-9 and sum_hi >= 1.0 - 1e-9:
                return bounds_mixed, 0.0, 1.0
        # Arbitrary custom domain set: ensure feasible simplex bounds.
        lo = min(0.04, 0.5 / float(n))
        hi = max(0.45, min(1.0, 2.5 / float(n)))
        return {k: (lo, hi) for k in keys}, lo, hi

    def _apply_bounded_knob_delta(
        self,
        name: str,
        raw_delta: float,
        reason: str,
        updates: Dict[str, Dict[str, Any]],
    ) -> float:
        """Apply a bounded, safety-clamped delta to ``self.knobs[name]``."""
        lo, hi = self.knob_bounds[name]
        max_d = float(self.knob_max_deltas.get(name, 0.05))
        old_val = float(self.knobs[name])
        step_delta = _clamp(float(raw_delta), -max_d, max_d)
        unclamped_new = old_val + step_delta
        new_val = _clamp(unclamped_new, lo, hi)
        clamped = (
            abs(step_delta - float(raw_delta)) > 1e-12
            or abs(new_val - unclamped_new) > 1e-12
        )
        self.knobs[name] = float(new_val)
        updates[name] = {
            "old": round(old_val, 6),
            "new": round(new_val, 6),
            "delta": round(new_val - old_val, 6),
            "reason": str(reason),
            "clamped": bool(clamped),
        }
        return float(new_val)

    def _select_next_arm(
        self,
        *,
        in_cooldown: bool,
        kd_active: bool,
        exclude_arms: Optional[set[str]] = None,
    ) -> Optional[str]:
        excluded = exclude_arms or set()
        candidates = [
            arm
            for arm in self.continuous_arms
            if arm in LEGACY_BANDIT_ARMS
            and arm not in excluded
            and not (in_cooldown and arm == "lr_mult")
            and not ((not kd_active) and arm in ("kd_alpha", "kd_prob"))
        ]
        if not candidates:
            return None

        # Explore any unpulled arm first in deterministic order.
        for arm in candidates:
            if int(self.arm_stats[arm]["pulls"]) == 0:
                return arm

        # Standard UCB1 over mean reward.
        best_arm = candidates[0]
        best_score = -float("inf")
        log_n = math.log(float(self.total_pulls) + 1.0)
        for arm in candidates:
            st = self.arm_stats[arm]
            pulls = max(1, int(st["pulls"]))
            mean_r = float(st["total_reward"]) / float(pulls)
            score = mean_r + self.ucb_c * math.sqrt(log_n / float(pulls))
            if score > best_score + 1e-12:
                best_score = score
                best_arm = arm
        return best_arm

    def _propose_trial(
        self,
        *,
        step: int,
        val_loss: float,
        in_cooldown: bool,
        kd_active: bool,
        exclude_arms: Optional[set[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enable_bandit:
            return None
        arm = self._select_next_arm(
            in_cooldown=in_cooldown,
            kd_active=kd_active,
            exclude_arms=exclude_arms,
        )
        if arm is None:
            return None
        lo, hi = self.knob_bounds[arm]
        base_step = float(self.knob_steps.get(arm, 0.05))
        st = self.arm_stats[arm]
        direction = 1 if int(st.get("last_direction", 1)) >= 0 else -1
        step_scale = _clamp(float(st.get("step_scale", 1.0)), 0.25, 1.0)
        delta_mag = min(float(self.knob_max_deltas.get(arm, base_step)), base_step * step_scale)

        cur_val = _clamp(self.knobs[arm], lo, hi)
        cand = _clamp(cur_val + direction * delta_mag, lo, hi)
        if abs(cand - cur_val) < 1e-9:
            direction = -direction
            cand = _clamp(cur_val + direction * delta_mag, lo, hi)
        if abs(cand - cur_val) < 1e-9:
            return None

        self.knobs[arm] = float(cand)
        trial = {
            "arm": arm,
            "pre_value": float(cur_val),
            "trial_value": float(cand),
            "direction": int(direction),
            "step_scale": float(step_scale),
            "baseline_val_loss": float(val_loss),
            "proposed_at_step": int(step),
        }
        self.active_trial = trial
        return dict(trial)

    def _append_log(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True) + "\n"
        written: set[Path] = set()
        for p in (self.log_path, self.history_path):
            if p is None:
                continue
            resolved = p.resolve()
            if resolved in written:
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(line)
            written.add(resolved)

    def apply_to_live_objects(
        self,
        *,
        optimizer: Any = None,
        model: Any = None,
        dataset: Any = None,
        datasets: Optional[Sequence[Any]] = None,
        sampler: Any = None,
    ) -> Dict[str, Any]:
        """Apply current controller weights & knobs to live training objects."""
        applied = apply_knobs_to_live_objects(
            self.knobs,
            enabled_arms=self.arms,
            bucket_weights=self.bucket_weights,
            prev_lr_mult=self.last_applied_lr_mult,
            optimizer=optimizer,
            model=model,
            dataset=dataset,
            datasets=datasets,
            sampler=sampler,
        )
        if optimizer is not None and "lr_mult" in self.arms:
            self.last_applied_lr_mult = float(self.knobs.get("lr_mult", 1.0))
        return applied

    def step(
        self,
        *,
        step: int,
        val_loss: float,
        bucket_val_losses: Optional[Mapping[str, float]] = None,
        bucket_val_counts: Optional[Mapping[str, int]] = None,
        domain_val_losses: Optional[Mapping[str, float]] = None,
        val_loss_ref: Optional[Mapping[str, float]] = None,
        in_cooldown: bool = False,
        kd_active: bool = True,
        # Optional closed-loop telemetry for 6-knob active Online HPO:
        train_loss: Optional[float] = None,
        teacher_loss: Optional[float] = None,
        student_loss: Optional[float] = None,
        val_nll: Optional[float] = None,
        overconfidence_gap: Optional[float] = None,
        clean_val_loss: Optional[float] = None,
        photo_val_loss: Optional[float] = None,
        loss_std: Optional[float] = None,
        grad_norm: Optional[float] = None,
        # Optional live training objects to update in-place:
        optimizer: Any = None,
        model: Any = None,
        dataset: Any = None,
        datasets: Optional[Sequence[Any]] = None,
        sampler: Any = None,
    ) -> Dict[str, Any]:
        """Run one Online HPO decision cycle at global training ``step``.

        100% backwards-compatible with ``train_uni_v2.py``: all new telemetry
        and live-object arguments are optional and default to ``None``.
        """
        v_loss = float(val_loss)
        if not math.isfinite(v_loss):
            raise ValueError(
                f"OnlineHPOController.step requires finite val_loss, got {val_loss!r}"
            )

        self.step_count += 1
        self.last_step = int(step)
        prev_val_loss = self.last_val_loss
        slope: Optional[float] = (
            (v_loss - prev_val_loss) if prev_val_loss is not None else None
        )

        knob_updates: Dict[str, Dict[str, Any]] = {}
        feedback_updated_arms: set[str] = set()

        # ------------------------------------------------------------------
        # Knob 1: Online DoReMi / EXP3 Per-Domain / Per-Bucket Reweighting
        # ------------------------------------------------------------------
        bucket_proof: Optional[Dict[str, Any]] = None
        bucket_deltas: Optional[Dict[str, Any]] = None
        domain_updates: Dict[str, Dict[str, float]] = {}
        held_buckets: set[str] = set()
        if bucket_val_counts is not None:
            for k in self.bucket_weights:
                if k in bucket_val_counts:
                    try:
                        if int(bucket_val_counts[k]) < 4:
                            held_buckets.add(k)
                    except (TypeError, ValueError):
                        pass
        effective_bucket_losses = (
            bucket_val_losses if bucket_val_losses is not None else domain_val_losses
        )
        if self.enable_buckets and effective_bucket_losses:
            finite_losses = {
                str(k): float(v)
                for k, v in effective_bucket_losses.items()
                if str(k) in self.bucket_weights
                and str(k) not in held_buckets
                and _is_finite_number(v)
            }
            if finite_losses:
                prev_bw = dict(self.bucket_weights)
                resolved_bounds, min_w, max_w = self._resolve_doremi_bounds()
                eff_bounds = hpo_doremi.resolve_bucket_bounds(
                    list(self.bucket_weights.keys()),
                    min_weight=min_w,
                    max_weight=max_w,
                    bucket_bounds=resolved_bounds,
                    fix_neg_control=self.fix_neg_control,
                )
                if held_buckets:
                    bw_sum_prev = sum(float(v) for v in prev_bw.values())
                    bw_denom = bw_sum_prev if bw_sum_prev > 0.0 else 1.0
                    for hk in held_buckets:
                        lo_h, hi_h = eff_bounds[hk]
                        w_hold = _clamp(float(prev_bw[hk]) / bw_denom, lo_h, hi_h)
                        eff_bounds[hk] = (w_hold, w_hold)
                doremi_res = hpo_doremi.compute_doremi_update(
                    self.bucket_weights,
                    finite_losses,
                    val_loss_ref=val_loss_ref,
                    eta=self.eta,
                    damping=self.damping,
                    min_weight=min_w,
                    max_weight=max_w,
                    bucket_bounds=eff_bounds,
                    fix_neg_control=self.fix_neg_control,
                    projection=self.projection,
                )
                self.bucket_weights = {
                    str(k): float(v) for k, v in doremi_res["weights"].items()
                }
                bucket_proof = doremi_res["compliance_proof"]
                bucket_deltas = doremi_res["deltas"]
                for k, new_w in self.bucket_weights.items():
                    old_w = float(prev_bw.get(k, new_w))
                    domain_updates[k] = {
                        "old": round(old_w, 6),
                        "new": round(new_w, 6),
                        "delta": round(new_w - old_w, 6),
                    }

        # ------------------------------------------------------------------
        # Evaluate any pending Perturb-and-Keep Bandit Trial FIRST
        # ------------------------------------------------------------------
        prev_trial_verdict = "none"
        prev_trial_report: Optional[Dict[str, Any]] = None

        if self.active_trial is not None:
            trial = self.active_trial
            self.active_trial = None
            arm = str(trial["arm"])
            pre_val = float(trial["pre_value"])
            trial_val = float(trial["trial_value"])
            direction = int(trial["direction"])
            base_loss = float(trial["baseline_val_loss"])
            delta = v_loss - base_loss

            st = self.arm_stats[arm]
            st["pulls"] = int(st["pulls"]) + 1
            self.total_pulls += 1

            if delta < -self.tol:
                prev_trial_verdict = "keep"
                reward = float(-delta)
                st["keeps"] = int(st["keeps"]) + 1
                st["total_reward"] = float(st["total_reward"]) + reward
                st["last_direction"] = direction
                st["step_scale"] = min(1.0, float(st["step_scale"]) * 1.10)
                final_val = trial_val
            elif delta > self.tol:
                prev_trial_verdict = "rollback"
                reward = float(-delta)
                self.knobs[arm] = pre_val
                st["rollbacks"] = int(st["rollbacks"]) + 1
                st["total_reward"] = float(st["total_reward"]) + reward
                st["last_direction"] = -direction
                st["step_scale"] = max(0.25, float(st["step_scale"]) * 0.75)
                final_val = pre_val
            else:
                prev_trial_verdict = "neutral"
                reward = 0.0
                st["neutrals"] = int(st["neutrals"]) + 1
                st["last_direction"] = -direction
                final_val = trial_val

            prev_trial_report = {
                "arm": arm,
                "pre_value": pre_val,
                "trial_value": trial_val,
                "final_value": final_val,
                "baseline_val_loss": base_loss,
                "val_loss": v_loss,
                "delta": delta,
                "reward": reward,
                "verdict": prev_trial_verdict,
                "proposed_at_step": int(trial["proposed_at_step"]),
            }
        elif self.last_val_loss is None and self.continuous_arms and self.enable_bandit:
            prev_trial_verdict = "baseline_init"

        # ------------------------------------------------------------------
        # Closed-Loop Active Feedback for Knobs 2..6
        # ------------------------------------------------------------------
        # Knob 2: LR Multiplier (val-loss slope + stability; frozen in cooldown)
        if "lr_mult" in self.arms and not in_cooldown:
            unstable = (
                (_is_finite_number(loss_std) and float(loss_std) > self.loss_std_max)
                or (_is_finite_number(grad_norm) and float(grad_norm) > self.grad_norm_max)
            )
            if unstable:
                self.plateau_count = 0
                self._apply_bounded_knob_delta(
                    "lr_mult", -0.06, "instability_backoff", knob_updates
                )
                feedback_updated_arms.add("lr_mult")
            elif slope is not None:
                if slope > self.tol:
                    self.plateau_count = 0
                    backoff = -min(
                        self.knob_max_deltas["lr_mult"],
                        max(0.04, 0.5 * slope),
                    )
                    self._apply_bounded_knob_delta(
                        "lr_mult", backoff, "val_loss_rose_backoff", knob_updates
                    )
                    feedback_updated_arms.add("lr_mult")
                elif abs(slope) <= self.tol:
                    self.plateau_count += 1
                    self._apply_bounded_knob_delta(
                        "lr_mult", -0.03, "val_loss_plateau_backoff", knob_updates
                    )
                    feedback_updated_arms.add("lr_mult")
                else:
                    self.plateau_count = 0
                    self._apply_bounded_knob_delta(
                        "lr_mult", +0.03, "val_loss_improving_nudge", knob_updates
                    )
                    feedback_updated_arms.add("lr_mult")

        # Knob 3: Anti-Overfit Dropout & Token-Dropout (train-val gap feedback)
        if _is_finite_number(train_loss):
            gap = v_loss - float(train_loss)
            prev_gap = self.last_train_val_gap
            gap_delta = (gap - prev_gap) if prev_gap is not None else 0.0
            self.last_train_val_gap = gap

            if gap > self.overfit_gap_hi or (gap > 0.15 and gap_delta > 0.05):
                d_drop = 0.015 + 0.04 * max(0.0, gap - 0.20)
                d_tok = 0.010 + 0.02 * max(0.0, gap - 0.20)
                if "dropout" in self.arms:
                    self._apply_bounded_knob_delta(
                        "dropout", +d_drop, "overfit_gap_widened", knob_updates
                    )
                    feedback_updated_arms.add("dropout")
                if "tok_dropout" in self.arms:
                    self._apply_bounded_knob_delta(
                        "tok_dropout", +d_tok, "overfit_gap_widened", knob_updates
                    )
                    feedback_updated_arms.add("tok_dropout")
            elif (
                gap < self.overfit_gap_lo
                and v_loss > 0.20
                and (slope is not None and slope < -self.tol)
            ):
                if "dropout" in self.arms:
                    self._apply_bounded_knob_delta(
                        "dropout", -0.010, "underfit_low_gap_relax", knob_updates
                    )
                    feedback_updated_arms.add("dropout")
                if "tok_dropout" in self.arms:
                    cur_td = float(self.knobs["tok_dropout"])
                    if gap < 0.0:
                        # Clean val vs augmented/corrupted train routinely yields val_loss < train_loss;
                        # prevent negative train-val gaps from stripping tok_dropout below 0.08.
                        safe_td_floor = 0.08
                        if cur_td > safe_td_floor + 1e-12:
                            d_td = max(-0.005, safe_td_floor - cur_td)
                            self._apply_bounded_knob_delta(
                                "tok_dropout", d_td, "underfit_low_gap_relax", knob_updates
                            )
                        feedback_updated_arms.add("tok_dropout")
                    else:
                        self._apply_bounded_knob_delta(
                            "tok_dropout", -0.005, "underfit_low_gap_relax", knob_updates
                        )
                        feedback_updated_arms.add("tok_dropout")

        # Knob 4: KD Probability (student-vs-teacher loss gap; falls back to bandit when teacher_loss is None)
        if "kd_prob" in self.arms and kd_active and _is_finite_number(teacher_loss):
            s_loss = (
                float(student_loss) if _is_finite_number(student_loss) else v_loss
            )
            t_loss = float(teacher_loss)
            kd_gap = s_loss - t_loss
            if kd_gap > self.kd_gap_tol:
                delta_kp = 0.03 + 0.05 * min(0.4, kd_gap)
                self._apply_bounded_knob_delta(
                    "kd_prob", +delta_kp, "teacher_leads_boost_kd", knob_updates
                )
            elif kd_gap < -self.kd_gap_tol:
                delta_kp = -(0.03 + 0.05 * min(0.4, -kd_gap))
                self._apply_bounded_knob_delta(
                    "kd_prob", delta_kp, "student_surpasses_teacher_taper_kd", knob_updates
                )
            feedback_updated_arms.add("kd_prob")

        # Knob 5: Label Smoothing (validation NLL / overconfidence gap)
        if "label_smoothing" in self.arms:
            oc: Optional[float] = None
            if _is_finite_number(overconfidence_gap):
                oc = float(overconfidence_gap)
            elif _is_finite_number(val_nll):
                if _is_finite_number(train_loss):
                    oc = float(val_nll) - float(train_loss)
                else:
                    oc = float(val_nll) - v_loss
            if oc is not None:
                if oc > self.overconf_hi:
                    d_ls = 0.005 + 0.01 * min(0.5, oc - self.overconf_hi)
                    self._apply_bounded_knob_delta(
                        "label_smoothing", +d_ls, "overconfidence_increase_ls", knob_updates
                    )
                    feedback_updated_arms.add("label_smoothing")
                elif oc < self.overconf_lo and (slope is None or slope <= self.tol):
                    self._apply_bounded_knob_delta(
                        "label_smoothing", -0.005, "well_calibrated_relax_ls", knob_updates
                    )
                    feedback_updated_arms.add("label_smoothing")

        # Knob 6: JIT Rust Degrade Probability (clean-vs-photo val gap, VARIANCE.md v5 safe)
        if (
            "online_rust_degrade_prob" in self.arms
            and _is_finite_number(clean_val_loss)
            and _is_finite_number(photo_val_loss)
        ):
            photo_gap = float(photo_val_loss) - float(clean_val_loss)
            if photo_gap > self.photo_gap_tol:
                d_dp = 0.03 + 0.05 * min(0.4, photo_gap - self.photo_gap_tol)
                self._apply_bounded_knob_delta(
                    "online_rust_degrade_prob",
                    +d_dp,
                    "photo_lags_clean_increase_degrade",
                    knob_updates,
                )
                feedback_updated_arms.add("online_rust_degrade_prob")
            elif photo_gap < -self.photo_gap_tol:
                d_dp = -(0.03 + 0.05 * min(0.4, -photo_gap - self.photo_gap_tol))
                self._apply_bounded_knob_delta(
                    "online_rust_degrade_prob",
                    d_dp,
                    "clean_lags_photo_decrease_degrade",
                    knob_updates,
                )
                feedback_updated_arms.add("online_rust_degrade_prob")

        self.last_val_loss = v_loss
        self.val_loss_history.append(v_loss)
        if len(self.val_loss_history) > 16:
            self.val_loss_history = self.val_loss_history[-16:]

        # Propose next single-knob bandit trial on legacy arms not already adjusted by feedback.
        next_trial = self._propose_trial(
            step=int(step),
            val_loss=v_loss,
            in_cooldown=bool(in_cooldown),
            kd_active=bool(kd_active),
            exclude_arms=feedback_updated_arms,
        )

        # Apply to any provided live training objects.
        applied_live = self.apply_to_live_objects(
            optimizer=optimizer,
            model=model,
            dataset=dataset,
            datasets=datasets,
            sampler=sampler,
        )

        metrics_snapshot: Dict[str, float] = {}
        for m_name, m_val in (
            ("train_loss", train_loss),
            ("teacher_loss", teacher_loss),
            ("student_loss", student_loss),
            ("val_nll", val_nll),
            ("overconfidence_gap", overconfidence_gap),
            ("clean_val_loss", clean_val_loss),
            ("photo_val_loss", photo_val_loss),
            ("loss_std", loss_std),
            ("grad_norm", grad_norm),
        ):
            if _is_finite_number(m_val):
                metrics_snapshot[m_name] = round(float(m_val), 6)

        record: Dict[str, Any] = {
            "step": int(step),
            "val_loss": v_loss,
            "bucket_val_losses": (
                {str(k): round(float(v), 6) for k, v in effective_bucket_losses.items()}
                if effective_bucket_losses
                else {}
            ),
            "bucket_val_counts": (
                {str(k): int(v) for k, v in bucket_val_counts.items()}
                if bucket_val_counts is not None
                else {}
            ),
            "held_buckets": sorted(held_buckets),
            "in_cooldown": bool(in_cooldown),
            "prev_trial_verdict": prev_trial_verdict,
            "prev_trial": prev_trial_report,
            "next_trial": next_trial,
            "bucket_weights": {k: round(float(v), 8) for k, v in self.bucket_weights.items()},
            "bucket_compliance": (
                bool(bucket_proof["variance_v5_compliant"])
                if bucket_proof is not None
                else None
            ),
            "knobs": {k: round(float(v), 6) for k, v in self.knobs.items()},
            "knob_updates": knob_updates,
            "domain_updates": domain_updates,
            "metrics": metrics_snapshot,
            "arm_stats": copy.deepcopy(self.arm_stats),
        }
        summary = format_hpo_summary(record)
        record["summary"] = summary
        self._append_log(record)

        if self.verbose:
            print(summary, flush=True)

        return {
            **record,
            "bucket_weights": dict(self.bucket_weights),
            "domain_weights": dict(self.bucket_weights),
            "knobs": dict(self.knobs),
            "bucket_compliance_proof": bucket_proof,
            "bucket_deltas": bucket_deltas,
            "applied_live": applied_live,
        }

    def state_dict(self) -> Dict[str, Any]:
        """Serialize full controller state for checkpoint ``--resume`` parity."""
        return {
            "version": 2,
            "arms": list(self.arms),
            "eta": float(self.eta),
            "damping": float(self.damping),
            "tol": float(self.tol),
            "ucb_c": float(self.ucb_c),
            "fix_neg_control": bool(self.fix_neg_control),
            "projection": str(self.projection),
            "enable_bandit": bool(self.enable_bandit),
            "knob_bounds": {k: list(v) for k, v in self.knob_bounds.items()},
            "knob_steps": dict(self.knob_steps),
            "knob_max_deltas": dict(self.knob_max_deltas),
            "bucket_weights": dict(self.bucket_weights),
            "bucket_bounds": (
                {k: list(v) for k, v in self.bucket_bounds.items()}
                if self.bucket_bounds is not None
                else None
            ),
            "knobs": dict(self.knobs),
            "arm_stats": copy.deepcopy(self.arm_stats),
            "total_pulls": int(self.total_pulls),
            "step_count": int(self.step_count),
            "last_step": int(self.last_step),
            "last_val_loss": (
                float(self.last_val_loss) if self.last_val_loss is not None else None
            ),
            "val_loss_history": [float(v) for v in self.val_loss_history],
            "plateau_count": int(self.plateau_count),
            "last_train_val_gap": (
                float(self.last_train_val_gap)
                if self.last_train_val_gap is not None
                else None
            ),
            "last_applied_lr_mult": float(self.last_applied_lr_mult),
            "active_trial": copy.deepcopy(self.active_trial),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore full controller state from ``state_dict()`` (supports v1 and v2)."""
        if not isinstance(state, Mapping):
            raise ValueError("OnlineHPOController state must be a mapping")
        if "arms" in state:
            self.arms = parse_online_hpo_arms(state["arms"])
            self.enable_buckets = "buckets" in self.arms
            self.continuous_arms = [a for a in self.arms if a in CONTINUOUS_ARMS]
        if "eta" in state:
            self.eta = float(state["eta"])
        if "damping" in state:
            self.damping = float(state["damping"])
        if "tol" in state:
            self.tol = max(0.0, float(state["tol"]))
        if "ucb_c" in state:
            self.ucb_c = max(0.0, float(state["ucb_c"]))
        if "fix_neg_control" in state:
            self.fix_neg_control = bool(state["fix_neg_control"])
        if "projection" in state:
            self.projection = str(state["projection"])
        if "enable_bandit" in state:
            self.enable_bandit = bool(state["enable_bandit"])
        if "knob_bounds" in state and isinstance(state["knob_bounds"], Mapping):
            for k, v in state["knob_bounds"].items():
                self.knob_bounds[str(k)] = (float(v[0]), float(v[1]))
        if "knob_steps" in state and isinstance(state["knob_steps"], Mapping):
            for k, v in state["knob_steps"].items():
                self.knob_steps[str(k)] = abs(float(v))
        if "knob_max_deltas" in state and isinstance(state["knob_max_deltas"], Mapping):
            for k, v in state["knob_max_deltas"].items():
                self.knob_max_deltas[str(k)] = abs(float(v))
        if "bucket_weights" in state and isinstance(state["bucket_weights"], Mapping):
            self.bucket_weights = {
                str(k): float(v) for k, v in state["bucket_weights"].items()
            }
        bb = state.get("bucket_bounds")
        if isinstance(bb, Mapping):
            self.bucket_bounds = {str(k): (float(v[0]), float(v[1])) for k, v in bb.items()}
        elif "bucket_bounds" in state:
            self.bucket_bounds = None
        if "knobs" in state and isinstance(state["knobs"], Mapping):
            for k, v in state["knobs"].items():
                self.knobs[str(k)] = float(v)
        if "arm_stats" in state and isinstance(state["arm_stats"], Mapping):
            restored_stats = copy.deepcopy(dict(state["arm_stats"]))
            for arm in CONTINUOUS_ARMS:
                if arm not in restored_stats:
                    restored_stats[arm] = {
                        "pulls": 0,
                        "keeps": 0,
                        "rollbacks": 0,
                        "neutrals": 0,
                        "total_reward": 0.0,
                        "last_direction": 1,
                        "step_scale": 1.0,
                    }
            self.arm_stats = restored_stats
        self.total_pulls = int(state.get("total_pulls", 0))
        self.step_count = int(state.get("step_count", 0))
        self.last_step = int(state.get("last_step", 0))
        lvl = state.get("last_val_loss")
        self.last_val_loss = float(lvl) if lvl is not None else None
        vh = state.get("val_loss_history")
        if isinstance(vh, Sequence):
            self.val_loss_history = [float(v) for v in vh]
        elif self.last_val_loss is not None:
            self.val_loss_history = [self.last_val_loss]
        else:
            self.val_loss_history = []
        self.plateau_count = int(state.get("plateau_count", 0))
        ltvg = state.get("last_train_val_gap")
        self.last_train_val_gap = float(ltvg) if ltvg is not None else None
        self.last_applied_lr_mult = float(
            state.get("last_applied_lr_mult", self.knobs.get("lr_mult", 1.0))
        )
        at = state.get("active_trial")
        self.active_trial = copy.deepcopy(dict(at)) if isinstance(at, Mapping) else None

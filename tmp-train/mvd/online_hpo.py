#!/usr/bin/env python3
"""Online HPO Controller for Single-GPU UniOMR v2 Training.

Runs directly inside ``train_uni_v2.py`` every ``--online-hpo-every N`` steps
(default 0 = off) without requiring a multi-GPU cluster:

  1. **Mechanism 1 — Online DoReMi / EXP3 Bucket Reweighting:**
     Given per-bucket quarantined validation losses computed on a tiny fixed
     stratified validation slice (<= 32 pages, zero NorthStar leakage), calls
     ``hpo_doremi_buckets.compute_doremi_update()`` to update the 11
     ``v14_iter30`` sampler bucket weights in-place while strictly enforcing
     ``VARIANCE.md v5`` floors/caps (``real_hw_archival >= 0.09``,
     ``neg_control >= 0.03``, ``sum == 1.0``).

  2. **Mechanism 2 — Safe Perturb-and-Keep Continuous Knob Bandit:**
     Explores single-knob bounded perturbations over:
       - ``kd_alpha``    in ``[0.05, 0.35]``
       - ``aug_prob``    in ``[0.50, 0.80]``
       - ``tok_dropout`` in ``[0.06, 0.16]``
       - ``lr_mult``     in ``[0.75, 1.25]`` (frozen during WSD cooldown)
     with a **Zero-Regression Guarantee**:
       - If quarantined val loss improved (``delta < -tol``): **KEEP** and
         record positive reward for that arm.
       - If quarantined val loss regressed (``delta > +tol``): **ROLL BACK**
         immediately to the pre-trial value and penalize that arm.
       - Then propose the next bounded single-knob trial via UCB1 + damped
         coordinate exploration.

  3. **Auditability & Resume Parity:**
     Appends every decision to ``<out_dir>/online_hpo_log.jsonl`` and supports
     full ``state_dict()`` / ``load_state_dict()`` serialization for
     ``--resume`` parity.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import hpo_doremi_buckets as hpo_doremi

# Canonical continuous knob bounds and base perturbation step sizes.
DEFAULT_KNOB_BOUNDS: Dict[str, Tuple[float, float]] = {
    "kd_alpha": (0.05, 0.35),
    "aug_prob": (0.50, 0.80),
    "tok_dropout": (0.06, 0.16),
    "lr_mult": (0.75, 1.25),
}

DEFAULT_KNOB_STEPS: Dict[str, float] = {
    "kd_alpha": 0.05,
    "aug_prob": 0.05,
    "tok_dropout": 0.02,
    "lr_mult": 0.10,
}

ALL_VALID_ARMS: Tuple[str, ...] = (
    "buckets",
    "kd_alpha",
    "aug_prob",
    "tok_dropout",
    "lr_mult",
)

CONTINUOUS_ARMS: Tuple[str, ...] = (
    "kd_alpha",
    "aug_prob",
    "tok_dropout",
    "lr_mult",
)


def parse_online_hpo_arms(arms: str | Sequence[str]) -> List[str]:
    """Parse and validate comma-separated or sequence Online HPO arm names."""
    if isinstance(arms, str):
        raw = [tok.strip().lower() for tok in arms.split(",") if tok.strip()]
    else:
        raw = [str(tok).strip().lower() for tok in arms if str(tok).strip()]
    seen: set[str] = set()
    out: List[str] = []
    for name in raw:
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


class OnlineHPOController:
    """Single-GPU Online HPO Controller (DoReMi buckets + safe Perturb-and-Keep bandit)."""

    def __init__(
        self,
        *,
        bucket_weights: Optional[Mapping[str, float]] = None,
        initial_knobs: Optional[Mapping[str, float]] = None,
        arms: str | Sequence[str] = ALL_VALID_ARMS,
        eta: float = 0.35,
        damping: float = 0.0,
        tol: float = 1e-3,
        ucb_c: float = 0.25,
        knob_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        knob_steps: Optional[Mapping[str, float]] = None,
        log_path: Optional[str | Path] = None,
        fix_neg_control: bool = False,
        projection: str = "kl",
    ) -> None:
        self.arms: List[str] = parse_online_hpo_arms(arms)
        self.enable_buckets: bool = "buckets" in self.arms
        self.continuous_arms: List[str] = [a for a in self.arms if a in CONTINUOUS_ARMS]

        self.eta: float = float(eta)
        self.damping: float = float(damping)
        self.tol: float = max(0.0, float(tol))
        self.ucb_c: float = max(0.0, float(ucb_c))
        self.fix_neg_control: bool = bool(fix_neg_control)
        self.projection: str = str(projection)
        self.log_path: Optional[Path] = Path(log_path) if log_path is not None else None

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

        # Initialize bucket weights (default canonical v14_iter30 11 buckets).
        raw_bw = (
            {str(k): float(v) for k, v in bucket_weights.items()}
            if bucket_weights
            else dict(hpo_doremi.V14_ITER30_WEIGHTS)
        )
        bw_sum = sum(raw_bw.values())
        if bw_sum <= 0.0:
            raise ValueError("Initial bucket_weights must have positive sum")
        self.bucket_weights: Dict[str, float] = {k: v / bw_sum for k, v in raw_bw.items()}

        # Initialize continuous knobs (clamped into safe bounds if enabled, else kept as-is).
        defaults = {
            "kd_alpha": 0.20,
            "aug_prob": 0.65,
            "tok_dropout": 0.10,
            "lr_mult": 1.00,
        }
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
        self.active_trial: Optional[Dict[str, Any]] = None

    def _select_next_arm(
        self,
        *,
        in_cooldown: bool,
        kd_active: bool,
    ) -> Optional[str]:
        candidates = [
            arm
            for arm in self.continuous_arms
            if not (in_cooldown and arm == "lr_mult")
            and not ((not kd_active) and arm == "kd_alpha")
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
    ) -> Optional[Dict[str, Any]]:
        arm = self._select_next_arm(in_cooldown=in_cooldown, kd_active=kd_active)
        if arm is None:
            return None
        lo, hi = self.knob_bounds[arm]
        base_step = float(self.knob_steps.get(arm, 0.05))
        st = self.arm_stats[arm]
        direction = 1 if int(st.get("last_direction", 1)) >= 0 else -1
        step_scale = _clamp(float(st.get("step_scale", 1.0)), 0.25, 1.0)
        delta_mag = base_step * step_scale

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
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    def step(
        self,
        *,
        step: int,
        val_loss: float,
        bucket_val_losses: Optional[Mapping[str, float]] = None,
        val_loss_ref: Optional[Mapping[str, float]] = None,
        in_cooldown: bool = False,
        kd_active: bool = True,
    ) -> Dict[str, Any]:
        """Run one Online HPO decision cycle at global training ``step``.

        Returns a decision dictionary containing updated ``bucket_weights``,
        updated ``knobs``, ``prev_trial_verdict``, ``prev_trial``, ``next_trial``,
        and ``bucket_compliance``.
        """
        v_loss = float(val_loss)
        if not math.isfinite(v_loss):
            raise ValueError(f"OnlineHPOController.step requires finite val_loss, got {val_loss!r}")

        self.step_count += 1
        self.last_step = int(step)

        # ------------------------------------------------------------------
        # Mechanism 1: Online DoReMi / EXP3 Bucket Reweighting
        # ------------------------------------------------------------------
        bucket_proof: Optional[Dict[str, Any]] = None
        bucket_deltas: Optional[Dict[str, Any]] = None
        if self.enable_buckets and bucket_val_losses:
            finite_losses = {
                str(k): float(v)
                for k, v in bucket_val_losses.items()
                if k in self.bucket_weights and math.isfinite(float(v))
            }
            if finite_losses:
                doremi_res = hpo_doremi.compute_doremi_update(
                    self.bucket_weights,
                    finite_losses,
                    val_loss_ref=val_loss_ref,
                    eta=self.eta,
                    damping=self.damping,
                    fix_neg_control=self.fix_neg_control,
                    projection=self.projection,
                )
                self.bucket_weights = {
                    str(k): float(v) for k, v in doremi_res["weights"].items()
                }
                bucket_proof = doremi_res["compliance_proof"]
                bucket_deltas = doremi_res["deltas"]

        # ------------------------------------------------------------------
        # Mechanism 2: Safe Perturb-and-Keep Continuous Knob Bandit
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
                # Val loss improved -> KEEP and reward arm!
                prev_trial_verdict = "keep"
                reward = float(-delta)
                st["keeps"] = int(st["keeps"]) + 1
                st["total_reward"] = float(st["total_reward"]) + reward
                st["last_direction"] = direction
                st["step_scale"] = min(1.0, float(st["step_scale"]) * 1.10)
                final_val = trial_val
            elif delta > self.tol:
                # Val loss regressed -> ROLL BACK immediately and penalize arm!
                prev_trial_verdict = "rollback"
                reward = float(-delta)  # strictly negative penalty
                self.knobs[arm] = pre_val
                st["rollbacks"] = int(st["rollbacks"]) + 1
                st["total_reward"] = float(st["total_reward"]) + reward
                st["last_direction"] = -direction
                st["step_scale"] = max(0.25, float(st["step_scale"]) * 0.75)
                final_val = pre_val
            else:
                # Within noise tolerance -> neutral keep, zero reward, flip direction next time.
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
        elif self.last_val_loss is None and self.continuous_arms:
            prev_trial_verdict = "baseline_init"

        self.last_val_loss = v_loss

        # Propose next single-knob trial (respecting WSD cooldown freeze on lr_mult).
        next_trial = self._propose_trial(
            step=int(step),
            val_loss=v_loss,
            in_cooldown=bool(in_cooldown),
            kd_active=bool(kd_active),
        )

        record: Dict[str, Any] = {
            "step": int(step),
            "val_loss": v_loss,
            "bucket_val_losses": (
                {str(k): round(float(v), 6) for k, v in bucket_val_losses.items()}
                if bucket_val_losses
                else {}
            ),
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
            "arm_stats": copy.deepcopy(self.arm_stats),
        }
        self._append_log(record)

        return {
            **record,
            "bucket_weights": dict(self.bucket_weights),
            "knobs": dict(self.knobs),
            "bucket_compliance_proof": bucket_proof,
            "bucket_deltas": bucket_deltas,
        }

    def state_dict(self) -> Dict[str, Any]:
        """Serialize full controller state for checkpoint ``--resume`` parity."""
        return {
            "version": 1,
            "arms": list(self.arms),
            "eta": float(self.eta),
            "damping": float(self.damping),
            "tol": float(self.tol),
            "ucb_c": float(self.ucb_c),
            "fix_neg_control": bool(self.fix_neg_control),
            "projection": str(self.projection),
            "knob_bounds": {k: list(v) for k, v in self.knob_bounds.items()},
            "knob_steps": dict(self.knob_steps),
            "bucket_weights": dict(self.bucket_weights),
            "knobs": dict(self.knobs),
            "arm_stats": copy.deepcopy(self.arm_stats),
            "total_pulls": int(self.total_pulls),
            "step_count": int(self.step_count),
            "last_step": int(self.last_step),
            "last_val_loss": (
                float(self.last_val_loss) if self.last_val_loss is not None else None
            ),
            "active_trial": copy.deepcopy(self.active_trial),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore full controller state from ``state_dict()``."""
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
        if "knob_bounds" in state and isinstance(state["knob_bounds"], Mapping):
            self.knob_bounds = {
                str(k): (float(v[0]), float(v[1]))
                for k, v in state["knob_bounds"].items()
            }
        if "knob_steps" in state and isinstance(state["knob_steps"], Mapping):
            self.knob_steps = {
                str(k): abs(float(v)) for k, v in state["knob_steps"].items()
            }
        if "bucket_weights" in state and isinstance(state["bucket_weights"], Mapping):
            self.bucket_weights = {
                str(k): float(v) for k, v in state["bucket_weights"].items()
            }
        if "knobs" in state and isinstance(state["knobs"], Mapping):
            self.knobs = {str(k): float(v) for k, v in state["knobs"].items()}
        if "arm_stats" in state and isinstance(state["arm_stats"], Mapping):
            self.arm_stats = copy.deepcopy(dict(state["arm_stats"]))
        self.total_pulls = int(state.get("total_pulls", 0))
        self.step_count = int(state.get("step_count", 0))
        self.last_step = int(state.get("last_step", 0))
        lvl = state.get("last_val_loss")
        self.last_val_loss = float(lvl) if lvl is not None else None
        at = state.get("active_trial")
        self.active_trial = copy.deepcopy(dict(at)) if isinstance(at, Mapping) else None

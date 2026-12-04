#!/usr/bin/env python3
"""Val-Slice Relative-Excess DoReMi Domain-Weight Controller (Sub-Shift 3B / EXP-M1).

Standalone, zero-dependency, checkpoint-serializable online domain-reweighting
controller built around the 8 ``V10_ITER24`` training buckets:

- **2 exogenous fixed buckets** (never adapted by DRO; sum = ``0.135``):
    - ``neg_control``:    ``0.070``
    - ``real_hw_pseudo``: ``0.065``

- **6 learnable clean buckets** (sum = ``W_DRO = 0.865``), initialized at ``V10_ITER24``:
    - ``real_hw_archival``: init ``0.045``, box ``[0.035, 0.100]``
    - ``synth_hw_3plus``:   init ``0.290``, box ``[0.180, 0.380]``
    - ``synth_hw_1_2``:     init ``0.180``, box ``[0.100, 0.250]``
    - ``orchestral_8plus``: init ``0.080``, box ``[0.050, 0.150]``
    - ``printed_tails``:    init ``0.030``, box ``[0.020, 0.070]``
    - ``legacy_printed``:   init ``0.240``, box ``[0.180, 0.300]``

Update rule on piece-disjoint clean val slices (zero ``real_hw_pseudo``):
    1. Relative excess:
       ``e_d = clip((L_val(theta_EMA, d) - L_ref(d)) / max(L_ref(d), 0.10), -1.0, +1.0)``
    2. EMA smoothing (``beta = 0.8``):
       ``ema_d <- beta * ema_d + (1 - beta) * e_d``
    3. Multiplicative weights (``eta = 0.15``):
       ``w_tilde_d = w_d * exp(eta * ema_d)``
    4. Water-filling box-constrained simplex projection onto
       ``{w : l_d <= w_d <= u_d, sum(w_d) = W_DRO = 0.865}``.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import random
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# V10_ITER24 Partition Constants
# ---------------------------------------------------------------------------

EXOGENOUS_FIXED_WEIGHTS: Dict[str, float] = {
    "neg_control": 0.070,
    "real_hw_pseudo": 0.065,
}

LEARNABLE_INIT_WEIGHTS: Dict[str, float] = {
    "real_hw_archival": 0.045,
    "synth_hw_3plus": 0.290,
    "synth_hw_1_2": 0.180,
    "orchestral_8plus": 0.080,
    "printed_tails": 0.030,
    "legacy_printed": 0.240,
}

LEARNABLE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "real_hw_archival": (0.035, 0.100),
    "synth_hw_3plus": (0.180, 0.380),
    "synth_hw_1_2": (0.100, 0.250),
    "orchestral_8plus": (0.050, 0.150),
    "printed_tails": (0.020, 0.070),
    "legacy_printed": (0.180, 0.300),
}

W_DRO: float = 0.865
DEFAULT_BETA: float = 0.80
DEFAULT_ETA: float = 0.15
DEFAULT_REF_FLOOR: float = 0.10

_PAGE_SUFFIX_RE = re.compile(r"(?:[-_](?:p|pg|page)\d+|[-_]\d{1,3})$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Water-Filling Box-Constrained Simplex Projection
# ---------------------------------------------------------------------------

def project_box_simplex(
    weights: Mapping[str, float],
    bounds: Mapping[str, Tuple[float, float]],
    *,
    target_sum: float = W_DRO,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> Dict[str, float]:
    """KL / multiplicative water-filling projection onto ``{l_d <= w_d <= u_d, sum w_d = target_sum}``.

    Finds the unique scalar ``lam`` such that:
        ``sum_d clip(w_d * exp(lam), l_d, u_d) == target_sum``
    via bisection, preserving strict positivity and exact box constraints.
    """
    keys = list(bounds.keys())
    if not keys:
        return {}

    low_sum = sum(bounds[k][0] for k in keys)
    high_sum = sum(bounds[k][1] for k in keys)
    if target_sum < low_sum - 1e-9 or target_sum > high_sum + 1e-9:
        raise ValueError(
            f"Infeasible box simplex: target_sum={target_sum:.6f} outside "
            f"[{low_sum:.6f}, {high_sum:.6f}]"
        )

    # Guard against non-positive raw weights before multiplicative scaling
    pos_w = {k: max(float(weights.get(k, 1e-12)), 1e-12) for k in keys}

    def _eval(lam: float) -> Tuple[float, Dict[str, float]]:
        out: Dict[str, float] = {}
        total = 0.0
        for k in keys:
            lo, hi = bounds[k]
            # Clamp exponent to avoid overflow on extreme excess-loss inputs
            val = pos_w[k] * math.exp(max(-60.0, min(60.0, lam)))
            if val < lo:
                val = lo
            elif val > hi:
                val = hi
            out[k] = val
            total += val
        return total, out

    # Compute exact bracketing interval [lo_lam, hi_lam]
    lo_lam = min(math.log(max(bounds[k][0], 1e-15) / pos_w[k]) for k in keys) - 1.0
    hi_lam = max(math.log(max(bounds[k][1], 1e-15) / pos_w[k]) for k in keys) + 1.0

    # Expand if needed (e.g. extreme ratios)
    for _ in range(30):
        s_lo, _ = _eval(lo_lam)
        if s_lo <= target_sum + tol:
            break
        lo_lam -= 10.0
    for _ in range(30):
        s_hi, _ = _eval(hi_lam)
        if s_hi >= target_sum - tol:
            break
        hi_lam += 10.0

    best_out: Dict[str, float] = {}
    for _ in range(max_iter):
        mid = 0.5 * (lo_lam + hi_lam)
        s_mid, best_out = _eval(mid)
        if abs(s_mid - target_sum) <= tol:
            break
        if s_mid < target_sum:
            lo_lam = mid
        else:
            hi_lam = mid

    return best_out


# ---------------------------------------------------------------------------
# Piece-Disjoint Clean Val-Slice Builder
# ---------------------------------------------------------------------------

def default_piece_key(row: Any) -> str:
    """Extract a canonical piece identifier from a manifest row dict (or string)."""
    if isinstance(row, Mapping):
        for field in ("piece_id", "group_id", "score_id", "work_id", "source_piece"):
            val = row.get(field)
            if val is not None and str(val).strip():
                return str(val).strip()
        img = row.get("image") or row.get("img") or row.get("path") or ""
        if img:
            stem = Path(str(img).replace("\\", "/")).stem
            stripped = _PAGE_SUFFIX_RE.sub("", stem)
            return stripped or stem
    return str(row)


def build_piece_disjoint_val_slice(
    rows_by_bucket: Mapping[str, Sequence[Any]],
    *,
    clean_buckets: Sequence[str] = tuple(LEARNABLE_INIT_WEIGHTS.keys()),
    seed: int = 42,
    piece_key_fn: Optional[Callable[[Any], str]] = None,
) -> Dict[str, Any]:
    """Split each clean bucket into strictly piece-disjoint train/val slices.

    Target val size per clean bucket ``d`` with ``N_d`` rows:
        ``target_n = min(32, max(16, floor(0.05 * N_d)))`` (capped at ``N_d`` if ``N_d < 16``).
    Explicitly excludes ``real_hw_pseudo`` and ``neg_control`` from the val slice.

    Returns a dict with:
      - ``train_by_bucket``: ``Dict[str, List[Any]]`` (all buckets, val pieces removed from clean buckets)
      - ``val_by_bucket``: ``Dict[str, List[Any]]`` (clean buckets ONLY; zero ``real_hw_pseudo``)
      - ``val_piece_ids``: ``Dict[str, List[str]]``
      - ``stats``: ``Dict[str, Dict[str, int]]``
    """
    key_fn = piece_key_fn if piece_key_fn is not None else default_piece_key
    clean_set = set(clean_buckets)
    # Hard safety invariant: never allow real_hw_pseudo or neg_control in DRO val slice
    clean_set.discard("real_hw_pseudo")
    clean_set.discard("neg_control")

    rng = random.Random(int(seed))
    train_by_bucket: Dict[str, List[Any]] = {}
    val_by_bucket: Dict[str, List[Any]] = {}
    val_piece_ids: Dict[str, List[str]] = {}
    stats: Dict[str, Dict[str, int]] = {}

    for bucket, rows in rows_by_bucket.items():
        row_list = list(rows)
        if bucket not in clean_set:
            train_by_bucket[bucket] = row_list
            continue

        n_d = len(row_list)
        if n_d == 0:
            train_by_bucket[bucket] = []
            val_by_bucket[bucket] = []
            val_piece_ids[bucket] = []
            stats[bucket] = {"n_total": 0, "n_train": 0, "n_val": 0, "target_val": 0}
            continue

        target_n = min(32, max(16, int(math.floor(0.05 * float(n_d)))))
        target_n = min(target_n, n_d)

        # Group rows by canonical piece ID so no piece can ever leak across train/val
        by_piece: Dict[str, List[Any]] = {}
        for r in row_list:
            pk = str(key_fn(r))
            by_piece.setdefault(pk, []).append(r)

        piece_ids = sorted(by_piece.keys())
        rng.shuffle(piece_ids)

        chosen_val: List[Any] = []
        chosen_pieces: set = set()
        for pk in piece_ids:
            group = by_piece[pk]
            # Stop once we have reached target_n (and avoid taking the entire bucket
            # if there is more than one piece and we already have >= 1 piece)
            if len(chosen_val) >= target_n:
                break
            if len(chosen_val) > 0 and (len(chosen_val) + len(group) > max(target_n, n_d - 1)):
                continue
            chosen_val.extend(group)
            chosen_pieces.add(pk)

        # If target_n was smaller than a single huge piece and nothing was chosen yet,
        # pick the smallest piece to keep train/val piece-disjoint
        if not chosen_val and piece_ids:
            smallest_pk = min(piece_ids, key=lambda p: len(by_piece[p]))
            chosen_val.extend(by_piece[smallest_pk])
            chosen_pieces.add(smallest_pk)

        train_rows: List[Any] = []
        for pk, group in by_piece.items():
            if pk not in chosen_pieces:
                train_rows.extend(group)

        train_by_bucket[bucket] = train_rows
        val_by_bucket[bucket] = chosen_val
        val_piece_ids[bucket] = sorted(chosen_pieces)
        stats[bucket] = {
            "n_total": n_d,
            "n_train": len(train_rows),
            "n_val": len(chosen_val),
            "target_val": target_n,
        }

    return {
        "train_by_bucket": train_by_bucket,
        "val_by_bucket": val_by_bucket,
        "val_piece_ids": val_piece_ids,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Val-Slice Relative-Excess DoReMi Controller
# ---------------------------------------------------------------------------

class ValSliceDoReMiController:
    """Online Val-Slice Relative-Excess DoReMi domain-weight controller.

    Maintains 6 learnable clean buckets summing to ``W_DRO = 0.865`` with strict
    box constraints and 2 fixed exogenous buckets (``neg_control=0.070``,
    ``real_hw_pseudo=0.065``) summing to ``0.135`` (grand total ``1.000``).
    """

    def __init__(
        self,
        *,
        init_weights: Optional[Mapping[str, float]] = None,
        bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        exogenous_weights: Optional[Mapping[str, float]] = None,
        ref_losses: Optional[Mapping[str, float]] = None,
        beta: float = DEFAULT_BETA,
        eta: float = DEFAULT_ETA,
        ref_floor: float = DEFAULT_REF_FLOOR,
        w_dro: float = W_DRO,
    ) -> None:
        self.bounds: Dict[str, Tuple[float, float]] = {
            k: (float(v[0]), float(v[1]))
            for k, v in (bounds if bounds is not None else LEARNABLE_BOUNDS).items()
        }
        self.exogenous_weights: Dict[str, float] = {
            k: float(v)
            for k, v in (
                exogenous_weights if exogenous_weights is not None else EXOGENOUS_FIXED_WEIGHTS
            ).items()
        }
        self.beta: float = float(beta)
        self.eta: float = float(eta)
        self.ref_floor: float = float(ref_floor)
        self.w_dro: float = float(w_dro)

        raw_init = init_weights if init_weights is not None else LEARNABLE_INIT_WEIGHTS
        self.weights: Dict[str, float] = project_box_simplex(
            {k: float(raw_init[k]) for k in self.bounds},
            self.bounds,
            target_sum=self.w_dro,
        )
        self.ema_excess: Dict[str, float] = {k: 0.0 for k in self.bounds}
        self.ref_losses: Dict[str, float] = (
            {k: float(ref_losses[k]) for k in self.bounds if k in ref_losses}
            if ref_losses is not None
            else {}
        )
        self.step: int = 0
        self.history: List[Dict[str, Any]] = []

    def set_ref_losses(self, ref_losses: Mapping[str, float]) -> None:
        """Set or update baseline reference validation losses ``L_ref(d)``."""
        for k in self.bounds:
            if k in ref_losses:
                self.ref_losses[k] = float(ref_losses[k])

    def get_learnable_weights(self) -> Dict[str, float]:
        """Return a copy of the 6 learnable clean bucket weights (sum == ``W_DRO``)."""
        return dict(self.weights)

    def get_full_weights(self) -> Dict[str, float]:
        """Return all 8 bucket weights (6 learnable + 2 fixed exogenous, sum == ``1.0``)."""
        full = dict(self.weights)
        for k, v in self.exogenous_weights.items():
            full[k] = float(v)
        return full

    def update(
        self,
        val_losses: Mapping[str, float],
        *,
        ref_losses: Optional[Mapping[str, float]] = None,
    ) -> Dict[str, Any]:
        """Run one relative-excess DoReMi update from clean EMA validation losses.

        Parameters
        ----------
        val_losses : Mapping[str, float]
            Per-bucket validation CE loss ``L_val(theta_EMA, d)`` on the piece-disjoint
            clean val slices. Any exogenous keys (e.g. ``real_hw_pseudo``, ``neg_control``)
            are ignored.
        ref_losses : Optional[Mapping[str, float]]
            Optional override for ``L_ref(d)``. If omitted and ``self.ref_losses`` is not
            yet initialized for a bucket, falls back to ``val_losses[d]`` (zero initial excess).
        """
        if ref_losses is not None:
            self.set_ref_losses(ref_losses)

        raw_excess: Dict[str, float] = {}
        tilde_w: Dict[str, float] = {}

        for d in self.bounds:
            if d not in val_losses:
                # Missing bucket keeps zero raw excess on this tick
                e_d = 0.0
            else:
                l_val = float(val_losses[d])
                l_ref = float(self.ref_losses.get(d, l_val))
                if d not in self.ref_losses:
                    self.ref_losses[d] = l_ref
                denom = max(l_ref, self.ref_floor)
                e_d = (l_val - l_ref) / denom
                if e_d < -1.0:
                    e_d = -1.0
                elif e_d > 1.0:
                    e_d = 1.0

            raw_excess[d] = e_d
            self.ema_excess[d] = self.beta * self.ema_excess[d] + (1.0 - self.beta) * e_d
            tilde_w[d] = self.weights[d] * math.exp(self.eta * self.ema_excess[d])

        self.weights = project_box_simplex(tilde_w, self.bounds, target_sum=self.w_dro)
        self.step += 1

        record = {
            "step": self.step,
            "raw_excess": dict(raw_excess),
            "ema_excess": dict(self.ema_excess),
            "learnable_weights": dict(self.weights),
            "full_weights": self.get_full_weights(),
        }
        self.history.append(record)
        return record

    def state_dict(self) -> Dict[str, Any]:
        """Serialize full controller state to a plain JSON-safe dictionary."""
        return {
            "version": 1,
            "step": int(self.step),
            "beta": float(self.beta),
            "eta": float(self.eta),
            "ref_floor": float(self.ref_floor),
            "w_dro": float(self.w_dro),
            "bounds": {k: [float(v[0]), float(v[1])] for k, v in self.bounds.items()},
            "exogenous_weights": dict(self.exogenous_weights),
            "weights": dict(self.weights),
            "ema_excess": dict(self.ema_excess),
            "ref_losses": dict(self.ref_losses),
            "history": copy.deepcopy(self.history),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore controller state from a dictionary produced by ``state_dict()``."""
        self.step = int(state["step"])
        self.beta = float(state["beta"])
        self.eta = float(state["eta"])
        self.ref_floor = float(state.get("ref_floor", DEFAULT_REF_FLOOR))
        self.w_dro = float(state["w_dro"])
        self.bounds = {
            str(k): (float(v[0]), float(v[1])) for k, v in state["bounds"].items()
        }
        self.exogenous_weights = {
            str(k): float(v) for k, v in state["exogenous_weights"].items()
        }
        self.weights = {str(k): float(v) for k, v in state["weights"].items()}
        self.ema_excess = {str(k): float(v) for k, v in state["ema_excess"].items()}
        self.ref_losses = {str(k): float(v) for k, v in state.get("ref_losses", {}).items()}
        self.history = copy.deepcopy(list(state.get("history", [])))


__all__ = [
    "EXOGENOUS_FIXED_WEIGHTS",
    "LEARNABLE_INIT_WEIGHTS",
    "LEARNABLE_BOUNDS",
    "W_DRO",
    "DEFAULT_BETA",
    "DEFAULT_ETA",
    "DEFAULT_REF_FLOOR",
    "project_box_simplex",
    "default_piece_key",
    "build_piece_disjoint_val_slice",
    "ValSliceDoReMiController",
]

#!/usr/bin/env python3
"""G10 Closed-Loop Deficit JIT Controller (VARIANCE.md v6.3).

Converts prioritized `deficits.json` (produced by `northstar_to_deficits.py`) into
box-clamped simplex weights for `AsyncJitRenderPool` (`printed_weights`, `hw_sim_prob`,
plus box-clamped `micro_v6` and `var10` sampling weights), reusing
`online_doremi_sampler.project_box_simplex` (with a safe identical local fallback)
so G10 floors and caps can NEVER be violated.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)


def _fallback_project_box_simplex(
    weights: Mapping[str, float],
    bounds: Mapping[str, Tuple[float, float]],
    *,
    target_sum: float = 1.0,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> Dict[str, float]:
    """Local multiplicative water-filling box-simplex projection fallback."""
    keys = list(bounds.keys())
    if not keys:
        return {}
    low_sum = sum(float(bounds[k][0]) for k in keys)
    high_sum = sum(float(bounds[k][1]) for k in keys)
    if target_sum < low_sum - 1e-9 or target_sum > high_sum + 1e-9:
        raise ValueError(
            f"Infeasible box simplex: target_sum={target_sum:.6f} outside "
            f"[{low_sum:.6f}, {high_sum:.6f}]"
        )
    pos_w = {k: max(float(weights.get(k, 1e-12)), 1e-12) for k in keys}

    def _eval(lam: float) -> Tuple[float, Dict[str, float]]:
        out: Dict[str, float] = {}
        total = 0.0
        exp_lam = math.exp(max(-60.0, min(60.0, lam)))
        for k in keys:
            lo, hi = float(bounds[k][0]), float(bounds[k][1])
            val = pos_w[k] * exp_lam
            if val < lo:
                val = lo
            elif val > hi:
                val = hi
            out[k] = val
            total += val
        return total, out

    lo_lam = min(math.log(max(float(bounds[k][0]), 1e-15) / pos_w[k]) for k in keys) - 1.0
    hi_lam = max(math.log(max(float(bounds[k][1]), 1e-15) / pos_w[k]) for k in keys) + 1.0
    for _ in range(30):
        if _eval(lo_lam)[0] <= target_sum + tol:
            break
        lo_lam -= 10.0
    for _ in range(30):
        if _eval(hi_lam)[0] >= target_sum - tol:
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


try:
    from online_doremi_sampler import project_box_simplex as _project_box_simplex  # type: ignore

    USING_DOREMI_PROJECTOR = True
except Exception:  # pragma: no cover
    _project_box_simplex = _fallback_project_box_simplex
    USING_DOREMI_PROJECTOR = False


# Default AsyncJitRenderPool base weights & G10 box bounds
DEFAULT_BASE_RENDERER_WEIGHTS: Dict[str, float] = {
    "verovio": 0.264,    # 0.48 * 0.55
    "lilypond": 0.143,   # 0.26 * 0.55
    "musescore": 0.143,  # 0.26 * 0.55
    "hw_sim": 0.450,
}

DEFAULT_RENDERER_BOUNDS: Dict[str, Tuple[float, float]] = {
    "verovio": (0.15, 0.45),
    "lilypond": (0.08, 0.30),
    "musescore": (0.08, 0.30),
    "hw_sim": (0.25, 0.60),
}

DEFAULT_PRINTED_BOUNDS: Dict[str, Tuple[float, float]] = {
    "verovio": (0.25, 0.65),
    "lilypond": (0.15, 0.45),
    "musescore": (0.15, 0.45),
}


def project_box_simplex(
    weights: Mapping[str, float],
    bounds: Mapping[str, Tuple[float, float]],
    *,
    target_sum: float = 1.0,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> Dict[str, float]:
    """Re-exported box-constrained simplex projector (DoReMi + safe fallback)."""
    return _project_box_simplex(
        weights,
        bounds,
        target_sum=target_sum,
        tol=tol,
        max_iter=max_iter,
    )


def _auto_simplex_bounds(
    keys: List[str],
    *,
    min_floor_ratio: float = 0.25,
    max_cap_ratio: float = 2.5,
) -> Dict[str, Tuple[float, float]]:
    """Build strictly feasible box bounds around uniform 1/K for arbitrary K-way knob maps."""
    k = len(keys)
    if k == 0:
        return {}
    if k == 1:
        return {keys[0]: (1.0, 1.0)}
    u = 1.0 / float(k)
    lo = max(1e-4, min(u * min_floor_ratio, u * 0.9))
    hi = min(1.0, max(u * max_cap_ratio, u * 1.1))
    # Ensure strict feasibility: k * lo <= 1.0 <= k * hi
    if k * lo > 1.0 - 1e-6:
        lo = (1.0 - 1e-6) / float(k)
    if k * hi < 1.0 + 1e-6:
        hi = min(1.0, (1.0 + 1e-6) / float(k))
    return {key: (lo, hi) for key in keys}


class DeficitJitController:
    """Box-constrained simplex weight controller translating `deficits.json` -> `AsyncJitRenderPool`."""

    def __init__(
        self,
        *,
        base_renderer_weights: Optional[Mapping[str, float]] = None,
        renderer_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        printed_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        eta: float = 0.65,
        ema_beta: float = 0.0,
    ) -> None:
        self.renderer_bounds: Dict[str, Tuple[float, float]] = {
            k: (float(v[0]), float(v[1]))
            for k, v in (renderer_bounds if renderer_bounds is not None else DEFAULT_RENDERER_BOUNDS).items()
        }
        self.printed_bounds: Dict[str, Tuple[float, float]] = {
            k: (float(v[0]), float(v[1]))
            for k, v in (printed_bounds if printed_bounds is not None else DEFAULT_PRINTED_BOUNDS).items()
        }
        self.eta: float = float(eta)
        self.ema_beta: float = max(0.0, min(0.99, float(ema_beta)))

        raw_base = base_renderer_weights if base_renderer_weights is not None else DEFAULT_BASE_RENDERER_WEIGHTS
        self.base_renderer_weights: Dict[str, float] = project_box_simplex(
            {k: float(raw_base.get(k, 1.0 / max(1, len(self.renderer_bounds)))) for k in self.renderer_bounds},
            self.renderer_bounds,
            target_sum=1.0,
        )
        self.renderer_weights: Dict[str, float] = dict(self.base_renderer_weights)
        self.printed_weights: Dict[str, float] = self._derive_printed_weights(self.renderer_weights)
        self.hw_sim_prob: float = float(self.renderer_weights.get("hw_sim", 0.45))
        self.micro_v6_weights: Dict[str, float] = {}
        self.var10_weights: Dict[str, float] = {}
        self.step: int = 0

    def _derive_printed_weights(self, full_w: Mapping[str, float]) -> Dict[str, float]:
        raw_p = {k: max(float(full_w.get(k, 1e-6)), 1e-6) for k in self.printed_bounds}
        return project_box_simplex(raw_p, self.printed_bounds, target_sum=1.0)

    def _project_auxiliary_map(
        self,
        raw_map: Mapping[str, float],
        explicit_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> Dict[str, float]:
        if not raw_map:
            return {}
        keys = sorted(str(k) for k in raw_map.keys())
        bounds = (
            {k: (float(explicit_bounds[k][0]), float(explicit_bounds[k][1])) for k in keys if k in explicit_bounds}
            if explicit_bounds
            else _auto_simplex_bounds(keys)
        )
        if not bounds:
            return {}
        # Multiplicative boost around uniform prior using normalized signals
        vals = [max(0.0, float(raw_map.get(k, 0.0))) for k in bounds]
        vmax = max(vals) if vals else 1.0
        scale = 1.0 / vmax if vmax > 1e-12 else 0.0
        tilde = {k: math.exp(self.eta * max(0.0, float(raw_map.get(k, 0.0))) * scale) for k in bounds}
        return project_box_simplex(tilde, bounds, target_sum=1.0)

    def update_from_deficits(
        self,
        deficits: Mapping[str, Any],
        *,
        micro_v6_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        var10_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    ) -> Dict[str, Any]:
        """Compute box-clamped simplex weights from a `deficits.json` dict."""
        # Prefer raw signals if present, else fall back to normalized renderer_weights
        raw_sig = deficits.get("renderer_signals")
        if not isinstance(raw_sig, Mapping) or not raw_sig:
            raw_sig = deficits.get("renderer_weights")
        if not isinstance(raw_sig, Mapping):
            raw_sig = {}

        # Normalize positive signals into [0, 1] so eta has predictable bounded effect
        pos_vals = [max(0.0, float(raw_sig.get(k, 0.0))) for k in self.renderer_bounds]
        max_sig = max(pos_vals) if pos_vals else 0.0
        inv_max = (1.0 / max_sig) if max_sig > 1e-12 else 0.0

        prior = self.renderer_weights if (self.step > 0 and self.ema_beta > 0.0) else self.base_renderer_weights
        tilde_w: Dict[str, float] = {}
        for k in self.renderer_bounds:
            sig_norm = max(0.0, float(raw_sig.get(k, 0.0))) * inv_max
            target_k = self.base_renderer_weights[k] * math.exp(self.eta * sig_norm)
            if self.ema_beta > 0.0 and self.step > 0:
                tilde_w[k] = self.ema_beta * prior[k] + (1.0 - self.ema_beta) * target_k
            else:
                tilde_w[k] = target_k

        self.renderer_weights = project_box_simplex(tilde_w, self.renderer_bounds, target_sum=1.0)
        self.printed_weights = self._derive_printed_weights(self.renderer_weights)
        self.hw_sim_prob = float(self.renderer_weights.get("hw_sim", self.hw_sim_prob))

        mv6_src = deficits.get("micro_v6_signals") or deficits.get("micro_v6_weights") or {}
        if isinstance(mv6_src, Mapping) and mv6_src:
            self.micro_v6_weights = self._project_auxiliary_map(mv6_src, explicit_bounds=micro_v6_bounds)

        v10_src = deficits.get("var10_signals") or deficits.get("var10_weights") or {}
        if isinstance(v10_src, Mapping) and v10_src:
            self.var10_weights = self._project_auxiliary_map(v10_src, explicit_bounds=var10_bounds)

        self.step += 1
        return {
            "step": self.step,
            "using_doremi_projector": USING_DOREMI_PROJECTOR,
            "renderer_weights": dict(self.renderer_weights),
            "printed_weights": dict(self.printed_weights),
            "hw_sim_prob": round(self.hw_sim_prob, 6),
            "micro_v6_weights": dict(self.micro_v6_weights),
            "var10_weights": dict(self.var10_weights),
            "pool_kwargs": self.get_pool_kwargs(),
        }

    def update_from_file(self, deficits_path: Union[str, Path]) -> Dict[str, Any]:
        """Load `deficits.json` from disk and update controller weights."""
        data = json.loads(Path(deficits_path).read_text(encoding="utf-8"))
        return self.update_from_deficits(data)

    def get_pool_kwargs(self) -> Dict[str, Any]:
        """Return kwargs directly consumable by `AsyncJitRenderPool(...)`."""
        return {
            "printed_weights": dict(self.printed_weights),
            "hw_sim_prob": float(self.hw_sim_prob),
            "micro_v6_weights": dict(self.micro_v6_weights),
            "var10_weights": dict(self.var10_weights),
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "eta": self.eta,
            "ema_beta": self.ema_beta,
            "base_renderer_weights": dict(self.base_renderer_weights),
            "renderer_bounds": {k: list(v) for k, v in self.renderer_bounds.items()},
            "printed_bounds": {k: list(v) for k, v in self.printed_bounds.items()},
            "renderer_weights": dict(self.renderer_weights),
            "printed_weights": dict(self.printed_weights),
            "hw_sim_prob": float(self.hw_sim_prob),
            "micro_v6_weights": dict(self.micro_v6_weights),
            "var10_weights": dict(self.var10_weights),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.step = int(state.get("step", 0))
        self.eta = float(state.get("eta", self.eta))
        self.ema_beta = float(state.get("ema_beta", self.ema_beta))
        if isinstance(state.get("renderer_weights"), Mapping):
            self.renderer_weights = project_box_simplex(
                {k: float(v) for k, v in state["renderer_weights"].items()},
                self.renderer_bounds,
                target_sum=1.0,
            )
        if isinstance(state.get("printed_weights"), Mapping):
            self.printed_weights = project_box_simplex(
                {k: float(v) for k, v in state["printed_weights"].items()},
                self.printed_bounds,
                target_sum=1.0,
            )
        self.hw_sim_prob = float(state.get("hw_sim_prob", self.renderer_weights.get("hw_sim", 0.45)))
        if isinstance(state.get("micro_v6_weights"), Mapping):
            self.micro_v6_weights = {str(k): float(v) for k, v in state["micro_v6_weights"].items()}
        if isinstance(state.get("var10_weights"), Mapping):
            self.var10_weights = {str(k): float(v) for k, v in state["var10_weights"].items()}


def deficits_to_jit_weights(
    deficits: Mapping[str, Any],
    **kwargs: Any,
) -> Dict[str, Any]:
    """One-shot functional helper converting a `deficits.json` dict into box-clamped JIT weights."""
    ctrl = DeficitJitController(**kwargs)
    return ctrl.update_from_deficits(deficits)

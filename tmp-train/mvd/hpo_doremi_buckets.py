#!/usr/bin/env python3
"""Outer-Loop DoReMi / EXP3 Bucket-Weight Updater for ``v14_iter30`` (EXP-HPO-02 Track D).

Reads current ``v14_iter30`` 11-bucket sampling weights (from ``train_uni_v2.py``
or a JSON file) together with per-bucket quarantined validation losses
(``val_loss_current`` and optional ``val_loss_ref``), computes a damped
multiplicative-weights update:

    w_i' proportional to w_i * exp(eta * excess_loss_i)

and projects the result onto the exact bounded probability simplex enforcing
``VARIANCE.md v5`` hard safety floors and caps (e.g., ``real_hw_archival >= 0.09``,
``neg_control >= 0.03``, ``max_weight <= 0.30``, ``min_weight >= 0.02``).

Writes ``bucket_weights_next.json`` with per-bucket deltas and an explicit
compliance proof.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRAIN_SCRIPT = SCRIPT_DIR / "train_uni_v2.py"

# Canonical v14_iter30 11-bucket weights (mirrors train_uni_v2.py:5700-5712).
V14_ITER30_WEIGHTS: Dict[str, float] = {
    "legacy_printed": 0.180,
    "non_musescore_engraved": 0.130,
    "orchestral_8plus": 0.060,
    "printed_tails_perc_tab": 0.040,
    "pre_engraved": 0.050,
    "real_hw_archival": 0.090,
    "real_hw_pseudo": 0.040,
    "synth_hw_8plus": 0.060,
    "synth_hw_3plus": 0.240,
    "synth_hw_1_2": 0.080,
    "neg_control": 0.030,
}

DEFAULT_MIN_WEIGHT: float = 0.02
DEFAULT_MAX_WEIGHT: float = 0.30

# VARIANCE.md v5 hard safety floors & caps per bucket.
VARIANCE_V5_BUCKET_BOUNDS: Dict[str, Tuple[float, float]] = {
    "legacy_printed": (0.02, 0.30),
    "non_musescore_engraved": (0.02, 0.30),
    "orchestral_8plus": (0.02, 0.30),
    "printed_tails_perc_tab": (0.02, 0.30),
    "pre_engraved": (0.02, 0.30),
    "real_hw_archival": (0.09, 0.14),
    "real_hw_3plus": (0.06, 0.25),
    "real_hw_1_2": (0.03, 0.10),
    "real_hw_pseudo": (0.02, 0.15),
    "synth_hw_8plus": (0.02, 0.30),
    "synth_hw_3plus": (0.02, 0.30),
    "synth_hw_1_2": (0.02, 0.30),
    "neg_control": (0.03, 0.04),
}


def load_v14_weights_from_train_script(
    train_script: str | Path = DEFAULT_TRAIN_SCRIPT,
    var_name: str = "STRATIFIED_FULLPAGE_WEIGHTS_V14_ITER30",
) -> Dict[str, float]:
    """Safely parse ``STRATIFIED_FULLPAGE_WEIGHTS_V14_ITER30`` from ``train_uni_v2.py`` via AST."""
    path = Path(train_script)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    for node in tree.body:
        target_name: Optional[str] = None
        value_node: Optional[ast.AST] = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            value_node = node.value
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == var_name:
                    target_name = t.id
                    value_node = node.value
                    break
        if target_name == var_name and value_node is not None:
            raw = ast.literal_eval(value_node)
            if not isinstance(raw, dict):
                raise ValueError(f"{var_name} in {path} is not a dict")
            return {str(k): float(v) for k, v in raw.items()}
    raise KeyError(f"{var_name} not found in {path}")


def load_current_weights(
    weights_json: Optional[str | Path] = None,
    train_script: str | Path = DEFAULT_TRAIN_SCRIPT,
) -> Dict[str, float]:
    """Load current bucket weights from a JSON file, else ``train_uni_v2.py``, else canonical fallback."""
    if weights_json is not None:
        payload = json.loads(Path(weights_json).read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "weights" in payload and isinstance(payload["weights"], dict):
            return {str(k): float(v) for k, v in payload["weights"].items()}
        if isinstance(payload, dict):
            return {str(k): float(v) for k, v in payload.items()}
        raise ValueError(f"Invalid weights JSON structure in {weights_json}")
    p = Path(train_script)
    if p.is_file():
        return load_v14_weights_from_train_script(p)
    return dict(V14_ITER30_WEIGHTS)


def resolve_bucket_bounds(
    buckets: Sequence[str],
    *,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    bucket_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    fix_neg_control: bool = False,
) -> Dict[str, Tuple[float, float]]:
    """Build per-bucket ``(floor, cap)`` dictionary enforcing ``VARIANCE.md v5`` invariants."""
    merged: Dict[str, Tuple[float, float]] = {}
    overrides = dict(bucket_bounds or {})
    for b in buckets:
        if b in overrides:
            lo, hi = float(overrides[b][0]), float(overrides[b][1])
        elif b in VARIANCE_V5_BUCKET_BOUNDS:
            lo, hi = VARIANCE_V5_BUCKET_BOUNDS[b]
            lo = max(lo, float(min_weight))
            hi = min(hi, float(max_weight))
        else:
            lo, hi = float(min_weight), float(max_weight)
        if b == "neg_control" and fix_neg_control:
            lo, hi = 0.03, 0.03
        if lo > hi + 1e-12:
            raise ValueError(f"Infeasible bounds for bucket '{b}': floor={lo} > cap={hi}")
        merged[b] = (lo, hi)
    return merged


def project_bounded_simplex(
    raw_weights: Mapping[str, float],
    bounds: Mapping[str, Tuple[float, float]],
    *,
    projection: str = "kl",
    tol: float = 1e-12,
    max_iter: int = 120,
) -> Dict[str, float]:
    """Project positive weights onto the exact bounded simplex ``{w : sum(w)=1, l_i <= w_i <= u_i}``.

    Supports:
      * ``projection="kl"`` (default): exact Bregman/I-projection
        ``w_i(tau) = clip(p_i * exp(-tau), l_i, u_i)``, which preserves exact
        multiplicative ratios among unclamped buckets (canonical DoReMi/EXP3).
      * ``projection="euclidean"``: exact L2 projection
        ``w_i(tau) = clip(p_i - tau, l_i, u_i)``.
    """
    keys = list(raw_weights.keys())
    if not keys:
        raise ValueError("raw_weights must be non-empty")

    lows = [float(bounds[k][0]) for k in keys]
    highs = [float(bounds[k][1]) for k in keys]
    for k, lo, hi in zip(keys, lows, highs):
        if lo < 0.0 or hi > 1.0 + 1e-12 or lo > hi + 1e-12:
            raise ValueError(f"Invalid bounds for '{k}': ({lo}, {hi})")

    sum_lo = sum(lows)
    sum_hi = sum(highs)
    if sum_lo > 1.0 + 1e-9:
        raise ValueError(f"Infeasible simplex bounds: sum(floors)={sum_lo:.6f} > 1.0")
    if sum_hi < 1.0 - 1e-9:
        raise ValueError(f"Infeasible simplex bounds: sum(caps)={sum_hi:.6f} < 1.0")

    if abs(sum_lo - 1.0) <= 1e-12:
        return {k: lo for k, lo in zip(keys, lows)}
    if abs(sum_hi - 1.0) <= 1e-12:
        return {k: hi for k, hi in zip(keys, highs)}

    vals = [float(raw_weights[k]) for k in keys]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("raw_weights contains non-finite value")

    mode = projection.strip().lower()
    if mode == "kl":
        # Ensure strictly positive inputs for log-space multiplicative scaling.
        eps = 1e-30
        log_p = [math.log(max(v, eps)) for v in vals]

        def _eval(tau: float) -> List[float]:
            out: List[float] = []
            for lp, lo, hi in zip(log_p, lows, highs):
                x = lp - tau
                if x < -700.0:
                    w = lo
                elif x > 700.0:
                    w = hi
                else:
                    w = min(hi, max(lo, math.exp(x)))
                out.append(w)
            return out

        # Bracket tau so sum(_eval(tau_lo)) >= 1 >= sum(_eval(tau_hi)).
        tau_lo = min(lp - math.log(max(hi, eps)) for lp, hi in zip(log_p, highs)) - 1.0
        tau_hi = max(lp - math.log(max(lo, eps)) for lp, lo in zip(log_p, lows)) + 1.0
    elif mode == "euclidean":
        def _eval(tau: float) -> List[float]:
            return [min(hi, max(lo, v - tau)) for v, lo, hi in zip(vals, lows, highs)]

        tau_lo = min(v - hi for v, hi in zip(vals, highs)) - 1.0
        tau_hi = max(v - lo for v, lo in zip(vals, lows)) + 1.0
    else:
        raise ValueError(f"Unknown projection '{projection}'. Use 'kl' or 'euclidean'.")

    # Expand brackets defensively if needed.
    while sum(_eval(tau_lo)) < 1.0:
        tau_lo -= 10.0
    while sum(_eval(tau_hi)) > 1.0:
        tau_hi += 10.0

    best_w = _eval(0.5 * (tau_lo + tau_hi))
    for _ in range(int(max_iter)):
        mid = 0.5 * (tau_lo + tau_hi)
        w = _eval(mid)
        s = sum(w)
        best_w = w
        if abs(s - 1.0) <= tol:
            break
        if s > 1.0:
            tau_lo = mid
        else:
            tau_hi = mid

    # Final tiny residual absorption into a slack bucket strictly inside (lo, hi).
    resid = 1.0 - sum(best_w)
    if abs(resid) > 0.0:
        for idx in range(len(best_w)):
            cand = best_w[idx] + resid
            if lows[idx] - 1e-15 <= cand <= highs[idx] + 1e-15:
                best_w[idx] = min(highs[idx], max(lows[idx], cand))
                break

    return {k: float(w) for k, w in zip(keys, best_w)}


def compute_doremi_update(
    current_weights: Mapping[str, float],
    val_loss_current: Mapping[str, float],
    *,
    val_loss_ref: Optional[Mapping[str, float]] = None,
    eta: float = 0.5,
    damping: float = 0.0,
    clip_negative_excess: bool = True,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    bucket_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    fix_neg_control: bool = False,
    projection: str = "kl",
) -> Dict[str, Any]:
    """Compute damped DoReMi/EXP3 bucket-weight update with ``VARIANCE.md v5`` compliance proof."""
    if not current_weights:
        raise ValueError("current_weights must be non-empty")
    if not (0.0 <= float(damping) <= 1.0):
        raise ValueError(f"damping must be in [0, 1], got {damping}")

    buckets = list(current_weights.keys())
    bounds = resolve_bucket_bounds(
        buckets,
        min_weight=min_weight,
        max_weight=max_weight,
        bucket_bounds=bucket_bounds,
        fix_neg_control=fix_neg_control,
    )

    # Normalize starting weights cleanly.
    w_sum = sum(float(current_weights[b]) for b in buckets)
    if w_sum <= 0.0:
        raise ValueError("current_weights sum must be > 0")
    w_prev = {b: float(current_weights[b]) / w_sum for b in buckets}

    # Compute excess loss per bucket.
    present_losses = [float(val_loss_current[b]) for b in buckets if b in val_loss_current]
    mean_loss = (sum(present_losses) / len(present_losses)) if present_losses else 0.0

    excess_loss: Dict[str, float] = {}
    for b in buckets:
        if b not in val_loss_current:
            excess_loss[b] = 0.0
            continue
        cur = float(val_loss_current[b])
        if not math.isfinite(cur):
            raise ValueError(f"Non-finite val_loss_current for bucket '{b}': {cur}")
        if val_loss_ref is not None and b in val_loss_ref:
            ref = float(val_loss_ref[b])
            if not math.isfinite(ref):
                raise ValueError(f"Non-finite val_loss_ref for bucket '{b}': {ref}")
            diff = cur - ref
            excess_loss[b] = max(0.0, diff) if clip_negative_excess else diff
        else:
            excess_loss[b] = cur - mean_loss

    # Numerically stable multiplicative weights update.
    scaled = {b: float(eta) * excess_loss[b] for b in buckets}
    max_s = max(scaled.values()) if scaled else 0.0
    unnorm = {b: w_prev[b] * math.exp(scaled[b] - max_s) for b in buckets}
    u_sum = sum(unnorm.values())
    w_raw = {b: unnorm[b] / u_sum for b in buckets}

    if float(damping) > 0.0:
        alpha = float(damping)
        w_raw = {b: (1.0 - alpha) * w_raw[b] + alpha * w_prev[b] for b in buckets}

    w_next = project_bounded_simplex(w_raw, bounds, projection=projection)

    # Build audit log & compliance proof.
    deltas: Dict[str, Dict[str, Any]] = {}
    checks: List[Dict[str, Any]] = []
    all_floors_ok = True
    all_caps_ok = True
    eps_chk = 1e-9

    for b in buckets:
        lo, hi = bounds[b]
        nw = w_next[b]
        rw = w_raw[b]
        pw = w_prev[b]
        floor_ok = nw >= lo - eps_chk
        cap_ok = nw <= hi + eps_chk
        all_floors_ok = all_floors_ok and floor_ok
        all_caps_ok = all_caps_ok and cap_ok
        if abs(nw - lo) <= 1e-9 and rw < lo - 1e-9:
            clamped = "floor"
        elif abs(nw - hi) <= 1e-9 and rw > hi + 1e-9:
            clamped = "cap"
        else:
            clamped = "none"
        deltas[b] = {
            "old": round(pw, 8),
            "raw_unprojected": round(rw, 8),
            "new": round(nw, 8),
            "delta": round(nw - pw, 8),
            "excess_loss": round(excess_loss[b], 6),
            "floor": lo,
            "cap": hi,
            "clamped": clamped,
        }
        checks.append(
            {
                "bucket": b,
                "weight": nw,
                "floor": lo,
                "cap": hi,
                "floor_ok": floor_ok,
                "cap_ok": cap_ok,
            }
        )

    total_sum = sum(w_next.values())
    simplex_err = abs(total_sum - 1.0)
    simplex_ok = simplex_err <= 1e-9

    return {
        "weights": w_next,
        "previous_weights": w_prev,
        "deltas": deltas,
        "config": {
            "eta": float(eta),
            "damping": float(damping),
            "clip_negative_excess": bool(clip_negative_excess),
            "projection": projection,
            "min_weight": float(min_weight),
            "max_weight": float(max_weight),
            "fix_neg_control": bool(fix_neg_control),
            "used_ref_loss": val_loss_ref is not None,
        },
        "compliance_proof": {
            "sum_weights": total_sum,
            "simplex_err": simplex_err,
            "simplex_ok": simplex_ok,
            "all_floors_satisfied": all_floors_ok,
            "all_caps_satisfied": all_caps_ok,
            "variance_v5_compliant": bool(simplex_ok and all_floors_ok and all_caps_ok),
            "checks": checks,
        },
    }


def write_bucket_weights_next(out_path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write ``bucket_weights_next.json``."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(p)
    return p


def build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="DoReMi / EXP3 outer-loop bucket-weight updater for v14_iter30 (EXP-HPO-02 Track D)."
    )
    ap.add_argument(
        "--weights-json",
        default=None,
        help="Optional current weights JSON (default: read STRATIFIED_FULLPAGE_WEIGHTS_V14_ITER30 from train_uni_v2.py).",
    )
    ap.add_argument(
        "--train-script",
        default=str(DEFAULT_TRAIN_SCRIPT),
        help="Path to train_uni_v2.py when --weights-json is omitted.",
    )
    ap.add_argument(
        "--val-loss-current",
        required=True,
        help="Path to JSON mapping bucket -> current quarantined validation loss.",
    )
    ap.add_argument(
        "--val-loss-ref",
        default=None,
        help="Optional path to JSON mapping bucket -> reference model validation loss.",
    )
    ap.add_argument("--eta", type=float, default=0.5, help="EXP3 / DoReMi multiplicative step size (default: 0.5).")
    ap.add_argument("--damping", type=float, default=0.0, help="Optional linear damping toward previous weights in [0, 1].")
    ap.add_argument(
        "--no-clip-negative-excess",
        action="store_true",
        default=False,
        help="Allow negative excess loss (L_cur - L_ref < 0) to actively down-weight buckets.",
    )
    ap.add_argument("--min-weight", type=float, default=DEFAULT_MIN_WEIGHT)
    ap.add_argument("--max-weight", type=float, default=DEFAULT_MAX_WEIGHT)
    ap.add_argument(
        "--fix-neg-control",
        action="store_true",
        default=False,
        help="Pin neg_control strictly to 0.030.",
    )
    ap.add_argument(
        "--projection",
        default="kl",
        choices=("kl", "euclidean"),
        help="Bounded simplex projection geometry (default: kl).",
    )
    ap.add_argument(
        "--out",
        default="bucket_weights_next.json",
        help="Output JSON path (default: bucket_weights_next.json).",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_cli_parser()
    args = ap.parse_args(argv)

    cur_w = load_current_weights(args.weights_json, train_script=args.train_script)
    val_cur = json.loads(Path(args.val_loss_current).read_text(encoding="utf-8"))
    val_ref = (
        json.loads(Path(args.val_loss_ref).read_text(encoding="utf-8"))
        if args.val_loss_ref
        else None
    )

    result = compute_doremi_update(
        cur_w,
        val_cur,
        val_loss_ref=val_ref,
        eta=float(args.eta),
        damping=float(args.damping),
        clip_negative_excess=not bool(args.no_clip_negative_excess),
        min_weight=float(args.min_weight),
        max_weight=float(args.max_weight),
        fix_neg_control=bool(args.fix_neg_control),
        projection=str(args.projection),
    )
    out_path = write_bucket_weights_next(args.out, result)
    proof = result["compliance_proof"]
    print(
        f"[hpo-doremi] wrote {out_path} sum={proof['sum_weights']:.12f} "
        f"compliant={proof['variance_v5_compliant']}",
        flush=True,
    )
    return 0 if proof["variance_v5_compliant"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

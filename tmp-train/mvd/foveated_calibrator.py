#!/usr/bin/env python3
"""Rescued A2: Lightweight Bar-Failure Calibrator & Batched Foveated Crop Planner.

Strictly NO BD3. Implements:
  1. ``BarFailureCalibrator(hidden_dim=16)`` (5 -> 16 -> 1, 113 params) with:
     - Pure-NumPy / JSON inference mode (zero ``torch`` dependency at JS/CPU runtime),
     - Optional PyTorch ``nn.Module`` export & supervised BCE calibration trainer
       (``fit_bar_failure_calibrator``),
     - Deterministic calibrated logistic fallback when ``weights_path is None``,
     - Strict Literal-Errata Preservation Guard (``should_escalate_bar``) so
       high-confidence literal printed meter anomalies (e.g. 4.5-beat bars) are
       NEVER overwritten.
  2. ``plan_batched_foveated_crops(...)`` grouping suspect bars by system/vertical
     corridor, expanding margins by ``±max(2.5 * std_y, 6.0 * sp_px)`` clamped at
     midpoints between adjacent ``sys_y_centers``, and returning at most
     ``max_crops`` non-redundant ``(y0, x0, y1, x1)`` boxes for one batched pass.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

FEATURE_NAMES: Tuple[str, ...] = (
    "peak_uncert",
    "mean_uncert",
    "norm_meter_err",
    "struct_reg_err",
    "loop_or_low_vkl",
)

# Deterministic calibrated logistic fallback when weights_path is None:
#   z = bias + dot(w, x_5)
# Clean bars (~[0.05, 0.02, 0, 0, 0]) -> p_fail ~ 0.08 (< 0.55)
# Uncertain / meter+uncert / struct / loop bars -> p_fail >= 0.62 (>= 0.55)
DEFAULT_FALLBACK_WEIGHTS: Tuple[float, float, float, float, float] = (
    2.6,
    3.2,
    2.8,
    3.5,
    3.2,
)
DEFAULT_FALLBACK_BIAS: float = -2.6


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _activate_np(z: np.ndarray, activation: str) -> np.ndarray:
    act = str(activation or "tanh").strip().lower()
    if act == "tanh":
        return np.tanh(z)
    if act == "relu":
        return np.maximum(0.0, z)
    raise ValueError(f"Unsupported activation {activation!r}; expected 'tanh' or 'relu'")


def build_bar_feature_vector(
    min_prob: float,
    mean_prob: float,
    norm_meter_err: float = 0.0,
    struct_reg_err: float = 0.0,
    loop_or_low_vkl: float = 0.0,
) -> np.ndarray:
    """Build the canonical 5-dim bar-close feature vector ``x_5``."""
    peak_uncert = float(np.clip(1.0 - float(min_prob), 0.0, 1.0))
    mean_uncert = float(np.clip(1.0 - float(mean_prob), 0.0, 1.0))
    return np.asarray(
        [
            peak_uncert,
            mean_uncert,
            max(0.0, float(norm_meter_err)),
            max(0.0, float(struct_reg_err)),
            max(0.0, float(loop_or_low_vkl)),
        ],
        dtype=np.float32,
    )


def _coerce_x5(x: Any) -> Tuple[np.ndarray, bool]:
    """Coerce scalar-sample ``(5,)`` or batch ``(N, 5)`` input to float64 ndarray."""
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        arr = np.asarray(x.detach().cpu().numpy(), dtype=np.float64)
    else:
        arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] != 5:
            raise ValueError(f"Expected 5 features in x_5, got shape {arr.shape}")
        return arr.reshape(1, 5), True
    if arr.ndim == 2 and arr.shape[1] == 5:
        return arr, False
    raise ValueError(f"Expected shape (5,) or (N, 5), got {arr.shape}")


class BarFailureCalibrator:
    """Compact 5 -> 16 -> 1 (113-param) bar-failure calibrator with zero-torch NumPy inference."""

    in_dim: int = 5
    out_dim: int = 1

    def __init__(
        self,
        hidden_dim: int = 16,
        weights_path: Optional[Union[str, Path]] = None,
        *,
        activation: str = "tanh",
        fallback_weights: Sequence[float] = DEFAULT_FALLBACK_WEIGHTS,
        fallback_bias: float = DEFAULT_FALLBACK_BIAS,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        self.activation = str(activation or "tanh").strip().lower()
        if self.activation not in ("tanh", "relu"):
            raise ValueError(f"Unsupported activation {activation!r}")

        fw = np.asarray(fallback_weights, dtype=np.float64)
        if fw.shape != (self.in_dim,):
            raise ValueError(f"fallback_weights must have shape (5,), got {fw.shape}")
        self.fallback_weights = fw
        self.fallback_bias = float(fallback_bias)

        # Deterministic Xavier-scaled MLP parameters (5 -> hidden_dim -> 1 = 113 params when hidden_dim=16)
        rng = np.random.default_rng(20261217)
        scale1 = math.sqrt(2.0 / (self.in_dim + self.hidden_dim))
        scale2 = math.sqrt(2.0 / (self.hidden_dim + self.out_dim))
        self.w1: np.ndarray = (rng.normal(0.0, scale1, size=(self.hidden_dim, self.in_dim))).astype(np.float32)
        self.b1: np.ndarray = np.zeros((self.hidden_dim,), dtype=np.float32)
        self.w2: np.ndarray = (rng.normal(0.0, scale2, size=(self.out_dim, self.hidden_dim))).astype(np.float32)
        self.b2: np.ndarray = np.zeros((self.out_dim,), dtype=np.float32)

        self.has_learned_weights: bool = False
        self.weights_path: Optional[str] = None

        if weights_path is not None:
            self.load_from_json(weights_path)

    @property
    def num_params(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)

    def set_weights(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        *,
        has_learned_weights: bool = True,
    ) -> None:
        w1_a = np.asarray(w1, dtype=np.float32)
        b1_a = np.asarray(b1, dtype=np.float32)
        w2_a = np.asarray(w2, dtype=np.float32)
        b2_a = np.asarray(b2, dtype=np.float32)
        if w1_a.shape != (self.hidden_dim, self.in_dim):
            raise ValueError(f"w1 shape mismatch: expected {(self.hidden_dim, self.in_dim)}, got {w1_a.shape}")
        if b1_a.shape != (self.hidden_dim,):
            raise ValueError(f"b1 shape mismatch: expected {(self.hidden_dim,)}, got {b1_a.shape}")
        if w2_a.shape != (self.out_dim, self.hidden_dim):
            raise ValueError(f"w2 shape mismatch: expected {(self.out_dim, self.hidden_dim)}, got {w2_a.shape}")
        if b2_a.shape != (self.out_dim,):
            raise ValueError(f"b2 shape mismatch: expected {(self.out_dim,)}, got {b2_a.shape}")
        self.w1 = w1_a.copy()
        self.b1 = b1_a.copy()
        self.w2 = w2_a.copy()
        self.b2 = b2_a.copy()
        self.has_learned_weights = bool(has_learned_weights)

    def predict_logits(self, x: Any) -> Union[float, np.ndarray]:
        """Compute raw failure logit(s) in pure NumPy (zero torch dependency)."""
        arr, is_single = _coerce_x5(x)
        if not self.has_learned_weights:
            logits = arr @ self.fallback_weights + self.fallback_bias
        else:
            h = _activate_np(
                arr @ self.w1.astype(np.float64).T + self.b1.astype(np.float64),
                self.activation,
            )
            logits = (h @ self.w2.astype(np.float64).T + self.b2.astype(np.float64)).reshape(-1)
        if is_single:
            return float(logits[0])
        return logits.astype(np.float32)

    def predict_proba(self, x: Any) -> Union[float, np.ndarray]:
        """Compute bar failure probability ``p_fail in [0, 1]`` in pure NumPy."""
        arr, is_single = _coerce_x5(x)
        logits = self.predict_logits(arr)
        probs = _sigmoid_np(logits)
        if is_single:
            return float(probs[0])
        return probs.astype(np.float32)

    def __call__(self, x: Any) -> Union[float, np.ndarray]:
        return self.predict_proba(x)

    def should_escalate_bar(
        self,
        x_5: Any,
        *,
        min_prob: float,
        mean_prob: float,
        meter_err: float,
        staff_err: float,
        thresh: float = 0.55,
        literal_errata_min_prob: float = 0.90,
        literal_errata_mean_prob: float = 0.96,
    ) -> Dict[str, Any]:
        """Evaluate bar escalation with strict Literal-Errata Preservation Guard."""
        p_fail = float(self.predict_proba(_coerce_x5(x_5)[0])[0])
        preserve_literal = (
            float(meter_err) > 1e-3
            and float(staff_err) == 0.0
            and float(min_prob) >= float(literal_errata_min_prob)
            and float(mean_prob) >= float(literal_errata_mean_prob)
        )
        if preserve_literal:
            return {
                "escalate": False,
                "p_fail": p_fail,
                "preserve_literal_erratum": True,
            }
        return {
            "escalate": bool(p_fail >= float(thresh)),
            "p_fail": p_fail,
            "preserve_literal_erratum": False,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "uniomr.bar_failure_calibrator.v1",
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "out_dim": self.out_dim,
            "num_params": self.num_params,
            "activation": self.activation,
            "has_learned_weights": bool(self.has_learned_weights),
            "feature_names": list(FEATURE_NAMES),
            "fallback_weights": [float(v) for v in self.fallback_weights.tolist()],
            "fallback_bias": float(self.fallback_bias),
            "weights": {
                "w1": [[float(c) for c in row] for row in self.w1.tolist()],
                "b1": [float(v) for v in self.b1.tolist()],
                "w2": [[float(c) for c in row] for row in self.w2.tolist()],
                "b2": [float(v) for v in self.b2.tolist()],
            },
        }

    def save_json(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(out_path)
        self.weights_path = str(out_path)
        return out_path

    def load_from_json(self, path: Union[str, Path]) -> "BarFailureCalibrator":
        p = Path(path)
        payload = json.loads(p.read_text(encoding="utf-8"))
        if int(payload.get("in_dim", self.in_dim)) != self.in_dim:
            raise ValueError(f"Incompatible in_dim {payload.get('in_dim')} != {self.in_dim}")
        if int(payload.get("out_dim", self.out_dim)) != self.out_dim:
            raise ValueError(f"Incompatible out_dim {payload.get('out_dim')} != {self.out_dim}")
        h_dim = int(payload.get("hidden_dim", self.hidden_dim))
        self.hidden_dim = h_dim
        self.activation = str(payload.get("activation", self.activation)).strip().lower()
        if "fallback_weights" in payload:
            self.fallback_weights = np.asarray(payload["fallback_weights"], dtype=np.float64)
        if "fallback_bias" in payload:
            self.fallback_bias = float(payload["fallback_bias"])
        w = payload["weights"]
        self.set_weights(
            w1=np.asarray(w["w1"], dtype=np.float32),
            b1=np.asarray(w["b1"], dtype=np.float32),
            w2=np.asarray(w["w2"], dtype=np.float32),
            b2=np.asarray(w["b2"], dtype=np.float32),
            has_learned_weights=bool(payload.get("has_learned_weights", True)),
        )
        self.weights_path = str(p)
        return self

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "BarFailureCalibrator":
        p = Path(path)
        payload = json.loads(p.read_text(encoding="utf-8"))
        h_dim = int(payload.get("hidden_dim", 16))
        inst = cls(hidden_dim=h_dim, weights_path=None)
        return inst.load_from_json(p)

    def to_torch(self) -> Any:
        """Build a matching PyTorch ``nn.Module`` (5 -> hidden_dim -> 1, 113 params)."""
        import torch
        import torch.nn as nn

        act_mod: nn.Module = nn.Tanh() if self.activation == "tanh" else nn.ReLU()
        fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        fc2 = nn.Linear(self.hidden_dim, self.out_dim)
        with torch.no_grad():
            fc1.weight.copy_(torch.from_numpy(self.w1.copy()))
            fc1.bias.copy_(torch.from_numpy(self.b1.copy()))
            fc2.weight.copy_(torch.from_numpy(self.w2.copy()))
            fc2.bias.copy_(torch.from_numpy(self.b2.copy()))
        return nn.Sequential(fc1, act_mod, fc2)


_DEFAULT_CALIBRATOR = BarFailureCalibrator(hidden_dim=16, weights_path=None)


def should_escalate_bar(
    x_5: Any,
    *,
    min_prob: float,
    mean_prob: float,
    meter_err: float,
    staff_err: float,
    thresh: float = 0.55,
    literal_errata_min_prob: float = 0.90,
    literal_errata_mean_prob: float = 0.96,
    calibrator: Optional[BarFailureCalibrator] = None,
) -> Dict[str, Any]:
    """Module-level helper delegating to ``calibrator`` or the deterministic fallback."""
    cal = calibrator if calibrator is not None else _DEFAULT_CALIBRATOR
    return cal.should_escalate_bar(
        x_5,
        min_prob=min_prob,
        mean_prob=mean_prob,
        meter_err=meter_err,
        staff_err=staff_err,
        thresh=thresh,
        literal_errata_min_prob=literal_errata_min_prob,
        literal_errata_mean_prob=literal_errata_mean_prob,
    )


def fit_bar_failure_calibrator(
    X: Any,
    y: Any,
    epochs: int = 200,
    *,
    hidden_dim: int = 16,
    lr: float = 0.05,
    weight_decay: float = 1e-4,
    seed: int = 42,
    activation: str = "tanh",
) -> BarFailureCalibrator:
    """Train a supervised BCE ``BarFailureCalibrator`` (5 -> hidden_dim -> 1) on CPU."""
    import torch
    import torch.nn as nn

    x_np, _ = _coerce_x5(X)
    y_np = np.asarray(y, dtype=np.float32).reshape(-1)
    if x_np.shape[0] != y_np.shape[0]:
        raise ValueError(f"X rows ({x_np.shape[0]}) != y len ({y_np.shape[0]})")
    if x_np.shape[0] == 0:
        raise ValueError("Cannot fit BarFailureCalibrator on empty dataset")

    torch.manual_seed(int(seed))
    cal = BarFailureCalibrator(hidden_dim=hidden_dim, weights_path=None, activation=activation)
    net = cal.to_torch()

    x_t = torch.from_numpy(x_np.astype(np.float32))
    y_t = torch.from_numpy(y_np.reshape(-1, 1))

    opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    loss_fn = nn.BCEWithLogitsLoss()

    net.train()
    for _ in range(max(1, int(epochs))):
        opt.zero_grad(set_to_none=True)
        logits = net(x_t)
        loss = loss_fn(logits, y_t)
        loss.backward()
        opt.step()

    net.eval()
    fc1: nn.Linear = net[0]  # type: ignore[assignment]
    fc2: nn.Linear = net[2]  # type: ignore[assignment]
    with torch.no_grad():
        cal.set_weights(
            w1=fc1.weight.detach().cpu().numpy(),
            b1=fc1.bias.detach().cpu().numpy(),
            w2=fc2.weight.detach().cpu().numpy(),
            b2=fc2.bias.detach().cpu().numpy(),
            has_learned_weights=True,
        )
    return cal


@dataclass(frozen=True)
class _ParsedSuspectBar:
    y0: float
    x0: float
    y1: float
    x1: float
    system_idx: Optional[int]
    score: float

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)


def _parse_suspect_bar(
    item: Any,
    page_h: int,
    page_w: int,
    sp_px: float,
) -> _ParsedSuspectBar:
    sys_idx: Optional[int] = None
    score = 1.0
    if isinstance(item, Mapping):
        if all(k in item for k in ("y0", "x0", "y1", "x1")):
            y0, x0, y1, x1 = float(item["y0"]), float(item["x0"]), float(item["y1"]), float(item["x1"])
        elif "bbox_yx" in item or "bbox" in item:
            box = item.get("bbox_yx", item.get("bbox"))
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                raise ValueError(f"Expected 4-element bbox, got {box!r}")
            y0, x0, y1, x1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        elif "y_center" in item or "cy" in item:
            cy = float(item.get("y_center", item.get("cy")))
            half_h = 2.0 * sp_px
            y0, y1 = cy - half_h, cy + half_h
            x0 = float(item.get("x0", 0.0))
            x1 = float(item.get("x1", float(page_w)))
        else:
            raise ValueError(f"Unsupported suspect bar mapping keys: {sorted(item.keys())}")
        raw_sys = item.get("system_idx", item.get("sys_idx"))
        if raw_sys is not None:
            sys_idx = int(raw_sys)
        raw_sc = item.get("p_fail", item.get("score", item.get("priority", 1.0)))
        if raw_sc is not None:
            score = float(raw_sc)
    elif isinstance(item, (list, tuple)) and len(item) == 4:
        y0, x0, y1, x1 = float(item[0]), float(item[1]), float(item[2]), float(item[3])
    else:
        raise ValueError(f"Unsupported suspect bar entry: {item!r}")

    if y1 < y0:
        y0, y1 = y1, y0
    if x1 < x0:
        x0, x1 = x1, x0
    y0 = max(0.0, min(float(page_h), y0))
    y1 = max(0.0, min(float(page_h), y1))
    x0 = max(0.0, min(float(page_w), x0))
    x1 = max(0.0, min(float(page_w), x1))
    return _ParsedSuspectBar(y0=y0, x0=x0, y1=y1, x1=x1, system_idx=sys_idx, score=score)


def _box_intersection_area(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> int:
    iy0 = max(a[0], b[0])
    ix0 = max(a[1], b[1])
    iy1 = min(a[2], b[2])
    ix1 = min(a[3], b[3])
    if iy1 <= iy0 or ix1 <= ix0:
        return 0
    return (iy1 - iy0) * (ix1 - ix0)


def _box_area(b: Tuple[int, int, int, int]) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def plan_batched_foveated_crops(
    suspect_bars: Sequence[Any],
    *,
    page_h: int,
    page_w: int,
    sys_y_centers: Optional[Sequence[float]] = None,
    sp_px: float = 12.0,
    max_crops: int = 4,
) -> List[Tuple[int, int, int, int]]:
    """Group suspect bars by system/corridor and return <= ``max_crops`` native boxes.

    Crop vertical margins expand by ``±max(2.5 * std_y, 6.0 * sp_px)`` and are
    clamped at midpoints between adjacent ``sys_y_centers`` so adjacent systems do
    not bleed into each other. Returns non-redundant ``(y0, x0, y1, x1)`` integer
    pixel boxes suitable for a single batched ONNX/PyTorch foveated pass.
    """
    ph = int(page_h)
    pw = int(page_w)
    if not suspect_bars or int(max_crops) <= 0 or ph <= 0 or pw <= 0:
        return []

    sp = max(1.0, float(sp_px))
    parsed = [_parse_suspect_bar(b, ph, pw, sp) for b in suspect_bars]

    corridors: List[Tuple[float, float, List[_ParsedSuspectBar]]] = []
    if sys_y_centers is not None and len(sys_y_centers) > 0:
        centers = sorted(float(c) for c in sys_y_centers)
        n_sys = len(centers)
        by_sys: Dict[int, List[_ParsedSuspectBar]] = {}
        for bar in parsed:
            if bar.system_idx is not None and 0 <= bar.system_idx < n_sys:
                k = bar.system_idx
            else:
                k = min(range(n_sys), key=lambda idx: abs(bar.cy - centers[idx]))
            by_sys.setdefault(k, []).append(bar)
        for k in sorted(by_sys.keys()):
            lo = 0.0 if k == 0 else 0.5 * (centers[k - 1] + centers[k])
            hi = float(ph) if k == n_sys - 1 else 0.5 * (centers[k] + centers[k + 1])
            corridors.append((lo, hi, by_sys[k]))
    elif all(b.system_idx is not None for b in parsed):
        by_sys_id: Dict[int, List[_ParsedSuspectBar]] = {}
        for bar in parsed:
            by_sys_id.setdefault(int(bar.system_idx or 0), []).append(bar)
        for k in sorted(by_sys_id.keys()):
            corridors.append((0.0, float(ph), by_sys_id[k]))
    else:
        ordered = sorted(parsed, key=lambda b: (b.cy, b.x0))
        groups: List[List[_ParsedSuspectBar]] = []
        for bar in ordered:
            if not groups:
                groups.append([bar])
                continue
            cur = groups[-1]
            cur_y1 = max(b.y1 for b in cur)
            cur_cy = sum(b.cy for b in cur) / len(cur)
            if (bar.y0 - cur_y1) <= 4.0 * sp or abs(bar.cy - cur_cy) <= 5.0 * sp:
                cur.append(bar)
            else:
                groups.append([bar])
        for grp in groups:
            corridors.append((0.0, float(ph), grp))

    # Build expanded boxes per corridor
    # Entry: (box, max_score, sum_score, n_bars, bound_lo, bound_hi)
    candidates: List[Tuple[Tuple[int, int, int, int], float, float, int, int, int]] = []
    pad_x = max(4.0 * sp, 0.03 * float(pw))
    for bound_lo, bound_hi, grp in corridors:
        y_samples = [y for b in grp for y in (b.y0, b.y1)]
        std_y = float(np.std(np.asarray(y_samples, dtype=np.float64))) if y_samples else 0.0
        margin_y = max(2.5 * std_y, 6.0 * sp)

        lo_i = max(0, min(ph - 1, int(math.floor(bound_lo))))
        hi_i = max(lo_i + 1, min(ph, int(math.ceil(bound_hi))))

        raw_y0 = int(math.floor(min(b.y0 for b in grp) - margin_y))
        raw_y1 = int(math.ceil(max(b.y1 for b in grp) + margin_y))
        y0 = max(lo_i, raw_y0)
        y1 = min(hi_i, raw_y1)
        if y1 <= y0:
            y0 = max(lo_i, min(hi_i - 1, y0))
            y1 = min(hi_i, y0 + 1)

        x0 = max(0, int(math.floor(min(b.x0 for b in grp) - pad_x)))
        x1 = min(pw, int(math.ceil(max(b.x1 for b in grp) + pad_x)))
        if x1 <= x0:
            x0 = max(0, min(pw - 1, x0))
            x1 = min(pw, x0 + 1)

        box = (int(y0), int(x0), int(y1), int(x1))
        max_sc = max(b.score for b in grp)
        sum_sc = sum(b.score for b in grp)
        candidates.append((box, max_sc, sum_sc, len(grp), lo_i, hi_i))

    # Deduplicate/merge redundant heavily-overlapping boxes (same corridor bounds)
    merged: List[Tuple[Tuple[int, int, int, int], float, float, int, int, int]] = []
    for cand in sorted(candidates, key=lambda c: (-c[1], -c[2], c[0][0], c[0][1])):
        c_box, c_max, c_sum, c_n, c_lo, c_hi = cand
        c_area = max(1, _box_area(c_box))
        merged_idx: Optional[int] = None
        for idx, ex in enumerate(merged):
            e_box, _, _, _, e_lo, e_hi = ex
            # Never merge across distinct clamped system corridors
            if (c_lo, c_hi) != (e_lo, e_hi) and sys_y_centers is not None and len(sys_y_centers) > 0:
                continue
            inter = _box_intersection_area(c_box, e_box)
            if inter <= 0:
                continue
            min_area = max(1, min(c_area, _box_area(e_box)))
            if (inter / float(min_area)) >= 0.80:
                merged_idx = idx
                break
        if merged_idx is None:
            merged.append(cand)
        else:
            e_box, e_max, e_sum, e_n, e_lo, e_hi = merged[merged_idx]
            u_box = (
                max(min(c_lo, e_lo), min(c_box[0], e_box[0])),
                min(c_box[1], e_box[1]),
                min(max(c_hi, e_hi), max(c_box[2], e_box[2])),
                max(c_box[3], e_box[3]),
            )
            merged[merged_idx] = (
                u_box,
                max(c_max, e_max),
                c_sum + e_sum,
                c_n + e_n,
                min(c_lo, e_lo),
                max(c_hi, e_hi),
            )

    # Cap to max_crops by priority, then sort in reading order
    merged.sort(key=lambda c: (-c[1], -c[2], -c[3], c[0][0], c[0][1]))
    top = merged[: int(max_crops)]
    return sorted((c[0] for c in top), key=lambda b: (b[0], b[1], b[2], b[3]))


__all__ = [
    "BarFailureCalibrator",
    "DEFAULT_FALLBACK_BIAS",
    "DEFAULT_FALLBACK_WEIGHTS",
    "FEATURE_NAMES",
    "build_bar_feature_vector",
    "fit_bar_failure_calibrator",
    "plan_batched_foveated_crops",
    "should_escalate_bar",
]

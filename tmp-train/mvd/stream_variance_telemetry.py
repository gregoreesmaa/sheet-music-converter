"""G10 Live Stream Variance Telemetry for UniOMR training (VARIANCE.md v6.3).

Lightweight, thread-safe, <0.1 ms/sample ring + JSONL telemetry writer that
tracks post-sampler stream variance, JIT fallback rate, effective photo rate
(`p_eff`), per-epoch repeat counts, and per-knob normalized Shannon entropy
(`H_norm`) across `micro_v6` categorical knobs for dead-knob detection.
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
from collections import Counter, deque
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Tuple, Union

# Canonical G10 [P0-Stream CI] thresholds from VARIANCE.md v6.3
DEFAULT_SAMPLE_RATE = 0.10
DEFAULT_WINDOW_SIZE = 20_000
DEFAULT_MIN_SAMPLES = 5_000
DEFAULT_ENTROPY_THRESHOLD = 0.25
DEFAULT_JIT_FALLBACK_MAX = 0.15
DEFAULT_P_EFF_MIN = 0.55
DEFAULT_P_EFF_MAX = 0.68
DEFAULT_REPEAT_CAP = 4

# Non-knob provenance metadata keys inside `micro_v6` dicts.
NON_KNOB_META_KEYS = frozenset(
    {
        "schema",
        "gt_invariance_ok",
        "hide_empty_staves",
    }
)

# Capture profile names considered clean (non-photo / non-degraded).
_CLEAN_CAPTURE_PROFILES = frozenset(
    {
        "",
        "clean",
        "none",
        "identity",
        "raw",
        "clean_anchor",
        "clean_for_degrade",
    }
)


def _infer_is_photo(
    capture_profile: Optional[str],
    var10: Optional[Mapping[str, Any]],
    is_photo: Optional[bool],
) -> bool:
    if is_photo is not None:
        return bool(is_photo)
    if capture_profile is not None:
        prof = str(capture_profile).strip().lower()
        if prof in _CLEAN_CAPTURE_PROFILES:
            if prof == "" and isinstance(var10, Mapping):
                cap = str(var10.get("capture", "")).strip().lower()
                return cap not in _CLEAN_CAPTURE_PROFILES
            return False
        return True
    if isinstance(var10, Mapping):
        cap = str(var10.get("capture", "")).strip().lower()
        return cap not in _CLEAN_CAPTURE_PROFILES
    return False


def _extract_categorical_knobs(
    micro_v6: Optional[Mapping[str, Any]],
) -> List[Tuple[str, str]]:
    """Extract (knob_name, canonical_value) pairs from a `micro_v6` dict."""
    if not isinstance(micro_v6, Mapping):
        return []
    out: List[Tuple[str, str]] = []
    for k, v in micro_v6.items():
        if k in NON_KNOB_META_KEYS or v is None:
            continue
        if isinstance(v, bool):
            out.append((str(k), "true" if v else "false"))
        elif isinstance(v, (str, int)):
            out.append((str(k), str(v)))
        # Skip floats (continuous), lists, and nested dicts.
    return out


def compute_normalized_entropy(
    counts: Mapping[str, int],
    expected_variants: Optional[Union[int, Iterable[str]]] = None,
) -> Tuple[float, float, int]:
    """Compute `(H_norm, min_variant_rate, total)` for a categorical knob.

    Returns:
        H_norm: Shannon entropy normalized by `ln(K)` in `[0.0, 1.0]`.
            If `K <= 1` (constant / single-variant knob), returns `0.0`.
        min_variant_rate: Minimum variant frequency in `[0.0, 1.0]`.
            Returns `0.0` if any expected variant has count 0, or if
            `expected_variants` is an int `K` with `len(nonzero) < K`,
            or if `total == 0`.
        total: Total observations for this knob.
    """
    nonzero = {k: int(c) for k, c in counts.items() if c > 0}
    total = sum(nonzero.values())
    if total <= 0:
        return 0.0, 0.0, 0

    expected_set: Optional[set[str]] = None
    expected_k: Optional[int] = None
    if isinstance(expected_variants, int):
        expected_k = max(1, int(expected_variants))
    elif expected_variants is not None:
        expected_set = {str(x) for x in expected_variants}
        expected_k = max(1, len(expected_set))

    if expected_set is not None:
        # Check if any expected variant was never observed.
        missing = any(nonzero.get(v, 0) == 0 for v in expected_set)
        k_eff = max(len(expected_set), len(nonzero))
        min_rate = 0.0 if missing else (min(nonzero.values()) / total)
    elif expected_k is not None:
        k_eff = max(expected_k, len(nonzero))
        min_rate = 0.0 if len(nonzero) < expected_k else (min(nonzero.values()) / total)
    else:
        k_eff = len(nonzero)
        min_rate = min(nonzero.values()) / total

    if k_eff <= 1:
        return 0.0, min_rate, total

    inv_total = 1.0 / total
    entropy = 0.0
    for c in nonzero.values():
        p = c * inv_total
        entropy -= p * math.log(p)

    h_norm = entropy / math.log(k_eff)
    # Clamp tiny floating-point overshoot.
    if h_norm < 0.0:
        h_norm = 0.0
    elif h_norm > 1.0:
        h_norm = 1.0
    return h_norm, min_rate, total


class StreamVarianceTelemetry:
    """Thread-safe, <0.1 ms/sample G10 stream variance telemetry tracker & writer."""

    def __init__(
        self,
        out_path: Optional[Union[str, os.PathLike[str]]] = None,
        sample_rate: float = DEFAULT_SAMPLE_RATE,
        *,
        window_size: int = DEFAULT_WINDOW_SIZE,
        min_samples: int = DEFAULT_MIN_SAMPLES,
        entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
        jit_fallback_max: float = DEFAULT_JIT_FALLBACK_MAX,
        p_eff_bounds: Tuple[float, float] = (DEFAULT_P_EFF_MIN, DEFAULT_P_EFF_MAX),
        repeat_cap: int = DEFAULT_REPEAT_CAP,
        expected_variants: Optional[Mapping[str, Union[int, Iterable[str]]]] = None,
        deterministic: bool = True,
        seed: int = 0,
        flush_every: int = 256,
        append: bool = False,
    ) -> None:
        if not (0.0 <= sample_rate <= 1.0):
            raise ValueError(f"sample_rate must be in [0.0, 1.0], got {sample_rate}")
        if window_size <= 0:
            raise ValueError(f"window_size must be > 0, got {window_size}")

        self.out_path: Optional[Path] = Path(out_path) if out_path is not None else None
        self.sample_rate = float(sample_rate)
        self.window_size = int(window_size)
        self.min_samples = int(min_samples)
        self.entropy_threshold = float(entropy_threshold)
        self.jit_fallback_max = float(jit_fallback_max)
        self.p_eff_min = float(p_eff_bounds[0])
        self.p_eff_max = float(p_eff_bounds[1])
        self.repeat_cap = int(repeat_cap)
        self.expected_variants: Dict[str, Union[int, Tuple[str, ...]]] = {}
        if expected_variants:
            for k, v in expected_variants.items():
                if isinstance(v, int):
                    self.expected_variants[str(k)] = int(v)
                else:
                    self.expected_variants[str(k)] = tuple(str(x) for x in v)

        self._deterministic = bool(deterministic)
        self._rng = random.Random(seed)
        self._emit_credit = 0.0
        self._flush_every = max(1, int(flush_every))
        self._unflushed = 0

        self._lock = threading.Lock()
        self._total_samples = 0
        self._emitted_samples = 0

        # Rolling ring buffer storing compact tuples:
        # (jit_fallback: bool, is_photo: bool, knobs: Tuple[Tuple[str, str], ...])
        self._ring: Deque[Tuple[bool, bool, Tuple[Tuple[str, str], ...]]] = deque()
        self._win_jit_fallbacks = 0
        self._win_photos = 0
        self._knob_counts: Dict[str, Counter[str]] = {}
        self._knob_totals: Dict[str, int] = {}

        # Per-epoch repeat tracking by sample_uid.
        self._uid_counts: Counter[str] = Counter()
        self._max_repeat_count = 0
        self._repeat_cap_violations = 0

        # Open buffered JSONL file handle if requested.
        self._fh = None
        if self.out_path is not None:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if append else "w"
            self._fh = self.out_path.open(mode, encoding="utf-8", buffering=65536)

    def __enter__(self) -> "StreamVarianceTelemetry":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _should_emit_locked(self) -> bool:
        if self.sample_rate <= 0.0:
            return False
        if self.sample_rate >= 1.0:
            return True
        if self._deterministic:
            self._emit_credit += self.sample_rate
            if self._emit_credit >= 1.0 - 1e-12:
                self._emit_credit -= 1.0
                return True
            return False
        return self._rng.random() < self.sample_rate

    def record(
        self,
        *,
        step: int = 0,
        source: str = "",
        renderer: str = "",
        jit_fallback: bool = False,
        var10: Optional[Mapping[str, Any]] = None,
        micro_v6: Optional[Mapping[str, Any]] = None,
        capture_profile: Optional[str] = "clean",
        jpeg_q: Optional[int] = None,
        staff_space_px: Optional[float] = None,
        sample_uid: str = "",
        is_photo: Optional[bool] = None,
    ) -> bool:
        """Record a single training stream sample.

        Returns True if this sample was emitted to the JSONL file.
        """
        fb = bool(jit_fallback)
        photo = _infer_is_photo(capture_profile, var10, is_photo)
        knobs = tuple(_extract_categorical_knobs(micro_v6))
        uid = str(sample_uid) if sample_uid is not None else ""

        with self._lock:
            self._total_samples += 1

            # Evict oldest entry from rolling window if full.
            if len(self._ring) >= self.window_size:
                old_fb, old_photo, old_knobs = self._ring.popleft()
                if old_fb:
                    self._win_jit_fallbacks -= 1
                if old_photo:
                    self._win_photos -= 1
                for k, v in old_knobs:
                    ctr = self._knob_counts.get(k)
                    if ctr is not None:
                        new_c = ctr[v] - 1
                        if new_c <= 0:
                            del ctr[v]
                        else:
                            ctr[v] = new_c
                        new_tot = self._knob_totals[k] - 1
                        if new_tot <= 0:
                            del self._knob_totals[k]
                            del self._knob_counts[k]
                        else:
                            self._knob_totals[k] = new_tot

            # Insert new entry into rolling window.
            self._ring.append((fb, photo, knobs))
            if fb:
                self._win_jit_fallbacks += 1
            if photo:
                self._win_photos += 1
            for k, v in knobs:
                ctr = self._knob_counts.get(k)
                if ctr is None:
                    ctr = Counter()
                    self._knob_counts[k] = ctr
                    self._knob_totals[k] = 0
                ctr[v] += 1
                self._knob_totals[k] += 1

            # Update per-epoch repeat counts.
            if uid:
                new_cnt = self._uid_counts[uid] + 1
                self._uid_counts[uid] = new_cnt
                if new_cnt > self._max_repeat_count:
                    self._max_repeat_count = new_cnt
                if new_cnt == self.repeat_cap + 1:
                    self._repeat_cap_violations += 1

            # Conditionally emit JSONL record at `sample_rate`.
            emitted = False
            if self._fh is not None and self._should_emit_locked():
                row = {
                    "step": int(step),
                    "source": str(source),
                    "renderer": str(renderer),
                    "jit_fallback": fb,
                    "var10": dict(var10) if isinstance(var10, Mapping) else var10,
                    "micro_v6": dict(micro_v6) if isinstance(micro_v6, Mapping) else micro_v6,
                    "capture_profile": capture_profile,
                    "jpeg_q": jpeg_q,
                    "staff_space_px": staff_space_px,
                    "sample_uid": uid,
                }
                self._fh.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False))
                self._fh.write("\n")
                self._emitted_samples += 1
                self._unflushed += 1
                if self._unflushed >= self._flush_every:
                    self._fh.flush()
                    self._unflushed = 0
                emitted = True

            return emitted

    def record_dict(self, event: Mapping[str, Any]) -> bool:
        """Record an event from a mapping containing canonical G10 telemetry fields."""
        return self.record(
            step=event.get("step", 0),
            source=event.get("source", ""),
            renderer=event.get("renderer", ""),
            jit_fallback=event.get("jit_fallback", False),
            var10=event.get("var10"),
            micro_v6=event.get("micro_v6"),
            capture_profile=event.get("capture_profile", "clean"),
            jpeg_q=event.get("jpeg_q"),
            staff_space_px=event.get("staff_space_px"),
            sample_uid=event.get("sample_uid", ""),
            is_photo=event.get("is_photo"),
        )

    def reset_epoch(self) -> None:
        """Reset per-epoch repeat counters while keeping rolling stream stats."""
        with self._lock:
            self._uid_counts.clear()
            self._max_repeat_count = 0
            self._repeat_cap_violations = 0

    def summary(self) -> Dict[str, Any]:
        """Compute live rolling G10 summary and dead-knob diagnostics."""
        with self._lock:
            win_n = len(self._ring)
            jit_fallback_rate = (self._win_jit_fallbacks / win_n) if win_n > 0 else 0.0
            p_eff = (self._win_photos / win_n) if win_n > 0 else 0.0

            knob_entropy: Dict[str, float] = {}
            knob_min_variant_rate: Dict[str, float] = {}
            knob_sample_counts: Dict[str, int] = {}
            dead_knobs: List[str] = []

            for k in sorted(self._knob_counts.keys()):
                exp = self.expected_variants.get(k)
                h_norm, min_rate, tot = compute_normalized_entropy(self._knob_counts[k], exp)
                knob_entropy[k] = round(h_norm, 6)
                knob_min_variant_rate[k] = round(min_rate, 6)
                knob_sample_counts[k] = tot
                if tot >= self.min_samples and (
                    min_rate == 0.0 or h_norm < self.entropy_threshold
                ):
                    dead_knobs.append(k)

            jit_ok = jit_fallback_rate <= self.jit_fallback_max
            p_eff_ok = self.p_eff_min <= p_eff <= self.p_eff_max
            repeat_ok = self._max_repeat_count <= self.repeat_cap
            dead_ok = len(dead_knobs) == 0

            return {
                "total_samples": self._total_samples,
                "emitted_samples": self._emitted_samples,
                "window_samples": win_n,
                "sample_rate": self.sample_rate,
                "jit_fallback_rate": round(jit_fallback_rate, 6),
                "p_eff": round(p_eff, 6),
                "max_repeat_count": self._max_repeat_count,
                "unique_sample_uids": len(self._uid_counts),
                "repeat_cap_violations": self._repeat_cap_violations,
                "knob_entropy": knob_entropy,
                "knob_min_variant_rate": knob_min_variant_rate,
                "knob_sample_counts": knob_sample_counts,
                "dead_knobs": dead_knobs,
                "gates": {
                    "jit_fallback_ok": jit_ok,
                    "p_eff_ok": p_eff_ok,
                    "repeat_cap_ok": repeat_ok,
                    "dead_knobs_ok": dead_ok,
                    "g10_pass": bool(jit_ok and p_eff_ok and repeat_ok and dead_ok),
                },
            }

    def flush(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.flush()
                self._unflushed = 0

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.flush()
                finally:
                    self._fh.close()
                    self._fh = None
                    self._unflushed = 0


def audit_stream_telemetry_jsonl(
    path: Union[str, os.PathLike[str]],
    *,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    expected_variants: Optional[Mapping[str, Union[int, Iterable[str]]]] = None,
    window_size: int = 100_000,
) -> Dict[str, Any]:
    """Replay a `stream_telemetry.jsonl` file and return its G10 summary."""
    telem = StreamVarianceTelemetry(
        out_path=None,
        sample_rate=0.0,
        window_size=window_size,
        min_samples=min_samples,
        entropy_threshold=entropy_threshold,
        expected_variants=expected_variants,
    )
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            telem.record_dict(json.loads(s))
    return telem.summary()

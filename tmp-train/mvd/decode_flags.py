"""Per-page decode-honesty flags & opt-in active decode guards (D1-04).

Pure functions/dataclasses, no torch: unit-testable on CPU with synthetic outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

REST_BAR = "bar-rest"
REST_TOKENS = frozenset({"bar-rest", "rest"})
PITCH_STEPS = frozenset({"C", "D", "E", "F", "G", "A", "B"})
# Output with fewer than this fraction of the expected-structure token count
# is treated as truncated even if an EOS was emitted (premature stop).
SHORT_FRAC_DEFAULT = 0.5


@dataclass(frozen=True)
class DecodeGuardConfig:
    """Opt-in decode-time guard configuration (all defaults OFF for bit-identical parity).

    * ``suppress_early_eos``: penalize ``<eos>`` when expected system count exceeds
      emitted systems by >= ``eos_min_sys_gap`` AND emitted tokens are below
      ``round(expected_sys_count) * eos_min_tokens_per_sys``.
    * ``all_rest_gate``: penalize ``bar-rest`` / ``rest`` in systems that have
      emitted >= ``all_rest_max_bars`` rest events with zero pitched notes, and
      drop pure all-rest hallucinated systems post-decode.
    """

    suppress_early_eos: bool = False
    eos_penalty: float = 8.0
    eos_min_sys_gap: int = 2
    eos_min_tokens_per_sys: int = 28
    all_rest_gate: bool = False
    all_rest_max_bars: int = 3
    all_rest_penalty: float = 10.0
    all_rest_filter_min_bars: int = 2

    @property
    def active(self) -> bool:
        return bool(self.suppress_early_eos or self.all_rest_gate)


class DecodeGuardState:
    """Per-item stateful tracker for active early-EOS and all-rest decode guards."""

    def __init__(
        self,
        cfg: DecodeGuardConfig,
        expected_sys_count: Optional[float] = None,
    ) -> None:
        self.cfg = cfg
        self.expected_sys_count: Optional[float] = (
            float(expected_sys_count) if expected_sys_count is not None else None
        )
        self.n_sys_sep: int = 0
        self.n_tokens: int = 0
        self.sys_has_note: bool = False
        self.sys_rest_bars: int = 0
        self.early_eos_suppressions: int = 0
        self.all_rest_suppressions: int = 0

    def copy(self) -> "DecodeGuardState":
        clone = DecodeGuardState(self.cfg, expected_sys_count=self.expected_sys_count)
        clone.n_sys_sep = self.n_sys_sep
        clone.n_tokens = self.n_tokens
        clone.sys_has_note = self.sys_has_note
        clone.sys_rest_bars = self.sys_rest_bars
        clone.early_eos_suppressions = self.early_eos_suppressions
        clone.all_rest_suppressions = self.all_rest_suppressions
        return clone

    @property
    def emitted_systems(self) -> int:
        return (1 + self.n_sys_sep) if self.n_tokens > 0 else 0

    def min_token_floor(self) -> int:
        if self.expected_sys_count is None or self.expected_sys_count <= 0.0:
            return 0
        return max(1, int(round(self.expected_sys_count))) * max(
            1, int(self.cfg.eos_min_tokens_per_sys)
        )

    def should_suppress_eos(self) -> bool:
        if not self.cfg.suppress_early_eos:
            return False
        if self.expected_sys_count is None or self.expected_sys_count <= 0.0:
            return False
        sys_gap = self.expected_sys_count - float(self.emitted_systems)
        if sys_gap < float(self.cfg.eos_min_sys_gap):
            return False
        return self.n_tokens < self.min_token_floor()

    def should_suppress_rest(self) -> bool:
        if not self.cfg.all_rest_gate:
            return False
        return (not self.sys_has_note) and (self.sys_rest_bars >= int(self.cfg.all_rest_max_bars))

    def logit_penalties(
        self,
        *,
        eos_id: int,
        rest_ids: Sequence[int] = (),
    ) -> Dict[int, float]:
        """Return ``{token_id: positive_penalty}`` to subtract from step logits."""
        penalties: Dict[int, float] = {}
        if self.should_suppress_eos() and self.cfg.eos_penalty > 0.0:
            penalties[int(eos_id)] = float(self.cfg.eos_penalty)
            self.early_eos_suppressions += 1
        if self.should_suppress_rest() and self.cfg.all_rest_penalty > 0.0:
            for rid in rest_ids:
                penalties[int(rid)] = float(self.cfg.all_rest_penalty)
            if rest_ids:
                self.all_rest_suppressions += 1
        return penalties

    def update(self, tok_str: Optional[str]) -> None:
        """Advance state after committing one decoded token string."""
        self.n_tokens += 1
        if not tok_str:
            return
        if tok_str == "<sys>":
            self.n_sys_sep += 1
            self.sys_has_note = False
            self.sys_rest_bars = 0
        elif tok_str in PITCH_STEPS:
            self.sys_has_note = True
        elif tok_str in REST_TOKENS:
            if not self.sys_has_note:
                self.sys_rest_bars += 1


def is_pure_all_rest_system(
    sys_tokens: Sequence[str],
    *,
    min_rest_bars: int = 2,
) -> bool:
    """Return True iff a system has zero pitched notes and >= ``min_rest_bars`` rest events."""
    if not sys_tokens:
        return False
    has_note = False
    n_rests = 0
    for tok in sys_tokens:
        if tok in PITCH_STEPS:
            has_note = True
            break
        if tok in REST_TOKENS:
            n_rests += 1
    return (not has_note) and (n_rests >= int(min_rest_bars))


def filter_all_rest_systems(
    tokens: Sequence[str],
    *,
    min_rest_bars: int = 2,
) -> Tuple[List[str], int]:
    """Drop pure all-rest hallucinated systems while preserving all real music systems.

    Splits ``tokens`` on ``<sys>``; any system with zero pitched note steps
    (``C..B``) and >= ``min_rest_bars`` rest tokens (``bar-rest`` / ``rest``) is
    removed. Systems containing any pitched note are never modified.
    Returns ``(filtered_tokens, n_dropped_systems)``.
    """
    if not tokens:
        return [], 0

    systems: List[List[str]] = []
    cur: List[str] = []
    for tok in tokens:
        if tok == "<sys>":
            systems.append(cur)
            cur = []
        else:
            cur.append(tok)
    systems.append(cur)

    kept: List[List[str]] = []
    dropped = 0
    for sys_toks in systems:
        if is_pure_all_rest_system(sys_toks, min_rest_bars=min_rest_bars):
            dropped += 1
        else:
            kept.append(sys_toks)

    if dropped == 0:
        return list(tokens), 0

    out: List[str] = []
    for idx, sys_toks in enumerate(kept):
        if idx > 0:
            out.append("<sys>")
        out.extend(sys_toks)
    return out, dropped


def decode_flags(
    *,
    hit_eos: bool,
    hyp_toks: Sequence[str],
    ref_toks: Optional[Sequence[str]] = None,
    short_frac: float = SHORT_FRAC_DEFAULT,
) -> Dict[str, Any]:
    """Return explicit flags for one decoded page.

    * ``no_eos``: generation stopped without EOS (i.e. hit ``max_len``).
    * ``short_output``: emitted < ``short_frac`` x expected tokens (needs ref).
    * ``truncated``: ``no_eos or short_output``.
    * ``rest_bar_hyp`` / ``rest_bar_excess``: ``bar-rest`` count and excess over
      the reference (the whole count when no reference is given).
    """
    no_eos = not bool(hit_eos)
    n_hyp = len(hyp_toks)
    n_ref = len(ref_toks) if ref_toks is not None else None
    short_output = bool(n_ref and n_ref > 0 and n_hyp < short_frac * n_ref)
    rest_hyp = sum(1 for t in hyp_toks if t == REST_BAR)
    rest_ref = sum(1 for t in ref_toks if t == REST_BAR) if ref_toks is not None else 0
    return {
        "no_eos": no_eos,
        "short_output": short_output,
        "truncated": bool(no_eos or short_output),
        "token_ratio": round(n_hyp / n_ref, 4) if n_ref else None,
        "rest_bar_hyp": rest_hyp,
        "rest_bar_excess": max(0, rest_hyp - rest_ref),
    }


def summarize_flags(rows: Sequence[Dict[str, Any]], prefix: str) -> Dict[str, Any]:
    """Aggregate per-page flags (``<prefix>truncated`` etc.) for a domain slice."""
    return {
        "truncated_count": sum(1 for r in rows if r.get(prefix + "truncated")),
        "no_eos_count": sum(1 for r in rows if r.get(prefix + "no_eos")),
        "short_output_count": sum(1 for r in rows if r.get(prefix + "short_output")),
        "rest_bar_excess_total": sum(int(r.get(prefix + "rest_bar_excess", 0) or 0) for r in rows),
    }

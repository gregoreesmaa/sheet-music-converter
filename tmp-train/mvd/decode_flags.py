"""Per-page decode-honesty flags & opt-in active decode guards (D1-04).

Pure functions/dataclasses, no torch: unit-testable on CPU with synthetic outputs.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

REST_BAR = "bar-rest"
REST_TOKENS = frozenset({"bar-rest", "rest"})
PITCH_STEPS = frozenset({"C", "D", "E", "F", "G", "A", "B"})
NOTEHEAD_TOKENS = PITCH_STEPS | frozenset({"unpitched"})
_HEADER_STRIP_EXACT = frozenset(
    {
        "<staff-def>",
        "<part>",
        "<group>",
        "<transpose>",
        "<inst-change>",
        "<pickup>",
        "<partial_bar>",
    }
)
# Structural angle-bracket tokens that do NOT open a Layer-3 </text_span> block.
_NON_TEXT_STRUCT_TAGS = frozenset(
    {
        "<bos>",
        "<eos>",
        "<pad>",
        "<unk>",
        "<sys>",
        "<staff>",
        "<staff-def>",
        "<part>",
        "<group>",
        "<transpose>",
        "<pickup>",
        "<partial_bar>",
        "<multirest>",
        "<inst-change>",
        "<chord>",
        "<ossia>",
        "<cue>",
        "<prev_state>",
        "</prev_state>",
        "</text_span>",
    }
)
LYRIC_OPEN_TAGS = frozenset({"<sys_lyr>", "<lyr>"})
# Output with fewer than this fraction of the expected-structure token count
# is treated as truncated even if an EOS was emitted (premature stop).
SHORT_FRAC_DEFAULT = 0.5


def is_barline_token(tok_str: Optional[str]) -> bool:
    """Return True if ``tok_str`` is a barline token (``bar``, ``=``, or ``bar-*`` excluding ``bar-rest``)."""
    if not tok_str:
        return False
    return tok_str == "bar" or tok_str == "=" or (tok_str.startswith("bar-") and tok_str != REST_BAR)


def _measures_near_equal(
    a: Tuple[str, ...],
    b: Tuple[str, ...],
    min_dice: float = 0.85,
) -> bool:
    """Fast O(|a|+|b|) near-duplicate measure check (catches multi-staff loops with 1-2 token jitter)."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return False
    if abs(la - lb) > max(2, int((1.0 - min_dice) * max(la, lb) + 1)):
        return False
    ca = Counter(a)
    cb = Counter(b)
    overlap = sum((ca & cb).values())
    return (2.0 * float(overlap) / float(la + lb)) >= min_dice


def _normalize_measure_for_loop(toks: Sequence[str]) -> Tuple[str, ...]:
    """Strip system-header / structural declaration tokens so Bar 1 of System k+1
    compares cleanly against Bar N of System k."""
    out: List[str] = []
    for t in toks:
        if not t:
            continue
        if t in _HEADER_STRIP_EXACT:
            continue
        if (
            t.startswith("<schema:")
            or t.startswith("clef-")
            or t.startswith("key")
            or t.startswith("time-")
        ):
            continue
        out.append(t)
    return tuple(out)


def _measure_note_count(toks: Sequence[str]) -> int:
    """Count pitched + unpitched notehead tokens in a measure."""
    return sum(1 for t in toks if t in NOTEHEAD_TOKENS)


def _is_substantive_measure_token(tok: str) -> bool:
    """Return True iff ``tok`` is a genuine non-rest musical/structural event inside a bar."""
    if not tok:
        return False
    if tok in NOTEHEAD_TOKENS or tok in ("<chord>", "nh-slash"):
        return True
    if (
        tok in ("<multirest>", "multi-rest")
        or tok.startswith("multirest-")
        or tok.startswith("mrep-")
    ):
        return True
    if tok.startswith(("clef-", "key", "time-")):
        return True
    return False


@dataclass(frozen=True)
class DecodeGuardConfig:
    """Opt-in decode-time guard configuration (all defaults OFF for bit-identical parity).

    * ``suppress_early_eos``: penalize ``<eos>`` when expected system count exceeds
      emitted systems by >= effective min gap (``>= 1`` when ``expected >= 3``, else
      ``eos_min_sys_gap``). When ``expected_sys_count`` comes from ``sys_count_pred``
      (or ``eos_min_tokens_per_sys <= 0``), ``sys_gap`` gates suppression up to the
      safety token cap (``eos_safety_max_tokens`` or ``max_len - 128``); otherwise
      emitted tokens must also be below ``round(expected_sys_count) * eos_min_tokens_per_sys``.
    * ``all_rest_gate``: penalize ``bar-rest`` / ``rest`` in systems that have
      emitted >= ``all_rest_max_bars`` rest events with zero pitched notes, penalize
      ``bar-rest`` whenever ``consecutive_rest_bars >= max_consec_rest_bars`` (even
      after pitched notes), and drop pure all-rest hallucinated systems post-decode.
    * ``max_sys_overrun``: when set (e.g. ``0`` or ``1``) and ``expected_sys_count``
      is available, suppress ``<sys>`` once ``emitted_systems >= max(1, round(expected_sys_count)) + max_sys_overrun``
      and favor ``<eos>`` at the next barline.
    * ``max_staves_per_measure``: when set (e.g. ``8`` or ``12``), suppress ``<staff>``
      once the current measure reaches ``max(header_staves + 2, max_staves_per_measure)``
      so a single measure cannot explode into runaway ``<staff>`` loops.
    """

    suppress_early_eos: bool = False
    eos_penalty: float = 8.0
    eos_min_sys_gap: int = 2
    eos_min_tokens_per_sys: int = 180
    eos_safety_max_tokens: Optional[int] = None
    all_rest_gate: bool = False
    all_rest_max_bars: int = 3
    max_consec_rest_bars: int = 8
    all_rest_penalty: float = 10.0
    all_rest_filter_min_bars: int = 2
    consec_rest_loop_break_boost: float = 30.0
    max_sys_overrun: Optional[int] = None
    safe_sys_ceil_overrun: Optional[int] = None
    sys_overrun_penalty: float = 20.0
    sys_overrun_eos_boost: float = 4.0
    soft_sys_overrun_penalty: float = 0.0
    max_staves_per_measure: Optional[int] = None
    header_staff_cap_margin: Optional[int] = None
    staff_overrun_penalty: float = 20.0
    max_in_sys_measure_repeat: int = 0
    in_sys_loop_min_measure_tokens: int = 4
    in_sys_loop_break_boost: float = 30.0
    max_cross_sys_measure_repeat: Optional[int] = None
    cross_sys_loop_min_measure_tokens: int = 4
    cross_sys_loop_min_notes: int = 2
    cross_sys_loop_min_sim: float = 0.85
    cross_sys_loop_break_boost: float = 30.0
    suppress_post_multirest_bar_rest: bool = True
    post_multirest_bar_rest_penalty: float = 50.0
    suppress_single_sys_orchestral: bool = True
    single_sys_orchestral_max_sys_pred: float = 1.15
    single_sys_orchestral_min_staves: int = 12
    single_sys_orchestral_sys_penalty: float = 50.0
    max_lyrics_per_notehead: int = 0
    lyric_overrun_penalty: float = 50.0

    @property
    def needs_expected_sys_count(self) -> bool:
        return bool(
            self.suppress_early_eos
            or self.suppress_single_sys_orchestral
            or (self.max_sys_overrun is not None and int(self.max_sys_overrun) >= 0)
            or (self.safe_sys_ceil_overrun is not None and int(self.safe_sys_ceil_overrun) >= 0)
            or float(self.soft_sys_overrun_penalty) > 0.0
            or int(self.max_in_sys_measure_repeat) > 0
            or (
                self.max_cross_sys_measure_repeat is not None
                and int(self.max_cross_sys_measure_repeat) > 0
            )
        )

    @property
    def active(self) -> bool:
        return bool(
            self.suppress_early_eos
            or self.all_rest_gate
            or int(self.max_consec_rest_bars) > 0
            or (self.max_sys_overrun is not None and int(self.max_sys_overrun) >= 0)
            or (self.safe_sys_ceil_overrun is not None and int(self.safe_sys_ceil_overrun) >= 0)
            or float(self.soft_sys_overrun_penalty) > 0.0
            or (self.max_staves_per_measure is not None and int(self.max_staves_per_measure) > 0)
            or (self.header_staff_cap_margin is not None and int(self.header_staff_cap_margin) >= 0)
            or int(self.max_in_sys_measure_repeat) > 0
            or (
                self.max_cross_sys_measure_repeat is not None
                and int(self.max_cross_sys_measure_repeat) > 0
            )
            or self.suppress_post_multirest_bar_rest
            or self.suppress_single_sys_orchestral
            or int(self.max_lyrics_per_notehead) > 0
        )


class DecodeGuardState:
    """Per-item stateful tracker for active early-EOS, all-rest, and runaway-loop decode guards."""

    def __init__(
        self,
        cfg: DecodeGuardConfig,
        expected_sys_count: Optional[float] = None,
        *,
        expected_from_sys_count_pred: bool = False,
        max_len: Optional[int] = None,
    ) -> None:
        self.cfg = cfg
        self.expected_sys_count: Optional[float] = (
            float(expected_sys_count) if expected_sys_count is not None else None
        )
        self.expected_from_sys_count_pred: bool = bool(expected_from_sys_count_pred)
        self.max_len: Optional[int] = int(max_len) if max_len is not None else None
        self.n_sys_sep: int = 0
        self.n_tokens: int = 0
        self.sys_has_note: bool = False
        self.sys_rest_bars: int = 0
        self.consecutive_rest_bars: int = 0
        self.consecutive_pure_rest_bars: int = 0
        self.last_tok_is_barline: bool = False
        self.cur_measure_staves: int = 1
        self.header_staves: int = 0
        self.header_staves_locked: bool = False
        self.in_header: bool = True
        self.in_text_span: bool = False
        self.cur_text_tag: Optional[str] = None
        self.cur_sys_staff_defs: int = 0
        self.cur_sys_header_clefs: int = 0
        self.cur_sys_header_parts: int = 0
        self.first_sys_header_staves: int = 0
        self.declared_header_staves: int = 0
        self.sys1_staves: int = 0
        self.early_eos_suppressions: int = 0
        self.all_rest_suppressions: int = 0
        self.consec_rest_bar_loop_breaks: int = 0
        self.sys_overrun_suppressions: int = 0
        self.single_sys_orchestral_suppressions: int = 0
        self.soft_sys_overrun_penalties: int = 0
        self.staff_overrun_suppressions: int = 0
        self.in_sys_measure_loop_breaks: int = 0
        self.cross_sys_measure_loop_breaks: int = 0
        self.cross_sys_consecutive_breaks: int = 0
        self.post_multirest_bar_rest_suppressions: int = 0
        self.lyric_overrun_suppressions: int = 0
        self.notehead_lyr_spans: int = 0
        self.sys_lyr_spans: int = 0
        self.sys_lyr_onset_counts: Dict[int, int] = {}
        self.sys_measures: List[Tuple[str, ...]] = []
        self.cross_sys_measures: List[Tuple[str, ...]] = []
        self.cur_measure_toks: List[str] = []
        self.cur_measure_is_multirest: bool = False
        self.just_closed_multirest: bool = False
        self.cur_measure_multirest_count: int = 1
        self.cur_measure_is_pickup: bool = False
        self.cur_measure_is_partial: bool = False
        self.doc_measure: int = 0

    def copy(self) -> "DecodeGuardState":
        clone = DecodeGuardState(
            self.cfg,
            expected_sys_count=self.expected_sys_count,
            expected_from_sys_count_pred=self.expected_from_sys_count_pred,
            max_len=self.max_len,
        )
        clone.n_sys_sep = self.n_sys_sep
        clone.n_tokens = self.n_tokens
        clone.sys_has_note = self.sys_has_note
        clone.sys_rest_bars = self.sys_rest_bars
        clone.consecutive_rest_bars = self.consecutive_rest_bars
        clone.consecutive_pure_rest_bars = self.consecutive_pure_rest_bars
        clone.last_tok_is_barline = self.last_tok_is_barline
        clone.cur_measure_staves = self.cur_measure_staves
        clone.header_staves = self.header_staves
        clone.header_staves_locked = self.header_staves_locked
        clone.in_header = self.in_header
        clone.in_text_span = self.in_text_span
        clone.cur_text_tag = self.cur_text_tag
        clone.cur_sys_staff_defs = self.cur_sys_staff_defs
        clone.cur_sys_header_clefs = self.cur_sys_header_clefs
        clone.cur_sys_header_parts = self.cur_sys_header_parts
        clone.first_sys_header_staves = self.first_sys_header_staves
        clone.declared_header_staves = self.declared_header_staves
        clone.sys1_staves = self.sys1_staves
        clone.early_eos_suppressions = self.early_eos_suppressions
        clone.all_rest_suppressions = self.all_rest_suppressions
        clone.consec_rest_bar_loop_breaks = self.consec_rest_bar_loop_breaks
        clone.sys_overrun_suppressions = self.sys_overrun_suppressions
        clone.single_sys_orchestral_suppressions = self.single_sys_orchestral_suppressions
        clone.soft_sys_overrun_penalties = self.soft_sys_overrun_penalties
        clone.staff_overrun_suppressions = self.staff_overrun_suppressions
        clone.in_sys_measure_loop_breaks = self.in_sys_measure_loop_breaks
        clone.cross_sys_measure_loop_breaks = self.cross_sys_measure_loop_breaks
        clone.cross_sys_consecutive_breaks = self.cross_sys_consecutive_breaks
        clone.post_multirest_bar_rest_suppressions = self.post_multirest_bar_rest_suppressions
        clone.lyric_overrun_suppressions = self.lyric_overrun_suppressions
        clone.notehead_lyr_spans = self.notehead_lyr_spans
        clone.sys_lyr_spans = self.sys_lyr_spans
        clone.sys_lyr_onset_counts = dict(self.sys_lyr_onset_counts)
        clone.sys_measures = list(self.sys_measures)
        clone.cross_sys_measures = list(self.cross_sys_measures)
        clone.cur_measure_toks = list(self.cur_measure_toks)
        clone.cur_measure_is_multirest = self.cur_measure_is_multirest
        clone.just_closed_multirest = self.just_closed_multirest
        clone.cur_measure_multirest_count = self.cur_measure_multirest_count
        clone.cur_measure_is_pickup = self.cur_measure_is_pickup
        clone.cur_measure_is_partial = self.cur_measure_is_partial
        clone.doc_measure = self.doc_measure
        return clone

    @property
    def emitted_systems(self) -> int:
        return (1 + self.n_sys_sep) if self.n_tokens > 0 else 0

    def min_token_floor(self) -> int:
        if self.expected_sys_count is None or self.expected_sys_count <= 0.0:
            return 0
        if int(self.cfg.eos_min_tokens_per_sys) <= 0:
            return 0
        return max(1, int(round(self.expected_sys_count))) * int(
            self.cfg.eos_min_tokens_per_sys
        )

    def safety_token_cap(self) -> Optional[int]:
        if self.cfg.eos_safety_max_tokens is not None:
            return max(1, int(self.cfg.eos_safety_max_tokens))
        if self.max_len is not None:
            return max(1, int(self.max_len) - 128)
        return None

    def should_suppress_eos(self) -> bool:
        if self.n_tokens == 0:
            return False
        if not self.cfg.suppress_early_eos:
            return False
        # Preserve negative-control behavior (expected < 0.5 never suppresses <eos>)
        if self.expected_sys_count is None or float(self.expected_sys_count) < 0.5:
            return False
        target_sys = int(round(float(self.expected_sys_count)))
        if target_sys < 2:
            return False
        if int(self.emitted_systems) >= target_sys:
            return False
        sys_gap = target_sys - int(self.emitted_systems)
        eff_min_gap = (
            min(int(self.cfg.eos_min_sys_gap), 1)
            if target_sys >= 2 and int(self.cfg.eos_min_sys_gap) > 0
            else int(self.cfg.eos_min_sys_gap)
        )
        if sys_gap < eff_min_gap or sys_gap <= 0:
            return False
        cap = self.safety_token_cap()
        if cap is not None and self.n_tokens >= cap:
            return False
        if self.expected_from_sys_count_pred or int(self.cfg.eos_min_tokens_per_sys) <= 0:
            return True
        return self.n_tokens < self.min_token_floor()

    def should_suppress_all_rest_sys(self) -> bool:
        if not self.cfg.all_rest_gate:
            return False
        return (not self.sys_has_note) and (self.sys_rest_bars >= int(self.cfg.all_rest_max_bars))

    def should_suppress_consec_rest_bar(self) -> bool:
        if not self.cfg.all_rest_gate:
            return False
        max_consec = int(self.cfg.max_consec_rest_bars)
        return max_consec > 0 and self.consecutive_rest_bars >= max_consec

    def should_suppress_rest(self) -> bool:
        return self.should_suppress_all_rest_sys() or self.should_suppress_consec_rest_bar()

    def should_suppress_sys(self) -> bool:
        if self.expected_sys_count is None or self.expected_sys_count <= 0.0:
            return False
        if (
            self.expected_from_sys_count_pred
            and self.cfg.safe_sys_ceil_overrun is not None
            and int(self.cfg.safe_sys_ceil_overrun) >= 0
        ):
            cap_ceil = max(1, int(math.ceil(self.expected_sys_count))) + int(self.cfg.safe_sys_ceil_overrun)
            if self.emitted_systems >= cap_ceil:
                return True
        if self.cfg.max_sys_overrun is None or int(self.cfg.max_sys_overrun) < 0:
            return False
        cap_sys = max(1, int(round(self.expected_sys_count))) + int(self.cfg.max_sys_overrun)
        return self.emitted_systems >= cap_sys

    def should_soft_penalize_sys(self) -> bool:
        """Learn23-01: opt-in soft penalty on `<sys>` once `emitted_systems >= round(sys_count_pred) + 1` (when `sys_count_pred >= 1.5`)."""
        if float(self.cfg.soft_sys_overrun_penalty) <= 0.0:
            return False
        if self.expected_sys_count is None or self.expected_sys_count < 1.5:
            return False
        return self.emitted_systems >= (int(round(self.expected_sys_count)) + 1)

    def should_suppress_single_sys_orchestral(self) -> bool:
        """Suppress spurious ``<sys>`` inside 1-system orchestral conductor scores.

        Fires iff ``suppress_single_sys_orchestral`` is enabled, ``expected_sys_count``
        is in ``[0.5, single_sys_orchestral_max_sys_pred]`` (default ``<= 1.15``), AND
        the first-system header/measure already has ``>= single_sys_orchestral_min_staves``
        staves/parts (default ``>= 12``). Zero impact on normal 1-6 staff pages or
        multi-system orchestral pages (``sys_count_pred > 1.15``).
        """
        if not self.cfg.suppress_single_sys_orchestral:
            return False
        if self.expected_sys_count is None:
            return False
        exp = float(self.expected_sys_count)
        if exp < 0.5 or exp > float(self.cfg.single_sys_orchestral_max_sys_pred):
            return False
        min_staves = int(self.cfg.single_sys_orchestral_min_staves)
        if min_staves <= 0:
            return False
        first_sys_staves = max(
            int(self.first_sys_header_staves),
            int(self.declared_header_staves),
            int(self.sys1_staves),
            int(self.cur_measure_staves) if self.n_sys_sep == 0 else 0,
        )
        return first_sys_staves >= min_staves

    def should_break_consec_rest_bar_loop(self) -> bool:
        """Learn23-02/04 + Learn23-4k6k-03: break consecutive whole-measure pure-rest runs (`>= max_consec_rest_bars`) at barlines.

        Counts ONLY barline-level `consecutive_pure_rest_bars` (where the ENTIRE measure across
        all staves has zero pitched notes), never per-staff `REST_BAR` tokens, so 8+ staff
        orchestral scores with 8 resting staves in Measure 1 never false-trigger at bar 1.
        """
        max_consec = int(self.cfg.max_consec_rest_bars)
        if max_consec <= 0 or not self.last_tok_is_barline:
            return False
        return self.consecutive_pure_rest_bars >= max_consec

    def effective_max_staves_per_measure(self) -> Optional[int]:
        caps: List[int] = []
        if (
            self.cfg.max_staves_per_measure is not None
            and int(self.cfg.max_staves_per_measure) > 0
        ):
            caps.append(max(self.header_staves + 2, int(self.cfg.max_staves_per_measure)))
        if (
            self.cfg.header_staff_cap_margin is not None
            and int(self.cfg.header_staff_cap_margin) >= 0
        ):
            # During Measure 1 of System 1 (sys1_staves == 0), only trust
            # declared_header_staves when explicit <staff-def> tokens were seen;
            # inline-clef legacy bekern emits one clef per staff inline so
            # clef-count heuristics would otherwise amputate Staff 3+ in Bar 1.
            if self.cur_sys_staff_defs > 0 or self.sys1_staves > 0:
                base_staves = max(self.declared_header_staves, self.sys1_staves)
            else:
                base_staves = 0
            if base_staves > 0:
                caps.append(base_staves + int(self.cfg.header_staff_cap_margin))
        return min(caps) if caps else None

    def should_suppress_staff(self) -> bool:
        cap = self.effective_max_staves_per_measure()
        if cap is None:
            return False
        return self.cur_measure_staves >= cap

    def should_break_in_sys_measure_loop(self) -> bool:
        """Return True iff the last 1-bar or 2-bar cycle repeated identically >= max_in_sys_measure_repeat times."""
        max_rep = int(self.cfg.max_in_sys_measure_repeat)
        if max_rep <= 0 or not self.last_tok_is_barline:
            return False
        min_toks = max(1, int(self.cfg.in_sys_loop_min_measure_tokens))
        n = len(self.sys_measures)
        for k in (1, 2, 4):
            need = k * max_rep
            if n < need:
                continue
            cycle = self.sys_measures[n - k :]
            if any(len(m) < min_toks for m in cycle):
                continue
            if all(
                all(
                    _measures_near_equal(
                        self.sys_measures[n - (rep + 1) * k + off],
                        cycle[off],
                    )
                    for off in range(k)
                )
                for rep in range(1, max_rep)
            ):
                return True
        return False

    def cur_measure_has_substantive_event(self) -> bool:
        """Return True iff the current in-progress measure contains a non-rest musical/structural event."""
        return any(_is_substantive_measure_token(t) for t in self.cur_measure_toks)

    def should_suppress_post_multirest_bar_rest(self) -> bool:
        """Suppress immediately following ``bar-rest``, explicit ``rest``, and empty ``bar``
        tokens after ``<multirest> ... <barline>`` on a single-staff part (prevents
        6 + 8 = 14 rest-bar blowup on single-multirest pages)."""
        if not self.cfg.suppress_post_multirest_bar_rest:
            return False
        if not self.just_closed_multirest or self.in_text_span:
            return False
        return self.effective_staves_for_lyrics() <= 1

    def effective_max_cross_sys_measure_repeat(self) -> int:
        """Resolve cross-system near-identical 1-bar repeat threshold.

        Explicit ``max_cross_sys_measure_repeat`` wins (0 disables). When ``None``,
        defaults to ``max(4, max_in_sys_measure_repeat + 1)`` whenever
        ``max_in_sys_measure_repeat > 0``, else 0.
        """
        if self.cfg.max_cross_sys_measure_repeat is not None:
            return max(0, int(self.cfg.max_cross_sys_measure_repeat))
        if int(self.cfg.max_in_sys_measure_repeat) > 0:
            return max(4, int(self.cfg.max_in_sys_measure_repeat) + 1)
        return 0

    def should_break_cross_sys_measure_loop(self) -> bool:
        """Conservative cross-system near-identical bar repeat guard (NOT reset by ``<sys>``).

        Fires only on ``>= max_cross_sys_measure_repeat`` (default 4) consecutive
        multi-note bars (``>= cross_sys_loop_min_notes`` pitched/unpitched noteheads
        and ``>= cross_sys_loop_min_measure_tokens`` normalized tokens) whose
        multiset Dice similarity to the latest bar is ``>= cross_sys_loop_min_sim``
        (default 0.85). Pure rest bars, single-note pedal bars, and 2-bar ostinatos
        (``A B A B``) are exempt.
        """
        max_rep = self.effective_max_cross_sys_measure_repeat()
        if max_rep <= 0 or not self.last_tok_is_barline:
            return False
        if len(self.cross_sys_measures) < max_rep:
            return False
        min_toks = max(1, int(self.cfg.cross_sys_loop_min_measure_tokens))
        min_notes = max(1, int(self.cfg.cross_sys_loop_min_notes))
        min_sim = float(self.cfg.cross_sys_loop_min_sim)
        window = self.cross_sys_measures[-max_rep:]
        anchor = window[-1]
        if len(anchor) < min_toks or _measure_note_count(anchor) < min_notes:
            return False
        for m in window[:-1]:
            if len(m) < min_toks or _measure_note_count(m) < min_notes:
                return False
            if not _measures_near_equal(m, anchor, min_dice=min_sim):
                return False
        return True

    def effective_staves_for_lyrics(self) -> int:
        return max(
            1,
            int(self.declared_header_staves),
            int(self.sys1_staves),
            int(self.header_staves),
            int(self.cur_measure_staves),
        )

    def should_suppress_lyric(self) -> bool:
        """Bug C2: cap lyrics per notehead (and per-system <sys_lyr> spans scaled by staves) at <= max_lyrics_per_notehead."""
        cap = int(self.cfg.max_lyrics_per_notehead)
        if cap <= 0 or self.in_text_span:
            return False
        if self.notehead_lyr_spans >= cap:
            return True
        if self.sys_lyr_spans >= cap * self.effective_staves_for_lyrics():
            return True
        if self.sys_lyr_onset_counts and max(self.sys_lyr_onset_counts.values()) >= cap:
            return True
        return False

    def should_force_close_lyric_span(self) -> bool:
        """Force </text_span> if a single <sys_lyr> span repeats any @onset > max_lyrics_per_notehead."""
        cap = int(self.cfg.max_lyrics_per_notehead)
        if cap <= 0 or not self.in_text_span or self.cur_text_tag not in LYRIC_OPEN_TAGS:
            return False
        return bool(self.sys_lyr_onset_counts and max(self.sys_lyr_onset_counts.values()) > cap)

    def logit_penalties(
        self,
        *,
        eos_id: int,
        rest_ids: Sequence[int] = (),
        bar_rest_id: Optional[int] = None,
        barline_ids: Sequence[int] = (),
        sys_id: Optional[int] = None,
        staff_id: Optional[int] = None,
        allow_sys: bool = True,
        lyric_open_ids: Sequence[int] = (),
        text_span_close_id: Optional[int] = None,
    ) -> Dict[int, float]:
        """Return ``{token_id: penalty}`` to subtract from step logits (negative boosts)."""
        penalties: Dict[int, float] = {}
        suppress_eos = self.should_suppress_eos()
        if suppress_eos and self.cfg.eos_penalty > 0.0:
            penalties[int(eos_id)] = float(self.cfg.eos_penalty)
            self.early_eos_suppressions += 1
        if self.cfg.all_rest_penalty > 0.0:
            if self.should_suppress_all_rest_sys():
                for rid in rest_ids:
                    penalties[int(rid)] = float(self.cfg.all_rest_penalty)
                if rest_ids:
                    self.all_rest_suppressions += 1
            elif self.should_suppress_consec_rest_bar():
                target_id = (
                    int(bar_rest_id)
                    if bar_rest_id is not None
                    else (int(rest_ids[0]) if rest_ids else None)
                )
                if target_id is not None:
                    penalties[target_id] = float(self.cfg.all_rest_penalty)
                    self.all_rest_suppressions += 1
        if (
            self.should_suppress_post_multirest_bar_rest()
            and float(self.cfg.post_multirest_bar_rest_penalty) > 0.0
        ):
            pm_pen = float(self.cfg.post_multirest_bar_rest_penalty)
            applied = False
            for rid in rest_ids:
                penalties[int(rid)] = max(penalties.get(int(rid), 0.0), pm_pen)
                applied = True
            if bar_rest_id is not None:
                penalties[int(bar_rest_id)] = max(
                    penalties.get(int(bar_rest_id), 0.0),
                    pm_pen,
                )
                applied = True
            if barline_ids and not self.cur_measure_has_substantive_event():
                for bid in barline_ids:
                    penalties[int(bid)] = max(penalties.get(int(bid), 0.0), pm_pen)
                    applied = True
            if applied:
                self.post_multirest_bar_rest_suppressions += 1
        if self.should_suppress_single_sys_orchestral():
            if sys_id is not None and float(self.cfg.single_sys_orchestral_sys_penalty) > 0.0:
                penalties[int(sys_id)] = max(
                    penalties.get(int(sys_id), 0.0),
                    float(self.cfg.single_sys_orchestral_sys_penalty),
                )
                self.single_sys_orchestral_suppressions += 1
        if self.should_suppress_sys():
            if sys_id is not None and self.cfg.sys_overrun_penalty > 0.0:
                penalties[int(sys_id)] = max(
                    penalties.get(int(sys_id), 0.0),
                    float(self.cfg.sys_overrun_penalty),
                )
                self.sys_overrun_suppressions += 1
            if (
                self.last_tok_is_barline
                and self.cfg.sys_overrun_eos_boost > 0.0
                and not suppress_eos
            ):
                penalties[int(eos_id)] = penalties.get(int(eos_id), 0.0) - float(
                    self.cfg.sys_overrun_eos_boost
                )
        elif self.should_soft_penalize_sys():
            if sys_id is not None:
                penalties[int(sys_id)] = penalties.get(int(sys_id), 0.0) + float(
                    self.cfg.soft_sys_overrun_penalty
                )
                self.soft_sys_overrun_penalties += 1
        if self.should_suppress_staff():
            if staff_id is not None and self.cfg.staff_overrun_penalty > 0.0:
                penalties[int(staff_id)] = float(self.cfg.staff_overrun_penalty)
                self.staff_overrun_suppressions += 1
        if self.should_break_consec_rest_bar_loop() and self.cfg.consec_rest_loop_break_boost > 0.0:
            boost = float(self.cfg.consec_rest_loop_break_boost)
            want_sys = (
                bool(allow_sys)
                and sys_id is not None
                and not self.should_suppress_sys()
                and not self.should_suppress_single_sys_orchestral()
                and not self.should_soft_penalize_sys()
                and (
                    self.expected_sys_count is None
                    or self.expected_sys_count <= 0.0
                    or self.emitted_systems < int(round(self.expected_sys_count))
                )
            )
            if want_sys and sys_id is not None:
                penalties[int(sys_id)] = penalties.get(int(sys_id), 0.0) - boost
                if self.cfg.all_rest_penalty > 0.0:
                    for rid in rest_ids:
                        penalties[int(rid)] = max(penalties.get(int(rid), 0.0), float(self.cfg.all_rest_penalty))
                    if bar_rest_id is not None:
                        penalties[int(bar_rest_id)] = max(
                            penalties.get(int(bar_rest_id), 0.0), float(self.cfg.all_rest_penalty)
                        )
            else:
                # On the final system (or when <sys> is disallowed), do NOT hard-force <eos>
                # (-30.0) over remaining pitched bars (e.g. m15..m16 after a multirest).
                # Heavily suppress bar-rest, explicit rest, and empty bar so pitched notes
                # can resume cleanly; only apply a mild secondary <eos> nudge if pure-rest
                # bars exceed the cap by >= 2 bars.
                heavy_pen = max(
                    float(self.cfg.all_rest_penalty),
                    float(self.cfg.post_multirest_bar_rest_penalty),
                    boost,
                )
                for rid in rest_ids:
                    penalties[int(rid)] = max(penalties.get(int(rid), 0.0), heavy_pen)
                if bar_rest_id is not None:
                    penalties[int(bar_rest_id)] = max(
                        penalties.get(int(bar_rest_id), 0.0), heavy_pen
                    )
                if barline_ids and not self.cur_measure_has_substantive_event():
                    for bid in barline_ids:
                        penalties[int(bid)] = max(penalties.get(int(bid), 0.0), heavy_pen)
                max_consec = int(self.cfg.max_consec_rest_bars)
                if max_consec > 0 and self.consecutive_pure_rest_bars >= max_consec + 2:
                    mild_eos_boost = min(6.0, 0.2 * boost)
                    penalties[int(eos_id)] = -mild_eos_boost
            self.consec_rest_bar_loop_breaks += 1
        elif (
            not self.in_text_span
            and int(self.cfg.max_consec_rest_bars) > 0
            and self.consecutive_pure_rest_bars >= int(self.cfg.max_consec_rest_bars)
            and not self.cur_measure_has_substantive_event()
        ):
            # Mid-bar continuation right after hitting max_consec_rest_bars (e.g. after
            # `voice-1` or `quarter`): keep suppressing rest/bar-rest/empty-bar until a
            # pitched note or substantive event is emitted.
            heavy_pen = max(
                float(self.cfg.all_rest_penalty),
                float(self.cfg.post_multirest_bar_rest_penalty),
                float(self.cfg.consec_rest_loop_break_boost),
            )
            if heavy_pen > 0.0:
                for rid in rest_ids:
                    penalties[int(rid)] = max(penalties.get(int(rid), 0.0), heavy_pen)
                if bar_rest_id is not None:
                    penalties[int(bar_rest_id)] = max(
                        penalties.get(int(bar_rest_id), 0.0), heavy_pen
                    )
                if barline_ids:
                    for bid in barline_ids:
                        penalties[int(bid)] = max(penalties.get(int(bid), 0.0), heavy_pen)
        if self.should_break_in_sys_measure_loop() and self.cfg.in_sys_loop_break_boost > 0.0:
            boost = float(self.cfg.in_sys_loop_break_boost)
            want_sys = (
                bool(allow_sys)
                and sys_id is not None
                and not self.should_suppress_sys()
                and not self.should_suppress_single_sys_orchestral()
                and (
                    self.expected_sys_count is None
                    or self.expected_sys_count <= 0.0
                    or self.emitted_systems < int(round(self.expected_sys_count))
                )
            )
            if want_sys and sys_id is not None:
                penalties[int(sys_id)] = penalties.get(int(sys_id), 0.0) - boost
            else:
                # Break out to <eos>; override any early-EOS suppression on this loop-break step
                penalties[int(eos_id)] = -boost
            self.in_sys_measure_loop_breaks += 1
        elif (
            self.should_break_cross_sys_measure_loop()
            and float(self.cfg.cross_sys_loop_break_boost) > 0.0
        ):
            boost = float(self.cfg.cross_sys_loop_break_boost)
            want_sys = (
                bool(allow_sys)
                and sys_id is not None
                and self.cross_sys_consecutive_breaks < 1
                and not self.should_suppress_sys()
                and not self.should_suppress_single_sys_orchestral()
                and (
                    self.expected_sys_count is None
                    or self.expected_sys_count <= 0.0
                    or self.emitted_systems < int(round(self.expected_sys_count))
                )
            )
            if want_sys and sys_id is not None:
                penalties[int(sys_id)] = penalties.get(int(sys_id), 0.0) - boost
            else:
                # Break out to <eos>; override any early-EOS suppression on this loop-break step
                penalties[int(eos_id)] = -boost
            self.cross_sys_measure_loop_breaks += 1
            self.cross_sys_consecutive_breaks += 1
        if self.should_suppress_lyric() and lyric_open_ids and float(self.cfg.lyric_overrun_penalty) > 0.0:
            lpen = float(self.cfg.lyric_overrun_penalty)
            for lid in lyric_open_ids:
                penalties[int(lid)] = max(penalties.get(int(lid), 0.0), lpen)
            self.lyric_overrun_suppressions += 1
        elif (
            self.should_force_close_lyric_span()
            and text_span_close_id is not None
            and float(self.cfg.lyric_overrun_penalty) > 0.0
        ):
            penalties[int(text_span_close_id)] = penalties.get(int(text_span_close_id), 0.0) - float(
                self.cfg.lyric_overrun_penalty
            )
            self.lyric_overrun_suppressions += 1
        return penalties

    def update(self, tok_str: Optional[str]) -> None:
        """Advance state after committing one decoded token string."""
        self.n_tokens += 1
        if not tok_str:
            self.last_tok_is_barline = False
            return
        if self.in_text_span:
            if tok_str in ("</text_span>", "</txt>"):
                self.in_text_span = False
                self.cur_text_tag = None
            elif (
                self.cur_text_tag in LYRIC_OPEN_TAGS
                and tok_str.startswith("@")
                and tok_str[1:].isdigit()
            ):
                onset_idx = int(tok_str[1:])
                self.sys_lyr_onset_counts[onset_idx] = (
                    self.sys_lyr_onset_counts.get(onset_idx, 0) + 1
                )
            self.last_tok_is_barline = False
            return
        if (
            tok_str.startswith("<")
            and tok_str.endswith(">")
            and tok_str not in _NON_TEXT_STRUCT_TAGS
            and not tok_str.startswith("<schema:")
        ):
            self.in_text_span = True
            self.cur_text_tag = tok_str
            if tok_str in LYRIC_OPEN_TAGS:
                self.notehead_lyr_spans += 1
                if tok_str == "<sys_lyr>":
                    self.sys_lyr_spans += 1
            if tok_str in ("<reh>", "<tempo>"):
                self.just_closed_multirest = False
            self.last_tok_is_barline = False
            return
        if tok_str == "<sys>":
            if self.n_sys_sep == 0 and self.cur_measure_staves > 0:
                if self.declared_header_staves == 0 or self.staff_overrun_suppressions == 0:
                    self.sys1_staves = max(self.sys1_staves, self.cur_measure_staves)
            self.n_sys_sep += 1
            self.sys_has_note = False
            self.sys_rest_bars = 0
            self.consecutive_rest_bars = 0
            self.consecutive_pure_rest_bars = 0
            self.notehead_lyr_spans = 0
            self.sys_lyr_spans = 0
            self.sys_lyr_onset_counts.clear()
            if not self.header_staves_locked and self.cur_measure_staves > 0:
                self.header_staves = self.cur_measure_staves
                self.header_staves_locked = True
            self.cur_measure_staves = 1
            self.in_header = True
            self.cur_sys_staff_defs = 0
            self.cur_sys_header_clefs = 0
            self.cur_sys_header_parts = 0
            self.sys_measures.clear()
            self.cur_measure_toks.clear()
            self.just_closed_multirest = False
            self.last_tok_is_barline = False
        elif tok_str == "<part>":
            if self.in_header:
                self.cur_sys_header_parts += 1
                if self.n_sys_sep == 0:
                    self.first_sys_header_staves = max(
                        self.first_sys_header_staves,
                        self.cur_sys_staff_defs,
                        self.cur_sys_header_clefs,
                        self.cur_sys_header_parts,
                    )
            self.cur_measure_toks.append(tok_str)
            self.last_tok_is_barline = False
        elif tok_str == "<staff-def>":
            if self.in_header:
                self.cur_sys_staff_defs += 1
                self.declared_header_staves = max(
                    self.declared_header_staves,
                    self.cur_sys_staff_defs,
                    self.cur_sys_header_clefs,
                )
                if self.n_sys_sep == 0:
                    self.first_sys_header_staves = max(
                        self.first_sys_header_staves,
                        self.cur_sys_staff_defs,
                        self.cur_sys_header_clefs,
                        self.cur_sys_header_parts,
                    )
            self.cur_measure_toks.append(tok_str)
            self.last_tok_is_barline = False
        elif tok_str.startswith("clef-") and self.in_header:
            self.cur_sys_header_clefs += 1
            self.declared_header_staves = max(
                self.declared_header_staves,
                self.cur_sys_staff_defs,
                self.cur_sys_header_clefs,
            )
            if self.n_sys_sep == 0:
                self.first_sys_header_staves = max(
                    self.first_sys_header_staves,
                    self.cur_sys_staff_defs,
                    self.cur_sys_header_clefs,
                    self.cur_sys_header_parts,
                )
            self.cur_measure_toks.append(tok_str)
            self.last_tok_is_barline = False
        elif tok_str == "<staff>":
            self.in_header = False
            self.cur_measure_staves += 1
            self.just_closed_multirest = False
            self.cur_measure_toks.append(tok_str)
            self.last_tok_is_barline = False
        elif is_barline_token(tok_str):
            self.in_header = False
            self.notehead_lyr_spans = 0
            if not self.cur_measure_is_multirest:
                if self.n_sys_sep == 0 and self.cur_measure_staves > 0:
                    if self.declared_header_staves == 0 or self.staff_overrun_suppressions == 0:
                        self.sys1_staves = max(self.sys1_staves, self.cur_measure_staves)
                if not self.header_staves_locked and self.cur_measure_staves > 0:
                    self.header_staves = self.cur_measure_staves
                    self.header_staves_locked = True
            self.cur_measure_staves = 1
            was_multirest = self.cur_measure_is_multirest
            if self.cur_measure_toks:
                if self.cur_measure_is_multirest:
                    self.consecutive_pure_rest_bars = 0
                    self.just_closed_multirest = True
                else:
                    has_pitch = any(t in NOTEHEAD_TOKENS for t in self.cur_measure_toks)
                    has_rest = any(t in REST_TOKENS for t in self.cur_measure_toks)
                    has_substantive = any(_is_substantive_measure_token(t) for t in self.cur_measure_toks)
                    if has_rest and not has_pitch:
                        self.consecutive_pure_rest_bars += 1
                    else:
                        self.consecutive_pure_rest_bars = 0
                    if self.just_closed_multirest and not has_substantive:
                        self.just_closed_multirest = True
                    else:
                        self.just_closed_multirest = False
                self.sys_measures.append(tuple(self.cur_measure_toks))
                self.cross_sys_measures.append(_normalize_measure_for_loop(self.cur_measure_toks))
                if len(self.cross_sys_measures) > 16:
                    del self.cross_sys_measures[:-16]
                self.cur_measure_toks.clear()
                if self.cur_measure_is_pickup or self.cur_measure_is_partial:
                    pass  # 0 for <pickup>, +0 for <partial_bar>
                elif self.cur_measure_is_multirest:
                    self.doc_measure += max(1, int(self.cur_measure_multirest_count))
                else:
                    self.doc_measure += 1
            elif was_multirest:
                self.just_closed_multirest = True
            # Note: an empty `bar` (cur_measure_toks == [] and not was_multirest)
            # MUST NOT disarm `just_closed_multirest`.
            self.cur_measure_is_multirest = False
            self.cur_measure_multirest_count = 1
            self.cur_measure_is_pickup = False
            self.cur_measure_is_partial = False
            self.last_tok_is_barline = True
            if not self.should_break_cross_sys_measure_loop():
                self.cross_sys_consecutive_breaks = 0
        elif tok_str in NOTEHEAD_TOKENS:
            self.in_header = False
            self.sys_has_note = True
            self.consecutive_rest_bars = 0
            self.consecutive_pure_rest_bars = 0
            self.notehead_lyr_spans = 0
            self.just_closed_multirest = False
            self.cur_measure_toks.append(tok_str)
            self.last_tok_is_barline = False
        elif tok_str == REST_BAR:
            self.in_header = False
            self.notehead_lyr_spans = 0
            self.consecutive_rest_bars += 1
            if not self.sys_has_note:
                self.sys_rest_bars += 1
            self.cur_measure_toks.append(tok_str)
            self.last_tok_is_barline = False
        elif tok_str in REST_TOKENS:
            self.in_header = False
            self.notehead_lyr_spans = 0
            if not self.sys_has_note:
                self.sys_rest_bars += 1
            self.cur_measure_toks.append(tok_str)
            self.last_tok_is_barline = False
        elif (
            tok_str in ("<multirest>", "multi-rest")
            or tok_str.startswith("multirest-")
            or tok_str.startswith("mrep-")
        ):
            self.in_header = False
            self.consecutive_rest_bars = 0
            self.consecutive_pure_rest_bars = 0
            self.sys_rest_bars = 0
            self.just_closed_multirest = False
            if tok_str in ("<multirest>", "multi-rest") or tok_str.startswith("multirest-"):
                self.cur_measure_is_multirest = True
                if tok_str.startswith("multirest-"):
                    try:
                        n_mr = int(tok_str.split("-", 1)[1])
                        if n_mr > 0:
                            self.cur_measure_multirest_count = n_mr
                    except ValueError:
                        pass
            self.cur_measure_toks.append(tok_str)
            self.last_tok_is_barline = False
        else:
            if tok_str == "<pickup>":
                self.cur_measure_is_pickup = True
            elif tok_str == "<partial_bar>":
                self.cur_measure_is_partial = True
            elif tok_str in ("<chord>", "nh-slash"):
                self.just_closed_multirest = False
            elif not self.in_header and tok_str.startswith(("clef-", "key", "time-")):
                self.just_closed_multirest = False
            if tok_str.startswith("voice-"):
                self.in_header = False
            self.cur_measure_toks.append(tok_str)
            self.last_tok_is_barline = False


def _is_all_rest_exempt_token(tok: str) -> bool:
    if not tok:
        return False
    if tok in ("<multirest>", "nh-slash", "unpitched", "<reh>", "<tempo>"):
        return True
    return (
        tok.startswith("multirest-")
        or tok.startswith("mrep-")
        or tok.startswith("volta-")
        or tok.startswith("bar-repeat-")
    )


def is_pure_all_rest_system(
    sys_tokens: Sequence[str],
    *,
    min_rest_bars: int = 2,
) -> bool:
    """Return True iff a system has zero pitched notes, zero exempt structural/percussion/repeat tokens,
    and >= ``min_rest_bars`` rest events."""
    if not sys_tokens:
        return False
    has_note = False
    n_rests = 0
    for tok in sys_tokens:
        if tok in PITCH_STEPS or _is_all_rest_exempt_token(tok):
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


def trim_verbatim_tail_measure_loop(
    tokens: Sequence[str],
    *,
    truncated: bool = False,
    min_repeat_bars: int = 5,
    max_period_bars: int = 24,
    require_truncated: bool = True,
) -> Tuple[List[str], int]:
    """Trim a verbatim multi-measure tail repeat loop (e.g. ``m26-m31 == m19-m24`` before ``max_len``).

    Conservative by design so legitimate musical repeats (2-4 bar ostinatos) are NEVER pruned:
      * Requires ``truncated=True`` (i.e. ``no_eos`` / hit ``max_len``) when ``require_truncated=True``.
      * Requires at least ``min_repeat_bars`` (default ``5``) consecutive trailing complete measures
        to match an immediately preceding block of period ``P >= min_repeat_bars`` **token-for-token**
        (after stripping only system-header declarations so cross-system tail copies also match).
      * Requires the repeated tail block to contain at least one notehead token (not empty).
      * Trims cleanly at the measure boundary (and drops any preceding ``<sys>`` separator if the
        trimmed tail begins at the start of a system, plus any dangling partial-bar tail after
        the final barline).

    Returns ``(trimmed_tokens, n_trimmed_bars)``.
    """
    tok_list = list(tokens)
    if not tok_list:
        return [], 0
    if require_truncated and not truncated:
        return tok_list, 0
    min_bars = max(1, int(min_repeat_bars))
    max_period = max(min_bars, int(max_period_bars))

    # Parse complete measures while tracking text spans and <sys> separators.
    # Each entry: (start_tok_idx, preceding_sys_sep_idx_or_None, normalized_measure_tuple)
    measures: List[Tuple[int, Optional[int], Tuple[str, ...]]] = []
    in_text_span = False
    cur_start = 0
    pending_sys_sep: Optional[int] = None
    cur_body: List[str] = []

    for idx, tok in enumerate(tok_list):
        if in_text_span:
            cur_body.append(tok)
            if tok in ("</text_span>", "</txt>"):
                in_text_span = False
            continue
        if (
            tok.startswith("<")
            and tok.endswith(">")
            and tok not in _NON_TEXT_STRUCT_TAGS
            and not tok.startswith("<schema:")
        ):
            in_text_span = True
            cur_body.append(tok)
            continue
        if tok == "<sys>":
            pending_sys_sep = idx
            cur_start = idx + 1
            cur_body = []
            continue
        if is_barline_token(tok):
            norm = _normalize_measure_for_loop(cur_body)
            measures.append((cur_start, pending_sys_sep, norm))
            pending_sys_sep = None
            cur_start = idx + 1
            cur_body = []
        else:
            cur_body.append(tok)

    n_meas = len(measures)
    if n_meas < 2 * min_bars:
        return tok_list, 0

    best_trim_len = 0
    best_period = 0
    upper_p = min(max_period, n_meas - min_bars)
    for period in range(min_bars, upper_p + 1):
        matched = 0
        while matched < n_meas - period:
            a = measures[n_meas - 1 - matched][2]
            b = measures[n_meas - 1 - matched - period][2]
            if not a or a != b:
                break
            matched += 1
        if matched >= min_bars and matched > best_trim_len:
            # Verify the repeated tail actually contains musical notehead content.
            tail_slice = measures[n_meas - matched :]
            if any(_measure_note_count(m[2]) > 0 for m in tail_slice):
                best_trim_len = matched
                best_period = period

    if best_trim_len < min_bars or best_period < min_bars:
        return tok_list, 0

    cut_meas_idx = n_meas - best_trim_len
    start_idx, sys_sep_idx, _ = measures[cut_meas_idx]
    cut_tok_idx = sys_sep_idx if sys_sep_idx is not None else start_idx
    return tok_list[:cut_tok_idx], best_trim_len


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

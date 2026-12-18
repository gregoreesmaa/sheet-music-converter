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


def _is_lyric_tag(tok: Optional[str]) -> bool:
    if not tok:
        return False
    return tok in LYRIC_OPEN_TAGS or (tok.startswith("<sys_lyr:") and tok.endswith(">"))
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
      emitted >= ``all_rest_max_bars`` rest events with zero pitched notes.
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
    suppress_single_sys_orchestral: bool = True
    single_sys_orchestral_max_sys_pred: float = 1.15
    single_sys_orchestral_min_staves: int = 12
    single_sys_orchestral_sys_penalty: float = 50.0
    max_lyrics_per_notehead: int = 0
    lyric_overrun_penalty: float = 50.0
    dedup_sys_lyr_verses: bool = False
    enforce_sys_lyr_note_cap: bool = False

    @property
    def needs_expected_sys_count(self) -> bool:
        return bool(
            self.suppress_early_eos
            or self.suppress_single_sys_orchestral
            or (self.max_sys_overrun is not None and int(self.max_sys_overrun) >= 0)
            or (self.safe_sys_ceil_overrun is not None and int(self.safe_sys_ceil_overrun) >= 0)
            or float(self.soft_sys_overrun_penalty) > 0.0
            or int(self.max_in_sys_measure_repeat) > 0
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
            or self.suppress_single_sys_orchestral
            or int(self.max_lyrics_per_notehead) > 0
            or self.dedup_sys_lyr_verses
            or self.enforce_sys_lyr_note_cap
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
        self.lyric_overrun_suppressions: int = 0
        self.notehead_lyr_spans: int = 0
        self.sys_lyr_spans: int = 0
        self.sys_lyr_onset_counts: Dict[int, int] = {}
        self.cur_sys_note_count: int = 0
        self.cur_sys_lyr_max_onset: int = -1
        self.sys_lyr_verses_seen: set[int] = set()
        self.cur_sys_lyr_verse: Optional[int] = None
        self.sys_measures: List[Tuple[str, ...]] = []
        self.cur_measure_toks: List[str] = []
        self.cur_measure_is_multirest: bool = False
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
        clone.lyric_overrun_suppressions = self.lyric_overrun_suppressions
        clone.notehead_lyr_spans = self.notehead_lyr_spans
        clone.sys_lyr_spans = self.sys_lyr_spans
        clone.sys_lyr_onset_counts = dict(self.sys_lyr_onset_counts)
        clone.cur_sys_note_count = self.cur_sys_note_count
        clone.cur_sys_lyr_max_onset = self.cur_sys_lyr_max_onset
        clone.sys_lyr_verses_seen = set(self.sys_lyr_verses_seen)
        clone.cur_sys_lyr_verse = self.cur_sys_lyr_verse
        clone.sys_measures = list(self.sys_measures)
        clone.cur_measure_toks = list(self.cur_measure_toks)
        clone.cur_measure_is_multirest = self.cur_measure_is_multirest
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

    def should_suppress_rest(self) -> bool:
        return self.should_suppress_all_rest_sys()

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

    # TEMPORARY-BAND-AID(root-cause: pre-v6_r2/iter35 consecutive bar-rest hallucination runs, sunset: iter35)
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

    # TEMPORARY-BAND-AID(root-cause: pre-v6_r2/iter35 in-system measure repetition loops, sunset: iter35)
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
        """Force </text_span> if a <sys_lyr> span repeats @onset, exceeds sys note count, or repeats a verse."""
        if not self.in_text_span or not _is_lyric_tag(self.cur_text_tag):
            return False
        cap = int(self.cfg.max_lyrics_per_notehead)
        if cap > 0 and self.sys_lyr_onset_counts and max(self.sys_lyr_onset_counts.values()) > cap:
            return True
        if (
            (cap > 0 or self.cfg.enforce_sys_lyr_note_cap)
            and self.cur_sys_note_count > 0
            and self.cur_sys_lyr_max_onset >= self.cur_sys_note_count
        ):
            return True
        if (
            (cap > 0 or self.cfg.dedup_sys_lyr_verses)
            and self.cur_sys_lyr_verse is not None
            and self.cur_sys_lyr_verse in self.sys_lyr_verses_seen
        ):
            return True
        return False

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
        if self.cfg.all_rest_penalty > 0.0 and self.should_suppress_all_rest_sys():
            for rid in rest_ids:
                penalties[int(rid)] = float(self.cfg.all_rest_penalty)
            if rest_ids:
                self.all_rest_suppressions += 1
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
                if _is_lyric_tag(self.cur_text_tag) and self.cur_sys_lyr_verse is not None:
                    self.sys_lyr_verses_seen.add(self.cur_sys_lyr_verse)
                self.in_text_span = False
                self.cur_text_tag = None
                self.cur_sys_lyr_max_onset = -1
                self.cur_sys_lyr_verse = None
            elif _is_lyric_tag(self.cur_text_tag):
                if tok_str.startswith("@") and tok_str[1:].isdigit():
                    onset_idx = int(tok_str[1:])
                    self.cur_sys_lyr_max_onset = max(self.cur_sys_lyr_max_onset, onset_idx)
                    self.sys_lyr_onset_counts[onset_idx] = (
                        self.sys_lyr_onset_counts.get(onset_idx, 0) + 1
                    )
                elif self.cur_sys_lyr_verse is None:
                    if tok_str.startswith("v=") and tok_str[2:].isdigit():
                        self.cur_sys_lyr_verse = int(tok_str[2:])
                    elif tok_str.startswith("v") and tok_str[1:].isdigit():
                        self.cur_sys_lyr_verse = int(tok_str[1:])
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
            if tok_str in LYRIC_OPEN_TAGS or tok_str.startswith("<sys_lyr:"):
                self.notehead_lyr_spans += 1
                self.cur_sys_lyr_max_onset = -1
                self.cur_sys_lyr_verse = None
                if tok_str == "<sys_lyr>" or tok_str.startswith("<sys_lyr:"):
                    self.sys_lyr_spans += 1
                    if tok_str.startswith("<sys_lyr:"):
                        inner = tok_str[len("<sys_lyr:") : -1].strip()
                        if inner.startswith("v="):
                            inner = inner[2:]
                        elif inner.startswith("v"):
                            inner = inner[1:]
                        if inner.isdigit():
                            self.cur_sys_lyr_verse = int(inner)
            self.last_tok_is_barline = False
            return
        if tok_str == "<sys>":
            if self.n_sys_sep == 0 and self.cur_measure_staves > 0:
                if self.declared_header_staves == 0 or self.staff_overrun_suppressions == 0:
                    self.sys1_staves = max(self.sys1_staves, self.cur_measure_staves)
            self.n_sys_sep += 1
            self.sys_has_note = False
            self.sys_rest_bars = 0
            self.consecutive_pure_rest_bars = 0
            self.notehead_lyr_spans = 0
            self.sys_lyr_spans = 0
            self.sys_lyr_onset_counts.clear()
            self.cur_sys_note_count = 0
            self.cur_sys_lyr_max_onset = -1
            self.sys_lyr_verses_seen.clear()
            self.cur_sys_lyr_verse = None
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
            if self.cur_measure_toks:
                if self.cur_measure_is_multirest:
                    self.consecutive_pure_rest_bars = 0
                else:
                    has_pitch = any(t in NOTEHEAD_TOKENS for t in self.cur_measure_toks)
                    has_rest = any(t in REST_TOKENS for t in self.cur_measure_toks)
                    if has_rest and not has_pitch:
                        self.consecutive_pure_rest_bars += 1
                    else:
                        self.consecutive_pure_rest_bars = 0
                self.sys_measures.append(tuple(self.cur_measure_toks))
                self.cur_measure_toks.clear()
                if self.cur_measure_is_pickup or self.cur_measure_is_partial:
                    pass  # 0 for <pickup>, +0 for <partial_bar>
                elif self.cur_measure_is_multirest:
                    self.doc_measure += max(1, int(self.cur_measure_multirest_count))
                else:
                    self.doc_measure += 1
            self.cur_measure_is_multirest = False
            self.cur_measure_multirest_count = 1
            self.cur_measure_is_pickup = False
            self.cur_measure_is_partial = False
            self.last_tok_is_barline = True
        elif tok_str in NOTEHEAD_TOKENS:
            self.in_header = False
            self.sys_has_note = True
            self.cur_sys_note_count += 1
            self.consecutive_pure_rest_bars = 0
            self.notehead_lyr_spans = 0
            self.cur_measure_toks.append(tok_str)
            self.last_tok_is_barline = False
        elif tok_str == REST_BAR:
            self.in_header = False
            self.notehead_lyr_spans = 0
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
            self.consecutive_pure_rest_bars = 0
            self.sys_rest_bars = 0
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
            if tok_str.startswith("voice-"):
                self.in_header = False
            self.cur_measure_toks.append(tok_str)
            self.last_tok_is_barline = False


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


_SYS_Y_NON_MUSICAL_TOKENS = frozenset(
    {
        "",
        "<bos>",
        "<eos>",
        "<pad>",
        "<sys>",
        "<schema:v1>",
        "<schema:v2a>",
        "<schema:full>",
    }
)


def extract_sys_y_norms_from_trace(
    seq_ids: Sequence[int],
    sys_y_by_pos: Sequence[Optional[float]],
    *,
    id_to_tok: Dict[int, str],
    bos_id: int,
    eos_id: int,
    pad_id: int,
    sys_id: int,
    close_prev_state_id: Optional[int] = None,
) -> Optional[List[float]]:
    """Extract one normalized ``y_center`` per emitted musical system from a decoder trace.

    Matches ``train_uni_v2.build_sys_y_targets`` indexing:
      - ``sys_y_by_pos[p]`` holds ``SysYHead(h[p])`` when ``seq_ids[p]`` was fed as
        decoder input (``p = 0`` for ``<bos>`` system 0, and each ``<sys>`` position
        ``p`` for subsequent systems).
      - Handles optional ``<prev_state>...</prev_state>`` prefixes and leading ``<sys>``
        tokens before the first musical token without emitting phantom systems.
    """
    if not seq_ids or not sys_y_by_pos:
        return None
    start_idx = 0
    cur_anchor_pos = 0
    if close_prev_state_id is not None:
        cps_id = int(close_prev_state_id)
        for idx, tid in enumerate(seq_ids):
            if int(tid) == cps_id:
                start_idx = idx + 1
                cur_anchor_pos = idx
                break

    anchors: List[int] = []
    has_musical = False
    for pos in range(start_idx, len(seq_ids)):
        tid = int(seq_ids[pos])
        if tid == int(pad_id) or tid == int(eos_id):
            continue
        if tid == int(bos_id) and pos == start_idx:
            cur_anchor_pos = pos
            continue
        if tid == int(sys_id):
            if has_musical:
                anchors.append(cur_anchor_pos)
                has_musical = False
            cur_anchor_pos = pos
            continue
        tok_s = str(id_to_tok.get(tid, "")).strip()
        if tok_s in _SYS_Y_NON_MUSICAL_TOKENS or tok_s.startswith("<schema:"):
            continue
        has_musical = True

    if has_musical:
        anchors.append(cur_anchor_pos)
    if not anchors:
        return None

    out: List[float] = []
    n_trace = len(sys_y_by_pos)
    for ap in anchors:
        raw_val: Optional[float] = None
        if 0 <= ap < n_trace and sys_y_by_pos[ap] is not None:
            raw_val = sys_y_by_pos[ap]
        elif ap > 0 and (ap - 1) < n_trace and sys_y_by_pos[ap - 1] is not None:
            raw_val = sys_y_by_pos[ap - 1]
        if raw_val is None:
            return None
        v = float(raw_val)
        if not math.isfinite(v):
            return None
        out.append(v)
    return out


def validate_sys_y_norms(
    raw: Any,
    *,
    expected_n_systems: int = 0,
    min_band_height: float = 0.02,
) -> Optional[List[Any]]:
    """Validate normalized ``sys_y_norms`` (center floats or ``(y_top, y_bot)`` pairs).

    Checks:
      - Non-empty, finite, all coordinates within ``[0.0, 1.0]``.
      - Count matches ``expected_n_systems`` when ``expected_n_systems > 0``.
      - Strictly monotonically ordered top-to-bottom.
      - Band height (or center separation for multi-system pages) ``> min_band_height``.
    Returns ``None`` on any degenerate or mismatched prediction so callers can
    safely fall back to image-projection estimation.
    """
    if raw is None:
        return None
    obj = raw
    if hasattr(obj, "detach"):
        obj = obj.detach()
    if hasattr(obj, "cpu"):
        obj = obj.cpu()
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if isinstance(obj, tuple):
        obj = list(obj)
    if not isinstance(obj, list) or not obj:
        return None
    # Unwrap accidental batch-1 tensor/list shapes like [[0.2, 0.7]]
    if len(obj) == 1 and isinstance(obj[0], list) and (len(obj[0]) != 2 or isinstance(obj[0][0], list)):
        obj = obj[0]
        if not obj:
            return None

    exp_n = int(expected_n_systems or 0)
    if exp_n > 0 and len(obj) != exp_n:
        return None

    first = obj[0]
    if isinstance(first, (list, tuple)):
        bands: List[Tuple[float, float]] = []
        for item in obj:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                return None
            try:
                y0 = float(item[0])
                y1 = float(item[1])
            except (TypeError, ValueError):
                return None
            if not (math.isfinite(y0) and math.isfinite(y1)):
                return None
            if y0 < 0.0 or y1 > 1.0 or y1 <= y0 + float(min_band_height):
                return None
            bands.append((y0, y1))
        for k in range(len(bands) - 1):
            c_prev = 0.5 * (bands[k][0] + bands[k][1])
            c_next = 0.5 * (bands[k + 1][0] + bands[k + 1][1])
            if not (bands[k + 1][0] > bands[k][0] and bands[k + 1][1] > bands[k][1] and c_next > c_prev):
                return None
        return bands

    centers: List[float] = []
    for item in obj:
        if isinstance(item, (list, tuple)):
            return None
        try:
            yc = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(yc) or yc < 0.0 or yc > 1.0:
            return None
        centers.append(yc)

    for k in range(len(centers) - 1):
        if centers[k + 1] <= centers[k] + float(min_band_height):
            return None
    return centers

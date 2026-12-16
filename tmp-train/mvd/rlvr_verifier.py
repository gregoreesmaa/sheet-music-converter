"""Pure-CPU verifiable-reward scorer for UniOMR v2 GRPO (EXP-L1).

Computes deterministic, sub-millisecond sequence-level beKern rewards directly
from token IDs (zero subprocesses, zero torch dependency):

    R(hyp, ref) = 0.45 * tok_lcs
                + 0.30 * bar_note_f1
                + 0.15 * sys_completeness
                - 0.10 * rbe_penalty
                - 0.15 * staff_drop_penalty
                - tail_bar_loop_penalty
                - multirest_double_emit_penalty
                - sys_count_alignment_penalty
                - span_balance_penalty
                - spine_collapse_penalty
                - staff_count_consistency_penalty

where:
  - ``tok_lcs``: exact bit-parallel F1-normalized Longest Common Subsequence
    on cleaned token IDs (``2 * LCS / (|hyp| + |ref|)``).
  - ``bar_note_f1``: Needleman-Wunsch DP measure-aligned per-measure pitched-note
    multiset F1 (respecting ``<staff>``, ``dot``, and ``chord``; resilient to
    single dropped/inserted barlines).
  - ``sys_completeness``: ``I[n_sys_hyp == n_sys_ref] * max(0, 1 - |m_hyp - m_ref| / max(m_ref, 1))``.
  - ``rbe_penalty``: ``min(1.0, max(0, rest_hyp - rest_ref) / 10.0)`` (excess
    ``bar-rest`` / ``rest`` flood over GT).
  - ``staff_drop_penalty``: ``1.0`` if multi-staff GT (``max_voice_ref > 1``)
    suffers ``max_voice_hyp < max_voice_ref``, else ``0.0``.
  - ``tail_bar_loop_penalty``: ``min(0.60, 0.15 * net_excess_looped_bars) + (0.0 if hit_eos else 0.20)``
    detecting repeating bar-level cycles of period ``k in 1..6`` (exact or
    fuzzy token-overlap >= 0.90, including unpitched percussion and rest bars)
    beyond natural 2x musical repeats, plus truncation penalty when ``not hit_eos``.
  - ``multirest_double_emit_penalty``: ``min(0.50, 0.25 * violations)`` for
    inline ``bar-rest`` inside a ``<multirest> multirest-N`` bar, trailing
    pure-rest bars immediately after ``multirest-N`` (up to ``N-1``), or
    degenerate ``multirest-1``.
  - ``sys_count_alignment_penalty``: when optional ``sys_count_pred >= 0.5`` is
    provided, ``min(0.40, 0.16 * excess_sys)`` for phantom extra systems or
    ``min(0.40, 0.12 * missing_sys)`` for dropped systems.
  - ``span_balance_penalty``: ``min(0.20, 0.04 * (unclosed_spans + orphan_closers))``
    for mismatched or unclosed beKern open/close span pairs (tuplets, slurs,
    hairpins, ``<txt>`` / Layer-3 ``</text_span>`` text blocks, ottavas/15ma,
    pedals, trill-lines, glissandi, and generic ``*-open`` / ``*-close`` pairs).
  - ``spine_collapse_penalty``: ``min(0.45, 0.20 * collapsed_spines)`` penalizing
    multi-staff (``>= 2`` staves) empty-spine collapse (a staff emitting ``0``
    pitched/unpitched notes across all systems while sibling staves are dense,
    excluding legitimate tacet staves present in ``ref_toks``) and whole-staff
    drops relative to ``ref_toks``.
  - ``staff_count_consistency_penalty``: ``min(0.36, 0.12 * net_drift)``
    penalizing intra-page staff-count drift across consecutive systems (e.g.
    ``4 -> 2`` mid-page staff drop on non-cutaway scores; ``0.0`` when
    ``ref_toks`` is a matching cutaway score).
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    "score_bekern_rollout",
    "compute_grpo_advantages",
    "compute_tail_bar_loop_penalty",
    "compute_multirest_double_emit_penalty",
    "compute_sys_count_alignment_penalty",
    "compute_span_balance_penalty",
    "compute_spine_collapse_penalty",
    "compute_staff_count_consistency_penalty",
]

Id2Tok = Union[Mapping[int, str], Sequence[str]]

_SPECIAL_SKIP = frozenset(("<pad>", "<bos>", "PAD", "BOS"))
_SPECIAL_EOS = frozenset(("<eos>", "EOS"))
_SYS_TOKENS = frozenset(("<sys>", "SYS"))

_STEPS = frozenset(("A", "B", "C", "D", "E", "F", "G"))
_OCTAVES = frozenset(("-1", "0", "1", "2", "3", "4", "5", "6", "7", "8"))
_ALTERS = frozenset(("a-2", "a-1", "a1", "a2"))
_DURATIONS = frozenset(
    ("breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th")
)
_REST_TOKENS = frozenset(("bar-rest", "rest"))
_CHORD_TOKENS = frozenset(("chord", "<chord>"))
_STAFF_SEP = "<staff>"
_DOT_TOKEN = "dot"
_MULTIREST_TAG = "<multirest>"
_HEADER_EXACT = frozenset(("<part>", "<staff-def>", "<transpose>"))
_EMPTY_COUNTER: Counter = Counter()

# Penalty constants
_BAR_LOOP_MAX_PERIOD = 6
_BAR_LOOP_SIM_THRESHOLD = 0.90
_BAR_LOOP_PER_EXCESS_BAR = 0.15
_BAR_LOOP_CAP = 0.60
_NO_EOS_PENALTY = 0.20

_MULTIREST_PER_VIOLATION = 0.25
_MULTIREST_CAP = 0.50

_SYS_COUNT_PHANTOM_WEIGHT = 0.16
_SYS_COUNT_MISSING_WEIGHT = 0.12
_SYS_COUNT_CAP = 0.40

_SPAN_BALANCE_PER_ISSUE = 0.04
_SPAN_BALANCE_CAP = 0.20

_SPINE_COLLAPSE_MIN_SIBLING_NOTES = 4
_SPINE_COLLAPSE_MIN_BARS = 2
_SPINE_COLLAPSE_PER_SPINE = 0.20
_SPINE_COLLAPSE_CAP = 0.45

_STAFF_CONSISTENCY_PER_DRIFT = 0.12
_STAFF_CONSISTENCY_CAP = 0.36

_LAYER3_TEXT_OPENS = frozenset(
    ("<part_name>", "<sys_lyr>", "<sys_lyr", "<harm>", "<tempo>", "<dir>", "<reh>", "<fb>")
)
_LAYER3_BOUNDARY_EXACT = frozenset(
    ("<part>", "<staff-def>", "<group>", "<staff>", "<transpose>")
)
_HAIRPIN_UNNUM_OPENS = frozenset(
    ("hairpin-cresc-start", "hairpin-dim-start", "hairpin-cresc-open", "hairpin-dim-open")
)
_HAIRPIN_UNNUM_CLOSES = frozenset(("hairpin-stop", "hairpin-close"))

# Page-scoped paired spans (may legitimately cross <sys>, flushed at end of sequence):
# Maps token -> (family_key, is_open)
_PAGE_SPAN_TOKENS: Dict[str, Tuple[str, bool]] = {
    "trill-line-open": ("trill-line", True),
    "trill-line-close": ("trill-line", False),
    "gliss-open": ("gliss", True),
    "gliss-close": ("gliss", False),
    "ottava-8va": ("ottava", True),
    "ottava-8vb": ("ottava", True),
    "ottava-stop": ("ottava", False),
    "8va-open": ("ottava", True),
    "8vb-open": ("ottava", True),
    "8va-close": ("ottava", False),
    "8vb-close": ("ottava", False),
    "15ma-open": ("ottava-15", True),
    "15mb-open": ("ottava-15", True),
    "15ma-close": ("ottava-15", False),
    "15mb-close": ("ottava-15", False),
    "15-stop": ("ottava-15", False),
    "pedal-start": ("pedal", True),
    "pedal-open": ("pedal", True),
    "pedal-stop": ("pedal", False),
    "pedal-close": ("pedal", False),
    "pedal-sost-open": ("pedal-sost", True),
    "pedal-sost-close": ("pedal-sost", False),
    "pedal-uc-open": ("pedal-uc", True),
    "pedal-uc-close": ("pedal-uc", False),
    "beam-open": ("beam", True),
    "beam-close": ("beam", False),
    "tie-open": ("tie", True),
    "tie-close": ("tie", False),
}


def _lookup_tok(tid: int, id2tok: Id2Tok) -> str:
    if isinstance(id2tok, Mapping):
        return str(id2tok.get(tid, ""))
    if 0 <= tid < len(id2tok):
        return str(id2tok[tid])
    return ""


def _to_int_list(seq: Any) -> List[int]:
    if hasattr(seq, "tolist"):
        seq = seq.tolist()
    return [int(x) for x in seq]


def _clean_sequence_with_eos(
    token_ids: Sequence[int], id2tok: Id2Tok
) -> Tuple[List[int], List[str], bool]:
    """Strip ``<pad>``/``<bos>`` and truncate at first ``<eos>`` (exclusive).

    Also returns ``hit_eos`` indicating whether an EOS token was encountered.
    """
    clean_ids: List[int] = []
    clean_toks: List[str] = []
    hit_eos = False
    for tid in _to_int_list(token_ids):
        tok = _lookup_tok(tid, id2tok)
        if tok in _SPECIAL_EOS:
            hit_eos = True
            break
        if tok in _SPECIAL_SKIP or not tok:
            continue
        clean_ids.append(tid)
        clean_toks.append(tok)
    return clean_ids, clean_toks, hit_eos


def _clean_sequence(
    token_ids: Sequence[int], id2tok: Id2Tok
) -> Tuple[List[int], List[str]]:
    """Strip ``<pad>``/``<bos>`` and truncate at first ``<eos>`` (exclusive)."""
    clean_ids, clean_toks, _ = _clean_sequence_with_eos(token_ids, id2tok)
    return clean_ids, clean_toks


def _bit_parallel_lcs_len(a: Sequence[int], b: Sequence[int]) -> int:
    """Exact bit-parallel LCS length (Allison-Dix / Hyyro) using Python big-int bitsets.

    Runs in O(|b| * |a| / 64) C-level word ops (~1 ms for 3,000-token sequences).
    """
    m = len(a)
    n = len(b)
    if m == 0 or n == 0:
        return 0
    if m > n:
        a, b = b, a
        m, n = n, m

    pos_mask: Dict[int, int] = {}
    bit = 1
    for tok in a:
        pos_mask[tok] = pos_mask.get(tok, 0) | bit
        bit <<= 1

    s = 0
    for tok in b:
        p = pos_mask.get(tok, 0)
        if p:
            u = s | p
            v = (s << 1) | 1
            s = u & ~(u - v)
    return s.bit_count()


def _is_barline(tok: str) -> bool:
    return tok == "bar" or (tok.startswith("bar-") and tok != "bar-rest")


def _parse_voice_idx(tok: str) -> int:
    if tok.startswith("voice-"):
        suffix = tok[6:]
        if suffix.isdigit():
            return int(suffix)
    return 0


def _parse_bekern_structure(
    toks: Sequence[str],
) -> Tuple[int, List[Counter], int, int]:
    """Single-pass O(T) structural parse of a cleaned beKern token sequence.

    Returns ``(n_sys, measures, rest_count, max_voice)`` where each element of
    ``measures`` is a ``Counter`` of
    ``(staff, voice, step, octave, alter, dur, n_dots, is_chord)`` tuples,
    respecting ``<staff>`` separators, augmentation ``dot`` tokens, and
    ``chord`` / ``<chord>`` markers.
    """
    n_toks = len(toks)
    if n_toks == 0:
        return 0, [], 0, 0

    n_sys = 1
    rest_count = 0
    max_voice = 1
    cur_staff = 1
    cur_voice = 1
    cur_dur = ""
    pending_dots = 0
    is_chord = False
    measures: List[Counter] = []
    cur_bar: Counter = Counter()
    bar_has_any = False

    i = 0
    while i < n_toks:
        tok = toks[i]
        if tok in _SYS_TOKENS:
            n_sys += 1
            if bar_has_any:
                measures.append(cur_bar)
                cur_bar = Counter()
                bar_has_any = False
            cur_staff = 1
            cur_voice = 1
            cur_dur = ""
            pending_dots = 0
            is_chord = False
            i += 1
            continue

        if _is_barline(tok):
            measures.append(cur_bar)
            cur_bar = Counter()
            bar_has_any = False
            cur_staff = 1
            cur_voice = 1
            cur_dur = ""
            pending_dots = 0
            is_chord = False
            i += 1
            continue

        if tok == _STAFF_SEP:
            cur_staff += 1
            cur_voice = 1
            cur_dur = ""
            pending_dots = 0
            is_chord = False
            bar_has_any = True
            i += 1
            continue

        v_idx = _parse_voice_idx(tok)
        if v_idx > 0:
            cur_voice = v_idx
            if v_idx > max_voice:
                max_voice = v_idx
            cur_dur = ""
            pending_dots = 0
            is_chord = False
            bar_has_any = True
            i += 1
            continue

        if tok in _REST_TOKENS:
            rest_count += 1
            bar_has_any = True
            pending_dots = 0
            is_chord = False
            i += 1
            if tok == "rest":
                if i < n_toks and toks[i] in _DURATIONS:
                    i += 1
                while i < n_toks and toks[i] == _DOT_TOKEN:
                    i += 1
            continue

        if tok in _CHORD_TOKENS:
            is_chord = True
            pending_dots = 0
            bar_has_any = True
            i += 1
            continue

        if tok in _DURATIONS:
            cur_dur = tok
            pending_dots = 0
            bar_has_any = True
            i += 1
            continue

        if tok == _DOT_TOKEN:
            pending_dots += 1
            bar_has_any = True
            i += 1
            continue

        if tok in _STEPS and (i + 1) < n_toks and toks[i + 1] in _OCTAVES:
            step = tok
            octave = toks[i + 1]
            alter = ""
            n_dots = pending_dots
            j = i + 2
            if j < n_toks and toks[j] in _ALTERS:
                alter = toks[j]
                j += 1
            while j < n_toks and toks[j] == _DOT_TOKEN:
                n_dots += 1
                j += 1
            cur_bar[(cur_staff, cur_voice, step, octave, alter, cur_dur, n_dots, is_chord)] += 1
            pending_dots = 0
            is_chord = False
            bar_has_any = True
            i = j
            continue

        bar_has_any = True
        i += 1

    if bar_has_any:
        measures.append(cur_bar)

    return n_sys, measures, rest_count, max_voice


def _compute_bar_note_f1(
    hyp_bars: Sequence[Counter], ref_bars: Sequence[Counter]
) -> float:
    """Needleman-Wunsch DP measure-aligned per-bar pitched-note multiset F1.

    Finds the maximum total true-positive note count over all order-preserving
    1-to-1 alignments between ``hyp_bars`` and ``ref_bars``:
        ``dp[i][j] = max(dp[i-1][j], dp[i][j-1], dp[i-1][j-1] + tp(i-1, j-1))``
    so a single dropped or inserted barline in bar 1 no longer crashes F1 across
    all downstream measures. Runs in ``< 1 ms`` per full page in pure Python via
    empty-bar filtering, an inverted note index, and rolling 2-row DP.
    """
    h_bars = [c for c in hyp_bars if c]
    r_bars = [c for c in ref_bars if c]

    total_hyp = sum(sum(c.values()) for c in h_bars)
    total_ref = sum(sum(c.values()) for c in r_bars)
    if total_hyp == 0 and total_ref == 0:
        return 1.0
    if total_hyp == 0 or total_ref == 0:
        return 0.0

    m = len(h_bars)
    n = len(r_bars)

    # Inverted index: note_key -> list of (ref_bar_idx, ref_count)
    ref_inv: Dict[Any, List[Tuple[int, int]]] = {}
    for j, cr in enumerate(r_bars):
        for note, rc in cr.items():
            lst = ref_inv.get(note)
            if lst is None:
                ref_inv[note] = [(j, rc)]
            else:
                lst.append((j, rc))

    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    use_band = (m * n) > 50000
    band = max(48, abs(m - n) + 48) if use_band else n

    for i, ch in enumerate(h_bars):
        hits: Dict[int, int] = {}
        for note, cnt in ch.items():
            postings = ref_inv.get(note)
            if postings is not None:
                for j, rc in postings:
                    add = cnt if cnt < rc else rc
                    prev_h = hits.get(j)
                    hits[j] = add if prev_h is None else prev_h + add

        if not hits:
            # Zero overlap with any ref bar -> row is identical to prev
            continue

        if use_band:
            center = (i * n) // m
            j_lo = max(0, center - band)
            j_hi = min(n, center + band + 1)
            if j_lo > 0:
                curr[j_lo] = prev[j_lo]
            else:
                curr[0] = 0
            for j in range(j_lo, j_hi):
                best = prev[j + 1]
                left = curr[j]
                if left > best:
                    best = left
                h = hits.get(j)
                if h is not None:
                    diag = prev[j] + h
                    if diag > best:
                        best = diag
                curr[j + 1] = best
            if j_hi < n:
                tail_best = curr[j_hi]
                for j in range(j_hi, n):
                    pj = prev[j + 1]
                    if pj > tail_best:
                        tail_best = pj
                    curr[j + 1] = tail_best
        else:
            curr[0] = 0
            for j in range(n):
                best = prev[j + 1]
                left = curr[j]
                if left > best:
                    best = left
                h = hits.get(j)
                if h is not None:
                    diag = prev[j] + h
                    if diag > best:
                        best = diag
                curr[j + 1] = best

        prev, curr = curr, prev

    best_tp = prev[n]
    return (2.0 * best_tp) / float(total_hyp + total_ref)


def _is_header_token(tok: str) -> bool:
    if tok in _HEADER_EXACT:
        return True
    return (
        tok.startswith("<schema:")
        or tok.startswith("clef-")
        or tok.startswith("key+")
        or tok.startswith("key-")
        or tok.startswith("time-")
    )


def _parse_multirest_count(tok: str) -> Optional[int]:
    if tok.startswith("multirest-"):
        suffix = tok[10:]
        if suffix.isdigit():
            return int(suffix)
    elif tok.isdigit():
        return int(tok)
    return None


def _extract_system_bars(
    toks: Sequence[str],
) -> Tuple[List[List[Tuple[Tuple[str, ...], Counter, int]]], bool]:
    """Split cleaned tokens into per-system lists of normalized non-empty bars.

    Each bar is represented as ``(norm_toks_tuple, Counter(norm_toks), len(norm_toks))``
    preserving pitched notes, unpitched percussion, rests, voices, staves, and
    multirests while stripping page/system header metadata tokens.
    Also returns ``last_bar_closed`` (True if the final bar ended on a barline).
    """
    systems: List[List[Tuple[Tuple[str, ...], Counter, int]]] = [[]]
    cur_bar: List[str] = []
    last_bar_closed = True

    for tok in toks:
        if tok in _SYS_TOKENS:
            if cur_bar:
                t_bar = tuple(cur_bar)
                systems[-1].append((t_bar, Counter(t_bar), len(t_bar)))
                cur_bar = []
            systems.append([])
            last_bar_closed = True
            continue
        if _is_barline(tok):
            if cur_bar:
                t_bar = tuple(cur_bar)
                systems[-1].append((t_bar, Counter(t_bar), len(t_bar)))
                cur_bar = []
            last_bar_closed = True
            continue
        if _is_header_token(tok):
            continue
        cur_bar.append(tok)
        last_bar_closed = False

    if cur_bar:
        t_bar = tuple(cur_bar)
        systems[-1].append((t_bar, Counter(t_bar), len(t_bar)))

    return systems, last_bar_closed


def _bars_similar(
    a: Tuple[Tuple[str, ...], Counter, int],
    b: Tuple[Tuple[str, ...], Counter, int],
    threshold: float = _BAR_LOOP_SIM_THRESHOLD,
) -> bool:
    if a[0] == b[0]:
        return True
    total = a[2] + b[2]
    if total == 0:
        return True
    # Fast length-ratio lower bound before Counter intersection
    min_len = a[2] if a[2] < b[2] else b[2]
    if (2.0 * min_len) / float(total) < threshold:
        return False
    ca, cb = a[1], b[1]
    if len(ca) > len(cb):
        ca, cb = cb, ca
    inter = 0
    for k, v in ca.items():
        bv = cb.get(k)
        if bv:
            inter += v if v < bv else bv
    return (2.0 * inter) / float(total) >= threshold


def _max_tail_excess_for_bars(
    bars: Sequence[Tuple[Tuple[str, ...], Counter, int]],
    max_period: int = _BAR_LOOP_MAX_PERIOD,
    sim_threshold: float = _BAR_LOOP_SIM_THRESHOLD,
) -> int:
    """Return max excess repeated bars at the tail over periods ``k in 1..max_period``.

    A natural 2x repeat (``2 * k`` bars) yields ``0`` excess bars.
    """
    n = len(bars)
    if n < 3:
        return 0
    best_excess = 0
    upper_k = min(max_period, (n - 1) // 2)
    for k in range(1, upper_k + 1):
        matched_pairs = 0
        idx = n - 1
        while idx - k >= 0 and _bars_similar(bars[idx], bars[idx - k], sim_threshold):
            matched_pairs += 1
            idx -= 1
        excess = matched_pairs - k
        if excess > best_excess:
            best_excess = excess
    return best_excess


def _count_tail_loop_excess_bars(
    toks: Sequence[str],
    max_period: int = _BAR_LOOP_MAX_PERIOD,
    sim_threshold: float = _BAR_LOOP_SIM_THRESHOLD,
) -> int:
    """Compute excess tail-looped bars across the page and per-system tails."""
    systems, last_bar_closed = _extract_system_bars(toks)
    page_bars = [b for sys_b in systems for b in sys_b]

    page_excess = _max_tail_excess_for_bars(page_bars, max_period, sim_threshold)
    if (not last_bar_closed) and len(page_bars) >= 4:
        # Guard against mid-bar truncation at max_len masking an underlying loop
        trimmed_excess = _max_tail_excess_for_bars(
            page_bars[:-1], max_period, sim_threshold
        )
        if trimmed_excess > page_excess:
            page_excess = trimmed_excess

    sys_excess_sum = 0
    last_nonempty_sys = -1
    for s_idx, sys_b in enumerate(systems):
        if sys_b:
            last_nonempty_sys = s_idx
    for s_idx, sys_b in enumerate(systems):
        if not sys_b:
            continue
        se = _max_tail_excess_for_bars(sys_b, max_period, sim_threshold)
        if s_idx == last_nonempty_sys and (not last_bar_closed) and len(sys_b) >= 4:
            se_trim = _max_tail_excess_for_bars(sys_b[:-1], max_period, sim_threshold)
            if se_trim > se:
                se = se_trim
        sys_excess_sum += se

    return page_excess if page_excess >= sys_excess_sum else sys_excess_sum


def compute_tail_bar_loop_penalty(
    toks: Sequence[str],
    *,
    hit_eos: bool = True,
    ref_toks: Optional[Sequence[str]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Compute tail bar-loop + missing-EOS truncation penalty.

    Detects repeating bar-level cycles of period ``k in 1..6`` at the tail of
    each system and the full page (exact or multiset token-overlap >= 0.90,
    including unpitched percussion and rest bars). Natural 2x musical repeats
    incur zero penalty. Excess looped bars beyond ``ref_toks`` (if provided)
    are penalized at ``0.15`` per bar (capped at ``0.60``), plus ``0.20`` when
    ``not hit_eos``.
    """
    hyp_excess = _count_tail_loop_excess_bars(toks)
    ref_excess = _count_tail_loop_excess_bars(ref_toks) if ref_toks is not None else 0
    net_excess = max(0, hyp_excess - ref_excess)

    bar_loop_penalty = min(_BAR_LOOP_CAP, _BAR_LOOP_PER_EXCESS_BAR * float(net_excess))
    no_eos_penalty = 0.0 if hit_eos else _NO_EOS_PENALTY
    total_penalty = bar_loop_penalty + no_eos_penalty

    return float(total_penalty), {
        "tail_bar_loop_penalty": float(total_penalty),
        "bar_loop_penalty": float(bar_loop_penalty),
        "bar_loop_excess_bars": float(net_excess),
        "no_eos_penalty": float(no_eos_penalty),
        "hit_eos": 1.0 if hit_eos else 0.0,
    }


def _bar_has_note_or_multirest(bar_toks: Sequence[str]) -> bool:
    n = len(bar_toks)
    for i, tok in enumerate(bar_toks):
        if tok == _MULTIREST_TAG or tok.startswith("multirest-"):
            return True
        if tok == "unpitched":
            return True
        if tok in _STEPS and (i + 1) < n and bar_toks[i + 1] in _OCTAVES:
            return True
    return False


def _is_pure_rest_bar(bar_toks: Sequence[str]) -> bool:
    if not bar_toks:
        return False
    has_rest = any(tok in _REST_TOKENS for tok in bar_toks)
    if not has_rest:
        return False
    return not _bar_has_note_or_multirest(bar_toks)


def _count_multirest_violations(toks: Sequence[str]) -> int:
    """Count raw multirest double-emission & degenerate ``multirest-1`` violations."""
    systems, _ = _extract_system_bars(toks)
    bars = [b[0] for sys_b in systems for b in sys_b]
    if not bars:
        return 0

    violations = 0
    n_bars = len(bars)
    for b_idx, bar_toks in enumerate(bars):
        mr_counts: List[int] = []
        has_inline_bar_rest = False
        i = 0
        m = len(bar_toks)
        while i < m:
            tok = bar_toks[i]
            if tok == _MULTIREST_TAG:
                if i + 1 < m:
                    cnt = _parse_multirest_count(bar_toks[i + 1])
                    if cnt is not None:
                        mr_counts.append(cnt)
                        i += 2
                        continue
                i += 1
                continue
            if tok.startswith("multirest-"):
                cnt = _parse_multirest_count(tok)
                if cnt is not None:
                    mr_counts.append(cnt)
                i += 1
                continue
            if tok == "bar-rest":
                has_inline_bar_rest = True
            i += 1

        if not mr_counts:
            continue

        # 1. Degenerate multirest-1 (or <= 0)
        for cnt in mr_counts:
            if cnt <= 1:
                violations += 1

        # 2. Inline bar-rest in the same bar as <multirest> multirest-N
        if has_inline_bar_rest:
            violations += 1

        # 3. Immediately following pure-rest bars up to max(N) - 1
        max_n = max(mr_counts)
        if max_n >= 2:
            limit = min(n_bars, b_idx + max_n)
            for nxt in range(b_idx + 1, limit):
                if _is_pure_rest_bar(bars[nxt]):
                    violations += 1
                else:
                    break

    return int(violations)


def compute_multirest_double_emit_penalty(
    toks: Sequence[str],
    ref_toks: Optional[Sequence[str]] = None,
) -> Tuple[float, int]:
    """Detect ``<multirest> multirest-N`` double-emissions and degenerate ``multirest-1``.

    Counts violations for:
      1. Degenerate ``multirest-N`` with ``N <= 1``.
      2. Inline ``bar-rest`` emitted inside the same bar as ``<multirest> multirest-N``.
      3. Pure-rest bars immediately following a ``multirest-N`` bar (up to ``N - 1`` bars).

    When ``ref_toks`` is provided, only net excess violations
    ``max(0, hyp_violations - ref_violations)`` are penalized so exact-GT rollouts
    always receive ``0.0`` penalty.

    Returns ``(penalty, violation_count)`` with ``penalty = min(0.50, 0.25 * violations)``.
    """
    hyp_violations = _count_multirest_violations(toks)
    if ref_toks is not None:
        ref_violations = _count_multirest_violations(ref_toks)
        violations = max(0, hyp_violations - ref_violations)
    else:
        violations = hyp_violations
    penalty = min(_MULTIREST_CAP, _MULTIREST_PER_VIOLATION * float(violations))
    return float(penalty), int(violations)


def compute_sys_count_alignment_penalty(
    n_sys_hyp: int,
    sys_count_pred: Optional[float] = None,
) -> float:
    """Compute smooth system-count alignment penalty against encoder ``sys_count_pred``.

    Returns ``0.0`` when ``sys_count_pred`` is ``None``, non-finite, or ``< 0.5``.
    Phantom extra systems (``n_sys_hyp > round(sys_count_pred)``) carry extra
    weight (``0.16``/sys) relative to dropped systems (``0.12``/sys), both
    capped at ``0.40``.
    """
    if sys_count_pred is None:
        return 0.0
    pred_f = float(sys_count_pred)
    if (not math.isfinite(pred_f)) or pred_f < 0.5:
        return 0.0
    target_sys = max(1, int(round(pred_f)))
    diff = int(n_sys_hyp) - target_sys
    if diff == 0:
        return 0.0
    if diff > 0:
        return float(min(_SYS_COUNT_CAP, _SYS_COUNT_PHANTOM_WEIGHT * float(diff)))
    return float(min(_SYS_COUNT_CAP, _SYS_COUNT_MISSING_WEIGHT * float(-diff)))


def _is_l3_text_open(tok: str) -> bool:
    return tok in _LAYER3_TEXT_OPENS or tok.startswith("<sys_lyr:")


def _count_span_balance_issues(
    toks: Sequence[str],
) -> Tuple[int, int]:
    """Count raw ``(unclosed_spans, orphan_closers)`` in a cleaned beKern token stream."""
    if not toks:
        return 0, 0

    unclosed_spans = 0
    orphan_closers = 0
    cur_staff = 1
    cur_voice = 1
    in_txt = False
    in_l3_span: Optional[str] = None

    open_tups: Dict[Tuple[int, int], int] = {}
    open_slurs: Dict[Tuple[int, int, str], int] = {}
    open_hairpins: Dict[Tuple[int, str], bool] = {}
    open_page_spans: Dict[Tuple[int, str], int] = {}

    for tok in toks:
        if in_txt:
            if tok == "</txt>":
                in_txt = False
                continue
            if tok in _SYS_TOKENS or tok == _STAFF_SEP or _is_barline(tok):
                in_txt = False
                unclosed_spans += 1
                # Fall through to process boundary token
            else:
                continue

        if in_l3_span is not None:
            if tok == "</text_span>":
                in_l3_span = None
                continue
            is_l3_boundary = (
                tok in _SYS_TOKENS
                or _is_l3_text_open(tok)
                or tok in _LAYER3_BOUNDARY_EXACT
                or tok.startswith("<schema:")
                or (in_l3_span == "part_name" and _is_barline(tok))
            )
            if is_l3_boundary:
                in_l3_span = None
                unclosed_spans += 1
                # Fall through to process boundary token
            else:
                continue

        if tok == "<txt>":
            in_txt = True
            continue
        if tok == "</txt>":
            orphan_closers += 1
            continue
        if _is_l3_text_open(tok):
            in_l3_span = "part_name" if tok == "<part_name>" else "other"
            continue
        if tok == "</text_span>":
            orphan_closers += 1
            continue

        if tok in _SYS_TOKENS:
            if open_tups:
                unclosed_spans += sum(open_tups.values())
                open_tups.clear()
            # Slurs and hairpins may legitimately span across <sys> boundaries
            # (like _PAGE_SPAN_TOKENS); only flush them at EOF.
            cur_staff = 1
            cur_voice = 1
            continue

        if _is_barline(tok):
            if open_tups:
                unclosed_spans += sum(open_tups.values())
                open_tups.clear()
            cur_staff = 1
            cur_voice = 1
            continue

        if tok == _STAFF_SEP:
            if open_tups:
                unclosed_spans += sum(open_tups.values())
                open_tups.clear()
            cur_staff += 1
            cur_voice = 1
            continue

        v_idx = _parse_voice_idx(tok)
        if v_idx > 0:
            cur_voice = v_idx
            continue

        # Tuplets
        if (
            tok == "tup-open"
            or tok == "tuplet-start"
            or tok.startswith("tup-open-")
            or tok.startswith("tuplet-start-")
        ):
            tkey = (cur_staff, cur_voice)
            open_tups[tkey] = open_tups.get(tkey, 0) + 1
            continue
        if tok == "tup-close" or tok == "tuplet-stop":
            tkey = (cur_staff, cur_voice)
            cnt = open_tups.get(tkey, 0)
            if cnt > 0:
                open_tups[tkey] = cnt - 1
            else:
                orphan_closers += 1
            continue

        # Slurs (unnumbered and numbered slur-N-open / slur-N-close)
        if tok == "slur-start" or tok == "slur-open":
            skey = (cur_staff, cur_voice, "")
            open_slurs[skey] = open_slurs.get(skey, 0) + 1
            continue
        if tok == "slur-stop" or tok == "slur-close":
            skey = (cur_staff, cur_voice, "")
            cnt = open_slurs.get(skey, 0)
            if cnt > 0:
                open_slurs[skey] = cnt - 1
            else:
                orphan_closers += 1
            continue
        if tok.startswith("slur-"):
            if tok.endswith("-open"):
                num_s = tok[5:-5]
                if num_s.isdigit():
                    skey = (cur_staff, cur_voice, num_s)
                    open_slurs[skey] = open_slurs.get(skey, 0) + 1
                    continue
            elif tok.endswith("-close"):
                num_s = tok[5:-6]
                if num_s.isdigit():
                    skey = (cur_staff, cur_voice, num_s)
                    cnt = open_slurs.get(skey, 0)
                    if cnt > 0:
                        open_slurs[skey] = cnt - 1
                    else:
                        orphan_closers += 1
                    continue

        # Hairpins (unnumbered and numbered hairpin-N-cresc/dim/close/stop)
        if tok.startswith("hairpin-"):
            if tok in _HAIRPIN_UNNUM_OPENS:
                hkey = (cur_staff, "")
                if open_hairpins.get(hkey, False):
                    unclosed_spans += 1
                open_hairpins[hkey] = True
                continue
            if tok in _HAIRPIN_UNNUM_CLOSES:
                hkey = (cur_staff, "")
                if open_hairpins.get(hkey, False):
                    open_hairpins[hkey] = False
                else:
                    orphan_closers += 1
                continue
            rest_hp = tok[8:]
            dash_idx = rest_hp.find("-")
            if dash_idx > 0:
                num_h = rest_hp[:dash_idx]
                kind_h = rest_hp[dash_idx + 1 :]
                if num_h.isdigit():
                    hkey = (cur_staff, num_h)
                    if kind_h in ("cresc", "dim"):
                        if open_hairpins.get(hkey, False):
                            unclosed_spans += 1
                        open_hairpins[hkey] = True
                        continue
                    if kind_h in ("close", "stop"):
                        if open_hairpins.get(hkey, False):
                            open_hairpins[hkey] = False
                        else:
                            orphan_closers += 1
                        continue

        # Known page-scoped paired spans
        spec = _PAGE_SPAN_TOKENS.get(tok)
        if spec is not None:
            fam, is_open = spec
            pkey = (cur_staff, fam)
            if is_open:
                open_page_spans[pkey] = open_page_spans.get(pkey, 0) + 1
            else:
                cnt = open_page_spans.get(pkey, 0)
                if cnt > 0:
                    open_page_spans[pkey] = cnt - 1
                else:
                    orphan_closers += 1
            continue

        # Generic fallback for any other *-open / *-close span pair
        if tok.endswith("-open") and len(tok) > 5:
            pkey = (cur_staff, tok[:-5])
            open_page_spans[pkey] = open_page_spans.get(pkey, 0) + 1
            continue
        if tok.endswith("-close") and len(tok) > 6:
            pkey = (cur_staff, tok[:-6])
            cnt = open_page_spans.get(pkey, 0)
            if cnt > 0:
                open_page_spans[pkey] = cnt - 1
            else:
                orphan_closers += 1
            continue

    # End-of-sequence flush
    if in_txt:
        unclosed_spans += 1
    if in_l3_span is not None:
        unclosed_spans += 1
    if open_tups:
        unclosed_spans += sum(open_tups.values())
    if open_slurs:
        unclosed_spans += sum(open_slurs.values())
    if open_hairpins:
        unclosed_spans += sum(1 for is_open in open_hairpins.values() if is_open)
    if open_page_spans:
        unclosed_spans += sum(open_page_spans.values())

    return int(unclosed_spans), int(orphan_closers)


def compute_span_balance_penalty(
    toks: Sequence[str],
    ref_toks: Optional[Sequence[str]] = None,
) -> Tuple[float, int, int]:
    """Count unclosed spans and orphan closers in a cleaned beKern token stream.

    Mirrors ``mscz-rs`` lenient-decode span tracking in O(T) pure Python:
      - Tuplets (``tup-open`` / ``tup-open-*`` / ``tuplet-start*`` vs
        ``tup-close`` / ``tuplet-stop``): scoped per ``(staff, voice)`` within
        a measure (auto-closed at barline, ``<staff>``, ``<sys>``, or EOF).
      - Slurs (``slur-start`` / ``slur-open`` vs ``slur-stop`` / ``slur-close``,
        and numbered ``slur-N-open`` / ``slur-N-close``): scoped per
        ``(staff, voice)`` across ``<sys>`` boundaries (auto-closed at EOF).
      - Hairpins (``hairpin-cresc-start`` / ``hairpin-dim-start`` / ``*-open``
        vs ``hairpin-stop`` / ``hairpin-close``, and numbered
        ``hairpin-N-cresc`` / ``hairpin-N-dim`` vs ``hairpin-N-close`` / ``-stop``):
        scoped per ``staff`` across ``<sys>`` boundaries (re-opening while open
        counts the prior span as unclosed; auto-closed at EOF).
      - Text blocks: ``<txt>`` / ``</txt>`` (auto-closed at barline, ``<staff>``,
        ``<sys>``, or EOF) and Layer-3 text spans (``<part_name>``, ``<sys_lyr>``,
        ``<harm>``, ``<tempo>``, ``<dir>``, ``<reh>``, ``<fb>`` vs ``</text_span>``).
      - Page-scoped paired spans (``trill-line-open``/``-close``,
        ``gliss-open``/``-close``, ``ottava-8va``/``8vb``/``-stop``,
        ``8va-open``/``-close``, ``15ma-open``/``-close``, ``pedal-*``,
        ``beam-open``/``-close``, ``tie-open``/``-close``, and any other
        ``*-open`` / ``*-close`` pair): scoped per ``staff`` across the page
        (auto-closed at EOF).

    When ``ref_toks`` is provided, only net excess issues
    ``max(0, hyp_issues - ref_issues)`` are penalized so exact-GT rollouts
    (including legitimate cross-page unclosed spans) always receive ``0.0`` penalty.

    Returns ``(penalty, unclosed_spans, orphan_closers)`` with
    ``penalty = min(0.20, 0.04 * net_issues)``.
    """
    hyp_unclosed, hyp_orphans = _count_span_balance_issues(toks)
    if ref_toks is not None:
        ref_unclosed, ref_orphans = _count_span_balance_issues(ref_toks)
        net_unclosed = max(0, hyp_unclosed - ref_unclosed)
        net_orphans = max(0, hyp_orphans - ref_orphans)
        net_issues = max(0, (hyp_unclosed + hyp_orphans) - (ref_unclosed + ref_orphans))
    else:
        net_unclosed = hyp_unclosed
        net_orphans = hyp_orphans
        net_issues = hyp_unclosed + hyp_orphans

    penalty = min(
        _SPAN_BALANCE_CAP,
        _SPAN_BALANCE_PER_ISSUE * float(net_issues),
    )
    return float(penalty), int(net_unclosed), int(net_orphans)


def _parse_staff_spine_stats(
    toks: Sequence[str],
) -> Tuple[List[int], int, Dict[int, int], Dict[int, int], int]:
    """Single-pass O(T) parser for per-system staff counts and per-staff note/rest totals.

    Returns ``(sys_staves, max_staves, staff_notes, staff_rests, n_bars_total)`` where:
      - ``sys_staves`` is the effective staff count for each non-empty system on the page.
      - ``max_staves`` is ``max(sys_staves, default=0)``.
      - ``staff_notes[k]`` counts pitched (``STEP OCTAVE``) and ``unpitched`` noteheads on
        1-indexed staff ``k`` across the entire page.
      - ``staff_rests[k]`` counts ``bar-rest``, ``rest``, and ``<multirest>``/``multirest-*``
        events on 1-indexed staff ``k`` across the entire page.
      - ``n_bars_total`` is the total number of non-empty musical measures across the page.
    """
    n_toks = len(toks)
    if n_toks == 0:
        return [], 0, {}, {}, 0

    sys_staves: List[int] = []
    staff_notes: Dict[int, int] = {}
    staff_rests: Dict[int, int] = {}
    n_bars_total = 0

    cur_staff = 1
    cur_bar_max_staff = 1
    cur_bar_has_music = False
    sys_bar_staves: List[int] = []
    sys_header_staves = 0

    i = 0
    while i < n_toks:
        tok = toks[i]
        if tok in _SYS_TOKENS:
            if cur_bar_has_music:
                sys_bar_staves.append(cur_bar_max_staff)
                n_bars_total += 1
            if sys_bar_staves:
                sys_staves.append(max(sys_bar_staves))
            elif sys_header_staves > 0:
                sys_staves.append(sys_header_staves)
            cur_staff = 1
            cur_bar_max_staff = 1
            cur_bar_has_music = False
            sys_bar_staves = []
            sys_header_staves = 0
            i += 1
            continue

        if _is_barline(tok):
            if cur_bar_has_music:
                sys_bar_staves.append(cur_bar_max_staff)
                n_bars_total += 1
            cur_staff = 1
            cur_bar_max_staff = 1
            cur_bar_has_music = False
            i += 1
            continue

        if tok == "<staff-def>":
            sys_header_staves += 1
            i += 1
            continue

        if tok == _STAFF_SEP:
            cur_staff += 1
            if cur_staff > cur_bar_max_staff:
                cur_bar_max_staff = cur_staff
            cur_bar_has_music = True
            i += 1
            continue

        if tok == "unpitched":
            staff_notes[cur_staff] = staff_notes.get(cur_staff, 0) + 1
            cur_bar_has_music = True
            if (
                (i + 2) < n_toks
                and toks[i + 1] in _STEPS
                and toks[i + 2] in _OCTAVES
            ):
                i += 3
            else:
                i += 1
            continue

        if tok in _STEPS and (i + 1) < n_toks and toks[i + 1] in _OCTAVES:
            staff_notes[cur_staff] = staff_notes.get(cur_staff, 0) + 1
            cur_bar_has_music = True
            i += 2
            continue

        if tok in _REST_TOKENS:
            staff_rests[cur_staff] = staff_rests.get(cur_staff, 0) + 1
            cur_bar_has_music = True
            i += 1
            if tok == "rest":
                if i < n_toks and toks[i] in _DURATIONS:
                    i += 1
                while i < n_toks and toks[i] == _DOT_TOKEN:
                    i += 1
            continue

        if tok == _MULTIREST_TAG or tok.startswith("multirest-"):
            staff_rests[cur_staff] = staff_rests.get(cur_staff, 0) + 1
            cur_bar_has_music = True
            if (
                tok == _MULTIREST_TAG
                and (i + 1) < n_toks
                and _parse_multirest_count(toks[i + 1]) is not None
            ):
                i += 2
            else:
                i += 1
            continue

        if _parse_voice_idx(tok) > 0 or tok in _DURATIONS:
            cur_bar_has_music = True
        i += 1

    if cur_bar_has_music:
        sys_bar_staves.append(cur_bar_max_staff)
        n_bars_total += 1
    if sys_bar_staves:
        sys_staves.append(max(sys_bar_staves))
    elif sys_header_staves > 0:
        sys_staves.append(sys_header_staves)

    max_staves = max(sys_staves) if sys_staves else 0
    return sys_staves, max_staves, staff_notes, staff_rests, n_bars_total


def _empty_spine_indices(
    max_staves: int,
    staff_notes: Mapping[int, int],
    n_bars: int,
) -> set[int]:
    """Return 1-indexed staff numbers that have 0 noteheads while sibling staves are dense."""
    if max_staves < 2 or n_bars < _SPINE_COLLAPSE_MIN_BARS:
        return set()
    max_sibling_notes = max(staff_notes.values(), default=0)
    if max_sibling_notes < _SPINE_COLLAPSE_MIN_SIBLING_NOTES:
        return set()
    return {
        s_idx
        for s_idx in range(1, max_staves + 1)
        if staff_notes.get(s_idx, 0) == 0
    }


def compute_spine_collapse_penalty(
    toks: Sequence[str],
    *,
    ref_toks: Optional[Sequence[str]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Penalize multi-staff empty-spine collapse and whole-staff drops.

    Catches two structural collapse modes on multi-staff (``>= 2`` staves) scores:
      1. **Empty-spine collapse** (e.g. ``berceuse-heroique`` / ``lindaraja`` where
         ``P1`` emits 0 pitched notes / 100% rests across all systems while sibling
         staves are dense with noteheads). Legitimate tacet parts present in
         ``ref_toks`` are excluded so clean tacet scores incur ``0.0`` penalty.
      2. **Whole-staff drop** when ``ref_toks`` is provided with ``max_staves_ref >= 2``
         and ``max_staves_hyp < max_staves_ref`` (e.g. 3->2 or 7->3 staff collapse
         where every remaining staff uses ``voice-1``).

    Single-staff scores always receive ``0.0`` penalty.
    Returns ``(penalty, metrics)`` with ``penalty = min(0.45, 0.20 * collapsed_spines)``.
    """
    _, max_staves_hyp, staff_notes_hyp, _, n_bars_hyp = _parse_staff_spine_stats(toks)
    hyp_empty = _empty_spine_indices(max_staves_hyp, staff_notes_hyp, n_bars_hyp)

    dropped_staves = 0
    max_staves_ref = 0
    if ref_toks is not None and len(ref_toks) > 0:
        _, max_staves_ref, staff_notes_ref, _, n_bars_ref = _parse_staff_spine_stats(ref_toks)
        ref_empty = _empty_spine_indices(max_staves_ref, staff_notes_ref, n_bars_ref)
        if max_staves_hyp == max_staves_ref:
            excess_empty = len(hyp_empty - ref_empty)
        else:
            excess_empty = max(0, len(hyp_empty) - len(ref_empty))
        if max_staves_ref >= 2 and max_staves_hyp < max_staves_ref:
            dropped_staves = max_staves_ref - max_staves_hyp
    else:
        excess_empty = len(hyp_empty)

    collapsed_spines = excess_empty + dropped_staves
    penalty = min(
        _SPINE_COLLAPSE_CAP,
        _SPINE_COLLAPSE_PER_SPINE * float(collapsed_spines),
    )
    return float(penalty), {
        "spine_collapse_penalty": float(penalty),
        "collapsed_spines": float(collapsed_spines),
        "empty_spines_hyp": float(len(hyp_empty)),
        "dropped_staves": float(dropped_staves),
        "max_staves_hyp": float(max_staves_hyp),
        "max_staves_ref": float(max_staves_ref),
    }


def _staff_count_drift_steps(sys_staves: Sequence[int]) -> int:
    if len(sys_staves) < 2 or max(sys_staves, default=0) <= 1:
        return 0
    drift = 0
    for idx in range(1, len(sys_staves)):
        drift += abs(sys_staves[idx] - sys_staves[idx - 1])
    return drift


def compute_staff_count_consistency_penalty(
    toks: Sequence[str],
    *,
    ref_toks: Optional[Sequence[str]] = None,
) -> Tuple[float, int]:
    """Penalize intra-page staff-count drift across consecutive systems.

    Catches mid-page staff-count drops or expansions (e.g. ``4 -> 2`` parts on
    ``photo-debussy-lindaraja``). Returns ``0.0`` on single-staff scores,
    single-system pages, consistent multi-staff pages, and valid cutaway scores
    whose cross-system staff-count transitions match ``ref_toks``.

    Returns ``(penalty, net_drift)`` with ``penalty = min(0.36, 0.12 * net_drift)``.
    """
    hyp_sys_staves, _, _, _, _ = _parse_staff_spine_stats(toks)
    hyp_drift = _staff_count_drift_steps(hyp_sys_staves)
    if hyp_drift == 0:
        return 0.0, 0

    ref_drift = 0
    if ref_toks is not None and len(ref_toks) > 0:
        ref_sys_staves, _, _, _, _ = _parse_staff_spine_stats(ref_toks)
        ref_drift = _staff_count_drift_steps(ref_sys_staves)

    net_drift = max(0, hyp_drift - ref_drift)
    penalty = min(
        _STAFF_CONSISTENCY_CAP,
        _STAFF_CONSISTENCY_PER_DRIFT * float(net_drift),
    )
    return float(penalty), int(net_drift)


def score_bekern_rollout(
    hyp_ids: Sequence[int],
    ref_ids: Sequence[int],
    id2tok: Id2Tok,
    sys_count_pred: Optional[float] = None,
    hit_eos: Optional[bool] = None,
) -> Tuple[float, Dict[str, float]]:
    """Score one autoregressive rollout ``hyp_ids`` against ground-truth ``ref_ids``.

    Returns ``(reward, metrics)`` where:
      ``reward = 0.45*tok_lcs + 0.30*bar_note_f1 + 0.15*sys_completeness
                 - 0.10*rbe_penalty - 0.15*staff_drop_penalty
                 - tail_bar_loop_penalty - multirest_double_emit_penalty
                 - sys_count_alignment_penalty - span_balance_penalty
                 - spine_collapse_penalty - staff_count_consistency_penalty``
    """
    hyp_clean_ids, hyp_toks, inferred_eos = _clean_sequence_with_eos(hyp_ids, id2tok)
    ref_clean_ids, ref_toks, _ = _clean_sequence_with_eos(ref_ids, id2tok)
    effective_hit_eos = inferred_eos if hit_eos is None else bool(hit_eos)

    # 1. Exact token LCS F1
    n_h = len(hyp_clean_ids)
    n_r = len(ref_clean_ids)
    if n_h == 0 and n_r == 0:
        tok_lcs = 1.0
    elif n_h == 0 or n_r == 0:
        tok_lcs = 0.0
    else:
        lcs_len = _bit_parallel_lcs_len(hyp_clean_ids, ref_clean_ids)
        tok_lcs = (2.0 * lcs_len) / float(n_h + n_r)

    # 2. Structural parse (systems, per-bar pitched notes, rests, max voice)
    n_sys_hyp, hyp_bars, rest_hyp, max_voice_hyp = _parse_bekern_structure(hyp_toks)
    n_sys_ref, ref_bars, rest_ref, max_voice_ref = _parse_bekern_structure(ref_toks)

    m_hyp = len(hyp_bars)
    m_ref = len(ref_bars)

    # 3. Per-measure pitched-note multiset F1
    bar_note_f1 = _compute_bar_note_f1(hyp_bars, ref_bars)

    # 4. System completeness: I[n_sys_hyp == n_sys_ref] * max(0, 1 - |m_hyp - m_ref| / max(m_ref, 1))
    if n_sys_hyp == n_sys_ref:
        sys_completeness = max(0.0, 1.0 - abs(m_hyp - m_ref) / float(max(m_ref, 1)))
    else:
        sys_completeness = 0.0

    # 5. Excess rest-flood penalty (RBE)
    rbe_excess = max(0, rest_hyp - rest_ref)
    rbe_penalty = min(1.0, float(rbe_excess) / 10.0)

    # 6. Multi-staff voice-drop penalty
    staff_drop_penalty = (
        1.0 if (max_voice_ref > 1 and max_voice_hyp < max_voice_ref) else 0.0
    )

    # 7. Tail bar-loop + missing-EOS truncation penalty
    tail_bar_loop_penalty, loop_metrics = compute_tail_bar_loop_penalty(
        hyp_toks,
        hit_eos=effective_hit_eos,
        ref_toks=ref_toks,
    )

    # 8. Multirest double-emission & degenerate multirest-1 penalty
    multirest_double_emit_penalty, multirest_violations = (
        compute_multirest_double_emit_penalty(hyp_toks, ref_toks=ref_toks)
    )

    # 9. Smooth encoder sys_count_pred alignment penalty
    sys_count_alignment_penalty = compute_sys_count_alignment_penalty(
        n_sys_hyp, sys_count_pred=sys_count_pred
    )

    # 10. Span balance penalty (unclosed spans & orphan closers)
    span_balance_penalty, unclosed_spans, orphan_closers = (
        compute_span_balance_penalty(hyp_toks, ref_toks=ref_toks)
    )

    # 11. Multi-staff empty-spine collapse & whole-staff drop penalty
    spine_collapse_penalty, spine_metrics = compute_spine_collapse_penalty(
        hyp_toks,
        ref_toks=ref_toks,
    )

    # 12. Intra-page cross-system staff-count consistency penalty
    staff_count_consistency_penalty, staff_count_drift = (
        compute_staff_count_consistency_penalty(
            hyp_toks,
            ref_toks=ref_toks,
        )
    )

    reward = (
        0.45 * tok_lcs
        + 0.30 * bar_note_f1
        + 0.15 * sys_completeness
        - 0.10 * rbe_penalty
        - 0.15 * staff_drop_penalty
        - tail_bar_loop_penalty
        - multirest_double_emit_penalty
        - sys_count_alignment_penalty
        - span_balance_penalty
        - spine_collapse_penalty
        - staff_count_consistency_penalty
    )

    metrics: Dict[str, float] = {
        "reward": float(reward),
        "tok_lcs": float(tok_lcs),
        "bar_note_f1": float(bar_note_f1),
        "sys_completeness": float(sys_completeness),
        "rbe_penalty": float(rbe_penalty),
        "staff_drop_penalty": float(staff_drop_penalty),
        "tail_bar_loop_penalty": float(tail_bar_loop_penalty),
        "bar_loop_penalty": float(loop_metrics["bar_loop_penalty"]),
        "bar_loop_excess_bars": float(loop_metrics["bar_loop_excess_bars"]),
        "no_eos_penalty": float(loop_metrics["no_eos_penalty"]),
        "hit_eos": float(loop_metrics["hit_eos"]),
        "multirest_double_emit_penalty": float(multirest_double_emit_penalty),
        "multirest_violations": float(multirest_violations),
        "sys_count_alignment_penalty": float(sys_count_alignment_penalty),
        "span_balance_penalty": float(span_balance_penalty),
        "unclosed_spans": float(unclosed_spans),
        "orphan_closers": float(orphan_closers),
        "spine_collapse_penalty": float(spine_collapse_penalty),
        "collapsed_spines": float(spine_metrics["collapsed_spines"]),
        "empty_spines_hyp": float(spine_metrics["empty_spines_hyp"]),
        "dropped_staves": float(spine_metrics["dropped_staves"]),
        "max_staves_hyp": float(spine_metrics["max_staves_hyp"]),
        "max_staves_ref": float(spine_metrics["max_staves_ref"]),
        "staff_count_consistency_penalty": float(staff_count_consistency_penalty),
        "staff_count_drift": float(staff_count_drift),
        "n_sys_hyp": float(n_sys_hyp),
        "n_sys_ref": float(n_sys_ref),
        "m_hyp": float(m_hyp),
        "m_ref": float(m_ref),
        "rest_hyp": float(rest_hyp),
        "rest_ref": float(rest_ref),
        "max_voice_hyp": float(max_voice_hyp),
        "max_voice_ref": float(max_voice_ref),
    }
    return float(reward), metrics


def compute_grpo_advantages(rewards: Sequence[float]) -> List[float]:
    """Compute group-normalized GRPO advantages; returns zeros if ``std < 1e-6``."""
    n = len(rewards)
    if n == 0:
        return []
    vals = [float(r) for r in rewards]
    mean_r = sum(vals) / float(n)
    var_r = sum((r - mean_r) ** 2 for r in vals) / float(n)
    std_r = math.sqrt(var_r)
    if (not math.isfinite(std_r)) or std_r < 1e-6:
        return [0.0] * n
    return [(r - mean_r) / std_r for r in vals]

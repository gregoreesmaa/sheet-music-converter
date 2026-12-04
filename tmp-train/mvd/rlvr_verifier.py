"""Pure-CPU verifiable-reward scorer for UniOMR v2 GRPO (EXP-L1).

Computes deterministic, sub-millisecond sequence-level beKern rewards directly
from token IDs (zero subprocesses, zero torch dependency):

    R(hyp, ref) = 0.45 * tok_lcs
                + 0.30 * bar_note_f1
                + 0.15 * sys_completeness
                - 0.10 * rbe_penalty
                - 0.15 * staff_drop_penalty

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
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

__all__ = [
    "score_bekern_rollout",
    "compute_grpo_advantages",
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
_EMPTY_COUNTER: Counter = Counter()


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


def _clean_sequence(
    token_ids: Sequence[int], id2tok: Id2Tok
) -> Tuple[List[int], List[str]]:
    """Strip ``<pad>``/``<bos>`` and truncate at first ``<eos>`` (exclusive)."""
    clean_ids: List[int] = []
    clean_toks: List[str] = []
    for tid in _to_int_list(token_ids):
        tok = _lookup_tok(tid, id2tok)
        if tok in _SPECIAL_EOS:
            break
        if tok in _SPECIAL_SKIP or not tok:
            continue
        clean_ids.append(tid)
        clean_toks.append(tok)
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


def score_bekern_rollout(
    hyp_ids: Sequence[int],
    ref_ids: Sequence[int],
    id2tok: Id2Tok,
) -> Tuple[float, Dict[str, float]]:
    """Score one autoregressive rollout ``hyp_ids`` against ground-truth ``ref_ids``.

    Returns ``(reward, metrics)`` where:
      ``reward = 0.45*tok_lcs + 0.30*bar_note_f1 + 0.15*sys_completeness
                 - 0.10*rbe_penalty - 0.15*staff_drop_penalty``
    """
    hyp_clean_ids, hyp_toks = _clean_sequence(hyp_ids, id2tok)
    ref_clean_ids, ref_toks = _clean_sequence(ref_ids, id2tok)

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

    reward = (
        0.45 * tok_lcs
        + 0.30 * bar_note_f1
        + 0.15 * sys_completeness
        - 0.10 * rbe_penalty
        - 0.15 * staff_drop_penalty
    )

    metrics: Dict[str, float] = {
        "reward": float(reward),
        "tok_lcs": float(tok_lcs),
        "bar_note_f1": float(bar_note_f1),
        "sys_completeness": float(sys_completeness),
        "rbe_penalty": float(rbe_penalty),
        "staff_drop_penalty": float(staff_drop_penalty),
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

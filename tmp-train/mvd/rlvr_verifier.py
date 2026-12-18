"""Pure-CPU verifiable-reward scorer for UniOMR v2 GRPO (EXP-L1).

Computes deterministic, sub-millisecond sequence-level beKern rewards directly
from token IDs (zero subprocesses, zero torch dependency):

    R(hyp, ref) = 0.45 * tok_lcs
                + 0.30 * bar_note_f1
                + 0.15 * sys_completeness
                + 0.10 * r_meter
                + 0.12 * expr_l3_f1   (when ref_toks has Layer-2/3 expressive tokens)
                - 0.10 * rbe_penalty
                - 0.15 * staff_drop_penalty
                - tail_bar_loop_penalty
                - multirest_double_emit_penalty
                - sys_count_alignment_penalty
                - span_balance_penalty
                - spine_collapse_penalty
                - staff_count_consistency_penalty
                - transpose_mismatch_penalty
                - header_explosion_penalty
                - ngram_spam_penalty
                - cross_system_dup_penalty

For empty/negative-control references (``ref_toks`` has zero non-schema music
tokens), ``R = +1.0`` for clean abstention and ``R = -1.0`` for any hallucinated
music tokens.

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
    "compute_r_meter",
    "compute_expr_music_f1",
    "compute_l3_text_f1",
    "compute_expr_l3_f1",
    "compute_dense_prm_token_rewards",
    "compute_tail_bar_loop_penalty",
    "compute_multirest_double_emit_penalty",
    "compute_sys_count_alignment_penalty",
    "compute_span_balance_penalty",
    "compute_spine_collapse_penalty",
    "compute_staff_count_consistency_penalty",
    "compute_transpose_mismatch_penalty",
    "compute_header_explosion_penalty",
    "compute_ngram_spam_penalty",
    "compute_cross_system_dup_penalty",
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
_DUR_BEATS: Dict[str, float] = {
    "breve": 8.0,
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
    "128th": 0.03125,
}
_METER_TOL = 0.05
_R_METER_WEIGHT = 0.10
_EXPR_L3_WEIGHT = 0.12
_EXPR_MUSIC_SPLIT_WEIGHT = 0.08
_L3_TEXT_SPLIT_WEIGHT = 0.04

# Closed-set musical expression tokens (dynamics, articulations, hairpins, slurs, <dir>, etc.)
_EXPR_MUSIC_EXACT = frozenset(
    (
        "fermata",
        "trill",
        "stacc",
        "staccatissimo",
        "accent",
        "tenuto",
        "marcato",
        "turn",
        "turn-inv",
        "ped",
        "breath",
        "caesura",
        "harmonics",
        "arp-up",
        "arp-down",
        "arp-non",
        "15-stop",
        "<dir>",
    )
)
_EXPR_MUSIC_PREFIXES = (
    "dyn-",
    "hairpin-",
    "slur-",
    "art-",
    "orn-",
    "mordent-",
    "trill-",
    "pedal-",
    "ottava-",
    "8va-",
    "8vb-",
    "15ma-",
    "15mb-",
    "gliss-",
    "grace-",
    "nav-",
    "tempo-",
    "tremolo-",
    "fing-",
)
_L3_TEXT_EXACT = frozenset(("<txt>", "</txt>", "</text_span>"))
_L3_TEXT_PREFIXES = ("lyr-", "@", "v=")
_EXPR_L23_EXACT = _EXPR_MUSIC_EXACT | _L3_TEXT_EXACT
_EXPR_L23_PREFIXES = _EXPR_MUSIC_PREFIXES + ("lyr-",)
try:
    import bekern_full as _bf_mod  # type: ignore[import-not-found]
    _BF_EXPR_L2_TOKENS: frozenset[str] = frozenset(
        tok
        for tok, tid in _bf_mod.FULL_TOKEN_TO_ID.items()
        if _bf_mod.TOKEN_LAYER_ID[tid] == 2
    )
    _BF_L3_TEXT_TOKENS: frozenset[str] = frozenset(
        tok
        for tok, tid in _bf_mod.FULL_TOKEN_TO_ID.items()
        if _bf_mod.TOKEN_LAYER_ID[tid] == 3 and tok != "<dir>"
    )
    _BF_EXPR_L23_TOKENS: frozenset[str] = _BF_EXPR_L2_TOKENS | _BF_L3_TEXT_TOKENS | frozenset(("<dir>",))
except Exception:
    _BF_EXPR_L2_TOKENS = frozenset()
    _BF_L3_TEXT_TOKENS = frozenset()
    _BF_EXPR_L23_TOKENS = frozenset()
_REST_TOKENS = frozenset(("bar-rest", "rest"))
_CHORD_TOKENS = frozenset(("chord", "<chord>"))
_STAFF_SEP = "<staff>"
_DOT_TOKEN = "dot"
_MULTIREST_TAG = "<multirest>"
_HEADER_EXACT = frozenset(
    (
        "<part>",
        "<staff-def>",
        "<transpose>",
        "<group>",
        "</group>",
        "brace",
        "bracket",
        "barline",
        "<part_name>",
    )
)
_EMPTY_COUNTER: Counter = Counter()

_STEP_TO_SEMITONE: Dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}
_ALTER_TO_SEMITONE: Dict[str, int] = {
    "": 0,
    "a-2": -2,
    "a-1": -1,
    "a1": 1,
    "a2": 2,
}
_CHROMATIC_PC_TO_STEP_ALTER: Tuple[Tuple[str, str], ...] = (
    ("C", ""),
    ("C", "a1"),
    ("D", ""),
    ("D", "a1"),
    ("E", ""),
    ("F", ""),
    ("F", "a1"),
    ("G", ""),
    ("G", "a1"),
    ("A", ""),
    ("A", "a1"),
    ("B", ""),
)

# Penalty constants
_BAR_LOOP_MAX_PERIOD = 12
_BAR_LOOP_SIM_THRESHOLD = 0.90
_BAR_LOOP_PER_EXCESS_BAR = 0.15
_BAR_LOOP_CAP = 0.60
_BAR_RUN_MIN_LEN = 4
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
_SPINE_PARTIAL_PER_EXCESS_REST_BAR = 0.08
_SPINE_PARTIAL_MIN_REF_NOTES = 4
_SPINE_PARTIAL_NOTE_RATIO = 0.30
_SPINE_UNREF_BAR_REST_FRAC = 0.65
_SPINE_UNREF_MEDIAN_NOTE_RATIO = 0.15
_SPINE_COLLAPSE_CAP = 0.45

_STAFF_CONSISTENCY_PER_DRIFT = 0.12
_STAFF_CONSISTENCY_CAP = 0.36

_TRANSPOSE_MISMATCH_PER_STAFF = 0.25
_TRANSPOSE_MISMATCH_CAP = 0.50

_HEADER_EXPLOSION_PER_EXCESS = 0.12
_HEADER_EXPLOSION_CAP = 0.45

_NGRAM_SPAM_ALLOWANCE = 3
_NGRAM_SPAM_PER_EXCESS = 0.08
_NGRAM_SPAM_CAP = 0.60

_CROSS_SYS_DUP_MIN_LEN = 40
_CROSS_SYS_DUP_SIM_THRESHOLD = 0.90
_CROSS_SYS_DUP_PER_PAIR = 0.30
_CROSS_SYS_DUP_CAP = 0.60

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


def _is_signed_int(tok: str) -> bool:
    if not tok:
        return False
    if tok[0] in ("+", "-"):
        return len(tok) > 1 and tok[1:].isdigit()
    return tok.isdigit()


def _parse_transpose_at(
    toks: Sequence[str], idx: int
) -> Optional[Tuple[int, int, int]]:
    """Parse ``<transpose> dia chr [oct]`` at ``idx`` -> ``(dia_tot, chr_tot, tok_len)``."""
    n = len(toks)
    if (
        idx + 2 < n
        and toks[idx] == "<transpose>"
        and _is_signed_int(toks[idx + 1])
        and _is_signed_int(toks[idx + 2])
    ):
        dia = int(toks[idx + 1])
        chrom = int(toks[idx + 2])
        if idx + 3 < n and _is_signed_int(toks[idx + 3]):
            oct_chg = int(toks[idx + 3])
            return dia + 7 * oct_chg, chrom + 12 * oct_chg, 4
        return dia, chrom, 3
    return None


def _apply_chromatic_shift(
    step: str, octave: str, alter: str, chr_shift: int
) -> Tuple[str, str, str]:
    """Shift a written ``(step, octave, alter)`` by ``chr_shift`` semitones to sounding pitch."""
    if chr_shift == 0:
        return step, octave, alter
    midi = (
        (int(octave) + 1) * 12
        + _STEP_TO_SEMITONE[step]
        + _ALTER_TO_SEMITONE.get(alter, 0)
        + chr_shift
    )
    s_oct = str((midi // 12) - 1)
    s_step, s_alt = _CHROMATIC_PC_TO_STEP_ALTER[midi % 12]
    return s_step, s_oct, s_alt


def _extract_staff_transposes(toks: Sequence[str]) -> Dict[int, Tuple[int, int]]:
    """Extract active per-staff ``(dia, chr)`` transpositions (1-indexed staff)."""
    n_toks = len(toks)
    if n_toks == 0 or "<transpose>" not in toks:
        return {}
    staff_tr: Dict[int, Tuple[int, int]] = {}
    in_sys_hdr = True
    hdr_staff_idx = 0
    saw_part_since_sdef = False
    cur_staff = 1
    in_l3 = False
    i = 0
    while i < n_toks:
        tok = toks[i]
        if in_l3:
            if tok == "</text_span>":
                in_l3 = False
                i += 1
                continue
            if tok in _SYS_TOKENS or tok in _LAYER3_BOUNDARY_EXACT or tok.startswith("<schema:"):
                in_l3 = False
            else:
                i += 1
                continue
        if _is_l3_text_open(tok):
            in_l3 = True
            i += 1
            continue
        if tok in _SYS_TOKENS:
            in_sys_hdr = True
            hdr_staff_idx = 0
            saw_part_since_sdef = False
            cur_staff = 1
            i += 1
            continue
        if _is_barline(tok):
            in_sys_hdr = False
            cur_staff = 1
            i += 1
            continue
        if tok == "<part>":
            if in_sys_hdr:
                saw_part_since_sdef = True
            i += 1
            continue
        if tok == "<staff-def>":
            if in_sys_hdr:
                hdr_staff_idx += 1
                saw_part_since_sdef = False
            i += 1
            continue
        if tok == "<transpose>":
            parsed = _parse_transpose_at(toks, i)
            if parsed is not None:
                dia, chrom, tlen = parsed
                if in_sys_hdr:
                    target_staff = (
                        hdr_staff_idx + 1
                        if saw_part_since_sdef
                        else max(1, hdr_staff_idx)
                    )
                else:
                    target_staff = cur_staff
                staff_tr[target_staff] = (dia, chrom)
                i += tlen
                continue
            i += 1
            continue
        if tok == _STAFF_SEP:
            in_sys_hdr = False
            cur_staff += 1
            i += 1
            continue
        if not _is_header_token(tok):
            in_sys_hdr = False
        i += 1
    return staff_tr


def compute_transpose_mismatch_penalty(
    hyp_toks: Sequence[str],
    ref_toks: Optional[Sequence[str]] = None,
) -> Tuple[float, int]:
    """Penalize per-staff spurious, missing, or mismatched ``<transpose> dia chr``.

    Charges ``0.25`` per staff whose active ``(dia, chr)`` differs from ``ref_toks``
    (defaulting absent staves to ``(0, 0)``), capped at ``0.50``.
    Returns ``(0.0, 0)`` when ``ref_toks`` is ``None`` or exact-GT matches.
    """
    if ref_toks is None:
        return 0.0, 0
    hyp_map = _extract_staff_transposes(hyp_toks)
    ref_map = _extract_staff_transposes(ref_toks)
    if not hyp_map and not ref_map:
        return 0.0, 0
    all_staves = set(hyp_map.keys()) | set(ref_map.keys())
    mismatched = sum(
        1 for s in all_staves if hyp_map.get(s, (0, 0)) != ref_map.get(s, (0, 0))
    )
    penalty = min(
        _TRANSPOSE_MISMATCH_CAP,
        _TRANSPOSE_MISMATCH_PER_STAFF * float(mismatched),
    )
    return float(penalty), int(mismatched)


def _per_system_header_def_counts(toks: Sequence[str]) -> List[int]:
    """Return per-system ``max(count(<staff-def>), count(<part>))``."""
    if not toks:
        return []
    out: List[int] = []
    cur_sdef = 0
    cur_part = 0
    for tok in toks:
        if tok in _SYS_TOKENS:
            out.append(cur_sdef if cur_sdef >= cur_part else cur_part)
            cur_sdef = 0
            cur_part = 0
            continue
        if tok == "<staff-def>":
            cur_sdef += 1
        elif tok == "<part>":
            cur_part += 1
    out.append(cur_sdef if cur_sdef >= cur_part else cur_part)
    return out


def compute_header_explosion_penalty(
    hyp_toks: Sequence[str],
    ref_toks: Optional[Sequence[str]] = None,
) -> Tuple[float, int]:
    """Penalize excess per-system ``<staff-def>`` / ``<part>`` header counts.

    Charges ``0.12`` per excess definition ``max(0, hyp_defs - ref_defs)`` across
    systems, capped at ``0.45``. Catches 52-part header explosion (e.g. ``aloha-oe``)
    while guaranteeing ``0.0`` on exact-GT rollouts.
    """
    if ref_toks is None or not hyp_toks:
        return 0.0, 0
    hyp_defs = _per_system_header_def_counts(hyp_toks)
    ref_defs = _per_system_header_def_counts(ref_toks)
    if not hyp_defs:
        return 0.0, 0
    excess_total = 0
    for idx, h_d in enumerate(hyp_defs):
        if idx < len(ref_defs):
            r_d = ref_defs[idx]
        elif ref_defs:
            r_d = ref_defs[-1]
        else:
            r_d = 0
        if h_d > r_d:
            excess_total += h_d - r_d
    penalty = min(
        _HEADER_EXPLOSION_CAP,
        _HEADER_EXPLOSION_PER_EXCESS * float(excess_total),
    )
    return float(penalty), int(excess_total)


def _parse_bekern_structure(
    toks: Sequence[str],
) -> Tuple[int, List[Counter], int, int]:
    """Single-pass O(T) structural parse of a cleaned beKern token sequence.

    Returns ``(n_sys, measures, rest_count, max_voice)`` where each element of
    ``measures`` is a ``Counter`` of
    ``(staff, voice, step, octave, alter, dur, n_dots, is_chord)`` tuples
    (with active per-staff ``<transpose> dia chr`` chromatic shift applied so
    pitches reflect sounding pitch), respecting ``<staff>`` separators,
    augmentation ``dot`` tokens, and ``chord`` / ``<chord>`` markers.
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

    in_sys_hdr = True
    hdr_staff_idx = 0
    saw_part_since_sdef = False
    in_l3_hdr = False
    staff_chr_shift: Dict[int, int] = {}

    i = 0
    while i < n_toks:
        tok = toks[i]

        if in_l3_hdr:
            if tok == "</text_span>":
                in_l3_hdr = False
                i += 1
                continue
            if tok in _SYS_TOKENS or tok in _LAYER3_BOUNDARY_EXACT or tok.startswith("<schema:"):
                in_l3_hdr = False
            else:
                i += 1
                continue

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
            in_sys_hdr = True
            hdr_staff_idx = 0
            saw_part_since_sdef = False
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
            in_sys_hdr = False
            i += 1
            continue

        if tok == "<part>":
            if in_sys_hdr:
                saw_part_since_sdef = True
            bar_has_any = True
            i += 1
            continue

        if tok == "<staff-def>":
            if in_sys_hdr:
                hdr_staff_idx += 1
                saw_part_since_sdef = False
            bar_has_any = True
            i += 1
            continue

        if tok == "<transpose>":
            parsed = _parse_transpose_at(toks, i)
            if parsed is not None:
                _, chrom, tlen = parsed
                if in_sys_hdr:
                    target_staff = (
                        hdr_staff_idx + 1
                        if saw_part_since_sdef
                        else max(1, hdr_staff_idx)
                    )
                else:
                    target_staff = cur_staff
                staff_chr_shift[target_staff] = chrom
                bar_has_any = True
                i += tlen
                continue
            bar_has_any = True
            i += 1
            continue

        if in_sys_hdr and _is_l3_text_open(tok):
            in_l3_hdr = True
            bar_has_any = True
            i += 1
            continue

        if tok == _STAFF_SEP:
            in_sys_hdr = False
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
            in_sys_hdr = False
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
            in_sys_hdr = False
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
            in_sys_hdr = False
            is_chord = True
            pending_dots = 0
            bar_has_any = True
            i += 1
            continue

        if tok in _DURATIONS:
            in_sys_hdr = False
            cur_dur = tok
            pending_dots = 0
            bar_has_any = True
            i += 1
            continue

        if tok == _DOT_TOKEN:
            in_sys_hdr = False
            pending_dots += 1
            bar_has_any = True
            i += 1
            continue

        if tok in _STEPS and (i + 1) < n_toks and toks[i + 1] in _OCTAVES:
            in_sys_hdr = False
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
            chr_shift = staff_chr_shift.get(cur_staff, 0)
            if chr_shift != 0:
                step, octave, alter = _apply_chromatic_shift(
                    step, octave, alter, chr_shift
                )
            cur_bar[(cur_staff, cur_voice, step, octave, alter, cur_dur, n_dots, is_chord)] += 1
            pending_dots = 0
            is_chord = False
            bar_has_any = True
            i = j
            continue

        if not _is_header_token(tok):
            in_sys_hdr = False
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
        or tok.startswith("lines-")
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

    i = 0
    n = len(toks)
    while i < n:
        tok = toks[i]
        if tok in _SYS_TOKENS:
            if cur_bar:
                t_bar = tuple(cur_bar)
                systems[-1].append((t_bar, Counter(t_bar), len(t_bar)))
                cur_bar = []
            systems.append([])
            last_bar_closed = True
            i += 1
            continue
        if _is_barline(tok):
            if cur_bar:
                t_bar = tuple(cur_bar)
                systems[-1].append((t_bar, Counter(t_bar), len(t_bar)))
                cur_bar = []
            last_bar_closed = True
            i += 1
            continue
        if tok == "<transpose>":
            parsed = _parse_transpose_at(toks, i)
            if parsed is not None:
                i += parsed[2]
                continue
        if _is_header_token(tok):
            i += 1
            continue
        cur_bar.append(tok)
        last_bar_closed = False
        i += 1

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


def _count_sliding_window_bar_run_excess(
    bars: Sequence[Tuple[Tuple[str, ...], Counter, int]],
    sim_threshold: float = _BAR_LOOP_SIM_THRESHOLD,
    min_run_len: int = _BAR_RUN_MIN_LEN,
) -> int:
    """Detect sliding-window (non-tail-only) runs of ``>= min_run_len`` similar bars.

    Each maximal consecutive run of length ``L >= min_run_len`` contributes
    ``L - (min_run_len - 1)`` excess bars (e.g. 4 identical bars -> 1 excess,
    56 identical rest bars -> 53 excess).
    """
    n = len(bars)
    if n < min_run_len:
        return 0
    excess = 0
    run_start = 0
    while run_start < n:
        anchor = bars[run_start]
        run_end = run_start + 1
        while run_end < n and _bars_similar(anchor, bars[run_end], sim_threshold):
            run_end += 1
        run_len = run_end - run_start
        if run_len >= min_run_len:
            excess += run_len - (min_run_len - 1)
        run_start = run_end
    return excess


def _count_tail_loop_excess_bars(
    toks: Sequence[str],
    max_period: int = _BAR_LOOP_MAX_PERIOD,
    sim_threshold: float = _BAR_LOOP_SIM_THRESHOLD,
) -> int:
    """Compute excess looped bars across page/system tails and sliding-window runs."""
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

    sliding_excess = _count_sliding_window_bar_run_excess(
        page_bars, sim_threshold=sim_threshold
    )
    if sliding_excess > page_excess:
        page_excess = sliding_excess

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


def _is_spam_trigger_tok(tok: str) -> bool:
    return tok == "<dir>" or tok == "</text_span>" or tok.startswith("@")


def _extract_trigger_ngram_counts(
    toks: Sequence[str], n: int
) -> Counter:
    counts: Counter = Counter()
    m = len(toks)
    if m < n:
        return counts
    for i in range(m - n + 1):
        gram = tuple(toks[i : i + n])
        if any(_is_spam_trigger_tok(t) for t in gram):
            counts[gram] += 1
    return counts


def compute_ngram_spam_penalty(
    hyp_toks: Sequence[str],
    ref_toks: Optional[Sequence[str]] = None,
) -> Tuple[float, int]:
    """Penalize repeated 3-gram / 4-gram spam containing ``<dir>`` / ``@*`` / ``</text_span>``.

    Catches runaway Layer-3 text-span loops (e.g. ``306x <dir>`` on ``rwp-percussion-01``)
    while allowing up to 3 natural occurrences (or ``ref_toks`` count, whichever is higher).
    Penalizes max single n-gram net excess at ``0.08`` per excess occurrence, capped at ``0.60``.
    """
    if len(hyp_toks) < 3:
        return 0.0, 0

    max_excess = 0
    for n in (3, 4):
        hyp_cnt = _extract_trigger_ngram_counts(hyp_toks, n)
        if not hyp_cnt:
            continue
        ref_cnt = (
            _extract_trigger_ngram_counts(ref_toks, n)
            if ref_toks is not None
            else _EMPTY_COUNTER
        )
        for gram, h_c in hyp_cnt.items():
            allow = max(_NGRAM_SPAM_ALLOWANCE, ref_cnt.get(gram, 0))
            ex = h_c - allow
            if ex > max_excess:
                max_excess = ex

    penalty = min(_NGRAM_SPAM_CAP, _NGRAM_SPAM_PER_EXCESS * float(max_excess))
    return float(penalty), int(max_excess)


def _split_system_music_tokens(toks: Sequence[str]) -> List[List[str]]:
    """Split cleaned tokens on ``<sys>`` into per-system non-header token lists."""
    systems: List[List[str]] = [[]]
    i = 0
    n = len(toks)
    while i < n:
        tok = toks[i]
        if tok in _SYS_TOKENS:
            systems.append([])
            i += 1
            continue
        if tok == "<transpose>":
            parsed = _parse_transpose_at(toks, i)
            if parsed is not None:
                i += parsed[2]
                continue
        if _is_header_token(tok):
            i += 1
            continue
        systems[-1].append(tok)
        i += 1
    return systems


def _count_adjacent_dup_systems(toks: Sequence[str]) -> int:
    """Count adjacent systems (``len >= 40``) with multiset Dice similarity ``>= 0.90``."""
    systems = _split_system_music_tokens(toks)
    if len(systems) < 2:
        return 0
    dups = 0
    for idx in range(1, len(systems)):
        a = systems[idx - 1]
        b = systems[idx]
        la = len(a)
        lb = len(b)
        if la < _CROSS_SYS_DUP_MIN_LEN or lb < _CROSS_SYS_DUP_MIN_LEN:
            continue
        total = la + lb
        min_l = la if la < lb else lb
        if (2.0 * float(min_l)) / float(total) < _CROSS_SYS_DUP_SIM_THRESHOLD:
            continue
        ca = Counter(a)
        cb = Counter(b)
        if len(ca) > len(cb):
            ca, cb = cb, ca
        inter = 0
        for k, v in ca.items():
            bv = cb.get(k)
            if bv:
                inter += v if v < bv else bv
        if (2.0 * float(inter)) / float(total) >= _CROSS_SYS_DUP_SIM_THRESHOLD:
            dups += 1
    return dups


def compute_cross_system_dup_penalty(
    hyp_toks: Sequence[str],
    ref_toks: Optional[Sequence[str]] = None,
) -> Tuple[float, int]:
    """Penalize duplicated adjacent systems (``len >= 40``, Dice ``>= 0.90``), net of ``ref_toks``.

    Charges ``0.30`` per excess adjacent duplicate system ``max(0, hyp_dup - ref_dup)``,
    capped at ``0.60``. Strictly preserves legitimate repeated systems in ``ref_toks``.
    """
    hyp_dup = _count_adjacent_dup_systems(hyp_toks)
    if hyp_dup == 0:
        return 0.0, 0
    ref_dup = _count_adjacent_dup_systems(ref_toks) if ref_toks is not None else 0
    net_dup = max(0, hyp_dup - ref_dup)
    penalty = min(_CROSS_SYS_DUP_CAP, _CROSS_SYS_DUP_PER_PAIR * float(net_dup))
    return float(penalty), int(net_dup)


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
) -> Tuple[List[int], int, Dict[int, int], Dict[int, int], Dict[int, int], int]:
    """Single-pass O(T) parser for per-system staff counts and per-staff note/rest totals.

    Returns ``(sys_staves, max_staves, staff_notes, staff_rests, staff_bar_rest_bars, n_bars_total)`` where:
      - ``sys_staves`` is the effective staff count for each non-empty system on the page.
      - ``max_staves`` is ``max(sys_staves, default=0)``.
      - ``staff_notes[k]`` counts pitched (``STEP OCTAVE``) and ``unpitched`` noteheads on
        1-indexed staff ``k`` across the entire page.
      - ``staff_rests[k]`` counts ``bar-rest``, ``rest``, and ``<multirest>``/``multirest-*``
        events on 1-indexed staff ``k`` across the entire page.
      - ``staff_bar_rest_bars[k]`` counts the number of bars where 1-indexed staff ``k``
        emitted ``bar-rest``.
      - ``n_bars_total`` is the total number of non-empty musical measures across the page.
    """
    n_toks = len(toks)
    if n_toks == 0:
        return [], 0, {}, {}, {}, 0

    sys_staves: List[int] = []
    staff_notes: Dict[int, int] = {}
    staff_rests: Dict[int, int] = {}
    staff_bar_rest_bars: Dict[int, int] = {}
    n_bars_total = 0

    cur_staff = 1
    cur_bar_max_staff = 1
    cur_bar_has_music = False
    cur_bar_rest_staves: set[int] = set()
    sys_bar_staves: List[int] = []
    sys_header_staves = 0

    i = 0
    while i < n_toks:
        tok = toks[i]
        if tok in _SYS_TOKENS:
            if cur_bar_has_music:
                sys_bar_staves.append(cur_bar_max_staff)
                n_bars_total += 1
                for s_k in cur_bar_rest_staves:
                    staff_bar_rest_bars[s_k] = staff_bar_rest_bars.get(s_k, 0) + 1
            if sys_bar_staves:
                sys_staves.append(max(sys_bar_staves))
            elif sys_header_staves > 0:
                sys_staves.append(sys_header_staves)
            cur_staff = 1
            cur_bar_max_staff = 1
            cur_bar_has_music = False
            cur_bar_rest_staves = set()
            sys_bar_staves = []
            sys_header_staves = 0
            i += 1
            continue

        if _is_barline(tok):
            if cur_bar_has_music:
                sys_bar_staves.append(cur_bar_max_staff)
                n_bars_total += 1
                for s_k in cur_bar_rest_staves:
                    staff_bar_rest_bars[s_k] = staff_bar_rest_bars.get(s_k, 0) + 1
            cur_staff = 1
            cur_bar_max_staff = 1
            cur_bar_has_music = False
            cur_bar_rest_staves = set()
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
            if tok == "bar-rest":
                cur_bar_rest_staves.add(cur_staff)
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
        for s_k in cur_bar_rest_staves:
            staff_bar_rest_bars[s_k] = staff_bar_rest_bars.get(s_k, 0) + 1
    if sys_bar_staves:
        sys_staves.append(max(sys_bar_staves))
    elif sys_header_staves > 0:
        sys_staves.append(sys_header_staves)

    max_staves = max(sys_staves) if sys_staves else 0
    return sys_staves, max_staves, staff_notes, staff_rests, staff_bar_rest_bars, n_bars_total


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


def _median_float(vals: Sequence[int]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s)
    mid = m // 2
    if m % 2 == 1:
        return float(s[mid])
    return 0.5 * float(s[mid - 1] + s[mid])


def compute_spine_collapse_penalty(
    toks: Sequence[str],
    *,
    ref_toks: Optional[Sequence[str]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Penalize multi-staff empty-spine collapse, partial inner-staff collapse, and whole-staff drops.

    Catches three structural collapse modes on multi-staff (``>= 2`` staves) scores:
      1. **Empty-spine collapse** (e.g. ``berceuse-heroique`` / ``lindaraja`` where
         ``P1`` emits 0 pitched notes / 100% rests across all systems while sibling
         staves are dense with noteheads). Legitimate tacet parts present in
         ``ref_toks`` are excluded so clean tacet scores incur ``0.0`` penalty.
      2. **Partial inner-staff collapse** (e.g. ``beethoven-op135`` Viola emitting
         mostly ``bar-rest`` with a few surviving notes): when ``ref_toks`` is provided,
         penalizes non-empty staves with ``ref_notes[k] >= 4`` and
         ``hyp_notes[k] / ref_notes[k] < 0.30`` or excess ``bar-rest`` bars
         (``0.08`` per excess rest bar, cap ``0.45``); when unreferenced, flags any
         staff with ``bar_rest_bars[k] >= 0.65 * n_bars`` AND
         ``staff_notes[k] <= 0.15 * median_sibling_notes``.
      3. **Whole-staff drop** when ``ref_toks`` is provided with ``max_staves_ref >= 2``
         and ``max_staves_hyp < max_staves_ref`` (e.g. 3->2 or 7->3 staff collapse
         where every remaining staff uses ``voice-1``).

    Single-staff scores always receive ``0.0`` penalty.
    Returns ``(penalty, metrics)`` capped at ``0.45``.
    """
    _, max_staves_hyp, staff_notes_hyp, _, hyp_br_bars, n_bars_hyp = _parse_staff_spine_stats(toks)
    hyp_empty = _empty_spine_indices(max_staves_hyp, staff_notes_hyp, n_bars_hyp)

    dropped_staves = 0
    max_staves_ref = 0
    partial_collapsed_spines = 0
    partial_penalty = 0.0

    if ref_toks is not None and len(ref_toks) > 0:
        _, max_staves_ref, staff_notes_ref, _, ref_br_bars, n_bars_ref = _parse_staff_spine_stats(ref_toks)
        ref_empty = _empty_spine_indices(max_staves_ref, staff_notes_ref, n_bars_ref)
        if max_staves_hyp == max_staves_ref:
            excess_empty = len(hyp_empty - ref_empty)
        else:
            excess_empty = max(0, len(hyp_empty) - len(ref_empty))
        if max_staves_ref >= 2 and max_staves_hyp < max_staves_ref:
            dropped_staves = max_staves_ref - max_staves_hyp

        # Per-staff partial collapse (non-empty staves)
        if (
            max_staves_hyp >= 2
            and max_staves_ref >= 2
            and n_bars_hyp >= _SPINE_COLLAPSE_MIN_BARS
        ):
            common_staves = min(max_staves_hyp, max_staves_ref)
            for s_idx in range(1, common_staves + 1):
                if s_idx in hyp_empty:
                    continue
                r_n = staff_notes_ref.get(s_idx, 0)
                h_n = staff_notes_hyp.get(s_idx, 0)
                excess_br = max(
                    0, hyp_br_bars.get(s_idx, 0) - ref_br_bars.get(s_idx, 0)
                )
                is_note_collapsed = (
                    r_n >= _SPINE_PARTIAL_MIN_REF_NOTES
                    and (float(h_n) / float(r_n)) < _SPINE_PARTIAL_NOTE_RATIO
                )
                if is_note_collapsed or excess_br > 0:
                    partial_collapsed_spines += 1
                    if excess_br > 0:
                        partial_penalty += (
                            _SPINE_PARTIAL_PER_EXCESS_REST_BAR * float(excess_br)
                        )
                    else:
                        partial_penalty += _SPINE_COLLAPSE_PER_SPINE
    else:
        excess_empty = len(hyp_empty)
        if max_staves_hyp >= 2 and n_bars_hyp >= _SPINE_COLLAPSE_MIN_BARS:
            for s_idx in range(1, max_staves_hyp + 1):
                if s_idx in hyp_empty:
                    continue
                sib_notes = [
                    staff_notes_hyp.get(other, 0)
                    for other in range(1, max_staves_hyp + 1)
                    if other != s_idx
                ]
                med_sib = _median_float(sib_notes)
                if (
                    med_sib >= float(_SPINE_COLLAPSE_MIN_SIBLING_NOTES)
                    and float(hyp_br_bars.get(s_idx, 0))
                    >= _SPINE_UNREF_BAR_REST_FRAC * float(n_bars_hyp)
                    and float(staff_notes_hyp.get(s_idx, 0))
                    <= _SPINE_UNREF_MEDIAN_NOTE_RATIO * med_sib
                ):
                    partial_collapsed_spines += 1
                    partial_penalty += (
                        _SPINE_PARTIAL_PER_EXCESS_REST_BAR
                        * float(hyp_br_bars.get(s_idx, 0))
                    )

    collapsed_spines = excess_empty + dropped_staves
    penalty = min(
        _SPINE_COLLAPSE_CAP,
        _SPINE_COLLAPSE_PER_SPINE * float(collapsed_spines) + partial_penalty,
    )
    return float(penalty), {
        "spine_collapse_penalty": float(penalty),
        "collapsed_spines": float(collapsed_spines),
        "partial_collapsed_spines": float(partial_collapsed_spines),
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
    hyp_sys_staves, _, _, _, _, _ = _parse_staff_spine_stats(toks)
    hyp_drift = _staff_count_drift_steps(hyp_sys_staves)
    if hyp_drift == 0:
        return 0.0, 0

    ref_drift = 0
    if ref_toks is not None and len(ref_toks) > 0:
        ref_sys_staves, _, _, _, _, _ = _parse_staff_spine_stats(ref_toks)
        ref_drift = _staff_count_drift_steps(ref_sys_staves)

    net_drift = max(0, hyp_drift - ref_drift)
    penalty = min(
        _STAFF_CONSISTENCY_CAP,
        _STAFF_CONSISTENCY_PER_DRIFT * float(net_drift),
    )
    return float(penalty), int(net_drift)


def _parse_time_sig_beats(tok: str) -> Optional[float]:
    """Parse ``time-N-D`` / ``time-common`` / ``time-cut`` into quarter-note beats."""
    if tok in ("time-common", "time-cut", "time-C", "time-C/"):
        return 4.0
    if tok.startswith("time-"):
        parts = tok[5:].split("-")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            num = int(parts[0])
            den = int(parts[1])
            if num > 0 and den > 0:
                return float(num) * (4.0 / float(den))
    return None


def _parse_tuplet_open_ratio(toks: Sequence[str], idx: int) -> Tuple[float, int]:
    """Return ``(scale_factor, tokens_consumed)`` for a tuplet-open token."""
    tok = toks[idx]
    for prefix in ("tup-open-", "tuplet-start-"):
        if tok.startswith(prefix):
            parts = tok[len(prefix) :].split("-")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                a, n = int(parts[0]), int(parts[1])
                if a > 0 and n > 0:
                    return float(n) / float(a), 1
            return (2.0 / 3.0), 1
    if (
        (idx + 2) < len(toks)
        and toks[idx + 1].isdigit()
        and toks[idx + 2].isdigit()
    ):
        a, n = int(toks[idx + 1]), int(toks[idx + 2])
        if a > 0 and n > 0:
            return float(n) / float(a), 3
    return (2.0 / 3.0), 1


def _parse_bars_with_spans_and_meter(
    toks: Sequence[str],
) -> Tuple[int, List[Dict[str, Any]]]:
    """Single-pass O(T) parser returning ``(hdr_end, bars)`` with token spans & meter checks.

    Boundary-tolerant meter verification:
      - First bar (bar 0, pickup/anacrusis), last bar of the page (page-break split),
        and bars tagged with ``<pickup>`` accept ``0 < beats <= tsig + tol``.
      - Interior bars require ``|beats - tsig| <= tol``.
      - Multi-voice bars additionally require cross-voice agreement within ``tol``.
    """
    n_toks = len(toks)
    if n_toks == 0:
        return 0, []

    hdr_end = 0
    in_hdr = True
    in_sys_hdr = True
    hdr_staff_idx = 0
    saw_part_since_sdef = False
    staff_chr_shift: Dict[int, int] = {}
    cur_tsig: Optional[float] = None
    cur_sys = 0
    cur_staff = 1
    cur_voice = 1
    cur_dur = ""
    pending_dots = 0
    is_chord = False
    is_grace = False
    tup_stack: List[float] = []
    bar_is_pickup = False

    voice_beats: Dict[Tuple[int, int], float] = {}
    voice_has_bar_rest: set[Tuple[int, int]] = set()
    bar_rest_staves: set[int] = set()
    cur_bar_notes: Counter = Counter()
    cur_bar_norm: List[str] = []
    bar_start: Optional[int] = None
    bars: List[Dict[str, Any]] = []

    in_txt = False
    in_l3 = False

    def _flush_bar(end_idx: int) -> None:
        nonlocal voice_beats, voice_has_bar_rest, bar_rest_staves, cur_bar_notes, cur_bar_norm
        nonlocal bar_start, bar_is_pickup
        if bar_start is not None and (
            voice_beats or voice_has_bar_rest or cur_bar_notes or cur_bar_norm
        ):
            t_norm = tuple(cur_bar_norm)
            bars.append(
                {
                    "t_start": bar_start,
                    "t_end": end_idx,
                    "sys_idx": cur_sys,
                    "tsig": cur_tsig,
                    "voice_beats": voice_beats,
                    "voice_has_bar_rest": voice_has_bar_rest,
                    "bar_rest_staves": bar_rest_staves,
                    "is_pickup": bar_is_pickup,
                    "notes": cur_bar_notes,
                    "norm_sig": (t_norm, Counter(t_norm), len(t_norm)),
                }
            )
        voice_beats = {}
        voice_has_bar_rest = set()
        bar_rest_staves = set()
        cur_bar_notes = Counter()
        cur_bar_norm = []
        bar_start = None
        bar_is_pickup = False

    def _tup_scale() -> float:
        s = 1.0
        for r in tup_stack:
            s *= r
        return s

    i = 0
    while i < n_toks:
        tok = toks[i]

        if in_txt:
            if tok == "</txt>":
                in_txt = False
                i += 1
                continue
            if tok in _SYS_TOKENS or tok == _STAFF_SEP or _is_barline(tok):
                in_txt = False
            else:
                if not in_hdr and bar_start is None:
                    bar_start = i
                i += 1
                continue

        if in_l3:
            if tok == "</text_span>":
                in_l3 = False
                if in_hdr:
                    hdr_end = i + 1
                i += 1
                continue
            if tok in _SYS_TOKENS or tok in _LAYER3_BOUNDARY_EXACT or tok.startswith("<schema:"):
                in_l3 = False
            else:
                if in_hdr:
                    hdr_end = i + 1
                elif bar_start is None:
                    bar_start = i
                i += 1
                continue

        if tok == "<txt>":
            in_txt = True
            if not in_hdr and bar_start is None:
                bar_start = i
            i += 1
            continue
        if _is_l3_text_open(tok):
            in_l3 = True
            if in_hdr:
                hdr_end = i + 1
            elif bar_start is None:
                bar_start = i
            i += 1
            continue
        if tok in ("</txt>", "</text_span>"):
            i += 1
            continue

        tsig_val = _parse_time_sig_beats(tok)
        if tsig_val is not None:
            cur_tsig = tsig_val
            if in_hdr:
                hdr_end = i + 1
            i += 1
            continue

        if tok == "<transpose>":
            parsed = _parse_transpose_at(toks, i)
            if parsed is not None:
                _, chrom, tlen = parsed
                if in_sys_hdr:
                    target_staff = (
                        hdr_staff_idx + 1
                        if saw_part_since_sdef
                        else max(1, hdr_staff_idx)
                    )
                else:
                    target_staff = cur_staff
                staff_chr_shift[target_staff] = chrom
                if in_hdr:
                    hdr_end = i + tlen
                i += tlen
                continue
            if in_hdr:
                hdr_end = i + 1
            i += 1
            continue

        if tok == "<part>":
            if in_sys_hdr:
                saw_part_since_sdef = True
            if in_hdr:
                hdr_end = i + 1
            i += 1
            continue

        if tok == "<staff-def>":
            if in_sys_hdr:
                hdr_staff_idx += 1
                saw_part_since_sdef = False
            if in_hdr:
                hdr_end = i + 1
            i += 1
            continue

        if _is_header_token(tok):
            if in_hdr:
                hdr_end = i + 1
            i += 1
            continue

        if tok in _SYS_TOKENS:
            in_hdr = False
            in_sys_hdr = True
            hdr_staff_idx = 0
            saw_part_since_sdef = False
            _flush_bar(i)
            cur_sys += 1
            cur_staff = 1
            cur_voice = 1
            cur_dur = ""
            pending_dots = 0
            is_chord = False
            is_grace = False
            tup_stack.clear()
            i += 1
            continue

        if _is_barline(tok):
            in_hdr = False
            in_sys_hdr = False
            _flush_bar(i + 1)
            cur_staff = 1
            cur_voice = 1
            cur_dur = ""
            pending_dots = 0
            is_chord = False
            is_grace = False
            tup_stack.clear()
            i += 1
            continue

        in_hdr = False
        in_sys_hdr = False
        if bar_start is None:
            bar_start = i
        cur_bar_norm.append(tok)

        if tok == "<pickup>":
            bar_is_pickup = True
            i += 1
            continue

        if tok == _STAFF_SEP:
            cur_staff += 1
            cur_voice = 1
            cur_dur = ""
            pending_dots = 0
            is_chord = False
            is_grace = False
            tup_stack.clear()
            i += 1
            continue

        v_idx = _parse_voice_idx(tok)
        if v_idx > 0:
            cur_voice = v_idx
            cur_dur = ""
            pending_dots = 0
            is_chord = False
            is_grace = False
            i += 1
            continue

        if (
            tok == "tup-open"
            or tok == "tuplet-start"
            or tok.startswith("tup-open-")
            or tok.startswith("tuplet-start-")
        ):
            ratio, step_n = _parse_tuplet_open_ratio(toks, i)
            tup_stack.append(ratio)
            for extra_k in range(1, step_n):
                cur_bar_norm.append(toks[i + extra_k])
            i += step_n
            continue

        if tok in ("tup-close", "tuplet-stop"):
            if tup_stack:
                tup_stack.pop()
            i += 1
            continue

        if tok in ("grace", "grace-slash") or tok.startswith("grace-"):
            is_grace = True
            i += 1
            continue

        if tok in _CHORD_TOKENS:
            is_chord = True
            pending_dots = 0
            i += 1
            continue

        if tok in _DURATIONS:
            cur_dur = tok
            pending_dots = 0
            i += 1
            continue

        if tok == _DOT_TOKEN:
            pending_dots += 1
            i += 1
            continue

        if tok == "bar-rest":
            voice_has_bar_rest.add((cur_staff, cur_voice))
            bar_rest_staves.add(cur_staff)
            pending_dots = 0
            is_chord = False
            is_grace = False
            i += 1
            continue

        if tok == _MULTIREST_TAG or tok.startswith("multirest-"):
            voice_has_bar_rest.add((cur_staff, cur_voice))
            if (
                tok == _MULTIREST_TAG
                and (i + 1) < n_toks
                and _parse_multirest_count(toks[i + 1]) is not None
            ):
                cur_bar_norm.append(toks[i + 1])
                i += 2
            else:
                i += 1
            continue

        if tok == "rest":
            j = i + 1
            r_dur = ""
            if j < n_toks and toks[j] in _DURATIONS:
                r_dur = toks[j]
                cur_bar_norm.append(toks[j])
                j += 1
            r_dots = 0
            while j < n_toks and toks[j] == _DOT_TOKEN:
                r_dots += 1
                cur_bar_norm.append(toks[j])
                j += 1
            if r_dur in _DUR_BEATS:
                beats = _DUR_BEATS[r_dur] * (2.0 - (0.5 ** r_dots)) * _tup_scale()
                vk = (cur_staff, cur_voice)
                voice_beats[vk] = voice_beats.get(vk, 0.0) + beats
            else:
                voice_has_bar_rest.add((cur_staff, cur_voice))
            pending_dots = 0
            is_chord = False
            is_grace = False
            i = j
            continue

        if tok == "unpitched":
            j = i + 1
            n_dots = pending_dots
            if (j + 1) < n_toks and toks[j] in _STEPS and toks[j + 1] in _OCTAVES:
                cur_bar_norm.append(toks[j])
                cur_bar_norm.append(toks[j + 1])
                j += 2
            while j < n_toks and toks[j] == _DOT_TOKEN:
                n_dots += 1
                cur_bar_norm.append(toks[j])
                j += 1
            if (not is_chord) and (not is_grace) and (cur_dur in _DUR_BEATS):
                beats = _DUR_BEATS[cur_dur] * (2.0 - (0.5 ** n_dots)) * _tup_scale()
                vk = (cur_staff, cur_voice)
                voice_beats[vk] = voice_beats.get(vk, 0.0) + beats
            pending_dots = 0
            is_chord = False
            is_grace = False
            i = j
            continue

        if tok in _STEPS and (i + 1) < n_toks and toks[i + 1] in _OCTAVES:
            step = tok
            octave = toks[i + 1]
            cur_bar_norm.append(octave)
            alter = ""
            n_dots = pending_dots
            j = i + 2
            if j < n_toks and toks[j] in _ALTERS:
                alter = toks[j]
                cur_bar_norm.append(alter)
                j += 1
            while j < n_toks and toks[j] == _DOT_TOKEN:
                n_dots += 1
                cur_bar_norm.append(toks[j])
                j += 1
            chr_shift = staff_chr_shift.get(cur_staff, 0)
            if chr_shift != 0:
                step, octave, alter = _apply_chromatic_shift(
                    step, octave, alter, chr_shift
                )
            cur_bar_notes[(cur_staff, cur_voice, step, octave, alter, cur_dur, n_dots, is_chord)] += 1
            if (not is_chord) and (not is_grace) and (cur_dur in _DUR_BEATS):
                beats = _DUR_BEATS[cur_dur] * (2.0 - (0.5 ** n_dots)) * _tup_scale()
                vk = (cur_staff, cur_voice)
                voice_beats[vk] = voice_beats.get(vk, 0.0) + beats
            pending_dots = 0
            is_chord = False
            is_grace = False
            i = j
            continue

        i += 1

    _flush_bar(n_toks)

    n_bars = len(bars)
    for b_idx, bar in enumerate(bars):
        is_boundary = (b_idx == 0) or (b_idx == n_bars - 1) or bool(bar["is_pickup"])
        tsig = bar["tsig"]
        v_beats: Dict[Tuple[int, int], float] = bar["voice_beats"]
        v_brest: set[Tuple[int, int]] = bar["voice_has_bar_rest"]
        active_beats = [v for k, v in v_beats.items() if k not in v_brest]
        if not active_beats:
            if v_brest and tsig is not None:
                bar["meter_checked"] = True
                bar["meter_valid"] = True
            else:
                bar["meter_checked"] = False
                bar["meter_valid"] = True
            continue
        has_multi = len(active_beats) > 1
        if tsig is None and not has_multi:
            bar["meter_checked"] = False
            bar["meter_valid"] = True
            continue
        if tsig is not None:
            if is_boundary:
                meter_ok = all((b > 1e-6) and (b <= tsig + _METER_TOL) for b in active_beats)
            else:
                meter_ok = all(abs(b - tsig) <= _METER_TOL for b in active_beats)
        else:
            meter_ok = True
        voice_ok = (
            all(abs(b - active_beats[0]) <= _METER_TOL for b in active_beats[1:])
            if has_multi
            else True
        )
        bar["meter_checked"] = True
        bar["meter_valid"] = bool(meter_ok and voice_ok)

    return hdr_end, bars


def compute_r_meter(toks: Sequence[str]) -> Tuple[float, int, int]:
    """Compute boundary-tolerant bar-duration consistency score ``r_meter`` in ``[0.0, 1.0]``.

    Returns ``(r_meter, n_valid_bars, n_checked_bars)``.
    First and last bars of a page (and ``<pickup>`` bars) are boundary-tolerant
    (``0 < beats <= tsig + tol``); interior bars require ``|beats - tsig| <= tol``.
    """
    if not toks:
        return 0.0, 0, 0
    _, bars = _parse_bars_with_spans_and_meter(toks)
    n_checked = sum(1 for b in bars if b["meter_checked"])
    n_valid = sum(1 for b in bars if b["meter_checked"] and b["meter_valid"])
    if n_checked == 0:
        return 1.0, 0, 0
    return float(n_valid) / float(n_checked), int(n_valid), int(n_checked)


def _extract_expr_music_tokens(toks: Sequence[str]) -> List[str]:
    """Extract closed-set musical expression tokens (``dyn-*``, ``art-*``, ``hairpin-*``, ``slur-*``, ``<dir>``, etc.)."""
    out: List[str] = []
    in_txt = False
    in_l3 = False
    for tok in toks:
        if in_txt:
            if tok == "</txt>":
                in_txt = False
            continue
        if in_l3:
            if tok == "</text_span>":
                in_l3 = False
            continue
        if tok == "<txt>":
            in_txt = True
            continue
        if _is_l3_text_open(tok):
            if tok == "<dir>":
                out.append(tok)
            in_l3 = True
            continue
        if (
            tok in _BF_EXPR_L2_TOKENS
            or tok in _EXPR_MUSIC_EXACT
            or tok.startswith(_EXPR_MUSIC_PREFIXES)
        ):
            out.append(tok)
    return out


def _extract_l3_text_tokens(toks: Sequence[str]) -> List[str]:
    """Extract Layer-3 lyric/prose text-span tokens (excluding closed-set musical expression)."""
    out: List[str] = []
    in_txt = False
    in_l3 = False
    for tok in toks:
        if in_txt:
            out.append(tok)
            if tok == "</txt>":
                in_txt = False
            continue
        if in_l3:
            out.append(tok)
            if tok == "</text_span>":
                in_l3 = False
            continue
        if tok == "<txt>":
            in_txt = True
            out.append(tok)
            continue
        if _is_l3_text_open(tok):
            in_l3 = True
            if tok != "<dir>":
                out.append(tok)
            continue
        if (
            tok in _BF_L3_TEXT_TOKENS
            or tok in _L3_TEXT_EXACT
            or tok.startswith(_L3_TEXT_PREFIXES)
        ):
            out.append(tok)
    return out


def _extract_expr_l3_tokens(toks: Sequence[str]) -> List[str]:
    """Extract combined Layer-2 expressive and Layer-3 text-span tokens from a cleaned sequence."""
    out: List[str] = []
    in_txt = False
    in_l3 = False
    for tok in toks:
        if in_txt:
            out.append(tok)
            if tok == "</txt>":
                in_txt = False
            continue
        if in_l3:
            out.append(tok)
            if tok == "</text_span>":
                in_l3 = False
            continue
        if tok == "<txt>":
            in_txt = True
            out.append(tok)
            continue
        if _is_l3_text_open(tok):
            in_l3 = True
            out.append(tok)
            continue
        if (
            tok in _BF_EXPR_L23_TOKENS
            or tok in _EXPR_L23_EXACT
            or tok.startswith(_EXPR_L23_PREFIXES)
        ):
            out.append(tok)
    return out


def _ordered_tok_lcs_f1(hyp_sub: Sequence[str], ref_sub: Sequence[str]) -> float:
    """Compute ordered LCS F1 between two extracted token lists."""
    if not ref_sub or not hyp_sub:
        return 0.0
    sym_map: Dict[str, int] = {}
    h_ids: List[int] = []
    for t in hyp_sub:
        sid = sym_map.get(t)
        if sid is None:
            sid = len(sym_map)
            sym_map[t] = sid
        h_ids.append(sid)
    r_ids: List[int] = []
    for t in ref_sub:
        sid = sym_map.get(t)
        if sid is None:
            sid = len(sym_map)
            sym_map[t] = sid
        r_ids.append(sid)
    lcs_len = _bit_parallel_lcs_len(h_ids, r_ids)
    return float((2.0 * lcs_len) / float(len(h_ids) + len(r_ids)))


def compute_expr_music_f1(
    hyp_toks: Sequence[str],
    ref_toks: Sequence[str],
) -> Tuple[float, bool]:
    """Compute ordered LCS F1 strictly over closed-set musical expression tokens."""
    ref_expr = _extract_expr_music_tokens(ref_toks)
    if not ref_expr:
        return 0.0, False
    hyp_expr = _extract_expr_music_tokens(hyp_toks)
    return _ordered_tok_lcs_f1(hyp_expr, ref_expr), True


def compute_l3_text_f1(
    hyp_toks: Sequence[str],
    ref_toks: Sequence[str],
) -> Tuple[float, bool]:
    """Compute ordered LCS F1 over Layer-3 lyric/prose text-span tokens."""
    ref_txt = _extract_l3_text_tokens(ref_toks)
    if not ref_txt:
        return 0.0, False
    hyp_txt = _extract_l3_text_tokens(hyp_toks)
    return _ordered_tok_lcs_f1(hyp_txt, ref_txt), True


def compute_expr_l3_f1(
    hyp_toks: Sequence[str],
    ref_toks: Sequence[str],
) -> Tuple[float, bool]:
    """Compute split-aware ordered LCS F1 over musical expression and Layer-3 text tokens.

    Separates closed-set musical expression (``dyn-*``, ``art-*``, ``hairpin-*``,
    ``slur-*``, ``<dir>``, etc.) from lyrics/prose (``<sys_lyr>``, ``lyr-*``,
    ``<part_name>``, etc.) so lyric-heavy pages cannot dilute dynamic/articulation
    recall. When both are present, weights musical expression 2:1 over text spans
    (matching the ``0.08 / 0.04`` split of the ``+0.12`` reward budget).
    """
    music_f1, has_music = compute_expr_music_f1(hyp_toks, ref_toks)
    text_f1, has_text = compute_l3_text_f1(hyp_toks, ref_toks)
    if has_music and has_text:
        w_sum = _EXPR_MUSIC_SPLIT_WEIGHT + _L3_TEXT_SPLIT_WEIGHT
        combined = (_EXPR_MUSIC_SPLIT_WEIGHT * music_f1 + _L3_TEXT_SPLIT_WEIGHT * text_f1) / w_sum
        return float(combined), True
    if has_music:
        return float(music_f1), True
    if has_text:
        return float(text_f1), True
    return 0.0, False


def _compute_per_bar_note_f1(
    hyp_bars: Sequence[Counter],
    ref_bars: Sequence[Counter],
) -> Tuple[List[float], List[Optional[int]]]:
    """Return ``(bar_f1s, matched_ref_idxs)`` for each bar in ``hyp_bars``."""
    m = len(hyp_bars)
    if m == 0:
        return [], []
    n = len(ref_bars)
    if n == 0:
        return [1.0 if not c else 0.0 for c in hyp_bars], [None] * m

    def _pair_tp(ch: Counter, cr: Counter) -> int:
        if not ch or not cr:
            return 0
        if len(ch) > len(cr):
            ch, cr = cr, ch
        tp = 0
        for k, v in ch.items():
            rv = cr.get(k)
            if rv:
                tp += v if v < rv else rv
        return tp

    # Full NW DP with backtracking for exact 1-to-1 bar alignment (bounded band for huge pages)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    bt = [[0] * (n + 1) for _ in range(m + 1)]  # 1=up, 2=left, 3=diag
    for i in range(1, m + 1):
        ch = hyp_bars[i - 1]
        for j in range(1, n + 1):
            best = dp[i - 1][j]
            act = 1
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
                act = 2
            tp = _pair_tp(ch, ref_bars[j - 1])
            diag = dp[i - 1][j - 1] + tp
            if diag > best:
                best = diag
                act = 3
            dp[i][j] = best
            bt[i][j] = act

    out = [0.0] * m
    matched_ref: List[Optional[int]] = [None] * m
    i, j = m, n
    while i > 0 and j > 0:
        act = bt[i][j]
        if act == 3:
            ch = hyp_bars[i - 1]
            cr = ref_bars[j - 1]
            matched_ref[i - 1] = j - 1
            tot = sum(ch.values()) + sum(cr.values())
            if tot == 0:
                out[i - 1] = 1.0
            else:
                out[i - 1] = (2.0 * float(_pair_tp(ch, cr))) / float(tot)
            i -= 1
            j -= 1
        elif act == 1:
            if not hyp_bars[i - 1]:
                out[i - 1] = 1.0
            i -= 1
        else:
            j -= 1
    while i > 0:
        if not hyp_bars[i - 1]:
            out[i - 1] = 1.0
        i -= 1
    return out, matched_ref


def _extract_header_multiset(toks: Sequence[str]) -> Counter:
    """Extract header token multiset ``Counter``, encoding ``<transpose>`` as ``(tok, dia, chr)``."""
    out: Counter = Counter()
    i = 0
    n = len(toks)
    while i < n:
        tok = toks[i]
        if tok == "<transpose>":
            parsed = _parse_transpose_at(toks, i)
            if parsed is not None:
                dia, chrom, tlen = parsed
                out[("<transpose>", dia, chrom)] += 1
                i += tlen
                continue
            out[tok] += 1
            i += 1
            continue
        if _is_header_token(tok):
            out[tok] += 1
        i += 1
    return out


def _find_tail_looped_bar_indices(
    bar_sigs: Sequence[Tuple[Tuple[str, ...], Counter, int]],
    max_period: int = _BAR_LOOP_MAX_PERIOD,
    sim_threshold: float = _BAR_LOOP_SIM_THRESHOLD,
) -> set[int]:
    """Return 0-based indices of excess looped bars (tail cycles + sliding-window runs)."""
    n = len(bar_sigs)
    if n < 3:
        return set()
    looped: set[int] = set()
    best_excess = 0
    upper_k = min(max_period, (n - 1) // 2)
    for k in range(1, upper_k + 1):
        matched_pairs = 0
        idx = n - 1
        while idx - k >= 0 and _bars_similar(bar_sigs[idx], bar_sigs[idx - k], sim_threshold):
            matched_pairs += 1
            idx -= 1
        excess = matched_pairs - k
        if excess > best_excess:
            best_excess = excess
    if best_excess > 0:
        looped.update(range(n - best_excess, n))

    # Sliding-window consecutive identical bar runs (>= _BAR_RUN_MIN_LEN)
    run_start = 0
    while run_start < n:
        anchor = bar_sigs[run_start]
        run_end = run_start + 1
        while run_end < n and _bars_similar(anchor, bar_sigs[run_end], sim_threshold):
            run_end += 1
        if (run_end - run_start) >= _BAR_RUN_MIN_LEN:
            looped.update(range(run_start + (_BAR_RUN_MIN_LEN - 1), run_end))
        run_start = run_end
    return looped


def compute_dense_prm_token_rewards(
    hyp_ids: Sequence[int],
    ref_ids: Sequence[int],
    id2tok: Id2Tok,
    *,
    seq_len: int,
    hit_eos: bool = True,
    sys_count_pred: Optional[float] = None,
) -> List[float]:
    """Compute localized bar-level process rewards over generated token positions ``[0, seq_len)``.

    Zero extra GPU forward passes; runs analytically on CPU in ``< 0.3 ms`` per rollout.
    Returns all zeros on negative controls (empty ``ref_ids``) so sequence-level
    ``[-1.0, +1.0]`` abstention advantages remain undiluted.
    """
    n_seq = max(0, int(seq_len))
    if n_seq == 0:
        return []
    r_tok = [0.0] * n_seq

    _, ref_toks, _ = _clean_sequence_with_eos(ref_ids, id2tok)
    ref_non_schema = [t for t in ref_toks if not t.startswith("<schema:")]
    if not ref_non_schema:
        # Negative control bypass
        return r_tok

    hyp_raw = _to_int_list(hyp_ids)
    hyp_toks: List[str] = []
    hyp_pos: List[int] = []
    eos_pos: Optional[int] = None
    for pos, tid in enumerate(hyp_raw):
        tok = _lookup_tok(tid, id2tok)
        if tok in _SPECIAL_EOS:
            eos_pos = pos
            break
        if tok in _SPECIAL_SKIP or not tok:
            continue
        hyp_toks.append(tok)
        hyp_pos.append(pos)

    if not hyp_toks:
        return r_tok

    hyp_hdr_end, hyp_bars = _parse_bars_with_spans_and_meter(hyp_toks)
    ref_hdr_end, ref_bars = _parse_bars_with_spans_and_meter(ref_toks)

    # 1. Header span reward (Counter multiset F1, including ("<transpose>", dia, chr))
    if hyp_hdr_end > 0:
        h_hdr = _extract_header_multiset(hyp_toks[:hyp_hdr_end])
        r_hdr_cnt = _extract_header_multiset(ref_toks[:ref_hdr_end])
        if r_hdr_cnt:
            denom_h = sum(h_hdr.values()) + sum(r_hdr_cnt.values())
            inter_h = sum((h_hdr & r_hdr_cnt).values())
            r_hdr = (2.0 * float(inter_h)) / float(denom_h) if denom_h > 0 else 1.0
        elif h_hdr:
            r_hdr = 0.0
        else:
            r_hdr = 1.0
        for idx_t in range(hyp_hdr_end):
            p = hyp_pos[idx_t]
            if 0 <= p < n_seq:
                r_tok[p] = float(r_hdr)

    # 2. Per-bar localized rewards (bar note F1 + bar meter + bar anti-loop + system validity)
    if hyp_bars:
        bar_f1s, matched_ref_idxs = _compute_per_bar_note_f1(
            [b["notes"] for b in hyp_bars],
            [b["notes"] for b in ref_bars],
        )
        ref_bar_pitched_staves: List[set[int]] = [
            {nk[0] for nk in rb["notes"]} for rb in ref_bars
        ]
        looped_idxs = _find_tail_looped_bar_indices([b["norm_sig"] for b in hyp_bars])
        ref_n_sys = 1 + sum(1 for t in ref_toks if t in _SYS_TOKENS)
        if sys_count_pred is not None and math.isfinite(float(sys_count_pred)) and float(sys_count_pred) >= 0.5:
            target_n_sys = max(ref_n_sys, int(round(float(sys_count_pred))))
        else:
            target_n_sys = ref_n_sys

        for b_idx, b in enumerate(hyp_bars):
            r_meter_k = 1.0 if b["meter_valid"] else 0.0
            # Close bar-rest meter hack: do NOT award r_meter_k=1.0 when a staff
            # emitted bar-rest while ref has pitched notes on that staff.
            if r_meter_k > 0.0 and b["bar_rest_staves"] and ref_bars:
                ref_j = matched_ref_idxs[b_idx]
                if ref_j is None and b_idx < len(ref_bars):
                    ref_j = b_idx
                if ref_j is not None and (
                    b["bar_rest_staves"] & ref_bar_pitched_staves[ref_j]
                ):
                    r_meter_k = 0.0
            loop_ok_k = 0.0 if b_idx in looped_idxs else 1.0
            sys_ok_k = 1.0 if int(b["sys_idx"]) < target_n_sys else 0.0
            r_bar = (
                0.45 * float(bar_f1s[b_idx])
                + 0.25 * r_meter_k
                + 0.15 * loop_ok_k
                + 0.15 * sys_ok_k
            )
            for idx_t in range(int(b["t_start"]), int(b["t_end"])):
                if 0 <= idx_t < len(hyp_pos):
                    p = hyp_pos[idx_t]
                    if 0 <= p < n_seq:
                        r_tok[p] = float(r_bar)

    # 3. Terminal <eos> token shaping
    valid_positions = [p for p in hyp_pos if 0 <= p < n_seq]
    if hit_eos and eos_pos is not None and 0 <= eos_pos < n_seq:
        if valid_positions:
            r_tok[eos_pos] = sum(r_tok[p] for p in valid_positions) / float(len(valid_positions))
        else:
            r_tok[eos_pos] = 1.0
    elif (not hit_eos) and valid_positions:
        r_tok[valid_positions[-1]] = 0.0

    return r_tok


def score_bekern_rollout(
    hyp_ids: Sequence[int],
    ref_ids: Sequence[int],
    id2tok: Id2Tok,
    sys_count_pred: Optional[float] = None,
    hit_eos: Optional[bool] = None,
) -> Tuple[float, Dict[str, float]]:
    """Score one autoregressive rollout ``hyp_ids`` against ground-truth ``ref_ids``.

    Returns ``(reward, metrics)`` where for normal music pages:
      ``reward = 0.45*tok_lcs + 0.30*bar_note_f1 + 0.15*sys_completeness
                 + 0.10*r_meter + (0.12*expr_l3_f1 if has_ref_expr else 0.0)
                 - 0.10*rbe_penalty - 0.15*staff_drop_penalty
                 - tail_bar_loop_penalty - multirest_double_emit_penalty
                 - sys_count_alignment_penalty - span_balance_penalty
                 - spine_collapse_penalty - staff_count_consistency_penalty``

    For negative controls (empty ``ref_ids`` / zero non-schema music tokens):
      ``reward = +1.0`` for clean abstention, ``-1.0`` for any hallucinated tokens.
    """
    hyp_clean_ids, hyp_toks, inferred_eos = _clean_sequence_with_eos(hyp_ids, id2tok)
    ref_clean_ids, ref_toks, _ = _clean_sequence_with_eos(ref_ids, id2tok)
    effective_hit_eos = inferred_eos if hit_eos is None else bool(hit_eos)

    # 0. Negative control (blank / prose page with empty reference music tokens)
    ref_non_schema = [t for t in ref_toks if not t.startswith("<schema:")]
    if len(ref_non_schema) == 0:
        hyp_non_schema = [t for t in hyp_toks if not t.startswith("<schema:")]
        clean_abstain = len(hyp_non_schema) == 0
        nc_reward = 1.0 if clean_abstain else -1.0
        nc_fp_pen = 0.0 if clean_abstain else 1.0
        metrics_nc: Dict[str, float] = {
            "reward": float(nc_reward),
            "tok_lcs": 1.0 if clean_abstain else 0.0,
            "bar_note_f1": 1.0 if clean_abstain else 0.0,
            "sys_completeness": 1.0 if clean_abstain else 0.0,
            "r_meter": 1.0 if clean_abstain else 0.0,
            "r_meter_valid_bars": 0.0,
            "r_meter_checked_bars": 0.0,
            "expr_music_f1": 0.0,
            "has_ref_expr_music": 0.0,
            "l3_text_f1": 0.0,
            "has_ref_l3_text": 0.0,
            "expr_l3_f1": 0.0,
            "has_ref_expr": 0.0,
            "is_neg_control": 1.0,
            "nc_fp_penalty": float(nc_fp_pen),
            "rbe_penalty": 0.0,
            "staff_drop_penalty": 0.0,
            "tail_bar_loop_penalty": 0.0,
            "bar_loop_penalty": 0.0,
            "bar_loop_excess_bars": 0.0,
            "no_eos_penalty": 0.0,
            "hit_eos": 1.0 if effective_hit_eos else 0.0,
            "multirest_double_emit_penalty": 0.0,
            "multirest_violations": 0.0,
            "sys_count_alignment_penalty": 0.0,
            "span_balance_penalty": 0.0,
            "unclosed_spans": 0.0,
            "orphan_closers": 0.0,
            "spine_collapse_penalty": 0.0,
            "collapsed_spines": 0.0,
            "partial_collapsed_spines": 0.0,
            "empty_spines_hyp": 0.0,
            "dropped_staves": 0.0,
            "max_staves_hyp": 0.0,
            "max_staves_ref": 0.0,
            "staff_count_consistency_penalty": 0.0,
            "staff_count_drift": 0.0,
            "transpose_mismatch_penalty": 0.0,
            "transpose_mismatched_staves": 0.0,
            "header_explosion_penalty": 0.0,
            "header_excess_defs": 0.0,
            "ngram_spam_penalty": 0.0,
            "ngram_spam_excess": 0.0,
            "cross_system_dup_penalty": 0.0,
            "cross_system_dup_count": 0.0,
            "n_sys_hyp": 0.0,
            "n_sys_ref": 0.0,
            "m_hyp": 0.0,
            "m_ref": 0.0,
            "rest_hyp": 0.0,
            "rest_ref": 0.0,
            "max_voice_hyp": 0.0,
            "max_voice_ref": 0.0,
        }
        return float(nc_reward), metrics_nc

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

    # 4b. Boundary-tolerant bar-duration consistency reward r_meter (+0.10)
    r_meter, r_meter_valid_bars, r_meter_checked_bars = compute_r_meter(hyp_toks)

    # 4c. Split Layer-2 closed-set musical expression vs Layer-3 text-span F1 (+0.12 budget)
    expr_music_f1, has_ref_expr_music = compute_expr_music_f1(hyp_toks, ref_toks)
    l3_text_f1, has_ref_l3_text = compute_l3_text_f1(hyp_toks, ref_toks)
    if has_ref_expr_music and has_ref_l3_text:
        expr_reward = _EXPR_MUSIC_SPLIT_WEIGHT * expr_music_f1 + _L3_TEXT_SPLIT_WEIGHT * l3_text_f1
        expr_l3_f1 = expr_reward / _EXPR_L3_WEIGHT
        has_ref_expr = True
    elif has_ref_expr_music:
        expr_reward = _EXPR_L3_WEIGHT * expr_music_f1
        expr_l3_f1 = expr_music_f1
        has_ref_expr = True
    elif has_ref_l3_text:
        expr_reward = _EXPR_L3_WEIGHT * l3_text_f1
        expr_l3_f1 = l3_text_f1
        has_ref_expr = True
    else:
        expr_reward = 0.0
        expr_l3_f1 = 0.0
        has_ref_expr = False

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

    # 13. Per-staff <transpose> mismatch penalty
    transpose_mismatch_penalty, transpose_mismatched_staves = (
        compute_transpose_mismatch_penalty(hyp_toks, ref_toks=ref_toks)
    )

    # 14. Per-system header explosion (<staff-def> / <part>) penalty
    header_explosion_penalty, header_excess_defs = (
        compute_header_explosion_penalty(hyp_toks, ref_toks=ref_toks)
    )

    # 15. Layer-3 n-gram spam penalty (<dir> / @* / </text_span>)
    ngram_spam_penalty, ngram_spam_excess = compute_ngram_spam_penalty(
        hyp_toks, ref_toks=ref_toks
    )

    # 16. Cross-system duplicate copy penalty (net of ref_toks)
    cross_system_dup_penalty, cross_system_dup_count = (
        compute_cross_system_dup_penalty(hyp_toks, ref_toks=ref_toks)
    )

    reward = (
        0.45 * tok_lcs
        + 0.30 * bar_note_f1
        + 0.15 * sys_completeness
        + _R_METER_WEIGHT * r_meter
        + expr_reward
        - 0.10 * rbe_penalty
        - 0.15 * staff_drop_penalty
        - tail_bar_loop_penalty
        - multirest_double_emit_penalty
        - sys_count_alignment_penalty
        - span_balance_penalty
        - spine_collapse_penalty
        - staff_count_consistency_penalty
        - transpose_mismatch_penalty
        - header_explosion_penalty
        - ngram_spam_penalty
        - cross_system_dup_penalty
    )

    metrics: Dict[str, float] = {
        "reward": float(reward),
        "tok_lcs": float(tok_lcs),
        "bar_note_f1": float(bar_note_f1),
        "sys_completeness": float(sys_completeness),
        "r_meter": float(r_meter),
        "r_meter_valid_bars": float(r_meter_valid_bars),
        "r_meter_checked_bars": float(r_meter_checked_bars),
        "expr_music_f1": float(expr_music_f1),
        "has_ref_expr_music": 1.0 if has_ref_expr_music else 0.0,
        "l3_text_f1": float(l3_text_f1),
        "has_ref_l3_text": 1.0 if has_ref_l3_text else 0.0,
        "expr_l3_f1": float(expr_l3_f1),
        "has_ref_expr": 1.0 if has_ref_expr else 0.0,
        "is_neg_control": 0.0,
        "nc_fp_penalty": 0.0,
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
        "partial_collapsed_spines": float(spine_metrics["partial_collapsed_spines"]),
        "empty_spines_hyp": float(spine_metrics["empty_spines_hyp"]),
        "dropped_staves": float(spine_metrics["dropped_staves"]),
        "max_staves_hyp": float(spine_metrics["max_staves_hyp"]),
        "max_staves_ref": float(spine_metrics["max_staves_ref"]),
        "staff_count_consistency_penalty": float(staff_count_consistency_penalty),
        "staff_count_drift": float(staff_count_drift),
        "transpose_mismatch_penalty": float(transpose_mismatch_penalty),
        "transpose_mismatched_staves": float(transpose_mismatched_staves),
        "header_explosion_penalty": float(header_explosion_penalty),
        "header_excess_defs": float(header_excess_defs),
        "ngram_spam_penalty": float(ngram_spam_penalty),
        "ngram_spam_excess": float(ngram_spam_excess),
        "cross_system_dup_penalty": float(cross_system_dup_penalty),
        "cross_system_dup_count": float(cross_system_dup_count),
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

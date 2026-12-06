#!/usr/bin/env python3
"""Clean 3-Term Smooth Multiplicative RLVR Verifier (Sub-Shift 3A / EXP-L4 v24_clean).

Pure-Python, sub-3ms/sample verifiable reward for UniOMR v2 GRPO/RLVR post-training,
replacing the 13-weight additive Verifier v2/v23 with an orthogonal, zero-cliff
multiplicative formulation:

- **Negative-Control branch (``is_neg_control=True``):**
    ``R = +1.0`` iff ``len(non_schema(pred)) == 0 and terminated_eos``, else ``-1.0``.

- **Music branch (``is_neg_control=False``):**
    ``R = S_content * G_struct``

  where:
    - ``S_content``:
        - ``layer_mask == 15`` (bekern-full):
          ``0.60 * DP_Note_F1 + 0.25 * tok_lcs + 0.15 * expr_l3_f1``
        - otherwise:
          ``0.70 * DP_Note_F1 + 0.30 * tok_lcs``
        with ``DP_Note_F1`` computed via banded Needleman-Wunsch measure alignment
        (``band = max(16, |M_p - M_r| + 8)``, capped at ``<= 128`` measures) over
        per-measure pitched-note multisets ``(staff, voice, step, oct, alter, dur)``.

    - ``G_struct`` (smooth floor in ``[0.25, 1.0]``, NO hard 0-cliff):
        ``0.25 + 0.75 * (strict_syntax_ok + staff_consist_ok + eos_no_loop_ok + r_meter) / 4.0``
        combining 4 orthogonal zero-hyperparameter structural invariants.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import rlvr_grpo  # noqa: E402
import rlvr_verifier  # noqa: E402

Id2Tok = Union[Mapping[int, str], Sequence[str]]

# ---------------------------------------------------------------------------
# Constants (Zero-hyperparameter orthogonal structure + 3-term content weights)
# ---------------------------------------------------------------------------

W_DP_NOTE_F1_FULL: float = 0.60
W_TOK_LCS_FULL: float = 0.25
W_EXPR_L3_FULL: float = 0.15

W_DP_NOTE_F1_BASE: float = 0.70
W_TOK_LCS_BASE: float = 0.30

G_STRUCT_FLOOR: float = 0.25
G_STRUCT_SPAN: float = 0.75

DP_MAX_MEASURES: int = 128
DP_MIN_BAND: int = 16
DP_BAND_MARGIN: int = 8

_SPECIAL_SKIP = frozenset(("<pad>", "<bos>", "PAD", "BOS"))
_SPECIAL_EOS = frozenset(("<eos>", "EOS"))
_SYS_TOKENS = frozenset(("<sys>", "SYS"))
_SCHEMA_TOKENS = frozenset(bekern_full.SCHEMA_TOKENS)
_LEGACY_SCHEMA_TOKENS = frozenset(("<schema:v1>", "<schema:v2>", "<schema:v2a>"))
_TEXT_SPAN_OPENS = frozenset(bekern_full.TEXT_SPAN_OPEN_TOKENS)
_TEXT_SPAN_CLOSE = str(bekern_full.TEXT_SPAN_CLOSE_TOKEN)

_STEPS = frozenset(("A", "B", "C", "D", "E", "F", "G"))
_OCTAVES = frozenset(("-1", "0", "1", "2", "3", "4", "5", "6", "7", "8"))
_ALTERS = frozenset(("a-2", "a-1", "a1", "a2"))
_DURATIONS = frozenset(
    ("breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th", "128th")
)
_REST_TOKENS = frozenset(("bar-rest", "rest"))
_DOT_TOKEN = "dot"
_STAFF_SEP = "<staff>"

_LEGACY_FSA_VOCAB = frozenset(
    tok
    for tok in bekern_full.FULL_VOCAB[: bekern_full.LEGACY_VOCAB_SIZE]
    if tok not in _SPECIAL_SKIP and tok not in _SPECIAL_EOS
) | {"<pickup>"}
_EXPR_L23_TOKENS = frozenset(
    tok
    for tok, tid in bekern_full.FULL_TOKEN_TO_ID.items()
    if bekern_full.TOKEN_LAYER_ID[tid] in (2, 3)
)


# ---------------------------------------------------------------------------
# Token Normalization & Layer Extraction
# ---------------------------------------------------------------------------

def _lookup_tok(tid: int, id2tok: Optional[Id2Tok]) -> str:
    if id2tok is None:
        return bekern_full.FULL_ID_TO_TOKEN.get(tid, "")
    if isinstance(id2tok, Mapping):
        return str(id2tok.get(tid, ""))
    if 0 <= tid < len(id2tok):
        return str(id2tok[tid])
    return ""


def normalize_tokens(
    seq: Union[str, Sequence[str], Sequence[int], None],
    id2tok: Optional[Id2Tok] = None,
) -> List[str]:
    """Normalize string, token-list, or token-ID sequence into cleaned token strings."""
    if seq is None:
        return []
    if isinstance(seq, str):
        raw: List[str] = seq.split()
    else:
        items = seq.tolist() if hasattr(seq, "tolist") else list(seq)
        if not items:
            return []
        first = items[0]
        if isinstance(first, int) or type(first).__name__.startswith(("int", "uint")):
            raw = [_lookup_tok(int(t), id2tok) for t in items]
        else:
            raw = [str(t) for t in items]

    out: List[str] = []
    for tok in raw:
        if not tok:
            continue
        if tok in _SPECIAL_EOS:
            break
        if tok in _SPECIAL_SKIP:
            continue
        out.append(tok)
    return out


def non_schema_tokens(toks: Sequence[str]) -> List[str]:
    """Return all tokens excluding ``<schema:*>`` markers."""
    return [t for t in toks if t not in _SCHEMA_TOKENS]


def _strip_layer3_and_schema(toks: Sequence[str]) -> List[str]:
    """Return music-layer tokens only (strips ``<schema:*>`` and Layer-3 text spans)."""
    music: List[str] = []
    in_text_span = False
    for tok in toks:
        if in_text_span:
            if tok == _TEXT_SPAN_CLOSE:
                in_text_span = False
            continue
        if tok in _TEXT_SPAN_OPENS:
            in_text_span = True
            continue
        if tok in _SCHEMA_TOKENS or tok == _TEXT_SPAN_CLOSE:
            continue
        music.append(tok)
    return music


def _extract_expr_layer3_tokens(toks: Sequence[str]) -> List[str]:
    """Extract Layer-2 expressive music tokens and Layer-3 text-span tokens."""
    out: List[str] = []
    in_text_span = False
    for tok in toks:
        if in_text_span:
            out.append(tok)
            if tok == _TEXT_SPAN_CLOSE:
                in_text_span = False
            continue
        if tok in _TEXT_SPAN_OPENS:
            in_text_span = True
            out.append(tok)
            continue
        if tok in _EXPR_L23_TOKENS:
            out.append(tok)
    return out


def _is_barline(tok: str) -> bool:
    return tok == "bar" or tok == "=" or (tok.startswith("bar-") and tok != "bar-rest")


def _parse_voice_idx(tok: str) -> int:
    if tok.startswith("voice-"):
        suffix = tok[6:]
        if suffix.isdigit():
            return int(suffix)
    return 0


# ---------------------------------------------------------------------------
# Banded Needleman-Wunsch DP Measure-Aligned Note F1
# ---------------------------------------------------------------------------

def parse_measure_notes(music_toks: Sequence[str]) -> List[Counter]:
    """Parse music-layer tokens into per-measure multisets of ``(staff, voice, step, oct, alter, dur)``."""
    n_toks = len(music_toks)
    if n_toks == 0:
        return []

    sys_tokens = _SYS_TOKENS
    rest_tokens = _REST_TOKENS
    durations = _DURATIONS
    steps = _STEPS
    octaves = _OCTAVES
    alters = _ALTERS
    dot_tok = _DOT_TOKEN
    staff_sep = _STAFF_SEP

    cur_staff = 1
    cur_voice = 1
    cur_dur = ""
    measures: List[Counter] = []
    cur_bar: Counter = Counter()
    bar_has_any = False

    i = 0
    while i < n_toks:
        tok = music_toks[i]
        if tok == "bar" or tok == "=" or (tok.startswith("bar-") and tok != "bar-rest"):
            measures.append(cur_bar)
            cur_bar = Counter()
            bar_has_any = False
            cur_staff = 1
            cur_voice = 1
            cur_dur = ""
            i += 1
            continue

        if tok in durations:
            cur_dur = tok
            bar_has_any = True
            i += 1
            continue

        if tok in steps and (i + 1) < n_toks and music_toks[i + 1] in octaves:
            step = tok
            octave = music_toks[i + 1]
            alter = ""
            j = i + 2
            if j < n_toks and music_toks[j] in alters:
                alter = music_toks[j]
                j += 1
            while j < n_toks and music_toks[j] == dot_tok:
                j += 1
            cur_bar[(cur_staff, cur_voice, step, octave, alter, cur_dur)] += 1
            bar_has_any = True
            i = j
            continue

        if tok in sys_tokens:
            if bar_has_any:
                measures.append(cur_bar)
                cur_bar = Counter()
                bar_has_any = False
            cur_staff = 1
            cur_voice = 1
            cur_dur = ""
            i += 1
            continue

        if tok == staff_sep:
            cur_staff += 1
            cur_voice = 1
            cur_dur = ""
            bar_has_any = True
            i += 1
            continue

        if tok.startswith("voice-"):
            suffix = tok[6:]
            if suffix.isdigit():
                cur_voice = int(suffix)
                cur_dur = ""
                bar_has_any = True
                i += 1
                continue

        if tok in rest_tokens:
            bar_has_any = True
            i += 1
            if tok == "rest":
                if i < n_toks and music_toks[i] in durations:
                    i += 1
                while i < n_toks and music_toks[i] == dot_tok:
                    i += 1
            continue

        bar_has_any = True
        i += 1

    if bar_has_any:
        measures.append(cur_bar)

    return measures


def compute_dp_note_f1(
    pred_bars: Sequence[Counter],
    ref_bars: Sequence[Counter],
    *,
    max_measures: int = DP_MAX_MEASURES,
) -> float:
    """Banded Needleman-Wunsch measure-aligned pitched-note multiset F1.

    Respects ``(staff, voice, step, oct, alter, dur)`` multisets per measure with:
      - ``band = max(16, |M_p - M_r| + 8)``
      - Measure count capped at ``max_measures <= 128`` for guaranteed ``< 1 ms`` runtime.
    """
    h_bars = [c for c in pred_bars if c][:max_measures]
    r_bars = [c for c in ref_bars if c][:max_measures]

    total_hyp = sum(sum(c.values()) for c in h_bars)
    total_ref = sum(sum(c.values()) for c in r_bars)
    if total_hyp == 0 and total_ref == 0:
        return 1.0
    if total_hyp == 0 or total_ref == 0:
        return 0.0

    m = len(h_bars)
    n = len(r_bars)

    ref_inv: Dict[Any, List[Tuple[int, int]]] = {}
    for j, cr in enumerate(r_bars):
        for note, rc in cr.items():
            lst = ref_inv.get(note)
            if lst is None:
                ref_inv[note] = [(j, rc)]
            else:
                lst.append((j, rc))

    band = max(DP_MIN_BAND, abs(m - n) + DP_BAND_MARGIN)
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)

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
            continue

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

        prev, curr = curr, prev

    tp = prev[n]
    return (2.0 * float(tp)) / float(total_hyp + total_ref)


def _fast_tok_lcs_f1(pred_toks: Sequence[str], ref_toks: Sequence[str]) -> float:
    """Exact bit-parallel token LCS F1 (``2 * LCS / (|pred| + |ref|)``)."""
    n_p = len(pred_toks)
    n_r = len(ref_toks)
    if n_p == 0 and n_r == 0:
        return 1.0
    if n_p == 0 or n_r == 0:
        return 0.0
    sym_map: Dict[str, int] = {}
    pred_ids: List[int] = []
    for t in pred_toks:
        sid = sym_map.get(t)
        if sid is None:
            sid = len(sym_map)
            sym_map[t] = sid
        pred_ids.append(sid)
    ref_ids: List[int] = []
    for t in ref_toks:
        sid = sym_map.get(t)
        if sid is None:
            sid = len(sym_map)
            sym_map[t] = sid
        ref_ids.append(sid)
    lcs_len = rlvr_verifier._bit_parallel_lcs_len(pred_ids, ref_ids)
    return (2.0 * float(lcs_len)) / float(n_p + n_r)


# ---------------------------------------------------------------------------
# 4 Orthogonal Zero-Hyperparameter Structural Invariants
# ---------------------------------------------------------------------------

def _check_strict_syntax_and_staves_with_count(toks: Sequence[str]) -> Tuple[float, float, int]:
    """Return ``(strict_syntax_ok, staff_consist_ok, n_staves)``.

    - ``strict_syntax_ok``:
        1. Non-empty music content.
        2. Balanced Layer-3 text spans (no nested open, no stray close, no unclosed open).
        3. Zero legacy ``<schema:v1|v2|v2a>`` tokens; if ``<schema:full>`` is present,
           header must declare at least one ``<staff-def>``.
    - ``staff_consist_ok``:
        Header staff count (``<staff-def>`` or header ``clef-*``) matches modal body
        staff count across measures, and multi-staff headers emit ``<staff>`` separators.
    """
    if not toks:
        return 0.0, 0.0, 0

    has_schema_full = False
    has_legacy_schema = False
    has_music = False
    text_spans_balanced = True
    in_text = False

    n = len(toks)
    body_start = n
    in_header = True
    hdr_staff_defs = 0
    hdr_clefs = 0

    for i, t in enumerate(toks):
        if t == "<schema:full>":
            has_schema_full = True
        elif t in _LEGACY_SCHEMA_TOKENS:
            has_legacy_schema = True
        if t not in _SCHEMA_TOKENS:
            has_music = True

        if in_text:
            if t == _TEXT_SPAN_CLOSE:
                in_text = False
            elif t in _TEXT_SPAN_OPENS:
                text_spans_balanced = False
            continue
        if t in _TEXT_SPAN_OPENS:
            in_text = True
            continue
        if t == _TEXT_SPAN_CLOSE:
            text_spans_balanced = False
            continue

        if in_header:
            if t == "<staff-def>":
                hdr_staff_defs += 1
                continue
            if t.startswith("clef-"):
                hdr_clefs += 1
                continue
            if (
                t in _SCHEMA_TOKENS
                or t in ("<part>", "<group>", "</group>")
                or t.startswith("key")
                or t.startswith("time-")
                or t.startswith("bar-repeat")
            ):
                continue
            body_start = i
            in_header = False

    if in_text:
        text_spans_balanced = False

    schema_ok = (not has_legacy_schema) and (
        (not has_schema_full) or (hdr_staff_defs > 0)
    )
    strict_syntax_ok = 1.0 if (has_music and text_spans_balanced and schema_ok) else 0.0

    # Body staff consistency
    n_header_staves = hdr_staff_defs if hdr_staff_defs > 0 else hdr_clefs
    measure_staves: List[int] = []
    cur_staves = 1
    cur_has_tok = False
    has_any_staff_sep = False
    in_text = False
    for t in toks[body_start:]:
        if in_text:
            if t == _TEXT_SPAN_CLOSE:
                in_text = False
            continue
        if t in _TEXT_SPAN_OPENS:
            in_text = True
            continue
        if t in _SYS_TOKENS or _is_barline(t):
            if cur_has_tok:
                measure_staves.append(cur_staves)
            cur_staves = 1
            cur_has_tok = False
            continue
        if t == _STAFF_SEP:
            cur_staves += 1
            has_any_staff_sep = True
            cur_has_tok = True
            continue
        if t not in _SCHEMA_TOKENS and t != _TEXT_SPAN_CLOSE:
            cur_has_tok = True
    if cur_has_tok:
        measure_staves.append(cur_staves)

    modal_body_staves = 0
    if measure_staves:
        counts: Dict[int, int] = {}
        for s in measure_staves:
            counts[s] = counts.get(s, 0) + 1
        modal_body_staves = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

    if modal_body_staves == 0:
        staff_consist_ok = 0.0
    elif n_header_staves > 0:
        ok = (n_header_staves == modal_body_staves) and (
            n_header_staves == 1 or has_any_staff_sep
        )
        staff_consist_ok = 1.0 if ok else 0.0
    else:
        staff_consist_ok = 1.0 if modal_body_staves == 1 else 0.0

    n_pred_staves = n_header_staves if n_header_staves > 0 else modal_body_staves
    return strict_syntax_ok, staff_consist_ok, n_pred_staves


def _check_strict_syntax_and_staves(toks: Sequence[str]) -> Tuple[float, float]:
    """Return ``(strict_syntax_ok, staff_consist_ok)`` each in ``{0.0, 1.0}``."""
    s_ok, st_ok, _ = _check_strict_syntax_and_staves_with_count(toks)
    return s_ok, st_ok


_CHORD_TOKENS = frozenset({"chord", "<chord>"})


def check_structural_invariants(
    toks: Sequence[str],
    n_header_staves: int = 0,
) -> Dict[str, Any]:
    """3 deterministic, 100% style/era-invariant structural guards (Ideator 4):

    1. **Within-system per-bar staff-count invariance:** Every bar within the
       same ``<sys>`` must have identical ``<staff>`` count and
       ``<= n_header_staves`` (allows orchestral ossia/hidden staves *across*
       different systems, catches single-bar/mid-system staff drops &
       ``parts=8/4`` or ``parts=2/4`` drift).
    2. **Tie-pitch identity + closure:** ``tie-start`` on ``(staff, voice, pitch)``
       must resolve to ``tie-stop`` on the same pitch in the same ``(staff, voice)``.
    3. **No duplicate identical pitch inside a single-voice chord:** Catches
       autoregressive chord-stutter hallucinations without penalizing dense
       20c clusters (distinct pitches/accidentals) or cross-voice unisons.
    """
    if not toks:
        return {
            "within_sys_staff_ok": 1.0,
            "tie_consistency_ok": 1.0,
            "chord_no_dup_pitch_ok": 1.0,
            "within_sys_bad_bars": 0,
            "total_bars": 0,
            "tie_violations": 0,
            "tie_events": 0,
            "dup_pitch_chords": 0,
            "total_chords": 0,
            "extra_struct_penalty": 0.0,
        }

    # Skip header tokens (same logic as _check_strict_syntax_and_staves_with_count)
    n = len(toks)
    body_start = n
    in_header = True
    in_text = False
    hdr_staff_defs = 0
    hdr_clefs = 0
    for i, t in enumerate(toks):
        if in_text:
            if t == _TEXT_SPAN_CLOSE:
                in_text = False
            continue
        if t in _TEXT_SPAN_OPENS:
            in_text = True
            continue
        if in_header:
            if t == "<staff-def>":
                hdr_staff_defs += 1
                continue
            if t.startswith("clef-"):
                hdr_clefs += 1
                continue
            if (
                t in _SCHEMA_TOKENS
                or t in ("<part>", "<group>", "</group>")
                or t.startswith("key")
                or t.startswith("time-")
                or t.startswith("bar-repeat")
            ):
                continue
            body_start = i
            in_header = False
            break

    eff_hdr_staves = int(n_header_staves) if int(n_header_staves) > 0 else (
        hdr_staff_defs if hdr_staff_defs > 0 else hdr_clefs
    )

    # ── Guard 1: Within-system per-bar staff-count invariance ──
    sys_bar_staves: List[List[int]] = []
    cur_sys_bars: List[int] = []
    cur_bar_staves = 1
    cur_bar_has_tok = False
    in_text = False
    for t in toks[body_start:]:
        if in_text:
            if t == _TEXT_SPAN_CLOSE:
                in_text = False
            continue
        if t in _TEXT_SPAN_OPENS:
            in_text = True
            continue
        if t in _SYS_TOKENS:
            if cur_bar_has_tok:
                cur_sys_bars.append(cur_bar_staves)
                cur_bar_staves = 1
                cur_bar_has_tok = False
            if cur_sys_bars:
                sys_bar_staves.append(cur_sys_bars)
                cur_sys_bars = []
            continue
        if _is_barline(t):
            if cur_bar_has_tok:
                cur_sys_bars.append(cur_bar_staves)
            cur_bar_staves = 1
            cur_bar_has_tok = False
            continue
        if t == _STAFF_SEP:
            cur_bar_staves += 1
            cur_bar_has_tok = True
            continue
        if t not in _SCHEMA_TOKENS and t != _TEXT_SPAN_CLOSE:
            cur_bar_has_tok = True
    if cur_bar_has_tok:
        cur_sys_bars.append(cur_bar_staves)
    if cur_sys_bars:
        sys_bar_staves.append(cur_sys_bars)

    total_bars = 0
    bad_bars = 0
    for s_bars in sys_bar_staves:
        if not s_bars:
            continue
        counts = Counter(s_bars)
        modal_s = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        for bs in s_bars:
            total_bars += 1
            if bs != modal_s or (eff_hdr_staves > 0 and bs > eff_hdr_staves):
                bad_bars += 1
    within_sys_staff_ok = 1.0 if total_bars == 0 else max(0.0, 1.0 - float(bad_bars) / float(total_bars))

    # ── Guards 2 & 3: Tie-pitch identity+closure AND no duplicate pitch inside single-voice chord ──
    music_toks = _strip_layer3_and_schema(toks[body_start:])
    m_len = len(music_toks)
    cur_staff = 1
    cur_voice = 1
    last_pitch_by_sv: Dict[Tuple[int, int], Tuple[str, str, str]] = {}
    open_ties: Dict[Tuple[int, int], List[Tuple[str, str, str]]] = {}
    tie_events = 0
    tie_violations = 0

    # Chord tracking: notes linked by `chord` / `<chord>` in the same (staff, voice)
    in_chord_next = False
    cur_chord_sv: Optional[Tuple[int, int]] = None
    cur_chord_pitches: List[Tuple[str, str, str]] = []
    total_chords = 0
    dup_pitch_chords = 0

    def _flush_chord() -> None:
        nonlocal cur_chord_sv, cur_chord_pitches, total_chords, dup_pitch_chords
        if len(cur_chord_pitches) >= 2:
            total_chords += 1
            if len(set(cur_chord_pitches)) < len(cur_chord_pitches):
                dup_pitch_chords += 1
        cur_chord_sv = None
        cur_chord_pitches = []

    i = 0
    while i < m_len:
        tok = music_toks[i]
        if _is_barline(tok) or tok in _SYS_TOKENS:
            _flush_chord()
            in_chord_next = False
            cur_staff = 1
            cur_voice = 1
            i += 1
            continue
        if tok == _STAFF_SEP:
            _flush_chord()
            in_chord_next = False
            cur_staff += 1
            cur_voice = 1
            i += 1
            continue
        if tok.startswith("voice-"):
            _flush_chord()
            in_chord_next = False
            suf = tok[6:]
            if suf.isdigit():
                cur_voice = int(suf)
            i += 1
            continue
        if tok in _CHORD_TOKENS:
            in_chord_next = True
            i += 1
            continue
        if tok in _REST_TOKENS:
            _flush_chord()
            in_chord_next = False
            i += 1
            continue
        if tok in _STEPS and (i + 1) < m_len and music_toks[i + 1] in _OCTAVES:
            step = tok
            octave = music_toks[i + 1]
            alter = ""
            j = i + 2
            if j < m_len and music_toks[j] in _ALTERS:
                alter = music_toks[j]
                j += 1
            pitch = (step, octave, alter)
            sv = (cur_staff, cur_voice)
            last_pitch_by_sv[sv] = pitch
            if in_chord_next and cur_chord_sv == sv:
                cur_chord_pitches.append(pitch)
            else:
                _flush_chord()
                cur_chord_sv = sv
                cur_chord_pitches = [pitch]
            in_chord_next = False
            i = j
            continue
        if tok == "tie-start":
            tie_events += 1
            sv = (cur_staff, cur_voice)
            p = last_pitch_by_sv.get(sv)
            if p is None:
                tie_violations += 1
            else:
                open_ties.setdefault(sv, []).append(p)
            i += 1
            continue
        if tok == "tie-stop":
            tie_events += 1
            sv = (cur_staff, cur_voice)
            p = last_pitch_by_sv.get(sv)
            pending = open_ties.get(sv)
            if p is not None and pending and p in pending:
                pending.remove(p)
            else:
                tie_violations += 1
            i += 1
            continue
        i += 1

    _flush_chord()
    # Any unclosed tie-start at end of page counts as a closure violation
    for pending in open_ties.values():
        tie_violations += len(pending)

    tie_consistency_ok = 1.0 if tie_events == 0 else max(0.0, 1.0 - float(tie_violations) / float(tie_events))
    chord_no_dup_pitch_ok = (
        1.0 if total_chords == 0 else max(0.0, 1.0 - float(dup_pitch_chords) / float(total_chords))
    )
    extra_struct_penalty = 1.0 - (within_sys_staff_ok + tie_consistency_ok + chord_no_dup_pitch_ok) / 3.0

    return {
        "within_sys_staff_ok": float(within_sys_staff_ok),
        "tie_consistency_ok": float(tie_consistency_ok),
        "chord_no_dup_pitch_ok": float(chord_no_dup_pitch_ok),
        "within_sys_bad_bars": int(bad_bars),
        "total_bars": int(total_bars),
        "tie_violations": int(tie_violations),
        "tie_events": int(tie_events),
        "dup_pitch_chords": int(dup_pitch_chords),
        "total_chords": int(total_chords),
        "extra_struct_penalty": float(extra_struct_penalty),
    }


def _count_declared_or_modal_staves(toks: Sequence[str]) -> int:
    """Return header staff count (``<staff-def>`` or header ``clef-*``), falling back to modal body staves."""
    if not toks:
        return 0
    hdr_staff_defs = 0
    hdr_clefs = 0
    in_text = False
    body_start = len(toks)
    for i, t in enumerate(toks):
        if in_text:
            if t == _TEXT_SPAN_CLOSE:
                in_text = False
            continue
        if t in _TEXT_SPAN_OPENS:
            in_text = True
            continue
        if t == "<staff-def>":
            hdr_staff_defs += 1
            continue
        if t.startswith("clef-"):
            hdr_clefs += 1
            continue
        if (
            t in _SCHEMA_TOKENS
            or t in ("<part>", "<group>", "</group>", "<transpose>")
            or t.startswith("key")
            or t.startswith("time-")
            or t.startswith("bar-repeat")
            or t.startswith("lines-")
            or (t.lstrip("+-").isdigit() and len(t) <= 3)
        ):
            continue
        body_start = i
        break
    if hdr_staff_defs > 0:
        return hdr_staff_defs
    if hdr_clefs > 0:
        return hdr_clefs

    measure_staves: List[int] = []
    cur_staves = 1
    cur_has_tok = False
    in_text = False
    for t in toks[body_start:]:
        if in_text:
            if t == _TEXT_SPAN_CLOSE:
                in_text = False
            continue
        if t in _TEXT_SPAN_OPENS:
            in_text = True
            continue
        if t in _SYS_TOKENS or _is_barline(t):
            if cur_has_tok:
                measure_staves.append(cur_staves)
            cur_staves = 1
            cur_has_tok = False
            continue
        if t == _STAFF_SEP:
            cur_staves += 1
            cur_has_tok = True
            continue
        if t not in _SCHEMA_TOKENS and t != _TEXT_SPAN_CLOSE:
            cur_has_tok = True
    if cur_has_tok:
        measure_staves.append(cur_staves)
    if not measure_staves:
        return 0
    counts: Dict[int, int] = {}
    for s in measure_staves:
        counts[s] = counts.get(s, 0) + 1
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def has_phantom_all_rest_extra_staff(
    pred_toks: Sequence[str],
    ref_staves: int,
    *,
    min_rest_frac: float = 0.80,
) -> bool:
    """Detect phantom all-rest part hallucination when ``n_pred_staves > ref_staves``.

    Returns ``True`` iff the prediction declares/emits strictly more staves than
    ``ref_staves`` AND at least one staff has ``0`` pitched notes across the page
    with ``>= min_rest_frac`` (default ``80%``) of its bars being rest-only bars.
    Used inside ``staff_consist_ok`` (smooth ``G_struct`` gate, zero extra magic
    penalty weights) to cure hallucinated empty/rest parts (e.g. ``4->5`` or ``1->3``).
    """
    if ref_staves <= 0 or not pred_toks:
        return False
    n_pred_staves = _count_declared_or_modal_staves(pred_toks)
    if n_pred_staves <= ref_staves:
        return False

    music_toks = _strip_layer3_and_schema(pred_toks)
    if not music_toks:
        return False

    # Per-staff counters: staff_idx -> [bars_seen, rest_only_bars, pitched_notes]
    staff_stats: Dict[int, List[int]] = {}
    cur_staff = 1
    cur_has_pitched = False
    cur_has_rest = False
    cur_has_any = False

    def _flush_staff_bar() -> None:
        nonlocal cur_has_pitched, cur_has_rest, cur_has_any
        if not cur_has_any:
            return
        st = staff_stats.get(cur_staff)
        if st is None:
            st = [0, 0, 0]
            staff_stats[cur_staff] = st
        st[0] += 1
        if cur_has_rest and not cur_has_pitched:
            st[1] += 1
        cur_has_pitched = False
        cur_has_rest = False
        cur_has_any = False

    n = len(music_toks)
    i = 0
    while i < n:
        tok = music_toks[i]
        if tok in _SYS_TOKENS or _is_barline(tok):
            _flush_staff_bar()
            cur_staff = 1
            i += 1
            continue
        if tok == _STAFF_SEP:
            _flush_staff_bar()
            cur_staff += 1
            i += 1
            continue
        if tok in _STEPS and (i + 1) < n and music_toks[i + 1] in _OCTAVES:
            cur_has_pitched = True
            cur_has_any = True
            st = staff_stats.get(cur_staff)
            if st is None:
                st = [0, 0, 0]
                staff_stats[cur_staff] = st
            st[2] += 1
            i += 2
            continue
        if tok in _REST_TOKENS or tok == "<multirest>" or tok.startswith("multirest-"):
            cur_has_rest = True
            cur_has_any = True
            i += 1
            continue
        if tok not in ("<staff-def>", "<part>", "<group>", "</group>", "<transpose>") and not tok.startswith(("clef-", "key", "time-", "lines-", "voice-")):
            cur_has_any = True
        i += 1
    _flush_staff_bar()

    for _s_idx, (bars_seen, rest_bars, pitched_notes) in staff_stats.items():
        if bars_seen > 0 and pitched_notes == 0 and (float(rest_bars) / float(bars_seen)) >= float(min_rest_frac):
            return True
    return False


def _compute_r_meter(music_toks: Sequence[str]) -> Tuple[bool, float]:
    """Compute beat-conservation fraction ``r_meter`` via ``rlvr_grpo._walk_parse_and_meter``."""
    needs_bf = not rlvr_grpo._BF_METER_TOKENS.isdisjoint(music_toks)
    if needs_bf:
        fsa_toks = [t for t in music_toks if t in bekern_full.FULL_TOKEN_TO_ID and t not in _SPECIAL_SKIP and t not in _SPECIAL_EOS]
    else:
        fsa_toks = [t for t in music_toks if t in _LEGACY_FSA_VOCAB]
    if not fsa_toks:
        return False, 0.0
    parse_ok, _n_notes, n_valid_bars, n_checked_bars = rlvr_grpo._walk_parse_and_meter(
        fsa_toks, tol=rlvr_grpo.METER_TOL, use_bekern_full=needs_bf
    )
    if not parse_ok:
        return False, 0.0
    if n_checked_bars > 0:
        return True, float(n_valid_bars) / float(n_checked_bars)
    return True, 1.0


@dataclass
class ParsedCleanRef:
    """Pre-parsed reference sequence reused across all ``G`` rollouts of a page."""

    ref_clean: List[str]
    ref_music: List[str]
    ref_expr: List[str]
    ref_bars: List[Counter]
    ref_meter_parse_ok: bool
    is_neg_control: bool
    layer_mask: int
    ref_staves: int = 0


def prepare_clean_ref(
    ref_tokens: Union[str, Sequence[str], Sequence[int], None],
    *,
    is_neg_control: Optional[bool] = None,
    layer_mask: int = 15,
    id2tok: Optional[Id2Tok] = None,
) -> ParsedCleanRef:
    """Pre-parse reference tokens once per page for fast multi-rollout scoring."""
    ref_clean = normalize_tokens(ref_tokens, id2tok=id2tok)
    ref_non_schema = non_schema_tokens(ref_clean)
    eff_nc = (len(ref_non_schema) == 0) if is_neg_control is None else bool(is_neg_control)
    if eff_nc:
        return ParsedCleanRef(
            ref_clean=ref_clean,
            ref_music=[],
            ref_expr=[],
            ref_bars=[],
            ref_meter_parse_ok=True,
            is_neg_control=True,
            layer_mask=int(layer_mask),
            ref_staves=0,
        )
    ref_music = _strip_layer3_and_schema(ref_clean)
    ref_bars = parse_measure_notes(ref_music)
    ref_expr = _extract_expr_layer3_tokens(ref_clean) if (int(layer_mask) & 0b1111) == 15 else []
    ref_staves = _count_declared_or_modal_staves(ref_clean)
    return ParsedCleanRef(
        ref_clean=ref_clean,
        ref_music=ref_music,
        ref_expr=ref_expr,
        ref_bars=ref_bars,
        ref_meter_parse_ok=True,
        is_neg_control=False,
        layer_mask=int(layer_mask),
        ref_staves=int(ref_staves),
    )


# ---------------------------------------------------------------------------
# Main Entry Point: Clean 3-Term Smooth Multiplicative RLVR Reward
# ---------------------------------------------------------------------------

def compute_clean_rlvr_reward(
    pred_tokens: Union[str, Sequence[str], Sequence[int], None],
    ref_tokens: Union[str, Sequence[str], Sequence[int], None],
    is_neg_control: bool = False,
    terminated_eos: bool = True,
    layer_mask: int = 15,
    *,
    id2tok: Optional[Id2Tok] = None,
    _parsed_ref: Optional[ParsedCleanRef] = None,
    extra_struct_weight: float = 0.0,
) -> Dict[str, Any]:
    """Compute clean 3-term smooth multiplicative RLVR reward (``v24_clean``).

    - **NC branch (``is_neg_control=True``):**
        ``+1.0`` if ``len(non_schema(pred)) == 0 and terminated_eos``, else ``-1.0``.
    - **Music branch (``is_neg_control=False``):**
        ``R = S_content * G_struct``
        where:
          - ``S_content = 0.60 * DP_Note_F1 + 0.25 * tok_lcs + 0.15 * expr_l3_f1``
            if ``(layer_mask & 15) == 15``, else ``0.70 * DP_Note_F1 + 0.30 * tok_lcs``.
          - ``G_struct = 0.25 + 0.75 * (strict_syntax_ok + staff_consist_ok + eos_no_loop_ok + r_meter) / 4.0``.
    """
    pred_clean = normalize_tokens(pred_tokens, id2tok=id2tok)
    term_eos = bool(terminated_eos)

    pr = (
        _parsed_ref
        if _parsed_ref is not None
        else prepare_clean_ref(
            ref_tokens,
            is_neg_control=bool(is_neg_control),
            layer_mask=int(layer_mask),
            id2tok=id2tok,
        )
    )

    if pr.is_neg_control:
        pred_non_schema = non_schema_tokens(pred_clean)
        nc_pass = (len(pred_non_schema) == 0) and term_eos
        reward = 1.0 if nc_pass else -1.0
        return {
            "reward": float(reward),
            "s_content": 1.0 if nc_pass else 0.0,
            "g_struct": 1.0 if nc_pass else 0.0,
            "dp_note_f1": 1.0 if nc_pass else 0.0,
            "bar_note_f1": 1.0 if nc_pass else 0.0,
            "tok_lcs": 1.0 if nc_pass else 0.0,
            "expr_l3_f1": 0.0,
            "strict_syntax_ok": 1.0 if nc_pass else 0.0,
            "staff_consist_ok": 1.0 if nc_pass else 0.0,
            "eos_no_loop_ok": 1.0 if term_eos else 0.0,
            "r_meter": 1.0 if nc_pass else 0.0,
            "sys_completeness": 1.0 if nc_pass else 0.0,
            "rbe_penalty": 0.0,
            "staff_drop_penalty": 0.0,
            "dropped_system_penalty": 0.0,
            "no_eos_penalty": 0.0 if term_eos else 1.0,
            "loop_penalty": 0.0,
            "nc_fp_penalty": 0.0 if nc_pass else 1.0,
            "schema_staff_def_penalty": 0.0,
            "header_body_staff_penalty": 0.0,
            "voice_overflow_collapse_penalty": 0.0,
            "within_sys_staff_ok": 1.0,
            "tie_consistency_ok": 1.0,
            "chord_no_dup_pitch_ok": 1.0,
            "extra_struct_penalty": 0.0,
            "use_expr_weight": False,
            "is_neg_control": True,
            "terminated_eos": term_eos,
        }

    # 1. Content terms: DP_Note_F1, tok_lcs, and optional expr_l3_f1
    pred_music = _strip_layer3_and_schema(pred_clean)
    pred_bars = parse_measure_notes(pred_music)
    dp_note_f1 = compute_dp_note_f1(pred_bars, pr.ref_bars)
    tok_lcs = _fast_tok_lcs_f1(pred_clean, pr.ref_clean)

    use_expr = (int(layer_mask) & 0b1111) == 15
    if use_expr:
        pred_expr = _extract_expr_layer3_tokens(pred_clean)
        expr_l3_f1 = _fast_tok_lcs_f1(pred_expr, pr.ref_expr)
        s_content = (
            W_DP_NOTE_F1_FULL * dp_note_f1
            + W_TOK_LCS_FULL * tok_lcs
            + W_EXPR_L3_FULL * expr_l3_f1
        )
    else:
        expr_l3_f1 = 0.0
        s_content = W_DP_NOTE_F1_BASE * dp_note_f1 + W_TOK_LCS_BASE * tok_lcs

    # 2. Structural gate: 4 orthogonal zero-hyperparameter invariants
    strict_syntax_ok, staff_consist_ok, n_pred_staves = _check_strict_syntax_and_staves_with_count(pred_clean)
    if (
        staff_consist_ok > 0.0
        and pr.ref_staves > 0
        and n_pred_staves > pr.ref_staves
        and has_phantom_all_rest_extra_staff(pred_clean, pr.ref_staves)
    ):
        staff_consist_ok = 0.0
    has_loop = bool(rlvr_grpo.has_repetition_loop(pred_clean))
    eos_no_loop_ok = 1.0 if (term_eos and not has_loop) else 0.0

    meter_ok, r_meter = _compute_r_meter(pred_music)
    if not meter_ok:
        ref_ok, _ = _compute_r_meter(pr.ref_music)
        if not ref_ok:
            r_meter = 1.0 if pred_music == pr.ref_music else 0.0

    if extra_struct_weight > 0.0:
        extra_inv = check_structural_invariants(pred_clean, n_header_staves=n_pred_staves)
        extra_pen = float(extra_inv["extra_struct_penalty"])
    else:
        extra_inv = {
            "within_sys_staff_ok": 1.0,
            "tie_consistency_ok": 1.0,
            "chord_no_dup_pitch_ok": 1.0,
        }
        extra_pen = 0.0

    g_struct = G_STRUCT_FLOOR + G_STRUCT_SPAN * (
        strict_syntax_ok + staff_consist_ok + eos_no_loop_ok + r_meter
    ) / 4.0
    if extra_struct_weight > 0.0 and extra_pen > 0.0:
        g_struct = max(G_STRUCT_FLOOR, g_struct - float(extra_struct_weight) * extra_pen)

    reward = float(s_content * g_struct)

    return {
        "reward": reward,
        "s_content": float(s_content),
        "g_struct": float(g_struct),
        "dp_note_f1": float(dp_note_f1),
        "bar_note_f1": float(dp_note_f1),
        "tok_lcs": float(tok_lcs),
        "expr_l3_f1": float(expr_l3_f1),
        "strict_syntax_ok": float(strict_syntax_ok),
        "staff_consist_ok": float(staff_consist_ok),
        "eos_no_loop_ok": float(eos_no_loop_ok),
        "r_meter": float(r_meter),
        "sys_completeness": float(dp_note_f1),
        "rbe_penalty": 0.0,
        "staff_drop_penalty": 0.0 if staff_consist_ok >= 0.5 else 1.0,
        "dropped_system_penalty": 0.0,
        "no_eos_penalty": 0.0 if term_eos else 1.0,
        "loop_penalty": 1.0 if has_loop else 0.0,
        "nc_fp_penalty": 0.0,
        "schema_staff_def_penalty": 0.0 if strict_syntax_ok >= 0.5 else 1.0,
        "header_body_staff_penalty": 0.0 if staff_consist_ok >= 0.5 else 1.0,
        "voice_overflow_collapse_penalty": 0.0,
        "within_sys_staff_ok": float(extra_inv["within_sys_staff_ok"]),
        "tie_consistency_ok": float(extra_inv["tie_consistency_ok"]),
        "chord_no_dup_pitch_ok": float(extra_inv["chord_no_dup_pitch_ok"]),
        "extra_struct_penalty": extra_pen,
        "use_expr_weight": bool(use_expr),
        "is_neg_control": False,
        "terminated_eos": term_eos,
    }


__all__ = [
    "W_DP_NOTE_F1_FULL",
    "W_TOK_LCS_FULL",
    "W_EXPR_L3_FULL",
    "W_DP_NOTE_F1_BASE",
    "W_TOK_LCS_BASE",
    "G_STRUCT_FLOOR",
    "G_STRUCT_SPAN",
    "DP_MAX_MEASURES",
    "DP_MIN_BAND",
    "DP_BAND_MARGIN",
    "ParsedCleanRef",
    "normalize_tokens",
    "non_schema_tokens",
    "parse_measure_notes",
    "compute_dp_note_f1",
    "check_structural_invariants",
    "has_phantom_all_rest_extra_staff",
    "prepare_clean_ref",
    "compute_clean_rlvr_reward",
]

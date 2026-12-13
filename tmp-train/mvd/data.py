"""MVD decoder training-data loader (page-level, v1).

Per training item:

  (a) page PNG pixels as float32 HWC in [0, 1];
  (b) target tokens from ``<page-stem>-bekern.txt``
      (whitespace-separated, one file per page);
  (c) auxiliary boxes from a COCO JSON (``images`` / ``annotations`` /
      ``categories`` schema, as in ``tmp-train/det-data/coco.json``).

Splits are read from a dataset-pack ``manifest.jsonl`` (one JSON object
per line, with at least ``id`` and ``split`` fields). Piece-level
integrity is *asserted, not repaired*: all ids sharing a piece key must
land in the same split, otherwise :func:`load_split` raises
``AssertionError`` before returning anything.

Dependencies: Python standard library + numpy + Pillow only. ``torch``
is never imported here (it lives in the repo-root ``.venv`` and belongs
to training code, which this module must not contain).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

__all__ = [
    "VOCAB",
    "TOKEN_TO_ID",
    "ID_TO_TOKEN",
    "PAD_ID",
    "BOS_ID",
    "EOS_ID",
    "VOCAB_SIZE",
    "EXT_DYNAMICS_VOCAB",
    "EXT_LYRIC_MARKERS_VOCAB",
    "EXT_PERCUSSION_TAB_VOCAB",
    "MULTIPAGE_STATE_TOKENS",
    "build_vocab",
    "extract_page_tail_state",
    "format_prev_state_prefix",
    "AUX_CLASSES",
    "encode",
    "decode",
    "piece_key",
    "load_bekern",
    "load_sidecar",
    "load_item",
    "load_split",
]

PathLike = Union[str, Path]

# ---------------------------------------------------------------------------
# Vocabulary.
#
# Closed bekern token set. Canonical spellings (normative:
# ``converter/MVD-DECODER-SPEC.md`` 7b, pinned by the
# ``assembly-serialize`` golden test): keys carry an explicit sign
# (``key+0``, ``key+2``, ``key-1``) and time signatures are
# ``time-BEATS-TYPE``. Clefs are single tokens (``clef-G-2``). A note
# is a duration + step + octave token run (``quarter C 4``), accidentals
# only when altered (``a1``). Tuplet members carry written durations
# inside ``tuplet-start-A-N`` ... ``tuplet-stop`` spans. A whole-bar
# rest is the single token ``bar-rest`` (no duration).
# ---------------------------------------------------------------------------

_STEPS = ["A", "B", "C", "D", "E", "F", "G"]
_OCTAVES = [str(n) for n in range(0, 9)]
_DURATIONS = ["whole", "half", "quarter", "eighth", "16th", "32nd", "64th"]
_MARKS = ["dot", "tie-start", "tie-stop"]
_ALTERS = ["a-2", "a-1", "a1", "a2"]
_SYMBOLS = ["rest", "bar"]
_CLEFS = ["clef-%s-%d" % (s, n) for s in ("G", "F", "C") for n in range(1, 6)]
_KEYS = (
    ["key%d" % n for n in range(-7, 0)]
    + ["key+0"]
    + ["key+%d" % n for n in range(1, 8)]
)
# 15 signatures: the 12 common ones plus the -8 family members the
# big500 corpus actually uses (``time-4-8`` ds0196, ``time-7-8``,
# ``time-8-8`` — 9 pages total, found by full-corpus census 2026-11).
_TIMES = [
    "time-%s" % t
    for t in (
        "4-4", "3-4", "2-4", "5-4", "6-4",
        "2-2", "3-2", "4-2",
        "3-8", "4-8", "6-8", "7-8", "8-8", "9-8", "12-8",
    )
]

# Tuplet span markers. ``tuplet-start-A-N`` opens a span of ``actual:A``
# notes in the time of ``normal:N`` written durations; ``tuplet-stop``
# closes the innermost open span. Ratios are the closed set attested in
# the big500 corpus census (triplet 3:2 dominates); a new ratio fails
# loudly in encode() and must be added here deliberately. Appended last
# so existing ids never shift under saved checkpoints.
_TUPLET_RATIOS = [
    (3, 2), (6, 4), (2, 1), (5, 4), (2, 3), (4, 6), (7, 4), (5, 2),
    (9, 8), (7, 6), (7, 8), (5, 3), (4, 3), (12, 8), (10, 8), (9, 4),
    (8, 2),
]
_TUPLETS = ["tuplet-start-%d-%d" % r for r in _TUPLET_RATIOS] + ["tuplet-stop"]

# Whole-bar rest (``<rest measure="yes"/>`` in any meter). Appended last
# like the tuplet markers so all earlier ids stay put.
_BAR_REST = ["bar-rest"]

# Breve (8-beat) note value, attested in big500 (ds0349). Appended last
# for the same id-stability reason; dotted breves stay a loud error.
_BREVE = ["breve"]

# Chord-tone marker: emitted before the 2nd+ note of a same-onset
# same-staff same-voice group, so decode need not guess chords.
_CHORD = ["chord"]

# Voice-segment markers ``voice-1`` .. ``voice-12`` (appearance order
# per measure; 12 is the big500 maximum observed over the 2529 emitted
# pages — a 9th voice (ds0127-2) broke the old voice-8 cap, so the
# range now covers the corpus max. A 13th voice fails loudly in
# encode(); extend deliberately if the corpus grows one.
_VOICES = ["voice-%d" % i for i in range(1, 13)]

# String-quartet (``sq``) corpus additions (full-corpus census 2026-11-08:
# 242 files, 0 remaining unknowns after this). Percussion clef
# ``clef-p-2`` (114x, e.g. sq7358708); 5 meters — ``time-12-16`` (272x),
# ``time-5-8`` (28x), ``time-15-8`` (20x), ``time-2-8`` (4x),
# ``time-1-2`` (4x); 17 tuplet ratios — ``12:4`` (307x), ``8:6`` (27x),
# ``6:5`` / ``12:5`` / ``8:12`` (4x each), ``13:8`` (3x), ``24:4`` (2x),
# ``10:4`` / ``18:8`` / ``9:2`` / ``15:8`` / ``5:6`` / ``11:8`` /
# ``33:8`` / ``3:4`` / ``19:16`` / ``11:6`` (1x each). Lives AFTER
# _VOICES so every pre-existing id stays put under saved checkpoints;
# a new token fails loudly in encode() and must be added here.
_SQ_ADD = (
    ["clef-p-2"]
    + ["time-%s" % t for t in (
        "12-16", "5-8", "15-8", "2-8", "1-2",
    )]
    + ["tuplet-start-%d-%d" % r for r in (
        (12, 4), (8, 6), (6, 5), (12, 5), (8, 12), (13, 8), (24, 4),
        (10, 4), (18, 8), (9, 2), (15, 8), (5, 6), (11, 8), (33, 8),
        (3, 4), (19, 16), (11, 6),
    )]
)

# bekern+ (lossless MusicXML round-trip), Nov 2026: grace marker, slur
# endpoints, closed articulation subset, measure dynamics, hairpin wedge
# events, closing/opening barline styles, plus suite31-attested time
# signatures (``time-1-16``, ``time-1-32``: grace-only pickup bars).
# Appended last so every pre-existing id stays put under saved
# checkpoints; a new token fails loudly in encode() and must be added
# here deliberately.
_BEKERNPLUS = (
    ["grace"]
    + ["slur-start", "slur-stop", "stacc", "accent", "tenuto", "fermata"]
    + ["dyn-%s" % d for d in ("pp", "p", "mp", "mf", "f", "ff", "sfz")]
    + ["hairpin-cresc-start", "hairpin-dim-start", "hairpin-stop"]
    + ["bar-light-heavy", "bar-repeat-left", "bar-repeat-right",
       "bar-double"]
    + ["time-1-16", "time-1-32"]
)
assert all(
    t not in (
        _STEPS + _OCTAVES + _DURATIONS + _MARKS + _ALTERS + _SYMBOLS
        + _CLEFS + _KEYS + _TIMES + _TUPLETS + _BAR_REST + _BREVE + _CHORD
        + _VOICES + _SQ_ADD
    ) for t in _BEKERNPLUS
), "bekern+ must be append-only (id stability)"

# T3.2 closed-vocab completion (full t32-corpus census 2026-11-11:
# 33852 bekern GT files, 19 unknown types in ~200 stems): 9 meters --
# ``time-9-4`` (229x/50 stems), ``time-4-16`` (96x/32),
# ``time-9-16`` (66x/32), ``time-7-4`` (64x/21), ``time-6-16``
# (49x/12), ``time-8-16`` (36x/9), ``time-1-4`` (12x/6),
# ``time-12-4``, ``time-27-8``; 10 tuplet ratios -- ``11:12``,
# ``10:12``, ``16:8``, ``4:2``, ``10:6``, ``18:4``, ``6:8``,
# ``24:8``, ``7:1``, ``35:16``. Lives AFTER _BEKERNPLUS (the
# _SQ_ADD/_BEKERNPLUS precedent): new rows at the end, so every
# pre-existing id stays put under saved checkpoints and ckpt prefix
# rows stay byte-identical through load_weights_compat's vocab-expand
# (overlapping rows copied verbatim, new rows fresh-init); a new token
# fails loudly in encode() and must be added here deliberately. (The
# time/tuplet TYPES extend the closed sets _TIMES/_TUPLET_RATIOS
# define; they are spelled out here, not appended to those lists, so
# the mid-VOCAB runs do not shift and prefix byte-identity holds.)
_T32_ADD = (
    ["time-%s" % t for t in (
        "9-4", "4-16", "9-16", "7-4", "6-16",
        "8-16", "1-4", "12-4", "27-8",
    )]
    + ["tuplet-start-%d-%d" % r for r in (
        (11, 12), (10, 12), (16, 8), (4, 2), (10, 6), (18, 4),
        (6, 8), (24, 8), (7, 1), (35, 16),
    )]
)
assert all(
    t not in (
        _STEPS + _OCTAVES + _DURATIONS + _MARKS + _ALTERS + _SYMBOLS
        + _CLEFS + _KEYS + _TIMES + _TUPLETS + _BAR_REST + _BREVE + _CHORD
        + _VOICES + _SQ_ADD + _BEKERNPLUS
    ) for t in _T32_ADD
), "T3.2 add must be append-only (id stability)"
# Leland cull recovery (2026-11-22, 308 pages failed on 128th notes):
# the 128th duration TYPE. Lives AFTER _T32_ADD (same precedent: new
# rows at the end, pre-existing ids stay put, ckpt prefix rows stay
# byte-identical through load_weights_compat vocab-expand). The type
# is spelled out here, NOT appended to _DURATIONS, so the mid-VOCAB
# runs do not shift and prefix byte-identity holds.
_LELAND_ADD = ["128th"]
assert all(
    t not in (
        _STEPS + _OCTAVES + _DURATIONS + _MARKS + _ALTERS + _SYMBOLS
        + _CLEFS + _KEYS + _TIMES + _TUPLETS + _BAR_REST + _BREVE + _CHORD
        + _VOICES + _SQ_ADD + _BEKERNPLUS + _T32_ADD
    ) for t in _LELAND_ADD
), "leland add must be append-only (id stability)"

# Octave-transposing treble clefs (2026-11-24, suite31 luca-gloria
# Parts 2 & 3 carry <clef-octave-change>-1</clef-octave-change>, 61.5%
# of notes). Lives AFTER _LELAND_ADD so every pre-existing id 0..175
# stays put under saved checkpoints (vocab-expand copies prefix rows
# verbatim and fresh-inits the new rows).
_OCTAVE_CLEF_ADD = ["clef-G-2-8vb", "clef-G-2-8va"]
assert all(
    t not in (
        _STEPS + _OCTAVES + _DURATIONS + _MARKS + _ALTERS + _SYMBOLS
        + _CLEFS + _KEYS + _TIMES + _TUPLETS + _BAR_REST + _BREVE + _CHORD
        + _VOICES + _SQ_ADD + _BEKERNPLUS + _T32_ADD + _LELAND_ADD
    ) for t in _OCTAVE_CLEF_ADD
), "octave clef add must be append-only (id stability)"

# Option D1 Iter-7 vocab expansion (2026-11-25, full PDMX/Debussy/corpus
# census): 15 missing voices (voice-13..voice-27), 2 missing clefs
# (clef-T-2, clef-F-4-8vb), 1 missing octave (-1), 26 real meters, and
# 11 Debussy/PDMX tuplet ratios. Appended strictly AFTER _OCTAVE_CLEF_ADD
# so all pre-existing IDs 0..177 stay 100% verbatim under saved checkpoints.
_BASE_PRE_ITER7 = (
    _STEPS + _OCTAVES + _DURATIONS + _MARKS + _ALTERS + _SYMBOLS
    + _CLEFS + _KEYS + _TIMES + _TUPLETS + _BAR_REST + _BREVE + _CHORD
    + _VOICES + _SQ_ADD + _BEKERNPLUS + _T32_ADD + _LELAND_ADD
    + _OCTAVE_CLEF_ADD
)
_ITER7_D1_RAW = (
    ["voice-%d" % i for i in range(13, 28)]
    + ["clef-T-2", "clef-F-4-8vb"]
    + ["-1"]
    + ["time-%s" % t for t in (
        "2-1", "3-1", "1-8", "8-4", "11-8", "13-8", "13-16", "15-16",
        "16-4", "17-16", "3-16", "5-16", "7-16", "10-8", "10-4", "14-4",
        "18-4", "19-16", "2-16", "6-2", "22-8", "17-8", "11-16", "19-32",
        "21-16", "35-32",
    )]
    + ["tuplet-start-%d-%d" % r for r in (
        (12, 16), (17, 16), (17, 2), (18, 16), (8, 4), (9, 6), (3, 6),
        (6, 2), (9, 1), (10, 3), (12, 2),
    )]
)
_ITER7_D1_ADD: List[str] = list(
    dict.fromkeys(t for t in _ITER7_D1_RAW if t not in set(_BASE_PRE_ITER7))
)
assert all(
    t not in _BASE_PRE_ITER7 for t in _ITER7_D1_ADD
), "iter7 D1 add must be append-only (id stability)"

# bekern+v2 Phase A (2026-11-26): append-only expressive & structural tokens
# for OMR-NorthStar S_expr/S_struct parity (8 extended dynamics, 9 articulations/
# ornaments/technical, 11 structural tokens). Appended strictly AFTER
# _ITER7_D1_ADD so all existing IDs 0..232 stay 100% verbatim for vocab-expand
# warm-start from Iter 13 checkpoints.
_BASE_PRE_V2A = _BASE_PRE_ITER7 + _ITER7_D1_ADD
_BEKERN_V2A_ADD: List[str] = (
    # 8 extended dynamics
    [
        "dyn-ppp", "dyn-fff", "dyn-fp", "dyn-sf",
        "dyn-sfp", "dyn-fz", "dyn-rfz", "dyn-sffz",
    ]
    # 9 articulations / ornaments / technical
    + [
        "art-arpeggiate", "art-trill", "art-tremolo", "art-mordent",
        "art-turn", "art-staccatissimo", "art-up-bow", "art-down-bow",
        "art-soft-accent",
    ]
    # 11 structural markers
    + [
        "<staff>", "xstaff-up", "xstaff-down",
        "ottava-8va", "ottava-8vb", "ottava-stop",
        "cue", "volta-1", "volta-2",
        "tup-open", "tup-close",
    ]
)
assert all(
    t not in _BASE_PRE_V2A for t in _BEKERN_V2A_ADD
), "bekern+v2 Phase A add must be append-only (id stability)"
assert len(_BEKERN_V2A_ADD) == len(set(_BEKERN_V2A_ADD)), "duplicate in _BEKERN_V2A_ADD"

VOCAB: List[str] = _BASE_PRE_V2A + _BEKERN_V2A_ADD
TOKEN_TO_ID: Dict[str, int] = {t: i for i, t in enumerate(VOCAB)}
ID_TO_TOKEN: Dict[int, str] = {i: t for i, t in enumerate(VOCAB)}

# Special ids live after the vocabulary so appended vocab tokens never
# shift them relative to each other (model.py derives the same ids
# from ``vocab = len(VOCAB) + 3``).
PAD_ID: int = len(VOCAB)
BOS_ID: int = len(VOCAB) + 1
EOS_ID: int = len(VOCAB) + 2
VOCAB_SIZE: int = len(VOCAB) + 3

# ---------------------------------------------------------------------------
# Opt-in extension vocabularies (NOT appended to default VOCAB).
#
# Preserves VOCAB IDs 0..177 and len(VOCAB) == 178 byte-identically for
# existing checkpoints (prefix 0..175 unchanged) and respects Step 3's
# Gate-D boundary (no drum-kit / slash-note / tab tokens in Gate A-C
# training). Call ``build_vocab(...)`` when opting in to extended
# dynamics, lyric structural markers, or Gate-D percussion/tab notation.
# ---------------------------------------------------------------------------

EXT_DYNAMICS_VOCAB: List[str] = [
    "dyn-ppp", "dyn-fff", "dyn-fp", "dyn-sf", "dyn-sfp",
    "dyn-sffz", "dyn-rf", "dyn-rfz", "dyn-fz",
    "hairpin-continue",
]

EXT_LYRIC_MARKERS_VOCAB: List[str] = [
    "lyric-begin", "lyric-middle", "lyric-end", "lyric-single", "lyric-extend",
]

EXT_PERCUSSION_TAB_VOCAB: List[str] = (
    ["clef-TAB-5", "clef-TAB-4", "clef-TAB-6", "unpitched",
     "slash-start", "slash-stop"]
    + ["nh-%s" % nh for nh in ("x", "diamond", "slash", "triangle",
                               "circle-x", "normal")]
    + ["str-%d" % s for s in range(1, 7)]
    + ["fret-%d" % f for f in range(0, 25)]
)

# Opt-in Multi-Page Streaming Symbolic State Prefix tokens (NOT appended to
# default VOCAB so existing IDs 0..236 stay 100% compatible with Iter 8/9
# checkpoints).
MULTIPAGE_STATE_TOKENS: List[str] = [
    "<prev_state>",
    "</prev_state>",
    "<partial_bar>",
]


def build_vocab(
    *,
    include_ext_dynamics: bool = False,
    include_lyric_markers: bool = False,
    include_percussion_tab: bool = False,
    include_multipage_state: bool = False,
) -> tuple[List[str], Dict[str, int]]:
    """Build an append-only vocabulary preserving base ``VOCAB`` IDs.

    Default flags return an exact copy of ``VOCAB``. Enabling any extension
    appends its tokens strictly after the base vocabulary so existing
    checkpoints load cleanly via vocab-expand.
    """
    vocab = list(VOCAB)
    seen = set(vocab)
    def _extend_unique(extra: Sequence[str]) -> None:
        for tok in extra:
            if tok not in seen:
                vocab.append(tok)
                seen.add(tok)

    if include_ext_dynamics:
        _extend_unique(EXT_DYNAMICS_VOCAB)
    if include_lyric_markers:
        _extend_unique(EXT_LYRIC_MARKERS_VOCAB)
    if include_percussion_tab:
        _extend_unique(EXT_PERCUSSION_TAB_VOCAB)
    if include_multipage_state:
        _extend_unique(MULTIPAGE_STATE_TOKENS)
    assert len(vocab) == len(set(vocab)), "extended vocab has duplicates"
    return vocab, {t: i for i, t in enumerate(vocab)}


# ---------------------------------------------------------------------------
# Multi-Page Streaming Symbolic State Prefix (<prev_state> ... </prev_state>)
# ---------------------------------------------------------------------------

_TAIL_STEPS = frozenset(_STEPS)
_TAIL_OCTAVES = frozenset(_OCTAVES + ["-1", "9"])
_TAIL_BAR_CLOSE = frozenset(
    ("bar", "bar-light-heavy", "bar-repeat-right", "bar-double")
)
_TAIL_SPECIALS = frozenset(
    ("<pad>", "<bos>", "<eos>", "<prev_state>", "</prev_state>", "<partial_bar>")
)
_PERTURB_CLEFS: List[str] = ["clef-G-2", "clef-F-4", "clef-C-3", "clef-C-4"]
_PERTURB_KEYS: List[str] = list(_KEYS)
_PERTURB_TIMES: List[str] = list(_TIMES)


def _is_clef_tok(tok: str) -> bool:
    return tok.startswith("clef-")


def _is_key_tok(tok: str) -> bool:
    return tok.startswith("key") and len(tok) >= 4 and (tok[3] in "+-" or tok[3].isdigit())


def _is_time_tok(tok: str) -> bool:
    return tok.startswith("time-")


def _is_header_tok(tok: str) -> bool:
    return _is_clef_tok(tok) or _is_key_tok(tok) or _is_time_tok(tok)


def _infer_staff_count(chunks: List[List[str]]) -> int:
    """Infer number of staves per system from ``<sys>``-split page chunks."""
    m = len(chunks)
    if m <= 1:
        return m

    first_clefs: List[Optional[str]] = []
    has_time: List[bool] = []
    for ch in chunks:
        c0 = next((t for t in ch if _is_clef_tok(t)), None)
        first_clefs.append(c0)
        has_time.append(any(_is_time_tok(t) for t in ch))

    non_none_clefs = [c for c in first_clefs if c is not None]
    if len(set(non_none_clefs)) <= 1:
        return 1

    # Smallest repeating clef period p >= 2 dividing m.
    for p in range(2, m + 1):
        if m % p != 0:
            continue
        ok = True
        for i in range(m):
            ci = first_clefs[i]
            cp = first_clefs[i % p]
            if ci is not None and cp is not None and ci != cp:
                ok = False
                break
        if ok:
            return p

    # Fallback: leading chunks carrying a time signature (opening system).
    lead_time = 0
    for ht in has_time:
        if ht:
            lead_time += 1
        else:
            break
    if lead_time >= 2 and m % lead_time == 0:
        return lead_time

    return m


_TAIL_L3_OPEN_TAGS = frozenset({
    "<sys_lyr>", "<harm>", "<tempo>", "<dir>", "<reh>", "<fb>", "<part_name>",
})
_TAIL_L3_CLOSE_TAG = "</text_span>"


def has_bar_content(tokens: Sequence[str]) -> bool:
    """Return True iff ``tokens`` has musical content after the last closing barline,
    ignoring post-barline Layer-3 ``<open_tok>...</text_span>`` blocks."""
    has_content = False
    in_text_span = False
    for tok in tokens:
        if in_text_span:
            if tok == _TAIL_L3_CLOSE_TAG:
                in_text_span = False
            continue
        if tok in _TAIL_L3_OPEN_TAGS:
            in_text_span = True
            continue
        if tok == _TAIL_L3_CLOSE_TAG or tok in _TAIL_SPECIALS or tok.startswith("<schema:"):
            continue
        if _is_clef_tok(tok) or _is_key_tok(tok) or _is_time_tok(tok):
            continue
        if tok in _TAIL_BAR_CLOSE:
            has_content = False
            continue
        has_content = True
    return has_content


def _extract_single_staff_tail(chunks: Sequence[List[str]]) -> List[str]:
    """Walk one staff's chronological chunks and return its canonical tail state."""
    active_clef: Optional[str] = None
    active_key: Optional[str] = None
    active_time: List[str] = []
    last_was_time = False
    measures_since_time = 0
    open_ties: List[Tuple[str, str]] = []
    slur_depth = 0
    open_hairpin: Optional[str] = None
    open_repeat = False
    has_content = False
    in_text_span = False

    last_step: Optional[str] = None
    last_pitch: Optional[Tuple[str, str]] = None

    for ch in chunks:
        last_was_time = False
        for tok in ch:
            if in_text_span:
                if tok == _TAIL_L3_CLOSE_TAG:
                    in_text_span = False
                continue
            if tok in _TAIL_L3_OPEN_TAGS:
                in_text_span = True
                last_was_time = False
                continue
            if tok == _TAIL_L3_CLOSE_TAG or tok in _TAIL_SPECIALS or tok.startswith("<schema:"):
                last_was_time = False
                continue
            if _is_clef_tok(tok):
                active_clef = tok
                last_step = None
                last_was_time = False
                continue
            if _is_key_tok(tok):
                active_key = tok
                last_step = None
                last_was_time = False
                continue
            if _is_time_tok(tok):
                if last_was_time and len(active_time) == 1 and active_time[0] != tok:
                    active_time.append(tok)
                else:
                    active_time = [tok]
                    measures_since_time = 0
                last_was_time = True
                last_step = None
                continue

            last_was_time = False

            if tok in _TAIL_BAR_CLOSE:
                has_content = False
                measures_since_time += 1
                if tok == "bar-repeat-right":
                    open_repeat = False
                last_step = None
                continue

            has_content = True

            if tok == "bar-repeat-left":
                open_repeat = True
                last_step = None
                continue
            if tok == "hairpin-cresc-start":
                open_hairpin = "hairpin-cresc-start"
                last_step = None
                continue
            if tok == "hairpin-dim-start":
                open_hairpin = "hairpin-dim-start"
                last_step = None
                continue
            if tok == "hairpin-stop":
                open_hairpin = None
                last_step = None
                continue
            if tok == "slur-start":
                slur_depth += 1
                continue
            if tok == "slur-stop":
                if slur_depth > 0:
                    slur_depth -= 1
                continue
            if tok in _TAIL_STEPS:
                last_step = tok
                continue
            if tok in _TAIL_OCTAVES and last_step is not None:
                last_pitch = (last_step, tok)
                last_step = None
                continue
            if tok == "tie-start":
                if last_pitch is not None and last_pitch not in open_ties:
                    open_ties.append(last_pitch)
                continue
            if tok == "tie-stop":
                if last_pitch is not None and last_pitch in open_ties:
                    open_ties.remove(last_pitch)
                continue

            # Reset pending step on any non-octave token (e.g. rest, duration).
            if tok not in _ALTERS and tok != "dot":
                last_step = None

    out: List[str] = []
    if active_clef is not None:
        out.append(active_clef)
    if active_key is not None:
        out.append(active_key)
    if len(active_time) == 2 and (measures_since_time % 2) == 1:
        out.extend([active_time[1], active_time[0]])
    elif active_time:
        out.extend(active_time)
    for step, octv in open_ties:
        out.extend(["tie-start", step, octv])
    if slur_depth > 0:
        out.append("slur-start")
    if open_hairpin is not None:
        out.append(open_hairpin)
    if open_repeat:
        out.append("bar-repeat-left")
    if has_content:
        out.append("<partial_bar>")
    return out


def _split_system_by_measure_local_staff(sys_toks: List[str]) -> List[List[str]]:
    """Split a single system that uses measure-local ``<staff>`` into per-staff token streams.

    1. Partition the opening multi-staff header block into per-staff header tokens.
    2. Strip end-of-system Layer-3 ``<open_tok>...</text_span>`` spans.
    3. Split remaining body into measures by closing barlines and split by ``<staff>`` within each measure.
    """
    # Step 1: Isolate leading multi-staff header before first musical event / barline / <staff>
    _HEADER_STRUCT = frozenset({"<group>", "<part>", "<staff-def>", "<transpose>"})
    header_blocks: List[List[str]] = []
    cur_hdr: List[str] = []
    idx = 0
    n = len(sys_toks)
    in_span = False
    while idx < n:
        t = sys_toks[idx]
        if in_span:
            cur_hdr.append(t)
            if t == _TAIL_L3_CLOSE_TAG:
                in_span = False
            idx += 1
            continue
        if t == "<part_name>":
            if cur_hdr and any(_is_clef_tok(x) for x in cur_hdr):
                header_blocks.append(cur_hdr)
                cur_hdr = []
            cur_hdr.append(t)
            in_span = True
            idx += 1
            continue
        if t in _HEADER_STRUCT or t.startswith("lines-") or t in ("brace", "bracket", "square", "line", "none"):
            if t in ("<staff-def>", "<part>") and cur_hdr and any(_is_clef_tok(x) for x in cur_hdr):
                header_blocks.append(cur_hdr)
                cur_hdr = []
            cur_hdr.append(t)
            idx += 1
            continue
        if _is_clef_tok(t):
            if cur_hdr and any(_is_clef_tok(x) for x in cur_hdr):
                header_blocks.append(cur_hdr)
                cur_hdr = []
            cur_hdr.append(t)
            idx += 1
            continue
        if _is_key_tok(t) or _is_time_tok(t):
            cur_hdr.append(t)
            idx += 1
            continue
        # <transpose> dia chr args
        if cur_hdr and (cur_hdr[-1] == "<transpose>" or (len(cur_hdr) >= 2 and cur_hdr[-2] == "<transpose>")):
            cur_hdr.append(t)
            idx += 1
            continue
        break
    if cur_hdr:
        header_blocks.append(cur_hdr)

    # Step 2: Strip Layer-3 spans from body while splitting into measures & measure-local <staff>
    body = sys_toks[idx:]
    measures: List[Tuple[List[List[str]], Optional[str]]] = []
    cur_staves: List[List[str]] = [[]]
    in_span = False
    for t in body:
        if in_span:
            if t == _TAIL_L3_CLOSE_TAG:
                in_span = False
            continue
        if t in _TAIL_L3_OPEN_TAGS:
            in_span = True
            continue
        if t == _TAIL_L3_CLOSE_TAG:
            continue
        if t == "<staff>":
            cur_staves.append([])
        elif t in _TAIL_BAR_CLOSE:
            measures.append((cur_staves, t))
            cur_staves = [[]]
        else:
            cur_staves[-1].append(t)
    if any(len(s) > 0 for s in cur_staves):
        measures.append((cur_staves, None))

    n_staves = max(
        len(header_blocks),
        max((len(m_staves) for m_staves, _ in measures), default=1),
        1,
    )
    per_staff: List[List[str]] = [[] for _ in range(n_staves)]
    for s_i, hb in enumerate(header_blocks):
        if s_i < n_staves:
            per_staff[s_i].extend(hb)
    for m_staves, close_bar in measures:
        for s_i in range(n_staves):
            if s_i < len(m_staves):
                per_staff[s_i].extend(m_staves[s_i])
            if close_bar is not None:
                per_staff[s_i].append(close_bar)
    return per_staff


def extract_page_tail_state(bekern_str: str) -> List[str]:
    """Extract a compact canonical tail state from a page's ``bekern+`` / ``bekern-full`` string.

    Walks all ``<sys>``-separated systems (handling measure-local ``<staff>`` inside
    each system), tracks active ``clef-*``, ``key*``, and ``time-*`` (including
    alternating dual-meter pairs with ``alt_meter_parity``) per staff, plus open
    ``tie-start <step> <oct>``, open ``slur-start``, open ``hairpin-cresc-start`` /
    ``hairpin-dim-start``, open ``bar-repeat-left``, and ``<partial_bar>`` if the last
    measure did not close with a barline (ignoring post-barline Layer-3 text spans).
    Multi-staff states are delimited strictly by ``<staff>``.
    """
    if not bekern_str or not str(bekern_str).strip():
        return []

    raw_tokens = str(bekern_str).split()
    # Strip any leading <prev_state> ... </prev_state> prefix or <score_meta>...</score_meta> if present.
    tokens: List[str] = []
    in_prev_state = False
    in_score_meta = False
    for tok in raw_tokens:
        if tok == "<prev_state>":
            in_prev_state = True
            continue
        if tok == "</prev_state>":
            in_prev_state = False
            continue
        if tok == "<score_meta>":
            in_score_meta = True
            continue
        if tok == "</score_meta>":
            in_score_meta = False
            continue
        if in_prev_state or in_score_meta or tok in _TAIL_SPECIALS or tok.startswith("<schema:"):
            continue
        tokens.append(tok)

    if not tokens:
        return []

    chunks: List[List[str]] = []
    cur: List[str] = []
    for tok in tokens:
        if tok == "<sys>":
            if cur:
                chunks.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        chunks.append(cur)

    if not chunks:
        return []

    uses_measure_local_staff = any("<staff>" in ch for ch in chunks)
    if uses_measure_local_staff:
        per_sys_staves = [_split_system_by_measure_local_staff(ch) for ch in chunks]
        n_staves = max((len(s) for s in per_sys_staves), default=1)
        staff_chunks: List[List[List[str]]] = [[] for _ in range(n_staves)]
        for s_list in per_sys_staves:
            for s_i, s_toks in enumerate(s_list):
                if s_toks:
                    staff_chunks[s_i].append(s_toks)
    else:
        n_staves = _infer_staff_count(chunks)
        staff_chunks = [[] for _ in range(n_staves)]
        for idx, ch in enumerate(chunks):
            staff_chunks[idx % n_staves].append(ch)

    result: List[str] = []
    for s_idx, s_chunks in enumerate(staff_chunks):
        s_tail = _extract_single_staff_tail(s_chunks)
        if not s_tail:
            continue
        if result:
            result.append("<staff>")
        result.extend(s_tail)
    return result


def _split_state_fields(state_tokens: Sequence[str]) -> List[List[str]]:
    """Group canonical tail-state tokens into atomic fields for corruption."""
    fields: List[List[str]] = []
    i = 0
    n = len(state_tokens)
    while i < n:
        tok = state_tokens[i]
        if tok == "tie-start" and i + 2 < n:
            fields.append([tok, state_tokens[i + 1], state_tokens[i + 2]])
            i += 3
        else:
            fields.append([tok])
            i += 1
    return fields


def _perturb_field(field: List[str], rng) -> Optional[List[str]]:
    """Return a perturbed replacement for a single field, or None if non-perturbable."""
    if len(field) != 1:
        return None
    tok = field[0]
    if _is_clef_tok(tok):
        alts = [c for c in _PERTURB_CLEFS if c != tok]
        return [alts[rng.randrange(len(alts))]] if alts else None
    if _is_key_tok(tok):
        alts = [k for k in _PERTURB_KEYS if k != tok]
        return [alts[rng.randrange(len(alts))]] if alts else None
    if _is_time_tok(tok):
        alts = [t for t in _PERTURB_TIMES if t != tok]
        return [alts[rng.randrange(len(alts))]] if alts else None
    if tok == "hairpin-cresc-start":
        return ["hairpin-dim-start"]
    if tok == "hairpin-dim-start":
        return ["hairpin-cresc-start"]
    return None


def format_prev_state_prefix(
    state_tokens: Sequence[str],
    rng=None,
    empty_prob: float = 0.25,
    corrupt_prob: float = 0.20,
) -> List[str]:
    """Wrap tail-state tokens in ``<prev_state> ... </prev_state>`` with
    anti-exposure-bias 3-way corruption.

    Schedule (default):
      - ``empty_prob`` (25%): empty dropout ``["<prev_state>", "</prev_state>"]``
      - ``corrupt_prob`` (20%): drop or perturb 1 atomic field
      - remaining (55%): clean ground-truth state tokens
    """
    if rng is None:
        rng = random
    toks = list(state_tokens) if state_tokens else []
    if not toks:
        return ["<prev_state>", "</prev_state>"]

    eff_empty = min(float(empty_prob), max(0.0, 1.0 - float(corrupt_prob)))
    u = rng.random()
    if u < eff_empty:
        return ["<prev_state>", "</prev_state>"]

    if u < eff_empty + corrupt_prob:
        fields = _split_state_fields(toks)
        _DELIM_FIELDS = (["<staff>"], ["<sys>"])
        mutable_indices = [i for i, f in enumerate(fields) if f not in _DELIM_FIELDS]
        if mutable_indices:
            pick = mutable_indices[rng.randrange(len(mutable_indices))]
            perturbed = _perturb_field(fields[pick], rng)
            if perturbed is not None and rng.random() < 0.5:
                fields[pick] = perturbed
            else:
                fields.pop(pick)
            # Clean any leading/trailing/double <staff> or <sys> left behind by a drop.
            cleaned: List[str] = []
            for f in fields:
                if f in _DELIM_FIELDS:
                    delim = f[0]
                    if cleaned and cleaned[-1] not in ("<staff>", "<sys>"):
                        cleaned.append(delim)
                else:
                    cleaned.extend(f)
            while cleaned and cleaned[-1] in ("<staff>", "<sys>"):
                cleaned.pop()
            return ["<prev_state>", *cleaned, "</prev_state>"]

    return ["<prev_state>", *toks, "</prev_state>"]

# Expected 10-class auxiliary-box ontology. Mirrors dataset-pack's
# ``STRICT_DEFAULT_CLASSES``. The loader itself reads class names from
# whichever COCO file it is given (current ``det-data/coco.json`` still
# carries the older 7-class set); this list documents the target.
AUX_CLASSES: List[str] = [
    "NoteBlack", "Rest", "Beam", "Hook", "Accidental",
    "NoteDot", "Clef", "NoteVoid", "Stem", "Flag",
]

_SPLITS = ("train", "val", "test")


def encode(tokens: Sequence[str]) -> List[int]:
    """Map bekern tokens to vocabulary ids.

    Raises:
        ValueError: on the first token outside :data:`VOCAB`.
    """
    if isinstance(tokens, str):
        tokens = tokens.split()
    ids = []
    for tok in tokens:
        try:
            ids.append(TOKEN_TO_ID[tok])
        except KeyError:
            raise ValueError("unknown bekern token: %r" % (tok,)) from None
    return ids


def decode(ids: Sequence[int]) -> List[str]:
    """Map vocabulary ids back to bekern tokens.

    Raises:
        ValueError: on the first id outside ``range(len(VOCAB))``.
    """
    toks = []
    for i in ids:
        if not isinstance(i, int) or isinstance(i, bool):
            raise ValueError("token id must be int, got %r" % (i,))
        if not 0 <= i < len(VOCAB):
            raise ValueError("token id out of range: %r" % (i,))
        toks.append(VOCAB[i])
    return toks


# ---------------------------------------------------------------------------
# Piece keys (Python mirror of dataset-pack's ``piece_of``).
# ---------------------------------------------------------------------------

def _is_digits(s: str) -> bool:
    return bool(s) and all("0" <= c <= "9" for c in s)


def _strip_digit_suffix(s: str, marker: str) -> str:
    pos = s.rfind(marker)
    if pos > 0 and _is_digits(s[pos + len(marker):]):
        return s[:pos]
    return s


def piece_key(sample_id: str) -> str:
    """Map a manifest sample id to its piece key.

    Strips, in order: any ``parent/`` prefix, a trailing ``_degraded``,
    a ``_d<N>`` degrade variant, ``.aug<N>`` / ``_aug<N>`` aug variants,
    and a trailing ``-N`` page number. ``ds0001-1_d0`` -> ``ds0001``;
    ``sample01-1_degraded`` -> ``sample01``.
    """
    stem = sample_id.replace("\\", "/").rsplit("/", 1)[-1]
    if stem.endswith("_degraded"):
        stem = stem[: -len("_degraded")]
    stem = _strip_digit_suffix(stem, "_d")
    stem = _strip_digit_suffix(stem, ".aug")
    stem = _strip_digit_suffix(stem, "_aug")
    head, sep, tail = stem.rpartition("-")
    if sep and head and _is_digits(tail):
        stem = head
    return stem


# ---------------------------------------------------------------------------
# Item loading.
# ---------------------------------------------------------------------------

def load_bekern(path: PathLike) -> List[str]:
    """Read a ``<page-stem>-bekern.txt`` file (whitespace-separated tokens).

    Raises:
        ValueError: on the first token outside :data:`VOCAB`.
    """
    toks = Path(path).read_text(encoding="utf-8").split()
    for tok in toks:
        if tok not in TOKEN_TO_ID:
            raise ValueError("unknown bekern token %r in %s" % (tok, path))
    return toks


def load_sidecar(path: PathLike) -> Dict:
    """Read a deterministic GT coverage sidecar JSON file."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or "schema_version" not in doc:
        raise ValueError("invalid GT coverage sidecar: %s" % (path,))
    return doc


def load_item(
    png_path: PathLike,
    bekern_path: PathLike,
    sidecar_path: PathLike | None = None,
) -> Dict:
    """Load one page: ``{"image", "tokens", "page_id"}`` (plus optional ``"sidecar"``).

    ``image`` is float32 HWC in [0, 1] (any PIL-readable mode is
    converted to RGB, so C is always 3). ``tokens`` is the validated
    bekern token list. ``page_id`` is the PNG stem. When ``sidecar_path``
    is provided, the parsed GT coverage sidecar JSON is attached under
    ``"sidecar"``.
    """
    png_path = Path(png_path)
    with Image.open(png_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    arr = np.ascontiguousarray(arr)
    item = {
        "image": arr,
        "tokens": load_bekern(bekern_path),
        "page_id": png_path.stem,
    }
    if sidecar_path is not None:
        item["sidecar"] = load_sidecar(sidecar_path)
    return item


# ---------------------------------------------------------------------------
# Manifest + COCO + split loading.
# ---------------------------------------------------------------------------

def _read_manifest(manifest_path: Path) -> List[Dict]:
    rows = []
    with open(manifest_path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "%s:%d: bad JSON: %s" % (manifest_path, lineno, exc)
                ) from None
            if not isinstance(rec, dict) or "id" not in rec or "split" not in rec:
                raise ValueError(
                    "%s:%d: row needs 'id' and 'split' fields" % (manifest_path, lineno)
                )
            rows.append(rec)
    if not rows:
        raise ValueError("empty manifest: %s" % (manifest_path,))
    return rows


def _assert_piece_integrity(rows: List[Dict]) -> None:
    """Raise AssertionError if any piece key straddles splits."""
    by_piece: Dict[str, Dict[str, List[str]]] = {}
    for rec in rows:
        pid, split = str(rec["id"]), str(rec["split"])
        by_piece.setdefault(piece_key(pid), {}).setdefault(split, []).append(pid)
    bad = {p: s for p, s in by_piece.items() if len(s) > 1}
    if bad:
        parts = []
        for piece in sorted(bad):
            per = " | ".join(
                "%s: %s" % (sp, ",".join(sorted(ids)))
                for sp, ids in sorted(bad[piece].items())
            )
            parts.append("%s (%s)" % (piece, per))
        raise AssertionError(
            "piece-level split leakage: %d piece(s) straddle splits: %s"
            % (len(bad), "; ".join(parts))
        )


def _read_coco(coco_path: Path):
    doc = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    for key in ("images", "annotations", "categories"):
        if key not in doc:
            raise ValueError("COCO %s: missing '%s' table" % (coco_path, key))
    cat_name = {}
    for cat in doc["categories"]:
        cat_name[cat["id"]] = cat.get("name", "cat-%s" % (cat["id"],))
    by_id: Dict[int, Dict] = {}
    by_page: Dict[str, List[Dict]] = {}
    by_stem: Dict[str, List[Dict]] = {}
    for im in doc["images"]:
        by_id[im["id"]] = im
        if "page" in im:
            by_page.setdefault(str(im["page"]), []).append(im)
        stem = Path(str(im.get("file_name", ""))).stem
        by_stem.setdefault(stem, []).append(im)
    anns_by_image: Dict[int, List[Dict]] = {}
    for ann in doc["annotations"]:
        if ann["image_id"] not in by_id:
            raise ValueError(
                "COCO %s: annotation %r points at unknown image_id %r"
                % (coco_path, ann.get("id"), ann["image_id"])
            )
        anns_by_image.setdefault(ann["image_id"], []).append(ann)
    return by_page, by_stem, anns_by_image, cat_name


def _boxes_for(rec: Dict, by_page, by_stem, anns_by_image, cat_name) -> List[Dict]:
    seen = set()
    imgs = []
    for im in by_page.get(str(rec["id"]), []):
        if im["id"] not in seen:
            seen.add(im["id"])
            imgs.append(im)
    for key in (Path(str(rec.get("image", ""))).stem, Path(str(rec["id"])).stem):
        for im in by_stem.get(key, []):
            if im["id"] not in seen:
                seen.add(im["id"])
                imgs.append(im)
    boxes = []
    for im in imgs:
        for ann in anns_by_image.get(im["id"], []):
            x, y, w, h = (float(v) for v in ann["bbox"])
            cid = ann["category_id"]
            boxes.append({
                "bbox": [x, y, x + w, y + h],
                "category_id": cid,
                "category": cat_name.get(cid, "cat-%s" % (cid,)),
            })
    return boxes


def load_split(
    manifest_path: PathLike, coco_path: PathLike, split: str
) -> Iterator[Dict]:
    """Return an iterator of ``{"image", "tokens", "boxes", "page_id"}``.

    ``manifest_path`` supplies sample ids + split assignment (its
    ``image`` field gives the page PNG path, resolved relative to the
    manifest directory unless absolute). Tokens come from the
    ``<page-stem>-bekern.txt`` file next to each image. Boxes are COCO
    annotations matched by ``page`` == manifest id, else by image-stem,
    converted from xywh to xyxy floats.

    Piece integrity is checked over the *whole* manifest at call time
    (before any row is returned): a straddling piece raises
    ``AssertionError``. A ``split`` name outside train/val/test raises
    ``ValueError``; a valid but absent split yields nothing.
    """
    if split not in _SPLITS:
        raise ValueError(
            "unknown split %r (expected one of %s)" % (split, "/".join(_SPLITS))
        )
    manifest_path = Path(manifest_path)
    base = manifest_path.parent
    rows = _read_manifest(manifest_path)
    _assert_piece_integrity(rows)
    by_page, by_stem, anns_by_image, cat_name = _read_coco(Path(coco_path))

    def _iter() -> Iterator[Dict]:
        for rec in rows:
            if str(rec["split"]) != split:
                continue
            if "image" not in rec:
                raise ValueError("manifest row %r has no 'image' field" % (rec["id"],))
            img_path = Path(str(rec["image"]))
            if not img_path.is_absolute():
                img_path = base / img_path
            bekern_path = img_path.parent / (img_path.stem + "-bekern.txt")
            item = load_item(img_path, bekern_path)
            item["page_id"] = str(rec["id"])
            item["boxes"] = _boxes_for(rec, by_page, by_stem, anns_by_image, cat_name)
            yield item

    return _iter()


#!/usr/bin/env python3
r"""Multi-Teacher Consensus Filter for High-Purity `real_hw_pseudo` Scaling (Wave 14+).

Promotes a real archival handwritten manuscript page ONLY if two independent
teacher predictions `(pred_a, pred_b)` (e.g., SFT `iter25_s2 4k` + RLVR
`EXP-L5b 400`, or multi-view clean vs lightly jittered) pass ALL 5 strict gates:

  1. Clean Decode + Rust `bekern-full` Compile:
     Both decode cleanly (`hit_eos=True`, `truncated=False`, `0` `U+26A0`/OOV,
     `<= 3950` tok) and pass 100% Rust `assembly-serialize bekern-decode`.
  2. Cross-Teacher Agreement:
     `tok_lcs >= 0.90` AND pitched-note F1 `>= 0.92` (prevents single-model
     hallucination amplification).
  3. Structural Integrity:
     `r_meter >= 0.95`, `0` repetition loops (n-gram or repeated bar),
     `0` phantom all-rest extra staves, and `n_staves >= min_staves` (default 2).
  4. Optional Harmonic Outlier Gate:
     `max_bar_nll <= --max-bar-nll-cap` (EXP-RM-01) and/or
     `rm_score >= --rm-score-min` (EXP-RM-02 DiscriminativeMusicRM).
  5. Hard Zero-Eval-Leakage & Commercial Purity:
     `EvalBlocklist` + `Vault-60` + `v03_eval_blocklist.json` + commercial
     quarantine (`gallica`, `cvc-muscima`, `openewld`, `NC`, etc.) = 0 hits.

Emits strict `VARIANCE.md v4` 14-field canonical JSONL rows ready for
`photo-degrade` pairing (`65/35` photo/clean).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import audit_hw_variance as ahv  # noqa: E402
import bekern_full  # noqa: E402
import rlvr_clean_verifier as rcv  # noqa: E402

DEFAULT_RUST_BIN = (
    _REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"
)
DEFAULT_VAULT60_PATH = _THIS_DIR / "vault60_blocklist.json"
DEFAULT_V03_BLOCKLIST_CANDIDATES: Tuple[Path, ...] = (
    _THIS_DIR / "v03_eval_blocklist.json",
    Path(r"D:\tmp\v03_eval_blocklist.json"),
    Path(r"C:\Users\grego\projects\omr-northstar\v03_eval_blocklist.json"),
)

_WARN_CHAR = "\u26a0"
_OOV_TOKENS = frozenset({"<unk>", "<UNK>", "UNK", _WARN_CHAR})
_VALID_ERAS = frozenset({"<=18c", "19c", "20c_21c"})
_BARLINE_TOKS = frozenset({
    "bar",
    "bar-double",
    "bar-light-heavy",
    "bar-heavy-light",
    "bar-repeat-left",
    "bar-repeat-right",
    "bar-repeat-both",
})
_CLOSING_BARLINE_TOKS = frozenset({
    "bar",
    "bar-double",
    "bar-light-heavy",
    "bar-heavy-light",
    "bar-repeat-right",
    "bar-repeat-both",
})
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
_PITCH_STEPS = frozenset({"A", "B", "C", "D", "E", "F", "G"})
_TUP_PARAM_RE = re.compile(r"^tup-open-(\d+)-(\d+)$")
_PARTIAL_BAR_TOK = "<partial_bar>"
_PICKUP_TOK = "<pickup>"
_PREV_STATE_OPEN = "<prev_state>"
_PREV_STATE_CLOSE = "</prev_state>"
_BOUNDARY_SLUR_OPENS = frozenset({"slur-start", "slur-1-open", "slur-2-open", "slur-3-open", "slur-4-open"})
_BOUNDARY_SLUR_CLOSES = frozenset({"slur-stop", "slur-1-close", "slur-2-close", "slur-3-close", "slur-4-close"})
_SLUR_OPEN_TO_CLOSE: Dict[str, str] = {
    "slur-start": "slur-stop",
    "slur-1-open": "slur-1-close",
    "slur-2-open": "slur-2-close",
    "slur-3-open": "slur-3-close",
    "slur-4-open": "slur-4-close",
}
_SLUR_CLOSE_TO_OPEN: Dict[str, str] = {v: k for k, v in _SLUR_OPEN_TO_CLOSE.items()}
_HAIRPIN_OPENS = frozenset({"hairpin-cresc-start", "hairpin-dim-start"})
_HAIRPIN_CLOSE = "hairpin-stop"


@dataclass
class TeacherPrediction:
    """Single teacher prediction for one manuscript page."""

    bekern_text: str
    hit_eos: bool = True
    truncated: bool = False
    token_count: Optional[int] = None
    mean_logprob: Optional[float] = None
    teacher_id: str = ""


@dataclass
class ConsensusConfig:
    """Strict 5-gate thresholds and VARIANCE.md v4 metadata defaults."""

    max_tokens: int = 3950
    min_tok_lcs: float = 0.90
    min_note_f1: float = 0.92
    min_r_meter: float = 0.95
    min_staves: int = 2
    min_systems: int = 1
    min_measures: int = 2
    min_notes: int = 12
    max_repeat_ngram_run: int = 4
    max_repeat_bar_run: int = 4
    max_bar_nll_cap: Optional[float] = None
    rm_score_min: Optional[float] = None
    require_rust_compile: bool = True
    rust_bin: Path = DEFAULT_RUST_BIN
    vault60_path: Optional[Path] = DEFAULT_VAULT60_PATH
    v03_blocklist_path: Optional[Path] = None
    source_id: str = "consensus_real_hw_pseudo_wave14"
    generator: str = "multi-teacher-consensus@v1"
    capture: str = "clean"
    preferred_teacher: str = "higher_r_meter"  # "a" | "b" | "higher_r_meter"
    boundary_tolerant_meter: bool = True
    meter_tol: float = 0.05


@dataclass
class ConsensusResult:
    """Result of evaluating one manuscript page against all 5 consensus gates."""

    accepted: bool
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    chosen_teacher: Optional[str] = None
    chosen_bekern: Optional[str] = None
    chosen_systems: List[str] = field(default_factory=list)
    row: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Gate 1 helpers: Tokenization, OOV, Rust bekern-decode verification
# ---------------------------------------------------------------------------

def tokenize_bekern(text: str) -> List[str]:
    return [t for t in str(text or "").strip().split() if t]


def strip_prev_state_tokens(toks: Sequence[str]) -> List[str]:
    """Strip any `<prev_state>...</prev_state>` cross-page prefix (Item #10: standalone pages only)."""
    out: List[str] = []
    in_ps = False
    for t in toks:
        if t == _PREV_STATE_OPEN:
            in_ps = True
            continue
        if t == _PREV_STATE_CLOSE:
            in_ps = False
            continue
        if not in_ps:
            out.append(t)
    return out


def _parse_time_beats(tok: str) -> Optional[float]:
    if not tok.startswith("time-"):
        return None
    body = tok[5:]
    if body in ("C", "C-cut", "cut"):
        return 4.0
    parts = body.replace("/", "-").split("-")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        num, den = int(parts[0]), int(parts[1])
        if num > 0 and den > 0:
            return float(num) * (4.0 / float(den))
    return None


def _is_octave_tok(tok: str) -> bool:
    if not tok:
        return False
    if tok[0] == "-":
        return len(tok) > 1 and tok[1:].isdigit()
    return tok.isdigit()


def _is_note_or_rest_boundary(tok: str) -> bool:
    """Return True if `tok` cannot belong to the modifier tail of a preceding note/rest."""
    if (
        tok in _DUR_BEATS
        or tok in _BARLINE_TOKS
        or tok in ("<sys>", "<staff>", "rest", "bar-rest", "grace", "grace-slash", "chord", "<chord>", "unpitched")
        or tok in (_PARTIAL_BAR_TOK, _PICKUP_TOK, "<multirest>", "<transpose>", "<part>", "<staff-def>", "<group>", "</group>")
        or tok.startswith(("voice-", "clef-", "key", "time-", "tup-", "dyn-", "hairpin-", "ottava-", "volta-", "pedal-", "mrep-", "<"))
    ):
        return True
    return False


def _dot_multiplier(n_dots: int) -> float:
    if n_dots <= 0:
        return 1.0
    return 2.0 - (0.5 ** n_dots)


@dataclass
class _ParsedMeasureMeter:
    voice_durs: Dict[Tuple[int, int], float] = field(default_factory=dict)
    bar_rest_svs: Set[Tuple[int, int]] = field(default_factory=set)
    explicit_tsigs: Set[float] = field(default_factory=set)
    is_pickup: bool = False
    is_partial_bar: bool = False
    has_content: bool = False


def compute_boundary_tolerant_r_meter(
    music_toks: Sequence[str],
    *,
    tol: float = 0.05,
) -> Dict[str, Any]:
    """Compute standalone, page-split-ignorant interior meter conservation (`r_meter_interior`).

    Designed for mid-piece / unsplit standalone pages WITHOUT `<prev_state>`:
      1. Boundary exemption: when `M >= 3`, evaluates interior measures `1..M-2` only,
         exempting `m=0` (pickup / split-start) and `m=M-1` (split-end / `<partial_bar>`)
         from strict full-measure duration rejection. When `M < 3`, relaxes boundary bars
         marked `<pickup>`/`<partial_bar>` or valid split-underfills (`0 < dur <= expected + tol`).
      2. Implicit-meter tolerance: when printed `time-*` is absent on system 1 (mid-piece
         page), infers the modal interior measure beat duration and verifies every interior
         bar's per-(staff, voice) beat sum against it (so genuine interior rhythmic corruption
         is still strictly rejected).
      3. Supports `<partial_bar>`, `<pickup>` (with `<= 25%` interior spam guard), tuplets,
         dotted notes/rests, chords, grace notes, `bar-rest`/`<multirest>`, and alternating
         dual meters (`time-3-4 time-2-4`).
    """
    toks = strip_prev_state_tokens(music_toks)
    toks = rcv._strip_layer3_and_schema(toks)
    n = len(toks)
    if n == 0:
        return {
            "r_meter_interior": 0.0,
            "n_measures": 0,
            "n_interior_checked": 0,
            "n_interior_valid": 0,
            "has_explicit_time_sys1": False,
            "implicit_meter": False,
            "inferred_bar_beats": None,
            "active_tsigs_sys1": [],
            "boundary_partial_start": False,
            "boundary_partial_end": False,
        }

    measures: List[_ParsedMeasureMeter] = []
    cur = _ParsedMeasureMeter()
    active_tsigs: Set[float] = set()
    active_tsigs_sys1: List[float] = []
    has_explicit_time_sys1 = False
    sys_idx = 0
    cur_staff = 1
    cur_voice = 1
    tup_stack: List[float] = []
    next_grace = False
    next_chord = False

    def _tup_mult() -> float:
        m = 1.0
        for f in tup_stack:
            m *= f
        return m

    def _flush_measure() -> None:
        nonlocal cur, cur_staff, cur_voice, next_grace, next_chord
        if cur.has_content:
            cur.explicit_tsigs = set(active_tsigs)
            measures.append(cur)
        cur = _ParsedMeasureMeter()
        cur_staff = 1
        cur_voice = 1
        tup_stack.clear()
        next_grace = False
        next_chord = False

    i = 0
    while i < n:
        tok = toks[i]

        if tok == "<sys>":
            _flush_measure()
            sys_idx += 1
            i += 1
            continue

        if tok in _CLOSING_BARLINE_TOKS:
            _flush_measure()
            i += 1
            continue

        if tok == "bar-repeat-left":
            if cur.has_content and (cur.voice_durs or cur.bar_rest_svs):
                _flush_measure()
            i += 1
            continue

        if tok == _PARTIAL_BAR_TOK:
            cur.is_partial_bar = True
            cur.has_content = True
            i += 1
            continue

        if tok == _PICKUP_TOK:
            cur.is_pickup = True
            cur.has_content = True
            i += 1
            continue

        if tok.startswith("time-"):
            run_tsigs: Set[float] = set()
            while i < n and toks[i].startswith("time-"):
                tb = _parse_time_beats(toks[i])
                if tb is not None:
                    run_tsigs.add(tb)
                i += 1
            if run_tsigs:
                active_tsigs = run_tsigs
                if sys_idx == 0 and len(measures) == 0:
                    has_explicit_time_sys1 = True
                    active_tsigs_sys1 = sorted(run_tsigs)
            continue

        if tok == "<staff>":
            cur_staff += 1
            cur_voice = 1
            tup_stack.clear()
            next_grace = False
            next_chord = False
            i += 1
            continue

        if tok.startswith("voice-"):
            suf = tok[6:]
            if suf.isdigit():
                cur_voice = int(suf)
                tup_stack.clear()
                next_grace = False
                next_chord = False
            i += 1
            continue

        if tok == "tup-open":
            if i + 3 < n and toks[i + 1].isdigit() and toks[i + 2] == ":" and toks[i + 3].isdigit():
                actual, normal = int(toks[i + 1]), int(toks[i + 3])
                if actual > 0 and normal > 0:
                    tup_stack.append(float(normal) / float(actual))
                i += 4
                continue
            i += 1
            continue

        m_tup = _TUP_PARAM_RE.match(tok)
        if m_tup is not None:
            actual, normal = int(m_tup.group(1)), int(m_tup.group(2))
            if actual > 0 and normal > 0:
                tup_stack.append(float(normal) / float(actual))
            i += 1
            continue

        if tok == "tup-close":
            if tup_stack:
                tup_stack.pop()
            i += 1
            continue

        if tok in ("grace", "grace-slash"):
            next_grace = True
            i += 1
            continue

        if tok in ("chord", "<chord>"):
            next_chord = True
            i += 1
            continue

        if tok == "bar-rest":
            cur.bar_rest_svs.add((cur_staff, cur_voice))
            cur.has_content = True
            next_grace = False
            next_chord = False
            i += 1
            continue

        if tok == "<multirest>":
            cur.bar_rest_svs.add((cur_staff, cur_voice))
            cur.has_content = True
            next_grace = False
            next_chord = False
            i += 1
            if i < n and (toks[i].startswith("multirest-") or toks[i].isdigit()):
                i += 1
            continue

        if tok == "<transpose>":
            i += 3 if (i + 2 < n) else 1
            continue

        if tok == "rest":
            if i + 1 < n and toks[i + 1] in _DUR_BEATS:
                base = _DUR_BEATS[toks[i + 1]]
                j = i + 2
                n_dots = 0
                while j < n and not _is_note_or_rest_boundary(toks[j]):
                    if toks[j] == "dot":
                        n_dots += 1
                    j += 1
                sv = (cur_staff, cur_voice)
                cur.voice_durs[sv] = cur.voice_durs.get(sv, 0.0) + base * _dot_multiplier(n_dots) * _tup_mult()
                cur.has_content = True
                next_grace = False
                next_chord = False
                i = j
                continue
            i += 1
            continue

        # Pitched or unpitched note: [unpitched] <dur> <step> <oct> [tail...]
        j = i
        if toks[j] == "unpitched":
            j += 1
        if (
            j + 2 < n
            and toks[j] in _DUR_BEATS
            and toks[j + 1] in _PITCH_STEPS
            and _is_octave_tok(toks[j + 2])
        ):
            base = _DUR_BEATS[toks[j]]
            k = j + 3
            n_dots = 0
            while k < n and not _is_note_or_rest_boundary(toks[k]):
                if toks[k] == "dot":
                    n_dots += 1
                k += 1
            if not next_grace and not next_chord:
                sv = (cur_staff, cur_voice)
                cur.voice_durs[sv] = cur.voice_durs.get(sv, 0.0) + base * _dot_multiplier(n_dots) * _tup_mult()
            cur.has_content = True
            next_chord = False
            if not (k < n and toks[k] in ("chord", "<chord>")):
                next_grace = False
            i = k
            continue

        i += 1

    _flush_measure()

    m_count = len(measures)
    if m_count == 0:
        return {
            "r_meter_interior": 0.0,
            "n_measures": 0,
            "n_interior_checked": 0,
            "n_interior_valid": 0,
            "has_explicit_time_sys1": has_explicit_time_sys1,
            "implicit_meter": False,
            "inferred_bar_beats": None,
            "active_tsigs_sys1": active_tsigs_sys1,
            "boundary_partial_start": False,
            "boundary_partial_end": False,
        }

    interior_indices = list(range(1, m_count - 1)) if m_count >= 3 else list(range(m_count))

    # Infer modal interior bar duration (used for implicit-meter mid-piece pages & diagnostics)
    dur_counts: Counter[float] = Counter()
    for idx in interior_indices:
        for d in measures[idx].voice_durs.values():
            if d > 1e-6:
                dur_counts[round(d, 3)] += 1
    if not dur_counts:
        for b in measures:
            for d in b.voice_durs.values():
                if d > 1e-6:
                    dur_counts[round(d, 3)] += 1
    inferred_bar_beats: Optional[float] = None
    if dur_counts:
        inferred_bar_beats = max(dur_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

    # Anti-hacking <pickup> spam guard on interior measures
    n_int_pickup = sum(1 for idx in interior_indices if measures[idx].is_pickup)
    pickup_spam = (len(interior_indices) >= 4) and (
        float(n_int_pickup) / float(len(interior_indices)) > 0.25
    )

    n_checked = 0
    n_valid = 0
    for idx in interior_indices:
        b = measures[idx]
        durs = [d for d in b.voice_durs.values() if d > 1e-6]
        if not durs:
            if b.bar_rest_svs:
                n_checked += 1
                n_valid += 1
            continue
        expected_set = b.explicit_tsigs if b.explicit_tsigs else (
            {inferred_bar_beats} if inferred_bar_beats is not None else set()
        )
        if not expected_set:
            continue
        n_checked += 1
        voices_agree = all(abs(d - durs[0]) <= tol for d in durs[1:])
        max_exp = max(expected_set)
        is_boundary_in_short_page = (m_count < 3) and (idx == 0 or idx == m_count - 1)
        relax_underfill = (
            (b.is_pickup and not pickup_spam)
            or b.is_partial_bar
            or (is_boundary_in_short_page and (b.is_pickup or b.is_partial_bar))
        )
        # For a 2-bar page without explicit <pickup>/<partial_bar>, allow a single boundary
        # split bar (0 < dur <= max_exp + tol) if the sibling bar is a full measure.
        if is_boundary_in_short_page and not relax_underfill and m_count == 2:
            other = measures[1 - idx]
            other_durs = [d for d in other.voice_durs.values() if d > 1e-6]
            other_full = bool(other.bar_rest_svs and not other_durs) or (
                bool(other_durs)
                and any(all(abs(d - exp) <= tol for d in other_durs) for exp in expected_set)
            )
            if other_full:
                relax_underfill = True

        if relax_underfill:
            ok = voices_agree and all(1e-6 < d <= max_exp + tol for d in durs)
        else:
            ok = voices_agree and any(
                all(abs(d - exp) <= tol for d in durs) for exp in expected_set
            )
        if ok:
            n_valid += 1

    r_meter_interior = (float(n_valid) / float(n_checked)) if n_checked > 0 else 1.0

    def _is_partial_boundary(b: _ParsedMeasureMeter) -> bool:
        if b.is_pickup or b.is_partial_bar:
            return True
        exp_set = b.explicit_tsigs if b.explicit_tsigs else (
            {inferred_bar_beats} if inferred_bar_beats is not None else set()
        )
        durs = [d for d in b.voice_durs.values() if d > 1e-6]
        if not exp_set or not durs:
            return False
        min_exp = min(exp_set)
        return any(d < min_exp - tol for d in durs)

    return {
        "r_meter_interior": float(r_meter_interior),
        "n_measures": m_count,
        "n_interior_checked": n_checked,
        "n_interior_valid": n_valid,
        "has_explicit_time_sys1": has_explicit_time_sys1,
        "implicit_meter": (not has_explicit_time_sys1) and (inferred_bar_beats is not None),
        "inferred_bar_beats": inferred_bar_beats,
        "active_tsigs_sys1": active_tsigs_sys1,
        "boundary_partial_start": _is_partial_boundary(measures[0]),
        "boundary_partial_end": _is_partial_boundary(measures[-1]),
    }


def normalize_boundary_artifacts_for_consensus(
    music_toks: Sequence[str],
    *,
    strip_leading_time: bool = False,
) -> List[str]:
    """Strip ONLY page-boundary continuation artifacts for cross-teacher `tok_lcs`.

    Removes:
      1. Any `<prev_state>...</prev_state>` prefix (Item #10: standalone pages only).
      2. Unmatched dangling closers in measure `0` (`tie-stop`, `slur-stop`,
         `slur-*-close`, `hairpin-stop`) and boundary `<partial_bar>` — while keeping
         matched pairs inside measure `0` and all interior measures untouched.
      3. Unmatched dangling openers in measure `M-1` (`tie-start`, `slur-start`,
         `slur-*-open`, `hairpin-cresc-start`, `hairpin-dim-start`) and boundary
         `<partial_bar>` — while keeping matched pairs inside measure `M-1` untouched.
      4. Optionally leading system-header `time-*` tokens when `strip_leading_time=True`
         (used on implicit-meter mid-piece pages when interior bar durations agree).
    """
    toks = strip_prev_state_tokens(music_toks)
    if not toks:
        return []

    if strip_leading_time:
        stripped: List[str] = []
        in_sys_hdr = True
        for t in toks:
            if t == "<sys>":
                in_sys_hdr = True
                stripped.append(t)
                continue
            if in_sys_hdr:
                if t.startswith("time-"):
                    continue
                if not (
                    t.startswith(("clef-", "key", "lines-", "<schema:"))
                    or t in ("<part>", "<staff-def>", "<group>", "</group>", "brace", "bracket", "barline", "<transpose>")
                    or (t.lstrip("+-").isdigit() and len(t) <= 3)
                ):
                    in_sys_hdr = False
            stripped.append(t)
        toks = stripped

    # Partition into (tokens, is_measure_with_content) chunks delimited by barlines / <sys>
    chunks: List[Tuple[List[str], bool]] = []
    cur: List[str] = []
    cur_has_music = False
    for t in toks:
        if t in _CLOSING_BARLINE_TOKS or t == "<sys>":
            cur.append(t)
            chunks.append((cur, cur_has_music))
            cur = []
            cur_has_music = False
        elif t == "bar-repeat-left" and cur_has_music:
            cur.append(t)
            chunks.append((cur, True))
            cur = []
            cur_has_music = False
        else:
            cur.append(t)
            if t in _DUR_BEATS or t in ("rest", "bar-rest", "<multirest>", _PARTIAL_BAR_TOK):
                cur_has_music = True
    if cur:
        chunks.append((cur, cur_has_music))

    music_chunk_idxs = [idx for idx, (_, hm) in enumerate(chunks) if hm]
    if not music_chunk_idxs:
        return list(toks)

    first_idx = music_chunk_idxs[0]
    last_idx = music_chunk_idxs[-1]

    # Measure 0: strip unmatched dangling closers & boundary <partial_bar>
    first_toks = chunks[first_idx][0]
    cleaned_first: List[str] = []
    tie_open = 0
    slur_open: Counter[str] = Counter()
    hairpin_open = 0
    for t in first_toks:
        if t == _PARTIAL_BAR_TOK:
            continue
        if t == "tie-start":
            tie_open += 1
            cleaned_first.append(t)
        elif t == "tie-stop":
            if tie_open > 0:
                tie_open -= 1
                cleaned_first.append(t)
            # else: dangling continuation from previous page -> strip
        elif t in _BOUNDARY_SLUR_OPENS:
            slur_open[t] += 1
            cleaned_first.append(t)
        elif t in _BOUNDARY_SLUR_CLOSES:
            opener = _SLUR_CLOSE_TO_OPEN[t]
            if slur_open[opener] > 0:
                slur_open[opener] -= 1
                cleaned_first.append(t)
        elif t in _HAIRPIN_OPENS:
            hairpin_open += 1
            cleaned_first.append(t)
        elif t == _HAIRPIN_CLOSE:
            if hairpin_open > 0:
                hairpin_open -= 1
                cleaned_first.append(t)
        else:
            cleaned_first.append(t)
    chunks[first_idx] = (cleaned_first, True)

    # Measure M-1: strip unmatched dangling openers & boundary <partial_bar>
    last_toks = chunks[last_idx][0]
    keep_mask = [True] * len(last_toks)
    tie_close = 0
    slur_close: Counter[str] = Counter()
    hairpin_close = 0
    for pos in range(len(last_toks) - 1, -1, -1):
        t = last_toks[pos]
        if t == _PARTIAL_BAR_TOK:
            keep_mask[pos] = False
        elif t == "tie-stop":
            tie_close += 1
        elif t == "tie-start":
            if tie_close > 0:
                tie_close -= 1
            else:
                keep_mask[pos] = False
        elif t in _BOUNDARY_SLUR_CLOSES:
            slur_close[t] += 1
        elif t in _BOUNDARY_SLUR_OPENS:
            closer = _SLUR_OPEN_TO_CLOSE[t]
            if slur_close[closer] > 0:
                slur_close[closer] -= 1
            else:
                keep_mask[pos] = False
        elif t == _HAIRPIN_CLOSE:
            hairpin_close += 1
        elif t in _HAIRPIN_OPENS:
            if hairpin_close > 0:
                hairpin_close -= 1
            else:
                keep_mask[pos] = False
    chunks[last_idx] = ([t for t, keep in zip(last_toks, keep_mask) if keep], True)

    out: List[str] = []
    for c_toks, _ in chunks:
        out.extend(c_toks)
    return out


def split_systems(text: str) -> List[str]:
    """Split a full-page bekern string into per-system strings on `<sys>`."""
    toks = tokenize_bekern(text)
    if not toks:
        return []
    systems: List[List[str]] = []
    cur: List[str] = []
    for tok in toks:
        if tok == "<sys>":
            if cur:
                systems.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        systems.append(cur)
    return [" ".join(s) for s in systems if s]


def check_oov_and_warn(text: str, toks: Sequence[str], valid_vocab: Optional[Set[str]] = None) -> List[str]:
    """Check for U+26A0 warning markers, explicit OOV tokens, or out-of-vocab tokens."""
    issues: List[str] = []
    if _WARN_CHAR in text:
        issues.append("contains_u26a0")
    for t in toks:
        if t in _OOV_TOKENS or _WARN_CHAR in t:
            issues.append(f"oov_tok:{t}")
            break
    if valid_vocab is not None:
        in_text_span = False
        for t in toks:
            if t.startswith("<") and t.endswith(">") and t in getattr(bekern_full, "TEXT_SPAN_OPEN_TOKENS", ()):
                in_text_span = True
                continue
            if t == "</text_span>":
                in_text_span = False
                continue
            if in_text_span:
                continue
            if t not in valid_vocab:
                issues.append(f"unknown_vocab_tok:{t}")
                break
    return issues


def default_rust_bekern_verifier(
    bekern_text: str,
    rust_bin: Path = DEFAULT_RUST_BIN,
    timeout_s: float = 20.0,
) -> Tuple[bool, str]:
    """Verify 100% strict Rust `assembly-serialize bekern-decode` compile."""
    if not rust_bin.is_file():
        return False, f"rust_bin_missing:{rust_bin}"
    tmp_root = Path(r"D:\tmp") if Path(r"D:\tmp").is_dir() else Path(tempfile.gettempdir())
    with tempfile.TemporaryDirectory(prefix="cons_rust_", dir=str(tmp_root)) as td:
        in_path = Path(td) / "page.bekern"
        out_path = Path(td) / "notes.json"
        in_path.write_text(bekern_text, encoding="utf-8")
        cmd = [
            str(rust_bin),
            "bekern-decode",
            "--input",
            str(in_path),
            "--out",
            str(out_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except Exception as exc:
            return False, f"rust_exec_err:{exc}"
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            msg = err[-1][:160] if err else f"rc={proc.returncode}"
            return False, f"rust_compile_fail:{msg}"
        if not out_path.is_file() or out_path.stat().st_size == 0:
            return False, "rust_empty_output"
        return True, "ok"


# ---------------------------------------------------------------------------
# Gate 3 helpers: Repetition loop detection & structural integrity
# ---------------------------------------------------------------------------

def has_repetition_loop(
    toks: Sequence[str],
    *,
    max_ngram_run: int = 4,
    max_bar_run: int = 4,
) -> Tuple[bool, str]:
    """Detect degenerate decoder repetition loops (consecutive n-grams or repeated bars)."""
    music_toks = rcv._strip_layer3_and_schema(list(toks))
    n = len(music_toks)
    if n < 12:
        return False, "ok"

    # 1. Consecutive repeated n-grams of length 3..8 (excluding pure rests)
    for k in (3, 4, 5, 6, 8):
        if n < k * max_ngram_run:
            continue
        i = 0
        while i <= n - k * max_ngram_run:
            pat = music_toks[i : i + k]
            if all(t in ("rest", "bar-rest", "bar", "<staff>") for t in pat):
                i += 1
                continue
            run = 1
            j = i + k
            while j + k <= n and music_toks[j : j + k] == pat:
                run += 1
                j += k
            if run >= max_ngram_run:
                return True, f"ngram_loop_k{k}_x{run}"
            i += 1

    # 2. Consecutive identical non-rest measures (>= max_bar_run)
    bars: List[Tuple[str, ...]] = []
    cur: List[str] = []
    for t in music_toks:
        if t in _BARLINE_TOKS or t in ("<sys>", _PARTIAL_BAR_TOK):
            if cur:
                bars.append(tuple(cur))
                cur = []
        else:
            cur.append(t)
    if cur:
        bars.append(tuple(cur))

    run = 1
    for idx in range(1, len(bars)):
        b = bars[idx]
        if b == bars[idx - 1] and len(b) >= 4 and not all(x in ("rest", "bar-rest", "<staff>", "voice-1", "voice-2") for x in b):
            run += 1
            if run >= max_bar_run:
                return True, f"bar_loop_x{run}"
        else:
            run = 1

    return False, "ok"


def count_pitched_notes(measures: Sequence[Counter]) -> int:
    return int(sum(sum(m.values()) for m in measures))


# ---------------------------------------------------------------------------
# Gate 5 helpers: EvalBlocklist + Vault-60 + v03_eval_blocklist.json + Quarantine
# ---------------------------------------------------------------------------

def load_v03_eval_blocklist(path: Optional[Path] = None) -> Dict[str, Set[str]]:
    """Load `v03_eval_blocklist.json` (stems, IDs, SHA-256 hashes, composer/titles)."""
    out: Dict[str, Set[str]] = {"stems": set(), "ids": set(), "sha256": set(), "substrings": set()}
    p = path
    if p is None:
        for cand in DEFAULT_V03_BLOCKLIST_CANDIDATES:
            if cand.is_file():
                p = cand
                break
    if p is None or not p.is_file():
        return out
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return out

    def _ingest_list(items: Any, bucket: str) -> None:
        if isinstance(items, (list, tuple, set)):
            for x in items:
                s = str(x or "").strip().lower()
                if s:
                    out[bucket].add(s)

    if isinstance(data, dict):
        _ingest_list(data.get("stems") or data.get("page_stems"), "stems")
        _ingest_list(data.get("ids") or data.get("work_ids") or data.get("rism_ids") or data.get("tokens"), "ids")
        _ingest_list(data.get("sha256") or data.get("hashes"), "sha256")
        _ingest_list(data.get("substrings") or data.get("titles") or data.get("composer_titles"), "substrings")
        # Also support list of entry dicts under "entries" / "pages" / "items"
        for key in ("entries", "pages", "items"):
            entries = data.get(key)
            if isinstance(entries, list):
                for e in entries:
                    if isinstance(e, str):
                        out["stems"].add(e.strip().lower())
                    elif isinstance(e, dict):
                        for sk in ("stem", "page_id", "id"):
                            if e.get(sk):
                                out["stems"].add(str(e[sk]).strip().lower())
                        if e.get("sha256"):
                            out["sha256"].add(str(e["sha256"]).strip().lower())
                        if e.get("work_id"):
                            out["ids"].add(str(e["work_id"]).strip().lower())
    elif isinstance(data, list):
        _ingest_list(data, "stems")
    return out


def check_eval_and_quarantine(
    meta: Dict[str, Any],
    *,
    vault60: Optional[Dict[str, Any]] = None,
    v03_bl: Optional[Dict[str, Set[str]]] = None,
) -> Optional[str]:
    """Return a rejection reason if `meta` hits EvalBlocklist, Vault-60, v03, or Quarantine."""
    img = str(meta.get("image") or meta.get("orig_image") or "")
    stem = Path(img).stem.lower() if img else str(meta.get("stem") or "").lower()
    work_id = str(meta.get("work_id") or "").lower()
    source_id = str(meta.get("source_id") or meta.get("source_repo") or meta.get("source") or "").lower()
    title = str(meta.get("title") or "").lower()
    composer = str(meta.get("composer") or "").lower()
    lic = str(meta.get("license") or meta.get("license_spdx") or "").lower()
    sha256 = str(meta.get("sha256") or "").lower()

    blob = " ".join(x for x in (img.lower(), stem, work_id, source_id, title, composer, lic) if x)

    # 1. Commercial quarantine substrings
    for q in ahv.QUARANTINED_SUBSTRINGS:
        if q in blob:
            return f"quarantine:{q}"
    if re.search(r"(?:by[-_ ]?nc|non[-_ ]?commercial|all rights reserved)", lic, re.I):
        return f"quarantine_license:{lic}"

    # 2. EvalBlocklist regex (suite31_hw 45p + NorthStar v0.2/v0.3 + gate20 + mozart-k458)
    m = ahv._DEFAULT_EVAL_BLOCKLIST_RE.search(blob) or ahv._DEFAULT_EVAL_BLOCKLIST_RE.search(blob.replace("_", "-"))
    if m:
        return f"eval_blocklist:{m.group(0)}"

    # 3. Vault-60 blocklist (SHA-256 + IDs + composer/title)
    vbl = vault60 if vault60 is not None else ahv._DEFAULT_VAULT60_BLOCKLIST
    v_hit = ahv.check_vault60_blocklist(
        {
            "image": img,
            "source_id": source_id,
            "work_id": work_id,
            "composer": composer,
            "title": title,
            "sha256": sha256,
        },
        vault_bl=vbl,
    )
    if v_hit:
        return f"eval_leak:{v_hit}"

    # 4. v03_eval_blocklist.json
    if v03_bl:
        if sha256 and sha256 in v03_bl["sha256"]:
            return f"eval_leak:v03_sha256:{sha256[:12]}"
        if stem and stem in v03_bl["stems"]:
            return f"eval_leak:v03_stem:{stem}"
        for tok in v03_bl["ids"]:
            if tok and (tok == work_id or tok in blob):
                return f"eval_leak:v03_id:{tok}"
        for sub in v03_bl["substrings"]:
            if sub and sub in blob:
                return f"eval_leak:v03_sub:{sub[:32]}"

    return None


# ---------------------------------------------------------------------------
# VARIANCE.md v4 14-Field Canonical Row Builder
# ---------------------------------------------------------------------------

def infer_tier_from_staves(n_staves: int) -> str:
    if n_staves >= 5:
        return "T6_orchestral_chamber"
    if n_staves >= 3:
        return "T5_vocal_ensemble"
    if n_staves == 2:
        return "T2_piano_grand"
    return "T1_monophonic"


def infer_orientation(width: int, height: int) -> str:
    if width > 0 and height > 0 and width > height:
        return "landscape"
    return "portrait"


def normalize_era(raw_era: Any) -> str:
    s = str(raw_era or "").strip()
    if s in _VALID_ERAS:
        return s
    sl = s.lower()
    if "20" in sl or "21" in sl or "modern" in sl:
        return "20c_21c"
    if "19" in sl:
        return "19c"
    if "18" in sl or "17" in sl or "16" in sl or "baroque" in sl:
        return "<=18c"
    return "unknown"


def build_variance_v4_row(
    meta: Dict[str, Any],
    bekern_paths: List[str],
    *,
    n_staves: int,
    cfg: ConsensusConfig,
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Emit a strict VARIANCE.md v4 14-field canonical JSONL row."""
    img = str(meta.get("image") or meta.get("orig_image") or "")
    width = int(meta.get("width") or 0)
    height = int(meta.get("height") or 0)
    era = normalize_era(meta.get("era"))
    lic = str(meta.get("license") or meta.get("license_spdx") or "PDM-1.0").strip() or "PDM-1.0"
    work_id = str(meta.get("work_id") or Path(img).stem or "unknown")
    group = f"{cfg.source_id}__{work_id}"

    row: Dict[str, Any] = {
        # Exact 14 V3_REQUIRED_FIELDS (VARIANCE.md v4):
        "image": img,
        "bekerns": list(bekern_paths),
        "layer_mask": 15 if bool(meta.get("layer3_verified")) else 14,
        "domain": "real_hw_pseudo",
        "license": lic,
        "source_id": cfg.source_id,
        "xml_ref": None,
        "generator": cfg.generator,
        "capture": cfg.capture,
        "era": era,
        "style": str(meta.get("style") or "classical_archival"),
        "purpose": str(meta.get("purpose") or "concert_score"),
        "tier": str(meta.get("tier") or infer_tier_from_staves(n_staves)),
        "orientation": str(meta.get("orientation") or infer_orientation(width, height)),
        # Standard companion metadata fields:
        "bekern_version": "full",
        "width": width,
        "height": height,
        "n_staves": int(n_staves),
        "source": cfg.source_id,
        "group": group,
        "work_id": work_id,
        "source_repo": str(meta.get("source_repo") or ""),
        "consensus_metrics": metrics,
    }
    return row


# ---------------------------------------------------------------------------
# Main 5-Gate Consensus Evaluator
# ---------------------------------------------------------------------------

def evaluate_consensus_pair(
    meta: Dict[str, Any],
    pred_a: TeacherPrediction,
    pred_b: TeacherPrediction,
    cfg: Optional[ConsensusConfig] = None,
    *,
    rust_verifier: Optional[Callable[[str], Tuple[bool, str]]] = None,
    music_lm_scorer: Optional[Callable[[str], float]] = None,
    disc_rm_scorer: Optional[Callable[[str], float]] = None,
    valid_vocab: Optional[Set[str]] = None,
    vault60: Optional[Dict[str, Any]] = None,
    v03_bl: Optional[Dict[str, Set[str]]] = None,
    bekern_out_dir: Optional[Path] = None,
    page_stem: Optional[str] = None,
) -> ConsensusResult:
    """Evaluate a `(pred_a, pred_b)` pair against all 5 strict consensus gates."""
    c = cfg if cfg is not None else ConsensusConfig()
    reasons: List[str] = []
    metrics: Dict[str, Any] = {}

    # ── Gate 5 FIRST (hard zero-leakage & commercial purity; fast fail) ──
    leak_reason = check_eval_and_quarantine(meta, vault60=vault60, v03_bl=v03_bl)
    if leak_reason is not None:
        return ConsensusResult(accepted=False, reasons=[leak_reason], metrics=metrics)

    # ── Gate 1: Clean Decode + OOV + Token Budget + Rust Compile ──
    # Enforce Item #10: every page decodes & filters standalone (strip any <prev_state> prefix).
    toks_a = strip_prev_state_tokens(tokenize_bekern(pred_a.bekern_text))
    toks_b = strip_prev_state_tokens(tokenize_bekern(pred_b.bekern_text))
    standalone_text_a = " ".join(toks_a)
    standalone_text_b = " ".join(toks_b)
    n_tok_a = pred_a.token_count if pred_a.token_count is not None else len(toks_a)
    n_tok_b = pred_b.token_count if pred_b.token_count is not None else len(toks_b)
    metrics["n_tok_a"] = int(n_tok_a)
    metrics["n_tok_b"] = int(n_tok_b)
    metrics["standalone_page_only"] = True

    for tag, pred, toks, n_tok, s_txt in (
        ("a", pred_a, toks_a, n_tok_a, standalone_text_a),
        ("b", pred_b, toks_b, n_tok_b, standalone_text_b),
    ):
        if not pred.hit_eos:
            reasons.append(f"gate1_no_eos_{tag}")
        if pred.truncated:
            reasons.append(f"gate1_truncated_{tag}")
        if not toks:
            reasons.append(f"gate1_empty_{tag}")
        if n_tok > c.max_tokens:
            reasons.append(f"gate1_too_long_{tag}:{n_tok}>{c.max_tokens}")
        oov_issues = check_oov_and_warn(s_txt, toks, valid_vocab=valid_vocab)
        for oi in oov_issues:
            reasons.append(f"gate1_{oi}_{tag}")

    if reasons:
        return ConsensusResult(accepted=False, reasons=reasons, metrics=metrics)

    if c.require_rust_compile:
        vfn = rust_verifier if rust_verifier is not None else (
            lambda txt: default_rust_bekern_verifier(txt, rust_bin=c.rust_bin)
        )
        ok_a, msg_a = vfn(standalone_text_a)
        ok_b, msg_b = vfn(standalone_text_b)
        metrics["rust_ok_a"] = bool(ok_a)
        metrics["rust_ok_b"] = bool(ok_b)
        if not ok_a:
            reasons.append(f"gate1_rust_fail_a:{msg_a}")
        if not ok_b:
            reasons.append(f"gate1_rust_fail_b:{msg_b}")
        if reasons:
            return ConsensusResult(accepted=False, reasons=reasons, metrics=metrics)

    # ── Gate 2: Cross-Teacher Agreement (tok_lcs >= 0.90 AND note_f1 >= 0.92) ──
    music_a = rcv._strip_layer3_and_schema(toks_a)
    music_b = rcv._strip_layer3_and_schema(toks_b)

    # Compute standalone boundary-tolerant interior meter early so implicit-meter
    # mid-piece pages can also ignore unprinted `time-*` header disagreements.
    meter_info_a = compute_boundary_tolerant_r_meter(music_a, tol=c.meter_tol)
    meter_info_b = compute_boundary_tolerant_r_meter(music_b, tol=c.meter_tol)

    raw_tok_lcs = float(rcv._fast_tok_lcs_f1(music_a, music_b))
    if c.boundary_tolerant_meter:
        ib_a = meter_info_a["inferred_bar_beats"]
        ib_b = meter_info_b["inferred_bar_beats"]
        beats_compatible = (
            ib_a is not None
            and ib_b is not None
            and abs(float(ib_a) - float(ib_b)) <= c.meter_tol
        )
        strip_time_for_lcs = (
            (not meter_info_a["has_explicit_time_sys1"] or not meter_info_b["has_explicit_time_sys1"])
            and beats_compatible
        )
        norm_a = normalize_boundary_artifacts_for_consensus(music_a, strip_leading_time=strip_time_for_lcs)
        norm_b = normalize_boundary_artifacts_for_consensus(music_b, strip_leading_time=strip_time_for_lcs)
        boundary_tok_lcs = float(rcv._fast_tok_lcs_f1(norm_a, norm_b))
        tok_lcs = max(raw_tok_lcs, boundary_tok_lcs)
    else:
        tok_lcs = raw_tok_lcs

    meas_a = rcv.parse_measure_notes(music_a)
    meas_b = rcv.parse_measure_notes(music_b)
    n_notes_a = count_pitched_notes(meas_a)
    n_notes_b = count_pitched_notes(meas_b)
    note_f1 = float(rcv.compute_dp_note_f1(meas_a, meas_b)) if (n_notes_a > 0 and n_notes_b > 0) else 0.0

    metrics["tok_lcs"] = round(tok_lcs, 5)
    metrics["tok_lcs_raw"] = round(raw_tok_lcs, 5)
    metrics["note_f1"] = round(note_f1, 5)
    metrics["n_notes_a"] = n_notes_a
    metrics["n_notes_b"] = n_notes_b
    metrics["n_measures_a"] = len(meas_a)
    metrics["n_measures_b"] = len(meas_b)

    if tok_lcs < c.min_tok_lcs:
        reasons.append(f"gate2_low_tok_lcs:{tok_lcs:.4f}<{c.min_tok_lcs:.2f}")
    if note_f1 < c.min_note_f1:
        reasons.append(f"gate2_low_note_f1:{note_f1:.4f}<{c.min_note_f1:.2f}")
    if min(n_notes_a, n_notes_b) < c.min_notes:
        reasons.append(f"gate2_too_few_notes:{min(n_notes_a, n_notes_b)}<{c.min_notes}")
    if min(len(meas_a), len(meas_b)) < c.min_measures:
        reasons.append(f"gate2_too_few_measures:{min(len(meas_a), len(meas_b))}<{c.min_measures}")

    # ── Gate 3: Structural Integrity (r_meter_interior >= 0.95, 0 loops, n_staves >= min_staves) ──
    if c.boundary_tolerant_meter:
        r_meter_a = float(meter_info_a["r_meter_interior"])
        r_meter_b = float(meter_info_b["r_meter_interior"])
    else:
        _, r_meter_a = rcv._compute_r_meter(music_a)
        _, r_meter_b = rcv._compute_r_meter(music_b)
    n_staves_a = int(rcv._count_declared_or_modal_staves(toks_a))
    n_staves_b = int(rcv._count_declared_or_modal_staves(toks_b))
    loop_a, loop_msg_a = has_repetition_loop(
        toks_a, max_ngram_run=c.max_repeat_ngram_run, max_bar_run=c.max_repeat_bar_run
    )
    loop_b, loop_msg_b = has_repetition_loop(
        toks_b, max_ngram_run=c.max_repeat_ngram_run, max_bar_run=c.max_repeat_bar_run
    )
    phantom_a = bool(rcv.has_phantom_all_rest_extra_staff(toks_a, max(1, n_staves_b)))
    phantom_b = bool(rcv.has_phantom_all_rest_extra_staff(toks_b, max(1, n_staves_a)))

    metrics["r_meter_a"] = round(float(r_meter_a), 5)
    metrics["r_meter_b"] = round(float(r_meter_b), 5)
    metrics["r_meter_interior_a"] = round(float(meter_info_a["r_meter_interior"]), 5)
    metrics["r_meter_interior_b"] = round(float(meter_info_b["r_meter_interior"]), 5)
    metrics["implicit_meter_a"] = bool(meter_info_a["implicit_meter"])
    metrics["implicit_meter_b"] = bool(meter_info_b["implicit_meter"])
    metrics["inferred_bar_beats_a"] = meter_info_a["inferred_bar_beats"]
    metrics["inferred_bar_beats_b"] = meter_info_b["inferred_bar_beats"]
    metrics["boundary_partial_start_a"] = bool(meter_info_a["boundary_partial_start"])
    metrics["boundary_partial_end_a"] = bool(meter_info_a["boundary_partial_end"])
    metrics["boundary_partial_start_b"] = bool(meter_info_b["boundary_partial_start"])
    metrics["boundary_partial_end_b"] = bool(meter_info_b["boundary_partial_end"])
    metrics["n_staves_a"] = n_staves_a
    metrics["n_staves_b"] = n_staves_b

    if r_meter_a < c.min_r_meter:
        reasons.append(f"gate3_low_r_meter_a:{r_meter_a:.4f}<{c.min_r_meter:.2f}")
    if r_meter_b < c.min_r_meter:
        reasons.append(f"gate3_low_r_meter_b:{r_meter_b:.4f}<{c.min_r_meter:.2f}")
    if loop_a:
        reasons.append(f"gate3_rep_loop_a:{loop_msg_a}")
    if loop_b:
        reasons.append(f"gate3_rep_loop_b:{loop_msg_b}")
    if phantom_a:
        reasons.append("gate3_phantom_staff_a")
    if phantom_b:
        reasons.append("gate3_phantom_staff_b")
    if min(n_staves_a, n_staves_b) < c.min_staves:
        reasons.append(f"gate3_low_staves:{min(n_staves_a, n_staves_b)}<{c.min_staves}")
    if n_staves_a != n_staves_b:
        reasons.append(f"gate3_stave_mismatch:{n_staves_a}!={n_staves_b}")

    # Pick winning teacher target (always standalone text with no <prev_state>)
    if c.preferred_teacher == "a":
        chosen_tag, chosen_text, chosen_staves = "a", standalone_text_a, n_staves_a
    elif c.preferred_teacher == "b":
        chosen_tag, chosen_text, chosen_staves = "b", standalone_text_b, n_staves_b
    else:
        if r_meter_b > r_meter_a:
            chosen_tag, chosen_text, chosen_staves = "b", standalone_text_b, n_staves_b
        else:
            chosen_tag, chosen_text, chosen_staves = "a", standalone_text_a, n_staves_a

    systems = split_systems(chosen_text)
    metrics["n_systems"] = len(systems)
    if len(systems) < c.min_systems:
        reasons.append(f"gate3_too_few_systems:{len(systems)}<{c.min_systems}")

    if reasons:
        return ConsensusResult(accepted=False, reasons=reasons, metrics=metrics)

    # ── Gate 4: Optional Harmonic Outlier Gate (EXP-RM-01 / EXP-RM-02) ──
    if c.max_bar_nll_cap is not None and music_lm_scorer is not None:
        max_bar_nll = float(music_lm_scorer(chosen_text))
        metrics["max_bar_nll"] = round(max_bar_nll, 5)
        if max_bar_nll > c.max_bar_nll_cap:
            reasons.append(f"gate4_high_max_bar_nll:{max_bar_nll:.4f}>{c.max_bar_nll_cap:.4f}")

    if c.rm_score_min is not None and disc_rm_scorer is not None:
        rm_score = float(disc_rm_scorer(chosen_text))
        metrics["rm_score"] = round(rm_score, 5)
        if rm_score < c.rm_score_min:
            reasons.append(f"gate4_low_rm_score:{rm_score:.4f}<{c.rm_score_min:.4f}")

    if reasons:
        return ConsensusResult(accepted=False, reasons=reasons, metrics=metrics)

    # ── Write per-system bekern files (if out dir provided) & emit VARIANCE.md v4 row ──
    bekern_paths: List[str] = []
    if bekern_out_dir is not None:
        bekern_out_dir.mkdir(parents=True, exist_ok=True)
        stem = page_stem or Path(str(meta.get("image") or "page")).stem
        h8 = hashlib.sha1(f"{stem}:{chosen_text}".encode("utf-8")).hexdigest()[:8]
        for s_idx, sys_txt in enumerate(systems):
            p = bekern_out_dir / f"{stem}_{h8}_s{s_idx:02d}.txt"
            p.write_text(sys_txt + "\n", encoding="utf-8")
            bekern_paths.append(p.as_posix())
    else:
        stem = page_stem or Path(str(meta.get("image") or "page")).stem
        bekern_paths = [f"{stem}_s{s_idx:02d}.txt" for s_idx in range(len(systems))]

    row = build_variance_v4_row(
        meta,
        bekern_paths,
        n_staves=chosen_staves,
        cfg=c,
        metrics=metrics,
    )
    return ConsensusResult(
        accepted=True,
        reasons=[],
        metrics=metrics,
        chosen_teacher=chosen_tag,
        chosen_bekern=chosen_text,
        chosen_systems=systems,
        row=row,
    )


# ---------------------------------------------------------------------------
# Batch CLI
# ---------------------------------------------------------------------------

def _load_jsonl_by_key(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = str(r.get("page_id") or r.get("image") or r.get("orig_image") or "")
            if k:
                out[k] = r
    return out


def _make_pred(rec: Dict[str, Any], default_teacher: str) -> TeacherPrediction:
    return TeacherPrediction(
        bekern_text=str(rec.get("bekern_text") or rec.get("pred_bekern") or ""),
        hit_eos=bool(rec.get("hit_eos", True)),
        truncated=bool(rec.get("truncated", False)),
        token_count=rec.get("token_count"),
        mean_logprob=rec.get("mean_logprob"),
        teacher_id=str(rec.get("teacher_id") or default_teacher),
    )


def _build_optional_scorers(
    music_lm_ckpt: Optional[Path],
    disc_rm_ckpt: Optional[Path],
    device: str = "cpu",
) -> Tuple[Optional[Callable[[str], float]], Optional[Callable[[str], float]]]:
    lm_fn: Optional[Callable[[str], float]] = None
    rm_fn: Optional[Callable[[str], float]] = None
    if music_lm_ckpt is not None and music_lm_ckpt.is_file():
        import torch
        import music_lm as mlm

        lm_model, _ = mlm.load_music_lm_checkpoint(music_lm_ckpt, device=device)
        lm_model.eval()

        def _lm_score(txt: str) -> float:
            ids = mlm.bekern_text_to_pure_musical_ids(txt)
            res = mlm.score_pure_musical_sequence(lm_model, ids, device=device)
            return float(res.get("max_bar_nll", res.get("mean_nll", 99.0)))

        lm_fn = _lm_score

    if disc_rm_ckpt is not None and disc_rm_ckpt.is_file():
        import torch
        import music_lm as mlm
        import music_rm_disc as rm2

        ck = torch.load(str(disc_rm_ckpt), map_location=device, weights_only=False)
        cfg_d = ck.get("config") or {}
        backbone = mlm.SymbolicMusicLM(mlm.MusicLMConfig(**cfg_d)) if cfg_d else mlm.SymbolicMusicLM()
        rm_model = rm2.DiscriminativeMusicRM(backbone).to(device)
        rm_model.load_state_dict(ck["model_state_dict"], strict=True)
        rm_model.eval()

        def _rm_score(txt: str) -> float:
            ids = mlm.bekern_text_to_pure_musical_ids(txt)
            res = rm_model.score_sequence(ids, device=device)
            return float(res["rm_score"])

        rm_fn = _rm_score

    return lm_fn, rm_fn


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-Teacher Consensus Filter for real_hw_pseudo (Wave 14+)")
    ap.add_argument("--pred-a", type=Path, required=True, help="Teacher A predictions JSONL")
    ap.add_argument("--pred-b", type=Path, required=True, help="Teacher B predictions JSONL")
    ap.add_argument("--out-manifest", type=Path, required=True, help="Output VARIANCE.md v4 JSONL manifest")
    ap.add_argument("--bekern-out-dir", type=Path, required=True, help="Directory for per-system .txt files")
    ap.add_argument("--summary-out", type=Path, default=None, help="Optional summary JSON path")
    ap.add_argument("--min-tok-lcs", type=float, default=0.90)
    ap.add_argument("--min-note-f1", type=float, default=0.92)
    ap.add_argument("--min-r-meter", type=float, default=0.95)
    ap.add_argument("--min-staves", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=3950)
    ap.add_argument("--max-bar-nll-cap", type=float, default=None)
    ap.add_argument("--rm-score-min", type=float, default=None)
    ap.add_argument("--music-lm-ckpt", type=Path, default=None)
    ap.add_argument("--disc-rm-ckpt", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--rust-bin", type=Path, default=DEFAULT_RUST_BIN)
    ap.add_argument("--no-rust-compile", action="store_true")
    ap.add_argument("--v03-blocklist", type=Path, default=None)
    ap.add_argument("--source-id", type=str, default="consensus_real_hw_pseudo_wave14")
    args = ap.parse_args(argv)

    preds_a = _load_jsonl_by_key(args.pred_a)
    preds_b = _load_jsonl_by_key(args.pred_b)
    common_keys = sorted(set(preds_a.keys()) & set(preds_b.keys()))

    cfg = ConsensusConfig(
        max_tokens=args.max_tokens,
        min_tok_lcs=args.min_tok_lcs,
        min_note_f1=args.min_note_f1,
        min_r_meter=args.min_r_meter,
        min_staves=args.min_staves,
        max_bar_nll_cap=args.max_bar_nll_cap,
        rm_score_min=args.rm_score_min,
        require_rust_compile=not args.no_rust_compile,
        rust_bin=args.rust_bin,
        v03_blocklist_path=args.v03_blocklist,
        source_id=args.source_id,
    )
    vault60 = ahv.load_vault60_blocklist(cfg.vault60_path)
    v03_bl = load_v03_eval_blocklist(cfg.v03_blocklist_path)
    lm_fn, rm_fn = _build_optional_scorers(args.music_lm_ckpt, args.disc_rm_ckpt, device=args.device)

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.bekern_out_dir.mkdir(parents=True, exist_ok=True)

    reason_counts: Counter[str] = Counter()
    era_counts: Counter[str] = Counter()
    kept_rows: List[Dict[str, Any]] = []

    with args.out_manifest.open("w", encoding="utf-8") as fout:
        for k in common_keys:
            ra = preds_a[k]
            rb = preds_b[k]
            meta = dict(ra.get("meta") or ra)
            res = evaluate_consensus_pair(
                meta,
                _make_pred(ra, "teacher_a"),
                _make_pred(rb, "teacher_b"),
                cfg=cfg,
                music_lm_scorer=lm_fn,
                disc_rm_scorer=rm_fn,
                vault60=vault60,
                v03_bl=v03_bl,
                bekern_out_dir=args.bekern_out_dir,
            )
            if res.accepted and res.row is not None:
                fout.write(json.dumps(res.row, ensure_ascii=False) + "\n")
                kept_rows.append(res.row)
                era_counts[str(res.row.get("era") or "unknown")] += 1
            else:
                for r in res.reasons:
                    reason_counts[r.split(":")[0]] += 1

    summary = {
        "n_pred_a": len(preds_a),
        "n_pred_b": len(preds_b),
        "n_common": len(common_keys),
        "n_accepted": len(kept_rows),
        "accept_rate": round(len(kept_rows) / max(1, len(common_keys)), 4),
        "accepted_by_era": dict(era_counts),
        "reject_reason_counts": dict(reason_counts.most_common()),
        "out_manifest": str(args.out_manifest),
    }
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

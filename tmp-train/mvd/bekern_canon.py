"""Deterministic, lossless canonicalizer for `bekern` (`v1`, `v2a`, and `<schema:full>`).

Closes Gap 1 (I1 Canonical `bekern` Label-Normalization) and Spec §5.4.1
(`@i`-safe `<schema:full>` canonicalization): eliminates duplicate surface forms
for identical musical notation while preserving exact decoded note multisets,
Layer-3 `@i` anchor bindings, alternating meters, `<transpose>` / `<multirest>`
multi-token attributes, percussion `unpitched` notes, and MusicXML round-trip
semantics (0 Strict Note F1 loss).

Canonicalization passes (applied per `<sys>` system):
  1. Wrapper isolation: preserves leading `<prev_state>...</prev_state>`,
     `<schema:*>`, and `<score_meta>...</score_meta>` headers intact, and
     isolates end-of-system Layer-3 `<open_tok>...</text_span>` spans before
     barline splitting (never pre-stripping `<part_name>...</text_span>`).
  2. Leading staff-header canonicalization: partitions Layer-0 per-staff blocks
     (`<group>`, `<part>`, `<part_name>...</text_span>`, `<staff-def> [lines-N]`,
     `clef-*`, `key*`, `time-*`, `<transpose> dia chr`), preserving non-identical
     2-token alternating meters (`time-3-4 time-2-4`) and never sorting or
     deduplicating across `clef-*` staff boundaries.
  3. Per-measure, per-`<staff>` voice regrouping (I1): regroups interleaved
     `voice-k` segments into strictly ascending `voice-1`, `voice-2`, ... order,
     peeling single-token and atomic multi-token (`<transpose> dia chr`,
     `<multirest> multirest-N`) measure attributes and tracking `@perm_voice`.
  4. Mid-measure header-run ordering (`clef -> key -> time`, never across
     `clef-*` boundaries) and deduplication of consecutive identical direction /
     attribute tokens while preserving alternating meters and atomic multi-token
     attributes.
  5. Note/rest modifier-tail canonicalization (Layer 1 + Layer 2 tails),
     empty-tail lone `[voice-N] rest whole` (`barlen < 4.0`) -> `bar-rest`,
     and W3C `<multirest>` inline `bar-rest` collapsing.
  6. Chord pitch ordering for pitched and `[grace] unpitched` / `<chord> unpitched`
     runs, composing `@perm_voice` + `@perm_chord` with system-wide cumulative
     notehead offsets to remap Layer-3 `@i` anchors (preserving `@k` when
     `k >= total_sys_notes`).
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

DURATIONS = frozenset(
    {
        "breve",
        "whole",
        "half",
        "quarter",
        "eighth",
        "16th",
        "32nd",
        "64th",
        "128th",
    }
)

DURATION_ORDER: dict[str, int] = {
    "breve": 0,
    "whole": 1,
    "half": 2,
    "quarter": 3,
    "eighth": 4,
    "16th": 5,
    "32nd": 6,
    "64th": 7,
    "128th": 8,
}

STEPS: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

STEP_DIATONIC: dict[str, int] = {
    "C": 0,
    "D": 1,
    "E": 2,
    "F": 3,
    "G": 4,
    "A": 5,
    "B": 6,
}

ALTERS: dict[str, int] = {
    "a-2": -2,
    "a-1": -1,
    "a0": 0,
    "a1": 1,
    "a2": 2,
}

_MICROTONAL_ACC = frozenset({"q#", "qb", "3q#", "3qb", "acc-caut", "acc-paren"})

CLOSING_BARLINES = frozenset(
    {
        "bar",
        "bar-double",
        "bar-light-heavy",
        "bar-repeat-right",
    }
)

_LAYER3_SPAN_OPENS = frozenset(
    {
        "<sys_lyr>",
        "<harm>",
        "<tempo>",
        "<dir>",
        "<reh>",
        "<fb>",
    }
)
_TEXT_SPAN_CLOSE = "</text_span>"
_GROUP_ARGS = frozenset({"brace", "bracket", "barline"})

# Canonical modifier order matching `mscz-rs/src/musicxml_import.rs` + `bekern.rs`.
_CORE_ARTS_ORDER: dict[str, int] = {
    "stacc": 0,
    "accent": 1,
    "tenuto": 2,
    "fermata": 3,
}

_V2_ARTS_ORDER: dict[str, int] = {
    "art-staccatissimo": 0,
    "art-soft-accent": 1,
    "art-trill": 2,
    "art-tremolo": 3,
    "art-mordent": 4,
    "art-turn": 5,
    "art-up-bow": 6,
    "art-down-bow": 7,
    "art-arpeggiate": 8,
}

_FULL_EXTRA_ARTS = frozenset(
    {
        "marcato",
        "mordent-up",
        "mordent-lo",
        "turn",
        "turn-inv",
        "tremolo-1",
        "tremolo-2",
        "tremolo-3",
        "tremolo-2n",
        "arp-up",
        "arp-down",
        "arp-non",
        "trill-line-open",
        "trill-line-close",
        "gliss-open",
        "gliss-close",
        "breath",
        "caesura",
        "harmonics",
    }
)

_LAYER1_NOTE_TAILS = frozenset(
    {
        "stem-up",
        "stem-down",
        "beam-start",
        "beam-cont",
        "beam-end",
        "beam-hook-l",
        "beam-hook-r",
        "nh-x",
        "nh-diamond",
        "nh-slash",
        "nh-triangle",
        "nh-circle-x",
        "nh-square",
        "str",
        "fret",
        "bend",
        "hopo",
    }
)

_SLUR_MODS = frozenset(
    {
        "slur-start",
        "slur-stop",
        "slur-1-open",
        "slur-1-close",
        "slur-2-open",
        "slur-2-close",
        "slur-3-open",
        "slur-3-close",
        "slur-4-open",
        "slur-4-close",
    }
)

_TIES = frozenset({"tie-start", "tie-stop"})

_SINGLE_MEASURE_ATTR_EXACT = frozenset(
    {
        "bar-repeat-left",
        "15ma-open",
        "15ma-close",
        "15mb-open",
        "15mb-close",
        "15-stop",
        "<inst-change>",
        "<pickup>",
        "D.C.",
        "D.S.",
        "Segno",
        "Coda",
        "Fine",
    }
)


def _is_octave(tok: str) -> bool:
    if not tok:
        return False
    if tok[0] == "-":
        return len(tok) > 1 and tok[1:].isdigit()
    return tok.isdigit()


def _is_signed_int(tok: str) -> bool:
    if not tok:
        return False
    if tok[0] in ("-", "+"):
        return len(tok) > 1 and tok[1:].isdigit()
    return tok.isdigit()


def _is_schema_token(tok: str) -> bool:
    return tok.startswith("<schema:") and tok.endswith(">")


def _is_header_token(tok: str) -> bool:
    return tok.startswith("clef-") or tok.startswith("key") or tok.startswith("time-")


def _is_voice_token(tok: str) -> Optional[int]:
    if not tok.startswith("voice-"):
        return None
    suffix = tok[6:]
    if not suffix.isdigit():
        return None
    val = int(suffix)
    return val if val >= 1 else None


def _is_measure_attr_token(tok: str) -> bool:
    return (
        tok in _SINGLE_MEASURE_ATTR_EXACT
        or tok.startswith("clef-")
        or tok.startswith("key")
        or tok.startswith("time-")
        or tok.startswith("dyn-")
        or tok.startswith("hairpin-")
        or tok.startswith("ottava-")
        or tok.startswith("volta-")
        or tok.startswith("pedal-")
        or tok.startswith("mrep-")
    )


def _is_dedupable_consec_token(tok: str) -> bool:
    return (
        tok in _SINGLE_MEASURE_ATTR_EXACT
        or tok.startswith("clef-")
        or tok.startswith("key")
        or tok.startswith("time-")
        or tok.startswith("dyn-")
        or tok.startswith("hairpin-")
        or tok.startswith("ottava-")
        or tok.startswith("volta-")
        or tok.startswith("pedal-")
        or tok.startswith("mrep-")
    )


def _is_tail_token(tok: str, allow_ties: bool = True) -> bool:
    if tok == "dot" or tok in ALTERS or tok in _MICROTONAL_ACC:
        return True
    if tok in _SLUR_MODS or tok in _CORE_ARTS_ORDER or tok in _V2_ARTS_ORDER:
        return True
    if tok in _FULL_EXTRA_ARTS or tok in _LAYER1_NOTE_TAILS:
        return True
    if (
        tok.startswith("art-")
        or tok == "cue"
        or tok.startswith("xstaff-")
        or tok.startswith("fing-")
        or tok.startswith("str-")
        or tok.startswith("fret-")
    ):
        return True
    if allow_ties and tok in _TIES:
        return True
    return False


def _tail_sort_key(tok: str) -> tuple[int, int, str]:
    if tok in ALTERS:
        return (0, 0, tok)
    if tok in _MICROTONAL_ACC:
        return (0, 1, tok)
    if tok == "dot":
        return (1, 0, tok)
    if tok == "slur-start":
        return (2, 0, tok)
    if tok == "slur-stop":
        return (2, 1, tok)
    if tok.startswith("slur-"):
        is_close = 1 if tok.endswith("-close") else 0
        return (2, 2 + is_close, tok)
    if tok in _CORE_ARTS_ORDER:
        return (3, _CORE_ARTS_ORDER[tok], tok)
    if tok in _V2_ARTS_ORDER:
        return (4, _V2_ARTS_ORDER[tok], tok)
    if tok.startswith("art-"):
        return (4, 100, tok)
    if tok in _FULL_EXTRA_ARTS or tok.startswith("fing-"):
        return (4, 200, tok)
    if tok == "cue":
        return (5, 0, tok)
    if tok in _LAYER1_NOTE_TAILS or tok.startswith("str-") or tok.startswith("fret-"):
        return (5, 50, tok)
    if tok == "xstaff-up":
        return (6, 0, tok)
    if tok == "xstaff-down":
        return (6, 1, tok)
    if tok.startswith("xstaff-"):
        return (6, 2, tok)
    if tok == "tie-start":
        return (7, 0, tok)
    if tok == "tie-stop":
        return (7, 1, tok)
    return (8, 0, tok)


def _header_rank(tok: str) -> int:
    if tok.startswith("clef-"):
        return 0
    if tok.startswith("key"):
        return 1
    if tok.startswith("time-"):
        return 2
    return 3


def _parse_time_barlen(tok: str) -> Optional[float]:
    """Return measure length in quarter-note beats for a `time-*` token, or None."""
    if not tok.startswith("time-"):
        return None
    body = tok[5:]
    if body == "C":
        return 4.0
    if body in ("C-cut", "cut"):
        return 4.0
    parts = body.replace("/", "-").split("-")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        num = int(parts[0])
        den = int(parts[1])
        if num > 0 and den > 0:
            return float(num) * (4.0 / float(den))
    return None


def _split_leading_stream_wrappers(tokens: list[str]) -> tuple[list[str], list[str], bool]:
    """Extract leading `<prev_state>...</prev_state>`, `<schema:*>`, `<score_meta>...</score_meta>`."""
    n = len(tokens)
    i = 0
    prefix: list[str] = []
    is_full = False

    while i < n:
        tok = tokens[i]
        if tok == "<prev_state>":
            try:
                end_idx = tokens.index("</prev_state>", i + 1)
                prefix.extend(tokens[i : end_idx + 1])
                i = end_idx + 1
                continue
            except ValueError:
                prefix.extend(tokens[i:])
                i = n
                break
        if _is_schema_token(tok):
            if tok == "<schema:full>":
                is_full = True
            prefix.append(tok)
            i += 1
            continue
        if tok == "<score_meta>":
            try:
                end_idx = tokens.index("</score_meta>", i + 1)
                prefix.extend(tokens[i : end_idx + 1])
                i = end_idx + 1
                continue
            except ValueError:
                prefix.extend(tokens[i:])
                i = n
                break
        break

    return prefix, tokens[i:], is_full


def _extract_layer3_spans(sys_tokens: list[str]) -> tuple[list[str], list[list[str]]]:
    """Isolate Layer-3 `<open_tok>...</text_span>` blocks before barline splitting.

    Preserves `<part_name>...</text_span>` in place inside the music/header stream.
    """
    music: list[str] = []
    spans: list[list[str]] = []
    n = len(sys_tokens)
    i = 0
    while i < n:
        tok = sys_tokens[i]
        if tok in _LAYER3_SPAN_OPENS:
            span = [tok]
            i += 1
            while i < n:
                span.append(sys_tokens[i])
                if sys_tokens[i] == _TEXT_SPAN_CLOSE:
                    i += 1
                    break
                i += 1
            spans.append(span)
            continue
        music.append(tok)
        i += 1
    return music, spans


def _transpose_unit_len(tokens: list[str], pos: int) -> int:
    """Return token span length of a `<transpose> dia chr [oct]` unit at `pos`, or 0."""
    n = len(tokens)
    if (
        pos + 2 < n
        and tokens[pos] == "<transpose>"
        and _is_signed_int(tokens[pos + 1])
        and _is_signed_int(tokens[pos + 2])
    ):
        if pos + 3 < n and _is_signed_int(tokens[pos + 3]):
            return 4
        return 3
    return 0


def strip_redundant_octave_clef_transpose(toks: list[str]) -> list[str]:
    """Strip spurious octave-only `<transpose>` redundant with an octave clef (`clef-*-8vb` / `clef-*-8va`).

    An octave-down treble clef (`clef-G-2-8vb`) already encodes a -1 octave shift;
    emitting `<transpose> 0 0 -1` (or `-7 -12` / `0 -12`) double-transposes by a second
    octave. Genuine transposing instruments (e.g., Bb Clarinet `<transpose> -1 -2`) and
    transposes on non-octave clefs are preserved verbatim.
    """
    if not toks or "<transpose>" not in toks:
        return list(toks)

    out: list[str] = []
    n = len(toks)
    i = 0
    active_clef: Optional[str] = None

    while i < n:
        tok = toks[i]
        if tok in ("<sys>", "<part>", "<staff-def>", "<staff>", "<group>"):
            active_clef = None
            out.append(tok)
            i += 1
            continue
        if tok == "<part_name>":
            active_clef = None
            out.append(tok)
            i += 1
            while i < n:
                out.append(toks[i])
                if toks[i] == _TEXT_SPAN_CLOSE:
                    i += 1
                    break
                i += 1
            continue
        if tok in _LAYER3_SPAN_OPENS:
            out.append(tok)
            i += 1
            while i < n:
                out.append(toks[i])
                if toks[i] == _TEXT_SPAN_CLOSE:
                    i += 1
                    break
                i += 1
            continue
        if tok.startswith("clef-"):
            active_clef = tok
            out.append(tok)
            i += 1
            continue
        if tok == "<transpose>":
            tlen = _transpose_unit_len(toks, i)
            if tlen > 0 and active_clef is not None:
                dia = int(toks[i + 1])
                chm = int(toks[i + 2])
                oct_chg = int(toks[i + 3]) if tlen == 4 else 0
                if active_clef.endswith("-8vb"):
                    if (
                        (tlen == 4 and ((dia, chm, oct_chg) == (0, 0, -1) or (dia, chm, oct_chg) == (-7, -12, 0)))
                        or (tlen == 3 and (dia, chm) in ((0, -12), (-7, -12)))
                    ):
                        i += tlen
                        continue
                elif active_clef.endswith("-8va"):
                    if (
                        (tlen == 4 and ((dia, chm, oct_chg) == (0, 0, 1) or (dia, chm, oct_chg) == (7, 12, 0)))
                        or (tlen == 3 and (dia, chm) in ((0, 12), (7, 12)))
                    ):
                        i += tlen
                        continue
            if tlen > 0:
                out.extend(toks[i : i + tlen])
                i += tlen
                continue
        out.append(tok)
        i += 1
    return out


_TRANSPOSING_PART_NAME_RE = re.compile(
    r"(?:"
    r"\b(?:in|en|em)\s+(?:Si|Mi|Fa|La|Es|[A-G])(?:accidentalFlat|[#b\u266d\u266f]|-?(?:flat|sharp))?(?=\s|$|[,;.)\]])"
    r"|\b(?:trumpet|clarinet)\s+in\b"
    r"|\b(?:Bb|B\u266d|BaccidentalFlat|B|D|Eb|E\u266d|F|A|Bass)\s+(?:clarinet|klarinette|trumpet|trompete|cornet|kornett|mellophone)\b"
    r"|\b(?:clarinet|klarinette|trumpet|trompete|cornet|kornett)\s+\(?(?:Bb|B\u266d|BaccidentalFlat|Eb|E\u266d|D|F|A)\)?(?=\s|$|[,;.)\]])"
    r"|\bclarinet\s+baix\b"
    r"|\bcornet\b"
    r"|\bmellophone\b"
    r"|\benglish\s+horn\b"
    r"|\bcor\s+anglais\b"
    r"|\bhorn\b"
    r"|\b(?:alto|tenor|baritone|soprano|bass)\s+(?:sax(?:ophone)?|saxofone|saxof[oó]n)\b"
    r"|\b(?:alt|tenor|bariton|sopran)-?saxofoon\b"
    r"|\b(?:sax(?:ophone)?|saxofone|saxof[oó]n)\s+(?:alto|t[eé]nor|tenor|baryton|baritone|soprano|contralto|baixo)\b"
    r"|\b(?:bass|electric|acoustic)\s+bass\b"
    r"|\bbass\s+guitar\b"
    r"|\bbajo\s+el[eé]ctrico\b"
    r"|\bguitar(?:ra)?\b"
    r"|\bcontrabass(?:es)?\b"
    r"|\bcontrabas\b"
    r"|\bcontrabaixo\b"
    r"|\bcontrabajo\b"
    r"|\bdouble\s+bass\b"
    r"|\bglockenspiel\b"
    r"|\bxylophone\b"
    r"|\bpiccolo\b"
    r"|ピッコロ"
    r"|\bviolone\b"
    r"|\boboe\s+d['\u2019]amore\b"
    r"|\bcorn[oi]\b"
    r"|\b(?:Cl|Hn|Tpt|Trp|Cor|Sax|Picc|Glk|Cbs|Cb)\.(?=\s|$|[,;.)\]\d])"
    r"|\bD\.\s*B\.(?=\s|$|[,;.)\]\d])"
    r"|\bB\.\s*Cl\.?(?=\s|$|[,;.)\]\d])"
    r"|\bEng\.\s*Hn\.?(?=\s|$|[,;.)\]\d])"
    r")",
    re.IGNORECASE,
)


def _part_name_implies_transposition(part_name: str) -> bool:
    """Return True iff `part_name` explicitly specifies a transposing key or instrument."""
    return bool(part_name) and _TRANSPOSING_PART_NAME_RE.search(part_name) is not None


def strip_unobservable_transpose_tokens(tokens: Sequence[str]) -> list[str]:
    """Strip unobservable `<transpose> dia chr [oct]` from staff headers (Visual-Only Contract).

    Strips `<transpose>` from a staff header UNLESS:
      (a) that part's `<part_name>` explicitly specifies a transposing key/instrument
          (`in Bb`, `in B-flat`, `in F`, `in Eb`, `in A`, `in D`, `in G`, `in C`,
          `Piccolo`, `Contrabass`, `Double Bass`, `Alto Sax`, `Tenor Sax`,
          `Baritone Sax`, `English Horn`, `Cor Anglais`, `Horn`, `Trumpet in`,
          `Clarinet in`), OR
      (b) sibling staves in the same system visibly display differing `key*`
          signatures (proving visible transposition).

    Concert-pitch and ambiguous part names (`Clarinet`, `Basso Continuo`, `Piano`)
    without differing sibling key signatures are left free of unobservable `<transpose>`.
    """
    toks = list(tokens)
    if not toks or "<transpose>" not in toks:
        return toks

    prefix, rest, _ = _split_leading_stream_wrappers(toks)
    if not rest:
        return toks

    systems: list[list[str]] = []
    cur: list[str] = []
    for tok in rest:
        if tok == "<sys>":
            systems.append(cur)
            cur = []
        else:
            cur.append(tok)
    systems.append(cur)

    out: list[str] = list(prefix)
    prev_sys_part_names: list[str] = []

    for s_idx, sys_toks in enumerate(systems):
        if s_idx > 0:
            out.append("<sys>")
        hdr_toks, body_toks = _split_leading_headers(sys_toks)
        if not hdr_toks or "<transpose>" not in hdr_toks:
            out.extend(sys_toks)
            continue

        # Partition leading headers into per-staff spans while tracking each part's <part_name>
        # and collecting distinct key* signatures across sibling staves in this system.
        distinct_keys: set[str] = set()
        staff_chunks: list[tuple[list[str], str]] = []
        cur_chunk: list[str] = []
        cur_has_core = False
        cur_has_clef = False
        active_part_name = ""

        def _flush_chunk() -> None:
            nonlocal cur_chunk, cur_has_core, cur_has_clef
            if cur_chunk:
                staff_chunks.append((cur_chunk, active_part_name))
                cur_chunk = []
                cur_has_core = False
                cur_has_clef = False

        n_h = len(hdr_toks)
        i = 0
        while i < n_h:
            tok = hdr_toks[i]
            if tok == "<group>":
                if cur_has_core:
                    _flush_chunk()
                cur_chunk.append(tok)
                i += 1
                if i < n_h and hdr_toks[i] in _GROUP_ARGS:
                    cur_chunk.append(hdr_toks[i])
                    i += 1
                continue
            if tok == "<part>":
                if cur_has_core:
                    _flush_chunk()
                active_part_name = ""
                cur_chunk.append(tok)
                i += 1
                continue
            if tok == "<part_name>":
                if cur_has_core:
                    _flush_chunk()
                cur_chunk.append(tok)
                i += 1
                name_parts: list[str] = []
                while i < n_h:
                    t = hdr_toks[i]
                    cur_chunk.append(t)
                    i += 1
                    if t == _TEXT_SPAN_CLOSE:
                        break
                    name_parts.append(t)
                active_part_name = " ".join(name_parts)
                continue
            if tok == "<staff-def>":
                if cur_has_core:
                    _flush_chunk()
                cur_chunk.append(tok)
                i += 1
                if i < n_h and hdr_toks[i].startswith("lines-"):
                    cur_chunk.append(hdr_toks[i])
                    i += 1
                continue
            if tok.startswith("clef-"):
                if cur_has_clef:
                    _flush_chunk()
                cur_has_core = True
                cur_has_clef = True
                cur_chunk.append(tok)
                i += 1
                continue
            if tok.startswith("key"):
                distinct_keys.add(tok)
                cur_has_core = True
                cur_chunk.append(tok)
                i += 1
                continue
            if tok.startswith("time-"):
                cur_has_core = True
                cur_chunk.append(tok)
                i += 1
                continue
            tlen = _transpose_unit_len(hdr_toks, i)
            if tlen > 0:
                cur_has_core = True
                cur_chunk.extend(hdr_toks[i : i + tlen])
                i += tlen
                continue
            cur_chunk.append(tok)
            i += 1
        _flush_chunk()

        has_diff_sibling_keys = len(distinct_keys) >= 2
        is_multistaff_score = len(staff_chunks) >= 2
        cur_sys_part_names: list[str] = []

        for blk_idx, (chunk, p_name) in enumerate(staff_chunks):
            eff_name = p_name
            if not eff_name and blk_idx < len(prev_sys_part_names):
                eff_name = prev_sys_part_names[blk_idx]
            cur_sys_part_names.append(eff_name)
            keep_transpose = has_diff_sibling_keys or _part_name_implies_transposition(eff_name)
            if keep_transpose:
                out.extend(chunk)
            else:
                j = 0
                nc = len(chunk)
                while j < nc:
                    tlen = _transpose_unit_len(chunk, j)
                    if tlen > 0:
                        dia = int(chunk[j + 1])
                        chm = int(chunk[j + 2])
                        # Never strip chromatic transpositions (chm % 12 != 0) on
                        # multi-staff conductor scores or <NO_PART_NAME> continuation
                        # pages; only strip octave-only / identity / continuo noise
                        # (dia == 0 or chm % 12 == 0) there.
                        if (chm % 12 != 0) and (is_multistaff_score or not eff_name):
                            out.extend(chunk[j : j + tlen])
                        j += tlen
                        continue
                    out.append(chunk[j])
                    j += 1

        if any(cur_sys_part_names):
            prev_sys_part_names = cur_sys_part_names
        out.extend(body_toks)

    return out


def _split_leading_headers(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Split leading Layer-0 per-staff headers from the system musical body."""
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if tok == "<group>":
            i += 1
            if i < n and tokens[i] in _GROUP_ARGS:
                i += 1
            continue
        if tok == "<part>":
            i += 1
            continue
        if tok == "<part_name>":
            i += 1
            while i < n and tokens[i] != _TEXT_SPAN_CLOSE:
                i += 1
            if i < n and tokens[i] == _TEXT_SPAN_CLOSE:
                i += 1
            continue
        if tok == "<staff-def>":
            i += 1
            if i < n and tokens[i].startswith("lines-"):
                i += 1
            continue
        if _is_header_token(tok):
            i += 1
            continue
        tlen = _transpose_unit_len(tokens, i)
        if tlen > 0:
            i += tlen
            continue
        break
    return tokens[:i], tokens[i:]


def _canonicalize_leading_headers(header_tokens: list[str]) -> list[str]:
    """Normalize leading staff headers into canonical per-staff blocks.

    Supports both legacy `(clef, key, time)` headers and `<schema:full>`
    `<group>` / `<part>` / `<part_name>...</text_span>` / `<staff-def> [lines-N]` /
    `<transpose> dia chr` headers. Preserves non-identical 2-token alternating
    meters (`time-3-4 time-2-4`) and never sorts/deduplicates across `clef-*`
    staff boundaries.
    """
    if not header_tokens:
        return []

    class _StaffHeaderBlock:
        __slots__ = ("prefix", "clef", "keys", "times", "transposes")

        def __init__(self) -> None:
            self.prefix: list[str] = []
            self.clef: Optional[str] = None
            self.keys: list[str] = []
            self.times: list[str] = []
            self.transposes: list[list[str]] = []

        def has_core(self) -> bool:
            return (
                self.clef is not None
                or bool(self.keys)
                or bool(self.times)
                or bool(self.transposes)
            )

        def is_empty(self) -> bool:
            return not self.prefix and not self.has_core()

    blocks: list[_StaffHeaderBlock] = []
    cur = _StaffHeaderBlock()
    n = len(header_tokens)
    i = 0

    def start_new_if_needed() -> None:
        nonlocal cur
        if cur.has_core():
            blocks.append(cur)
            cur = _StaffHeaderBlock()

    while i < n:
        tok = header_tokens[i]
        if tok == "<group>":
            start_new_if_needed()
            cur.prefix.append(tok)
            i += 1
            if i < n and header_tokens[i] in _GROUP_ARGS:
                cur.prefix.append(header_tokens[i])
                i += 1
            continue
        if tok == "<part>":
            start_new_if_needed()
            cur.prefix.append(tok)
            i += 1
            continue
        if tok == "<part_name>":
            start_new_if_needed()
            cur.prefix.append(tok)
            i += 1
            while i < n:
                cur.prefix.append(header_tokens[i])
                if header_tokens[i] == _TEXT_SPAN_CLOSE:
                    i += 1
                    break
                i += 1
            continue
        if tok == "<staff-def>":
            start_new_if_needed()
            cur.prefix.append(tok)
            i += 1
            if i < n and header_tokens[i].startswith("lines-"):
                cur.prefix.append(header_tokens[i])
                i += 1
            continue
        if tok.startswith("clef-"):
            if cur.clef is not None:
                blocks.append(cur)
                cur = _StaffHeaderBlock()
            cur.clef = tok
            i += 1
            continue
        if tok.startswith("key"):
            cur.keys.append(tok)
            i += 1
            continue
        if tok.startswith("time-"):
            cur.times.append(tok)
            i += 1
            continue
        tlen = _transpose_unit_len(header_tokens, i)
        if tlen > 0:
            cur.transposes.append(header_tokens[i : i + tlen])
            i += tlen
            continue
        # Fallback: preserve unknown token in current prefix
        cur.prefix.append(tok)
        i += 1

    if not cur.is_empty():
        blocks.append(cur)

    out: list[str] = []
    for blk in blocks:
        out.extend(blk.prefix)
        if blk.clef is not None:
            out.append(blk.clef)
        if blk.keys:
            out.append(blk.keys[-1])
        if blk.times:
            out.append(blk.times[0])
            # Preserve non-identical 2-token alternating meter (e.g., `time-3-4 time-2-4`)
            if len(blk.times) >= 2 and blk.times[1] != blk.times[0]:
                out.append(blk.times[1])
        if blk.transposes:
            out.extend(blk.transposes[-1])

    return out


def _canonicalize_mid_headers_and_dups(tokens: list[str]) -> list[str]:
    """Order contiguous mid-measure `(clef, key, time)` runs and dedup consec dirs.

    Never sorts or deduplicates across `clef-*` staff boundaries; steps atomic
    multi-token `<transpose> dia chr` and `<multirest> multirest-N` units;
    preserves non-identical 2-token alternating meters (`time-3-4 time-2-4`).
    """
    n = len(tokens)
    out: list[str] = []
    i = 0
    while i < n:
        tok = tokens[i]

        # Atomic 3/4-token `<transpose> dia chr [oct]`
        tlen = _transpose_unit_len(tokens, i)
        if tlen > 0:
            unit = tokens[i : i + tlen]
            if len(out) >= tlen and out[-tlen:] == unit:
                i += tlen
                continue
            out.extend(unit)
            i += tlen
            continue

        # Atomic 2-token `<multirest> multirest-N` or `<multirest> <digits>`
        if tok == "<multirest>" and i + 1 < n and (tokens[i + 1].startswith("multirest-") or tokens[i + 1].isdigit()):
            unit = [tok, tokens[i + 1]]
            if len(out) >= 2 and out[-2:] == unit:
                i += 2
                continue
            out.extend(unit)
            i += 2
            continue

        if _is_header_token(tok):
            j = i
            while j < n and _is_header_token(tokens[j]):
                j += 1
            run = tokens[i:j]
            # Split run at any subsequent `clef-*` so we never sort/dedup across staff boundaries
            sub_runs: list[list[str]] = []
            cur_sub: list[str] = []
            seen_clef = False
            for t in run:
                if t.startswith("clef-") and seen_clef:
                    sub_runs.append(cur_sub)
                    cur_sub = [t]
                else:
                    if t.startswith("clef-"):
                        seen_clef = True
                    cur_sub.append(t)
            if cur_sub:
                sub_runs.append(cur_sub)

            for sub in sub_runs:
                if len(sub) > 1:
                    sub = sorted(sub, key=_header_rank)
                for t in sub:
                    if out and out[-1] == t and _is_dedupable_consec_token(t):
                        continue
                    out.append(t)
            i = j
        else:
            if out and out[-1] == tok and _is_dedupable_consec_token(tok):
                i += 1
                continue
            out.append(tok)
            i += 1
    return out


def _count_noteheads_in_tokens(tokens: list[str]) -> int:
    """Count notehead events (pitched, unpitched, grace, chord tones; excluding rests)."""
    n = len(tokens)
    i = 0
    count = 0
    while i < n:
        tok = tokens[i]
        # Skip multi-token attributes so their args are never misread
        tlen = _transpose_unit_len(tokens, i)
        if tlen > 0:
            i += tlen
            continue
        if tok == "<multirest>" and i + 1 < n:
            i += 2
            continue
        if tok == "<part_name>":
            i += 1
            while i < n and tokens[i] != _TEXT_SPAN_CLOSE:
                i += 1
            if i < n:
                i += 1
            continue
        if tok == "rest" and i + 1 < n and tokens[i + 1] in DURATIONS:
            i += 2
            while i < n and _is_tail_token(tokens[i], allow_ties=False):
                i += 1
            continue
        j = i
        if j < n and tokens[j] in ("grace", "grace-slash"):
            j += 1
        if j < n and tokens[j] in ("chord", "<chord>"):
            j += 1
        if j < n and tokens[j] == "unpitched":
            j += 1
        if j + 2 < n and tokens[j] in DURATIONS and tokens[j + 1] in STEPS and _is_octave(tokens[j + 2]):
            count += 1
            i = j + 3
            while i < n and _is_tail_token(tokens[i], allow_ties=True):
                i += 1
            continue
        i += 1
    return count


def _canonicalize_voice_order_segment_with_perm(seg_tokens: list[str]) -> tuple[list[str], list[int]]:
    """Regroup interleaved `voice-k` runs in a single measure/staff segment (I1).

    Returns `(canonical_tokens, perm_voice)` where `perm_voice[old_local_idx] = new_local_idx`.
    """
    n_notes = _count_noteheads_in_tokens(seg_tokens)
    identity = list(range(n_notes))

    prev_v = 0
    is_mono = True
    for tok in seg_tokens:
        v = _is_voice_token(tok)
        if v is not None:
            if v <= prev_v:
                is_mono = False
                break
            prev_v = v
    if is_mono:
        return seg_tokens, identity

    # Each chunk stored as (tokens, list_of_old_note_indices)
    leading_orphans: list[tuple[list[str], list[int]]] = []
    voice_first_attrs: dict[int, list[str]] = {}
    voice_events: dict[int, list[tuple[list[str], list[int]]]] = {}

    cur_voice: Optional[int] = None
    cur_buf: list[str] = []
    note_cursor = 0

    def peel_trailing_attrs(buf: list[str]) -> tuple[list[str], list[str]]:
        cut = len(buf)
        while cut > 0:
            # Atomic 3/4-token `<transpose> dia chr [oct]`
            if cut >= 4 and buf[cut - 4] == "<transpose>" and _is_signed_int(buf[cut - 3]) and _is_signed_int(buf[cut - 2]) and _is_signed_int(buf[cut - 1]):
                cut -= 4
                continue
            if cut >= 3 and buf[cut - 3] == "<transpose>" and _is_signed_int(buf[cut - 2]) and _is_signed_int(buf[cut - 1]):
                cut -= 3
                continue
            # Atomic 2-token `<multirest> multirest-N` or `<multirest> <digits>`
            if cut >= 2 and buf[cut - 2] == "<multirest>" and (buf[cut - 1].startswith("multirest-") or buf[cut - 1].isdigit()):
                cut -= 2
                continue
            if _is_measure_attr_token(buf[cut - 1]):
                cut -= 1
                continue
            break
        return buf[:cut], buf[cut:]

    def alloc_indices(toks: list[str]) -> list[int]:
        nonlocal note_cursor
        cnt = _count_noteheads_in_tokens(toks)
        idxs = list(range(note_cursor, note_cursor + cnt))
        note_cursor += cnt
        return idxs

    for tok in seg_tokens:
        v = _is_voice_token(tok)
        if v is not None:
            head, attrs = peel_trailing_attrs(cur_buf)
            head_idxs = alloc_indices(head)
            if cur_voice is None:
                if head:
                    leading_orphans.append((head, head_idxs))
            else:
                if head:
                    voice_events[cur_voice].append((head, head_idxs))

            if v not in voice_events:
                voice_first_attrs[v] = list(attrs)
                voice_events[v] = []
            else:
                if attrs:
                    voice_events[v].append((list(attrs), []))
            cur_voice = v
            cur_buf = []
        else:
            cur_buf.append(tok)

    tail_idxs = alloc_indices(cur_buf)
    if cur_voice is None:
        if cur_buf:
            leading_orphans.append((cur_buf, tail_idxs))
    else:
        if cur_buf:
            voice_events[cur_voice].append((cur_buf, tail_idxs))

    out: list[str] = []
    old_order_in_new: list[int] = []
    for chunk_toks, chunk_idxs in leading_orphans:
        out.extend(chunk_toks)
        old_order_in_new.extend(chunk_idxs)
    for v in sorted(voice_events.keys()):
        out.extend(voice_first_attrs[v])
        out.append(f"voice-{v}")
        for chunk_toks, chunk_idxs in voice_events[v]:
            out.extend(chunk_toks)
            old_order_in_new.extend(chunk_idxs)

    if len(old_order_in_new) != n_notes:
        return out, identity

    perm = [0] * n_notes
    for new_idx, old_idx in enumerate(old_order_in_new):
        perm[old_idx] = new_idx
    return out, perm


def _canonicalize_voice_order_segment(seg_tokens: list[str]) -> list[str]:
    """Regroup interleaved `voice-k` runs in a single measure/staff segment (I1)."""
    out, _ = _canonicalize_voice_order_segment_with_perm(seg_tokens)
    return out


def _canonicalize_tail(tail: list[str]) -> list[str]:
    """Sort and deduplicate non-`dot` modifiers in a note/rest tail."""
    if not tail:
        return []
    sorted_tail = sorted(tail, key=_tail_sort_key)
    out: list[str] = []
    seen_non_dot: set[str] = set()
    for t in sorted_tail:
        if t == "dot":
            out.append(t)
        elif t not in seen_non_dot:
            seen_non_dot.add(t)
            out.append(t)
    return out


def _match_note_head(seg_tokens: list[str], pos: int) -> Optional[tuple[bool, str, str, str, int]]:
    """If `seg_tokens[pos:]` starts with `[unpitched] DUR STEP OCT`, return `(is_unpitched, dur, step, oct_s, next_pos)`."""
    n = len(seg_tokens)
    is_unpitched = False
    j = pos
    if j < n and seg_tokens[j] == "unpitched":
        is_unpitched = True
        j += 1
    if j + 2 < n and seg_tokens[j] in DURATIONS and seg_tokens[j + 1] in STEPS and _is_octave(seg_tokens[j + 2]):
        return (is_unpitched, seg_tokens[j], seg_tokens[j + 1], seg_tokens[j + 2], j + 3)
    return None


def _parse_multirest_at(tokens: list[str], idx: int) -> Optional[tuple[int, int]]:
    """If `tokens[idx:]` starts with `<multirest> multirest-N`, `<multirest> N`, or `multirest-N`,
    return `(N, consumed_len)`."""
    n = len(tokens)
    if idx >= n:
        return None
    tok = tokens[idx]
    if tok == "<multirest>" and idx + 1 < n:
        nxt = tokens[idx + 1]
        if nxt.startswith("multirest-") and nxt[10:].isdigit():
            return (int(nxt[10:]), 2)
        if nxt.isdigit():
            return (int(nxt), 2)
    elif tok.startswith("multirest-") and tok[10:].isdigit():
        return (int(tok[10:]), 1)
    return None


def _is_staff_marker_token(tok: str) -> bool:
    return tok.startswith("staff-") and len(tok) > 6 and tok[6:].isdigit()


def _is_strictly_pure_rest_staff_seg(seg: list[str]) -> bool:
    """Return True iff `seg` contains >= 1 whole-measure rest and ONLY voice/staff markers,
    `bar-rest`, or a single pure `rest <dur> [dot]*` per voice (no notes, cues, fermatas,
    headers, attrs, multirest, or multi-rest subdivided measures like `rest half rest half`)."""
    if not seg:
        return False
    n = len(seg)
    i = 0
    saw_rest = False
    cur_voice_rests = 0
    while i < n:
        tok = seg[i]
        if _is_voice_token(tok) is not None:
            cur_voice_rests = 0
            i += 1
            continue
        if _is_staff_marker_token(tok):
            i += 1
            continue
        if tok == "bar-rest":
            cur_voice_rests += 1
            if cur_voice_rests > 1:
                return False
            saw_rest = True
            i += 1
            continue
        if tok == "rest" and i + 1 < n and seg[i + 1] in DURATIONS:
            cur_voice_rests += 1
            if cur_voice_rests > 1:
                return False
            saw_rest = True
            i += 2
            while i < n and seg[i] == "dot":
                i += 1
            continue
        return False
    return saw_rest


def _normalize_multirest_segment(seg_tokens: list[str]) -> list[str]:
    """Normalize `<multirest>` inside a single staff segment:
    1. Degenerate `multirest-1` -> `bar-rest` (or stripped if rest/notes already present).
    2. For pure-rest `<multirest> multirest-N` (`N >= 2`, zero noteheads, no decorated rests),
       strip redundant inline `bar-rest`, pure `rest <dur> [dot]*`, duplicate `<multirest> multirest-N`,
       and empty `voice-K` tokens while preserving any opening measure/header attributes.
    """
    if "<multirest>" not in seg_tokens and not any(t.startswith("multirest-") for t in seg_tokens):
        return seg_tokens

    # Pass 1: Normalize degenerate multirest-1
    has_mr1 = False
    n = len(seg_tokens)
    i = 0
    while i < n:
        parsed = _parse_multirest_at(seg_tokens, i)
        if parsed is not None and parsed[0] <= 1:
            has_mr1 = True
            break
        i += parsed[1] if parsed is not None else 1

    if has_mr1:
        has_other_event = (
            _count_noteheads_in_tokens(seg_tokens) > 0
            or "bar-rest" in seg_tokens
            or "rest" in seg_tokens
        )
        out1: list[str] = []
        emitted_bar_rest = False
        i = 0
        while i < n:
            parsed = _parse_multirest_at(seg_tokens, i)
            if parsed is not None and parsed[0] <= 1:
                if not has_other_event and not emitted_bar_rest:
                    out1.append("bar-rest")
                    emitted_bar_rest = True
                i += parsed[1]
                continue
            out1.append(seg_tokens[i])
            i += 1
        seg_tokens = out1
        n = len(seg_tokens)

    # Pass 2: Collapse inline bar-rest / pure-rest / duplicate multirest in pure-rest multirest-N (N >= 2)
    mr_counts: list[int] = []
    i = 0
    while i < n:
        parsed = _parse_multirest_at(seg_tokens, i)
        if parsed is not None and parsed[0] >= 2:
            mr_counts.append(parsed[0])
            i += parsed[1]
        else:
            i += 1
    if not mr_counts:
        return seg_tokens
    if _count_noteheads_in_tokens(seg_tokens) > 0:
        return seg_tokens

    # Abort inline collapse if any `rest <dur>` carries non-dot modifiers (e.g. fermata, cue)
    i = 0
    while i < n:
        if seg_tokens[i] == "rest" and i + 1 < n and seg_tokens[i + 1] in DURATIONS:
            j = i + 2
            while j < n and _is_tail_token(seg_tokens[j], allow_ties=False):
                if seg_tokens[j] != "dot":
                    return seg_tokens
                j += 1
            i = j
        else:
            i += 1

    # Strip bar-rest, pure `rest <dur> [dot]*`, duplicate `<multirest> multirest-N`, and voice-K markers
    target_n = mr_counts[0]
    out2: list[str] = []
    emitted_mr = False
    i = 0
    while i < n:
        tok = seg_tokens[i]
        parsed = _parse_multirest_at(seg_tokens, i)
        if parsed is not None and parsed[0] >= 2:
            if not emitted_mr:
                out2.extend(["<multirest>", f"multirest-{target_n}"])
                emitted_mr = True
            i += parsed[1]
            continue
        if tok == "bar-rest":
            i += 1
            continue
        if tok == "rest" and i + 1 < n and seg_tokens[i + 1] in DURATIONS:
            i += 2
            while i < n and seg_tokens[i] == "dot":
                i += 1
            continue
        if _is_voice_token(tok) is not None or _is_staff_marker_token(tok):
            i += 1
            continue
        out2.append(tok)
        i += 1
    return out2


def _extract_pure_rest_multirest_head(
    staff_segs: list[list[str]],
) -> Optional[tuple[int, bool]]:
    """If `staff_segs` is a pure-rest multirest head measure (`N >= 2`), return `(N, can_merge_staves)`.

    Returns `None` if any staff contains noteheads, non-rest musical events (like `<mrep>` or
    decorated rests), or conflicting multirest counts across staves.
    """
    mr_vals: set[int] = set()
    later_staff_has_non_rest_attr = False
    for s_idx, seg in enumerate(staff_segs):
        if _count_noteheads_in_tokens(seg) > 0:
            return None
        n = len(seg)
        i = 0
        while i < n:
            tok = seg[i]
            parsed = _parse_multirest_at(seg, i)
            if parsed is not None:
                if parsed[0] >= 2:
                    mr_vals.add(parsed[0])
                i += parsed[1]
                continue
            if tok == "bar-rest" or _is_voice_token(tok) is not None or _is_staff_marker_token(tok):
                i += 1
                continue
            if tok == "rest" and i + 1 < n and seg[i + 1] in DURATIONS:
                j = i + 2
                while j < n and _is_tail_token(seg[j], allow_ties=False):
                    if seg[j] != "dot":
                        return None
                    j += 1
                i = j
                continue
            if tok == "<mrep>" or tok == "cue":
                return None
            # Any other token (e.g., opening barline, volta, clef/key/time, nav)
            if s_idx > 0:
                later_staff_has_non_rest_attr = True
            i += 1
    if len(mr_vals) != 1:
        return None
    mr_n = next(iter(mr_vals))
    return (mr_n, not later_staff_has_non_rest_attr)


def _is_strictly_pure_rest_trailing_measure(
    staff_segs: list[list[str]],
    barline: Optional[str],
    expected_n_staves: int,
) -> bool:
    """Return True iff a trailing measure matches `expected_n_staves`, ends with a non-repeat
    closing barline (`bar`, `bar-double`, `bar-light-heavy`), and every staff segment is strictly
    pure-rest (zero notes, cues, header changes, attrs, fermatas, or multirest)."""
    if barline not in ("bar", "bar-double", "bar-light-heavy"):
        return False
    if len(staff_segs) != expected_n_staves:
        return False
    return all(_is_strictly_pure_rest_staff_seg(seg) for seg in staff_segs)


def _collapse_multirest_measures(
    measures: list[tuple[list[list[str]], Optional[str]]],
) -> list[tuple[list[list[str]], Optional[str]]]:
    """Collapse W3C `<multirest> multirest-N` measures and up to `N-1` immediately-following
    strictly pure-rest trailing measures into a single canonical `<multirest> multirest-N` measure."""
    out: list[tuple[list[list[str]], Optional[str]]] = []
    n_m = len(measures)
    idx = 0
    while idx < n_m:
        staff_segs, barline = measures[idx]
        head_info = _extract_pure_rest_multirest_head(staff_segs)
        if head_info is None:
            out.append((staff_segs, barline))
            idx += 1
            continue

        mr_n, can_merge_staves = head_info
        orig_n_staves = len(staff_segs)

        # Canonicalize multi-staff pure-rest multirest head into single collapsed `<multirest> multirest-N`
        # when all staves are pure-rest and no later staff carries mid-measure attrs (matches `mscz-rs/decode.rs`).
        if orig_n_staves > 1 and can_merge_staves:
            # Collect any non-rest/non-multirest leading attrs from staff 0
            s0_attrs: list[str] = []
            s0 = staff_segs[0]
            j = 0
            while j < len(s0):
                parsed = _parse_multirest_at(s0, j)
                if parsed is not None:
                    j += parsed[1]
                    continue
                if s0[j] == "bar-rest" or _is_voice_token(s0[j]) is not None or _is_staff_marker_token(s0[j]):
                    j += 1
                    continue
                if s0[j] == "rest" and j + 1 < len(s0) and s0[j + 1] in DURATIONS:
                    j += 2
                    while j < len(s0) and s0[j] == "dot":
                        j += 1
                    continue
                s0_attrs.append(s0[j])
                j += 1
            new_staff_segs: list[list[str]] = [s0_attrs + ["<multirest>", f"multirest-{mr_n}"]]
        else:
            new_staff_segs = staff_segs

        new_barline = barline
        swallowed = 0
        if barline == "bar" and mr_n >= 2:
            max_swallow = mr_n - 1
            while swallowed < max_swallow and idx + 1 + swallowed < n_m:
                cand_segs, cand_bar = measures[idx + 1 + swallowed]
                if not _is_strictly_pure_rest_trailing_measure(cand_segs, cand_bar, orig_n_staves):
                    break
                swallowed += 1
                if cand_bar in ("bar-double", "bar-light-heavy"):
                    new_barline = cand_bar
                    break

        out.append((new_staff_segs, new_barline))
        idx += 1 + swallowed
    return out


def detect_multirest_hygiene_violations(stream: str | list[str]) -> dict[str, int]:
    """Static P0 hygiene detector for multirest GT contamination.

    Scans a `bekern` token list or whitespace-delimited string (single-system or `<sys>`-joined)
    and returns counts of:
      - `multirest_eq1`: degenerate `<multirest> multirest-1` occurrences
      - `multirest_inline_bar_rest`: pure-rest `<multirest> multirest-N` measures containing
        redundant inline `bar-rest`, pure `rest <dur> [dot]*`, duplicate `<multirest>`, or
        redundant multi-staff `<staff>` rest expansions
      - `multirest_uncollapsed_tail`: pure-rest `<multirest> multirest-N` (`N >= 2`) measures
        immediately followed by >= 1 strictly pure-rest trailing measure
    """
    counts = {
        "multirest_eq1": 0,
        "multirest_inline_bar_rest": 0,
        "multirest_uncollapsed_tail": 0,
    }
    if isinstance(stream, str):
        if "multirest" not in stream:
            return counts
        tokens = stream.split()
    else:
        tokens = [t.strip() for t in stream if t and t.strip()]
        if "<multirest>" not in tokens and not any(t.startswith("multirest-") for t in tokens):
            return counts

    _, rest, _ = _split_leading_stream_wrappers(tokens)
    if not rest:
        return counts

    systems: list[list[str]] = []
    cur_s: list[str] = []
    for tok in rest:
        if tok == "<sys>":
            systems.append(cur_s)
            cur_s = []
        else:
            cur_s.append(tok)
    systems.append(cur_s)

    for sys_toks in systems:
        music_toks, _ = _extract_layer3_spans(sys_toks)
        _, body = _split_leading_headers(music_toks)

        # Split body into raw measures
        measures: list[tuple[list[list[str]], Optional[str]]] = []
        cur_m: list[str] = []
        for tok in body:
            if tok in CLOSING_BARLINES:
                staff_segs: list[list[str]] = []
                sc: list[str] = []
                for t in cur_m:
                    if t == "<staff>":
                        staff_segs.append(sc)
                        sc = []
                    else:
                        sc.append(t)
                staff_segs.append(sc)
                measures.append((staff_segs, tok))
                cur_m = []
            else:
                cur_m.append(tok)
        if cur_m:
            staff_segs = []
            sc = []
            for t in cur_m:
                if t == "<staff>":
                    staff_segs.append(sc)
                    sc = []
                else:
                    sc.append(t)
            staff_segs.append(sc)
            measures.append((staff_segs, None))

        for m_idx, (staff_segs, barline) in enumerate(measures):
            # Check degenerate multirest-1
            for seg in staff_segs:
                j = 0
                while j < len(seg):
                    parsed = _parse_multirest_at(seg, j)
                    if parsed is not None:
                        if parsed[0] <= 1:
                            counts["multirest_eq1"] += 1
                        j += parsed[1]
                    else:
                        j += 1

            head_info = _extract_pure_rest_multirest_head(staff_segs)
            if head_info is None:
                continue
            mr_n, can_merge_staves = head_info

            # Check inline bar-rest / pure-rest / duplicate multirest / redundant multi-staff rest expansion
            has_inline = False
            if len(staff_segs) > 1 and can_merge_staves:
                has_inline = True
            else:
                for seg in staff_segs:
                    norm_seg = _normalize_multirest_segment(seg)
                    if norm_seg != seg:
                        has_inline = True
                        break
            if has_inline:
                counts["multirest_inline_bar_rest"] += 1

            # Check uncollapsed trailing pure-rest measures
            if barline == "bar" and mr_n >= 2 and m_idx + 1 < len(measures):
                next_segs, next_bar = measures[m_idx + 1]
                if _is_strictly_pure_rest_trailing_measure(next_segs, next_bar, len(staff_segs)):
                    counts["multirest_uncollapsed_tail"] += 1

    return counts


def _canonicalize_notes_and_chords_with_perm(
    seg_tokens: list[str],
    *,
    barlen: Optional[float] = None,
    is_full_schema: bool = False,
) -> tuple[list[str], list[int]]:
    """Canonicalize note/rest modifier tails and sort chord runs ascending by pitch.

    Recognizes `[grace|grace-slash] [unpitched] DUR STEP OCT` and
    `[chord|<chord>] [unpitched] DUR STEP OCT`. Returns `(out_tokens, perm_chord)`
    where `perm_chord[old_local_idx] = new_local_idx`.
    """
    # Normalize degenerate `multirest-1` -> `bar-rest` and collapse inline `bar-rest`/pure-rest
    # inside pure-rest `<multirest> multirest-N` (`N >= 2`) segments (regardless of `<schema:full>`).
    seg_tokens = _normalize_multirest_segment(seg_tokens)
    n = len(seg_tokens)
    out: list[str] = []
    old_order_in_new: list[int] = []
    note_cursor = 0
    i = 0

    while i < n:
        tok = seg_tokens[i]

        # Atomic multi-token attrs passed through untouched
        tlen = _transpose_unit_len(seg_tokens, i)
        if tlen > 0:
            out.extend(seg_tokens[i : i + tlen])
            i += tlen
            continue
        if tok == "<multirest>" and i + 1 < n:
            out.extend(seg_tokens[i : i + 2])
            i += 2
            continue
        if tok == "<part_name>":
            out.append(tok)
            i += 1
            while i < n:
                out.append(seg_tokens[i])
                if seg_tokens[i] == _TEXT_SPAN_CLOSE:
                    i += 1
                    break
                i += 1
            continue

        # Rest event: `rest <dur> [tail...]`
        if tok == "rest" and i + 1 < n and seg_tokens[i + 1] in DURATIONS:
            dur = seg_tokens[i + 1]
            i += 2
            tail: list[str] = []
            while i < n and _is_tail_token(seg_tokens[i], allow_ties=False):
                tail.append(seg_tokens[i])
                i += 1
            out.append("rest")
            out.append(dur)
            out.extend(_canonicalize_tail(tail))
            continue

        # Potential pitched/unpitched note or chord run (optionally preceded by `grace` / `grace-slash`)
        grace_tok: Optional[str] = None
        start_i = i
        if tok in ("grace", "grace-slash"):
            if _match_note_head(seg_tokens, i + 1) is not None:
                grace_tok = tok
                i += 1

        head_match = _match_note_head(seg_tokens, i)
        if head_match is not None:
            chord_tones: list[tuple[tuple[int, int, int, int, int, tuple[str, ...]], list[str], int]] = []
            chord_marker = "chord"

            while True:
                is_unpitched, dur, step, oct_s, next_i = head_match
                i = next_i
                tail_raw: list[str] = []
                while i < n and _is_tail_token(seg_tokens[i], allow_ties=True):
                    tail_raw.append(seg_tokens[i])
                    i += 1
                canon_tail = _canonicalize_tail(tail_raw)

                alt_val = 0
                if canon_tail and canon_tail[0] in ALTERS:
                    alt_val = ALTERS[canon_tail[0]]

                oct_i = int(oct_s)
                midi = (oct_i + 1) * 12 + STEPS[step] + alt_val
                dia = oct_i * 7 + STEP_DIATONIC[step]
                sort_key = (
                    midi,
                    dia,
                    alt_val,
                    DURATION_ORDER.get(dur, 99),
                    1 if is_unpitched else 0,
                    tuple(canon_tail),
                )
                tone_tokens: list[str] = []
                if is_unpitched:
                    tone_tokens.append("unpitched")
                tone_tokens.extend([dur, step, oct_s, *canon_tail])
                chord_tones.append((sort_key, tone_tokens, note_cursor))
                note_cursor += 1

                # Check if next event is a chord continuation
                if i < n and seg_tokens[i] in ("chord", "<chord>"):
                    next_head = _match_note_head(seg_tokens, i + 1)
                    if next_head is not None:
                        chord_marker = seg_tokens[i]
                        i += 1
                        head_match = next_head
                        continue
                break

            if len(chord_tones) > 1:
                chord_tones.sort(key=lambda item: item[0])

            if grace_tok is not None:
                out.append(grace_tok)
            for idx_t, (_, tone_toks, old_nidx) in enumerate(chord_tones):
                if idx_t > 0:
                    out.append(chord_marker)
                out.extend(tone_toks)
                old_order_in_new.append(old_nidx)
            continue

        # Any other token (revert if grace_tok wasn't consumed)
        i = start_i
        out.append(seg_tokens[i])
        i += 1

    # Lone `[voice-N] rest whole` (barlen < 4.0) -> `bar-rest` ONLY when zero modifier tail tokens
    if barlen is not None and barlen < 4.0 and note_cursor == 0:
        out = _collapse_lone_whole_rest_to_bar_rest(out)

    perm = [0] * note_cursor
    for new_idx, old_idx in enumerate(old_order_in_new):
        perm[old_idx] = new_idx
    return out, perm


def _collapse_lone_whole_rest_to_bar_rest(seg_tokens: list[str]) -> list[str]:
    """Rewrite lone `[voice-N] rest whole` (with zero tail tokens) to `bar-rest`."""
    # Find indices of all `rest` tokens; only collapse if there is exactly 1 rest and no other duration/bar-rest
    rest_positions = [idx for idx, t in enumerate(seg_tokens) if t == "rest"]
    if len(rest_positions) != 1 or "bar-rest" in seg_tokens:
        return seg_tokens
    rp = rest_positions[0]
    if rp + 1 >= len(seg_tokens) or seg_tokens[rp + 1] != "whole":
        return seg_tokens
    # Check that there are zero tail tokens after `rest whole`
    if rp + 2 < len(seg_tokens) and _is_tail_token(seg_tokens[rp + 2], allow_ties=True):
        return seg_tokens
    # Ensure no other voice exists in this segment
    voices = [t for t in seg_tokens if _is_voice_token(t) is not None]
    if len(voices) > 1:
        return seg_tokens
    # Replace `rest whole` with `bar-rest`
    return seg_tokens[:rp] + ["bar-rest"] + seg_tokens[rp + 2 :]


def _canonicalize_notes_and_chords(seg_tokens: list[str]) -> list[str]:
    """Canonicalize note/rest modifier tails and sort chord runs ascending by pitch."""
    out, _ = _canonicalize_notes_and_chords_with_perm(seg_tokens)
    return out


def _remap_layer3_span_anchors(span: list[str], sys_perm: list[int]) -> list[str]:
    """Remap `@k` tokens inside a Layer-3 text span using `sys_perm` (preserving `k >= total`)."""
    total = len(sys_perm)
    out: list[str] = []
    for tok in span:
        if len(tok) >= 2 and tok[0] == "@" and tok[1:].isdigit():
            k = int(tok[1:])
            if 0 <= k < total:
                out.append(f"@{sys_perm[k]}")
            else:
                out.append(tok)
        else:
            out.append(tok)
    return out


def _canonicalize_single_system(
    tokens: list[str],
    *,
    is_full_schema: bool = False,
    initial_barlen: Optional[float] = None,
) -> tuple[list[str], Optional[float]]:
    """Canonicalize a single system (no `<sys>` separators), returning `(canon_tokens, last_barlen)`."""
    cleaned = [t.strip() for t in tokens if t and t.strip()]
    if not cleaned:
        return [], initial_barlen

    # 1. Isolate Layer-3 `<open_tok>...</text_span>` blocks BEFORE barline splitting
    #    (never pre-stripping `<part_name>...</text_span>`), and strip redundant
    #    octave-clef `<transpose>` (e.g. `clef-G-2-8vb <transpose> 0 0 -1`).
    music_tokens, layer3_spans = _extract_layer3_spans(cleaned)
    music_tokens = strip_redundant_octave_clef_transpose(music_tokens)

    # 2. Split & canonicalize leading Layer-0 headers
    hdr_raw, body = _split_leading_headers(music_tokens)
    headers = _canonicalize_leading_headers(hdr_raw)

    # Track active barlen from leading headers
    active_barlen = initial_barlen
    for t in headers:
        bl = _parse_time_barlen(t)
        if bl is not None:
            active_barlen = bl
            break

    # 3. Split body into measures delimited by closing barlines
    out: list[str] = list(headers)
    cur_m: list[str] = []
    sys_perm: list[int] = []
    cum_offset = 0
    canon_measures: list[tuple[list[list[str]], Optional[str]]] = []

    def flush_measure(m_toks: list[str], barline: Optional[str]) -> None:
        nonlocal cum_offset, active_barlen
        staff_segs: list[list[str]] = []
        sc: list[str] = []
        for t in m_toks:
            if t == "<staff>":
                staff_segs.append(sc)
                sc = []
            else:
                sc.append(t)
        staff_segs.append(sc)

        canon_staff_segs: list[list[str]] = []
        for seg in staff_segs:
            # Update active barlen if a mid-measure `time-*` appears
            for t in seg:
                bl = _parse_time_barlen(t)
                if bl is not None:
                    active_barlen = bl
                    break
            seg1, perm_voice = _canonicalize_voice_order_segment_with_perm(seg)
            seg2 = _canonicalize_mid_headers_and_dups(seg1)
            seg3, perm_chord = _canonicalize_notes_and_chords_with_perm(
                seg2,
                barlen=active_barlen,
                is_full_schema=is_full_schema,
            )
            n_seg = len(perm_voice)
            if len(perm_chord) == n_seg:
                for old_local in range(n_seg):
                    mid_local = perm_voice[old_local]
                    new_local = perm_chord[mid_local]
                    sys_perm.append(cum_offset + new_local)
            else:
                for old_local in range(n_seg):
                    sys_perm.append(cum_offset + old_local)
            cum_offset += n_seg
            canon_staff_segs.append(seg3)

        canon_measures.append((canon_staff_segs, barline))

    for tok in body:
        if tok in CLOSING_BARLINES:
            flush_measure(cur_m, tok)
            cur_m = []
        else:
            cur_m.append(tok)
    if cur_m:
        flush_measure(cur_m, None)

    # 3b. Collapse W3C `<multirest> multirest-N` measures and up to `N-1` trailing pure-rest bars.
    #     (Swallowed measures have zero noteheads, so `sys_perm` for Layer-3 `@i` is unaffected.)
    canon_measures = _collapse_multirest_measures(canon_measures)

    for canon_staff_segs, barline in canon_measures:
        for s_idx, seg3 in enumerate(canon_staff_segs):
            if s_idx > 0:
                out.append("<staff>")
            out.extend(seg3)
        if barline is not None:
            out.append(barline)

    # 4. Remap Layer-3 `@i` anchors with composed system-wide cumulative permutation
    for span in layer3_spans:
        out.extend(_remap_layer3_span_anchors(span, sys_perm))

    return out, active_barlen


def _is_sys_lyr_open_token(tok: str) -> bool:
    return tok == "<sys_lyr>" or (tok.startswith("<sys_lyr:") and tok.endswith(">"))


_LYR_VERSE_RE = re.compile(r"^v=?(\d+)$")
_LYR_ANCHOR_RE = re.compile(r"^@\d+$")
_LYR_AFFIX_TOKENS = frozenset({"lyr-beg", "lyr-mid", "lyr-end", "lyr-ext"})


def strip_sys_lyr_span_body(body_tokens: Sequence[str]) -> list[str]:
    """Strip lyric text words from a ``<sys_lyr>`` span body, keeping only structural tokens.

    Retains:
      - verse markers matching ``^v=?\\d+$`` (normalized to ``v=<N>``),
      - notehead anchors matching ``^@\\d+$``,
      - lyric affix markers in ``{"lyr-beg", "lyr-mid", "lyr-end", "lyr-ext"}``.
    Drops all other tokens (open-vocabulary lyric words/syllables).
    """
    out: list[str] = []
    for tok in body_tokens:
        m_v = _LYR_VERSE_RE.match(tok)
        if m_v is not None:
            out.append(f"v={m_v.group(1)}")
        elif _LYR_ANCHOR_RE.match(tok) is not None or tok in _LYR_AFFIX_TOKENS:
            out.append(tok)
    return out


def strip_sys_lyr_text_tokens(tokens: Sequence[str]) -> list[str]:
    """Strip lyric words inside ``<sys_lyr>`` / ``<sys_lyr:*>`` ... ``</text_span>`` spans.

    Leaves ``<harm>``, ``<tempo>``, ``<dir>``, ``<reh>``, ``<fb>``, ``<part_name>``,
    and all closed-set musical symbols (``dyn-*``, ``hairpin-*``, ``nav-*``,
    ``D.C.``, ``D.S.``, ``Fine``, ``Coda``, ``Segno``, articulations) untouched.
    """
    out: list[str] = []
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if _is_sys_lyr_open_token(tok):
            out.append(tok)
            i += 1
            body: list[str] = []
            closed = False
            while i < n:
                t = tokens[i]
                if t == _TEXT_SPAN_CLOSE:
                    closed = True
                    i += 1
                    break
                body.append(t)
                i += 1
            out.extend(strip_sys_lyr_span_body(body))
            if closed:
                out.append(_TEXT_SPAN_CLOSE)
            continue
        if tok in _LAYER3_SPAN_OPENS or tok == "<part_name>":
            out.append(tok)
            i += 1
            while i < n:
                t = tokens[i]
                out.append(t)
                i += 1
                if t == _TEXT_SPAN_CLOSE:
                    break
            continue
        out.append(tok)
        i += 1
    return out


def canonicalize_bekern_tokens(tokens: list[str]) -> list[str]:
    """Return the deterministic canonical form of a `bekern` (`v1`/`v2a`/`<schema:full>`) token list.

    Supports both single-system streams and `<sys>`-joined full-page streams.
    Idempotent: `canonicalize_bekern_tokens(canonicalize_bekern_tokens(x)) == canonicalize_bekern_tokens(x)`.
    """
    if not tokens:
        return []

    cleaned = [t.strip() for t in tokens if t and t.strip()]
    if not cleaned:
        return []

    prefix, rest, is_full = _split_leading_stream_wrappers(cleaned)
    if not rest:
        return prefix

    # Split on `<sys>` if present, canonicalize each system independently while carrying active barlen.
    systems: list[list[str]] = []
    cur: list[str] = []
    for tok in rest:
        if tok == "<sys>":
            systems.append(cur)
            cur = []
        else:
            cur.append(tok)
    systems.append(cur)

    out: list[str] = list(prefix)
    barlen: Optional[float] = None
    for s_idx, sys_toks in enumerate(systems):
        if s_idx > 0:
            out.append("<sys>")
        canon_sys, barlen = _canonicalize_single_system(
            sys_toks,
            is_full_schema=is_full,
            initial_barlen=barlen,
        )
        out.extend(canon_sys)
    out = strip_unobservable_transpose_tokens(out)
    return out


def canonicalize_bekern_text(text: str) -> str:
    """Canonicalize a whitespace-delimited `bekern` text string."""
    toks = text.split()
    canon = canonicalize_bekern_tokens(toks)
    return " ".join(canon)


def canonicalize_bekern_full(stream: str | list[str]) -> str:
    """Canonicalize a `<schema:full>` (or legacy) `bekern` stream and return a space-joined string."""
    if isinstance(stream, str):
        return canonicalize_bekern_text(stream)
    return " ".join(canonicalize_bekern_tokens(list(stream)))


def canonicalize_bekern(stream: str | list[str]) -> str | list[str]:
    """Convenience entry point: canonicalize either a `bekern` token list or text string.

    Idempotent on both `str` and `list[str]`, preserving exact decoded note events.
    """
    if isinstance(stream, str):
        return canonicalize_bekern_text(stream)
    return canonicalize_bekern_tokens(list(stream))


def diff_canonicalization(tokens: list[str]) -> dict[str, int]:
    """Return per-category counts of canonicalization changes applied to `tokens`."""
    counts = {
        "changed": 0,
        "leading_header": 0,
        "voice_order": 0,
        "mid_header_or_dup": 0,
        "note_or_chord": 0,
        "token_delta": 0,
    }
    if not tokens:
        return counts

    cleaned = [t.strip() for t in tokens if t and t.strip()]
    _, rest, is_full = _split_leading_stream_wrappers(cleaned)

    systems: list[list[str]] = []
    cur: list[str] = []
    for tok in rest:
        if tok == "<sys>":
            systems.append(cur)
            cur = []
        else:
            cur.append(tok)
    systems.append(cur)

    for sys_toks in systems:
        music_toks, _ = _extract_layer3_spans(sys_toks)
        hdr_orig, body = _split_leading_headers(music_toks)
        hdr_canon = _canonicalize_leading_headers(hdr_orig)
        if hdr_canon != hdr_orig:
            counts["leading_header"] += 1

        cur_m: list[str] = []

        def check_measure(m_toks: list[str]) -> None:
            staff_segs: list[list[str]] = []
            sc: list[str] = []
            for t in m_toks:
                if t == "<staff>":
                    staff_segs.append(sc)
                    sc = []
                else:
                    sc.append(t)
            staff_segs.append(sc)
            for seg in staff_segs:
                s1 = _canonicalize_voice_order_segment(seg)
                if s1 != seg:
                    counts["voice_order"] += 1
                s2 = _canonicalize_mid_headers_and_dups(s1)
                if s2 != s1:
                    counts["mid_header_or_dup"] += 1
                s3, _ = _canonicalize_notes_and_chords_with_perm(s2, is_full_schema=is_full)
                if s3 != s2:
                    counts["note_or_chord"] += 1

        for tok in body:
            if tok in CLOSING_BARLINES:
                check_measure(cur_m)
                cur_m = []
            else:
                cur_m.append(tok)
        if cur_m:
            check_measure(cur_m)

    canon_full = canonicalize_bekern_tokens(tokens)
    if canon_full != tokens:
        counts["changed"] = 1
    counts["token_delta"] = abs(len(canon_full) - len(tokens))
    return counts

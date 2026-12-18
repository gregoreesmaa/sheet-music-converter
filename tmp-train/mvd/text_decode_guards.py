"""Arch-V3-4: Byte-level UTF-8 Automaton Mask & Hard Anti-Loop Guards for Layer 3 text decoding.

Zero-parameter, deterministic inference guards for ``UniOMRv2Net._decode_utf8_text_span``:

1. ``utf8_valid_next_byte_mask``:
   Strict RFC 3629 byte-level UTF-8 finite-state automaton mask over the
   ``TEXT_VOCAB_SIZE = 259`` byte vocabulary (``0..255`` + BOS/EOS/PAD).
   - Inside a multi-byte character, ONLY valid continuation bytes (subset of
     ``0x80..0xBF``, respecting overlong/surrogate/U+10FFFF bounds) are permitted,
     and ``EOS`` is forbidden.
   - At a character boundary, only valid ASCII (``0x00..0x7F``), valid UTF-8
     lead bytes (``0xC2..0xF4``), and ``EOS`` are permitted; ``BOS``/``PAD``
     and stray continuation/invalid bytes (``0x80..0xC1``, ``0xF5..0xFF``)
     are always masked out.
   This guarantees 0 invalid-byte ``U+FFFD`` replacements on Estonian, German,
   French, Nordic, Polish, Cyrillic, Greek, and CJK text spans.

2. ``should_break_text_loop`` / ``detect_and_trim_text_loop``:
   Catches and trims:
   - 1..8-byte periodic loops (``p <= 2`` x 6, ``3 <= p <= 8`` x 4)
   - Repeated ``@onset`` chord/lyric spam (e.g. ``@10 Bb @10 Bb`` or cyclic
     ``@10 Bb @12 C @10 Bb @12 C`` within a verse)
   - 1..``max_ngram_words`` (default 8) word-level lyric phrase loops
     (e.g. ``"in the beams..."`` repeated 3x)
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple, Union

DEFAULT_TEXT_BOS_ID: int = 256
DEFAULT_TEXT_EOS_ID: int = 257
DEFAULT_TEXT_PAD_ID: int = 258
DEFAULT_TEXT_VOCAB_SIZE: int = 259

_ONSET_TOKEN_RE = re.compile(r"^@\d+(?:\.\d+)?$")
_VERSE_MARKER_RE = re.compile(r"^v=?\d+$")

_SYS_LYR_ONSET_RE = re.compile(r"^@\d+$")
_SYS_LYR_VERSE_RE = re.compile(r"^v=?\d+$")
_SYS_LYR_LITERALS: Tuple[bytes, ...] = (b"lyr-beg", b"lyr-mid", b"lyr-end", b"lyr-ext")
_SYS_LYR_AFFIX_STRS = frozenset({"lyr-beg", "lyr-mid", "lyr-end", "lyr-ext"})


def _sys_lyr_has_onset_anchor(body: Sequence[int]) -> bool:
    """Return True if ``body`` already contains at least one completed ``@<digits>`` token."""
    tok_start = 0
    n = len(body)
    for idx in range(n + 1):
        if idx == n or body[idx] == 0x20:
            tok_len = idx - tok_start
            if tok_len >= 2 and body[tok_start] == 0x40:  # '@'
                if all(0x30 <= body[j] <= 0x39 for j in range(tok_start + 1, idx)):
                    return True
            tok_start = idx + 1
    return False


def sys_lyr_structural_next_byte_mask(
    emitted_bytes: Sequence[int],
    vocab_size: int = DEFAULT_TEXT_VOCAB_SIZE,
    eos_id: int = DEFAULT_TEXT_EOS_ID,
    max_note_count: Optional[int] = None,
) -> List[bool]:
    """Return a boolean mask of length ``vocab_size`` permitting only Lyrics-Free ``<sys_lyr>`` structural bytes.

    Exact byte-level FSA over the current partial token (after the last ``0x20`` space):
    - Token start (empty or right after ``' '``): allow ``'v'``, ``'@'``, ``'l'`` (only if at
      least one ``@<digits>`` anchor was already emitted in ``emitted_bytes``), and ``eos_id``
      (only if ``emitted_bytes`` has no raw bytes or does not end with ``' '``).
    - After ``'v'``: allow ``'='`` or ``'0'..'9'``.
    - After ``'v='``: allow ``'0'..'9'``.
    - After ``'v<digits>'`` or ``'v=<digits>'``: allow ``'0'..'9'``, ``' '``, ``eos_id``.
    - After ``'@'``: allow ``'0'..'9'`` (further restricted to ``d < max_note_count`` when
      ``max_note_count > 0``).
    - After ``'@<digits>'``: allow ``'0'..'9'`` (restricted to ``val * 10 + d < max_note_count``
      when ``max_note_count > 0``), ``' '``, ``eos_id``.
    - Prefix of ``lyr-beg``, ``lyr-mid``, ``lyr-end``, ``lyr-ext``: allow only the exact next
      byte(s) of those 4 literals; once complete, allow ``' '`` or ``eos_id``.
    - Every other byte (lyric letters, punctuation, non-ASCII UTF-8, BOS/PAD) is ``False``.
    """
    v = max(0, int(vocab_size))
    mask = [False] * v
    eos = int(eos_id)
    n_lim = int(max_note_count) if (max_note_count is not None and int(max_note_count) > 0) else None

    def _allow(b: int) -> None:
        if 0 <= b < v:
            mask[b] = True

    def _allow_digits() -> None:
        for d in range(0x30, min(0x3A, v)):
            mask[d] = True

    body = [int(b) for b in emitted_bytes if 0 <= int(b) < 256]
    last_sp = -1
    for i in range(len(body) - 1, -1, -1):
        if body[i] == 0x20:
            last_sp = i
            break
    cur_tok = bytes(body[last_sp + 1 :])

    # 1. Token start (empty or right after space).
    if not cur_tok:
        _allow(0x76)  # 'v'
        _allow(0x40)  # '@'
        if _sys_lyr_has_onset_anchor(body):
            _allow(0x6C)  # 'l'
        if not body or body[-1] != 0x20:
            _allow(eos)
        return mask

    # 2. Verse marker: 'v', 'v=', 'v<digits>', 'v=<digits>'.
    if cur_tok == b"v":
        _allow(0x3D)  # '='
        _allow_digits()
        return mask
    if cur_tok == b"v=":
        _allow_digits()
        return mask
    if cur_tok[0] == 0x76:  # 'v'
        digits_part = cur_tok[2:] if len(cur_tok) >= 2 and cur_tok[1] == 0x3D else cur_tok[1:]
        if digits_part and all(0x30 <= b <= 0x39 for b in digits_part):
            _allow_digits()
            _allow(0x20)  # ' '
            _allow(eos)
            return mask

    # 3. Onset anchor: '@', '@<digits>'.
    if cur_tok == b"@":
        if n_lim is None:
            _allow_digits()
        else:
            for d in range(10):
                if d < n_lim:
                    _allow(0x30 + d)
        return mask
    if cur_tok[0] == 0x40 and len(cur_tok) >= 2 and all(0x30 <= b <= 0x39 for b in cur_tok[1:]):
        if n_lim is None:
            _allow_digits()
            _allow(0x20)  # ' '
            _allow(eos)
        else:
            val = int(cur_tok[1:].decode("ascii"))
            if val >= n_lim:
                _allow(eos)
                return mask
            if val > 0:
                for d in range(10):
                    if val * 10 + d < n_lim:
                        _allow(0x30 + d)
            _allow(0x20)  # ' '
            _allow(eos)
        return mask

    # 4. Syllable-boundary literals: lyr-beg, lyr-mid, lyr-end, lyr-ext.
    if cur_tok in _SYS_LYR_LITERALS:
        _allow(0x20)  # ' '
        _allow(eos)
        return mask
    matched_prefix = False
    tok_len = len(cur_tok)
    for lit in _SYS_LYR_LITERALS:
        if len(lit) > tok_len and lit.startswith(cur_tok):
            _allow(lit[tok_len])
            matched_prefix = True
    if matched_prefix:
        return mask

    # Defensive fallback for corrupted unmasked history: only allow EOS.
    _allow(eos)
    return mask


def _utf8_automaton_state(emitted_bytes: Sequence[int]) -> Tuple[int, int, int]:
    """Return ``(remaining_cont_bytes, next_lo, next_hi)`` after scanning ``emitted_bytes``.

    Special tokens outside ``0..255`` (e.g. ``TEXT_BOS_ID``, ``TEXT_PAD_ID``) are ignored.
    ``remaining_cont_bytes == 0`` indicates a valid UTF-8 character boundary.
    Scans only the trailing <= 4 raw bytes (O(1) per decode step) since RFC 3629
    UTF-8 sequences are at most 4 bytes long and any non-continuation byte resets state.
    """
    tail_rev: List[int] = []
    for raw_b in reversed(emitted_bytes):
        b = int(raw_b)
        if b < 0 or b >= 256:
            continue
        tail_rev.append(b)
        if not (0x80 <= b <= 0xBF) or len(tail_rev) >= 4:
            break
    tail_rev.reverse()

    remaining = 0
    next_lo = 0x80
    next_hi = 0xBF

    for b in tail_rev:
        if remaining > 0:
            if next_lo <= b <= next_hi:
                remaining -= 1
                next_lo = 0x80
                next_hi = 0xBF
                continue
            # Unexpected byte in corrupted history: reset and interpret as fresh lead byte.
            remaining = 0

        if b <= 0x7F:
            remaining = 0
        elif 0xC2 <= b <= 0xDF:
            remaining = 1
            next_lo, next_hi = 0x80, 0xBF
        elif b == 0xE0:
            remaining = 2
            next_lo, next_hi = 0xA0, 0xBF
        elif (0xE1 <= b <= 0xEC) or (0xEE <= b <= 0xEF):
            remaining = 2
            next_lo, next_hi = 0x80, 0xBF
        elif b == 0xED:
            remaining = 2
            next_lo, next_hi = 0x80, 0x9F
        elif b == 0xF0:
            remaining = 3
            next_lo, next_hi = 0x90, 0xBF
        elif 0xF1 <= b <= 0xF3:
            remaining = 3
            next_lo, next_hi = 0x80, 0xBF
        elif b == 0xF4:
            remaining = 3
            next_lo, next_hi = 0x80, 0x8F
        else:
            # Invalid lead byte (0x80..0xC1, 0xF5..0xFF): stay at boundary.
            remaining = 0

    return remaining, next_lo, next_hi


def utf8_valid_next_byte_mask(
    emitted_bytes: Sequence[int],
    vocab_size: int = DEFAULT_TEXT_VOCAB_SIZE,
    eos_id: int = DEFAULT_TEXT_EOS_ID,
) -> List[bool]:
    """Return a boolean mask of length ``vocab_size`` permitting only RFC 3629-valid next bytes.

    Inside a multi-byte UTF-8 sequence, only valid continuation bytes in ``[next_lo, next_hi]``
    (a subset of ``0x80..0xBF``) are allowed and ``eos_id`` is strictly forbidden.
    At a character boundary, ASCII (``0x00..0x7F``), valid UTF-8 lead bytes (``0xC2..0xF4``),
    and ``eos_id`` are allowed; ``TEXT_BOS_ID``, ``TEXT_PAD_ID``, and invalid UTF-8 bytes
    (``0x80..0xC1``, ``0xF5..0xFF``) are masked out.
    """
    v = max(0, int(vocab_size))
    mask = [False] * v
    remaining, next_lo, next_hi = _utf8_automaton_state(emitted_bytes)

    if remaining > 0:
        hi = min(next_hi + 1, v)
        for b in range(next_lo, hi):
            mask[b] = True
        return mask

    # Character boundary: ASCII 0x00..0x7F + valid multi-byte leads 0xC2..0xF4 + EOS.
    for b in range(0x00, min(0x80, v)):
        mask[b] = True
    for b in range(0xC2, min(0xF5, v)):
        mask[b] = True
    if 0 <= int(eos_id) < v:
        mask[int(eos_id)] = True
    return mask


def strip_incomplete_utf8_tail(raw_bytes: Sequence[int]) -> List[int]:
    """Drop any dangling incomplete UTF-8 multi-byte sequence at the end of ``raw_bytes``."""
    body = [int(b) for b in raw_bytes if 0 <= int(b) < 256]
    if not body:
        return body
    remaining, _, _ = _utf8_automaton_state(body)
    if remaining == 0:
        return body
    # Walk back at most 3 bytes to remove the incomplete lead + continuation prefix.
    cut = len(body)
    for back in range(1, min(4, len(body)) + 1):
        cand = body[: len(body) - back]
        rem, _, _ = _utf8_automaton_state(cand)
        if rem == 0:
            cut = len(body) - back
            break
    return body[:cut]


def _detect_onset_spam(words: List[str]) -> Tuple[bool, List[str]]:
    """Detect repeated ``@onset`` chord/lyric spam within the active verse (e.g. ``@10 Bb @10 Bb``)."""
    # Group (onset_token, payload_words, word_start_idx) within the current verse only.
    segments: List[Tuple[str, List[str], int]] = []
    for idx, tok in enumerate(words):
        if _VERSE_MARKER_RE.match(tok):
            segments.clear()
            continue
        if _ONSET_TOKEN_RE.match(tok):
            segments.append((tok, [], idx))
        elif segments:
            segments[-1][1].append(tok)

    if len(segments) >= 2:
        o1, p1, _ = segments[-2]
        o2, p2, i2 = segments[-1]
        # Exact duplicate consecutive @onset + payload (e.g. "@10 Bb @10 Bb")
        if o1 == o2 and p1 == p2 and len(p1) > 0:
            return True, words[:i2]

    if len(segments) >= 3:
        # Same @onset repeated 3+ times consecutively (e.g. "@10 Bb @10 C @10 D" or "@10 @10 @10")
        if segments[-1][0] == segments[-2][0] == segments[-3][0]:
            return True, words[: segments[-2][2]]

    # Multi-onset cycle repeating verbatim (e.g. "@10 Bb @12 C @10 Bb @12 C")
    for k in range(2, 5):
        if len(segments) >= 2 * k:
            tail_k = [(s[0], s[1]) for s in segments[-k:]]
            prev_k = [(s[0], s[1]) for s in segments[-2 * k : -k]]
            if tail_k == prev_k:
                return True, words[: segments[-k][2]]

    return False, words


def _bare_monotonic_onset_run_start(words: Sequence[str], min_run: int = 8) -> Optional[int]:
    """Return start index in ``words`` if any verse contains ``>= min_run`` consecutive bare ``@k @k+1 ...`` tokens."""
    req = max(3, int(min_run))
    run_start: Optional[int] = None
    prev_val: Optional[int] = None
    run_len = 0
    for idx, tok in enumerate(words):
        if _VERSE_MARKER_RE.match(tok):
            run_start = None
            prev_val = None
            run_len = 0
            continue
        if _SYS_LYR_ONSET_RE.match(tok):
            val = int(tok[1:])
            if prev_val is not None and val == prev_val + 1:
                run_len += 1
            else:
                run_start = idx
                run_len = 1
            prev_val = val
            if run_len >= req and run_start is not None:
                return run_start
        else:
            run_start = None
            prev_val = None
            run_len = 0
    return None


def has_bare_monotonic_onset_loop(words: Sequence[str], min_run: int = 8) -> bool:
    """Return True if ``words`` contains ``>= min_run`` consecutive bare ``@k @k+1 ...`` tokens."""
    return _bare_monotonic_onset_run_start(words, min_run=min_run) is not None


def _coerce_words(
    words_or_bytes: Union[Sequence[int], Sequence[str], bytes, bytearray, str],
) -> List[str]:
    if isinstance(words_or_bytes, str):
        return words_or_bytes.split()
    if isinstance(words_or_bytes, (bytes, bytearray)):
        return bytes(words_or_bytes).decode("utf-8", errors="ignore").split()
    seq = list(words_or_bytes)
    if not seq:
        return []
    if isinstance(seq[0], str):
        return [str(x) for x in seq]
    raw = bytes(int(b) for b in seq if 0 <= int(b) < 256)
    return raw.decode("utf-8", errors="ignore").split()


def is_monotonic_sys_lyr_counting_loop(
    words_or_bytes: Union[Sequence[int], Sequence[str], bytes, bytearray, str],
    min_run: int = 4,
) -> bool:
    """Return True if a ``<sys_lyr>`` span exhibits a monotonic ``@0 @1 @2 ...`` counting pattern.

    Detects both:
      1. ``>= min_run`` consecutive bare unit-step ``@k @k+1 ...`` anchors without intervening
         ``lyr-*`` affixes or lyric text.
      2. ``>= max(6, min_run)`` monotonic unit-step ``@k @k+1 ...`` slots where every slot has
         zero variation (either bare or identical single affix such as ``lyr-ext`` on every note).
    """
    words = _coerce_words(words_or_bytes)
    if not words:
        return False
    if _bare_monotonic_onset_run_start(words, min_run=min_run) is not None:
        return True

    # Check uniform-affix monotonic +1 run (e.g. @0 lyr-ext @1 lyr-ext ... @7 lyr-ext)
    req_uniform = max(6, int(min_run))
    prev_val: Optional[int] = None
    mono_len = 0
    affixes_seen: set[str] = set()
    has_non_affix_text = False
    i = 0
    n = len(words)
    while i < n:
        tok = words[i]
        if _VERSE_MARKER_RE.match(tok):
            prev_val = None
            mono_len = 0
            affixes_seen.clear()
            has_non_affix_text = False
            i += 1
            continue
        if _SYS_LYR_ONSET_RE.match(tok):
            val = int(tok[1:])
            j = i + 1
            slot_payload: List[str] = []
            while j < n and not _SYS_LYR_ONSET_RE.match(words[j]) and not _VERSE_MARKER_RE.match(words[j]):
                slot_payload.append(words[j])
                j += 1
            if any(p not in _SYS_LYR_AFFIX_STRS for p in slot_payload):
                has_non_affix_text = True
            slot_tag = " ".join(slot_payload)
            if prev_val is not None and val == prev_val + 1:
                mono_len += 1
                affixes_seen.add(slot_tag)
            else:
                mono_len = 1
                affixes_seen = {slot_tag}
                has_non_affix_text = any(p not in _SYS_LYR_AFFIX_STRS for p in slot_payload)
            prev_val = val
            if mono_len >= req_uniform and not has_non_affix_text and len(affixes_seen) <= 1:
                return True
            i = j
            continue
        i += 1
    return False


def trim_sys_lyr_counting_loop_and_oob(
    words: Sequence[str],
    *,
    max_note_count: Optional[int] = None,
    max_anchors: Optional[int] = None,
    max_bare_monotonic_run: int = 8,
) -> Tuple[List[str], bool, bool]:
    """Trim OOB ``@nidx >= max_note_count``, excess anchors, and bare monotonic ``@k @k+1`` loops.

    Returns ``(kept_words, trimmed, stripped_all_anchors)``.
    """
    n_lim = int(max_note_count) if (max_note_count is not None and int(max_note_count) > 0) else None
    a_cap = int(max_anchors) if (max_anchors is not None and int(max_anchors) > 0) else None
    had_anchors = any(_SYS_LYR_ONSET_RE.match(w) for w in words)

    kept: List[str] = []
    anchor_cnt = 0
    trimmed = False
    for w in words:
        if _SYS_LYR_ONSET_RE.match(w):
            n_val = int(w[1:])
            if n_lim is not None and n_val >= n_lim:
                trimmed = True
                break
            if a_cap is not None and (anchor_cnt >= a_cap or n_val >= a_cap):
                trimmed = True
                break
            anchor_cnt += 1
        kept.append(w)

    if max_bare_monotonic_run > 0:
        run_start = _bare_monotonic_onset_run_start(kept, min_run=int(max_bare_monotonic_run))
        if run_start is not None:
            kept = kept[:run_start]
            trimmed = True

    has_kept_anchors = any(_SYS_LYR_ONSET_RE.match(w) for w in kept)
    stripped_all = bool(had_anchors and not has_kept_anchors)
    return kept, trimmed, stripped_all


def detect_and_trim_text_loop(
    emitted_bytes: Sequence[int],
    max_ngram_words: int = 8,
    *,
    max_note_count: Optional[int] = None,
    max_bare_monotonic_run: int = 8,
) -> Tuple[bool, List[int]]:
    """Detect degenerate byte-period, ``@onset`` spam, monotonic counting loops, or 1..``max_ngram_words`` lyric loops.

    Returns ``(should_break, trimmed_raw_bytes)``, where ``trimmed_raw_bytes`` contains
    only raw byte values ``0..255`` with trailing redundant loop copies stripped.
    """
    body = [int(b) for b in emitted_bytes if 0 <= int(b) < 256]
    body_len = len(body)

    # 1. Byte-level periodic loop (periods 1..8 bytes).
    if body_len >= 6:
        for p in range(1, 9):
            reps = 6 if p <= 2 else 4
            if p * reps <= body_len:
                pat = body[-p:]
                if all(body[-(r + 1) * p : -r * p] == pat for r in range(1, reps)):
                    trimmed = list(body)
                    while len(trimmed) >= 2 * p and trimmed[-p:] == trimmed[-2 * p : -p]:
                        del trimmed[-p:]
                    return True, strip_incomplete_utf8_tail(trimmed)

    # Decode body for word-level and @onset loop checks.
    body_str = bytes(body).decode("utf-8", errors="ignore")
    words = body_str.split()
    if not words:
        return False, body

    # 2. Repeated @onset chord/lyric spam (e.g. "@10 Bb @10 Bb").
    onset_spam, onset_trimmed = _detect_onset_spam(words)
    if onset_spam:
        return True, list(" ".join(onset_trimmed).encode("utf-8"))

    # 2b. OOB @nidx >= max_note_count and bare monotonic @k @k+1 ... counting loops.
    mono_trimmed, did_mono_trim, _ = trim_sys_lyr_counting_loop_and_oob(
        words,
        max_note_count=max_note_count,
        max_bare_monotonic_run=max_bare_monotonic_run,
    )
    if did_mono_trim:
        return True, list(" ".join(mono_trimmed).encode("utf-8"))

    # 3. Word-level n-gram lyric phrase loops (1..max_ngram_words, 3 consecutive repeats).
    max_n = max(1, int(max_ngram_words))
    for n in range(1, max_n + 1):
        reps = 3
        if len(words) >= n * reps:
            tail = words[-n:]
            if all(words[-(r + 1) * n : -r * n] == tail for r in range(1, reps)):
                trimmed_words = list(words)
                while (
                    len(trimmed_words) >= 2 * n
                    and trimmed_words[-n:] == trimmed_words[-2 * n : -n]
                ):
                    del trimmed_words[-n:]
                return True, list(" ".join(trimmed_words).encode("utf-8"))

    return False, body


def should_break_text_loop(
    emitted_bytes: Sequence[int],
    max_ngram_words: int = 8,
) -> bool:
    """Return True if ``emitted_bytes`` has entered a byte-period, ``@onset``, or word-phrase loop."""
    broke, _ = detect_and_trim_text_loop(emitted_bytes, max_ngram_words=max_ngram_words)
    return broke

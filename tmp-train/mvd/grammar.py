"""bekern grammar mask for constrained greedy decoding (MVD).

Mirrors ``converter/assembly-serialize/src/decode.rs`` (`decode_bekern`):
given a valid generated prefix, returns the set of token ids that can
extend it toward a decodable stream, plus whether EOS is legal here.
The mask may be STRICTER than decode (it need not cover every exotic
but-decodable stream); it must never block a ground-truth continuation
(pinned by ``test_grammar.py`` walking real bekern files).

Seam: if ``decode.rs`` event order changes, update ``_State`` together.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

_T = data.TOKEN_TO_ID

DURATIONS = frozenset(
    ['whole', 'half', 'quarter', 'eighth', '16th', '32nd', '64th', 'breve'])
STEPS = frozenset(['A', 'B', 'C', 'D', 'E', 'F', 'G'])
OCTAVES = frozenset([str(n) for n in range(9)])
ALTERS = frozenset(['a-2', 'a-1', 'a1', 'a2'])
DOT = 'dot'
TIE_START = 'tie-start'
TIE_STOP = 'tie-stop'
REST = 'rest'
BAR_REST = 'bar-rest'
CHORD = 'chord'
BAR = 'bar'
TUPLET_STOP = 'tuplet-stop'
CLEFS = frozenset(t for t in data.VOCAB if t.startswith('clef-'))
KEYS = frozenset(t for t in data.VOCAB if t.startswith('key'))
TIMES = frozenset(t for t in data.VOCAB if t.startswith('time-'))
VOICES = frozenset(t for t in data.VOCAB if t.startswith('voice-'))
TUPLET_STARTS = frozenset(t for t in data.VOCAB if t.startswith('tuplet-start-'))


class PrefixState:
    """Incremental prefix state for cached decoding (O(1) per step).

    Same transitions as the ``_walk`` + ``_State`` pair below (legacy
    ``strict=False`` is behavior-identical to :func:`allowed_next`),
    plus optional validator-predicate rules (``strict=True``) proven
    GT-safe by the full-corpus audit (``D:/tmp`` evidence scripts,
    2523 pages / 2.5M positions):

    * at most ONE alter per note, alter strictly before dots (decode.rs
      consumes a single optional alter before the dot loop; the corpus
      has 0 double-alters and 0 alter-after-dot);
    * voice markers open sequentially (voice-1 free; voice-N needs
      N-1 or N already opened since the last bar — mirrors the
      appearance-order-per-measure rule; corpus has 0 non-sequential
      opens; the voice-1..12 range itself caps N at the corpus max);
    * no consecutive duplicate ``bar`` / ``voice-N`` markers (decode
      no-ops on them; corpus has 0; they are the tight-loop shapes
      ``voice-4 voice-4 voice-4`` seen in failed hyps).

    Deliberately NOT gated (audit-forced omissions, see module doc
    additions below): bar-duration sums (708 GT measures overshoot —
    genuine overlaps the serializer clamp-repairs; 379 single events
    exceed their bar; 4619 partial bars), tie-stop keying (529 GT
    dangling stops incl. 100 with other chains open — decode stays
    literal, validators never error on ties), global trigram blocking
    (70.8% of GT positions complete a seen trigram — music repeats;
    tight loops are caught by the decoder-side run/cycle caps instead).
    """

    __slots__ = ('mode', 'header_open', 'seg_last', 'seg', 'depth',
                 'pending', 'strict', 'broken',
                 'run_tok', 'run_len', 'alter_seen', 'dot_seen',
                 'opened', 'recent')

    def __init__(self, strict=False):
        self.mode = 'bound'
        self.header_open = True
        self.seg_last = [False]
        self.seg = 0
        self.depth = [0]
        self.pending = 0
        self.strict = strict
        self.broken = False
        self.run_tok = None
        self.run_len = 0
        self.alter_seen = False
        self.dot_seen = False
        self.opened = set()
        self.recent = []

    def copy(self):
        """Cheap per-beam copy (all fields are small scalars/lists)."""
        c = PrefixState.__new__(PrefixState)
        c.mode = self.mode
        c.header_open = self.header_open
        c.seg_last = list(self.seg_last)
        c.seg = self.seg
        c.depth = list(self.depth)
        c.pending = self.pending
        c.strict = self.strict
        c.broken = self.broken
        c.run_tok = self.run_tok
        c.run_len = self.run_len
        c.alter_seen = self.alter_seen
        c.dot_seen = self.dot_seen
        c.opened = set(self.opened)
        c.recent = list(self.recent)
        return c

    def _grow(self, n):
        while len(self.seg_last) < n:
            self.seg_last.append(False)
            self.depth.append(0)

    def _drain(self):
        self.depth[self.seg] += self.pending
        self.pending = 0

    def _bound(self, t):
        if t in CLEFS or t in KEYS or t in TIMES:
            if not self.header_open:
                raise ValueError('header token in body: %r' % t)
            return 'bound'
        self.header_open = False
        if t == BAR:
            # step() appends every token to recent before dispatch, so
            # the previous token is recent[-2] (recent[-1] is t itself).
            if self.strict and len(self.recent) >= 2 \
                    and self.recent[-2] == BAR:
                raise ValueError('duplicate bar marker')
            self.seg_last = [False]
            self.seg = 0
            self.depth = [0]
            self.opened = set()
            return 'bound'
        if t in VOICES:
            n = int(t.split('-')[1])
            if n == 0:
                raise ValueError('bad voice token %r' % t)
            if self.strict:
                if len(self.recent) >= 2 and self.recent[-2] == t:
                    raise ValueError('duplicate voice marker %r' % t)
                if (n != 1 and (n - 1) not in self.opened
                        and n not in self.opened):
                    raise ValueError('non-sequential voice %r' % t)
            self._grow(n)
            self.seg = n - 1
            self.opened.add(n)
            return 'bound'
        if t in TUPLET_STARTS:
            self.pending += 1
            return 'bound'
        if t == TUPLET_STOP:
            if self.depth[self.seg] <= 0:
                raise ValueError('unmatched tuplet-stop')
            self.depth[self.seg] -= 1
            return 'bound'
        if t == CHORD:
            if not self.seg_last[self.seg]:
                raise ValueError('dangling chord marker')
            return 'chord'
        if t in DURATIONS or t == REST or t == BAR_REST:
            self._drain()
            if t in DURATIONS:
                self.alter_seen = False
                self.dot_seen = False
                return 'dur'
            if t == REST:
                return 'rest'
            self.seg_last[self.seg] = False
            return 'bound'
        raise ValueError('unexpected token %r' % t)

    def step(self, t):
        """Advance by one token (raises ValueError on invalid)."""
        if self.broken:
            raise ValueError('broken prefix')
        # Unigram runs + recent window update for EVERY token (including
        # the early-return note-tail branches below).
        if t == self.run_tok:
            self.run_len += 1
        else:
            self.run_tok = t
            self.run_len = 1
        self.recent.append(t)
        if len(self.recent) > 104:
            del self.recent[:8]
        if self.mode == 'bound':
            self.mode = self._bound(t)
        elif self.mode == 'chord':
            if t not in DURATIONS:
                raise ValueError('chord on non-duration %r' % t)
            self._drain()
            self.alter_seen = False
            self.dot_seen = False
            self.mode = 'dur'
        elif self.mode == 'dur':
            if t not in STEPS:
                raise ValueError('bad step token %r' % t)
            self.mode = 'step'
        elif self.mode == 'step':
            if t not in OCTAVES:
                raise ValueError('bad octave token %r' % t)
            self.mode = 'pitch-tail'
        elif self.mode == 'pitch-tail':
            if self.strict and t in ALTERS and self.alter_seen:
                raise ValueError('second alter in one note')
            if self.strict and t in ALTERS and self.dot_seen:
                raise ValueError('alter after dot')
            if t in ALTERS or t == DOT:
                if t in ALTERS:
                    self.alter_seen = True
                else:
                    self.dot_seen = True
                return
            if t == TIE_START:
                self.mode = 'tiestart'
                return
            if t == TIE_STOP:
                self._close_event(True)
                self.mode = 'bound'
                return
            self._close_event(True)
            self.mode = self._bound(t)
        elif self.mode == 'tiestart':
            if t == TIE_STOP:
                self._close_event(True)
                self.mode = 'bound'
                return
            self._close_event(True)
            self.mode = self._bound(t)
        elif self.mode == 'rest':
            if t not in DURATIONS:
                raise ValueError('bad rest duration %r' % t)
            self.mode = 'rest-tail'
        elif self.mode == 'rest-tail':
            if t == DOT:
                return
            self._close_event(False)
            self.mode = self._bound(t)
        else:
            raise ValueError('bad mode')

    def _close_event(self, placed):
        self.seg_last[self.seg] = placed

    def cycle_forbidden(self, max_repeats=12):
        """Token STRING that would extend a tight cycle past ``max_repeats``.

        Returns the single forbidden continuation token, or None. Only
        exact adjacent repeats of a short period (<= 8 tokens, >=
        ``max_repeats`` back-to-back repeats) count — musical repeats
        separated by other material, and bounded ostinati (corpus max
        10 adjacent repeats), never trigger. Suspended while the header
        is open (headers legitimately cycle clef/key/time per staff).
        """
        if self.header_open:
            return None
        r = self.recent
        n = len(r)
        for p in range(1, 9):
            if n < max_repeats * p:
                continue
            base = r[n - p:]
            ok = True
            for k in range(1, max_repeats):
                if r[n - (k + 1) * p:n - k * p] != base:
                    ok = False
                    break
            if ok:
                return base[0]
        return None

    def allowed(self):
        """Allowed next token ids + EOS legality for the current state."""
        if self.broken:
            return _fail_open()
        allow = set()

        def add_boundary(placed=None):
            allow.add(_T[BAR])
            allow.update(_T[t] for t in VOICES)
            allow.update(_T[t] for t in TUPLET_STARTS)
            allow.update(_T[t] for t in DURATIONS)
            allow.add(_T[REST])
            allow.add(_T[BAR_REST])
            if self.depth[self.seg] > 0:
                allow.add(_T[TUPLET_STOP])
            if placed if placed is not None else self.seg_last[self.seg]:
                allow.add(_T[CHORD])
            if self.header_open:
                allow.update(_T[t] for t in CLEFS | KEYS | TIMES)

        if self.mode == 'bound':
            add_boundary()
            return allow, True
        if self.mode == 'chord':
            allow.update(_T[t] for t in DURATIONS)
            return allow, False
        if self.mode == 'dur':
            allow.update(_T[t] for t in STEPS)
            return allow, False
        if self.mode == 'step':
            allow.update(_T[t] for t in OCTAVES)
            return allow, False
        if self.mode == 'pitch-tail':
            # decode.rs consumes a single optional alter BEFORE the dot
            # loop; a second alter, or an alter after dots, never parses.
            if not (self.strict
                    and (self.alter_seen or self.dot_seen)):
                allow.update(_T[t] for t in ALTERS)
            allow.add(_T[DOT])
            allow.add(_T[TIE_START])
            allow.add(_T[TIE_STOP])
            add_boundary(placed=True)
            return allow, True
        if self.mode == 'tiestart':
            allow.add(_T[TIE_STOP])
            add_boundary(placed=True)
            return allow, True
        if self.mode == 'rest':
            allow.update(_T[t] for t in DURATIONS)
            return allow, False
        if self.mode == 'rest-tail':
            allow.add(_T[DOT])
            add_boundary()
            return allow, True
        return _fail_open()


class _State:
    """Boundary state mirroring decode.rs cursors (positions only).

    Span depths are per segment (mirrors to_bekern's per-key stacks;
    within a measure segment <-> (staff, voice) is bijective, and spans
    never cross `bar` by encoder construction). Pending starts queue
    and drain into the next event.
    """

    def __init__(self):
        self.header_open = True
        self.seg_last = [False]
        self.seg = 0
        self.depth = [0]
        self.pending = 0

    def _grow(self, n):
        while len(self.seg_last) < n:
            self.seg_last.append(False)
            self.depth.append(0)

    def _drain(self):
        self.depth[self.seg] += self.pending
        self.pending = 0

    def bound(self, t):
        """Process one boundary token; return the next intra-note mode.

        Modes: 'bound' (event-boundary), 'chord', 'dur' (after pitched
        duration, expects step), 'rest' (after `rest`, expects duration).
        """
        if t in CLEFS or t in KEYS or t in TIMES:
            if not self.header_open:
                raise ValueError('header token in body: %r' % t)
            return 'bound'
        self.header_open = False
        if t == BAR:
            self.seg_last = [False]
            self.seg = 0
            self.depth = [0]
            # Pending starts survive the bar (decode keeps them; the
            # encoder emits them adjacent to their member event).
            return 'bound'
        if t in VOICES:
            n = int(t.split('-')[1])
            if n == 0:
                raise ValueError('bad voice token %r' % t)
            self._grow(n)
            self.seg = n - 1
            return 'bound'
        if t in TUPLET_STARTS:
            self.pending += 1
            return 'bound'
        if t == TUPLET_STOP:
            if self.depth[self.seg] <= 0:
                raise ValueError('unmatched tuplet-stop')
            self.depth[self.seg] -= 1
            return 'bound'
        if t == CHORD:
            if not self.seg_last[self.seg]:
                raise ValueError('dangling chord marker')
            return 'chord'
        if t in DURATIONS or t == REST or t == BAR_REST:
            self._drain()
            if t in DURATIONS:
                return 'dur'
            if t == REST:
                return 'rest'
            self.seg_last[self.seg] = False
            return 'bound'
        raise ValueError('unexpected token %r' % t)

    def close_event(self, placed):
        """A complete note/rest event ends; placed=True for pitched."""
        self.seg_last[self.seg] = placed


def _walk(tokens):
    """Run the prefix; return (mode, state). Raises ValueError if invalid."""
    st = _State()
    mode = 'bound'
    for t in tokens:
        if mode == 'bound':
            mode = st.bound(t)
        elif mode == 'chord':
            if t not in DURATIONS:
                raise ValueError('chord on non-duration %r' % t)
            st._drain()
            mode = 'dur'
        elif mode == 'dur':
            if t not in STEPS:
                raise ValueError('bad step token %r' % t)
            mode = 'step'
        elif mode == 'step':
            if t not in OCTAVES:
                raise ValueError('bad octave token %r' % t)
            mode = 'pitch-tail'
        elif mode == 'pitch-tail':
            if t in ALTERS or t == DOT:
                continue
            if t == TIE_START:
                mode = 'tiestart'
                continue
            if t == TIE_STOP:
                st.close_event(True)
                mode = 'bound'
                continue
            # Event-boundary token: close this note, dispatch it.
            st.close_event(True)
            mode = st.bound(t)
        elif mode == 'tiestart':
            if t == TIE_STOP:
                st.close_event(True)
                mode = 'bound'
                continue
            st.close_event(True)
            mode = st.bound(t)
        elif mode == 'rest':
            if t not in DURATIONS:
                raise ValueError('bad rest duration %r' % t)
            mode = 'rest-tail'
        elif mode == 'rest-tail':
            if t == DOT:
                continue
            st.close_event(False)
            mode = st.bound(t)
        else:
            raise ValueError('bad mode')
    return mode, st


def _fail_open():
    allow = {data.TOKEN_TO_ID[t] for t in [BAR, REST, BAR_REST]}
    allow.update(data.TOKEN_TO_ID[t] for t in VOICES)
    allow.update(data.TOKEN_TO_ID[t] for t in TUPLET_STARTS)
    allow.update(data.TOKEN_TO_ID[t] for t in DURATIONS)
    return allow, True


def _walk_prefix(prefix_ids, strict):
    """Shared walk: returns PrefixState or None on invalid prefix."""
    try:
        toks = data.decode(list(prefix_ids))
    except ValueError:
        return None
    st = PrefixState(strict=strict)
    try:
        for t in toks:
            st.step(t)
    except ValueError:
        return None
    return st


def allowed_next(prefix_ids):
    """Allowed next token ids + EOS legality for a generated prefix.

    ``prefix_ids`` are VOCAB ids (no BOS/PAD/EOS). Fails open: an
    invalid prefix yields the broad boundary set + EOS so greedy never
    dead-ends on an internal tracking bug. Legacy validator set
    (byte-identical to the pre-incremental ``_walk`` behavior).
    """
    st = _walk_prefix(prefix_ids, False)
    if st is None:
        return _fail_open()
    return st.allowed()


def allowed_next_strict(prefix_ids):
    """Validator-predicate mask: legacy set + GT-safe tightened rules.

    Adds (all proven GT-safe over the 2523-page corpus): single-alter
    + alter-before-dots, sequential voice opening, no consecutive
    duplicate bar/voice markers. Fails open exactly like legacy.
    """
    st = _walk_prefix(prefix_ids, True)
    if st is None:
        return _fail_open()
    return st.allowed()

"""ekern (SMT GrandStaff dialect) -> our attribute-bekern converter.

Zero-shot gate bridge: SMT emits **ekern_1.0 spine text (cells separated by
tabs, chord tones by spaces, rows by newlines -- after the <b>/<t>/<s>
decode). Our toolchain (bekern-decode, bekern2musicxml, ser, strict-f1)
consumes attribute-bekern (MVD-DECODER-SPEC 7b: duration step octave
[alter] [dots] [ties], voice-N, chord, tuplet-start-A-N/stop, bar, ...).

Scope: common subset, skip-with-count otherwise (zero-shot hyps contain
junk; the bridge must not crash a page). Every skip is counted in the
returned stats dict. Raises UnsupportedPage only when nothing convertible
remains (no headers + no notes).

Conventions (matching to_bekern event order for CER fairness):
events sorted by (measure, onset, staff, voice, midi); headers per staff
in staff order (staves ranked top-down by clef: G < C < F, ties by spine).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

DUR_TOKEN = {'0': 'breve', '1': 'whole', '2': 'half', '4': 'quarter',
             '8': 'eighth', '16': '16th', '32': '32nd', '64': '64th'}

BEATS = {'breve': 8.0, 'whole': 4.0, 'half': 2.0, 'quarter': 1.0,
         'eighth': 0.5, '16th': 0.25, '32nd': 0.125, '64th': 0.0625}

STANDARD_DENS = [4, 8, 16, 32, 64]


class UnsupportedPage(Exception):
    pass


def tuplet_reading(d: int):
    """Map an ekern duration denominator to (written_dur_token, A, N).

    Standard durations are exact; triplet-family (and 5:4/7:4 rarities)
    reduce d/B to A/N with the largest standard base B below d.
    Returns (token, None, None) for standard durations, None when the
    denominator is not mappable.
    """
    s = str(d)
    if s in DUR_TOKEN:
        return DUR_TOKEN[s], None, None
    for b in sorted(STANDARD_DENS, reverse=True):
        if b >= d:
            continue
        import math
        g = math.gcd(d, b)
        a, n = d // g, b // g
        if 2 <= n < a <= 12:
            return DUR_TOKEN[str(b)], a, n
    return None


def kern_pitch_to_step_octave(pitch: str):
    """kern pitch run (e.g. 'GGG', 'cc', 'B') -> (STEP, octave).

    Lowercase = at/above middle C (c = C4); uppercase = below (C = C3);
    repeated letters extend by octaves.
    """
    if not pitch or pitch[0] not in 'ABCDEFGabcdefg':
        return None
    step = pitch[0].upper()
    lower = pitch[0].islower()
    n = 0
    for ch in pitch:
        if ch.upper() != step:
            return None
        n += 1
    if lower:
        octave = 4 + (n - 1)
    else:
        octave = 3 - (n - 1)
    if not (-1 <= octave <= 9):
        return None
    return step, octave


@dataclass
class Spine:
    staff: int  # staff index in clef-ranked top-down order (fixed at header)
    cursor: float = 0.0  # performed beats within current measure
    sub: int = 0  # sub-spine slot within staff (voice order)


@dataclass
class Converter:
    headers_done: bool = False
    clefs: list = field(default_factory=list)  # per spine: 'G-2' etc
    staff_of_spine: list = field(default_factory=list)
    key_fifths: int = 0
    beats: int = 4
    beat_type: int = 4
    spines: list = field(default_factory=list)  # list[Spine], dynamic
    measure: int = 0
    started: bool = False  # first note/rest emitted (leading bars skipped)
    out: list = field(default_factory=list)  # (measure, onset, staff, voice, midi, tokens)
    stats: dict = field(default_factory=dict)
    nvoices_per_staff: dict = field(default_factory=dict)
    last_onset: dict = field(default_factory=dict)
    last_midi: dict = field(default_factory=dict)  # (staff, sub) -> onset of last root

    def count(self, key):
        self.stats[key] = self.stats.get(key, 0) + 1


def parse_key(tok: str):
    """*k[...] -> fifths. Flats 'b-...', sharps 'f#...'."""
    m = re.match(r'^\*k\[(.*)\]$', tok)
    if not m:
        return None
    inner = m.group(1)
    if inner == '':
        return 0
    flats = inner.count('-')
    sharps = inner.count('#')
    if flats and sharps:
        return None
    if flats:
        return -flats
    return sharps


def parse_time(tok: str):
    """*M2/4 -> (2, 4); *met(c)/(C) -> common/cut aliases."""
    if tok == '*met(c)':
        return (4, 4)
    if tok in ('*met(C)', '*met(C|)'):
        return (2, 2)
    m = re.match(r'^\*M(\d+)/(\d+)$', tok)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def parse_clef(tok: str):
    m = re.match(r'^\*clef([A-G])([1-5])$', tok)
    if not m:
        return None
    return '%s-%s' % (m.group(1), m.group(2))


CLEF_RANK = {'G': 0, 'C': 1, 'F': 2}


def parse_note_cell(tok: str):
    """Parse one ekern note/rest cell -> dict or None (structural).

    Grammar: dur [.]* pitch|r alter* [.] beams* ties? (see body)
    where '.' after duration (or after pitch) are augmentation dots,
    '-'/'#'/'n' after pitch are accidentals, L/J/K/k are beam marks
    (dropped), '[' ties start, ']' ties stop. Returns None for '.', '=..',
    '*-' etc. (handled by caller), and (None, reason) for unparseable.
    """
    if tok in ('.', ''):
        return {'kind': 'null'}
    if tok.startswith('='):
        return {'kind': 'bar'}
    if tok in ('*-', '*'):
        return {'kind': 'noop'}
    if tok in ('*^',):
        return {'kind': 'split'}
    if tok in ('*v',):
        return {'kind': 'join'}
    if tok.startswith('*'):
        return {'kind': 'header-ish'}
    m = re.match(r'^(\d+)', tok)
    if not m:
        return {'kind': 'unknown'}
    rest = tok[m.end():]
    dur_num = m.group(1)
    dots = 0
    while rest.startswith('.'):
        dots += 1
        rest = rest[1:]
    if rest.startswith('r'):
        pitch, rest2 = 'r', rest[1:]
        alter = 0
    else:
        pm = re.match(r'^([A-Ga-g]+)', rest)
        if not pm:
            return {'kind': 'unknown'}
        pitch, rest2 = pm.group(1), rest[pm.end():]
        alter = 0
        while rest2 and rest2[0] in '#-n':
            if rest2[0] == '#':
                alter += 1
            elif rest2[0] == '-':
                alter -= 1
            rest2 = rest2[1:]
    while rest2.startswith('.'):
        dots += 1
        rest2 = rest2[1:]
    tie_start = tie_stop = False
    beams = 0
    while rest2 and rest2[0] in 'LJKk[]':
        c = rest2[0]
        if c == '[':
            tie_start = True
        elif c == ']':
            tie_stop = True
        else:
            beams += 1
        rest2 = rest2[1:]
    if rest2 != '':
        return {'kind': 'unknown'}
    return {'kind': 'note' if pitch != 'r' else 'rest', 'dur': dur_num,
            'pitch': pitch, 'alter': alter, 'dots': dots,
            'tie_start': tie_start, 'tie_stop': tie_stop, 'beams': beams}


def convert_text(text: str):
    """Convert one system-level ekern string -> (bekern_tokens, stats).

    Input: SMT README-decoded text (newlines/tabs/spaces restored).
    The middle-dot separator (U+00B7) present in raw dataset text is
    stripped first, mirroring upstream prepare_data (the model vocab
    and outputs are dot-free); ASCII dots (augmentation) are kept.
    """
    cv = Converter()
    rows = text.replace('·', '').split('\n')
    # Pass 1: collect LEADING header rows for staff layout. Mid-stream
    # star rows (*^ splits, clef changes, ...) stay in data_rows for
    # pass 2 (structure handling / counted drops).
    data_rows = []
    header_rows = []
    in_header = True
    for r in rows:
        cells = r.split('\t')
        if in_header and cells and all(c == '' or c.startswith('*') or c == '**ekern_1.0' for c in cells):
            header_rows.append(cells)
        else:
            in_header = False
            data_rows.append(cells)
    # Initial spine count: the leading header width (authoritative), raised
    # to the modal data width when headers undercount (bare single-cell
    # '**ekern' headers). Never the max: one babbling model row with dozens
    # of cells must not mint dozens of staves (sq8438915-5-sys00: 206).
    from collections import Counter
    widths = Counter(len(c) for c in data_rows if c)
    mode_w = widths.most_common(1)[0][0] if widths else 0
    head_w = len(header_rows[0]) if header_rows else 0
    nsp = max(head_w, mode_w)
    clefs = []
    for i in range(nsp):
        clef = None
        for hr in header_rows:
            if i < len(hr) and hr[i].startswith('*clef') and clef is None:
                clef = parse_clef(hr[i])  # first wins; later = change (dropped)
        clefs.append(clef or 'G-2')
    # key/time: first occurrence wins (mid-stream changes dropped+counted).
    for hr in header_rows:
        for c in hr:
            if c.startswith('*k[') and cv.key_fifths == 0 and c != '*k[]':
                v = parse_key(c)
                if v is not None:
                    cv.key_fifths = v
            t = parse_time(c) if (c.startswith('*M') or c.startswith('*met')) else None
            if t is not None and (cv.beats, cv.beat_type) == (4, 4) and c not in ('*M4/4',):
                cv.beats, cv.beat_type = t
    # Staff order: clef rank, ties by spine index.
    order = sorted(range(nsp), key=lambda i: (CLEF_RANK.get(clefs[i][0], 9), i))
    staff_of_spine = [None] * nsp
    for staff, i in enumerate(order):
        staff_of_spine[i] = staff
    cv.clefs = clefs
    cv.staff_of_spine = staff_of_spine
    cv.spines = [Spine(staff=staff_of_spine[i]) for i in range(nsp)]
    # Emit headers per staff in staff order.
    key_tok = 'key+%d' % cv.key_fifths if cv.key_fifths >= 0 else 'key%d' % cv.key_fifths
    time_tok = 'time-%d-%d' % (cv.beats, cv.beat_type)
    by_staff = {}
    for i, cl in enumerate(clefs):
        by_staff.setdefault(staff_of_spine[i], cl)
    for staff in sorted(by_staff):
        cv.out.append((-1, -1, staff, -1, -1, ['clef-' + by_staff[staff], key_tok, time_tok]))
    # Pass 2: data rows. Collect raw events; voice segments and span
    # markers are assigned in sorted order by finalize() (mirroring
    # to_bekern: seg numbers are per-measure (staff, voice) appearance
    # order, markers on every voice run).
    for cells in data_rows:
        # Spine structure rows (*^ splits, *v joins, *- drops).
        kinds = [c.strip() for c in cells]
        if kinds and all(k in ('*', '*^', '*v', '*-', '') for k in kinds):
            apply_structure(cv, kinds)
            continue
        # Header-ish rows mid-stream (clef/key/time changes): drop + count.
        if cells and all(c == '' or c.startswith('*') or c == '**ekern_1.0' for c in cells):
            cv.count('midstream-header-row')
            for c in cells:
                t = parse_time(c) if (c.startswith('*M') or c.startswith('*met')) else None
                if t is not None and t != (cv.beats, cv.beat_type):
                    cv.count('midstream-time-change')
                if c.startswith('*k['):
                    v = parse_key(c)
                    if v is not None and v != cv.key_fifths:
                        cv.count('midstream-key-change')
            continue
        emit_row(cv, cells)
    toks = finalize(cv)
    if not any(e[0] >= 0 for e in cv.out):
        raise UnsupportedPage('no convertible note/rest events')
    return toks, cv.stats


def finalize(cv: Converter):
    """Sort events and assign voice segments + span markers.

    Order (like to_bekern): headers first, then (measure, onset, staff,
    sub, midi). seg numbers are per-measure (staff, sub) appearance
    order; voice-N marks every voice run. Tuplet spans are per (staff,
    sub) key: consecutive same-(A, N) members chunked into groups of A.
    Bars close all open spans (with per-key voice markers, like the
    reference encoder); the stream ends with one trailing bar.
    """
    events = sorted((e for e in cv.out if e[0] >= 0),
                    key=lambda e: (e[0], e[1], e[2], e[3], e[4]))
    headers = sorted((e for e in cv.out if e[0] < 0),
                     key=lambda e: (e[0], e[1], e[2], e[3], e[4]))
    toks = []
    for _m, _o, _s, _v, _md, tt in headers:
        toks.extend(tt)
    seg_of = {}
    prev_key = None
    spans = {}  # (staff, sub) -> [A, N, count]
    cur_measure = None

    def close_key(key, seg):
        if key in spans:
            toks.append('tuplet-stop')
            del spans[key]

    def close_all(seg_of):
        for key in sorted(spans):
            seg = seg_of.get(key)
            if seg is not None:
                toks.append('voice-%d' % seg)
            toks.append('tuplet-stop')
        spans.clear()

    for (m, _o, s, sub, _md, ev) in events:
        if cur_measure is None:
            cur_measure = m
        if m != cur_measure:
            close_all(seg_of)
            toks.append('bar')
            cur_measure = m
            seg_of = {}
            prev_key = None
        key = (s, sub)
        if key not in seg_of:
            seg_of[key] = len(seg_of) + 1
        seg = seg_of[key]
        span = ev['span']
        if prev_key != key:
            toks.append('voice-%d' % seg)
            prev_key = key
        if span is None:
            close_key(key, seg)
        else:
            A, N = span
            st = spans.get(key)
            if st is None or (st[0], st[1]) != (A, N):
                close_key(key, seg)
                toks.append('tuplet-start-%d-%d' % (A, N))
                spans[key] = [A, N, 1]
            elif st[2] >= A:
                close_key(key, seg)
                toks.append('tuplet-start-%d-%d' % (A, N))
                spans[key] = [A, N, 1]
                cv.count('tuplet-span-chunk')
            else:
                st[2] += 1
        toks.extend(ev['toks'])
    close_all(seg_of)
    if cv.started:
        if not toks or toks[-1] != 'bar':
            toks.append('bar')
    return toks


def apply_structure(cv: Converter, kinds):
    """Apply *^ (split) / *v (join) / *- (drop) spine structure row."""
    # Normalize length to current spine count (pad with '' = continue,
    # truncate extras).
    kinds = list(kinds) + [''] * max(0, len(cv.spines) - len(kinds))
    if len(kinds) > len(cv.spines):
        cv.count('extra-structure-cell')
        kinds = kinds[:len(cv.spines)]
    new_spines = []
    prev = None
    for sp, k in zip(cv.spines, kinds):
        if k == '*^':
            a = Spine(staff=sp.staff, cursor=sp.cursor, sub=sp.sub)
            b = Spine(staff=sp.staff, cursor=sp.cursor, sub=sp.sub + 1)
            new_spines += [a, b]
            prev = b
            cv.count('spine-split')
        elif k == '*v':
            cv.count('spine-join')
            if prev is not None and prev.staff == sp.staff:
                prev.cursor = max(prev.cursor, sp.cursor)
            else:
                new_spines.append(sp)
                prev = sp
            # else: merged into prev (dropped)
        elif k == '*-':
            cv.count('spine-drop')
            continue
        else:  # '*', '' -> continue
            # renumber sub within staff later at emit; keep object
            new_spines.append(sp)
            prev = sp
    cv.spines = new_spines
    # Renumber sub slots per staff in order.
    seen = {}
    for sp in cv.spines:
        sp.sub = seen.get(sp.staff, 0)
        seen[sp.staff] = sp.sub + 1


def end_measure(cv: Converter):
    if cv.started:
        cv.measure += 1
    for sp in cv.spines:
        sp.cursor = 0.0


def emit_row(cv: Converter, cells):
    # Pad/truncate cells to spine count.
    cells = list(cells) + [''] * (len(cv.spines) - len(cells))
    if len(cells) > len(cv.spines):
        cv.count('extra-cell')
        cells = cells[:len(cv.spines)]
    # Barline-only row? Bars are re-emitted by finalize() from measure
    # transitions; here we only advance the measure and reset cursors.
    if all(c.strip() == '' or c.strip().startswith('=') or c.strip() in ('.', '*-') for c in cells):
        if any(c.strip().startswith('=') for c in cells):
            cv.count('barline')
            end_measure(cv)
        return
    # Group events per staff for voice assignment.
    # Iterate cells in spine order; voice = sub index within staff.
    for idx, (sp, cell) in enumerate(zip(cv.spines, cells)):
        cell = cell.strip()
        if cell == '' or cell == '.':
            continue
        if cell.startswith('='):
            continue
        if cell.startswith('*'):
            cv.count('midstream-star-cell')
            continue
        subtoks = cell.split(' ')
        root_ok = False
        root_kind = None
        first = True
        for st in subtoks:
            p = parse_note_cell(st)
            if p.get('kind') in ('null', 'noop'):
                continue
            if p.get('kind') == 'bar':
                continue
            if p.get('kind') in ('split', 'join'):
                cv.count('inline-structure-mark')
                continue
            if p.get('kind') in ('unknown', 'header-ish'):
                cv.count('unmapped-token')
                if first:
                    cv.count('chord-root-unmapped')
                continue
            # A chord tone is only marked when its root was emitted;
            # otherwise it stands as its own note (same onset: parse
            # merges simultaneous same-voice notes into a chord).
            is_chord = (not first and root_ok
                         and not (root_kind == 'rest' and p['kind'] == 'note'))
            emitted = emit_note(cv, sp, p, chord=is_chord)
            if first:
                root_ok = emitted
                root_kind = p['kind'] if emitted else None
            first = False


def emit_note(cv: Converter, sp: Spine, p: dict, chord: bool):
    reading = tuplet_reading(int(p['dur']))
    if reading is None:
        cv.count('unsupported-duration')
        return False
    tok, A, N = reading
    span = (A, N) if A is not None else None
    key = (sp.staff, sp.sub)
    if chord:
        # Chord tones share the root's onset (cursor already advanced).
        if key not in cv.last_onset:
            cv.count('chord-without-root')
            return False
        onset = cv.last_onset[key]
        sort_midi = cv.last_midi[key]
    else:
        onset = sp.cursor
        sort_midi = None
    if p['kind'] == 'rest':
        if chord:
            cv.count('chord-on-rest')
            return False
        ev = ['rest', tok] + ['dot'] * p['dots']
        midi = 10**9 - 1
        sp.cursor += BEATS[tok] * (N / A if A else 1.0)
    else:
        so = kern_pitch_to_step_octave(p['pitch'])
        if so is None:
            cv.count('bad-pitch')
            return False
        step, octave = so
        if abs(p['alter']) > 2:
            cv.count('alter-out-of-range')
            return False
        alter_tok = {0: [], 1: ['a1'], 2: ['a2'], -1: ['a-1'], -2: ['a-2']}[p['alter']]
        ev = [tok, step, str(octave)] + alter_tok + ['dot'] * p['dots']
        if p['tie_start']:
            ev.append('tie-start')
        if p['tie_stop']:
            ev.append('tie-stop')
        from_midi = (octave + 1) * 12 + {'C': 0, 'D': 2, 'E': 4, 'F': 5,
                                         'G': 7, 'A': 9, 'B': 11}[step] + p['alter']
        midi = from_midi
        if not chord:
            sp.cursor += BEATS[tok] * (N / A if A else 1.0)
    if not chord:
        cv.last_onset[key] = onset
        cv.last_midi[key] = midi
    if p.get('beams'):
        cv.count('beam-mark-dropped')
    if chord:
        ev = ['chord'] + ev
    cv.started = True
    cv.out.append((cv.measure, onset, sp.staff, sp.sub,
                   sort_midi if sort_midi is not None else midi,
                   {'toks': ev, 'span': span, 'chord': chord}))


    return True

def assemble_page(crop_texts):
    """Concatenate per-crop ekern texts -> page bekern tokens.

    First crop keeps headers; later crops drop header/structure rows
    (clef/key/time/**ekern) and continue the measure sequence.
    """
    toks, stats, n = [], {}, 0
    for i, text in enumerate(crop_texts):
        try:
            t, s = convert_text(text)
        except UnsupportedPage:
            stats["crops-skipped-unconvertible"] = stats.get("crops-skipped-unconvertible", 0) + 1
            n += 1
            continue
        for k, v in s.items():
            stats[k] = stats.get(k, 0) + v
        # Strip leading header triplets of later crops: headers sort
        # first (key -1); drop them by value instead: re-emit without
        # clef-/key/time tokens that open the stream.
        if i > 0:
            j = 0
            while j < len(t) and (t[j].startswith('clef-') or t[j].startswith('key')
                                 or t[j].startswith('time-')):
                j += 1
            t = t[j:]
            stats['later-crop-headers-stripped'] = stats.get('later-crop-headers-stripped', 0) + j
        toks.extend(t)
        n += 1
    stats['crops-assembled'] = n
    return toks, stats

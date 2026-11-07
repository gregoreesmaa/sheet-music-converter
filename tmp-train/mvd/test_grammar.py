"""Self-contained checks for tmp-train/mvd/grammar.py.

No torch, no GPU: pure prefix-mask logic plus a ground-truth
round-trip (every prefix of real bekern files must admit its actual
continuation — the mask never blocks valid GT). Run with the
repo-root .venv python:

    .venv/Scripts/python.exe tmp-train/mvd/test_grammar.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
import grammar  # noqa: E402

_T = data.TOKEN_TO_ID


def ids(*toks):
    return {_T[t] for t in toks}


def test_empty_prefix():
    allow, eos_ok = grammar.allowed_next([])
    assert _T['quarter'] in allow, 'durations must open a stream'
    assert _T['rest'] in allow and _T['bar-rest'] in allow
    assert _T['bar'] in allow and _T['voice-1'] in allow
    assert _T['clef-G-2'] in allow, 'headers legal first'
    assert _T['A'] not in allow, 'bare step must not open a stream'
    assert _T['4'] not in allow, 'bare octave must not open a stream'
    assert _T['tuplet-stop'] not in allow, 'stop with no span blocked'
    assert _T['chord'] not in allow, 'chord with no onset blocked'
    assert eos_ok, 'empty page decodes (0 notes)'
    print('PASS empty prefix')


def test_note_skeleton():
    q = [_T['quarter']]
    allow, eos_ok = grammar.allowed_next(q)
    assert allow == ids('A', 'B', 'C', 'D', 'E', 'F', 'G'), allow
    assert not eos_ok
    allow, eos_ok = grammar.allowed_next(q + [_T['C']])
    assert allow == ids('0', '1', '2', '3', '4', '5', '6', '7', '8'), allow
    assert not eos_ok
    allow, eos_ok = grammar.allowed_next(q + [_T['C'], _T['4']])
    assert _T['a1'] in allow and _T['dot'] in allow
    assert _T['tie-start'] in allow and _T['tie-stop'] in allow
    assert _T['quarter'] in allow, 'next note may follow unadorned'
    assert _T['A'] not in allow and _T['4'] not in allow
    assert eos_ok, 'a complete note may end the page'
    print('PASS note skeleton quarter/C/4')


def test_tie_chain():
    pre = [_T['quarter'], _T['C'], _T['4'], _T['tie-start']]
    allow, eos_ok = grammar.allowed_next(pre)
    assert _T['tie-stop'] in allow
    assert _T['quarter'] in allow, 'stop-less tie-start still continues'
    assert _T['dot'] not in allow, 'no dots after tie-start'
    assert eos_ok
    allow, eos_ok = grammar.allowed_next(pre + [_T['tie-stop']])
    assert _T['A'] not in allow, 'new event only after tie-stop'
    assert _T['quarter'] in allow and eos_ok
    print('PASS tie chain')


def test_rest_shape():
    allow, eos_ok = grammar.allowed_next([_T['rest']])
    assert allow == ids('whole', 'half', 'quarter', 'eighth', '16th',
                        '32nd', '64th', 'breve'), allow
    assert not eos_ok
    allow, eos_ok = grammar.allowed_next([_T['rest'], _T['quarter']])
    assert _T['dot'] in allow and _T['bar'] in allow
    assert _T['tie-start'] not in allow, 'rests take no ties'
    assert _T['A'] not in allow
    assert eos_ok
    print('PASS rest shape')


def test_tuplet_gating():
    hdr = [_T['clef-G-2'], _T['key+0'], _T['time-4-4']]
    allow, _ = grammar.allowed_next(hdr)
    assert _T['tuplet-start-3-2'] in allow
    assert _T['tuplet-stop'] not in allow, 'no open span yet'
    pre = hdr + [_T['tuplet-start-3-2'], _T['quarter'], _T['C'], _T['4']]
    allow, _ = grammar.allowed_next(pre)
    assert _T['tuplet-stop'] in allow, 'span open after one event'
    assert _T['quarter'] in allow
    pre2 = pre + [_T['tuplet-stop']]
    allow, _ = grammar.allowed_next(pre2)
    assert _T['tuplet-stop'] not in allow, 'span closed again'
    print('PASS tuplet gating')


def test_chord_gating():
    assert _T['chord'] not in grammar.allowed_next([])[0]
    pre = [_T['quarter'], _T['C'], _T['4']]
    allow, _ = grammar.allowed_next(pre)
    assert _T['chord'] in allow, 'pitched onset enables chord'
    allow, eos_ok = grammar.allowed_next(pre + [_T['chord']])
    assert _T['rest'] not in allow, 'chord on rest must stay blocked'
    assert _T['quarter'] in allow
    assert not eos_ok, 'dangling chord must not end the page'
    print('PASS chord gating')


def _gt_prefixes_ok(path):
    toks = data.load_bekern(path)
    ids_all = data.encode(toks)
    for k in range(len(ids_all)):
        allow, eos_ok = grammar.allowed_next(ids_all[:k])
        nxt = ids_all[k]
        assert nxt in allow, '%s prefix %d: %r blocked' % (
            Path(path).name, k, toks[k])
    allow, eos_ok = grammar.allowed_next(ids_all)
    assert eos_ok, '%s: EOS must be legal at end' % Path(path).name


def test_gt_round_trip():
    base = Path(__file__).resolve().parent / '..' / 'mvd-data'
    _gt_prefixes_ok(str(base / 'ds0151-6-bekern.txt'))  # shortest page
    _gt_prefixes_ok(str(base / 'ds0001-1-bekern.txt'))  # plain page
    _gt_prefixes_ok(str(base / 'ds0002-3-bekern.txt'))  # tuplets + ties
    _gt_prefixes_ok(str(base / 'ds0222-3-bekern.txt'))  # long page
    print('PASS GT round-trip (4 files, every prefix admits GT next)')


def _strict_prefixes_ok(path):
    toks = data.load_bekern(path)
    ids_all = data.encode(toks)
    st = grammar.PrefixState(strict=True)
    for k, tok in enumerate(toks):
        allow, _ = st.allowed()
        assert ids_all[k] in allow, '%s prefix %d: %r blocked (strict)' % (
            Path(path).name, k, tok)
        st.step(tok)
    allow, eos_ok = st.allowed()
    assert eos_ok, '%s: EOS must be legal at end (strict)' % Path(path).name


def test_strict_gt_round_trip():
    base = Path(__file__).resolve().parent / '..' / 'mvd-data'
    _strict_prefixes_ok(str(base / 'ds0151-6-bekern.txt'))
    _strict_prefixes_ok(str(base / 'ds0001-1-bekern.txt'))
    _strict_prefixes_ok(str(base / 'ds0002-3-bekern.txt'))
    _strict_prefixes_ok(str(base / 'ds0222-3-bekern.txt'))
    print('PASS strict GT round-trip (4 files, validator rules GT-safe)')


def test_strict_alter_rules():
    pre = data.encode('quarter C 4 a1'.split())
    allow_leg, _ = grammar.allowed_next(pre)
    allow_st, _ = grammar.allowed_next_strict(pre)
    assert _T['a-1'] in allow_leg, 'legacy keeps double-alter'
    assert _T['a-1'] not in allow_st, 'strict blocks second alter'
    assert _T['dot'] in allow_st and _T['quarter'] in allow_st
    pre2 = data.encode('quarter C 4 dot'.split())
    allow_st2, _ = grammar.allowed_next_strict(pre2)
    assert _T['a1'] not in allow_st2, 'strict blocks alter after dot'
    allow_leg2, _ = grammar.allowed_next(pre2)
    assert _T['a1'] in allow_leg2, 'legacy keeps alter after dot'
    # Single alter still fine in strict.
    allow1, _ = grammar.allowed_next_strict(data.encode('quarter C 4'.split()))
    assert _T['a1'] in allow1
    print('PASS strict alter rules (single + pre-dot only)')


def test_strict_voice_rules():
    # Non-sequential open rejected at step time (fails open at the
    # allowed_next level, so test the state directly).
    st = grammar.PrefixState(strict=True)
    for t in ['clef-G-2', 'key+0', 'time-4-4', 'quarter', 'C', '4']:
        st.step(t)
    try:
        st.step('voice-3')
    except ValueError:
        pass
    else:
        raise AssertionError('strict must reject non-sequential voice-3')
    # Sequential open works: voice-1 then voice-2.
    st3 = grammar.PrefixState(strict=True)
    for t in ['clef-G-2', 'key+0', 'time-4-4', 'quarter', 'C', '4',
              'bar', 'voice-1', 'quarter', 'D', '4', 'voice-2']:
        st3.step(t)
    allow, _ = st3.allowed()
    assert _T['quarter'] in allow
    # Consecutive duplicate voice marker blocked in strict only.
    st4 = grammar.PrefixState(strict=True)
    for t in ['clef-G-2', 'key+0', 'time-4-4', 'quarter', 'C', '4',
              'bar', 'voice-1', 'voice-1']:
        try:
            st4.step(t)
        except ValueError:
            assert t == 'voice-1'
            break
    else:
        raise AssertionError('strict must reject duplicate voice-1')
    st5 = grammar.PrefixState(strict=False)
    for t in ['clef-G-2', 'key+0', 'time-4-4', 'quarter', 'C', '4',
              'bar', 'voice-1', 'voice-1']:
        st5.step(t)  # legacy allows
    # Consecutive duplicate bar blocked in strict only.
    st6 = grammar.PrefixState(strict=True)
    st6.step('bar')
    try:
        st6.step('bar')
    except ValueError:
        pass
    else:
        raise AssertionError('strict must reject duplicate bar')
    print('PASS strict voice rules (sequential, no dup markers)')


def test_loop_caps():
    st = grammar.PrefixState()
    for t in ['clef-G-2', 'key+0', 'time-4-4', 'bar']:
        st.step(t)
    assert st.cycle_forbidden() is None, 'no cycle in header/short prefix'
    cyc = ['quarter', 'G', '4'] * 12
    for t in cyc:
        st.step(t)
    assert st.cycle_forbidden() == 'quarter', st.cycle_forbidden()
    # Unigram run tracking.
    st2 = grammar.PrefixState()
    for t in ['quarter', 'C', '4', 'dot', 'dot']:
        st2.step(t)
    assert (st2.run_tok, st2.run_len) == ('dot', 2), (st2.run_tok,
                                                     st2.run_len)
    print('PASS loop caps (cycle continuation + run tracking)')


if __name__ == '__main__':
    test_empty_prefix()
    test_note_skeleton()
    test_tie_chain()
    test_rest_shape()
    test_tuplet_gating()
    test_chord_gating()
    test_gt_round_trip()
    test_strict_gt_round_trip()
    test_strict_alter_rules()
    test_strict_voice_rules()
    test_loop_caps()
    print('ALL GRAMMAR TESTS PASSED')

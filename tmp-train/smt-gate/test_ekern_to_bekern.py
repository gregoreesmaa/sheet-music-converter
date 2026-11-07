"""Unit tests for ekern_to_bekern (run: .venv/Scripts/python.exe this file)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekern_to_bekern import (convert_text, assemble_page, parse_note_cell,
                             tuplet_reading, kern_pitch_to_step_octave,
                             parse_key, parse_time, parse_clef, UnsupportedPage)

PASS = 0
def check(name, cond, extra=''):
    global PASS
    assert cond, 'FAIL %s %s' % (name, extra)
    PASS += 1
    print('ok -', name)

# durations / tuplets
check('std dur', tuplet_reading(4) == ('quarter', None, None))
check('tri8', tuplet_reading(12) == ('eighth', 3, 2))
check('tri16', tuplet_reading(24) == ('16th', 3, 2))
check('triquarter', tuplet_reading(6) == ('quarter', 3, 2))
check('quint16', tuplet_reading(20) == ('16th', 5, 4))
check('sept', tuplet_reading(28) == ('16th', 7, 4))
check('sept-quarter', tuplet_reading(7) == ('quarter', 7, 4))
check('bad dur', tuplet_reading(3) is None)
# pitches
check('c4', kern_pitch_to_step_octave('c') == ('C', 4))
check('C3', kern_pitch_to_step_octave('C') == ('C', 3))
check('cc5', kern_pitch_to_step_octave('cc') == ('C', 5))
check('GGG1', kern_pitch_to_step_octave('GGG') == ('G', 1))
check('BB2', kern_pitch_to_step_octave('BB') == ('B', 2))
check('bad pitch', kern_pitch_to_step_octave('r') is None)
# key/time/clef
check('key2b', parse_key('*k[b-e-]') == -2)
check('key0', parse_key('*k[]') == 0)
check('key3s', parse_key('*k[f#c#g#]') == 3)
check('time', parse_time('*M3/8') == (3, 8))
check('common', parse_time('*met(c)') == (4, 4))
check('cut', parse_time('*met(C)') == (2, 2))
check('clef', parse_clef('*clefG2') == 'G-2')
# note cells
n = parse_note_cell('4GGG')
check('cell note', n['kind'] == 'note' and n['dur'] == '4' and n['pitch'] == 'GGG')
n = parse_note_cell('16ddLL')
check('cell beam', n['kind'] == 'note' and n['beams'] == 2)
n = parse_note_cell('4G[')
check('cell tie-start', n['tie_start'] and not n['tie_stop'])
n = parse_note_cell('2.BB]')
check('cell tie-stop', n['tie_stop'] and n['dur'] == '2' and n['dots'] == 1)
n = parse_note_cell('8r')
check('cell rest', n['kind'] == 'rest')
n = parse_note_cell('4.r')
check('cell dotted rest', n['kind'] == 'rest' and n['dots'] == 1)
check('bar', parse_note_cell('=')['kind'] == 'bar')
check('null', parse_note_cell('.')['kind'] == 'null')
check('junk', parse_note_cell('xyz')['kind'] == 'unknown')

# full system: bass+treble, chord, tie, dots, barlines
SYS = ('**ekern_1.0\t**ekern_1.0\n'
       '*clefF4\t*clefG2\n'
       '*k[]\t*k[]\n'
       '*M4/4\t*M4/4\n'
       '=-\t=-\n'
       '4GGG 4GG\t4g\n'
       '4G[\t8r\n'
       '.\t8gJJ\n'
       '4G]\t4a\n'
       '=\t=')
toks, stats = convert_text(SYS)
s = ' '.join(toks)
check('headers', toks[:6] == ['clef-G-2', 'key+0', 'time-4-4', 'clef-F-4', 'key+0', 'time-4-4'], s[:120])
exp = ('clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 '
       'voice-1 quarter G 4 '
       'voice-2 quarter G 1 chord quarter G 2 '
       'voice-1 rest eighth '
       'voice-2 quarter G 3 tie-start '
       'voice-1 eighth G 4 quarter A 4 '
       'voice-2 quarter G 3 tie-stop bar')
check('exact stream', s == exp, s)
print('   stats:', stats)

# tuplet grouping: six triplet-8ths -> two (3,2) spans
TUP = ('**ekern_1.0\n*clefG2\n*k[]\n*M4/4\n=-\n'
       '12a\n12b\n12cc\n12d\n12e\n12f\n=\n')
toks, stats = convert_text(TUP)
check('tuplet spans', toks.count('tuplet-start-3-2') == 2 and toks.count('tuplet-stop') == 2,
      ' '.join(toks))

# split/join voices
SP = ('**ekern_1.0\t**ekern_1.0\n*clefG2\t*clefG2\n*k[]\t*k[]\n*M4/4\t*M4/4\n=-\t=-\n'
      '4c\t4e\n*\t*^\n4d\t4f 4g\n*\t*v\t*v\n4c\t4e\n=\t=')
toks, stats = convert_text(SP)
check('split voices', 'voice-2' in toks, ' '.join(toks)[:200])
check('split counted', stats.get('spine-split', 0) == 1, stats)

# junk never crashes; empty music raises
toks, stats = convert_text('**ekern_1.0\n*clefG2\n*k[]\n*M4/4\n=-\n4c xyz\n=\n')
check('junk skipped', stats.get('unmapped-token', 0) == 1, stats)
# middle-dot dialect (raw dataset text) parses identically
toks, stats = convert_text('**ekern_1.0\n*clefG2\n*k[]\n*M4/4\n=-\n4·c xyz\n=\n')
check('middot stripped', stats.get('unmapped-token', 0) == 1 and 'quarter' in toks, ' '.join(toks))
try:
    convert_text('**ekern_1.0\n*clefG2\n*M4/4\n=-\n=\n')
    check('empty raises', False)
except UnsupportedPage:
    check('empty raises', True)

# page assembly strips later headers
page, stats = assemble_page([SYS, SYS])
check('assemble headers once', page.count('clef-F-4') == 1 and page.count('clef-G-2') == 1, len(page))
print('PASS count:', PASS)

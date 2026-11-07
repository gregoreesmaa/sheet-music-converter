"""Probe ties, barlines, grace, dots, Jk context."""
import re
from collections import Counter
from datasets import load_dataset
ds = load_dataset('antoniorv6/grandstaff', split='train[:2000]')
rows = []
for s in ds:
    rows.extend(s['transcription'].strip('\n ').split('\n'))
# barline shapes
bars = Counter()
for r in rows:
    for cell in r.split('\t'):
        for tok in cell.split(' '):
            if tok.startswith('='):
                bars[tok] += 1
print('--- barlines:', dict(bars))
# tie brackets: rows with [ or ]
print('--- rows with [ :')
n = 0
for r in rows:
    if '[' in r and not r.startswith('*') and n < 6:
        print(repr(r[:160])); n += 1
print('--- rows with Jk:')
n = 0
for r in rows:
    if 'Jk' in r and n < 6:
        print(repr(r[:200])); n += 1
# grace candidates
g = Counter()
for r in rows:
    for cell in r.split('\t'):
        for tok in cell.split(' '):
            if re.match(r'^[0-9]*q', tok) or tok.startswith('q'):
                g[tok] += 1
print('--- grace-ish:', dict(list(g.items())[:10]), 'total', sum(g.values()))
# dotted rests
d = Counter()
for r in rows:
    for cell in r.split('\t'):
        for tok in cell.split(' '):
            if 'r' in tok and '.' in tok:
                d[tok] += 1
print('--- dotted rests:', dict(list(d.items())[:10]))
# beam L/J runs: full row example with beams
print('--- beamed run example:')
for r in rows:
    if 'LL' in r and not r.startswith('*') and '\t' in r:
        print(repr(r[:220])); break
# clef/key/time change mid-stream?
mid = Counter()
for r in rows:
    if r.startswith('*') and not r.startswith('**') and not r.startswith('*clef') and not r.startswith('*k[') and not r.startswith('*M') and not r.startswith('*met') and not r.startswith('*^') and not r.startswith('*v') and not r.startswith('*-') and r.strip() != '*':
        mid[r[:80]] += 1
print('--- other star rows:', dict(list(mid.items())[:12]))

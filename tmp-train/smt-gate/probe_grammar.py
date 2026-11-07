"""Probe ekern grammar details from GrandStaff train rows."""
import re
from collections import Counter
from datasets import load_dataset
ds = load_dataset('antoniorv6/grandstaff', split='train[:2000]')
rows = []
for s in ds:
    t = s['transcription'].strip('\n ')
    rows.extend(t.split('\n'))

print('rows:', len(rows))
# 1. tokens containing 'k'
k = Counter()
for r in rows:
    for cell in r.split('\t'):
        for tok in cell.split(' '):
            if 'k' in tok and not tok.startswith('*'):
                k[tok] += 1
print('--- k-tokens:', len(k))
for t, c in k.most_common(15):
    print(repr(t), c)
# 2. star tokens catalog
star = Counter()
for r in rows:
    for cell in r.split('\t'):
        for tok in cell.split(' '):
            if tok.startswith('*') or tok in ('*-',):
                star[tok] += 1
print('--- star tokens:')
for t, c in star.most_common(40):
    print(repr(t), c)
# 3. spine counts
sp = Counter()
for r in rows:
    if r.startswith('*') or r.startswith('=') or set(r.strip()) <= set('-. \t='):
        continue
    sp[r.count('\t') + 1] += 1
print('--- data-row spine counts:', dict(sp))
# 4. rows with 12/24/6/20 durations
tup = Counter()
for r in rows:
    for cell in r.split('\t'):
        for tok in cell.split(' '):
            m = re.match(r"^(\d+)", tok)
            if m and m.group(1) not in ('1','2','4','8','16','32','64'):
                tup[m.group(1)] += 1
print('--- odd durations:', dict(tup))

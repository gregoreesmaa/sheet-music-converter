import re
from collections import Counter
from datasets import load_dataset
ds = load_dataset('antoniorv6/grandstaff', split='train[:400]')
tok = Counter()
for s in ds:
    t = s['transcription'].strip('\n ')
    t = t.replace(' ', ' <s> ').replace('\t', ' <t> ').replace('\n', ' <b> ')
    tok.update(t.split(' '))
print('distinct tokens:', len(tok))
# shape classes
shapes = Counter()
for t, c in tok.items():
    s = re.sub(r'[A-Ga-g]', 'P', t)
    s = re.sub(r'[0-9]', 'N', s)
    shapes[(s, c)] = True
agg = Counter()
for (s, c) in shapes:
    agg[s] += c
for s, c in agg.most_common(80):
    print(repr(s), c)

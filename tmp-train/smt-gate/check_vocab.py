import json, glob
from datasets import load_dataset
cfg = glob.glob('C:/Users/grego/.cache/huggingface/hub/models--antoniorv6--smt-grandstaff/snapshots/*/config.json')[0]
c = json.load(open(cfg))
vocab = set(c['i2w'].values())
print('vocab size:', len(vocab))
ds = load_dataset('antoniorv6/grandstaff', split='train[:2]')
toks = set()
for s in ds:
    t = s['transcription'].strip('\n ')
    t = t.replace(' ', ' <s> ').replace('\t', ' <t> ').replace('\n', ' <b> ')
    toks.update(t.split(' '))
print('sample tokens:', sorted(toks)[:30])
missing = [x for x in sorted(toks) if x.replace('\u00b7', '') not in vocab and x not in vocab]
print('n sample tokens:', len(toks), 'missing from vocab:', len(missing))
print('missing examples:', missing[:20])
# try: stripped of middle dot
missing2 = [x for x in sorted(toks) if x.replace('\u00b7', '') not in vocab]
print('still missing after dot-strip:', len(missing2), missing2[:20])

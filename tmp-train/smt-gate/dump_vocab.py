import json, glob
cfg = glob.glob('C:/Users/grego/.cache/huggingface/hub/models--antoniorv6--smt-grandstaff/snapshots/*/config.json')[0]
c = json.load(open(cfg))
i2w = c['i2w']
print('n tokens:', len(i2w))
vals = list(i2w.values())
specials = [v for v in vals if v.startswith('<')]
print('specials:', specials)
bekern_like = [v for v in vals if v in ('quarter', 'eighth', 'half', 'whole', 'bar', 'rest', 'dot', 'clef-G-2', 'voice-1', 'chord', 'tie-start', 'tie-stop', 'tuplet-start-3-2', 'tuplet-stop', 'bar-rest')]
print('bekern hits:', bekern_like)
print('first 40:', vals[:40])

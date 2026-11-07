import json, os, glob
for f in sorted(glob.glob('tmp-train/smt-gate/layout-clean/*_layout.json')):
    page = os.path.basename(f).replace('_layout.json', '')
    d4 = json.load(open(f))['systems']
    g10path = 'tmp-train/smt-gate/layout-clean-g10/' + page + '_layout.json'
    d10 = json.load(open(g10path))['systems']
    n4 = [(len(s['staves']), s['bbox'][1], s['bbox'][3]) for s in d4]
    n10 = [(len(s['staves']), s['bbox'][1], s['bbox'][3]) for s in d10]
    print(page + ': gap4=' + str(len(d4)) + ' ' + str(n4))
    print(page + ': gap10=' + str(len(d10)) + ' ' + str(n10))

import json, os, glob
for f in sorted(glob.glob('tmp-train/smt-gate/layout-clean/*_layout.json')):
    page = os.path.basename(f).replace('_layout.json', '')
    d = json.load(open(f))
    nsys = len(d['systems'])
    ncomplete = sum(1 for s in d['systems'] for st in s['staves'] if st.get('complete'))
    confs = [st.get('confidence', 0) for s in d['systems'] for st in s['staves']]
    maxc = max(confs) if confs else 0
    nstaves = sum(len(s['staves']) for s in d['systems'])
    print('%s: systems=%d staves=%d complete=%d maxconf=%.2f h=%d' % (page, nsys, nstaves, ncomplete, maxc, d['height']))

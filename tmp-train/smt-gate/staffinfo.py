import json
d = json.load(open('tmp-train/smt-gate/layout-clean/ds0198-2_layout.json'))
for s in d['systems']:
    info = [(st['id'], round(st.get('confidence', -1), 3), st.get('complete'), len(st.get('lines', []))) for st in s['staves']]
    print('sys', s['id'], s['bbox'], 'staves:', info)

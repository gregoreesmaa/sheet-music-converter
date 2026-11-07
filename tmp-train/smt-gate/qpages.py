import re, json
for score in ['sq7070319', 'sq7070781', 'sq8438915']:
    x = open('data-gen/score-corpus/gate20/ground-truth/%s.musicxml' % score, encoding='utf-8').read()
    n = len(re.findall(r'new-page="yes"', x))
    print(score, 'print-breaks:', n)
for f in ['sq7070319', 'sq7070781', 'sq8438915', 'ds0091', 'ds0324', 'ds0364', 'ds0366', 'ds0382']:
    j = json.load(open('data-gen/score-corpus/gate20/ground-truth/%s.json' % f))
    print(f, 'render-json keys:', list(j.keys())[:10])

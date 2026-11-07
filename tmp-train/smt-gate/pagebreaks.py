import re
for score in ['ds0198', 'ds0091', 'ds0324', 'ds0364', 'ds0366', 'ds0367', 'ds0372', 'ds0382']:
    x = open('data-gen/score-corpus/gate20/ground-truth/%s.musicxml' % score, encoding='utf-8').read()
    n = len(re.findall(r'new-page="yes"', x))
    print(score, 'print-breaks:', n)

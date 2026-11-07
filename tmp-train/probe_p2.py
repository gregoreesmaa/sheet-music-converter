import collections
import json

gt = json.load(open(r'C:\Users\grego\AppData\Local\Temp\bk2\ref409.json\ds0409-p2.json'))
hyp = json.load(open(r'C:\Users\grego\AppData\Local\Temp\bk2\ds0409-2-hyp.json'))
BAR = 960


def notes(doc):
    out = []
    for part in doc['parts']:
        for n in part['notes']:
            if n.get('rest') or not n.get('pitch'):
                continue
            o = round(n['onset'] * 480)
            out.append((n['pitch'].replace('x', '##'), o % BAR, round(n['dur'] * 480)))
    return out


G, H = notes(gt), notes(hyp)
print('counts:', len(G), len(H))
cg, chh = collections.Counter(G), collections.Counter(H)
onlyG = sorted((cg - chh).items())
onlyH = sorted((chh - cg).items())
print('GT-only distinct:', len(onlyG), 'notes:', sum(v for _, v in onlyG))
print('hyp-extra distinct:', len(onlyH), 'notes:', sum(v for _, v in onlyH))
print('--- GT-only (first 30) ---')
for k, v in onlyG[:30]:
    print('  ', k, v)
print('--- hyp-extra (first 30) ---')
for k, v in onlyH[:30]:
    print('  ', k, v)

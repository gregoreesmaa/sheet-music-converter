import json

ref = json.load(open(r'C:\Users\grego\AppData\Local\Temp\bk2\ds0409-ref.json'))
hyp = json.load(open(r'C:\Users\grego\AppData\Local\Temp\bk2\ds0409-2-hyp.json'))


def notes(doc, base=0):
    out = []
    for part in doc['parts']:
        for n in part['notes']:
            if n.get('rest') or not n.get('pitch'):
                continue
            o = round(n['onset'] * 480) + base
            out.append((n['pitch'], o, round(n['dur'] * 480),
                        part.get('name'), n.get('voice')))
    return sorted(out)


# global measure 32 (1-indexed), 2/4: beats [62,64) = ticks [29760,30720)
lo, hi = 31 * 960, 32 * 960
R = [n for n in notes(ref) if lo <= n[1] < hi]
H = [n for n in notes(hyp, base=20 * 960) if lo <= n[1] < hi]
print('ref in m32:', len(R), 'hyp in m32:', len(H))
rs, hs = sorted((p, o % 960, d) for p, o, d, _, _ in R), \
    sorted((p, o % 960, d) for p, o, d, _, _ in H)
import collections
print('ref-only:', sorted((collections.Counter(rs) - collections.Counter(hs)).items()))
print('hyp-only:', sorted((collections.Counter(hs) - collections.Counter(rs)).items()))

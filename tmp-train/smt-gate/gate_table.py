"""Final gate aggregation: per-texture table + bridge rollup."""
import json, glob, os

STRATUM = {'ds0091-3': 'dense-chords', 'ds0091-5': 'dense-chords', 'ds0372-2': 'dense-chords',
           'ds0198-2': 'piano-song', 'ds0324-7': 'piano-song', 'ds0382-2': 'piano-song',
           'ds0364-3': 'sparse-song', 'ds0366-3': 'sparse-song', 'ds0367-2': 'sparse-song',
           'sq7070319-1': 'quartet', 'sq7070781-3': 'quartet', 'sq8438915-5': 'quartet'}
TEXT = {'ds0198-2', 'ds0364-3', 'ds0366-3', 'ds0367-2', 'ds0372-2', 'ds0382-2'}
Q = {tuple(r[:2]): r[2:] for r in json.load(open('tmp-train/smt-gate/page-hyp/quartet_metrics.json'))}

summary = json.load(open('tmp-train/smt-gate/page-hyp/summary.json'))
print('=== per-page rollup ===')
for e in summary:
    pid, dom, st, stats = e['page'], e['domain'], e['status'], e['stats']
    extra = ''
    if (pid, dom) in Q:
        cer = Q[(pid, dom)][0]
        extra = ' CER=%.4f %s GATE' % (cer, 'PASS' if cer < 0.30 else 'FAIL')
    print('%-12s %-8s %-10s %-24s sec=%-7s ntok=%-6s%s' % (
        pid, dom, STRATUM[pid], st, stats.get('seconds_page', '-'),
        stats.get('ntokens_page', '-'), extra))

print()
print('=== per-texture CER (quartet only measurable) ===')
for strat in ['quartet', 'dense-chords', 'piano-song', 'sparse-song']:
    members = [p for p, s in STRATUM.items() if s == strat]
    music = [p for p in members if p not in TEXT]
    print('%s: pages=%d music=%d text=%d' % (strat, len(members), len(music), len(members) - len(music)))
    for dom in ['clean', 'degraded']:
        vals = [Q[(p, dom)][0] for p in music if (p, dom) in Q]
        if vals:
            print('  %s: CER %s (n=%d)' % (dom, ' '.join('%.4f' % v for v in vals), len(vals)))
        else:
            print('  %s: n/a (no page-level refs: render/musicxml pagination mismatch + triplet-gap pages)' % dom)

print()
print('=== bridge rollup (bekern2musicxml over all page hyps) ===')
ok = fail = 0
for e in summary:
    if 'OK' in e['status']:
        ok += 1
    else:
        fail += 1
        print('non-OK:', e['page'], e['domain'], e['status'], e['stats'].get('bridge_error', e['stats'].get('error', ''))[:120])
print('bridge OK pages: %d, non-OK: %d' % (ok, fail))

print()
print('=== text-page hyp signature (rest fraction) ===')
for e in summary:
    if e['page'] in TEXT and 'hyp' not in e['status'].lower():
        pid, dom = e['page'], e['domain']
        suf = '' if dom == 'clean' else '-degraded'
        fp = 'tmp-train/smt-gate/page-hyp/%s%s-hyp-bekern.txt' % (pid, suf)
        if os.path.exists(fp):
            toks = open(fp).read().split()
            nr = sum(1 for t in toks if t == 'rest')
            print('%-12s %-8s ntok=%-5d rest_frac=%.2f' % (pid, dom, len(toks), nr / max(1, len(toks))))

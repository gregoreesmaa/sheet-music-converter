"""Assemble page-level hyp bekern from per-crop SMT outputs + score vs refs.

Usage: smt_score.py
Reads hyp-clean/*.json + hyp-degraded/*.json (+ manifests), writes
page-hyp/<id>[-degraded]-hyp-bekern.txt, page-hyp/<id>[-degraded]-stats.json,
then (quartet music pages only, where bekern CLI refs exist) runs the
frozen toolchain: bekern-decode -> ser + strict-f1, bekern2musicxml ->
validators. Prints a per-page table. No training; dev-probe only.
"""
import os, sys, json, glob, subprocess, re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekern_to_bekern import convert_text, assemble_page, UnsupportedPage

EXE = 'converter/assembly-serialize/target/release/assembly-serialize.exe'
EVAL = 'converter/eval-harness/target/release/eval-harness.exe'
QUARTET_DEV = ['sq7070319-1', 'sq7070781-3', 'sq8438915-5']
TEXT_PAGES = ['ds0198-2', 'ds0364-3', 'ds0366-3', 'ds0367-2', 'ds0372-2', 'ds0382-2']


def load_manifest(tag):
    return json.load(open('tmp-train/smt-gate/%s/manifest.json' % tag))


def crops_for(manifest, page_id):
    for p in manifest['pages']:
        if p['page_id'] == page_id:
            return [s['crop'] for s in p['systems']]
    raise KeyError(page_id)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-800:]


def main():
    os.makedirs('tmp-train/smt-gate/page-hyp', exist_ok=True)
    manifest_clean = load_manifest('crops-clean')
    manifest_deg = load_manifest('crops-degraded')
    pages = []
    for p in manifest_clean['pages']:
        pages.append((p['page_id'], 'clean'))
    for p in manifest_deg['pages']:
        base = p['page_id']
        if base.endswith('_degraded'):
            base = base[:-len('_degraded')]
        pages.append((base, 'degraded'))
    rows = []
    for pid, dom in pages:
        man = manifest_clean if dom == 'clean' else manifest_deg
        mid = pid if dom == 'clean' else pid + '_degraded'
        cropdir = 'crops-clean' if dom == 'clean' else 'crops-degraded'
        hypdir = 'hyp-clean' if dom == 'clean' else 'hyp-degraded'
        try:
            crops = crops_for(man, mid)
        except KeyError:
            rows.append((pid, dom, 'NO-CROPS', '', {}))
            continue
        texts, secs, ntoks, missing = [], 0.0, 0, []
        for c in crops:
            stem = os.path.splitext(c)[0]
            hp = 'tmp-train/smt-gate/%s/%s.json' % (hypdir, stem)
            if not os.path.exists(hp):
                missing.append(stem)
                continue
            h = json.load(open(hp))
            texts.append(h['text'])
            secs += h['seconds']
            ntoks += h['ntokens']
        if missing or not texts:
            rows.append((pid, dom, 'MISSING-HYP', '', {'missing': missing}))
            continue
        try:
            toks, stats = assemble_page(texts)
        except UnsupportedPage as e:
            rows.append((pid, dom, 'UNCONVERTIBLE', '', {'error': str(e)}))
            continue
        out = 'tmp-train/smt-gate/page-hyp/%s%s-hyp-bekern.txt' % (
            pid, '' if dom == 'clean' else '-degraded')
        open(out, 'w').write(' '.join(toks))
        stats = dict(stats)
        stats['seconds_page'] = round(secs, 1)
        stats['ntokens_page'] = ntoks
        stats['ncrops'] = len(crops)
        stats['kind'] = 'text-page' if pid in TEXT_PAGES else 'music-page'
        json.dump(stats, open(out.replace('-hyp-bekern.txt', '-stats.json'), 'w'), indent=1)
        # Bridge through the new command (all pages with hyps).
        bout = 'tmp-train/smt-gate/page-hyp/%s%s-bridge' % (
            pid, '' if dom == 'clean' else '-degraded')
        os.makedirs(bout, exist_ok=True)
        rc, msg = run([EXE, 'bekern2musicxml', '--input', out, '--out', bout,
                       '--stem', pid])
        bridge = 'OK' if rc == 0 else 'FAIL'
        if rc == 0:
            val = json.load(open(os.path.join(bout, 'validation.json')))
            errs = [i for i in val if i['severity'] == 'error']
            loss = json.load(open(os.path.join(bout, 'loss.json')))
            bridge = 'OK' if not errs else 'OK-VALIDATION-ERRORS:%d' % len(errs)
            stats['bridge_losses'] = loss
        else:
            stats['bridge_error'] = msg[-300:]
        json.dump(stats, open(out.replace('-hyp-bekern.txt', '-stats.json'), 'w'), indent=1)
        status = '%s/%s' % ('TEXT' if pid in TEXT_PAGES else ('REF' if pid in QUARTET_DEV else 'NOREF'), bridge)
        rows.append((pid, dom, status, out, stats))
    for pid, dom, status, out, stats in rows:
        print('%-14s %-8s %-28s ntok=%-6s sec=%-7s crops=%s' % (
            pid, dom, status, stats.get('ntokens_page', '-'),
            stats.get('seconds_page', '-'), stats.get('ncrops', '-')))
    json.dump([{'page': p, 'domain': d, 'status': s, 'stats': st}
               for p, d, s, _, st in rows],
              open('tmp-train/smt-gate/page-hyp/summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

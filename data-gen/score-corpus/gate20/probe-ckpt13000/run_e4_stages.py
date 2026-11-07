"""E4 decoding/mask gains probe (ckpt-13000, inference-only, DEV only).

Stages (round-2/3 expert order — cache FIRST, beam only after cache):
  S0  greedy  + legacy mask, max_len 4608 (fair-probe baseline)
  S1  kv      + legacy mask, neutral knobs (parity + secs/page)
  S2a kv + min-len(auto, 5 tok/cell, floor 64) + run-cap 2 + cycle-cap 12
  S2b S2a + eos_bias 0.5
  S2c S2b + rep_penalty 1.05
  S2d S2c + rep_penalty 1.10 (kept only if F1-flat; evidence decides)
  S3  best-S2 knobs + strict validator mask
  S4  masked beam-3 + length-norm (alpha 0.6) on the S3 knobs

Scope: 12 gate20 DEV-probe pages, degraded domain (gate = degraded) for
the headline table + the 3 dev pages with frozen refs in the clean
domain as the F1-sensitivity check (degraded F1s sit at the 0.0 floor).
TEST-PROBE IS SEALED: this script asserts every page is dev-probe and
refuses to load anything else. ckpt-13000 only (never 17000).

Metrics per page x stage: ntokens, decode_secs, eos_miss, parse_ok
(bekern-decode rc), bridge_rc + validation errors + mscz_ok
(bekern2musicxml tail), strict-F1 where a frozen ref exists, loop flag
(eos_miss OR top-trigram density > 0.05).

Writes (tmp+rename): gate20/probe-ckpt13000/e4/<stage>-*.txt (hyps),
gate20/probe-ckpt13000/e4/report_e4.json. Reads frozen refs from
probe-ckpt13000/notes/. gate_manifest.json never touched.
"""
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / 'tmp-train' / 'mvd'))

import torch  # noqa: E402
import data  # noqa: E402
import model  # noqa: E402
import train  # noqa: E402

GATE = REPO / 'data-gen' / 'score-corpus' / 'gate20'
WORK = GATE / 'probe-ckpt13000'
E4 = WORK / 'e4'
EXE = str(REPO / 'converter' / 'assembly-serialize' / 'target' / 'release'
          / 'assembly-serialize.exe')
EVAL = str(REPO / 'converter' / 'eval-harness' / 'target' / 'release'
           / 'eval-harness.exe')
CKPT = REPO / 'tmp-train' / 'mvd-runs' / 'fullmix' / 'ckpt-13000.pt'

MAX_LEN = 4608
HEIGHT = 1024
LOOP_DENSITY = 0.05

assert CKPT.name == 'ckpt-13000.pt', CKPT


def run(cmd, timeout=600):
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    dt = time.perf_counter() - t0
    return r.returncode, (r.stdout + r.stderr)[-600:], dt


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def auto_min_len(img):
    cells = max(1, img.shape[-1] // 32)
    return max(64, 5 * cells)


STAGES = [
    ('S0', dict(search='greedy', strict=False, min_len=0, eos_bias=0.0,
                rep_penalty=1.0, run_cap=0, cycle_repeats=0,
                no_repeat_ngram=0, beam=1, len_alpha=0.6)),
    ('S1', dict(search='kv', strict=False, min_len=0, eos_bias=0.0,
                rep_penalty=1.0, run_cap=0, cycle_repeats=0,
                no_repeat_ngram=0, beam=1, len_alpha=0.6)),
    ('S2a', dict(search='kv', strict=False, min_len=-1, eos_bias=0.0,
                 rep_penalty=1.0, run_cap=2, cycle_repeats=12,
                 no_repeat_ngram=0, beam=1, len_alpha=0.6)),
    ('S2b', dict(search='kv', strict=False, min_len=-1, eos_bias=0.5,
                 rep_penalty=1.0, run_cap=2, cycle_repeats=12,
                 no_repeat_ngram=0, beam=1, len_alpha=0.6)),
    ('S2c', dict(search='kv', strict=False, min_len=-1, eos_bias=0.5,
                 rep_penalty=1.05, run_cap=2, cycle_repeats=12,
                 no_repeat_ngram=0, beam=1, len_alpha=0.6)),
    ('S2d', dict(search='kv', strict=False, min_len=-1, eos_bias=0.5,
                 rep_penalty=1.10, run_cap=2, cycle_repeats=12,
                 no_repeat_ngram=0, beam=1, len_alpha=0.6)),
]


def run_stats(toks):
    """GT-calibrated loop stats: max unigram run, max adjacent cycle
    repeats (period <= 8). Corpus maxima are 2 / 10, so run >= 4 or
    cycle >= 13 never fires on real music (2.5M positions audited)."""
    max_run, run = 1, 1
    for a, b in zip(toks, toks[1:]):
        run = run + 1 if a == b else 1
        max_run = max(max_run, run)
    # Max adjacent cycle repeats anywhere in the stream (period <= 8):
    # for each end position, extend the trailing period-p run.
    max_cyc = 0
    n = len(toks)
    for p in range(1, 9):
        if n < p:
            continue
        for i in range(p, n + 1):
            base = toks[i - p:i]
            r = 1
            j = i - p
            while j - p >= 0 and toks[j - p:j] == base:
                r += 1
                j -= p
            if r > max_cyc:
                max_cyc = r
    return max_run, max_cyc


def decode_one(net, img, kw):
    min_len = kw['min_len']
    if min_len < 0:
        min_len = auto_min_len(img)
    fires = []
    t0 = time.perf_counter()
    if kw['search'] == 'beam':
        hyp = net.beam_search(img, max_len=MAX_LEN, constrain=True,
                              strict=kw['strict'], beam=kw['beam'],
                              len_alpha=kw['len_alpha'], min_len=min_len,
                              eos_bias=kw['eos_bias'],
                              rep_penalty=kw['rep_penalty'],
                              run_cap=kw['run_cap'],
                              cycle_repeats=kw['cycle_repeats'],
                              no_repeat_ngram=kw['no_repeat_ngram'],
                              fires=fires)[0].tolist()
    elif kw['search'] == 'kv':
        hyp = net.greedy_kv(img, max_len=MAX_LEN, constrain=True,
                            strict=kw['strict'], min_len=min_len,
                            eos_bias=kw['eos_bias'],
                            rep_penalty=kw['rep_penalty'],
                            run_cap=kw['run_cap'],
                            cycle_repeats=kw['cycle_repeats'],
                            no_repeat_ngram=kw['no_repeat_ngram'],
                            fires=fires)[0].tolist()
    else:
        hyp = net.greedy(img, max_len=MAX_LEN,
                         constrain=True)[0].tolist()
    return hyp, time.perf_counter() - t0, min_len, (fires[0] if fires
                                                   else 0)


def loop_density(toks):
    if len(toks) < 3:
        return 0.0
    from collections import Counter
    c = Counter(zip(toks, toks[1:], toks[2:]))
    return max(c.values()) / float(len(toks) - 2)


def score_hyp(sdir, pid, dom, hyp_path, has_ref):
    row = {}
    notes = WORK / 'notes'
    suf = '' if dom == 'clean' else '-degraded'
    ref_notes = notes / ('%s-ref-notes.json' % pid)
    hyp_notes = sdir / ('%s%s-hyp-notes.json' % (pid, suf))
    ser_path = sdir / ('%s%s-ser.json' % (pid, suf))
    f1_path = sdir / ('%s%s-f1.json' % (pid, suf))
    bridge = sdir / 'bridge' / ('%s%s' % (pid, suf))
    rc, msg, _ = run([EXE, 'bekern-decode', '--input', str(hyp_path),
                      '--out', str(hyp_notes)])
    row['parse_ok'] = rc == 0
    row['parse_msg'] = None if rc == 0 else msg.strip().splitlines()[-1]
    t0 = time.perf_counter()
    rc, msg, _ = run([EXE, 'bekern2musicxml', '--input', str(hyp_path),
                      '--out', str(bridge), '--stem', pid + suf])
    row['bridge_rc'] = rc
    if rc == 0:
        val = json.loads((bridge / 'validation.json').read_text())
        errs = [i for i in val if i.get('severity') == 'error']
        row['bridge_errors'] = len(errs)
        row['bridge_error_codes'] = sorted({str(i.get('code'))
                                           for i in errs})
        row['mscz_ok'] = (bridge / ('%s.mscz' % (pid + suf))).exists()
    else:
        row['bridge_errors'] = None
        row['bridge_error_codes'] = None
        row['mscz_ok'] = False
        row['bridge_msg'] = msg.strip().splitlines()[-1] if msg.strip() \
            else 'rc=%d' % rc
    row['scorepack_secs'] = time.perf_counter() - t0
    f1rep = None
    if has_ref and row['parse_ok']:
        rc2, _, _ = run([EXE, 'ser', '--reference', str(ref_notes),
                         '--hypothesis', str(hyp_notes),
                         '--report', str(ser_path)])
        row['ser_rc'] = rc2
        rc2, _, _ = run([EVAL, 'strict-f1', '--reference', str(ref_notes),
                         '--hypothesis', str(hyp_notes),
                         '--report', str(f1_path)])
        row['strict_f1_rc'] = rc2
        if rc2 == 0:
            f1rep = json.loads(f1_path.read_text())
    elif has_ref:
        row['ser_rc'] = None
        row['strict_f1_rc'] = None
    if f1rep:
        row['f1'] = f1rep['f1']
        row['matches'] = f1rep['matches']
        row['ref_len'] = f1rep['ref_len']
        row['hyp_len'] = f1rep['hyp_len']
    else:
        row['f1'] = 0.0 if (has_ref and not row['parse_ok']) else None
        row['matches'] = None
        row['ref_len'] = None
        row['hyp_len'] = None
    return row


def tmp_write(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def main():
    manifest = json.loads((GATE / 'gate_manifest.json').read_text())
    sha_before = sha256_file(GATE / 'gate_manifest.json')
    pages = [p for p in manifest['pages'] if p['split'] == 'dev-probe']
    assert len(pages) == 12, len(pages)
    assert not any(p['split'] == 'test-probe' for p in pages)
    print('E4 probe: %d DEV pages (test-probe sealed, never loaded)'
          % len(pages), flush=True)
    ref_ok = {p['id'] for p in pages
              if (WORK / 'notes' / ('%s-ref-notes.json' % p['id'])).exists()}
    print('frozen refs present for: %s' % sorted(ref_ok), flush=True)
    E4.mkdir(parents=True, exist_ok=True)
    (E4 / 'bridge').mkdir(parents=True, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = model.MvdNet(vocab=len(data.VOCAB) + 3).to(device)
    net.load_state_dict(torch.load(str(CKPT), map_location=device,
                                   weights_only=True))
    net.eval()

    rep_path = E4 / 'report_e4_stages.json'
    results = {}
    if rep_path.exists():
        try:
            results = json.loads(rep_path.read_text(encoding='utf-8'))
            print('resumed %d stages from %s'
                  % (len([k for k in results if not k.startswith('best')]),
                     rep_path.name), flush=True)
        except ValueError:
            results = {}
    if not isinstance(results, dict):
        results = {}
    EXPECTED = sum(1 + (1 if p['id'] in ref_ok else 0) for p in pages)

    def run_stage(name, kw):
        sdir = E4 / name
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / 'bridge').mkdir(parents=True, exist_ok=True)
        rows = []
        with torch.no_grad():
            for pg in pages:
                pid = pg['id']
                for dom in (['degraded'] + (['clean'] if pid in ref_ok
                                            else [])):
                    img = train.load_image(
                        str(GATE / pg[dom]), HEIGHT).unsqueeze(0).to(device)
                    hyp, dt, ml, fires = decode_one(net, img, kw)
                    eos_miss = data.EOS_ID not in hyp
                    if not eos_miss:
                        hyp = hyp[:hyp.index(data.EOS_ID)]
                    toks = data.decode([t for t in hyp if t not in
                                        (data.PAD_ID, data.BOS_ID,
                                         data.EOS_ID)])
                    suf = '' if dom == 'clean' else '-degraded'
                    hp = sdir / ('%s%s-hyp-bekern.txt' % (pid, suf))
                    hp.write_text(' '.join(toks) + '\n', encoding='utf-8')
                    dens = loop_density(toks)
                    max_run, max_cyc = run_stats(toks)
                    row = {'page': pid, 'domain': dom,
                           'has_ref': pid in ref_ok,
                           'ntokens': len(toks), 'decode_secs': dt,
                           'min_len': ml, 'eos_miss': eos_miss,
                           'trig_density': dens,
                           'max_run': max_run, 'max_cycle': max_cyc,
                           'cap_fires': fires,
                           'loop': bool(eos_miss or max_run >= 4
                                        or max_cyc >= 13)}
                    row.update(score_hyp(sdir, pid, dom, hp,
                                         pid in ref_ok))
                    row['secs_per_page'] = (row['decode_secs']
                                            + row['scorepack_secs'])
                    rows.append(row)
                    print('%-4s %-14s %-8s ntok=%-5d sec=%6.2f eos=%s '
                          'parse=%s loops=%s dens=%.3f f1=%s bridge_err=%s'
                          % (name, pid, dom, len(toks), dt, eos_miss,
                             row['parse_ok'], row['loop'], dens,
                             ('%.4f' % row['f1'])
                             if row['f1'] is not None else '-',
                             row['bridge_errors']), flush=True)
        results[name] = {'knobs': kw, 'rows': rows}
        tmp_write(rep_path, results)

    stages = list(STAGES)
    for name, kw in stages:
        if (name in results and isinstance(results[name], dict)
                and len(results[name].get('rows', [])) == EXPECTED
                and results[name].get('knobs', {}).get('search')
                == kw['search']):
            print('%-4s resumed (%d rows)' % (name, EXPECTED), flush=True)
            continue
        run_stage(name, kw)
    # Pick best S2 by: parse fails, loops, EOS misses, then clean F1.
    def s2key(n):
        rs = [r for r in results[n]['rows'] if r['domain'] == 'degraded']
        pf = sum(1 for r in rs if not r['parse_ok'])
        lp = sum(1 for r in rs if r['loop'])
        em = sum(1 for r in rs if r['eos_miss'])
        cf = [r['f1'] for r in results[n]['rows']
              if r['domain'] == 'clean' and r['f1'] is not None]
        med = statistics.median(cf) if cf else 0.0
        return (pf, lp, em, -med)
    cands = [n for n in results if n.startswith('S2')]
    best_s2 = min(cands, key=s2key)
    print('best S2: %s %s' % (best_s2, s2key(best_s2)), flush=True)
    results['best_S2'] = best_s2
    base = dict(results[best_s2]['knobs'])
    extra = [
        ('S3', dict(base, strict=True)),
        ('S4', dict(base, strict=True, search='beam', beam=3,
                    len_alpha=0.6)),
    ]
    for name, kw in extra:
        if (name in results and isinstance(results[name], dict)
                and len(results[name].get('rows', [])) == EXPECTED):
            print('%-4s resumed (%d rows)' % (name, EXPECTED), flush=True)
            continue
        run_stage(name, kw)
    results['best_S2'] = best_s2
    tmp_write(rep_path, results)
    assert sha256_file(GATE / 'gate_manifest.json') == sha_before
    print('wrote e4/report_e4_stages.json; manifest untouched', flush=True)


if __name__ == '__main__':
    main()

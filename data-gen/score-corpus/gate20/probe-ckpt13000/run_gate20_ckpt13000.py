"""gate20 ckpt-13000 inference-only baseline probe (fair-probe protocol).

Inference ONLY over the frozen gate20 pages (clean + degraded). No training,
no writes outside data-gen/score-corpus/gate20/ (never into any train pool).
ckpt-17000 is quarantined and never loaded; ckpt-13000 is the only resume point.

Chain per page x domain (clean/degraded):
  hyp:  MvdNet(ckpt-13000) greedy, --max-len 4608, --constrain, height 1024
  ref:  assembly-serialize bekern --page N  (frozen mvd ref procedure) + bekern-decode
  score: bekern-decode + ser + strict-f1 (frozen); bekern2musicxml pack tail
         (musicxml+mscx+mscz+loss.json+validation.json); ANY validation.json
         severity==error issue -> page F1 = 0 (F1=0 rule).
  proxy-fixes = (ref-matches)+(hyp-matches) from the strict-F1 report
         (add+delete ops; a substitution counts 2; PROXY until the
         measure-atomic review UI exists -- never bare fixes/page).
  taxonomy: deterministic heuristic split of the unmatched note mass into
         pitch-sub / rhythm-sub / onset-shift / voice-misassign /
         structure / spurious-missing (documented below; heuristic, not UI).

Outputs (tmp+rename via os.replace; gate_manifest.json never touched):
  data-gen/score-corpus/gate20/probe_report_ckpt13000.json
  data-gen/score-corpus/gate20/probe_rows_ckpt13000.json
Intermediates: data-gen/score-corpus/gate20/probe-ckpt13000/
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
EXE = str(REPO / 'converter' / 'assembly-serialize' / 'target' / 'release'
          / 'assembly-serialize.exe')
EVAL = str(REPO / 'converter' / 'eval-harness' / 'target' / 'release'
           / 'eval-harness.exe')
CKPT = REPO / 'tmp-train' / 'mvd-runs' / 'fullmix' / 'ckpt-13000.pt'

MAX_LEN = 4608
HEIGHT = 1024
TOL = 1.0 / 16.0
EPS = 1e-9
PAIR_WINDOW = 1.0  # beats; leftover ref/hyp pairing window (taxonomy heuristic)
BOOT_B = 10000

STEP = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
BASE = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def pitch_to_midi(p):
    step, rest = p[0], p[1:]
    octave_s = ''
    while rest and rest[-1].isdigit():
        octave_s = rest[-1] + octave_s
        rest = rest[:-1]
    alter = {'': 0, '#': 1, 'x': 2, 'b': -1, 'bb': -2}[rest]
    return 12 * (int(octave_s) + 1) + BASE[step] + alter


def run(cmd, timeout=600):
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    dt = time.perf_counter() - t0
    return r.returncode, (r.stdout + r.stderr)[-600:], dt


def splitmix64_next(state):
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, ((z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF) / 2.0 ** 64


def flat_notes(doc):
    """Pitched notes pooled across parts: (onset, midi, dur, voice, part)."""
    out = []
    for pi, part in enumerate(doc.get('parts', [])):
        for n in part.get('notes', []):
            if n.get('rest') or not n.get('pitch'):
                continue
            out.append((float(n['onset']), pitch_to_midi(n['pitch']),
                        float(n['dur']), int(n.get('voice', 1)), pi))
    out.sort(key=lambda t: (t[0], t[1]))
    return out


def bar_beats(doc):
    t = doc.get('time', {'beats': 4, 'beat_type': 4})
    return float(t['beats']) * 4.0 / float(t['beat_type'])


def same(d, tol=TOL):
    return abs(d) <= tol + EPS


def strict_hit(r, h):
    return (r[1] == h[1] and same((r[0] % r[5]) - (h[0] % h[5]))
            and same(r[2] - h[2]))


def lcs_match_idx(ref, hyp):
    """LCS index alignment under the strict predicate (mirrors strict.rs).

    ref/hyp items are (onset, midi, dur, voice, part, bar). Returns the set
    of matched ref indices and hyp indices (greedy-backtrack; the COUNT is
    the LCS optimum and must equal the scorer's matches).
    """
    n, m = len(ref), len(hyp)
    prev = [0] * (m + 1)
    nxt = [0] * (m + 1)
    for i in range(n):
        for j in range(m):
            hit = strict_hit(ref[i], hyp[j])
            nxt[j + 1] = prev[j] + 1 if hit else max(nxt[j], prev[j + 1])
        prev, nxt = nxt, prev
    matches = prev[m]
    ri, hj = set(), set()
    i, j = n - 1, m - 1
    # recompute table for backtrack (pages are small: hundreds of notes)
    tab = [[0] * (m + 1) for _ in range(n + 1)]
    for i2 in range(n):
        for j2 in range(m):
            hit = strict_hit(ref[i2], hyp[j2])
            tab[i2 + 1][j2 + 1] = (tab[i2][j2] + 1 if hit
                                   else max(tab[i2 + 1][j2], tab[i2][j2 + 1]))
    while i >= 0 and j >= 0:
        if strict_hit(ref[i], hyp[j]) and tab[i + 1][j + 1] == tab[i][j] + 1:
            ri.add(i)
            hj.add(j)
            i -= 1
            j -= 1
        elif tab[i][j + 1] >= tab[i + 1][j]:
            i -= 1
        else:
            j -= 1
    assert len(ri) == matches, (len(ri), matches)
    return ri, hj


def taxonomy(ref_doc, hyp_doc):
    """Heuristic split of the unmatched note mass (6 buckets + components).

    1. LCS under the strict predicate -> matched (count must equal scorer).
    2. Leftover ref/hyp notes paired greedily by absolute-onset proximity
       within PAIR_WINDOW beats (in onset order).
    3. A pair differing in exactly one attribute (pitch / duration /
       absolute onset / voice, strict tolerance) takes that bucket; pairs
       differing in 2+ attributes -> structure.
    4. Unpaired leftovers -> missing (ref) / spurious (hyp); the
       spurious-missing bucket is their sum (components kept separately).
    """
    bar_r, bar_h = bar_beats(ref_doc), bar_beats(hyp_doc)
    ref = [t + (bar_r,) for t in flat_notes(ref_doc)]
    hyp = [t + (bar_h,) for t in flat_notes(hyp_doc)]
    mri, mhj = lcs_match_idx(ref, hyp)
    R = [r for i, r in enumerate(ref) if i not in mri]
    H = [h for i, h in enumerate(hyp) if i not in mhj]
    buckets = {'pitch-sub': 0, 'rhythm-sub': 0, 'onset-shift': 0,
               'voice-misassign': 0, 'structure': 0,
               'spurious-missing': 0, 'missing': 0, 'spurious': 0}
    used = [False] * len(H)
    order = sorted(range(len(R)), key=lambda i: R[i][0])
    for i in order:
        best, bd = -1, None
        for j, h in enumerate(H):
            if used[j]:
                continue
            d = abs(R[i][0] - h[0])
            if bd is None or d < bd:
                best, bd = j, d
        if best < 0 or bd > PAIR_WINDOW + EPS:
            buckets['missing'] += 1
            buckets['spurious-missing'] += 1
            continue
        used[best] = True
        r, h = R[i], H[best]
        dp = r[1] != h[1]
        dd = not same(r[2] - h[2])
        do = not same(r[0] - h[0])
        dv = (r[3], r[4]) != (h[3], h[4])
        diffs = dp + dd + do + dv
        if diffs == 1:
            if dp:
                buckets['pitch-sub'] += 1
            elif dd:
                buckets['rhythm-sub'] += 1
            elif do:
                buckets['onset-shift'] += 1
            else:
                buckets['voice-misassign'] += 1
        else:
            buckets['structure'] += 1
    for j, u in enumerate(used):
        if not u:
            buckets['spurious'] += 1
            buckets['spurious-missing'] += 1
    return buckets, len(R), len(H)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def page_evidence(pid):
    """Pagination evidence for a gate page (why bekern --page may fail)."""
    import re
    score, _, pagestr = pid.rpartition('-')
    xml = GATE / 'ground-truth' / ('%s.musicxml' % score)
    txt = xml.read_text(encoding='utf-8')
    tags = re.findall(r'<print[^>]*new-page[^>]*>', txt)
    numbered = sorted({m for m in re.findall(r'page-number="(\d+)"',
                                             ' '.join(tags))}, key=int)
    gj = json.loads((GATE / 'ground-truth' / ('%s.json' % score)).read_text())
    return {'requested_page': int(pagestr),
            'newpage_tags': len(tags),
            'numbered_pages': numbered,
            'render_pages': gj.get('pages')}


def derive_refs(pages):
    """Frozen mvd ref procedure: bekern --page N + bekern-decode per page.

    Attempted for every gate page; pages the frozen CLI cannot address
    (no page-number attributes past page 1, or render pagination beyond
    the MusicXML breaks) are recorded as ref-blockers with pagination
    evidence instead of raising. Mirrors the mvd-data quarantine handling
    (pagination-mismatched pages are excluded, never fabricated).
    Returns (cmds, ref_ok, ref_blockers).
    """
    refs = WORK / 'refs'
    notes = WORK / 'notes'
    refs.mkdir(parents=True, exist_ok=True)
    notes.mkdir(parents=True, exist_ok=True)
    cmds, ref_ok, ref_blockers = [], {}, {}
    for pg in pages:
        pid = pg['id']
        score, _, pagestr = pid.rpartition('-')
        page = int(pagestr)
        xml = GATE / 'ground-truth' / ('%s.musicxml' % score)
        c1 = [EXE, 'bekern', '--input', str(xml), '--out', str(refs),
              '--page', str(page), '--stem', pid]
        rc, msg, _ = run(c1)
        cmds.append(' '.join(c1))
        if rc != 0:
            ref_blockers[pid] = ('bekern --page %d failed: %s | evidence=%s'
                                 % (page, msg.strip().splitlines()[-1]
                                    if msg.strip() else 'rc=%d' % rc,
                                    page_evidence(pid)))
            continue
        c2 = [EXE, 'bekern-decode', '--input',
              str(refs / ('%s-bekern.txt' % pid)), '--out',
              str(notes / ('%s-ref-notes.json' % pid))]
        rc, msg, _ = run(c2)
        cmds.append(' '.join(c2))
        if rc != 0:
            ref_blockers[pid] = ('ref bekern-decode failed: %s' % msg)
            continue
        ref_ok[pid] = True
    return cmds, ref_ok, ref_blockers


def run_inference(pages):
    """Greedy + grammar-constrain decode of all 40 gate images (ckpt-13000)."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', device, '| torch:', torch.__version__, flush=True)
    net = model.MvdNet(vocab=len(data.VOCAB) + 3).to(device)
    state = torch.load(str(CKPT), map_location=device, weights_only=True)
    net.load_state_dict(state)
    net.eval()
    hypdir = WORK / 'hyp'
    hypdir.mkdir(parents=True, exist_ok=True)
    info = {'device': device, 'torch': torch.__version__}
    with torch.no_grad():
        for pg in pages:
            pid = pg['id']
            for dom, key in (('clean', 'clean'), ('degraded', 'degraded')):
                img_path = GATE / pg[key]
                img = train.load_image(str(img_path), HEIGHT).unsqueeze(0).to(device)
                t0 = time.perf_counter()
                hyp = net.greedy(img, max_len=MAX_LEN,
                                 constrain=True)[0].tolist()
                dt = time.perf_counter() - t0
                eos_miss = data.EOS_ID not in hyp
                if not eos_miss:
                    hyp = hyp[:hyp.index(data.EOS_ID)]
                toks = data.decode([t for t in hyp
                                    if t not in (data.PAD_ID, data.BOS_ID,
                                                 data.EOS_ID)])
                suf = '' if dom == 'clean' else '-degraded'
                (hypdir / ('%s%s-hyp-bekern.txt' % (pid, suf))).write_text(
                    ' '.join(toks) + '\n', encoding='utf-8')
                info[(pid, dom)] = {
                    'ntokens': len(toks), 'decode_secs': dt,
                    'eos_miss': eos_miss,
                    'image_sha256': sha256_file(img_path)}
                print('decoded %-14s %-8s ntok=%-5d secs=%7.2f eos_miss=%s'
                      % (pid, dom, len(toks), dt, eos_miss), flush=True)
    return info


def score_one(pid, dom, notes, has_ref):
    """bekern2musicxml pack tail (always) + scorer (only with a page ref).

    Returns the per-page-domain row dict. F1=0 rule: any validation.json
    severity==error issue (over validate_notes + validate_musicxml +
    validate_mscz) zeroes the page F1; a hyp decode failure does the same.
    Pages without a derivable page ref keep null scores + ref_blocker.
    """
    suf = '' if dom == 'clean' else '-degraded'
    hyp_txt = WORK / 'hyp' / ('%s%s-hyp-bekern.txt' % (pid, suf))
    hyp_notes = notes / ('%s%s-hyp-notes.json' % (pid, suf))
    ref_notes = notes / ('%s-ref-notes.json' % pid)
    ser_path = notes / ('%s%s-ser.json' % (pid, suf))
    f1_path = notes / ('%s%s-f1.json' % (pid, suf))
    bridge = WORK / 'bridge' / ('%s%s' % (pid, suf))
    row = {'page': pid, 'domain': dom, 'has_ref': has_ref}
    t0 = time.perf_counter()
    rc, msg, _ = run([EXE, 'bekern2musicxml', '--input', str(hyp_txt),
                      '--out', str(bridge), '--stem', pid + suf])
    row['bridge_rc'] = rc
    f1_zero_reason = None
    if has_ref:
        rc2, msg2, _ = run([EXE, 'bekern-decode', '--input', str(hyp_txt),
                            '--out', str(hyp_notes)])
        row['hyp_decode_rc'] = rc2
        if rc2 != 0:
            f1_zero_reason = 'hyp-bekern-decode-fail: %s' % msg2
        else:
            rc2, msg2, _ = run([EXE, 'ser', '--reference', str(ref_notes),
                                '--hypothesis', str(hyp_notes),
                                '--report', str(ser_path)])
            row['ser_rc'] = rc2
            rc2, msg2, _ = run([EVAL, 'strict-f1', '--reference', str(ref_notes),
                                '--hypothesis', str(hyp_notes),
                                '--report', str(f1_path)])
            row['strict_f1_rc'] = rc2
            if rc2 != 0:
                f1_zero_reason = 'strict-f1-cli-fail: %s' % msg2
    else:
        row['hyp_decode_rc'] = None
        row['ser_rc'] = None
        row['strict_f1_rc'] = None
    bridge_errors, bridge_warns, loss_entries = None, None, None
    mscz_ok = False
    if rc == 0:
        val = json.loads((bridge / 'validation.json').read_text())
        errs = [i for i in val if i.get('severity') == 'error']
        warns = [i for i in val if i.get('severity') == 'warning']
        bridge_errors, bridge_warns = len(errs), len(warns)
        row['bridge_error_codes'] = sorted({str(i.get('code')) for i in errs})
        loss = json.loads((bridge / 'loss.json').read_text())
        loss_entries = loss.get('entries', loss) if isinstance(loss, dict) else loss
        row['bridge_loss_count'] = (len(loss_entries) if isinstance(loss_entries, list)
                                    else loss_entries)
        mscz_ok = (bridge / ('%s.mscz' % (pid + suf))).exists()
        if errs and has_ref and f1_zero_reason is None:
            f1_zero_reason = ('validation-errors:%d [%s]'
                              % (len(errs), ','.join(row['bridge_error_codes'])))
    elif has_ref:
        f1_zero_reason = 'bekern2musicxml-fail: %s' % msg
    row['scorepack_secs'] = time.perf_counter() - t0
    row['bridge_errors'] = bridge_errors
    row['bridge_warnings'] = bridge_warns
    row['mscz_packed'] = mscz_ok

    f1rep = (json.loads(f1_path.read_text())
             if has_ref and f1_path.exists() else None)
    serrep = (json.loads(ser_path.read_text())
              if has_ref and ser_path.exists() else None)
    row['f1_raw'] = f1rep['f1'] if f1rep else None
    row['matches'] = f1rep['matches'] if f1rep else None
    row['ref_len'] = f1rep['ref_len'] if f1rep else None
    row['hyp_len'] = f1rep['hyp_len'] if f1rep else None
    row['precision'] = f1rep['precision'] if f1rep else None
    row['recall'] = f1rep['recall'] if f1rep else None
    row['ser'] = serrep['ser'] if serrep else None
    row['ser_distance'] = serrep['distance'] if serrep else None
    row['ser_ref_len'] = serrep['ref_len'] if serrep else None
    row['ser_hyp_len'] = serrep['hyp_len'] if serrep else None
    row['f1_zeroed'] = f1_zero_reason is not None
    row['f1_zero_reason'] = f1_zero_reason
    row['f1'] = 0.0 if f1_zero_reason else (f1rep['f1'] if f1rep else None)
    if f1rep:
        row['proxy_fixes'] = ((f1rep['ref_len'] - f1rep['matches'])
                              + (f1rep['hyp_len'] - f1rep['matches']))
        ref_doc = json.loads(ref_notes.read_text())
        hyp_doc = json.loads(hyp_notes.read_text())
        tax, nR, nH = taxonomy(ref_doc, hyp_doc)
        row['taxonomy'] = tax
        row['taxonomy_unmatched_ref'] = nR
        row['taxonomy_unmatched_hyp'] = nH
        row['taxonomy_lcs_ok'] = (nR == f1rep['ref_len'] - f1rep['matches']
                                  and nH == f1rep['hyp_len'] - f1rep['matches'])
    else:
        row['proxy_fixes'] = None
        row['taxonomy'] = None
        row['taxonomy_unmatched_ref'] = None
        row['taxonomy_unmatched_hyp'] = None
        row['taxonomy_lcs_ok'] = None
    return row


def bootstrap_median_ci(vals, seed_tag):
    state = int(hashlib.sha256(
        ('20261107/gate20.stats/%s' % seed_tag).encode()).hexdigest()[-16:], 16)
    n = len(vals)
    meds = []
    for _ in range(BOOT_B):
        samp = []
        for _ in range(n):
            state, u = splitmix64_next(state)
            samp.append(vals[int(u * n)])
        meds.append(statistics.median(samp))
    meds.sort()
    return meds[int(0.025 * BOOT_B)], meds[int(0.975 * BOOT_B) - 1]


def summarize(rows):
    f1s = [r['f1'] for r in rows if r['f1'] is not None]
    pf = [r['proxy_fixes'] for r in rows if r['proxy_fixes'] is not None]
    secs = [r['secs_per_page'] for r in rows]
    return {
        'n': len(rows),
        'n_scored': len(f1s),
        'median_f1': statistics.median(f1s) if f1s else None,
        'mean_f1': sum(f1s) / len(f1s) if f1s else None,
        'median_proxy_fixes': statistics.median(pf) if pf else None,
        'max_proxy_fixes': max(pf) if pf else None,
        'pct_pages_over_50_proxy_fixes': (
            100.0 * sum(1 for v in pf if v > 50) / len(pf) if pf else None),
        'median_secs_per_page': statistics.median(secs) if secs else None,
        'pages_f1_zeroed': sum(1 for r in rows if r['f1_zeroed']),
        'bridge_error_pages': sum(1 for r in rows
                                  if (r['bridge_errors'] or 0) > 0),
        'mscz_packed_pages': sum(1 for r in rows if r['mscz_packed']),
    }


def tmp_write(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def main():
    manifest = json.loads((GATE / 'gate_manifest.json').read_text())
    manifest_sha_before = sha256_file(GATE / 'gate_manifest.json')
    exclusion = json.loads((GATE / 'exclusion.json').read_text())
    pages = manifest['pages']
    assert len(pages) == 20, len(pages)
    # Exclusion guard: every gate ID must be in do_not_train; train pool untouched.
    dotrain = set(exclusion['do_not_train'])
    for pg in pages:
        assert pg['id'] in dotrain, pg['id']
    qf = REPO / 'tmp-train' / 'mvd-data' / 'quarantine.txt'
    print('train-pool quarantine.txt exists=%s (exclusion.json claims absent; '
          'substance holds: list_pairs never loads quarantined stems)'
          % qf.exists(), flush=True)
    print('gate20 pages: %d (exclusion do_not_train covers all %d IDs)'
          % (len(pages), len(dotrain & {p['id'] for p in pages})), flush=True)
    print('INFERENCE ONLY: no training, ckpt-13000 the sole checkpoint '
          '(ckpt-17000 quarantined, never loaded).', flush=True)

    WORK.mkdir(parents=True, exist_ok=True)
    notes = WORK / 'notes'
    notes.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    ref_cmds, ref_ok, ref_blockers = derive_refs(pages)
    print('refs derivable: %d/20 pages; blocked: %d (%s)'
          % (len(ref_ok), len(ref_blockers), sorted(ref_blockers)), flush=True)
    inf = run_inference(pages)

    rows = []
    for pg in pages:
        pid = pg['id']
        for dom in ('clean', 'degraded'):
            row = score_one(pid, dom, notes, pid in ref_ok)
            row['stratum'] = pg['stratum']
            row['split'] = pg['split']
            row['image'] = pg['clean'] if dom == 'clean' else pg['degraded']
            row['image_sha256'] = inf[(pid, dom)]['image_sha256']
            row['manifest_clean_sha256'] = pg['clean_sha256']
            row['manifest_degraded_sha256'] = pg['degraded_sha256']
            row['sha_ok'] = (row['image_sha256'] ==
                             (pg['clean_sha256'] if dom == 'clean'
                              else pg['degraded_sha256']))
            row['decode_secs'] = inf[(pid, dom)]['decode_secs']
            row['decode_ntokens'] = inf[(pid, dom)]['ntokens']
            row['eos_miss'] = inf[(pid, dom)]['eos_miss']
            row['secs_per_page'] = row['decode_secs'] + row['scorepack_secs']
            row['ref_blocker'] = ref_blockers.get(pid)
            rows.append(row)
            f1s = ('%.4f' % row['f1']) if row['f1'] is not None else 'NOREF'
            print('%-14s %-8s F1=%s(raw %s%s) SER=%s proxy-fixes=%s '
                  'sec=%.1f+%.1f bridge_err=%s' % (
                      pid, dom, f1s,
                      ('%.4f' % row['f1_raw']) if row['f1_raw'] is not None else '-',
                      ' ZEROED' if row['f1_zeroed'] else '',
                      ('%.4f' % row['ser']) if row['ser'] is not None else '-',
                      row['proxy_fixes'], row['decode_secs'],
                      row['scorepack_secs'], row['bridge_errors']), flush=True)

    clean = [r for r in rows if r['domain'] == 'clean']
    degraded = [r for r in rows if r['domain'] == 'degraded']
    clean_s = [r for r in clean if r['has_ref']]
    degraded_s = [r for r in degraded if r['has_ref']]
    dev_s = [r for r in degraded_s if r['split'] == 'dev-probe']
    test_s = [r for r in degraded_s if r['split'] == 'test-probe']
    assert len(clean) == 20 and len(degraded) == 20
    assert len(clean_s) == len(degraded_s) == len(ref_ok)

    gate = summarize(degraded_s)
    gate['median_ci95'] = (list(bootstrap_median_ci(
        [r['f1'] for r in degraded_s], 'bootstrap')) if degraded_s else None)
    cl = summarize(clean_s)
    cl['median_ci95'] = (list(bootstrap_median_ci(
        [r['f1'] for r in clean_s], 'bootstrap-clean')) if clean_s else None)

    report = {
        'gate': 'gate20',
        'gate_manifest': 'gate_manifest.json',
        'gate_manifest_sha256': manifest_sha_before,
        'status': 'FILLED - ckpt-13000 inference-only baseline (no training)',
        'ckpt': 'tmp-train/mvd-runs/fullmix/ckpt-13000.pt',
        'ckpt_bytes': CKPT.stat().st_size,
        'decoding': {
            'max_len': MAX_LEN, 'search': 'greedy',
            'grammar': 'constrain=True (bekern grammar mask + EOS at event boundaries)',
            'image_height': HEIGHT,
            'preprocessing': 'train.load_image (LANCZOS resize, ImageNet mean/std)',
            'device': inf['device'], 'torch': inf['torch'],
        },
        'protocol': {
            'dev-probe': 'open; tuning and reporting allowed',
            'test-probe': ('reporting-only baseline run of the frozen ckpt-13000 '
                           'under fair-probe settings; no tuning on test pages, '
                           'report once; F1=0 on any validation failure; '
                           'this run doubles as the pre-registered ckpt-13000 '
                           'test-probe run (frozen settings, no test-page tuning)'),
            'decoding': ('fair-probe settings: --max-len 4608, greedy + '
                         'grammar-constrain; ckpt-13000 is the only resume point, '
                         'ckpt-17000 quarantined and never loaded'),
            'references': ('per-page <id>-bekern.txt derived from '
                           'ground-truth/*.musicxml with the frozen mvd ref procedure '
                           '(assembly-serialize bekern --page N + bekern-decode); '
                           'exact commands in ref_derivation'),
            'scorer': ('frozen bekern-decode/ser/strict-f1; '
                       'strict symbol-F1 matches/ref_len/hyp_len; '
                       'SER is diagnostic only'),
        },
        'ref_derivation': {
            'commands': ref_cmds,
            'command_template': (
                '<EXE> bekern --input data-gen/score-corpus/gate20/ground-truth/'
                '<score>.musicxml --out data-gen/score-corpus/gate20/'
                'probe-ckpt13000/refs --page <N> --stem <page-id>; '
                '<EXE> bekern-decode --input probe-ckpt13000/refs/'
                '<page-id>-bekern.txt --out probe-ckpt13000/notes/'
                '<page-id>-ref-notes.json  (N = page suffix of the page ID)'),
            'page_count': 20,
            'pages_attempted': 20,
            'note': ('pages the frozen CLI cannot address (missing '
                     'page-number attributes; render pagination beyond XML '
                     'breaks) get NO ref and null scores, never a fabricated '
                     'ref; see findings + blockers'),
        },
        'validation_rule': ('hyp bekern converted via bekern2musicxml pack tail '
                            '(validate_notes + validate_musicxml 3.1 + validate_mscz '
                            'over .musicxml + .mscx + .mscz); any severity==error '
                            'issue -> page F1 = 0 (F1=0 rule); hyp decode failure '
                            '-> F1 = 0'),
        'fixes_note': ('proxy-fixes = (ref-matches)+(hyp-matches) from the strict-F1 '
                       'report: note add+delete ops; a substitution counts 2 '
                       '(delete+insert). PROXY correction-operation estimate until '
                       'the measure-atomic review UI exists; every fixes number is '
                       'labeled proxy-, never bare fixes/page.'),
        'taxonomy_note': ('deterministic heuristic split of the unmatched note mass '
                          'from decode_bekern note-list JSONs: LCS under the strict '
                          'predicate (count cross-checked vs scorer matches), '
                          'leftover ref/hyp notes paired greedily by absolute-onset '
                          'proximity (<=1.0 beat); single-attribute pairs take '
                          'pitch-sub/rhythm-sub/onset-shift/voice-misassign, 2+ '
                          'attributes -> structure; unpaired -> missing/spurious '
                          '(spurious-missing = sum). Heuristic, not UI ground truth.'),
        'metrics': {
            'gate_score_definition': ('degraded-domain strict-F1 over pages with '
                                      'frozen-derivable refs (gate = degraded)'),
            'ref_coverage': {
                'pages_with_ref': sorted(ref_ok),
                'pages_without_ref': sorted(ref_blockers),
                'n_with_ref': len(ref_ok),
                'n_without_ref': len(ref_blockers),
                'dev_scored': sorted({r['page'] for r in dev_s}),
                'test_scored': sorted({r['page'] for r in test_s}),
            },
            'gate_degraded': gate,
            'clean': cl,
            'dev_probe_degraded': summarize(dev_s),
            'test_probe_degraded': summarize(test_s),
            'wilcoxon_vs_ckpt13000': None,
            'sign_vs_ckpt13000': None,
            'paired_tests_note': ('null: this run IS the ckpt-13000 baseline; '
                                  'Wilcoxon signed-rank + sign tests apply to '
                                  'future-ckpt vs ckpt-13000 per-page F1 pairs'),
            'score_serialization_validity': {
                'musicxml_3_1_valid_pages': sum(
                    1 for r in rows if (r['bridge_errors'] or 1) == 0),
                'mscz_packed_pages': sum(1 for r in rows if r['mscz_packed']),
                'total_page_domains': len(rows),
            },
        },
        'timing': {
            'wall_total_secs': time.perf_counter() - t_all,
            'secs_per_page_definition': 'decode (greedy GPU) + serialize+pack wall '
                                        '(bekern-decode + ser + strict-f1 + '
                                        'bekern2musicxml) per page-domain',
        },
        'exclusion_compliance': {
            'all_20_ids_in_do_not_train': True,
            'writes': 'only data-gen/score-corpus/gate20/probe-ckpt13000/ + the two '
                      'report files beside gate20; no writes to tmp-train/mvd-data '
                      'or any train pool; inference-only, no optimizer/training code ran',
            'quarantined_ckpt17000_loaded': False,
        },
        'findings': [
            ('quarantine-record: exclusion.json quarantine_txt claims no '
             'quarantine.txt exists, but tmp-train/mvd-data/quarantine.txt '
             'EXISTS (26 stems, incl. 14 gate20 page IDs) and is honored by '
             'train.list_pairs (quarantined stems never load). Substance '
             'holds (gate pages never train); the exclusion.json record is '
             'stale, not the guard.'),
            ('ref-path: the frozen bekern --page procedure addresses only '
             'MusicXML pages numbered via page-number attributes; 12/20 gate '
             'pages (numberless song XMLs; render pages beyond the XML '
             'breaks) have no frozen-derivable page ref. Same failure mode '
             'as the mvd-data quarantine (pagination-mismatched pages '
             'excluded, never fabricated). Refs were NOT invented for these '
             'pages; inference still ran for all 40 images and the '
             'bekern2musicxml pack tail (validation.json + .mscz) ran on '
             'all 40 hyps.'),
        ],
        'blockers': [],
    }
    for pid in sorted(ref_blockers):
        report['blockers'].append('NOREF %s: %s' % (pid, ref_blockers[pid]))
    for r in rows:
        if not r['sha_ok']:
            report['blockers'].append('sha-mismatch %s %s' % (r['page'], r['domain']))
        if r['taxonomy'] is not None and not r['taxonomy_lcs_ok']:
            report['blockers'].append('taxonomy-lcs-mismatch %s %s'
                                     % (r['page'], r['domain']))
        if r['bridge_rc'] != 0:
            report['blockers'].append('bridge-fail %s %s' % (r['page'], r['domain']))

    tmp_write(GATE / 'probe_rows_ckpt13000.json', rows)
    tmp_write(GATE / 'probe_report_ckpt13000.json', report)
    assert sha256_file(GATE / 'gate_manifest.json') == manifest_sha_before
    print('wrote probe_rows_ckpt13000.json (%d rows) + probe_report_ckpt13000.json '
          'via tmp+rename; manifest untouched' % len(rows), flush=True)
    print('wall total %.1fs' % report['timing']['wall_total_secs'], flush=True)


if __name__ == '__main__':
    main()

"""Score the 6 quartet DEV pages (clean + degraded) with refs.

For each page: CER (char-Levenshtein on bekern strings), token-SER
(Levenshtein on token lists), note-SER via `ser` CLI on decoded notes,
strict-F1 via eval-harness, bridge validator outcome. Prints the gate table.
"""
import os, json, subprocess
import Levenshtein

EXE = 'converter/assembly-serialize/target/release/assembly-serialize.exe'
EVAL = 'converter/eval-harness/target/release/eval-harness.exe'
PAGES = ['sq7070319-1', 'sq7070781-3', 'sq8438915-5']
STRATUM = 'quartet'


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-500:]


def main():
    os.makedirs('tmp-train/smt-gate/page-hyp/notes', exist_ok=True)
    print('page domain CER SERtok ref_tok hyp_tok noteSER notes_ref notes_hyp strictF1 bridge')
    results = []
    for pid in PAGES:
        ref = open('tmp-train/smt-gate/refs/%s-bekern.txt' % pid).read().split()
        ref_str = ' '.join(ref)
        for dom in ['clean', 'degraded']:
            suf = '' if dom == 'clean' else '-degraded'
            hyp_path = 'tmp-train/smt-gate/page-hyp/%s%s-hyp-bekern.txt' % (pid, suf)
            hyp = open(hyp_path).read().split()
            hyp_str = ' '.join(hyp)
            cer = Levenshtein.distance(hyp_str, ref_str) / max(1, len(ref_str))
            sertok = Levenshtein.distance(hyp, ref) / max(1, len(ref))
            # notes via frozen bekern-decode
            nd = 'tmp-train/smt-gate/page-hyp/notes'
            ref_notes = os.path.join(nd, '%s-ref-notes.json' % pid)
            hyp_notes = os.path.join(nd, '%s%s-hyp-notes.json' % (pid, suf))
            if not os.path.exists(ref_notes):
                run([EXE, 'bekern-decode', '--input',
                     'tmp-train/smt-gate/refs/%s-bekern.txt' % pid, '--out', ref_notes])
            rc, msg = run([EXE, 'bekern-decode', '--input', hyp_path, '--out', hyp_notes])
            if rc != 0:
                print(pid, dom, 'DECODE-FAIL', msg[-200:])
                continue
            rn = json.load(open(ref_notes))
            hn = json.load(open(hyp_notes))
            nref = sum(len(p['notes']) for p in rn.get('parts', []))
            nhyp = sum(len(p['notes']) for p in hn.get('parts', []))
            rep = os.path.join(nd, '%s%s-ser.json' % (pid, suf))
            rc, msg = run([EXE, 'ser', '--reference', ref_notes, '--hypothesis',
                           hyp_notes, '--report', rep])
            ser = json.load(open(rep))['ser'] if rc == 0 and os.path.exists(rep) else float('nan')
            frep = os.path.join(nd, '%s%s-f1.json' % (pid, suf))
            rc2, msg2 = run([EVAL, 'strict-f1', '--reference', ref_notes,
                             '--hypothesis', hyp_notes, '--report', frep])
            f1 = json.load(open(frep))['f1'] if rc2 == 0 and os.path.exists(frep) else float('nan')
            bdir = 'tmp-train/smt-gate/page-hyp/%s%s-bridge' % (pid, suf)
            val = json.load(open(os.path.join(bdir, 'validation.json')))
            errs = sum(1 for i in val if i['severity'] == 'error')
            line = (pid, dom, round(cer, 4), round(sertok, 4), len(ref), len(hyp),
                    round(ser, 4) if ser == ser else 'nan', nref, nhyp,
                    round(f1, 4) if f1 == f1 else 'nan',
                    'OK' if errs == 0 else 'ERR%d' % errs)
            print('%-12s %-8s CER=%.4f SERtok=%.4f ntok=%d/%d noteSER=%s n=%d/%d F1=%s bridge=%s' % line)
            results.append(line)
    json.dump(results, open('tmp-train/smt-gate/page-hyp/quartet_metrics.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

"""Property test: dataset ekern -> our bekern -> decode_bekern -> parse_score.

Run: .venv/Scripts/python.exe tmp-train/smt-gate/test_bridge_property.py [N]
Samples N GrandStaff train transcriptions (well-formed, in-distribution)
and requires every one to survive the full bridge. Prints aggregate stats.
"""
import sys, subprocess, json, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ekern_to_bekern import convert_text, UnsupportedPage
from datasets import load_dataset

N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
ds = load_dataset('antoniorv6/grandstaff', split='train[:%d]' % N)
EXE = 'converter/assembly-serialize/target/release/assembly-serialize.exe'

ok = skipped = 0
agg = {}
worst = []
for idx, s in enumerate(ds):
    text = s['transcription'].strip('\n ')
    try:
        toks, stats = convert_text(text)
    except UnsupportedPage as e:
        skipped += 1
        print('SKIP %d: %s' % (idx, e))
        continue
    for k, v in stats.items():
        agg[k] = agg.get(k, 0) + v
    with tempfile.TemporaryDirectory() as d:
        bp = os.path.join(d, 'hyp-bekern.txt')
        open(bp, 'w').write(' '.join(toks))
        out = os.path.join(d, 'out')
        r = subprocess.run([EXE, 'bekern2musicxml', '--input', bp, '--out', out],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print('BRIDGE-FAIL %d: %s' % (idx, (r.stdout + r.stderr)[-500:]))
            worst.append(idx)
            continue
        val = json.load(open(os.path.join(out, 'validation.json')))
        errs = [i for i in val if i['severity'] == 'error']
        if errs:
            print('VALIDATION-ERRORS %d: %s' % (idx, errs[:3]))
            worst.append(idx)
            continue
    ok += 1
print('bridge ok: %d/%d skipped: %d failed: %s' % (ok, N, skipped, worst))
print('aggregate converter stats:')
for k in sorted(agg):
    print('  %s: %d' % (k, agg[k]))

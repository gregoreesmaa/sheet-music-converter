"""Corpus-wide GT bekern-decode audit (one-off probe, CPU only).

Groups every failure by normalized error message so the decode.rs
coverage gap can be fixed by mechanism, not by anecdote:

    .venv/Scripts/python.exe tmp-train/probe_gt_decode.py
"""

import collections
import glob
import json
import os
import re
import subprocess
import sys

EXE = 'converter/assembly-serialize/target/release/assembly-serialize.exe'
OUT = os.path.join(os.environ.get('TEMP', '.'), 'gtp.json')


def main():
    files = sorted(glob.glob('tmp-train/mvd-data/ds*-bekern.txt'))
    tall = collections.Counter()
    examples = {}
    for f in files:
        r = subprocess.run([EXE, 'bekern-decode', '--input', f,
                            '--out', OUT],
                           capture_output=True, text=True)
        if r.returncode != 0:
            err = r.stderr.strip()
            msg = err.split(': error: ')[-1] if ': error: ' in err else err
            msg = re.sub(r'measure \d+', 'measure N', msg)
            msg = msg[:160]
            tall[msg] += 1
            examples.setdefault(msg, []).append(os.path.basename(f))
    json.dump({'total': len(files),
               'bad': sum(tall.values()),
               'errors': dict(tall),
               'examples': {k: v[:10] for k, v in examples.items()}},
              open('tmp-train/mvd-runs/gt-decode-audit.json', 'w'))
    print('total %d bad %d' % (len(files), sum(tall.values())))
    for msg, n in tall.most_common():
        print('%d :: %s' % (n, msg))


if __name__ == '__main__':
    sys.exit(main())

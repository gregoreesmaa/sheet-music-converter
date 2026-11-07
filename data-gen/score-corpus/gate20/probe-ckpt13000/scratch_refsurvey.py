import subprocess
EXE = 'converter/assembly-serialize/target/release/assembly-serialize.exe'
cases = [('ds0091', 3), ('ds0091', 5), ('ds0324', 7), ('ds0342', 3),
         ('ds0351', 6), ('ds0362', 4), ('ds0364', 3), ('ds0366', 3),
         ('ds0369', 3), ('ds0072', 3), ('ds0198', 2), ('ds0367', 2),
         ('ds0368', 2), ('ds0372', 2), ('ds0382', 2)]
for score, page in cases:
    pid = '%s-%d' % (score, page)
    xml = 'data-gen/score-corpus/gate20/ground-truth/%s.musicxml' % score
    r = subprocess.run([EXE, 'bekern', '--input', xml, '--out',
                        'data-gen/score-corpus/gate20/probe-ckpt13000/refs',
                        '--page', str(page), '--stem', 'diag-' + pid],
                       capture_output=True, text=True)
    err = (r.stderr.strip() or r.stdout.strip()).splitlines()
    last = err[-1][-220:] if err else 'rc=%d' % r.returncode
    print('%-12s rc=%d %s' % (pid, r.returncode, last))

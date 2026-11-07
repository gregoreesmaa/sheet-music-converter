import subprocess, os
dev = ['ds0091-3','ds0091-5','ds0198-2','ds0324-7','ds0364-3','ds0366-3','ds0367-2','ds0372-2','ds0382-2','sq7070319-1','sq7070781-3','sq8438915-5']
os.makedirs('tmp-train/smt-gate/refs', exist_ok=True)
exe = 'converter/assembly-serialize/target/release/assembly-serialize.exe'
for pid in dev:
    score, page = pid.rsplit('-', 1)
    xml = 'data-gen/score-corpus/gate20/ground-truth/%s.musicxml' % score
    out = 'tmp-train/smt-gate/refs'
    r = subprocess.run([exe, 'bekern', '--input', xml, '--out', out, '--page', page, '--stem', pid],
                       capture_output=True, text=True)
    status = 'OK' if r.returncode == 0 else 'FAIL'
    print(pid, status, (r.stdout.strip() + ' ' + r.stderr.strip())[:160])

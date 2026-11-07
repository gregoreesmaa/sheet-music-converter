"""Classify WHY each dev-probe blocked page fails the frozen bekern procedure.

Dev pages only. Writes nothing to the frozen probe dir: bekern --out goes
to a spike-local dir. Error text decides pagination-blocked ("no page N")
vs encoding-blocked (anything else, e.g. untypeable gaps).
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
BEKERN = os.path.join("converter", "assembly-serialize", "target",
                       "release", "assembly-serialize.exe")
GT = os.path.join("data-gen", "score-corpus", "gate20", "ground-truth")
OUT = os.path.join(HERE, "refs_diag")
os.makedirs(OUT, exist_ok=True)

# (score, gate page id, page number) — dev-probe blocked songs only.
CASES = [("ds0091", "ds0091-3", 3), ("ds0091", "ds0091-5", 5),
         ("ds0198", "ds0198-2", 2), ("ds0324", "ds0324-7", 7),
         ("ds0364", "ds0364-3", 3), ("ds0366", "ds0366-3", 3),
         ("ds0367", "ds0367-2", 2), ("ds0372", "ds0372-2", 2),
         ("ds0382", "ds0382-2", 2)]

for score, pid, page in CASES:
    p = subprocess.run(
        [BEKERN, "bekern", "--input", os.path.join(GT, score + ".musicxml"),
         "--out", OUT, "--page", str(page), "--stem", "diag-" + pid],
        capture_output=True, text=True)
    err = (p.stderr.strip() or p.stdout.strip()).splitlines()
    tail = err[-1][-200:] if err else "rc=%d" % p.returncode
    kind = ("PAGINATION" if "no page %d" % page in tail else
            "ENCODING-OR-OTHER")
    print("%-10s rc=%d %-18s %s" % (pid, p.returncode, kind, tail))

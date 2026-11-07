"""Determinism check: re-engrave ds0372, compare measure spans + xml ids."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.path.join(HERE, ".venv", "Scripts", "python.exe")
GT = os.path.join("data-gen", "score-corpus", "gate20", "ground-truth",
                  "ds0372.musicxml")
RERUN = os.path.join(HERE, "ds0372.rerun.json")

p = subprocess.run(
    [VENV_PY, os.path.join(HERE, "engrave_worker.py"), GT, RERUN],
    capture_output=True, text=True)
if p.returncode != 0:
    sys.exit("rerun failed:\n" + p.stderr[-500:])
a = json.load(open(os.path.join(HERE, "ds0372.map.json"), encoding="utf-8"))
b = json.load(open(RERUN, encoding="utf-8"))
os.remove(RERUN)


def spans(m):
    return [[(s["id"], [x["ordinal"] for x in s["measures"]])
             for s in p["systems"]] for p in m["pages"]]


print("page_count:", a["page_count"], b["page_count"])
print("spans+ids identical:", spans(a) == spans(b))

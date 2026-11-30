"""Iter16 triage of queue.json: mark Iter13/14-baseline experiments SUPERSEDED and
re-prioritize the ones that inform Iter 16 (run once; idempotent)."""
import json
import re

P = "experiments/overnight_queue/queue.json"
q = json.load(open(P))
SUP = (r"ov-18|ov-25|ov-40|ov-41|ov-42|i13-0[1237-9]-|i13-1[3-5]-|i13-19|i13-2[0-4]-|i13-16b|ov-33b|"
       r"ablation-vir-router|academic-|vjepa21|exp4b|ov-15b|i14-08|i14-09|i14-12|i14-15|i15-0[156]-")
WHY = {
    "i14-12": "Direct NS-metric GRPO tied to Iter14 ckpt; RL too large for proxy; NS harness/NC findings changed in Iter15.",
    "i14-08": "RISM self-train flywheel designed on Iter14; Iter16 data fixes cover pseudo-label growth.",
    "i14-09": "Stale RUNNING (Colab session dead); V-JEPA pretrain superseded by Iter15 strip-warmup/full-page recipe.",
}
DEFAULT = ("Architecture/baseline/deployment/RL experiment designed for Iter13/14 baseline; made obsolete by "
           "Iter15 pro200m full-page results (HW bottleneck = bag-to-sequence ordering + data mix, not "
           "encoder/arch/quant). Does not inform Iter16.")
TOP = ["ov-29", "ov-26", "ov-23", "ov-28", "i13-30", "ov-27", "i13-29", "ov-30", "i13-28"]
SECOND = ["i14-13", "i14-10", "i14-11", "i15-07"]
for e in q:
    k = e["id"]
    if e["status"] in ("QUEUED", "FAILED", "RUNNING", "BLOCKED") and re.search(SUP, k) and "praig" not in k and "legato" not in k:
        e["status"] = "SUPERSEDED"
        e["superseded_reason"] = next((v for kk, v in WHY.items() if kk in k), DEFAULT)
        continue
    for lst, base in ((TOP, 1), (SECOND, 20)):
        for i, tag in enumerate(lst):
            if "-" + tag + "-" in k and e["status"] in ("QUEUED", "FAILED", "RUNNING"):
                e["status"] = "QUEUED"
                e["priority"] = base + i
                e["wave"] = 20
                for f in ("returncode", "started_at", "completed_at", "session", "log_path", "elapsed_sec", "blocked_by"):
                    e.pop(f, None)
                e["iter16_triage"] = "informs Iter16 (loss/aug/data-mix/optimizer/ordering)"
json.dump(q, open(P, "w"), indent=2)
open(P, "a").write("\n")
from collections import Counter
print(Counter(e["status"] for e in q))

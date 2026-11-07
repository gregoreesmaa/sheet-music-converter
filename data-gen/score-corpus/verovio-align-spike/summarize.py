"""Spike-report summarizer (stdlib; reads spike_report.json + maps)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(HERE, "spike_report.json"), encoding="utf-8"))
m = json.load(open(os.path.join(HERE, "ds0372.map.json"), encoding="utf-8"))
print("ds0372 verovio pages:", m["page_count"], "measures:", m["score_measures"])
for p in m["pages"]:
    for s in p["systems"]:
        print("  vpage", p["page"], "sys", s["id"],
              [x["ordinal"] for x in s["measures"]])
print("layout ds0372-1:", r["layout_anchor"].get("ds0372-1"))
print("layout ds0372-2:", r["layout_anchor"].get("ds0372-2"))
print("song:", json.dumps(r["song"], indent=1))
print("h1 boundaries:")
for pid, h in r["h1"].items():
    rows = h["verovio_system_rows"]
    starts = {x["start"] for x in rows} | {1}
    ends = {x["end"] for x in rows}
    fz = h["frozen_span"]
    print(" ", pid, "frozen", (fz["start"], fz["end"]),
          "start_coin", fz["start"] in starts or fz["start"] == 1,
          "end_coin", h["end_boundary_coincides"])

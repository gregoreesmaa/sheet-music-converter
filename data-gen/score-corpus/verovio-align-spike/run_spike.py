"""Verovio alignment spike driver (stdlib only — never imports verovio).

Verovio is contacted ONLY as an offline subprocess (engrave_worker.py),
keeping LGPL-3.0 code behind a process boundary: never linked into any
Rust crate, never imported here. Same posture as the MuseScore binary
backend. See LICENSE-NOTE.md.

Scope (protocol): dev-probe pages ONLY. Test-probe pages are never read,
evaluated, or reported. Gate manifest/reports are never modified; all
outputs go to this spike dir (beside gate20) via tmp+rename.

Procedure under test:
  H0: verovio page k == MuseScore render page k (exact measure-span match).
  H1: verovio system breaks are a refinement of render page breaks, so a
      rendered page = consecutive verovio systems matched by bar count;
      rendered-page bar counts come from layout-staff on the render PNG.
"""
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER_PY = os.path.join(HERE, "engrave_worker.py")
VENV_PY = os.path.join(HERE, ".venv", "Scripts", "python.exe")
BEKERN = os.path.join("converter", "assembly-serialize", "target",
                       "release", "assembly-serialize.exe")
LAYOUT = os.path.join("converter", "layout-staff", "target",
                       "release", "layout-staff.exe")
GT = os.path.join("data-gen", "score-corpus", "gate20", "ground-truth")
CLEAN = os.path.join("data-gen", "score-corpus", "gate20", "clean")
BIG500 = os.path.join("data-gen", "score-corpus", "big500-renders")

# Dev-probe pages ONLY (test-probe stays sealed).
# NOTE (protocol incident): ds0368 was first attempted without checking its
# split; ds0368-2 is TEST-probe. All ds0368 artifacts were deleted and no
# ds0368-derived number is used below. One-song spike pivoted to ds0372
# (dev-probe page ds0372-2, zero XML page breaks, 2 render pages).
DEV_SONG = ("ds0372", ["ds0372-2"])
DEV_QUARTETS = {
    "sq7070319": ["sq7070319-1"],
    "sq7070781": ["sq7070781-3"],
    "sq8438915": ["sq8438915-5"],
}


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def write_json(path, obj):
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def engrave(score):
    """Run the verovio worker subprocess; return the measure map."""
    src = os.path.join(GT, score + ".musicxml")
    out = os.path.join(HERE, score + ".map.json")
    rc, log = run([VENV_PY, WORKER_PY, src, out])
    if rc != 0:
        raise SystemExit("worker failed on %s:\n%s" % (score, log))
    with open(out, encoding="utf-8") as f:
        return json.load(f)


def frozen_spans(score):
    """Faithful mirror of assembly-serialize page_breaks(): per-part measure
    ordinals; <print new-page=yes page-number=N> (default N=1); first
    occurrence per page number across parts wins; starts at [(1,1)]."""
    tree = ET.parse(os.path.join(GT, score + ".musicxml"))
    out = [[1, 1]]
    seen = {1}
    for part in tree.getroot().iter("part"):
        for i, meas in enumerate(list(part.findall("measure"))):
            ordinal = i + 1
            for pr in meas.findall("print"):
                if pr.get("new-page") == "yes":
                    try:
                        n = int((pr.get("page-number") or "1").strip())
                    except ValueError:
                        n = 1
                    n = max(1, n)
                    if n not in seen:
                        seen.add(n)
                        out.append([n, ordinal])
    spans = {}
    for k, (pg, start) in enumerate(out):
        end = out[k + 1][1] - 1 if k + 1 < len(out) else None
        spans[str(pg)] = {"start": start, "end": end, "bars": None
                           if end is None else end - start + 1}
    return {"breaks": out, "spans": spans,
            "score_measures": max((s["end"] or 0) for s in spans.values())}


def verovio_page_spans(m):
    """H0 spans: verovio page k -> ordinal range (score order)."""
    spans = {}
    for pg in m["pages"]:
        ords = [x["ordinal"] for s in pg["systems"] for x in s["measures"]
                if x["ordinal"] is not None]
        if ords:
            spans[str(pg["page"])] = {"start": min(ords), "end": max(ords),
                                      "bars": len(ords)}
    return spans


def system_table(m):
    """Flat system list: [(page, sys_idx, start, end)] in score order."""
    rows = []
    for pg in m["pages"]:
        for i, s in enumerate(pg["systems"]):
            ords = [x["ordinal"] for x in s["measures"]
                    if x["ordinal"] is not None]
            if ords:
                rows.append({"vpage": pg["page"], "sys": i,
                             "start": min(ords), "end": max(ords)})
    return rows


def slice_musicxml(score, start, end, dst):
    tree = ET.parse(os.path.join(GT, score + ".musicxml"))
    for part in tree.getroot().iter("part"):
        for i, meas in enumerate(list(part.findall("measure"))):
            if not (start <= i + 1 <= end):
                part.remove(meas)
    tmp = dst + ".tmp%d" % os.getpid()
    tree.write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, dst)


def bekern_page1(slice_path, stem, outdir):
    os.makedirs(outdir, exist_ok=True)
    rc, log = run([BEKERN, "bekern", "--input", slice_path,
                   "--out", outdir, "--page", "1", "--stem", stem])
    if rc != 0:
        return {"parses": False, "log_tail": log[-300:]}
    with open(os.path.join(outdir, stem + "-bekern.txt"),
              encoding="utf-8") as f:
        toks = f.read().split()
    return {"parses": True, "tokens": len(toks),
            "bars": toks.count("bar"), "log_tail": log[-200:]}


def layout_bars(png, stem):
    """layout-staff on a render PNG (read-only); outputs quarantined here."""
    d = os.path.join(HERE, "layout_" + stem)
    os.makedirs(d, exist_ok=True)
    rc, log = run([LAYOUT, "--input", png, "--out-dir", d])
    if rc != 0:
        return {"ok": False, "log_tail": log[-300:]}
    base = os.path.splitext(os.path.basename(png))[0] + "_layout.json"
    with open(os.path.join(d, base), encoding="utf-8") as f:
        doc = json.load(f)
    sysbars = [len(s.get("barlines", [])) for s in doc.get("systems", [])]
    return {"ok": True, "systems": len(sysbars),
            "barlines_per_system": sysbars,
            "barlines_total": sum(sysbars),
            "staff_space_px": doc.get("staff_space_px")}


def main():
    report = {"h0": {}, "h1": {}, "song": {}, "layout_anchor": {}}

    # --- Quartet validation (dev pages only) ---
    for score, pages in DEV_QUARTETS.items():
        m = engrave(score)
        fr = frozen_spans(score)
        h0 = verovio_page_spans(m)
        vrows = system_table(m)
        for pid in pages:
            k = pid.split("-")[-1]  # render page number
            fz = fr["spans"][k]
            h0s = h0.get(k)
            agree_h0 = (h0s is not None and h0s["start"] == fz["start"]
                        and h0s["end"] == fz["end"])
            # H1: any verovio system boundary exactly at the frozen page
            # end (refinement check); segment = systems covering [start..end].
            bounds = {r["end"] for r in vrows}
            h1_boundary = fz["end"] in bounds
            seg = [r for r in vrows
                   if r["end"] >= fz["start"] and r["start"] <= fz["end"]]
            exact_cover = (seg and seg[0]["start"] == fz["start"]
                           and seg[-1]["end"] == fz["end"])
            lay = layout_bars(os.path.join(CLEAN, pid + ".png"), pid)
            report["h0"][pid] = {
                "frozen_span": fz, "verovio_page_span": h0s,
                "verovio_page_count": m["page_count"],
                "agree_exact": agree_h0}
            report["h1"][pid] = {
                "frozen_span": fz,
                "verovio_system_rows": vrows,
                "end_boundary_coincides": h1_boundary,
                "exact_cover": exact_cover}
            report["layout_anchor"][pid] = lay

    # --- One-song spike: ds0372 (no XML breaks; render has 2 pages) ---
    score = "ds0372"
    m = engrave(score)
    vrows = system_table(m)
    # Render-page bar anchors from the big500 render copies (same bytes as
    # gate clean dev PNGs; keeps even read-only contact off the frozen dir).
    anchors = {}
    for p in ("ds0372-1", "ds0372-2"):
        anchors[p] = layout_bars(os.path.join(BIG500, p + ".png"), p)
    report["layout_anchor"]["ds0372-1"] = anchors["ds0372-1"]
    report["layout_anchor"]["ds0372-2"] = anchors["ds0372-2"]
    # H1 segmentation: assign consecutive verovio systems to render pages
    # by matching rendered barline totals (song scenario: no frozen spans).
    pred = {}
    si = 0
    ok_seg = True
    for p in ("ds0372-1", "ds0372-2"):
        need = anchors[p].get("barlines_total") if anchors[p]["ok"] else None
        if need is None:
            ok_seg = False
            break
        acc = []
        while si < len(vrows) and sum(r["end"] - r["start"] + 1
                                      for r in acc) < need:
            acc.append(vrows[si])
            si += 1
        got = sum(r["end"] - r["start"] + 1 for r in acc)
        pred[p] = {"systems": acc, "want_bars": need, "got_bars": got,
                   "span": [acc[0]["start"], acc[-1]["end"]] if acc else None,
                   "match": got == need}
        ok_seg = ok_seg and got == need
    report["song"]["segmentation"] = {"predicted": pred, "clean": ok_seg}
    # Slice + bekern-parse each predicted span.
    for p in ("ds0372-1", "ds0372-2"):
        sp = pred[p]["span"]
        if not sp:
            report["song"][p] = {"bekern": {"parses": False}}
            continue
        sl = os.path.join(HERE, "%s_slice_%d-%d.musicxml" % (p, sp[0], sp[1]))
        slice_musicxml(score, sp[0], sp[1], sl)
        b = bekern_page1(sl, p + "-spike",
                         os.path.join(HERE, "refs_" + score))
        b["span"] = sp
        b["span_bars_match_render"] = (
            b.get("bars") == anchors[p].get("barlines_total"))
        report["song"][p] = {"bekern": b}

    report["meta"] = {"worker": "engrave_worker.py (subprocess only)",
                      "verovio": m.get("verovio_version"),
                      "options": None}
    write_json(os.path.join(HERE, "spike_report.json"), report)
    print(json.dumps(report, indent=1)[:4000])


if __name__ == "__main__":
    main()

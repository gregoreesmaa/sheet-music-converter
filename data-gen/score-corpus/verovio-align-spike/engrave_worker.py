"""Verovio engraving worker — the ONLY spike file that touches Verovio.

Runs as an OFFLINE SUBPROCESS (spawned by align.py); Verovio is LGPL-3.0,
so it is never linked into any Rust crate and never imported by the
driver. Same posture as the MuseScore binary backend: an external
engraver binary-equivalent behind a process boundary. See LICENSE-NOTE.md.

Usage: worker_python engrave_worker.py INPUT.musicxml OUT.json
Writes OUT.json atomically (tmp + rename). Deterministic for a fixed
verovio version + options + input (recorded in the output).
"""
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

OPTIONS = {
    "scale": 100,
    "pageWidth": 2100,
    "pageHeight": 2970,
    "header": "none",
    "footer": "none",
    # Deterministic xml ids (content checksums, not per-run randoms), so
    # maps are byte-stable across runs for fixed version+options+input.
    "xmlIdChecksum": True,
}

SVG_NS = "{http://www.w3.org/2000/svg}"


def main(inp, out):
    import verovio

    tk = verovio.toolkit(False)
    tk.setResourcePath(os.path.join(os.path.dirname(verovio.__file__), "data"))
    tk.setOptions(dict(OPTIONS))
    if not tk.loadFile(inp):
        raise SystemExit("verovio: load failed for %s" % inp)
    version = tk.getVersion()
    npages = tk.getPageCount()

    # MEI document order gives the score-ordered measure ordinal + id->n.
    mei = ET.fromstring(tk.getMEI().encode("utf-8"))
    ns = {"m": "http://www.music-encoding.org/ns/mei"}
    order = []  # xml:id in score order
    id_to_n = {}
    for i, m in enumerate(mei.findall(".//m:measure", ns), start=1):
        xid = m.get("{http://www.w3.org/XML/1998/namespace}id") or m.get("id")
        order.append(xid)
        id_to_n[xid] = {"ordinal": i, "n": m.get("n")}
    ord_of = {xid: i + 1 for i, xid in enumerate(order)}

    pages = []
    for p in range(1, npages + 1):
        svg = tk.renderToSVG(p, False)
        root = ET.fromstring(svg.encode("utf-8"))
        systems = []
        cur = None
        # Walk in document order tracking the enclosing system <g>.
        stack = [(root, None)]

        def walk(el, cur_sys):
            nonlocal systems
            sys_here = cur_sys
            if el.tag == SVG_NS + "g":
                cls = (el.get("class") or "")
                if "system" in cls.split():
                    sys_here = {"id": el.get("id"), "measures": []}
                    systems.append(sys_here)
                elif cls == "measure" or "measure" in cls.split():
                    xid = el.get("id")
                    if sys_here is None:
                        sys_here = {"id": None, "measures": []}
                        systems.append(sys_here)
                    sys_here["measures"].append(
                        {"id": xid,
                         "ordinal": ord_of.get(xid),
                         "n": (id_to_n.get(xid) or {}).get("n")}
                    )
            for ch in el:
                walk(ch, sys_here)

        walk(root, None)
        pages.append({"page": p, "systems": systems,
                      "svg_bytes": len(svg)})

    doc = {"tool": "verovio-worker", "verovio_version": version,
           "options": OPTIONS, "input": os.path.basename(inp),
           "page_count": npages,
           "score_measures": len(order),
           "unmapped": [s for pg in pages for sy in pg["systems"]
                        for s in [sy] for m in sy["measures"]
                        if m["ordinal"] is None],
           "pages": pages}
    tmp = out + ".tmp%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, out)
    print("verovio-worker: %s -> %s (%d pages, %d measures)"
          % (inp, out, npages, len(order)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

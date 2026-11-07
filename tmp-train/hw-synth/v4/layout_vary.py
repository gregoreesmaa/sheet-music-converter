"""Layout variants of one .mscx score (label-safe: notes untouched).

Levers: staff space (Spatium), horizontal measureSpacing, forced
<LayoutBreak> line breaks at irregular copyist-style intervals, and
handwriting text fonts (Ink Free) for lyrics + title.

Usage: layout_vary.py <in.mscx> <outdir>
Writes ds0002lay_A..F.mscx + manifest.json.
"""
import json
import os
import sys
import xml.etree.ElementTree as ET

HAND_FONT = "Ink Free"

VARIANTS = {
    # name: (spatium, measureSpacing, break_every or None, break_jitter seed)
    "A_base_handtext":   (1.6, 1.00, None, 0),
    "B_small_dense":     (1.3, 1.00, None, 0),
    "C_big_loose":       (2.0, 1.00, None, 0),
    "D_tight_measures":  (1.6, 0.75, None, 0),
    "E_wide_measures":   (1.6, 1.30, None, 0),
    "F_copyist_breaks":  (1.6, 1.00, [5, 8, 6, 9, 7, 4, 8], 0),
}


def set_style(root, tag, value):
    for st in root.iter("Style"):
        el = st.find(tag)
        if el is None:
            el = ET.SubElement(st, tag)
        el.text = str(value)


def hand_text(root):
    for tag in ("lyricsOddFontFace", "lyricsEvenFontFace", "titleFontFace",
                "composerFontFace"):
        set_style(root, tag, HAND_FONT)


def insert_breaks(root, gaps):
    """Force line breaks: walk measures of every staff, break after
    gap[0], gap[1], ... measures cyclically (irregular copyist lines)."""
    staves = [s for s in root.iter("Staff")]
    if not staves:
        return 0
    # Staff[0] is the type-def staff (StaffType only); measure-bearing
    # staff is the one with the most Measure children.
    n = max(len(list(s.iter("Measure"))) for s in staves)
    targets = set()
    pos, i = 0, 0
    while True:
        pos += gaps[i % len(gaps)]
        if pos >= n:
            break
        targets.add(pos)
        i += 1
    count = 0
    for staff in root.iter("Staff"):
        for idx, meas in enumerate(list(staff.iter("Measure"))):
            if idx in targets:
                lb = ET.Element("LayoutBreak")
                t = ET.SubElement(lb, "layoutBreakType")
                t.text = "line"
                meas.insert(0, lb)
                count += 1
    return count


def main(src, outdir):
    os.makedirs(outdir, exist_ok=True)
    manifest = {}
    for name, (sp, ms, gaps, _seed) in VARIANTS.items():
        tree = ET.parse(src)
        root = tree.getroot()
        set_style(root, "Spatium", sp)
        set_style(root, "measureSpacing", ms)
        hand_text(root)
        nb = insert_breaks(root, gaps) if gaps else 0
        stem = "ds0002lay_" + name.split("_")[0]
        path = os.path.join(outdir, stem + ".mscx")
        tree.write(path, encoding="utf-8", xml_declaration=True)
        manifest[name] = {"file": stem + ".mscx", "spatium": sp,
                         "measureSpacing": ms, "breaks": nb}
        print("wrote %s (spatium=%s spacing=%s breaks=%d)"
              % (path, sp, ms, nb), flush=True)
    with open(os.path.join(outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))

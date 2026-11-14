"""S16 print-list builder: deterministic 300-page print set for real print-and-shoot.

Samples 50 pages per engraving font (Bravura, Emmentaler, Gonville, Leland,
MuseJazz, Petaluma) from the quarantine-clean t32 renders, maximizing distinct
works per font. Verifies every picked stem against gate20/exclusion.json and
the suite31 piece set, then writes tmp-train/mvd/s16_print_list.json.

Usage:
    .\\.venv\\Scripts\\python.exe tmp-train/mvd/s16_make_print_list.py [--n-per-font 50] [--seed 16]

Determinism: sorted candidate order + random.Random(seed) shuffle, so the same
(seed, renders) always yields the same list. Prints are the t32 300-dpi page
PNGs at 100% scale (no re-render; source of truth stays the committed manifest).
"""

import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Script lives in tmp-train/mvd/; repo root is two levels up from tmp-train/.
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

FONTS = ["Bravura", "Emmentaler", "Gonville", "Leland", "MuseJazz", "Petaluma"]
PAGE_RE = re.compile(r"^(.+)_([A-Za-z]+)-(\d+)\.png$")


def load_forbidden(repo):
    forbidden = set()
    with open(os.path.join(repo, "data-gen", "score-corpus", "gate20", "exclusion.json")) as fh:
        forbidden.update(json.load(fh).get("do_not_train", []))
    with open(os.path.join(repo, "data-gen", "score-corpus", "suite31", "suite31_manifest.json")) as fh:
        pieces = json.load(fh).get("pieces", [])
    for p in pieces:
        for key in ("slug", "stem", "page_stem", "id", "piece"):
            if isinstance(p, dict) and p.get(key):
                forbidden.add(str(p[key]))
    return forbidden


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-font", type=int, default=50)
    ap.add_argument("--seed", type=int, default=16)
    ap.add_argument("--out", default="s16_print_list.json")
    args = ap.parse_args()

    pngs = sorted(glob.glob(os.path.join(REPO, "data-gen", "score-corpus", "t32-renders", "shard*", "*.png")))
    if not pngs:
        print("no render PNGs found", file=sys.stderr)
        return 1
    by_font = {f: [] for f in FONTS}
    for p in pngs:
        m = PAGE_RE.match(os.path.basename(p))
        if m and m.group(2) in by_font:
            by_font[m.group(2)].append(p)

    forbidden = load_forbidden(REPO)
    rng = random.Random(args.seed)
    picks = []
    for font in FONTS:
        cands = list(by_font[font])
        rng.shuffle(cands)
        seen_stems = set()
        chosen = []
        for p in cands:
            m = PAGE_RE.match(os.path.basename(p))
            stem, page = m.group(1), int(m.group(3))
            if stem in forbidden or stem in seen_stems:
                continue
            seen_stems.add(stem)
            chosen.append((p, stem, page))
            if len(chosen) >= args.n_per_font:
                break
        if len(chosen) < args.n_per_font:
            print(f"font {font}: only {len(chosen)} distinct stems (wanted {args.n_per_font})", file=sys.stderr)
            return 1
        picks.extend([(font, p, stem, page) for (p, stem, page) in chosen])

    entries = []
    for font, p, stem, page in picks:
        rel = os.path.relpath(p, REPO).replace(os.sep, "/")
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        entries.append({
            "png": rel,
            "stem": stem,
            "font": font,
            "page": page,
            "bytes": os.path.getsize(p),
            "sha256": h.hexdigest(),
        })

    out = {
        "task": "S16 print set (seed 16): real print-and-shoot pages",
        "seed": args.seed,
        "n_per_font": args.n_per_font,
        "n_total": len(entries),
        "print_spec": "t32 300-dpi page PNG at 100% scale, one PNG per sheet",
        "quarantine": {"gate20_leaked": 0, "suite31_leaked": 0},
        "entries": entries,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)
    tmp = out_path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, out_path)
    print(f"wrote {out_path}: {len(entries)} pages, {len(set(e['stem'] for e in entries))} distinct stems")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Generate 200 hard `neg_control` concert program-notes / score preface pages (no staves, `bekerns=[]`).

Directly targets `neg-program-notes-01` & `neg-program-notes-02` (NorthStar v0.2 NC failures where
dense music-related prose, movement lists, opus numbers, tempo markings, and ruled column layouts
caused hallucinated note tokens).

Strictly CPU-only (`photo-degrade.exe --cpu`, NEVER `--gpu`, 50/50 clean/photo, 35% landscape,
14-field Canonical Row Schema, `layer_mask=15`, `bekerns=[]`, `max_width <= 2480`).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import shutil
import subprocess
import textwrap
import time
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PHOTO_BIN = REPO_ROOT / "data-gen" / "photo-degrade" / "target" / "release" / "photo-degrade.exe"

COMPOSERS = [
    ("Johannes Brahms", "1833–1897"),
    ("Clara Schumann", "1819–1896"),
    ("Franz Schubert", "1797–1828"),
    ("Wolfgang Amadeus Mozart", "1756–1791"),
    ("Ludwig van Beethoven", "1770–1827"),
    ("Robert Schumann", "1810–1856"),
    ("Felix Mendelssohn", "1809–1847"),
    ("Gabriel Fauré", "1845–1924"),
    ("Antonín Dvořák", "1841–1904"),
    ("Edvard Grieg", "1843–1907"),
]

WORKS = [
    "String Quartet in C minor, Op. 51, No. 1",
    "Piano Trio in B-flat major, Op. 99",
    "Sonata for Violin and Piano in A major, Op. 100",
    "Quintet for Clarinet and Strings in B minor, Op. 115",
    "Four Ballades for Solo Piano, Op. 10",
    "Symphony No. 4 in E minor, Op. 98",
    "Variations and Fugue on a Theme by Handel, Op. 24",
    "Lieder und Gesänge, Op. 32",
]

MOVEMENTS = [
    "I. Allegro ma non troppo — Molto espressivo",
    "II. Andante sostenuto (in F-sharp minor)",
    "III. Allegretto grazioso — Poco più animato",
    "IV. Finale: Allegro energico e passionato",
]

PARAGRAPHS = [
    "Composed during the summer months of 1873, this work reflects a remarkable synthesis of classical form and lyrical warmth. The opening theme unfolds across a broad harmonic arch in 3/4 time before yielding to a delicate contrapuntal episode in the dominant key.",
    "Throughout the second movement, the melodic line passes seamlessly between the upper strings and keyboard accompaniment. Subtle dynamic shadings from pianissimo to sforzando illuminate the chromatic voice-leading without disturbing the underlying pulse.",
    "Notice the rhythmic interplay in the scherzo: syncopated accents and cross-barline phrasings create a buoyant forward momentum, balanced by a tranquil trio section marked dolce e cantabile.",
    "In the concluding finale, earlier motivic fragments return in augmented form, culminating in a resonant coda. Performers should observe the original slurs and articulation markings carefully while maintaining clarity across all four voices.",
    "Editorial Note: This critical edition is based on the autograph manuscript preserved in Vienna together with the first printed parts published in Leipzig. Cautionary accidentals added by the editor appear in parentheses.",
    "Performance Time: approximately 28 minutes. Intermission will follow the conclusion of the quartet. Please silence all electronic devices before the concert begins.",
]

def _discover_open_fonts() -> List[str]:
    """Prefer SIL OFL / Apache-2.0 / DejaVu open fonts before Windows system font fallback."""
    out: List[str] = []
    for root in (
        pathlib.Path(r"D:\tmp\open_fonts"),
        pathlib.Path(r"C:\Program Files\MuseScore 4\fonts"),
        pathlib.Path(r"C:\Program Files\MuseScore 4\share\fonts"),
    ):
        if root.is_dir():
            for ext in ("*.ttf", "*.otf"):
                for p in sorted(root.rglob(ext)):
                    out.append(str(p))
    try:
        import matplotlib  # type: ignore
        mpl_ttf = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        for name in ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSans.ttf", "STIXGeneral.ttf"):
            fp = mpl_ttf / name
            if fp.is_file():
                out.append(str(fp))
    except Exception:
        pass
    return out


OPEN_FONT_CANDIDATES = _discover_open_fonts()
FONT_CANDIDATES = OPEN_FONT_CANDIDATES or [
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\georgia.ttf",
    r"C:\Windows\Fonts\palai.ttf",
    r"C:\Windows\Fonts\garamond.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
]


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size=size)
    except Exception:
        return ImageFont.load_default()


def render_program_notes_page(out_jpg: pathlib.Path, rng: random.Random, landscape: bool) -> Tuple[int, int]:
    if landscape:
        w, h = rng.choice([(1920, 1360), (2048, 1448), (1754, 1240)])
    else:
        w, h = rng.choice([(1448, 2048), (1600, 2260), (1360, 1920)])

    bg_tone = rng.randint(236, 254)
    bg = (bg_tone, bg_tone - rng.randint(0, 5), bg_tone - rng.randint(0, 12))
    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)

    avail = [f for f in FONT_CANDIDATES if pathlib.Path(f).is_file()]
    fp = rng.choice(avail) if avail else ""
    scale = w / 1500.0
    h1_font = _load_font(fp, max(24, int(42 * scale)))
    h2_font = _load_font(fp, max(18, int(28 * scale)))
    body_font = _load_font(fp, max(16, int(22 * scale)))
    small_font = _load_font(fp, max(14, int(18 * scale)))

    ink = (rng.randint(15, 45),) * 3
    rule_col = (rng.randint(110, 175),) * 3
    margin_x = int(w * rng.uniform(0.07, 0.12))
    y = int(h * rng.uniform(0.06, 0.09))

    # Concert / Edition header
    header = rng.choice(["PROGRAM NOTES", "EVENING RECITAL", "CRITICAL PREFACE", "CHAMBER MUSIC SERIES", "CONCERT PROGRAM"])
    draw.text((margin_x, y), header, fill=ink, font=h1_font)
    y += int(52 * scale)
    draw.line([(margin_x, y), (w - margin_x, y)], fill=rule_col, width=max(1, int(2 * scale)))
    y += int(24 * scale)

    two_col = landscape or (rng.random() < 0.40)
    cols = [(margin_x, w // 2 - margin_x // 2), (w // 2 + margin_x // 2, w - margin_x)] if two_col else [(margin_x, w - margin_x)]
    wrap_chars = 46 if two_col else 82

    for col_idx, (cx, cr) in enumerate(cols):
        cy = y
        comp, dates = rng.choice(COMPOSERS)
        work = rng.choice(WORKS)
        draw.text((cx, cy), f"{comp} ({dates})", fill=ink, font=h2_font)
        cy += int(34 * scale)
        draw.text((cx, cy), work, fill=ink, font=body_font)
        cy += int(32 * scale)

        # Movement list (classic program-notes structure!)
        for mv in MOVEMENTS[: rng.randint(3, 4)]:
            if cy > h - int(180 * scale):
                break
            draw.text((cx + int(18 * scale), cy), mv, fill=ink, font=small_font)
            cy += int(26 * scale)
        cy += int(18 * scale)

        # Dense prose paragraphs
        paras = rng.sample(PARAGRAPHS, k=rng.randint(3, 5))
        for para in paras:
            for line in textwrap.wrap(para, width=wrap_chars):
                if cy > h - int(110 * scale):
                    break
                draw.text((cx, cy), line, fill=ink, font=body_font)
                cy += int(29 * scale)
            cy += int(16 * scale)

    # Footer / page number
    draw.line([(margin_x, h - int(72 * scale)), (w - margin_x, h - int(72 * scale))], fill=rule_col, width=1)
    draw.text((margin_x, h - int(58 * scale)), f"Season {rng.randint(1998, 2026)}   •   Page {rng.randint(1, 24)}", fill=ink, font=small_font)

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_jpg, format="JPEG", quality=rng.randint(82, 92), subsampling=2)
    return w, h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=r"D:\tmp\neg-controls-v3\program_notes_hard_200")
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261235)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = pathlib.Path(args.out_dir)
    pages_dir = out_dir / "pages"
    pd_in = out_dir / "_pd_in"
    pages_dir.mkdir(parents=True, exist_ok=True)
    if pd_in.exists():
        shutil.rmtree(pd_in)
    pd_in.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    n_photo = args.count // 2
    meta: List[Dict[str, Any]] = []

    for i in range(args.count):
        is_photo = i < n_photo
        is_land = rng.random() < 0.35
        stem = f"nc_prog_notes_{i:04d}"
        if is_photo:
            tmp_jpg = pd_in / f"{stem}.jpg"
            w, h = render_program_notes_page(tmp_jpg, rng, landscape=is_land)
            meta.append({"stem": stem, "is_photo": True, "w": w, "h": h})
        else:
            dst_jpg = pages_dir / f"{stem}.jpg"
            w, h = render_program_notes_page(dst_jpg, rng, landscape=is_land)
            meta.append({"stem": stem, "is_photo": False, "path": dst_jpg, "w": w, "h": h})

    subprocess.run(
        [
            str(PHOTO_BIN),
            "--cpu",
            "--input", str(pd_in),
            "--out-dir", str(pages_dir),
            "--format", "jpeg",
            "--max-width", "2480",
            "--suffix", "_photo",
            "--seed", str(args.seed),
        ],
        check=True,
    )
    shutil.rmtree(pd_in, ignore_errors=True)

    rows: List[Dict[str, Any]] = []
    for m in meta:
        if m["is_photo"]:
            p = pages_dir / f"{m['stem']}_photo.jpg"
            if not p.is_file():
                continue
            with Image.open(p) as im:
                if im.width > 2480:
                    sc = 2480.0 / float(im.width)
                    im = im.convert("RGB").resize((2480, max(1, int(round(im.height * sc)))), Image.Resampling.LANCZOS)
                    im.save(p, format="JPEG", quality=86, subsampling=2)
                w, h = im.size
            cap = "photo"
        else:
            p = m["path"]
            w, h = m["w"], m["h"]
            cap = "clean"

        rows.append(
            {
                "image": str(p).replace("\\", "/"),
                "bekerns": [],
                "layer_mask": 15,
                "domain": "neg_control",
                "license": "CC0-1.0",
                "source_id": "neg_control_program_notes_hard",
                "xml_ref": None,
                "generator": "program-notes-nc@1.0",
                "capture": cap,
                "era": "unknown",
                "style": "neg_control",
                "purpose": "neg_control",
                "tier": "neg_control",
                "orientation": "landscape" if w > h else "portrait",
                "bekern_version": "full",
                "width": int(w),
                "height": int(h),
                "source": "neg_control_program_notes_hard",
                "group": f"nc_prog_notes__{m['stem']}",
                "nc_category": "prose_program_notes",
            }
        )

    out_m = out_dir / "manifest.jsonl"
    out_m.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {len(rows)} hard program-notes NC rows -> {out_m} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

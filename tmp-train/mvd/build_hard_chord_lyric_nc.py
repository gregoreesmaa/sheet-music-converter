#!/usr/bin/env python3
"""Generate 200 hard `neg_control` chord-over-lyric text sheets (no staves, `bekerns=[]`).

Directly targets the sole NorthStar v0.3 NC failure (`nc03-hard-chord-lyric-01`), where
chord-over-lyric sheets with section headers (`[Verse]`, `[Chorus]`) and chord symbols
(`Am7`, `G/B`, `Cmaj7`, `F#m7b5`) caused hallucinated note tokens.

Strictly CPU-only (`photo-degrade.exe --cpu`, NEVER `--gpu`, 50/50 clean/photo, 35% landscape,
14-field Canonical Row Schema, `layer_mask=15`, `bekerns=[]`, `max_width <= 2480`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import shutil
import subprocess
import time
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PHOTO_BIN = REPO_ROOT / "data-gen" / "photo-degrade" / "target" / "release" / "photo-degrade.exe"

CHORDS = [
    "C", "Cmaj7", "C7", "Cm7", "C/E", "C/G", "Cadd9", "Csus4",
    "D", "Dm", "Dm7", "D7", "D/F#", "Dm9", "Dsus4", "Dmaj7",
    "E", "Em", "Em7", "E7", "E7#9", "Em/G", "Eb", "Ebmaj7",
    "F", "Fmaj7", "Fm", "Fm7", "F#m7", "F#m7b5", "F/A", "F/C",
    "G", "G7", "G/B", "Gm7", "G6", "Gsus4", "G13", "Gmaj7",
    "A", "Am", "Am7", "A7", "Am/G", "Asus2", "Abmaj7", "A9",
    "B", "Bm", "Bm7", "B7", "Bbmaj7", "Bb", "Bb/D", "Bdim7",
    "N.C.",
]

SECTIONS = [
    "[Intro]", "[Verse 1]", "[Pre-Chorus]", "[Chorus]",
    "[Verse 2]", "[Bridge]", "[Solo]", "[Outro]", "[Interlude]",
]

LYRIC_LINES = [
    "Walking down the quiet street under amber autumn lights",
    "Hold the cadence steady while the evening fades away",
    "Every silver echo drifts across the harbor tide",
    "Turn the page and listen to the rain against the glass",
    "Somewhere past the valley all the shadows start to clear",
    "Counting out the measures till the morning sun returns",
    "Carry home the melody we sang in wintertime",
    "Footsteps on the wooden floor keep rhythm with the wind",
    "Open up the window let the coastal breeze come in",
    "Memories of summer linger softly in the air",
    "Strings and voices rise together through the narrow hall",
    "Wait another moment before the final curtain falls",
    "Midnight trains are rolling past the distant canyon ridge",
    "Golden lanterns flicker on the old stone river bridge",
    "Keep the tempo gentle as we wander down the lane",
    "Tracing out the harmonies through sunshine and through rain",
]

TITLES = [
    "Autumn Harbor", "Midnight Canyon", "Silver Echoes", "Quiet Street",
    "Winter Melody", "Coastal Breeze", "River Bridge", "Amber Lights",
    "Morning Sun", "Stone Lanterns", "Paper Boats", "Distant Ridge",
    "Evening Tide", "Wooden Floor", "Final Curtain", "Golden Rain",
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
        for name in ("DejaVuSansMono.ttf", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSerif.ttf"):
            fp = mpl_ttf / name
            if fp.is_file():
                out.append(str(fp))
    except Exception:
        pass
    return out


OPEN_FONT_CANDIDATES = _discover_open_fonts()
FONT_CANDIDATES = OPEN_FONT_CANDIDATES or [
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\georgia.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
]


def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size=size)
    except Exception:
        return ImageFont.load_default()


def render_chord_lyric_page(out_png: pathlib.Path, rng: random.Random, landscape: bool) -> Tuple[int, int]:
    if landscape:
        w, h = rng.choice([(1920, 1360), (2048, 1448), (1754, 1240)])
    else:
        w, h = rng.choice([(1448, 2048), (1600, 2260), (1360, 1920)])

    bg_tone = rng.randint(240, 255)
    bg = (bg_tone, bg_tone - rng.randint(0, 4), bg_tone - rng.randint(0, 8))
    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)

    avail_fonts = [f for f in FONT_CANDIDATES if pathlib.Path(f).is_file()]
    body_fp = rng.choice(avail_fonts) if avail_fonts else ""
    chord_fp = rng.choice(avail_fonts) if avail_fonts else ""

    scale = w / 1500.0
    title_font = _load_font(body_fp, max(24, int(44 * scale)))
    meta_font = _load_font(body_fp, max(16, int(24 * scale)))
    sec_font = _load_font(chord_fp, max(18, int(26 * scale)))
    chord_font = _load_font(chord_fp, max(17, int(24 * scale)))
    lyric_font = _load_font(body_fp, max(17, int(24 * scale)))

    ink = (rng.randint(15, 45),) * 3
    chord_ink = (rng.randint(10, 40), rng.randint(20, 60), rng.randint(70, 130)) if rng.random() < 0.45 else ink
    margin_x = int(w * rng.uniform(0.06, 0.11))
    y = int(h * rng.uniform(0.05, 0.08))

    # Title + metadata header (Key, Capo, Tempo — classic chord-sheet confounders!)
    title = f"{rng.choice(TITLES)} (No. {rng.randint(1, 99)})"
    draw.text((margin_x, y), title, fill=ink, font=title_font)
    y += int(56 * scale)
    key_str = rng.choice(["C", "G", "D", "A", "E", "F", "Bb", "Am", "Em", "Dm"])
    capo = rng.choice(["Capo 2", "Capo 3", "Capo 4", "No Capo", "Standard Tuning"])
    bpm = rng.randint(68, 148)
    draw.text((margin_x, y), f"Key: {key_str}   |   {capo}   |   Tempo: {bpm} BPM   |   Time: {rng.choice(['4/4', '3/4', '6/8'])}", fill=ink, font=meta_font)
    y += int(42 * scale)
    draw.line([(margin_x, y), (w - margin_x, y)], fill=(170, 170, 170), width=max(1, int(2 * scale)))
    y += int(28 * scale)

    # Optional chord-box / fretboard ASCII or strum-pattern legend (hard confounder!)
    if rng.random() < 0.45:
        strum = rng.choice(["Strumming: D - DU - UDU", "Pattern: D D U U D U", "Chords used: G (320003)  C (x32010)  D (xx0232)  Em (022000)"])
        draw.text((margin_x, y), strum, fill=ink, font=meta_font)
        y += int(36 * scale)

    two_col = landscape or (rng.random() < 0.35)
    cols = [(margin_x, w // 2 - margin_x // 2), (w // 2 + margin_x // 2, w - margin_x)] if two_col else [(margin_x, w - margin_x)]

    for col_x, col_r in cols:
        cy = y
        n_sections = rng.randint(3, 5)
        for s_i in range(n_sections):
            if cy > h - int(160 * scale):
                break
            sec = SECTIONS[(s_i + rng.randint(0, 2)) % len(SECTIONS)]
            draw.text((col_x, cy), sec, fill=ink, font=sec_font)
            cy += int(34 * scale)
            n_lines = rng.randint(3, 5)
            for _ in range(n_lines):
                if cy > h - int(110 * scale):
                    break
                lyric = rng.choice(LYRIC_LINES)
                if two_col and len(lyric) > 42:
                    lyric = lyric[:42].rsplit(" ", 1)[0]
                # Build spaced chord line directly above lyric
                n_ch = rng.randint(2, 4)
                positions = sorted(rng.sample(range(0, max(6, len(lyric) - 4), 4), k=min(n_ch, max(1, (len(lyric) - 4) // 4))))
                chord_chars = [" "] * (len(lyric) + 8)
                for pos in positions:
                    ch = rng.choice(CHORDS)
                    for k_i, ch_c in enumerate(ch):
                        if pos + k_i < len(chord_chars):
                            chord_chars[pos + k_i] = ch_c
                chord_line = "".join(chord_chars).rstrip()
                draw.text((col_x, cy), chord_line, fill=chord_ink, font=chord_font)
                cy += int(27 * scale)
                draw.text((col_x, cy), lyric, fill=ink, font=lyric_font)
                cy += int(35 * scale)
            cy += int(18 * scale)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png, format="JPEG", quality=rng.randint(82, 92), subsampling=2)
    return w, h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=r"D:\tmp\neg-controls-v3\chord_lyric_hard_200")
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261221)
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
        stem = f"nc_chord_lyric_{i:04d}"
        if is_photo:
            tmp_jpg = pd_in / f"{stem}.jpg"
            w, h = render_chord_lyric_page(tmp_jpg, rng, landscape=is_land)
            meta.append({"stem": stem, "is_photo": True, "w": w, "h": h})
        else:
            dst_jpg = pages_dir / f"{stem}.jpg"
            w, h = render_chord_lyric_page(dst_jpg, rng, landscape=is_land)
            meta.append({"stem": stem, "is_photo": False, "path": dst_jpg, "w": w, "h": h})

    # Run photo-degrade.exe --cpu on the 50% photo half (NEVER GPU!)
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
                "source_id": "neg_control_chord_lyric_hard",
                "xml_ref": None,
                "generator": "chord-lyric-nc@1.0",
                "capture": cap,
                "era": "unknown",
                "style": "neg_control",
                "purpose": "neg_control",
                "tier": "neg_control",
                "orientation": "landscape" if w > h else "portrait",
                "bekern_version": "full",
                "width": int(w),
                "height": int(h),
                "source": "neg_control_chord_lyric_hard",
                "group": f"nc_chord_lyric__{m['stem']}",
                "nc_category": "hard_confounder_chord_lyric",
            }
        )

    out_m = out_dir / "manifest.jsonl"
    out_m.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {len(rows)} hard chord-lyric NC rows -> {out_m} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

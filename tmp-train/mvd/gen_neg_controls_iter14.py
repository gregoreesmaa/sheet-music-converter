#!/usr/bin/env python3
"""Generate deterministic synthetic negative-control pages compliant with VARIANCE.md v3 §1.4 & §6.2 (CPU-only).

Produces:
  - <out_dir>/pages/neg_ctrl_0000.jpg .. neg_ctrl_XXXX[_photo].jpg
  - <out_dir>/manifest.jsonl (Canonical 14-Field Row Schema, bekerns=[], layer_mask=15, domain="neg_control")

Category mix (VARIANCE.md v3 §1.4):
  - 32% blank_staves (<= 35%): 1-16 staves, 50/50 printed vs hand-ruled aged paper, 0 pencil markup
  - 32% prose_text   (<= 35%): title pages, program notes, multilingual UTF-8 lyrics/commentary
  - 36% hard_confounder (>= 30%):
      * notebook_grid        (lined/graph/dot-grid/ledger notebooks)
      * chord_lyric_sheet    (guitar chord-diagram fret grids + lyric-only sheets, no staves)
      * table_diagram_chart  (tables, bar/line charts, flowcharts, math/geometry pages)
      * unreadable_glare_blur (extreme defocus/motion blur + blown-out specular glare captures)

Geometry & Capture (VARIANCE.md v3 §1.4 & §4.1):
  - 33% landscape (target 25-40%), 67% portrait across >= 80% (100%) of canonical (H, W) buckets (max_width <= 2480)
  - 50/50 clean vs photo via Rust `photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo`
  - Zero bytes written to C: (temp staging dir defaults to D:\\tmp\\rerender_full\\tmp)
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import io
import json
import math
import random
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PHOTO_DEGRADE_BIN = REPO_ROOT / "data-gen" / "photo-degrade" / "target" / "release" / "photo-degrade.exe"
DEFAULT_TEMP_ROOT = Path(r"D:\tmp\rerender_full\tmp")
MAX_IMAGE_WIDTH = 2480
GENERATOR_ID = "neg_controls_v3@3.0"
DEFAULT_LICENSE = "CC0-1.0"
DEFAULT_SOURCE_ID = "neg_controls_v3"

# Canonical 14 fields required by VARIANCE.md v3 §6.2
CANONICAL_14_FIELDS: Tuple[str, ...] = (
    "image",
    "bekerns",
    "layer_mask",
    "domain",
    "license",
    "source_id",
    "xml_ref",
    "generator",
    "capture",
    "era",
    "style",
    "purpose",
    "tier",
    "orientation",
)

# Canonical (W, H) buckets spanning A5/A4/Letter/B4/Folio across 120-260 DPI (all W <= 2480)
PORTRAIT_BUCKETS: Tuple[Tuple[int, int], ...] = (
    (900, 1270),
    (1050, 1485),
    (1240, 1754),
    (1275, 1650),
    (1488, 2105),
    (1530, 1980),
    (1654, 2339),
    (1754, 2480),
    (1984, 2806),
    (2100, 2970),
)

LANDSCAPE_BUCKETS: Tuple[Tuple[int, int], ...] = (
    (1270, 900),
    (1485, 1050),
    (1650, 1275),
    (1754, 1240),
    (2105, 1488),
    (2339, 1654),
)

ALL_HW_BUCKETS: Tuple[Tuple[int, int], ...] = PORTRAIT_BUCKETS + LANDSCAPE_BUCKETS

def _discover_open_fonts() -> List[str]:
    """Prefer SIL OFL / Apache-2.0 / Bitstream Vera (DejaVu) open fonts before Windows system fonts."""
    out: List[str] = []
    # 1. Dedicated open_fonts dir & MuseScore bundled open fonts (Edwin, Libertinus, Carlito, Leland)
    for root in (
        Path(r"D:\tmp\open_fonts"),
        Path(r"C:\Program Files\MuseScore 4\fonts"),
        Path(r"C:\Program Files\MuseScore 4\share\fonts"),
    ):
        if root.is_dir():
            for ext in ("*.ttf", "*.otf"):
                for p in sorted(root.rglob(ext)):
                    out.append(str(p))
    # 2. Bundled matplotlib DejaVu / STIX open fonts (always present in .venv)
    try:
        import matplotlib  # type: ignore
        mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        for name in (
            "DejaVuSerif.ttf",
            "DejaVuSerif-Bold.ttf",
            "DejaVuSerif-Italic.ttf",
            "DejaVuSans.ttf",
            "DejaVuSans-Bold.ttf",
            "DejaVuSansMono.ttf",
            "STIXGeneral.ttf",
        ):
            fp = mpl_ttf / name
            if fp.is_file():
                out.append(str(fp))
    except Exception:
        pass
    return out


OPEN_FONT_CANDIDATES: List[str] = _discover_open_fonts()

WINDOWS_FONT_CANDIDATES = OPEN_FONT_CANDIDATES + [
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\timesi.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
    r"C:\Windows\Fonts\georgia.ttf",
    r"C:\Windows\Fonts\georgiai.ttf",
    r"C:\Windows\Fonts\georgiab.ttf",
    r"C:\Windows\Fonts\cambria.ttc",
    r"C:\Windows\Fonts\garamond.ttf",
    r"C:\Windows\Fonts\palai.ttf",
    r"C:\Windows\Fonts\pala.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\cour.ttf",
]

# Subset with broad Latin-Extended / Nordic / Baltic / Slavic glyph coverage (open fonts preferred)
UNICODE_FONT_CANDIDATES = OPEN_FONT_CANDIDATES + [
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\times.ttf",
    r"C:\Windows\Fonts\georgia.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\cambria.ttc",
    r"C:\Windows\Fonts\cour.ttf",
]

COMPOSERS = [
    "L. van Beethoven", "W. A. Mozart", "J. S. Bach", "F. Chopin",
    "C. Debussy", "R. Schumann", "F. Schubert", "J. Brahms",
    "F. Mendelssohn", "C. Schumann", "M. Ravel", "A. Dvořák",
    "G. Fauré", "H. Wolf", "J. Haydn", "F. Liszt",
]

TITLES = [
    "SONATA IN C MINOR", "QUATUOR À CORDES", "PRÉLUDES POUR PIANO",
    "LIEDER OHNE WORTE", "NOCTURNES ET BALLADES", "CONCERTO GROSSO",
    "SIX ÉTUDES DE CONCERT", "PARTITA FOR SOLO VIOLIN", "SUITE FRANÇAISE",
    "FANTASIA AND FUGUE", "STRING TRIO IN G MAJOR", "CHAMBER SYMPHONY",
    "VARIATIONS ON AN ORIGINAL THEME", "ALBUMBLÄTTER", "ROMANCES SANS PAROLES",
]

PROGRAM_PARAGRAPHS = [
    "Composed during the winter of 1842, this work exemplifies the lyrical restraint and contrapuntal clarity characteristic of the composer's mature chamber style. The opening movement introduces a brooding principal theme over a quietly pulsing accompaniment, gradually expanding into a luminous second subject in the relative major.",
    "The manuscript sources preserved in the municipal archive reveal several layers of revision, particularly in the transition leading to the recapitulation. Earlier sketches indicate a shorter coda, later expanded to balance the harmonic weight of the central development section.",
    "Performers should observe the distinction between articulated phrasing marks and broader legato slurs. Tempo modifications are intended to arise organically from the harmonic rhythm rather than abrupt agogic shifts.",
    "First performed in Leipzig on 14 November 1843, the piece drew warm praise from contemporary critics for its balanced scoring and idiomatic writing across all registers. The present edition restores original dynamic indications from the autograph fair copy.",
    "Notes on Editorial Practice: Accidentals in parentheses represent cautionary reminders supplied by the editor. Original beaming and page turns have been preserved wherever practical for modern performance.",
    "Movement I (Allegro moderato) establishes a dialogue between upper and lower registers. Movement II (Adagio cantabile) unfolds as a serene ternary aria. Movement III (Scherzo: Vivace) introduces buoyant syncopated rhythms before the Finale (Allegro con brio) brings the cycle to a decisive close.",
]

MULTILINGUAL_PASSAGES: List[Tuple[str, str, List[str]]] = [
    (
        "VORWORT — KRITISCHER BERICHT",
        "Deutsch",
        [
            "Die vorliegende Urtextausgabe stützt sich auf das Autograph sowie auf die überprüfte Erstausgabe aus dem Jahre 1854. Sämtliche Bogensetzungen und dynamischen Angaben folgen getreu der Handschrift.",
            "Über Berg und Tal zieht still die Nacht; im kühlen Schatten ruht der Wald, und leise klingt ein fernes Lied durch Straßen, Gärten und Gemüter.",
            "Anmerkungen zur Aufführungspraxis: Verzierungen sind maßvoll und ohne übermäßige Beschleunigung auszuführen.",
        ],
    ),
    (
        "PRÉFACE — NOTES DE PROGRAMME",
        "Français",
        [
            "Écrite à Paris au printemps de 1891, cette œuvre témoigne d'une sensibilité raffinée où l'harmonie modale s'allie à la clarté classique. Les nuances extrêmes doivent conserver toute leur transparence.",
            "Sous la lumière pâle d'automne, les feuilles dorées glissent lentement vers la rivière calme, tandis que résonne au loin une cloche légère.",
            "L'éditeur a conservé l'orthographe originale des titres ainsi que la ponctuation expressive des poèmes mis en musique.",
        ],
    ),
    (
        "EESSÕNA — KONTSERDIKAVA MÄRKMED",
        "Eesti / Suomi",
        [
            "Käesolev väljaanne koondab 19. ja 20. sajandi alguse koorilaule ning klaveripalu, mille käsikirjad on säilinud arhiivikogudes. Öösel üle vaikse järve kõlab õrn meloodia.",
            "Tähdet loistavat kirkkaasti pohjoisen taivaan alla, kun jäätynyt metsä kuuntelee hiljaista tuulta ja kevään ensimmäisiä ääniä.",
            "Toimetaja märkus: Kõik lisatud ettevaatusmärgid ja tempoviited on esitatud nurksulgudes.",
        ],
    ),
    (
        "UWAGI REDAKCYJNE — POZNÁMKY",
        "Polski / Čeština",
        [
            "Niniejsze wydanie opiera się na rękopisie kompozytora oraz pierwszym druku z 1878 roku. Zachowano oryginalną artykulację, frazowanie oraz wskazówki wykonawcze.",
            "Nad tichým údolím se snáší večerní mlha; přes starý most zní píseň poutníků a hvězdy se odrážejí v klidné řece.",
            "Śpiewacy powinni zwrócić szczególną uwagę na czystość dykcji oraz równomierne prowadzenie oddechu w długich frazach.",
        ],
    ),
    (
        "NOTAS AL PROGRAMA — FORORD",
        "Español / Norsk / Dansk",
        [
            "Compuesta durante la estancia del autor en Andalucía, esta colección evoca el carácter íntimo de la canción popular sin recurrir a citas literales. ¿Qué misterio encierra cada cadencia?",
            "Over fjorden stiger månen sakte, mens bølger slår mot øyas strender og vinden bærer gamle viser gjennom høstnatten.",
            "Udgaven følger komponistens seneste renskrift med nøjagtig gengivelse af foredragsbetegnelser og tekstunderlægning.",
        ],
    ),
]

LYRIC_STANZAS = [
    [
        "1. Through quiet fields the evening breeze",
        "   Moves softly through the willow trees;",
        "   A distant bell across the hill",
        "   Rings out while all the world is still.",
    ],
    [
        "2. The silver stream reflects the sky,",
        "   Where drifting clouds go sailing by;",
        "   And shadows lengthen on the grass",
        "   As golden hours gently pass.",
    ],
    [
        "3. O stay, sweet light, a moment more",
        "   Upon the silent river shore;",
        "   Before the stars begin to gleam",
        "   Above the softly flowing stream.",
    ],
    [
        "4. Then night descends with gentle grace",
        "   To fold the valley in embrace;",
        "   And dreams awaken, calm and deep,",
        "   While weary hearts drift into sleep.",
    ],
]

# Guitar chord voicings: (name, 6-element fret tuple: -1=mute X, 0=open O, >0=fret)
GUITAR_CHORDS: List[Tuple[str, Tuple[int, int, int, int, int, int]]] = [
    ("C", (-1, 3, 2, 0, 1, 0)),
    ("G", (3, 2, 0, 0, 0, 3)),
    ("D", (-1, -1, 0, 2, 3, 2)),
    ("Am", (-1, 0, 2, 2, 1, 0)),
    ("Em", (0, 2, 2, 0, 0, 0)),
    ("F", (1, 3, 3, 2, 1, 1)),
    ("Dm", (-1, -1, 0, 2, 3, 1)),
    ("E7", (0, 2, 0, 1, 0, 0)),
    ("A7", (-1, 0, 2, 0, 2, 0)),
    ("G7", (3, 2, 0, 0, 0, 1)),
    ("Cadd9", (-1, 3, 2, 0, 3, 3)),
    ("Bm7", (-1, 2, 4, 2, 3, 2)),
    ("D7", (-1, -1, 0, 2, 1, 2)),
    ("Fmaj7", (-1, -1, 3, 2, 1, 0)),
]

CHORD_SHEET_VERSES: List[List[Tuple[str, str]]] = [
    [
        ("G             D           Em            C", "Walking down the avenue before the morning rain"),
        ("G             D           C             D", "Listening to the distant whistle of the early train"),
        ("Em            Bm7         C             G", "Every shadow fades away when daylight hits the hill"),
        ("Am            D7          G             G", "Hold the lantern steady while the valley settles still"),
    ],
    [
        ("Am            F           C             G", "Silver moonlight resting on the wooden harbor pier"),
        ("Am            F           G             E7", "Calling out a melody that only seagulls hear"),
        ("Fmaj7         C           Dm            Am", "Turn the compass eastward as the tide begins to rise"),
        ("Dm            E7          Am            Am", "Tracing constellations written bright across the skies"),
    ],
    [
        ("C             G           Am            F", "Autumn leaves are drifting past the quiet garden wall"),
        ("C             G           F             G", "Counting every footstep down the echo of the hall"),
        ("Am            Em          F             C", "Keep a simple rhythm till the winter settles in"),
        ("Dm            G7          C             C", "When the river thaws again the journey will begin"),
    ],
]


def _discover_fonts() -> List[str]:
    return [p for p in WINDOWS_FONT_CANDIDATES if Path(p).is_file()]


def _discover_unicode_fonts() -> List[str]:
    found = [p for p in UNICODE_FONT_CANDIDATES if Path(p).is_file()]
    return found if found else _discover_fonts()


def _load_font(font_paths: Sequence[str], rng: random.Random, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(8, int(size))
    if font_paths:
        for _ in range(3):
            fp = rng.choice(font_paths)
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _make_paper_canvas(
    w: int,
    h: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    aged: bool = False,
) -> Image.Image:
    """Create a pure-white (RGB 252..255, p95=255) or warm-neutral ivory paper canvas matching positive score Lab stats."""
    if aged:
        base_r = rng.randint(249, 255)
        # Keep R >= G >= B with slight warm bias so a* stays >= 0 (no green cast)
        d_rg = rng.randint(0, 2)
        d_gb = rng.randint(0, 3)
        base_g = max(246, base_r - d_rg)
        base_b = max(242, base_g - d_gb)
        noise_std = rng.uniform(0.6, 2.4)
    else:
        # Match clean music renders: pure white RGB (252..255) with p95 == 255
        if rng.random() < 0.85:
            base_r = base_g = base_b = 255
            noise_std = 0.0
        else:
            base_v = rng.randint(252, 255)
            base_r = base_v
            base_g = max(252, base_v - rng.randint(0, 1))
            base_b = max(252, base_g - rng.randint(0, 1))
            noise_std = rng.uniform(0.0, 0.4)

    if noise_std <= 0.05 and not aged:
        return Image.new("RGB", (w, h), (base_r, base_g, base_b))

    arr = np.empty((h, w, 3), dtype=np.float32)
    arr[:, :, 0] = base_r
    arr[:, :, 1] = base_g
    arr[:, :, 2] = base_b

    if noise_std > 0.35:
        sh, sw = max(8, h // 16), max(8, w // 16)
        mottle = np_rng.normal(0.0, noise_std * 0.75, size=(sh, sw)).astype(np.float32)
        mottle_img = Image.fromarray(np.clip(mottle + 128.0, 0, 255).astype(np.uint8), mode="L")
        mottle_up = np.asarray(mottle_img.resize((w, h), Image.BILINEAR), dtype=np.float32) - 128.0
        arr += mottle_up[:, :, None]
        fine = np_rng.normal(0.0, noise_std * 0.30, size=(h, w, 1)).astype(np.float32)
        arr += fine

    if aged:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        grad_x = rng.uniform(-3.5, 3.5) * xx
        grad_y = rng.uniform(-3.5, 3.5) * yy
        vig = -rng.uniform(0.5, 4.5) * (xx * xx + yy * yy)
        arr += (grad_x + grad_y + vig)[:, :, None]

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _normalize_photo_degraded_file(
    img_path: Path,
    rng: random.Random,
    max_width: int = MAX_IMAGE_WIDTH,
    jpeg_quality: int = 88,
) -> Tuple[int, int]:
    """Balance photo-degraded NC border darkness and exposure/contrast variance to match positive pages."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w0, h0 = rgb.size
        # Trim outer dark desk pad on ~68% of photo pages so border_dark spans both cropped scans & desk photos
        if rng.random() < 0.68:
            arr = np.asarray(rgb, dtype=np.uint8)
            gray = arr.mean(axis=2)
            row_ok = (gray > 100).mean(axis=1) > 0.35
            col_ok = (gray > 100).mean(axis=0) > 0.35
            ys = np.where(row_ok)[0]
            xs = np.where(col_ok)[0]
            if len(ys) > h0 * 0.65 and len(xs) > w0 * 0.65:
                y0 = min(int(ys[0]) + int(h0 * rng.uniform(0.005, 0.022)), h0 // 4)
                y1 = max(int(ys[-1]) - int(h0 * rng.uniform(0.005, 0.022)), (3 * h0) // 4)
                x0 = min(int(xs[0]) + int(w0 * rng.uniform(0.005, 0.022)), w0 // 4)
                x1 = max(int(xs[-1]) - int(w0 * rng.uniform(0.005, 0.022)), (3 * w0) // 4)
                if (x1 - x0) > 200 and (y1 - y0) > 200:
                    rgb = rgb.crop((x0, y0, x1, y1))

        # Broaden exposure & contrast spread to overlap both phone-photo renders and bright scanned scores
        arr_f = np.asarray(rgb, dtype=np.float32)
        cur_mean = float(arr_f.mean())
        u_exp = rng.random()
        if u_exp < 0.40:
            target_mean = rng.uniform(182.0, 224.0)
        else:
            target_mean = rng.uniform(225.0, 250.0)
        if cur_mean > 1.0 and abs(cur_mean - target_mean) > 4.0:
            delta = (target_mean - cur_mean) * 0.78
            arr_f = arr_f + delta
        # Slight contrast stretch so ink-vs-paper std matches positive photo/scan pages
        contrast = rng.uniform(1.02, 1.22)
        m_post = float(arr_f.mean())
        arr_f = m_post + (arr_f - m_post) * contrast
        arr_f = np.clip(arr_f, 0.0, 255.0)
        rgb = Image.fromarray(arr_f.astype(np.uint8), mode="RGB")

        w1, h1 = rgb.size
        if w1 > max_width:
            scale_factor = max_width / float(w1)
            h1 = max(1, int(round(h1 * scale_factor)))
            w1 = max_width
            rgb = rgb.resize((w1, h1), Image.Resampling.LANCZOS)

    tmp = img_path.with_suffix(".norm.tmp.jpg")
    rgb.save(tmp, format="JPEG", quality=jpeg_quality, subsampling=2)
    os.replace(tmp, img_path)
    return w1, h1


def _maybe_add_subtle_border(img: Image.Image, rng: random.Random, prob: float = 0.12) -> Image.Image:
    """Match positive scanned-page border darkness (~10-12% of clean pages have subtle dark edge margins)."""
    if rng.random() >= prob:
        return img
    draw = ImageDraw.Draw(img)
    w, h = img.size
    col_v = rng.randint(24, 64)
    col = (col_v, col_v, col_v)
    edges = rng.sample(["top", "bottom", "left", "right"], k=rng.randint(2, 4))
    for edge in edges:
        if edge == "top":
            t = max(2, int(h * rng.uniform(0.012, 0.038)))
            draw.rectangle((0, 0, w, t), fill=col)
        elif edge == "bottom":
            t = max(2, int(h * rng.uniform(0.012, 0.038)))
            draw.rectangle((0, h - t, w, h), fill=col)
        elif edge == "left":
            t = max(2, int(w * rng.uniform(0.012, 0.038)))
            draw.rectangle((0, 0, t, h), fill=col)
        else:
            t = max(2, int(w * rng.uniform(0.012, 0.038)))
            draw.rectangle((w - t, 0, w, h), fill=col)
    return img


def clamp_image_file_max_width(
    img_path: Path,
    max_width: int = MAX_IMAGE_WIDTH,
    jpeg_quality: int = 88,
) -> Tuple[int, int, float]:
    """Hard-clamp an on-disk image to `width <= max_width` (LANCZOS, atomic replace)."""
    with Image.open(img_path) as im:
        w0, h0 = im.size
        if w0 <= max_width:
            return w0, h0, 1.0
        scale_factor = max_width / float(w0)
        new_h = max(1, int(round(h0 * scale_factor)))
        resized = im.convert("RGB").resize((max_width, new_h), Image.Resampling.LANCZOS)
    tmp = img_path.with_suffix(".clamp.tmp.jpg")
    resized.save(tmp, format="JPEG", quality=jpeg_quality, subsampling=2)
    os.replace(tmp, img_path)
    return max_width, new_h, scale_factor


def _draw_foxing(img: Image.Image, rng: random.Random) -> None:
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    for _ in range(rng.randint(3, 12)):
        cx = rng.randint(0, w)
        cy = rng.randint(0, h)
        r = rng.randint(2, max(5, min(w, h) // 90))
        col = (rng.randint(170, 205), rng.randint(155, 190), rng.randint(135, 170), rng.randint(10, 24))
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)


def _draw_hand_ruled_line(
    draw: ImageDraw.ImageDraw,
    x0: int,
    x1: int,
    y_base: float,
    ink: Tuple[int, int, int],
    width: int,
    rng: random.Random,
    phase: float,
    amp: float,
    slope: float,
) -> None:
    """Draw a smooth hand-ruled / rastrum-wobbled horizontal line (no pencil markup)."""
    n_seg = 24
    pts: List[Tuple[float, float]] = []
    span = max(1, x1 - x0)
    freq = rng.uniform(1.0, 2.6)
    jitter = rng.uniform(0.3, 1.1)
    for k in range(n_seg + 1):
        t = k / n_seg
        x = x0 + t * span
        y = y_base + slope * (t - 0.5) * span + amp * math.sin(2.0 * math.pi * freq * t + phase)
        y += rng.uniform(-jitter, jitter)
        pts.append((x, y))
    draw.line(pts, fill=ink, width=width)


def _render_blank_staves(
    w: int,
    h: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    font_paths: Sequence[str],
    aged: bool,
    hand_ruled: bool = False,
) -> Image.Image:
    """Render 1-16 blank 5-line staves (printed or hand-ruled aged paper, 0 pencil markup)."""
    img = _make_paper_canvas(w, h, rng, np_rng, aged=(aged or hand_ruled))
    if hand_ruled and rng.random() < 0.65:
        _draw_foxing(img, rng)
    draw = ImageDraw.Draw(img)

    if hand_ruled:
        ink_r = rng.randint(45, 98)
        ink_g = max(0, ink_r - rng.randint(4, 16))
        ink_b = max(0, ink_g - rng.randint(6, 22))
        ink = (ink_r, ink_g, ink_b)
    else:
        ink_v = rng.randint(15, 62) if aged else rng.randint(0, 32)
        ink = (ink_v, max(0, ink_v - rng.randint(0, 4)), max(0, ink_v - rng.randint(0, 8)))

    scale = min(w, h) / 1400.0
    line_w = max(1, int(round(rng.choice([1, 1, 2, 2]) * max(0.8, scale))))
    margin_l = int(w * rng.uniform(0.06, 0.13))
    margin_r = int(w * rng.uniform(0.06, 0.13))
    x0, x1 = margin_l, w - margin_r

    has_header = rng.random() < 0.30
    top_y = int(h * (0.14 if has_header else rng.uniform(0.06, 0.11)))
    bot_y = int(h * rng.uniform(0.89, 0.94))

    if has_header:
        f_hdr = _load_font(font_paths, rng, size=max(16, int(rng.randint(22, 34) * scale)))
        hdr_text = rng.choice([
            "MANUSCRIPT PAPER",
            "Title: ______________________",
            "No. ____",
            f"Page {rng.randint(1, 32)}",
            "Date: ____________",
        ])
        draw.text((x0, int(h * 0.045)), hdr_text, fill=ink, font=f_hdr)

    # Full 1-16 staff range (VARIANCE.md v3 §1.4)
    if w > h:
        # Landscape: 1-12 staves comfortably, occasionally up to 14
        n_staves = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 14])
    else:
        n_staves = rng.choice([1, 2, 3, 4, 6, 8, 10, 12, 14, 16])

    avail_h = max(120, bot_y - top_y)
    # Compute staff_space so staves never overlap even at 16 staves
    max_sp = max(6.0, (avail_h / max(1, n_staves)) / 7.2)
    min_sp = min(max_sp, max(6.5, 7.5 * scale))
    staff_space = rng.uniform(min_sp, min(max_sp, 18.0 * max(0.8, scale)))
    staff_h = 4.0 * staff_space

    # Optional grouping into grand-staff pairs or 4-staff systems
    group_size = 1
    if n_staves in (4, 6, 8, 10, 12, 16) and rng.random() < 0.35:
        group_size = 2
    elif n_staves in (4, 8, 12, 16) and rng.random() < 0.25:
        group_size = 4

    # Compute y positions for each staff
    y_positions: List[float] = []
    if n_staves == 1:
        y_positions.append(top_y + avail_h * rng.uniform(0.20, 0.55))
    elif group_size == 1:
        span_h = max(1.0, avail_h - staff_h)
        step = span_h / max(1, n_staves - 1)
        for s in range(n_staves):
            y_positions.append(top_y + s * step)
    else:
        n_groups = n_staves // group_size
        intra_gap = staff_space * rng.uniform(2.8, 4.2)
        group_h = group_size * staff_h + (group_size - 1) * intra_gap
        if n_groups == 1:
            g_top = top_y + max(0.0, (avail_h - group_h) * 0.35)
            for k in range(group_size):
                y_positions.append(g_top + k * (staff_h + intra_gap))
        else:
            inter_step = max(group_h + staff_space * 2.0, (avail_h - group_h) / max(1, n_groups - 1))
            if (n_groups - 1) * inter_step + group_h > avail_h:
                scale_f = avail_h / max(1.0, (n_groups - 1) * inter_step + group_h)
                intra_gap *= scale_f
                staff_space = max(5.5, staff_space * scale_f)
                staff_h = 4.0 * staff_space
                group_h = group_size * staff_h + (group_size - 1) * intra_gap
                inter_step = (avail_h - group_h) / max(1, n_groups - 1)
            for g in range(n_groups):
                g_top = top_y + g * inter_step
                for k in range(group_size):
                    y_positions.append(g_top + k * (staff_h + intra_gap))

    draw_left_bar = rng.random() < 0.65
    draw_right_bar = rng.random() < 0.55
    draw_mid_bar = rng.random() < 0.15

    page_slope = rng.uniform(-0.008, 0.008) if hand_ruled else 0.0

    for idx_s, sy in enumerate(y_positions):
        rastrum_phase = rng.uniform(0, 2 * math.pi)
        rastrum_amp = rng.uniform(1.2, 3.2) * scale if hand_ruled else 0.0
        for li in range(5):
            y_line = sy + li * staff_space
            if hand_ruled:
                # Slight per-line independent drift + shared rastrum wobble
                _draw_hand_ruled_line(
                    draw, x0, x1, y_line, ink, line_w, rng,
                    phase=rastrum_phase + rng.uniform(-0.2, 0.2),
                    amp=rastrum_amp,
                    slope=page_slope + rng.uniform(-0.002, 0.002),
                )
            else:
                y_int = int(round(y_line))
                draw.line((x0, y_int, x1, y_int), fill=ink, width=line_w)

        if group_size == 1:
            if draw_left_bar:
                draw.line((x0, int(sy), x0, int(sy + staff_h)), fill=ink, width=line_w + 1)
            if draw_right_bar:
                draw.line((x1, int(sy), x1, int(sy + staff_h)), fill=ink, width=line_w + 1)
            if draw_mid_bar:
                for frac in (0.33, 0.66):
                    xm = int(x0 + (x1 - x0) * frac)
                    draw.line((xm, int(sy), xm, int(sy + staff_h)), fill=ink, width=line_w)

    if group_size > 1:
        for g in range(0, len(y_positions), group_size):
            sy0 = y_positions[g]
            sy1 = y_positions[min(len(y_positions) - 1, g + group_size - 1)] + staff_h
            if draw_left_bar:
                draw.line((x0, int(sy0), x0, int(sy1)), fill=ink, width=line_w + 1)
                draw.line((x0 - 8, int(sy0) - 2, x0, int(sy0)), fill=ink, width=line_w + 1)
                draw.line((x0 - 8, int(sy1) + 2, x0, int(sy1)), fill=ink, width=line_w + 1)
            if draw_right_bar:
                draw.line((x1, int(sy0), x1, int(sy1)), fill=ink, width=line_w + 1)

    if hand_ruled and rng.random() < 0.45:
        bg = img.getpixel((5, 5))
        img = img.rotate(rng.uniform(-1.8, 1.8), resample=Image.BICUBIC, expand=False, fillcolor=bg)

    return img


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur: List[str] = []
    for word in words:
        cand = " ".join(cur + [word])
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur.append(word)
        else:
            lines.append(" ".join(cur))
            cur = [word]
    if cur:
        lines.append(" ".join(cur))
    return lines


def _render_text_page(
    w: int,
    h: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    font_paths: Sequence[str],
    aged: bool,
    subtype: str,
    unicode_fonts: Optional[Sequence[str]] = None,
) -> Image.Image:
    """Render title pages, program notes, lyrics, or multilingual UTF-8 prose."""
    img = _make_paper_canvas(w, h, rng, np_rng, aged=aged)
    if aged and rng.random() < 0.4:
        _draw_foxing(img, rng)
    draw = ImageDraw.Draw(img)

    ink_v = rng.randint(16, 60) if aged else rng.randint(0, 28)
    ink = (ink_v, max(0, ink_v - rng.randint(0, 4)), max(0, ink_v - rng.randint(0, 8)))
    scale = min(w, h) / 1400.0
    margin_x = int(w * rng.uniform(0.09, 0.14))
    max_w = w - 2 * margin_x

    use_fonts = unicode_fonts if (subtype == "multilingual_text" and unicode_fonts) else font_paths

    if rng.random() < 0.45:
        b0 = int(min(w, h) * 0.045)
        draw.rectangle((b0, b0, w - b0, h - b0), outline=ink, width=max(1, int(round(rng.choice([2, 3]) * scale))))
        if rng.random() < 0.6:
            b1 = b0 + max(6, int(12 * scale))
            draw.rectangle((b1, b1, w - b1, h - b1), outline=ink, width=1)

    if subtype == "title_page":
        f_comp = _load_font(use_fonts, rng, size=int(rng.randint(32, 46) * scale))
        f_title = _load_font(use_fonts, rng, size=int(rng.randint(48, 72) * scale))
        f_sub = _load_font(use_fonts, rng, size=int(rng.randint(24, 34) * scale))

        comp = rng.choice(COMPOSERS)
        title = rng.choice(TITLES)
        opus = f"Op. {rng.randint(1, 135)}, No. {rng.randint(1, 6)}"
        pub = rng.choice([
            "LEIPZIG: ARCHIV-VERLAG",
            "PARIS: ÉDITIONS DU NORD",
            "WIEN: DONAU-EDITION",
            "LONDON: THAMES MUSIC PRESS",
            "BERLIN: SPREE-VERLAG",
        ])

        def _draw_centered(y_pos: int, txt: str, fnt: ImageFont.ImageFont) -> None:
            bb = draw.textbbox((0, 0), txt, font=fnt)
            tw = bb[2] - bb[0]
            draw.text((max(margin_x, (w - tw) // 2), y_pos), txt, fill=ink, font=fnt)

        _draw_centered(int(h * 0.17), comp.upper(), f_comp)
        if rng.random() < 0.75:
            y_rule = int(h * 0.25)
            draw.line((int(w * 0.26), y_rule, int(w * 0.74), y_rule), fill=ink, width=2)
            draw.line((int(w * 0.33), y_rule + 8, int(w * 0.67), y_rule + 8), fill=ink, width=1)
        _draw_centered(int(h * 0.34), title, f_title)
        _draw_centered(int(h * 0.45), opus, f_sub)
        if rng.random() < 0.75:
            y_rule2 = int(h * 0.55)
            draw.line((int(w * 0.22), y_rule2, int(w * 0.78), y_rule2), fill=ink, width=2)
        _draw_centered(int(h * 0.77), pub, f_sub)
        _draw_centered(int(h * 0.84), f"Plate No. {rng.randint(1000, 9999)}", f_sub)

    elif subtype == "multilingual_text":
        hdr, lang_tag, passages = rng.choice(MULTILINGUAL_PASSAGES)
        f_hdr = _load_font(use_fonts, rng, size=int(rng.randint(32, 44) * scale))
        f_sub = _load_font(use_fonts, rng, size=int(rng.randint(20, 26) * scale))
        f_body = _load_font(use_fonts, rng, size=int(rng.randint(22, 30) * scale))

        y = int(h * 0.085)
        draw.text((margin_x, y), hdr, fill=ink, font=f_hdr)
        y += int(52 * scale)
        draw.text((margin_x, y), f"[{lang_tag}]", fill=ink, font=f_sub)
        y += int(36 * scale)
        draw.line((margin_x, y, w - margin_x, y), fill=ink, width=2)
        y += int(26 * scale)

        # Optional 2-column layout on landscape
        if w > h and rng.random() < 0.6:
            col_gap = int(w * 0.05)
            col_w = (max_w - col_gap) // 2
            cols_x = [margin_x, margin_x + col_w + col_gap]
            for c_idx, cx in enumerate(cols_x):
                yc = y
                pool = passages if c_idx == 0 else list(reversed(passages))
                for para in pool:
                    for line in _wrap_text(draw, para, f_body, col_w):
                        draw.text((cx, yc), line, fill=ink, font=f_body)
                        yc += int(36 * scale)
                        if yc > int(h * 0.89):
                            break
                    yc += int(22 * scale)
                    if yc > int(h * 0.89):
                        break
        else:
            all_paras = list(passages)
            if rng.random() < 0.5:
                _, _, extra = rng.choice(MULTILINGUAL_PASSAGES)
                all_paras.extend(extra[:2])
            for para in all_paras:
                for line in _wrap_text(draw, para, f_body, max_w):
                    draw.text((margin_x, y), line, fill=ink, font=f_body)
                    y += int(38 * scale)
                    if y > int(h * 0.89):
                        break
                y += int(26 * scale)
                if y > int(h * 0.89):
                    break

    elif subtype == "lyrics":
        f_hdr = _load_font(use_fonts, rng, size=int(rng.randint(34, 46) * scale))
        f_body = _load_font(use_fonts, rng, size=int(rng.randint(23, 32) * scale))
        y = int(h * 0.09)
        draw.text((margin_x, y), rng.choice(TITLES), fill=ink, font=f_hdr)
        y += int(60 * scale)
        if rng.random() < 0.7:
            draw.line((margin_x, y, w - margin_x, y), fill=ink, width=2)
            y += int(28 * scale)
        stanzas = list(LYRIC_STANZAS)
        rng.shuffle(stanzas)
        for st in stanzas[: rng.randint(3, 4)]:
            for line in st:
                draw.text((margin_x + int(18 * scale), y), line, fill=ink, font=f_body)
                y += int(40 * scale)
            y += int(32 * scale)
            if y > int(h * 0.88):
                break

    else:
        f_hdr = _load_font(use_fonts, rng, size=int(rng.randint(34, 46) * scale))
        f_body = _load_font(use_fonts, rng, size=int(rng.randint(21, 29) * scale))
        y = int(h * 0.085)
        hdr = rng.choice(["PROGRAM NOTES", "PREFACE", "EDITORIAL COMMENTARY", "CRITICAL REPORT", "PERFORMANCE NOTES"])
        draw.text((margin_x, y), hdr, fill=ink, font=f_hdr)
        y += int(58 * scale)
        if rng.random() < 0.8:
            draw.line((margin_x, y, w - margin_x, y), fill=ink, width=2)
            y += int(26 * scale)
        paras = list(PROGRAM_PARAGRAPHS)
        rng.shuffle(paras)
        for para in paras[: rng.randint(3, 5)]:
            for line in _wrap_text(draw, para, f_body, max_w):
                draw.text((margin_x, y), line, fill=ink, font=f_body)
                y += int(36 * scale)
                if y > int(h * 0.89):
                    break
            y += int(24 * scale)
            if y > int(h * 0.89):
                break

    return img


def _render_notebook_grid(
    w: int,
    h: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    font_paths: Sequence[str],
    aged: bool,
) -> Image.Image:
    """Hard confounder 1: Lined notebook, square graph grid, dot-grid, or ledger pad (0 music)."""
    img = _make_paper_canvas(w, h, rng, np_rng, aged=aged)
    draw = ImageDraw.Draw(img)
    scale = min(w, h) / 1400.0
    variant = rng.choice(["college_ruled", "graph_grid", "dot_grid", "ledger_pad"])

    # Subtle neutral paper tint for modern legal/engineering pads (keeps b* in [0, 3.0])
    if not aged and rng.random() < 0.20:
        tint = rng.choice([(252, 251, 244), (246, 252, 248), (248, 250, 254)])
        arr = np.asarray(img, dtype=np.float32)
        arr = arr * 0.85 + np.array(tint, dtype=np.float32)[None, None, :] * 0.15
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)

    if variant == "college_ruled":
        line_col = rng.choice([(135, 170, 215), (150, 180, 210), (165, 165, 185)])
        margin_col = (210, 125, 130)
        step = max(22, int(rng.randint(32, 50) * scale))
        top_m = int(h * rng.uniform(0.08, 0.13))
        bot_m = int(h * 0.94)
        for y in range(top_m, bot_m, step):
            draw.line((int(w * 0.03), y, int(w * 0.97), y), fill=line_col, width=1)
        mx = int(w * rng.uniform(0.11, 0.16))
        draw.line((mx, 0, mx, h), fill=margin_col, width=max(1, int(round(1.5 * scale))))
        if rng.random() < 0.5:
            draw.line((mx + max(4, int(5 * scale)), 0, mx + max(4, int(5 * scale)), h), fill=margin_col, width=1)
        # Optional 3-ring punch holes
        if rng.random() < 0.55:
            hr = max(10, int(18 * scale))
            hx = int(w * 0.05)
            for frac in (0.18, 0.50, 0.82):
                hy = int(h * frac)
                draw.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=(215, 215, 215), outline=(140, 140, 140), width=2)

    elif variant == "graph_grid":
        minor_col = rng.choice([(175, 205, 225), (165, 208, 185), (185, 185, 195)])
        major_col = tuple(max(40, c - 45) for c in minor_col)
        cell = max(18, int(rng.randint(24, 42) * scale))
        mx = int(w * 0.05)
        my = int(h * 0.05)
        x_end = w - mx
        y_end = h - my
        idx = 0
        for x in range(mx, x_end + 1, cell):
            col = major_col if (idx % 5 == 0) else minor_col
            lw = 2 if (idx % 5 == 0) else 1
            draw.line((x, my, x, y_end), fill=col, width=lw)
            idx += 1
        idx = 0
        for y in range(my, y_end + 1, cell):
            col = major_col if (idx % 5 == 0) else minor_col
            lw = 2 if (idx % 5 == 0) else 1
            draw.line((mx, y, x_end, y), fill=col, width=lw)
            idx += 1

    elif variant == "dot_grid":
        dot_col = (145, 155, 170)
        cell = max(20, int(rng.randint(28, 46) * scale))
        r = max(1, int(round(2.0 * scale)))
        for y in range(int(h * 0.06), int(h * 0.94), cell):
            for x in range(int(w * 0.06), int(w * 0.94), cell):
                draw.ellipse((x - r, y - r, x + r, y + r), fill=dot_col)

    else:  # ledger_pad
        f_hdr = _load_font(font_paths, rng, size=int(24 * scale))
        ink = (50, 65, 75)
        grid_c = (150, 180, 170)
        top_y = int(h * 0.11)
        bot_y = int(h * 0.93)
        x0, x1 = int(w * 0.06), int(w * 0.94)
        draw.text((x0, int(h * 0.055)), rng.choice(["ACCOUNT LEDGER", "INVENTORY SHEET", "REHEARSAL LOG"]), fill=ink, font=f_hdr)
        draw.rectangle((x0, top_y, x1, bot_y), outline=ink, width=2)
        step = max(24, int(36 * scale))
        for y in range(top_y + step, bot_y, step):
            draw.line((x0, y, x1, y), fill=grid_c, width=1)
        for frac in (0.14, 0.56, 0.72, 0.86):
            cx = int(x0 + (x1 - x0) * frac)
            draw.line((cx, top_y, cx, bot_y), fill=ink, width=1)

    return img


def _draw_chord_box(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    box_w: int,
    box_h: int,
    name: str,
    frets: Tuple[int, int, int, int, int, int],
    font_name: ImageFont.ImageFont,
    font_mark: ImageFont.ImageFont,
    ink: Tuple[int, int, int],
) -> None:
    """Draw a 6-string x 4-fret guitar chord diagram box (visual confounder, NO musical staves)."""
    # Chord title centered above box
    bb = draw.textbbox((0, 0), name, font=font_name)
    tw = bb[2] - bb[0]
    th = bb[3] - bb[1]
    draw.text((x + (box_w - tw) // 2, y - th - int(box_h * 0.24)), name, fill=ink, font=font_name)

    n_strings = 6
    n_frets = 4
    sx_step = box_w / (n_strings - 1)
    fy_step = box_h / n_frets

    # Thick nut bar at top
    draw.line((x, y, x + box_w, y), fill=ink, width=max(3, int(box_h * 0.06)))
    # Horizontal fret wires
    for f in range(1, n_frets + 1):
        fy = int(round(y + f * fy_step))
        draw.line((x, fy, x + box_w, fy), fill=ink, width=max(1, int(box_h * 0.02)))
    # Vertical strings
    for s in range(n_strings):
        sx = int(round(x + s * sx_step))
        draw.line((sx, y, sx, y + box_h), fill=ink, width=max(1, int(box_h * 0.02)))

    # Finger dots + O/X open/mute markers
    dot_r = max(3, int(min(sx_step, fy_step) * 0.28))
    mark_y = y - int(box_h * 0.19)
    for s, fret in enumerate(frets):
        sx = int(round(x + s * sx_step))
        if fret < 0:
            draw.text((sx - dot_r, mark_y), "X", fill=ink, font=font_mark)
        elif fret == 0:
            draw.text((sx - dot_r, mark_y), "O", fill=ink, font=font_mark)
        elif 1 <= fret <= n_frets:
            cy = int(round(y + (fret - 0.5) * fy_step))
            draw.ellipse((sx - dot_r, cy - dot_r, sx + dot_r, cy + dot_r), fill=ink)


def _render_chord_lyric_sheet(
    w: int,
    h: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    font_paths: Sequence[str],
    aged: bool,
) -> Image.Image:
    """Hard confounder 2: Guitar chord-diagram fret grids + lyric-only sheet (NO musical staves)."""
    img = _make_paper_canvas(w, h, rng, np_rng, aged=aged)
    draw = ImageDraw.Draw(img)
    scale = min(w, h) / 1400.0
    ink = (28, 28, 32) if not aged else (55, 48, 42)
    chord_ink = (20, 65, 130) if not aged else (60, 50, 45)

    margin_x = int(w * 0.08)
    f_title = _load_font(font_paths, rng, size=int(40 * scale))
    f_meta = _load_font(font_paths, rng, size=int(22 * scale))
    f_chord = _load_font(font_paths, rng, size=int(24 * scale))
    f_mark = _load_font(font_paths, rng, size=int(16 * scale))
    f_lyric = _load_font(font_paths, rng, size=int(22 * scale))

    y = int(h * 0.06)
    song_title = rng.choice(["EVENING RIVER SONG", "AUTUMN HARBOR", "MORNING TRAIN", "NORTHERN LANTERN", "QUIET VALLEY"])
    draw.text((margin_x, y), song_title, fill=ink, font=f_title)
    y += int(52 * scale)
    meta = f"Key: {rng.choice(['G', 'C', 'Am', 'D'])}   |   Capo {rng.randint(0, 4)}   |   Strum: D  DU  UDU"
    draw.text((margin_x, y), meta, fill=ink, font=f_meta)
    y += int(38 * scale)
    draw.line((margin_x, y, w - margin_x, y), fill=ink, width=2)

    # Row of 5-7 guitar chord boxes
    n_boxes = rng.randint(5, 7) if w > h else rng.randint(4, 6)
    chosen_chords = rng.sample(GUITAR_CHORDS, k=n_boxes)
    avail_w = w - 2 * margin_x
    box_w = min(int(120 * scale), int(avail_w / (n_boxes * 1.45)))
    box_h = int(box_w * 1.15)
    gap = (avail_w - n_boxes * box_w) // max(1, n_boxes - 1)
    y_box = y + int(68 * scale)
    for idx_b, (cname, frets) in enumerate(chosen_chords):
        bx = margin_x + idx_b * (box_w + gap)
        _draw_chord_box(draw, bx, y_box, box_w, box_h, cname, frets, f_chord, f_mark, ink)

    y = y_box + box_h + int(48 * scale)
    verses = list(CHORD_SHEET_VERSES)
    rng.shuffle(verses)

    mono_candidates = [p for p in font_paths if "cour" in p.lower()]
    f_mono = _load_font(mono_candidates or font_paths, rng, size=int(21 * scale))

    for v_idx, verse in enumerate(verses):
        if y > int(h * 0.86):
            break
        label = "[Verse 1]" if v_idx == 0 else ("[Chorus]" if v_idx == 1 else f"[Verse {v_idx}]")
        draw.text((margin_x, y), label, fill=ink, font=f_meta)
        y += int(34 * scale)
        for chord_line, lyric_line in verse:
            if y > int(h * 0.90):
                break
            draw.text((margin_x + int(16 * scale), y), chord_line, fill=chord_ink, font=f_mono)
            y += int(28 * scale)
            draw.text((margin_x + int(16 * scale), y), lyric_line, fill=ink, font=f_lyric)
            y += int(36 * scale)
        y += int(24 * scale)

    return img


def _render_table_diagram_chart(
    w: int,
    h: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    font_paths: Sequence[str],
    aged: bool,
) -> Image.Image:
    """Hard confounder 3: Tabular data, bar/line charts, flowcharts, or math/geometry pages."""
    img = _make_paper_canvas(w, h, rng, np_rng, aged=aged)
    draw = ImageDraw.Draw(img)
    scale = min(w, h) / 1400.0
    ink = (25, 25, 30) if not aged else (55, 48, 42)
    accent = rng.choice([(45, 95, 165), (155, 65, 55), (50, 125, 85), (90, 75, 145)])
    margin_x = int(w * 0.08)

    f_hdr = _load_font(font_paths, rng, size=int(34 * scale))
    f_cell = _load_font(font_paths, rng, size=int(20 * scale))
    f_small = _load_font(font_paths, rng, size=int(16 * scale))

    mode = rng.choice(["table", "bar_line_chart", "flowchart", "math_geometry"])

    if mode == "table":
        y0 = int(h * 0.08)
        draw.text((margin_x, y0), rng.choice(["CONCERT SEASON SCHEDULE", "CATALOG INDEX TABLE", "ACOUSTIC MEASUREMENTS"]), fill=ink, font=f_hdr)
        y_tbl = y0 + int(64 * scale)
        n_cols = rng.randint(4, 6)
        n_rows = rng.randint(10, 18) if h > w else rng.randint(8, 13)
        tbl_w = w - 2 * margin_x
        tbl_h = int(h * 0.78)
        row_h = tbl_h // (n_rows + 1)
        col_w = tbl_w // n_cols

        # Shaded header row
        draw.rectangle((margin_x, y_tbl, margin_x + tbl_w, y_tbl + row_h), fill=(225, 232, 240), outline=ink, width=2)
        headers = ["ID", "Category", "Section", "Count", "Metric", "Status"][:n_cols]
        for c in range(n_cols):
            cx = margin_x + c * col_w
            draw.line((cx, y_tbl, cx, y_tbl + row_h * (n_rows + 1)), fill=ink, width=1)
            draw.text((cx + int(10 * scale), y_tbl + int(row_h * 0.28)), headers[c], fill=ink, font=f_cell)
        draw.line((margin_x + tbl_w, y_tbl, margin_x + tbl_w, y_tbl + row_h * (n_rows + 1)), fill=ink, width=2)

        for r in range(1, n_rows + 1):
            ry = y_tbl + r * row_h
            draw.line((margin_x, ry, margin_x + tbl_w, ry), fill=ink, width=1)
            vals = [
                f"{100 + r}",
                rng.choice(["Strings", "Winds", "Brass", "Hall A", "Hall B", "Archive"]),
                f"Sec-{rng.choice(['I', 'II', 'III', 'IV'])}",
                f"{rng.randint(12, 980)}",
                f"{rng.uniform(1.0, 99.5):.1f}",
                rng.choice(["OK", "DONE", "OPEN", "REV"]),
            ]
            for c in range(n_cols):
                draw.text((margin_x + c * col_w + int(10 * scale), ry + int(row_h * 0.26)), vals[c], fill=ink, font=f_small)
        draw.line((margin_x, y_tbl + (n_rows + 1) * row_h, margin_x + tbl_w, y_tbl + (n_rows + 1) * row_h), fill=ink, width=2)

    elif mode == "bar_line_chart":
        y0 = int(h * 0.07)
        draw.text((margin_x, y0), rng.choice(["QUARTERLY DISTRIBUTION", "FREQUENCY RESPONSE CURVE", "ANNUAL ATTENDANCE"]), fill=ink, font=f_hdr)
        # Plot area
        px0, py0 = int(w * 0.14), int(h * 0.18)
        px1, py1 = int(w * 0.90), int(h * 0.78)
        # Gridlines
        for k in range(6):
            gy = int(py0 + (py1 - py0) * (k / 5.0))
            draw.line((px0, gy, px1, gy), fill=(205, 208, 214), width=1)
            draw.text((px0 - int(65 * scale), gy - int(10 * scale)), f"{(5 - k) * 20}", fill=ink, font=f_small)
        # Axes
        draw.line((px0, py0, px0, py1), fill=ink, width=3)
        draw.line((px0, py1, px1, py1), fill=ink, width=3)

        n_bars = rng.randint(6, 12)
        bar_step = (px1 - px0) / (n_bars + 1)
        pts: List[Tuple[int, int]] = []
        for b in range(n_bars):
            val = rng.uniform(0.15, 0.92)
            bx = int(px0 + (b + 0.65) * bar_step)
            bw = max(8, int(bar_step * 0.55))
            by = int(py1 - val * (py1 - py0))
            draw.rectangle((bx, by, bx + bw, py1), fill=accent, outline=ink, width=2)
            pts.append((bx + bw // 2, max(py0, by - int(25 * scale))))
            draw.text((bx, py1 + int(12 * scale)), f"Q{b + 1}", fill=ink, font=f_small)
        # Overlay trend line
        draw.line(pts, fill=(180, 45, 45), width=max(2, int(3 * scale)))
        for px, py in pts:
            r = max(3, int(5 * scale))
            draw.ellipse((px - r, py - r, px + r, py + r), fill=(180, 45, 45))

    elif mode == "flowchart":
        draw.text((margin_x, int(h * 0.06)), "SYSTEM ARCHITECTURE DIAGRAM", fill=ink, font=f_hdr)
        nodes = [
            (0.50, 0.20, "1. Input Acquisition"),
            (0.28, 0.42, "2a. Normalization"),
            (0.72, 0.42, "2b. Calibration"),
            (0.50, 0.64, "3. Feature Aggregation"),
            (0.50, 0.84, "4. Export & Verification"),
        ]
        bw = int(w * 0.28)
        bh = int(h * 0.10)
        centers: List[Tuple[int, int]] = []
        for fx, fy, label in nodes:
            cx, cy = int(w * fx), int(h * fy)
            centers.append((cx, cy))
            draw.rounded_rectangle(
                (cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2),
                radius=max(6, int(12 * scale)),
                fill=(235, 240, 248),
                outline=ink,
                width=max(2, int(2.5 * scale)),
            )
            bb = draw.textbbox((0, 0), label, font=f_cell)
            draw.text((cx - (bb[2] - bb[0]) // 2, cy - (bb[3] - bb[1]) // 2), label, fill=ink, font=f_cell)
        edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]
        for u, v in edges:
            x1, y1 = centers[u][0], centers[u][1] + bh // 2
            x2, y2 = centers[v][0], centers[v][1] - bh // 2
            draw.line((x1, y1, x2, y2), fill=accent, width=max(2, int(3 * scale)))

    else:  # math_geometry
        draw.text((margin_x, int(h * 0.06)), "APPENDIX B — HARMONIC ANALYSIS EQUATIONS", fill=ink, font=f_hdr)
        y = int(h * 0.16)
        eqs = [
            "f(t) = a_0 / 2 + sum_{n=1}^{N} [ a_n cos(2*pi*n*t/T) + b_n sin(2*pi*n*t/T) ]",
            "X[k] = sum_{m=0}^{M-1} x[m] * exp(-j * 2*pi * k * m / M),   k = 0, 1, ..., M-1",
            "E(x, y) = integral_{Omega} |grad u(x, y)|^2 dx dy + lambda * ||u - u_0||_2^2",
            "det(A - lambda * I) = 0   =>   lambda_1 >= lambda_2 >= ... >= lambda_d > 0",
            "P(A | B) = P(B | A) * P(A) / sum_{i=1}^{K} P(B | A_i) * P(A_i)",
        ]
        for eq in eqs:
            draw.text((margin_x, y), eq, fill=ink, font=f_cell)
            y += int(64 * scale)
            if y > int(h * 0.54):
                break
        # Geometric figure below
        cx, cy = int(w * 0.5), int(h * 0.74)
        rad = int(min(w, h) * 0.14)
        draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=ink, width=2)
        draw.polygon([(cx, cy - rad), (cx - rad, cy + rad), (cx + rad, cy + rad)], outline=accent, width=2)
        draw.line((cx - rad - 40, cy, cx + rad + 40, cy), fill=ink, width=1)
        draw.line((cx, cy - rad - 30, cx, cy + rad + 30), fill=ink, width=1)

    return img


def _render_unreadable_glare_blur(
    w: int,
    h: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    font_paths: Sequence[str],
    aged: bool,
) -> Image.Image:
    """Hard confounder 4: Truly unreadable extreme-blur / blown-out glare / dark-fog capture."""
    base_kind = rng.choice(["staves", "prose", "grid"])
    if base_kind == "staves":
        img = _render_blank_staves(w, h, rng, np_rng, font_paths, aged=aged, hand_ruled=(rng.random() < 0.5))
    elif base_kind == "prose":
        img = _render_text_page(w, h, rng, np_rng, font_paths, aged=aged, subtype="program_notes")
    else:
        img = _render_notebook_grid(w, h, rng, np_rng, font_paths, aged=aged)

    mode = rng.choice(["extreme_defocus", "blown_glare", "motion_shake"])
    scale = min(w, h) / 1400.0

    if mode == "extreme_defocus":
        radius = rng.uniform(11.0, 20.0) * max(0.8, scale)
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))
        # Also wash out contrast slightly
        arr = np.asarray(img, dtype=np.float32)
        mean_v = float(arr.mean())
        arr = mean_v + (arr - mean_v) * rng.uniform(0.25, 0.55)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    elif mode == "blown_glare":
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(5.0, 10.0) * max(0.8, scale)))
        arr = np.asarray(img, dtype=np.float32)
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        cx = rng.uniform(-0.35, 0.35)
        cy = rng.uniform(-0.35, 0.35)
        sx = rng.uniform(0.45, 0.95)
        sy = rng.uniform(0.45, 0.95)
        glare = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        # Blow out 55-85% of the frame toward clipped white
        arr = arr + glare[:, :, None] * rng.uniform(180.0, 260.0)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    else:  # motion_shake: heavy 1D directional smear via shifted averaging
        arr = np.asarray(img, dtype=np.float32)
        n_taps = rng.randint(15, 25)
        dx = rng.choice([-1, 1]) * rng.randint(2, 4)
        dy = rng.randint(-1, 2)
        acc = np.zeros_like(arr)
        for k in range(n_taps):
            acc += np.roll(np.roll(arr, k * dx, axis=1), k * dy, axis=0)
        arr = acc / float(n_taps)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(4.5, 8.5) * max(0.8, scale)))

    return img


def _render_ruled_or_blank(
    w: int,
    h: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    aged: bool,
    ruled: bool,
) -> Image.Image:
    """Legacy helper retained for backward compatibility."""
    img = _make_paper_canvas(w, h, rng, np_rng, aged=aged)
    if ruled:
        draw = ImageDraw.Draw(img)
        col_v = rng.randint(140, 195)
        line_col = (col_v, col_v, min(220, col_v + 15))
        step = rng.randint(36, 60)
        for y in range(int(h * 0.08), int(h * 0.93), step):
            draw.line((int(w * 0.06), y, int(w * 0.94), y), fill=line_col, width=1)
        if rng.random() < 0.5:
            mx = int(w * 0.14)
            draw.line((mx, int(h * 0.05), mx, int(h * 0.95)), fill=(195, 130, 130), width=1)
    return img


def _build_plan(
    count: int,
    seed: int,
    photo_rate: float = 0.50,
    landscape_rate: float = 0.33,
) -> List[Dict[str, Any]]:
    """Build a deterministic, stratified generation plan satisfying VARIANCE.md v3 §1.4.

    Guarantees:
      - blank_staves: 32% (<= 35%), 50/50 printed vs hand-ruled aged
      - prose_text:   32% (<= 35%), split across title_page, program_notes, multilingual_text
      - hard_confounder: 36% (>= 30%), split equally across notebook_grid, chord_lyric_sheet,
                         table_diagram_chart, unreadable_glare_blur
      - landscape: ~33% (within 25-40%), stratified across all canonical (H, W) buckets (>= 80% coverage)
      - capture:   photo_rate (default 50/50 clean vs photo), stratified across subtypes & orientations
    """
    if count <= 0:
        return []

    n_blank = int(math.floor(count * 0.32))
    n_prose = int(math.floor(count * 0.32))
    n_hard = count - n_blank - n_prose  # >= 36%

    items: List[Tuple[str, str, bool, str]] = []
    # (neg_category, neg_subtype, aged, era)
    for i in range(n_blank):
        if i % 2 == 0:
            items.append(("blank_staves", "blank_staves_printed", (i % 4 == 2), "20c_21c"))
        else:
            items.append(("blank_staves", "blank_staves_hand_ruled", True, "19c"))

    prose_subs = ("title_page", "program_notes", "multilingual_text")
    for i in range(n_prose):
        sub = prose_subs[i % len(prose_subs)]
        aged = (i % 3 == 0)
        era = "19c" if (sub == "title_page" and aged) else "20c_21c"
        items.append(("prose_text", sub, aged, era))

    hard_subs = ("notebook_grid", "chord_lyric_sheet", "table_diagram_chart", "unreadable_glare_blur")
    for i in range(n_hard):
        sub = hard_subs[i % len(hard_subs)]
        aged = (i % 4 == 0)
        items.append(("hard_confounder", sub, aged, "20c_21c"))

    rng = random.Random(seed)
    rng.shuffle(items)

    # Stratified landscape fraction (default 33%, strictly in [25%, 40%] for any count >= 10)
    n_landscape = int(round(count * max(0.0, min(1.0, float(landscape_rate)))))
    orientations = ["landscape"] * n_landscape + ["portrait"] * (count - n_landscape)
    rng.shuffle(orientations)

    # Stratified clean vs photo (default 50/50)
    n_photo = int(round(count * max(0.0, min(1.0, float(photo_rate)))))
    captures = ["photo"] * n_photo + ["clean"] * (count - n_photo)
    rng.shuffle(captures)

    # Round-robin bucket assignment within portrait and landscape -> 100% bucket coverage
    # Apply continuous (W, H) jitter around bucket sizes to match positive page-size variance
    p_idx = 0
    l_idx = 0
    plan: List[Dict[str, Any]] = []
    for idx, (cat, sub, aged, era) in enumerate(items):
        orient = orientations[idx]
        if orient == "landscape":
            bw, bh = LANDSCAPE_BUCKETS[l_idx % len(LANDSCAPE_BUCKETS)]
            l_idx += 1
            scale_j = rng.uniform(0.92, 1.18)
            ar_j = rng.uniform(0.93, 1.07)
            w = min(MAX_IMAGE_WIDTH, max(640, int(round(bw * scale_j))))
            h = max(480, int(round(bh * scale_j * ar_j)))
            if h >= w:
                h = max(480, int(round(w * rng.uniform(0.68, 0.85))))
        else:
            bw, bh = PORTRAIT_BUCKETS[p_idx % len(PORTRAIT_BUCKETS)]
            p_idx += 1
            scale_j = rng.uniform(0.92, 1.24)
            ar_j = rng.uniform(0.93, 1.09)
            w = min(MAX_IMAGE_WIDTH, max(640, int(round(bw * scale_j))))
            h = min(3508, max(w + 64, int(round(bh * scale_j * ar_j))))

        # Keep clean NC pages predominantly crisp white (p95=255) matching clean music renders;
        # preserve aged paper on hand-ruled blank staves and photo captures.
        eff_aged = aged if (captures[idx] == "photo" or sub == "blank_staves_hand_ruled") else False
        plan.append(
            {
                "idx": idx,
                "neg_category": cat,
                "neg_subtype": sub,
                "aged": eff_aged,
                "era": era,
                "target_orientation": orient,
                "width": w,
                "height": h,
                "hw_bucket": f"{bw}x{bh}",
                "capture": captures[idx],
            }
        )
    return plan


def _item_seed(master_seed: int, idx: int) -> int:
    h = hashlib.blake2b(f"{master_seed}:neg_ctrl_v3:{idx}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little")


def _render_one_item(
    spec: Dict[str, Any],
    master_seed: int,
    font_paths: Sequence[str],
    unicode_fonts: Sequence[str],
    pages_dir: Path,
    photo_stage_dir: Path,
) -> Dict[str, Any]:
    idx = int(spec["idx"])
    s = _item_seed(master_seed, idx)
    rng = random.Random(s)
    np_rng = np.random.default_rng(s & 0xFFFFFFFF)

    w, h = int(spec["width"]), int(spec["height"])
    sub = str(spec["neg_subtype"])
    aged = bool(spec["aged"])

    if sub == "blank_staves_printed":
        img = _render_blank_staves(w, h, rng, np_rng, font_paths, aged=aged, hand_ruled=False)
    elif sub == "blank_staves_hand_ruled":
        img = _render_blank_staves(w, h, rng, np_rng, font_paths, aged=True, hand_ruled=True)
    elif sub in ("title_page", "program_notes", "multilingual_text", "lyrics"):
        img = _render_text_page(
            w, h, rng, np_rng, font_paths, aged=aged, subtype=sub, unicode_fonts=unicode_fonts
        )
    elif sub == "notebook_grid":
        img = _render_notebook_grid(w, h, rng, np_rng, font_paths, aged=aged)
    elif sub == "chord_lyric_sheet":
        img = _render_chord_lyric_sheet(w, h, rng, np_rng, font_paths, aged=aged)
    elif sub == "table_diagram_chart":
        img = _render_table_diagram_chart(w, h, rng, np_rng, font_paths, aged=aged)
    elif sub == "unreadable_glare_blur":
        img = _render_unreadable_glare_blur(w, h, rng, np_rng, font_paths, aged=aged)
    else:
        raise ValueError(f"Unknown neg_subtype: {sub}")

    stem = f"neg_ctrl_{idx:04d}"
    jpeg_q = rng.randint(80, 92)
    if spec["capture"] == "photo":
        # Stage clean image on D: temp dir for batch Rust photo-degrade --cpu
        stage_path = photo_stage_dir / f"{stem}.jpg"
        img.save(stage_path, format="JPEG", quality=jpeg_q, subsampling=2)
        return {**spec, "stem": stem, "stage_path": stage_path}

    img = _maybe_add_subtle_border(img, rng, prob=0.04)
    out_path = pages_dir / f"{stem}.jpg"
    img.save(out_path, format="JPEG", quality=jpeg_q, subsampling=2)
    return {**spec, "stem": stem, "final_path": out_path}


def _run_photo_degrade_batch_cpu(
    stage_dir: Path,
    out_dir: Path,
    seed: int,
    photo_degrade_bin: Path,
    temp_root: Path,
) -> None:
    """Run Rust photo-degrade.exe --cpu over all staged photo candidates in one parallel batch."""
    if not photo_degrade_bin.is_file():
        raise FileNotFoundError(f"photo-degrade binary not found: {photo_degrade_bin}")

    temp_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(temp_root)
    env["TMP"] = str(temp_root)
    env["CUDA_VISIBLE_DEVICES"] = ""

    cmd = [
        str(photo_degrade_bin),
        "--cpu",
        "--profile",
        "office-scan",
        "--strength",
        "0.35",
        "--coarsen-aging",
        "--input",
        str(stage_dir),
        "--out-dir",
        str(out_dir),
        "--format",
        "jpeg",
        "--max-width",
        str(MAX_IMAGE_WIDTH),
        "--scale-min",
        "0.85",
        "--suffix",
        "_photo",
        "--seed",
        str(seed & 0x7FFFFFFF),
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or f"rc={res.returncode}").strip()
        raise RuntimeError(f"photo-degrade --cpu failed (rc={res.returncode}): {err[:400]}")


def generate_neg_controls(
    out_dir: Path,
    count: int = 1000,
    seed: int = 20261203,
    photo_degrade_bin: Path = DEFAULT_PHOTO_DEGRADE_BIN,
    temp_root: Path = DEFAULT_TEMP_ROOT,
    workers: int = 0,
    photo_rate: float = 0.50,
    landscape_rate: float = 0.33,
) -> Dict[str, Any]:
    """Generate `count` VARIANCE.md v3 negative-control pages and write manifest.jsonl."""
    t0 = time.time()
    out_dir = Path(out_dir)
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    temp_root = Path(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)
    photo_stage_dir = temp_root / f"neg_ctrl_v3_stage_{os.getpid()}_{int(time.time() * 1000)}"
    photo_stage_dir.mkdir(parents=True, exist_ok=True)

    font_paths = _discover_fonts()
    unicode_fonts = _discover_unicode_fonts()
    plan = _build_plan(count=count, seed=seed, photo_rate=photo_rate, landscape_rate=landscape_rate)
    n_workers = workers if workers > 0 else min(8, max(1, os.cpu_count() or 4))

    try:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [
                pool.submit(
                    _render_one_item,
                    spec,
                    seed,
                    font_paths,
                    unicode_fonts,
                    pages_dir,
                    photo_stage_dir,
                )
                for spec in plan
            ]
            rendered = [f.result() for f in futs]

        n_photo_staged = sum(1 for r in rendered if r["capture"] == "photo")
        if n_photo_staged > 0:
            _run_photo_degrade_batch_cpu(
                stage_dir=photo_stage_dir,
                out_dir=pages_dir,
                seed=seed,
                photo_degrade_bin=photo_degrade_bin,
                temp_root=temp_root,
            )

        manifest_rows: List[Dict[str, Any]] = []
        cat_counts: Dict[str, int] = {}
        sub_counts: Dict[str, int] = {}
        orient_counts: Dict[str, int] = {}
        capture_counts: Dict[str, int] = {}
        bucket_counts: Dict[str, int] = {}

        for rec in rendered:
            stem = str(rec["stem"])
            if rec["capture"] == "photo":
                final_path = pages_dir / f"{stem}_photo.jpg"
                params_json = pages_dir / f"{stem}_photo_params.json"
                params_json.unlink(missing_ok=True)
                if not (final_path.is_file() and final_path.stat().st_size > 0):
                    raise RuntimeError(f"Missing photo-degrade output: {final_path}")
                norm_rng = random.Random(_item_seed(seed ^ 0x5A5A5A5A, int(rec["idx"])))
                w_out, h_out = _normalize_photo_degraded_file(final_path, norm_rng, max_width=MAX_IMAGE_WIDTH)
            else:
                final_path = Path(rec["final_path"])
                if not (final_path.is_file() and final_path.stat().st_size > 0):
                    raise RuntimeError(f"Missing clean output: {final_path}")
                w_out, h_out, _ = clamp_image_file_max_width(final_path, max_width=MAX_IMAGE_WIDTH)

            actual_orient = "landscape" if w_out > h_out else "portrait"

            row: Dict[str, Any] = {
                # 14-Field Canonical Row Schema (VARIANCE.md v3 §6.2)
                "image": str(final_path).replace("\\", "/"),
                "bekerns": [],
                "layer_mask": 15,
                "domain": "neg_control",
                "license": DEFAULT_LICENSE,
                "source_id": DEFAULT_SOURCE_ID,
                "xml_ref": None,
                "generator": GENERATOR_ID,
                "capture": rec["capture"],
                "era": rec["era"],
                "style": "neg_control",
                "purpose": "neg_control",
                "tier": "neg_control",
                "orientation": actual_orient,
                # Auxiliary audit / provenance metadata
                "width": w_out,
                "height": h_out,
                "hw_bucket": rec["hw_bucket"],
                "neg_category": rec["neg_category"],
                "neg_subtype": rec["neg_subtype"],
                "bucket": "neg_control",
                "work_id": f"neg_ctrl_v3_{int(rec['idx']):04d}",
            }
            manifest_rows.append(row)

            cat_counts[rec["neg_category"]] = cat_counts.get(rec["neg_category"], 0) + 1
            sub_counts[rec["neg_subtype"]] = sub_counts.get(rec["neg_subtype"], 0) + 1
            orient_counts[actual_orient] = orient_counts.get(actual_orient, 0) + 1
            capture_counts[rec["capture"]] = capture_counts.get(rec["capture"], 0) + 1
            bucket_counts[rec["hw_bucket"]] = bucket_counts.get(rec["hw_bucket"], 0) + 1

        manifest_path = out_dir / "manifest.jsonl"
        tmp_path = manifest_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            for row in manifest_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp_path, manifest_path)

        elapsed = time.time() - t0
        summary = {
            "count": len(manifest_rows),
            "manifest_path": str(manifest_path),
            "elapsed_sec": round(elapsed, 2),
            "categories": dict(sorted(cat_counts.items())),
            "subtypes": dict(sorted(sub_counts.items())),
            "orientations": dict(sorted(orient_counts.items())),
            "captures": dict(sorted(capture_counts.items())),
            "hw_buckets_used": len(bucket_counts),
            "hw_buckets_total": len(ALL_HW_BUCKETS),
            "hw_bucket_coverage": round(len(bucket_counts) / max(1, len(ALL_HW_BUCKETS)), 4),
        }
        print(
            f"[neg-controls-v3] Generated {len(manifest_rows)} pages -> {manifest_path} ({elapsed:.1f}s)",
            flush=True,
        )
        print(f"[neg-controls-v3] Categories:   {summary['categories']}", flush=True)
        print(f"[neg-controls-v3] Subtypes:     {summary['subtypes']}", flush=True)
        print(f"[neg-controls-v3] Orientations: {summary['orientations']}", flush=True)
        print(f"[neg-controls-v3] Captures:     {summary['captures']}", flush=True)
        print(
            f"[neg-controls-v3] (H,W) buckets: {summary['hw_buckets_used']}/{summary['hw_buckets_total']} "
            f"({summary['hw_bucket_coverage'] * 100:.1f}%)",
            flush=True,
        )
        return summary
    finally:
        shutil.rmtree(photo_stage_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate VARIANCE.md v3 negative-control pages (CPU-only, photo-degrade --cpu)."
    )
    ap.add_argument("--out-dir", type=Path, default=Path(r"D:\tmp\neg-controls-v3"))
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--photo-degrade-bin", type=Path, default=DEFAULT_PHOTO_DEGRADE_BIN)
    ap.add_argument("--temp-root", type=Path, default=DEFAULT_TEMP_ROOT)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    generate_neg_controls(
        out_dir=args.out_dir,
        count=args.count,
        seed=args.seed,
        photo_degrade_bin=args.photo_degrade_bin,
        temp_root=args.temp_root,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

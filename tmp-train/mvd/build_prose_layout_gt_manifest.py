"""Build the 11-class + orientation_deg GT manifest for ProseLayoutHead (`--train-prose-head-only`).

Combines four complementary, pixel-exact strata (all CPU-only, deterministic, 0 overlap with
OMR-NorthStar v0.3 / Vault-60 / suite31 / gate20):
  1. Real engraved MusicXML ink-verified pages (exact <credit> coords snapped to actual ink).
  2. Pixel-exact prose-composited real score pages across printed, photo, hw_sim, synth_hw,
     and pre_engraved backgrounds (covering all 11 PROSE_CLASSES + 90/270 deg vertical margin text
     placed strictly in verified-quiet margin/header/footer slots).
  3. Full-page 90 deg CW and 270 deg CW (90 deg CCW) rotated pages with exact transformed boxes
     and orientations across all 11 PROSE_CLASSES.
  4. Pure non-prose negative controls (blank staves, notebook grids, glare/blur) with empty
     `prose_gt_boxes: []` (explicitly excluding prose_text / chord_lyric_sheet confounders).

Outputs:
  - Train manifest: `D:/tmp/prose_layout_gt_v5.jsonl`
  - Held-out val manifest: `D:/tmp/prose_layout_gt_val.jsonl` (strict piece-level disjointness)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Ensure sibling imports work when run from repo root or tmp-train/mvd
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from prose_layout_gt import (  # noqa: E402
    extract_prose_gt_boxes,
    map_raw_tag_to_prose_class,
    snap_orientation_deg,
)
from prose_layout_head import (  # noqa: E402
    ORIENTATION_CLASSES,
    PROSE_CLASSES,
)

# Pure non-prose negative control subtypes (never penalize real prose pages as background)
_SAFE_NEG_SUBTYPES: frozenset[str] = frozenset(
    {
        "blank_staves_printed",
        "blank_staves_hand_ruled",
        "notebook_grid",
        "unreadable_glare_blur",
    }
)

# Realistic multilingual / musical text banks for all 11 PROSE_CLASSES
_TEXT_BANK: Dict[str, List[str]] = {
    "title": [
        "Sonata in D Minor",
        "Nocturne, Op. 27 No. 2",
        "Wehmut, D. 772",
        "Prélude et Fugue",
        "Sinfonia Concertante",
        "String Quartet No. 14",
        "Valse Triste",
        "Air on the G String",
        "Mazurka in A Minor",
        "Konzertstück",
        "Chanson d'Automne",
        "Autumn Leaves",
        "Rondo alla Turca",
        "Étude Tableau, Op. 39",
        "Berceuse",
        "Fantasia Chromatica",
        "Соната № 3",
        "Νυκτερινό",
    ],
    "subtitle": [
        "Op. 10, No. 4",
        "Arranged for Solo Piano",
        "from 12 Gesänge, Op. 1",
        "for Violin and Continuo",
        "BWV 1007 · Urtext Edition",
        "transcribed for Clarinet in Bb",
        "Second Movement · Transposed",
        "Edition for Chamber Ensemble",
        "in D Major (Original Key)",
        "Revised Version (1894)",
    ],
    "composer": [
        "Franz Schubert",
        "J. S. Bach (1685–1750)",
        "Robert Schumann",
        "Claude Debussy",
        "Frédéric Chopin",
        "W. A. Mozart",
        "Clara Wieck-Schumann",
        "L. van Beethoven",
        "Johannes Brahms",
        "Maurice Ravel",
        "Henry Purcell",
        "Sergei Rachmaninoff",
        "Traditional / Anon.",
    ],
    "lyricist_arranger": [
        "Text: Heinrich Heine",
        "Arr. M. Reger",
        "Words: Johann W. von Goethe",
        "Poet: Paul Verlaine",
        "Arr. for Jazz Quartet",
        "Lyrics: Emily Dickinson",
        "Transcr. F. Liszt",
        "Ed. C. Czerny",
        "Text: Wilhelm Müller",
        "Arr. Unknown",
    ],
    "part_label": [
        "Violin I",
        "Violin II",
        "Viola",
        "Violoncello",
        "Piano",
        "Clarinet in Bb",
        "Flute",
        "Oboe",
        "French Horn in F",
        "Trumpet in Bb",
        "Alto Saxophone",
        "Soprano",
        "Tenor",
        "Bassoon",
        "Trombone",
        "Guitar",
    ],
    "section_header": [
        "I. Allegro",
        "II. Adagio",
        "III. Scherzo",
        "IV. Finale",
        "[A]",
        "[B]",
        "[C]",
        "TRIO",
        "CODA",
        "Refrain",
        "Verse 2",
        "No. 4",
        "INTERLUDE",
        "Bridge",
    ],
    "tempo_prose": [
        "Allegro ma non troppo",
        "Andante cantabile",
        "Moderato (q = 108)",
        "Lento espressivo",
        "Presto agitato",
        "Adagio sostenuto",
        "Allegretto grazioso",
        "Tempo di Valse",
        "Vivace con brio",
        "Langsam und innig",
        "Avec mouvement",
        "Medium Swing",
    ],
    "verbal_directive_comment": [
        "senza sordino",
        "D.C. al Fine",
        "D.S. al Coda",
        "tacet al segno",
        "molto espressivo e legato",
        "pizz. / arco on repeat",
        "una corda, tre corde",
        "rit. molto e dim.",
        "colla parte",
        "Repeat 3x on cue",
        "play 2nd time only",
        "attacca subito",
        "sul ponticello",
        "marcato il canto",
    ],
    "copyright_footer": [
        "© 1924 Edition Peters · Public Domain",
        "OpenScore (CC0) · Engraved 2026",
        "Plate B. & H. 14821 · Leipzig",
        "IMSLP Public Domain Edition",
        "Printed in Germany · All Rights Reserved",
        "Urtext Series · Cat. No. 4092",
        "Archival Facsimile Copy",
    ],
    "lyric_block": [
        "Wenn ich in deine Augen seh,\nSo schwindet all mein Leid und Weh.",
        "Nel cor più non mi sento\nBrillar la gioventù.",
        "Au clair de la lune,\nMon ami Pierrot, prête-moi ta plume.",
        "Softly falls the evening light\nAcross the quiet valley floor.",
        "O Lieb, so lang du lieben kannst!\nDie Stunde kommt, die Stunde kommt.",
        "Spring returns with gentle rain,\nWaking blossoms on the plain.",
    ],
    "page_number": [
        "2",
        "3",
        "4",
        "7",
        "12",
        "14",
        "- 5 -",
        "- 9 -",
        "p. 6",
        "18",
        "21",
    ],
}

# Candidate Windows TrueType font paths grouped by style
_FONT_CANDIDATES: Dict[str, List[str]] = {
    "serif": [
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\timesbd.ttf",
        r"C:\Windows\Fonts\timesi.ttf",
        r"C:\Windows\Fonts\georgia.ttf",
        r"C:\Windows\Fonts\georgiab.ttf",
        r"C:\Windows\Fonts\georgiai.ttf",
        r"C:\Windows\Fonts\pala.ttf",
        r"C:\Windows\Fonts\palab.ttf",
        r"C:\Windows\Fonts\palai.ttf",
    ],
    "sans": [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\ariali.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
    ],
    "hand": [
        r"C:\Windows\Fonts\Inkfree.ttf",
        r"C:\Windows\Fonts\segoepr.ttf",
        r"C:\Windows\Fonts\segoeprb.ttf",
        r"C:\Windows\Fonts\segoesc.ttf",
        r"C:\Windows\Fonts\segoescb.ttf",
    ],
}


def _discover_fonts() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for style, paths in _FONT_CANDIDATES.items():
        avail = [p for p in paths if os.path.isfile(p)]
        if avail:
            out[style] = avail
    return out


def _load_font(path: Optional[str], size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    sz = max(10, int(size_px))
    if path and os.path.isfile(path):
        try:
            return ImageFont.truetype(path, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def _normalize_piece_key(row: Dict[str, Any]) -> str:
    """Stable piece-level grouping key so variants/pages of the same piece never split train/val."""
    xr = row.get("xml_ref")
    if isinstance(xr, dict):
        sha = str(xr.get("sha256") or "").strip().lower()
        if sha:
            return f"sha:{sha[:16]}"
    sid = str(row.get("source_id") or "").strip().lower()
    img_stem = Path(str(row.get("image", ""))).stem.lower()
    # Strip trailing _photo and _pNN page numbers
    base = re.sub(r"_photo$", "", img_stem)
    base = re.sub(r"_p\d+$", "", base)
    if sid and sid not in (
        "pdmx",
        "pdmx_dedup_clean",
        "pdmx_cc0_original_font10x_overnight_7k",
        "instruments_bank",
        "openscore_lieder",
        "neg_controls_v3",
    ):
        return f"sid:{sid}"
    return f"stem:{base}"


def collect_eval_exclusion_sets(repo_root: Path) -> Tuple[Set[str], Set[str], Set[str]]:
    """Collect normalized stems, source_ids, and sha256s from NorthStar v0.3, Vault-60, suite31, gate20."""
    stems: Set[str] = set()
    shas: Set[str] = set()
    source_ids: Set[str] = set()

    def _add_stem(s: str) -> None:
        s = s.strip().lower()
        if not s:
            return
        stems.add(s)
        s2 = re.sub(r"_photo$", "", s)
        stems.add(s2)
        s3 = re.sub(r"_p\d+$", "", s2)
        if len(s3) >= 6:
            stems.add(s3)

    eval_manifests = [
        Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json"),
        Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json"),
        Path(r"D:\tmp\northstar-vault-60\manifest.json"),
        repo_root / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json",
    ]
    for mp in eval_manifests:
        if not mp.is_file():
            continue
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        items: List[Dict[str, Any]] = []
        if isinstance(data, list):
            items = [x for x in data if isinstance(x, dict)]
        elif isinstance(data, dict):
            for k in ("items", "pages", "entries", "samples", "files"):
                if isinstance(data.get(k), list):
                    items.extend(x for x in data[k] if isinstance(x, dict))
        for it in items:
            for k in ("id", "stem", "slug", "page_id", "score_id"):
                if it.get(k):
                    _add_stem(str(it[k]))
            for k in ("image", "image_path", "img", "file", "path"):
                if it.get(k):
                    _add_stem(Path(str(it[k])).stem)
            for k in ("image_sha256", "sha256"):
                if it.get(k):
                    shas.add(str(it[k]).strip().lower())
            if it.get("source_id"):
                source_ids.add(str(it["source_id"]).strip().lower())

    gate20_dir = repo_root / "data-gen" / "score-corpus" / "gate20"
    if gate20_dir.is_dir():
        for p in gate20_dir.rglob("*"):
            if p.is_file():
                _add_stem(p.stem)

    return stems, shas, source_ids


def is_eval_leaked(
    row: Dict[str, Any],
    eval_stems: Set[str],
    eval_shas: Set[str],
    eval_source_ids: Set[str],
) -> bool:
    img_stem = Path(str(row.get("image", ""))).stem.lower()
    base_stem = re.sub(r"_photo$", "", img_stem)
    if img_stem in eval_stems or base_stem in eval_stems:
        return True
    sha = str(row.get("image_sha256") or "").strip().lower()
    if sha and sha in eval_shas:
        return True
    xr = row.get("xml_ref")
    if isinstance(xr, dict):
        xsha = str(xr.get("sha256") or "").strip().lower()
        if xsha and xsha in eval_shas:
            return True
    sid = str(row.get("source_id") or "").strip().lower()
    if sid and sid in eval_source_ids and len(sid) >= 6:
        return True
    return False


def _read_musicxml_root(xml_path: Path) -> Optional[ET.Element]:
    try:
        name = xml_path.name.lower()
        if name.endswith(".musicxml.gz") or name.endswith(".xml.gz"):
            raw = gzip.decompress(xml_path.read_bytes())
            return ET.fromstring(raw)
        if name.endswith(".mxl"):
            with zipfile.ZipFile(xml_path, "r") as zf:
                cand = [
                    n
                    for n in zf.namelist()
                    if n.lower().endswith((".musicxml", ".xml")) and not n.lower().startswith("meta-inf/")
                ]
                if not cand:
                    return None
                return ET.fromstring(zf.read(cand[0]))
        return ET.fromstring(xml_path.read_bytes())
    except Exception:
        return None


def _snap_box_to_ink(
    gray: np.ndarray,
    x0_px: float,
    y0_px: float,
    x1_px: float,
    y1_px: float,
    *,
    ink_thresh: int = 215,
    min_ink_pixels: int = 12,
    pad_px: int = 4,
) -> Optional[List[float]]:
    """Verify ink exists inside the projected region and snap tightly to the ink pixels."""
    H, W = gray.shape
    ix0 = max(0, min(W - 1, int(math.floor(x0_px))))
    iy0 = max(0, min(H - 1, int(math.floor(y0_px))))
    ix1 = max(ix0 + 1, min(W, int(math.ceil(x1_px))))
    iy1 = max(iy0 + 1, min(H, int(math.ceil(y1_px))))
    patch = gray[iy0:iy1, ix0:ix1]
    if patch.size == 0:
        return None
    mask = patch < ink_thresh
    n_ink = int(mask.sum())
    if n_ink < min_ink_pixels:
        return None
    # Reject solid black borders or dense staff blocks (> 45% ink is not prose text)
    if float(n_ink) / float(patch.size) > 0.45:
        return None
    ys, xs = np.where(mask)
    sx0 = max(0, ix0 + int(xs.min()) - pad_px)
    sy0 = max(0, iy0 + int(ys.min()) - pad_px)
    sx1 = min(W, ix0 + int(xs.max()) + 1 + pad_px)
    sy1 = min(H, iy0 + int(ys.max()) + 1 + pad_px)
    if sx1 - sx0 < 6 or sy1 - sy0 < 6:
        return None
    return [float(sx0), float(sy0), float(sx1), float(sy1)]


def extract_musicxml_credit_boxes(
    xml_path: Path,
    img_path: Path,
    page_num: int,
) -> Tuple[List[Dict[str, object]], Tuple[int, int]]:
    """Extract ink-verified <credit> boxes from a MusicXML file for a clean rendered page."""
    root = _read_musicxml_root(xml_path)
    if root is None:
        return [], (0, 0)
    pl = root.find(".//page-layout")
    if pl is None:
        return [], (0, 0)
    try:
        pw = float(pl.findtext("page-width") or 0.0)
        ph = float(pl.findtext("page-height") or 0.0)
    except ValueError:
        return [], (0, 0)
    if pw <= 0.0 or ph <= 0.0:
        return [], (0, 0)

    try:
        with Image.open(img_path) as im:
            gray = np.asarray(im.convert("L"))
    except Exception:
        return [], (0, 0)
    H, W = int(gray.shape[0]), int(gray.shape[1])
    if H <= 0 or W <= 0:
        return [], (0, 0)

    # Strict aspect-ratio match so MusicXML coordinates align with the rendered page
    if abs((W / H) - (pw / ph)) > 0.02:
        return [], (H, W)

    raw_items: List[Dict[str, object]] = []
    for credit in root.findall(".//credit"):
        try:
            cp = int(credit.attrib.get("page", "1"))
        except ValueError:
            cp = 1
        if cp != page_num:
            continue
        ctype_raw = (credit.findtext("credit-type") or "").strip().lower()
        cws = credit.findall("credit-words")
        if not cws:
            continue
        cw0 = cws[0]
        if "default-x" not in cw0.attrib or "default-y" not in cw0.attrib:
            continue
        txt = "".join((cw.text or "") for cw in cws).strip()
        if not txt:
            continue

        # Map MusicXML credit-type -> canonical tag
        if ctype_raw in ("title", "subtitle", "composer", "lyricist", "arranger", "rights", "page number", "page-number"):
            tag = "copyright_footer" if ctype_raw == "rights" else ctype_raw
        else:
            # Infer from vertical position & text content
            if re.fullmatch(r"[-–—\s]*\d{1,3}[-–—\s]*", txt):
                tag = "page_number"
            elif float(cw0.attrib["default-y"]) / ph < 0.12:
                tag = "copyright_footer"
            else:
                continue

        if map_raw_tag_to_prose_class(tag) is None:
            continue

        dx = float(cw0.attrib["default-x"])
        dy = float(cw0.attrib["default-y"])
        x_norm = dx / pw
        y_norm = 1.0 - dy / ph
        justify = (cw0.attrib.get("justify") or "left").strip().lower()
        valign = (cw0.attrib.get("valign") or "top").strip().lower()
        try:
            font_pt = float(cw0.attrib.get("font-size", "12"))
        except ValueError:
            font_pt = 12.0

        # Estimate search window from font size, line count, and text length
        lines = [ln for ln in txt.splitlines() if ln.strip()] or [txt]
        n_lines = len(lines)
        max_chars = max(len(ln) for ln in lines)
        est_h_px = max(18.0, (font_pt / 1683.0) * H * 2.6 * n_lines + 0.015 * H)
        est_w_px = min(0.88 * W, max(0.06 * W, (font_pt / 1191.0) * W * 0.95 * max_chars + 0.04 * W))

        ax = x_norm * W
        ay = y_norm * H
        if justify == "center":
            bx0, bx1 = ax - est_w_px * 0.55, ax + est_w_px * 0.55
        elif justify == "right":
            bx0, bx1 = ax - est_w_px * 1.05, ax + 0.02 * W
        else:
            bx0, bx1 = ax - 0.02 * W, ax + est_w_px * 1.05

        if valign == "bottom":
            by0, by1 = ay - est_h_px * 1.15, ay + 0.015 * H
        elif valign == "middle":
            by0, by1 = ay - est_h_px * 0.6, ay + est_h_px * 0.6
        else:
            by0, by1 = ay - 0.012 * H, ay + est_h_px * 1.15

        snapped = _snap_box_to_ink(gray, bx0, by0, bx1, by1)
        if snapped is None:
            continue
        raw_items.append(
            {
                "tag": tag,
                "bbox_px": snapped,
                "orientation_deg": 0,
            }
        )

    boxes = extract_prose_gt_boxes(raw_items, content_hw_px=(H, W))
    return boxes, (H, W)


def transform_boxes_rotate_cw(
    boxes: Sequence[Dict[str, object]],
    rot_cw_deg: int,
) -> List[Dict[str, object]]:
    """Transform normalized [x0, y0, x1, y1] boxes and orientation_deg under 90 or 270 deg CW image rotation."""
    rot = int(rot_cw_deg) % 360
    if rot not in (0, 90, 270):
        raise ValueError(f"rot_cw_deg must be 0, 90, or 270, got {rot_cw_deg}")
    if rot == 0:
        return [dict(b) for b in boxes]

    raw_items: List[Dict[str, object]] = []
    for b in boxes:
        x0, y0, x1, y1 = [float(v) for v in b["bbox"]]  # type: ignore[index]
        if rot == 90:
            # Image rotated 90 deg clockwise: (x, y) -> (1 - y, x)
            nx0, ny0, nx1, ny1 = 1.0 - y1, x0, 1.0 - y0, x1
        else:
            # Image rotated 270 deg clockwise (90 deg CCW): (x, y) -> (y, 1 - x)
            nx0, ny0, nx1, ny1 = y0, 1.0 - x1, y1, 1.0 - x0
        old_orient = float(b.get("orientation_deg", 0))
        new_orient = snap_orientation_deg(old_orient + rot)
        raw_items.append(
            {
                "cls": str(b["cls"]),
                "bbox": [nx0, ny0, nx1, ny1],
                "orientation_deg": new_orient,
            }
        )
    return extract_prose_gt_boxes(raw_items, content_hw_px=(1.0, 1.0))


def _box_iou_or_overlap(a: Sequence[float], b: Sequence[float], margin: float = 0.004) -> bool:
    return not (
        a[2] + margin <= b[0]
        or b[2] + margin <= a[0]
        or a[3] + margin <= b[1]
        or b[3] + margin <= a[1]
    )


def _region_is_quiet(
    gray: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    paper_luma: float,
    max_ink_frac: float = 0.012,
) -> bool:
    H, W = gray.shape
    ix0 = max(0, min(W - 1, x0))
    iy0 = max(0, min(H - 1, y0))
    ix1 = max(ix0 + 1, min(W, x1))
    iy1 = max(iy0 + 1, min(H, y1))
    patch = gray[iy0:iy1, ix0:ix1]
    if patch.size == 0:
        return False
    thresh = max(40.0, paper_luma - 38.0)
    return float((patch < thresh).mean()) <= max_ink_frac


def _render_text_stamp(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    ink_rgb: Tuple[int, int, int],
    *,
    orientation_deg: int = 0,
    boxed: bool = False,
    blur_sigma: float = 0.0,
) -> Image.Image:
    """Render crisp RGBA text (optionally boxed, rotated 90/270 deg CW, and slightly blurred)."""
    dummy = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=4)
    tw = max(4, bbox[2] - bbox[0])
    th = max(4, bbox[3] - bbox[1])
    pad = 8 if boxed else 3
    canvas = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(canvas)
    cdraw.multiline_text(
        (pad - bbox[0], pad - bbox[1]),
        text,
        font=font,
        fill=(ink_rgb[0], ink_rgb[1], ink_rgb[2], 242),
        spacing=4,
    )
    if boxed:
        cdraw.rectangle(
            [1, 1, canvas.width - 2, canvas.height - 2],
            outline=(ink_rgb[0], ink_rgb[1], ink_rgb[2], 235),
            width=max(1, min(3, th // 14)),
        )
    if blur_sigma > 0.05:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
    if orientation_deg == 90:
        # 90 deg clockwise = PIL transpose ROTATE_270
        canvas = canvas.transpose(Image.Transpose.ROTATE_270)
    elif orientation_deg == 270:
        # 270 deg clockwise (90 deg CCW) = PIL transpose ROTATE_90
        canvas = canvas.transpose(Image.Transpose.ROTATE_90)
    return canvas


def composite_prose_on_score_page(
    src_img_path: Path,
    out_img_path: Path,
    *,
    existing_boxes: Sequence[Dict[str, object]],
    domain: str,
    capture: str,
    fonts: Dict[str, List[str]],
    rng: random.Random,
    include_vertical_margin: bool = False,
    max_width: int = 1654,
) -> Tuple[List[Dict[str, object]], Tuple[int, int]]:
    """Composite pixel-exact multi-class prose elements into verified-quiet margin slots."""
    with Image.open(src_img_path) as im_in:
        im = im_in.convert("RGB")
        # Cap huge images for fast I/O while preserving aspect ratio
        if im.width > max_width:
            new_h = max(64, int(round(im.height * (max_width / float(im.width)))))
            im = im.resize((max_width, new_h), Image.Resampling.BILINEAR)

    W, H = im.size
    rgb = np.asarray(im)
    gray = np.asarray(im.convert("L"))
    # Estimate paper luminance & ink color from percentiles so overlays blend naturally
    paper_luma = float(np.percentile(gray, 90))
    ink_luma = int(max(12, min(85, np.percentile(gray, 2) + rng.randint(-6, 12))))
    if domain in ("hw_sim", "synth_hw", "real_hw_gold", "real_hw_pseudo"):
        # Slightly warmer/sepia/blue-black ink tint for handwritten pages
        tint = rng.choice([(0, 0, 0), (14, 6, -4), (-4, 2, 16), (10, 8, 2)])
        ink_rgb = tuple(max(0, min(110, ink_luma + t)) for t in tint)
        font_pool = fonts.get("hand") or fonts.get("serif") or fonts.get("sans") or []
        blur_sigma = rng.uniform(0.15, 0.55) if capture == "photo" else rng.uniform(0.0, 0.25)
    else:
        ink_rgb = (ink_luma, ink_luma, ink_luma)
        font_pool = (fonts.get("serif") or []) + (fonts.get("sans") or [])
        blur_sigma = rng.uniform(0.15, 0.50) if capture == "photo" else 0.0

    # Expand canvas slightly with matching paper border if top/bottom/side margins are too tight
    # so we always have realistic quiet margins without ever covering notation.
    top_quiet = _region_is_quiet(gray, int(0.1 * W), 0, int(0.9 * W), int(0.08 * H), paper_luma=paper_luma)
    bot_quiet = _region_is_quiet(gray, int(0.1 * W), int(0.92 * H), int(0.9 * W), H, paper_luma=paper_luma)
    pad_top = 0 if top_quiet else int(round(H * rng.uniform(0.07, 0.11)))
    pad_bot = 0 if bot_quiet else int(round(H * rng.uniform(0.05, 0.08)))
    pad_lr = int(round(W * rng.uniform(0.035, 0.055))) if include_vertical_margin else 0

    if pad_top > 0 or pad_bot > 0 or pad_lr > 0:
        bg_color = tuple(int(np.percentile(rgb[:, :, c], 90)) for c in range(3))
        new_w = W + 2 * pad_lr
        new_h = H + pad_top + pad_bot
        canvas = Image.new("RGB", (new_w, new_h), bg_color)
        canvas.paste(im, (pad_lr, pad_top))
        # Remap any existing_boxes to the padded canvas
        remapped_existing: List[Dict[str, object]] = []
        for b in existing_boxes:
            x0, y0, x1, y1 = [float(v) for v in b["bbox"]]  # type: ignore[index]
            remapped_existing.append(
                {
                    "cls": str(b["cls"]),
                    "bbox_px": [
                        x0 * W + pad_lr,
                        y0 * H + pad_top,
                        x1 * W + pad_lr,
                        y1 * H + pad_top,
                    ],
                    "orientation_deg": int(b.get("orientation_deg", 0)),
                }
            )
        im = canvas
        W, H = im.size
        gray = np.asarray(im.convert("L"))
        placed_boxes = extract_prose_gt_boxes(remapped_existing, content_hw_px=(H, W))
    else:
        placed_boxes = [dict(b) for b in existing_boxes]

    existing_classes = {str(b["cls"]) for b in placed_boxes}
    new_raw: List[Dict[str, object]] = []

    def _try_place(
        cls_name: str,
        x_anchor_frac: float,
        y_anchor_frac: float,
        align_x: str,
        align_y: str,
        font_frac: float,
        orientation_deg: int = 0,
        boxed: bool = False,
    ) -> bool:
        text = rng.choice(_TEXT_BANK[cls_name])
        fpath = rng.choice(font_pool) if font_pool else None
        font = _load_font(fpath, int(round(H * font_frac)))
        stamp = _render_text_stamp(
            text,
            font,
            ink_rgb,
            orientation_deg=orientation_deg,
            boxed=boxed,
            blur_sigma=blur_sigma,
        )
        sw, sh = stamp.size
        if sw >= int(W * 0.90) or sh >= int(H * 0.85):
            return False

        ax = int(round(x_anchor_frac * W))
        ay = int(round(y_anchor_frac * H))
        if align_x == "center":
            x0 = ax - sw // 2
        elif align_x == "right":
            x0 = ax - sw
        else:
            x0 = ax
        if align_y == "center":
            y0 = ay - sh // 2
        elif align_y == "bottom":
            y0 = ay - sh
        else:
            y0 = ay

        x0 = max(4, min(W - sw - 4, x0))
        y0 = max(4, min(H - sh - 4, y0))
        x1 = x0 + sw
        y1 = y0 + sh

        cand_norm = [x0 / W, y0 / H, x1 / W, y1 / H]
        for eb in placed_boxes:
            if _box_iou_or_overlap(cand_norm, eb["bbox"]):  # type: ignore[arg-type]
                return False
        for nr in new_raw:
            bx = nr["bbox_px"]  # type: ignore[index]
            nr_norm = [bx[0] / W, bx[1] / H, bx[2] / W, bx[3] / H]
            if _box_iou_or_overlap(cand_norm, nr_norm):
                return False

        if not _region_is_quiet(gray, x0, y0, x1, y1, paper_luma=paper_luma, max_ink_frac=0.015):
            return False

        im.paste(stamp, (x0, y0), stamp)
        new_raw.append(
            {
                "cls": cls_name,
                "bbox_px": [float(x0), float(y0), float(x1), float(y1)],
                "orientation_deg": orientation_deg,
            }
        )
        return True

    # 1. Header classes (if not already present)
    if "title" not in existing_classes and rng.random() < 0.72:
        _try_place("title", rng.uniform(0.45, 0.55), rng.uniform(0.012, 0.032), "center", "top", rng.uniform(0.020, 0.030))
    if "subtitle" not in existing_classes and rng.random() < 0.55:
        _try_place("subtitle", rng.uniform(0.45, 0.55), rng.uniform(0.044, 0.068), "center", "top", rng.uniform(0.013, 0.019))
    if "composer" not in existing_classes and rng.random() < 0.68:
        _try_place("composer", rng.uniform(0.88, 0.96), rng.uniform(0.050, 0.088), "right", "top", rng.uniform(0.012, 0.017))
    if "lyricist_arranger" not in existing_classes and rng.random() < 0.58:
        _try_place("lyricist_arranger", rng.uniform(0.04, 0.12), rng.uniform(0.050, 0.088), "left", "top", rng.uniform(0.012, 0.017))

    # 2. Musical / structural prose classes
    if rng.random() < 0.65:
        _try_place("part_label", rng.uniform(0.03, 0.11), rng.uniform(0.014, 0.042), "left", "top", rng.uniform(0.014, 0.020))
    if rng.random() < 0.60:
        _try_place(
            "section_header",
            rng.uniform(0.05, 0.25),
            rng.uniform(0.075, 0.125),
            "left",
            "top",
            rng.uniform(0.014, 0.020),
            boxed=(rng.random() < 0.45),
        )
    if rng.random() < 0.65:
        _try_place("tempo_prose", rng.uniform(0.14, 0.34), rng.uniform(0.075, 0.125), "left", "top", rng.uniform(0.013, 0.018))
    if rng.random() < 0.62:
        _try_place(
            "verbal_directive_comment",
            rng.uniform(0.55, 0.88),
            rng.uniform(0.075, 0.125) if rng.random() < 0.5 else rng.uniform(0.89, 0.945),
            "right",
            "top",
            rng.uniform(0.011, 0.016),
        )

    # 3. Footer / lyrics / page_number classes
    if "copyright_footer" not in existing_classes and rng.random() < 0.62:
        _try_place("copyright_footer", rng.uniform(0.44, 0.56), rng.uniform(0.955, 0.985), "center", "bottom", rng.uniform(0.009, 0.013))
    if rng.random() < 0.58:
        _try_place("lyric_block", rng.uniform(0.10, 0.45), rng.uniform(0.88, 0.94), "left", "top", rng.uniform(0.011, 0.015))
    if "page_number" not in existing_classes and rng.random() < 0.68:
        pos = rng.choice(["tl", "tr", "bc"])
        if pos == "tl":
            _try_place("page_number", rng.uniform(0.03, 0.07), rng.uniform(0.012, 0.030), "left", "top", rng.uniform(0.011, 0.016))
        elif pos == "tr":
            _try_place("page_number", rng.uniform(0.93, 0.97), rng.uniform(0.012, 0.030), "right", "top", rng.uniform(0.011, 0.016))
        else:
            _try_place("page_number", 0.50, rng.uniform(0.96, 0.988), "center", "bottom", rng.uniform(0.011, 0.016))

    # 4. Vertical margin text (90 deg or 270 deg CW) along left/right margins
    if include_vertical_margin:
        vert_classes = [
            "copyright_footer",
            "part_label",
            "verbal_directive_comment",
            "section_header",
            "page_number",
            "lyricist_arranger",
        ]
        rng.shuffle(vert_classes)
        n_vert = rng.choice([1, 2])
        for v_idx in range(n_vert):
            v_cls = vert_classes[v_idx]
            orient = rng.choice([90, 270])
            side_x = rng.uniform(0.006, 0.025) if v_idx == 0 else rng.uniform(0.975, 0.994)
            align_x = "left" if v_idx == 0 else "right"
            _try_place(
                v_cls,
                side_x,
                rng.uniform(0.25, 0.75),
                align_x,
                "center",
                rng.uniform(0.010, 0.015),
                orientation_deg=orient,
            )

    all_boxes = list(placed_boxes) + extract_prose_gt_boxes(new_raw, content_hw_px=(H, W))
    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_img_path, format="JPEG", quality=90)
    return all_boxes, (H, W)


# Canonical mapping from hw-score-sim@ccdec64 `prose_boxes[*].class_name` -> 11 PROSE_CLASSES.
# Values explicitly set to None are non-prose musical notation symbols decoded by OMR.
HWSIM_PROSE_CLASS_MAP: Dict[str, Optional[str]] = {
    "title_header": "title",
    "subtitle": "subtitle",
    "composer_credit": "composer",
    "lyricist_arranger": "lyricist_arranger",
    "part_label": "part_label",
    "rehearsal_mark": "section_header",
    "section_header": "section_header",
    "tempo_marking": "tempo_prose",
    "expression_text": "verbal_directive_comment",
    "copyright_footer": "copyright_footer",
    "lyric_line": "lyric_block",
    "page_number": "page_number",
    "chord_symbol": None,
}


def map_hwsim_prose_class(class_name: str) -> Optional[str]:
    """Map a hw-score-sim `prose_boxes[*].class_name` onto one of the 11 `PROSE_CLASSES`."""
    if not class_name:
        return None
    key = class_name.strip().lower().replace("-", "_").replace(" ", "_")
    if key in HWSIM_PROSE_CLASS_MAP:
        return HWSIM_PROSE_CLASS_MAP[key]
    return map_raw_tag_to_prose_class(key)


def ingest_hwsim_prose_boxes(
    prose_boxes: Sequence[Dict[str, Any]],
    *,
    image_wh: Tuple[float, float],
) -> List[Dict[str, object]]:
    """Convert pixel-exact hw-score-sim `gt_payload['prose_boxes']` into ProseLayoutHead GT boxes.

    Normalizes `(x0, y0, x1, y1)` by image `(W, H)`, preserves `orientation_deg` (snapped to
    `{0, 90, 270}`), and skips unmapped (`chord_symbol`, unknown) or empty/degenerate boxes.
    """
    w_px, h_px = float(image_wh[0]), float(image_wh[1])
    if w_px <= 0.0 or h_px <= 0.0:
        raise ValueError(f"image_wh must be positive (W, H), got {image_wh}")

    raw_items: List[Dict[str, object]] = []
    for box in prose_boxes:
        if not isinstance(box, dict):
            continue
        raw_cls = str(box.get("class_name") or box.get("cls") or box.get("tag") or "").strip()
        cls_name = map_hwsim_prose_class(raw_cls)
        if cls_name is None:
            continue
        if "text" in box and box["text"] is not None and not str(box["text"]).strip():
            continue
        try:
            x0 = float(box["x0"])
            y0 = float(box["y0"])
            x1 = float(box["x1"])
            y1 = float(box["y1"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        try:
            orient = float(box.get("orientation_deg", 0.0) or 0.0)
            if not math.isfinite(orient):
                orient = 0.0
        except (TypeError, ValueError):
            orient = 0.0
        raw_items.append(
            {
                "cls": cls_name,
                "bbox_px": [x0, y0, x1, y1],
                "orientation_deg": orient,
            }
        )
    return extract_prose_gt_boxes(raw_items, content_hw_px=(h_px, w_px))


def load_hwsim_gt_dir_rows(
    hwsim_gt_dir: Path,
    *,
    max_hwsim: int = 1000,
    eval_stems: Optional[Set[str]] = None,
    eval_shas: Optional[Set[str]] = None,
    eval_source_ids: Optional[Set[str]] = None,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """Scan a `hw-score-sim` GT directory (`*.json` + sibling image) and emit manifest rows."""
    if not hwsim_gt_dir.is_dir() or max_hwsim <= 0:
        return []
    json_paths = sorted(hwsim_gt_dir.rglob("*.json"))
    if rng is not None:
        rng.shuffle(json_paths)

    estems = eval_stems or set()
    eshas = eval_shas or set()
    esids = eval_source_ids or set()

    rows: List[Dict[str, Any]] = []
    for jp in json_paths:
        if len(rows) >= max_hwsim:
            break
        try:
            payload = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        raw_boxes = payload.get("prose_boxes")
        if not isinstance(raw_boxes, list) or not raw_boxes:
            continue

        # Locate sibling image
        img_p: Optional[Path] = None
        if isinstance(payload.get("image"), str) and Path(payload["image"]).is_file():
            img_p = Path(payload["image"])
        else:
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                cand = jp.with_suffix(ext)
                if cand.is_file():
                    img_p = cand
                    break
        if img_p is None:
            continue

        probe_row: Dict[str, Any] = {
            "image": str(img_p),
            "source_id": str(payload.get("source_path") or jp.stem),
        }
        if is_eval_leaked(probe_row, estems, eshas, esids):
            continue

        w_px = float(payload.get("page_w") or 0.0)
        h_px = float(payload.get("page_h") or 0.0)
        if w_px <= 0.0 or h_px <= 0.0:
            try:
                with Image.open(img_p) as im:
                    w_px, h_px = float(im.width), float(im.height)
            except Exception:
                continue
        if w_px <= 0.0 or h_px <= 0.0:
            continue

        boxes = ingest_hwsim_prose_boxes(raw_boxes, image_wh=(w_px, h_px))
        if not boxes:
            continue

        beks: List[str] = []
        if isinstance(payload.get("bekerns"), list):
            beks = [str(b) for b in payload["bekerns"] if b]
        elif isinstance(payload.get("train_exports"), list):
            for te in payload["train_exports"]:
                if isinstance(te, dict) and te.get("bekern_path"):
                    beks.append(str(te["bekern_path"]))

        rows.append(
            {
                "image": str(img_p),
                "bekerns": beks,
                "domain": "hw_sim",
                "capture": "clean" if payload.get("clean_paper") else "photo",
                "bekern_version": "full",
                "layer_mask": 15,
                "prose_gt_boxes": boxes,
                "prose_stratum": "hwsim_pixel_exact",
                "prose_piece_key": _normalize_piece_key(probe_row),
                "width": int(round(w_px)),
                "height": int(round(h_px)),
                "hwsim_gt_json": str(jp),
            }
        )
    return rows


def build_manifest(
    *,
    source_manifest: Path,
    out_train: Path,
    out_val: Path,
    out_img_dir: Path,
    max_real_xml: int = 1200,
    max_composited: int = 2600,
    max_rotated: int = 900,
    max_neg_controls: int = 400,
    hwsim_gt_dir: Optional[Path] = None,
    max_hwsim: int = 1000,
    val_frac: float = 0.09,
    seed: int = 42,
    workers: int = 8,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build train + val ProseLayoutHead GT manifests on CPU with strict 0 eval overlap."""
    rng = random.Random(seed)
    root = repo_root or _THIS_DIR.parent.parent
    eval_stems, eval_shas, eval_sids = collect_eval_exclusion_sets(root)
    fonts = _discover_fonts()

    # Index .musicxml.gz sidecars by sha256
    sidecar_xml_index: Dict[str, Path] = {}
    for sd in (
        Path(r"D:\tmp\rerender_full\phase1_printed_10k\sidecars\xml"),
        Path(r"D:\tmp\rerender_full\instruments_5k\sidecars\xml"),
    ):
        if sd.is_dir():
            for f in sd.iterdir():
                sidecar_xml_index[f.name.split(".")[0]] = f

    # Scan source manifest and filter out any eval-leaked rows
    xml_candidates: List[Tuple[Dict[str, Any], Path, int]] = []
    comp_candidates_by_domain: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    neg_candidates: List[Dict[str, Any]] = []
    n_leaked_skipped = 0

    with source_manifest.open("r", encoding="utf-8") as f:
        for raw_line in f:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            row = json.loads(raw_line)
            if is_eval_leaked(row, eval_stems, eval_shas, eval_sids):
                n_leaked_skipped += 1
                continue
            img_p = Path(str(row.get("image", "")))
            if not img_p.is_file():
                continue
            dom = str(row.get("domain", "")).strip().lower()
            cap = str(row.get("capture", "")).strip().lower()

            if dom == "neg_control":
                if str(row.get("neg_subtype", "")).strip().lower() in _SAFE_NEG_SUBTYPES:
                    neg_candidates.append(row)
                continue

            # Require valid bekern files so train_uni_v2.py's FullPageDataset loads every row cleanly
            beks = row.get("bekerns") or []
            if not beks:
                continue

            xr = row.get("xml_ref")
            if dom == "printed" and cap == "clean" and isinstance(xr, dict):
                sha = str(xr.get("sha256") or "")
                xf: Optional[Path] = sidecar_xml_index.get(sha)
                if xf is None:
                    xe = str(xr.get("xml_entry") or "")
                    if xe and Path(xe).is_file():
                        xf = Path(xe)
                if xf is not None:
                    pinfo = xr.get("page", [1, 1])
                    pnum = int(pinfo[0]) if isinstance(pinfo, list) and pinfo else 1
                    xml_candidates.append((row, xf, pnum))

            if dom in ("printed", "hw_sim", "synth_hw", "pre_engraved"):
                comp_candidates_by_domain[f"{dom}:{cap}"].append(row)

    rng.shuffle(xml_candidates)
    for k in comp_candidates_by_domain:
        rng.shuffle(comp_candidates_by_domain[k])
    rng.shuffle(neg_candidates)

    # --- Stratum 1: Real engraved MusicXML ink-verified pages ---
    def _proc_xml_item(item: Tuple[Dict[str, Any], Path, int]) -> Optional[Dict[str, Any]]:
        row, xf, pnum = item
        img_p = Path(str(row["image"]))
        boxes, (h_px, w_px) = extract_musicxml_credit_boxes(xf, img_p, pnum)
        if not boxes:
            return None
        out_row = dict(row)
        out_row["prose_gt_boxes"] = boxes
        out_row["prose_stratum"] = "real_musicxml_verified"
        out_row["prose_piece_key"] = _normalize_piece_key(row)
        out_row["width"] = w_px
        out_row["height"] = h_px
        return out_row

    stratum1_rows: List[Dict[str, Any]] = []
    # Probe up to 3.5x target because some clean pages have no credits or mismatched page sizes
    xml_probe = xml_candidates[: max(max_real_xml * 4, 200)]
    if xml_probe and max_real_xml > 0:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_proc_xml_item, xml_probe):
                if res is not None:
                    stratum1_rows.append(res)
                    if len(stratum1_rows) >= max_real_xml:
                        break

    # --- Stratum 2: Pixel-exact prose-composited real score pages ---
    # Stratified mix across printed clean/photo, hw_sim clean/photo, synth_hw, pre_engraved
    bucket_quotas = [
        ("printed:clean", 0.25),
        ("printed:photo", 0.25),
        ("hw_sim:clean", 0.16),
        ("hw_sim:photo", 0.18),
        ("synth_hw:clean", 0.05),
        ("synth_hw:photo", 0.05),
        ("pre_engraved:photo", 0.06),
    ]
    comp_jobs: List[Tuple[int, Dict[str, Any], bool]] = []
    used_imgs: Set[str] = {str(r["image"]) for r in stratum1_rows}
    job_idx = 0
    for bkey, frac in bucket_quotas:
        quota = int(round(max_composited * frac))
        pool = comp_candidates_by_domain.get(bkey, [])
        taken = 0
        for row in pool:
            if taken >= quota:
                break
            if str(row["image"]) in used_imgs:
                continue
            used_imgs.add(str(row["image"]))
            include_vert = (job_idx % 3 == 0)  # ~33% have 90/270 deg vertical margin text
            comp_jobs.append((job_idx, row, include_vert))
            job_idx += 1
            taken += 1

    # Top up from any remaining buckets if needed
    if len(comp_jobs) < max_composited:
        for bkey, pool in comp_candidates_by_domain.items():
            for row in pool:
                if len(comp_jobs) >= max_composited:
                    break
                if str(row["image"]) in used_imgs:
                    continue
                used_imgs.add(str(row["image"]))
                comp_jobs.append((job_idx, row, (job_idx % 3 == 0)))
                job_idx += 1

    out_img_dir.mkdir(parents=True, exist_ok=True)

    def _proc_comp_job(job: Tuple[int, Dict[str, Any], bool]) -> Optional[Dict[str, Any]]:
        jidx, row, include_vert = job
        local_rng = random.Random(seed * 100003 + jidx)
        src_p = Path(str(row["image"]))
        dst_p = out_img_dir / f"comp_{jidx:06d}.jpg"
        try:
            boxes, (h_px, w_px) = composite_prose_on_score_page(
                src_p,
                dst_p,
                existing_boxes=[],
                domain=str(row.get("domain", "printed")),
                capture=str(row.get("capture", "clean")),
                fonts=fonts,
                rng=local_rng,
                include_vertical_margin=include_vert,
            )
        except Exception:
            return None
        if not boxes:
            return None
        out_row = dict(row)
        out_row["image"] = str(dst_p)
        out_row["prose_gt_boxes"] = boxes
        out_row["prose_stratum"] = "composited_prose_on_score"
        out_row["prose_piece_key"] = _normalize_piece_key(row)
        out_row["width"] = w_px
        out_row["height"] = h_px
        return out_row

    stratum2_rows: List[Dict[str, Any]] = []
    if comp_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_proc_comp_job, comp_jobs):
                if res is not None:
                    stratum2_rows.append(res)

    # --- Stratum 3: Full-page 90 deg CW and 270 deg CW rotated pages ---
    rot_source_pool = list(stratum1_rows) + list(stratum2_rows)
    rng.shuffle(rot_source_pool)
    rot_jobs: List[Tuple[int, Dict[str, Any], int]] = []
    for ridx, base_row in enumerate(rot_source_pool[:max_rotated]):
        rot_deg = 90 if (ridx % 2 == 0) else 270
        rot_jobs.append((ridx, base_row, rot_deg))

    def _proc_rot_job(job: Tuple[int, Dict[str, Any], int]) -> Optional[Dict[str, Any]]:
        ridx, base_row, rot_deg = job
        src_p = Path(str(base_row["image"]))
        dst_p = out_img_dir / f"rot{rot_deg}_{ridx:06d}.jpg"
        try:
            with Image.open(src_p) as im_in:
                im = im_in.convert("RGB")
                if rot_deg == 90:
                    im_rot = im.transpose(Image.Transpose.ROTATE_270)
                else:
                    im_rot = im.transpose(Image.Transpose.ROTATE_90)
                im_rot.save(dst_p, format="JPEG", quality=90)
                w_px, h_px = im_rot.size
        except Exception:
            return None
        rot_boxes = transform_boxes_rotate_cw(base_row["prose_gt_boxes"], rot_deg)
        if not rot_boxes:
            return None
        out_row = dict(base_row)
        out_row["image"] = str(dst_p)
        out_row["prose_gt_boxes"] = rot_boxes
        out_row["prose_stratum"] = f"rotated_{rot_deg}deg"
        out_row["width"] = w_px
        out_row["height"] = h_px
        return out_row

    stratum3_rows: List[Dict[str, Any]] = []
    if rot_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_proc_rot_job, rot_jobs):
                if res is not None:
                    stratum3_rows.append(res)

    # --- Stratum 4: Pure non-prose negative controls ---
    stratum4_rows: List[Dict[str, Any]] = []
    for row in neg_candidates[:max_neg_controls]:
        out_row = dict(row)
        out_row["prose_gt_boxes"] = []
        out_row["prose_stratum"] = "neg_control_empty"
        out_row["prose_piece_key"] = _normalize_piece_key(row)
        stratum4_rows.append(out_row)

    # --- Stratum 5: Pixel-exact hw-score-sim handwritten prose boxes ---
    stratum5_rows: List[Dict[str, Any]] = []
    if hwsim_gt_dir is not None and max_hwsim > 0:
        stratum5_rows = load_hwsim_gt_dir_rows(
            hwsim_gt_dir,
            max_hwsim=max_hwsim,
            eval_stems=eval_stems,
            eval_shas=eval_shas,
            eval_source_ids=eval_sids,
            rng=rng,
        )

    all_rows = stratum1_rows + stratum2_rows + stratum3_rows + stratum4_rows + stratum5_rows

    # Normalize bekern_version="full" for any row whose bekern actually starts with <schema:full>
    for r in all_rows:
        if str(r.get("bekern_version", "")).strip().lower() not in ("full", "bekern-full"):
            beks = r.get("bekerns") or []
            if not beks:
                r["bekern_version"] = "full"
            else:
                b0 = Path(str(beks[0]))
                if b0.is_file():
                    head = b0.read_text(encoding="utf-8", errors="ignore")[:32]
                    if head.startswith("<schema:full>"):
                        r["bekern_version"] = "full"

    # Strict piece-level train/val split (variants & rotations of the same piece stay together)
    by_piece: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in all_rows:
        pk = str(r.get("prose_piece_key") or _normalize_piece_key(r))
        by_piece[pk].append(r)

    piece_keys = sorted(by_piece.keys())
    rng.shuffle(piece_keys)
    n_val_target = max(1, int(round(len(all_rows) * val_frac)))
    val_rows: List[Dict[str, Any]] = []
    train_rows: List[Dict[str, Any]] = []
    for pk in piece_keys:
        grp = by_piece[pk]
        if len(val_rows) < n_val_target:
            val_rows.extend(grp)
        else:
            train_rows.extend(grp)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_val.parent.mkdir(parents=True, exist_ok=True)
    with out_train.open("w", encoding="utf-8") as ft:
        for r in train_rows:
            ft.write(json.dumps(r, ensure_ascii=False) + "\n")
    with out_val.open("w", encoding="utf-8") as fv:
        for r in val_rows:
            fv.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Compute exact class & orientation stats
    def _stats(rows_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        cls_counts = collections.Counter({c: 0 for c in PROSE_CLASSES})
        orient_counts = collections.Counter({d: 0 for d in ORIENTATION_CLASSES})
        strata_counts = collections.Counter()
        total_boxes = 0
        for r in rows_list:
            strata_counts[str(r.get("prose_stratum", "unknown"))] += 1
            for b in r.get("prose_gt_boxes") or []:
                cls_counts[str(b["cls"])] += 1
                orient_counts[int(b["orientation_deg"])] += 1
                total_boxes += 1
        return {
            "n_rows": len(rows_list),
            "n_boxes": total_boxes,
            "strata": dict(strata_counts),
            "class_counts": {c: int(cls_counts[c]) for c in PROSE_CLASSES},
            "orientation_counts": {int(d): int(orient_counts[d]) for d in ORIENTATION_CLASSES},
        }

    train_pks = {str(r.get("prose_piece_key", "")) for r in train_rows}
    val_pks = {str(r.get("prose_piece_key", "")) for r in val_rows}
    overlap_pks = train_pks & val_pks

    return {
        "n_eval_leaked_skipped": n_leaked_skipped,
        "train_val_piece_overlap": len(overlap_pks),
        "train": _stats(train_rows),
        "val": _stats(val_rows),
        "out_train": str(out_train),
        "out_val": str(out_val),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build ProseLayoutHead 11-class + orientation_deg GT manifests")
    ap.add_argument("--source-manifest", type=Path, default=Path(r"D:\tmp\uni_fullpage_v3_140m_v5.jsonl"))
    ap.add_argument("--out-train", type=Path, default=Path(r"D:\tmp\prose_layout_gt_v5.jsonl"))
    ap.add_argument("--out-val", type=Path, default=Path(r"D:\tmp\prose_layout_gt_val.jsonl"))
    ap.add_argument("--out-img-dir", type=Path, default=Path(r"D:\tmp\prose_layout_gt_v5_imgs"))
    ap.add_argument("--max-real-xml", type=int, default=1200)
    ap.add_argument("--max-composited", type=int, default=2600)
    ap.add_argument("--max-rotated", type=int, default=900)
    ap.add_argument("--max-neg-controls", type=int, default=400)
    ap.add_argument("--hwsim-gt-dir", type=Path, default=None, help="Optional hw-score-sim@ccdec64 GT dir with prose_boxes JSONs")
    ap.add_argument("--max-hwsim", type=int, default=1000, help="Max hw-score-sim GT pages to ingest when --hwsim-gt-dir is set")
    ap.add_argument("--val-frac", type=float, default=0.09)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    summary = build_manifest(
        source_manifest=args.source_manifest,
        out_train=args.out_train,
        out_val=args.out_val,
        out_img_dir=args.out_img_dir,
        max_real_xml=args.max_real_xml,
        max_composited=args.max_composited,
        max_rotated=args.max_rotated,
        max_neg_controls=args.max_neg_controls,
        hwsim_gt_dir=args.hwsim_gt_dir,
        max_hwsim=args.max_hwsim,
        val_frac=args.val_frac,
        seed=args.seed,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

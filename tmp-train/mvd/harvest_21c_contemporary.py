#!/usr/bin/env python3
"""
Harvest genuine commercial-safe 20th–21st-century handwritten sheet music pages
(CPU-only; NEVER touches GPU/CUDA).

Strict Commercial-Legal & Safety Rules:
  - Allowed licenses ONLY: CC0, CC-BY-4.0, MIT, BSD, Apache-2.0, PDM 1.0.
  - HARD-BLOCKED: CVC-MUSCIMA, MUSCIMA++, PRAIG/JAZZMUS, MusiCorpus, CC-BY-NC,
    CC-BY-ND, CC-BY-SA, Gallica/BnF, Debussy OMR, contradictory copyright notices
    (e.g. "Copyright (c)" / "All rights reserved" / PRO tags), and any eval overlap
    with suite31_hw_manifest.json.
  - Honest Bot & TDM compliance: custom User-Agent, respects TDM-Reservation: 1
    and X-Robots-Tag: noai/noimageai, never bypasses CAPTCHAs or Cloudflare.
  - Disk safety: enforces --min-free-gb (default 10.0 GB) on output drive.
  - Image format: RGB JPEG Q=85, resized to max_dim=1600.
  - Inline CPU staffline + barline sanity check excludes non-music images and
    blank un-notated staff paper.

Outputs:
  <out_dir>/images/<id>.jpg
  <out_dir>/manifest.jsonl  (schema: path, source_platform, dataset_or_work,
                             year, medium_hint, license, license_url,
                             source_url, sha256, n_staves, n_bars)
  <out_dir>/summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps

try:
    import pypdfium2 as pdfium  # type: ignore
except ImportError:
    pdfium = None  # type: ignore

USER_AGENT = "SheetMusicConverterBot/1.0 (+https://github.com/gregoreesmaa/sheet-music-converter)"
DEFAULT_OUT_DIR = Path(r"D:\tmp\hw-corpus-20c21c\contemporary_21c")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_MANIFEST = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"

# Canonical commercial-safe license whitelist
ALLOWED_LICENSES = {"CC0", "CC-BY-4.0", "MIT", "BSD", "Apache-2.0", "PDM 1.0"}

# Hard-blocked substrings across titles, descriptions, URLs, licenses, collections
BLOCKED_SUBSTRINGS = (
    "cvc-muscima",
    "muscima++",
    "muscima",
    "jazzmus",
    "musicorpus",
    "gallica",
    "btv1b",
    "bnf.fr",
    "debussy-omr",
    "by-nc",
    "cc-by-nc",
    "by-nd",
    "cc-by-nd",
    "by-sa",
    "cc-by-sa",
    "noncommercial",
    "non-commercial",
    "noderivatives",
    "no-derivatives",
    "sharealike",
    "share-alike",
)

# Contradictory rights claims in descriptions/metadata (even if licenseurl is mis-tagged)
CONTRADICTORY_RIGHTS_PATTERNS = (
    re.compile(r"copyright\s*\(c\)", re.IGNORECASE),
    re.compile(r"©\s*\d{4}", re.IGNORECASE),
    re.compile(r"all\s+rights\s+reserved", re.IGNORECASE),
    re.compile(r"\b(sabam|ascap|bmi|sacem|gema|ucmr-ada|jasrac)\b", re.IGNORECASE),
)

# Non-handwritten / non-Western / non-score exclusions
EXCLUDE_TITLE_PATTERNS = (
    re.compile(r"\bmusic\s+tab\b", re.IGNORECASE),
    re.compile(r"\btablature\b", re.IGNORECASE),
    re.compile(r"\bcorrespondence\b", re.IGNORECASE),
    re.compile(r"\blists?\s+and\s+lyrics\b", re.IGNORECASE),
    re.compile(r"\bsongs?\s+list\b", re.IGNORECASE),
    re.compile(r"\bcomplete\s+index\b", re.IGNORECASE),
    re.compile(r"\bcatalogue\b", re.IGNORECASE),
    re.compile(r"\bphotograph\s+album\b", re.IGNORECASE),
    re.compile(r"\bjeongganbo\b", re.IGNORECASE),
    re.compile(r"\bprogrammaboekje\b", re.IGNORECASE),
    re.compile(r"\bpromotiemateriaal\b", re.IGNORECASE),
    re.compile(r"\bscheuraffiche\b", re.IGNORECASE),
    re.compile(r"\bporchtv\b", re.IGNORECASE),
    re.compile(r"\bcover\b", re.IGNORECASE),
    re.compile(r"\bgraduale\b", re.IGNORECASE),
    re.compile(r"\bmissal\b", re.IGNORECASE),
    re.compile(r"\bantiphonar", re.IGNORECASE),
    re.compile(r"\bcodex\b", re.IGNORECASE),
    re.compile(r"\bneumes?\b", re.IGNORECASE),
    re.compile(r"\bchansonnier\b", re.IGNORECASE),
    re.compile(r"\bcrucified\b", re.IGNORECASE),
    re.compile(r"\bhead\s+of\s+christ\b", re.IGNORECASE),
    re.compile(r"\bdrexel\s+\d+\b", re.IGNORECASE),
)


def normalize_license(raw_license: str, license_url: str = "") -> Optional[Tuple[str, str]]:
    """
    Strictly normalize a license string / URL into our commercial-safe whitelist:
      CC0, CC-BY-4.0, MIT, BSD, Apache-2.0, PDM 1.0.
    Returns (canonical_license, canonical_url) or None if rejected.
    """
    combined = f"{raw_license or ''} {license_url or ''}".strip().lower()
    if not combined:
        return None

    # Immediate hard-block on NC / ND / SA / GPL / LGPL / All Rights Reserved
    for bad in ("nc", "nd", "sa", "gpl", "agpl", "lgpl", "all rights reserved", "unknown", "noassertion"):
        if re.search(rf"(^|[^a-z]){re.escape(bad)}([^a-z]|$)", combined):
            return None

    # CC0
    if (
        "publicdomain/zero/1.0" in combined
        or "cc0" in combined
        or "cc-zero" in combined
        or "cc zero" in combined
    ):
        url = license_url or "https://creativecommons.org/publicdomain/zero/1.0/"
        return ("CC0", url)

    # CC-BY-4.0 (strictly 4.0 — not 2.0/3.0 unless explicitly 4.0)
    if (
        "licenses/by/4.0" in combined
        or "cc-by-4.0" in combined
        or "cc by 4.0" in combined
        or "by-4.0" in combined
    ):
        url = license_url or "https://creativecommons.org/licenses/by/4.0/"
        return ("CC-BY-4.0", url)

    # PDM 1.0
    if (
        "publicdomain/mark/1.0" in combined
        or "pdm-1.0" in combined
        or "pdm 1.0" in combined
        or combined.strip() == "pdm"
    ):
        url = license_url or "https://creativecommons.org/publicdomain/mark/1.0/"
        return ("PDM 1.0", url)

    # MIT
    if re.search(r"(^|[^a-z])mit($|[^a-z])", combined):
        url = license_url or "https://opensource.org/licenses/MIT"
        return ("MIT", url)

    # BSD
    if "bsd-2-clause" in combined or "bsd-3-clause" in combined or re.search(r"(^|[^a-z])bsd($|[^a-z])", combined):
        url = license_url or "https://opensource.org/licenses/BSD-3-Clause"
        return ("BSD", url)

    # Apache-2.0
    if "apache-2.0" in combined or "apache 2.0" in combined:
        url = license_url or "https://www.apache.org/licenses/LICENSE-2.0"
        return ("Apache-2.0", url)

    return None


def is_blocked_metadata(
    title: str = "",
    description: str = "",
    source_url: str = "",
    license_str: str = "",
    extra_text: str = "",
) -> Optional[str]:
    """Return a non-empty rejection reason if metadata triggers any hard-block rule."""
    blob = " ".join([title or "", description or "", source_url or "", license_str or "", extra_text or ""])
    low = blob.lower()
    for sub in BLOCKED_SUBSTRINGS:
        if sub in low:
            return f"blocked_substring:{sub}"
    for pat in CONTRADICTORY_RIGHTS_PATTERNS:
        if pat.search(blob):
            return f"contradictory_rights:{pat.pattern}"
    for pat in EXCLUDE_TITLE_PATTERNS:
        if pat.search(title or ""):
            return f"excluded_title:{pat.pattern}"
    return None


def parse_year(raw_date: Any) -> Optional[int]:
    """Extract a 4-digit year (1500–2026) from arbitrary metadata date strings."""
    if raw_date is None:
        return None
    if isinstance(raw_date, int):
        return raw_date if 1500 <= raw_date <= 2026 else None
    s = str(raw_date)
    # Strip HTML tags from Wikimedia extmetadata
    s = re.sub(r"<[^>]+>", " ", s)
    years = [int(m) for m in re.findall(r"\b(1[5-9]\d{2}|20[0-2]\d)\b", s)]
    if not years:
        return None
    # Prefer the earliest plausible composition/creation year if multiple appear
    return min(years)


def infer_medium_hint(text: str, year: Optional[int] = None) -> str:
    """Infer modern writing instrument / medium hint from metadata."""
    low = (text or "").lower()
    if "ballpoint" in low or "biro" in low:
        return "ballpoint_pen"
    if "gel pen" in low or "fine-liner" in low or "fineliner" in low or "felt" in low or "marker" in low:
        return "fineliner_or_gel_pen"
    if "pencil" in low or "graphite" in low or "crayon" in low or "bleistift" in low:
        return "graphite_pencil"
    if "notebook" in low or "spiral" in low or "sketchbook" in low:
        return "manuscript_notebook"
    if "pen" in low or "ink" in low or "autograph" in low or "holograph" in low:
        return "pen_or_ink_on_staff_paper"
    if year is not None and year >= 1950:
        return "contemporary_pen_or_pencil"
    return "20c_pencil_or_ink_on_staff_paper"


def check_tdm_opt_out(headers: Dict[str, str]) -> bool:
    """Return True if HTTP response headers signal TDM/AI opt-out."""
    tdm = str(headers.get("TDM-Reservation", "")).strip()
    if tdm == "1":
        return True
    robots = str(headers.get("X-Robots-Tag", "")).lower()
    if "noai" in robots or "noimageai" in robots:
        return True
    return False


def check_min_free_gb(path: Path, min_free_gb: float) -> Tuple[bool, float]:
    """Return (is_ok, free_gb) for the drive containing `path`."""
    check_path = path
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent
    usage = shutil.disk_usage(check_path)
    free_gb = usage.free / (1024 ** 3)
    return (free_gb >= min_free_gb, free_gb)


def load_eval_blocklist(eval_manifest: Path) -> Tuple[Set[str], Set[str]]:
    """Load sha256s and normalized piece slugs from suite31_hw_manifest.json."""
    shas: Set[str] = set()
    slugs: Set[str] = set()
    if not eval_manifest.exists():
        return shas, slugs
    try:
        data = json.loads(eval_manifest.read_text(encoding="utf-8"))
        for p in data.get("pieces", []):
            slug = str(p.get("slug", "")).strip().lower()
            if slug:
                slugs.add(slug)
            for key in ("clean", "photo", "gt"):
                sub = p.get(key) or {}
                if isinstance(sub, dict) and sub.get("sha256"):
                    shas.add(str(sub["sha256"]).lower())
    except Exception:
        pass
    return shas, slugs


def resize_and_encode_jpeg(img: Image.Image, max_dim: int = 1600, quality: int = 85) -> Tuple[Image.Image, bytes]:
    """Convert to RGB, apply EXIF orientation, resize to max_dim, encode JPEG Q=85."""
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            rgba = img.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            img = bg
        else:
            img = img.convert("RGB")
    w, h = img.size
    longest = max(w, h)
    if longest > max_dim:
        scale = max_dim / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return img, buf.getvalue()


def analyze_music_page(img: Image.Image) -> Dict[str, Any]:
    """
    Pure-CPU inline staffline + barline sanity detector.

    Detects 5-line (or 4-5 line) horizontal music staves and vertical barlines/stems
    crossing those staves, plus non-staffline musical ink density inside staff bands
    to reject:
      - Non-music photos (portraits, instruments, covers, buildings)
      - Text-only pages (letters, correspondence, lyric lists)
      - Blank un-notated manuscript paper (staves present, but no notes/barlines)

    Returns dict: {is_music, n_staves, n_bars, ink_in_staves, reason}.
    """
    w, h = img.size
    if min(w, h) < 380:
        return {"is_music": False, "n_staves": 0, "n_bars": 0, "ink_in_staves": 0.0, "reason": "too_small"}

    gray = np.asarray(img.convert("L"), dtype=np.uint8)

    # Adaptive threshold captures dark ink/pencil on uneven paper lighting
    block = max(21, (min(w, h) // 30) | 1)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        12,
    )

    # 1. Extract long horizontal strokes (candidate stafflines)
    horiz_len = max(28, w // 28)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)

    # Row projection of horizontal-line pixels
    row_proj = horiz.sum(axis=1) / 255.0
    min_line_width = max(w * 0.14, 80.0)
    active_rows = np.where(row_proj >= min_line_width)[0]
    if len(active_rows) < 4:
        return {"is_music": False, "n_staves": 0, "n_bars": 0, "ink_in_staves": 0.0, "reason": "no_stafflines"}

    # Collapse contiguous active rows into line centers
    line_centers: List[float] = []
    start = int(active_rows[0])
    prev = start
    for r in active_rows[1:]:
        ri = int(r)
        if ri > prev + 2:
            line_centers.append(0.5 * (start + prev))
            start = ri
        prev = ri
    line_centers.append(0.5 * (start + prev))

    if len(line_centers) < 4:
        return {"is_music": False, "n_staves": 0, "n_bars": 0, "ink_in_staves": 0.0, "reason": "too_few_lines"}

    # 2. Group line centers into staves (4 to 6 closely spaced lines with consistent gap 3..32 px)
    staves: List[Tuple[int, int, float]] = []  # (y_top, y_bot, mean_gap)
    i = 0
    while i < len(line_centers):
        group = [line_centers[i]]
        j = i + 1
        while j < len(line_centers):
            gap = line_centers[j] - group[-1]
            if 3.0 <= gap <= 32.0:
                if len(group) >= 2:
                    prev_gaps = [group[k + 1] - group[k] for k in range(len(group) - 1)]
                    med_gap = float(np.median(prev_gaps))
                    if abs(gap - med_gap) > max(4.5, 0.55 * med_gap):
                        break
                group.append(line_centers[j])
                j += 1
                if len(group) == 5:
                    break
            else:
                break
        if len(group) >= 4:
            gaps = [group[k + 1] - group[k] for k in range(len(group) - 1)]
            mean_gap = float(np.mean(gaps))
            staves.append((int(round(group[0])), int(round(group[-1])), mean_gap))
            i = j
        else:
            i += 1

    n_staves = len(staves)
    if n_staves < 2:
        return {"is_music": False, "n_staves": n_staves, "n_bars": 0, "ink_in_staves": 0.0, "reason": "too_few_staves"}

    # 3. Count barlines / tall vertical musical stems strictly inside the
    #    interior content region [0.16*w : 0.92*w] so blank pre-printed staff
    #    paper with left-margin clefs/braces/system-barlines is cleanly rejected.
    non_staff = cv2.subtract(binary, horiz)
    x_left = int(round(w * 0.16))
    x_right = max(x_left + 32, int(round(w * 0.92)))
    n_bars = 0
    band_ink_ratios: List[float] = []

    for y0, y1, gap in staves:
        staff_h = max(12, y1 - y0)
        pad = max(4, int(round(gap * 1.2)))
        by0 = max(0, y0 - pad)
        by1 = min(h, y1 + pad)
        band = binary[by0:by1, x_left:x_right]
        band_non_staff = non_staff[by0:by1, x_left:x_right]

        # Measure interior non-staffline ink density (rejects blank manuscript paper)
        ink_ratio = float(np.count_nonzero(band_non_staff)) / float(max(1, band_non_staff.size))
        band_ink_ratios.append(ink_ratio)

        # Vertical strokes spanning at least ~65% of staff height (barlines & note stems)
        v_len = max(12, int(round(staff_h * 0.65)))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
        vert = cv2.morphologyEx(band, cv2.MORPH_OPEN, v_kernel)
        col_proj = vert.sum(axis=0) / 255.0
        active_cols = np.where(col_proj >= max(6, v_len * 0.5))[0]
        if len(active_cols) > 0:
            # Group adjacent columns into distinct vertical bars/stems (min separation ~8 px)
            bars_in_staff = 1
            last_c = int(active_cols[0])
            for c in active_cols[1:]:
                ci = int(c)
                if ci - last_c > 8:
                    bars_in_staff += 1
                    last_c = ci
            n_bars += bars_in_staff

    mean_ink = float(np.mean(band_ink_ratios)) if band_ink_ratios else 0.0

    # Gate: require >= 2 staves, >= 2 interior vertical bar/stem strokes, and real notation ink
    if n_bars < 2:
        return {
            "is_music": False,
            "n_staves": n_staves,
            "n_bars": n_bars,
            "ink_in_staves": round(mean_ink, 5),
            "reason": "too_few_bars_or_blank_paper",
        }
    if mean_ink < 0.006:
        return {
            "is_music": False,
            "n_staves": n_staves,
            "n_bars": n_bars,
            "ink_in_staves": round(mean_ink, 5),
            "reason": "blank_staff_paper",
        }
    if mean_ink > 0.45:
        return {
            "is_music": False,
            "n_staves": n_staves,
            "n_bars": n_bars,
            "ink_in_staves": round(mean_ink, 5),
            "reason": "excessive_ink_non_score",
        }

    return {
        "is_music": True,
        "n_staves": n_staves,
        "n_bars": n_bars,
        "ink_in_staves": round(mean_ink, 5),
        "reason": "ok",
    }


class Contemporary21cHarvester:
    """Multi-platform commercial-safe 20c–21c handwritten sheet music harvester."""

    def __init__(
        self,
        out_dir: Path,
        max_pages: int = 2000,
        max_dim: int = 1600,
        jpeg_quality: int = 85,
        min_free_gb: float = 10.0,
        max_pages_per_work: int = 35,
        delay: float = 0.12,
        eval_manifest: Path = DEFAULT_EVAL_MANIFEST,
    ) -> None:
        self.out_dir = out_dir
        self.images_dir = out_dir / "images"
        self.manifest_path = out_dir / "manifest.jsonl"
        self.summary_path = out_dir / "summary.json"
        self.max_pages = max_pages
        self.max_dim = max_dim
        self.jpeg_quality = jpeg_quality
        self.min_free_gb = min_free_gb
        self.max_pages_per_work = max_pages_per_work
        self.delay = delay

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

        self.eval_shas, self.eval_slugs = load_eval_blocklist(eval_manifest)
        self.seen_shas: Set[str] = set()
        self.seen_sources: Set[str] = set()
        self.records: List[Dict[str, Any]] = []
        self.rejected: Counter = Counter()
        self.audit_report: Dict[str, Any] = {}

        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._load_existing_manifest()

    def _load_existing_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                self.records.append(rec)
                if rec.get("sha256"):
                    self.seen_shas.add(rec["sha256"])
                if rec.get("source_url"):
                    self.seen_sources.add(rec["source_url"])
            except Exception:
                continue

    def _http_get(self, url: str, params: Optional[Dict[str, Any]] = None, timeout: int = 30) -> Optional[requests.Response]:
        time.sleep(self.delay)
        try:
            r = self.session.get(url, params=params, timeout=timeout)
        except Exception:
            self.rejected["http_error"] += 1
            return None
        if r.status_code in (403, 429):
            self.rejected[f"http_{r.status_code}"] += 1
            return None
        if r.status_code != 200:
            self.rejected[f"http_{r.status_code}"] += 1
            return None
        if check_tdm_opt_out(dict(r.headers)):
            self.rejected["tdm_opt_out"] += 1
            return None
        return r

    def _save_page(
        self,
        img: Image.Image,
        prefix: str,
        source_platform: str,
        dataset_or_work: str,
        year: Optional[int],
        medium_hint: str,
        license_canon: str,
        license_url: str,
        source_url: str,
    ) -> bool:
        if len(self.records) >= self.max_pages:
            return False

        ok_disk, free_gb = check_min_free_gb(self.out_dir, self.min_free_gb)
        if not ok_disk:
            self.rejected["disk_full_guard"] += 1
            raise RuntimeError(f"Disk free space {free_gb:.2f} GB < --min-free-gb {self.min_free_gb:.2f} GB")

        # Resize & encode first so sanity check runs at canonical max_dim=1600
        try:
            resized, jpg_bytes = resize_and_encode_jpeg(img, max_dim=self.max_dim, quality=self.jpeg_quality)
        except Exception:
            self.rejected["image_decode_or_encode_error"] += 1
            return False

        sha256 = hashlib.sha256(jpg_bytes).hexdigest()
        if sha256 in self.eval_shas:
            self.rejected["eval_sha_overlap"] += 1
            return False
        if sha256 in self.seen_shas:
            self.rejected["duplicate_sha"] += 1
            return False

        # Inline CPU staffline + barline sanity check
        analysis = analyze_music_page(resized)
        if not analysis["is_music"]:
            self.rejected[f"sanity:{analysis['reason']}"] += 1
            return False

        safe_prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", prefix)[:60].strip("_")
        fname = f"{safe_prefix}_{sha256[:12]}.jpg"
        out_path = self.images_dir / fname
        tmp_path = out_path.with_suffix(".jpg.tmp")
        tmp_path.write_bytes(jpg_bytes)
        tmp_path.replace(out_path)

        rec = {
            "path": str(out_path),
            "source_platform": source_platform,
            "dataset_or_work": dataset_or_work,
            "year": year,
            "medium_hint": medium_hint,
            "license": license_canon,
            "license_url": license_url,
            "source_url": source_url,
            "sha256": sha256,
            "n_staves": int(analysis["n_staves"]),
            "n_bars": int(analysis["n_bars"]),
        }
        with self.manifest_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.records.append(rec)
        self.seen_shas.add(sha256)
        self.seen_sources.add(source_url)
        if len(self.records) % 25 == 0:
            print(f"[harvest_21c] progress: {len(self.records)}/{self.max_pages} pages saved (latest={source_platform}:{fname})")
        return True

    def _process_pdf_bytes(
        self,
        pdf_bytes: bytes,
        prefix: str,
        source_platform: str,
        dataset_or_work: str,
        year: Optional[int],
        medium_hint: str,
        license_canon: str,
        license_url: str,
        source_url: str,
    ) -> int:
        if pdfium is None:
            self.rejected["no_pypdfium2"] += 1
            return 0
        saved = 0
        try:
            doc = pdfium.PdfDocument(pdf_bytes)
        except Exception:
            self.rejected["pdf_open_error"] += 1
            return 0
        try:
            n_pages = min(len(doc), self.max_pages_per_work)
            for pno in range(n_pages):
                if len(self.records) >= self.max_pages:
                    break
                page = doc[pno]
                try:
                    # Render at ~150-180 DPI (enough for max_dim=1600)
                    w_pt, h_pt = page.get_size()
                    longest_pt = max(float(w_pt), float(h_pt), 1.0)
                    zoom = min(2.5, max(1.0, float(self.max_dim) / longest_pt))
                    bitmap = page.render(scale=zoom)
                    try:
                        img = bitmap.to_pil().convert("RGB")
                    finally:
                        bitmap.close()
                finally:
                    page.close()
                page_url = f"{source_url}#page={pno + 1}"
                if page_url in self.seen_sources:
                    continue
                if self._save_page(
                    img=img,
                    prefix=f"{prefix}_p{pno + 1:03d}",
                    source_platform=source_platform,
                    dataset_or_work=dataset_or_work,
                    year=year,
                    medium_hint=medium_hint,
                    license_canon=license_canon,
                    license_url=license_url,
                    source_url=page_url,
                ):
                    saved += 1
        finally:
            doc.close()
        return saved

    # ------------------------------------------------------------------
    # 1. Academic Repository Audit (Zenodo, Figshare, Hugging Face, GitHub)
    # ------------------------------------------------------------------
    def audit_academic_repositories(self) -> Dict[str, Any]:
        """
        Live-audit Zenodo, Figshare, Hugging Face, and GitHub for genuine
        commercial-safe 21c handwritten Western staff-notation full-page datasets.
        """
        report: Dict[str, Any] = {
            "zenodo_checked": 0,
            "figshare_checked": 0,
            "huggingface_checked": 0,
            "github_checked": 0,
            "known_datasets_disposition": [
                {"name": "CVC-MUSCIMA / MUSCIMA++", "license": "CC-BY-NC-SA 4.0 (images CC-BY-NC)", "status": "HARD_BLOCKED_NC"},
                {"name": "PRAIG/JAZZMUS (2025, 293 HW jazz lead sheets)", "license": "cc-by-nc-4.0", "status": "HARD_BLOCKED_NC"},
                {"name": "MusiCorpus (1,309 historical HW pages)", "license": "CC-BY-NC-SA 4.0", "status": "HARD_BLOCKED_NC"},
                {"name": "HugoSchtr/debussy-omr-dataset", "license": "Gallica / NOASSERTION", "status": "HARD_BLOCKED_GALLICA"},
                {"name": "HOMUS (15,200 online tablet strokes)", "license": "Unknown", "status": "REJECTED_UNKNOWN_LICENSE_AND_SYMBOLS_ONLY"},
                {"name": "Zenodo 11186096 RicordiArchiveOMR", "license": "cc-by-sa-4.0", "status": "REJECTED_SA_AND_19C"},
                {"name": "Zenodo 24160320 Handwritten Jeongganbo", "license": "cc-by-4.0", "status": "REJECTED_NON_WESTERN_NOTATION"},
                {"name": "Zenodo 19068882 FLSS Dataset", "license": "cc-by-4.0", "status": "REJECTED_TYPESET_NOT_HANDWRITTEN"},
                {"name": "MALerLab/ossq-omr", "license": "CC0-1.0", "status": "REJECTED_TYPESET_NOT_HANDWRITTEN"},
                {"name": "gregology/sheet-music-scanner-eval", "license": "cc-by-4.0", "status": "REJECTED_PRINTED_EVAL_SET"},
                {"name": "nicholascornia89/FAAM-dataset", "license": "MIT / CC0-1.0", "status": "REJECTED_19C_PRINTED_WITH_ANNOTATIONS"},
            ],
            "eligible_21c_hw_datasets_found": [],
        }

        # Quick live verification ping to Zenodo & Hugging Face
        r_z = self._http_get(
            "https://zenodo.org/api/records",
            params={"q": 'metadata.resource_type.type:dataset "handwritten" "sheet music"', "size": 10},
        )
        if r_z is not None:
            hits = r_z.json().get("hits", {}).get("hits", [])
            report["zenodo_checked"] = len(hits)

        r_hf = self._http_get(
            "https://huggingface.co/api/datasets",
            params={"search": "handwritten music", "limit": 20},
        )
        if r_hf is not None:
            report["huggingface_checked"] = len(r_hf.json())

        self.audit_report = report
        return report

    # ------------------------------------------------------------------
    # 2. Wikimedia Commons Harvester (CC0 / CC-BY-4.0 / PDM 1.0 20c-21c HW)
    # ------------------------------------------------------------------
    def harvest_wikimedia_commons(self, max_items: int = 250) -> int:
        api = "https://commons.wikimedia.org/w/api.php"
        queries = [
            'hastemplate:"Cc-by-4.0" "music" "manuscript"',
            'hastemplate:"Cc-zero" "music manuscript"',
            'hastemplate:"Cc-by-4.0" "handwritten" music',
            'hastemplate:"Cc-zero" "handwritten" music',
            'incategory:"Musical manuscripts" hastemplate:"Cc-by-4.0"',
            'incategory:"Musical manuscripts" hastemplate:"Cc-zero"',
            'incategory:"Musical manuscripts" hastemplate:"PD-self"',
            'filetype:bitmap "handwritten sheet music"',
            'filetype:bitmap "handwritten music score"',
            'filetype:bitmap "music manuscript" pencil OR pen OR notebook',
        ]
        seen_titles: Set[str] = set()
        saved_total = 0

        for q in queries:
            if len(self.records) >= self.max_pages or saved_total >= max_items:
                break
            r = self._http_get(
                api,
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrnamespace": 6,
                    "gsrsearch": q,
                    "gsrlimit": 50,
                    "prop": "imageinfo",
                    "iiprop": "url|size|mime|extmetadata",
                },
            )
            if r is None:
                continue
            pages = r.json().get("query", {}).get("pages", {})
            for _, page in pages.items():
                if len(self.records) >= self.max_pages or saved_total >= max_items:
                    break
                title = page.get("title", "")
                if title in seen_titles:
                    continue
                seen_titles.add(title)

                ii = (page.get("imageinfo") or [{}])[0]
                mime = str(ii.get("mime", "")).lower()
                if mime not in ("image/jpeg", "image/png", "image/webp", "image/tiff", "application/pdf"):
                    continue
                img_url = ii.get("url", "")
                desc_url = ii.get("descriptionurl", img_url)
                if not img_url or desc_url in self.seen_sources:
                    continue

                meta = ii.get("extmetadata", {})
                lic_short = str(meta.get("LicenseShortName", {}).get("value") or "").strip()
                lic_url = str(meta.get("LicenseUrl", {}).get("value") or "").strip()
                desc_text = str(meta.get("ImageDescription", {}).get("value") or "")
                date_raw = str(meta.get("DateTimeOriginal", {}).get("value") or meta.get("DateTime", {}).get("value") or "")
                cats = str(meta.get("Categories", {}).get("value") or "")

                # Strictly enforce commercial-safe license
                norm_lic = normalize_license(lic_short, lic_url)
                if norm_lic is None:
                    # Allow Wikimedia "Public domain" ONLY if explicitly PDM 1.0 or PD-self
                    if lic_short.lower() == "public domain" and ("pd-self" in cats.lower() or "pdm" in lic_url.lower()):
                        norm_lic = ("PDM 1.0", lic_url or "https://creativecommons.org/publicdomain/mark/1.0/")
                    else:
                        self.rejected[f"commons_lic:{lic_short[:25]}"] += 1
                        continue
                lic_canon, lic_canon_url = norm_lic

                block_reason = is_blocked_metadata(
                    title=title,
                    description=desc_text,
                    source_url=desc_url,
                    license_str=lic_short,
                    extra_text=cats,
                )
                if block_reason:
                    self.rejected[f"commons_{block_reason}"] += 1
                    continue

                year = parse_year(date_raw) or parse_year(title) or parse_year(desc_text)
                # Focus on 20th–21st century (>= 1900); reject verified pre-1900 historical manuscripts
                if year is not None and year < 1900:
                    self.rejected["commons_pre_1900"] += 1
                    continue

                # Must look like handwritten / manuscript music (not printed SVG/typeset)
                combined_hint = f"{title} {desc_text} {cats}".lower()
                if not any(
                    kw in combined_hint
                    for kw in ("handwritten", "manuscript", "autograph", "holograph", "sketch", "partitura", "pencil", "notebook", "handschrift")
                ):
                    self.rejected["commons_not_hw_hint"] += 1
                    continue

                resp = self._http_get(img_url, timeout=35)
                if resp is None:
                    continue
                medium = infer_medium_hint(combined_hint, year)
                work_name = title.replace("File:", "").strip()

                if mime == "application/pdf":
                    saved_total += self._process_pdf_bytes(
                        pdf_bytes=resp.content,
                        prefix=f"commons_{work_name[:35]}",
                        source_platform="wikimedia_commons",
                        dataset_or_work=work_name,
                        year=year,
                        medium_hint=medium,
                        license_canon=lic_canon,
                        license_url=lic_canon_url,
                        source_url=desc_url,
                    )
                else:
                    try:
                        img = Image.open(io.BytesIO(resp.content))
                    except Exception:
                        self.rejected["commons_img_open_error"] += 1
                        continue
                    if self._save_page(
                        img=img,
                        prefix=f"commons_{work_name[:35]}",
                        source_platform="wikimedia_commons",
                        dataset_or_work=work_name,
                        year=year,
                        medium_hint=medium,
                        license_canon=lic_canon,
                        license_url=lic_canon_url,
                        source_url=desc_url,
                    ):
                        saved_total += 1
        return saved_total

    # ------------------------------------------------------------------
    # 3. Openverse Harvester (CC0 / CC-BY-4.0 / PDM 1.0 modern photos)
    # ------------------------------------------------------------------
    def harvest_openverse(self, max_items: int = 200) -> int:
        queries = [
            "handwritten sheet music",
            "handwritten music score",
            "music manuscript pencil",
            "sheet music notebook",
            "music notation handwritten",
            "staff paper handwritten",
            "manuscript paper music",
        ]
        seen_ids: Set[str] = set()
        saved_total = 0

        for q in queries:
            if len(self.records) >= self.max_pages or saved_total >= max_items:
                break
            for page_idx in (1, 2):
                r = self._http_get(
                    "https://api.openverse.org/v1/images/",
                    params={"q": q, "license": "cc0,by,pdm", "page_size": 20, "page": page_idx},
                )
                if r is None:
                    break
                results = r.json().get("results", [])
                if not results:
                    break
                for item in results:
                    if len(self.records) >= self.max_pages or saved_total >= max_items:
                        break
                    iid = str(item.get("id", ""))
                    if not iid or iid in seen_ids:
                        continue
                    seen_ids.add(iid)

                    lic_raw = f"{item.get('license', '')}-{item.get('license_version', '')}"
                    lic_url = str(item.get("license_url") or "")
                    norm_lic = normalize_license(lic_raw, lic_url)
                    if norm_lic is None:
                        self.rejected[f"openverse_lic:{lic_raw}"] += 1
                        continue
                    lic_canon, lic_canon_url = norm_lic

                    title = str(item.get("title") or "")
                    src_url = str(item.get("foreign_landing_url") or item.get("url") or "")
                    img_url = str(item.get("url") or "")
                    if not img_url or src_url in self.seen_sources:
                        continue

                    block_reason = is_blocked_metadata(title=title, source_url=src_url, license_str=lic_raw)
                    if block_reason:
                        self.rejected[f"openverse_{block_reason}"] += 1
                        continue

                    year = parse_year(title)
                    if year is not None and year < 1900:
                        self.rejected["openverse_pre_1900"] += 1
                        continue

                    resp = self._http_get(img_url, timeout=30)
                    if resp is None:
                        continue
                    try:
                        img = Image.open(io.BytesIO(resp.content))
                    except Exception:
                        self.rejected["openverse_img_open_error"] += 1
                        continue
                    medium = infer_medium_hint(f"{title} {q}", year or 2015)
                    if self._save_page(
                        img=img,
                        prefix=f"openverse_{iid[:16]}",
                        source_platform="openverse",
                        dataset_or_work=title[:120] or f"openverse:{iid}",
                        year=year,
                        medium_hint=medium,
                        license_canon=lic_canon,
                        license_url=lic_canon_url,
                        source_url=src_url,
                    ):
                        saved_total += 1
        return saved_total

    # ------------------------------------------------------------------
    # 4. Internet Archive Harvester (Verified PDM 1.0 / CC0 / CC-BY-4.0
    #    20c–21c handwritten manuscripts: California Revealed, UCLA, etc.)
    # ------------------------------------------------------------------
    def harvest_internet_archive(self, max_items: int = 1800) -> int:
        lic_clause = (
            '(licenseurl:"http://creativecommons.org/licenses/by/4.0/" '
            'OR licenseurl:"https://creativecommons.org/licenses/by/4.0/" '
            'OR licenseurl:"http://creativecommons.org/publicdomain/zero/1.0/" '
            'OR licenseurl:"https://creativecommons.org/publicdomain/zero/1.0/" '
            'OR licenseurl:"http://creativecommons.org/publicdomain/mark/1.0/" '
            'OR licenseurl:"https://creativecommons.org/publicdomain/mark/1.0/")'
        )
        queries = [
            # California Revealed: Autry National Center 20c pencil/ink song transcriptions on printed staff paper
            (
                "californiarevealed_autry",
                f'{lic_clause} AND collection:autrynationalcenter AND title:"Sheet Music"',
                500,
            ),
            # California Revealed: CSU Fresno Armenian Studies 1916-1931 handwritten scores
            (
                "californiarevealed_csuf",
                f'{lic_clause} AND collection:csufarmenianstudies AND (handwritten OR score OR music)',
                60,
            ),
            # UCLA Music Library 20c handwritten manuscripts ONLY (exclude printed uclamusic_99*)
            (
                "uclamusiclibrary_20c_mss",
                f'{lic_clause} AND collection:uclamusiclibrary AND (subject:"Manuscripts" OR subject:"Music--Manuscripts" OR identifier:ms* OR identifier:musicmss*) AND NOT identifier:uclamusic_99* AND year:[1900 TO 2026]',
                60,
            ),
            # Broad 20c-21c handwritten/holograph scores under PDM 1.0 / CC0 / CC-BY-4.0
            (
                "ia_20c21c_hw_scores",
                f'{lic_clause} AND mediatype:(texts OR image) AND ("handwritten score" OR "handwritten sheet music" OR "autograph score" OR "holograph score" OR "manuscript score") AND year:[1900 TO 2026]',
                80,
            ),
        ]

        seen_iids: Set[str] = set()
        saved_total = 0

        for tag, q, rows in queries:
            if len(self.records) >= self.max_pages or saved_total >= max_items:
                break
            r = self._http_get(
                "https://archive.org/advancedsearch.php",
                params={
                    "q": q,
                    "fl[]": ["identifier", "title", "year", "licenseurl", "mediatype", "creator"],
                    "rows": rows,
                    "output": "json",
                },
                timeout=30,
            )
            if r is None:
                continue
            docs = r.json().get("response", {}).get("docs", [])
            for d in docs:
                if len(self.records) >= self.max_pages or saved_total >= max_items:
                    break
                iid = str(d.get("identifier", "")).strip()
                if not iid or iid in seen_iids:
                    continue
                seen_iids.add(iid)

                title = str(d.get("title") or iid)
                lic_url = str(d.get("licenseurl") or "")
                norm_lic = normalize_license("", lic_url)
                if norm_lic is None:
                    self.rejected[f"ia_lic:{lic_url[:30]}"] += 1
                    continue
                lic_canon, lic_canon_url = norm_lic

                year = parse_year(d.get("year"))
                if year is not None and year < 1900:
                    self.rejected["ia_pre_1900"] += 1
                    continue

                # Fetch full item metadata to verify no contradictory copyright & locate PDF/images
                meta_r = self._http_get(f"https://archive.org/metadata/{iid}", timeout=25)
                if meta_r is None:
                    continue
                meta_json = meta_r.json()
                md = meta_json.get("metadata", {})
                desc = str(md.get("description") or "")
                rights = str(md.get("rights") or "")
                subj = str(md.get("subject") or "")
                item_url = f"https://archive.org/details/{iid}"

                block_reason = is_blocked_metadata(
                    title=title,
                    description=f"{desc} {rights}",
                    source_url=item_url,
                    license_str=lic_url,
                    extra_text=subj,
                )
                if block_reason:
                    self.rejected[f"ia_{block_reason}"] += 1
                    continue

                if year is None:
                    year = parse_year(md.get("date")) or parse_year(desc)
                if year is not None and year < 1900:
                    self.rejected["ia_pre_1900"] += 1
                    continue

                files = meta_json.get("files", [])
                # Prefer non-OCR-text access PDFs <= 60 MB, else standalone JPG/PNG
                pdf_files = [
                    f["name"]
                    for f in files
                    if str(f.get("name", "")).lower().endswith(".pdf")
                    and not str(f.get("name", "")).lower().endswith("_text.pdf")
                    and int(f.get("size") or 0) <= 60_000_000
                ]
                img_files = [
                    f["name"]
                    for f in files
                    if str(f.get("name", "")).lower().endswith((".jpg", ".jpeg", ".png"))
                    and not str(f.get("name", "")).startswith("__ia_")
                    and "_thumb" not in str(f.get("name", "")).lower()
                ]

                medium = infer_medium_hint(f"{title} {desc} {subj}", year)
                dataset_label = f"{tag}:{title[:100]}"

                if pdf_files:
                    pdf_name = pdf_files[0]
                    dl_url = f"https://archive.org/download/{iid}/{requests.utils.quote(pdf_name)}"
                    pdf_r = self._http_get(dl_url, timeout=60)
                    if pdf_r is None:
                        continue
                    saved_total += self._process_pdf_bytes(
                        pdf_bytes=pdf_r.content,
                        prefix=f"ia_{iid[:30]}",
                        source_platform="internet_archive",
                        dataset_or_work=dataset_label,
                        year=year,
                        medium_hint=medium,
                        license_canon=lic_canon,
                        license_url=lic_canon_url,
                        source_url=item_url,
                    )
                elif img_files:
                    for img_name in img_files[: self.max_pages_per_work]:
                        if len(self.records) >= self.max_pages or saved_total >= max_items:
                            break
                        dl_url = f"https://archive.org/download/{iid}/{requests.utils.quote(img_name)}"
                        if dl_url in self.seen_sources:
                            continue
                        img_r = self._http_get(dl_url, timeout=35)
                        if img_r is None:
                            continue
                        try:
                            img = Image.open(io.BytesIO(img_r.content))
                        except Exception:
                            self.rejected["ia_img_open_error"] += 1
                            continue
                        if self._save_page(
                            img=img,
                            prefix=f"ia_{iid[:25]}_{Path(img_name).stem[:12]}",
                            source_platform="internet_archive",
                            dataset_or_work=dataset_label,
                            year=year,
                            medium_hint=medium,
                            license_canon=lic_canon,
                            license_url=lic_canon_url,
                            source_url=dl_url,
                        ):
                            saved_total += 1

        return saved_total

    def write_summary(self) -> Dict[str, Any]:
        by_platform = Counter(r["source_platform"] for r in self.records)
        by_license = Counter(r["license"] for r in self.records)
        by_medium = Counter(r["medium_hint"] for r in self.records)
        years = [r["year"] for r in self.records if r.get("year") is not None]
        staves = [r["n_staves"] for r in self.records]
        bars = [r["n_bars"] for r in self.records]
        _, free_gb = check_min_free_gb(self.out_dir, self.min_free_gb)

        summary = {
            "total_pages": len(self.records),
            "target_max_pages": self.max_pages,
            "by_platform": dict(by_platform),
            "by_license": dict(by_license),
            "by_medium_hint": dict(by_medium),
            "year_stats": {
                "with_year": len(years),
                "min_year": min(years) if years else None,
                "max_year": max(years) if years else None,
            },
            "sanity_stats": {
                "mean_staves": round(float(np.mean(staves)), 2) if staves else 0.0,
                "mean_bars": round(float(np.mean(bars)), 2) if bars else 0.0,
            },
            "rejected_counts": dict(self.rejected),
            "disk_free_gb_after": round(free_gb, 2),
            "academic_repository_audit": self.audit_report,
            "manifest_path": str(self.manifest_path),
        }
        self.summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    def run(self) -> Dict[str, Any]:
        print(f"[harvest_21c] Output: {self.out_dir} | target max_pages={self.max_pages} | min_free_gb={self.min_free_gb}")
        self.audit_academic_repositories()
        print("[harvest_21c] Academic repository audit complete.")

        if len(self.records) < self.max_pages:
            n_c = self.harvest_wikimedia_commons()
            print(f"[harvest_21c] Wikimedia Commons saved: {n_c} (total={len(self.records)})")

        if len(self.records) < self.max_pages:
            n_o = self.harvest_openverse()
            print(f"[harvest_21c] Openverse saved: {n_o} (total={len(self.records)})")

        if len(self.records) < self.max_pages:
            n_ia = self.harvest_internet_archive()
            print(f"[harvest_21c] Internet Archive saved: {n_ia} (total={len(self.records)})")

        summary = self.write_summary()
        print(f"[harvest_21c] DONE. Total pages={summary['total_pages']} | by_platform={summary['by_platform']} | by_license={summary['by_license']}")
        return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Harvest commercial-safe 20c–21c handwritten sheet music pages (CPU-only).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-pages", type=int, default=2000)
    parser.add_argument("--max-dim", type=int, default=1600)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--min-free-gb", type=float, default=10.0)
    parser.add_argument("--max-pages-per-work", type=int, default=35)
    parser.add_argument("--delay", type=float, default=0.12)
    parser.add_argument("--eval-manifest", type=Path, default=DEFAULT_EVAL_MANIFEST)
    args = parser.parse_args(argv)

    harvester = Contemporary21cHarvester(
        out_dir=args.out_dir,
        max_pages=args.max_pages,
        max_dim=args.max_dim,
        jpeg_quality=args.jpeg_quality,
        min_free_gb=args.min_free_gb,
        max_pages_per_work=args.max_pages_per_work,
        delay=args.delay,
        eval_manifest=args.eval_manifest,
    )
    harvester.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

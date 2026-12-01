#!/usr/bin/env python3
"""20th–21st-Century Folk, Choral, Band, Jazz/Lead-Sheet & Ethnomusicology HW Harvester (CPU-only).

Sources strictly commercial-safe (PDM 1.0 / CC0 / CC-BY-4.0 ONLY — ZERO CC-BY-NC,
ZERO CC-BY-ND, ZERO CC-BY-SA, ZERO Gallica/BnF, ZERO openewld, ZERO InC) real
20th- and 21st-century handwritten non-classical music pages into
`D:\\tmp\\hw-corpus-20c21c\\folk_choral_jazz\\`.

Target archives (all documented open REST / IIIF / OAI-PMH APIs, zero anti-bot bypass):
  1. Wikimedia Commons (`wikimedia_commons`) — CirrusSearch + `imageinfo` `extmetadata`
     per-file license verification (`CC0`, `CC-BY-4.0`, or `PDM 1.0` with death <= 1950).
     Covers 20c–21c handwritten folk songs, choral/hymn scores, brass/wind band parts,
     jazz/ragtime/pop lead sheets, and amateur/ethnomusicology manuscripts.
  2. Internet Archive (`internet_archive`) — Advanced Search + IIIF v3 manifests
     (`iiif.archive.org/iiif/{id}/manifest.json`), strictly requiring explicit
     `licenseurl` in `{PDM 1.0, CC0 1.0, CC-BY 4.0}` (with 1900–1928 & death <= 1950
     enforced for PDM items).
  3. Polona / National Library of Poland (`polona_pl`) — `polona2.pl/api/entities/`
     20th-century (`1900–1950`) Polish folk, choral, carol, hymn, band/march, and
     popular dance (waltz/tango/polka/foxtrot) manuscripts with explicit commercial-safe
     `Domena Publiczna` (PDM 1.0) and creator death <= 1950.
  4. e-manuscripta.ch (`e_manuscripta`) — Swiss libraries OAI-PMH `set=noten` + IIIF v2,
     strictly filtered to 20th-century (`1900–1950`) folk/choral/band/march/dance
     manuscripts with verified `PDM 1.0` / `CC0` / `CC-BY 4.0` and death <= 1950.

Strict guarantees:
  - CPU-only (`CUDA_VISIBLE_DEVICES=""` set before any imports; never touches GPU).
  - Compact RGB JPEG `max_dim=1600`, `quality=85`, atomic `.tmp` + rename.
  - Disk safety guard: stops cleanly if free space on target drive < `--min-free-gb` (default 10.0 GB).
  - Inline CPU barline + staffline + non-staff ink sanity check (filters out covers,
    blank pages, blank staff paper, text-only pages, and photos).
  - Zero eval overlap (`suite31_hw`, `suite31`, `gate20`, `NorthStar`, `hw-mozart-k458`).
  - Zero duplicates of `D:\\tmp\\hw-corpus-50k\\`, `D:\\tmp\\unlabeled-10k-real\\`,
    or prior runs (`--resume`).
  - Honest bot `User-Agent`, respects `TDM-Reservation: 1`, never bypasses CAPTCHAs
    or Cloudflare anti-bot challenges.

Usage:
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/harvest_20c_folk_choral_jazz.py \\
        --target 2500 --out-dir D:\\tmp\\hw-corpus-20c21c\\folk_choral_jazz --workers 16 --resume
"""

from __future__ import annotations

import os

# Hard-disable CUDA/GPU before any library can inspect devices (CPU + network only)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import concurrent.futures
import hashlib
import io
import json
import re
import shutil
import sys
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote, urlparse

import cv2
import numpy as np
import requests
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

USER_AGENT = "SheetMusicConverterBot/1.0 (+https://github.com/gregoreesmaa/sheet-music-converter)"
DEFAULT_OUT_DIR = Path(r"D:\tmp\hw-corpus-20c21c\folk_choral_jazz")

DEFAULT_DEDUP_MANIFESTS: Tuple[Path, ...] = (
    Path(r"D:\tmp\hw-corpus-50k\archives_pd\manifest.jsonl"),
    Path(r"D:\tmp\hw-corpus-50k\rism_iiif\manifest.jsonl"),
    Path(r"D:\tmp\unlabeled-10k-real\rism_hw\manifest.jsonl"),
    Path(r"D:\tmp\unlabeled-10k-real\intl_hw\manifest.jsonl"),
)

DEFAULT_SUITE31_HW_MANIFEST = (
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
)
DEFAULT_SUITE31_MANIFEST = (
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_manifest.json"
)
DEFAULT_GATE20_MANIFEST = (
    REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "gate_manifest.json"
)
DEFAULT_NORTHSTAR_MANIFESTS: Tuple[Path, ...] = (
    Path(r"D:\tmp\omr-northstar-hf-v0.1\manifest.json"),
    Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json"),
    Path(r"D:\tmp\northstar-eval-pack\manifest.json"),
)

# ---------------------------------------------------------------------------
# Strict commercial-safe license gating (PDM 1.0 / CC0 / CC-BY-4.0 ONLY)
# ---------------------------------------------------------------------------

HARD_BLOCK_TEXT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"gallica\.bnf\.fr", re.I),
    re.compile(r"\bgallica\b", re.I),
    re.compile(r"\bbtv1b[0-9a-z]+\b", re.I),
    re.compile(r"biblioth[eè]que\s+nationale\s+de\s+france", re.I),
    re.compile(r"\bopenewld\b", re.I),
)

REJECT_LICENSE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"gallica", re.I),
    re.compile(r"\bby-nc\b", re.I),
    re.compile(r"\bby-nd\b", re.I),
    re.compile(r"\bby-sa\b", re.I),
    re.compile(r"cc[- ]?by[- ]?sa", re.I),
    re.compile(r"cc[- ]?by[- ]?nc", re.I),
    re.compile(r"cc[- ]?by[- ]?nd", re.I),
    re.compile(r"\bnoc-nc\b", re.I),
    re.compile(r"\bnc\b", re.I),
    re.compile(r"non[- ]?commercial", re.I),
    re.compile(r"share[- ]?alike", re.I),
    re.compile(r"no[- ]?derivatives", re.I),
    re.compile(r"\bgfdl\b", re.I),
    re.compile(r"in[- ]?copyright", re.I),
    re.compile(r"rightsstatements\.org/vocab/inc/", re.I),
    re.compile(r"all rights reserved", re.I),
    re.compile(r"\bcopyrighted\b", re.I),
    re.compile(r"\bfair use\b", re.I),
    re.compile(r"urheberrecht", re.I),
    re.compile(r"benutzungsbestimmungen", re.I),
    re.compile(r"restricted", re.I),
    re.compile(r"chronion\w*\s+prawem\s+autorskim", re.I),
    re.compile(r"dozwolony\s+użytek", re.I),
)

# Strictly PDM 1.0, CC0, or CC-BY-4.0 (NO CC-BY-SA, NO CC-BY-3.0/2.0 unless PDM/CC0/BY-4.0)
ACCEPT_CC0_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"creativecommons\.org/publicdomain/zero/1\.0", re.I),
    re.compile(r"\bcc0(?:\s*1\.0)?\b", re.I),
    re.compile(r"creative\s+commons\s+zero", re.I),
)

ACCEPT_CCBY4_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"creativecommons\.org/licenses/by/4\.0", re.I),
    re.compile(r"\bcc[- ]?by[- ]?4\.0\b", re.I),
    re.compile(r"attribution\s+4\.0", re.I),
)

ACCEPT_PDM_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"creativecommons\.org/publicdomain/mark/1\.0", re.I),
    re.compile(r"public\s+domain\s+mark\s*1\.0", re.I),
    re.compile(r"\bpdm\s*1\.0\b", re.I),
    re.compile(r"rightsstatements\.org/vocab/pdm/", re.I),
    re.compile(r"\bpublic\s*domain\b", re.I),
    re.compile(r"\bpd-old(?:-70|-100)?\b", re.I),
    re.compile(r"\bpd-us(?:-expired)?\b", re.I),
)


def contains_hard_blocked_source(*texts: str) -> Tuple[bool, str]:
    """Reject any reference to Gallica/BnF or openewld."""
    joined = " ".join(t for t in texts if t)
    if not joined:
        return False, ""
    for pat in HARD_BLOCK_TEXT_PATTERNS:
        m = pat.search(joined)
        if m:
            return True, f"hard_blocked:{m.group(0)}"
    return False, ""


def extract_death_years(text: str) -> List[int]:
    """Extract candidate author/composer death years from biographical date spans like '(1872-1932)'."""
    if not text:
        return []
    years: List[int] = []
    # Pattern 1: life spans (1872-1932), (1872–1932), (1872 - 1932)
    for m in re.finditer(r"\b(1[6-9]\d{2})\s*[-–—]\s*(1[7-9]\d{2}|20[0-2]\d)\b", text):
        b_yr, d_yr = int(m.group(1)), int(m.group(2))
        if 15 <= (d_yr - b_yr) <= 110:
            years.append(d_yr)
    # Pattern 2: explicit death marker d. 1945, † 1962, zm. 1955, died 1971
    for m in re.finditer(r"(?:\bd\.|\bdied\b|\bzm\.|†)\s*(1[7-9]\d{2}|20[0-2]\d)\b", text, re.I):
        years.append(int(m.group(1)))
    return years


def extract_work_year(date_str: str) -> Optional[int]:
    """Extract first plausible 4-digit year (1800–2026) from a date string."""
    if not date_str:
        return None
    m = re.search(r"\b(18\d{2}|19\d{2}|20[0-2]\d)\b", str(date_str))
    return int(m.group(1)) if m else None


def verify_commercial_license(
    rights_strings: Sequence[str],
    creator_text: str = "",
    max_pd_death_year: int = 1950,
) -> Tuple[bool, str]:
    """Strictly verify PDM 1.0, CC0, or CC-BY-4.0 ONLY.

    - Rejects any CC-BY-NC, CC-BY-ND, CC-BY-SA, InC, GFDL, Gallica, or unrecognized license.
    - For CC0 and CC-BY-4.0: allowed regardless of creator death year (including living 21c creators).
    - For PDM 1.0 / Public Domain: rejects if any parseable creator death year > max_pd_death_year (1950).
    """
    joined = " | ".join(s.strip() for s in rights_strings if s and s.strip())
    if not joined:
        return False, "no_license_metadata"

    blocked, breason = contains_hard_blocked_source(joined)
    if blocked:
        return False, breason

    for pat in REJECT_LICENSE_PATTERNS:
        m = pat.search(joined)
        if m:
            return False, f"rejected_license:{m.group(0)}"

    # Check CC0 first (allowed for living creators)
    for pat in ACCEPT_CC0_PATTERNS:
        if pat.search(joined):
            return True, "CC0"

    # Check CC-BY-4.0 (allowed for living creators; already verified no SA/NC/ND above)
    for pat in ACCEPT_CCBY4_PATTERNS:
        if pat.search(joined):
            return True, "CC-BY-4.0"

    # Check Polona Polish commercial-safe PDM statement
    low = joined.lower()
    is_pdm = False
    if "domena publiczna" in low and ("celach komercyjnych" in low or "commercial" in low):
        is_pdm = True
    else:
        for pat in ACCEPT_PDM_PATTERNS:
            if pat.search(joined):
                is_pdm = True
                break

    if is_pdm:
        death_years = extract_death_years(creator_text)
        if any(dy > max_pd_death_year for dy in death_years):
            return False, f"pd_author_death_after_{max_pd_death_year}:{max(death_years)}"
        return True, "PDM 1.0"

    return False, f"unrecognized_license:{joined[:120]}"


# ---------------------------------------------------------------------------
# Strict Eval Exclusion Guard (suite31_hw, suite31, gate20, NorthStar, k458)
# ---------------------------------------------------------------------------

EVAL_STANDALONE_EXCLUSIONS: Tuple[str, ...] = (
    "beethoven-op135",
    "mozart-k464",
    "mozart-k387",
    "mozart-k421",
    "mozart-k458",
    "hw-mozart-k458",
    "schubert-d810",
    "ballade des gros dindons",
    "bitteres zu sagen",
    "sophia an siegwart",
    "maple leaf rag",
    "grosse fuge",
    "aloha oe",
    "berceuse heroique",
    "la plus que lente",
    "lindaraja",
    "vetement du blesse",
    "unified-sysdata",
    "quota-sysdata",
    "leland-sysdata",
    "big500",
    "gate20",
    "suite31",
    "northstar",
)

EVAL_PAIR_EXCLUSIONS: Tuple[Tuple[str, str], ...] = (
    ("beethoven", "135"),
    ("mozart", "464"),
    ("mozart", "387"),
    ("mozart", "421"),
    ("mozart", "458"),
    ("mozart", "k 458"),
    ("mozart", "k458"),
    ("mozart", "k 155"),
    ("mozart", "k155"),
    ("schubert", "810"),
    ("schubert", "death and the maiden"),
    ("schubert", "tod und das madchen"),
    ("debussy", "vetement du blesse"),
    ("debussy", "berceuse heroique"),
    ("debussy", "la plus que lente"),
    ("debussy", "lindaraja"),
    ("hensel", "morgengruss"),
    ("hensel", "im herbste"),
    ("mendelssohn", "herbstlied"),
    ("beethoven", "blumchen wunderhold"),
    ("cornelius", "botschaft"),
    ("brahms", "bitteres zu sagen"),
    ("chabrier", "ballade des gros dindons"),
    ("greger", "plattdeutsche"),
    ("mahler", "fahrenden gesellen"),
    ("mahler", "gluhend messer"),
    ("paradis", "sophia an siegwart"),
    ("parry", "poet s song"),
    ("reichardt", "traurige wanderer"),
    ("reichardt", "kaeuzlein"),
    ("reichardt", "erinnrung zum bach"),
    ("reichardt", "vaters klage"),
    ("reichardt", "die veilchen"),
    ("reichardt", "bergmannslied"),
    ("schroter", "die liebe"),
    ("mayer", "op 14"),
    ("saint georges", "op 1 no 3"),
    ("bach", "bwv 66"),
    ("joplin", "maple leaf"),
    ("schoenberg", "op 19"),
    ("schonberg", "op 19"),
    ("beethoven", "grosse fuge"),
    ("beethoven", "op 133"),
    ("beethoven", "op 18 no 1"),
    ("haydn", "op 74 no 1"),
    ("chopin", "mazurka op 6"),
    ("schubert", "lindenbaum"),
    ("schumann", "dichterliebe"),
    ("schumann", "op 41 no 1"),
    ("clara schumann", "op 17"),
    ("weber", "concertino"),
    ("verdi", "la donna e mobile"),
    ("handel", "lascia ch io pianga"),
    ("palestrina", "agnus dei"),
)


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def load_all_eval_slugs() -> Set[str]:
    """Load exact slugs/work_ids from gate20, suite31, suite31_hw, and NorthStar manifests."""
    slugs: Set[str] = set()
    for path in (DEFAULT_GATE20_MANIFEST, DEFAULT_SUITE31_MANIFEST, DEFAULT_SUITE31_HW_MANIFEST):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for p in data.get("pages", []):
                for k in ("id", "score", "slug"):
                    v = p.get(k)
                    if v:
                        n = normalize_text(str(v))
                        if len(n) >= 5:
                            slugs.add(n)
            for p in data.get("pieces", []):
                for k in ("slug", "id", "title"):
                    v = p.get(k)
                    if v:
                        n = normalize_text(str(v))
                        if len(n) >= 5:
                            slugs.add(n)
                        if n.startswith("hw ") and len(n[3:].strip()) >= 5:
                            slugs.add(n[3:].strip())
        except Exception:
            pass
    for ns_path in DEFAULT_NORTHSTAR_MANIFESTS:
        if not ns_path.is_file():
            continue
        try:
            data = json.loads(ns_path.read_text(encoding="utf-8"))
            for p in data.get("pages", []):
                for k in ("page_id", "work_id", "paired_anchor_id"):
                    v = p.get(k)
                    if v:
                        n = normalize_text(str(v))
                        for prefix in ("work ", "anchor ", "cdr ", "als ", "rwp ", "hwm ", "hw "):
                            if n.startswith(prefix):
                                n = n[len(prefix):].strip()
                        if len(n) >= 6:
                            slugs.add(n)
        except Exception:
            pass
    return slugs


def is_eval_excluded(
    title: str,
    composer: str = "",
    work_id: str = "",
    eval_slugs: Optional[Set[str]] = None,
) -> Tuple[bool, str]:
    raw = f"{work_id} {composer} {title}".lower()
    norm = normalize_text(raw)
    for tok in EVAL_STANDALONE_EXCLUSIONS:
        ntok = normalize_text(tok)
        if tok in raw or (ntok and re.search(rf"\b{re.escape(ntok)}\b", norm)):
            return True, f"eval_standalone:{tok}"
    for comp, tok in EVAL_PAIR_EXCLUSIONS:
        if comp in norm and re.search(rf"\b{re.escape(tok)}\b", norm):
            return True, f"eval_pair:{comp}+{tok}"
    if eval_slugs:
        for slug in eval_slugs:
            if len(slug) >= 6 and re.search(rf"\b{re.escape(slug)}\b", norm):
                return True, f"eval_slug:{slug}"
    return False, ""


# ---------------------------------------------------------------------------
# Non-classical 20c–21c category classifier
# ---------------------------------------------------------------------------

CATEGORY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "jazz_ragtime_lead",
        re.compile(
            r"\b(jazz|ragtime|rag|blues|swing|bebop|lead\s*sheet|chord\s*chart|fake\s*book|"
            r"tango|foxtrot|fokstrot|charleston|shimmy|one[- ]?step|two[- ]?step|cakewalk|"
            r"banjo|kabaret|cabaret|kuplet|operetk|piosenk|pop\s*song|popular\s*song|ballad|boogie)\b",
            re.I,
        ),
    ),
    (
        "folk_ethno",
        re.compile(
            r"\b(folk|folksong|folk\s*song|volkslied|ludow|melodie\s+ludow|pie[sś][nń]\s+ludow|"
            r"krakowiak|kujawiak|oberek|oberk|mazur|polka|polonez|polonaise|walc|walzer|waltz|"
            r"taniec|tanz|dance|ethnomusic|field\s*notebook|field\s*recording|cancion|chanson\s+populaire|"
            r"[sś]piewnik|songbook|traditional|shanty|ballada|g[oó]ralsk|kaszubsk|sl[aą]sk|kurpiowsk)\b",
            re.I,
        ),
    ),
    (
        "band_march",
        re.compile(
            r"\b(brass\s*band|wind\s*band|concert\s*band|military\s*band|marching\s*band|band\s*part|"
            r"orkiestr\w*\s+d[eę]t|orkiestr\w*\s+wojskow|blasmusik|harmonie|fanfar|march|marsz|marsch|"
            r"pobudk|hejna[lł]|bugle|cornet|trumpet|trombone|tuba|clarinet|saxophone|drum)\b",
            re.I,
        ),
    ),
    (
        "choral_hymn",
        re.compile(
            r"\b(ch[oó]r|chor|choral|choir|m[aä]nnerchor|frauenchor|gemischter\s+chor|ch[oó]r\s+m[eę]ski|"
            r"ch[oó]r\s+mieszany|hymn|hymnal|kol[eę]d|carol|psalm|motet|anthem|canticle|kantyczk|"
            r"gesangbuch|gesangverein|kirchenlied|pie[sś][nń]\s+ko[sś]cieln|religijn|liturg|satb|ttbb|ssa|"
            r"msza|messe|mass|vesper|requiem|magnificat)\b",
            re.I,
        ),
    ),
)


def classify_category(title: str, query_hint: str = "", description: str = "") -> str:
    """Assign one of: jazz_ragtime_lead, folk_ethno, band_march, choral_hymn, amateur_misc_20c."""
    text = f"{title} {description} {query_hint}"
    for cat, pat in CATEGORY_PATTERNS:
        if pat.search(text):
            return cat
    return "amateur_misc_20c"


# ---------------------------------------------------------------------------
# Fast inline CPU staffline + barline + ink density sanity check
# ---------------------------------------------------------------------------


def check_music_page_sanity(pil_img: Image.Image) -> Tuple[bool, int, int, str]:
    """Fast CPU-only staffline + vertical barline + non-staff ink sanity check.

    Rejects:
      - Tiny images (< 200px)
      - Blank pages (ink < 1.0%)
      - Solid dark bindings/covers/photos (ink > 45%)
      - Text-only / title pages (< 2 detected 4+-line staves)
      - Blank pre-ruled manuscript paper (< 1.2% non-staff ink)
      - Pages without vertical barlines / stems (`n_bars < 2`)
    """
    im = pil_img.convert("L")
    w0, h0 = im.size
    if w0 < 200 or h0 < 200:
        return False, 0, 0, "too_small"

    target_w = 800
    scale = target_w / float(max(w0, 1))
    target_h = max(64, int(round(h0 * scale)))
    gray = np.asarray(im.resize((target_w, target_h), Image.Resampling.BILINEAR), dtype=np.uint8)

    by = max(4, int(target_h * 0.06))
    bx = max(4, int(target_w * 0.06))
    roi = gray[by : target_h - by, bx : target_w - bx]
    rh, rw = roi.shape
    if rh < 40 or rw < 40:
        return False, 0, 0, "roi_too_small"

    bg = cv2.GaussianBlur(roi, (0, 0), sigmaX=21, sigmaY=21)
    diff = bg.astype(np.int16) - roi.astype(np.int16)
    ink = (diff > 15).astype(np.uint8)
    ink_frac = float(ink.mean())
    if ink_frac < 0.010:
        return False, 0, 0, f"blank(ink={ink_frac:.4f})"
    if ink_frac > 0.45:
        return False, 0, 0, f"dark_cover(ink={ink_frac:.4f})"

    ink_v2 = cv2.dilate(ink, np.ones((2, 1), np.uint8))
    horiz_w = max(22, int(rw * 0.04))
    horiz = cv2.morphologyEx(ink_v2, cv2.MORPH_OPEN, np.ones((1, horiz_w), np.uint8))

    hproj = horiz.mean(axis=1)
    active = np.where(hproj > 0.075)[0]
    lines: List[float] = []
    if len(active) > 0:
        start = int(active[0])
        prev = int(active[0])
        for y in active[1:]:
            yi = int(y)
            if yi - prev <= 3:
                prev = yi
            else:
                lines.append(0.5 * (start + prev))
                start = yi
                prev = yi
        lines.append(0.5 * (start + prev))

    staves: List[Tuple[int, int, float]] = []
    i = 0
    while i < len(lines):
        cluster = [lines[i]]
        spacings: List[float] = []
        j = i + 1
        while j < len(lines):
            d = lines[j] - cluster[-1]
            if not spacings:
                if 3.5 <= d <= 26.0:
                    cluster.append(lines[j])
                    spacings.append(d)
                    j += 1
                else:
                    break
            else:
                med = float(np.median(spacings))
                if 0.55 * med <= d <= 1.55 * med and len(cluster) < 6:
                    cluster.append(lines[j])
                    spacings.append(d)
                    j += 1
                else:
                    break
        if len(cluster) >= 4:
            staves.append((int(cluster[0]), int(cluster[-1]), float(np.median(spacings))))
            i = j
        else:
            i += 1

    n_staves = len(staves)
    if n_staves < 2:
        return False, n_staves, 0, f"few_staves({n_staves})"

    non_staff = np.clip(ink.astype(np.int16) - horiz.astype(np.int16), 0, 1).astype(np.uint8)
    non_staff_fracs: List[float] = []
    total_bars = 0
    for yt, yb, ds in staves:
        sh = max(10, yb - yt)
        pad = max(2, int(round(ds)))
        y0 = max(0, yt - pad)
        y1 = min(rh, yb + pad)
        non_staff_fracs.append(float(non_staff[y0:y1, :].mean()))

        vk_h = max(8, int(round(sh * 0.75)))
        band_ink = cv2.dilate(ink[yt : min(rh, yb + 1), :], np.ones((1, 2), np.uint8))
        vert = cv2.morphologyEx(band_ink, cv2.MORPH_OPEN, np.ones((vk_h, 1), np.uint8))
        vcols = np.where(vert.any(axis=0))[0]
        if len(vcols) > 0:
            last_x = -999
            for x in vcols:
                xi = int(x)
                if xi - last_x >= 18:
                    total_bars += 1
                    last_x = xi

    mean_ns = float(np.mean(non_staff_fracs)) if non_staff_fracs else 0.0
    if mean_ns < 0.012:
        return False, n_staves, total_bars, f"blank_staves(ns={mean_ns:.4f})"
    if total_bars < 2:
        return False, n_staves, total_bars, f"few_bars({total_bars})"
    return True, n_staves, total_bars, "ok"


def encode_jpeg_max_dim(
    img: Image.Image, max_dim: int = 1600, quality: int = 85
) -> Tuple[bytes, int, int]:
    """Resize PIL image to <= max_dim on longest side and encode as RGB JPEG."""
    im = img.convert("RGB")
    w, h = im.size
    longest = max(w, h)
    if longest > max_dim:
        scale = max_dim / float(longest)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        w, h = im.size
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), w, h


def get_free_gb(path: Path) -> float:
    check_path = path
    while not check_path.exists() and check_path.parent != check_path:
        check_path = check_path.parent
    usage = shutil.disk_usage(check_path)
    return usage.free / (1024.0 ** 3)


# ---------------------------------------------------------------------------
# Polite per-host HTTP client with TDM-Reservation & anti-bot respect
# ---------------------------------------------------------------------------

_HOST_SEMS: Dict[str, threading.Semaphore] = {}
_HOST_SEMS_LOCK = threading.Lock()
_HOST_LIMITS: Dict[str, int] = {
    "commons.wikimedia.org": 6,
    "upload.wikimedia.org": 8,
    "archive.org": 6,
    "iiif.archive.org": 8,
    "polona2.pl": 8,
    "zas.bn.org.pl": 12,
    "www.e-manuscripta.ch": 8,
}

_TDM_OPTED_OUT_HOSTS: Set[str] = set()
_TDM_OPTED_OUT_LOCK = threading.Lock()


def get_host_semaphore(url: str) -> threading.Semaphore:
    host = (urlparse(url).hostname or "default").lower()
    with _HOST_SEMS_LOCK:
        sem = _HOST_SEMS.get(host)
        if sem is None:
            sem = threading.Semaphore(_HOST_LIMITS.get(host, 6))
            _HOST_SEMS[host] = sem
        return sem


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def is_tdm_reserved_host(host: str) -> bool:
    with _TDM_OPTED_OUT_LOCK:
        return host in _TDM_OPTED_OUT_HOSTS


def http_get(
    session: requests.Session,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    timeout: float = 25.0,
    retries: int = 2,
) -> Optional[requests.Response]:
    """Polite GET honoring TDM-Reservation: 1 and skipping Cloudflare/CAPTCHA cleanly."""
    host = (urlparse(url).hostname or "").lower()
    if not host or "gallica.bnf.fr" in host:
        return None
    if is_tdm_reserved_host(host):
        return None

    sem = get_host_semaphore(url)
    for attempt in range(retries + 1):
        with sem:
            try:
                r = session.get(url, params=params, timeout=timeout, allow_redirects=True)
            except requests.RequestException:
                if attempt < retries:
                    time.sleep(0.6 * (2 ** attempt))
                    continue
                return None

        # Check redirect target for gallica
        if "gallica.bnf.fr" in (r.url or "").lower():
            return None

        # Honor TDM-Reservation: 1
        tdm_hdr = (r.headers.get("TDM-Reservation") or r.headers.get("tdm-reservation") or "").strip()
        if tdm_hdr == "1":
            with _TDM_OPTED_OUT_LOCK:
                _TDM_OPTED_OUT_HOSTS.add(host)
            return None

        # Detect Cloudflare / CAPTCHA challenge -> skip cleanly, NEVER bypass
        if r.status_code in (403, 503):
            ct = (r.headers.get("Content-Type") or "").lower()
            if "text/html" in ct:
                head = r.text[:500].lower()
                if "just a moment" in head or "cf-browser-verification" in head or "captcha" in head:
                    return None
            return None

        if r.status_code == 200:
            return r
        if r.status_code == 429:
            retry_after = float(r.headers.get("Retry-After") or (1.5 * (2 ** attempt)))
            if attempt < retries:
                time.sleep(min(retry_after, 6.0))
                continue
            return None
        if r.status_code >= 500 and attempt < retries:
            time.sleep(0.8 * (2 ** attempt))
            continue
        return None
    return None


def _flatten_strings(obj: Any) -> List[str]:
    out: List[str] = []
    if obj is None:
        return out
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj.strip())
    elif isinstance(obj, list):
        for x in obj:
            out.extend(_flatten_strings(x))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_flatten_strings(v))
    return out


def _strip_html(s: str) -> str:
    return re.sub(r"<[^>]+>", " ", s or "").strip()


# ---------------------------------------------------------------------------
# Work / Page candidate data structures
# ---------------------------------------------------------------------------


@dataclass
class WorkCandidate:
    archive: str
    work_id: str
    title: str
    composer: str
    category: str
    date: str
    license_hint: str
    manifest_url: str
    direct_image_url: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Archive 1: Wikimedia Commons (`wikimedia_commons`)
# ---------------------------------------------------------------------------

WMC_QUERIES: Tuple[Tuple[str, str], ...] = (
    ("handwritten sheet music folk", "folk_ethno"),
    ("manuscript folk song", "folk_ethno"),
    ("music manuscript folk", "folk_ethno"),
    ("handwritten songbook", "folk_ethno"),
    ("folk song notation handwritten", "folk_ethno"),
    ("traditional melody manuscript", "folk_ethno"),
    ("handwritten sheet music jazz", "jazz_ragtime_lead"),
    ("music manuscript jazz", "jazz_ragtime_lead"),
    ("music manuscript ragtime", "jazz_ragtime_lead"),
    ("lead sheet handwritten", "jazz_ragtime_lead"),
    ("handwritten chord chart music", "jazz_ragtime_lead"),
    ("handwritten tango sheet music", "jazz_ragtime_lead"),
    ("handwritten blues sheet music", "jazz_ragtime_lead"),
    ("music manuscript choral", "choral_hymn"),
    ("handwritten hymn sheet music", "choral_hymn"),
    ("manuscript hymn", "choral_hymn"),
    ("handwritten carol sheet music", "choral_hymn"),
    ("choral score manuscript", "choral_hymn"),
    ("music manuscript band", "band_march"),
    ("handwritten march sheet music", "band_march"),
    ("brass band manuscript", "band_march"),
    ("handwritten sheet music 19", "amateur_misc_20c"),
    ("handwritten sheet music 20", "amateur_misc_20c"),
    ("handwritten music", "amateur_misc_20c"),
    ("handwritten melody", "amateur_misc_20c"),
    ("music notebook handwritten", "amateur_misc_20c"),
    ("autograph score 19", "amateur_misc_20c"),
)


def discover_wikimedia_works(
    session: requests.Session,
    max_works: int = 800,
    eval_slugs: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover commercial-safe 20c–21c handwritten music files on Wikimedia Commons."""
    api = "https://commons.wikimedia.org/w/api.php"
    candidates_by_title: Dict[str, str] = {}

    for query, cat_hint in WMC_QUERIES:
        if len(candidates_by_title) >= max_works * 3:
            break
        for offset in (0, 50, 100):
            r = http_get(
                session,
                api,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srnamespace": 6,
                    "srlimit": 50,
                    "sroffset": offset,
                    "format": "json",
                },
                timeout=20.0,
            )
            if r is None:
                break
            try:
                hits = r.json().get("query", {}).get("search", [])
            except Exception:
                break
            if not hits:
                break
            for h in hits:
                ftitle = str(h.get("title") or "").strip()
                if not ftitle.startswith("File:"):
                    continue
                low = ftitle.lower()
                if not low.endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")):
                    continue
                if ftitle not in candidates_by_title:
                    candidates_by_title[ftitle] = cat_hint
            if len(hits) < 50:
                break

    works: List[WorkCandidate] = []
    titles_list = list(candidates_by_title.keys())
    batch_size = 25

    for i in range(0, len(titles_list), batch_size):
        if len(works) >= max_works:
            break
        batch = titles_list[i : i + batch_size]
        r = http_get(
            session,
            api,
            params={
                "action": "query",
                "titles": "|".join(batch),
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime|size",
                "iiurlwidth": 1600,
                "format": "json",
            },
            timeout=25.0,
        )
        if r is None:
            continue
        try:
            pages = r.json().get("query", {}).get("pages", {})
        except Exception:
            continue

        for p in pages.values():
            if len(works) >= max_works:
                break
            ftitle = str(p.get("title") or "")
            ii_list = p.get("imageinfo") or []
            if not ii_list:
                continue
            ii = ii_list[0]
            mime = str(ii.get("mime") or "").lower()
            if not mime.startswith("image/"):
                continue
            if int(ii.get("width") or 0) < 300 or int(ii.get("height") or 0) < 300:
                continue

            ext = ii.get("extmetadata") or {}
            lic_short = _strip_html(str((ext.get("LicenseShortName") or {}).get("value") or ""))
            lic_url = _strip_html(str((ext.get("LicenseUrl") or {}).get("value") or ""))
            usage = _strip_html(str((ext.get("UsageTerms") or {}).get("value") or ""))
            artist = _strip_html(str((ext.get("Artist") or {}).get("value") or ""))
            desc = _strip_html(str((ext.get("ImageDescription") or {}).get("value") or ""))
            credit = _strip_html(str((ext.get("Credit") or {}).get("value") or ""))
            cats = _strip_html(str((ext.get("Categories") or {}).get("value") or ""))
            dt = _strip_html(str((ext.get("DateTimeOriginal") or {}).get("value") or ""))

            # Hard-block Gallica / BnF / openewld anywhere in metadata
            if contains_hard_blocked_source(ftitle, desc, credit, cats, lic_url, usage)[0]:
                continue

            # Strict commercial license check (PDM 1.0 / CC0 / CC-BY-4.0 ONLY)
            lic_ok, lic_norm = verify_commercial_license(
                [lic_short, lic_url, usage],
                creator_text=f"{artist} {desc} {cats}",
                max_pd_death_year=1950,
            )
            if not lic_ok:
                continue

            # Ensure 20th/21st-century relevance (for PD items, reject pre-1890 dates if explicit)
            yr = extract_work_year(f"{dt} {ftitle} {desc}")
            if lic_norm == "PDM 1.0" and yr is not None and yr < 1890:
                continue
            # Also reject printed-only engravings unless manuscript/handwritten is mentioned
            meta_low = f"{ftitle} {desc} {cats}".lower()
            if not any(
                k in meta_low
                for k in (
                    "manuscript",
                    "handwritten",
                    "autograph",
                    "holograph",
                    "sketch",
                    "handschrift",
                    "rękopis",
                    "manuscrit",
                    "notebook",
                    "lead sheet",
                    "hand-written",
                )
            ):
                continue

            page_id = str(p.get("pageid") or hashlib.sha1(ftitle.encode("utf-8")).hexdigest()[:12])
            wid = f"wmc_{page_id}"
            if is_eval_excluded(ftitle, artist, wid, eval_slugs)[0]:
                continue

            img_url = str(ii.get("thumburl") or ii.get("url") or "").strip()
            desc_url = str(ii.get("descriptionurl") or img_url).strip()
            if not img_url.startswith(("http://", "https://")):
                continue

            cat_hint = candidates_by_title.get(ftitle, "amateur_misc_20c")
            category = classify_category(ftitle, cat_hint, f"{desc} {cats}")
            works.append(
                WorkCandidate(
                    archive="wikimedia_commons",
                    work_id=wid,
                    title=ftitle.replace("File:", "", 1),
                    composer=artist[:120],
                    category=category,
                    date=str(yr) if yr else (dt[:20] if dt else "20c-21c"),
                    license_hint=lic_norm,
                    manifest_url=desc_url,
                    direct_image_url=img_url,
                )
            )
    return works


# ---------------------------------------------------------------------------
# Archive 2: Internet Archive (`internet_archive`)
# ---------------------------------------------------------------------------

IA_QUERIES: Tuple[Tuple[str, str, bool], ...] = (
    # (solr_query, category_hint, is_pdm_date_bounded)
    (
        '(manuscript OR handwritten OR holograph) AND ("folk song" OR "folk songs" OR folklore OR "field notebook" OR traditional OR ballad) AND date:[1900-01-01 TO 1928-12-31]',
        "folk_ethno",
        True,
    ),
    (
        '(manuscript OR handwritten OR holograph) AND (fiddle OR tunes OR songbook OR shanty OR dance OR polka OR waltz) AND (music OR song) AND date:[1900-01-01 TO 1928-12-31]',
        "folk_ethno",
        True,
    ),
    (
        '(manuscript OR handwritten OR holograph) AND (ragtime OR jazz OR banjo OR tango OR foxtrot OR "lead sheet" OR cakewalk OR blues OR vaudeville) AND date:[1900-01-01 TO 1928-12-31]',
        "jazz_ragtime_lead",
        True,
    ),
    (
        '(manuscript OR handwritten OR holograph) AND (choral OR choir OR hymn OR hymnal OR carol OR anthem OR psalm OR chorus) AND (music OR score OR song) AND date:[1900-01-01 TO 1928-12-31]',
        "choral_hymn",
        True,
    ),
    (
        '(manuscript OR handwritten OR holograph) AND (band OR march OR brass OR military OR bugle OR cornet OR wind) AND (music OR score) AND date:[1900-01-01 TO 1928-12-31]',
        "band_march",
        True,
    ),
    (
        '(manuscript OR handwritten) AND ("sheet music" OR "music manuscript" OR "songbook" OR "music notebook" OR melody) AND date:[1900-01-01 TO 1928-12-31]',
        "amateur_misc_20c",
        True,
    ),
    # Modern CC0 / CC-BY-4.0 handwritten scores (any 20c-21c date; PDM rejected if > 1928)
    (
        '(manuscript OR handwritten OR "lead sheet") AND (music OR score OR folk OR jazz OR choral OR band) AND date:[1929-01-01 TO 2026-12-31]',
        "amateur_misc_20c",
        True,
    ),
)


def discover_ia_works(
    session: requests.Session,
    max_works: int = 250,
    eval_slugs: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover strictly licensed (PDM 1.0 / CC0 / CC-BY-4.0) 20c IA handwritten music works."""
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    url = "https://archive.org/advancedsearch.php"

    for q, cat_hint, pdm_bounded in IA_QUERIES:
        if len(works) >= max_works:
            break
        r = http_get(
            session,
            url,
            params={
                "q": q,
                "fl[]": ["identifier", "title", "date", "licenseurl", "creator", "subject", "mediatype"],
                "rows": 120,
                "output": "json",
            },
            timeout=25.0,
        )
        if r is None:
            continue
        try:
            docs = r.json().get("response", {}).get("docs", [])
        except Exception:
            continue

        for d in docs:
            if len(works) >= max_works:
                break
            iid = str(d.get("identifier") or "").strip()
            if not iid or iid in seen_ids:
                continue
            mtype = str(d.get("mediatype") or "").lower()
            if mtype not in ("texts", "image"):
                continue

            lic_url = str(d.get("licenseurl") or "").strip()
            if not lic_url:
                continue  # Strict: require explicit commercial-safe licenseurl

            title = str(d.get("title") or iid).strip()
            creator = "; ".join(_flatten_strings(d.get("creator")))[:120]
            subject = " ".join(_flatten_strings(d.get("subject")))
            date_raw = str(d.get("date") or "")

            if contains_hard_blocked_source(iid, title, creator, subject, lic_url)[0]:
                continue

            lic_ok, lic_norm = verify_commercial_license([lic_url], creator_text=creator, max_pd_death_year=1950)
            if not lic_ok:
                continue

            yr = extract_work_year(date_raw)
            if lic_norm == "PDM 1.0" and pdm_bounded:
                if yr is None or not (1900 <= yr <= 1928):
                    continue

            wid = f"ia_{iid}"
            if is_eval_excluded(title, creator, wid, eval_slugs)[0]:
                continue

            seen_ids.add(iid)
            category = classify_category(title, cat_hint, subject)
            works.append(
                WorkCandidate(
                    archive="internet_archive",
                    work_id=wid,
                    title=title,
                    composer=creator,
                    category=category,
                    date=str(yr) if yr else date_raw[:10],
                    license_hint=lic_norm,
                    manifest_url=f"https://iiif.archive.org/iiif/{quote(iid)}/manifest.json",
                    extra={"ia_id": iid},
                )
            )
    return works


def resolve_ia_work_canvases(
    session: requests.Session,
    work: WorkCandidate,
    max_pages: int,
) -> List[Tuple[int, str]]:
    """Resolve IIIF v3 canvases from iiif.archive.org."""
    r = http_get(session, work.manifest_url, timeout=25.0)
    if r is None:
        return []
    try:
        m = r.json()
    except Exception:
        return []

    items = m.get("items") or []
    if not items:
        return []

    n_total = len(items)
    start_idx = 2 if n_total >= 8 else (1 if n_total >= 4 else 0)
    end_idx = n_total - 1 if n_total >= 10 else n_total
    indices = list(range(start_idx, max(start_idx + 1, end_idx)))
    cap = max_pages * 2
    if len(indices) > cap:
        step = len(indices) / float(cap)
        indices = [indices[int(i * step)] for i in range(cap)]

    out: List[Tuple[int, str]] = []
    ia_id = work.extra.get("ia_id") or work.work_id.replace("ia_", "", 1)
    for cidx in indices:
        canvas = items[cidx]
        img_url = ""
        # Try IIIF v3 painting annotation body service
        for ap in canvas.get("items") or []:
            for ann in ap.get("items") or []:
                body = ann.get("body") or {}
                if isinstance(body, list) and body:
                    body = body[0]
                if isinstance(body, dict):
                    svcs = body.get("service") or []
                    if isinstance(svcs, dict):
                        svcs = [svcs]
                    for sv in svcs:
                        sid = str(sv.get("@id") or sv.get("id") or "").rstrip("/")
                        if sid.startswith(("http://", "https://")):
                            img_url = f"{sid}/full/!1600,1600/0/default.jpg"
                            break
                    if not img_url:
                        bid = str(body.get("id") or body.get("@id") or "")
                        if bid.startswith(("http://", "https://")):
                            img_url = bid
                if img_url:
                    break
            if img_url:
                break
        if not img_url:
            img_url = f"https://iiif.archive.org/iiif/{quote(ia_id)}${cidx}/full/!1600,1600/0/default.jpg"
        out.append((cidx, img_url))
    return out


# ---------------------------------------------------------------------------
# Archive 3: Polona PL 20th-century Folk, Choral, Band & Dance (`polona_pl`)
# ---------------------------------------------------------------------------

POLONA_20C_QUERIES: Tuple[Tuple[str, str], ...] = (
    ("ludowe nuty", "folk_ethno"),
    ("pieśń ludowa nuty", "folk_ethno"),
    ("melodie ludowe", "folk_ethno"),
    ("śpiewnik", "folk_ethno"),
    ("krakowiak nuty", "folk_ethno"),
    ("kujawiak nuty", "folk_ethno"),
    ("oberek nuty", "folk_ethno"),
    ("mazur nuty", "folk_ethno"),
    ("polka nuty", "folk_ethno"),
    ("polonez nuty", "folk_ethno"),
    ("taniec nuty", "folk_ethno"),
    ("góralskie nuty", "folk_ethno"),
    ("śląskie nuty", "folk_ethno"),
    ("chór nuty", "choral_hymn"),
    ("kolęda nuty", "choral_hymn"),
    ("pastorałka nuty", "choral_hymn"),
    ("hymn nuty", "choral_hymn"),
    ("chór męski nuty", "choral_hymn"),
    ("chór mieszany nuty", "choral_hymn"),
    ("chór żeński nuty", "choral_hymn"),
    ("pieśń kościelna nuty", "choral_hymn"),
    ("pieśń religijna nuty", "choral_hymn"),
    ("kantyczki nuty", "choral_hymn"),
    ("psalm nuty", "choral_hymn"),
    ("msza nuty", "choral_hymn"),
    ("marsz nuty", "band_march"),
    ("orkiestra dęta", "band_march"),
    ("orkiestra wojskowa", "band_march"),
    ("pieśń żołnierska", "band_march"),
    ("pieśń patriotyczna", "band_march"),
    ("fanfara nuty", "band_march"),
    ("walc nuty", "jazz_ragtime_lead"),
    ("tango nuty", "jazz_ragtime_lead"),
    ("foxtrot", "jazz_ragtime_lead"),
    ("fokstrot", "jazz_ragtime_lead"),
    ("piosenka nuty", "jazz_ragtime_lead"),
    ("operetka nuty", "jazz_ragtime_lead"),
    ("kabaret nuty", "jazz_ragtime_lead"),
    ("kuplet nuty", "jazz_ragtime_lead"),
    ("pieśń nuty", "amateur_misc_20c"),
    ("zeszyt nutowy", "amateur_misc_20c"),
    ("nuty", "amateur_misc_20c"),
)


def discover_polona_20c_works(
    session: requests.Session,
    max_works: int = 700,
    eval_slugs: Optional[Set[str]] = None,
    existing_work_ids: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover 20th-century (1900–1950) folk/choral/band/dance manuscripts on Polona PL."""
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    base = "https://polona2.pl/api/entities/"

    for q, cat_hint in POLONA_20C_QUERIES:
        if len(works) >= max_works:
            break
        for page in range(0, 8):
            if len(works) >= max_works:
                break
            r = http_get(
                session,
                base,
                params={
                    "query": q,
                    "filters": "public:true,category:rękopisy",
                    "size": 50,
                    "from": page * 50,
                },
                timeout=25.0,
            )
            if r is None:
                break
            try:
                hits = r.json().get("hits", [])
            except Exception:
                break
            if not hits:
                break
            for h in hits:
                pid = str(h.get("id") or "").strip()
                if not pid:
                    continue
                wid = f"polona_{pid}"
                if wid in seen_ids:
                    continue
                if existing_work_ids and wid in existing_work_ids:
                    continue
                seen_ids.add(wid)

                date_raw = str(h.get("date") or h.get("date_descriptive") or "")
                yr = extract_work_year(date_raw)
                # Strictly 20th century (1900–1950)
                if yr is None or not (1900 <= yr <= 1950):
                    continue

                title = str(h.get("title") or f"Polona {pid}").strip()
                creators = h.get("creator") or []
                composer = (
                    "; ".join(str(c).strip() for c in creators[:2] if c)
                    if isinstance(creators, list)
                    else str(creators).strip()
                )
                # Pre-screen creator death year <= 1950
                death_yrs = extract_death_years(composer)
                if any(dy > 1950 for dy in death_yrs):
                    continue
                if contains_hard_blocked_source(title, composer)[0]:
                    continue
                if is_eval_excluded(title, composer, wid, eval_slugs)[0]:
                    continue

                category = classify_category(title, cat_hint)
                works.append(
                    WorkCandidate(
                        archive="polona_pl",
                        work_id=wid,
                        title=title,
                        composer=composer,
                        category=category,
                        date=str(yr),
                        license_hint="",
                        manifest_url=f"https://polona2.pl/api/entities/{pid}",
                        extra={"polona_id": pid},
                    )
                )
                if len(works) >= max_works:
                    break
            if len(hits) < 50:
                break
    return works


def resolve_polona_work_canvases(
    session: requests.Session,
    work: WorkCandidate,
    max_pages: int,
    eval_slugs: Set[str],
) -> Tuple[Optional[str], str, str, List[Tuple[int, str]]]:
    """Fetch Polona2 entity JSON, strictly verify commercial-safe PDM 1.0 + death <= 1950."""
    r = http_get(session, work.manifest_url, timeout=25.0)
    if r is None:
        return None, work.title, work.composer, []
    try:
        entity = r.json()
    except Exception:
        return None, work.title, work.composer, []

    title = str(entity.get("title") or work.title).strip()
    creators = entity.get("creator") or []
    composer = work.composer or (
        "; ".join(str(c).strip() for c in creators[:2] if c)
        if isinstance(creators, list)
        else str(creators).strip()
    )
    creator_date = " ".join(_flatten_strings(entity.get("creator_date")))
    rights = _flatten_strings(entity.get("rights"))

    lic_ok, lic_norm = verify_commercial_license(
        rights, creator_text=f"{composer} {creator_date}", max_pd_death_year=1950
    )
    if not lic_ok:
        return None, title, composer, []

    if is_eval_excluded(title, composer, work.work_id, eval_slugs)[0]:
        return None, title, composer, []

    scans = entity.get("scans") or []
    if not scans:
        return lic_norm, title, composer, []

    n_total = len(scans)
    start_idx = 2 if n_total >= 6 else (1 if n_total >= 3 else 0)
    end_idx = n_total - 1 if n_total >= 8 else n_total
    candidate_indices = list(range(start_idx, max(start_idx + 1, end_idx)))

    cap = max_pages * 2
    if len(candidate_indices) > cap:
        step = len(candidate_indices) / float(cap)
        candidate_indices = [candidate_indices[int(i * step)] for i in range(cap)]

    out_urls: List[Tuple[int, str]] = []
    for cidx in candidate_indices:
        sc = scans[cidx]
        if not isinstance(sc, dict):
            continue
        best_url = ""
        best_dim = 0
        for th in sc.get("thumbnails") or []:
            if not isinstance(th, dict):
                continue
            dims = th.get("dimensions") or {}
            mdim = max(int(dims.get("width") or 0), int(dims.get("height") or 0))
            u = str(th.get("url") or "").strip()
            if u.startswith(("http://", "https://")) and mdim >= 900 and mdim > best_dim:
                best_url = u
                best_dim = mdim
        if not best_url:
            for res in sc.get("resources") or []:
                if not isinstance(res, dict):
                    continue
                if str(res.get("mime") or "").lower() == "image/jpeg":
                    u = str(res.get("url") or "").strip()
                    if u.startswith(("http://", "https://")):
                        best_url = u
                        break
        if best_url:
            out_urls.append((cidx, best_url))

    return lic_norm, title, composer, out_urls


# ---------------------------------------------------------------------------
# Archive 4: e-manuscripta.ch 20c Swiss Folk / Choral / Band (`e_manuscripta`)
# ---------------------------------------------------------------------------

OAI_NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "dc": "http://purl.org/dc/elements/1.1/",
}


def discover_emanuscripta_20c_works(
    session: requests.Session,
    max_works: int = 250,
    eval_slugs: Optional[Set[str]] = None,
    existing_work_ids: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover 20th-century (1900–1950) Swiss folk/choral/band manuscripts on e-manuscripta.ch."""
    works: List[WorkCandidate] = []
    url = "https://www.e-manuscripta.ch/oai"
    token: Optional[str] = None
    pages = 0

    while len(works) < max_works and pages < 25:
        params: Dict[str, Any] = {"verb": "ListRecords"}
        if token:
            params["resumptionToken"] = token
        else:
            params["metadataPrefix"] = "oai_dc"
            params["set"] = "noten"

        r = http_get(session, url, params=params, timeout=30.0)
        if r is None:
            break
        pages += 1
        try:
            root = ET.fromstring(r.content)
        except ET.ParseError:
            break

        for rec in root.findall(".//oai:record", OAI_NS):
            header = rec.find("oai:header", OAI_NS)
            if header is not None and header.attrib.get("status") == "deleted":
                continue
            ident_el = header.find("oai:identifier", OAI_NS) if header is not None else None
            ident = ident_el.text.strip() if (ident_el is not None and ident_el.text) else ""
            m_id = re.search(r"(\d+)$", ident)
            if not m_id:
                continue
            em_id = m_id.group(1)
            wid = f"emanus_{em_id}"
            if existing_work_ids and wid in existing_work_ids:
                continue

            rights = [el.text.strip() for el in rec.findall(".//dc:rights", OAI_NS) if el.text]
            titles = [el.text.strip() for el in rec.findall(".//dc:title", OAI_NS) if el.text]
            creators = [el.text.strip() for el in rec.findall(".//dc:creator", OAI_NS) if el.text]
            dates = [el.text.strip() for el in rec.findall(".//dc:date", OAI_NS) if el.text]
            descs = [el.text.strip() for el in rec.findall(".//dc:description", OAI_NS) if el.text]

            date_joined = " ".join(dates)
            yr = extract_work_year(date_joined)
            if yr is None or not (1900 <= yr <= 1950):
                continue

            title = titles[0] if titles else f"e-manuscripta {em_id}"
            composer = "; ".join(creators[:2])
            desc_joined = " ".join(descs)

            if contains_hard_blocked_source(title, composer, desc_joined)[0]:
                continue
            lic_ok, lic_norm = verify_commercial_license(
                rights, creator_text=f"{composer} {desc_joined}", max_pd_death_year=1950
            )
            if not lic_ok:
                continue
            if is_eval_excluded(title, composer, wid, eval_slugs)[0]:
                continue

            cat = classify_category(title, "", desc_joined)
            # Only keep non-classical folk/choral/band/jazz or explicit 20c songbooks/amateur
            if cat == "amateur_misc_20c" and not re.search(
                r"\b(lied|gesang|chor|volks|marsch|tanz|walzer|polka|hymn|notenbuch|skizze)\b",
                f"{title} {desc_joined}",
                re.I,
            ):
                continue

            works.append(
                WorkCandidate(
                    archive="e_manuscripta",
                    work_id=wid,
                    title=title,
                    composer=composer,
                    category=cat,
                    date=str(yr),
                    license_hint=lic_norm,
                    manifest_url=f"https://www.e-manuscripta.ch/i3f/v20/{em_id}/manifest",
                )
            )
            if len(works) >= max_works:
                break

        rt = root.find(".//oai:resumptionToken", OAI_NS)
        token = rt.text.strip() if (rt is not None and rt.text and rt.text.strip()) else None
        if not token:
            break
    return works


def resolve_iiif_v2_canvases(
    session: requests.Session,
    work: WorkCandidate,
    max_pages: int,
) -> List[Tuple[int, str]]:
    """Resolve IIIF v2 manifest canvases (e-manuscripta.ch)."""
    r = http_get(session, work.manifest_url, timeout=25.0)
    if r is None:
        return []
    try:
        m = r.json()
    except Exception:
        return []

    seqs = m.get("sequences") or []
    canvases = seqs[0].get("canvases", []) if seqs else []
    if not canvases:
        return []

    n_total = len(canvases)
    start_idx = 2 if n_total >= 6 else (1 if n_total >= 3 else 0)
    end_idx = n_total - 1 if n_total >= 8 else n_total
    indices = list(range(start_idx, max(start_idx + 1, end_idx)))
    cap = max_pages * 2
    if len(indices) > cap:
        step = len(indices) / float(cap)
        indices = [indices[int(i * step)] for i in range(cap)]

    out: List[Tuple[int, str]] = []
    for cidx in indices:
        canvas = canvases[cidx]
        imgs = canvas.get("images") or []
        if not imgs:
            continue
        res = imgs[0].get("resource") or {}
        svc = res.get("service")
        svc_id = ""
        if isinstance(svc, dict):
            svc_id = str(svc.get("@id") or svc.get("id") or "").rstrip("/")
        elif isinstance(svc, list) and svc and isinstance(svc[0], dict):
            svc_id = str(svc[0].get("@id") or svc[0].get("id") or "").rstrip("/")
        if svc_id and svc_id.startswith(("http://", "https://")):
            img_url = f"{svc_id}/full/!1600,1600/0/default.jpg"
        else:
            img_url = str(res.get("@id") or res.get("id") or "")
        if img_url.startswith(("http://", "https://")):
            out.append((cidx, img_url))
    return out


# ---------------------------------------------------------------------------
# Deduplication & Interleaving
# ---------------------------------------------------------------------------


def load_existing_dedup_state(
    out_manifest: Path,
    extra_manifests: Sequence[Path],
) -> Tuple[Set[str], Set[str], Set[str], Counter, Counter, Counter, int]:
    """Load existing work_ids, source_urls, sha256s from out_manifest + 50k/10k manifests."""
    seen_work_ids: Set[str] = set()
    seen_urls: Set[str] = set()
    seen_sha256: Set[str] = set()
    archive_counts: Counter = Counter()
    category_counts: Counter = Counter()
    license_counts: Counter = Counter()
    existing_count = 0

    if out_manifest.is_file():
        with out_manifest.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                existing_count += 1
                if rec.get("work_id"):
                    seen_work_ids.add(str(rec["work_id"]))
                if rec.get("source_url"):
                    seen_urls.add(str(rec["source_url"]))
                if rec.get("sha256"):
                    seen_sha256.add(str(rec["sha256"]))
                archive_counts[str(rec.get("archive") or "unknown")] += 1
                category_counts[str(rec.get("category") or "amateur_misc_20c")] += 1
                license_counts[str(rec.get("license") or "unknown")] += 1

    for mp in extra_manifests:
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("work_id"):
                    seen_work_ids.add(str(rec["work_id"]))
                if rec.get("source_url"):
                    seen_urls.add(str(rec["source_url"]))
                if rec.get("manifest_url"):
                    seen_urls.add(str(rec["manifest_url"]))
                if rec.get("sha256"):
                    seen_sha256.add(str(rec["sha256"]))

    return (
        seen_work_ids,
        seen_urls,
        seen_sha256,
        archive_counts,
        category_counts,
        license_counts,
        existing_count,
    )


def interleave_works_by_archive_and_category(works: List[WorkCandidate]) -> List[WorkCandidate]:
    """Round-robin interleave works across archives & categories for balanced diversity."""
    buckets: Dict[Tuple[str, str], List[WorkCandidate]] = defaultdict(list)
    for w in works:
        buckets[(w.archive, w.category)].append(w)
    keys = sorted(buckets.keys())
    ordered: List[WorkCandidate] = []
    idx = 0
    while True:
        added = False
        for k in keys:
            lst = buckets[k]
            if idx < len(lst):
                ordered.append(lst[idx])
                added = True
        if not added:
            break
        idx += 1
    return ordered


# ---------------------------------------------------------------------------
# Page worker & main orchestrator
# ---------------------------------------------------------------------------


def harvest_corpus(
    target: int,
    out_dir: Path,
    workers: int = 16,
    max_pages_per_work: int = 10,
    min_free_gb: float = 10.0,
    resume: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    summary_path = out_dir / "summary.json"

    if not resume and manifest_path.is_file():
        manifest_path.unlink()

    eval_slugs = load_all_eval_slugs()
    (
        seen_work_ids,
        seen_urls,
        seen_sha256,
        archive_counts,
        category_counts,
        license_counts,
        existing_count,
    ) = load_existing_dedup_state(manifest_path, DEFAULT_DEDUP_MANIFESTS)

    print(
        f"[init] out_dir={out_dir} target={target} existing={existing_count} "
        f"dedup_works={len(seen_work_ids)} eval_slugs={len(eval_slugs)} "
        f"free_gb={get_free_gb(out_dir):.2f}",
        flush=True,
    )

    if existing_count >= target:
        print(f"[done] Already have {existing_count} >= target {target}.", flush=True)
        return _write_summary(
            summary_path,
            existing_count,
            archive_counts,
            category_counts,
            license_counts,
            Counter(),
            time.time() - t0,
        )

    session = make_session()
    print("[discover] Querying Wikimedia Commons, Internet Archive, Polona PL (20c), e-manuscripta (20c)...", flush=True)

    # Discover in parallel across all 4 archives
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as dex:
        f_wmc = dex.submit(discover_wikimedia_works, make_session(), 1200, eval_slugs)
        f_ia = dex.submit(discover_ia_works, make_session(), 400, eval_slugs)
        f_pol = dex.submit(discover_polona_20c_works, make_session(), 1800, eval_slugs, seen_work_ids)
        f_em = dex.submit(discover_emanuscripta_20c_works, make_session(), 250, eval_slugs, seen_work_ids)

        wmc_works = f_wmc.result()
        ia_works = f_ia.result()
        pol_works = f_pol.result()
        em_works = f_em.result()

    all_works = interleave_works_by_archive_and_category(wmc_works + ia_works + pol_works + em_works)
    print(
        f"[discover] Found {len(all_works)} works: "
        f"wikimedia_commons={len(wmc_works)}, internet_archive={len(ia_works)}, "
        f"polona_pl={len(pol_works)}, e_manuscripta={len(em_works)}",
        flush=True,
    )

    lock = threading.Lock()
    stop_event = threading.Event()
    saved_total = existing_count
    reject_counts: Counter = Counter()

    def _process_single_page(
        work: WorkCandidate,
        cidx: int,
        img_url: str,
        lic_norm: str,
        title: str,
        composer: str,
    ) -> bool:
        nonlocal saved_total
        if stop_event.is_set():
            return False
        if get_free_gb(out_dir) < min_free_gb:
            stop_event.set()
            with lock:
                reject_counts["disk_low_stop"] += 1
            return False

        with lock:
            if saved_total >= target:
                stop_event.set()
                return False
            if img_url in seen_urls:
                reject_counts["dup_url"] += 1
                return False

        loc_sess = make_session()
        r = http_get(loc_sess, img_url, timeout=30.0, retries=2)
        if r is None or not r.content:
            with lock:
                reject_counts["http_fail"] += 1
            return False

        try:
            pil_img = Image.open(io.BytesIO(r.content))
            pil_img.load()
        except Exception:
            with lock:
                reject_counts["decode_fail"] += 1
            return False

        ok, n_staves, n_bars, reason = check_music_page_sanity(pil_img)
        if not ok:
            with lock:
                reject_counts[f"sanity:{reason.split('(')[0]}"] += 1
            return False

        try:
            jpg_bytes, w_px, h_px = encode_jpeg_max_dim(pil_img, max_dim=1600, quality=85)
        except Exception:
            with lock:
                reject_counts["encode_fail"] += 1
            return False

        sha = hashlib.sha256(jpg_bytes).hexdigest()
        safe_wid = re.sub(r"[^a-zA-Z0-9_-]+", "_", work.work_id)[:60]
        fname = f"{work.archive}__{safe_wid}__p{cidx:04d}.jpg"
        out_path = img_dir / fname
        tmp_path = img_dir / f"{fname}.tmp"

        with lock:
            if saved_total >= target or stop_event.is_set():
                return False
            if sha in seen_sha256 or img_url in seen_urls:
                reject_counts["dup_sha256"] += 1
                return False
            if get_free_gb(out_dir) < min_free_gb:
                stop_event.set()
                reject_counts["disk_low_stop"] += 1
                return False

            tmp_path.write_bytes(jpg_bytes)
            tmp_path.replace(out_path)

            rec = {
                "path": str(out_path),
                "archive": work.archive,
                "work_id": work.work_id,
                "category": work.category,
                "date": work.date,
                "license": lic_norm,
                "source_url": img_url,
                "sha256": sha,
                "n_staves": n_staves,
                "n_bars": n_bars,
                "title": title,
                "composer": composer,
                "width": w_px,
                "height": h_px,
            }
            with manifest_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            seen_urls.add(img_url)
            seen_sha256.add(sha)
            saved_total += 1
            archive_counts[work.archive] += 1
            category_counts[work.category] += 1
            license_counts[lic_norm] += 1

            if saved_total % 100 == 0 or saved_total == target:
                elapsed = time.time() - t0
                print(
                    f"[progress] {saved_total}/{target} pages ({elapsed:.1f}s) | "
                    f"archives={dict(archive_counts)} | cats={dict(category_counts)} | "
                    f"free={get_free_gb(out_dir):.1f}GB",
                    flush=True,
                )
            if saved_total >= target:
                stop_event.set()
        return True

    def _process_work(work: WorkCandidate) -> None:
        if stop_event.is_set():
            return
        loc_sess = make_session()

        if work.archive == "wikimedia_commons":
            if work.direct_image_url:
                _process_single_page(
                    work, 0, work.direct_image_url, work.license_hint, work.title, work.composer
                )
            return

        if work.archive == "polona_pl":
            lic_norm, title, composer, pages = resolve_polona_work_canvases(
                loc_sess, work, max_pages_per_work, eval_slugs
            )
            if not lic_norm or not pages:
                with lock:
                    reject_counts["polona_unresolved_or_lic"] += 1
                return
            kept = 0
            for cidx, img_url in pages:
                if stop_event.is_set() or kept >= max_pages_per_work:
                    break
                if _process_single_page(work, cidx, img_url, lic_norm, title, composer):
                    kept += 1
            return

        if work.archive == "internet_archive":
            pages = resolve_ia_work_canvases(loc_sess, work, max_pages_per_work)
            if not pages:
                with lock:
                    reject_counts["ia_no_canvases"] += 1
                return
            kept = 0
            for cidx, img_url in pages:
                if stop_event.is_set() or kept >= max_pages_per_work:
                    break
                if _process_single_page(work, cidx, img_url, work.license_hint, work.title, work.composer):
                    kept += 1
            return

        if work.archive == "e_manuscripta":
            pages = resolve_iiif_v2_canvases(loc_sess, work, max_pages_per_work)
            if not pages:
                with lock:
                    reject_counts["emanus_no_canvases"] += 1
                return
            kept = 0
            for cidx, img_url in pages:
                if stop_event.is_set() or kept >= max_pages_per_work:
                    break
                if _process_single_page(work, cidx, img_url, work.license_hint, work.title, work.composer):
                    kept += 1
            return

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_process_work, w) for w in all_works]
        for fut in concurrent.futures.as_completed(futures):
            try:
                fut.result()
            except Exception as e:
                with lock:
                    reject_counts[f"worker_exc:{type(e).__name__}"] += 1
            if stop_event.is_set():
                break

    elapsed = time.time() - t0
    summary = _write_summary(
        summary_path,
        saved_total,
        archive_counts,
        category_counts,
        license_counts,
        reject_counts,
        elapsed,
    )
    print(f"[done] Harvested {saved_total} pages in {elapsed:.1f}s -> {summary_path}", flush=True)
    return summary


def _write_summary(
    summary_path: Path,
    total_pages: int,
    archive_counts: Counter,
    category_counts: Counter,
    license_counts: Counter,
    reject_counts: Counter,
    elapsed_sec: float,
) -> Dict[str, Any]:
    summary = {
        "total_pages": total_pages,
        "elapsed_sec": round(elapsed_sec, 2),
        "archives": dict(archive_counts),
        "categories": dict(category_counts),
        "licenses": dict(license_counts),
        "rejections": dict(reject_counts),
        "tdm_opted_out_hosts": sorted(_TDM_OPTED_OUT_HOSTS),
        "free_gb_after": round(get_free_gb(summary_path.parent), 2),
    }
    tmp = summary_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(summary_path)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Harvest commercial-safe 20c–21c folk, choral, band, jazz/lead-sheet HW manuscripts (CPU-only)."
    )
    ap.add_argument("--target", type=int, default=2500, help="Target total pages (default: 2500)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    ap.add_argument("--workers", type=int, default=16, help="Concurrent CPU/network workers (default: 16)")
    ap.add_argument("--max-pages-per-work", type=int, default=10, help="Max kept pages per multi-page work")
    ap.add_argument("--min-free-gb", type=float, default=10.0, help="Stop if free GB drops below this")
    ap.add_argument("--resume", action="store_true", help="Resume from existing manifest.jsonl")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    harvest_corpus(
        target=args.target,
        out_dir=args.out_dir,
        workers=args.workers,
        max_pages_per_work=args.max_pages_per_work,
        min_free_gb=args.min_free_gb,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

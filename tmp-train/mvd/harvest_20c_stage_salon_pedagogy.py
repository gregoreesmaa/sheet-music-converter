#!/usr/bin/env python3
"""20th-Century Stage, Silent-Film, Salon, Rehearsal & Conservatory Pedagogy HW Harvester (CPU-only).

Sources up to 2,000 real 20th-century (1900-1950) handwritten music manuscript pages
into `D:\\tmp\\hw-corpus-20c21c\\stage_salon_pedagogy\\` covering practical everyday
20th-century music-making:
  - `stage_operetta_theater` (operetta, theater/Bühnenmusik, vaudeville, cabaret, revue)
  - `silent_film_cue` (silent-film cue sheets, cinema/Kinomusik)
  - `salon_dance_vocal` (salon piano-vocal reductions, waltz, tango, foxtrot, mazurka, march, Lieder)
  - `conservatory_pedagogy` (counterpoint, harmony, fugue, solfège, études, exercises, workbooks)
  - `rehearsal_conductor_sketch` (annotated conductor/rehearsal scores, Klavierauszug, sketches)

Supported commercial-safe archives (documented open APIs only, zero anti-bot bypass):
  1. ÖNB Vienna (`onb_vienna`) — discovered via RISM Online `A-Wn` digitized manuscripts
     -> `api.onb.ac.at/iiif/presentation/v3/manifest/{id}`. Verified `Musikhandschrift`,
     date 1900-1950, and EVERY listed creator verified deceased <= 1950 (EU/US PD).
  2. Polona PL (`polona_pl`, PL-Wn) — `polona2.pl/api/entities/` with strict
     `filters=public:true` + `filters=category:manuscripts`, verified `Domena Publiczna` /
     `PDM 1.0`, date 1900-1950, and no creator death > 1950.
  3. e-manuscripta.ch (`e_manuscripta`) — Swiss libraries OAI-PMH `set=noten` + IIIF v2,
     verified `PDM 1.0` / `CC0` / `CC-BY-4.0`, date 1900-1950, no creator death > 1950.
  4. BSB Munich MDZ (`bsb_mdz`) — `www.digitale-sammlungen.de/api/search` with
     `fq=type_manufact:manuscript` + IIIF v2, strictly filtered to `PDM 1.0` / `CC0` /
     `CC-BY-4.0` (automatically rejects `by-nc-sa`, `NoC-NC`, `InC`, `vgwort`), date 1900-1950.
  5. NYPL Digital Collections (`nypl_pd`) — official `api.repo.nypl.org/api/v2` when
     `NYPL_API_TOKEN` is configured (`publicDomainOnly=true`); cleanly skipped if no token
     is set or if anti-bot/Incapsula challenge is encountered (NEVER bypasses anti-bot).

Strict guarantees:
  - CPU-only (`CUDA_VISIBLE_DEVICES=""` set before imports; never imports torch).
  - Commercial-safe licenses ONLY (`PDM 1.0`, `CC0`, `CC-BY-4.0`, or verified death <= 1950 PD).
  - HARD-BLOCK: ZERO `gallica.bnf.fr`/`bnf.fr`, ZERO `CC-BY-NC`/`ND`/`InC`, ZERO eval overlap
    (`suite31_hw`, `suite31`, `gate20`, `NorthStar`, `hw-mozart-k458`), ZERO duplicates of
    `D:\\tmp\\hw-corpus-50k\\` or `D:\\tmp\\unlabeled-10k-real\\`.
  - Honest bot & TDM compliance (`User-Agent: SheetMusicConverterBot/1.0`, respects
    `TDM-Reservation: 1`, never bypasses CAPTCHA/Cloudflare/Incapsula).
  - Compact RGB JPEG `max_dim=1600`, `quality=85`, atomic `.tmp` + rename, `--min-free-gb 10.0`.
  - Fast inline CPU staffline + barline + non-staff ink sanity check (`n_staves >= 2`, `n_bars >= 2`).
  - Provenance manifest `manifest.jsonl` + `summary.json`.

Usage:
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/harvest_20c_stage_salon_pedagogy.py \\
        --target 2000 --out-dir D:\\tmp\\hw-corpus-20c21c\\stage_salon_pedagogy --workers 16 --resume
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
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

USER_AGENT = "SheetMusicConverterBot/1.0 (+https://github.com/gregoreesmaa/sheet-music-converter)"
DEFAULT_OUT_DIR = Path(r"D:\tmp\hw-corpus-20c21c\stage_salon_pedagogy")
DEFAULT_CORPUS_50K_DIR = Path(r"D:\tmp\hw-corpus-50k")
DEFAULT_EXTRA_DEDUP_MANIFESTS: Tuple[Path, ...] = (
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

YEAR_MIN = 1900
YEAR_MAX = 1950
MAX_DEATH_YEAR = 1950

# ---------------------------------------------------------------------------
# Strict Domain Allowlist / Blocklist & Anti-Bot Detection
# ---------------------------------------------------------------------------

BLOCKED_DOMAIN_SUBSTRINGS: Tuple[str, ...] = (
    "gallica.bnf.fr",
    "bnf.fr",
)

ALLOWED_DOMAIN_SUFFIXES: Tuple[str, ...] = (
    "onb.ac.at",
    "polona.pl",
    "polona2.pl",
    "zas.bn.org.pl",
    "e-manuscripta.ch",
    "digitale-sammlungen.de",
    "nypl.org",
    "rism.online",
)

ANTIBOT_MARKERS: Tuple[str, ...] = (
    "_incapsula_resource",
    "cf-chl-bypass",
    "challenge-platform",
    "just a moment...",
    "g-recaptcha",
    "hcaptcha",
    "turnstile",
)


def is_allowed_url(url: str) -> bool:
    if not url or not url.startswith(("http://", "https://")):
        return False
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    for blocked in BLOCKED_DOMAIN_SUBSTRINGS:
        if blocked in host:
            return False
    return any(host == suf or host.endswith("." + suf) for suf in ALLOWED_DOMAIN_SUFFIXES)


def is_antibot_response(resp: requests.Response) -> bool:
    """Detect CAPTCHA / Cloudflare / Incapsula anti-bot challenges (skip cleanly, never bypass)."""
    ct = (resp.headers.get("Content-Type") or "").lower()
    if "html" not in ct and "text" not in ct:
        return False
    if resp.status_code in (403, 429, 503):
        snippet = resp.text[:4000].lower()
        if any(m in snippet for m in ANTIBOT_MARKERS):
            return True
    if resp.status_code == 200 and len(resp.content) < 8192:
        snippet = resp.text[:4000].lower()
        if any(m in snippet for m in ANTIBOT_MARKERS):
            return True
    return False


# ---------------------------------------------------------------------------
# Strict Commercial-Safe License & Death-Year / Date Verification
# ---------------------------------------------------------------------------

REJECT_LICENSE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"gallica", re.I),
    re.compile(r"\bby-nc\b", re.I),
    re.compile(r"\bnoc-nc\b", re.I),
    re.compile(r"\bnc-nd\b", re.I),
    re.compile(r"\bnc-sa\b", re.I),
    re.compile(r"\bnc\b", re.I),
    re.compile(r"non[- ]?commercial", re.I),
    re.compile(r"in[- ]?copyright", re.I),
    re.compile(r"rightsstatements\.org/vocab/inc/", re.I),
    re.compile(r"rightsstatement-vgwort", re.I),
    re.compile(r"vgwort", re.I),
    re.compile(r"all rights reserved", re.I),
    re.compile(r"urheberrecht", re.I),
    re.compile(r"benutzungsbestimmungen", re.I),
    re.compile(r"restricted", re.I),
    re.compile(r"\bby-nd\b", re.I),
    re.compile(r"chronion\w*\s+prawem\s+autorskim", re.I),
    re.compile(r"dozwolony\s+użytek", re.I),
)

ACCEPT_LICENSE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"creativecommons\.org/publicdomain/mark/1\.0", re.I),
    re.compile(r"public domain mark\s*1\.0", re.I),
    re.compile(r"\bpdm\s*1\.0\b", re.I),
    re.compile(r"rightsstatements\.org/vocab/pdm/", re.I),
    re.compile(r"creativecommons\.org/publicdomain/zero/1\.0", re.I),
    re.compile(r"\bcc0\b", re.I),
    re.compile(r"creativecommons\.org/licenses/by/4\.0", re.I),
    re.compile(r"\bcc[- ]?by[- ]?4\.0\b", re.I),
)


def verify_license_text(rights_strings: Sequence[str]) -> Tuple[bool, str]:
    """Strictly verify PDM 1.0 / CC0 / CC-BY-4.0; reject any NC/ND/InC/Gallica."""
    joined = " | ".join(s.strip() for s in rights_strings if s and s.strip())
    if not joined:
        return False, "no_license_metadata"
    for pat in REJECT_LICENSE_PATTERNS:
        m = pat.search(joined)
        if m:
            return False, f"rejected_license:{m.group(0)}"
    low = joined.lower()
    if "domena publiczna" in low and ("celach komercyjnych" in low or "commercial" in low):
        return True, "PDM 1.0"
    for pat in ACCEPT_LICENSE_PATTERNS:
        m = pat.search(joined)
        if m:
            if "mark/1.0" in low or "public domain mark" in low or "pdm" in low:
                return True, "PDM 1.0"
            if "zero/1.0" in low or "cc0" in low:
                return True, "CC0"
            if "by/4.0" in low or "cc-by-4.0" in low or "cc by 4.0" in low:
                return True, "CC-BY-4.0"
            return True, "PDM 1.0"
    return False, f"unrecognized_license:{joined[:120]}"


LIFE_RANGE_RE = re.compile(r"\b(1[6-9]\d{2})\s*[-–—]\s*(1[7-9]\d{2}|20\d{2})\b")
OPEN_BIRTH_RE = re.compile(r"\b(?:1[8-9]\d{2}|20\d{2})\s*[-–—]\s*(?:\)|,|\[|$)")
DEATH_ONLY_RE = re.compile(r"(?:†|gest\.|d\.|zm\.)\s*(1[7-9]\d{2}|20\d{2})\b", re.I)


def check_creator_death_years(
    creator_strings: Sequence[str],
    require_all_verified: bool = False,
    max_death_year: int = MAX_DEATH_YEAR,
) -> Tuple[bool, str]:
    """Verify creator death years against `max_death_year` (<= 1950 for EU/US PD).

    If `require_all_verified=True` (used for ÖNB Vienna IIIF v3 where no explicit license URI
    is present), EVERY non-empty creator entry MUST contain an explicit death year <= 1950.
    If `require_all_verified=False` (used when an archive already declares PDM 1.0 / CC0 / CC-BY-4.0),
    reject if ANY creator explicitly has death year > 1950 or an open birth-only span (e.g. `1910-`).
    """
    cleaned = [re.sub(r"<[^>]+>", " ", s).strip() for s in creator_strings if s and s.strip()]
    if not cleaned:
        if require_all_verified:
            return False, "no_creators_for_pd_verification"
        return True, "ok"

    verified_deaths: List[int] = []
    for entry in cleaned:
        m_range = LIFE_RANGE_RE.search(entry)
        if m_range:
            death_yr = int(m_range.group(2))
            if death_yr > max_death_year:
                return False, f"creator_death_gt_{max_death_year}:{death_yr}"
            verified_deaths.append(death_yr)
            continue
        m_death = DEATH_ONLY_RE.search(entry)
        if m_death:
            death_yr = int(m_death.group(1))
            if death_yr > max_death_year:
                return False, f"creator_death_gt_{max_death_year}:{death_yr}"
            verified_deaths.append(death_yr)
            continue
        if OPEN_BIRTH_RE.search(entry):
            return False, f"creator_alive_or_unknown_death:{entry[:60]}"
        if require_all_verified:
            return False, f"creator_missing_death_year:{entry[:60]}"

    if require_all_verified and not verified_deaths:
        return False, "no_verified_death_years"
    if verified_deaths:
        return True, f"death<={max(verified_deaths)}"
    return True, "ok"


YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")


def extract_20c_year(date_strings: Sequence[str], min_year: int = YEAR_MIN, max_year: int = YEAR_MAX) -> Optional[int]:
    """Extract a 4-digit year strictly within [1900, 1950].

    Rejects strings whose years fall outside [min_year, max_year] (e.g. 1885 or 1962).
    """
    years: List[int] = []
    for ds in date_strings:
        if not ds:
            continue
        for m in YEAR_RE.finditer(str(ds)):
            years.append(int(m.group(1)))
    if not years:
        return None
    # Require all extracted creation/publication years to be <= max_year and at least one >= min_year
    if max(years) > max_year:
        return None
    in_range = [y for y in years if min_year <= y <= max_year]
    if not in_range:
        return None
    return min(in_range)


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
# 20th-Century Genre / Purpose Classification & Priority
# ---------------------------------------------------------------------------

GENRE_RULES: Tuple[Tuple[str, re.Pattern[str], int], ...] = (
    (
        "silent_film_cue",
        re.compile(
            r"\b(film|kino|kinomusik|stummfilm|silent\s+film|photoplay|cue\s+sheet|cinema|filmmusik)\b",
            re.I,
        ),
        6,
    ),
    (
        "stage_operetta_theater",
        re.compile(
            r"\b(operett[ae]?|operetka|oper|opera|b[uü]hnenmusik|theatermusik|schauspielmusik|"
            r"musiktheater|vaudeville|kabaret|cabaret|rewia|revue|singspiel|ballet[t]?|"
            r"pantomim[ae]|melodram|akt|act|scena|szene|ouvert[uü]re|vorspiel|zwischenakt)\b",
            re.I,
        ),
        5,
    ),
    (
        "conservatory_pedagogy",
        re.compile(
            r"\b(kontrapunkt|counterpoint|harmoni[ae]|harmonielehre|fuge[n]?|fugue|kanon|canon|"
            r"solf[eè]ge|[uü]bung(?:en)?|[cć]wiczeni[ae]|et[uü]de|etiuda|studie[n]?|lektion|"
            r"schule|konservatorium|conservator|generalbass|satzlehre|formenlehre|aufgaben|"
            r"kompositionsstudie|didakt|pedagog|korsakov|lehrbuch|unterricht)\b",
            re.I,
        ),
        5,
    ),
    (
        "rehearsal_conductor_sketch",
        re.compile(
            r"\b(skizze[n]?|sketch|szkic|entwurf|klavierauszug|dirigier|rehearsal|probe|"
            r"einrichtung|bearbeitung|arrangement|partitur|partytura|stimmen|orchesterstimme|"
            r"autograph|korrektur|strich|bleistift)\b",
            re.I,
        ),
        4,
    ),
    (
        "salon_dance_vocal",
        re.compile(
            r"\b(walzer|walc|waltz|valse|tango|fox[- ]?trot|fokstrot|shimmy|ragtime|marsch|marsz|"
            r"march|polka|mazur(?:ka)?|polonez|polonaise|salon|taniec|tanz|dance|couplet|"
            r"chanson|lied(?:er)?|pie[sś][nń]|gesang|gesangsstimme|klavier|fortepian|piano|"
            r"romanze|romance|serenade|nocturne|berceuse|intermezzo|barcarolle|gavotte)\b",
            re.I,
        ),
        3,
    ),
)


def classify_genre_purpose(title: str, extra_text: str = "", default_hint: str = "") -> Tuple[str, int]:
    """Classify a 20c manuscript into one of our 5 practical music-making buckets."""
    text = f"{title} {extra_text}"
    best_genre = default_hint or "salon_dance_vocal"
    best_score = 0
    total_priority = 0
    for genre, pat, weight in GENRE_RULES:
        hits = pat.findall(text)
        if hits:
            score = weight + min(3, len(hits) - 1)
            total_priority += weight
            if score > best_score:
                best_score = score
                best_genre = genre
    return best_genre, total_priority


# ---------------------------------------------------------------------------
# Fast Inline CPU Staffline + Barline + Ink Sanity Check
# ---------------------------------------------------------------------------

def check_music_page_sanity(pil_img: Image.Image) -> Tuple[bool, int, int, str]:
    """Fast CPU-only staffline + vertical barline + non-staff ink sanity check.

    Rejects blank pages, covers, title pages, text-only pages, and empty ruled staff paper.
    Requires `n_staves >= 2`, `n_bars >= 2`, and non-staff ink >= 1.2%.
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
# Polite Per-Host HTTP Client (TDM-Reservation + Anti-Bot Clean Skip)
# ---------------------------------------------------------------------------

_HOST_SEMS: Dict[str, threading.Semaphore] = {}
_HOST_SEMS_LOCK = threading.Lock()
_HOST_LIMITS: Dict[str, int] = {
    "rism.online": 6,
    "api.onb.ac.at": 8,
    "data.onb.ac.at": 6,
    "viewer.onb.ac.at": 6,
    "polona2.pl": 8,
    "zas.bn.org.pl": 12,
    "www.e-manuscripta.ch": 8,
    "www.digitale-sammlungen.de": 6,
    "api.digitale-sammlungen.de": 8,
    "api.repo.nypl.org": 4,
}

_TDM_OPTED_OUT_HOSTS: Set[str] = set()
_TDM_OPTED_OUT_LOCK = threading.Lock()


def is_tdm_reserved_host(host: str) -> bool:
    with _TDM_OPTED_OUT_LOCK:
        return host in _TDM_OPTED_OUT_HOSTS


def mark_tdm_reserved_host(host: str) -> None:
    if not host:
        return
    with _TDM_OPTED_OUT_LOCK:
        _TDM_OPTED_OUT_HOSTS.add(host)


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


def http_get(
    session: requests.Session,
    url: str,
    params: Any = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 25.0,
    retries: int = 3,
    allow_redirects: bool = True,
) -> Optional[requests.Response]:
    if not is_allowed_url(url):
        return None
    host = (urlparse(url).hostname or "").lower()
    if host and is_tdm_reserved_host(host):
        return None
    sem = get_host_semaphore(url)
    for attempt in range(retries):
        try:
            with sem:
                r = session.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=timeout,
                    allow_redirects=allow_redirects,
                )
            if r.headers.get("TDM-Reservation", "").strip() == "1":
                if host:
                    mark_tdm_reserved_host(host)
                r.close()
                return None
            if is_antibot_response(r):
                r.close()
                return None
            if r.status_code == 200:
                if not is_allowed_url(r.url):
                    r.close()
                    return None
                return r
            if r.status_code in (400, 401, 403, 404, 410, 451):
                r.close()
                return None
            if r.status_code == 429:
                ra = r.headers.get("Retry-After")
                r.close()
                wait = min(15.0, float(ra) if ra and ra.isdigit() else 2.5 * (2 ** attempt))
                time.sleep(wait)
                continue
            r.close()
            time.sleep(min(8.0, 1.0 * (2 ** attempt)))
        except requests.RequestException:
            time.sleep(min(8.0, 1.0 * (2 ** attempt)))
    return None


# ---------------------------------------------------------------------------
# Work Candidate Representation
# ---------------------------------------------------------------------------

@dataclass
class WorkCandidate:
    archive: str
    work_id: str
    manifest_url: str
    title: str
    composer: str
    genre_purpose: str
    date_str: str = ""
    license_hint: str = ""
    priority: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)


def _flatten_strings(obj: Any) -> List[str]:
    out: List[str] = []
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            out.append(s)
    elif isinstance(obj, list):
        for x in obj:
            out.extend(_flatten_strings(x))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_flatten_strings(v))
    return out


# ---------------------------------------------------------------------------
# 1. ÖNB Vienna (`onb_vienna`) Discovery & IIIF v3 Resolver
# ---------------------------------------------------------------------------

ONB_RISM_QUERIES: Tuple[Tuple[str, str], ...] = (
    # Direct 20c Austrian stage, operetta, salon, rehearsal & conservatory composers (all death <= 1950;
    # EVERY creator/librettist on each manifest is still strictly verified death <= 1950!)
    ("A-Wn Fall Operette", "stage_operetta_theater"),
    ("A-Wn Lehar", "stage_operetta_theater"),
    ("A-Wn Ziehrer", "salon_dance_vocal"),
    ("A-Wn Eysler", "stage_operetta_theater"),
    ("A-Wn Nedbal", "stage_operetta_theater"),
    ("A-Wn Schreker", "stage_operetta_theater"),
    ("A-Wn Zemlinsky", "stage_operetta_theater"),
    ("A-Wn Berg Alban", "rehearsal_conductor_sketch"),
    ("A-Wn Webern", "rehearsal_conductor_sketch"),
    ("A-Wn Mahler", "rehearsal_conductor_sketch"),
    ("A-Wn Schmidt Franz", "conservatory_pedagogy"),
    ("A-Wn Bittner Julius", "stage_operetta_theater"),
    ("A-Wn Kienzl", "stage_operetta_theater"),
    ("A-Wn Fuchs Robert", "conservatory_pedagogy"),
    ("A-Wn Reger", "conservatory_pedagogy"),
    ("A-Wn Heuberger", "stage_operetta_theater"),
    ("A-Wn Reinhardt Heinrich", "stage_operetta_theater"),
    ("A-Wn Ascher Leo", "stage_operetta_theater"),
    ("A-Wn Strauss Richard", "stage_operetta_theater"),
    ("A-Wn Pfitzner", "stage_operetta_theater"),
    ("A-Wn Weingartner", "rehearsal_conductor_sketch"),
    ("A-Wn Reznicek", "stage_operetta_theater"),
    ("A-Wn Hausegger", "rehearsal_conductor_sketch"),
    ("A-Wn Goldmark", "stage_operetta_theater"),
    ("A-Wn Humperdinck", "stage_operetta_theater"),
    ("A-Wn Janacek", "stage_operetta_theater"),
    ("A-Wn Bartok", "conservatory_pedagogy"),
    ("A-Wn Puccini", "stage_operetta_theater"),
    ("A-Wn Szymanowski", "salon_dance_vocal"),
    ("A-Wn 1905", "salon_dance_vocal"),
    ("A-Wn 1910", "salon_dance_vocal"),
    ("A-Wn 1915", "salon_dance_vocal"),
    ("A-Wn 1920", "stage_operetta_theater"),
    ("A-Wn 1925", "stage_operetta_theater"),
    ("A-Wn 1930", "rehearsal_conductor_sketch"),
    ("A-Wn Operette", "stage_operetta_theater"),
    ("A-Wn Bühnenmusik", "stage_operetta_theater"),
    ("A-Wn Klavierauszug", "rehearsal_conductor_sketch"),
    ("A-Wn Kontrapunkt", "conservatory_pedagogy"),
    ("A-Wn Harmonie", "conservatory_pedagogy"),
    ("A-Wn Skizzen", "rehearsal_conductor_sketch"),
)


def discover_onb_vienna_works(
    session: requests.Session,
    max_works: int = 350,
    eval_slugs: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover ÖNB Vienna (A-Wn) 20c handwritten music manuscripts via RISM Online."""
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    rism_headers = {"Accept": "application/ld+json", "User-Agent": USER_AGENT}

    for q, genre_hint in ONB_RISM_QUERIES:
        if len(works) >= max_works:
            break
        for page in range(1, 5):
            if len(works) >= max_works:
                break
            r = http_get(
                session,
                "https://rism.online/search",
                params={"mode": "sources", "q": q, "rows": 20, "page": page, "fq": "digitized:true"},
                headers=rism_headers,
                timeout=20.0,
            )
            if r is None:
                break
            try:
                data = r.json()
            except Exception:
                break
            items = data.get("items") or []
            if not items:
                break
            for it in items:
                src_url = str(it.get("id") or "").strip()
                m_sid = re.search(r"/sources/(\d+)", src_url)
                if not m_sid:
                    continue
                sid = m_sid.group(1)
                lbl_all = " ".join(_flatten_strings(it.get("label")))
                if "A-Wn" not in lbl_all:
                    continue
                wid = f"onb_rism_{sid}"
                if wid in seen_ids:
                    continue
                seen_ids.add(wid)
                title = lbl_all.split(";")[0].strip() if lbl_all else f"ONB {sid}"
                if is_eval_excluded(title, "", wid, eval_slugs)[0]:
                    continue
                genre, prio = classify_genre_purpose(title, lbl_all, default_hint=genre_hint)
                works.append(
                    WorkCandidate(
                        archive="onb_vienna",
                        work_id=wid,
                        manifest_url=f"https://rism.online/sources/{sid}",
                        title=title,
                        composer="",
                        genre_purpose=genre,
                        priority=prio + 2,
                        extra={"rism_id": sid, "genre_hint": genre_hint},
                    )
                )
                if len(works) >= max_works:
                    break
            if len(items) < 20:
                break
    return works


def resolve_onb_vienna_canvases(
    session: requests.Session,
    work: WorkCandidate,
    max_pages: int,
    eval_slugs: Set[str],
) -> Tuple[Optional[str], str, str, str, str, str, List[Tuple[int, str]]]:
    """Resolve RISM A-Wn -> ONB viewer -> ONB IIIF v3 manifest.

    Returns: (license, title, composer, date_str, genre_purpose, resolved_manifest_url, [(cidx, img_url)])
    Strictly verifies:
      1. Medientyp is `Musikhandschrift` / `Music Manuscript`
      2. Date is strictly in 1900..1950
      3. EVERY listed creator in `Person` has explicit death year <= 1950 (100% EU/US PD)
      4. Zero NC/InC/ND markers anywhere in manifest
    """
    r_src = http_get(
        session,
        work.manifest_url,
        headers={"Accept": "application/ld+json", "User-Agent": USER_AGENT},
        timeout=20.0,
    )
    if r_src is None:
        return None, work.title, work.composer, "", work.genre_purpose, work.manifest_url, []
    try:
        src = r_src.json()
    except Exception:
        return None, work.title, work.composer, "", work.genre_purpose, work.manifest_url, []

    dtl_url = ""
    for item in (src.get("externalResources") or {}).get("items") or []:
        u = str(item.get("url") or "").strip()
        if "onb.ac.at/dtl/" in u.lower():
            dtl_url = u
            break
    if not dtl_url:
        return None, work.title, work.composer, "", work.genre_purpose, work.manifest_url, []

    r_dtl = http_get(session, dtl_url, timeout=20.0, allow_redirects=True)
    if r_dtl is None:
        return None, work.title, work.composer, "", work.genre_purpose, work.manifest_url, []
    m_obj = re.search(r"viewer\.onb\.ac\.at/([A-Za-z0-9]+)", r_dtl.url)
    r_dtl.close()
    if not m_obj:
        return None, work.title, work.composer, "", work.genre_purpose, work.manifest_url, []
    obj_id = m_obj.group(1)
    iiif_url = f"https://api.onb.ac.at/iiif/presentation/v3/manifest/{obj_id}"

    r_m = http_get(session, iiif_url, timeout=25.0)
    if r_m is None:
        return None, work.title, work.composer, "", work.genre_purpose, iiif_url, []
    try:
        m = r_m.json()
    except Exception:
        return None, work.title, work.composer, "", work.genre_purpose, iiif_url, []

    # Check top-level rights for any rejection strings
    top_rights = []
    for k in ("rights", "license", "requiredStatement"):
        if m.get(k):
            top_rights.extend(_flatten_strings(m.get(k)))
    joined_top = " | ".join(top_rights)
    for pat in REJECT_LICENSE_PATTERNS:
        if pat.search(joined_top):
            return None, work.title, work.composer, "", work.genre_purpose, iiif_url, []

    # Parse metadata fields
    persons: List[str] = []
    dates: List[str] = []
    mediatypes: List[str] = []
    keywords: List[str] = []
    extra_info: List[str] = []
    titles: List[str] = []
    meta_rights: List[str] = []

    for entry in m.get("metadata") or []:
        if not isinstance(entry, dict):
            continue
        lbl = " ".join(_flatten_strings(entry.get("label"))).lower()
        vals = _flatten_strings(entry.get("value"))
        if any(k in lbl for k in ("person", "autor", "author", "creator", "komponist")):
            persons.extend(vals)
        elif any(k in lbl for k in ("jahr", "datierung", "date", "year")):
            dates.extend(vals)
        elif any(k in lbl for k in ("medientyp", "mediatype")):
            mediatypes.extend(vals)
        elif any(k in lbl for k in ("schlagworte", "keyword", "subject")):
            keywords.extend(vals)
        elif any(k in lbl for k in ("titel", "title")):
            titles.extend(vals)
        elif any(k in lbl for k in ("rechte", "rights", "license", "lizenz")):
            meta_rights.extend(vals)
        elif any(k in lbl for k in ("weitere", "further", "umfang", "range")):
            extra_info.extend(vals)

    # 1. Must be handwritten music manuscript
    mt_joined = " ".join(mediatypes + keywords + extra_info).lower()
    if not any(tok in mt_joined for tok in ("musikhandschrift", "music manuscript", "autograph", "handschrift")):
        return None, work.title, work.composer, "", work.genre_purpose, iiif_url, []

    # 2. Must be strictly 1900-1950
    yr = extract_20c_year(dates)
    if yr is None:
        return None, work.title, work.composer, "", work.genre_purpose, iiif_url, []
    date_str = str(yr)

    # 3. Verify commercial-safe PD: either explicit PDM/CC0/CC-BY-4.0 + no death>1950,
    #    OR (standard for ONB v3 manifests) EVERY listed creator verified death <= 1950
    if meta_rights:
        lic_ok, lic_norm = verify_license_text(meta_rights)
        if not lic_ok:
            return None, work.title, work.composer, date_str, work.genre_purpose, iiif_url, []
        death_ok, _ = check_creator_death_years(persons, require_all_verified=False)
        if not death_ok:
            return None, work.title, work.composer, date_str, work.genre_purpose, iiif_url, []
    else:
        death_ok, death_tag = check_creator_death_years(persons, require_all_verified=True)
        if not death_ok:
            return None, work.title, work.composer, date_str, work.genre_purpose, iiif_url, []
        lic_norm = f"PDM 1.0 (ONB verified {death_tag})"

    title = titles[0] if titles else (" ".join(_flatten_strings(m.get("label"))) or work.title)
    clean_persons = [re.sub(r"<[^>]+>", "", p).split("--")[0].strip() for p in persons]
    composer = "; ".join(p for p in clean_persons[:2] if p)
    if is_eval_excluded(title, composer, work.work_id, eval_slugs)[0]:
        return None, title, composer, date_str, work.genre_purpose, iiif_url, []

    genre, _ = classify_genre_purpose(
        title,
        " ".join(keywords + extra_info),
        default_hint=work.extra.get("genre_hint", work.genre_purpose),
    )

    # Extract IIIF v3 canvas image URLs
    canvases = m.get("items") or []
    if not canvases:
        return lic_norm, title, composer, date_str, genre, iiif_url, []

    n_total = len(canvases)
    start_idx = 2 if n_total >= 6 else (1 if n_total >= 3 else 0)
    end_idx = n_total - 1 if n_total >= 8 else n_total
    cand_indices = list(range(start_idx, max(start_idx + 1, end_idx)))
    cap = max_pages * 2
    if len(cand_indices) > cap:
        step = len(cand_indices) / float(cap)
        cand_indices = [cand_indices[int(i * step)] for i in range(cap)]

    out_urls: List[Tuple[int, str]] = []
    for cidx in cand_indices:
        c = canvases[cidx]
        if not isinstance(c, dict):
            continue
        ap_list = c.get("items") or []
        if not ap_list or not isinstance(ap_list[0], dict):
            continue
        ann_list = ap_list[0].get("items") or []
        if not ann_list or not isinstance(ann_list[0], dict):
            continue
        body = ann_list[0].get("body") or {}
        if isinstance(body, list) and body:
            body = body[0]
        if not isinstance(body, dict):
            continue
        svc = body.get("service")
        svc_id = ""
        if isinstance(svc, list) and svc and isinstance(svc[0], dict):
            svc_id = str(svc[0].get("id") or svc[0].get("@id") or "").rstrip("/")
        elif isinstance(svc, dict):
            svc_id = str(svc.get("id") or svc.get("@id") or "").rstrip("/")
        if svc_id and is_allowed_url(svc_id):
            img_url = f"{svc_id}/full/!1600,1600/0/default.jpg"
        else:
            img_url = str(body.get("id") or body.get("@id") or "")
        if img_url and is_allowed_url(img_url):
            out_urls.append((cidx, img_url))

    return lic_norm, title, composer, date_str, genre, iiif_url, out_urls


# ---------------------------------------------------------------------------
# 2. Polona PL (`polona_pl`) Discovery & Resolver (1900-1950 Manuscripts)
# ---------------------------------------------------------------------------

POLONA_20C_QUERIES: Tuple[Tuple[str, str], ...] = (
    ("operetka", "stage_operetta_theater"),
    ("opera nuty", "stage_operetta_theater"),
    ("teatr muzyka", "stage_operetta_theater"),
    ("uwertura", "stage_operetta_theater"),
    ("chór nuty", "stage_operetta_theater"),
    ("kantata", "stage_operetta_theater"),
    ("balet nuty", "stage_operetta_theater"),
    ("partytura", "rehearsal_conductor_sketch"),
    ("orkiestra", "rehearsal_conductor_sketch"),
    ("szkic muzyczny", "rehearsal_conductor_sketch"),
    ("wyciąg fortepianowy", "rehearsal_conductor_sketch"),
    ("harmonia", "conservatory_pedagogy"),
    ("fuga", "conservatory_pedagogy"),
    ("kanon nuty", "conservatory_pedagogy"),
    ("etiuda", "conservatory_pedagogy"),
    ("sonata", "conservatory_pedagogy"),
    ("ćwiczenie nuty", "conservatory_pedagogy"),
    ("zeszyt nutowy", "conservatory_pedagogy"),
    ("fortepian", "salon_dance_vocal"),
    ("pieśń", "salon_dance_vocal"),
    ("skrzypce", "salon_dance_vocal"),
    ("wiolonczela", "salon_dance_vocal"),
    ("kwartet", "rehearsal_conductor_sketch"),
    ("trio nuty", "salon_dance_vocal"),
    ("walc", "salon_dance_vocal"),
    ("mazur", "salon_dance_vocal"),
    ("marsz", "salon_dance_vocal"),
    ("polonez", "salon_dance_vocal"),
    ("krakowiak", "salon_dance_vocal"),
    ("oberek", "salon_dance_vocal"),
    ("kujawiak", "salon_dance_vocal"),
    ("nokturn", "salon_dance_vocal"),
    ("preludium", "salon_dance_vocal"),
    ("ballada nuty", "salon_dance_vocal"),
    ("romans nuty", "salon_dance_vocal"),
    ("serenada", "salon_dance_vocal"),
    ("kołysanka", "salon_dance_vocal"),
    ("fantazja nuty", "salon_dance_vocal"),
    ("suita nuty", "stage_operetta_theater"),
    ("taniec nuty", "salon_dance_vocal"),
    ("tango", "salon_dance_vocal"),
    ("nuty", "salon_dance_vocal"),
    ("głos fortepian", "salon_dance_vocal"),
    ("organy nuty", "conservatory_pedagogy"),
    ("koncert nuty", "rehearsal_conductor_sketch"),
    ("Szymanowski", "salon_dance_vocal"),
    ("Karłowicz", "rehearsal_conductor_sketch"),
    ("Paderewski", "salon_dance_vocal"),
    ("Noskowski", "conservatory_pedagogy"),
    ("Żeleński", "stage_operetta_theater"),
    ("Statkowski", "conservatory_pedagogy"),
    ("Niewiadomski", "salon_dance_vocal"),
    ("Opieński", "conservatory_pedagogy"),
    ("Melcer", "salon_dance_vocal"),
    ("Stojowski", "salon_dance_vocal"),
    ("Młynarski", "stage_operetta_theater"),
    ("Maszyński", "salon_dance_vocal"),
    ("Joteyko", "stage_operetta_theater"),
    ("Koffler", "conservatory_pedagogy"),
    ("solfeż", "conservatory_pedagogy"),
    ("kontrapunkt", "conservatory_pedagogy"),
    ("kaprys nuty", "salon_dance_vocal"),
    ("scherzo nuty", "salon_dance_vocal"),
    ("rapsodia", "rehearsal_conductor_sketch"),
    ("aria nuty", "stage_operetta_theater"),
    ("duet nuty", "stage_operetta_theater"),
    ("msza nuty", "rehearsal_conductor_sketch"),
)


def discover_polona_20c_works(
    session: requests.Session,
    max_works: int = 500,
    eval_slugs: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover Polona (PL-Wn) 1900-1950 handwritten music manuscripts."""
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    base = "https://polona2.pl/api/entities/"

    for q, genre_hint in POLONA_20C_QUERIES:
        if len(works) >= max_works:
            break
        for page in range(0, 6):
            if len(works) >= max_works:
                break
            r = http_get(
                session,
                base,
                params=[
                    ("query", q),
                    ("filters", "public:true"),
                    ("filters", "category:manuscripts"),
                    ("size", "50"),
                    ("from", str(page * 50)),
                ],
                timeout=25.0,
            )
            if r is None:
                break
            try:
                data = r.json()
            except Exception:
                break
            hits = data.get("hits") or []
            if not hits:
                break
            for h in hits:
                pid = str(h.get("id") or "").strip()
                if not pid:
                    continue
                cats = [str(c).lower() for c in (h.get("categories") or [])]
                if "manuscripts" not in cats:
                    continue
                yr = extract_20c_year([str(h.get("date") or "")])
                if yr is None:
                    continue
                wid = f"polona_{pid}"
                if wid in seen_ids:
                    continue
                seen_ids.add(wid)

                title = str(h.get("title") or f"Polona {pid}").strip()
                creators = h.get("creator") or []
                creator_list = [str(c).strip() for c in creators if c] if isinstance(creators, list) else ([str(creators).strip()] if creators else [])
                death_ok, _ = check_creator_death_years(creator_list, require_all_verified=False)
                if not death_ok:
                    continue
                composer = "; ".join(creator_list[:2])
                if is_eval_excluded(title, composer, wid, eval_slugs)[0]:
                    continue

                genre, prio = classify_genre_purpose(title, q, default_hint=genre_hint)
                works.append(
                    WorkCandidate(
                        archive="polona_pl",
                        work_id=wid,
                        manifest_url=f"https://polona2.pl/api/entities/{pid}",
                        title=title,
                        composer=composer,
                        genre_purpose=genre,
                        date_str=str(yr),
                        priority=prio + 1,
                        extra={"polona_id": pid, "genre_hint": genre_hint},
                    )
                )
                if len(works) >= max_works:
                    break
            if len(hits) < 50:
                break
    return works


def resolve_polona_20c_canvases(
    session: requests.Session,
    work: WorkCandidate,
    max_pages: int,
    eval_slugs: Set[str],
) -> Tuple[Optional[str], str, str, str, str, str, List[Tuple[int, str]]]:
    """Fetch Polona2 entity JSON, verify Domena Publiczna / PDM 1.0 + 1900-1950 + death<=1950."""
    r = http_get(session, work.manifest_url, timeout=25.0)
    if r is None:
        return None, work.title, work.composer, work.date_str, work.genre_purpose, work.manifest_url, []
    try:
        entity = r.json()
    except Exception:
        return None, work.title, work.composer, work.date_str, work.genre_purpose, work.manifest_url, []

    rights = _flatten_strings(entity.get("rights"))
    lic_ok, lic_norm = verify_license_text(rights)
    if not lic_ok:
        return None, work.title, work.composer, work.date_str, work.genre_purpose, work.manifest_url, []

    creators = _flatten_strings(entity.get("creator"))
    death_ok, _ = check_creator_death_years(creators, require_all_verified=False)
    if not death_ok:
        return None, work.title, work.composer, work.date_str, work.genre_purpose, work.manifest_url, []

    date_vals = _flatten_strings(entity.get("date")) + _flatten_strings(entity.get("date_descriptive"))
    yr = extract_20c_year(date_vals) or extract_20c_year([work.date_str])
    if yr is None:
        return None, work.title, work.composer, work.date_str, work.genre_purpose, work.manifest_url, []
    date_str = str(yr)

    title = str(entity.get("title") or work.title).strip()
    composer = work.composer or "; ".join(creators[:2])
    if is_eval_excluded(title, composer, work.work_id, eval_slugs)[0]:
        return None, title, composer, date_str, work.genre_purpose, work.manifest_url, []

    subjects = " ".join(_flatten_strings(entity.get("subject")) + _flatten_strings(entity.get("notes")))
    genre, _ = classify_genre_purpose(title, subjects, default_hint=work.genre_purpose)

    scans = entity.get("scans") or []
    if not scans:
        return lic_norm, title, composer, date_str, genre, work.manifest_url, []

    n_total = len(scans)
    start_idx = 2 if n_total >= 6 else (1 if n_total >= 3 else 0)
    end_idx = n_total - 1 if n_total >= 8 else n_total
    cand_indices = list(range(start_idx, max(start_idx + 1, end_idx)))
    cap = max_pages * 2
    if len(cand_indices) > cap:
        step = len(cand_indices) / float(cap)
        cand_indices = [cand_indices[int(i * step)] for i in range(cap)]

    out_urls: List[Tuple[int, str]] = []
    for cidx in cand_indices:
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
            if u and is_allowed_url(u) and mdim >= 900 and mdim > best_dim:
                best_url = u
                best_dim = mdim
        if not best_url:
            for res in sc.get("resources") or []:
                if not isinstance(res, dict):
                    continue
                if str(res.get("mime") or "").lower() == "image/jpeg":
                    u = str(res.get("url") or "").strip()
                    if u and is_allowed_url(u):
                        best_url = u
                        break
        if best_url:
            out_urls.append((cidx, best_url))

    return lic_norm, title, composer, date_str, genre, work.manifest_url, out_urls


# ---------------------------------------------------------------------------
# 3. e-manuscripta.ch (`e_manuscripta`) 1900-1950 OAI-PMH Discovery
# ---------------------------------------------------------------------------

OAI_NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "dc": "http://purl.org/dc/elements/1.1/",
}


def discover_emanuscripta_20c_works(
    session: requests.Session,
    max_works: int = 300,
    max_oai_pages: int = 60,
    eval_slugs: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover e-manuscripta.ch 1900-1950 PDM/CC0/CC-BY music manuscripts via OAI-PMH set=noten."""
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    base = "https://www.e-manuscripta.ch/oai"
    token: Optional[str] = None
    pages = 0

    while len(works) < max_works and pages < max_oai_pages:
        params: Dict[str, str] = (
            {"verb": "ListRecords", "resumptionToken": token}
            if token
            else {"verb": "ListRecords", "metadataPrefix": "oai_dc", "set": "noten"}
        )
        r = http_get(session, base, params=params, timeout=25.0)
        if r is None:
            break
        pages += 1
        try:
            root = ET.fromstring(r.content)
        except ET.ParseError:
            break
        recs = root.findall(".//oai:record", OAI_NS)
        if not recs:
            break
        for rec in recs:
            hdr = rec.find("oai:header", OAI_NS)
            if hdr is not None and hdr.attrib.get("status") == "deleted":
                continue
            ident = rec.findtext("oai:header/oai:identifier", "", OAI_NS)
            m = re.search(r"(\d+)$", ident)
            if not m:
                continue
            em_id = m.group(1)
            wid = f"emanus_{em_id}"
            if wid in seen_ids:
                continue
            seen_ids.add(wid)

            dates = [e.text.strip() for e in rec.findall(".//dc:date", OAI_NS) if e.text and e.text.strip()]
            yr = extract_20c_year(dates)
            if yr is None:
                continue

            rights = [e.text.strip() for e in rec.findall(".//dc:rights", OAI_NS) if e.text and e.text.strip()]
            lic_ok, lic_norm = verify_license_text(rights)
            if not lic_ok:
                continue

            creators = [e.text.strip() for e in rec.findall(".//dc:creator", OAI_NS) if e.text and e.text.strip()]
            death_ok, _ = check_creator_death_years(creators, require_all_verified=False)
            if not death_ok:
                continue

            titles = [e.text.strip() for e in rec.findall(".//dc:title", OAI_NS) if e.text and e.text.strip()]
            descs = [e.text.strip() for e in rec.findall(".//dc:description", OAI_NS) if e.text and e.text.strip()]
            subjects = [e.text.strip() for e in rec.findall(".//dc:subject", OAI_NS) if e.text and e.text.strip()]
            title = titles[0] if titles else f"e-manuscripta {em_id}"
            composer = "; ".join(creators[:2])
            if is_eval_excluded(title, composer, wid, eval_slugs)[0]:
                continue

            genre, prio = classify_genre_purpose(title, " ".join(descs + subjects))
            works.append(
                WorkCandidate(
                    archive="e_manuscripta",
                    work_id=wid,
                    manifest_url=f"https://www.e-manuscripta.ch/i3f/v20/{em_id}/manifest",
                    title=title,
                    composer=composer,
                    genre_purpose=genre,
                    date_str=str(yr),
                    license_hint=lic_norm,
                    priority=prio + 1,
                )
            )
            if len(works) >= max_works:
                break

        rt = root.find(".//oai:resumptionToken", OAI_NS)
        token = rt.text.strip() if (rt is not None and rt.text and rt.text.strip()) else None
        if not token:
            break
    return works


# ---------------------------------------------------------------------------
# 4. BSB Munich MDZ (`bsb_mdz`) 1900-1950 Discovery
# ---------------------------------------------------------------------------

BSB_20C_QUERIES: Tuple[Tuple[str, str], ...] = (
    ("Mus.ms. Operette", "stage_operetta_theater"),
    ("Mus.ms. Fuge", "conservatory_pedagogy"),
    ("Mus.ms. Kontrapunkt", "conservatory_pedagogy"),
    ("Mus.ms. Harmonie", "conservatory_pedagogy"),
    ("Mus.ms. Skizze", "rehearsal_conductor_sketch"),
    ("Mus.ms. Klavierauszug", "rehearsal_conductor_sketch"),
    ("Mus.ms. Walzer", "salon_dance_vocal"),
    ("Mus.ms. Bühnenmusik", "stage_operetta_theater"),
    ("Mus.ms. Lied", "salon_dance_vocal"),
    ("Mus.ms. Marsch", "salon_dance_vocal"),
)


def discover_bsb_mdz_20c_works(
    session: requests.Session,
    max_works: int = 200,
    eval_slugs: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover BSB Munich MDZ 1900-1950 music manuscripts (per-manifest PDM/CC0/CC-BY verified later)."""
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    base = "https://www.digitale-sammlungen.de/api/search"

    for q, genre_hint in BSB_20C_QUERIES:
        if len(works) >= max_works:
            break
        for page in range(0, 3):
            if len(works) >= max_works:
                break
            r = http_get(
                session,
                base,
                params={
                    "query": q,
                    "handler": "simple-metadata",
                    "pageSize": 25,
                    "startPage": page,
                    "fq": "type_manufact:manuscript",
                },
                timeout=20.0,
            )
            if r is None:
                break
            try:
                data = r.json()
            except Exception:
                break
            docs = data.get("docs") or []
            if not docs:
                break
            for doc in docs:
                bid = str(doc.get("id") or "").strip()
                if not bid or not doc.get("iiifAvailable", True):
                    continue
                if str(doc.get("manufacturingType") or "").lower() not in ("handmade", "manuscript", ""):
                    continue
                yr = extract_20c_year([str(doc.get("publicationDate") or "")])
                if yr is None:
                    continue
                wid = f"bsb_{bid}"
                if wid in seen_ids:
                    continue
                seen_ids.add(wid)

                title = re.sub(r"<[^>]+>", "", str(doc.get("title") or f"BSB {bid}")).strip()
                authors = _flatten_strings(doc.get("authors"))
                death_ok, _ = check_creator_death_years(authors, require_all_verified=False)
                if not death_ok:
                    continue
                composer = "; ".join(authors[:2])
                if is_eval_excluded(title, composer, wid, eval_slugs)[0]:
                    continue

                genre, prio = classify_genre_purpose(title, q, default_hint=genre_hint)
                works.append(
                    WorkCandidate(
                        archive="bsb_mdz",
                        work_id=wid,
                        manifest_url=f"https://api.digitale-sammlungen.de/iiif/presentation/v2/{bid}/manifest",
                        title=title,
                        composer=composer,
                        genre_purpose=genre,
                        date_str=str(yr),
                        priority=prio,
                        extra={"bsb_id": bid, "genre_hint": genre_hint},
                    )
                )
                if len(works) >= max_works:
                    break
            if len(docs) < 25:
                break
    return works


# ---------------------------------------------------------------------------
# 5. NYPL Digital Collections (`nypl_pd`) Optional API v2 Discovery (Token-Gated)
# ---------------------------------------------------------------------------

def discover_nypl_20c_works(
    session: requests.Session,
    max_works: int = 200,
    eval_slugs: Optional[Set[str]] = None,
) -> Tuple[List[WorkCandidate], str]:
    """Discover NYPL Public Domain 20c music manuscripts via official API v2 when NYPL_API_TOKEN is set.

    NEVER scrapes or bypasses Incapsula on digitalcollections.nypl.org.
    """
    token = os.environ.get("NYPL_API_TOKEN", "").strip()
    if not token:
        return [], "skipped_no_NYPL_API_TOKEN_and_web_incapsula_protected"

    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    headers = {"Authorization": f'Token token="{token}"', "User-Agent": USER_AGENT}
    queries = (
        ("music manuscript operetta", "stage_operetta_theater"),
        ("music manuscript theater", "stage_operetta_theater"),
        ("music manuscript silent film", "silent_film_cue"),
        ("music manuscript waltz", "salon_dance_vocal"),
        ("music manuscript counterpoint harmony", "conservatory_pedagogy"),
    )
    for q, genre_hint in queries:
        if len(works) >= max_works:
            break
        r = http_get(
            session,
            "https://api.repo.nypl.org/api/v2/items/search",
            params={"q": q, "publicDomainOnly": "true", "per_page": 25},
            headers=headers,
            timeout=20.0,
        )
        if r is None:
            continue
        try:
            data = r.json()
        except Exception:
            continue
        results = ((data.get("nyplAPI") or {}).get("response") or {}).get("result") or []
        for item in results:
            uuid = str(item.get("uuid") or "").strip()
            if not uuid:
                continue
            wid = f"nypl_{uuid}"
            if wid in seen_ids:
                continue
            seen_ids.add(wid)
            title = str(item.get("title") or f"NYPL {uuid}").strip()
            yr = extract_20c_year([str(item.get("dateDigitized") or ""), title])
            if yr is None:
                continue
            if is_eval_excluded(title, "", wid, eval_slugs)[0]:
                continue
            genre, prio = classify_genre_purpose(title, q, default_hint=genre_hint)
            works.append(
                WorkCandidate(
                    archive="nypl_pd",
                    work_id=wid,
                    manifest_url=f"https://api.repo.nypl.org/api/v2/items/item_details/{uuid}",
                    title=title,
                    composer="",
                    genre_purpose=genre,
                    date_str=str(yr),
                    license_hint="PDM 1.0",
                    priority=prio + 2,
                )
            )
    return works, f"ok:{len(works)}"


# ---------------------------------------------------------------------------
# Generic IIIF v2 Resolver (e-manuscripta.ch & BSB Munich MDZ)
# ---------------------------------------------------------------------------

def resolve_iiif_v2_canvases(
    session: requests.Session,
    work: WorkCandidate,
    max_pages: int,
    eval_slugs: Set[str],
) -> Tuple[Optional[str], str, str, str, str, str, List[Tuple[int, str]]]:
    """Fetch IIIF v2 manifest, strictly verify PDM 1.0 / CC0 / CC-BY-4.0 + eval exclusion."""
    r = http_get(session, work.manifest_url, timeout=25.0)
    if r is None:
        return None, work.title, work.composer, work.date_str, work.genre_purpose, work.manifest_url, []
    try:
        m = r.json()
    except Exception:
        return None, work.title, work.composer, work.date_str, work.genre_purpose, work.manifest_url, []

    rights_fields: List[str] = []
    for k in ("license", "rights", "attribution"):
        if m.get(k):
            rights_fields.extend(_flatten_strings(m.get(k)))
    if work.license_hint:
        rights_fields.append(work.license_hint)
    lic_ok, lic_norm = verify_license_text(rights_fields)
    if not lic_ok:
        return None, work.title, work.composer, work.date_str, work.genre_purpose, work.manifest_url, []

    # Check creator death years from manifest metadata as defense-in-depth
    meta_creators: List[str] = []
    meta_dates: List[str] = []
    for entry in m.get("metadata") or []:
        if not isinstance(entry, dict):
            continue
        lbl = " ".join(_flatten_strings(entry.get("label"))).lower()
        vals = _flatten_strings(entry.get("value"))
        if any(k in lbl for k in ("autor", "author", "creator", "komponist", "composer", "verfasser")):
            meta_creators.extend(vals)
        elif any(k in lbl for k in ("datum", "datierung", "date", "jahr", "entstehung")):
            meta_dates.extend(vals)

    death_ok, _ = check_creator_death_years(meta_creators, require_all_verified=False)
    if not death_ok:
        return None, work.title, work.composer, work.date_str, work.genre_purpose, work.manifest_url, []

    yr = extract_20c_year([work.date_str]) or extract_20c_year(meta_dates)
    if yr is None:
        return None, work.title, work.composer, work.date_str, work.genre_purpose, work.manifest_url, []
    date_str = str(yr)

    title = work.title
    composer = work.composer or "; ".join(meta_creators[:2])
    if is_eval_excluded(title, composer, work.work_id, eval_slugs)[0]:
        return None, title, composer, date_str, work.genre_purpose, work.manifest_url, []

    seqs = m.get("sequences") or []
    canvases = seqs[0].get("canvases", []) if (seqs and isinstance(seqs[0], dict)) else []
    if not canvases:
        return lic_norm, title, composer, date_str, work.genre_purpose, work.manifest_url, []

    n_total = len(canvases)
    start_idx = 2 if n_total >= 6 else (1 if n_total >= 3 else 0)
    end_idx = n_total - 1 if n_total >= 8 else n_total
    cand_indices = list(range(start_idx, max(start_idx + 1, end_idx)))
    cap = max_pages * 2
    if len(cand_indices) > cap:
        step = len(cand_indices) / float(cap)
        cand_indices = [cand_indices[int(i * step)] for i in range(cap)]

    out_urls: List[Tuple[int, str]] = []
    for cidx in cand_indices:
        c = canvases[cidx]
        imgs = c.get("images") or []
        if not imgs:
            continue
        res = imgs[0].get("resource") or {}
        svc = res.get("service")
        svc_id = ""
        if isinstance(svc, dict):
            svc_id = str(svc.get("@id") or svc.get("id") or "").rstrip("/")
        elif isinstance(svc, list) and svc and isinstance(svc[0], dict):
            svc_id = str(svc[0].get("@id") or svc[0].get("id") or "").rstrip("/")

        if svc_id and is_allowed_url(svc_id):
            img_url = f"{svc_id}/full/!1600,1600/0/default.jpg"
        else:
            img_url = str(res.get("@id") or res.get("id") or "")
        if img_url and is_allowed_url(img_url):
            out_urls.append((cidx, img_url))

    return lic_norm, title, composer, date_str, work.genre_purpose, work.manifest_url, out_urls


# ---------------------------------------------------------------------------
# Deduplication Against hw-corpus-50k, unlabeled-10k-real & Resume Manifest
# ---------------------------------------------------------------------------

def load_existing_dedup_state(
    out_manifest: Path,
    extra_manifests: Sequence[Path],
) -> Tuple[Set[Tuple[str, int]], Set[str], Set[str], Counter, Counter, Counter, int]:
    """Load already-harvested (source_url/manifest_url, canvas_idx), work_ids, and sha256s."""
    seen_pages: Set[Tuple[str, int]] = set()
    seen_work_ids: Set[str] = set()
    seen_sha256: Set[str] = set()
    archive_counts: Counter = Counter()
    genre_counts: Counter = Counter()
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
                su = str(rec.get("source_url") or rec.get("manifest_url") or "")
                ci = int(rec.get("canvas_idx", -1))
                if su and ci >= 0:
                    seen_pages.add((su, ci))
                h = str(rec.get("sha256") or "")
                if h:
                    seen_sha256.add(h)
                archive_counts[str(rec.get("archive") or "unknown")] += 1
                genre_counts[str(rec.get("genre_purpose") or "unknown")] += 1
                license_counts[str(rec.get("license") or "unknown")] += 1
                existing_count += 1

    # Collect any additional manifest.jsonl files under D:\tmp\hw-corpus-50k
    all_extra: List[Path] = list(extra_manifests)
    if DEFAULT_CORPUS_50K_DIR.is_dir():
        for mp in DEFAULT_CORPUS_50K_DIR.rglob("manifest.jsonl"):
            if mp not in all_extra:
                all_extra.append(mp)

    for mp in all_extra:
        if not mp.is_file() or mp.resolve() == out_manifest.resolve():
            continue
        try:
            with mp.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    for ukey in ("manifest_url", "source_url"):
                        mu = str(rec.get(ukey) or "")
                        ci = rec.get("canvas_idx", rec.get("page_index"))
                        if mu and ci is not None:
                            try:
                                seen_pages.add((mu, int(ci)))
                            except Exception:
                                pass
                    wid = str(rec.get("work_id") or rec.get("id") or "")
                    if wid:
                        seen_work_ids.add(wid)
                    h = str(rec.get("sha256") or "")
                    if h:
                        seen_sha256.add(h)
        except Exception:
            pass

    return (
        seen_pages,
        seen_work_ids,
        seen_sha256,
        archive_counts,
        genre_counts,
        license_counts,
        existing_count,
    )


def interleave_works_by_archive(works: List[WorkCandidate]) -> List[WorkCandidate]:
    """Sort each archive by priority descending, then round-robin interleave for diversity."""
    by_arch: Dict[str, List[WorkCandidate]] = defaultdict(list)
    for w in works:
        by_arch[w.archive].append(w)
    for arch in by_arch:
        by_arch[arch].sort(key=lambda x: (-x.priority, x.work_id))

    weights = {
        "onb_vienna": 3,
        "polona_pl": 3,
        "e_manuscripta": 2,
        "bsb_mdz": 1,
        "nypl_pd": 2,
    }
    ordered: List[WorkCandidate] = []
    cursors = {a: 0 for a in by_arch}
    active = list(by_arch.keys())
    while active:
        next_active = []
        for a in active:
            w_list = by_arch[a]
            k = weights.get(a, 1)
            for _ in range(k):
                if cursors[a] < len(w_list):
                    ordered.append(w_list[cursors[a]])
                    cursors[a] += 1
            if cursors[a] < len(w_list):
                next_active.append(a)
        active = next_active
    return ordered


# ---------------------------------------------------------------------------
# Main Harvester Orchestrator
# ---------------------------------------------------------------------------

def harvest_20c_corpus(
    target: int = 2000,
    out_dir: Path = DEFAULT_OUT_DIR,
    workers: int = 16,
    resume: bool = True,
    min_free_gb: float = 10.0,
    max_pages_per_work: int = 20,
    archives_enabled: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    summary_path = out_dir / "summary.json"

    free_gb_start = get_free_gb(out_dir)
    print(
        f"[INIT] out_dir={out_dir} target={target} workers={workers} "
        f"free_gb={free_gb_start:.2f} min_free_gb={min_free_gb:.1f}",
        flush=True,
    )
    if free_gb_start < min_free_gb:
        print(f"[STOP] Free disk space {free_gb_start:.2f} GB < {min_free_gb:.1f} GB floor.", flush=True)
        return {"saved_total": 0, "stop_reason": "low_disk_space"}

    eval_slugs = load_all_eval_slugs()
    print(f"[INIT] Loaded {len(eval_slugs)} eval exclusion slugs (suite31_hw/suite31/gate20/NorthStar/k458).", flush=True)

    (
        seen_pages,
        seen_50k_work_ids,
        seen_sha256,
        archive_counts,
        genre_counts,
        license_counts,
        existing_count,
    ) = load_existing_dedup_state(
        manifest_path if resume else Path("__nonexistent__"),
        DEFAULT_EXTRA_DEDUP_MANIFESTS,
    )
    print(
        f"[INIT] Existing={existing_count} | dedup_pages={len(seen_pages)} | "
        f"dedup_50k_works={len(seen_50k_work_ids)} | dedup_sha256={len(seen_sha256)}",
        flush=True,
    )

    if existing_count >= target:
        print(f"[DONE] Already reached target ({existing_count} >= {target}).", flush=True)
        return {"saved_total": existing_count, "stop_reason": "already_at_target"}

    enabled = archives_enabled or {"onb_vienna", "polona_pl", "e_manuscripta", "bsb_mdz", "nypl_pd"}
    disc_session = make_session()
    all_works: List[WorkCandidate] = []
    discovery_notes: Dict[str, Any] = {}

    if "onb_vienna" in enabled:
        t0 = time.time()
        onb_w = discover_onb_vienna_works(disc_session, max_works=800, eval_slugs=eval_slugs)
        print(f"[DISCOVER] onb_vienna: {len(onb_w)} candidates ({time.time() - t0:.1f}s)", flush=True)
        discovery_notes["onb_vienna"] = len(onb_w)
        all_works.extend(onb_w)

    if "polona_pl" in enabled:
        t0 = time.time()
        pol_w = discover_polona_20c_works(disc_session, max_works=1200, eval_slugs=eval_slugs)
        print(f"[DISCOVER] polona_pl: {len(pol_w)} candidates ({time.time() - t0:.1f}s)", flush=True)
        discovery_notes["polona_pl"] = len(pol_w)
        all_works.extend(pol_w)

    if "e_manuscripta" in enabled:
        t0 = time.time()
        em_w = discover_emanuscripta_20c_works(disc_session, max_works=250, max_oai_pages=60, eval_slugs=eval_slugs)
        print(f"[DISCOVER] e_manuscripta: {len(em_w)} candidates ({time.time() - t0:.1f}s)", flush=True)
        discovery_notes["e_manuscripta"] = len(em_w)
        all_works.extend(em_w)

    if "bsb_mdz" in enabled:
        t0 = time.time()
        bsb_w = discover_bsb_mdz_20c_works(disc_session, max_works=160, eval_slugs=eval_slugs)
        print(f"[DISCOVER] bsb_mdz: {len(bsb_w)} candidates ({time.time() - t0:.1f}s)", flush=True)
        discovery_notes["bsb_mdz"] = len(bsb_w)
        all_works.extend(bsb_w)

    if "nypl_pd" in enabled:
        nypl_w, nypl_note = discover_nypl_20c_works(disc_session, max_works=150, eval_slugs=eval_slugs)
        print(f"[DISCOVER] nypl_pd: {len(nypl_w)} candidates ({nypl_note})", flush=True)
        discovery_notes["nypl_pd"] = nypl_note
        all_works.extend(nypl_w)

    # Filter out any work_id already harvested in hw-corpus-50k
    filtered_works = [w for w in all_works if w.work_id not in seen_50k_work_ids]
    skipped_50k = len(all_works) - len(filtered_works)
    ordered_works = interleave_works_by_archive(filtered_works)
    print(
        f"[DISCOVER] Total unique 20c candidates={len(ordered_works)} "
        f"(skipped {skipped_50k} already in hw-corpus-50k)",
        flush=True,
    )

    state_lock = threading.Lock()
    stop_event = threading.Event()
    saved_total = existing_count
    saved_new = 0
    reject_reasons: Counter = Counter()
    works_processed = 0
    works_with_pages = 0
    stop_reason = "completed_candidates"
    t_start = time.time()

    manifest_fh = manifest_path.open("a" if resume else "w", encoding="utf-8")

    def process_work(work: WorkCandidate) -> None:
        nonlocal saved_total, saved_new, works_processed, works_with_pages, stop_reason
        if stop_event.is_set():
            return

        sess = make_session()
        if work.archive == "onb_vienna":
            lic, title, composer, date_str, genre, resolved_url, canvases = resolve_onb_vienna_canvases(
                sess, work, max_pages=max_pages_per_work, eval_slugs=eval_slugs
            )
        elif work.archive == "polona_pl":
            lic, title, composer, date_str, genre, resolved_url, canvases = resolve_polona_20c_canvases(
                sess, work, max_pages=max_pages_per_work, eval_slugs=eval_slugs
            )
        else:
            lic, title, composer, date_str, genre, resolved_url, canvases = resolve_iiif_v2_canvases(
                sess, work, max_pages=max_pages_per_work, eval_slugs=eval_slugs
            )

        if not lic or not canvases:
            with state_lock:
                works_processed += 1
                reject_reasons[f"work_skip:{work.archive}"] += 1
            return

        saved_this_work = 0
        for cidx, img_url in canvases:
            if stop_event.is_set() or saved_this_work >= max_pages_per_work:
                break

            with state_lock:
                if saved_total >= target:
                    stop_reason = "target_reached"
                    stop_event.set()
                    break
                if (resolved_url, cidx) in seen_pages or (work.manifest_url, cidx) in seen_pages:
                    reject_reasons["dedup_page"] += 1
                    continue

            r_img = http_get(sess, img_url, timeout=25.0, retries=2)
            if r_img is None:
                with state_lock:
                    reject_reasons["img_http_fail"] += 1
                continue

            try:
                raw_bytes = r_img.content
                r_img.close()
                pil_img = Image.open(io.BytesIO(raw_bytes))
                pil_img.load()
            except Exception:
                with state_lock:
                    reject_reasons["img_decode_fail"] += 1
                continue

            ok, n_staves, n_bars, reason = check_music_page_sanity(pil_img)
            if not ok:
                with state_lock:
                    reject_reasons[reason.split("(")[0]] += 1
                continue

            try:
                jpg_bytes, out_w, out_h = encode_jpeg_max_dim(pil_img, max_dim=1600, quality=85)
            except Exception:
                with state_lock:
                    reject_reasons["encode_fail"] += 1
                continue

            sha256 = hashlib.sha256(jpg_bytes).hexdigest()

            with state_lock:
                if stop_event.is_set() or saved_total >= target:
                    stop_reason = "target_reached"
                    stop_event.set()
                    break
                if sha256 in seen_sha256:
                    reject_reasons["dedup_sha256"] += 1
                    continue
                if saved_new % 25 == 0 and get_free_gb(out_dir) < min_free_gb:
                    stop_reason = "low_disk_space"
                    stop_event.set()
                    break

                safe_wid = re.sub(r"[^A-Za-z0-9_.-]+", "_", work.work_id)[:80]
                fname = f"{work.archive}__{safe_wid}__p{cidx:04d}.jpg"
                out_path = images_dir / fname
                tmp_path = images_dir / (fname + ".tmp")
                tmp_path.write_bytes(jpg_bytes)
                os.replace(tmp_path, out_path)

                rec = {
                    "path": str(out_path),
                    "archive": work.archive,
                    "work_id": work.work_id,
                    "genre_purpose": genre,
                    "date": date_str,
                    "license": lic,
                    "source_url": resolved_url,
                    "sha256": sha256,
                    "n_staves": n_staves,
                    "n_bars": n_bars,
                    "canvas_idx": cidx,
                    "title": title[:160],
                    "composer": composer[:120],
                    "width": out_w,
                    "height": out_h,
                }
                manifest_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                manifest_fh.flush()

                seen_pages.add((resolved_url, cidx))
                seen_pages.add((work.manifest_url, cidx))
                seen_sha256.add(sha256)
                archive_counts[work.archive] += 1
                genre_counts[genre] += 1
                license_counts[lic] += 1
                saved_total += 1
                saved_new += 1
                saved_this_work += 1

                if saved_new % 50 == 0 or saved_total >= target:
                    elapsed = max(0.1, time.time() - t_start)
                    rate = saved_new / elapsed
                    free_now = get_free_gb(out_dir)
                    print(
                        f"[PROG] saved={saved_total}/{target} (+{saved_new}, {rate:.2f} pg/s) "
                        f"free={free_now:.1f}GB arch={dict(archive_counts)} genre={dict(genre_counts)}",
                        flush=True,
                    )
                    if saved_total >= target:
                        stop_reason = "target_reached"
                        stop_event.set()
                        break

        with state_lock:
            works_processed += 1
            if saved_this_work > 0:
                works_with_pages += 1

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(process_work, w) for w in ordered_works]
            for fut in concurrent.futures.as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:
                    with state_lock:
                        reject_reasons[f"worker_exc:{type(exc).__name__}"] += 1
                if stop_event.is_set():
                    break
    finally:
        manifest_fh.close()

    elapsed_total = round(time.time() - t_start, 2)
    summary = {
        "saved_total": saved_total,
        "saved_new": saved_new,
        "target": target,
        "stop_reason": stop_reason,
        "elapsed_sec": elapsed_total,
        "free_gb_end": round(get_free_gb(out_dir), 2),
        "works_discovered": len(ordered_works),
        "works_processed": works_processed,
        "works_with_pages": works_with_pages,
        "discovery_notes": discovery_notes,
        "archive_counts": dict(archive_counts),
        "genre_counts": dict(genre_counts),
        "license_counts": dict(license_counts),
        "reject_reasons": dict(reject_reasons),
        "tdm_opted_out_hosts": sorted(_TDM_OPTED_OUT_HOSTS),
        "date_range": f"{YEAR_MIN}-{YEAR_MAX}",
        "max_death_year": MAX_DEATH_YEAR,
    }
    tmp_sum = summary_path.with_suffix(".json.tmp")
    tmp_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_sum, summary_path)
    print(f"[SUMMARY] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="20c Stage, Silent-Film, Salon & Pedagogy HW Harvester (CPU-only)")
    ap.add_argument("--target", type=int, default=2000, help="Target total pages (default: 2000)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    ap.add_argument("--workers", type=int, default=16, help="CPU/HTTP worker threads (default: 16)")
    ap.add_argument("--resume", action="store_true", default=True, help="Resume from existing manifest.jsonl")
    ap.add_argument("--no-resume", dest="resume", action="store_false", help="Start fresh")
    ap.add_argument("--min-free-gb", type=float, default=10.0, help="Minimum free GB on target drive (default: 10.0)")
    ap.add_argument("--max-pages-per-work", type=int, default=20, help="Max pages per manuscript (default: 20)")
    ap.add_argument(
        "--archives",
        type=str,
        default="onb_vienna,polona_pl,e_manuscripta,bsb_mdz,nypl_pd",
        help="Comma-separated enabled archives",
    )
    args = ap.parse_args()
    enabled = {a.strip() for a in args.archives.split(",") if a.strip()}
    harvest_20c_corpus(
        target=args.target,
        out_dir=args.out_dir,
        workers=args.workers,
        resume=args.resume,
        min_free_gb=args.min_free_gb,
        max_pages_per_work=args.max_pages_per_work,
        archives_enabled=enabled,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

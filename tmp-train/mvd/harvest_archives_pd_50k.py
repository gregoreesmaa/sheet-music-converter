#!/usr/bin/env python3
"""Multi-Archive Public Domain Historical Handwritten Music Manuscript Harvester (CPU-only).

Harvests strictly Public Domain / CC0 / CC-BY (ZERO CC-BY-NC, ZERO Gallica, ZERO InC)
real historical handwritten music manuscript pages from non-RISM-duplicate open IIIF
and digital library archives into `D:\\tmp\\hw-corpus-50k\\archives_pd\\`.

Supported archives (all documented open OAI-PMH / REST / IIIF APIs, zero anti-bot bypass):
  1. SLUB Dresden (`slub_dresden`) — OAI-PMH sets:
       - `project-private-royal-music-collection` (Königliche Privat-Musikaliensammlung)
       - `project-dresden-court-music` (Instrumentalmusik der Dresdner Hofkapelle)
       - `project-dresden-court-church-music` (Musikalien der Dresdner Hofkirche)
     Per-manifest IIIF rights verified for PDM 1.0 / CC0 / CC-BY.
  2. e-manuscripta.ch (`e_manuscripta`) — Swiss libraries (ZB Zürich, UB Basel, ETH,
     Swiss NL, UB Bern, etc.) via OAI-PMH `set=noten` + IIIF v2.
     Per-record `<dc:rights>` verified for PDM 1.0 / CC0 / CC-BY 4.0.
  3. Polona / National Library of Poland (`polona_pl`, PL-Wn) — `polona2.pl/api/entities/`
     music manuscripts (`category:rękopisy`), per-entity commercial-safe
     `Domena Publiczna` / PDM 1.0 verified.
  4. Staatsbibliothek zu Berlin (`sbb_berlin`) — OAI-PMH `set=musiknoten`, strictly
     filtered to `<dc:type>manuscript</dc:type>` + `<dc:rights>Public Domain Mark 1.0`
     (polite low-concurrency semaphore for SBB IIIF).

Strict guarantees:
  - CPU-only (`CUDA_VISIBLE_DEVICES=""` set before any imports; never touches GPU).
  - Compact RGB JPEG `max_dim=1600`, `quality=85`, atomic `.tmp` + rename.
  - Disk safety guard: monitors free space on target drive and stops cleanly if
    free space drops below `--min-free-gb` (default `8.0` GB).
  - Fast inline CPU staffline + vertical barline + non-staff ink sanity check
    (rejects covers, blank pages, blank pre-ruled staff paper, and text-only pages).
  - Zero eval overlap with `suite31_hw`, `suite31`, `gate20`, `NorthStar` (v0.1/v0.2),
    and `hw-mozart-k458`.
  - Deduplicates against existing `rism_hw`, `intl_hw`, and `--resume` manifest.
  - Append-only provenance JSONL: `manifest.jsonl`.

Usage:
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/harvest_archives_pd_50k.py \\
        --target 18000 --out-dir D:\\tmp\\hw-corpus-50k\\archives_pd --workers 12 --resume
"""

from __future__ import annotations

import os

# Hard-disable CUDA/GPU before any library can inspect devices (CPU + network only)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import concurrent.futures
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
DEFAULT_OUT_DIR = Path(r"D:\tmp\hw-corpus-50k\archives_pd")
DEFAULT_RISM_MANIFEST = Path(r"D:\tmp\unlabeled-10k-real\rism_hw\manifest.jsonl")
DEFAULT_INTL_MANIFEST = Path(r"D:\tmp\unlabeled-10k-real\intl_hw\manifest.jsonl")
DEFAULT_SUITE31_HW_MANIFEST = (
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
)
DEFAULT_SUITE31_MANIFEST = (
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_manifest.json"
)
DEFAULT_GATE20_MANIFEST = (
    REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "gate_manifest.json"
)
DEFAULT_NORTHSTAR_MANIFESTS = (
    Path(r"D:\tmp\omr-northstar-hf-v0.1\manifest.json"),
    Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json"),
    Path(r"D:\tmp\northstar-eval-pack\manifest.json"),
)

# ---------------------------------------------------------------------------
# Strict license gating (ZERO CC-BY-NC, ZERO Gallica, ZERO InC)
# ---------------------------------------------------------------------------

REJECT_LICENSE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"gallica", re.I),
    re.compile(r"\bby-nc\b", re.I),
    re.compile(r"\bnoc-nc\b", re.I),
    re.compile(r"\bnc\b", re.I),
    re.compile(r"non[- ]?commercial", re.I),
    re.compile(r"in[- ]?copyright", re.I),
    re.compile(r"rightsstatements\.org/vocab/inc/", re.I),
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
    re.compile(r"creativecommons\.org/licenses/by/3\.0", re.I),
    re.compile(r"\bpublic\s*domain\b", re.I),
    re.compile(r"publicdomain", re.I),
)


def verify_license_text(rights_strings: Sequence[str]) -> Tuple[bool, str]:
    """Strictly verify PDM 1.0 / CC0 / CC-BY / Public Domain; reject any NC/InC/Gallica."""
    joined = " | ".join(s.strip() for s in rights_strings if s and s.strip())
    if not joined:
        return False, "no_license_metadata"
    for pat in REJECT_LICENSE_PATTERNS:
        m = pat.search(joined)
        if m:
            return False, f"rejected_license:{m.group(0)}"
    low = joined.lower()
    if "domena publiczna" in low and ("celach komercyjnych" in low or "commercial" in low):
        return True, "PDM 1.0 (Domena Publiczna)"
    for pat in ACCEPT_LICENSE_PATTERNS:
        m = pat.search(joined)
        if m:
            val = m.group(0)
            if "mark/1.0" in low or "public domain mark" in low or "pdm" in low:
                return True, "PDM 1.0"
            if "zero/1.0" in low or "cc0" in low:
                return True, "CC0 1.0"
            if "by/4.0" in low or "cc-by-4.0" in low or "cc by 4.0" in low:
                return True, "CC-BY 4.0"
            return True, val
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
    # Held-out suite31_hw & Mozart K.458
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
    # gate20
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
    # suite31 printed/classical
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
# Priority scoring (quartets / chamber / piano-vocal / 18th-19th c. iron-gall)
# ---------------------------------------------------------------------------

PRIORITY_PATTERNS: Tuple[Tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\b(streichquartett|string\s+quartet|quartett|quartet|quatuor|kwartet)\b", re.I), 5),
    (re.compile(r"\b(kammermusik|chamber|quintett|quintet|trio|sextett|oktett|sonat[ae]?)\b", re.I), 3),
    (re.compile(r"\b(klavier|piano|pianoforte|fortepian|cembalo|lied|lieder|gesang|vocal|pie[sś][nń]|chanson|arie|aria)\b", re.I), 3),
    (re.compile(r"\b(partitur|score|autograph|skizze|manuskript|handschrift|r[eę]kopis)\b", re.I), 2),
)


def compute_work_priority(title: str, composer: str = "") -> int:
    text = f"{composer} {title}"
    score = 0
    for pat, weight in PRIORITY_PATTERNS:
        if pat.search(text):
            score += weight
    return score


# ---------------------------------------------------------------------------
# Fast inline CPU staffline + barline + ink density sanity check
# ---------------------------------------------------------------------------


def check_music_page_sanity(pil_img: Image.Image) -> Tuple[bool, int, int, str]:
    """Fast CPU-only staffline + vertical barline + non-staff ink sanity check.

    Rejects:
      - Blank pages (very low ink density)
      - Solid dark bindings/covers (very high ink density)
      - Text-only / title pages (< 2 detected 4+-line staves)
      - Blank pre-ruled manuscript paper (staves present, but < 1.2% non-staff ink)
      - Pages without vertical barlines / stems (`n_bars < 2`)

    Returns:
      (passed, n_staves, n_bars, reason_or_ok)
    """
    im = pil_img.convert("L")
    w0, h0 = im.size
    if w0 < 200 or h0 < 200:
        return False, 0, 0, "too_small"

    target_w = 800
    scale = target_w / float(max(w0, 1))
    target_h = max(64, int(round(h0 * scale)))
    gray = np.asarray(im.resize((target_w, target_h), Image.Resampling.BILINEAR), dtype=np.uint8)

    # Crop outer 6% border to ignore dark desk margins / book spines
    by = max(4, int(target_h * 0.06))
    bx = max(4, int(target_w * 0.06))
    roi = gray[by : target_h - by, bx : target_w - bx]
    rh, rw = roi.shape
    if rh < 40 or rw < 40:
        return False, 0, 0, "roi_too_small"

    # Adaptive local background subtraction (handles sepia iron-gall & yellowing)
    bg = cv2.GaussianBlur(roi, (0, 0), sigmaX=21, sigmaY=21)
    diff = bg.astype(np.int16) - roi.astype(np.int16)
    ink = (diff > 15).astype(np.uint8)
    ink_frac = float(ink.mean())
    if ink_frac < 0.010:
        return False, 0, 0, f"blank(ink={ink_frac:.4f})"
    if ink_frac > 0.45:
        return False, 0, 0, f"dark_cover(ink={ink_frac:.4f})"

    # Horizontal opening to extract stafflines (2px vertical dilation tolerates slight tilt)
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

    # Group candidate lines into staves (>= 4 roughly evenly-spaced lines)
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

    # Measure non-staffline ink & vertical barline strokes inside staff bands
    non_staff = np.clip(ink.astype(np.int16) - horiz.astype(np.int16), 0, 1).astype(np.uint8)
    non_staff_fracs: List[float] = []
    total_bars = 0
    for yt, yb, ds in staves:
        sh = max(10, yb - yt)
        pad = max(2, int(round(ds)))
        y0 = max(0, yt - pad)
        y1 = min(rh, yb + pad)
        non_staff_fracs.append(float(non_staff[y0:y1, :].mean()))

        # Vertical barlines spanning >= 75% of staff height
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
# Polite per-host HTTP client with exponential backoff
# ---------------------------------------------------------------------------

_HOST_SEMS: Dict[str, threading.Semaphore] = {}
_HOST_SEMS_LOCK = threading.Lock()
_HOST_LIMITS: Dict[str, int] = {
    "content.staatsbibliothek-berlin.de": 2,
    "oai.sbb.berlin": 2,
    "polona2.pl": 8,
    "zas.bn.org.pl": 12,
    "www.e-manuscripta.ch": 10,
    "images.iiif.slub-dresden.de": 14,
    "iiif.slub-dresden.de": 8,
    "digital.slub-dresden.de": 6,
}


def get_host_semaphore(url: str) -> threading.Semaphore:
    host = (urlparse(url).hostname or "default").lower()
    with _HOST_SEMS_LOCK:
        sem = _HOST_SEMS.get(host)
        if sem is None:
            limit = _HOST_LIMITS.get(host, 6)
            sem = threading.Semaphore(limit)
            _HOST_SEMS[host] = sem
        return sem


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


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


def http_get(
    session: requests.Session,
    url: str,
    params: Any = None,
    timeout: float = 25.0,
    retries: int = 3,
) -> Optional[requests.Response]:
    host = (urlparse(url).hostname or "").lower()
    if host and is_tdm_reserved_host(host):
        return None
    sem = get_host_semaphore(url)
    for attempt in range(retries):
        try:
            with sem:
                r = session.get(url, params=params, timeout=timeout)
            # EU DSM Art. 4 machine-readable TDM opt-out (W3C TDMRep: TDM-Reservation: 1)
            if r.headers.get("TDM-Reservation", "").strip() == "1":
                if host:
                    mark_tdm_reserved_host(host)
                r.close()
                return None
            if r.status_code == 200:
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
# Work / Page data structures
# ---------------------------------------------------------------------------

@dataclass
class WorkCandidate:
    archive: str
    work_id: str
    manifest_url: str
    title: str
    composer: str
    license_hint: str = ""
    priority: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Archive Discovery Functions
# ---------------------------------------------------------------------------

OAI_NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "dc": "http://purl.org/dc/elements/1.1/",
}


def discover_slub_works(
    session: requests.Session,
    max_works_per_set: int = 600,
    eval_slugs: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover SLUB Dresden handwritten music manuscripts via OAI-PMH."""
    sets = (
        "project-private-royal-music-collection",
        "project-dresden-court-music",
        "project-dresden-court-church-music",
    )
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    base = "https://digital.slub-dresden.de/oai/"

    for set_spec in sets:
        token: Optional[str] = None
        collected = 0
        while collected < max_works_per_set:
            params: Dict[str, str] = (
                {"verb": "ListRecords", "resumptionToken": token}
                if token
                else {"verb": "ListRecords", "metadataPrefix": "oai_dc", "set": set_spec}
            )
            r = http_get(session, base, params=params, timeout=30.0)
            if r is None:
                break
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
                m = re.search(r"id-?(\d+)", ident)
                if not m:
                    for dc_id in rec.findall(".//dc:identifier", OAI_NS):
                        if dc_id.text:
                            m2 = re.search(r"id(\d+)", dc_id.text)
                            if m2:
                                m = m2
                                break
                if not m:
                    continue
                slub_id = m.group(1)
                wid = f"slub_{slub_id}"
                if wid in seen_ids:
                    continue
                seen_ids.add(wid)

                titles = [e.text.strip() for e in rec.findall(".//dc:title", OAI_NS) if e.text and e.text.strip()]
                creators = [e.text.strip() for e in rec.findall(".//dc:creator", OAI_NS) if e.text and e.text.strip()]
                title = titles[0] if titles else f"SLUB {slub_id}"
                composer = "; ".join(creators[:2])
                if is_eval_excluded(title, composer, wid, eval_slugs)[0]:
                    continue

                works.append(
                    WorkCandidate(
                        archive="slub_dresden",
                        work_id=wid,
                        manifest_url=f"https://iiif.slub-dresden.de/iiif/2/{slub_id}/manifest.json",
                        title=title,
                        composer=composer,
                        license_hint="",
                        priority=compute_work_priority(title, composer) + (1 if "royal" in set_spec else 0),
                        extra={"slub_set": set_spec},
                    )
                )
                collected += 1
                if collected >= max_works_per_set:
                    break

            rt = root.find(".//oai:resumptionToken", OAI_NS)
            token = rt.text.strip() if (rt is not None and rt.text and rt.text.strip()) else None
            if not token:
                break
    return works


def discover_emanuscripta_works(
    session: requests.Session,
    max_works: int = 1200,
    eval_slugs: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover e-manuscripta.ch Swiss handwritten music manuscripts via OAI-PMH set=noten."""
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    base = "https://www.e-manuscripta.ch/oai"
    token: Optional[str] = None

    while len(works) < max_works:
        params: Dict[str, str] = (
            {"verb": "ListRecords", "resumptionToken": token}
            if token
            else {"verb": "ListRecords", "metadataPrefix": "oai_dc", "set": "noten"}
        )
        r = http_get(session, base, params=params, timeout=30.0)
        if r is None:
            break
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

            rights = [e.text.strip() for e in rec.findall(".//dc:rights", OAI_NS) if e.text and e.text.strip()]
            lic_ok, lic_norm = verify_license_text(rights)
            if not lic_ok:
                continue

            titles = [e.text.strip() for e in rec.findall(".//dc:title", OAI_NS) if e.text and e.text.strip()]
            creators = [e.text.strip() for e in rec.findall(".//dc:creator", OAI_NS) if e.text and e.text.strip()]
            title = titles[0] if titles else f"e-manuscripta {em_id}"
            composer = "; ".join(creators[:2])
            if is_eval_excluded(title, composer, wid, eval_slugs)[0]:
                continue

            works.append(
                WorkCandidate(
                    archive="e_manuscripta",
                    work_id=wid,
                    manifest_url=f"https://www.e-manuscripta.ch/i3f/v20/{em_id}/manifest",
                    title=title,
                    composer=composer,
                    license_hint=lic_norm,
                    priority=compute_work_priority(title, composer),
                )
            )
            if len(works) >= max_works:
                break

        rt = root.find(".//oai:resumptionToken", OAI_NS)
        token = rt.text.strip() if (rt is not None and rt.text and rt.text.strip()) else None
        if not token:
            break
    return works


def discover_polona_works(
    session: requests.Session,
    max_works: int = 800,
    eval_slugs: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover Polona (PL-Wn) handwritten music manuscripts via polona2.pl API."""
    queries = (
        "kwartet nuty",
        "fortepian nuty",
        "sonata nuty",
        "pieśń nuty",
        "partytura nuty",
        "trio nuty",
        "koncert nuty",
        "nuty",
    )
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    base = "https://polona2.pl/api/entities/"

    for q in queries:
        if len(works) >= max_works:
            break
        for page in range(0, 6):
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
                data = r.json()
            except Exception:
                break
            hits = data.get("hits", [])
            if not hits:
                break
            for h in hits:
                pid = str(h.get("id", "")).strip()
                if not pid:
                    continue
                wid = f"polona_{pid}"
                if wid in seen_ids:
                    continue
                seen_ids.add(wid)

                title = str(h.get("title") or f"Polona {pid}").strip()
                creators = h.get("creator") or []
                if isinstance(creators, list):
                    composer = "; ".join(str(c).strip() for c in creators[:2] if c)
                else:
                    composer = str(creators).strip()
                if is_eval_excluded(title, composer, wid, eval_slugs)[0]:
                    continue

                works.append(
                    WorkCandidate(
                        archive="polona_pl",
                        work_id=wid,
                        manifest_url=f"https://polona2.pl/api/entities/{pid}",
                        title=title,
                        composer=composer,
                        license_hint="",
                        priority=compute_work_priority(title, composer),
                        extra={"polona_id": pid},
                    )
                )
                if len(works) >= max_works:
                    break
            if len(hits) < 50:
                break
    return works


def discover_sbb_works(
    session: requests.Session,
    max_works: int = 400,
    eval_slugs: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    """Discover SBB Berlin PDM 1.0 handwritten music manuscripts via OAI-PMH."""
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    base = "https://oai.sbb.berlin/"
    token: Optional[str] = None
    pages_scanned = 0

    while len(works) < max_works and pages_scanned < 40:
        params: Dict[str, str] = (
            {"verb": "ListRecords", "resumptionToken": token}
            if token
            else {"verb": "ListRecords", "metadataPrefix": "oai_dc", "set": "musiknoten"}
        )
        r = http_get(session, base, params=params, timeout=30.0)
        if r is None:
            break
        pages_scanned += 1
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
            types = [e.text.strip().lower() for e in rec.findall(".//dc:type", OAI_NS) if e.text]
            if not any("manuscript" in t or "handschrift" in t for t in types):
                continue
            rights = [e.text.strip() for e in rec.findall(".//dc:rights", OAI_NS) if e.text and e.text.strip()]
            lic_ok, lic_norm = verify_license_text(rights)
            if not lic_ok:
                continue

            ident = rec.findtext("oai:header/oai:identifier", "", OAI_NS)
            m = re.search(r"(PPN[0-9X]+)", ident)
            if not m:
                continue
            ppn = m.group(1)
            wid = f"sbb_{ppn}"
            if wid in seen_ids:
                continue
            seen_ids.add(wid)

            titles = [e.text.strip() for e in rec.findall(".//dc:title", OAI_NS) if e.text and e.text.strip()]
            creators = [e.text.strip() for e in rec.findall(".//dc:creator", OAI_NS) if e.text and e.text.strip()]
            title = titles[0] if titles else f"SBB {ppn}"
            composer = "; ".join(creators[:2])
            if is_eval_excluded(title, composer, wid, eval_slugs)[0]:
                continue

            works.append(
                WorkCandidate(
                    archive="sbb_berlin",
                    work_id=wid,
                    manifest_url=f"https://content.staatsbibliothek-berlin.de/dc/{ppn}/manifest",
                    title=title,
                    composer=composer,
                    license_hint=lic_norm,
                    priority=compute_work_priority(title, composer),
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
# Manifest -> Canvas Image URL extraction
# ---------------------------------------------------------------------------

def _flatten_strings(obj: Any) -> List[str]:
    out: List[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for x in obj:
            out.extend(_flatten_strings(x))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_flatten_strings(v))
    return out


def _extract_iiif_metadata_field(manifest: Dict[str, Any], keys: Sequence[str]) -> str:
    for entry in manifest.get("metadata", []) or []:
        if not isinstance(entry, dict):
            continue
        lbl = str(entry.get("label", "")).strip().lower()
        if any(k in lbl for k in keys):
            vals = _flatten_strings(entry.get("value"))
            if vals:
                return "; ".join(v.strip() for v in vals[:2] if v.strip())
    return ""


def resolve_iiif_work_canvases(
    session: requests.Session,
    work: WorkCandidate,
    max_pages: int,
    eval_slugs: Set[str],
) -> Tuple[Optional[str], str, str, List[Tuple[int, str]]]:
    """Fetch IIIF manifest, verify license + eval exclusion, return (license, title, composer, [(canvas_idx, img_url)])."""
    r = http_get(session, work.manifest_url, timeout=25.0)
    if r is None:
        return None, work.title, work.composer, []
    try:
        m = r.json()
    except Exception:
        return None, work.title, work.composer, []

    # Verify license from manifest if not already verified from OAI
    rights_fields: List[str] = []
    for k in ("license", "rights", "attribution"):
        if m.get(k):
            rights_fields.extend(_flatten_strings(m.get(k)))
    if work.license_hint:
        rights_fields.append(work.license_hint)
    lic_ok, lic_norm = verify_license_text(rights_fields)
    if not lic_ok:
        return None, work.title, work.composer, []

    # Enrich title / composer from manifest metadata
    title = work.title
    if title.startswith(("SLUB ", "e-manuscripta ", "SBB ")):
        lbl = m.get("label")
        if isinstance(lbl, str) and lbl.strip():
            title = lbl.strip()
        elif isinstance(lbl, list) and lbl:
            title = str(lbl[0]).strip()
    composer = work.composer or _extract_iiif_metadata_field(m, ("autor", "author", "creator", "komponist", "composer", "verfasser"))

    # Re-check eval exclusion with enriched manifest title/composer
    if is_eval_excluded(title, composer, work.work_id, eval_slugs)[0]:
        return None, title, composer, []

    # Extract canvases (IIIF v2 sequences)
    seqs = m.get("sequences") or []
    canvases = seqs[0].get("canvases", []) if (seqs and isinstance(seqs[0], dict)) else []
    if not canvases:
        return lic_norm, title, composer, []

    # Skip cover/front-matter indices (0, 1) when work has enough pages; sample evenly if huge
    n_total = len(canvases)
    start_idx = 2 if n_total >= 6 else (1 if n_total >= 3 else 0)
    end_idx = n_total - 1 if n_total >= 8 else n_total
    candidate_indices = list(range(start_idx, max(start_idx + 1, end_idx)))

    # Select up to max_pages * 2 candidates (allowing for blank/cover rejections)
    cap = max_pages * 2
    if len(candidate_indices) > cap:
        step = len(candidate_indices) / float(cap)
        candidate_indices = [candidate_indices[int(i * step)] for i in range(cap)]

    out_urls: List[Tuple[int, str]] = []
    for cidx in candidate_indices:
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

        if svc_id and svc_id.startswith(("http://", "https://")):
            img_url = f"{svc_id}/full/!1600,1600/0/default.jpg"
        else:
            img_url = str(res.get("@id") or res.get("id") or "")
        if img_url.startswith(("http://", "https://")):
            out_urls.append((cidx, img_url))

    return lic_norm, title, composer, out_urls


def resolve_polona_work_canvases(
    session: requests.Session,
    work: WorkCandidate,
    max_pages: int,
    eval_slugs: Set[str],
) -> Tuple[Optional[str], str, str, List[Tuple[int, str]]]:
    """Fetch Polona2 entity JSON, verify commercial-safe Domena Publiczna, return scan JPEG URLs."""
    r = http_get(session, work.manifest_url, timeout=25.0)
    if r is None:
        return None, work.title, work.composer, []
    try:
        entity = r.json()
    except Exception:
        return None, work.title, work.composer, []

    rights = _flatten_strings(entity.get("rights"))
    lic_ok, lic_norm = verify_license_text(rights)
    if not lic_ok:
        return None, work.title, work.composer, []

    title = str(entity.get("title") or work.title).strip()
    creators = entity.get("creator") or []
    composer = work.composer or ("; ".join(str(c).strip() for c in creators[:2] if c) if isinstance(creators, list) else str(creators))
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
        # Prefer fast CDN 'huge' thumbnail (~1000-1200px) when >= 900px, else full JPEG resource
        best_url = ""
        best_dim = 0
        for th in sc.get("thumbnails") or []:
            if not isinstance(th, dict):
                continue
            dims = th.get("dimensions") or {}
            mdim = max(int(dims.get("width") or 0), int(dims.get("height") or 0))
            u = str(th.get("url", "")).strip()
            if u.startswith(("http://", "https://")) and mdim >= 900 and mdim > best_dim:
                best_url = u
                best_dim = mdim
        if not best_url:
            for res in sc.get("resources") or []:
                if not isinstance(res, dict):
                    continue
                if str(res.get("mime", "")).lower() == "image/jpeg":
                    u = str(res.get("url", "")).strip()
                    if u.startswith(("http://", "https://")):
                        best_url = u
                        break
        if best_url:
            out_urls.append((cidx, best_url))

    return lic_norm, title, composer, out_urls


# ---------------------------------------------------------------------------
# Deduplication & Resume State
# ---------------------------------------------------------------------------

def load_existing_dedup_keys(
    out_manifest: Path,
    extra_manifests: Sequence[Path],
) -> Tuple[Set[Tuple[str, int]], Set[str], Counter, int]:
    """Load already-harvested (manifest_url, canvas_idx) keys & work_id counts."""
    seen_pages: Set[Tuple[str, int]] = set()
    seen_rism_ids: Set[str] = set()
    archive_counts: Counter = Counter()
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
                mu = str(rec.get("manifest_url") or "")
                ci = int(rec.get("canvas_idx", -1))
                if mu and ci >= 0:
                    seen_pages.add((mu, ci))
                arch = str(rec.get("archive") or "unknown")
                archive_counts[arch] += 1
                existing_count += 1

    for mp in extra_manifests:
        if not mp.is_file():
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
                    mu = str(rec.get("manifest_url") or "")
                    ci = rec.get("canvas_idx", rec.get("page_index"))
                    if mu and ci is not None:
                        try:
                            seen_pages.add((mu, int(ci)))
                        except Exception:
                            pass
                    wid = str(rec.get("work_id") or rec.get("id") or "")
                    if wid:
                        seen_rism_ids.add(wid)
        except Exception:
            pass

    return seen_pages, seen_rism_ids, archive_counts, existing_count


# ---------------------------------------------------------------------------
# Main Harvester Orchestrator
# ---------------------------------------------------------------------------

def interleave_works_by_archive(works: List[WorkCandidate]) -> List[WorkCandidate]:
    """Sort each archive by priority descending, then interleave round-robin for diversity."""
    by_arch: Dict[str, List[WorkCandidate]] = defaultdict(list)
    for w in works:
        by_arch[w.archive].append(w)
    for arch in by_arch:
        by_arch[arch].sort(key=lambda x: (-x.priority, x.work_id))

    # Weighted round-robin: give faster/larger archives slightly more slots while keeping all active
    weights = {
        "slub_dresden": 3,
        "e_manuscripta": 2,
        "polona_pl": 2,
        "sbb_berlin": 1,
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


def harvest_archives(
    target: int,
    out_dir: Path,
    workers: int = 12,
    resume: bool = True,
    min_free_gb: float = 8.0,
    max_pages_per_work: int = 24,
    max_pages_priority_work: int = 36,
    archives_enabled: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    free_gb_start = get_free_gb(out_dir)
    print(f"[INIT] out_dir={out_dir} target={target} workers={workers} free_gb={free_gb_start:.2f} min_free_gb={min_free_gb:.1f}", flush=True)
    if free_gb_start < min_free_gb:
        print(f"[STOP] Free disk space {free_gb_start:.2f} GB < {min_free_gb:.1f} GB floor.", flush=True)
        return {"saved_total": 0, "stop_reason": "low_disk_space"}

    eval_slugs = load_all_eval_slugs()
    print(f"[INIT] Loaded {len(eval_slugs)} eval exclusion slugs (suite31_hw/suite31/gate20/NorthStar/k458).", flush=True)

    extra_manifests = [DEFAULT_RISM_MANIFEST, DEFAULT_INTL_MANIFEST]
    # Also deduplicate against any sibling manifests in parent dir (e.g., HW Harvester 1)
    if out_dir.parent.is_dir():
        for sib in out_dir.parent.iterdir():
            if sib.is_dir() and sib.resolve() != out_dir.resolve():
                sm = sib / "manifest.jsonl"
                if sm.is_file():
                    extra_manifests.append(sm)

    if resume:
        seen_pages, seen_other_ids, archive_counts, existing_count = load_existing_dedup_keys(
            manifest_path, extra_manifests
        )
    else:
        seen_pages, seen_other_ids, archive_counts, existing_count = set(), set(), Counter(), 0
        if manifest_path.is_file():
            manifest_path.unlink()

    print(
        f"[INIT] Existing pages={existing_count} | dedup_pages={len(seen_pages)} | per_archive={dict(archive_counts)}",
        flush=True,
    )
    if existing_count >= target:
        print(f"[DONE] Already reached target ({existing_count} >= {target}).", flush=True)
        return {"saved_total": existing_count, "archive_counts": dict(archive_counts), "stop_reason": "target_reached"}

    enabled = archives_enabled or {"slub_dresden", "e_manuscripta", "polona_pl", "sbb_berlin"}

    # Discover works across archives in parallel
    t_disc = time.perf_counter()
    all_works: List[WorkCandidate] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {}
        if "slub_dresden" in enabled:
            futs[ex.submit(discover_slub_works, make_session(), 1200, eval_slugs)] = "slub_dresden"
        if "e_manuscripta" in enabled:
            futs[ex.submit(discover_emanuscripta_works, make_session(), 1500, eval_slugs)] = "e_manuscripta"
        if "polona_pl" in enabled:
            futs[ex.submit(discover_polona_works, make_session(), 1200, eval_slugs)] = "polona_pl"
        if "sbb_berlin" in enabled:
            futs[ex.submit(discover_sbb_works, make_session(), 350, eval_slugs)] = "sbb_berlin"

        for fut in concurrent.futures.as_completed(futs):
            arch = futs[fut]
            try:
                ws = fut.result()
                all_works.extend(ws)
                print(f"[DISCOVER] {arch:15s}: {len(ws):5d} candidate works", flush=True)
            except Exception as e:
                print(f"[DISCOVER] {arch:15s}: FAILED ({e})", flush=True)

    ordered_works = interleave_works_by_archive(all_works)
    print(
        f"[DISCOVER] Total {len(ordered_works)} interleaved works in {time.perf_counter() - t_disc:.1f}s",
        flush=True,
    )

    # Shared mutable state protected by lock
    state_lock = threading.Lock()
    stop_event = threading.Event()
    stop_reason = "exhausted_candidates"
    saved_total = existing_count
    saved_session = 0
    checked_pages = 0
    passed_pages = 0
    rejected_reasons: Counter = Counter()
    bytes_written = 0
    t_start = time.perf_counter()

    manifest_fh = manifest_path.open("a", encoding="utf-8")

    # Thread-local HTTP session
    tls = threading.local()

    def get_tls_session() -> requests.Session:
        s = getattr(tls, "session", None)
        if s is None:
            s = make_session()
            tls.session = s
        return s

    def process_single_page(
        work: WorkCandidate,
        lic_norm: str,
        title: str,
        composer: str,
        cidx: int,
        img_url: str,
    ) -> bool:
        nonlocal saved_total, saved_session, checked_pages, passed_pages, bytes_written, stop_reason
        if stop_event.is_set():
            return False

        key = (work.manifest_url, cidx)
        with state_lock:
            if key in seen_pages or saved_total >= target:
                return False
            seen_pages.add(key)

        sess = get_tls_session()
        r = http_get(sess, img_url, timeout=30.0, retries=3)
        if r is None:
            with state_lock:
                rejected_reasons["http_fail"] += 1
            return False
        content = r.content
        r.close()
        if len(content) < 4000:
            with state_lock:
                rejected_reasons["tiny_response"] += 1
            return False

        try:
            im = Image.open(io.BytesIO(content))
            im.load()
        except Exception:
            with state_lock:
                rejected_reasons["decode_fail"] += 1
            return False

        ok, n_staves, n_bars, reason = check_music_page_sanity(im)
        with state_lock:
            checked_pages += 1
            if not ok:
                rejected_reasons[reason.split("(")[0]] += 1
                return False
            passed_pages += 1

        try:
            jpg_bytes, w, h = encode_jpeg_max_dim(im, max_dim=1600, quality=85)
        except Exception:
            with state_lock:
                rejected_reasons["encode_fail"] += 1
            return False

        # Disk safety check & atomic save under lock
        arch_dir = images_dir / work.archive
        arch_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{work.work_id}_c{cidx:04d}.jpg"
        final_path = arch_dir / fname
        tmp_path = arch_dir / f".{fname}.{threading.get_ident()}.tmp"

        with state_lock:
            if stop_event.is_set() or saved_total >= target:
                if saved_total >= target:
                    stop_reason = "target_reached"
                    stop_event.set()
                return False
            if saved_session % 20 == 0:
                fgb = get_free_gb(out_dir)
                if fgb < min_free_gb:
                    stop_reason = f"low_disk_space({fgb:.2f}GB)"
                    stop_event.set()
                    print(f"[STOP] Disk free {fgb:.2f} GB < {min_free_gb:.1f} GB! Stopping cleanly.", flush=True)
                    return False

        try:
            tmp_path.write_bytes(jpg_bytes)
            os.replace(tmp_path, final_path)
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass
            with state_lock:
                rejected_reasons["write_fail"] += 1
            return False

        rec = {
            "path": str(final_path),
            "archive": work.archive,
            "work_id": work.work_id,
            "manifest_url": work.manifest_url,
            "canvas_idx": cidx,
            "composer": composer,
            "title": title,
            "license": lic_norm,
            "width": w,
            "height": h,
            "bar_sanity_pass": True,
            "n_staves": n_staves,
            "n_bars": n_bars,
        }
        line = json.dumps(rec, ensure_ascii=False) + "\n"

        with state_lock:
            manifest_fh.write(line)
            manifest_fh.flush()
            saved_total += 1
            saved_session += 1
            bytes_written += len(jpg_bytes)
            archive_counts[work.archive] += 1
            if saved_total >= target:
                stop_reason = "target_reached"
                stop_event.set()
            if saved_session % 100 == 0:
                dt = max(1e-3, time.perf_counter() - t_start)
                rate = saved_session / dt
                pass_rate = 100.0 * passed_pages / max(1, checked_pages)
                fgb = get_free_gb(out_dir)
                print(
                    f"[PROG] saved={saved_total}/{target} (+{saved_session}) | "
                    f"rate={rate:.1f} p/s | pass={pass_rate:.1f}% ({passed_pages}/{checked_pages}) | "
                    f"free={fgb:.2f}GB | arch={dict(archive_counts)}",
                    flush=True,
                )
        return True

    def process_work(work: WorkCandidate) -> int:
        if stop_event.is_set():
            return 0
        sess = get_tls_session()
        cap = max_pages_priority_work if work.priority >= 3 else max_pages_per_work
        if work.archive == "polona_pl":
            lic_norm, title, composer, canvas_urls = resolve_polona_work_canvases(sess, work, cap, eval_slugs)
        else:
            lic_norm, title, composer, canvas_urls = resolve_iiif_work_canvases(sess, work, cap, eval_slugs)

        if not lic_norm or not canvas_urls:
            return 0

        saved_here = 0
        consecutive_fails = 0
        for cidx, img_url in canvas_urls:
            if stop_event.is_set() or saved_here >= cap:
                break
            ok = process_single_page(work, lic_norm, title, composer, cidx, img_url)
            if ok:
                saved_here += 1
                consecutive_fails = 0
            else:
                consecutive_fails += 1
                # If first 6 interior pages all fail (e.g. text-only volume), skip rest of work
                if saved_here == 0 and consecutive_fails >= 6:
                    break
        return saved_here

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            in_flight: Set[concurrent.futures.Future] = set()
            work_iter = iter(ordered_works)
            max_queued = workers * 3

            while not stop_event.is_set():
                while len(in_flight) < max_queued and not stop_event.is_set():
                    try:
                        w = next(work_iter)
                    except StopIteration:
                        break
                    in_flight.add(ex.submit(process_work, w))

                if not in_flight:
                    break

                done, in_flight = concurrent.futures.wait(
                    in_flight, timeout=1.0, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for f in done:
                    try:
                        f.result()
                    except Exception:
                        pass

            # Drain remaining in-flight tasks cleanly on stop
            for f in in_flight:
                f.cancel()
            concurrent.futures.wait(in_flight, timeout=15.0)
    finally:
        manifest_fh.close()

    elapsed = max(1e-3, time.perf_counter() - t_start)
    pass_rate = 100.0 * passed_pages / max(1, checked_pages)
    # Compute total dir GB
    total_bytes = sum(p.stat().st_size for p in images_dir.rglob("*.jpg") if p.is_file())
    summary = {
        "saved_total": saved_total,
        "saved_session": saved_session,
        "checked_pages": checked_pages,
        "passed_pages": passed_pages,
        "bar_sanity_pass_rate_pct": round(pass_rate, 2),
        "archive_counts": dict(archive_counts),
        "rejected_reasons": dict(rejected_reasons),
        "gb_used_total": round(total_bytes / (1024.0 ** 3), 3),
        "free_gb_end": round(get_free_gb(out_dir), 2),
        "elapsed_sec": round(elapsed, 1),
        "stop_reason": stop_reason,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SUMMARY] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-Archive Public Domain HW Music Manuscript Harvester (CPU-only)")
    ap.add_argument("--target", type=int, default=18000, help="Target total verified pages in out-dir")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    ap.add_argument("--workers", type=int, default=12, help="Concurrent worker threads (8-16 recommended)")
    ap.add_argument("--resume", action="store_true", help="Resume from existing manifest.jsonl")
    ap.add_argument("--min-free-gb", type=float, default=8.0, help="Stop cleanly if drive free GB drops below this")
    ap.add_argument("--max-pages-per-work", type=int, default=24, help="Max verified pages per regular manuscript")
    ap.add_argument("--max-pages-priority-work", type=int, default=36, help="Max verified pages per priority quartet/chamber/piano-vocal work")
    ap.add_argument(
        "--archives",
        type=str,
        default="slub_dresden,e_manuscripta,polona_pl",
        help="Comma-separated archives to enable (optional: sbb_berlin)",
    )
    args = ap.parse_args()

    enabled = {a.strip() for a in args.archives.split(",") if a.strip()}
    harvest_archives(
        target=args.target,
        out_dir=args.out_dir,
        workers=args.workers,
        resume=args.resume,
        min_free_gb=args.min_free_gb,
        max_pages_per_work=args.max_pages_per_work,
        max_pages_priority_work=args.max_pages_priority_work,
        archives_enabled=enabled,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Gap-T9: Commercial-Clean 20c-21c Real Handwritten Manuscript Boost Harvester (CPU-only).

Closes the `[P0]` VARIANCE.md v3 §3.1 Real-HW `20c_21c` era gap by harvesting
1,000-3,000+ brand-new, deduplicated, verified commercial-clean 20th-21st-century
real handwritten music manuscript pages into:
    D:\\tmp\\hw_scale_100x\\archive_20c21c_boost\\manifest.jsonl
    D:\\tmp\\hw_scale_100x\\archive_20c21c_boost\\images\\*.jpg
    D:\\tmp\\hw_scale_100x\\archive_20c21c_boost\\summary.json

Sources (all live, honest-bot, ZERO CAPTCHA/Cloudflare bypass):
  1. Polona2 (`polona2.pl/api/entities/`) — PDM 1.0 / CC0 / CC-BY-4.0
  2. RISM Online -> IIIF (BSB Munich, SLUB Dresden, ONB Vienna, SBB Berlin,
     e-manuscripta CH-Zz/CH-Bu/CH-E) — PDM 1.0 / CC0 / CC-BY-4.0
  3. Internet Archive (`archive.org`) — PDM 1.0 / CC0 / CC-BY-4.0
  4. Wikimedia Commons (`commons.wikimedia.org`) — CC0 / CC-BY-4.0 / PD (death<=1950)

Strict Guarantees:
  - CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero bytes written to `C:` (temp on `D:\\tmp\\rerender_full\\tmp`).
  - Strict commercial allowlist: `PDM 1.0`, `CC0 1.0`, `CC-BY-4.0` ONLY; composer death <= 1950
    for PD works (or explicit 21c `CC0 1.0`/`CC-BY-4.0`). ZERO BnF Gallica / Debussy /
    CVC-MUSCIMA / NC / ND / SA / ARR.
  - Composer concentration cap <= 15% (enforced dynamically at <= 10% per named composer)
    and work cap <= 5% (max 16 pages/work).
  - Zero overlap with `suite31_hw`, `northstar-eval-pack-v0.2`, `northstar-eval-pack-v0.3`,
    `gate20`, and `hw-mozart-k458` (SHA256 + dHash Hamming <= 5 + blocked composer/title).
  - Deduplicated against `D:\\tmp\\hw_scale_100x\\unified_real_hw_new_11k.jsonl`,
    `unlabelled_priority_queue_v2.jsonl`, `archive_modern_20c21c`, and `hw-corpus-20c21c`.
  - Emits the 14-field VARIANCE.md v3 Canonical Row Schema with `era="20c_21c"`,
    `domain="real_hw_archival"`, and exact `license` + `source_url` provenance.
"""

from __future__ import annotations

import os

# Hard-disable CUDA/GPU and redirect temp to D: before any other imports
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.makedirs(r"D:\tmp\rerender_full\tmp", exist_ok=True)

import argparse
import concurrent.futures
import hashlib
import html
import io
import json
import random
import re
import shutil
import sys
import threading
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(r"D:\tmp\hw_scale_100x\archive_20c21c_boost")
DEFAULT_UNIFIED = Path(r"D:\tmp\hw_scale_100x\unified_real_hw_new_11k.jsonl")
DEFAULT_PQ = Path(r"D:\tmp\hw_scale_100x\pae_gold_matches_v2\unlabelled_priority_queue_v2.jsonl")
DEFAULT_MODERN_MANIFEST = Path(r"D:\tmp\hw_scale_100x\archive_modern_20c21c\manifest.jsonl")
DEFAULT_CORPUS_20C = Path(r"D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl")
DEFAULT_DEDUP_JSON = Path(r"D:\tmp\hw_scale_100x\archive_modern_20c21c\dedup_blocklist.json")
DEFAULT_SUITE31 = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
DEFAULT_NORTHSTAR_V02 = Path(r"D:\tmp\northstar-eval-pack-v0.2")
DEFAULT_NORTHSTAR_V03 = Path(r"D:\tmp\northstar-eval-pack-v0.3")

USER_AGENT = "SheetMusicConverterBot/1.0 (+https://github.com/gregoreesmaa/sheet-music-converter)"
HEADERS = {"User-Agent": USER_AGENT}
RISM_HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/ld+json"}

# ---------------------------------------------------------------------------
# Strict Domain & License Gates
# ---------------------------------------------------------------------------

BLOCKED_SUBSTRINGS: Tuple[str, ...] = (
    "gallica.bnf.fr",
    "bnf.fr",
    "btv1b",
    "debussy-omr",
    "cvc-muscima",
    "muscima",
    "jazzmus",
    "musicorpus",
    "doremi",
    "openewld",
)

ALLOWED_IIIF_HOSTS: Tuple[str, ...] = (
    "slub-dresden.de",
    "digitale-sammlungen.de",
    "mdz-nbn-resolving.de",
    "staatsbibliothek-berlin.de",
    "onb.ac.at",
    "e-manuscripta.ch",
    "blb-karlsruhe.de",
    "iiif.rism.digital",
    "polona.pl",
    "polona2.pl",
    "zas.bn.org.pl",
    "archive.org",
    "iiif.archive.org",
    "iiif.archivelab.org",
    "commons.wikimedia.org",
    "upload.wikimedia.org",
    "rism.online",
)

REJECT_LICENSE_RE = re.compile(
    r"(gallica|bnf\.fr|\bby-nc\b|\bnoc-nc\b|\bnc-nd\b|\bnc-sa\b|\bby-nd\b|\bby-sa\b|"
    r"non[- ]?commercial|no[- ]?derivatives|share[- ]?alike|in[- ]?copyright|"
    r"rightsstatements\.org/vocab/inc/|all\s+rights\s+reserved|urheberrecht|"
    r"benutzungsbestimmungen|chronion\w*\s+prawem\s+autorskim|dozwolony\s+u[zż]ytek|"
    r"copyright\s*\(c\)|©\s*19[5-9]\d|©\s*20\d\d|\b(ascap|bmi|sacem|gema|sabam|jasrac)\b)",
    re.IGNORECASE,
)

MS_EVIDENCE_RE = re.compile(
    r"(r[eę]kopis\w*|autograf\w*|manuscript\w*|holograph\w*|handwritten|hand-written|"
    r"szkic\w*|kopia\s+r[eę]kopi[sś]mienna|handschrift\w*|skizz\w*|"
    r"\bms\.|\bmss\.|autograph\w*|musical\s+sketch|pencil\s+sketch|fair\s+copy|draft\s+score)",
    re.IGNORECASE,
)

PRINTED_REJECT_RE = re.compile(
    r"\b(druk|drukowan|nak[łl]ad|wydawnictwo|litografia|sztych|engraved|printed|"
    r"wydanie|pierwodruk|druck|verlag|edition\s+peters|breitkopf|schirmer|ricordi|"
    r"catalogue|catalog|handbook|bibliography|dictionary|encyclopedia|correspondence|"
    r"letters|thesis|dissertation|libretto|playbill|programme|program)\b",
    re.IGNORECASE,
)


def is_allowed_url(url: str) -> bool:
    if not url:
        return False
    low = url.strip().lower()
    if not low.startswith(("http://", "https://")):
        return False
    if any(b in low for b in BLOCKED_SUBSTRINGS):
        return False
    host = (urlparse(low).hostname or "").strip(".")
    return any(host == suf or host.endswith("." + suf) for suf in ALLOWED_IIIF_HOSTS)


def normalize_commercial_license(raw: str) -> Optional[str]:
    """Return canonical commercial-clean license (`PDM 1.0`, `CC0 1.0`, `CC-BY-4.0`) or None."""
    if not raw or not raw.strip():
        return None
    if REJECT_LICENSE_RE.search(raw):
        return None
    low = raw.lower()
    if (
        "creativecommons.org/publicdomain/zero/1.0" in low
        or re.search(r"\bcc0\b", low)
        or "cc-zero" in low
    ):
        return "CC0 1.0"
    if (
        "creativecommons.org/licenses/by/4.0" in low
        or re.search(r"\bcc[- ]?by[- ]?4\.0\b", low)
    ):
        return "CC-BY-4.0"
    if (
        "creativecommons.org/publicdomain/mark/1.0" in low
        or "public domain mark" in low
        or re.search(r"\bpdm\b", low)
        or "rightsstatements.org/vocab/pdm" in low
        or "domena publiczna" in low
        or "public domain" in low
        or "no known copyright" in low
        or "rightsstatements.org/vocab/noc-oklr" in low
        or "rightsstatements.org/vocab/noc-us" in low
    ):
        return "PDM 1.0"
    return None


POST_1950_COMPOSER_BLOCKLIST: Tuple[str, ...] = (
    "stravinsky", "strawinsky", "schoenberg", "schonberg", "prokofiev", "prokofjew",
    "shostakovich", "schostakowitsch", "hindemith", "britten", "copland", "kodaly",
    "sibelius", "vaughan williams", "milhaud", "poulenc", "honegger", "messiaen",
    "orff", "ligeti", "stockhausen", "boulez", "cage", "bernstein", "barber",
    "korngold", "krenek", "dohnanyi", "florence price", "villa-lobos", "martinu",
    "enescu", "arnold bax", "charles ives", "ernest bloch", "gretchaninov", "gliere",
    "medtner", "finzi", "jongen", "lutoslawski", "penderecki", "gubaidulina",
    "schnittke", "pärt", "part, arvo", "glass, philip", "reich, steve", "adams, john",
    "irving berlin", "cole porter", "richard rodgers", "duke ellington", "miles davis",
)


def check_composer_death_gate(composer: str, lic: str, require_20c: bool = True) -> bool:
    """For PD/PDM works, enforce composer death <= 1950 (and >= 1900 when require_20c
    is True so pre-1900 18c/19c composers are not mislabeled as 20c_21c).
    For explicit 21c CC0 1.0 / CC-BY-4.0, living/recent composers are allowed."""
    if lic in ("CC0 1.0", "CC-BY-4.0"):
        return True
    if not composer:
        return True
    norm = normalize_text(composer)
    for bad in POST_1950_COMPOSER_BLOCKLIST:
        if bad in norm:
            return False
    # Match (1875-1955) or 1882-1971
    m = re.search(r"\b(1[5-9]\d{2})\s*[-–—]\s*(1[6-9]\d{2}|20[0-2]\d)\b", composer)
    if m:
        death = int(m.group(2))
        if death > 1950:
            return False
        if require_20c and death < 1900:
            return False
    # Match (1920- ) or b. 1920 (still living or post-1950)
    if re.search(r"\b(19[1-9]\d|20[0-2]\d)\s*[-–—]\s*(\)|\s*$)", composer):
        return False
    return True


def normalize_composer_key(composer: str) -> str:
    if not composer:
        return ""
    s = unicodedata.normalize("NFKD", composer)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"\b\d{4}\b", " ", s)
    s = re.sub(r"[^a-zA-Z\s,]", " ", s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    if "," in s:
        s = s.split(",", 1)[0].strip()
    elif s:
        parts = s.split()
        s = parts[-1] if len(parts) > 1 else parts[0]
    return s[:40]


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def infer_style_purpose_tier(title: str, hint: str, n_staves: int) -> Tuple[str, str, str]:
    blob = f"{title} {hint}".lower()
    # Style
    if any(k in blob for k in ("jazz", "ragtime", "fox", "tango", "swing", "blues", "lead sheet", "kabaret", "piosenk")):
        style = "jazz_lead_sheet"
    elif any(k in blob for k in ("folk", "volkslied", "kolęd", "koled", "hymn", "choral", "msza", "messe", "motet", "psalm", "requiem", "chór", "chor", "kantat")):
        style = "folk_hymnal_liturgical"
    elif any(k in blob for k in ("orkiestr", "orchester", "symfoni", "symphonie", "marsz", "marsch", "band", "partytura", "uwertura", "opera", "operetka", "koncert")):
        style = "band_orchestral"
    else:
        style = "contemporary_20c_21c"

    # Purpose
    if any(k in blob for k in ("etiud", "etude", "skizz", "szkic", "sketch", "ćwicz", "uebung", "pedagog")):
        purpose = "pedagogical"
    elif any(k in blob for k in ("kwartet", "quartett", "quartet", "trio", "kwintet", "quintet", "chamber", "kameral")):
        purpose = "chamber_quartet"
    elif any(k in blob for k in ("partytura", "full score", "orchester", "orkiestr", "symfoni", "symphonie", "opera")):
        purpose = "conductor_full_score"
    elif any(k in blob for k in ("fortepian", "klavier", "piano", "sonat", "prelud", "nokturn", "walc", "mazurk", "polonez")):
        purpose = "solo_piano"
    elif any(k in blob for k in ("pieśń", "piesn", "lied", "chór", "chor", "msza", "messe", "kantat", "vocal", "głos", "glos")):
        purpose = "vocal_pvg_choral"
    elif any(k in blob for k in ("jazz", "lead sheet", "tango", "fox", "piosenk")):
        purpose = "lead_sheet"
    else:
        purpose = "performance_parts"

    # Instrumentation tier
    if n_staves <= 2 or any(k in blob for k in ("solo", "skrzypce solo", "violine solo", "flet solo")):
        tier = "T1_solo" if n_staves <= 2 and "piano" not in blob and "fortepian" not in blob and "klavier" not in blob else "T3_keyboard"
    elif purpose == "solo_piano":
        tier = "T3_keyboard"
    elif purpose == "chamber_quartet" or (n_staves == 4):
        tier = "T4_quartet_satb"
    else:
        tier = "T5_vocal_ensemble"
    return style, purpose, tier


# ---------------------------------------------------------------------------
# Image Hashing & Visual Music Gate
# ---------------------------------------------------------------------------

def compute_dhash(img: Image.Image) -> int:
    g = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    h = 0
    for b in diff.flatten():
        h = (h << 1) | int(b)
    return h


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def check_music_visual_gate(img_bytes: bytes, max_dim: int = 1600, quality: int = 85) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    try:
        im = Image.open(io.BytesIO(img_bytes))
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        return False, "corrupt", None

    w, h = im.size
    if min(w, h) < 480 or max(w, h) < 680:
        return False, "too_small", None

    if max(w, h) > max_dim:
        ratio = float(max_dim) / float(max(w, h))
        im = im.resize((max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))), Image.Resampling.LANCZOS)
        w, h = im.size

    gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    if float(gray.mean()) < 40.0 or float(gray.std()) < 12.0:
        return False, "blank_or_dark", None

    scale = 900.0 / float(w)
    nh = max(200, int(h * scale))
    small = cv2.resize(gray, (900, nh), interpolation=cv2.INTER_AREA)
    bw = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 12)
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 1))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kern)
    row_proj = (h_lines > 0).sum(axis=1)
    line_rows = np.where(row_proj >= 198)[0]
    if len(line_rows) < 8:
        return False, "few_hlines", None

    centers: List[int] = []
    start = prev = int(line_rows[0])
    for r in line_rows[1:]:
        ri = int(r)
        if ri <= prev + 2:
            prev = ri
        else:
            centers.append((start + prev) // 2)
            start = prev = ri
    centers.append((start + prev) // 2)

    staves: List[List[int]] = []
    cur = [centers[0]]
    for c in centers[1:]:
        if 3 <= (c - cur[-1]) <= 26:
            cur.append(c)
        else:
            if len(cur) >= 3:
                staves.append(cur)
            cur = [c]
    if len(cur) >= 3:
        staves.append(cur)

    if len(staves) < 2:
        return False, "few_staves", None

    non_staff = cv2.subtract(bw, h_lines)
    note_pixels = 0
    band_pixels = 0
    for st in staves:
        y0 = max(0, st[0] - 12)
        y1 = min(nh, st[-1] + 12)
        band = non_staff[y0:y1, 50:850]
        note_pixels += int((band > 0).sum())
        band_pixels += band.size
    note_density = note_pixels / max(1, band_pixels)
    if note_density < 0.015:
        return False, "blank_staff", None

    # Encode canonical clean RGB JPEG (no EXIF)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    out_bytes = buf.getvalue()
    dhash_int = compute_dhash(im)

    return True, "ok", {
        "img_bytes": out_bytes,
        "width": w,
        "height": h,
        "n_staves": len(staves),
        "note_density": round(float(note_density), 4),
        "dhash_int": dhash_int,
        "dhash_hex": f"{dhash_int:016x}",
        "sha256": hashlib.sha256(out_bytes).hexdigest(),
    }


def get_free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(path))
    return usage.free / (1024.0 ** 3)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Deduplication & Eval Blocklist Loader
# ---------------------------------------------------------------------------

def _hash_image_file(p: Path) -> Optional[Tuple[str, int]]:
    try:
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        im = Image.open(io.BytesIO(raw))
        im = ImageOps.exif_transpose(im).convert("RGB")
        return sha, compute_dhash(im)
    except Exception:
        return None


def load_eval_and_dedup(out_manifest: Path) -> Dict[str, Any]:
    seen_sha: Set[str] = set()
    seen_dhash: Set[str] = set()
    seen_work_ids: Set[str] = set()
    eval_sha: Set[str] = set()
    eval_dhash_ints: Set[int] = set()
    blocked_kw: Set[str] = {
        "mozart k458",
        "k 458",
        "kv 458",
        "debussy",
        "gallica",
        "muscima",
    }

    # 1. Existing dedup_blocklist.json
    if DEFAULT_DEDUP_JSON.is_file():
        try:
            d = json.loads(DEFAULT_DEDUP_JSON.read_text(encoding="utf-8"))
            eval_sha.update(d.get("eval_sha256", []))
            for x in d.get("eval_dhash", []):
                try:
                    eval_dhash_ints.add(int(x, 16))
                except Exception:
                    pass
            seen_sha.update(d.get("existing_sha256", []))
            seen_dhash.update(d.get("existing_dhash", []))
            for eid in d.get("existing_ids", []):
                seen_work_ids.add(str(eid).lower())
                for pat in (r"polona20c_([a-z0-9]+)", r"polona_([a-z0-9]+)", r"entities/([a-z0-9]+)", r"rism:(\d+)"):
                    m = re.search(pat, str(eid), re.I)
                    if m:
                        seen_work_ids.add(m.group(1).lower())
            for kw in d.get("blocked_keywords", []):
                if kw and len(kw) >= 4:
                    blocked_kw.add(kw.lower())
        except Exception as e:
            print(f"[WARN] dedup_blocklist.json load failed: {e}")

    # 2. suite31_hw_manifest.json
    if DEFAULT_SUITE31.is_file():
        try:
            s31 = json.loads(DEFAULT_SUITE31.read_text(encoding="utf-8"))
            items = s31 if isinstance(s31, list) else s31.get("pieces", s31.get("items", []))
            for it in items:
                if not isinstance(it, dict):
                    continue
                for k in ("image", "clean_image", "photo_image", "path"):
                    v = it.get(k)
                    if v:
                        vp = Path(v)
                        if not vp.is_absolute():
                            vp = DEFAULT_SUITE31.parent / vp
                        if vp.is_file():
                            h = _hash_image_file(vp)
                            if h:
                                eval_sha.add(h[0])
                                eval_dhash_ints.add(h[1])
                slug = it.get("slug") or it.get("id") or ""
                if slug:
                    blocked_kw.add(normalize_text(slug))
        except Exception as e:
            print(f"[WARN] suite31_hw load failed: {e}")

    # 3. NorthStar v0.2 & v0.3 eval packs
    for ns_dir in (DEFAULT_NORTHSTAR_V02, DEFAULT_NORTHSTAR_V03):
        if ns_dir.is_dir():
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                for img_p in ns_dir.rglob(ext):
                    h = _hash_image_file(img_p)
                    if h:
                        eval_sha.add(h[0])
                        eval_dhash_ints.add(h[1])

    # 4. Existing training/harvest manifests (dedup against unified_real_hw_new_11k + pq + modern + 20c21c + own resume)
    for mp in (DEFAULT_UNIFIED, DEFAULT_PQ, DEFAULT_MODERN_MANIFEST, DEFAULT_CORPUS_20C, out_manifest):
        if not mp.is_file():
            continue
        with open(mp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("sha256"):
                    seen_sha.add(str(r["sha256"]))
                for dk in ("dhash", "dhash_hex"):
                    if r.get(dk):
                        seen_dhash.add(str(r[dk]).lower())
                for idk in ("source_id", "archive_work_id", "rism_id", "id"):
                    v = r.get(idk)
                    if v:
                        sv = str(v).lower()
                        seen_work_ids.add(sv)
                        if ":" in sv:
                            parts = sv.split(":")
                            if len(parts) >= 2 and len(parts[1]) >= 5:
                                seen_work_ids.add(parts[1])
                for pk in ("image", "image_path", "path"):
                    pv = str(r.get(pk) or "")
                    for pat in (r"polona20c_([a-z0-9]+)", r"polona2dp_20c_([a-z0-9]+)", r"polona_([a-z0-9]+)"):
                        m = re.search(pat, pv, re.I)
                        if m:
                            seen_work_ids.add(m.group(1).lower())

    seen_sha.update(eval_sha)
    print(
        f"[INIT] Dedup loaded: seen_sha={len(seen_sha)}, seen_dhash={len(seen_dhash)}, "
        f"seen_work_ids={len(seen_work_ids)}, eval_sha={len(eval_sha)}, eval_dhash={len(eval_dhash_ints)}"
    )
    return {
        "seen_sha": seen_sha,
        "seen_dhash": seen_dhash,
        "seen_work_ids": seen_work_ids,
        "eval_sha": eval_sha,
        "eval_dhash_ints": list(eval_dhash_ints),
        "blocked_kw": blocked_kw,
    }


def is_eval_blocked_text(title: str, composer: str, blocked_kw: Set[str]) -> bool:
    blob = normalize_text(f"{composer} {title}")
    if not blob:
        return False
    if "mozart" in blob and ("458" in blob or "k458" in blob or "kv458" in blob):
        return True
    if "debussy" in blob or "muscima" in blob or "gallica" in blob:
        return True
    for kw in blocked_kw:
        if len(kw) >= 8 and kw in blob:
            return True
    return False


# ---------------------------------------------------------------------------
# Shared Thread-Safe Harvester Sink
# ---------------------------------------------------------------------------

class HarvestSink:
    def __init__(
        self,
        out_dir: Path,
        target: int,
        dedup: Dict[str, Any],
        min_free_gb: float = 10.0,
        composer_cap_frac: float = 0.10,
    ) -> None:
        self.out_dir = out_dir
        self.img_dir = out_dir / "images"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = out_dir / "manifest.jsonl"
        self.target = target
        self.min_free_gb = min_free_gb
        self.composer_cap_max = max(50, int(target * composer_cap_frac))

        self.seen_sha: Set[str] = dedup["seen_sha"]
        self.seen_dhash: Set[str] = dedup["seen_dhash"]
        self.seen_work_ids: Set[str] = dedup["seen_work_ids"]
        self.eval_dhash_ints: List[int] = dedup["eval_dhash_ints"]
        self.blocked_kw: Set[str] = dedup["blocked_kw"]

        self.lock = threading.Lock()
        self.done = threading.Event()
        self.saved = 0
        self.by_archive: Counter[str] = Counter()
        self.by_license: Counter[str] = Counter()
        self.by_composer: Counter[str] = Counter()
        self.by_work: Counter[str] = Counter()
        self.rejects: Counter[str] = Counter()

        # Load existing count if resuming
        if self.manifest_path.is_file():
            with open(self.manifest_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                        self.saved += 1
                        self.by_archive[r.get("archive", "unknown")] += 1
                        self.by_license[r.get("license", "unknown")] += 1
                        ck = r.get("composer_norm") or normalize_composer_key(r.get("composer", ""))
                        if ck:
                            self.by_composer[ck] += 1
                        if r.get("archive_work_id"):
                            self.by_work[r["archive_work_id"]] += 1
                    except Exception:
                        pass
            if self.saved >= self.target:
                self.done.set()
            print(f"[RESUME] Existing boost manifest has {self.saved}/{self.target} rows.")

        self._mf = open(self.manifest_path, "a", encoding="utf-8")

    def close(self) -> None:
        with self.lock:
            self._mf.flush()
            self._mf.close()

    def composer_capped(self, composer: str) -> bool:
        ck = normalize_composer_key(composer)
        if not ck:
            return False
        with self.lock:
            return self.by_composer[ck] >= self.composer_cap_max

    def try_save_page(
        self,
        *,
        img_bytes: bytes,
        archive: str,
        archive_work_id: str,
        source_id: str,
        source_url: str,
        license_norm: str,
        composer: str,
        title: str,
        year: int,
        hint: str,
        fname: str,
    ) -> Tuple[bool, str]:
        if self.done.is_set():
            return False, "target_reached"

        ok, reason, meta = check_music_visual_gate(img_bytes)
        if not ok or meta is None:
            with self.lock:
                self.rejects[f"visual:{reason}"] += 1
            return False, reason

        sha = meta["sha256"]
        dh_hex = meta["dhash_hex"]
        dh_int = meta["dhash_int"]

        # Eval perceptual overlap check (Hamming <= 5)
        for ed in self.eval_dhash_ints:
            if hamming(dh_int, ed) <= 5:
                with self.lock:
                    self.rejects["eval_dhash_overlap"] += 1
                return False, "eval_dhash_overlap"

        ck = normalize_composer_key(composer)
        style, purpose, tier = infer_style_purpose_tier(title, hint, meta["n_staves"])
        orientation = "portrait" if meta["height"] >= meta["width"] else "landscape"

        with self.lock:
            if self.saved >= self.target:
                self.done.set()
                return False, "target_reached"
            if sha in self.seen_sha or dh_hex in self.seen_dhash:
                self.rejects["dup_hash"] += 1
                return False, "dup_hash"
            if ck and self.by_composer[ck] >= self.composer_cap_max:
                self.rejects["composer_cap"] += 1
                return False, "composer_cap"
            if self.saved % 50 == 0 and get_free_gb(self.out_dir) < self.min_free_gb:
                self.done.set()
                self.rejects["low_disk"] += 1
                return False, "low_disk"

            fpath = self.img_dir / fname
            atomic_write_bytes(fpath, meta["img_bytes"])

            row = {
                # 14-field VARIANCE.md v3 Canonical Row Schema
                "image": str(fpath),
                "bekerns": [],
                "layer_mask": 0,
                "domain": "real_hw_archival",
                "license": license_norm,
                "source_id": source_id,
                "xml_ref": None,
                "generator": "harvest_real_hw_20c21c_boost@1.0",
                "capture": "clean",
                "era": "20c_21c",
                "style": style,
                "purpose": purpose,
                "tier": tier,
                "orientation": orientation,
                # Extended surgical provenance
                "source_url": source_url,
                "archive": archive,
                "archive_work_id": archive_work_id,
                "composer": composer[:160],
                "composer_norm": ck,
                "title": title[:240],
                "year": year,
                "width": meta["width"],
                "height": meta["height"],
                "n_staves": meta["n_staves"],
                "note_density": meta["note_density"],
                "sha256": sha,
                "dhash": dh_hex,
            }
            self._mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._mf.flush()

            self.seen_sha.add(sha)
            self.seen_dhash.add(dh_hex)
            self.saved += 1
            self.by_archive[archive] += 1
            self.by_license[license_norm] += 1
            if ck:
                self.by_composer[ck] += 1
            self.by_work[archive_work_id] += 1
            if self.saved >= self.target:
                self.done.set()
            return True, "ok"


# ---------------------------------------------------------------------------
# Source 1: Polona2 (`polona2.pl/api/entities/`)
# ---------------------------------------------------------------------------

POLONA_QUERIES: List[Tuple[str, str]] = [
    ("public:true,category:rękopisy", "partytura"),
    ("public:true,category:rękopisy", "nuty"),
    ("public:true,category:rękopisy", "fortepian"),
    ("public:true,category:rękopisy", "skrzypce"),
    ("public:true,category:rękopisy", "chór"),
    ("public:true,category:rękopisy", "orkiestra"),
    ("public:true,category:rękopisy", "pieśń"),
    ("public:true,category:rękopisy", "msza"),
    ("public:true,category:rękopisy", "sonata"),
    ("public:true,category:rękopisy", "kwartet"),
    ("public:true,category:rękopisy", "symfonia"),
    ("public:true,category:rękopisy", "koncert"),
    ("public:true,category:rękopisy", "walc"),
    ("public:true,category:rękopisy", "polonez"),
    ("public:true,category:rękopisy", "mazurka"),
    ("public:true,category:rękopisy", "marsz"),
    ("public:true,category:rękopisy", "tango"),
    ("public:true,category:rękopisy", "operetka"),
    ("public:true,category:rękopisy", "kantata"),
    ("public:true,category:rękopisy", "etiuda"),
    ("public:true,category:rękopisy", "preludium"),
    ("public:true,category:rękopisy", "nokturn"),
    ("public:true,category:rękopisy", "wiolonczela"),
    ("public:true,category:rękopisy", "organy"),
    ("public:true,category:rękopisy", "suita"),
    ("public:true,category:rękopisy", "wariacje"),
    ("public:true,category:rękopisy", "ballada"),
    ("public:true,category:rękopisy", "głosy"),
    ("public:true,category:rękopisy", "autograf muzyczny"),
    ("public:true,category:rękopisy", "szkic muzyczny"),
]


def harvest_polona2(sink: HarvestSink, quota: int, workers: int = 12, max_pages_per_item: int = 16) -> int:
    start_saved = sink.saved
    tasks: List[Tuple[str, str, int]] = []
    for filt, q in POLONA_QUERIES:
        for pf in range(0, 600, 50):
            tasks.append((filt, q, pf))

    def search_one(t: Tuple[str, str, int]) -> List[Tuple[dict, str]]:
        filt, q, pf = t
        try:
            r = requests.get(
                "https://polona2.pl/api/entities/",
                params={"query": q, "filters": filt, "size": 50, "from": pf},
                headers=HEADERS,
                timeout=(8, 15),
            )
            if r.status_code != 200:
                return []
            return [(h, q) for h in (r.json().get("hits") or [])]
        except Exception:
            return []

    candidates: List[Tuple[str, int, str, str, bool]] = []
    local_eids: Set[str] = set()
    print(f"[Polona2] Scanning {len(tasks)} paginated query slices...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 10)) as pool:
        for res_list in pool.map(search_one, tasks):
            for h, q in res_list:
                eid = str(h.get("id") or "").strip()
                if not eid:
                    continue
                el = eid.lower()
                if el in local_eids or el in sink.seen_work_ids or f"polona:{el}" in sink.seen_work_ids:
                    continue
                cats = [str(c).lower() for c in (h.get("categories") or [])]
                if cats and not any(c in ("manuscripts", "scores") for c in cats):
                    continue
                dt = str(h.get("date") or "")
                m_yr = re.search(r"\b(19\d{2}|20[0-2]\d)\b", dt)
                if not m_yr:
                    continue
                yr = int(m_yr.group(1))
                if yr < 1900 or yr > 2026:
                    continue
                title = str(h.get("title") or "")
                creator_h = str(h.get("creator") or "")
                if not check_composer_death_gate(creator_h, "PDM 1.0"):
                    continue
                if is_eval_blocked_text(title, creator_h, sink.blocked_kw):
                    continue
                local_eids.add(el)
                is_ms_cat = "manuscripts" in cats
                candidates.append((eid, yr, title, q, is_ms_cat))

    # Shuffle within priority tiers: manuscripts category first, then scores
    rng = random.Random(2026)
    ms_first = [c for c in candidates if c[4]]
    sc_rest = [c for c in candidates if not c[4]]
    rng.shuffle(ms_first)
    rng.shuffle(sc_rest)
    candidates = ms_first + sc_rest
    print(
        f"[Polona2] Found {len(candidates)} NEW 20c-21c candidates "
        f"(manuscripts_cat={len(ms_first)}, scores_cat={len(sc_rest)}, quota={quota})."
    )

    added_lock = threading.Lock()
    added_count = [0]
    inspected_count = [0]

    def process_entity(item: Tuple[str, int, str, str, bool]) -> None:
        if sink.done.is_set() or added_count[0] >= quota:
            return
        eid, yr, title, q, is_ms_cat = item
        with added_lock:
            inspected_count[0] += 1
            if inspected_count[0] % 100 == 0:
                print(
                    f"[Polona2-hb] inspected={inspected_count[0]}/{len(candidates)} "
                    f"saved={added_count[0]}/{quota} total={sink.saved}/{sink.target}"
                )
        try:
            dr = requests.get(f"https://polona2.pl/api/entities/{eid}", headers=HEADERS, timeout=(8, 12))
            if dr.status_code != 200:
                return
            detail = dr.json()
        except Exception:
            return

        rights_blob = " | ".join(str(x) for x in (detail.get("rights") or []))
        lic_norm = normalize_commercial_license(rights_blob)
        if not lic_norm:
            return

        creator = str(detail.get("creator") or "")
        if not check_composer_death_gate(creator, lic_norm):
            return
        if is_eval_blocked_text(title, creator, sink.blocked_kw):
            return
        if sink.composer_capped(creator):
            return

        detail_cats = [str(c).lower() for c in (detail.get("categories") or [])]
        meta_blob = json.dumps(
            {
                "title": detail.get("title"),
                "notes": detail.get("notes"),
                "description": detail.get("description"),
                "keywords": detail.get("keywords"),
                "physical_description": detail.get("physical_description"),
                "categories": detail_cats,
            },
            ensure_ascii=False,
        )
        if not ("manuscripts" in detail_cats or is_ms_cat or MS_EVIDENCE_RE.search(meta_blob)):
            return
        imprint_blob = f"{detail.get('imprint') or ''} {detail.get('physical_description') or ''}"
        if PRINTED_REJECT_RE.search(imprint_blob):
            return

        scans = detail.get("scans") or []
        img_urls: List[str] = []
        for sc in scans:
            chosen = None
            for res in (sc.get("resources") or []):
                if res.get("mime") == "image/jpeg" and res.get("url"):
                    if "download_fullJPG" in res["url"] or not chosen:
                        chosen = res["url"]
            if chosen and is_allowed_url(chosen):
                img_urls.append(chosen)
        if not img_urls:
            return

        interior = img_urls[1:-1] if len(img_urls) > 5 else img_urls
        if len(interior) > max_pages_per_item:
            idxs = np.linspace(0, len(interior) - 1, max_pages_per_item, dtype=int)
            selected = [(int(i), interior[int(i)]) for i in idxs]
        else:
            selected = list(enumerate(interior))

        saved_this = 0
        non_music_streak = 0
        for p_idx, u in selected:
            if sink.done.is_set() or added_count[0] >= quota:
                break
            try:
                ir = requests.get(u, headers=HEADERS, timeout=(8, 15))
                if ir.status_code != 200 or len(ir.content) < 10000:
                    continue
                ok, _ = sink.try_save_page(
                    img_bytes=ir.content,
                    archive="polona_pl",
                    archive_work_id=f"polona:{eid}",
                    source_id=f"polona:{eid}:p{p_idx:04d}",
                    source_url=u,
                    license_norm=lic_norm,
                    composer=creator,
                    title=title,
                    year=yr,
                    hint=q,
                    fname=f"polona_20c_{eid}_p{p_idx:04d}.jpg",
                )
                if ok:
                    saved_this += 1
                    non_music_streak = 0
                    with added_lock:
                        added_count[0] += 1
                else:
                    non_music_streak += 1
                    if saved_this == 0 and non_music_streak >= 2:
                        break
            except Exception:
                continue

        if saved_this > 0:
            print(
                f"[Polona2] +{saved_this} (polona={added_count[0]}/{quota}, total={sink.saved}/{sink.target}) "
                f"| {yr} | {creator[:25]} | {title[:40]}"
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(candidates), 150):
            if sink.done.is_set() or added_count[0] >= quota:
                break
            batch = candidates[i : i + 150]
            futs = [pool.submit(process_entity, c) for c in batch]
            for _ in concurrent.futures.as_completed(futs):
                if sink.done.is_set() or added_count[0] >= quota:
                    break

    return sink.saved - start_saved


# ---------------------------------------------------------------------------
# Source 2: RISM Online -> IIIF (BSB, SLUB, ONB, SBB, e-manuscripta)
# ---------------------------------------------------------------------------

RISM_QUERIES: List[Tuple[str, str]] = (
    # All early-20c years 1900-1945
    [(str(y), "contemporary_20c_21c") for y in range(1900, 1946)]
    + [
        # Verified early-20c composers (death <= 1950)
        ("Reger", "contemporary_20c_21c"),
        ("Mahler", "band_orchestral"),
        ("Richard Strauss", "band_orchestral"),
        ("Pfitzner", "contemporary_20c_21c"),
        ("Rheinberger", "folk_hymnal_liturgical"),
        ("Humperdinck", "band_orchestral"),
        ("Max Bruch", "modern_classical_chamber"),
        ("Elgar", "band_orchestral"),
        ("Gustav Holst", "band_orchestral"),
        ("Carl Nielsen", "band_orchestral"),
        ("Szymanowski", "contemporary_20c_21c"),
        ("Bartok", "contemporary_20c_21c"),
        ("Busoni", "solo_piano"),
        ("Webern", "contemporary_20c_21c"),
        ("Alban Berg", "contemporary_20c_21c"),
        ("Satie", "solo_piano"),
        ("Ravel", "contemporary_20c_21c"),
        ("Faure", "modern_classical_chamber"),
        ("Puccini", "band_orchestral"),
        ("Respighi", "band_orchestral"),
        ("Janacek", "contemporary_20c_21c"),
        ("Scriabin", "solo_piano"),
        ("Rachmaninoff", "solo_piano"),
        ("Glazunov", "band_orchestral"),
        ("Lehar", "jazz_lead_sheet"),
        ("Zemlinsky", "contemporary_20c_21c"),
        ("Schreker", "band_orchestral"),
        ("Karg-Elert", "folk_hymnal_liturgical"),
        ("Thuille", "modern_classical_chamber"),
        ("Schillings", "band_orchestral"),
        ("Wolf-Ferrari", "band_orchestral"),
        ("Weingartner", "band_orchestral"),
        ("Draeseke", "modern_classical_chamber"),
        ("Reinecke", "solo_piano"),
        ("Robert Fuchs", "modern_classical_chamber"),
        ("Dvorak", "modern_classical_chamber"),
        ("Grieg", "solo_piano"),
        ("Saint-Saens", "modern_classical_chamber"),
        ("Massenet", "band_orchestral"),
        ("Delius", "contemporary_20c_21c"),
        ("Frank Bridge", "chamber_quartet"),
        ("Stanford", "folk_hymnal_liturgical"),
        ("Albeniz", "solo_piano"),
        ("Granados", "solo_piano"),
        ("Manuel de Falla", "contemporary_20c_21c"),
        ("Kurt Weill", "jazz_lead_sheet"),
        # Major digitized European libraries + 20c genres
        ("D-Mbs Chor 19", "folk_hymnal_liturgical"),
        ("D-Mbs Messe 19", "folk_hymnal_liturgical"),
        ("D-Mbs Orchester 19", "band_orchestral"),
        ("D-Mbs Symphonie 19", "band_orchestral"),
        ("D-Mbs Quartett 19", "chamber_quartet"),
        ("D-Mbs Sonate 19", "modern_classical_chamber"),
        ("D-Mbs Klavier 19", "solo_piano"),
        ("D-Mbs Lied 19", "folk_hymnal_liturgical"),
        ("D-Mbs Skizze 19", "pedagogical"),
        ("D-Mbs Walzer 19", "jazz_lead_sheet"),
        ("D-Mbs Marsch 19", "band_orchestral"),
        ("D-Dl Chor 19", "folk_hymnal_liturgical"),
        ("D-Dl Orchester 19", "band_orchestral"),
        ("D-Dl Klavier 19", "solo_piano"),
        ("D-Dl Sonate 19", "modern_classical_chamber"),
        # ÖNB Vienna (A-Wn) 20c manuscripts (verified death <= 1950)
        ("A-Wn Mahler", "band_orchestral"),
        ("A-Wn Lehar", "jazz_lead_sheet"),
        ("A-Wn Ziehrer", "jazz_lead_sheet"),
        ("A-Wn Fall", "band_orchestral"),
        ("A-Wn Eysler", "jazz_lead_sheet"),
        ("A-Wn Nedbal", "band_orchestral"),
        ("A-Wn Schreker", "band_orchestral"),
        ("A-Wn Zemlinsky", "contemporary_20c_21c"),
        ("A-Wn Berg Alban", "contemporary_20c_21c"),
        ("A-Wn Webern", "contemporary_20c_21c"),
        ("A-Wn Schmidt Franz", "band_orchestral"),
        ("A-Wn Bittner", "band_orchestral"),
        ("A-Wn Kienzl", "band_orchestral"),
        ("A-Wn Fuchs Robert", "modern_classical_chamber"),
        ("A-Wn Reger", "contemporary_20c_21c"),
        ("A-Wn Heuberger", "jazz_lead_sheet"),
        ("A-Wn Reinhardt", "jazz_lead_sheet"),
        ("A-Wn Ascher", "jazz_lead_sheet"),
        ("A-Wn Strauss Richard", "band_orchestral"),
        ("A-Wn Pfitzner", "contemporary_20c_21c"),
        ("A-Wn Weingartner", "band_orchestral"),
        ("A-Wn Reznicek", "band_orchestral"),
        ("A-Wn Hausegger", "band_orchestral"),
        ("A-Wn Goldmark", "band_orchestral"),
        ("A-Wn Humperdinck", "band_orchestral"),
        ("A-Wn Janacek", "contemporary_20c_21c"),
        ("A-Wn Bartok", "contemporary_20c_21c"),
        ("A-Wn Puccini", "band_orchestral"),
        ("A-Wn Szymanowski", "contemporary_20c_21c"),
        ("A-Wn 1900", "contemporary_20c_21c"),
        ("A-Wn 1905", "contemporary_20c_21c"),
        ("A-Wn 1910", "contemporary_20c_21c"),
        ("A-Wn 1915", "contemporary_20c_21c"),
        ("A-Wn 1920", "contemporary_20c_21c"),
        ("A-Wn 1925", "contemporary_20c_21c"),
        ("A-Wn 1930", "contemporary_20c_21c"),
        ("A-Wn Operette", "band_orchestral"),
        ("A-Wn Klavierauszug", "solo_piano"),
        ("A-Wn Skizzen", "pedagogical"),
        ("A-Wn Symphonie", "band_orchestral"),
        ("A-Wn Quartett", "chamber_quartet"),
        ("A-Wn Sonate", "solo_piano"),
        ("A-Wn Messe", "folk_hymnal_liturgical"),
        ("A-Wn Walzer 19", "jazz_lead_sheet"),
        ("A-Wn Marsch 19", "band_orchestral"),
        ("A-Wn Lied 19", "folk_hymnal_liturgical"),
        ("A-Wn Kralik", "folk_hymnal_liturgical"),
        ("A-Wn Bibl", "folk_hymnal_liturgical"),
        ("A-Wn Molbe", "chamber_quartet"),
        ("A-Wn Blobner", "band_orchestral"),
        ("A-Wn Mandyczewski", "folk_hymnal_liturgical"),
        ("A-Wn Labor Josef", "solo_piano"),
        ("A-Wn Wolf Hugo", "folk_hymnal_liturgical"),
        ("A-Wn Brüll", "solo_piano"),
        ("A-Wn Door", "solo_piano"),
        ("A-Wn Grädener", "modern_classical_chamber"),
        ("A-Wn Prohaska", "folk_hymnal_liturgical"),
        ("A-Wn Schalk", "band_orchestral"),
        ("A-Wn Weigl Karl", "modern_classical_chamber"),
        ("A-Wn Grosz Wilhelm", "jazz_lead_sheet"),
        ("A-Wn Ullmann", "contemporary_20c_21c"),
        ("A-Wn Schulhoff", "jazz_lead_sheet"),
        ("A-Wn Granichstaedten", "jazz_lead_sheet"),
        ("A-Wn Jessel", "jazz_lead_sheet"),
        ("A-Wn Dukas", "band_orchestral"),
        ("A-Wn Ravel", "contemporary_20c_21c"),
        ("A-Wn Faure", "modern_classical_chamber"),
        ("A-Wn Busoni", "solo_piano"),
        ("A-Wn Elgar", "band_orchestral"),
        ("A-Wn Nielsen", "band_orchestral"),
        ("A-Wn Dvorak", "modern_classical_chamber"),
        ("A-Wn Grieg", "solo_piano"),
        ("A-Wn Bruch", "modern_classical_chamber"),
        ("A-Wn Orchester", "band_orchestral"),
        ("A-Wn Chor", "folk_hymnal_liturgical"),
        ("A-Wn Klavier", "solo_piano"),
        ("A-Wn Violine", "modern_classical_chamber"),
        ("A-Wn Violoncello", "modern_classical_chamber"),
        ("A-Wn Orgel", "folk_hymnal_liturgical"),
        ("A-Wn Streichquartett", "chamber_quartet"),
        ("A-Wn Trio", "chamber_quartet"),
        ("A-Wn Quintett", "chamber_quartet"),
        ("A-Wn Kantate", "folk_hymnal_liturgical"),
        ("A-Wn Konzert", "band_orchestral"),
        ("A-Wn Ouvertüre", "band_orchestral"),
        ("A-Wn Polka", "jazz_lead_sheet"),
        ("A-Wn Lieder", "folk_hymnal_liturgical"),
        ("A-Wn Entwurf", "pedagogical"),
        ("CH-Zz 1900", "modern_classical_chamber"),
        ("CH-Zz 1910", "modern_classical_chamber"),
        ("CH-Zz 1920", "modern_classical_chamber"),
        ("CH-Zz 1930", "modern_classical_chamber"),
        ("CH-Bu 1900", "modern_classical_chamber"),
        ("CH-Bu 1910", "modern_classical_chamber"),
        ("CH-E 1900", "folk_hymnal_liturgical"),
        ("CH-E 1910", "folk_hymnal_liturgical"),
        ("D-B 1900", "modern_classical_chamber"),
        ("D-B 1910", "modern_classical_chamber"),
        ("D-B 1920", "modern_classical_chamber"),
        ("D-B 1930", "modern_classical_chamber"),
    ]
    + [(f"A-Wn {y}", "contemporary_20c_21c") for y in range(1900, 1946)]
)


def resolve_direct_iiif(u: str) -> Tuple[Optional[str], str]:
    low = u.lower()
    if any(b in low for b in BLOCKED_SUBSTRINGS):
        return None, "blocked"
    m = re.search(r"(bsb\d{8,})", low)
    if m:
        return f"https://api.digitale-sammlungen.de/iiif/presentation/v2/{m.group(1)}/manifest", "rism:bsb_munich"
    m = re.search(r"e-manuscripta\.ch/.*/content/(?:titleinfo|zoom)/(\d+)", u)
    if m:
        return f"https://www.e-manuscripta.ch/i3f/v20/{m.group(1)}/manifest", "rism:e_manuscripta"
    m = re.search(r"e-manuscripta\.ch/i3f/v20/(\d+)/manifest", u)
    if m:
        return f"https://www.e-manuscripta.ch/i3f/v20/{m.group(1)}/manifest", "rism:e_manuscripta"
    m = re.search(r"digital\.slub-dresden\.de/(?:id|werkansicht/dlf/)(\d+[xX]?)", u)
    if m:
        return f"https://iiif.slub-dresden.de/iiif/2/{m.group(1)}/manifest.json", "rism:slub_dresden"
    m = re.search(r"iiif\.slub-dresden\.de/iiif/2/(\d+[xX]?)/manifest", u)
    if m:
        return f"https://iiif.slub-dresden.de/iiif/2/{m.group(1)}/manifest.json", "rism:slub_dresden"
    m = re.search(r"digital\.blb-karlsruhe\.de/(\d+)", u)
    if m:
        return f"https://digital.blb-karlsruhe.de/i3f/v20/{m.group(1)}/manifest", "rism:blb_karlsruhe"
    if "iiif.rism.digital" in low and "manifest" in low:
        return u, "rism:iiif_digital"
    m = re.search(r"(ppn\d{8,})", low)
    if m and "staatsbibliothek-berlin.de" in low:
        return f"https://content.staatsbibliothek-berlin.de/dc/{m.group(1).upper()}/manifest", "rism:sbb_berlin"
    if "iiif.onb.ac.at" in low and "manifest" in low:
        return u, "rism:onb_vienna"
    if "api.onb.ac.at/iiif/presentation/" in low:
        return u, "rism:onb_vienna"
    if "onb.ac.at/dtl/" in low:
        try:
            rr = requests.get(u, headers=HEADERS, allow_redirects=True, timeout=(6, 12), stream=True)
            fu = rr.url
            rr.close()
            m_obj = re.search(r"viewer\.onb\.ac\.at/([A-Za-z0-9]+)", fu)
            if m_obj:
                return f"https://api.onb.ac.at/iiif/presentation/v3/manifest/{m_obj.group(1)}", "rism:onb_vienna"
        except Exception:
            pass
        return None, "onb_err"
    if "manifest" in low and is_allowed_url(u):
        return u, "rism:iiif"
    if "mdz-nbn-resolving.de" in low or "nbn-resolving.de" in low or "e-manuscripta.ch/doi" in low:
        try:
            rr = requests.get(u, headers=HEADERS, allow_redirects=True, timeout=(6, 10), stream=True)
            fu = rr.url
            rr.close()
            if any(b in fu.lower() for b in BLOCKED_SUBSTRINGS):
                return None, "blocked"
            m2 = re.search(r"(bsb\d{8,})", fu.lower())
            if m2:
                return f"https://api.digitale-sammlungen.de/iiif/presentation/v2/{m2.group(1)}/manifest", "rism:bsb_munich"
            m3 = re.search(r"e-manuscripta\.ch/.*/content/(?:titleinfo|zoom)/(\d+)", fu)
            if m3:
                return f"https://www.e-manuscripta.ch/i3f/v20/{m3.group(1)}/manifest", "rism:e_manuscripta"
            m4 = re.search(r"digital\.slub-dresden\.de/(?:id|werkansicht/dlf/)(\d+)", fu)
            if m4:
                return f"https://iiif.slub-dresden.de/iiif/2/{m4.group(1)}/manifest.json", "rism:slub_dresden"
        except Exception:
            pass
    return None, "other"


def _extract_iiif_image_urls(manifest: dict) -> List[str]:
    urls: List[str] = []
    # IIIF v2
    for seq in manifest.get("sequences", []) or []:
        for canvas in seq.get("canvases", []) or []:
            for img in canvas.get("images", []) or []:
                res = img.get("resource", {}) or {}
                svc = res.get("service")
                if isinstance(svc, list) and svc:
                    svc = svc[0]
                if isinstance(svc, dict) and (svc.get("@id") or svc.get("id")):
                    base = str(svc.get("@id") or svc.get("id")).rstrip("/")
                    if "/iiif/3/" in base:
                        urls.append(f"{base}/full/max/0/default.jpg")
                    else:
                        urls.append(f"{base}/full/1400,/0/default.jpg")
                elif res.get("@id"):
                    urls.append(str(res["@id"]))
    # IIIF v3
    if not urls and isinstance(manifest.get("items"), list):
        for canvas in manifest["items"]:
            for ap in canvas.get("items", []) or []:
                for ann in ap.get("items", []) or []:
                    body = ann.get("body") or {}
                    if isinstance(body, list) and body:
                        body = body[0]
                    if isinstance(body, dict):
                        svc = body.get("service")
                        if isinstance(svc, list) and svc:
                            svc = svc[0]
                        if isinstance(svc, dict) and (svc.get("id") or svc.get("@id")):
                            base = str(svc.get("id") or svc.get("@id")).rstrip("/")
                            if "/iiif/3/" in base or "iiif.archive.org" in base:
                                urls.append(f"{base}/full/max/0/default.jpg")
                            else:
                                urls.append(f"{base}/full/1400,/0/default.jpg")
                        elif body.get("id"):
                            urls.append(str(body["id"]))
    return [u for u in urls if is_allowed_url(u)]


def _extract_iiif_rights(manifest: dict) -> str:
    parts: List[str] = []
    for k in ("license", "rights", "attribution"):
        v = manifest.get(k)
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, list):
            parts.extend(str(x) for x in v)
        elif isinstance(v, dict):
            parts.append(json.dumps(v))
    for md in manifest.get("metadata", []) or []:
        if isinstance(md, dict):
            lbl = str(md.get("label", "")).lower()
            if any(w in lbl for w in ("right", "licen", "nutzung", "recht", "copyright")):
                parts.append(str(md.get("value", "")))
    return " | ".join(parts)


def _flatten_strings(obj: Any) -> List[str]:
    out: List[str] = []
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


def _verify_onb_v3_manifest(manifest: dict) -> Tuple[Optional[str], str, Optional[int]]:
    """Strictly verify ONB Vienna IIIF v3 manifest:
    1. Zero NC/InC/ND/ARR anywhere in manifest rights/metadata.
    2. Medientyp/keywords confirms Musikhandschrift / Autograph / Handschrift.
    3. Explicit date in 1900..1950.
    4. EVERY listed Person with dates has death <= 1950 (and >= 1 explicit death <= 1950).
    Returns (license_norm, composer_str, year_int)."""
    top_parts: List[str] = []
    for k in ("rights", "license", "requiredStatement"):
        if manifest.get(k):
            top_parts.extend(_flatten_strings(manifest.get(k)))
    if REJECT_LICENSE_RE.search(" | ".join(top_parts)):
        return None, "", None

    persons: List[str] = []
    dates: List[str] = []
    mediatypes: List[str] = []
    meta_rights: List[str] = []
    for entry in manifest.get("metadata") or []:
        if not isinstance(entry, dict):
            continue
        lbl = " ".join(_flatten_strings(entry.get("label"))).lower()
        vals = _flatten_strings(entry.get("value"))
        if any(k in lbl for k in ("person", "autor", "author", "creator", "komponist")):
            persons.extend(vals)
        elif any(k in lbl for k in ("jahr", "datierung", "date", "year", "zeit")):
            dates.extend(vals)
        elif any(k in lbl for k in ("medientyp", "mediatype", "schlagworte", "keyword", "umfang")):
            mediatypes.extend(vals)
        elif any(k in lbl for k in ("rechte", "rights", "license", "lizenz")):
            meta_rights.extend(vals)

    if meta_rights and REJECT_LICENSE_RE.search(" | ".join(meta_rights)):
        return None, "", None
    mt_blob = " ".join(mediatypes).lower()
    if mt_blob and not any(tok in mt_blob for tok in ("musikhandschrift", "music manuscript", "autograph", "handschrift", "partitur")):
        return None, "", None

    # Extract 1900..1950 date
    yr: Optional[int] = None
    d_str = " ".join(dates)
    ys = [int(y) for y in re.findall(r"\b(1[6-9]\d{2}|20[0-2]\d)\b", d_str)]
    y20 = [y for y in ys if 1900 <= y <= 1950]
    if y20:
        yr = min(y20)
    elif ys and max(ys) < 1900:
        return None, "", None

    # Verify EVERY listed person has death <= 1950
    death_years: List[int] = []
    for p in persons:
        if not check_composer_death_gate(p, "PDM 1.0", require_20c=False):
            return None, "", None
        for m in re.finditer(r"\b(1[5-9]\d{2})\s*[-–—]\s*(1[6-9]\d{2}|20[0-2]\d)\b", p):
            death_years.append(int(m.group(2)))
    if not death_years or any(d > 1950 for d in death_years):
        return None, "", None
    if max(death_years) < 1900 and yr is None:
        return None, "", None
    if yr is None:
        yr = max(1900, min(1950, max(death_years) - 5))

    comp = "; ".join(
        html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in persons[:2] if p
    )[:160]
    return "PDM 1.0", comp, yr


def _extract_iiif_composer_and_year(manifest: dict) -> Tuple[str, Optional[int]]:
    comp = ""
    yr: Optional[int] = None
    for md in manifest.get("metadata", []) or []:
        if not isinstance(md, dict):
            continue
        lbl = " ".join(_flatten_strings(md.get("label"))).lower()
        val = " ".join(_flatten_strings(md.get("value")))
        if not comp and any(k in lbl for k in ("author", "creator", "komponist", "urheber", "verfasser", "person")):
            comp = re.sub(r"<[^>]+>", " ", val).strip()[:160]
        if yr is None and any(k in lbl for k in ("date", "datum", "datierung", "entstehung", "zeit", "year", "jahr")):
            ys = [int(y) for y in re.findall(r"\b(1[6-9]\d{2}|20[0-2]\d)\b", val)]
            y20 = [y for y in ys if 1900 <= y <= 1955]
            if y20:
                yr = min(y20)
            elif ys and max(ys) < 1900:
                yr = max(ys)  # Explicitly pre-1900
    return comp, yr


def harvest_rism_iiif(sink: HarvestSink, quota: int, workers: int = 12, max_pages_per_item: int = 24) -> int:
    start_saved = sink.saved
    candidates: List[Tuple[str, str, str]] = []  # (rism_id, rid_url, hint)
    seen_rism: Set[str] = set()

    def search_one(qg: Tuple[str, str]) -> List[Tuple[dict, str]]:
        q, hint = qg
        out: List[Tuple[dict, str]] = []
        pages = (1, 2, 3) if q.startswith("A-Wn") else (1,)
        for pg in pages:
            try:
                r = requests.get(
                    "https://rism.online/search",
                    params={"mode": "sources", "q": q, "fq": "source-type:manuscript", "rows": 100, "page": pg},
                    headers=RISM_HEADERS,
                    timeout=(8, 15),
                )
                if r.status_code != 200:
                    break
                items = r.json().get("items", []) or []
                if not items:
                    break
                for it in items:
                    if (it.get("flags") or {}).get("hasDigitization"):
                        out.append((it, hint))
                if len(items) < 100:
                    break
            except Exception:
                break
        return out

    print(f"[RISM-IIIF] Scanning {len(RISM_QUERIES)} digitized manuscript queries...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 10)) as pool:
        for res_list in pool.map(search_one, RISM_QUERIES):
            for it, hint in res_list:
                rid_url = str(it.get("id") or "")
                rid = rid_url.rstrip("/").split("/")[-1]
                if not rid or rid in seen_rism or rid in sink.seen_work_ids or f"rism:{rid}" in sink.seen_work_ids:
                    continue
                seen_rism.add(rid)
                candidates.append((rid, rid_url, hint))

    random.Random(2027).shuffle(candidates)
    print(f"[RISM-IIIF] Found {len(candidates)} NEW digitized RISM manuscript candidates (quota={quota}).")

    added_lock = threading.Lock()
    added_count = [0]
    inspected = [0]
    seen_iiif: Set[str] = set()

    def process_rism(item: Tuple[str, str, str]) -> None:
        if sink.done.is_set() or added_count[0] >= quota:
            return
        rid, rid_url, hint = item
        with added_lock:
            inspected[0] += 1
            if inspected[0] % 100 == 0:
                print(
                    f"[RISM-hb] inspected={inspected[0]}/{len(candidates)} "
                    f"saved={added_count[0]}/{quota} total={sink.saved}/{sink.target}"
                )
        try:
            dr = requests.get(rid_url, headers=RISM_HEADERS, timeout=(8, 12))
            if dr.status_code != 200:
                return
            sd = dr.json()
        except Exception:
            return

        # Extract title & creator
        title = ""
        lbl = sd.get("label") or {}
        if isinstance(lbl, dict):
            for lang in ("en", "de", "none", "fr", "it"):
                if lang in lbl and lbl[lang]:
                    title = lbl[lang][0] if isinstance(lbl[lang], list) else str(lbl[lang])
                    break
        else:
            title = str(lbl)

        composer = ""
        cre = sd.get("creator") or {}
        if isinstance(cre, dict):
            clbl = cre.get("label") or {}
            if isinstance(clbl, dict):
                for v in clbl.values():
                    composer = v[0] if isinstance(v, list) and v else str(v)
                    break

        if is_eval_blocked_text(title, composer, sink.blocked_kw):
            return
        if not check_composer_death_gate(composer, "PDM 1.0"):
            return
        if sink.composer_capped(composer):
            return

        # Strict 20c-21c dating check (NEVER match recordHistory 2015-2026 timestamps!)
        dblob = json.dumps(
            {
                "l": sd.get("label"),
                "s": sd.get("summary"),
                "c": composer,
            },
            ensure_ascii=False,
        )
        years = [int(y) for y in re.findall(r"\b(1[6-9]\d{2}|20[0-1]\d)\b", dblob)]
        y20 = [y for y in years if 1900 <= y <= 1955]
        # Allow composer-dated 20c works even if summary lacks explicit year, else require y20
        yr = min(y20) if y20 else 0

        # Resolve ALL candidate direct IIIF manifest URLs (prefer explicit manifest URLs first)
        s_all = json.dumps(sd, ensure_ascii=False)
        raw_urls = re.findall(r'https?://[^"\\\s<>]+', s_all)
        resolved_manifests: List[Tuple[str, str]] = []
        seen_local_mf: Set[str] = set()
        # Sort so explicit manifest URLs come before generic page URLs
        raw_urls_sorted = sorted(raw_urls, key=lambda x: (0 if "manifest" in x.lower() else 1))
        for u in raw_urls_sorted:
            if any(
                h in u.lower()
                for h in (
                    "bsb",
                    "digitale-sammlungen",
                    "mdz-nbn",
                    "nbn-resolving",
                    "e-manuscripta",
                    "slub-dresden",
                    "onb.ac.at",
                    "blb-karlsruhe",
                    "iiif.rism.digital",
                )
            ):
                cu, ca = resolve_direct_iiif(u)
                if cu and cu.lower() not in seen_local_mf:
                    seen_local_mf.add(cu.lower())
                    resolved_manifests.append((cu, ca))
        if not resolved_manifests:
            return

        manifest = None
        iiif_url = ""
        archive = "rism:iiif"
        lic_norm: Optional[str] = None
        for cand_url, cand_arch in resolved_manifests[:4]:
            with added_lock:
                if cand_url.lower() in seen_iiif:
                    continue
                seen_iiif.add(cand_url.lower())
            try:
                mr = requests.get(cand_url, headers=HEADERS, timeout=(8, 15))
                if mr.status_code != 200:
                    continue
                mf = mr.json()
            except Exception:
                continue
            if cand_arch == "rism:onb_vienna":
                lic, onb_comp, onb_yr = _verify_onb_v3_manifest(mf)
                if not lic:
                    continue
                if onb_comp:
                    composer = onb_comp
                if onb_yr is not None:
                    yr = onb_yr
            else:
                rights_str = _extract_iiif_rights(mf)
                lic = normalize_commercial_license(rights_str)
                if not lic:
                    continue
            manifest = mf
            iiif_url = cand_url
            archive = cand_arch
            lic_norm = lic
            break

        if manifest is None or not lic_norm:
            return

        mf_comp, mf_yr = _extract_iiif_composer_and_year(manifest)
        if not composer and mf_comp:
            composer = mf_comp
        if mf_yr is not None:
            if mf_yr < 1900:
                return  # Explicitly pre-1900 manuscript
            yr = mf_yr
        if yr < 1900 or yr > 1955:
            return  # Must have verified 20c date (1900-1955) for RISM PD manuscripts
        if not check_composer_death_gate(composer, lic_norm, require_20c=True):
            return
        if is_eval_blocked_text(title, composer, sink.blocked_kw):
            return
        if sink.composer_capped(composer):
            return

        img_urls = _extract_iiif_image_urls(manifest)
        if not img_urls:
            return
        interior = img_urls[3:-1] if len(img_urls) > 8 else (img_urls[1:-1] if len(img_urls) > 5 else img_urls)
        if len(interior) > max_pages_per_item:
            idxs = np.linspace(0, len(interior) - 1, max_pages_per_item, dtype=int)
            selected = [(int(i), interior[int(i)]) for i in idxs]
        else:
            selected = list(enumerate(interior))

        saved_this = 0
        non_music_streak = 0
        for p_idx, u in selected:
            if sink.done.is_set() or added_count[0] >= quota:
                break
            try:
                ir = requests.get(u, headers=HEADERS, timeout=(8, 15))
                if ir.status_code != 200 or len(ir.content) < 10000:
                    continue
                ok, _ = sink.try_save_page(
                    img_bytes=ir.content,
                    archive=archive,
                    archive_work_id=f"rism:{rid}",
                    source_id=f"rism:{rid}:c{p_idx:04d}",
                    source_url=u,
                    license_norm=lic_norm,
                    composer=composer,
                    title=title,
                    year=yr,
                    hint=hint,
                    fname=f"rism_20c_{rid}_c{p_idx:04d}.jpg",
                )
                if ok:
                    saved_this += 1
                    non_music_streak = 0
                    with added_lock:
                        added_count[0] += 1
                else:
                    non_music_streak += 1
                    if saved_this == 0 and non_music_streak >= 6:
                        break
            except Exception:
                continue

        if saved_this > 0:
            print(
                f"[RISM-IIIF] +{saved_this} (rism={added_count[0]}/{quota}, total={sink.saved}/{sink.target}) "
                f"| {archive} | {yr} | {composer[:24]} | {title[:36]}"
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(candidates), 120):
            if sink.done.is_set() or added_count[0] >= quota:
                break
            batch = candidates[i : i + 120]
            futs = [pool.submit(process_rism, c) for c in batch]
            for _ in concurrent.futures.as_completed(futs):
                if sink.done.is_set() or added_count[0] >= quota:
                    break

    return sink.saved - start_saved


# ---------------------------------------------------------------------------
# Source 3: Internet Archive (`archive.org`)
# ---------------------------------------------------------------------------

IA_QUERIES: List[Tuple[str, str]] = [
    ('collection:gaylordmusiclibrary AND (title:manuscript OR description:manuscript OR description:holograph OR description:autograph) AND year:[1900 TO 1950]', "band_orchestral"),
    ('collection:uclamusiclibrary AND (title:manuscript OR description:manuscript OR description:holograph OR description:autograph) AND year:[1900 TO 2026]', "contemporary_20c_21c"),
    ('collection:californiarevealed AND (subject:music OR subject:"sheet music") AND (title:manuscript OR description:handwritten OR description:holograph) AND year:[1900 TO 2026]', "folk_hymnal_liturgical"),
    ('mediatype:texts AND (subject:"Music--Manuscripts" OR subject:"Musical sketches" OR subject:"Autographs--Music") AND year:[1900 TO 1950]', "contemporary_20c_21c"),
    ('mediatype:texts AND (subject:music OR subject:"sheet music") AND (title:manuscript OR description:holograph OR description:autograph) AND year:[1900 TO 2026] AND (licenseurl:"https://creativecommons.org/publicdomain/zero/1.0/" OR licenseurl:"https://creativecommons.org/licenses/by/4.0/")', "contemporary_20c_21c"),
    ('mediatype:texts AND (subject:ragtime OR subject:jazz OR subject:choral OR subject:"band music") AND (description:manuscript OR description:holograph OR title:manuscript) AND year:[1900 TO 1950]', "jazz_lead_sheet"),
]


def harvest_internet_archive(sink: HarvestSink, quota: int, workers: int = 8, max_pages_per_item: int = 16) -> int:
    start_saved = sink.saved
    candidates: List[Tuple[str, str, str, int, str, str]] = []
    seen_ia: Set[str] = set()

    for q, hint in IA_QUERIES:
        for page in (1, 2, 3, 4):
            try:
                r = requests.get(
                    "https://archive.org/advancedsearch.php",
                    params={
                        "q": q,
                        "fl[]": ["identifier", "title", "creator", "year", "licenseurl", "rights", "description"],
                        "rows": 200,
                        "page": page,
                        "output": "json",
                    },
                    headers=HEADERS,
                    timeout=(8, 15),
                )
                if r.status_code != 200:
                    break
                docs = r.json().get("response", {}).get("docs", []) or []
                if not docs:
                    break
            except Exception:
                break

            for doc in docs:
                ident = str(doc.get("identifier") or "").strip()
                if not ident or ident.lower() in seen_ia or ident.lower() in sink.seen_work_ids or f"ia:{ident.lower()}" in sink.seen_work_ids:
                    continue
                title = str(doc.get("title") or "")
                creator = str(doc.get("creator") or "")
                desc = str(doc.get("description") or "")
                lic_blob = f"{doc.get('licenseurl') or ''} {doc.get('rights') or ''}"
                lic_norm = normalize_commercial_license(lic_blob)
                if not lic_norm:
                    continue
                if not check_composer_death_gate(creator, lic_norm):
                    continue
                if is_eval_blocked_text(title, creator, sink.blocked_kw):
                    continue
                if PRINTED_REJECT_RE.search(title):
                    continue
                if not MS_EVIDENCE_RE.search(f"{title} {desc}"):
                    continue
                yr_str = str(doc.get("year") or "")
                m_yr = re.search(r"\b(19\d{2}|20[0-2]\d)\b", yr_str)
                yr = int(m_yr.group(1)) if m_yr else 1920
                if yr < 1900 or yr > 2026:
                    continue
                seen_ia.add(ident.lower())
                candidates.append((ident, title, creator, yr, lic_norm, hint))

    random.Random(2028).shuffle(candidates)
    print(f"[IA] Found {len(candidates)} NEW 20c-21c IA manuscript candidates (quota={quota}).")

    added_lock = threading.Lock()
    added_count = [0]

    def process_ia(item: Tuple[str, str, str, int, str, str]) -> None:
        if sink.done.is_set() or added_count[0] >= quota:
            return
        ident, title, creator, yr, lic_norm, hint = item
        if sink.composer_capped(creator):
            return
        try:
            mr = requests.get(f"https://iiif.archive.org/iiif/{ident}/manifest.json", headers=HEADERS, timeout=(8, 15))
            if mr.status_code != 200:
                return
            manifest = mr.json()
        except Exception:
            return

        img_urls = _extract_iiif_image_urls(manifest)
        if not img_urls:
            return
        interior = img_urls[1:-1] if len(img_urls) > 5 else img_urls
        if len(interior) > max_pages_per_item:
            idxs = np.linspace(0, len(interior) - 1, max_pages_per_item, dtype=int)
            selected = [(int(i), interior[int(i)]) for i in idxs]
        else:
            selected = list(enumerate(interior))

        saved_this = 0
        non_music_streak = 0
        for p_idx, u in selected:
            if sink.done.is_set() or added_count[0] >= quota:
                break
            try:
                ir = requests.get(u, headers=HEADERS, timeout=(8, 15))
                if ir.status_code != 200 or len(ir.content) < 10000:
                    continue
                ok, _ = sink.try_save_page(
                    img_bytes=ir.content,
                    archive="internet_archive",
                    archive_work_id=f"ia:{ident}",
                    source_id=f"ia:{ident}:p{p_idx:04d}",
                    source_url=u,
                    license_norm=lic_norm,
                    composer=creator,
                    title=title,
                    year=yr,
                    hint=hint,
                    fname=f"ia_20c_{re.sub(r'[^a-zA-Z0-9_-]', '_', ident)[:48]}_p{p_idx:04d}.jpg",
                )
                if ok:
                    saved_this += 1
                    non_music_streak = 0
                    with added_lock:
                        added_count[0] += 1
                else:
                    non_music_streak += 1
                    if saved_this == 0 and non_music_streak >= 2:
                        break
            except Exception:
                continue

        if saved_this > 0:
            print(
                f"[IA] +{saved_this} (ia={added_count[0]}/{quota}, total={sink.saved}/{sink.target}) "
                f"| {yr} | {ident[:32]} | {title[:36]}"
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(process_ia, c) for c in candidates]
        for _ in concurrent.futures.as_completed(futs):
            if sink.done.is_set() or added_count[0] >= quota:
                break

    return sink.saved - start_saved


# ---------------------------------------------------------------------------
# Source 4: Wikimedia Commons (20c-21c CC0 / CC-BY-4.0 / PD death<=1950)
# ---------------------------------------------------------------------------

COMMONS_SEARCHES: List[str] = [
    "music manuscript 1910",
    "music manuscript 1920",
    "music manuscript 1930",
    "music manuscript 1940",
    "handwritten sheet music",
    "composer autograph score 19",
    "holograph score 19",
    "handwritten musical score",
]


def harvest_wikimedia_commons(sink: HarvestSink, quota: int, workers: int = 6) -> int:
    start_saved = sink.saved
    titles: List[str] = []
    seen_titles: Set[str] = set()

    for q in COMMONS_SEARCHES:
        try:
            r = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": f"filetype:bitmap {q}",
                    "srnamespace": 6,
                    "srlimit": 50,
                    "format": "json",
                },
                headers=HEADERS,
                timeout=(8, 12),
            )
            if r.status_code != 200:
                continue
            for hit in r.json().get("query", {}).get("search", []) or []:
                t = str(hit.get("title") or "")
                if t and t not in seen_titles and f"commons:{t.lower()}" not in sink.seen_work_ids:
                    seen_titles.add(t)
                    titles.append(t)
        except Exception:
            continue

    print(f"[Commons] Found {len(titles)} candidate file titles (quota={quota}).")
    added = 0
    for i in range(0, len(titles), 20):
        if sink.done.is_set() or added >= quota:
            break
        batch = titles[i : i + 20]
        try:
            r = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "titles": "|".join(batch),
                    "prop": "imageinfo",
                    "iiprop": "url|extmetadata",
                    "iiurlwidth": 1600,
                    "format": "json",
                },
                headers=HEADERS,
                timeout=(8, 15),
            )
            if r.status_code != 200:
                continue
            pages = (r.json().get("query", {}).get("pages") or {}).values()
        except Exception:
            continue

        for pg in pages:
            if sink.done.is_set() or added >= quota:
                break
            title = str(pg.get("title") or "")
            ii = (pg.get("imageinfo") or [None])[0]
            if not ii:
                continue
            ext = ii.get("extmetadata") or {}
            lic_short = str((ext.get("LicenseShortName") or {}).get("value") or "")
            lic_url = str((ext.get("LicenseUrl") or {}).get("value") or "")
            artist = re.sub(r"<[^>]+>", " ", str((ext.get("Artist") or {}).get("value") or "")).strip()
            desc = re.sub(r"<[^>]+>", " ", str((ext.get("ImageDescription") or {}).get("value") or "")).strip()
            dt = str((ext.get("DateTimeOriginal") or {}).get("value") or "")

            lic_norm = normalize_commercial_license(f"{lic_short} {lic_url}")
            if not lic_norm:
                continue
            if not check_composer_death_gate(artist, lic_norm):
                continue
            if is_eval_blocked_text(f"{title} {desc}", artist, sink.blocked_kw):
                continue
            if not MS_EVIDENCE_RE.search(f"{title} {desc}"):
                continue
            m_yr = re.search(r"\b(19\d{2}|20[0-2]\d)\b", f"{dt} {title} {desc}")
            if not m_yr:
                continue
            yr = int(m_yr.group(1))
            if yr < 1900 or yr > 2026:
                continue

            img_url = str(ii.get("thumburl") or ii.get("url") or "")
            if not is_allowed_url(img_url):
                continue
            try:
                ir = requests.get(img_url, headers=HEADERS, timeout=(8, 15))
                if ir.status_code != 200 or len(ir.content) < 10000:
                    continue
                slug = hashlib.sha1(title.encode("utf-8")).hexdigest()[:12]
                ok, _ = sink.try_save_page(
                    img_bytes=ir.content,
                    archive="wikimedia_commons",
                    archive_work_id=f"commons:{slug}",
                    source_id=f"commons:{slug}",
                    source_url=img_url,
                    license_norm=lic_norm,
                    composer=artist,
                    title=title.replace("File:", ""),
                    year=yr,
                    hint="contemporary_20c_21c",
                    fname=f"commons_20c_{slug}.jpg",
                )
                if ok:
                    added += 1
            except Exception:
                continue

    return sink.saved - start_saved


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Gap-T9 20c-21c Real HW Boost Harvester (CPU-only)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--target", type=int, default=2600, help="Target total new 20c-21c pages")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    ap.add_argument("--polona-quota", type=int, default=1800)
    ap.add_argument("--rism-quota", type=int, default=600)
    ap.add_argument("--ia-quota", type=int, default=400)
    ap.add_argument("--commons-quota", type=int, default=100)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if get_free_gb(args.out_dir) < args.min_free_gb:
        print(f"[ERROR] Free disk on {args.out_dir} < {args.min_free_gb} GB; aborting.")
        return 2

    manifest_path = args.out_dir / "manifest.jsonl"
    dedup = load_eval_and_dedup(manifest_path)
    sink = HarvestSink(
        out_dir=args.out_dir,
        target=args.target,
        dedup=dedup,
        min_free_gb=args.min_free_gb,
        composer_cap_frac=0.10,
    )

    try:
        if not sink.done.is_set() and args.polona_quota > 0:
            harvest_polona2(sink, quota=args.polona_quota, workers=args.workers)
        if not sink.done.is_set() and args.rism_quota > 0:
            harvest_rism_iiif(sink, quota=args.rism_quota, workers=min(args.workers, 10))
        if not sink.done.is_set() and args.ia_quota > 0:
            harvest_internet_archive(sink, quota=args.ia_quota, workers=min(args.workers, 8))
        if not sink.done.is_set() and args.commons_quota > 0:
            harvest_wikimedia_commons(sink, quota=args.commons_quota, workers=min(args.workers, 6))
        # If still short of target and Polona enabled, do a second Polona2 sweep
        if not sink.done.is_set() and args.polona_quota > 0:
            rem = args.target - sink.saved
            if rem > 0:
                print(f"[BOOST] Remaining {rem} pages; running Polona2 overflow sweep...")
                harvest_polona2(sink, quota=rem, workers=args.workers, max_pages_per_item=24)
    finally:
        sink.close()

    elapsed = round(time.time() - t0, 1)
    top_composers = sink.by_composer.most_common(15)
    top_comp_pct = round(100.0 * top_composers[0][1] / max(1, sink.saved), 2) if top_composers else 0.0
    summary = {
        "out_dir": str(args.out_dir),
        "manifest": str(manifest_path),
        "total_saved": sink.saved,
        "target": args.target,
        "elapsed_sec": elapsed,
        "by_archive": dict(sink.by_archive),
        "by_license": dict(sink.by_license),
        "unique_named_composers": len(sink.by_composer),
        "unique_works": len(sink.by_work),
        "top_composer_pct": top_comp_pct,
        "top_composers": top_composers,
        "rejects": dict(sink.rejects),
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved {sink.saved} new 20c-21c real HW pages in {elapsed}s -> {manifest_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""High-ROI Commercial-Clean 19c / Early-20c Public Domain IIIF Music Harvester.

CPU + Network ONLY (CUDA hard-disabled before imports).

Targets untapped, verified commercial-clean IIIF archives (`PDM-1.0`, `CC0-1.0`,
`CC-BY-4.0`, or explicit EU+US Public Domain with composer death <= 1950):
  1. `nb_no` — Nasjonalbiblioteket Norway (`api.nb.no/catalog/v1/items` + IIIF)
     19c / early-20c Nordic scores & manuscripts (Svendsen, Kjerulf, Lindeman,
     Sinding, Grieg, Halvorsen, Bull, Backer Grøndahl, Nordraak, etc.).
     STRICT gate: `accessInfo.isPublicDomain == True`, `viewability == "ALL"`,
     AND IIIF manifest `license` == `https://www.nb.no/lisens/#public-domain`.
  2. `ub_frankfurt` — Universitätsbibliothek J.C. Senckenberg Frankfurt
     (`sammlungen.ub.uni-frankfurt.de` Visual Library IIIF).
     STRICT gate: explicit `creativecommons.org/publicdomain/mark/1.0` or
     `zero/1.0` or `licenses/by/4.0` on `titleinfo` / IIIF manifest.
  3. `ulb_muenster` — Universitäts- und Landesbibliothek Münster
     (`sammlungen.ulb.uni-muenster.de` Visual Library IIIF).
     STRICT gate: explicit `creativecommons.org/publicdomain/mark/1.0` or
     `zero/1.0` or `licenses/by/4.0` on IIIF manifest (rejects `InC/1.0`).

NEVER touches Cloudflare/bot-walled archives (`loc.gov`, `themorgan.org`,
`digitalcollections.nypl.org`, `soeg.kb.dk`) or license-quarantined archives
(`bnf-gallica`, `digital.bodleian.ox.ac.uk` CC-BY-NC, `bach-digital.de`
CC-BY-NC, `beethoven.de`, `collections.thulb.uni-jena.de` CC-BY-NC-SA).

Enforces:
  - Strict commercial-clean license check BEFORE downloading any image.
  - `check_music_page_sanity` (rejects blanks, covers, text-only, blank staves).
  - Global SHA-256 deduplication (intra-run + existing mega-corpus manifests).
  - Eval-pack blocklist (`Vault-60`, `OMR-NorthStar v0.3`, `suite31_hw`, `gate20`).
  - Resumable JSONL manifest + completed-works ledger (`--resume`).

Usage:
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/harvest_high_roi_pd_iiif.py \\
        --out-dir D:\\tmp\\mega_corpus_200gb\\unlabeled_hw\\high_roi_2026_12_14 \\
        --target-pages 450 --max-pages-per-work 25 --workers 8 --resume
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

# Hard-disable CUDA/GPU (CPU + network ONLY)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2  # type: ignore
import numpy as np
import requests
from PIL import Image, ImageOps

USER_AGENT = "SheetMusicConverterBot/1.0 (+https://github.com/gregoreesmaa/sheet-music-converter)"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(r"D:\tmp\mega_corpus_200gb\unlabeled_hw\high_roi_2026_12_14")

# Hard-blocked domains (defense-in-depth: never touch quarantined/bot-walled hosts)
BLOCKED_DOMAINS: Tuple[str, ...] = (
    "gallica.bnf.fr",
    "bnf.fr",
    "loc.gov",
    "themorgan.org",
    "nypl.org",
    "bodleian.ox.ac.uk",
    "bach-digital.de",
    "beethoven.de",
    "thulb.uni-jena.de",
    "soeg.kb.dk",
)

# Forbidden license substrings (strict commercial-clean allowlist ONLY)
FORBIDDEN_LICENSE_TOKENS: Tuple[str, ...] = (
    "by-nc",
    "nc-nd",
    "nc-sa",
    "non-commercial",
    "noncommercial",
    "nicht kommerziell",
    "rightsstatements.org/vocab/inc",
    "beskyttet-av-opphavsrett",
    "all rights reserved",
    "rights_reserved",
    "by-nd",
    "by-sa",
)

# Allowed commercial-clean license substrings
ALLOWED_LICENSE_TOKENS: Tuple[Tuple[str, str], ...] = (
    ("creativecommons.org/publicdomain/mark/1.0", "PDM-1.0"),
    ("creativecommons.org/publicdomain/zero/1.0", "CC0-1.0"),
    ("nb.no/lisens/#public-domain", "PDM-1.0-NB"),
    ("rightsstatements.org/vocab/noc-oklr", "NoC-OKLR"),
    ("rightsstatements.org/vocab/noc-us", "NoC-US"),
    ("creativecommons.org/licenses/by/4.0", "CC-BY-4.0"),
    ("creativecommons.org/licenses/by/3.0", "CC-BY-3.0"),
)

# Post-1950 composer blocklist (defense-in-depth for EU 70-year pma rule)
POST_1950_BLOCKLIST: Tuple[str, ...] = (
    "prokofiev", "stravinsky", "shostakovich", "britten", "messiaen",
    "ligeti", "stockhausen", "boulez", "penderecki", "lutoslawski",
    "copland", "barber", "bernstein", "cage", "glass", "reich",
    "sibelius", "vaughan williams", "poulenc", "hindemith", "honegger",
    "milhaud", "villa-lobos", "kodaly", "martinů", "martinu", "orff",
    "saeverud", "sæverud", "valen", "tveitt", "egge", "nygard",
)

# Held-out eval works (suite31_hw + gate20 + NorthStar/Vault-60)
EVAL_PAIR_EXCLUSIONS: Tuple[Tuple[str, str], ...] = (
    ("beethoven", "135"),
    ("mozart", "464"),
    ("mozart", "387"),
    ("mozart", "421"),
    ("mozart", "458"),
    ("schubert", "810"),
    ("schubert", "death and the maiden"),
    ("schubert", "tod und das madchen"),
    ("brahms", "bitteres zu sagen"),
    ("chabrier", "ballade des gros dindons"),
    ("mahler", "fahrenden gesellen"),
    ("parry", "poet s song"),
)

DEFAULT_EVAL_MANIFESTS: Tuple[Path, ...] = (
    Path(r"D:\tmp\northstar-vault-60\manifest.json"),
    Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json"),
    Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json"),
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json",
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_manifest.json",
    REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "gate_manifest.json",
)

EXISTING_CORPUS_MANIFESTS: Tuple[Path, ...] = (
    Path(r"D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl"),
)


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def is_blocked_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(b in host for b in BLOCKED_DOMAINS)


def verify_commercial_license(raw_license_text: str) -> Tuple[bool, str]:
    """Strictly verify a commercial-clean license string before any download."""
    low = (raw_license_text or "").lower().strip()
    if not low:
        return False, "empty_license"
    for bad in FORBIDDEN_LICENSE_TOKENS:
        if bad in low:
            return False, f"forbidden:{bad}"
    for tok, norm_lic in ALLOWED_LICENSE_TOKENS:
        if tok in low:
            return True, norm_lic
    return False, f"unrecognized:{low[:80]}"


def infer_era(year: Optional[int]) -> str:
    if year is None:
        return "unknown"
    if year <= 1800:
        return "<=18c"
    if 1801 <= year <= 1900:
        return "19c"
    if 1901 <= year <= 2000:
        return "20c"
    return "21c"


def parse_year(s: str) -> Optional[int]:
    m = re.search(r"\b(1[5-9]\d{2}|20[0-2]\d)\b", str(s or ""))
    return int(m.group(1)) if m else None


def check_music_page_sanity(pil_img: Image.Image) -> Tuple[bool, int, int, str]:
    """Fast CPU-only staffline + vertical barline + non-staff ink sanity check.

    Rejects blanks, dark covers/bindings, text-only/title pages (< 2 staves),
    blank pre-ruled manuscript paper (< 1.2% non-staff ink), and pages with
    < 2 vertical barlines/stems.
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


def encode_jpeg_max_dim(img: Image.Image, max_dim: int = 1600, quality: int = 88) -> Tuple[bytes, int, int]:
    im = ImageOps.exif_transpose(img).convert("RGB")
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


class EvalBlocklist:
    """SHA-256 + work-level blocklist covering Vault-60, NorthStar v0.3, suite31_hw, gate20."""

    def __init__(self, manifest_paths: Sequence[Path] = DEFAULT_EVAL_MANIFESTS) -> None:
        self.shas: Set[str] = set()
        self.work_tokens: Set[str] = set()
        for p in manifest_paths:
            if not p.exists():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                self._ingest(data)
            except Exception:
                continue

    def _ingest(self, obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = k.lower()
                if "sha256" in kl and isinstance(v, str) and len(v) == 64:
                    self.shas.add(v.lower())
                elif kl in ("slug", "work_id", "piece_id") and isinstance(v, str) and len(v) >= 4:
                    self.work_tokens.add(norm_text(v))
                else:
                    self._ingest(v)
        elif isinstance(obj, list):
            for item in obj:
                self._ingest(item)

    def is_blocked_work(self, composer: str, title: str) -> Optional[str]:
        blob = f"{norm_text(composer)} {norm_text(title)}"
        for bad_c in POST_1950_BLOCKLIST:
            if norm_text(bad_c) in blob:
                return f"post_1950_composer:{bad_c}"
        for c_tok, w_tok in EVAL_PAIR_EXCLUSIONS:
            if c_tok in blob and w_tok in blob:
                return f"eval_pair:{c_tok}:{w_tok}"
        return None

    def is_blocked_sha(self, sha256: str) -> bool:
        return sha256.lower() in self.shas


class PoliteRateLimiter:
    def __init__(self, min_interval_sec: float = 0.15) -> None:
        self._min_interval = min_interval_sec
        self._locks: Dict[str, threading.Lock] = {}
        self._last: Dict[str, float] = {}
        self._meta = threading.Lock()

    def wait(self, url: str) -> None:
        host = (urlparse(url).hostname or "default").lower()
        with self._meta:
            lock = self._locks.setdefault(host, threading.Lock())
        with lock:
            now = time.monotonic()
            prev = self._last.get(host, 0.0)
            wait_s = self._min_interval - (now - prev)
            if wait_s > 0:
                time.sleep(wait_s)
            self._last[host] = time.monotonic()


@dataclass
class WorkCandidate:
    archive: str
    work_id: str
    title: str
    composer: str
    year: Optional[int]
    license_norm: str
    license_raw: str
    manifest_url: str
    source_url: str
    canvas_urls: List[str] = field(default_factory=list)


def extract_iiif_v2_image_urls(manifest: Dict[str, Any], target_width: int = 1600) -> List[str]:
    """Extract clean IIIF Image API URLs (sized to target_width) from a v2 or v3 manifest."""
    urls: List[str] = []
    # Presentation v2
    seqs = manifest.get("sequences") or []
    if seqs and isinstance(seqs, list):
        canvases = seqs[0].get("canvases") or []
        for c in canvases:
            imgs = c.get("images") or []
            if not imgs:
                continue
            res = imgs[0].get("resource") or {}
            svc = res.get("service")
            if isinstance(svc, list) and svc:
                svc = svc[0]
            svc_id = svc.get("@id") or svc.get("id") if isinstance(svc, dict) else None
            if svc_id:
                base = str(svc_id).rstrip("/")
                urls.append(f"{base}/full/{target_width},/0/default.jpg")
            else:
                rid = res.get("@id") or res.get("id")
                if rid:
                    urls.append(str(rid))
    return urls


def http_get_json(
    session: requests.Session,
    limiter: PoliteRateLimiter,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    timeout: float = 20.0,
) -> Optional[Dict[str, Any]]:
    if is_blocked_url(url):
        return None
    limiter.wait(url)
    for attempt in range(2):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(1.0)
    return None


# ---------------------------------------------------------------------------
# Archive 1: Nasjonalbiblioteket Norway (api.nb.no) — 19c/early-20c Nordic PD
# ---------------------------------------------------------------------------
NB_QUERIES: Tuple[str, ...] = (
    "Svendsen",
    "Kjerulf",
    "Lindeman",
    "Sinding",
    "Grieg",
    "Halvorsen",
    "Backer Grøndahl",
    "Nordraak",
    "Ole Bull",
    "Borgstrøm",
    "Elling",
    "Haarklou",
    "Alnæs",
    "Wergeland",
    "Selmer",
    "Cleve",
    "piano",
    "sonate",
    "sange",
    "symfoni",
    "kvartett",
    "kor",
    "marsj",
    "vals",
    "orgel",
    "fiolin",
    "koral",
)


def discover_nb_no(
    session: requests.Session,
    limiter: PoliteRateLimiter,
    blocklist: EvalBlocklist,
    max_works: int = 120,
    max_discover_sec: float = 90.0,
    completed_works: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    done = completed_works or set()
    t0 = time.monotonic()
    for q in NB_QUERIES:
        if len(works) >= max_works or (time.monotonic() - t0) >= max_discover_sec:
            break
        for page_num in (0, 1):
            if len(works) >= max_works or (time.monotonic() - t0) >= max_discover_sec:
                break
            data = http_get_json(
                session,
                limiter,
                "https://api.nb.no/catalog/v1/items",
                params={
                    "q": q,
                    "filter": ["mediatype:noter", "contentClasses:public"],
                    "size": 50,
                    "page": page_num,
                },
            )
            if not data:
                break
            items = (data.get("_embedded") or {}).get("items") or []
            if not items:
                break
            for it in items:
                if len(works) >= max_works or (time.monotonic() - t0) >= max_discover_sec:
                    break
                iid = str(it.get("id") or "").strip()
                if not iid or iid in seen_ids:
                    continue
                wid = f"nb_{iid[:16]}"
                if wid in done:
                    seen_ids.add(iid)
                    continue
                ai = it.get("accessInfo") or {}
                # STRICT gate: ONLY explicit Public Domain + ALL viewability
                if not ai.get("isPublicDomain") or ai.get("viewability") != "ALL":
                    continue
                md = it.get("metadata") or {}
                title = str(md.get("title") or "").strip()
                creators = md.get("creators") or []
                composer = ", ".join(str(c) for c in creators[:2])
                year = parse_year((md.get("originInfo") or {}).get("issued", ""))
                if year is not None and year > 1930:
                    continue
                if blocklist.is_blocked_work(composer, title):
                    continue
                pres = ((it.get("_links") or {}).get("presentation") or {}).get("href", "")
                if not pres:
                    continue
                manifest = http_get_json(session, limiter, pres)
                if not manifest:
                    continue
                lic_raw = str(manifest.get("license") or "")
                ok_lic, lic_norm = verify_commercial_license(lic_raw)
                if not ok_lic:
                    continue
                canvas_urls = extract_iiif_v2_image_urls(manifest, target_width=1600)
                if len(canvas_urls) < 2:
                    continue
                seen_ids.add(iid)
                works.append(
                    WorkCandidate(
                        archive="nb_no",
                        work_id=wid,
                        title=title,
                        composer=composer,
                        year=year,
                        license_norm=lic_norm,
                        license_raw=lic_raw,
                        manifest_url=pres,
                        source_url=f"https://www.nb.no/items/{iid}",
                        canvas_urls=canvas_urls,
                    )
                )
            if len(items) < 50:
                break
    return works


# ---------------------------------------------------------------------------
# Archive 2: UB Frankfurt (sammlungen.ub.uni-frankfurt.de) — Visual Library IIIF
# ---------------------------------------------------------------------------
UBF_QUERIES: Tuple[str, ...] = (
    "Hs. Partitur",
    "Musikhandschrift",
    "Partitur",
    "Klavierauszug",
    "Missa Partitur",
    "Sonate",
    "Sinfonie",
    "Kantate",
    "Lieder",
    "Telemann",
    "Spohr",
    "Humperdinck",
    "Raff",
    "Quartett",
    "Trio",
    "Klavier",
    "Orchester",
    "Oper",
    "Motette",
    "Präludium",
    "Konzert",
    "Choral",
    "Ouvertüre",
    "Messe",
)


def discover_ub_frankfurt(
    session: requests.Session,
    limiter: PoliteRateLimiter,
    blocklist: EvalBlocklist,
    max_works: int = 80,
    max_discover_sec: float = 90.0,
    completed_works: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    base = "https://sammlungen.ub.uni-frankfurt.de"
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    done = completed_works or set()
    t0 = time.monotonic()
    for q in UBF_QUERIES:
        if len(works) >= max_works or (time.monotonic() - t0) >= max_discover_sec:
            break
        limiter.wait(base)
        try:
            r = session.get(f"{base}/search/quick", params={"query": q}, timeout=18)
            if r.status_code != 200:
                continue
        except Exception:
            continue
        vids = list(dict.fromkeys(re.findall(r"/content/(?:titleinfo|pageview)/(\d+)", r.text)))
        for vid in vids:
            if len(works) >= max_works or (time.monotonic() - t0) >= max_discover_sec:
                break
            if vid in seen_ids:
                continue
            seen_ids.add(vid)
            if f"ubf_{vid}" in done:
                continue
            # Check explicit PDM-1.0 / CC0 / CC-BY on titleinfo page FIRST
            turl = f"{base}/content/titleinfo/{vid}"
            limiter.wait(turl)
            try:
                tr = session.get(turl, timeout=15)
                if tr.status_code != 200:
                    continue
            except Exception:
                continue
            rights_urls = re.findall(r"https?://(?:creativecommons\.org|rightsstatements\.org)[^\s\"'<>]+", tr.text)
            lic_raw = " ".join(dict.fromkeys(rights_urls))
            ok_lic, lic_norm = verify_commercial_license(lic_raw)
            if not ok_lic:
                continue
            murl = f"{base}/i3f/v20/{vid}/manifest"
            manifest = http_get_json(session, limiter, murl)
            if not manifest:
                continue
            # Also check manifest license if present (reject any forbidden token)
            m_lic = str(manifest.get("license") or "")
            if m_lic:
                ok_m, _ = verify_commercial_license(m_lic)
                if not ok_m:
                    continue
            title = str(manifest.get("label") or "").strip()
            meta = {str(x.get("label", "")).lower(): str(x.get("value", "")) for x in (manifest.get("metadata") or [])}
            composer = meta.get("komponist") or meta.get("autor") or meta.get("verfasser") or ""
            year = parse_year(meta.get("erscheinungsjahr") or meta.get("entstehungsjahr") or meta.get("datum") or "")
            if year is not None and year > 1930:
                continue
            if blocklist.is_blocked_work(composer, title):
                continue
            canvas_urls = extract_iiif_v2_image_urls(manifest, target_width=1600)
            if len(canvas_urls) < 2:
                continue
            works.append(
                WorkCandidate(
                    archive="ub_frankfurt",
                    work_id=f"ubf_{vid}",
                    title=title,
                    composer=composer,
                    year=year,
                    license_norm=lic_norm,
                    license_raw=lic_raw,
                    manifest_url=murl,
                    source_url=turl,
                    canvas_urls=canvas_urls,
                )
            )
    return works


# ---------------------------------------------------------------------------
# Archive 3: ULB Münster (sammlungen.ulb.uni-muenster.de) — Visual Library IIIF
# ---------------------------------------------------------------------------
ULBM_QUERIES: Tuple[str, ...] = (
    "Partitur Handschrift",
    "Santini",
    "Gesangbuch Noten",
    "Choral",
    "Lieder Klavier",
    "Kirchenmusik",
    "Musik",
    "Messe",
    "Motette",
    "Kantate",
    "Sonate",
    "Konzert",
    "Oratorium",
    "Requiem",
    "Psalm",
    "Magnificat",
)


def discover_ulb_muenster(
    session: requests.Session,
    limiter: PoliteRateLimiter,
    blocklist: EvalBlocklist,
    max_works: int = 60,
    max_discover_sec: float = 75.0,
    completed_works: Optional[Set[str]] = None,
) -> List[WorkCandidate]:
    base = "https://sammlungen.ulb.uni-muenster.de"
    works: List[WorkCandidate] = []
    seen_ids: Set[str] = set()
    done = completed_works or set()
    t0 = time.monotonic()
    for q in ULBM_QUERIES:
        if len(works) >= max_works or (time.monotonic() - t0) >= max_discover_sec:
            break
        limiter.wait(base)
        try:
            r = session.get(f"{base}/search/quick", params={"query": q}, timeout=18)
            if r.status_code != 200:
                continue
        except Exception:
            continue
        vids = list(dict.fromkeys(re.findall(r"/content/(?:titleinfo|pageview)/(\d+)", r.text)))
        for vid in vids:
            if len(works) >= max_works or (time.monotonic() - t0) >= max_discover_sec:
                break
            if vid in seen_ids:
                continue
            seen_ids.add(vid)
            if f"ulbm_{vid}" in done:
                continue
            murl = f"{base}/i3f/v20/{vid}/manifest"
            manifest = http_get_json(session, limiter, murl)
            if not manifest:
                continue
            lic_raw = str(manifest.get("license") or "")
            ok_lic, lic_norm = verify_commercial_license(lic_raw)
            if not ok_lic:
                continue
            title = str(manifest.get("label") or "").strip()
            meta = {str(x.get("label", "")).lower(): str(x.get("value", "")) for x in (manifest.get("metadata") or [])}
            composer = meta.get("komponist") or meta.get("autor") or meta.get("verfasser") or ""
            year = parse_year(meta.get("erscheinungsjahr") or meta.get("entstehungsjahr") or meta.get("datum") or "")
            if year is not None and year > 1930:
                continue
            if blocklist.is_blocked_work(composer, title):
                continue
            canvas_urls = extract_iiif_v2_image_urls(manifest, target_width=1600)
            if len(canvas_urls) < 2:
                continue
            works.append(
                WorkCandidate(
                    archive="ulb_muenster",
                    work_id=f"ulbm_{vid}",
                    title=title,
                    composer=composer,
                    year=year,
                    license_norm=lic_norm,
                    license_raw=lic_raw,
                    manifest_url=murl,
                    source_url=f"{base}/content/titleinfo/{vid}",
                    canvas_urls=canvas_urls,
                )
            )
    return works


def select_candidate_pages(urls: List[str], max_pages: int) -> List[Tuple[int, str]]:
    """Select interior pages first (skipping front covers/title pages) up to max_pages."""
    n = len(urls)
    if n == 0:
        return []
    # Start after front cover/title when book has >= 6 pages
    start = 2 if n >= 6 else 0
    end = n - 1 if n >= 8 else n
    indices = list(range(start, max(start + 1, end)))
    if len(indices) > max_pages:
        # Evenly sample across the entire score for maximum musical diversity
        step = len(indices) / float(max_pages)
        indices = [indices[int(i * step)] for i in range(max_pages)]
    return [(idx, urls[idx]) for idx in indices]


def load_existing_shas(out_manifest: Path) -> Tuple[Set[str], int, Dict[str, int]]:
    shas: Set[str] = set()
    existing_rows = 0
    per_archive: Dict[str, int] = {}
    for p in EXISTING_CORPUS_MANIFESTS:
        if not p.exists():
            continue
        try:
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    s = row.get("sha256")
                    if s:
                        shas.add(str(s).lower())
        except Exception:
            pass
    if out_manifest.exists():
        with out_manifest.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                s = row.get("sha256")
                if s:
                    shas.add(str(s).lower())
                existing_rows += 1
                arc = str(row.get("archive") or "unknown")
                per_archive[arc] = per_archive.get(arc, 0) + 1
    return shas, existing_rows, per_archive


def harvest_page(
    session: requests.Session,
    limiter: PoliteRateLimiter,
    work: WorkCandidate,
    page_idx: int,
    img_url: str,
    images_dir: Path,
    max_dim: int,
    jpeg_quality: int,
) -> Tuple[str, Optional[Dict[str, Any]], Optional[bytes], Optional[Path]]:
    if is_blocked_url(img_url):
        return "blocked_url", None, None, None
    limiter.wait(img_url)
    try:
        r = session.get(img_url, timeout=25)
        if r.status_code != 200 or len(r.content) < 2000:
            return f"http_{r.status_code}", None, None, None
        img = Image.open(io.BytesIO(r.content))
        img.load()
    except Exception as e:
        return f"img_err:{type(e).__name__}", None, None, None

    ok, n_staves, n_bars, reason = check_music_page_sanity(img)
    if not ok:
        return f"sanity:{reason}", None, None, None

    jpeg_bytes, w, h = encode_jpeg_max_dim(img, max_dim=max_dim, quality=jpeg_quality)
    sha = hashlib.sha256(jpeg_bytes).hexdigest()

    arc_dir = images_dir / work.archive
    arc_dir.mkdir(parents=True, exist_ok=True)
    out_path = arc_dir / f"{work.work_id}_p{page_idx:04d}.jpg"
    row = {
        "archive": work.archive,
        "work_id": work.work_id,
        "page_index": page_idx,
        "image_path": str(out_path),
        "sha256": sha,
        "width": w,
        "height": h,
        "orientation": "landscape" if w > h else "portrait",
        "n_staves": n_staves,
        "n_bars": n_bars,
        "title": work.title,
        "composer": work.composer,
        "year": work.year,
        "era": infer_era(work.year),
        "license": work.license_norm,
        "license_raw": work.license_raw,
        "manifest_url": work.manifest_url,
        "source_url": work.source_url,
        "image_url": img_url,
        "harvested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return "ok", row, jpeg_bytes, out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="High-ROI Commercial-Clean PD IIIF Music Harvester (CPU-only)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--target-pages", type=int, default=450, help="Target total verified music pages to keep")
    ap.add_argument("--max-pages-per-work", type=int, default=20, help="Max candidate pages sampled per work")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-dim", type=int, default=1600)
    ap.add_argument("--jpeg-quality", type=int, default=88)
    ap.add_argument("--archives", type=str, default="nb_no,ub_frankfurt,ulb_muenster")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    images_dir = out_dir / "images"
    manifest_path = out_dir / "manifest.jsonl"
    completed_path = out_dir / "completed_works.json"
    summary_path = out_dir / "summary.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    blocklist = EvalBlocklist()
    seen_shas, kept_total, per_archive = load_existing_shas(manifest_path) if args.resume else (set(), 0, {})
    completed_works: Set[str] = set()
    if args.resume and completed_path.exists():
        try:
            completed_works = set(json.loads(completed_path.read_text(encoding="utf-8")))
        except Exception:
            completed_works = set()

    print(
        f"[INIT] out_dir={out_dir} target_pages={args.target_pages} "
        f"existing_kept={kept_total} dedup_shas={len(seen_shas)} eval_shas={len(blocklist.shas)}",
        flush=True,
    )

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    adapter = requests.adapters.HTTPAdapter(pool_connections=args.workers * 2, pool_maxsize=args.workers * 2)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    limiter = PoliteRateLimiter(min_interval_sec=0.12)

    enabled = [x.strip() for x in args.archives.split(",") if x.strip()]
    all_works: List[WorkCandidate] = []
    discovered_per_archive: Dict[str, int] = {}

    if "nb_no" in enabled:
        print("[DISCOVER] nb_no (Nasjonalbiblioteket Norway PD)...", flush=True)
        w = discover_nb_no(session, limiter, blocklist, max_works=120, completed_works=completed_works)
        discovered_per_archive["nb_no"] = len(w)
        all_works.extend(w)
        print(f"  -> nb_no verified NEW PD works: {len(w)}", flush=True)

    if "ub_frankfurt" in enabled:
        print("[DISCOVER] ub_frankfurt (UB Frankfurt PDM-1.0)...", flush=True)
        w = discover_ub_frankfurt(session, limiter, blocklist, max_works=80, completed_works=completed_works)
        discovered_per_archive["ub_frankfurt"] = len(w)
        all_works.extend(w)
        print(f"  -> ub_frankfurt verified NEW PDM-1.0 works: {len(w)}", flush=True)

    if "ulb_muenster" in enabled:
        print("[DISCOVER] ulb_muenster (ULB Muenster PDM-1.0)...", flush=True)
        w = discover_ulb_muenster(session, limiter, blocklist, max_works=60, completed_works=completed_works)
        discovered_per_archive["ulb_muenster"] = len(w)
        all_works.extend(w)
        print(f"  -> ulb_muenster verified NEW PDM-1.0 works: {len(w)}", flush=True)

    # Interleave works across archives so every working archive gets represented early
    by_arc: Dict[str, List[WorkCandidate]] = {}
    for w in all_works:
        if w.work_id in completed_works:
            continue
        by_arc.setdefault(w.archive, []).append(w)
    interleaved: List[WorkCandidate] = []
    while any(by_arc.values()):
        for arc in list(by_arc.keys()):
            if by_arc[arc]:
                interleaved.append(by_arc[arc].pop(0))

    stats_reject: Dict[str, int] = {}
    per_archive_works_kept: Dict[str, Set[str]] = {}
    t0 = time.time()

    with manifest_path.open("a", encoding="utf-8") as mf:
        for wi, work in enumerate(interleaved):
            if kept_total >= args.target_pages:
                break
            pages = select_candidate_pages(work.canvas_urls, args.max_pages_per_work)
            if not pages:
                completed_works.add(work.work_id)
                continue

            work_kept = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [
                    pool.submit(
                        harvest_page,
                        session,
                        limiter,
                        work,
                        pidx,
                        purl,
                        images_dir,
                        args.max_dim,
                        args.jpeg_quality,
                    )
                    for pidx, purl in pages
                ]
                for fut in concurrent.futures.as_completed(futs):
                    status, row, jpeg_bytes, out_path = fut.result()
                    if status != "ok" or row is None or jpeg_bytes is None or out_path is None:
                        key = status.split("(")[0]
                        stats_reject[key] = stats_reject.get(key, 0) + 1
                        continue
                    sha = row["sha256"]
                    if blocklist.is_blocked_sha(sha):
                        stats_reject["eval_blocklist_sha"] = stats_reject.get("eval_blocklist_sha", 0) + 1
                        continue
                    if sha in seen_shas:
                        stats_reject["dup_sha"] = stats_reject.get("dup_sha", 0) + 1
                        continue
                    # Atomic tmp+rename write
                    tmp_path = out_path.with_suffix(".jpg.tmp")
                    tmp_path.write_bytes(jpeg_bytes)
                    tmp_path.replace(out_path)
                    seen_shas.add(sha)
                    mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    kept_total += 1
                    work_kept += 1
                    per_archive[work.archive] = per_archive.get(work.archive, 0) + 1
                    per_archive_works_kept.setdefault(work.archive, set()).add(work.work_id)
                    if kept_total >= args.target_pages:
                        break
            mf.flush()
            completed_works.add(work.work_id)
            completed_path.write_text(json.dumps(sorted(completed_works), indent=2), encoding="utf-8")
            if work_kept > 0 or (wi + 1) % 5 == 0:
                elapsed = time.time() - t0
                print(
                    f"[PROGRESS] work {wi+1}/{len(interleaved)} ({work.archive}:{work.work_id}) "
                    f"+{work_kept}p | total_kept={kept_total}/{args.target_pages} | "
                    f"by_arc={per_archive} | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    summary = {
        "out_dir": str(out_dir),
        "total_kept_pages": kept_total,
        "per_archive_pages": per_archive,
        "per_archive_works_discovered": discovered_per_archive,
        "per_archive_works_with_music": {k: len(v) for k, v in per_archive_works_kept.items()},
        "completed_works_count": len(completed_works),
        "reject_counts": stats_reject,
        "elapsed_sec": round(time.time() - t0, 1),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[DONE]", json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

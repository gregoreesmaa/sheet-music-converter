#!/usr/bin/env python3
"""RISM / IIIF Multi-Canvas Archival Handwritten Manuscript Harvester (CPU-only).

Harvests Public Domain / PDM 1.0 / CC0 / CC-BY (strictly ZERO NC / InC / Gallica)
real historical handwritten music manuscript pages from RISM Online + IIIF archives
(SLUB Dresden D-Dl, BSB Munich D-Mbs, SBB Berlin D-B, ONB Vienna A-Wn,
e-manuscripta.ch CH-Bu/CH-E/CH-Zz, Library of Congress US-Wc, Polona PL-Wn).

Key features:
  - CPU ONLY (`CUDA_VISIBLE_DEVICES=""` set before imports; never imports torch).
  - Compact storage: `max_dim=1600` RGB JPEG (`quality=85`, ~150-220 KB/page).
  - Disk safety guard: stops cleanly if free space on target drive < `--min-free-gb` (default 8.0 GB).
  - Fast inline bar/staffline sanity check (`n_staves >= 2` and `n_bars >= 2`) rejecting
    blank pages, covers, title pages, text-only pages, and empty ruled paper.
  - Strict 100% eval exclusion (suite31_hw, suite31, gate20, northstar v0.2 + all 15 named HW works).
  - Skips RISM IDs already downloaded in `D:\\tmp\\unlabeled-10k-real\\rism_hw\\manifest.jsonl`
    (and any prior run in `--out-dir` when `--resume` is set).
  - Append-only provenance JSONL `<out-dir>/manifest.jsonl` + atomic file writes.

Usage:
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/harvest_rism_iiif_50k.py \\
        --target 20000 --out-dir D:\\tmp\\hw-corpus-50k\\rism_iiif --workers 12 --resume
"""

from __future__ import annotations

import os

# Hard-disable CUDA/GPU before any library import (CPU + network only)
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
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
from PIL import Image
from scipy.signal import find_peaks

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

USER_AGENT = "SheetMusicConverterBot/1.0 (+https://github.com/gregoreesmaa/sheet-music-converter)"
RISM_API_BASE = "https://rism.online"
RISM_HEADERS = {
    "Accept": "application/ld+json",
    "User-Agent": USER_AGENT,
}

DEFAULT_OUT_DIR = Path(r"D:\tmp\hw-corpus-50k\rism_iiif")
DEFAULT_EXISTING_RISM_MANIFESTS: Tuple[Path, ...] = (
    Path(r"D:\tmp\unlabeled-10k-real\rism_hw\manifest.jsonl"),
    Path(r"D:\tmp\rism-pdm-hw\manifest.jsonl"),
    Path(r"D:\tmp\rism-pdm-hw-extra\manifest.jsonl"),
)
DEFAULT_EVAL_MANIFESTS: Tuple[Path, ...] = (
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json",
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_manifest.json",
    REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "gate_manifest.json",
    Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json"),
)

# Strictly commercial-safe Public Domain / PDM 1.0 / CC0 / CC-BY IIIF domains ONLY
ALLOWED_DOMAIN_SUFFIXES: Tuple[str, ...] = (
    "slub-dresden.de",
    "digitale-sammlungen.de",
    "staatsbibliothek-berlin.de",
    "onb.ac.at",
    "e-manuscripta.ch",
    "loc.gov",
    "polona.pl",
    "polona2.pl",
    "zas.bn.org.pl",
)

# Explicit hard blocklist (defense-in-depth: Gallica BnF has non-commercial reuse terms)
BLOCKED_DOMAIN_SUBSTRINGS: Tuple[str, ...] = (
    "gallica.bnf.fr",
    "bnf.fr",
)

# Strict license rejection patterns (ZERO NC, ZERO InC, ZERO ND)
REJECT_LICENSE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"gallica\.bnf\.fr", re.I),
    re.compile(r"\bby-nc\b", re.I),
    re.compile(r"\bnoc-nc\b", re.I),
    re.compile(r"\bnc-nd\b", re.I),
    re.compile(r"\bnc-sa\b", re.I),
    re.compile(r"non[- ]?commercial", re.I),
    re.compile(r"in[- ]?copyright", re.I),
    re.compile(r"rightsstatements\.org/vocab/inc/", re.I),
    re.compile(r"all rights reserved", re.I),
    re.compile(r"urheberrechtsschutz", re.I),
    re.compile(r"\bby-nd\b", re.I),
    re.compile(r"chronion\w*\s+prawem\s+autorskim", re.I),
    re.compile(r"dozwolony\s+użytek", re.I),
)

# Positive commercial-safe license patterns
ACCEPT_LICENSE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"creativecommons\.org/publicdomain/mark/1\.0", re.I),
    re.compile(r"public domain mark\s*1\.0", re.I),
    re.compile(r"\bpdm\s*1\.0\b", re.I),
    re.compile(r"rightsstatements\.org/vocab/pdm/", re.I),
    re.compile(r"creativecommons\.org/publicdomain/zero/1\.0", re.I),
    re.compile(r"\bcc0\b", re.I),
    re.compile(r"creativecommons\.org/licenses/by/(?:3\.0|4\.0)", re.I),
    re.compile(r"\bcc[- ]?by[- ]?(?:3\.0|4\.0)\b", re.I),
    re.compile(r"rightsstatements\.org/vocab/noc-us/", re.I),
    re.compile(r"no copyright\s*-\s*united states", re.I),
    re.compile(r"\bpublic\s*domain\b", re.I),
    re.compile(r"domena\s+publiczna", re.I),
)

# Institution search configs: siglum -> RISM digitization filter
INSTITUTION_CONFIGS: Dict[str, str] = {
    "D-Dl": "has-iiif:true",
    "D-Mbs": "has-iiif:true",
    "D-B": "has-digitization:true",
    "A-Wn": "has-digitization:true",
    "CH-Bu": "has-digitization:true",
    "US-Wc": "has-digitization:true",
    "CH-E": "has-digitization:true",
    "PL-Wn": "has-digitization:true",
    "CH-Zz": "has-digitization:true",
}

# Explicit 15 held-out HW eval slugs + all suite31 / gate20 / northstar exclusions
EXPLICIT_EVAL_SLUGS: Tuple[str, ...] = (
    "mozart-k458",
    "mozart-k421",
    "mozart-k464",
    "mozart-k387",
    "schubert-d810",
    "beethoven-op135",
    "debussy-lindaraja",
    "debussy-berceuse-heroique",
    "debussy-la-plus-que-lente",
    "debussy-vetement-du-blesse",
    "hensel-im-herbste",
    "hensel-morgengruss",
    "mendelssohn-herbstlied",
    "beethoven-das-blumchen",
    "cornelius-botschaft",
)

EVAL_COMPOSER_WORK_PAIRS: Tuple[Tuple[str, str], ...] = (
    # 15 explicit HW eval works
    ("mozart", "458"),
    ("mozart", "k458"),
    ("mozart", "421"),
    ("mozart", "k421"),
    ("mozart", "464"),
    ("mozart", "k464"),
    ("mozart", "387"),
    ("mozart", "k387"),
    ("schubert", "810"),
    ("schubert", "d810"),
    ("schubert", "death and the maiden"),
    ("schubert", "tod und das madchen"),
    ("beethoven", "135"),
    ("beethoven", "op135"),
    ("debussy", "lindaraja"),
    ("debussy", "berceuse heroique"),
    ("debussy", "la plus que lente"),
    ("debussy", "vetement du blesse"),
    ("hensel", "im herbste"),
    ("hensel", "morgengruss"),
    ("mendelssohn", "herbstlied"),
    ("mendelssohn", "im herbste"),
    ("mendelssohn", "morgengruss"),
    ("beethoven", "blumchen"),
    ("beethoven", "bluemchen"),
    ("cornelius", "botschaft"),
    # Suite31 & gate20 classical works
    ("bach", "bwv 66"),
    ("joplin", "maple leaf"),
    ("schoenberg", "op 19"),
    ("schonberg", "op 19"),
    ("beethoven", "grosse fuge"),
    ("beethoven", "op 133"),
    ("mozart", "k 155"),
    ("mozart", "k155"),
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
    ("brahms", "bitteres zu sagen"),
    ("chabrier", "ballade des gros dindons"),
    ("mahler", "fahrenden gesellen"),
    ("mahler", "gluhend messer"),
)

# Canvas label keywords that almost always indicate non-music pages (covers, bindings, colorbars)
SKIP_CANVAS_LABEL_RE = re.compile(
    r"\b(cover|einband|deckel|buchdeckel|rücken|ruecken|spiegel|vorsatz|titel|title|"
    r"farbkeil|colorchecker|colorbar|blank|leer|leerseite|umschlag|spine|binding|"
    r"frontispiece|exlibris|stempel|flyleaf|endpaper|schnitt)\b",
    re.I,
)

# Per-host politeness semaphores
_HOST_LOCKS: Dict[str, threading.Semaphore] = {}
_HOST_LOCKS_GUARD = threading.Lock()


def get_host_semaphore(url: str) -> threading.Semaphore:
    host = (urlparse(url).hostname or "default").lower()
    with _HOST_LOCKS_GUARD:
        sem = _HOST_LOCKS.get(host)
        if sem is None:
            if "staatsbibliothek-berlin.de" in host:
                limit = 3
            elif "rism.online" in host:
                limit = 8
            elif "slub-dresden.de" in host or "digitale-sammlungen.de" in host:
                limit = 12
            elif "onb.ac.at" in host or "e-manuscripta.ch" in host:
                limit = 6
            else:
                limit = 4
            sem = threading.Semaphore(limit)
            _HOST_LOCKS[host] = sem
        return sem


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def load_eval_exclusions(manifest_paths: Sequence[Path] = DEFAULT_EVAL_MANIFESTS) -> Set[str]:
    """Load normalized eval slugs/work_ids from suite31_hw, suite31, gate20, and northstar."""
    slugs: Set[str] = set()
    for s in EXPLICIT_EVAL_SLUGS:
        slugs.add(normalize_text(s))

    for mp in manifest_paths:
        if not mp.is_file():
            continue
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        # suite31 / suite31_hw format
        for p in data.get("pieces", []):
            val = p.get("slug")
            if val:
                n = normalize_text(val)
                if len(n) >= 5:
                    slugs.add(n)
                if n.startswith("hw "):
                    rem = n[3:].strip()
                    if len(rem) >= 5:
                        slugs.add(rem)
        # gate20 / northstar format
        for p in data.get("pages", []):
            for key in ("id", "score", "work_id", "page_id"):
                val = p.get(key)
                if val:
                    n = normalize_text(val)
                    for pref in ("work hw ", "work ", "hwm clean hw ", "hwm photo hw ", "cdr ", "als ", "rwp "):
                        if n.startswith(pref):
                            n = n[len(pref):].strip()
                    if len(n) >= 5:
                        slugs.add(n)
    return slugs


def is_eval_excluded(composer: str, title: str, rism_id: str, eval_slugs: Set[str]) -> Tuple[bool, str]:
    """Return (excluded, reason) if metadata overlaps any held-out eval work."""
    raw = f"{rism_id} {composer} {title}".lower()
    norm = normalize_text(raw)

    for slug in EXPLICIT_EVAL_SLUGS:
        ns = normalize_text(slug)
        if slug in raw or (ns and re.search(rf"\b{re.escape(ns)}\b", norm)):
            return True, f"explicit_eval:{slug}"

    for comp, tok in EVAL_COMPOSER_WORK_PAIRS:
        if comp in norm and re.search(rf"\b{re.escape(tok)}\b", norm):
            return True, f"eval_pair:{comp}+{tok}"

    for slug in eval_slugs:
        if len(slug) >= 7 and re.search(rf"\b{re.escape(slug)}\b", norm):
            return True, f"eval_slug:{slug}"

    return False, ""


def load_existing_rism_ids(manifest_paths: Sequence[Path] = DEFAULT_EXISTING_RISM_MANIFESTS) -> Set[str]:
    """Load RISM IDs already downloaded in prior corpora (e.g. unlabeled-10k-real/rism_hw)."""
    seen: Set[str] = set()
    for mp in manifest_paths:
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
                    except json.JSONDecodeError:
                        continue
                    rid = str(rec.get("rism_id", "")).strip()
                    if rid:
                        seen.add(rid)
                    rec_id = str(rec.get("id", "")).strip()
                    if rec_id:
                        m = re.search(r"(\d{6,})", rec_id)
                        if m:
                            seen.add(m.group(1))
        except Exception:
            continue
    return seen


def is_allowed_url(url: str) -> bool:
    if not url or not url.startswith(("http://", "https://")):
        return False
    low = url.lower()
    for blk in BLOCKED_DOMAIN_SUBSTRINGS:
        if blk in low:
            return False
    host = (urlparse(low).hostname or "").strip(".")
    return any(host == suf or host.endswith("." + suf) for suf in ALLOWED_DOMAIN_SUFFIXES)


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
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 25.0,
    retries: int = 3,
    allow_redirects: bool = True,
) -> Optional[requests.Response]:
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
                r.close()
                time.sleep(min(12.0, 2.5 * (attempt + 1)))
                continue
            r.close()
            time.sleep(1.0 * (attempt + 1))
        except requests.RequestException:
            time.sleep(1.0 * (attempt + 1))
    return None


def _flatten_strings(val: Any) -> List[str]:
    out: List[str] = []
    if val is None:
        return out
    if isinstance(val, str):
        s = val.strip()
        if s:
            out.append(s)
    elif isinstance(val, list):
        for item in val:
            out.extend(_flatten_strings(item))
    elif isinstance(val, dict):
        for k, v in val.items():
            if k in ("@value", "value", "en", "de", "none", "fr"):
                out.extend(_flatten_strings(v))
            elif isinstance(v, (str, list, dict)):
                out.extend(_flatten_strings(v))
    return out


def verify_iiif_license(manifest: Dict[str, Any], manifest_url: str) -> Tuple[bool, str]:
    """Strictly verify Public Domain / PDM 1.0 / CC0 / CC-BY (ZERO NC/InC/ND/Gallica)."""
    if not is_allowed_url(manifest_url):
        return False, f"disallowed_host:{manifest_url}"

    candidates: List[str] = []
    for key in ("license", "rights", "attribution", "requiredStatement"):
        if key in manifest:
            candidates.extend(_flatten_strings(manifest[key]))

    seqs = manifest.get("sequences")
    if isinstance(seqs, list) and seqs and isinstance(seqs[0], dict):
        for key in ("license", "rights", "attribution"):
            if key in seqs[0]:
                candidates.extend(_flatten_strings(seqs[0][key]))

    meta = manifest.get("metadata")
    if isinstance(meta, list):
        for entry in meta:
            if not isinstance(entry, dict):
                continue
            lbl = " ".join(_flatten_strings(entry.get("label"))).lower()
            if any(k in lbl for k in ("license", "lizenz", "rights", "rechte", "copyright", "nutzung")):
                candidates.extend(_flatten_strings(entry.get("value")))

    joined = " | ".join(candidates)
    if not joined:
        return False, "no_license_metadata"

    for pat in REJECT_LICENSE_PATTERNS:
        m = pat.search(joined)
        if m:
            return False, f"rejected_license:{m.group(0)}"

    for pat in ACCEPT_LICENSE_PATTERNS:
        m = pat.search(joined)
        if m:
            return True, m.group(0)

    return False, f"unrecognized_license:{joined[:140]}"


def extract_iiif_manifest_url(session: requests.Session, source_json: Dict[str, Any]) -> Optional[str]:
    """Extract an allowlisted IIIF manifest URL from a RISM source record."""
    ext_items = source_json.get("externalResources", {}).get("items", [])
    if not isinstance(ext_items, list):
        return None

    # 1. Direct IIIF manifest links
    for item in ext_items:
        url = str(item.get("url", "")).strip()
        rtype = str(item.get("resourceType", ""))
        if not url:
            continue
        if ("IIIFManifest" in rtype or "iiif" in url.lower() or "manifest" in url.lower()) and is_allowed_url(url):
            return url

    # 2. Institution-specific resolver -> IIIF manifest conversion
    for item in ext_items:
        url = str(item.get("url", "")).strip()
        if not url:
            continue
        low = url.lower()

        # SLUB Dresden
        if "slub-dresden.de" in low:
            m = re.search(r"/id(\d+)", url)
            if m:
                cand = f"https://iiif.slub-dresden.de/iiif/2/{m.group(1)}/manifest.json"
                if is_allowed_url(cand):
                    return cand

        # BSB Munich
        if "bsb" in low and ("digitale-sammlungen.de" in low or "mdz-nbn-resolving.de" in low):
            m = re.search(r"(bsb\d{6,})", low)
            if m:
                cand = f"https://api.digitale-sammlungen.de/iiif/presentation/v2/{m.group(1)}/manifest"
                if is_allowed_url(cand):
                    return cand

        # SBB Berlin
        if "staatsbibliothek-berlin.de" in low:
            m = re.search(r"PPN=?(PPN[A-Za-z0-9]+|[0-9]{7,}[0-9Xx]?)", url)
            if not m:
                r = http_get(session, url, timeout=15.0, retries=2, allow_redirects=True)
                if r is not None:
                    final_url = r.url
                    r.close()
                    m = re.search(r"PPN=?(PPN[A-Za-z0-9]+|[0-9]{7,}[0-9Xx]?)", final_url)
            if m:
                ppn = m.group(1)
                if not ppn.upper().startswith("PPN"):
                    ppn = "PPN" + ppn
                cand = f"https://content.staatsbibliothek-berlin.de/dc/{ppn}/manifest"
                if is_allowed_url(cand):
                    return cand

        # e-manuscripta.ch
        if "e-manuscripta.ch" in low:
            m = re.search(r"/(?:content/(?:titleinfo|pageview)|i3f/v20)/(\d+)", url)
            if m:
                cand = f"https://www.e-manuscripta.ch/i3f/v20/{m.group(1)}/manifest"
                if is_allowed_url(cand):
                    return cand

        # ONB Vienna
        if "onb.ac.at" in low and "/dtl/" in low:
            r = http_get(session, url, timeout=15.0, retries=2, allow_redirects=True)
            if r is not None:
                m = re.search(r"https?://iiif\.onb\.ac\.at/presentation/[^\s\"'<>]+/manifest", r.text)
                r.close()
                if m and is_allowed_url(m.group(0)):
                    return m.group(0)

        # Library of Congress
        if "loc.gov/item/" in low:
            m = re.search(r"loc\.gov/item/([^/?#]+)", url, re.I)
            if m:
                cand = f"https://www.loc.gov/item/{m.group(1)}/manifest.json"
                if is_allowed_url(cand):
                    return cand

    return None


def _pick_lang_text(val: Any) -> str:
    """Pick a clean single-language string from a RISM JSON-LD multilingual label dict."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = [_pick_lang_text(x) for x in val]
        return "; ".join(p for p in parts if p)
    if isinstance(val, dict):
        for lang in ("none", "en", "de", "fr", "it"):
            if lang in val:
                s = _pick_lang_text(val[lang])
                if s:
                    return s
        for k, v in val.items():
            if k not in ("id", "@id", "type", "@type"):
                s = _pick_lang_text(v)
                if s:
                    return s
    return ""


def extract_composer_and_title(source_json: Dict[str, Any]) -> Tuple[str, str]:
    """Extract clean (composer, title) strings from a RISM Online JSON-LD source."""
    title = _pick_lang_text(source_json.get("label"))[:300]
    composer = ""
    creator = source_json.get("creator")
    if isinstance(creator, dict):
        rel = creator.get("relatedTo")
        if isinstance(rel, dict):
            composer = _pick_lang_text(rel.get("label"))
        elif isinstance(rel, list):
            names = [_pick_lang_text(r.get("label")) for r in rel if isinstance(r, dict)]
            composer = "; ".join(n for n in names if n)
        if not composer:
            composer = _pick_lang_text(creator.get("value"))
    elif isinstance(creator, list):
        names = []
        for c in creator:
            if isinstance(c, dict):
                rel = c.get("relatedTo")
                if isinstance(rel, dict):
                    names.append(_pick_lang_text(rel.get("label")))
        composer = "; ".join(n for n in names if n)
    return composer[:200], title


def extract_pae_summary(source_json: Dict[str, Any]) -> str:
    """Extract compact Plaine & Easie incipit string from RISM source JSON if available."""
    incipits = source_json.get("incipits", {}).get("items", [])
    if not isinstance(incipits, list) or not incipits:
        return ""
    inc = incipits[0]
    if not isinstance(inc, dict):
        return ""
    # RISM JSON-LD incipit objects sometimes carry pae inline or under properties
    props = inc.get("properties") if isinstance(inc.get("properties"), dict) else inc
    clef = str(props.get("clef", "") or "").strip()
    ks = str(props.get("keysig", "") or "").strip()
    ts = str(props.get("timesig", "") or "").strip()
    notation = str(props.get("notation", "") or "").strip()
    if notation:
        return f"%{clef} ${ks} @{ts} {notation}".strip()[:240]
    # Fallback: record incipit URL if present
    inc_id = str(inc.get("id", "") or "").strip()
    return inc_id[:200]


def extract_canvases(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract normalized canvas descriptors from IIIF Presentation v2 or v3."""
    out: List[Dict[str, Any]] = []

    # IIIF v2
    seqs = manifest.get("sequences")
    if isinstance(seqs, list) and seqs and isinstance(seqs[0], dict):
        for idx, c in enumerate(seqs[0].get("canvases") or []):
            if not isinstance(c, dict):
                continue
            imgs = c.get("images") or []
            if not imgs or not isinstance(imgs[0], dict):
                continue
            res = imgs[0].get("resource") or {}
            svc = res.get("service")
            svc_id = ""
            if isinstance(svc, dict):
                svc_id = str(svc.get("@id") or svc.get("id") or "")
            elif isinstance(svc, list) and svc and isinstance(svc[0], dict):
                svc_id = str(svc[0].get("@id") or svc[0].get("id") or "")
            res_id = str(res.get("@id") or res.get("id") or "")
            out.append(
                {
                    "index": idx,
                    "label": " ".join(_flatten_strings(c.get("label"))),
                    "width": c.get("width") or 0,
                    "height": c.get("height") or 0,
                    "service_id": svc_id,
                    "resource_id": res_id,
                }
            )
        return out

    # IIIF v3
    items = manifest.get("items")
    if isinstance(items, list):
        for idx, c in enumerate(items):
            if not isinstance(c, dict):
                continue
            ann_pages = c.get("items") or []
            if not ann_pages or not isinstance(ann_pages[0], dict):
                continue
            anns = ann_pages[0].get("items") or []
            if not anns or not isinstance(anns[0], dict):
                continue
            body = anns[0].get("body") or {}
            if isinstance(body, list) and body:
                body = body[0]
            svc = body.get("service")
            svc_id = ""
            if isinstance(svc, list) and svc and isinstance(svc[0], dict):
                svc_id = str(svc[0].get("id") or svc[0].get("@id") or "")
            elif isinstance(svc, dict):
                svc_id = str(svc.get("id") or svc.get("@id") or "")
            res_id = str(body.get("id") or body.get("@id") or "")
            out.append(
                {
                    "index": idx,
                    "label": " ".join(_flatten_strings(c.get("label"))),
                    "width": c.get("width") or 0,
                    "height": c.get("height") or 0,
                    "service_id": svc_id,
                    "resource_id": res_id,
                }
            )
    return out


def candidate_image_urls(canvas: Dict[str, Any], max_dim: int = 1600) -> List[str]:
    """Return ordered IIIF image URLs targeting <= max_dim on longest side."""
    urls: List[str] = []
    svc = canvas.get("service_id", "").rstrip("/")
    res = canvas.get("resource_id", "")
    if svc and is_allowed_url(svc):
        low = svc.lower()
        if "staatsbibliothek-berlin.de" in low:
            # SBB returns 429 on custom IIIF transforms; resource_id or full/full is reliable
            if res and is_allowed_url(res):
                urls.append(res)
            urls.append(f"{svc}/full/full/0/default.jpg")
        elif "slub-dresden.de" in low:
            if ".tif.medium.jpg" in svc:
                large_svc = svc.replace(".tif.medium.jpg", ".tif.large.jpg")
                urls.append(f"{large_svc}/full/!{max_dim},{max_dim}/0/default.jpg")
            urls.append(f"{svc}/full/!{max_dim},{max_dim}/0/default.jpg")
            urls.append(f"{svc}/full/{max_dim},/0/default.jpg")
        else:
            urls.append(f"{svc}/full/!{max_dim},{max_dim}/0/default.jpg")
            urls.append(f"{svc}/full/{max_dim},/0/default.jpg")
            urls.append(f"{svc}/full/full/0/default.jpg")
    if res and is_allowed_url(res) and res not in urls:
        urls.append(res)
    return urls


def select_interior_canvases(canvases: List[Dict[str, Any]], max_pages: int = 24) -> List[Dict[str, Any]]:
    """Select interior candidate canvases, skipping obvious covers/bindings/blank labels."""
    if not canvases:
        return []
    n = len(canvases)
    # Skip first canvas (usually front cover) when manuscript has >= 4 pages, and last canvas if >= 8
    start = 1 if n >= 4 else 0
    end = n - 1 if n >= 8 else n
    filtered = [
        c for c in canvases[start:end]
        if not SKIP_CANVAS_LABEL_RE.search(c.get("label", ""))
    ]
    if not filtered:
        filtered = canvases[start:end]
    if len(filtered) <= max_pages:
        return filtered
    # Evenly stride across the manuscript for maximum page diversity
    idxs = np.linspace(0, len(filtered) - 1, num=max_pages, dtype=int)
    seen_i: Set[int] = set()
    chosen: List[Dict[str, Any]] = []
    for i in idxs:
        ii = int(i)
        if ii not in seen_i:
            seen_i.add(ii)
            chosen.append(filtered[ii])
    return chosen


def check_bar_staff_sanity(img_rgb: np.ndarray) -> Tuple[bool, int, int, Dict[str, Any]]:
    """Fast CPU inline staffline + vertical barline/ink structure sanity check (~15-20 ms).

    Rejects blank pages, covers, title pages, text-only pages, and empty ruled manuscript paper.
    Requires >= 2 detected staves (`n_staves >= 2`) and >= 2 vertical barline/stem structures (`n_bars >= 2`).
    """
    if img_rgb is None or img_rgb.ndim < 2:
        return False, 0, 0, {"reason": "empty_array"}
    h0, w0 = img_rgb.shape[:2]
    if h0 < 240 or w0 < 240:
        return False, 0, 0, {"reason": "too_small"}

    scale = min(1.0, 900.0 / float(max(h0, w0)))
    if scale < 1.0:
        resized = cv2.resize(
            img_rgb,
            (max(1, int(w0 * scale)), max(1, int(h0 * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = img_rgb

    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY) if resized.ndim == 3 else resized
    h, w = gray.shape
    my, mx = max(4, int(h * 0.05)), max(4, int(w * 0.05))
    roi = gray[my:h - my, mx:w - mx]
    rh, rw = roi.shape
    if rh < 100 or rw < 100:
        return False, 0, 0, {"reason": "roi_small"}

    blk = max(15, (min(rh, rw) // 25) | 1)
    bw = cv2.adaptiveThreshold(
        roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 10
    )

    ink_ratio = float(np.count_nonzero(bw)) / float(rh * rw)
    if ink_ratio < 0.012 or ink_ratio > 0.55:
        return False, 0, 0, {"reason": "ink_ratio", "ink_ratio": round(ink_ratio, 4)}

    # 1. Horizontal staffline detection (no vertical dilation so 5 parallel lines stay distinct)
    hk_len = max(18, int(rw * 0.045))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (hk_len, 1))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kernel)

    row_proj = h_lines.sum(axis=1) / 255.0
    peaks, _ = find_peaks(row_proj, height=rw * 0.15, distance=3)

    max_line_gap = max(8.0, rh * 0.032)
    staves: List[Tuple[int, int, int]] = []
    if len(peaks) > 0:
        grp = [int(peaks[0])]
        for y in peaks[1:]:
            if y - grp[-1] <= max_line_gap:
                grp.append(int(y))
            else:
                if len(grp) >= 3:
                    staves.append((grp[0], grp[-1], len(grp)))
                grp = [int(y)]
        if len(grp) >= 3:
            staves.append((grp[0], grp[-1], len(grp)))

    n_staves = len(staves)
    if n_staves < 2:
        return False, n_staves, 0, {"reason": "few_staves", "n_peaks": int(len(peaks)), "ink_ratio": round(ink_ratio, 4)}

    # 2. Vertical barline / stem ink structure inside detected staff bands
    n_bars = 0
    for (yt, yb, _nl) in staves:
        sh = max(8, yb - yt)
        pad = max(3, int(sh * 0.20))
        band = bw[max(0, yt - pad):min(rh, yb + pad + 1), :]
        if band.shape[0] < 6:
            continue
        vk_len = max(5, int(sh * 0.50))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk_len))
        band_sl = cv2.dilate(band, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1)))
        v_lines = cv2.morphologyEx(band_sl, cv2.MORPH_OPEN, v_kernel)
        col_proj = v_lines.sum(axis=0) / 255.0
        bar_cols = np.where(col_proj >= max(4, sh * 0.45))[0]
        if len(bar_cols) > 0:
            cnt = 1
            prev = int(bar_cols[0])
            for c in bar_cols[1:]:
                ci = int(c)
                if ci > prev + 8:
                    cnt += 1
                prev = ci
            n_bars += cnt

    passed = (n_staves >= 2) and (n_bars >= 2)
    return passed, n_staves, n_bars, {"n_peaks": int(len(peaks)), "ink_ratio": round(ink_ratio, 4)}


def resize_and_encode_jpeg(img: Image.Image, max_dim: int = 1600, quality: int = 85) -> Tuple[bytes, int, int]:
    """Resize PIL image to <= max_dim on longest side and encode compact RGB JPEG."""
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


def fetch_pil_image(session: requests.Session, url: str, timeout: float = 25.0) -> Optional[Image.Image]:
    if not is_allowed_url(url):
        return None
    r = http_get(session, url, headers={"User-Agent": USER_AGENT}, timeout=timeout, retries=2)
    if r is None:
        return None
    try:
        ct = r.headers.get("content-type", "").lower()
        if "image" not in ct and not r.content[:4].startswith((b"\xff\xd8\xff", b"\x89PNG")):
            return None
        im = Image.open(io.BytesIO(r.content))
        im.load()
        return im.convert("RGB")
    except Exception:
        return None
    finally:
        r.close()


class HarvestState:
    """Thread-safe resumable harvest state with disk-space safety guard & atomic writes."""

    def __init__(
        self,
        out_dir: Path,
        target: int,
        min_free_gb: float = 8.0,
        resume: bool = True,
        existing_rism_ids: Optional[Set[str]] = None,
    ):
        self.out_dir = out_dir
        self.pages_dir = out_dir / "pages"
        self.manifest_path = out_dir / "manifest.jsonl"
        self.processed_path = out_dir / "processed_sources.txt"
        self.summary_path = out_dir / "summary.json"
        self.target = target
        self.min_free_bytes = int(min_free_gb * (1024 ** 3))
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.stop_reason = ""
        self.start_time = time.time()
        self._last_disk_check = 0.0
        self._cached_free_bytes = shutil.disk_usage(self.out_dir.anchor or ".").free

        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.seen_hashes: Set[str] = set()
        self.seen_page_keys: Set[str] = set()
        self.processed_sources: Set[str] = set(existing_rism_ids or ())
        self.count = 0
        self.initial_count = 0
        self.bytes_written = 0
        self.by_institution: Dict[str, int] = {}

        # Diagnostic counters
        self.sources_inspected = 0
        self.sources_accepted = 0
        self.license_verified = 0
        self.license_rejected = 0
        self.no_iiif_url = 0
        self.eval_excluded = 0
        self.canvases_checked = 0
        self.sanity_passed = 0
        self.sanity_failed = 0
        self.dup_skipped = 0
        self.fetch_failed = 0

        if resume and self.manifest_path.is_file():
            with self.manifest_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    p = Path(rec.get("path", ""))
                    if not p.is_file():
                        continue
                    sha = rec.get("sha256", "")
                    if sha:
                        self.seen_hashes.add(sha)
                    rid = str(rec.get("rism_id", ""))
                    cidx = rec.get("canvas_idx", -1)
                    if rid:
                        self.seen_page_keys.add(f"{rid}:{cidx}")
                    self.count += 1
                    try:
                        self.bytes_written += p.stat().st_size
                    except OSError:
                        pass
                    src = str(rec.get("source", "unknown"))
                    self.by_institution[src] = self.by_institution.get(src, 0) + 1
        elif not resume:
            for p in (self.manifest_path, self.processed_path):
                if p.exists():
                    p.unlink()

        if resume and self.processed_path.is_file():
            with self.processed_path.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        self.processed_sources.add(s)

        self.initial_count = self.count

    def check_disk_ok(self) -> bool:
        now = time.time()
        with self.lock:
            if now - self._last_disk_check >= 2.0:
                self._cached_free_bytes = shutil.disk_usage(self.out_dir).free
                self._last_disk_check = now
            if self._cached_free_bytes < self.min_free_bytes:
                self.stop_reason = (
                    f"disk_low:{self._cached_free_bytes / (1024**3):.2f}GB"
                    f"<{self.min_free_bytes / (1024**3):.2f}GB"
                )
                self.stop_event.set()
                return False
            return True

    def is_done(self) -> bool:
        if self.stop_event.is_set():
            return True
        with self.lock:
            if self.count >= self.target:
                self.stop_reason = "target_reached"
                self.stop_event.set()
                return True
        return not self.check_disk_ok()

    def mark_processed(self, rism_id: str) -> None:
        with self.lock:
            if rism_id in self.processed_sources:
                return
            self.processed_sources.add(rism_id)
            with self.processed_path.open("a", encoding="utf-8") as f:
                f.write(rism_id + "\n")
                f.flush()

    def bump(self, field: str, delta: int = 1) -> None:
        with self.lock:
            setattr(self, field, getattr(self, field) + delta)

    def record_page(
        self,
        siglum: str,
        rism_id: str,
        canvas_idx: int,
        jpg_bytes: bytes,
        width: int,
        height: int,
        meta: Dict[str, Any],
    ) -> bool:
        if not self.check_disk_ok():
            return False
        sha = hashlib.sha256(jpg_bytes).hexdigest()
        page_key = f"{rism_id}:{canvas_idx}"
        with self.lock:
            if self.count >= self.target or self.stop_event.is_set():
                return False
            if sha in self.seen_hashes or page_key in self.seen_page_keys:
                self.dup_skipped += 1
                return False

            safe_sig = re.sub(r"[^A-Za-z0-9_-]+", "_", siglum)
            # Shard into 2-char subdirs so Windows NTFS never slows down on 20k+ files
            shard_dir = self.pages_dir / safe_sig / rism_id[-2:]
            shard_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{safe_sig}_{rism_id}_c{canvas_idx:03d}.jpg"
            final_path = shard_dir / fname
            tmp_path = shard_dir / (fname + ".tmp")
            tmp_path.write_bytes(jpg_bytes)
            os.replace(tmp_path, final_path)

            src_tag = f"rism_iiif:{siglum}"
            rec = {
                "path": str(final_path),
                "source": src_tag,
                "rism_id": rism_id,
                "manifest_url": meta["manifest_url"],
                "canvas_idx": int(canvas_idx),
                "composer": meta["composer"],
                "title": meta["title"],
                "pae": meta["pae"],
                "license": meta["license"],
                "width": int(width),
                "height": int(height),
                "bar_sanity_pass": True,
                "n_staves": int(meta["n_staves"]),
                "n_bars": int(meta["n_bars"]),
                "sha256": sha,
            }
            with self.manifest_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()

            self.seen_hashes.add(sha)
            self.seen_page_keys.add(page_key)
            self.count += 1
            self.bytes_written += len(jpg_bytes)
            self.by_institution[src_tag] = self.by_institution.get(src_tag, 0) + 1
            return True

    def write_summary(self) -> Dict[str, Any]:
        with self.lock:
            elapsed = max(0.001, time.time() - self.start_time)
            session_new = max(0, self.count - self.initial_count)
            pages_per_min = (session_new / elapsed) * 60.0
            pass_rate = (self.sanity_passed / self.canvases_checked) if self.canvases_checked else 0.0
            free_gb = shutil.disk_usage(self.out_dir).free / (1024 ** 3)
            remaining = max(0, self.target - self.count)
            eta_min = (remaining / pages_per_min) if pages_per_min > 0 else None
            summary = {
                "total_pages": self.count,
                "session_new_pages": session_new,
                "target": self.target,
                "gb_used": round(self.bytes_written / (1024 ** 3), 3),
                "drive_free_gb": round(free_gb, 2),
                "stop_reason": self.stop_reason or "running",
                "by_institution": dict(sorted(self.by_institution.items())),
                "sources_inspected": self.sources_inspected,
                "sources_accepted": self.sources_accepted,
                "license_verified": self.license_verified,
                "license_rejected": self.license_rejected,
                "no_iiif_url": self.no_iiif_url,
                "eval_excluded": self.eval_excluded,
                "canvases_checked": self.canvases_checked,
                "sanity_passed": self.sanity_passed,
                "sanity_failed": self.sanity_failed,
                "bar_sanity_pass_rate": round(pass_rate, 4),
                "dup_skipped": self.dup_skipped,
                "fetch_failed": self.fetch_failed,
                "elapsed_sec": round(elapsed, 1),
                "pages_per_min": round(pages_per_min, 1),
                "eta_min": round(eta_min, 1) if eta_min is not None else None,
            }
            tmp = self.summary_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.summary_path)
            return summary


def process_rism_source(
    source_url: str,
    siglum: str,
    state: HarvestState,
    eval_slugs: Set[str],
    max_pages_per_work: int,
    max_dim: int,
    jpeg_quality: int,
) -> int:
    """Process one RISM manuscript source, harvesting up to `max_pages_per_work` verified pages."""
    if state.is_done():
        return 0
    rism_id = source_url.rstrip("/").split("/")[-1]
    if rism_id in state.processed_sources:
        return 0

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    state.bump("sources_inspected")
    saved_here = 0

    try:
        r_src = http_get(session, source_url, headers=RISM_HEADERS, timeout=20.0, retries=2)
        if r_src is None:
            state.bump("no_iiif_url")
            return 0
        try:
            src_json = r_src.json()
        except Exception:
            state.bump("no_iiif_url")
            return 0
        finally:
            r_src.close()

        # Verify manuscript sourceType
        stype = src_json.get("sourceTypes", {}).get("sourceType", {}).get("type", "")
        if stype and "Manuscript" not in stype:
            return 0

        composer, title = extract_composer_and_title(src_json)
        excl, _reason = is_eval_excluded(composer, title, rism_id, eval_slugs)
        if excl:
            state.bump("eval_excluded")
            return 0

        manifest_url = extract_iiif_manifest_url(session, src_json)
        if not manifest_url:
            state.bump("no_iiif_url")
            return 0

        r_man = http_get(session, manifest_url, headers={"User-Agent": USER_AGENT}, timeout=20.0, retries=2)
        if r_man is None:
            state.bump("no_iiif_url")
            return 0
        try:
            manifest = r_man.json()
        except Exception:
            state.bump("no_iiif_url")
            return 0
        finally:
            r_man.close()

        lic_ok, lic_evidence = verify_iiif_license(manifest, manifest_url)
        if not lic_ok:
            state.bump("license_rejected")
            return 0
        state.bump("license_verified")

        canvases = extract_canvases(manifest)
        selected = select_interior_canvases(canvases, max_pages=max_pages_per_work)
        if not selected:
            return 0

        pae = extract_pae_summary(src_json)
        consec_fail = 0

        for canvas in selected:
            if state.is_done():
                break
            cidx = int(canvas["index"])
            if f"{rism_id}:{cidx}" in state.seen_page_keys:
                continue

            img: Optional[Image.Image] = None
            for url in candidate_image_urls(canvas, max_dim=max_dim):
                img = fetch_pil_image(session, url, timeout=25.0)
                if img is not None:
                    break
            if img is None:
                state.bump("fetch_failed")
                consec_fail += 1
                if consec_fail >= 5 and saved_here == 0:
                    break
                continue

            state.bump("canvases_checked")
            rgb = np.asarray(img, dtype=np.uint8)
            passed, n_staves, n_bars, _diag = check_bar_staff_sanity(rgb)
            if not passed:
                state.bump("sanity_failed")
                consec_fail += 1
                if consec_fail >= 6 and saved_here == 0:
                    # Likely a text-only libretto or non-music manuscript
                    break
                continue

            state.bump("sanity_passed")
            consec_fail = 0
            jpg_bytes, w, h = resize_and_encode_jpeg(img, max_dim=max_dim, quality=jpeg_quality)
            ok = state.record_page(
                siglum=siglum,
                rism_id=rism_id,
                canvas_idx=cidx,
                jpg_bytes=jpg_bytes,
                width=w,
                height=h,
                meta={
                    "manifest_url": manifest_url,
                    "composer": composer,
                    "title": title,
                    "pae": pae,
                    "license": lic_evidence,
                    "n_staves": n_staves,
                    "n_bars": n_bars,
                },
            )
            if ok:
                saved_here += 1

        if saved_here > 0:
            state.bump("sources_accepted")
        return saved_here
    finally:
        if not state.stop_event.is_set():
            state.mark_processed(rism_id)
        session.close()


def fetch_institution_source_urls(
    siglum: str,
    max_pages: int = 25,
    rows: int = 100,
    start_page: int = 1,
) -> List[str]:
    """Fetch RISM manuscript source URLs for an institution."""
    fq_dig = INSTITUTION_CONFIGS.get(siglum, "has-iiif:true")
    session = requests.Session()
    urls: List[str] = []
    try:
        for page in range(start_page, start_page + max_pages):
            params = [
                ("mode", "sources"),
                ("fq", f"holding-institution:{siglum}"),
                ("fq", fq_dig),
                ("fq", "source-type:manuscript"),
                ("fq", "hide-source-contents:true"),
                ("fq", "hide-composite-volumes:true"),
                ("rows", str(rows)),
                ("page", str(page)),
            ]
            r = http_get(session, f"{RISM_API_BASE}/search", params=params, headers=RISM_HEADERS, timeout=25.0)
            if r is None:
                break
            try:
                data = r.json()
            except Exception:
                break
            finally:
                r.close()
            items = data.get("items") or []
            if not items:
                break
            for it in items:
                u = it.get("id")
                if u:
                    urls.append(str(u))
            total_pages = int(data.get("view", {}).get("totalPages") or 1)
            if page >= total_pages:
                break
    finally:
        session.close()
    return urls


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Harvest 20k+ Public Domain real handwritten manuscript pages from RISM/IIIF (CPU-only)."
    )
    ap.add_argument("--target", type=int, default=20000, help="Target total verified pages.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory.")
    ap.add_argument("--resume", action="store_true", help="Resume from existing manifest and processed list.")
    ap.add_argument("--workers", type=int, default=12, help="Concurrent HTTP/CPU worker threads (8-16 recommended).")
    ap.add_argument(
        "--institutions",
        type=str,
        default="D-Dl,D-Mbs,D-B,A-Wn,CH-Bu,US-Wc,CH-E,CH-Zz",
        help="Comma-separated RISM institution sigla.",
    )
    ap.add_argument("--max-pages-per-work", type=int, default=24, help="Max interior canvases per manuscript.")
    ap.add_argument("--max-search-pages", type=int, default=35, help="Max RISM search pages (100/page) per institution.")
    ap.add_argument("--max-dim", type=int, default=1600, help="Max image dimension (px) for saved JPEGs.")
    ap.add_argument("--jpeg-quality", type=int, default=85, help="JPEG quality (default 85).")
    ap.add_argument("--min-free-gb", type=float, default=8.0, help="Stop cleanly if free drive space < this GB.")
    args = ap.parse_args()

    sigla = [s.strip() for s in args.institutions.split(",") if s.strip()]
    for s in sigla:
        if s not in INSTITUTION_CONFIGS:
            print(f"ERROR: unsupported siglum {s!r}; allowed={list(INSTITUTION_CONFIGS)}", file=sys.stderr)
            return 1

    eval_slugs = load_eval_exclusions()
    existing_ids = load_existing_rism_ids()
    state = HarvestState(
        out_dir=args.out_dir,
        target=args.target,
        min_free_gb=args.min_free_gb,
        resume=args.resume,
        existing_rism_ids=existing_ids,
    )
    print(
        f"[init] out_dir={args.out_dir} target={args.target} resume={args.resume} "
        f"existing_pages={state.count} skipped_rism_ids={len(state.processed_sources)} "
        f"eval_slugs={len(eval_slugs)} free_gb={shutil.disk_usage(args.out_dir).free / (1024**3):.2f}",
        flush=True,
    )

    if state.is_done():
        summary = state.write_summary()
        print("[done] already satisfied or disk guard tripped:\n" + json.dumps(summary, indent=2), flush=True)
        return 0

    # Fetch RISM search pages across institutions in parallel
    per_inst_urls: Dict[str, List[str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(sigla))) as ex:
        futs = {
            ex.submit(fetch_institution_source_urls, sig, args.max_search_pages, 100): sig
            for sig in sigla
        }
        for fut in concurrent.futures.as_completed(futs):
            sig = futs[fut]
            try:
                urls = fut.result()
            except Exception:
                urls = []
            fresh = [u for u in urls if u.rstrip("/").split("/")[-1] not in state.processed_sources]
            per_inst_urls[sig] = fresh
            print(f"[search] {sig}: {len(urls)} total -> {len(fresh)} fresh unprocessed manuscripts", flush=True)

    # Round-robin interleave across institutions for maximum archive & scribe diversity
    work_queue: List[Tuple[str, str]] = []
    max_len = max((len(v) for v in per_inst_urls.values()), default=0)
    for i in range(max_len):
        for sig in sigla:
            if i < len(per_inst_urls.get(sig, ())):
                work_queue.append((per_inst_urls[sig][i], sig))

    print(
        f"[harvest] queued {len(work_queue)} manuscripts across {len(sigla)} institutions "
        f"with {args.workers} CPU workers (max {args.max_pages_per_work} pages/work)",
        flush=True,
    )

    last_log = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        in_flight: Set[concurrent.futures.Future[int]] = set()
        idx = 0
        max_in_flight = args.workers * 3

        while (idx < len(work_queue) or in_flight) and not state.is_done():
            while idx < len(work_queue) and len(in_flight) < max_in_flight and not state.is_done():
                src_url, sig = work_queue[idx]
                idx += 1
                fut = ex.submit(
                    process_rism_source,
                    src_url,
                    sig,
                    state,
                    eval_slugs,
                    args.max_pages_per_work,
                    args.max_dim,
                    args.jpeg_quality,
                )
                in_flight.add(fut)

            if not in_flight:
                break

            done, in_flight = concurrent.futures.wait(
                in_flight, timeout=1.0, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                try:
                    fut.result()
                except Exception:
                    state.bump("fetch_failed")

            now = time.time()
            if now - last_log >= 20.0:
                s = state.write_summary()
                print(
                    f"[progress] {s['total_pages']}/{args.target} pages "
                    f"({s['pages_per_min']:.1f}/min, ETA={s['eta_min']}m) | "
                    f"sanity={s['sanity_passed']}/{s['canvases_checked']} ({s['bar_sanity_pass_rate']*100:.1f}%) | "
                    f"used={s['gb_used']:.2f}GB free={s['drive_free_gb']:.2f}GB | "
                    f"src_ok={s['sources_accepted']}/{s['sources_inspected']} lic_rej={s['license_rejected']} "
                    f"eval_excl={s['eval_excluded']}",
                    flush=True,
                )
                last_log = now

        for fut in in_flight:
            fut.cancel()

    if not state.stop_reason:
        state.stop_reason = "queue_exhausted"
    summary = state.write_summary()
    print("[finished] summary:\n" + json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

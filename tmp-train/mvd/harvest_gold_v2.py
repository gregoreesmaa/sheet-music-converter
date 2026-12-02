#!/usr/bin/env python3
"""Targeted Bidirectional Real-HW & Digital Score GOLD-Match Harvester & Promoter (v2).

100% CPU + Network ONLY (zero torch/CUDA imports, CUDA_VISIBLE_DEVICES="").
Zero bytes on C: — all outputs, caches, and temp files go under D:\\tmp\\hw_gold_harvest_v2\\.

Commercial-Clean Hygiene (ABSOLUTE):
  - Allowed HW archives: SLUB Dresden (slub-dresden.de), SBB Berlin (staatsbibliothek-berlin.de),
    BSB Munich (digitale-sammlungen.de), ONB Vienna (onb.ac.at), Library of Congress (loc.gov),
    Bach Digital (bach-digital.de), Morgan Library (themorgan.org), Swedish/Swiss RISM PDM/CC0.
  - HARD BLOCKED: Gallica/BnF, CVC-MUSCIMA, openewld, polona.pl, e-manuscripta.ch,
    commons.wikimedia.org, archive.org, and ANY CC-BY-NC / InC / ND IIIF manifest.
  - Digital scores: OpenScore Lieder (CC0), OpenScore StringQuartets (CC0),
    NIFC Chopin (CC0/PDM), PDMX (publicdomain / cc-zero ONLY).
  - Global EvalBlocklist: strict exclusion of ALL 45 suite31_hw + 117 NorthStar v0.1/v0.2 works
    via EvalLeakageGuard + 64-token content window check.

Pipeline stages (subcommands):
  1. index-digital   Build unified commercial-clean classical digital catalog.
  2. fetch-rism      Query RISM Online API for digitized PDM/CC0/CC-BY manuscripts matching
                     our digital catalog and download verified music canvases.
  3. match-and-slice Match fetched + clean hw-corpus-50k manuscripts to digital scores,
                     extract needed PDMX .mxl files, and run modelfree_slicer.py (Stages 2-3).
  4. promote-full    Re-export accepted pages with native `assembly-serialize.exe bekern --full`,
                     verify 0-eval-overlap (including 64-tok window), write
                     `manifest_gold_promoted.jsonl`, and render `gold_eyeball_montage.png`.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TEMP", r"D:\tmp\rerender_full\tmp")
os.environ.setdefault("TMP", r"D:\tmp\rerender_full\tmp")
os.environ.setdefault("HF_HOME", r"D:\tmp\rerender_full\cache\hf_home")

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import requests

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[2]
MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import harvest_rism_iiif_50k as hr50  # noqa: E402
import match_rism_20k_gold as mr  # noqa: E402
import modelfree_slicer as mfs  # noqa: E402
import promote_gold_v25_to_iter16c as prom  # noqa: E402

DEFAULT_OUT_DIR = Path(r"D:\tmp\hw_gold_harvest_v2")
DEFAULT_PDMX_CSV = Path(r"D:\tmp\rism-20k-gold-v25\PDMX.csv")
DEFAULT_PDMX_MXL_TAR = Path(r"D:\tmp\corpus10x\pdmx\mxl.tar.gz")
ASER_BIN = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / "assembly-serialize.exe"
)

# Strictly allowed commercial-clean HW archive hosts (NO Gallica, NO Polona, NO e-manuscripta, NO IA, NO Wikimedia)
STRICT_ALLOWED_HOSTS: Tuple[str, ...] = (
    "slub-dresden.de",
    "staatsbibliothek-berlin.de",
    "digitale-sammlungen.de",
    "onb.ac.at",
    "loc.gov",
    "bach-digital.de",
    "themorgan.org",
    "alvin-portal.org",
    "musikverket.se",
    "kb.se",
    "rism-ch.org",
)

STRICT_BLOCKED_HOSTS: Tuple[str, ...] = (
    "gallica.bnf.fr",
    "bnf.fr",
    "polona.pl",
    "polona2.pl",
    "zas.bn.org.pl",
    "e-manuscripta.ch",
    "wikimedia.org",
    "archive.org",
)

STRICT_ACCEPT_LICENSES: Tuple[re.Pattern[str], ...] = (
    re.compile(r"creativecommons\.org/publicdomain/mark/1\.0", re.I),
    re.compile(r"public domain mark\s*1\.0", re.I),
    re.compile(r"\bpdm\s*1\.0\b", re.I),
    re.compile(r"rightsstatements\.org/vocab/pdm/", re.I),
    re.compile(r"creativecommons\.org/publicdomain/zero/1\.0", re.I),
    re.compile(r"\bcc0\b", re.I),
    re.compile(r"creativecommons\.org/licenses/by/4\.0", re.I),
    re.compile(r"\bcc[- ]by\s*4\.0\b", re.I),
    re.compile(r"no copyright\s*[-–]\s*united states", re.I),
    re.compile(r"rightsstatements\.org/vocab/noc-us/", re.I),
    re.compile(r"public domain", re.I),
)

# Explicit extra eval work-ID patterns (defense-in-depth on top of EvalLeakageGuard)
EXTRA_EVAL_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bk\.?\s*v?\.?\s*(?:387|421|458|464)\b", re.I),
    re.compile(r"\bd\.?\s*810\b", re.I),
    re.compile(r"cornelius.*botschaft|botschaft.*cornelius", re.I),
    re.compile(r"\bhensel\b", re.I),
    re.compile(r"mendelssohn.*herbstlied|herbstlied.*mendelssohn", re.I),
    re.compile(r"\bdebussy\b", re.I),
    re.compile(r"mozart[-_ ]k(?:387|421|458|464)", re.I),
    re.compile(r"schubert[-_ ]d810", re.I),
)

# Scoring hints that strongly indicate a 1-staff instrumental partbook (skip for multi-staff scores)
SINGLE_PART_PAT = re.compile(
    r"\b(?:1\s*part|vl\s*1\b(?!.*vl\s*2)|violino\s*(?:i|1|primo)\b(?!.*(?:ii|2|secondo|pf|cemb|basso))|vlc\b(?!.*vl)|fl\s*1\b(?!.*pf))\b",
    re.I,
)

# Priority composers for RISM Online targeted search (highest overlap with PD digital corpora)
TARGET_COMPOSERS: Tuple[str, ...] = (
    "bach",
    "mozart",
    "beethoven",
    "chopin",
    "handel",
    "haydn",
    "schubert",
    "schumann",
    "brahms",
    "mendelssohn",
)

# Priority order for continuation-canvas expansion (multi-staff quartets & Bach/Mozart/Handel/Beethoven first)
CONTINUATION_PRIORITY_COMPOSERS: Tuple[str, ...] = (
    "mozart",
    "bach",
    "handel",
    "beethoven",
    "haydn",
    "schubert",
    "chopin",
    "schumann",
    "brahms",
    "mendelssohn",
)

COMPOSER_FULL_NAME: Dict[str, str] = {
    "bach": "Bach",
    "mozart": "Mozart",
    "beethoven": "Beethoven",
    "chopin": "Chopin",
    "handel": "Handel",
    "haydn": "Haydn",
    "schubert": "Schubert",
    "schumann": "Schumann",
    "brahms": "Brahms",
    "mendelssohn": "Mendelssohn",
}


def is_strict_allowed_url(url: str) -> bool:
    if not url:
        return False
    low = url.lower()
    if any(b in low for b in STRICT_BLOCKED_HOSTS):
        return False
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return False
    return any(host == h or host.endswith("." + h) for h in STRICT_ALLOWED_HOSTS)


def is_eval_blocked(text: str, guards: Sequence[Tuple[str, Any]]) -> bool:
    if not text:
        return False
    blocked, _ = mfs.check_eval_overlap({"title": text, "work_id": text}, guards)
    if blocked:
        return True
    for pat in EXTRA_EVAL_PATTERNS:
        if pat.search(text):
            return True
    return False


def verify_strict_iiif_license(manifest: Dict[str, Any], manifest_url: str) -> Tuple[bool, str]:
    """Strictly verify PDM 1.0 / CC0 / CC-BY 4.0 / US PD (ZERO NC / InC / ND / Gallica)."""
    if not is_strict_allowed_url(manifest_url):
        return False, f"disallowed_host:{manifest_url}"

    candidates: List[str] = []
    for key in ("license", "rights", "attribution", "requiredStatement"):
        if key in manifest:
            candidates.extend(hr50._flatten_strings(manifest[key]))
    seqs = manifest.get("sequences")
    if isinstance(seqs, list) and seqs and isinstance(seqs[0], dict):
        for key in ("license", "rights", "attribution"):
            if key in seqs[0]:
                candidates.extend(hr50._flatten_strings(seqs[0][key]))
    meta = manifest.get("metadata")
    if isinstance(meta, list):
        for entry in meta:
            if not isinstance(entry, dict):
                continue
            lbl = " ".join(hr50._flatten_strings(entry.get("label"))).lower()
            if any(k in lbl for k in ("license", "lizenz", "rights", "rechte", "copyright", "nutzung")):
                candidates.extend(hr50._flatten_strings(entry.get("value")))

    joined = " | ".join(candidates)
    if not joined:
        # Library of Congress / Morgan / SLUB sometimes omit license field on known PD pre-1900 MSS
        host = (urlparse(manifest_url).hostname or "").lower()
        if host.endswith("loc.gov"):
            return True, "PD (LoC)"
        return False, "no_license_metadata"

    for pat in hr50.REJECT_LICENSE_PATTERNS:
        m = pat.search(joined)
        if m:
            return False, f"rejected_license:{m.group(0)}"

    for pat in STRICT_ACCEPT_LICENSES:
        m = pat.search(joined)
        if m:
            return True, m.group(0)

    return False, f"unrecognized_license:{joined[:120]}"


def extract_strict_iiif_url(session: requests.Session, source_json: Dict[str, Any]) -> Optional[str]:
    """Extract a strictly allowlisted IIIF manifest URL from a RISM JSON-LD source."""
    ext_items = source_json.get("externalResources", {}).get("items", [])
    if not isinstance(ext_items, list):
        return None

    for item in ext_items:
        url = str(item.get("url", "")).strip()
        rtype = str(item.get("resourceType", ""))
        if not url:
            continue
        if ("IIIFManifest" in rtype or "iiif" in url.lower() or "manifest" in url.lower()) and is_strict_allowed_url(url):
            return url

    for item in ext_items:
        url = str(item.get("url", "")).strip()
        if not url:
            continue
        low = url.lower()
        if any(b in low for b in STRICT_BLOCKED_HOSTS):
            continue

        # SLUB Dresden
        if "slub-dresden.de" in low:
            m = re.search(r"/id(\d+)", url)
            if m:
                cand = f"https://iiif.slub-dresden.de/iiif/2/{m.group(1)}/manifest.json"
                if is_strict_allowed_url(cand):
                    return cand

        # BSB Munich
        if "bsb" in low and ("digitale-sammlungen.de" in low or "mdz-nbn-resolving.de" in low):
            m = re.search(r"(bsb\d{6,})", low)
            if m:
                cand = f"https://api.digitale-sammlungen.de/iiif/presentation/v2/{m.group(1)}/manifest"
                if is_strict_allowed_url(cand):
                    return cand

        # SBB Berlin
        if "staatsbibliothek-berlin.de" in low:
            m = re.search(r"PPN=?(PPN[A-Za-z0-9]+|[0-9]{7,}[0-9Xx]?)", url)
            if not m:
                r = hr50.http_get(session, url, timeout=12.0, retries=1, allow_redirects=True)
                if r is not None:
                    final_url = r.url
                    r.close()
                    m = re.search(r"PPN=?(PPN[A-Za-z0-9]+|[0-9]{7,}[0-9Xx]?)", final_url)
            if m:
                ppn = m.group(1)
                if not ppn.upper().startswith("PPN"):
                    ppn = "PPN" + ppn
                cand = f"https://content.staatsbibliothek-berlin.de/dc/{ppn}/manifest"
                if is_strict_allowed_url(cand):
                    return cand

        # ONB Vienna
        if "onb.ac.at" in low and "/dtl/" in low:
            r = hr50.http_get(session, url, timeout=12.0, retries=1, allow_redirects=True)
            if r is not None:
                m = re.search(r"https?://iiif\.onb\.ac\.at/presentation/[^\s\"'<>]+/manifest", r.text)
                r.close()
                if m and is_strict_allowed_url(m.group(0)):
                    return m.group(0)

        # Library of Congress
        if "loc.gov/item/" in low:
            m = re.search(r"loc\.gov/item/([^/?#]+)", url, re.I)
            if m:
                cand = f"https://www.loc.gov/item/{m.group(1)}/manifest.json"
                if is_strict_allowed_url(cand):
                    return cand

        # Bach Digital
        if "bach-digital.de" in low:
            m = re.search(r"BachDigitalSource_derivate_(\d+)", url)
            if m:
                cand = f"https://www.bach-digital.de/api/iiif/presentation/v2/BachDigitalSource_derivate_{m.group(1)}/manifest"
                if is_strict_allowed_url(cand):
                    return cand

    return None


def catalog_key_to_rism_query(composer: str, cat_key: str) -> str:
    """Convert ('bach', 'bwv:846') -> 'Bach BWV 846', ('mozart', 'kv:331') -> 'Mozart KV 331', etc."""
    cname = COMPOSER_FULL_NAME.get(composer, composer.title())
    parts = cat_key.split(":")
    prefix = parts[0]
    if prefix == "bwv" and len(parts) >= 2:
        return f"Bach BWV {parts[1]}"
    if prefix == "kv" and len(parts) >= 2:
        return f"Mozart KV {parts[1]}"
    if prefix == "hwv" and len(parts) >= 2:
        return f"Handel HWV {parts[1]}"
    if prefix == "d" and len(parts) >= 2:
        return f"Schubert D {parts[1]}"
    if prefix == "hob" and len(parts) >= 3:
        return f"Haydn Hob {parts[1]} {parts[2]}"
    if prefix == "op" and len(parts) >= 2:
        if len(parts) >= 3:
            return f"{cname} op. {parts[1]} no. {parts[2]}"
        return f"{cname} op. {parts[1]}"
    if prefix == "woo" and len(parts) >= 2:
        return f"{cname} WoO {parts[1]}"
    return f"{cname} {cat_key.replace(':', ' ')}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Stage 1: Index Commercial-Clean Digital Scores
# ---------------------------------------------------------------------------

def cmd_index_digital(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    guard = mfs.build_combined_leakage_guards()

    catalog: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    counts = Counter()

    # 1. OpenScore Lieder (CC0-1.0)
    lieder_root = Path(r"D:\tmp\openscore-lieder")
    if lieder_root.is_dir():
        for mxl in sorted(lieder_root.rglob("*.mxl")):
            rel = str(mxl.relative_to(lieder_root))
            if is_eval_blocked(rel, guard):
                counts["eval_blocked"] += 1
                continue
            comp = mr.extract_composer(rel.replace("_", " "))
            cats = mr.extract_catalog_keys(rel.replace("_", " "))
            if comp in TARGET_COMPOSERS and cats:
                for ck in cats:
                    key = f"{comp}|{ck}"
                    catalog[key].append({
                        "corpus": "openscore_lieder",
                        "license": "CC0-1.0",
                        "composer": comp,
                        "catalog_key": ck,
                        "path": str(mxl),
                        "title": mxl.parent.name.replace("_", " "),
                        "expected_staves": 3,
                    })
                counts["openscore_lieder"] += 1

    # 2. OpenScore StringQuartets (CC0-1.0)
    sq_root = Path(r"D:\tmp\openscore-sq-repo")
    if sq_root.is_dir():
        for mxl in sorted(sq_root.rglob("*.mxl")):
            rel = str(mxl.relative_to(sq_root))
            if is_eval_blocked(rel, guard):
                counts["eval_blocked"] += 1
                continue
            comp = mr.extract_composer(rel.replace("_", " "))
            cats = mr.extract_catalog_keys(rel.replace("_", " "))
            if comp in TARGET_COMPOSERS and cats:
                for ck in cats:
                    key = f"{comp}|{ck}"
                    catalog[key].append({
                        "corpus": "openscore_sq",
                        "license": "CC0-1.0",
                        "composer": comp,
                        "catalog_key": ck,
                        "path": str(mxl),
                        "title": mxl.stem.replace("_", " "),
                        "expected_staves": 4,
                    })
                counts["openscore_sq"] += 1

    # 3. NIFC Chopin (CC0/PDM)
    chopin_root = Path(r"D:\tmp\nifc-chopin-repo\kern")
    if chopin_root.is_dir():
        for krn in sorted(chopin_root.rglob("*.krn")):
            rel = str(krn.relative_to(chopin_root))
            if is_eval_blocked(f"chopin {rel}", guard):
                counts["eval_blocked"] += 1
                continue
            # Parse opus from filename like chpn-op28-04.krn or similar
            stem = krn.stem.replace("_", " ").replace("-", " ")
            cats = mr.extract_catalog_keys(stem)
            if not cats:
                m_op = re.search(r"\bop\s*(\d+)(?:\s*(?:no|n)?\s*(\d+))?", stem, re.I)
                if m_op:
                    op_n = int(m_op.group(1))
                    cats.add(f"op:{op_n}")
                    if m_op.group(2):
                        cats.add(f"op:{op_n}:{int(m_op.group(2))}")
            if cats:
                for ck in cats:
                    key = f"chopin|{ck}"
                    catalog[key].append({
                        "corpus": "nifc_chopin",
                        "license": "CC0/PDM",
                        "composer": "chopin",
                        "catalog_key": ck,
                        "path": str(krn),
                        "title": krn.stem,
                        "expected_staves": 2,
                    })
                counts["nifc_chopin"] += 1

    # 4. PDMX (publicdomain / cc-zero ONLY!)
    pdmx_csv = Path(args.pdmx_csv)
    if pdmx_csv.is_file():
        with pdmx_csv.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                lic = (row.get("license") or "").strip().lower()
                if lic not in ("publicdomain", "cc-zero"):
                    continue
                try:
                    n_notes = int(float(row.get("n_notes") or 0))
                    n_tracks = int(float(row.get("n_tracks") or 0))
                except Exception:
                    continue
                if n_notes < 80 or n_tracks < 1 or n_tracks > 6:
                    continue
                txt = f"{row.get('composer_name','')} {row.get('title','')} {row.get('song_name','')} {row.get('subtitle','')}"
                if is_eval_blocked(txt, guard):
                    counts["eval_blocked"] += 1
                    continue
                comp = mr.extract_composer(txt)
                if comp not in TARGET_COMPOSERS:
                    continue
                cats = mr.extract_catalog_keys(txt)
                if not cats:
                    continue
                jpath = (row.get("path") or "").strip()
                # Convert ./data/b/b/Qm....json -> mxl/b/b/Qm....mxl
                m_qm = re.search(r"data/([^/]+/[^/]+/[^/]+)\.json$", jpath)
                if not m_qm:
                    continue
                mxl_member = f"mxl/{m_qm.group(1)}.mxl"
                is_best = (row.get("is_best_unique_arrangement") or "").lower() == "true"
                for ck in cats:
                    key = f"{comp}|{ck}"
                    catalog[key].append({
                        "corpus": "pdmx",
                        "license": lic,
                        "composer": comp,
                        "catalog_key": ck,
                        "mxl_member": mxl_member,
                        "title": (row.get("title") or row.get("song_name") or "")[:180],
                        "n_tracks": n_tracks,
                        "n_notes": n_notes,
                        "is_best": is_best,
                    })
                counts["pdmx"] += 1

    # Sort each key's scores: prefer OpenScore/NIFC first, then PDMX is_best, then highest n_notes, cap at 5 per key
    trimmed: Dict[str, List[Dict[str, Any]]] = {}
    corpus_prio = {"openscore_lieder": 0, "openscore_sq": 0, "nifc_chopin": 0, "pdmx": 1}
    for key, items in catalog.items():
        items.sort(key=lambda x: (corpus_prio.get(x["corpus"], 9), 0 if x.get("is_best") else 1, -int(x.get("n_notes") or 0)))
        trimmed[key] = items[:4]

    out_path = out_dir / "digital_catalog.json"
    mfs.atomic_write_text(out_path, json.dumps(trimmed, indent=2, ensure_ascii=False))
    print(f"[index-digital] Wrote {len(trimmed)} unique (composer, catalog_key) entries to {out_path}")
    print(f"[index-digital] Score counts: {dict(counts)}")
    by_comp = Counter(k.split("|")[0] for k in trimmed)
    print(f"[index-digital] Unique catalog keys by composer: {dict(by_comp.most_common())}")
    return 0


# ---------------------------------------------------------------------------
# Stage 2: Targeted RISM Online API -> PDM/CC0/CC-BY Manuscript Harvester
# ---------------------------------------------------------------------------

def _process_single_rism_source(
    source_url: str,
    target_comp: str,
    target_ck: str,
    pages_dir: Path,
    guard: Sequence[Tuple[str, Any]],
    max_canvases: int = 8,
    max_dim: int = 1800,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Fetch one RISM source JSON-LD, verify license/archive/catalog/scoring, download music canvases."""
    session = requests.Session()
    session.headers.update({"User-Agent": hr50.USER_AGENT})
    try:
        r = hr50.http_get(session, source_url, headers=hr50.RISM_HEADERS, timeout=20.0, retries=2)
        if r is None:
            return "rism_fetch_fail", []
        try:
            src = r.json()
        except Exception:
            return "rism_json_fail", []
        finally:
            r.close()

        rism_id = str(source_url).rstrip("/").split("/")[-1]
        composer, title = hr50.extract_composer_and_title(src)
        full_txt = f"{composer} {title} {rism_id}"
        if is_eval_blocked(full_txt, guard):
            return "eval_blocked", []

        # STRICT composer & catalog parity in RISM metadata (NEVER accept empty/unmatched!)
        r_comp = mr.extract_composer(full_txt)
        r_cats = mr.extract_catalog_keys(full_txt)
        if r_comp != target_comp:
            return "composer_mismatch", []
        base_ck = ":".join(target_ck.split(":")[:2])
        if not r_cats or ((target_ck not in r_cats) and (base_ck not in r_cats)):
            return "catalog_mismatch", []

        # Skip obvious single-instrument partbooks
        if SINGLE_PART_PAT.search(title):
            return "single_part_skip", []

        manifest_url = extract_strict_iiif_url(session, src)
        if not manifest_url:
            return "no_allowed_iiif", []

        rm = hr50.http_get(session, manifest_url, timeout=20.0, retries=2)
        if rm is None:
            return "iiif_fetch_fail", []
        try:
            manifest = rm.json()
        except Exception:
            return "iiif_json_fail", []
        finally:
            rm.close()

        lic_ok, lic_str = verify_strict_iiif_license(manifest, manifest_url)
        if not lic_ok:
            return f"lic_reject:{lic_str[:30]}", []

        canvases = hr50.extract_canvases(manifest)
        if not canvases:
            return "no_canvases", []

        # Skip cover/title pages (start scanning from canvas 0..min(len, 18), keep up to max_canvases music pages)
        host = (urlparse(manifest_url).hostname or "").lower()
        archive = host.split(".")[-2] if "." in host else host
        pae = hr50.extract_pae_summary(src)

        saved_rows: List[Dict[str, Any]] = []
        scan_limit = min(len(canvases), max_canvases + 10)
        for c in canvases[:scan_limit]:
            if len(saved_rows) >= max_canvases:
                break
            cidx = int(c["index"])
            lbl = str(c.get("label") or "").lower()
            if any(w in lbl for w in ("cover", "einband", "umschlag", "deckel", "rücken", "spiegel", "vorsatz", "titel", "title", "leer", "blank", "colorchart", "farbkeil")):
                continue

            # Build IIIF image URL
            svc = str(c.get("service_id") or "").rstrip("/")
            res_id = str(c.get("resource_id") or "")
            if svc:
                img_url = f"{svc}/full/!{max_dim},{max_dim}/0/default.jpg"
            elif res_id:
                img_url = res_id
            else:
                continue

            dst = pages_dir / f"{archive}_{rism_id}_c{cidx + 1:02d}.jpg"
            if dst.is_file() and dst.stat().st_size > 10_000:
                img_rgb = np.array(Image.open(dst).convert("RGB"))
                ok_bar, n_st, n_br, _ = hr50.check_bar_staff_sanity(img_rgb)
                if not ok_bar:
                    continue
                h, w = img_rgb.shape[:2]
            else:
                ri = hr50.http_get(session, img_url, timeout=25.0, retries=2)
                if ri is None and svc:
                    # Fallback IIIF v2 max syntax
                    ri = hr50.http_get(session, f"{svc}/full/{max_dim},/0/default.jpg", timeout=25.0, retries=1)
                if ri is None:
                    continue
                raw = ri.content
                ri.close()
                try:
                    im = Image.open(io.BytesIO(raw)).convert("RGB")
                except Exception:
                    continue
                w, h = im.size
                if max(w, h) > max_dim:
                    sc = float(max_dim) / float(max(w, h))
                    im = im.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.LANCZOS)
                    w, h = im.size
                img_rgb = np.array(im)
                ok_bar, n_st, n_br, _ = hr50.check_bar_staff_sanity(img_rgb)
                if not ok_bar:
                    continue
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                mfs.atomic_write_bytes(dst, buf.getvalue())

            saved_rows.append({
                "path": str(dst),
                "rism_id": rism_id,
                "archive": archive,
                "manifest_url": manifest_url,
                "license": lic_str,
                "canvas_idx": cidx + 1,
                "composer": composer,
                "title": title,
                "pae": pae,
                "target_composer": target_comp,
                "target_catalog_key": target_ck,
                "width": w,
                "height": h,
                "n_staves_est": n_st,
                "n_bars_est": n_br,
            })

        if not saved_rows:
            return "no_music_canvases", []
        return "ok", saved_rows
    finally:
        session.close()


def cmd_fetch_rism(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    cat_path = out_dir / "digital_catalog.json"
    if not cat_path.is_file():
        print(f"Missing {cat_path}; run index-digital first.", file=sys.stderr)
        return 1

    catalog: Dict[str, List[Dict[str, Any]]] = json.loads(cat_path.read_text(encoding="utf-8"))
    guard = mfs.build_combined_leakage_guards()

    ms_dir = out_dir / "manuscripts"
    pages_dir = ms_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ms_dir / "manifest.jsonl"
    queried_path = ms_dir / "queried_keys.txt"

    seen_rism: Set[str] = set()
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                if d.get("rism_id"):
                    seen_rism.add(str(d["rism_id"]))
            except Exception:
                pass

    queried_keys: Set[str] = set()
    if args.resume and queried_path.is_file():
        queried_keys = set(queried_path.read_text(encoding="utf-8").splitlines())

    # Prioritize keys: prefer multi-score canonical keys (most editions in catalog) and interleave composers
    by_comp: Dict[str, List[str]] = defaultdict(list)
    for k, items in catalog.items():
        if k in queried_keys:
            continue
        comp, ck = k.split("|", 1)
        by_comp[comp].append(k)
    for comp in by_comp:
        # Sort by number of digital editions (proxy for famous canonical works!) + OpenScore/NIFC priority
        by_comp[comp].sort(
            key=lambda k: (
                0 if any(x["corpus"] in ("openscore_lieder", "openscore_sq", "nifc_chopin") for x in catalog[k]) else 1,
                -len(catalog[k]),
                -max(int(x.get("n_notes") or 0) for x in catalog[k]),
                k,
            )
        )

    # Round-robin across composers for broad diversity!
    ordered_keys: List[str] = []
    comp_list = [c for c in TARGET_COMPOSERS if by_comp.get(c)]
    idx = 0
    while len(ordered_keys) < args.max_queries:
        added = False
        for c in comp_list:
            if idx < len(by_comp[c]):
                ordered_keys.append(by_comp[c][idx])
                added = True
                if len(ordered_keys) >= args.max_queries:
                    break
        if not added:
            break
        idx += 1

    print(f"[fetch-rism] Querying {len(ordered_keys)} catalog keys (already seen {len(seen_rism)} RISM IDs)...")
    stats = Counter()
    total_saved = 0
    total_works_saved = 0
    lock = threading.Lock()
    search_session = requests.Session()
    search_session.headers.update(hr50.RISM_HEADERS)

    for qi, key in enumerate(ordered_keys, 1):
        comp, ck = key.split("|", 1)
        query_str = catalog_key_to_rism_query(comp, ck)
        params = [
            ("mode", "sources"),
            ("q", query_str),
            ("fq", "source-type:manuscript"),
            ("fq", "has-digital-object:true"),
            ("rows", str(args.rows_per_query)),
            ("page", "1"),
        ]
        r = hr50.http_get(search_session, f"{hr50.RISM_API_BASE}/search", params=params, headers=hr50.RISM_HEADERS, timeout=20.0, retries=2)
        source_urls: List[str] = []
        if r is not None:
            try:
                data_j = r.json()
                for it in (data_j.get("items") or []):
                    u = str(it.get("id") or "").strip()
                    if not u:
                        continue
                    rid = u.rstrip("/").split("/")[-1]
                    if rid in seen_rism:
                        continue
                    # Fast pre-filter on search summary label before fetching full JSON-LD
                    lbl = hr50._pick_lang_text(it.get("label"))
                    if lbl:
                        if is_eval_blocked(lbl, guard):
                            continue
                        if SINGLE_PART_PAT.search(lbl):
                            continue
                        l_cats = mr.extract_catalog_keys(lbl)
                        base_ck = ":".join(ck.split(":")[:2])
                        if l_cats and (ck not in l_cats) and (base_ck not in l_cats):
                            continue
                    source_urls.append(u)
            except Exception:
                pass
            finally:
                r.close()

        # Process up to max_sources_per_query in parallel
        source_urls = source_urls[: args.max_sources_per_query]
        if source_urls:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {
                    ex.submit(
                        _process_single_rism_source,
                        u,
                        comp,
                        ck,
                        pages_dir,
                        guard,
                        args.max_canvases,
                        args.max_dim,
                    ): u
                    for u in source_urls
                }
                for fut in as_completed(futs):
                    u = futs[fut]
                    rid = u.rstrip("/").split("/")[-1]
                    try:
                        status, rows = fut.result()
                    except Exception as exc:
                        status, rows = f"exc:{type(exc).__name__}", []
                    with lock:
                        stats[status] += 1
                        seen_rism.add(rid)
                        if rows:
                            total_works_saved += 1
                            total_saved += len(rows)
                            with manifest_path.open("a", encoding="utf-8") as mf:
                                for row in rows:
                                    mf.write(json.dumps(row, ensure_ascii=False) + "\n")

        with queried_path.open("a", encoding="utf-8") as qf:
            qf.write(key + "\n")

        if qi % 15 == 0 or qi == len(ordered_keys):
            print(
                f"[fetch-rism] {qi}/{len(ordered_keys)} queries | works_saved={total_works_saved} pages_saved={total_saved} | top_status={stats.most_common(5)}",
                flush=True,
            )
        if total_saved >= args.max_pages:
            print(f"[fetch-rism] Reached --max-pages {args.max_pages}, stopping cleanly.")
            break

    search_session.close()
    summary = {
        "queries_run": min(len(ordered_keys), qi if ordered_keys else 0),
        "works_saved": total_works_saved,
        "pages_saved": total_saved,
        "status_counts": dict(stats),
    }
    mfs.atomic_write_text(ms_dir / "fetch_summary.json", json.dumps(summary, indent=2))
    print(f"[fetch-rism] Done: {summary}")
    return 0


def cmd_fetch_rism_bulk(args: argparse.Namespace) -> int:
    """Fast bulk RISM Online IIIF intersection: paginate all has-iiif:true manuscripts
    for our target composers, intersect against digital_catalog.json in memory, and
    download ONLY exact-matched PDM/CC0/CC-BY manuscripts!"""
    out_dir: Path = args.out_dir
    cat_path = out_dir / "digital_catalog.json"
    if not cat_path.is_file():
        print(f"Missing {cat_path}; run index-digital first.", file=sys.stderr)
        return 1

    catalog: Dict[str, List[Dict[str, Any]]] = json.loads(cat_path.read_text(encoding="utf-8"))
    guard = mfs.build_combined_leakage_guards()

    ms_dir = out_dir / "manuscripts"
    pages_dir = ms_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ms_dir / "manifest.jsonl"

    seen_rism: Set[str] = set()
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                if d.get("rism_id"):
                    seen_rism.add(str(d["rism_id"]))
            except Exception:
                pass

    bulk_queries = [
        ("bach", "Bach BWV"),
        ("mozart", "Mozart KV"),
        ("beethoven", "Beethoven op"),
        ("handel", "Handel HWV"),
        ("haydn", "Haydn Hob"),
        ("haydn", "Haydn op"),
        ("schubert", "Schubert D"),
        ("schubert", "Schubert op"),
        ("schumann", "Schumann op"),
        ("brahms", "Brahms op"),
        ("chopin", "Chopin op"),
        ("mendelssohn", "Mendelssohn op"),
    ]

    # Step 1: Fast paginated RISM search (rows=100, has-iiif:true)
    session = requests.Session()
    session.headers.update(hr50.RISM_HEADERS)
    matched_jobs: List[Tuple[str, str, str]] = []  # (source_url, comp, matched_ck)
    seen_urls: Set[str] = set()
    scanned = 0
    for comp, q in bulk_queries:
        for page in range(1, args.max_pages_per_composer + 1):
            params = [
                ("mode", "sources"),
                ("q", q),
                ("fq", "source-type:manuscript"),
                ("fq", "has-iiif:true"),
                ("rows", "100"),
                ("page", str(page)),
            ]
            r = hr50.http_get(session, f"{hr50.RISM_API_BASE}/search", params=params, headers=hr50.RISM_HEADERS, timeout=20.0, retries=2)
            if r is None:
                break
            try:
                dj = r.json()
            except Exception:
                break
            finally:
                r.close()
            items = dj.get("items") or []
            if not items:
                break
            for it in items:
                scanned += 1
                u = str(it.get("id") or "").strip()
                if not u or u in seen_urls:
                    continue
                rid = u.rstrip("/").split("/")[-1]
                if rid in seen_rism:
                    continue
                lbl = hr50._pick_lang_text(it.get("label"))
                if not lbl or is_eval_blocked(lbl, guard) or SINGLE_PART_PAT.search(lbl):
                    continue
                cats = mr.extract_catalog_keys(lbl)
                if not cats:
                    continue
                # Intersect against digital_catalog.json
                hit_ck = None
                for ck in cats:
                    if f"{comp}|{ck}" in catalog:
                        hit_ck = ck
                        break
                    base_ck = ":".join(ck.split(":")[:2])
                    if f"{comp}|{base_ck}" in catalog:
                        hit_ck = base_ck
                        break
                if hit_ck:
                    seen_urls.add(u)
                    matched_jobs.append((u, comp, hit_ck))
            total_pages = int((dj.get("view") or {}).get("totalPages") or 1)
            if page >= total_pages:
                break
    session.close()

    by_c = Counter(c for _, c, _ in matched_jobs)
    print(f"[fetch-rism-bulk] Scanned {scanned} IIIF manuscripts -> {len(matched_jobs)} EXACT catalog hits! By composer: {dict(by_c.most_common())}", flush=True)

    # Step 2: Parallel download of exact-matched IIIF manuscripts
    stats = Counter()
    total_saved = 0
    total_works_saved = 0
    lock = threading.Lock()
    jobs_to_run = matched_jobs[: args.max_works]

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                _process_single_rism_source,
                u,
                comp,
                ck,
                pages_dir,
                guard,
                args.max_canvases,
                args.max_dim,
            ): (u, comp, ck)
            for (u, comp, ck) in jobs_to_run
        }
        done_n = 0
        for fut in as_completed(futs):
            done_n += 1
            try:
                status, rows = fut.result()
            except Exception as exc:
                status, rows = f"exc:{type(exc).__name__}", []
            with lock:
                stats[status] += 1
                if rows:
                    total_works_saved += 1
                    total_saved += len(rows)
                    with manifest_path.open("a", encoding="utf-8") as mf:
                        for row in rows:
                            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                if done_n % 25 == 0 or done_n == len(jobs_to_run):
                    print(
                        f"[fetch-rism-bulk] {done_n}/{len(jobs_to_run)} works | saved_works={total_works_saved} saved_pages={total_saved} | status={stats.most_common(6)}",
                        flush=True,
                    )

    summary = {
        "scanned_iiif": scanned,
        "catalog_hits": len(matched_jobs),
        "processed": len(jobs_to_run),
        "works_saved": total_works_saved,
        "pages_saved": total_saved,
        "status_counts": dict(stats),
    }
    mfs.atomic_write_text(ms_dir / "fetch_bulk_summary.json", json.dumps(summary, indent=2))
    print(f"[fetch-rism-bulk] Done: {summary}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Stage 3: Match & Run modelfree_slicer.py (Stages 2 & 3)
# ---------------------------------------------------------------------------

def _extract_pdmx_members(mxl_tar: Path, members: Set[str], out_mxl_dir: Path) -> Dict[str, Path]:
    """Extract required PDMX .mxl files from mxl.tar.gz into out_mxl_dir (matched by basename)."""
    out_mxl_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Path] = {}
    basename_to_mem: Dict[str, str] = {}
    for mem in members:
        bn = Path(mem).name
        dst = out_mxl_dir / bn
        if dst.is_file() and dst.stat().st_size > 100:
            result[mem] = dst
        else:
            basename_to_mem[bn] = mem
    if not basename_to_mem or not mxl_tar.is_file():
        return result

    print(f"[match-and-slice] Extracting {len(basename_to_mem)} PDMX .mxl files from {mxl_tar}...", flush=True)
    with tarfile.open(mxl_tar, "r:gz") as tf:
        for ti in tf:
            if not ti.isfile():
                continue
            bn = Path(ti.name).name
            if bn in basename_to_mem:
                mem = basename_to_mem.pop(bn)
                fobj = tf.extractfile(ti)
                if fobj is not None:
                    dst = out_mxl_dir / bn
                    mfs.atomic_write_bytes(dst, fobj.read())
                    result[mem] = dst
                    if not basename_to_mem:
                        break
    print(f"[match-and-slice] Extracted {len(result)}/{len(members)} PDMX .mxl files.", flush=True)
    return result


def _count_score_staves(score_path: Path) -> int:
    """Count total staves in a .mxl / .musicxml / .krn score (fast, CPU-only)."""
    ext = score_path.suffix.lower()
    if ext == ".krn":
        try:
            for line in score_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("**"):
                    return sum(1 for tok in line.split("\t") if tok.strip() == "**kern")
        except Exception:
            return 0
        return 0
    try:
        if ext == ".mxl":
            with zipfile.ZipFile(score_path) as zf:
                names = [n for n in zf.namelist() if (n.endswith(".xml") or n.endswith(".musicxml")) and not n.startswith("META-INF")]
                if not names:
                    return 0
                raw = zf.read(names[0])
        else:
            raw = score_path.read_bytes()
        root = ET.fromstring(raw)
        total = 0
        for part in root.findall(".//part"):
            staves_el = part.find(".//attributes/staves")
            if staves_el is not None and (staves_el.text or "").strip().isdigit():
                total += int(staves_el.text.strip())
            else:
                total += 1
        return total
    except Exception:
        return 0


def select_continuation_canvases(
    ms_rows: Sequence[Dict[str, Any]],
    *,
    min_canvas: int = 2,
    max_canvas: int = 20,
    exclude_image_paths: Optional[Set[str]] = None,
    min_staves_est: int = 2,
    max_pages_per_work: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Select & prioritize continuation canvases (c02..c20) for multi-canvas GOLD expansion.

    Filters to ``min_canvas <= canvas_idx <= max_canvas`` and ``n_staves_est >= min_staves_est``,
    excludes already-accepted/already-tried ``exclude_image_paths``, deduplicates by ``path``,
    and prioritizes multi-staff works from Bach/Mozart/Handel/Beethoven/Haydn first.
    """
    excluded = set(exclude_image_paths or ())
    comp_rank = {c: i for i, c in enumerate(CONTINUATION_PRIORITY_COMPOSERS)}

    by_work: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_paths: Set[str] = set()
    for row in ms_rows:
        img_path = str(row.get("path") or "")
        if not img_path or img_path in excluded or img_path in seen_paths:
            continue
        cidx = int(row.get("canvas_idx") or 0)
        if cidx < min_canvas or cidx > max_canvas:
            continue
        n_st_est = int(row.get("n_staves_est") or 0)
        if n_st_est < min_staves_est:
            continue
        seen_paths.add(img_path)
        rid = str(row.get("rism_id") or "")
        by_work[rid].append(row)

    # Within each work, sort by ascending canvas_idx and optionally cap per-work pages
    selected: List[Dict[str, Any]] = []
    for rid, rows in by_work.items():
        rows.sort(key=lambda r: int(r.get("canvas_idx") or 0))
        if max_pages_per_work is not None and max_pages_per_work > 0:
            rows = rows[:max_pages_per_work]
        selected.extend(rows)

    # Sort globally: priority composers first, then higher staff count (multi-staff SQ/piano),
    # then rism_id and ascending canvas_idx.
    selected.sort(
        key=lambda r: (
            comp_rank.get(str(r.get("target_composer") or "").lower(), len(comp_rank)),
            -int(r.get("n_staves_est") or 0),
            str(r.get("rism_id") or ""),
            int(r.get("canvas_idx") or 0),
        )
    )
    return selected


def build_continuation_candidates(
    cont_rows: Sequence[Dict[str, Any]],
    catalog: Dict[str, List[Dict[str, Any]]],
    pdmx_paths: Dict[str, Path],
    guard: Sequence[Tuple[str, Any]],
    *,
    max_scores_per_page: int = 2,
    already_tried_pairs: Optional[Set[Tuple[str, str]]] = None,
    accepted_end_bars: Optional[Dict[Tuple[str, str], Dict[int, int]]] = None,
    stave_counter: Any = _count_score_staves,
    check_files_exist: bool = True,
) -> List[Dict[str, Any]]:
    """Build modelfree_slicer-compatible candidate dicts for continuation canvases (c02..c20)."""
    seen_pair: Set[Tuple[str, str]] = set(already_tried_pairs or ())
    end_bars_map = accepted_end_bars or {}
    stave_cache: Dict[str, int] = {}
    cand_rows: List[Dict[str, Any]] = []

    for ms in cont_rows:
        comp = ms.get("target_composer") or ""
        ck = ms.get("target_catalog_key") or ""
        key = f"{comp}|{ck}"
        scores = catalog.get(key) or []
        if not scores and ck.count(":") >= 2:
            parent_key = f"{comp}|{':'.join(ck.split(':')[:2])}"
            scores = catalog.get(parent_key) or []
        if not scores:
            continue

        img_path = str(ms.get("path") or "")
        cidx = int(ms.get("canvas_idx") or 1)
        rid_prefixed = f"{ms.get('archive', 'rism')}_{ms.get('rism_id', 'unk')}"

        for sc in scores[:max_scores_per_page]:
            if sc.get("corpus") == "pdmx":
                sp = pdmx_paths.get(sc.get("mxl_member") or "")
                if sp is None or (check_files_exist and not sp.is_file()):
                    continue
                score_path = str(sp)
            else:
                score_path = str(sc.get("path") or "")
                if not score_path or (check_files_exist and not Path(score_path).is_file()):
                    continue

            if (img_path, score_path) in seen_pair:
                continue
            seen_pair.add((img_path, score_path))

            if is_eval_blocked(f"{ms.get('composer', '')} {ms.get('title', '')} {score_path}", guard):
                continue

            if score_path not in stave_cache:
                stave_cache[score_path] = int(stave_counter(Path(score_path)))
            n_staves = stave_cache[score_path]
            if n_staves < 1 or n_staves > 8:
                continue

            # If the immediately preceding canvas of this (rism_id, score_path) was accepted,
            # lock m_start_candidates to [prev_m_end - 1, prev_m_end, prev_m_end + 1];
            # otherwise test movement/work opening [0, 1] on this continuation canvas.
            prev_ends = end_bars_map.get((rid_prefixed, score_path)) or {}
            if (cidx - 1) in prev_ends:
                pe = int(prev_ends[cidx - 1])
                m_cands = [max(0, pe - 1), pe, pe + 1]
            else:
                m_cands = [0, 1]

            cand_rows.append({
                "image_path": img_path,
                "work_source_path": score_path,
                "score_path": score_path,
                "work_n_staves": n_staves,
                "rism_id": rid_prefixed,
                "orig_rism_id": str(ms.get("rism_id") or ""),
                "work_id": f"{sc['corpus']}:{Path(score_path).stem}",
                "composer": ms.get("composer") or sc.get("composer") or "",
                "title": ms.get("title") or sc.get("title") or "",
                "catalog_key": ms.get("target_catalog_key") or sc.get("catalog_key") or "",
                "iiif_manifest": ms.get("manifest_url") or "",
                "license": ms.get("license") or "",
                "archive": ms.get("archive") or "",
                "canvas_idx": cidx,
                "digital_corpus": sc.get("corpus") or "",
                "digital_license": sc.get("license") or "",
                "m_start_candidates": m_cands,
                "continuation_canvas": True,
            })
    return cand_rows


def cmd_match_and_slice(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    cat_path = out_dir / "digital_catalog.json"
    ms_manifest = out_dir / "manuscripts" / "manifest.jsonl"
    if not cat_path.is_file():
        print(f"Missing {cat_path}", file=sys.stderr)
        return 1

    catalog: Dict[str, List[Dict[str, Any]]] = json.loads(cat_path.read_text(encoding="utf-8"))
    guard = mfs.build_combined_leakage_guards()

    # Collect all manuscript pages from our targeted fetch
    ms_rows: List[Dict[str, Any]] = []
    if ms_manifest.is_file():
        for line in ms_manifest.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                if Path(str(d.get("path") or "")).is_file():
                    ms_rows.append(d)
            except Exception:
                continue

    print(f"[match-and-slice] Loaded {len(ms_rows)} fetched manuscript pages.")

    continuation_mode = bool(getattr(args, "continuation_canvases", False))
    max_scores_per_page = int(getattr(args, "max_scores_per_page", 2))

    if continuation_mode:
        # Exclude already-accepted images and gather accepted m_end hints for c-1 -> c chaining
        accepted_imgs: Set[str] = set()
        accepted_end_bars: Dict[Tuple[str, str], Dict[int, int]] = defaultdict(dict)
        for m_p in (
            out_dir / "sliced" / "manifest.jsonl",
            out_dir / "manifest_gold_promoted.jsonl",
            out_dir / "manifest_gold_promoted_v2.jsonl",
        ):
            if not m_p.is_file():
                continue
            for line in m_p.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                oimg = str(rec.get("orig_image_path") or "")
                if oimg:
                    accepted_imgs.add(oimg)
                rid_p = str(rec.get("rism_id") or "")
                sp_p = str(rec.get("work_source_path") or rec.get("source_score") or "")
                sbs = rec.get("system_breaks") or []
                m_c = re.search(r"_c(\d+)\.jpg$", oimg, re.I)
                if rid_p and sp_p and sbs and m_c:
                    accepted_end_bars[(rid_p, sp_p)][int(m_c.group(1))] = int(sbs[-1][1])

        # Also skip (image_path, score_path) pairs already tried in opening candidates.jsonl
        already_tried_pairs: Set[Tuple[str, str]] = set()
        orig_cand_path = out_dir / "candidates.jsonl"
        if orig_cand_path.is_file():
            for line in orig_cand_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    ip = str(d.get("image_path") or "")
                    sp = str(d.get("work_source_path") or d.get("score_path") or "")
                    if ip and sp:
                        already_tried_pairs.add((ip, sp))
                except Exception:
                    pass

        selected_rows = select_continuation_canvases(
            ms_rows,
            min_canvas=int(getattr(args, "min_canvas", 2)),
            max_canvas=int(getattr(args, "max_canvas", 20)),
            exclude_image_paths=accepted_imgs,
            min_staves_est=2,
            max_pages_per_work=getattr(args, "max_pages_per_work", None),
        )
        max_cont = int(getattr(args, "max_continuation_pages", 0) or 0)
        if max_cont > 0:
            selected_rows = selected_rows[:max_cont]
        print(
            f"[match-and-slice] --continuation-canvases: selected {len(selected_rows)} canvases "
            f"(c{getattr(args, 'min_canvas', 2):02d}..c{getattr(args, 'max_canvas', 20):02d}, "
            f"excluded {len(accepted_imgs)} accepted imgs, {len(already_tried_pairs)} prior pairs)."
        )

        # Identify PDMX members needed for selected continuation canvases
        needed_pdmx: Set[str] = set()
        for row in selected_rows:
            comp = row.get("target_composer") or ""
            ck = row.get("target_catalog_key") or ""
            key = f"{comp}|{ck}"
            scores = catalog.get(key) or []
            if not scores and ck.count(":") >= 2:
                scores = catalog.get(f"{comp}|{':'.join(ck.split(':')[:2])}") or []
            for sc in scores[:max_scores_per_page]:
                if sc.get("corpus") == "pdmx" and sc.get("mxl_member"):
                    needed_pdmx.add(sc["mxl_member"])

        pdmx_dir = out_dir / "pdmx_mxl"
        pdmx_paths = _extract_pdmx_members(Path(args.pdmx_mxl_tar), needed_pdmx, pdmx_dir)

        cand_rows = build_continuation_candidates(
            selected_rows,
            catalog,
            pdmx_paths,
            guard,
            max_scores_per_page=max_scores_per_page,
            already_tried_pairs=already_tried_pairs,
            accepted_end_bars=accepted_end_bars,
        )
        cand_path = out_dir / "candidates_continuation.jsonl"
        with cand_path.open("w", encoding="utf-8") as cf:
            for r in cand_rows:
                cf.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(
            f"[match-and-slice] Wrote {len(cand_rows)} continuation candidates to {cand_path}. "
            f"Running modelfree_slicer.py...",
            flush=True,
        )
        if not cand_rows:
            print("[match-and-slice] No continuation candidates to slice.")
            return 0
        sliced_dir = out_dir / "sliced_continuation"
        cmd = [
            sys.executable,
            "-u",
            str(MVD_DIR / "modelfree_slicer.py"),
            "--gold-jsonl",
            str(cand_path),
            "--out-dir",
            str(sliced_dir),
            "--xml-cache-dir",
            str(out_dir / "_xml_cache"),
            "--workers",
            str(args.workers),
            "--resume",
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
        print(f"[match-and-slice] modelfree_slicer.py (continuation) exited with code {proc.returncode}")
        return proc.returncode

    # Keep only the first N opening music canvases per rism_id as seeds (all canvases remain
    # on disk for modelfree_slicer.py's automatic sequential multi-page chaining!).
    by_rid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in ms_rows:
        by_rid[str(row.get("rism_id") or "")].append(row)
    opening_rows: List[Dict[str, Any]] = []
    for rid, rlist in by_rid.items():
        rlist.sort(key=lambda x: int(x.get("canvas_idx") or 999))
        opening_rows.extend(rlist[: args.max_opening_canvases])
    print(f"[match-and-slice] Selected {len(opening_rows)} opening-canvas seeds across {len(by_rid)} works (max {args.max_opening_canvases}/work).")

    # Identify all PDMX members we need
    needed_pdmx: Set[str] = set()
    matched_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for row in opening_rows:
        comp = row.get("target_composer") or ""
        ck = row.get("target_catalog_key") or ""
        key = f"{comp}|{ck}"
        scores = catalog.get(key) or []
        if not scores and ck.count(":") >= 2:
            parent_key = f"{comp}|{':'.join(ck.split(':')[:2])}"
            scores = catalog.get(parent_key) or []
        if not scores:
            continue
        # Pair with up to top N digital scores per manuscript page
        for sc in scores[:max_scores_per_page]:
            if sc.get("corpus") == "pdmx" and sc.get("mxl_member"):
                needed_pdmx.add(sc["mxl_member"])
            matched_pairs.append((row, sc))

    pdmx_dir = out_dir / "pdmx_mxl"
    pdmx_paths = _extract_pdmx_members(Path(args.pdmx_mxl_tar), needed_pdmx, pdmx_dir)

    # Write candidates.jsonl compatible with modelfree_slicer.py
    cand_path = out_dir / "candidates.jsonl"
    cand_rows: List[Dict[str, Any]] = []
    seen_pair: Set[Tuple[str, str]] = set()
    stave_cache: Dict[str, int] = {}
    for ms, sc in matched_pairs:
        if sc.get("corpus") == "pdmx":
            sp = pdmx_paths.get(sc.get("mxl_member") or "")
            if not sp or not sp.is_file():
                continue
            score_path = str(sp)
        else:
            score_path = str(sc.get("path") or "")
            if not Path(score_path).is_file():
                continue

        img_path = str(ms["path"])
        if (img_path, score_path) in seen_pair:
            continue
        seen_pair.add((img_path, score_path))

        if is_eval_blocked(f"{ms.get('composer','')} {ms.get('title','')} {score_path}", guard):
            continue

        if score_path not in stave_cache:
            stave_cache[score_path] = _count_score_staves(Path(score_path))
        n_staves = stave_cache[score_path]
        if n_staves < 1 or n_staves > 8:
            continue

        cand_rows.append({
            "image_path": img_path,
            "work_source_path": score_path,
            "score_path": score_path,
            "work_n_staves": n_staves,
            "rism_id": f"{ms.get('archive','rism')}_{ms.get('rism_id','unk')}",
            "orig_rism_id": str(ms.get("rism_id") or ""),
            "work_id": f"{sc['corpus']}:{Path(score_path).stem}",
            "composer": ms.get("composer") or sc.get("composer") or "",
            "title": ms.get("title") or sc.get("title") or "",
            "catalog_key": ms.get("target_catalog_key") or sc.get("catalog_key") or "",
            "iiif_manifest": ms.get("manifest_url") or "",
            "license": ms.get("license") or "",
            "archive": ms.get("archive") or "",
            "canvas_idx": int(ms.get("canvas_idx") or 1),
            "digital_corpus": sc.get("corpus") or "",
            "digital_license": sc.get("license") or "",
            "m_start_candidates": [0, 1],
        })

    with cand_path.open("w", encoding="utf-8") as cf:
        for r in cand_rows:
            cf.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[match-and-slice] Wrote {len(cand_rows)} candidates to {cand_path}. Running modelfree_slicer.py...", flush=True)

    if not cand_rows:
        print("[match-and-slice] No candidates to slice.")
        return 0

    sliced_dir = out_dir / "sliced"
    cmd = [
        sys.executable,
        "-u",
        str(MVD_DIR / "modelfree_slicer.py"),
        "--gold-jsonl",
        str(cand_path),
        "--out-dir",
        str(sliced_dir),
        "--xml-cache-dir",
        str(out_dir / "_xml_cache"),
        "--workers",
        str(args.workers),
        "--resume",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    print(f"[match-and-slice] modelfree_slicer.py exited with code {proc.returncode}")
    return proc.returncode


# ---------------------------------------------------------------------------
# Stage 4: Promote to Native `bekern --full` + 0-Eval-Overlap + Eyeball Montage
# ---------------------------------------------------------------------------

def export_system_bekern_full(
    xml_path: Path,
    out_bekerns_dir: Path,
    page_stem: str,
    sys_idx: int,
    m_start_0: int,
    m_end_0: int,
    *,
    aser_bin: Path = ASER_BIN,
    timeout_s: int = 30,
) -> Tuple[Optional[Path], str]:
    """Export one system [m_start_0, m_end_0) using native `assembly-serialize.exe bekern --full`."""
    out_bekerns_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{page_stem}_s{sys_idx}_full"
    out_txt = out_bekerns_dir / f"{stem}-bekern.txt"
    out_txt.unlink(missing_ok=True)

    measures_arg = f"{m_start_0 + 1}..{m_end_0}"
    expected_bars = m_end_0 - m_start_0
    cmd = [
        str(aser_bin),
        "bekern",
        "--full",
        "--input",
        str(xml_path),
        "--out",
        str(out_bekerns_dir),
        "--stem",
        stem,
        "--measures",
        measures_arg,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace")
    except Exception as exc:
        out_txt.unlink(missing_ok=True)
        return None, f"exec_err({exc})"

    if res.returncode != 0 or not out_txt.is_file():
        out_txt.unlink(missing_ok=True)
        return None, f"rc={res.returncode}({measures_arg})"

    toks = out_txt.read_text(encoding="utf-8", errors="replace").split()
    if not toks or toks[0] != "<schema:full>":
        out_txt.unlink(missing_ok=True)
        return None, f"bad_full_header({measures_arg})"

    bar_count = mfs.count_bekern_measures(toks)
    if bar_count != expected_bars:
        out_txt.unlink(missing_ok=True)
        return None, f"measure_count_mismatch(got={bar_count}!=exp={expected_bars})"

    return out_txt, "ok"


def build_eyeball_montage(rows: Sequence[Dict[str, Any]], out_path: Path, max_tiles: int = 12) -> Optional[Path]:
    """Render a contact sheet of promoted real-HW GOLD pages with measure ranges & provenance."""
    if not rows:
        return None
    sample = list(rows[:max_tiles])
    cols = min(3, len(sample))
    n_rows = (len(sample) + cols - 1) // cols
    tile_w, tile_h = 560, 760
    hdr_h = 84
    canvas = Image.new("RGB", (cols * tile_w, n_rows * (tile_h + hdr_h)), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)

    for idx, rec in enumerate(sample):
        r = idx // cols
        c = idx % cols
        x0 = c * tile_w
        y0 = r * (tile_h + hdr_h)
        img_p = Path(rec["image"])
        if img_p.is_file():
            im = Image.open(img_p).convert("RGB")
            im.thumbnail((tile_w - 16, tile_h - 16), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0 + 8, y0 + hdr_h + 8))

        line1 = f"[{idx + 1}] {rec.get('archive','')} {rec.get('rism_id','')} ({rec.get('license','')[:18]})"
        line2 = f"{rec.get('composer','')[:26]} | {rec.get('catalog_key','')} | {rec.get('n_staves')}st x {rec.get('n_systems')}sys"
        line3 = f"bars={rec.get('measure_ranges')} | {rec.get('bekern_version')} lm={rec.get('layer_mask')}"
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + hdr_h - 1], fill=(30, 35, 45))
        draw.text((x0 + 10, y0 + 8), line1[:70], fill=(255, 255, 255))
        draw.text((x0 + 10, y0 + 32), line2[:70], fill=(180, 230, 255))
        draw.text((x0 + 10, y0 + 56), line3[:70], fill=(180, 255, 190))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    mfs.atomic_write_bytes(out_path, buf.getvalue())
    return out_path


def cmd_promote_full(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    sliced_dir = out_dir / "sliced"
    sliced_manifest = sliced_dir / "manifest.jsonl"
    cand_path = out_dir / "candidates.jsonl"

    if not sliced_manifest.is_file():
        print(f"[promote-full] No sliced manifest at {sliced_manifest}")
        return 0

    # Load candidate metadata by image_path for full surgical provenance
    cand_meta: Dict[str, Dict[str, Any]] = {}
    for cp in (cand_path, out_dir / "candidates_continuation.jsonl"):
        if cp.is_file():
            for line in cp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    cand_meta[str(d.get("image_path") or "")] = d
                except Exception:
                    pass

    guard = mfs.build_combined_leakage_guards()
    eval_windows, n_eval_files = prom.build_eval_64tok_index()
    print(f"[promote-full] Loaded EvalLeakageGuard + {len(eval_windows)} 64-tok eval windows from {n_eval_files} GT files.")

    full_bekerns_dir = out_dir / "bekerns_full"
    xml_cache_dir = out_dir / "_xml_cache_full"
    xml_cache_dir.mkdir(parents=True, exist_ok=True)

    promoted: List[Dict[str, Any]] = []
    stats = Counter()
    seen_img: Set[str] = set()

    append_existing = getattr(args, "append_existing", None)
    if append_existing and Path(append_existing).is_file():
        for line in Path(append_existing).read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                ex_row = json.loads(line)
            except Exception:
                continue
            oimg = str(ex_row.get("orig_image_path") or ex_row.get("image") or "")
            if oimg and oimg not in seen_img:
                seen_img.add(oimg)
                promoted.append(ex_row)
                stats["preserved_existing"] += 1

    sliced_manifests: List[Path] = []
    if sliced_manifest.is_file():
        sliced_manifests.append(sliced_manifest)
    cont_sliced_manifest = out_dir / "sliced_continuation" / "manifest.jsonl"
    if cont_sliced_manifest.is_file():
        sliced_manifests.append(cont_sliced_manifest)
    for em in (args.extra_sliced_manifests or []):
        ep = Path(em)
        if ep.is_file() and ep not in sliced_manifests:
            sliced_manifests.append(ep)

    for sm_path in sliced_manifests:
      for line in sm_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        orig_img = str(rec.get("orig_image_path") or rec.get("image") or "")
        if orig_img in seen_img:
            stats["dup_img"] += 1
            continue

        # Hard-block disallowed archives (Polona, Gallica, e-manuscripta, Wikimedia, IA)
        low_id = f"{rec.get('page_stem','')} {rec.get('rism_id','')} {orig_img}".lower()
        if any(b in low_id for b in ("polona", "gallica", "bnf", "e_manuscripta", "e-manuscripta", "wikimedia", "archive.org")):
            stats["blocked_archive_reject"] += 1
            continue

        meta = cand_meta.get(orig_img) or {}
        score_path_str = str(rec.get("work_source_path") or rec.get("score_path") or meta.get("work_source_path") or meta.get("score_path") or "")
        if not score_path_str or not Path(score_path_str).is_file():
            stats["missing_score"] += 1
            continue

        # 1. Metadata eval overlap check
        chk_txt = f"{rec.get('page_stem','')} {rec.get('rism_id','')} {meta.get('composer','')} {meta.get('title','')} {score_path_str}"
        if is_eval_blocked(chk_txt, guard):
            stats["eval_meta_reject"] += 1
            continue

        # 2. 64-token content window eval overlap check (using existing v2a/v1 bekerns)
        all_v2_toks: List[str] = []
        for bp in rec.get("bekerns") or []:
            if Path(bp).is_file():
                all_v2_toks.extend(Path(bp).read_text(encoding="utf-8", errors="replace").split())
        if eval_windows and (prom._extract_64tok_windows(all_v2_toks, win=64, step=4) & eval_windows):
            stats["eval_64tok_reject"] += 1
            continue

        # 3. Hard multi-system gate (reject 1-system title-page incipits caught by eyeball QA!)
        sys_breaks = rec.get("system_breaks") or []
        if len(sys_breaks) < 2:
            stats["single_system_reject"] += 1
            continue

        xml_p = mfs.convert_to_musicxml(Path(score_path_str), xml_cache_dir)
        if xml_p is None or not xml_p.is_file():
            stats["xml_convert_fail"] += 1
            continue

        full_paths: List[str] = []
        ok_full = True
        for s_idx, (ms0, me0) in enumerate(sys_breaks):
            p_txt, err = export_system_bekern_full(
                xml_p,
                full_bekerns_dir,
                rec["page_stem"],
                s_idx,
                int(ms0),
                int(me0),
            )
            if p_txt is None:
                ok_full = False
                stats[f"full_export_fail:{err[:24]}"] += 1
                break
            full_paths.append(str(p_txt))

        if not ok_full:
            for fp in full_paths:
                Path(fp).unlink(missing_ok=True)
            continue

        seen_img.add(orig_img)
        measure_ranges_1based = [[int(ms0) + 1, int(me0)] for ms0, me0 in sys_breaks]
        row_out = {
            "page_stem": rec["page_stem"],
            "image": rec["image"],
            "orig_image_path": orig_img,
            "bekerns": full_paths,
            "n_systems": len(full_paths),
            "n_staves": int(rec.get("n_staves") or 0),
            "domain": "real_hw",
            "source": "rism_gold_harvest_v2",
            "bekern_version": "full",
            "layer_mask": 14,  # L0+L1+L2 supervised; Layer-3 text masked off for archival HW edition safety
            "source_score": score_path_str,
            "source_sha256": sha256_file(Path(score_path_str)),
            "iiif_manifest": meta.get("iiif_manifest") or "",
            "license": meta.get("license") or "",
            "archive": meta.get("archive") or "",
            "rism_id": rec.get("rism_id") or meta.get("rism_id") or "",
            "composer": meta.get("composer") or "",
            "title": meta.get("title") or "",
            "catalog_key": meta.get("catalog_key") or "",
            "page_idx_1based": int(meta.get("canvas_idx") or 1),
            "measure_ranges": measure_ranges_1based,
            "mean_score": rec.get("mean_score"),
            "dp_margin": rec.get("dp_margin"),
        }
        promoted.append(row_out)
        stats["promoted"] += 1

    out_manifest = Path(getattr(args, "out_manifest", None) or (out_dir / "manifest_gold_promoted.jsonl"))
    with out_manifest.open("w", encoding="utf-8") as mf:
        for r in promoted:
            mf.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_montage = Path(getattr(args, "out_montage", None) or (out_dir / "gold_eyeball_montage.png"))
    montage_path = build_eyeball_montage(promoted, out_montage, max_tiles=max(12, len(promoted)))
    print(f"[promote-full] Promoted {len(promoted)} single-page GOLD pairs -> {out_manifest}")
    print(f"[promote-full] Stats: {dict(stats)}")
    if montage_path:
        print(f"[promote-full] Eyeball montage: {montage_path}")
    return 0


def cmd_chain_accepted(args: argparse.Namespace) -> int:
    """Iteratively chain subsequent canvases (c+1, c+2, ...) for every verified multi-system
    GOLD opening page, locking m_start_candidates to [prev_m_end - 1, prev_m_end, prev_m_end + 1]."""
    out_dir: Path = args.out_dir
    sliced_dir = out_dir / "sliced"
    sliced_manifest = sliced_dir / "manifest.jsonl"
    cand_path = out_dir / "candidates.jsonl"
    pages_dir = out_dir / "manuscripts" / "pages"
    if not sliced_manifest.is_file():
        print("[chain-accepted] No sliced/manifest.jsonl found.")
        return 0

    cand_meta: Dict[str, Dict[str, Any]] = {}
    if cand_path.is_file():
        for line in cand_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            cand_meta[str(d.get("image_path") or "")] = d

    # Load all accepted multi-system seeds
    accepted_rows = [
        json.loads(l)
        for l in sliced_manifest.read_text(encoding="utf-8", errors="replace").splitlines()
        if l.strip()
    ]
    seeds = [r for r in accepted_rows if len(r.get("system_breaks") or []) >= 2]
    print(f"[chain-accepted] Starting multi-page chaining from {len(seeds)} verified multi-system seeds...")

    total_chained = 0
    for seed in seeds:
        orig_img = Path(str(seed.get("orig_image_path") or ""))
        meta = cand_meta.get(str(orig_img)) or {}
        score_path = str(seed.get("work_source_path") or seed.get("score_path") or meta.get("work_source_path") or "")
        if not score_path or not Path(score_path).is_file():
            continue
        m = re.match(r"^(.*)_c(\d+)\.jpg$", orig_img.name, re.I)
        if not m:
            continue
        prefix, c_cur = m.group(1), int(m.group(2))
        sbs = seed.get("system_breaks") or []
        m_end = int(sbs[-1][1])
        n_staves = int(seed.get("n_staves") or meta.get("work_n_staves") or 2)

        for step in range(1, args.max_chain_pages + 1):
            c_next = c_cur + step
            next_img = pages_dir / f"{prefix}_c{c_next:02d}.jpg"
            if not next_img.is_file():
                break
            chain_cand = out_dir / f"_chain_{prefix}_c{c_next:02d}.jsonl"
            cand_row = dict(meta)
            cand_row.update({
                "image_path": str(next_img),
                "work_source_path": score_path,
                "score_path": score_path,
                "work_n_staves": n_staves,
                "canvas_idx": c_next,
                "m_start_candidates": [max(0, m_end - 1), m_end, m_end + 1],
            })
            chain_cand.write_text(json.dumps(cand_row, ensure_ascii=False) + "\n", encoding="utf-8")
            # Append to main candidates.jsonl so promote-full finds provenance
            with cand_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(cand_row, ensure_ascii=False) + "\n")

            chain_out = out_dir / "sliced_chained"
            chain_manifest = chain_out / "manifest.jsonl"
            before_n = (
                sum(1 for l in chain_manifest.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip())
                if chain_manifest.is_file()
                else 0
            )
            cmd = [
                sys.executable,
                "-u",
                str(MVD_DIR / "modelfree_slicer.py"),
                "--gold-jsonl",
                str(chain_cand),
                "--out-dir",
                str(chain_out),
                "--xml-cache-dir",
                str(out_dir / "_xml_cache"),
                "--workers",
                "1",
            ]
            subprocess.run(cmd, cwd=str(REPO_ROOT))
            chain_cand.unlink(missing_ok=True)
            after_rows = (
                [
                    json.loads(l)
                    for l in chain_manifest.read_text(encoding="utf-8", errors="replace").splitlines()
                    if l.strip()
                ]
                if chain_manifest.is_file()
                else []
            )
            if len(after_rows) > before_n:
                new_rec = after_rows[-1]
                new_sbs = new_rec.get("system_breaks") or []
                if len(new_sbs) >= 2:
                    # Append newly verified chained page to sliced/manifest.jsonl
                    with sliced_manifest.open("a", encoding="utf-8") as smf:
                        smf.write(json.dumps(new_rec, ensure_ascii=False) + "\n")
                    m_end = int(new_sbs[-1][1])
                    total_chained += 1
                    print(f"[chain-accepted] CHAINED {next_img.name} -> bars={new_sbs} (new m_end={m_end})", flush=True)
                    continue
            print(f"[chain-accepted] Chain stopped at {next_img.name} (did not pass strict 3-tier gate).", flush=True)
            break

    print(f"[chain-accepted] Total newly chained interior pages: {total_chained}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Targeted Bidirectional Real-HW GOLD Harvester & Promoter (v2).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("index-digital")
    p1.add_argument("--pdmx-csv", type=Path, default=DEFAULT_PDMX_CSV)

    p2 = sub.add_parser("fetch-rism")
    p2.add_argument("--max-queries", type=int, default=120)
    p2.add_argument("--rows-per-query", type=int, default=40, choices=[20, 40, 100])
    p2.add_argument("--max-sources-per-query", type=int, default=12)
    p2.add_argument("--max-canvases", type=int, default=6)
    p2.add_argument("--max-pages", type=int, default=600)
    p2.add_argument("--max-dim", type=int, default=1800)
    p2.add_argument("--workers", type=int, default=8)
    p2.add_argument("--resume", action="store_true")

    p2b = sub.add_parser("fetch-rism-bulk")
    p2b.add_argument("--max-pages-per-composer", type=int, default=8)
    p2b.add_argument("--max-works", type=int, default=300)
    p2b.add_argument("--max-canvases", type=int, default=8)
    p2b.add_argument("--max-dim", type=int, default=1800)
    p2b.add_argument("--workers", type=int, default=10)

    p3 = sub.add_parser("match-and-slice")
    p3.add_argument("--pdmx-mxl-tar", type=Path, default=DEFAULT_PDMX_MXL_TAR)
    p3.add_argument("--max-opening-canvases", type=int, default=2)
    p3.add_argument("--continuation-canvases", action="store_true", help="Scan continuation canvases (c02..c20) across all works")
    p3.add_argument("--min-canvas", type=int, default=2)
    p3.add_argument("--max-canvas", type=int, default=20)
    p3.add_argument("--max-scores-per-page", type=int, default=2)
    p3.add_argument("--max-pages-per-work", type=int, default=None)
    p3.add_argument("--max-continuation-pages", type=int, default=0)
    p3.add_argument("--workers", type=int, default=10)

    p3b = sub.add_parser("chain-accepted")
    p3b.add_argument("--max-chain-pages", type=int, default=8)

    p4 = sub.add_parser("promote-full")
    p4.add_argument("--extra-sliced-manifests", nargs="*", default=[])
    p4.add_argument("--append-existing", type=Path, default=None)
    p4.add_argument("--out-manifest", type=Path, default=None)
    p4.add_argument("--out-montage", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "index-digital":
        return cmd_index_digital(args)
    if args.cmd == "fetch-rism":
        return cmd_fetch_rism(args)
    if args.cmd == "fetch-rism-bulk":
        return cmd_fetch_rism_bulk(args)
    if args.cmd == "match-and-slice":
        return cmd_match_and_slice(args)
    if args.cmd == "chain-accepted":
        return cmd_chain_accepted(args)
    if args.cmd == "promote-full":
        return cmd_promote_full(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Pillar 2: 10x Real-HW Expanded RISM/IIIF Harvester & PD Digital Catalog Matcher.

100% CPU + Network ONLY (zero torch/CUDA imports, CUDA_VISIBLE_DEVICES="", cv2.setNumThreads(1)).
Zero bytes on C: -- all outputs, caches, and temp files live under D:\\tmp\\hw_scale_100x\\real_hw_expanded\\.

Commercial-Clean Hygiene (ABSOLUTE):
  - ONLY explicit PDM 1.0 / CC0 / CC-BY 4.0 / NoC-US / Public Domain IIIF manifests.
  - Allowed open archives ONLY: SLUB Dresden, BSB Munich, SBB Berlin, ONB Vienna,
    Library of Congress, Bach Digital, Morgan Library, Swedish/Swiss RISM PDM/CC0.
  - HARD BLOCKED: BnF Gallica, Polona, e-manuscripta, Wikimedia, Internet Archive,
    CVC-MUSCIMA, debussy-omr, openewld, and ANY CC-BY-NC / CC-BY-SA / CC-BY-ND / InC / unknown.
  - Strict Global EvalBlocklist: suite31_hw (45p) + NorthStar v0.2 (117p) + gate20 + mozart-k458.
  - Deduplicated against ALL existing local RISM/HW manifests so every saved page is 100% NEW.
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
import sys
import threading
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image
import requests

cv2.setNumThreads(1)
Image.MAX_IMAGE_PIXELS = None

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import harvest_rism_iiif_50k as hr50  # noqa: E402
import harvest_gold_v2 as hgv2  # noqa: E402
import match_rism_20k_gold as mr  # noqa: E402
import modelfree_slicer as mfs  # noqa: E402

DEFAULT_OUT_DIR = Path(r"D:\tmp\hw_scale_100x\real_hw_expanded")
DEFAULT_EXISTING_MANIFESTS: Tuple[Path, ...] = (
    Path(r"D:\tmp\unlabeled-10k-real\rism_hw\manifest.jsonl"),
    Path(r"D:\tmp\hw-corpus-50k\rism_iiif\manifest.jsonl"),
    Path(r"D:\tmp\rism-pdm-hw\manifest.jsonl"),
    Path(r"D:\tmp\rism-pdm-hw-extra\manifest.jsonl"),
    Path(r"D:\tmp\hw_gold_harvest_v2\manuscripts\manifest.jsonl"),
)
DEFAULT_DIGITAL_CATALOG = Path(r"D:\tmp\hw_gold_harvest_v2\digital_catalog.json")
DEFAULT_PDMX_CSV = Path(r"D:\tmp\rism-20k-gold-v25\PDMX.csv")

# 55+ pre-1950 PD composers prioritized with 19c Romantic & early-20c PD (death <= 1950) FIRST
# to guarantee VARIANCE.md §1 era balance (>= 35% 19c-21c real HW; no 18c Baroque over-concentration).
EXPANDED_COMPOSERS: Tuple[Tuple[str, str, int], ...] = (
    # (slug, RISM search query, starting_page)
    # --- Early-20c PD (death <= 1950) ---
    ("mahler", "Mahler", 1),
    ("elgar", "Elgar", 1),
    ("ravel", "Ravel", 1),
    ("rachmaninoff", "Rachmaninoff", 1),
    ("scriabin", "Scriabin", 1),
    ("bartok", "Bartok", 1),
    ("holst", "Holst", 1),
    ("reger", "Reger, Max", 1),
    ("busoni", "Busoni", 1),
    ("faure", "Faure", 1),
    ("saint_saens", "Saint-Saens", 1),
    ("humperdinck", "Humperdinck", 1),
    ("wolf", "Wolf, Hugo", 1),
    ("albeniz", "Albeniz", 1),
    ("granados", "Granados", 1),
    ("satie", "Satie", 1),
    ("rimsky_korsakov", "Rimsky-Korsakov", 1),
    ("sousa", "Sousa", 1),
    ("joplin", "Joplin", 1),
    # --- 19c Romantic ---
    ("brahms", "Brahms", 1),
    ("bruckner", "Bruckner", 1),
    ("dvorak", "Dvorak", 1),
    ("grieg", "Grieg", 1),
    ("tchaikovsky", "Tchaikovsky", 1),
    ("liszt", "Liszt", 1),
    ("schumann", "Schumann, Robert", 1),
    ("mendelssohn", "Mendelssohn Bartholdy", 1),
    ("verdi", "Verdi", 1),
    ("wagner", "Wagner, Richard", 1),
    ("berlioz", "Berlioz", 1),
    ("smetana", "Smetana", 1),
    ("franck", "Franck, Cesar", 1),
    ("mussorgsky", "Mussorgsky", 1),
    ("borodin", "Borodin", 1),
    ("rossini", "Rossini", 1),
    ("bellini", "Bellini", 1),
    ("donizetti", "Donizetti", 1),
    ("paganini", "Paganini", 1),
    ("weber", "Weber, Carl Maria", 1),
    ("spohr", "Spohr, Louis", 1),
    ("hummel", "Hummel, Johann Nepomuk", 1),
    ("schubert", "Schubert, Franz", 5),
    ("chopin", "Chopin", 3),
    ("beethoven", "Beethoven", 8),
    # --- 18c Baroque / Classical (capped to prevent 18c over-concentration) ---
    ("vivaldi", "Vivaldi", 1),
    ("telemann", "Telemann", 1),
    ("handel", "Handel", 1),
    ("cpe_bach", "Bach, Carl Philipp Emanuel", 1),
    ("jc_bach", "Bach, Johann Christian", 1),
    ("wf_bach", "Bach, Wilhelm Friedemann", 1),
    ("gluck", "Gluck", 1),
    ("boccherini", "Boccherini", 1),
    ("clementi", "Clementi", 1),
    ("scarlatti", "Scarlatti", 1),
    ("pergolesi", "Pergolesi", 1),
    ("corelli", "Corelli", 1),
    ("purcell", "Purcell", 1),
    ("rameau", "Rameau", 1),
    ("couperin", "Couperin", 1),
    ("cherubini", "Cherubini", 1),
    ("albinoni", "Albinoni", 1),
    ("salieri", "Salieri", 1),
    ("stamitz", "Stamitz", 1),
    ("mozart", "Mozart, Wolfgang Amadeus", 8),
    ("haydn", "Haydn, Joseph", 8),
    ("bach", "Bach, Johann Sebastian", 8),
)

# Canonical era_bucket mapping per composer (VARIANCE.md §1)
COMPOSER_ERA_MAP: Dict[str, str] = {
    # 20c (early-20c PD, death <= 1950)
    "mahler": "20c", "elgar": "20c", "ravel": "20c", "rachmaninoff": "20c",
    "scriabin": "20c", "bartok": "20c", "holst": "20c", "reger": "20c",
    "busoni": "20c", "faure": "20c", "saint_saens": "20c", "humperdinck": "20c",
    "wolf": "20c", "albeniz": "20c", "granados": "20c", "satie": "20c",
    "rimsky_korsakov": "20c", "sousa": "20c", "joplin": "20c",
    # 19c (Romantic / late-Classical)
    "brahms": "19c", "bruckner": "19c", "dvorak": "19c", "grieg": "19c",
    "tchaikovsky": "19c", "liszt": "19c", "schumann": "19c", "mendelssohn": "19c",
    "verdi": "19c", "wagner": "19c", "berlioz": "19c", "smetana": "19c",
    "franck": "19c", "mussorgsky": "19c", "borodin": "19c", "rossini": "19c",
    "bellini": "19c", "donizetti": "19c", "paganini": "19c", "weber": "19c",
    "spohr": "19c", "hummel": "19c", "schubert": "19c", "chopin": "19c",
    "beethoven": "19c", "cherubini": "19c",
    # 18c (Baroque / Classical)
    "vivaldi": "18c", "telemann": "18c", "handel": "18c", "cpe_bach": "18c",
    "jc_bach": "18c", "wf_bach": "18c", "gluck": "18c", "boccherini": "18c",
    "clementi": "18c", "scarlatti": "18c", "pergolesi": "18c", "corelli": "18c",
    "purcell": "18c", "rameau": "18c", "couperin": "18c", "albinoni": "18c",
    "salieri": "18c", "stamitz": "18c", "mozart": "18c", "haydn": "18c",
    "bach": "18c",
}


def tag_variance_provenance(row: Dict[str, Any]) -> Dict[str, Any]:
    """Attach mandatory VARIANCE.md §5.3 surgical provenance fields to a harvested row."""
    qcomp = str(row.get("query_composer") or "").strip().lower()
    comp_txt = str(row.get("composer") or "")
    title = str(row.get("title") or "")
    blob = f"{comp_txt} {title}".lower()

    # 1. era_bucket
    era = COMPOSER_ERA_MAP.get(qcomp, "")
    if not era:
        ext_c = extract_composer_extended(blob)
        era = COMPOSER_ERA_MAP.get(ext_c, "19c")

    # 2. instrumentation_tier
    n_st = int(row.get("n_staves_est") or 0)
    if re.search(r"\b(quartet|quartett|quatuor|string\s+quartet|streichquartett)\b", blob):
        inst_tier = "T4_string_quartet"
    elif re.search(r"\b(lied|lieder|song|gesang|aria|arie|cantata|kantate|recitativo|voice|singstimme|soprano|tenor|alto|baritone)\b", blob):
        if re.search(r"\b(coro|chor|choir|choral|messe|mass|missa|requiem|motet|psalm|magnificat|stabat|te\s+deum|oratorio)\b", blob):
            inst_tier = "T_choral_vocal"
        else:
            inst_tier = "T5_vocal_piano_lieder"
    elif re.search(r"\b(coro|chor|choir|choral|messe|mass|missa|requiem|motet|psalm|magnificat|stabat|te\s+deum|oratorio|hymn)\b", blob):
        inst_tier = "T_choral_vocal"
    elif re.search(r"\b(piano|klavier|clavicembalo|cembalo|organ|orgel|harpsichord|pf\b|cemb\b|sonata\s+per\s+il\s+cembalo|etude|mazurka|nocturne|prelude|pr[aä]ludium|fugue|fuge|waltz|walzer)\b", blob):
        inst_tier = "T3_keyboard_piano"
    elif re.search(r"\b(symphon|sinfon|overture|ouvert|concerto|konzert|opera|oper|orchester|orchestra|march|marsch)\b", blob):
        inst_tier = "T_orchestral_ensemble"
    else:
        inst_tier = "T_other_multistaff" if n_st >= 2 else "T_single_staff"

    # 3. style_bucket
    if era in ("20c", "21c"):
        style_bucket = "modern_20c_21c"
    elif inst_tier == "T_choral_vocal":
        style_bucket = "choral_liturgical"
    elif inst_tier == "T5_vocal_piano_lieder":
        style_bucket = "romantic_art_song" if era == "19c" else "baroque_classical"
    elif inst_tier == "T_orchestral_ensemble":
        style_bucket = "orchestral_band"
    elif re.search(r"\b(folk|volkslied|ragtime|jazz|lead\s*sheet|ballad)\b", blob):
        style_bucket = "folk_lead_sheet"
    elif era == "18c":
        style_bucket = "baroque_classical"
    else:
        style_bucket = "classical_romantic"

    # 4. purpose_bucket
    if re.search(r"\b(sketch|skizze|entwurf|draft|fragment|autograph)\b", blob):
        purpose_bucket = "composer_draft"
    elif re.search(r"\b(partitur|score|full\s+score|conductor)\b", blob) or inst_tier == "T_orchestral_ensemble":
        purpose_bucket = "conductor_score"
    elif inst_tier == "T_choral_vocal":
        purpose_bucket = "choral_satb"
    elif inst_tier == "T3_keyboard_piano":
        purpose_bucket = "solo_keyboard"
    elif inst_tier == "T5_vocal_piano_lieder":
        purpose_bucket = "pvg_vocal"
    elif re.search(r"\b(part|stimme|stimmen|vl\s*1|violino\s*1)\b", blob):
        purpose_bucket = "performance_part"
    else:
        purpose_bucket = "fair_copy"

    # 5. orientation
    w = int(row.get("width") or 0)
    h = int(row.get("height") or 0)
    orientation = "landscape" if w > h else "portrait"

    row["era_bucket"] = era
    row["instrumentation_tier"] = inst_tier
    row["style_bucket"] = style_bucket
    row["purpose_bucket"] = purpose_bucket
    row["orientation"] = orientation
    row["photo_ready"] = True
    return row

# Extended composer patterns for catalog matching across all 40+ composers
EXTENDED_COMPOSER_PATS: List[Tuple[str, re.Pattern[str]]] = [
    ("cpe_bach", re.compile(r"\b(?:c\.?\s*p\.?\s*e\.?\s*bach|bach,\s*carl\s+philipp)\b", re.I)),
    ("jc_bach", re.compile(r"\b(?:j\.?\s*c\.?\s*bach|bach,\s*johann\s+christian)\b", re.I)),
    ("wf_bach", re.compile(r"\b(?:w\.?\s*f\.?\s*bach|bach,\s*wilhelm\s+friedemann)\b", re.I)),
    ("bach", re.compile(r"\bbach\b", re.I)),
    ("mozart", re.compile(r"\bmozart\b", re.I)),
    ("beethoven", re.compile(r"\bbeethoven\b", re.I)),
    ("haydn", re.compile(r"\bhaydn\b", re.I)),
    ("handel", re.compile(r"\b(?:handel|händel|haendel)\b", re.I)),
    ("chopin", re.compile(r"\bchopin\b", re.I)),
    ("schubert", re.compile(r"\bschubert\b", re.I)),
    ("schumann", re.compile(r"\bschumann\b", re.I)),
    ("brahms", re.compile(r"\bbrahms\b", re.I)),
    ("mendelssohn", re.compile(r"\bmendelssohn\b", re.I)),
    ("vivaldi", re.compile(r"\bvivaldi\b", re.I)),
    ("telemann", re.compile(r"\btelemann\b", re.I)),
    ("gluck", re.compile(r"\bgluck\b", re.I)),
    ("boccherini", re.compile(r"\bboccherini\b", re.I)),
    ("clementi", re.compile(r"\bclementi\b", re.I)),
    ("scarlatti", re.compile(r"\bscarlatti\b", re.I)),
    ("pergolesi", re.compile(r"\bpergolesi\b", re.I)),
    ("corelli", re.compile(r"\bcorelli\b", re.I)),
    ("purcell", re.compile(r"\bpurcell\b", re.I)),
    ("rameau", re.compile(r"\brameau\b", re.I)),
    ("couperin", re.compile(r"\bcouperin\b", re.I)),
    ("weber", re.compile(r"\bweber\b", re.I)),
    ("liszt", re.compile(r"\bliszt\b", re.I)),
    ("dvorak", re.compile(r"\b(?:dvorak|dvořák)\b", re.I)),
    ("rossini", re.compile(r"\brossini\b", re.I)),
    ("bellini", re.compile(r"\bbellini\b", re.I)),
    ("donizetti", re.compile(r"\bdonizetti\b", re.I)),
    ("verdi", re.compile(r"\bverdi\b", re.I)),
    ("paganini", re.compile(r"\bpaganini\b", re.I)),
    ("cherubini", re.compile(r"\bcherubini\b", re.I)),
    ("hummel", re.compile(r"\bhummel\b", re.I)),
    ("spohr", re.compile(r"\bspohr\b", re.I)),
    ("bruckner", re.compile(r"\bbruckner\b", re.I)),
    ("mahler", re.compile(r"\bmahler\b", re.I)),
    ("grieg", re.compile(r"\bgrieg\b", re.I)),
    ("saint_saens", re.compile(r"\bsaint[- ]sa[eë]ns\b", re.I)),
    ("faure", re.compile(r"\bfaur[eé]\b", re.I)),
    ("tchaikovsky", re.compile(r"\b(?:tchaikovsky|tschaikowsky|č[aá]jkovsk)\b", re.I)),
    ("albinoni", re.compile(r"\balbinoni\b", re.I)),
    ("salieri", re.compile(r"\bsalieri\b", re.I)),
    ("stamitz", re.compile(r"\bstamitz\b", re.I)),
    ("wagner", re.compile(r"\bwagner\b", re.I)),
    ("wolf", re.compile(r"\bwolf,\s*hugo\b|\bhugo\s+wolf\b", re.I)),
    ("elgar", re.compile(r"\belgar\b", re.I)),
    ("ravel", re.compile(r"\bravel\b", re.I)),
    ("rachmaninoff", re.compile(r"\brachmanino(?:ff|v)\b", re.I)),
    ("scriabin", re.compile(r"\b(?:scriabin|skrjabin|skriabin)\b", re.I)),
    ("bartok", re.compile(r"\b(?:bartok|bart[oó]k)\b", re.I)),
    ("holst", re.compile(r"\bholst\b", re.I)),
    ("reger", re.compile(r"\breger\b", re.I)),
    ("busoni", re.compile(r"\bbusoni\b", re.I)),
    ("humperdinck", re.compile(r"\bhumperdinck\b", re.I)),
    ("albeniz", re.compile(r"\balb[eé]niz\b", re.I)),
    ("granados", re.compile(r"\bgranados\b", re.I)),
    ("satie", re.compile(r"\bsatie\b", re.I)),
    ("rimsky_korsakov", re.compile(r"\brimsk[iy][- ]korsako[fv]\b", re.I)),
    ("sousa", re.compile(r"\bsousa\b", re.I)),
    ("joplin", re.compile(r"\bjoplin\b", re.I)),
]

# Reject SA / NC / ND / InC explicitly in addition to hr50.REJECT_LICENSE_PATTERNS
EXTRA_REJECT_LICENSE_PATS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bby-sa\b", re.I),
    re.compile(r"share[- ]?alike", re.I),
)


def extract_composer_extended(text: str) -> str:
    if not text:
        return ""
    for slug, pat in EXTENDED_COMPOSER_PATS:
        if pat.search(text):
            return slug
    return mr.extract_composer(text)


def extract_catalog_keys_extended(text: str) -> Set[str]:
    cats = set(mr.extract_catalog_keys(text))
    # TWV (Telemann)
    for m in re.finditer(r"\btwv\.?\s*(\d{1,2})\s*:\s*([a-z0-9]+)\b", text, re.I):
        cats.add(f"twv:{int(m.group(1))}:{m.group(2).lower()}")
    # Scarlatti K. / L.
    if re.search(r"\bscarlatti\b", text, re.I):
        for m in re.finditer(r"\b(?:k|kk)\.?\s*(\d{1,3})\b", text, re.I):
            cats.add(f"k:{int(m.group(1))}")
    # Liszt S.
    if re.search(r"\bliszt\b", text, re.I):
        for m in re.finditer(r"\bs\.?\s*(\d{1,3})\b", text, re.I):
            cats.add(f"s:{int(m.group(1))}")
    # Boccherini G.
    if re.search(r"\bboccherini\b", text, re.I):
        for m in re.finditer(r"\bg\.?\s*(\d{1,3})\b", text, re.I):
            cats.add(f"g:{int(m.group(1))}")
    # Purcell Z.
    if re.search(r"\bpurcell\b", text, re.I):
        for m in re.finditer(r"\bz\.?\s*(\d{1,3})\b", text, re.I):
            cats.add(f"z:{int(m.group(1))}")
    return cats


def verify_commercial_clean_license(manifest: Dict[str, Any], manifest_url: str) -> Tuple[bool, str]:
    """Strict PDM 1.0 / CC0 / CC-BY 4.0 / Public Domain check (ZERO NC / SA / ND / InC / Gallica)."""
    ok, reason = hgv2.verify_strict_iiif_license(manifest, manifest_url)
    if not ok:
        return False, reason
    for pat in EXTRA_REJECT_LICENSE_PATS:
        if pat.search(reason):
            return False, f"rejected_sa:{reason}"
    # Also scan full manifest license/rights strings for SA/NC defense-in-depth
    cands: List[str] = []
    for k in ("license", "rights", "attribution", "requiredStatement"):
        if k in manifest:
            cands.extend(hr50._flatten_strings(manifest[k]))
    joined = " | ".join(cands)
    for pat in EXTRA_REJECT_LICENSE_PATS:
        if pat.search(joined):
            return False, f"rejected_sa_meta:{pat.pattern}"
    return True, reason


def load_all_existing_rism_ids(
    manifest_paths: Sequence[Path] = DEFAULT_EXISTING_MANIFESTS,
    own_manifest: Optional[Path] = None,
) -> Tuple[Set[str], Set[str]]:
    """Return (seen_rism_ids, seen_sha256s) across all prior manifests + optional own manifest."""
    seen_ids: Set[str] = set()
    seen_shas: Set[str] = set()
    paths = list(manifest_paths)
    if own_manifest and own_manifest.is_file():
        paths.append(own_manifest)
    for mp in paths:
        if not mp.is_file():
            continue
        try:
            with mp.open("r", encoding="utf-8", errors="replace") as f:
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
                        seen_ids.add(rid)
                    rec_id = str(rec.get("id", "")).strip()
                    if rec_id:
                        m = re.search(r"(\d{6,})", rec_id)
                        if m:
                            seen_ids.add(m.group(1))
                    sha = str(rec.get("sha256", "")).strip()
                    if sha:
                        seen_shas.add(sha)
        except Exception:
            continue
    return seen_ids, seen_shas


def _norm_title_tokens(text: str) -> Set[str]:
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    toks = set(re.findall(r"[a-z0-9]{3,}", s))
    stop = {
        "the", "and", "for", "fur", "fuer", "von", "der", "die", "das", "und", "mit",
        "in", "major", "minor", "dur", "moll", "opus", "sonata", "sonate", "concerto",
        "konzert", "symphony", "sinfonie", "quartet", "quartett", "prelude", "fugue",
        "no", "nr", "op", "bwv", "kv", "hwv", "rv", "hob", "woo", "piano", "violin",
        "violino", "flute", "voice", "score", "part", "parts", "manuscript", "autograph",
        "allegro", "adagio", "andante", "presto", "minuet", "menuetto", "finale",
    }
    return toks - stop


def load_expanded_digital_catalog(
    base_catalog_path: Path = DEFAULT_DIGITAL_CATALOG,
    pdmx_csv: Path = DEFAULT_PDMX_CSV,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Tuple[Set[str], Dict[str, Any]]]], int]:
    """Load base 1,429-key digital catalog + expand across all 40+ composers from PDMX/OpenScore/NIFC.

    Returns (by_comp_cat, by_comp_title, total_digital_scores).
    """
    by_comp_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_comp_title: Dict[str, List[Tuple[Set[str], Dict[str, Any]]]] = defaultdict(list)
    seen_work_ids: Set[str] = set()

    if base_catalog_path.is_file():
        raw = json.loads(base_catalog_path.read_text(encoding="utf-8"))
        for key, items in raw.items():
            for it in items:
                wid = it.get("path") or it.get("mxl_member") or it.get("title") or ""
                by_comp_cat[key].append(it)
                comp = key.split("|", 1)[0]
                if wid not in seen_work_ids:
                    seen_work_ids.add(wid)
                    tt = _norm_title_tokens(str(it.get("title") or ""))
                    if len(tt) >= 2:
                        by_comp_title[comp].append((tt, it))

    # Also scan PDMX.csv (publicdomain / cc-zero ONLY) for all 40+ expanded composers
    if pdmx_csv.is_file():
        with pdmx_csv.open("r", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                lic = (row.get("license") or "").strip().lower()
                if lic not in ("publicdomain", "cc-zero"):
                    continue
                try:
                    n_notes = int(float(row.get("n_notes") or 0))
                    n_tracks = int(float(row.get("n_tracks") or 0))
                except Exception:
                    continue
                if n_notes < 60 or n_tracks < 1 or n_tracks > 12:
                    continue
                txt = f"{row.get('composer_name','')} {row.get('title','')} {row.get('song_name','')} {row.get('subtitle','')}"
                comp = extract_composer_extended(txt)
                if not comp:
                    continue
                jpath = (row.get("path") or "").strip()
                m_qm = re.search(r"data/([^/]+/[^/]+/[^/]+)\.json$", jpath)
                mxl_member = f"mxl/{m_qm.group(1)}.mxl" if m_qm else jpath
                if mxl_member in seen_work_ids:
                    continue
                seen_work_ids.add(mxl_member)
                title = (row.get("title") or row.get("song_name") or "")[:180]
                rec = {
                    "corpus": "pdmx",
                    "license": lic,
                    "composer": comp,
                    "mxl_member": mxl_member,
                    "title": title,
                    "n_tracks": n_tracks,
                    "n_notes": n_notes,
                }
                cats = extract_catalog_keys_extended(txt)
                for ck in cats:
                    key = f"{comp}|{ck}"
                    if len(by_comp_cat[key]) < 6:
                        by_comp_cat[key].append(rec)
                tt = _norm_title_tokens(title)
                if len(tt) >= 2:
                    by_comp_title[comp].append((tt, rec))

    return by_comp_cat, by_comp_title, len(seen_work_ids)


def match_source_against_catalog(
    rism_rec: Dict[str, Any],
    by_comp_cat: Dict[str, List[Dict[str, Any]]],
    by_comp_title: Dict[str, List[Tuple[Set[str], Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    """Match a discovered RISM source record against the commercial-clean PD digital catalog."""
    full_txt = f"{rism_rec.get('composer', '')} {rism_rec.get('title', '')}"
    comp = extract_composer_extended(full_txt) or rism_rec.get("query_composer", "")
    if not comp:
        return []
    cats = extract_catalog_keys_extended(full_txt)
    matches: List[Dict[str, Any]] = []
    seen_targets: Set[str] = set()

    # Tier 1 (GOLD_CANDIDATE): Exact (composer, catalog_key) match
    for ck in sorted(cats):
        key = f"{comp}|{ck}"
        cands = by_comp_cat.get(key) or []
        if not cands and ":" in ck:
            base_ck = ":".join(ck.split(":")[:2])
            cands = by_comp_cat.get(f"{comp}|{base_ck}") or []
        for dig in cands[:3]:
            tid = str(dig.get("path") or dig.get("mxl_member") or dig.get("title"))
            if tid in seen_targets:
                continue
            seen_targets.add(tid)
            matches.append({
                "tier": "GOLD_CANDIDATE" if rism_rec.get("pae") else "SILVER_CATALOG",
                "match_type": "composer_catalog_key",
                "match_key": key,
                "rism_id": rism_rec["rism_id"],
                "archive": rism_rec["archive"],
                "license": rism_rec["license"],
                "rism_composer": rism_rec.get("composer", ""),
                "rism_title": rism_rec.get("title", ""),
                "pae": rism_rec.get("pae", ""),
                "n_pages_downloaded": rism_rec.get("n_pages_downloaded", 0),
                "sample_page_path": rism_rec.get("sample_page_path", ""),
                "digital_corpus": dig.get("corpus", ""),
                "digital_license": dig.get("license", ""),
                "digital_title": dig.get("title", ""),
                "digital_ref": tid,
            })

    # Tier 2 (SILVER_TITLE): High token-overlap title match within same composer (if no catalog key hit)
    if not matches:
        rtoks = _norm_title_tokens(rism_rec.get("title", ""))
        if len(rtoks) >= 2:
            for dtoks, dig in by_comp_title.get(comp, []):
                inter = rtoks & dtoks
                if len(inter) >= 2 and (len(inter) / float(min(len(rtoks), len(dtoks)))) >= 0.67:
                    tid = str(dig.get("path") or dig.get("mxl_member") or dig.get("title"))
                    if tid in seen_targets:
                        continue
                    seen_targets.add(tid)
                    matches.append({
                        "tier": "SILVER_TITLE",
                        "match_type": "composer_title_overlap",
                        "match_key": f"{comp}|{'_'.join(sorted(inter))}",
                        "rism_id": rism_rec["rism_id"],
                        "archive": rism_rec["archive"],
                        "license": rism_rec["license"],
                        "rism_composer": rism_rec.get("composer", ""),
                        "rism_title": rism_rec.get("title", ""),
                        "pae": rism_rec.get("pae", ""),
                        "n_pages_downloaded": rism_rec.get("n_pages_downloaded", 0),
                        "sample_page_path": rism_rec.get("sample_page_path", ""),
                        "digital_corpus": dig.get("corpus", ""),
                        "digital_license": dig.get("license", ""),
                        "digital_title": dig.get("title", ""),
                        "digital_ref": tid,
                    })
                    if len(matches) >= 2:
                        break
    return matches


def process_rism_source(
    source_url: str,
    query_composer: str,
    pages_dir: Path,
    eval_slugs: Set[str],
    guard: Sequence[Tuple[str, Any]],
    max_pages: int = 8,
    max_dim: int = 1536,
    seen_shas: Optional[Set[str]] = None,
    sha_lock: Optional[threading.Lock] = None,
) -> Tuple[str, Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fetch RISM JSON-LD, strictly verify archive & license, download up to max_pages music canvases."""
    session = requests.Session()
    session.headers.update({"User-Agent": hr50.USER_AGENT})
    try:
        r = hr50.http_get(session, source_url, headers=hr50.RISM_HEADERS, timeout=20.0, retries=2)
        if r is None:
            return "rism_fetch_fail", None, []
        try:
            src = r.json()
        except Exception:
            return "rism_json_fail", None, []
        finally:
            r.close()

        rism_id = str(source_url).rstrip("/").split("/")[-1]
        composer, title = hr50.extract_composer_and_title(src)
        full_txt = f"{composer} {title} {rism_id}"

        # Global EvalBlocklist (both hr50 + modelfree_slicer/hgv2)
        ex1, _ = hr50.is_eval_excluded(composer, title, rism_id, eval_slugs)
        if ex1 or hgv2.is_eval_blocked(full_txt, guard):
            return "eval_blocked", None, []

        manifest_url = hgv2.extract_strict_iiif_url(session, src)
        if not manifest_url:
            return "no_allowed_iiif", None, []

        rm = hr50.http_get(session, manifest_url, timeout=20.0, retries=2)
        if rm is None:
            return "iiif_fetch_fail", None, []
        try:
            manifest = rm.json()
        except Exception:
            return "iiif_json_fail", None, []
        finally:
            rm.close()

        lic_ok, lic_str = verify_commercial_clean_license(manifest, manifest_url)
        if not lic_ok:
            return f"lic_reject:{lic_str[:32]}", None, []

        canvases = hr50.extract_canvases(manifest)
        if not canvases:
            return "no_canvases", None, []

        host = (urlparse(manifest_url).hostname or "").lower()
        archive = host.split(".")[-2] if "." in host else host
        pae = hr50.extract_pae_summary(src)

        selected = hr50.select_interior_canvases(canvases, max_pages=max_pages + 4)
        saved_rows: List[Dict[str, Any]] = []

        for c in selected:
            if len(saved_rows) >= max_pages:
                break
            cidx = int(c["index"])
            svc = str(c.get("service_id") or "").rstrip("/")
            res_id = str(c.get("resource_id") or "")

            urls: List[str] = []
            if svc and hgv2.is_strict_allowed_url(svc):
                low = svc.lower()
                if "staatsbibliothek-berlin.de" in low:
                    if res_id and hgv2.is_strict_allowed_url(res_id):
                        urls.append(res_id)
                    urls.append(f"{svc}/full/full/0/default.jpg")
                elif "slub-dresden.de" in low:
                    if ".tif.medium.jpg" in svc:
                        large_svc = svc.replace(".tif.medium.jpg", ".tif.large.jpg")
                        urls.append(f"{large_svc}/full/{max_dim},/0/default.jpg")
                    urls.append(f"{svc}/full/{max_dim},/0/default.jpg")
                    urls.append(f"{svc}/full/!{max_dim},{max_dim}/0/default.jpg")
                else:
                    urls.append(f"{svc}/full/{max_dim},/0/default.jpg")
                    urls.append(f"{svc}/full/!{max_dim},{max_dim}/0/default.jpg")
                    urls.append(f"{svc}/full/full/0/default.jpg")
            if res_id and hgv2.is_strict_allowed_url(res_id) and res_id not in urls:
                urls.append(res_id)

            im: Optional[Image.Image] = None
            used_url = ""
            for u in urls:
                im = hr50.fetch_pil_image(session, u, timeout=22.0)
                if im is not None:
                    used_url = u
                    break
            if im is None:
                continue

            jpg_bytes, w, h = hr50.resize_and_encode_jpeg(im, max_dim=max_dim, quality=85)
            img_rgb = np.array(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"))
            ok_bar, n_st, n_br, _ = hr50.check_bar_staff_sanity(img_rgb)
            if not ok_bar:
                continue

            sha = hashlib.sha256(jpg_bytes).hexdigest()
            if seen_shas is not None and sha_lock is not None:
                with sha_lock:
                    if sha in seen_shas:
                        continue
                    seen_shas.add(sha)

            dst = pages_dir / f"{archive}_{query_composer}_{rism_id}_c{cidx + 1:03d}.jpg"
            mfs.atomic_write_bytes(dst, jpg_bytes)

            saved_rows.append(tag_variance_provenance({
                "path": str(dst),
                "sha256": sha,
                "rism_id": rism_id,
                "archive": archive,
                "manifest_url": manifest_url,
                "image_url": used_url,
                "license": lic_str,
                "canvas_idx": cidx + 1,
                "query_composer": query_composer,
                "composer": composer,
                "title": title,
                "pae": pae,
                "width": w,
                "height": h,
                "n_staves_est": n_st,
                "n_bars_est": n_br,
            }))

        if not saved_rows:
            return "no_music_canvases", None, []

        src_summary = {
            "rism_id": rism_id,
            "archive": archive,
            "manifest_url": manifest_url,
            "license": lic_str,
            "query_composer": query_composer,
            "composer": composer,
            "title": title,
            "pae": pae,
            "n_pages_downloaded": len(saved_rows),
            "sample_page_path": saved_rows[0]["path"],
        }
        return "ok", src_summary, saved_rows
    finally:
        session.close()


def run_harvest(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest_real_hw_expanded.jsonl"
    matches_path = out_dir / "new_catalog_matches.jsonl"
    summary_path = out_dir / "summary.json"

    eval_slugs = hr50.load_eval_exclusions()
    guard = mfs.build_combined_leakage_guards()
    seen_rism, seen_shas = load_all_existing_rism_ids(
        DEFAULT_EXISTING_MANIFESTS,
        own_manifest=manifest_path if args.resume else None,
    )
    print(
        f"[init] Loaded {len(seen_rism)} existing RISM IDs & {len(seen_shas)} SHA-256s for strict deduplication.",
        flush=True,
    )

    existing_own_rows: List[Dict[str, Any]] = []
    if args.resume and manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    existing_own_rows.append(json.loads(line))
                except Exception:
                    pass
    total_saved = len(existing_own_rows)
    print(f"[init] Resuming with {total_saved} already-saved pages in {manifest_path}", flush=True)

    by_comp_cat, by_comp_title, n_digital = load_expanded_digital_catalog()
    print(
        f"[init] Loaded commercial-clean PD digital catalog: {n_digital} scores, {len(by_comp_cat)} (composer, cat_key) keys.",
        flush=True,
    )

    by_archive: Counter[str] = Counter(r.get("archive", "unknown") for r in existing_own_rows)
    by_composer: Counter[str] = Counter(r.get("query_composer", "unknown") for r in existing_own_rows)
    by_license: Counter[str] = Counter(r.get("license", "unknown") for r in existing_own_rows)
    stats: Counter[str] = Counter()
    discovered_sources: Dict[str, Dict[str, Any]] = {}
    for r in existing_own_rows:
        rid = str(r.get("rism_id", ""))
        if rid and rid not in discovered_sources:
            discovered_sources[rid] = {
                "rism_id": rid,
                "archive": r.get("archive", ""),
                "manifest_url": r.get("manifest_url", ""),
                "license": r.get("license", ""),
                "query_composer": r.get("query_composer", ""),
                "composer": r.get("composer", ""),
                "title": r.get("title", ""),
                "pae": r.get("pae", ""),
                "n_pages_downloaded": 1,
                "sample_page_path": r.get("path", ""),
            }
        elif rid:
            discovered_sources[rid]["n_pages_downloaded"] += 1

    if not args.match_only and total_saved < args.target:
        # Round-robin across 44 composers, advancing page numbers per composer
        comp_pages: Dict[str, int] = {slug: start_p for slug, _q, start_p in EXPANDED_COMPOSERS}
        comp_exhausted: Set[str] = set()
        search_session = requests.Session()
        search_session.headers.update(hr50.RISM_HEADERS)
        sha_lock = threading.Lock()
        write_lock = threading.Lock()
        t0 = time.time()

        round_idx = 0
        max_in_flight = max(args.workers * 3, 12)
        in_flight: Dict[Any, str] = {}

        def _drain(block_for_one: bool = False) -> None:
            nonlocal total_saved
            if not in_flight:
                return
            done_futs = [f for f in list(in_flight) if f.done()]
            if not done_futs and block_for_one:
                for f in as_completed(list(in_flight)):
                    done_futs = [f]
                    break
            for fut in done_futs:
                cslug = in_flight.pop(fut)
                try:
                    status, src_sum, rows = fut.result()
                except Exception as exc:
                    status, src_sum, rows = f"exc:{type(exc).__name__}", None, []
                with write_lock:
                    stats[status] += 1
                    if rows and src_sum:
                        with manifest_path.open("a", encoding="utf-8") as mf:
                            for row in rows:
                                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                        total_saved += len(rows)
                        by_archive[src_sum["archive"]] += len(rows)
                        by_composer[cslug] += len(rows)
                        by_license[src_sum["license"]] += len(rows)
                        discovered_sources[src_sum["rism_id"]] = src_sum
                        if stats["ok"] % 15 == 0 or total_saved >= args.target:
                            elapsed = max(1.0, time.time() - t0)
                            print(
                                f"[progress] round={round_idx} comp={cslug} pages={total_saved}/{args.target} "
                                f"works={len(discovered_sources)} composers={len(by_composer)} "
                                f"rate={total_saved / elapsed:.2f}p/s archives={dict(by_archive.most_common(6))}",
                                flush=True,
                            )

        # Institution-filtered open archive queries (zero wasted Gallica/blocked fetches!)
        OPEN_ARCHIVE_FQS: Tuple[Tuple[str, str], ...] = (
            ("D-Mbs", "has-iiif:true"),       # BSB Munich (PDM 1.0 / CC0)
            ("D-B", "has-digitization:true"),  # SBB Berlin (PDM 1.0 / CC0)
            ("A-Wn", "has-digitization:true"), # ONB Vienna (PDM 1.0 / CC0)
            ("US-Wc", "has-digitization:true"),# Library of Congress (PD)
            ("D-Dl", "has-iiif:true"),         # SLUB Dresden (PDM 1.0 / CC0)
        )

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            while total_saved < args.target and len(comp_exhausted) < len(EXPANDED_COMPOSERS):
                round_idx += 1
                if round_idx > args.max_rounds:
                    break
                siglum, fq_dig = OPEN_ARCHIVE_FQS[(round_idx - 1) % len(OPEN_ARCHIVE_FQS)]
                for slug, q_str, _start_p in EXPANDED_COMPOSERS:
                    if total_saved >= args.target:
                        break
                    if slug in comp_exhausted:
                        continue
                    # Enforce VARIANCE.md §1 per-composer cap & 18c anti-overconcentration cap
                    if by_composer[slug] >= args.max_pages_per_composer:
                        continue
                    if COMPOSER_ERA_MAP.get(slug, "19c") == "18c":
                        era_18c_pages = sum(v for k, v in by_composer.items() if COMPOSER_ERA_MAP.get(k, "19c") == "18c")
                        if era_18c_pages >= int(args.target * 0.45):
                            continue
                    free_gb = shutil.disk_usage(str(out_dir.anchor or "D:\\")).free / (1024 ** 3)
                    if free_gb < 15.0:
                        print(f"[stop] Free disk space on D: below 15 GB ({free_gb:.2f} GB)", flush=True)
                        comp_exhausted.update(s for s, _, _ in EXPANDED_COMPOSERS)
                        break

                    # Independent page counter per (slug, siglum)
                    pk = f"{slug}|{siglum}"
                    page_num = comp_pages.get(pk, 1)
                    comp_pages[pk] = page_num + 1

                    params = [
                        ("mode", "sources"),
                        ("q", q_str),
                        ("fq", "source-type:manuscript"),
                        ("fq", f"siglum:{siglum}"),
                        ("fq", fq_dig),
                        ("rows", "40"),
                        ("page", str(page_num)),
                    ]
                    r = hr50.http_get(
                        search_session,
                        f"{hr50.RISM_API_BASE}/search",
                        params=params,
                        headers=hr50.RISM_HEADERS,
                        timeout=20.0,
                        retries=2,
                    )
                    if r is None:
                        stats["search_fail"] += 1
                        continue
                    try:
                        data_j = r.json()
                    except Exception:
                        stats["search_json_fail"] += 1
                        continue
                    finally:
                        r.close()

                    items = data_j.get("items") or []
                    if not items:
                        if fq_dig == "has-digital-object:true":
                            comp_exhausted.add(slug)
                        continue

                    cand_urls: List[str] = []
                    for it in items:
                        u = str(it.get("id") or "").strip()
                        if not u:
                            continue
                        rid = u.rstrip("/").split("/")[-1]
                        if rid in seen_rism:
                            stats["dedup_rism_skip"] += 1
                            continue
                        seen_rism.add(rid)
                        lbl = hr50._pick_lang_text(it.get("label"))
                        if lbl and hgv2.is_eval_blocked(lbl, guard):
                            stats["eval_blocked_pre"] += 1
                            continue
                        cand_urls.append(u)
                        if len(cand_urls) >= args.sources_per_composer_round:
                            break

                    for u in cand_urls:
                        if total_saved >= args.target:
                            break
                        while len(in_flight) >= max_in_flight:
                            _drain(block_for_one=True)
                            if total_saved >= args.target:
                                break
                        if total_saved >= args.target:
                            break
                        fut = ex.submit(
                            process_rism_source,
                            u,
                            slug,
                            pages_dir,
                            eval_slugs,
                            guard,
                            args.max_pages_per_work,
                            args.max_dim,
                            seen_shas,
                            sha_lock,
                        )
                        in_flight[fut] = slug
                    _drain(block_for_one=False)

            while in_flight:
                _drain(block_for_one=True)

        search_session.close()

    # Backfill & normalize ALL rows in manifest_real_hw_expanded.jsonl with VARIANCE.md §5.3 surgical provenance
    all_rows: List[Dict[str, Any]] = []
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            all_rows.append(tag_variance_provenance(rec))
    mfs.atomic_write_text(
        manifest_path,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + ("\n" if all_rows else ""),
    )

    by_era = Counter(r.get("era_bucket", "unknown") for r in all_rows)
    by_inst = Counter(r.get("instrumentation_tier", "unknown") for r in all_rows)
    by_style = Counter(r.get("style_bucket", "unknown") for r in all_rows)
    by_purpose = Counter(r.get("purpose_bucket", "unknown") for r in all_rows)
    by_orient = Counter(r.get("orientation", "unknown") for r in all_rows)
    by_archive = Counter(r.get("archive", "unknown") for r in all_rows)
    by_composer = Counter(r.get("query_composer", "unknown") for r in all_rows)
    by_license = Counter(r.get("license", "unknown") for r in all_rows)
    total_saved = len(all_rows)
    n_19_21 = by_era["19c"] + by_era["20c"] + by_era["21c"]
    era_19c_21c_share = round(n_19_21 / float(max(1, total_saved)), 4)

    # Rebuild discovered_sources from all_rows for exact catalog matching
    discovered_sources = {}
    for r in all_rows:
        rid = str(r.get("rism_id", ""))
        if rid and rid not in discovered_sources:
            discovered_sources[rid] = {
                "rism_id": rid,
                "archive": r.get("archive", ""),
                "manifest_url": r.get("manifest_url", ""),
                "license": r.get("license", ""),
                "query_composer": r.get("query_composer", ""),
                "composer": r.get("composer", ""),
                "title": r.get("title", ""),
                "pae": r.get("pae", ""),
                "n_pages_downloaded": 1,
                "sample_page_path": r.get("path", ""),
            }
        elif rid:
            discovered_sources[rid]["n_pages_downloaded"] += 1

    # Catalog matching across ALL newly discovered sources
    all_matches: List[Dict[str, Any]] = []
    for rid, srec in discovered_sources.items():
        all_matches.extend(match_source_against_catalog(srec, by_comp_cat, by_comp_title))

    mfs.atomic_write_text(
        matches_path,
        "\n".join(json.dumps(m, ensure_ascii=False) for m in all_matches) + ("\n" if all_matches else ""),
    )

    match_tiers = Counter(m["tier"] for m in all_matches)
    match_composers = Counter(m["match_key"].split("|", 1)[0] for m in all_matches)
    unique_matched_rism = len({m["rism_id"] for m in all_matches})

    summary = {
        "out_dir": str(out_dir),
        "total_new_pages": total_saved,
        "total_new_works": len(discovered_sources),
        "unique_composers_harvested": len(by_composer),
        "era_19c_21c_share": era_19c_21c_share,
        "variance_md_19c_21c_gate_pass": era_19c_21c_share >= 0.35,
        "by_era_bucket": dict(by_era.most_common()),
        "by_instrumentation_tier": dict(by_inst.most_common()),
        "by_style_bucket": dict(by_style.most_common()),
        "by_purpose_bucket": dict(by_purpose.most_common()),
        "by_orientation": dict(by_orient.most_common()),
        "by_archive": dict(by_archive.most_common()),
        "by_composer": dict(by_composer.most_common()),
        "by_license": dict(by_license.most_common()),
        "stats": dict(stats.most_common()),
        "digital_catalog_scores_indexed": n_digital,
        "digital_catalog_keys_indexed": len(by_comp_cat),
        "new_catalog_matches_total": len(all_matches),
        "new_catalog_matches_unique_rism_works": unique_matched_rism,
        "new_catalog_matches_by_tier": dict(match_tiers),
        "new_catalog_matches_by_composer": dict(match_composers.most_common()),
    }
    mfs.atomic_write_text(summary_path, json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[done] Saved {total_saved} NEW verified pages across {len(discovered_sources)} works, {len(by_composer)} composers (19c-21c share={era_19c_21c_share:.1%}).", flush=True)
    print(f"[done] Catalog matches: {len(all_matches)} ({unique_matched_rism} unique RISM works) -> {matches_path}", flush=True)
    print(f"[done] Summary written to {summary_path}", flush=True)
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pillar 2 Expanded RISM/IIIF Real-HW Harvester & Catalog Matcher")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--target", type=int, default=1800, help="Target number of NEW verified music pages")
    ap.add_argument("--workers", type=int, default=5, help="Polite HTTP worker threads (<=6)")
    ap.add_argument("--max-pages-per-work", type=int, default=8, help="Max verified music pages per manuscript")
    ap.add_argument("--max-pages-per-composer", type=int, default=90, help="VARIANCE.md per-composer cap")
    ap.add_argument("--sources-per-composer-round", type=int, default=6, help="Sources to inspect per composer per round")
    ap.add_argument("--max-rounds", type=int, default=8, help="Max round-robin passes across all composers")
    ap.add_argument("--max-dim", type=int, default=1536, help="Max image longest side in px")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--match-only", action="store_true", default=False)
    return ap.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run_harvest(parse_args()))

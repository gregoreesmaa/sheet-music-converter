#!/usr/bin/env python3
"""High-Recall Cross-Archive PAE + Catalog + Title GOLD Matcher (CPU-only).

Matches ALL local commercial-clean (PDM 1.0 / CC0 / CC-BY 4.0) historical
handwritten manuscript indices:
  - D:\\tmp\\hw-corpus-50k\\rism_iiif\\manifest.jsonl
  - D:\\tmp\\hw-corpus-50k\\archives_pd\\manifest.jsonl
  - D:\\tmp\\rism-pdm-hw\\manifest.jsonl
  - D:\\tmp\\rism-pdm-hw-extra\\manifest.jsonl
  - D:\\tmp\\hw_gold_harvest_v2\\manuscripts\\manifest.jsonl
  - D:\\tmp\\unlabeled-10k-real\\rism_hw\\manifest.jsonl (cross-joined by RISM ID)
  - D:\\tmp\\pdm-openscore-hw\\manifest.jsonl
  - D:\\tmp\\pdm-openscore-sq-hw\\manifest.jsonl
  - D:\\tmp\\pdm-bach-chopin-hw\\manifest.jsonl
  - D:\\tmp\\nifc-polish-hw\\manifest.jsonl
  - Enriched with D:\\tmp\\hw-corpus-50k\\verified_hw_index.jsonl quality/dhash gates

against the ENTIRE unified commercial-clean digital score catalog:
  - D:\\tmp\\hw_gold_harvest_v2\\digital_catalog.json
  - D:\\tmp\\openscore-lieder (CC0-1.0, T5 vocal+piano Lieder)
  - D:\\tmp\\openscore-sq-repo (CC0-1.0, T4 string quartets)
  - D:\\tmp\\corpus100k\\raw\\ossq-omr (CC0-1.0, T4 string quartets)
  - D:\\tmp\\corpus100k\\raw\\dcml-bach-chorales (CC0-1.0, T3/T4 Bach chorales)
  - D:\\tmp\\bach-chorales-fb (CC-BY-4.0, T3/T4 Bach chorales)
  - D:\\tmp\\nifc-chopin-repo\\kern (CC-BY-4.0, T3 piano)
  - D:\\tmp\\nifc-polish-scores-repo (CC-BY-4.0, T3/T5)
  - D:\\tmp\\corpus100k\\corpus100k_manifest.jsonl (commercial-clean PD allowlist)
  - D:\\tmp\\rism-20k-gold-v25\\PDMX.csv + pdmx_mxl (CC0 / publicdomain ONLY)
  - D:\\tmp\\hw-align\\rism_pae_100k_gold_matches.jsonl & digital_opening_100k_index.pkl.gz

Constraints enforced strictly:
  - 100% CPU-ONLY (CUDA_VISIBLE_DEVICES="", zero torch imports)
  - ZERO bytes written to C: (default output under D:\\tmp\\hw_scale_100x\\pae_gold_matches\\)
  - Global EvalBlocklist (suite31_hw 45p + NorthStar v0.1/v0.2 117p + gate20 + hw-mozart-k458
    + perceptual dHash distance >= 10)
  - Commercial-clean licenses ONLY (PDM 1.0 / CC0 / CC-BY 4.0 / Public Domain / EU-POPC2-PD-Art14);
    strictly excludes CC-BY-NC, debussy-omr/Gallica, openewld, cvc-muscima, rism-pdm-hw-intl.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
import os
from pathlib import Path
import pickle
import re
import sys
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import xml.etree.ElementTree as ET
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import fingerprint_harvester as fh  # noqa: E402
import modelfree_slicer as mfs  # noqa: E402

# ---------------------------------------------------------------------------
# Default paths (all on D:\tmp — zero bytes on C:)
# ---------------------------------------------------------------------------
DEFAULT_OUT_DIR = Path(r"D:\tmp\hw_scale_100x\pae_gold_matches")
DEFAULT_OUT_JSONL = DEFAULT_OUT_DIR / "gold_candidates_ranked.jsonl"
DEFAULT_OUT_SUMMARY = DEFAULT_OUT_DIR / "gold_candidates_summary.json"

DEFAULT_VERIFIED_HW_INDEX = Path(r"D:\tmp\hw-corpus-50k\verified_hw_index.jsonl")
DEFAULT_VERIFIED_20C21C_INDEX = Path(r"D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl")
DEFAULT_RISM_IIIF_MANIFEST = Path(r"D:\tmp\hw-corpus-50k\rism_iiif\manifest.jsonl")
DEFAULT_ARCHIVES_PD_MANIFEST = Path(r"D:\tmp\hw-corpus-50k\archives_pd\manifest.jsonl")
DEFAULT_RISM_PDM_HW_MANIFEST = Path(r"D:\tmp\rism-pdm-hw\manifest.jsonl")
DEFAULT_RISM_PDM_EXTRA_MANIFEST = Path(r"D:\tmp\rism-pdm-hw-extra\manifest.jsonl")
DEFAULT_HW_GOLD_V2_MANIFEST = Path(r"D:\tmp\hw_gold_harvest_v2\manuscripts\manifest.jsonl")
DEFAULT_RISM_HW_UNLABELED_MANIFEST = Path(r"D:\tmp\unlabeled-10k-real\rism_hw\manifest.jsonl")
DEFAULT_PDM_OPENSCORE_HW = Path(r"D:\tmp\pdm-openscore-hw\manifest.jsonl")
DEFAULT_PDM_OPENSCORE_SQ_HW = Path(r"D:\tmp\pdm-openscore-sq-hw\manifest.jsonl")
DEFAULT_PDM_BACH_CHOPIN_HW = Path(r"D:\tmp\pdm-bach-chopin-hw\manifest.jsonl")
DEFAULT_NIFC_POLISH_HW = Path(r"D:\tmp\nifc-polish-hw\manifest.jsonl")
# Swarm 1-10 Real-HW archival manifests
DEFAULT_ARCHIVE_SLUB_MANIFEST = Path(r"D:\tmp\hw_scale_100x\archive_slub\manifest.jsonl")
DEFAULT_ARCHIVE_BSB_SBB_MANIFEST = Path(r"D:\tmp\hw_scale_100x\archive_bsb_sbb\manifest.jsonl")
DEFAULT_ARCHIVE_ONB_LOC_BACH_MANIFEST = Path(r"D:\tmp\hw_scale_100x\archive_onb_loc_bach\manifest.jsonl")
DEFAULT_ARCHIVE_INTL_PDM_MANIFEST = Path(r"D:\tmp\hw_scale_100x\archive_intl_pdm\manifest.jsonl")
DEFAULT_ARCHIVE_MODERN_20C21C_MANIFEST = Path(r"D:\tmp\hw_scale_100x\archive_modern_20c21c\manifest.jsonl")
DEFAULT_REAL_HW_EXPANDED_MANIFEST = Path(r"D:\tmp\hw_scale_100x\real_hw_expanded\manifest_real_hw_expanded.jsonl")

DEFAULT_DIGITAL_CATALOG = Path(r"D:\tmp\hw_gold_harvest_v2\digital_catalog.json")
DEFAULT_CORPUS100K_MANIFEST = Path(r"D:\tmp\corpus100k\corpus100k_manifest.jsonl")
DEFAULT_PDMX_CSV = Path(r"D:\tmp\rism-20k-gold-v25\PDMX.csv")
DEFAULT_PDMX_MXL_DIR = Path(r"D:\tmp\rism-20k-gold-v25\pdmx_mxl")
DEFAULT_OPENSCORE_LIEDER_DIR = Path(r"D:\tmp\openscore-lieder")
DEFAULT_OPENSCORE_SQ_DIR = Path(r"D:\tmp\openscore-sq-repo")
DEFAULT_OSSQ_OMR_DIR = Path(r"D:\tmp\corpus100k\raw\ossq-omr")
DEFAULT_DCML_BACH_DIR = Path(r"D:\tmp\corpus100k\raw\dcml-bach-chorales")
DEFAULT_BACH_CHORALES_FB_DIR = Path(r"D:\tmp\bach-chorales-fb")
DEFAULT_NIFC_CHOPIN_DIR = Path(r"D:\tmp\nifc-chopin-repo\kern")
DEFAULT_NIFC_POLISH_DIR = Path(r"D:\tmp\nifc-polish-scores-repo")
DEFAULT_DIGITAL_SCORES_INTL_MANIFEST = Path(r"D:\tmp\hw_scale_100x\digital_scores_intl\manifest_digital_scores.jsonl")
DEFAULT_DIGITAL_SCORES_PD_MANIFEST = Path(r"D:\tmp\hw_scale_100x\digital_scores_pd\manifest_pd_digital_scores_all_eras.jsonl")
DEFAULT_PAE_100K_GOLD = Path(r"D:\tmp\hw-align\rism_pae_100k_gold_matches.jsonl")
DEFAULT_PAE_INDEX = Path(r"D:\tmp\hw-align\digital_opening_100k_index.pkl.gz")

# ---------------------------------------------------------------------------
# Commercial-Clean License & Exclusion Policies
# ---------------------------------------------------------------------------
EXCLUDED_PATH_SUBSTRINGS: Tuple[str, ...] = (
    "debussy-omr",
    "debussy_bnf",
    "gallica",
    "openewld",
    "corpus10x-nc",
    "cvc-muscima",
    "rism-pdm-hw-intl",
    "suite31",
    "gate20",
    "northstar",
    "mozart-k458",
    "mozart_k458",
    "hwsim_",
    "hw_sim_",
    "synth_",
)

ALLOWED_CORPUS100K_SOURCES: Set[str] = {
    "pdmx_dedup_clean",
    "nifc_polish_scores",
    "openscore_lieder",
    "nifc_chopin_first_editions",
    "malerlab_ossq_omr",
    "openscore_string_quartets",
    "dcml_bach_chorales",
}

ALLOWED_LICENSE_SUBSTRINGS: Tuple[str, ...] = (
    "publicdomain/mark/1.0",
    "public domain mark 1.0",
    "pdm 1.0",
    "pdm-1.0",
    "cc0",
    "cc-zero",
    "cc-by-4.0",
    "cc-by 4.0",
    "cc by 4.0",
    "publicdomain",
    "public domain",
    "domena publiczna",
    "eu-popc2-pd-art14",
)

FORBIDDEN_LICENSE_SUBSTRINGS: Tuple[str, ...] = (
    "by-nc",
    "nc-sa",
    "nc-nd",
    "non-commercial",
    "noncommercial",
    "all rights reserved",
    "in copyright",
    "rightsstatements.org/vocab/inc",
)

MIN_EVAL_DHASH_DIST = 10

# ---------------------------------------------------------------------------
# Composer & Catalog Normalization
# ---------------------------------------------------------------------------
COMPOSER_PATS: List[Tuple[str, re.Pattern[str]]] = [
    ("bach", re.compile(r"\bbach\b", re.I)),
    ("mozart", re.compile(r"\bmozart\b", re.I)),
    ("beethoven", re.compile(r"\bbeethoven\b", re.I)),
    ("haydn", re.compile(r"\bhaydn\b", re.I)),
    ("handel", re.compile(r"\b(?:handel|h[aä]ndel|haendel)\b", re.I)),
    ("chopin", re.compile(r"\bchopin\b", re.I)),
    ("schubert", re.compile(r"\bschubert\b", re.I)),
    ("schumann", re.compile(r"\bschumann\b", re.I)),
    ("brahms", re.compile(r"\bbrahms\b", re.I)),
    ("mendelssohn", re.compile(r"\bmendelssohn\b", re.I)),
    ("vivaldi", re.compile(r"\bvivaldi\b", re.I)),
    ("telemann", re.compile(r"\btelemann\b", re.I)),
    ("boccherini", re.compile(r"\bboccherini\b", re.I)),
    ("weber", re.compile(r"\bweber\b", re.I)),
    ("rossini", re.compile(r"\brossini\b", re.I)),
    ("gluck", re.compile(r"\bgluck\b", re.I)),
    ("liszt", re.compile(r"\bliszt\b", re.I)),
    ("pachelbel", re.compile(r"\bpachelbel\b", re.I)),
    ("scarlatti", re.compile(r"\bscarlatti\b", re.I)),
    ("corelli", re.compile(r"\bcorelli\b", re.I)),
    ("purcell", re.compile(r"\bpurcell\b", re.I)),
    ("dvorak", re.compile(r"\bdvo[rř][aá]k\b", re.I)),
    ("tchaikovsky", re.compile(r"\b(?:tchaikovsky|tschaikowsky|czajkowski)\b", re.I)),
    ("grieg", re.compile(r"\bgrieg\b", re.I)),
    ("wolf", re.compile(r"\bhugo\s+wolf\b|\bwolf,\s*hugo\b", re.I)),
    ("mahler", re.compile(r"\bmahler\b", re.I)),
    ("faure", re.compile(r"\bfaur[eé]\b", re.I)),
    ("franck", re.compile(r"\bfranck\b", re.I)),
    ("saint_saens", re.compile(r"\bsaint[- ]sa[eë]ns\b", re.I)),
    ("berlioz", re.compile(r"\bberlioz\b", re.I)),
    ("verdi", re.compile(r"\bverdi\b", re.I)),
    ("wagner", re.compile(r"\bwagner\b", re.I)),
    ("smetana", re.compile(r"\bsmetana\b", re.I)),
    ("viardot", re.compile(r"\bviardot\b", re.I)),
    ("moniuszko", re.compile(r"\bmoniuszko\b", re.I)),
    ("paderewski", re.compile(r"\bpaderewski\b", re.I)),
    ("szymanowski", re.compile(r"\bszymanowski\b", re.I)),
    ("wieniawski", re.compile(r"\bwieniawski\b", re.I)),
    ("oginski", re.compile(r"\bogi[nń]ski\b", re.I)),
    ("kurpinski", re.compile(r"\bkurpi[nń]ski\b", re.I)),
    ("elsner", re.compile(r"\belsner\b", re.I)),
    ("lipinski", re.compile(r"\blipi[nń]ski\b", re.I)),
    ("noskowski", re.compile(r"\bnoskowski\b", re.I)),
    ("zarzycki", re.compile(r"\bzarzycki\b", re.I)),
    ("karlowicz", re.compile(r"\bkar[lł]owicz\b", re.I)),
    ("dobrzynski", re.compile(r"\bdobrzy[nń]ski\b", re.I)),
    ("lessel", re.compile(r"\blessel\b", re.I)),
    ("szymanowska", re.compile(r"\bszymanowska\b", re.I)),
]

GENERIC_TITLE_TOKENS: Set[str] = {
    "sonata", "sonate", "sonatas", "sonaten", "sonatina", "sonatine",
    "concerto", "konzert", "concertos", "concertino",
    "symphony", "symphonie", "sinfonie", "sinfonia",
    "prelude", "preludes", "praeludium", "praludium", "preludium",
    "fugue", "fuge", "fuga", "fughetta",
    "etude", "etudes", "etuden", "study", "studies",
    "nocturne", "nocturnes", "nokturn",
    "mazurka", "mazurkas", "mazurek", "mazurki",
    "waltz", "waltzes", "valse", "valses", "walzer", "walc",
    "polonaise", "polonaises", "polonez",
    "impromptu", "ballade", "scherzo", "rondo", "fantasia", "fantasie", "fantasy",
    "variations", "variationen", "theme", "thema",
    "quartet", "quartett", "quartets", "quartette", "quatuor",
    "trio", "quintet", "quintett", "sextet", "duo", "duet", "duett",
    "mass", "messe", "missa", "requiem", "motet", "motette", "cantata", "kantate",
    "aria", "arie", "recitativo", "overture", "ouvertuere", "ouverture",
    "suite", "partita", "partitas", "divertimento", "serenade", "cassation",
    "allegro", "andante", "adagio", "largo", "presto", "vivace", "moderato",
    "menuetto", "minuet", "menuet", "gavotte", "bourree", "sarabande", "gigue",
    "lied", "lieder", "song", "songs", "gesang", "gesange", "chanson", "melodie",
    "choral", "chorale", "chorales", "psalm", "hymn", "hymnus", "canon", "kanon",
    "major", "minor", "dur", "moll", "majeur", "mineur", "maggiore", "minore",
    "piano", "klavier", "clavier", "cembalo", "organ", "orgel", "violin", "violine",
    "violoncello", "cello", "viola", "flute", "flote", "oboe", "clarinet", "voice",
    "manuscript", "copy", "autograph", "autografo", "abschrift", "kopia", "rekopisu",
    "excerpts", "arrangement", "arr", "part", "parts", "score", "partitur",
    "op", "opus", "no", "nr", "num", "book", "heft", "band", "vol", "volume",
    "in", "for", "fur", "fuer", "pour", "per", "und", "and", "et", "mit", "with",
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem",
    "the", "of", "to", "la", "le", "les", "du", "de", "di", "da", "del", "della",
}


def strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


_RE_PD_QUALIFIED = re.compile(
    r"^pd(?:\s*\((?:pre-\d{4}_ms|author_death<=19[0-5]\d|verified[^)]*)\))?$",
    re.I,
)


def is_commercial_clean_license(license_str: str) -> bool:
    low = (license_str or "").strip().lower()
    if not low:
        return False
    if any(bad in low for bad in FORBIDDEN_LICENSE_SUBSTRINGS):
        return False
    if _RE_PD_QUALIFIED.match(low):
        return True
    return any(ok in low for ok in ALLOWED_LICENSE_SUBSTRINGS)


def normalize_output_license(license_str: str) -> str:
    s = (license_str or "").strip()
    if s.lower() == "pd":
        return "Public Domain"
    return s


def is_excluded_path(path_or_id: str) -> bool:
    low = (path_or_id or "").replace("\\", "/").lower()
    return any(sub in low for sub in EXCLUDED_PATH_SUBSTRINGS)


def extract_composer(text: str) -> str:
    """Normalize classical composer surname, distinguishing relatives (C.P.E./J.C. Bach, M. Haydn, C. Schumann)."""
    if not text:
        return ""
    norm = strip_accents(text)
    if re.search(
        r"\bbach,\s*(?:august|johann\s+christian|johann\s+christoph|carl\s+philipp|wilhelm\s+friedemann)\b",
        norm,
        re.I,
    ):
        return ""
    if re.search(r"\b(?:c\.?\s*p\.?\s*e\.?|j\.?\s*c\.?|w\.?\s*f\.?)\s*bach\b", norm, re.I):
        return ""
    if re.search(r"\bhaydn,\s*michael\b|\bmichael\s+haydn\b", norm, re.I):
        return "mhaydn"
    if re.search(r"\bschumann,\s*clara\b|\bclara\s+schumann\b", norm, re.I):
        return "cschumann"
    if re.search(r"\bmendelssohn[- ]hensel\b|\bfanny\s+(?:mendelssohn|hensel)\b", norm, re.I):
        return "fmendelssohn"
    if re.search(r"\bmozart,\s*leopold\b|\bleopold\s+mozart\b", norm, re.I):
        return "lmozart"

    for name, pat in COMPOSER_PATS:
        if pat.search(text) or pat.search(norm):
            return name

    # Unambiguous catalog-prefix fallback when composer field is blank
    if re.search(r"\bbwv\.?\s*\d+", norm, re.I):
        return "bach"
    if re.search(r"\bhwv\.?\s*\d+", norm, re.I):
        return "handel"
    if re.search(r"\bkv\.?\s*\d+", norm, re.I):
        return "mozart"
    if re.search(r"\btwv\.?\s*\d+", norm, re.I):
        return "telemann"
    return ""


def extract_catalog_keys(text: str, composer_hint: str = "") -> Set[str]:
    """Extract normalized catalog keys (bwv, kv, hwv, rv, hob, op, woo, d, s, twv, z)."""
    cats: Set[str] = set()
    if not text:
        return cats

    # BWV ranges (e.g. BWV 846-869 -> bwv:846)
    for m in re.finditer(r"\bbwv\.?\s*(\d{1,4})\s*[-–]\s*(\d{1,4})\b", text, re.I):
        cats.add(f"bwv:{int(m.group(1))}")

    # Single BWV (exclude BWV Anh.) + optional movement/chorale number (BWV 153/5 or BWV 153.05)
    for m in re.finditer(r"\bbwv\.?\s*(?:(anh\.?)\s*)?(\d{1,4})(?:[./](\d{1,2}))?\b", text, re.I):
        if m.group(1):
            continue
        end = m.end()
        if end < len(text) and text[end : end + 2].lstrip().startswith(("-", "–")):
            continue
        num = int(m.group(2))
        cats.add(f"bwv:{num}")
        if m.group(3):
            cats.add(f"bwv:{num}:{int(m.group(3))}")

    if re.search(r"chromatische\s+fantasie\s+und\s+fuge", text, re.I):
        cats.add("bwv:903")

    # KV / K.V. / K. (Mozart)
    for m in re.finditer(r"\b(?:kv|k\.?\s*v\.?|k\.)\s*(\d{2,3}[a-z]?)\b", text, re.I):
        val = m.group(1).lower().lstrip("0") or "0"
        cats.add(f"kv:{val}")
    if composer_hint == "mozart":
        for m in re.finditer(r"\bk\s*(\d{2,3}[a-z]?)\b", text, re.I):
            val = m.group(1).lower().lstrip("0") or "0"
            cats.add(f"kv:{val}")

    # HWV (Handel, exclude Anh.)
    for m in re.finditer(r"\bhwv\.?\s*(?:(anh\.?)\s*)?(\d{1,3}[a-z]?)\b", text, re.I):
        if m.group(1):
            continue
        val = m.group(2).lower().lstrip("0") or "0"
        cats.add(f"hwv:{val}")

    # RV (Vivaldi, exclude Anh.)
    for m in re.finditer(r"\brv\.?\s*(?:(anh\.?)\s*)?(\d{1,3})\b", text, re.I):
        if m.group(1):
            continue
        cats.add(f"rv:{int(m.group(2))}")

    # Hob (Haydn)
    for m in re.finditer(r"\bhob\.?\s*([ivx]+)\s*[:\s/-]\s*(\d+)\b", text, re.I):
        cats.add(f"hob:{m.group(1).lower()}:{int(m.group(2))}")

    # Op. / Opus / Oeuvre (+ optional No. / Nr. / /M)
    for m in re.finditer(
        r"\b(?:op\.?|oeuv\.?|oeuvre|opus)\s*(\d{1,3})"
        r"(?:[\s,./]*(?:no?\.?|nr\.?|n\.)\s*(\d{1,2})|/(\d{1,2})\b)?",
        text,
        re.I,
    ):
        o = int(m.group(1))
        cats.add(f"op:{o}")
        sub = m.group(2) or m.group(3)
        if sub:
            cats.add(f"op:{o}:{int(sub)}")

    # RISM thematic catalog aliases for Beethoven (KinB), Brahms (McCB), Schumann (McCS), Clara Schumann (KochS)
    for m in re.finditer(r"\b(?:kinb|mccb|mccs|kochs)\s*(?:op\.?\s*)?(\d{1,3})(?:[.,/](\d{1,2}))?\b", text, re.I):
        o = int(m.group(1))
        cats.add(f"op:{o}")
        if m.group(2):
            cats.add(f"op:{o}:{int(m.group(2))}")

    # WoO (Beethoven / Brahms)
    for m in re.finditer(r"\bwoo\.?\s*(\d{1,3})\b", text, re.I):
        cats.add(f"woo:{int(m.group(1))}")

    # Schubert Deutsch numbers (D. 958, D-2 958, D 958)
    for m in re.finditer(r"\b(?:d-2|d\.)\s*(\d{1,3})\b", text, re.I):
        cats.add(f"d:{int(m.group(1))}")
    if composer_hint == "schubert":
        for m in re.finditer(r"\bd\s*(\d{2,3})\b", text, re.I):
            cats.add(f"d:{int(m.group(1))}")

    # Liszt Searle numbers (S. 161)
    if composer_hint == "liszt":
        for m in re.finditer(r"\bs\.?\s*(\d{2,3})\b", text, re.I):
            cats.add(f"s:{int(m.group(1))}")

    # Telemann TWV
    for m in re.finditer(r"\btwv\.?\s*(\d{1,2}\s*:\s*[a-g][0-9]+)\b", text, re.I):
        cats.add("twv:" + re.sub(r"\s+", "", m.group(1).lower()))

    # Purcell Z.
    if composer_hint == "purcell":
        for m in re.finditer(r"\bz\.?\s*(\d{2,3})\b", text, re.I):
            cats.add(f"z:{int(m.group(1))}")

    return cats


def normalize_title_tokens(title: str) -> Tuple[str, Set[str]]:
    """Normalize a work title to (canonical_phrase, informative_token_set) for high-precision title matching."""
    if not title:
        return "", set()
    # Take the primary clause before RISM semicolon metadata (e.g. "An ein Veilchen; Autograph; ...")
    head = title.split(";")[0]
    # Strip RISM key suffix after en-dash/em-dash (e.g. "Der Erlkönig–g-Moll")
    head = re.split(r"[–—]", head)[0]
    # Strip parenthetical editorial remarks
    head = re.sub(r"\([^)]*\)", " ", head)
    head = strip_accents(head).lower()
    # Replace punctuation with spaces
    head = re.sub(r"[^a-z0-9]+", " ", head).strip()
    raw_toks = [t for t in head.split() if len(t) >= 2 and not t.isdigit()]
    info_toks = {t for t in raw_toks if t not in GENERIC_TITLE_TOKENS}
    phrase = " ".join(raw_toks)
    return phrase, info_toks


def is_specific_catalog_key(cat: str) -> bool:
    """Return True if catalog key uniquely identifies a specific work/number (not a bare multi-piece op:N)."""
    if cat.startswith(("bwv:", "kv:", "hwv:", "rv:", "hob:", "woo:", "d:", "s:", "twv:", "z:")):
        return True
    if cat.startswith("op:") and cat.count(":") >= 2:
        return True
    return False


# ---------------------------------------------------------------------------
# Priority Tier Classification (T4 String Quartets > T5 Lieder > T3 Piano/Chorale)
# ---------------------------------------------------------------------------
_RE_QUARTET = re.compile(r"\b(?:string\s*quartet|streichquartett|quartet|quartett|quatuor)\b", re.I)
_RE_LIEDER = re.compile(r"\b(?:lied|lieder|song|songs|gesang|gesange|melodie|chanson|vocal|soprano|tenor|baritone)\b", re.I)
_RE_KEYBOARD = re.compile(
    r"\b(?:piano|pianoforte|klavier|clavier|cembalo|harpsichord|organ|orgel|choral|chorale|nocturne|mazurka|waltz|polonaise|prelude|etude|ballade|scherzo|sonata|partita)\b",
    re.I,
)


def classify_priority_tier(
    *,
    digital_corpus: str,
    work_n_staves: int,
    ms_n_staves: int,
    title: str,
    digital_path: str,
) -> Tuple[str, int]:
    """Classify candidate into prioritized ensemble tier (1=highest .. 5=lowest)."""
    corp = (digital_corpus or "").lower()
    blob = f"{title} {digital_path}".lower()

    # T4: String Quartets (Priority 1)
    if corp in ("openscore_sq", "openscore_string_quartets", "malerlab_ossq_omr"):
        return "T4_string_quartet", 1
    if work_n_staves == 4 and _RE_QUARTET.search(blob):
        return "T4_string_quartet", 1

    # T5: Vocal + Piano Lieder (Priority 2)
    if corp in ("openscore_lieder",):
        return "T5_vocal_piano_lieder", 2
    if work_n_staves == 3 and _RE_LIEDER.search(blob):
        return "T5_vocal_piano_lieder", 2

    # T3: Keyboard / Piano / Chorale (Priority 3)
    if corp in ("nifc_chopin", "nifc_chopin_first_editions", "dcml_bach_chorales", "bach_chorales_fb"):
        return "T3_keyboard_piano", 3
    if work_n_staves == 2 or (work_n_staves in (0, 2) and _RE_KEYBOARD.search(blob)):
        return "T3_keyboard_piano", 3

    # Other multi-staff (>= 2 staves)
    if work_n_staves >= 2 or ms_n_staves >= 2:
        return "T_other_multistaff", 4

    return "T_single_or_unknown", 5


# ---------------------------------------------------------------------------
# Fast Staff Count Detection (cached per digital path)
# ---------------------------------------------------------------------------
_STAFF_CACHE: Dict[str, int] = {}


def detect_digital_n_staves(path_str: str) -> int:
    if path_str in _STAFF_CACHE:
        return _STAFF_CACHE[path_str]
    if "::" in path_str:
        _STAFF_CACHE[path_str] = 0
        return 0
    path = Path(path_str)
    if not path.is_file():
        _STAFF_CACHE[path_str] = 0
        return 0
    ext = path.suffix.lower()
    n_staves = 0
    if ext == ".krn":
        try:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("**"):
                        n_staves = sum(1 for c in line.strip().split("\t") if c == "**kern")
                        break
        except Exception:
            n_staves = 0
    elif ext in (".mxl", ".xml", ".musicxml", ".mscx"):
        xml_bytes: Optional[bytes] = None
        try:
            if ext == ".mxl":
                with zipfile.ZipFile(path, "r") as zf:
                    names = [
                        n for n in zf.namelist()
                        if n.lower().endswith((".xml", ".musicxml")) and "meta-inf" not in n.lower()
                    ]
                    if names:
                        xml_bytes = zf.read(names[0])
            else:
                xml_bytes = path.read_bytes()
        except Exception:
            xml_bytes = None
        if xml_bytes:
            try:
                root = ET.fromstring(xml_bytes)
                if ext == ".mscx":
                    n_staves = len(root.findall(".//Score/Staff")) or len(root.findall(".//Part/Staff"))
                else:
                    total = 0
                    for part in root.findall(".//part"):
                        st_el = part.find(".//attributes/staves")
                        if st_el is not None and st_el.text and st_el.text.strip().isdigit():
                            total += int(st_el.text.strip())
                        else:
                            total += 1
                    n_staves = total
            except Exception:
                n_staves = 0
    _STAFF_CACHE[path_str] = n_staves
    return n_staves


# ---------------------------------------------------------------------------
# PAE Notation Parser & Strict GOLD Matcher (against SymbolicIndex)
# ---------------------------------------------------------------------------
_PAE_LETTER_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_PAE_LETTER_TO_DIATONIC = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
_PAE_DUR_TO_QUARTER = {
    "0": 8.0, "9": 8.0, "1": 4.0, "2": 2.0, "4": 1.0,
    "8": 0.5, "6": 0.25, "3": 0.125, "5": 0.0625, "7": 0.03125,
}
_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")


def parse_pae_keysig(pae_keysig: str) -> Optional[int]:
    s = (pae_keysig or "").strip().replace("[", "").replace("]", "")
    if not s:
        return None
    if s.lower() == "n":
        return 0
    head = s[0].lower()
    letters = re.findall(r"[A-Ga-g]", s[1:])
    if head == "b":
        return -len(letters)
    if head == "x":
        return len(letters)
    return None


def norm_time_sig(ts: str) -> str:
    s = (ts or "").strip().lower()
    if not s:
        return ""
    if s in ("c", "common", "4/4"):
        return "4/4"
    if s in ("c/", "cut", "alla breve", "2/2"):
        return "2/2"
    return s


def parse_raw_pae_to_notes(pae_str: str) -> Tuple[Optional[int], str, List[Tuple[int, fh.NoteEvent]]]:
    """Lightweight CPU parser for RISM Plaine & Easie strings (`%G-2 $bBEA @c 4.'E8B...`).

    Returns `(key_fifths, norm_time, list_of_(measure_idx, NoteEvent))`.
    """
    if not pae_str:
        return None, "", []
    s = pae_str.strip()
    key_fifths: Optional[int] = None
    time_sig = ""

    m_key = re.search(r"\$([xb][A-Ga-g\[\]]+|n)", s)
    if m_key:
        key_fifths = parse_pae_keysig(m_key.group(1))
    m_time = re.search(r"@([0-9]+/[0-9]+|c/|c)\b", s, re.I)
    if m_time:
        time_sig = norm_time_sig(m_time.group(1))

    # Strip header directives (%clef, $key, @time)
    body = re.sub(r"%[A-Za-z0-9+-]+", " ", s)
    body = re.sub(r"\$[A-Za-z0-9\[\]]+", " ", body)
    body = re.sub(r"@[A-Za-z0-9/]+", " ", body)

    # Key-signature default accidentals
    key_acc: Dict[str, int] = {}
    if key_fifths is not None:
        if key_fifths > 0:
            for ch in _SHARP_ORDER[: min(key_fifths, 7)]:
                key_acc[ch] = 1
        elif key_fifths < 0:
            for ch in _FLAT_ORDER[: min(-key_fifths, 7)]:
                key_acc[ch] = -1

    notes: List[Tuple[int, fh.NoteEvent]] = []
    octave = 4  # default single-prime ' = octave 4
    cur_dur = 1.0
    onset = 0.0
    measure_idx = 0
    bar_acc: Dict[str, int] = {}
    pending_acc: Optional[int] = None
    i = 0
    n = len(body)

    while i < n:
        ch = body[i]
        if ch in " \t\r\n{}()[]!+=":
            i += 1
            continue
        if ch == "/":
            measure_idx += 1
            bar_acc.clear()
            pending_acc = None
            i += 1
            continue
        if ch == "'":
            cnt = 0
            while i < n and body[i] == "'":
                cnt += 1
                i += 1
            octave = 3 + cnt  # ' -> 4, '' -> 5, ''' -> 6
            continue
        if ch == ",":
            cnt = 0
            while i < n and body[i] == ",":
                cnt += 1
                i += 1
            octave = 4 - cnt  # , -> 3, ,, -> 2
            continue
        if ch in _PAE_DUR_TO_QUARTER:
            cur_dur = _PAE_DUR_TO_QUARTER[ch]
            i += 1
            while i < n and body[i] == ".":
                cur_dur *= 1.5
                i += 1
            continue
        if ch == ".":
            cur_dur *= 1.5
            i += 1
            continue
        if ch in ("x", "b", "n"):
            if ch == "x":
                if i + 1 < n and body[i + 1] == "x":
                    pending_acc = 2
                    i += 2
                else:
                    pending_acc = 1
                    i += 1
            elif ch == "b":
                if i + 1 < n and body[i + 1] == "b":
                    pending_acc = -2
                    i += 2
                else:
                    pending_acc = -1
                    i += 1
            else:
                pending_acc = 0
                i += 1
            continue
        if ch == "-":
            onset += cur_dur
            pending_acc = None
            i += 1
            continue
        if ch in _PAE_LETTER_TO_SEMITONE:
            if pending_acc is not None:
                acc = pending_acc
                bar_acc[ch] = acc
                pending_acc = None
            elif ch in bar_acc:
                acc = bar_acc[ch]
            else:
                acc = key_acc.get(ch, 0)
            midi = (octave + 1) * 12 + _PAE_LETTER_TO_SEMITONE[ch] + acc
            diatonic = octave * 7 + _PAE_LETTER_TO_DIATONIC[ch]
            notes.append(
                (
                    measure_idx,
                    fh.NoteEvent(
                        midi=midi,
                        diatonic=diatonic,
                        dur_q=cur_dur,
                        onset_q=onset,
                        staff=0,
                    ),
                )
            )
            onset += cur_dur
            i += 1
            continue
        i += 1

    return key_fifths, time_sig, notes


def pae_entropy_stats(notes: Sequence[fh.NoteEvent]) -> Tuple[int, float]:
    if not notes:
        return 0, 0.0
    uniq = len({n.midi for n in notes})
    if len(notes) < 2:
        return uniq, 0.0
    nz = sum(1 for a, b in zip(notes, notes[1:]) if a.midi != b.midi)
    return uniq, nz / (len(notes) - 1)


def _interval_rhythm_f1(q_notes: Sequence[fh.NoteEvent], r_notes: Sequence[fh.NoteEvent]) -> Tuple[float, float, int]:
    """Compare opening skyline interval & duration sequences between PAE query and digital reference."""
    m = min(len(q_notes), len(r_notes))
    if m < 4:
        return 0.0, 0.0, 999
    q_sub = q_notes[:m]
    r_sub = r_notes[:m]
    deltas = sorted(r.midi - q.midi for q, r in zip(q_sub, r_sub))
    delta_midi = deltas[len(deltas) // 2]

    q_iv = Counter(b.midi - a.midi for a, b in zip(q_sub, q_sub[1:]))
    r_iv = Counter(b.midi - a.midi for a, b in zip(r_sub, r_sub[1:]))
    iv_f1 = fh._bag_f1(q_iv, r_iv)

    q_dur = Counter(round(math.log2(max(n.dur_q, 1e-3)), 1) for n in q_sub)
    r_dur = Counter(round(math.log2(max(n.dur_q, 1e-3)), 1) for n in r_sub)
    rh_f1 = fh._bag_f1(q_dur, r_dur)
    return iv_f1, rh_f1, delta_midi


def _normalize_quality_rank(raw: Any, fallback_title: str) -> Tuple[int, int, float, int, str]:
    """Normalize heterogeneous corpus quality_rank tuples to a uniform comparable 5-tuple."""
    if isinstance(raw, tuple):
        if len(raw) == 5 and all(isinstance(x, (int, float)) for x in raw[:4]) and isinstance(raw[4], str):
            return (int(raw[0]), int(raw[1]), float(raw[2]), int(raw[3]), raw[4])
        if len(raw) == 6:
            return (int(raw[0]), int(raw[1]) * 2 + int(raw[2]), float(raw[3]), int(raw[4]), str(raw[5]))
        if len(raw) == 3 and isinstance(raw[1], int):
            return (int(raw[0]), int(raw[1]), 0.0, 0, str(raw[2]))
        if len(raw) == 2:
            return (int(raw[0]), 0, 0.0, 0, str(raw[1]))
    return (2, 0, 0.0, 0, str(fallback_title))


# ---------------------------------------------------------------------------
# Unified Commercial-Clean Digital Score Catalog Builder
# ---------------------------------------------------------------------------
class DigitalScoreCatalog:
    """In-memory index of all commercial-clean digital scores by (composer, cat_key) and (composer, title)."""

    def __init__(self) -> None:
        self.records: Dict[str, Dict[str, Any]] = {}  # canonical_path -> record
        self.by_comp_cat: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        self.by_comp_title_phrase: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        self.by_comp_title_token: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        self.corpus_counts: Counter[str] = Counter()

    def add_record(self, rec: Dict[str, Any]) -> None:
        path_str = str(rec.get("path") or "").strip()
        if not path_str or is_excluded_path(path_str):
            return
        lic = str(rec.get("license") or "")
        if not is_commercial_clean_license(lic):
            return

        comp = str(rec.get("composer") or "").strip().lower()
        title = str(rec.get("title") or "").strip()
        cats: Set[str] = set(rec.get("cats") or [])
        if not comp:
            comp = extract_composer(f"{title} {path_str}")
        if not comp:
            return
        cats.update(extract_catalog_keys(f"{title} {path_str}", composer_hint=comp))

        # Merge into existing path record if already seen
        if path_str in self.records:
            existing = self.records[path_str]
            new_cats = cats - set(existing["cats"])
            if new_cats:
                existing["cats"] = sorted(set(existing["cats"]) | new_cats)
                for c in new_cats:
                    self.by_comp_cat[(existing["composer"], c)].append(existing)
            return

        phrase, info_toks = normalize_title_tokens(title)
        stored = {
            "corpus": str(rec.get("corpus") or "unknown"),
            "work_id": str(rec.get("work_id") or f"{rec.get('corpus', 'dig')}:{Path(path_str).stem}"),
            "path": path_str,
            "composer": comp,
            "title": title,
            "license": lic,
            "cats": sorted(cats),
            "title_phrase": phrase,
            "title_tokens": info_toks,
            "n_staves": int(rec.get("n_staves") or 0),
            "is_on_disk": ("::" not in path_str) and Path(path_str).is_file(),
            "quality_rank": _normalize_quality_rank(rec.get("quality_rank"), title),
        }
        self.records[path_str] = stored
        self.corpus_counts[stored["corpus"]] += 1

        for c in stored["cats"]:
            self.by_comp_cat[(comp, c)].append(stored)

        if len(info_toks) >= 2 and phrase:
            self.by_comp_title_phrase[(comp, phrase)].append(stored)
            for tok in info_toks:
                self.by_comp_title_token[(comp, tok)].append(stored)

    def lookup_by_catalog(self, comp: str, cats: Set[str]) -> Tuple[List[Dict[str, Any]], List[str], bool]:
        """Return (digital_records, matched_cats, used_specific_key)."""
        if not comp or not cats:
            return [], [], False
        spec_cats = sorted(c for c in cats if is_specific_catalog_key(c))
        gen_cats = sorted(c for c in cats if not is_specific_catalog_key(c))

        # Prefer specific keys first
        for is_spec, key_list in ((True, spec_cats), (False, gen_cats)):
            if not key_list:
                continue
            hits: List[Dict[str, Any]] = []
            matched_keys: List[str] = []
            seen: Set[str] = set()
            for c in key_list:
                recs = self.by_comp_cat.get((comp, c), [])
                if recs:
                    matched_keys.append(c)
                    for r in recs:
                        if r["path"] not in seen:
                            seen.add(r["path"])
                            hits.append(r)
            if hits:
                return hits, matched_keys, is_spec
        return [], [], False

    def lookup_by_title(self, comp: str, title: str, min_jaccard: float = 0.85) -> List[Tuple[Dict[str, Any], float]]:
        """High-precision (composer, title) lookup for named Lieder/chorales/Polish works."""
        if not comp or not title:
            return []
        phrase, q_toks = normalize_title_tokens(title)
        if len(q_toks) < 2 or not phrase:
            return []

        results: List[Tuple[Dict[str, Any], float]] = []
        seen: Set[str] = set()

        # 1. Exact normalized title phrase
        for r in self.by_comp_title_phrase.get((comp, phrase), []):
            if r["path"] not in seen:
                seen.add(r["path"])
                results.append((r, 1.0))

        # 2. High-Jaccard informative token overlap
        cand_counts: Counter[str] = Counter()
        cand_by_path: Dict[str, Dict[str, Any]] = {}
        for tok in q_toks:
            for r in self.by_comp_title_token.get((comp, tok), []):
                p = r["path"]
                if p not in seen:
                    cand_counts[p] += 1
                    cand_by_path[p] = r

        for p, overlap in cand_counts.items():
            if overlap < 2:
                continue
            r = cand_by_path[p]
            r_toks = r["title_tokens"]
            if len(r_toks) < 2:
                continue
            jacc = overlap / len(q_toks | r_toks)
            if jacc >= min_jaccard:
                seen.add(p)
                results.append((r, jacc))

        results.sort(key=lambda x: (-x[1], not x[0]["is_on_disk"], x[0]["quality_rank"]))
        return results


def build_digital_catalog(
    *,
    digital_catalog_json: Path = DEFAULT_DIGITAL_CATALOG,
    openscore_lieder_dir: Path = DEFAULT_OPENSCORE_LIEDER_DIR,
    openscore_sq_dir: Path = DEFAULT_OPENSCORE_SQ_DIR,
    ossq_omr_dir: Path = DEFAULT_OSSQ_OMR_DIR,
    dcml_bach_dir: Path = DEFAULT_DCML_BACH_DIR,
    bach_chorales_fb_dir: Path = DEFAULT_BACH_CHORALES_FB_DIR,
    nifc_chopin_dir: Path = DEFAULT_NIFC_CHOPIN_DIR,
    nifc_polish_dir: Path = DEFAULT_NIFC_POLISH_DIR,
    corpus100k_manifest: Path = DEFAULT_CORPUS100K_MANIFEST,
    pdmx_csv: Path = DEFAULT_PDMX_CSV,
    pdmx_mxl_dir: Path = DEFAULT_PDMX_MXL_DIR,
    digital_scores_intl_manifest: Path = DEFAULT_DIGITAL_SCORES_INTL_MANIFEST,
    digital_scores_pd_manifest: Path = DEFAULT_DIGITAL_SCORES_PD_MANIFEST,
    extra_digital_manifests: Sequence[Path] = (),
) -> DigitalScoreCatalog:
    """Build the unified commercial-clean digital score catalog."""
    cat = DigitalScoreCatalog()

    # 1. OpenScore String Quartets (T4, CC0-1.0)
    if openscore_sq_dir.is_dir():
        for fp in sorted(openscore_sq_dir.rglob("*.mxl")):
            rel = str(fp.relative_to(openscore_sq_dir)).replace("_", " ")
            comp = extract_composer(rel)
            title = fp.parent.name.replace("_", " ")
            cat.add_record({
                "corpus": "openscore_sq",
                "work_id": f"openscore_sq:{fp.stem}",
                "path": str(fp),
                "composer": comp,
                "title": f"{title} {rel}",
                "license": "CC0-1.0",
                "n_staves": 4,
                "quality_rank": (0, rel),
            })

    # 2. Malerlab OSSQ-OMR String Quartets (T4, CC0-1.0)
    if ossq_omr_dir.is_dir():
        for fp in sorted(ossq_omr_dir.rglob("*.musicxml")):
            rel = str(fp.relative_to(ossq_omr_dir)).replace("_", " ")
            comp = extract_composer(rel)
            title = fp.parent.name.replace("_", " ")
            cat.add_record({
                "corpus": "malerlab_ossq_omr",
                "work_id": f"malerlab_ossq_omr:{fp.stem}",
                "path": str(fp),
                "composer": comp,
                "title": f"{title} {rel}",
                "license": "CC0-1.0",
                "n_staves": 4,
                "quality_rank": (0, rel),
            })

    # 3. OpenScore Lieder (T5, CC0-1.0)
    if openscore_lieder_dir.is_dir():
        for fp in sorted(openscore_lieder_dir.rglob("*.mxl")):
            rel = str(fp.relative_to(openscore_lieder_dir)).replace("_", " ")
            comp = extract_composer(rel)
            # Strip leading movement index like "02_Er_ist_gekommen"
            song_title = re.sub(r"^\d+[a-z]?[\s_-]+", "", fp.parent.name.replace("_", " "))
            cat.add_record({
                "corpus": "openscore_lieder",
                "work_id": f"openscore_lieder:{fp.stem}",
                "path": str(fp),
                "composer": comp,
                "title": song_title,
                "cats": extract_catalog_keys(rel, composer_hint=comp),
                "license": "CC0-1.0",
                "n_staves": 3,
                "quality_rank": (0, rel),
            })

    # 4. Bach Chorales FB (T3/T4, CC-BY-4.0)
    if bach_chorales_fb_dir.is_dir():
        for ext in ("*.musicxml", "*.krn"):
            for fp in sorted(bach_chorales_fb_dir.rglob(ext)):
                stem = fp.stem.replace("_", " ").replace("-", " ")
                cats = extract_catalog_keys(stem, composer_hint="bach")
                # Filenames like "153.05" or "bwv153_05"
                m_num = re.search(r"\b(\d{1,3})[._](\d{1,2})\b", fp.stem)
                if m_num:
                    cats.add(f"bwv:{int(m_num.group(1))}")
                    cats.add(f"bwv:{int(m_num.group(1))}:{int(m_num.group(2))}")
                cat.add_record({
                    "corpus": "bach_chorales_fb",
                    "work_id": f"bach_chorales_fb:{fp.stem}",
                    "path": str(fp),
                    "composer": "bach",
                    "title": stem,
                    "cats": cats,
                    "license": "CC-BY-4.0",
                    "n_staves": 2 if ext == "*.musicxml" else 4,
                    "quality_rank": (0, fp.stem),
                })

    # 5. DCML Bach Chorales (T3/T4, CC0-1.0)
    if dcml_bach_dir.is_dir():
        for fp in sorted(dcml_bach_dir.rglob("*.mscx")):
            stem = re.sub(r"^\d+\s+", "", fp.stem.replace("_", " "))
            cats = extract_catalog_keys(fp.stem, composer_hint="bach")
            cat.add_record({
                "corpus": "dcml_bach_chorales",
                "work_id": f"dcml_bach:{fp.stem}",
                "path": str(fp),
                "composer": "bach",
                "title": stem,
                "cats": cats,
                "license": "CC0-1.0",
                "n_staves": 2,
                "quality_rank": (0, fp.stem),
            })

    # 6. NIFC Chopin First Editions (T3, CC-BY-4.0)
    if nifc_chopin_dir.is_dir():
        for fp in sorted(nifc_chopin_dir.glob("*.krn")):
            stem = fp.stem
            cats: Set[str] = set()
            m_full = re.match(r"^(\d{3})-(\d{1,2})[a-z]?-[A-Za-z]+-(\d{3})(?:-.*)?$", stem)
            m_short = re.match(r"^(\d{3})-(\d{1,2})[a-z]?-[A-Za-z]+$", stem)
            if m_full:
                op_n, no_n = str(int(m_full.group(1))), str(int(m_full.group(3)))
                cats.update({f"op:{op_n}", f"op:{op_n}:{no_n}"})
            elif m_short:
                cats.add(f"op:{int(m_short.group(1))}")
            else:
                m_any = re.match(r"^(\d{3})-", stem)
                if m_any:
                    cats.add(f"op:{int(m_any.group(1))}")
            ed_rank = 0 if "-BH" in stem else (1 if "-Sm" in stem else (2 if "-ME" in stem else 3))
            cat.add_record({
                "corpus": "nifc_chopin",
                "work_id": f"nifc_chopin:{stem}",
                "path": str(fp),
                "composer": "chopin",
                "title": stem,
                "cats": cats,
                "license": "CC-BY-4.0",
                "n_staves": 2,
                "quality_rank": (0, ed_rank, stem),
            })

    # 7. NIFC Polish Scores (CC-BY-4.0)
    if nifc_polish_dir.is_dir():
        for fp in sorted(nifc_polish_dir.rglob("*.krn")):
            stem_clean = fp.stem.replace("-", " ").replace("_", " ")
            comp = extract_composer(stem_clean)
            if not comp:
                continue
            # Extract title segment after "--" if present
            parts = fp.stem.split("--")
            title = parts[-1].replace("-", " ").replace("_", " ") if len(parts) >= 2 else stem_clean
            cat.add_record({
                "corpus": "nifc_polish",
                "work_id": f"nifc_polish:{fp.stem}",
                "path": str(fp),
                "composer": comp,
                "title": title,
                "cats": extract_catalog_keys(stem_clean, composer_hint=comp),
                "license": "CC-BY-4.0",
                "n_staves": 0,
                "quality_rank": (0, fp.stem),
            })

    # 8. digital_catalog.json (hw_gold_harvest_v2 pre-curated catalog)
    if digital_catalog_json.is_file():
        raw_cat = json.loads(digital_catalog_json.read_text(encoding="utf-8"))
        for key_str, items in raw_cat.items():
            parts = key_str.split("|", 1)
            key_comp = parts[0] if len(parts) == 2 else ""
            key_cat = parts[1] if len(parts) == 2 else ""
            for it in items:
                p_str = str(it.get("path") or "").strip()
                if not p_str:
                    # PDMX entries in digital_catalog.json may store qm_id / mxl_member
                    qm = it.get("qm_id") or it.get("work_id") or ""
                    if qm and pdmx_mxl_dir.is_dir() and (pdmx_mxl_dir / f"{qm}.mxl").is_file():
                        p_str = str(pdmx_mxl_dir / f"{qm}.mxl")
                    else:
                        continue
                comp = str(it.get("composer") or key_comp).strip().lower()
                cats = {key_cat} if key_cat else set()
                if it.get("catalog_key"):
                    cats.add(str(it["catalog_key"]))
                cat.add_record({
                    "corpus": str(it.get("corpus") or "digital_catalog"),
                    "work_id": str(it.get("work_id") or f"{it.get('corpus', 'dc')}:{Path(p_str).stem}"),
                    "path": p_str,
                    "composer": comp,
                    "title": str(it.get("title") or Path(p_str).stem),
                    "cats": cats,
                    "license": str(it.get("license") or ""),
                    "n_staves": int(it.get("n_staves") or 0),
                    "quality_rank": (1, str(it.get("title") or "")),
                })

    # 9. corpus100k_manifest.jsonl (commercial-clean digital allowlist, deduplicated by path)
    if corpus100k_manifest.is_file():
        seen_c100k_paths: Set[str] = set()
        with corpus100k_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                src_id = str(r.get("source_id") or "")
                if src_id not in ALLOWED_CORPUS100K_SOURCES:
                    continue
                p_str = str(r.get("path") or "").strip()
                if not p_str or p_str in seen_c100k_paths:
                    continue
                seen_c100k_paths.add(p_str)
                # Prefer already-extracted local PDMX .mxl if available
                if src_id == "pdmx_dedup_clean" and "::" in p_str and pdmx_mxl_dir.is_dir():
                    qm_stem = Path(p_str.split("::", 1)[1]).stem
                    local_mxl = pdmx_mxl_dir / f"{qm_stem}.mxl"
                    if local_mxl.is_file():
                        p_str = str(local_mxl)
                comp_raw = str(r.get("composer") or "")
                title_raw = str(r.get("title") or "")
                comp = extract_composer(f"{comp_raw} {title_raw}")
                if not comp:
                    continue
                msum = r.get("musical_summary") or {}
                n_staves = int(msum.get("staves_per_system") or 0) if isinstance(msum, dict) else 0
                cat.add_record({
                    "corpus": src_id,
                    "work_id": str(r.get("score_id") or f"{src_id}:{Path(p_str.split('::')[-1]).stem}"),
                    "path": p_str,
                    "composer": comp,
                    "title": title_raw,
                    "cats": extract_catalog_keys(f"{comp_raw} {title_raw}", composer_hint=comp),
                    "license": str(r.get("license") or ""),
                    "n_staves": n_staves,
                    "quality_rank": (1 if src_id != "pdmx_dedup_clean" else 2, title_raw),
                })

    # 10. PDMX.csv (CC0 / publicdomain ONLY, n_notes >= 40)
    if pdmx_csv.is_file():
        with pdmx_csv.open("r", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                lic = (r.get("license") or "").strip().lower()
                if lic not in ("publicdomain", "cc-zero"):
                    continue
                blob = " ".join(
                    r.get(k, "") for k in ("composer_name", "artist_name", "title", "song_name", "subtitle")
                )
                comp = extract_composer(blob)
                if not comp:
                    continue
                cats = extract_catalog_keys(blob, composer_hint=comp)
                if not cats:
                    continue
                try:
                    n_notes = int(float(r.get("n_notes") or 0))
                except ValueError:
                    n_notes = 0
                if n_notes < 40:
                    continue
                try:
                    rating = float(r.get("rating") or 0.0)
                except ValueError:
                    rating = 0.0
                is_best = 0 if str(r.get("is_best_unique_arrangement", "")).lower() == "true" else 1
                is_rated = 0 if str(r.get("is_rated", "")).lower() == "true" else 1
                rel_path = (r.get("path") or "").strip()
                qm_stem = Path(rel_path).stem
                local_mxl = pdmx_mxl_dir / f"{qm_stem}.mxl"
                p_str = (
                    str(local_mxl)
                    if local_mxl.is_file()
                    else f"D:\\tmp\\corpus10x\\pdmx\\mxl.tar.gz::{rel_path.lstrip('./')}"
                )
                cat.add_record({
                    "corpus": "pdmx_cc0",
                    "work_id": f"pdmx:{qm_stem}",
                    "path": p_str,
                    "composer": comp,
                    "title": r.get("title") or r.get("song_name") or qm_stem,
                    "cats": cats,
                    "license": lic,
                    "n_staves": 0,
                    "quality_rank": (2, is_best, is_rated, -rating, -n_notes, qm_stem),
                })

    # 11. Swarm-9R digital_scores_intl (4,981 commercial-clean PD/CC0/CC-BY-4.0 scores)
    if digital_scores_intl_manifest.is_file():
        with digital_scores_intl_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p_str = str(r.get("path") or "").strip()
                if not p_str:
                    continue
                comp_raw = str(r.get("composer") or "")
                title_raw = str(r.get("title") or Path(p_str).stem)
                cat_raw = str(r.get("catalog_key") or "")
                comp = extract_composer(f"{comp_raw} {title_raw} {cat_raw} {p_str}")
                if not comp:
                    continue
                cats = extract_catalog_keys(f"{comp_raw} {title_raw} {cat_raw}", composer_hint=comp)
                src_repo = str(r.get("source_repo") or "digital_scores_intl")
                lic = normalize_output_license(str(r.get("license") or ""))
                cat.add_record({
                    "corpus": "digital_scores_intl",
                    "work_id": f"intl:{Path(p_str).stem}",
                    "path": p_str,
                    "composer": comp,
                    "title": title_raw,
                    "cats": cats,
                    "license": lic,
                    "n_staves": int(r.get("n_staves") or 0),
                    "quality_rank": (1, 0 if "PDMX" not in src_repo else 1, title_raw),
                })

    # 12. Swarm-5 digital_scores_pd all-eras (8,417 commercial-clean MusicXML scores, 85.4% 19c-20c)
    if digital_scores_pd_manifest.is_file():
        with digital_scores_pd_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p_str = str(r.get("musicxml") or r.get("path") or "").strip()
                if not p_str:
                    continue
                comp_raw = str(r.get("composer") or "")
                title_raw = str(r.get("title") or Path(p_str).stem)
                opus_raw = str(r.get("opus") or "")
                comp = extract_composer(f"{comp_raw} {title_raw} {opus_raw} {p_str}")
                if not comp:
                    continue
                cats = extract_catalog_keys(f"{comp_raw} {title_raw} {opus_raw}", composer_hint=comp)
                corp = str(r.get("corpus") or "digital_scores_pd")
                lic = normalize_output_license(str(r.get("license") or ""))
                q_tier = 0 if corp in (
                    "openscore_lieder", "openscore_string_quartets", "malerlab_ossq_omr",
                    "nifc_chopin", "nifc_polish",
                ) else 1
                cat.add_record({
                    "corpus": corp,
                    "work_id": f"pd_all_eras:{corp}:{Path(p_str).stem}",
                    "path": p_str,
                    "composer": comp,
                    "title": title_raw,
                    "cats": cats,
                    "license": lic,
                    "n_staves": int(r.get("n_staves") or 0),
                    "quality_rank": (q_tier, title_raw),
                })

    # 13. Any extra user-supplied digital score manifests
    for extra_mp in extra_digital_manifests:
        if not extra_mp.is_file():
            continue
        with extra_mp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p_str = str(r.get("musicxml") or r.get("path") or "").strip()
                if not p_str:
                    continue
                comp_raw = str(r.get("composer") or "")
                title_raw = str(r.get("title") or Path(p_str).stem)
                cat_raw = str(r.get("catalog_key") or r.get("opus") or "")
                comp = extract_composer(f"{comp_raw} {title_raw} {cat_raw} {p_str}")
                if not comp:
                    continue
                cats = extract_catalog_keys(f"{comp_raw} {title_raw} {cat_raw}", composer_hint=comp)
                corp = str(r.get("corpus") or extra_mp.stem)
                lic = normalize_output_license(str(r.get("license") or ""))
                cat.add_record({
                    "corpus": corp,
                    "work_id": f"{corp}:{Path(p_str).stem}",
                    "path": p_str,
                    "composer": comp,
                    "title": title_raw,
                    "cats": cats,
                    "license": lic,
                    "n_staves": int(r.get("n_staves") or 0),
                    "quality_rank": (1, title_raw),
                })

    return cat


# ---------------------------------------------------------------------------
# Manuscript Loader (All Local PDM 1.0 / Commercial-Clean Indices)
# ---------------------------------------------------------------------------
def load_verified_hw_quality(verified_hw_index: Path) -> Dict[str, Dict[str, Any]]:
    """Map normalized lowercase image path -> verified_hw_index quality metadata."""
    out: Dict[str, Dict[str, Any]] = {}
    if not verified_hw_index.is_file():
        return out
    with verified_hw_index.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            p = str(r.get("path") or "").strip()
            if not p:
                continue
            out[p.lower()] = {
                "passed": bool(r.get("passed", False)),
                "is_music": bool(r.get("is_music", True)),
                "n_staves": int(r.get("n_staves") or 0),
                "n_bars": int(r.get("n_bars_detected") or 0),
                "eval_min_dhash_dist": r.get("eval_min_dhash_dist"),
                "is_double_spread": bool(r.get("is_double_spread", False)),
            }
    return out


def _extract_rism_id_from_url_or_str(val: str) -> str:
    if not val:
        return ""
    m = re.search(r"(\d{6,12})", str(val))
    return m.group(1) if m else str(val).strip()


def load_all_manuscript_pages(
    *,
    rism_iiif_manifest: Path = DEFAULT_RISM_IIIF_MANIFEST,
    archives_pd_manifest: Path = DEFAULT_ARCHIVES_PD_MANIFEST,
    rism_pdm_hw_manifest: Path = DEFAULT_RISM_PDM_HW_MANIFEST,
    rism_pdm_extra_manifest: Path = DEFAULT_RISM_PDM_EXTRA_MANIFEST,
    hw_gold_v2_manifest: Path = DEFAULT_HW_GOLD_V2_MANIFEST,
    rism_hw_unlabeled_manifest: Path = DEFAULT_RISM_HW_UNLABELED_MANIFEST,
    pdm_openscore_hw: Path = DEFAULT_PDM_OPENSCORE_HW,
    pdm_openscore_sq_hw: Path = DEFAULT_PDM_OPENSCORE_SQ_HW,
    pdm_bach_chopin_hw: Path = DEFAULT_PDM_BACH_CHOPIN_HW,
    nifc_polish_hw: Path = DEFAULT_NIFC_POLISH_HW,
    verified_20c21c_index: Path = DEFAULT_VERIFIED_20C21C_INDEX,
    archive_slub_manifest: Path = DEFAULT_ARCHIVE_SLUB_MANIFEST,
    archive_bsb_sbb_manifest: Path = DEFAULT_ARCHIVE_BSB_SBB_MANIFEST,
    archive_onb_loc_bach_manifest: Path = DEFAULT_ARCHIVE_ONB_LOC_BACH_MANIFEST,
    archive_intl_pdm_manifest: Path = DEFAULT_ARCHIVE_INTL_PDM_MANIFEST,
    archive_modern_20c21c_manifest: Path = DEFAULT_ARCHIVE_MODERN_20C21C_MANIFEST,
    real_hw_expanded_manifest: Path = DEFAULT_REAL_HW_EXPANDED_MANIFEST,
    extra_hw_manifests: Sequence[Path] = (),
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Load and deduplicate all commercial-clean manuscript pages across local archives."""
    pages_by_path: Dict[str, Dict[str, Any]] = {}
    rism_meta_by_id: Dict[str, Dict[str, Any]] = {}
    source_counts: Counter[str] = Counter()

    def _register(row: Dict[str, Any]) -> None:
        p = str(row.get("manuscript_page_path") or "").strip()
        if not p or is_excluded_path(p):
            return
        lic = str(row.get("manuscript_license") or "")
        if not is_commercial_clean_license(lic):
            return
        rid = str(row.get("rism_id") or "").strip()
        if rid and (row.get("composer") or row.get("title") or row.get("pae")):
            prev_m = rism_meta_by_id.get(rid)
            if prev_m is None or (row.get("pae") and not prev_m.get("pae")):
                rism_meta_by_id[rid] = {
                    "composer": row.get("composer", ""),
                    "title": row.get("title", ""),
                    "pae": row.get("pae", ""),
                    "bekern": row.get("bekern", ""),
                    "pae_keysig": row.get("pae_keysig", ""),
                    "pae_timesig": row.get("pae_timesig", ""),
                }

        k = p.lower()
        if k in pages_by_path:
            ex = pages_by_path[k]
            # Merge richer metadata
            for fld in ("rism_id", "composer", "title", "pae", "bekern", "direct_digital_path", "direct_digital_corpus"):
                if row.get(fld) and not ex.get(fld):
                    ex[fld] = row[fld]
            return
        pages_by_path[k] = row
        source_counts[row["archive_source"]] += 1

    # 1. rism_iiif (20,000 pages)
    if rism_iiif_manifest.is_file():
        with rism_iiif_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = str(r.get("rism_id") or "").strip()
                _register({
                    "manuscript_page_path": str(r.get("path") or ""),
                    "rism_id": rid,
                    "archive_work_id": f"rism:{rid}" if rid else Path(str(r.get("path") or "")).stem,
                    "archive_source": str(r.get("source") or "rism_iiif"),
                    "canvas_idx": int(r.get("canvas_idx") or 0),
                    "composer": str(r.get("composer") or ""),
                    "title": str(r.get("title") or ""),
                    "pae": str(r.get("pae") or ""),
                    "bekern": "",
                    "manuscript_license": str(r.get("license") or ""),
                    "n_staves": int(r.get("n_staves") or 0),
                    "n_bars": int(r.get("n_bars") or 0),
                })

    # 2. archives_pd (18,000 pages)
    if archives_pd_manifest.is_file():
        with archives_pd_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                wid = str(r.get("work_id") or "").strip()
                _register({
                    "manuscript_page_path": str(r.get("path") or ""),
                    "rism_id": "",
                    "archive_work_id": wid,
                    "archive_source": f"archives_pd:{r.get('archive', '')}",
                    "canvas_idx": int(r.get("canvas_idx") or 0),
                    "composer": str(r.get("composer") or ""),
                    "title": str(r.get("title") or ""),
                    "pae": "",
                    "bekern": "",
                    "manuscript_license": str(r.get("license") or ""),
                    "n_staves": int(r.get("n_staves") or 0),
                    "n_bars": int(r.get("n_bars") or 0),
                })

    # 3. rism-pdm-hw & rism-pdm-hw-extra (11,191 pages with PAE + bekern!)
    for src_label, mp in (("rism_pdm_hw", rism_pdm_hw_manifest), ("rism_pdm_extra", rism_pdm_extra_manifest)):
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = str(r.get("rism_id") or "").strip()
                lic = str(r.get("license_evidence") or ("PDM 1.0" if r.get("license_verified") else ""))
                pae_parts = []
                if r.get("pae_clef"):
                    pae_parts.append(f"%{r['pae_clef']}")
                if r.get("pae_keysig"):
                    pae_parts.append(f"${r['pae_keysig']}")
                if r.get("pae_timesig"):
                    pae_parts.append(f"@{r['pae_timesig']}")
                if r.get("pae_notation"):
                    pae_parts.append(str(r["pae_notation"]))
                _register({
                    "manuscript_page_path": str(r.get("image_path") or r.get("path") or ""),
                    "rism_id": rid,
                    "archive_work_id": f"rism:{rid}" if rid else Path(str(r.get("image_path") or "")).stem,
                    "archive_source": src_label,
                    "canvas_idx": int(r.get("canvas_index") or 0),
                    "composer": str(r.get("composer") or r.get("creator") or ""),
                    "title": str(r.get("title") or ""),
                    "pae": " ".join(pae_parts),
                    "bekern": str(r.get("bekern") or ""),
                    "pae_keysig": str(r.get("pae_keysig") or ""),
                    "pae_timesig": str(r.get("pae_timesig") or ""),
                    "manuscript_license": lic,
                    "n_staves": 0,
                    "n_bars": 0,
                })

    # 4. hw_gold_harvest_v2 (996 pages with PAE + target_composer/catalog_key)
    if hw_gold_v2_manifest.is_file():
        with hw_gold_v2_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = str(r.get("rism_id") or "").strip()
                _register({
                    "manuscript_page_path": str(r.get("path") or ""),
                    "rism_id": rid,
                    "archive_work_id": f"rism:{rid}" if rid else Path(str(r.get("path") or "")).stem,
                    "archive_source": f"hw_gold_v2:{r.get('archive', '')}",
                    "canvas_idx": int(r.get("canvas_idx") or 0),
                    "composer": str(r.get("composer") or r.get("target_composer") or ""),
                    "title": str(r.get("title") or ""),
                    "pae": str(r.get("pae") or ""),
                    "bekern": "",
                    "manuscript_license": str(r.get("license") or ""),
                    "n_staves": int(r.get("n_staves_est") or 0),
                    "n_bars": int(r.get("n_bars_est") or 0),
                    "hint_catalog_key": str(r.get("target_catalog_key") or ""),
                })

    # 5. Pre-linked commercial-clean PDM manifests (pdm-openscore-hw, pdm-openscore-sq-hw, pdm-bach-chopin-hw)
    for src_label, mp, default_corp in (
        ("pdm_openscore_hw", pdm_openscore_hw, "openscore_lieder"),
        ("pdm_openscore_sq_hw", pdm_openscore_sq_hw, "openscore_sq"),
        ("pdm_bach_chopin_hw", pdm_bach_chopin_hw, "bach_chorales_fb"),
    ):
        if not mp.is_file():
            continue
        with mp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = str(r.get("rism_id") or _extract_rism_id_from_url_or_str(str(r.get("rism_url") or "")))
                dig_path = str(r.get("openscore_mxl") or r.get("xml_path") or "")
                dig_lic = str(r.get("xml_license") or "CC0-1.0")
                ms_lic = str(r.get("rights") or ("PDM 1.0" if r.get("license_verified") else ""))
                title = str(r.get("title") or r.get("work") or r.get("rism_label") or "")
                for idx, pg_path in enumerate(r.get("page_paths") or [], start=1):
                    _register({
                        "manuscript_page_path": str(pg_path),
                        "rism_id": rid,
                        "archive_work_id": str(r.get("slug") or f"rism:{rid}"),
                        "archive_source": src_label,
                        "canvas_idx": idx,
                        "composer": str(r.get("composer") or ""),
                        "title": title,
                        "pae": "",
                        "bekern": "",
                        "manuscript_license": ms_lic,
                        "direct_digital_path": dig_path,
                        "direct_digital_corpus": str(r.get("corpus") or default_corp),
                        "direct_digital_license": dig_lic,
                        "hint_catalog_key": str(r.get("catalog_key") or ""),
                        "n_staves": 0,
                        "n_bars": 0,
                    })

    # 6. nifc-polish-hw (150 works, pre-linked to nifc-polish-scores-repo .krn)
    if nifc_polish_hw.is_file():
        nifc_base = nifc_polish_hw.parent
        with nifc_polish_hw.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("status") != "ok":
                    continue
                krn_rel = str(r.get("krn_rel_path") or "")
                dig_path = str(DEFAULT_NIFC_POLISH_DIR / krn_rel) if krn_rel else ""
                if not dig_path or not Path(dig_path).is_file():
                    xml_rel = str(r.get("xml_file") or "")
                    if xml_rel and (nifc_base / xml_rel).is_file():
                        dig_path = str(nifc_base / xml_rel)
                wid = str(r.get("work_id") or "")
                for pg in r.get("pages") or []:
                    pg_rel = pg.get("file") if isinstance(pg, dict) else str(pg)
                    if not pg_rel:
                        continue
                    pg_full = str(nifc_base / pg_rel) if not Path(pg_rel).is_absolute() else pg_rel
                    c_idx = int(pg.get("canvas_index_1based") or 0) if isinstance(pg, dict) else 0
                    _register({
                        "manuscript_page_path": pg_full,
                        "rism_id": "",
                        "archive_work_id": wid,
                        "archive_source": "nifc_polish_hw",
                        "canvas_idx": c_idx,
                        "composer": str(r.get("composer") or ""),
                        "title": str(r.get("title") or ""),
                        "pae": "",
                        "bekern": "",
                        "manuscript_license": str(r.get("scan_license") or ""),
                        "direct_digital_path": dig_path,
                        "direct_digital_corpus": "nifc_polish",
                        "direct_digital_license": str(r.get("krn_license") or "CC-BY-4.0"),
                        "n_staves": 0,
                        "n_bars": 0,
                    })

    # 7. unlabeled-10k-real/rism_hw (5,707 pages — cross-join RISM ID to inherit composer/title/PAE!)
    if rism_hw_unlabeled_manifest.is_file():
        rism_hw_base = rism_hw_unlabeled_manifest.parent
        with rism_hw_unlabeled_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = _extract_rism_id_from_url_or_str(str(r.get("id") or ""))
                img_rel = str(r.get("image_path") or "")
                img_full = str(rism_hw_base / img_rel) if img_rel and not Path(img_rel).is_absolute() else img_rel
                meta = rism_meta_by_id.get(rid, {})
                _register({
                    "manuscript_page_path": img_full,
                    "rism_id": rid,
                    "archive_work_id": f"rism:{rid}" if rid else str(r.get("id") or ""),
                    "archive_source": "rism_hw_unlabeled",
                    "canvas_idx": 1,
                    "composer": meta.get("composer", ""),
                    "title": meta.get("title", ""),
                    "pae": meta.get("pae", ""),
                    "bekern": meta.get("bekern", ""),
                    "pae_keysig": meta.get("pae_keysig", ""),
                    "pae_timesig": meta.get("pae_timesig", ""),
                    "manuscript_license": str(r.get("license") or ""),
                    "n_staves": 0,
                    "n_bars": 0,
                })

    # 8. verified_20c21c_index.jsonl (4,882 real 20c/21c historical HW pages; skip synthetic)
    if verified_20c21c_index.is_file():
        with verified_20c21c_index.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("synthetic"):
                    continue
                p_str = str(r.get("image_path") or r.get("path") or "")
                _register({
                    "manuscript_page_path": p_str,
                    "rism_id": str(r.get("rism_id") or "").strip(),
                    "archive_work_id": f"v20c21c:{Path(p_str).stem}",
                    "archive_source": f"verified_20c21c:{r.get('source', '')}",
                    "canvas_idx": 0,
                    "composer": str(r.get("composer") or ""),
                    "title": str(r.get("title") or ""),
                    "pae": "",
                    "bekern": "",
                    "manuscript_license": normalize_output_license(str(r.get("license") or "")),
                    "n_staves": 0,
                    "n_bars": 0,
                    "era_bucket": str(r.get("era_bucket") or r.get("era") or "20c_21c"),
                })

    def _clean_ms_composer(raw: Any) -> str:
        s = str(raw or "").strip()
        if s.lower().startswith(("http://", "https://")):
            return ""
        return s

    # 9. Swarm-1 archive_slub (2,230 pages)
    if archive_slub_manifest.is_file():
        with archive_slub_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                p_str = str(r.get("image") or r.get("path") or "")
                rid = str(r.get("rism_id") or "").strip()
                slub_id = str(r.get("slub_id") or "").strip()
                _register({
                    "manuscript_page_path": p_str,
                    "rism_id": rid,
                    "archive_work_id": f"rism:{rid}" if rid else (f"slub:{slub_id}" if slub_id else Path(p_str).stem),
                    "archive_source": "archive_slub",
                    "canvas_idx": int(r.get("canvas_idx") or 0),
                    "composer": _clean_ms_composer(r.get("composer")),
                    "title": str(r.get("title") or ""),
                    "pae": str(r.get("pae") or ""),
                    "bekern": "",
                    "manuscript_license": normalize_output_license(str(r.get("license") or "")),
                    "n_staves": int(r.get("n_staves_est") or r.get("n_staves") or 0),
                    "n_bars": 0,
                })

    # 10. Swarm-2 archive_bsb_sbb (2,285 pages)
    if archive_bsb_sbb_manifest.is_file():
        with archive_bsb_sbb_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                p_str = str(r.get("image") or r.get("path") or "")
                rid = str(r.get("rism_id") or "").strip()
                cat_id = str(r.get("catalog_id") or "").strip()
                _register({
                    "manuscript_page_path": p_str,
                    "rism_id": rid,
                    "archive_work_id": f"rism:{rid}" if rid else (f"bsb:{cat_id}" if cat_id else Path(p_str).stem),
                    "archive_source": f"archive_bsb_sbb:{r.get('archive', '')}",
                    "canvas_idx": int(r.get("canvas_idx") or 0),
                    "composer": _clean_ms_composer(r.get("composer")),
                    "title": str(r.get("title") or ""),
                    "pae": str(r.get("pae") or ""),
                    "bekern": "",
                    "manuscript_license": normalize_output_license(str(r.get("license") or "")),
                    "n_staves": int(r.get("n_staves_est") or r.get("n_staves") or 0),
                    "n_bars": 0,
                })

    # 11. Swarm-3 archive_onb_loc_bach (1,978 pages)
    if archive_onb_loc_bach_manifest.is_file():
        with archive_onb_loc_bach_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                p_str = str(r.get("path") or r.get("image") or "")
                rid = str(r.get("rism_id") or "").strip()
                _register({
                    "manuscript_page_path": p_str,
                    "rism_id": rid,
                    "archive_work_id": f"rism:{rid}" if rid else Path(p_str).stem,
                    "archive_source": f"archive_onb_loc_bach:{r.get('archive', '')}",
                    "canvas_idx": int(r.get("canvas_index") or r.get("canvas_idx") or 0),
                    "composer": _clean_ms_composer(r.get("composer")),
                    "title": str(r.get("title") or ""),
                    "pae": str(r.get("pae") or ""),
                    "bekern": "",
                    "manuscript_license": normalize_output_license(str(r.get("license") or "")),
                    "n_staves": int(r.get("n_staves") or 0),
                    "n_bars": int(r.get("n_bars") or 0),
                })

    # 12. Swarm-4 archive_intl_pdm (2,160 pages)
    if archive_intl_pdm_manifest.is_file():
        with archive_intl_pdm_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                p_str = str(r.get("image") or r.get("path") or "")
                rid = str(r.get("rism_id") or "").strip()
                cat_id = str(r.get("catalog_id") or "").strip()
                _register({
                    "manuscript_page_path": p_str,
                    "rism_id": rid,
                    "archive_work_id": f"rism:{rid}" if rid else (f"intl:{cat_id}" if cat_id else Path(p_str).stem),
                    "archive_source": f"archive_intl_pdm:{r.get('country', '')}",
                    "canvas_idx": int(r.get("canvas_index") or r.get("canvas_idx") or 0),
                    "composer": _clean_ms_composer(r.get("composer")),
                    "title": str(r.get("title") or ""),
                    "pae": str(r.get("pae") or ""),
                    "bekern": "",
                    "manuscript_license": normalize_output_license(str(r.get("license") or "")),
                    "n_staves": int(r.get("n_staves") or 0),
                    "n_bars": 0,
                    "era_bucket": str(r.get("era_bucket") or ""),
                })

    # 13. Swarm-8R archive_modern_20c21c (911 pages)
    if archive_modern_20c21c_manifest.is_file():
        with archive_modern_20c21c_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                p_str = str(r.get("image_path") or r.get("image") or r.get("path") or "")
                src_id = str(r.get("source_id") or "").strip()
                _register({
                    "manuscript_page_path": p_str,
                    "rism_id": str(r.get("rism_id") or "").strip(),
                    "archive_work_id": src_id or Path(p_str).stem,
                    "archive_source": f"archive_modern_20c21c:{r.get('archive', '')}",
                    "canvas_idx": int(r.get("canvas_idx") or 0),
                    "composer": _clean_ms_composer(r.get("composer")),
                    "title": str(r.get("title") or ""),
                    "pae": str(r.get("pae") or ""),
                    "bekern": "",
                    "manuscript_license": normalize_output_license(str(r.get("license") or "")),
                    "n_staves": int(r.get("staves") or r.get("n_staves") or 0),
                    "n_bars": 0,
                    "era_bucket": str(r.get("era_bucket") or r.get("era") or "20c_21c"),
                })

    # 14. Lead real_hw_expanded (1,601 pages, 987 with PAE incipits)
    if real_hw_expanded_manifest.is_file():
        with real_hw_expanded_manifest.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                p_str = str(r.get("path") or r.get("image") or "")
                rid = str(r.get("rism_id") or "").strip()
                _register({
                    "manuscript_page_path": p_str,
                    "rism_id": rid,
                    "archive_work_id": f"rism:{rid}" if rid else Path(p_str).stem,
                    "archive_source": f"real_hw_expanded:{r.get('archive', '')}",
                    "canvas_idx": int(r.get("canvas_idx") or 0),
                    "composer": _clean_ms_composer(r.get("composer")),
                    "title": str(r.get("title") or ""),
                    "pae": str(r.get("pae") or ""),
                    "bekern": "",
                    "manuscript_license": normalize_output_license(str(r.get("license") or "")),
                    "n_staves": int(r.get("n_staves_est") or r.get("n_staves") or 0),
                    "n_bars": int(r.get("n_bars_est") or r.get("n_bars") or 0),
                    "era_bucket": str(r.get("era_bucket") or ""),
                })

    # 15. Any extra user-supplied real-HW manifests
    for extra_mp in extra_hw_manifests:
        if not extra_mp.is_file():
            continue
        with extra_mp.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                p_str = str(r.get("image_path") or r.get("image") or r.get("path") or "")
                rid = str(r.get("rism_id") or "").strip()
                _register({
                    "manuscript_page_path": p_str,
                    "rism_id": rid,
                    "archive_work_id": f"rism:{rid}" if rid else str(r.get("work_id") or Path(p_str).stem),
                    "archive_source": f"extra:{extra_mp.parent.name}",
                    "canvas_idx": int(r.get("canvas_idx") or r.get("canvas_index") or 0),
                    "composer": _clean_ms_composer(r.get("composer")),
                    "title": str(r.get("title") or ""),
                    "pae": str(r.get("pae") or ""),
                    "bekern": str(r.get("bekern") or ""),
                    "manuscript_license": normalize_output_license(str(r.get("license") or "")),
                    "n_staves": int(r.get("n_staves") or r.get("n_staves_est") or 0),
                    "n_bars": int(r.get("n_bars") or r.get("n_bars_est") or 0),
                    "era_bucket": str(r.get("era_bucket") or r.get("era") or ""),
                })

    return list(pages_by_path.values()), dict(source_counts)


# ---------------------------------------------------------------------------
# PAE Precomputed + Live GOLD Matcher
# ---------------------------------------------------------------------------
def load_precomputed_pae_gold(pae_gold_jsonl: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load verified PAE GOLD matches from rism_pae_100k_gold_matches.jsonl keyed by rism_id."""
    by_rid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if not pae_gold_jsonl.is_file():
        return by_rid
    with pae_gold_jsonl.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r.get("rism_id") or "").strip()
            src_path = str(r.get("work_source_path") or "").strip()
            if not rid or not src_path or is_excluded_path(src_path):
                continue
            # Strict Stage 1 GOLD gate re-verification
            if not r.get("key_match") or not r.get("time_match") or int(r.get("delta_midi", 99)) != 0:
                continue
            if int(r.get("n_notes", 0)) < 8:
                continue
            if float(r.get("interval_f1", 0.0)) < 0.85 or float(r.get("rhythm_f1", 0.0)) < 0.75:
                continue
            if float(r.get("vote_score", 0.0)) < 3.0:
                continue
            if int(r.get("pae_unique_pitches", 0)) < 4 or float(r.get("pae_nonzero_iv_frac", 0.0)) < 0.45:
                continue
            by_rid[rid].append(r)
    return by_rid


def run_live_pae_matching(
    pages_with_pae: Sequence[Dict[str, Any]],
    pae_index_path: Path,
    already_matched_rids: Set[str],
    *,
    top_k: int = 8,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run strict Stage 1 PAE GOLD matching for unique RISM works with raw PAE strings against SymbolicIndex."""
    if not pae_index_path.is_file() or not pages_with_pae:
        return {}

    # Deduplicate by (rism_id, pae_string) so we only query each unique incipit once
    unique_queries: Dict[str, Tuple[str, str]] = {}
    for pg in pages_with_pae:
        rid = str(pg.get("rism_id") or "").strip()
        pae_str = str(pg.get("pae") or "").strip()
        if not rid or not pae_str or rid in already_matched_rids or rid in unique_queries:
            continue
        unique_queries[rid] = (pae_str, str(pg.get("title") or ""))

    if not unique_queries:
        return {}

    with gzip.open(pae_index_path, "rb") as f:
        sym_idx: fh.SymbolicIndex = pickle.load(f)

    # Filter out synthetic works from retrieval
    exclude_prefixes = ("hwsim_", "hw_sim_", "synth_")
    hits_by_rid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    work_hit_counts: Counter[str] = Counter()
    raw_hits: List[Tuple[str, Dict[str, Any]]] = []

    for rid, (pae_str, _title) in unique_queries.items():
        q_key, q_time, q_meas_notes = parse_raw_pae_to_notes(pae_str)
        q_notes = [ne for _, ne in q_meas_notes]
        if len(q_notes) < 8:
            continue
        uniq_p, nz_frac = pae_entropy_stats(q_notes)
        if uniq_p < 4 or nz_frac < 0.45:
            continue

        # Build a single-staff ParsedScore for SymbolicIndex.retrieve
        by_meas: Dict[int, List[fh.NoteEvent]] = defaultdict(list)
        for mi, ne in q_meas_notes:
            by_meas[mi].append(ne)
        measures = [
            fh.MeasureSummary(measure_idx=mi, staff_notes={0: ns})
            for mi, ns in sorted(by_meas.items())
        ]
        q_score = fh.ParsedScore(
            work_id=f"pae:{rid}",
            source_path="",
            n_staves=1,
            key_sig=q_key,
            time_sig=q_time,
            measures=measures,
        )
        ret = fh.retrieve_best_fit(q_score, sym_idx, top_k=top_k, exclude_prefixes=exclude_prefixes)
        for cand in ret.candidates:
            if cand.score < 3.0:
                continue
            wmeta = sym_idx.works[cand.work_idx]
            if is_excluded_path(wmeta.work_id) or is_excluded_path(wmeta.source_path):
                continue
            # Key & time parity
            if q_key is not None and wmeta.key_sig is not None and q_key != wmeta.key_sig:
                continue
            w_time = norm_time_sig(wmeta.time_sig)
            if q_time and w_time and q_time != w_time:
                if not ({q_time, w_time} == {"2/2", "4/4"}):
                    continue

            # Compare against each staff of the digital work
            best_f1 = (0.0, 0.0, 999, -1)
            staff_ids: Set[int] = set()
            for m in wmeta.measures:
                staff_ids.update(m.staff_notes.keys())
            for st in sorted(staff_ids):
                r_notes: List[fh.NoteEvent] = []
                for m in wmeta.measures:
                    r_notes.extend(m.staff_notes.get(st, []))
                if len(r_notes) < 8:
                    continue
                iv_f1, rh_f1, d_midi = _interval_rhythm_f1(q_notes, r_notes)
                if d_midi == 0 and iv_f1 >= 0.85 and rh_f1 >= 0.75:
                    if (iv_f1 + rh_f1) > (best_f1[0] + best_f1[1]):
                        best_f1 = (iv_f1, rh_f1, d_midi, st)

            if best_f1[3] >= 0:
                iv_f1, rh_f1, d_midi, st = best_f1
                raw_hits.append((
                    rid,
                    {
                        "work_id": wmeta.work_id,
                        "work_source_path": wmeta.source_path,
                        "work_n_staves": wmeta.n_staves,
                        "vote_score": round(float(cand.score), 4),
                        "interval_f1": round(iv_f1, 4),
                        "rhythm_f1": round(rh_f1, 4),
                        "combined_f1": round(0.5 * (iv_f1 + rh_f1), 4),
                        "delta_midi": d_midi,
                        "matched_staff": st,
                        "n_notes": len(q_notes),
                    },
                ))
                work_hit_counts[wmeta.work_id] += 1
                break  # keep best work per RISM ID

    # Attractor guard: reject digital works hit by > 3 distinct RISM works via PAE alone
    for rid, hit in raw_hits:
        if work_hit_counts[hit["work_id"]] > 3:
            continue
        hits_by_rid[rid].append(hit)

    return hits_by_rid


# ---------------------------------------------------------------------------
# Main Cross-Archive Matching Engine
# ---------------------------------------------------------------------------
def run_cross_archive_match(
    *,
    catalog: DigitalScoreCatalog,
    manuscript_pages: Sequence[Dict[str, Any]],
    verified_hw_quality: Dict[str, Dict[str, Any]],
    precomputed_pae_gold: Dict[str, List[Dict[str, Any]]],
    live_pae_gold: Dict[str, List[Dict[str, Any]]],
    guards: Sequence[Tuple[str, fh.EvalLeakageGuard]],
    max_digital_per_page: int = 3,
    require_existing_ms_file: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Cross-match all manuscript pages against the unified digital catalog with strict eval & license gates."""
    stats: Dict[str, Any] = {
        "total_manuscript_pages_scanned": len(manuscript_pages),
        "skipped_missing_ms_file": 0,
        "skipped_non_music_verified_hw": 0,
        "skipped_eval_dhash": 0,
        "skipped_eval_metadata": 0,
        "skipped_eval_digital": 0,
        "skipped_excluded_path": 0,
        "total_digital_catalog_works": len(catalog.records),
        "digital_catalog_by_corpus": dict(catalog.corpus_counts),
        "by_match_method": Counter(),
        "by_priority_tier": Counter(),
        "by_archive_source": Counter(),
        "by_digital_corpus": Counter(),
        "by_composer": Counter(),
    }

    # Combine precomputed + live PAE hits
    pae_by_rid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for src_map in (precomputed_pae_gold, live_pae_gold):
        for rid, items in src_map.items():
            pae_by_rid[rid].extend(items)

    # Pair dedup: (ms_path_lower, dig_path_lower) -> best candidate row
    best_by_pair: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _consider_pair(
        pg: Dict[str, Any],
        qmeta: Dict[str, Any],
        *,
        dig_path: str,
        dig_work_id: str,
        dig_corpus: str,
        dig_license: str,
        dig_n_staves: int,
        comp: str,
        cat_key: str,
        confidence: float,
        method: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not dig_path or is_excluded_path(dig_path) or is_excluded_path(dig_work_id):
            stats["skipped_excluded_path"] += 1
            return
        if not is_commercial_clean_license(dig_license):
            return

        # Eval blocklist on digital work + combined pair
        d_leaked, _ = mfs.check_eval_overlap(
            {
                "rism_id": pg.get("rism_id") or pg.get("archive_work_id") or "",
                "work_id": dig_work_id,
                "work_source_path": dig_path,
                "composer": comp or pg.get("composer", ""),
                "title": pg.get("title", ""),
            },
            guards,
        )
        if d_leaked:
            stats["skipped_eval_digital"] += 1
            return

        ms_path = pg["manuscript_page_path"]
        pair_key = (ms_path.lower(), dig_path.lower())

        # Upgrade if both PAE and catalog match the same pair
        prev = best_by_pair.get(pair_key)
        if prev is not None:
            prev_m = prev["match_method"]
            if (prev_m == "pae_exact_gold" and method.startswith("catalog_")) or (
                method == "pae_exact_gold" and prev_m.startswith("catalog_")
            ):
                method = "pae_and_catalog"
                confidence = max(prev["match_confidence"], confidence, 0.99)
                cat_key = cat_key or prev["catalog_key"]
            elif prev["match_confidence"] >= confidence:
                return

        n_staves_eff = dig_n_staves if dig_n_staves > 0 else detect_digital_n_staves(dig_path)
        ms_staves = int(qmeta.get("n_staves") or pg.get("n_staves") or 0)
        ms_bars = int(qmeta.get("n_bars") or pg.get("n_bars") or 0)
        tier_name, tier_rank = classify_priority_tier(
            digital_corpus=dig_corpus,
            work_n_staves=n_staves_eff,
            ms_n_staves=ms_staves,
            title=pg.get("title", ""),
            digital_path=dig_path,
        )
        is_on_disk = ("::" not in dig_path) and Path(dig_path).is_file()

        row: Dict[str, Any] = {
            "manuscript_page_path": ms_path,
            "image_path": ms_path,
            "rism_id": pg.get("rism_id", ""),
            "archive_work_id": pg.get("archive_work_id", ""),
            "archive_source": pg.get("archive_source", ""),
            "canvas_idx": int(pg.get("canvas_idx") or 0),
            "composer": comp,
            "title": pg.get("title", ""),
            "catalog_key": cat_key,
            "matched_digital_score_path": dig_path,
            "work_source_path": dig_path,
            "digital_work_id": dig_work_id,
            "work_id": dig_work_id,
            "digital_corpus": dig_corpus,
            "digital_license": dig_license,
            "manuscript_license": pg.get("manuscript_license", ""),
            "match_confidence": round(float(confidence), 4),
            "match_method": method,
            "priority_tier": tier_name,
            "priority_rank": tier_rank,
            "work_n_staves": n_staves_eff,
            "ms_n_staves": ms_staves,
            "ms_n_bars": ms_bars,
            "verified_hw_passed": bool(qmeta.get("passed", False)),
            "eval_min_dhash_dist": qmeta.get("eval_min_dhash_dist"),
            "is_file_on_disk": is_on_disk,
            "m_start_candidates": [0, 1],
        }
        if pg.get("era_bucket"):
            row["era_bucket"] = pg["era_bucket"]
        if extra:
            row.update(extra)
        best_by_pair[pair_key] = row

    for pg in manuscript_pages:
        ms_path = pg["manuscript_page_path"]
        if require_existing_ms_file and not Path(ms_path).is_file():
            stats["skipped_missing_ms_file"] += 1
            continue

        qmeta = verified_hw_quality.get(ms_path.lower(), {})
        if qmeta:
            if not qmeta.get("is_music", True):
                stats["skipped_non_music_verified_hw"] += 1
                continue
            dhash_d = qmeta.get("eval_min_dhash_dist")
            if dhash_d is not None and int(dhash_d) < MIN_EVAL_DHASH_DIST:
                stats["skipped_eval_dhash"] += 1
                continue

        # Eval blocklist on manuscript metadata
        ms_leaked, _ = mfs.check_eval_overlap(
            {
                "rism_id": pg.get("rism_id") or pg.get("archive_work_id") or "",
                "composer": pg.get("composer", ""),
                "title": pg.get("title", ""),
                "image_path": ms_path,
            },
            guards,
        )
        if ms_leaked:
            stats["skipped_eval_metadata"] += 1
            continue

        blob = f"{pg.get('composer', '')} {pg.get('title', '')}"
        comp = extract_composer(blob)
        cats = extract_catalog_keys(blob, composer_hint=comp)
        if pg.get("hint_catalog_key"):
            cats.add(str(pg["hint_catalog_key"]))

        # Method 1: Pre-linked commercial-clean archive direct links (pdm-openscore-*, pdm-bach-chopin-hw, nifc-polish-hw)
        if pg.get("direct_digital_path"):
            dpath = str(pg["direct_digital_path"])
            if ("::" in dpath) or Path(dpath).is_file():
                d_corp = str(pg.get("direct_digital_corpus") or "archive_direct")
                d_lic = str(pg.get("direct_digital_license") or "CC0-1.0")
                _consider_pair(
                    pg,
                    qmeta,
                    dig_path=dpath,
                    dig_work_id=f"{d_corp}:{Path(dpath).stem}",
                    dig_corpus=d_corp,
                    dig_license=d_lic,
                    dig_n_staves=0,
                    comp=comp or str(pg.get("composer") or "").split(",")[0].strip().lower(),
                    cat_key=sorted(cats)[0] if cats else "",
                    confidence=0.95,
                    method="archive_direct_link",
                )

        # Method 2: PAE Exact GOLD matches (precomputed + live)
        rid = str(pg.get("rism_id") or "").strip()
        if rid and rid in pae_by_rid:
            for hit in pae_by_rid[rid]:
                src_p = str(hit.get("work_source_path") or "")
                # Look up license/corpus from catalog or infer from path
                cat_rec = catalog.records.get(src_p)
                d_corp = cat_rec["corpus"] if cat_rec else _infer_corpus_from_path(src_p)
                d_lic = cat_rec["license"] if cat_rec else _infer_license_from_path(src_p)
                comb_f1 = float(hit.get("combined_f1") or 0.95)
                conf = min(1.0, 0.96 + 0.04 * comb_f1)
                _consider_pair(
                    pg,
                    qmeta,
                    dig_path=src_p,
                    dig_work_id=str(hit.get("work_id") or ""),
                    dig_corpus=d_corp,
                    dig_license=d_lic,
                    dig_n_staves=int(hit.get("work_n_staves") or 0),
                    comp=comp or (cat_rec["composer"] if cat_rec else ""),
                    cat_key=sorted(cats)[0] if cats else "",
                    confidence=conf,
                    method="pae_exact_gold",
                    extra={
                        "pae_vote_score": float(hit.get("vote_score") or 0.0),
                        "pae_interval_f1": float(hit.get("interval_f1") or 0.0),
                        "pae_rhythm_f1": float(hit.get("rhythm_f1") or 0.0),
                    },
                )

        # Method 3: Normalized (Composer, Catalog Key) Cross-Archive Match
        if comp and cats:
            dig_hits, matched_cats, is_spec = catalog.lookup_by_catalog(comp, cats)
            if dig_hits:
                # Prefer direct on-disk canonical corpora (OpenScore, NIFC, Bach) over archive tar PDMX
                dig_hits_sorted = sorted(
                    dig_hits,
                    key=lambda d: (not d["is_on_disk"], d["quality_rank"]),
                )
                conf = 0.92 if is_spec else 0.82
                method = "catalog_exact_specific" if is_spec else "catalog_exact_opus"
                cat_key_str = matched_cats[0] if matched_cats else ""
                for d in dig_hits_sorted[: max_digital_per_page * 2]:
                    _consider_pair(
                        pg,
                        qmeta,
                        dig_path=d["path"],
                        dig_work_id=d["work_id"],
                        dig_corpus=d["corpus"],
                        dig_license=d["license"],
                        dig_n_staves=d["n_staves"],
                        comp=comp,
                        cat_key=cat_key_str,
                        confidence=conf,
                        method=method,
                    )

        # Method 4: High-Precision Normalized (Composer, Title) Match (Lieder / Chorales / Named Polish works)
        if comp and pg.get("title"):
            title_hits = catalog.lookup_by_title(comp, pg["title"], min_jaccard=0.85)
            for d, jacc in title_hits[:max_digital_per_page]:
                conf = 0.90 if jacc >= 0.999 else round(0.84 + 0.05 * jacc, 4)
                _consider_pair(
                    pg,
                    qmeta,
                    dig_path=d["path"],
                    dig_work_id=d["work_id"],
                    dig_corpus=d["corpus"],
                    dig_license=d["license"],
                    dig_n_staves=d["n_staves"],
                    comp=comp,
                    cat_key=(d["cats"][0] if d["cats"] else ""),
                    confidence=conf,
                    method="composer_title_exact",
                )

    # Group by manuscript_page_path and cap to top `max_digital_per_page` distinct digital scores
    by_page: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in best_by_pair.values():
        by_page[row["manuscript_page_path"].lower()].append(row)

    ranked_rows: List[Dict[str, Any]] = []
    for _ms_k, rows in by_page.items():
        rows.sort(
            key=lambda r: (
                r["priority_rank"],
                -r["match_confidence"],
                not r["is_file_on_disk"],
                r["digital_work_id"],
            )
        )
        ranked_rows.extend(rows[:max_digital_per_page])

    # Global ranking: Priority Tier (T4 > T5 > T3 > Other) -> Confidence -> Verified HW -> On-disk -> Work/Canvas
    ranked_rows.sort(
        key=lambda r: (
            r["priority_rank"],
            -r["match_confidence"],
            not r["verified_hw_passed"],
            not r["is_file_on_disk"],
            r["rism_id"] or r["archive_work_id"],
            r["canvas_idx"],
            r["digital_work_id"],
        )
    )

    # Aggregate summary metrics
    unique_ms_pages: Set[str] = set()
    unique_ms_works: Set[str] = set()
    unique_digital_works: Set[str] = set()
    unique_work_pairs: Set[Tuple[str, str]] = set()
    on_disk_pages: Set[str] = set()
    tier_unique_works: Dict[str, Set[str]] = defaultdict(set)
    tier_unique_pages: Dict[str, Set[str]] = defaultdict(set)

    for r in ranked_rows:
        ms_p = r["manuscript_page_path"].lower()
        ms_w = r["rism_id"] or r["archive_work_id"]
        dig_w = r["digital_work_id"]
        unique_ms_pages.add(ms_p)
        unique_ms_works.add(ms_w)
        unique_digital_works.add(dig_w)
        unique_work_pairs.add((ms_w, dig_w))
        if r["is_file_on_disk"]:
            on_disk_pages.add(ms_p)
        tier = r["priority_tier"]
        tier_unique_works[tier].add(ms_w)
        tier_unique_pages[tier].add(ms_p)
        stats["by_match_method"][r["match_method"]] += 1
        stats["by_priority_tier"][tier] += 1
        stats["by_archive_source"][r["archive_source"]] += 1
        stats["by_digital_corpus"][r["digital_corpus"]] += 1
        if r["composer"]:
            stats["by_composer"][r["composer"]] += 1

    stats["total_candidate_rows"] = len(ranked_rows)
    stats["total_matched_unique_manuscript_works"] = len(unique_ms_works)
    stats["total_matched_unique_digital_works"] = len(unique_digital_works)
    stats["total_matched_unique_work_pairs"] = len(unique_work_pairs)
    stats["total_matched_manuscript_pages"] = len(unique_ms_pages)
    stats["total_matched_pages_digital_on_disk"] = len(on_disk_pages)
    stats["by_priority_tier_unique_works"] = {k: len(v) for k, v in sorted(tier_unique_works.items())}
    stats["by_priority_tier_unique_pages"] = {k: len(v) for k, v in sorted(tier_unique_pages.items())}
    stats["by_match_method"] = dict(stats["by_match_method"])
    stats["by_priority_tier"] = dict(stats["by_priority_tier"])
    stats["by_archive_source"] = dict(stats["by_archive_source"])
    stats["by_digital_corpus"] = dict(stats["by_digital_corpus"])
    stats["by_composer"] = dict(stats["by_composer"].most_common(30))

    return ranked_rows, stats


def _infer_corpus_from_path(path_str: str) -> str:
    low = path_str.lower()
    if "openscore-lieder" in low:
        return "openscore_lieder"
    if "openscore-sq" in low or "ossq" in low:
        return "openscore_sq"
    if "nifc-chopin" in low:
        return "nifc_chopin"
    if "nifc-polish" in low:
        return "nifc_polish"
    if "bach-chorales" in low or "dcml-bach" in low:
        return "bach_chorales_fb"
    if "pdmx" in low:
        return "pdmx_cc0"
    return "digital_index"


def _infer_license_from_path(path_str: str) -> str:
    low = path_str.lower()
    if is_excluded_path(low):
        return ""
    if any(k in low for k in ("openscore-lieder", "openscore-sq", "ossq-omr", "dcml-bach")):
        return "CC0-1.0"
    if any(k in low for k in ("nifc-chopin", "nifc-polish", "bach-chorales-fb")):
        return "CC-BY-4.0"
    if "pdmx" in low:
        return "CC0-1.0"
    return "Public Domain"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="High-Recall Cross-Archive PAE + Catalog + Title GOLD Matcher (CPU-only).")
    ap.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    ap.add_argument("--out-summary", type=Path, default=DEFAULT_OUT_SUMMARY)
    ap.add_argument("--max-digital-per-page", type=int, default=3)
    ap.add_argument("--skip-live-pae", action="store_true", help="Skip live SymbolicIndex PAE scan (use precomputed only)")
    ap.add_argument("--no-file-check", action="store_true", help="Skip Path.is_file() check on manuscript pages")
    ap.add_argument("--extra-hw-manifests", type=Path, nargs="*", default=[], help="Additional real-HW JSONL manifests")
    ap.add_argument("--extra-digital-manifests", type=Path, nargs="*", default=[], help="Additional digital score JSONL manifests")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    print("[Swarm-6] Building Global EvalBlocklist (suite31_hw 45p + NorthStar v0.1/v0.2 117p)...", flush=True)
    guards = mfs.build_combined_leakage_guards()

    print("[Swarm-6] Building unified commercial-clean digital score catalog...", flush=True)
    catalog = build_digital_catalog(extra_digital_manifests=args.extra_digital_manifests)
    print(f"  Digital catalog indexed: {len(catalog.records)} unique scores ({dict(catalog.corpus_counts)})", flush=True)

    print("[Swarm-6] Loading verified_hw_index quality & perceptual dHash metadata...", flush=True)
    verified_q = load_verified_hw_quality(DEFAULT_VERIFIED_HW_INDEX)
    print(f"  verified_hw_index rows: {len(verified_q)}", flush=True)

    print("[Swarm-6] Loading all local PDM 1.0 manuscript manifests...", flush=True)
    ms_pages, ms_src_counts = load_all_manuscript_pages(extra_hw_manifests=args.extra_hw_manifests)
    print(f"  Loaded {len(ms_pages)} deduplicated manuscript pages ({ms_src_counts})", flush=True)

    print("[Swarm-6] Loading precomputed PAE GOLD matches...", flush=True)
    pre_pae = load_precomputed_pae_gold(DEFAULT_PAE_100K_GOLD)
    print(f"  Precomputed PAE GOLD RISM works: {len(pre_pae)}", flush=True)

    live_pae: Dict[str, List[Dict[str, Any]]] = {}
    if not args.skip_live_pae:
        # rism_pdm_hw/extra were already exhaustively scanned in rism_pae_100k_gold_matches.jsonl;
        # run live PAE retrieval on the newly added rism_iiif & hw_gold_v2 PAE-bearing works.
        pae_pages = [
            p for p in ms_pages
            if p.get("pae") and p.get("rism_id")
            and not str(p.get("archive_source", "")).startswith(("rism_pdm_", "rism_hw_unlabeled"))
        ]
        print(f"[Swarm-6] Running live PAE incipit matching on {len(pae_pages)} new PAE-bearing pages...", flush=True)
        live_pae = run_live_pae_matching(pae_pages, DEFAULT_PAE_INDEX, set(pre_pae.keys()))
        print(f"  New live PAE GOLD RISM works: {len(live_pae)}", flush=True)

    print("[Swarm-6] Cross-matching manuscripts -> digital catalog (PAE + Direct + Catalog + Title)...", flush=True)
    ranked_rows, stats = run_cross_archive_match(
        catalog=catalog,
        manuscript_pages=ms_pages,
        verified_hw_quality=verified_q,
        precomputed_pae_gold=pre_pae,
        live_pae_gold=live_pae,
        guards=guards,
        max_digital_per_page=args.max_digital_per_page,
        require_existing_ms_file=not args.no_file_check,
    )
    stats["manuscript_sources_loaded"] = ms_src_counts
    stats["elapsed_seconds"] = round(time.perf_counter() - t0, 2)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = args.out_jsonl.with_suffix(".jsonl.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as f:
        for row in ranked_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(args.out_jsonl)

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    tmp_summary = args.out_summary.with_suffix(".json.tmp")
    tmp_summary.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_summary.replace(args.out_summary)

    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

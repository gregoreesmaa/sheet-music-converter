#!/usr/bin/env python3
"""IMSLP Full Category:Manuscripts (27k-page) Upstream PDM/CC0 PPN Crosswalk & Paired GOLD Downloader.

Expands D:\\tmp\\imslp_ppn_crosswalk\\ beyond the initial 7,104 holographs to the full
~27,263-page IMSLP Category:Manuscripts via polite imslp.org/api.php metadata queries ONLY
(ZERO scraping of /images/ or PDFs!).

Strict commercial-clean & zero-leakage guarantees:
  1. Prioritizes 1800s & 1900s works (composer death_year <= 1950; hard-rejects > 1950 or unknown).
  2. Strict Public Domain (|Copyright=Public Domain; rejects Non-PD, CC-BY-NC, CC-BY-SA,
     In Copyright, or any non-V/V/V IMSLP copyright tag).
  3. Allowlisted upstream commercial-clean PDM hosts ONLY:
       - SBB Berlin (Staatsbibliothek zu Berlin, PDM 1.0)
       - BSB Munich (Bayerische Staatsbibliothek; programmatic rights == PDM 1.0 gate)
       - SLUB Dresden (PDM 1.0)
       - Polona.pl (CBNPolona)
       - Library of Congress (LoC)
       - Sibley Music Library (SibleyScan)
       - Wienbibliothek im Rathaus (programmatic PDM 1.0 gate)
       - ONB / Oesterreichische Nationalbibliothek (programmatic has_noc_nc == False gate)
  4. HARD-REJECTS: BnF Gallica, Morgan Library, Bodleian, Italian State Archives
     (Internet Culturale / ICCU / SBN / Biblioteca Nazionale / Conservatori / Archivio di Stato),
     Juilliard, Beethoven-Haus, Ricordi, British Library, Archiv Musikverein, post-1950 composers,
     and ALL suite31_hw / NorthStar v0.3 / Vault-60 eval works.
  5. Cross-matches against local commercial-clean digital score corpora
     (digital_97k_meta_index.sqlite + OpenScore Lieder/SQ + PDMX-CC0 + Mutopia),
     writes D:\\tmp\\imslp_mss_gold_w2\\imslp_mss_candidates.jsonl, and downloads top verified
     19c-20c paired (canvases + MusicXML) into D:\\tmp\\imslp_mss_gold_w2\\ ready for
     scripts/align_cached_hw_symbolic.py.

CPU-only, TEMP/TMP forced to D:\\tmp\\imslp_mss_gold_w2\\tmp, ZERO C:\\ data writes.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TEMP"] = r"D:\tmp\imslp_mss_gold_w2\tmp"
os.environ["TMP"] = r"D:\tmp\imslp_mss_gold_w2\tmp"
os.environ["TMPDIR"] = r"D:\tmp\imslp_mss_gold_w2\tmp"
os.makedirs(r"D:\tmp\imslp_mss_gold_w2\tmp", exist_ok=True)

import argparse
import concurrent.futures
import json
import re
import shutil
import sqlite3
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))
import audit_hw_variance as awv  # noqa: E402

CROSSWALK_DIR = Path(r"D:\tmp\imslp_ppn_crosswalk")
CACHE_DIR = CROSSWALK_DIR / "cache"
OUT_FULL_ALLOWLISTED = CROSSWALK_DIR / "imslp_mss_full_allowlisted.jsonl"
OUT_FULL_SUMMARY = CROSSWALK_DIR / "summary_full.json"

GOLD_W2_DIR = Path(r"D:\tmp\imslp_mss_gold_w2")
OUT_CANDIDATES = GOLD_W2_DIR / "imslp_mss_candidates.jsonl"
OUT_PAIRED_MANIFEST = GOLD_W2_DIR / "paired_manifest.jsonl"
OUT_DOWNLOAD_SUMMARY = GOLD_W2_DIR / "download_summary.json"
IMAGES_DIR = GOLD_W2_DIR / "images"
MUSICXML_DIR = GOLD_W2_DIR / "musicxml"
MANIFESTS_DIR = GOLD_W2_DIR / "manifests"

SQLITE_CANDIDATE_PATHS = [
    Path(r"D:\tmp\mega_corpus_200gb\gold_harvest_v4_full97k\digital_97k_meta_index.sqlite"),
    Path(r"D:\tmp\mega_corpus_200gb\digital_97k_meta_index.sqlite"),
]
DIGITAL_MANIFEST_JSONL = Path(r"D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl")
OPENSCORE_LIEDER_DIR = Path(r"D:\tmp\openscore-lieder\scores")
OPENSCORE_SQ_DIR = Path(r"D:\tmp\openscore-sq-repo")
MUTOPIA_DIRS = [Path(r"D:\tmp\mutopia_wave1"), Path(r"D:\tmp\mutopia_pilot")]
NORTHSTAR_V03_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json")
PRIOR_DOWNLOAD_DIRS = [
    Path(r"D:\tmp\imslp_sbb_wien_gold1\images"),
    Path(r"D:\tmp\onb_gold1\canvases"),
]

UA = "SheetMusicConverter-OMR-Research/1.0 (commercial-clean PDM/CC0 metadata crosswalk; polite rate-limited)"

LEGACY_CACHE_FILES = [
    ("19c", "Category:Composers'_holographs_from_the_1800s", "Category_Composers__holographs_from_the_1800s.jsonl"),
    ("20c_21c", "Category:Composers'_holographs_from_the_1900s", "Category_Composers__holographs_from_the_1900s.jsonl"),
    ("19c", "Category:Manuscripts_from_the_1800s", "Category_Manuscripts_from_the_1800s.jsonl"),
    ("20c_21c", "Category:Manuscripts_from_the_1900s", "Category_Manuscripts_from_the_1900s.jsonl"),
]

# Strictly HARD-REJECT non-commercial / restricted archives
BANNED_ARCHIVES_RE = re.compile(
    r"gallica|bnf\.fr|\bf-pn\b|biblioth[eè]que nationale de france|"
    r"morgan library|themorgan\.org|"
    r"bodleian|ox\.ac\.uk|"
    r"internetculturale|iccu|sbn\.it|biblioteca nazionale|bibliotecanazionale|"
    r"bncf|bncr|archivio di stato|museibologna|gaspari|bibliotecamusicale|"
    r"conservatorio.{0,25}(napoli|milano|bologna|palermo|firenze|torino|roma|venezia)|"
    r"\bi-(?:mc|nc|bc|r|fn|vnm|tn|pl|pa|mo)\b|"
    r"juilliard|beethoven-haus|beethoven\.de|ricordi|"
    r"british library|bl\.uk|archiv\.musikverein|bdh-rd\.bne\.es",
    re.I,
)

# Strictly commercial-clean PDM allowlisted upstream templates
ALLOWLIST_TEMPLATES: List[Tuple[str, re.Pattern[str]]] = [
    ("SBB", re.compile(r"\{\{\s*(?:SBB|D-B)\s*(?:\|([^}]*))?\}\}", re.I)),
    ("SLUB", re.compile(r"\{\{\s*(?:SLUB|D-Dl)\s*(?:\|([^}]*))?\}\}", re.I)),
    ("BSB", re.compile(r"\{\{\s*(?:BSB|D-Mbs)\s*(?:\|([^}]*))?\}\}", re.I)),
    ("CBNPolona", re.compile(r"\{\{\s*(?:CBNPolona|Polona)\s*(?:\|([^}]*))?\}\}", re.I)),
    ("LoC", re.compile(r"\{\{\s*(?:LoC|LOC|LC)\s*(?:\|([^}]*))?\}\}", re.I)),
    ("SibleyScan", re.compile(r"\{\{\s*SibleyScan\s*(?:\|([^}]*))?\}\}", re.I)),
    ("Wienbibliothek", re.compile(r"\{\{\s*(?:Wienbibliothek|A-Wst)\s*(?:\|([^}]*))?\}\}", re.I)),
    ("ONB", re.compile(r"\{\{\s*(?:ONB|ÖNB|OeNB|A-Wn)\s*(?:\|([^}]*))?\}\}", re.I)),
]

ALLOWLIST_URL_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("SBB", re.compile(r"https?://(?:digital|content)\.staatsbibliothek-berlin\.de[^\s|\]}<>]+", re.I)),
    ("SLUB", re.compile(r"https?://(?:digital|iiif)\.slub-dresden\.de[^\s|\]}<>]+", re.I)),
    ("BSB", re.compile(r"https?://(?:www\.|daten\.|api\.)?digitale-sammlungen\.de[^\s|\]}<>]+", re.I)),
    ("CBNPolona", re.compile(r"https?://(?:www\.)?polona\.pl[^\s|\]}<>]+", re.I)),
    ("LoC", re.compile(r"https?://(?:www\.)?loc\.gov/[^\s|\]}<>]+", re.I)),
    ("SibleyScan", re.compile(r"https?://(?:urresearch\.rochester\.edu|hdl\.handle\.net/1802/)[^\s|\]}<>]+", re.I)),
    ("Wienbibliothek", re.compile(r"https?://(?:www\.)?digital\.wienbibliothek\.at[^\s|\]}<>]+", re.I)),
    ("ONB", re.compile(r"https?://(?:digital|iiif|data|api)\.onb\.ac\.at[^\s|\]}<>]+", re.I)),
]

MSS_MARKER_RE = re.compile(
    r"\{\{\s*Mss[A-Za-z]*\b|\bholograph\b|\bautograph\b|\bmanuscript\b|\bMS\b",
    re.I,
)

# IMSLP copyright tag like V/V/V vs N/V/V, C/V/V, V/C/V, etc.
VVV_TAG_RE = re.compile(r"\b([VNCT*])/([VNCT*])/([VNCT*])\b")

CATALOG_RE = re.compile(
    r"\b(op\.?\s*\d+[a-z]?|woo\.?\s*\d+[a-z]?|bwv\.?\s*\d+[a-z]?|kv\.?\s*\d+[a-z]?|"
    r"k\.?\s*\d+[a-z]?|d\.?\s*\d+[a-z]?|hob\.?\s*[ivx]+[:.\s]*\d+[a-z]?|"
    r"s\.?\s*\d+[a-z]?|trv\.?\s*\d+[a-z]?|wab\.?\s*\d+[a-z]?|sz\.?\s*\d+[a-z]?|"
    r"fp\.?\s*\d+[a-z]?|l\.?\s*\d+[a-z]?|h\.?\s*\d+[a-z]?|th\.?\s*\d+[a-z]?|"
    r"cnw\.?\s*\d+[a-z]?|bb\.?\s*\d+[a-z]?|b\.?\s*\d+[a-z]?|"
    r"mwv\.?\s*[a-z]?\s*\d+[a-z]?|wwv\.?\s*\d+[a-z]?|hwv\.?\s*\d+[a-z]?|"
    r"rv\.?\s*\d+[a-z]?|twv\.?\s*\d+[a-z]?|m\.?\s*\d+[a-z]?)\b",
    re.I,
)

STOPWORDS = {
    "the", "and", "for", "with", "from", "in", "of", "on", "to", "a", "an",
    "no", "nr", "op", "major", "minor", "flat", "sharp", "dur", "moll",
    "piano", "violin", "cello", "viola", "voice", "orchestra", "solo",
    "string", "quartet", "trio", "duo", "sonata", "concerto", "symphony",
    "de", "la", "le", "les", "des", "du", "et", "en", "pour", "der", "die", "das", "und", "mit", "fur",
    "piece", "pieces", "lieder", "lied", "songs", "song", "book", "vol", "set",
}

# Strictly commercial-clean digital sources (NO dcml_*, NO music21_corpus!)
ALLOW_DIGITAL_SOURCES = {
    "pdmx_curated",
    "corpus10x_pdmx",
    "openscore_lieder",
    "openscore_lieder_disk",
    "openscore_sq",
    "openscore_sq_disk",
    "ossq_omr",
    "bach_chorales_fb",
    "bach_chorales_fb_disk",
    "nifc_chopin",
    "nifc_polish",
    "nifc_polish_disk",
    "score_corpus_big500",
    "github_mutopia",
    "mutopia_disk",
    "zenodo_hauptstimme",
    "zenodo_haydn_op20",
    "zenodo_hymnody",
    "zenodo_guatemala_choirbook",
    "github_musetrainer",
}

FORMAT_PRIORITY = {
    "mxl": 0,
    "musicxml": 1,
    "xml": 2,
    "mscx": 3,
    "mscz": 4,
    "krn": 5,
    "mei": 6,
    "abc": 7,
}


# ---------------------------------------------------------------------------
# 1. Polite HTTP + IMSLP API Helpers
# ---------------------------------------------------------------------------

def api_get(params: Dict[str, Any], retries: int = 4) -> Dict[str, Any]:
    url = "https://imslp.org/api.php?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return {}


_THREAD_LOCAL = threading.local()


def _get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "http_session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": UA, "Accept": "application/json, image/*, */*"})
        _THREAD_LOCAL.http_session = sess
    return sess


def http_get_bytes(url: str, timeout: int = 25, retries: int = 3) -> bytes:
    sess = _get_http_session()
    for attempt in range(retries):
        try:
            resp = sess.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.content
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))
    return b""


def fetch_category_member_index(category_title: str = "Category:Manuscripts") -> List[Dict[str, Any]]:
    """Enumerate all (pageid, title) in Category:Manuscripts via list=categorymembers (cmlimit=500)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9_]+", "_", category_title).strip("_")
    cache_path = CACHE_DIR / f"{safe_name}_index.jsonl"
    if cache_path.is_file() and cache_path.stat().st_size > 10000:
        with cache_path.open("r", encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        print(f"[imslp] Loaded {len(rows)} cached index entries for {category_title}", flush=True)
        return rows

    print(f"[imslp] Indexing all pages in {category_title} via imslp.org/api.php...", flush=True)
    out: List[Dict[str, Any]] = []
    cmcontinue: Optional[str] = None
    batch = 0
    t0 = time.perf_counter()
    while True:
        params: Dict[str, Any] = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category_title,
            "cmtype": "page",
            "cmlimit": 500,
            "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        res = api_get(params)
        members = res.get("query", {}).get("categorymembers", [])
        for m in members:
            out.append({"pageid": int(m["pageid"]), "title": str(m["title"])})
        batch += 1
        if batch % 10 == 0:
            print(f"  [index] batch {batch}: {len(out)} pages ({time.perf_counter()-t0:.1f}s)", flush=True)
        cont = res.get("continue") or {}
        qcont = (res.get("query-continue") or {}).get("categorymembers") or {}
        cmcontinue = cont.get("cmcontinue") or qcont.get("cmcontinue")
        if not cmcontinue:
            break
        time.sleep(0.18)

    tmp = cache_path.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    os.replace(tmp, cache_path)
    print(f"[imslp] Indexed {len(out)} pages in {category_title} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return out


def extract_composer_from_title(title: str) -> Tuple[str, str]:
    m = re.match(r"^(.*)\(([^()]+)\)\s*$", title.strip())
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return title.strip(), ""


def fetch_composer_life_years(composers: Sequence[str]) -> Dict[str, Dict[str, Optional[int]]]:
    """Fetch exact composer birth & death years from IMSLP Category:<Composer> pages, cached."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    life_cache = CACHE_DIR / "composer_life_years.json"
    legacy_death_cache = CACHE_DIR / "composer_death_years.json"

    life_map: Dict[str, Dict[str, Optional[int]]] = {}
    if life_cache.is_file():
        life_map = json.loads(life_cache.read_text(encoding="utf-8"))
    if legacy_death_cache.is_file():
        old_d = json.loads(legacy_death_cache.read_text(encoding="utf-8"))
        for k, v in old_d.items():
            if k not in life_map:
                life_map[k] = {"birth": None, "death": v}

    missing = [c for c in sorted(set(composers)) if c and c not in life_map]
    if missing:
        print(f"[imslp] Fetching birth/death years for {len(missing)} composers...", flush=True)
        death_re = re.compile(r"\|\s*(?:Died|Death)\s+Year\s*=\s*(\d{4})", re.I)
        birth_re = re.compile(r"\|\s*(?:Born|Birth)\s+Year\s*=\s*(\d{4})", re.I)
        t0 = time.perf_counter()
        for i in range(0, len(missing), 50):
            chunk = missing[i : i + 50]
            titles = "|".join(f"Category:{c}" for c in chunk)
            try:
                res = api_get({
                    "action": "query",
                    "titles": titles,
                    "prop": "revisions",
                    "rvprop": "content",
                    "format": "json",
                })
                pages = res.get("query", {}).get("pages", {})
                found: Dict[str, Dict[str, Optional[int]]] = {}
                for _, p in pages.items():
                    cat_t = str(p.get("title", ""))
                    comp_name = cat_t[len("Category:"):] if cat_t.startswith("Category:") else cat_t
                    revs = p.get("revisions") or []
                    txt = revs[0].get("*", "") if revs else ""
                    md = death_re.search(txt)
                    mb = birth_re.search(txt)
                    found[comp_name] = {
                        "birth": int(mb.group(1)) if mb else None,
                        "death": int(md.group(1)) if md else None,
                    }
                for c in chunk:
                    life_map[c] = found.get(c, {"birth": None, "death": None})
            except Exception as e:
                print(f"  [warn] composer batch {i} error: {e}", flush=True)
                for c in chunk:
                    life_map.setdefault(c, {"birth": None, "death": None})
            if (i // 50 + 1) % 20 == 0:
                print(f"  [composers] {i+len(chunk)}/{len(missing)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            time.sleep(0.18)

        tmp = life_cache.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(life_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, life_cache)
        # Keep legacy composer_death_years.json in sync
        death_only = {k: v.get("death") for k, v in life_map.items()}
        tmp_d = legacy_death_cache.with_suffix(".json.tmp")
        tmp_d.write_text(json.dumps(death_only, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_d, legacy_death_cache)
    return life_map


def fetch_wikitext_for_pageids(
    pageids: Sequence[int],
    cache_path: Path,
    *,
    max_pages: Optional[int] = None,
) -> Dict[int, Dict[str, Any]]:
    """Fetch full wikitext for a list of IMSLP pageids in batches of 50, incrementally cached."""
    cached: Dict[int, Dict[str, Any]] = {}
    if cache_path.is_file():
        with cache_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                cached[int(r["pageid"])] = r

    target_ids = [pid for pid in pageids if pid not in cached]
    if max_pages is not None:
        target_ids = target_ids[:max_pages]

    if not target_ids:
        print(f"[imslp] All {len(pageids)} requested pageids already cached in {cache_path.name}", flush=True)
        return cached

    print(f"[imslp] Fetching wikitext for {len(target_ids)} NEW Category:Manuscripts pages (50/call)...", flush=True)
    t0 = time.perf_counter()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fout:
        for i in range(0, len(target_ids), 50):
            chunk = target_ids[i : i + 50]
            try:
                res = api_get({
                    "action": "query",
                    "pageids": "|".join(str(x) for x in chunk),
                    "prop": "revisions",
                    "rvprop": "content",
                    "format": "json",
                })
                pages = res.get("query", {}).get("pages", {})
                for pid_s, p in pages.items():
                    pid = int(pid_s)
                    revs = p.get("revisions") or []
                    wt = revs[0].get("*", "") if revs else ""
                    row = {
                        "pageid": pid,
                        "title": str(p.get("title", "")),
                        "category": "Category:Manuscripts",
                        "wikitext": wt,
                    }
                    cached[pid] = row
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
            except Exception as e:
                print(f"  [warn] wikitext batch {i} error: {e}", flush=True)
            if (i // 50 + 1) % 20 == 0 or i + len(chunk) >= len(target_ids):
                print(f"  [wikitext] {i+len(chunk)}/{len(target_ids)} fetched ({time.perf_counter()-t0:.1f}s)", flush=True)
            time.sleep(0.18)
    return cached


# ---------------------------------------------------------------------------
# 2. Upstream Library Parsing, Era Classification & Strict Rights/Blocklists
# ---------------------------------------------------------------------------

def infer_work_era(
    wikitext: str,
    death_yr: Optional[int],
    birth_yr: Optional[int] = None,
    cat_era_hint: Optional[str] = None,
) -> str:
    """Classify work era into '20c_21c', '19c', or '<=18c'."""
    # Check explicit composition year in wikitext first
    m_yr = re.search(
        r"\|\s*(?:Year/Date of Composition|Composition Year|Year of Composition)\s*=\s*[^\n]*?\b(1[5-9]\d{2}|20[0-2]\d)\b",
        wikitext or "",
        re.I,
    )
    if m_yr:
        yr = int(m_yr.group(1))
        if yr >= 1900:
            return "20c_21c"
        if yr >= 1800:
            return "19c"
        return "<=18c"

    if cat_era_hint in ("20c_21c", "19c", "<=18c"):
        return cat_era_hint

    if death_yr is not None:
        if death_yr >= 1910 and (birth_yr is None or birth_yr >= 1845):
            return "20c_21c"
        if death_yr >= 1805:
            return "19c"
        return "<=18c"
    return "19c"


def extract_id_and_iiif(lib: str, raw_arg: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract canonical upstream library ID and IIIF/API manifest URL."""
    s = (raw_arg or "").strip()
    if not s:
        return None, None
    first_part = s.split("|")[0].strip()

    if lib == "SBB":
        m = re.search(r"(PPN\d{6,12})", s, re.I)
        if m:
            ppn = m.group(1).upper()
            return ppn, f"https://content.staatsbibliothek-berlin.de/dc/{ppn}/manifest"
        return first_part or None, None

    if lib == "SLUB":
        m = re.search(r"(ppn[-_]?\d{6,12}|id\d{6,12})", s, re.I)
        if m:
            raw_id = m.group(1).lower().replace("_", "-")
            if raw_id.startswith("ppn") and not raw_id.startswith("ppn-"):
                raw_id = "ppn-" + raw_id[3:]
            return raw_id, f"https://iiif.slub-dresden.de/iiif/2/{raw_id}/manifest.json"
        m_num = re.search(r"(\d{6,12})", first_part)
        if m_num:
            raw_id = f"ppn-{m_num.group(1)}"
            return raw_id, f"https://iiif.slub-dresden.de/iiif/2/{raw_id}/manifest.json"
        return first_part or None, None

    if lib == "BSB":
        m = re.search(r"(bsb\d{6,12})", s, re.I)
        if m:
            bid = m.group(1).lower()
            return bid, f"https://api.digitale-sammlungen.de/iiif/presentation/v2/{bid}/manifest"
        m_num = re.search(r"\b(\d{8,10})\b", first_part)
        if m_num:
            bid = f"bsb{m_num.group(1)}"
            return bid, f"https://api.digitale-sammlungen.de/iiif/presentation/v2/{bid}/manifest"
        return first_part or None, None

    if lib == "CBNPolona":
        m = re.search(r"polona\.pl/(?:item|preview)/([^/?#\s|]+)", s, re.I)
        if m:
            pid = m.group(1)
            return pid, f"https://polona.pl/api/entities/{pid}"
        m_num = re.search(r"\b(\d{6,12})\b", first_part)
        if m_num:
            pid = m_num.group(1)
            return pid, f"https://polona.pl/api/entities/{pid}"
        return first_part or None, None

    if lib == "LoC":
        m = re.search(r"loc\.gov/item/([^/?#\s|]+)", s, re.I)
        if m:
            lid = m.group(1)
            return lid, f"https://www.loc.gov/item/{lid}/?fo=json"
        m2 = re.search(r"([a-z]+\d{6,14}|ihas\.[0-9]+|moldenhauer\.[0-9]+)", s, re.I)
        if m2:
            lid = m2.group(1)
            return lid, f"https://www.loc.gov/item/{lid}/?fo=json"
        return first_part or None, None

    if lib == "SibleyScan":
        m = re.search(r"(1802/\d+)", s)
        if m:
            sid = m.group(1)
            return sid, f"https://hdl.handle.net/{sid}"
        return first_part or None, None

    if lib == "Wienbibliothek":
        m = re.search(r"(?:titleinfo|pageview|v20|zoom)/(\d{4,10})", s, re.I)
        if m:
            vlid = m.group(1)
            return vlid, f"https://www.digital.wienbibliothek.at/i3f/v20/{vlid}/manifest"
        m_num = re.search(r"\b(\d{4,10})\b", first_part)
        if m_num:
            vlid = m_num.group(1)
            return vlid, f"https://www.digital.wienbibliothek.at/i3f/v20/{vlid}/manifest"
        return first_part or None, None

    if lib == "ONB":
        # Match ÖNB manifest IDs (e.g. 10031AC9, Z123456701, ABO/+Z..., AL00484346, /rep/13220AE9)
        m_v3 = re.search(r"iiif/presentation/v3/manifest/([A-Za-z0-9_+.-]+)", s, re.I)
        if m_v3:
            oid = m_v3.group(1)
            return oid, f"https://api.onb.ac.at/iiif/presentation/v3/manifest/{oid}"
        m_rep = re.search(r"data\.onb\.ac\.at/rep/([A-Za-z0-9_+.-]+)", s, re.I)
        if m_rep:
            oid = m_rep.group(1)
            return oid, f"https://api.onb.ac.at/iiif/presentation/v3/manifest/{oid}"
        m_al = re.search(r"\b(AL\d{6,10})\b", s, re.I)
        if m_al:
            aid = m_al.group(1).upper()
            return aid, f"https://data.onb.ac.at/rec/{aid}"
        m_abo = re.search(r"(Z\d{7,11})", s, re.I)
        if m_abo:
            oid = m_abo.group(1).upper()
            return oid, f"https://iiif.onb.ac.at/presentation/ABO/+{oid}/manifest"
        m_hex = re.search(r"\b([0-9A-F]{8,10})\b", s)
        if m_hex:
            oid = m_hex.group(1)
            return oid, f"https://api.onb.ac.at/iiif/presentation/v3/manifest/{oid}"
        return first_part or None, None

    return first_part or None, None


def is_strict_pd_vvv(block: str) -> bool:
    """Enforce strict |Copyright=Public Domain and reject any Non-PD / NC / non-V/V/V tag."""
    cp_m = re.search(r"\|\s*Copyright\s*=\s*([^\n|]+)", block, re.I)
    if not cp_m:
        return False
    cp_val = cp_m.group(1).strip()
    if cp_val.lower() != "public domain":
        return False
    if re.search(r"non-pd|cc-by-nc|cc-by-sa|not public domain|in copyright|noc-nc", block, re.I):
        return False
    # If an explicit IMSLP X/Y/Z copyright status tag appears, require strict V/V/V
    for tm in VVV_TAG_RE.finditer(block):
        if tm.groups() != ("V", "V", "V"):
            return False
    return True


def parse_imslp_manuscript_files(wikitext: str) -> List[Dict[str, Any]]:
    """Parse {{#fte:imslpfile|...}} blocks strictly filtered to PD (V/V/V) manuscripts from allowlisted PDM hosts."""
    results: List[Dict[str, Any]] = []
    if not wikitext:
        return results

    heading_re = re.compile(r"^(={2,5})\s*(.*?)\s*\1\s*$", re.M)
    headings = [(m.start(), m.group(2).strip().lower()) for m in heading_re.finditer(wikitext)]

    def section_is_mss(pos: int) -> bool:
        sec_stack: List[str] = []
        for hpos, htxt in headings:
            if hpos > pos:
                break
            sec_stack.append(htxt)
        recent = " ".join(sec_stack[-3:])
        return any(k in recent for k in ("manuscript", "autograph", "holograph", "sketches"))

    for m in re.finditer(r"\{\{#fte:imslpfile\b", wikitext, re.I):
        start = m.start()
        depth = 0
        i = start
        end = len(wikitext)
        while i < len(wikitext) - 1:
            two = wikitext[i : i + 2]
            if two == "{{":
                depth += 1
                i += 2
            elif two == "}}":
                depth -= 1
                i += 2
                if depth <= 0:
                    end = i
                    break
            else:
                i += 1
        block = wikitext[start:end]

        if not (section_is_mss(start) or bool(MSS_MARKER_RE.search(block))):
            continue
        if not is_strict_pd_vvv(block):
            continue
        if BANNED_ARCHIVES_RE.search(block):
            continue

        found_libs: List[Tuple[str, Optional[str], Optional[str]]] = []
        seen_lib_id: Set[Tuple[str, Optional[str]]] = set()
        for lib, pat in ALLOWLIST_TEMPLATES:
            for tm in pat.finditer(block):
                arg = tm.group(1) or ""
                lib_id, iiif_url = extract_id_and_iiif(lib, arg)
                if (lib, lib_id) not in seen_lib_id:
                    seen_lib_id.add((lib, lib_id))
                    found_libs.append((lib, lib_id, iiif_url))
        for lib, upat in ALLOWLIST_URL_PATTERNS:
            for um in upat.finditer(block):
                url_str = um.group(0).rstrip(".,;)]}")
                lib_id, iiif_url = extract_id_and_iiif(lib, url_str)
                if (lib, lib_id) not in seen_lib_id:
                    seen_lib_id.add((lib, lib_id))
                    found_libs.append((lib, lib_id, iiif_url or url_str))

        if not found_libs:
            continue

        found_libs.sort(key=lambda x: (0 if x[1] else 1, 0 if x[2] else 1))
        pub_m = re.search(r"\|\s*Publisher Information\s*=\s*([^\n]+)", block, re.I)
        notes_m = re.search(r"\|\s*Misc\. Notes\s*=\s*([^\n]+)", block, re.I)
        for lib, lib_id, iiif_url in found_libs:
            results.append({
                "library": lib,
                "upstream_id": lib_id,
                "iiif_or_api_url": iiif_url,
                "copyright": "Public Domain",
                "publisher_info": (pub_m.group(1).strip()[:200] if pub_m else ""),
                "misc_notes": (notes_m.group(1).strip()[:200] if notes_m else ""),
            })
    return results


# ---------------------------------------------------------------------------
# 3. Text Normalization, Eval Blocklist & Local Digital Index
# ---------------------------------------------------------------------------

def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm_surname(composer: str) -> str:
    s = strip_accents(composer or "").lower().strip()
    if "," in s:
        s = s.split(",", 1)[0].strip()
    else:
        parts = [p for p in re.split(r"[\s_]+", s) if p]
        s = parts[-1] if parts else ""
    return re.sub(r"[^a-z]", "", s)


def extract_catalog_keys(text: str) -> Set[str]:
    keys: Set[str] = set()
    for m in CATALOG_RE.finditer(strip_accents(text or "")):
        raw = re.sub(r"[\s.]+", "", m.group(1).lower())
        raw = raw.replace("kv", "k")
        keys.add(raw)
    return keys


def title_tokens(text: str) -> Set[str]:
    s = strip_accents(text or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return {t for t in s.split() if len(t) >= 3 and t not in STOPWORDS and not t.isdigit()}


def load_eval_blocklist_set() -> Tuple[Set[str], Any]:
    vault_bl = awv.load_vault60_blocklist()
    eval_substrings: Set[str] = {str(x).lower() for x in getattr(awv, "EXPLICIT_EVAL_SUBSTRINGS", ())}
    if NORTHSTAR_V03_MANIFEST.is_file():
        ns_data = json.loads(NORTHSTAR_V03_MANIFEST.read_text(encoding="utf-8"))
        pages = ns_data.get("pages", ns_data if isinstance(ns_data, list) else [])
        for p in pages:
            for k in ("work_id", "slug", "id", "title", "piece_id"):
                v = str(p.get(k) or "").strip().lower()
                if len(v) >= 5:
                    eval_substrings.add(v)
    return eval_substrings, vault_bl


def is_eval_blocked(title: str, composer: str, eval_substrings: Set[str], vault_bl: Any) -> Optional[str]:
    row_probe = {
        "image": f"{composer}_{title}",
        "group": f"{composer}_{title}",
        "title": title,
        "composer": composer,
        "source_id": title,
    }
    v60 = awv.check_vault60_blocklist(row_probe, vault_bl)
    if v60:
        return f"vault60:{v60}"
    ev = awv.check_eval_blocklist(row_probe)
    if ev:
        return f"awv_eval:{ev}"
    hay = strip_accents(f"{composer} {title}").lower()
    hay_compact = re.sub(r"[^a-z0-9]+", "-", hay)
    for tok in eval_substrings:
        if len(tok) >= 6 and (tok in hay or tok in hay_compact):
            return f"ns_v03_eval:{tok}"
    return None


_FORBIDDEN_LICENSE_RE = re.compile(
    r"(?:\b(?:by-nc|noc-nc|nc-nd|nc-sa|by-sa|by-nd|nc|sa|nd|inc)\b|"
    r"non[- ]?commercial|share[- ]?alike|no[- ]?derivatives|"
    r"in[- ]?copyright|inc/1\.0|rightsstatements\.org/vocab/inc|"
    r"all\s+rights\s+reserved|3\.0)",
    re.IGNORECASE,
)

_EXPLICIT_ALLOWED_LICENSE_RE = re.compile(
    r"(?:publicdomain/mark/1\.0|public\s+domain\s+mark\s*1\.0|\bpdm[- ]?1\.0\b|"
    r"publicdomain/zero/1\.0|\bcc0(?:[- ]?1\.0)?\b|"
    r"creativecommons\.org/licenses/by/4\.0|\bcc[- ]?by[- ]?4\.0\b|"
    r"\bmit\b|\bapache[- ]?2\.0\b|\bbsd\b)",
    re.IGNORECASE,
)

_EXPLICIT_IIIF_ALLOWED_RE = re.compile(
    r"(?:publicdomain/mark/1\.0|public\s+domain\s+mark\s*1\.0|\bpdm[- ]?1\.0\b|"
    r"publicdomain/zero/1\.0|\bcc0(?:[- ]?1\.0)?\b|"
    r"creativecommons\.org/licenses/by/4\.0|\bcc[- ]?by[- ]?4\.0\b)",
    re.IGNORECASE,
)


def is_commercial_clean_license(license_str: str, *, iiif_only: bool = False) -> bool:
    """Fail-closed license check: reject nc/sa/nd/3.0/inc and require explicit PDM 1.0 / CC0 / CC-BY-4.0."""
    s = (license_str or "").strip()
    if not s:
        return False
    if _FORBIDDEN_LICENSE_RE.search(s):
        return False
    pat = _EXPLICIT_IIIF_ALLOWED_RE if iiif_only else _EXPLICIT_ALLOWED_LICENSE_RE
    return bool(pat.search(s))


def _extract_mutopia_disk_license(fp: Path) -> str:
    """Parse per-file license header from a Mutopia XML/MXL (or sibling .ly) without hardcoding CC0."""
    texts: List[str] = []
    try:
        suf = fp.suffix.lower()
        if suf == ".mxl":
            with zipfile.ZipFile(fp, "r") as zf:
                for name in zf.namelist():
                    if name.lower().endswith((".xml", ".musicxml")) and "meta-inf" not in name.lower():
                        texts.append(zf.read(name)[:16384].decode("utf-8", errors="ignore"))
                        break
        elif suf in (".xml", ".musicxml"):
            with fp.open("rb") as fh:
                texts.append(fh.read(16384).decode("utf-8", errors="ignore"))
        sib_ly = fp.with_suffix(".ly")
        if sib_ly.is_file():
            with sib_ly.open("rb") as fh:
                texts.append(fh.read(8192).decode("utf-8", errors="ignore"))
    except Exception:
        return ""
    for txt in texts:
        m = re.search(r"<rights[^>]*>([^<]+)</rights>", txt, re.I)
        if m:
            return m.group(1).strip()
        m_ly = re.search(r'copyright\s*=\s*"([^"]+)"', txt, re.I)
        if m_ly:
            return m_ly.group(1).strip()
    return ""


def _write_atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build_local_digital_index() -> Tuple[
    Dict[Tuple[str, str], List[Dict[str, Any]]],
    Dict[str, List[Dict[str, Any]]],
    int,
]:
    """Index local commercial-clean digital scores from digital_97k_meta_index.sqlite + OpenScore + Mutopia."""
    by_cat: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    by_surname: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_paths: Set[str] = set()
    total = 0

    def _add_entry(
        work_id: str,
        source: str,
        fmt: str,
        license_spdx: str,
        composer: str,
        title: str,
        path_str: str,
        cats_extra: Sequence[str] = (),
        toks_extra: Sequence[str] = (),
    ) -> None:
        nonlocal total
        if not path_str or path_str in seen_paths:
            return
        if source not in ALLOW_DIGITAL_SOURCES:
            return
        if not is_commercial_clean_license(license_spdx, iiif_only=False):
            return
        sur = norm_surname(composer)
        if not sur or len(sur) < 3:
            m = re.match(r"^([A-Za-z]+)[_\s]", title or "")
            if m:
                sur = m.group(1).lower()
        if not sur or len(sur) < 3:
            return
        # If matched file is .mscx/.mscz and a sibling .mxl/.musicxml exists, prefer the sibling!
        p_obj = Path(path_str)
        actual_fmt = (fmt or p_obj.suffix.lstrip(".")).lower()
        if actual_fmt in ("mscx", "mscz"):
            for alt_ext in (".mxl", ".musicxml"):
                sib = p_obj.with_suffix(alt_ext)
                if sib.is_file():
                    p_obj = sib
                    path_str = str(sib)
                    actual_fmt = alt_ext.lstrip(".")
                    break
        if path_str in seen_paths:
            return
        seen_paths.add(path_str)
        full_text = f"{title} {p_obj.parent.name} {p_obj.stem}"
        cats = extract_catalog_keys(full_text) | {c.lower() for c in cats_extra if c}
        toks = title_tokens(full_text) | {t.lower() for t in toks_extra if len(t) >= 3 and t.lower() not in STOPWORDS}
        entry = {
            "work_id": work_id,
            "source": source,
            "format": actual_fmt,
            "license": license_spdx,
            "title": title,
            "composer": composer,
            "path": path_str,
            "toks": toks,
            "cats": cats,
        }
        for ck in cats:
            by_cat[(sur, ck)].append(entry)
        by_surname[sur].append(entry)
        total += 1

    # 1. Load SQLite digital_97k_meta_index.sqlite
    sqlite_path = next((p for p in SQLITE_CANDIDATE_PATHS if p.is_file() and p.stat().st_size > 1000), None)
    if sqlite_path is not None:
        con = sqlite3.connect(str(sqlite_path))
        cur = con.execute(
            "SELECT work_id, source, format, path, license_spdx, raw_composer, raw_title, "
            "xml_composer, xml_title, composer_canon, catalog_keys, title_tokens "
            "FROM works WHERE commercial_clean = 1 AND eval_excluded = 0"
        )
        for row in cur:
            (wid, src, fmt, pstr, lic, rcomp, rtitle, xcomp, xtitle, ccanon, ckeys, ttoks) = row
            comp = xcomp or rcomp or ccanon or ""
            title = xtitle or rtitle or Path(pstr).stem
            c_list = [x.strip() for x in (ckeys or "").split(",") if x.strip()]
            t_list = [x.strip() for x in (ttoks or "").split() if x.strip()]
            _add_entry(wid, src, fmt, lic, comp, title, pstr, c_list, t_list)
        con.close()
        print(f"[digital-index] Loaded {total} commercial-clean scores from {sqlite_path}", flush=True)

    # 1b. Supplement with digital_sources/manifest.jsonl (often has cleaner titles/composers)
    if DIGITAL_MANIFEST_JSONL.is_file():
        n_before = total
        with DIGITAL_MANIFEST_JSONL.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if not r.get("commercial_use_allowed", False):
                    continue
                pstr = str(r.get("path", ""))
                comp = str(r.get("composer") or "")
                title = str(r.get("title") or "")
                if not comp or comp.lower() == "unknown":
                    for part in Path(pstr).parts:
                        if "," in part and not part.endswith((".mscz", ".mxl", ".xml", ".krn")):
                            comp = part.replace("_", " ")
                            break
                _add_entry(
                    str(r.get("work_id") or Path(pstr).stem),
                    str(r.get("source") or ""),
                    Path(pstr).suffix.lstrip("."),
                    str(r.get("license") or ""),
                    comp,
                    title,
                    pstr,
                )
        print(f"[digital-index] Added {total - n_before} extra entries from {DIGITAL_MANIFEST_JSONL.name}", flush=True)

    # 2. Supplement with OpenScore Lieder & SQ .mxl/.musicxml on disk if missing
    for root_dir, src_name in ((OPENSCORE_LIEDER_DIR, "openscore_lieder"), (OPENSCORE_SQ_DIR, "openscore_sq")):
        if not root_dir.is_dir():
            continue
        for ext in ("*.mxl", "*.musicxml"):
            for fp in root_dir.rglob(ext):
                comp = ""
                for pt in fp.parts:
                    if "," in pt:
                        comp = pt.replace("_", " ")
                        break
                _add_entry(
                    f"{src_name}_{fp.stem}",
                    src_name,
                    fp.suffix.lstrip("."),
                    "CC0-1.0",
                    comp,
                    fp.parent.name.replace("_", " "),
                    str(fp),
                )

    # 3. Supplement with Mutopia .mxl/.musicxml/.xml on disk if present (per-file license header required; never hardcode CC0!)
    for mdir in MUTOPIA_DIRS:
        if not mdir.is_dir():
            continue
        for ext in ("*.mxl", "*.musicxml", "*.xml"):
            for fp in mdir.rglob(ext):
                parsed_lic = _extract_mutopia_disk_license(fp)
                if not is_commercial_clean_license(parsed_lic, iiif_only=False):
                    continue
                comp = fp.parent.parent.name.replace("_", " ") if len(fp.parts) >= 3 else ""
                _add_entry(
                    f"mutopia_{fp.stem}",
                    "mutopia_disk",
                    fp.suffix.lstrip("."),
                    parsed_lic,
                    comp,
                    fp.stem.replace("_", " "),
                    str(fp),
                )

    # Sort each bucket to prefer directly readable .mxl / .musicxml / .xml files that exist on disk
    def _entry_rank(e: Dict[str, Any]) -> Tuple[int, int]:
        return (FORMAT_PRIORITY.get(e["format"], 9), 0 if e["source"].startswith(("openscore", "pdmx", "corpus10x_pdmx")) else 1)

    for k in by_cat:
        by_cat[k].sort(key=_entry_rank)
    for k in by_surname:
        by_surname[k].sort(key=_entry_rank)

    print(
        f"[digital-index] Total indexed: {total} commercial-clean scores "
        f"({len(by_surname)} composers, {len(by_cat)} catalog keys)",
        flush=True,
    )
    return by_cat, by_surname, total


def match_work_to_digital(
    work_title: str,
    composer: str,
    by_cat: Dict[Tuple[str, str], List[Dict[str, Any]]],
    by_surname: Dict[str, List[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    sur = norm_surname(composer)
    if not sur or sur not in by_surname:
        return None

    cats = extract_catalog_keys(work_title)
    if cats:
        for ck in sorted(cats):
            hits = by_cat.get((sur, ck))
            if hits:
                # Prefer an existing .mxl/.musicxml/.xml file on disk
                h = next((x for x in hits if x["format"] in ("mxl", "musicxml", "xml") and Path(x["path"]).is_file()), hits[0])
                return {
                    "match_type": f"catalog:{ck}",
                    "digital_work_id": h["work_id"],
                    "digital_source": h["source"],
                    "digital_format": h["format"],
                    "digital_license": h["license"],
                    "digital_title": h["title"],
                    "digital_path": h["path"],
                }

    wtoks = title_tokens(work_title)
    if len(wtoks) >= 2:
        best_score = 0.0
        best_hit = None
        for cand in by_surname[sur]:
            ctoks = cand["toks"]
            if not ctoks:
                continue
            inter = len(wtoks & ctoks)
            if inter < 2:
                continue
            jacc = inter / len(wtoks | ctoks)
            cov = inter / len(wtoks)
            qualifies = (jacc >= 0.55) or (inter >= 3 and cov >= 0.75)
            if not qualifies:
                continue
            # Slight tie-break boost for directly readable .mxl/.musicxml/.xml on disk
            is_xml = cand["format"] in ("mxl", "musicxml", "xml") and Path(cand["path"]).is_file()
            rank_score = jacc + (0.05 if is_xml else 0.0)
            if rank_score > best_score:
                best_score = rank_score
                best_hit = cand
        if best_hit is not None:
            return {
                "match_type": f"title_jaccard:{min(best_score, 1.0):.2f}",
                "digital_work_id": best_hit["work_id"],
                "digital_source": best_hit["source"],
                "digital_format": best_hit["format"],
                "digital_license": best_hit["license"],
                "digital_title": best_hit["title"],
                "digital_path": best_hit["path"],
            }
    return None


# ---------------------------------------------------------------------------
# 4. Programmatic Rights Gate + IIIF Canvas & MusicXML Downloader
# ---------------------------------------------------------------------------

def resolve_onb_manifest_url(url: str) -> str:
    """Resolve an ONB data.onb.ac.at/rec/AL... URL via redirect -> Alma SRU -> /rep/{ID} -> IIIF v3 manifest."""
    if "iiif" in url.lower() and "manifest" in url.lower():
        return url
    try:
        eff = url.replace("http://", "https://")
        resp = _get_http_session().get(eff, timeout=20, allow_redirects=True)
        final_url = resp.url
        html = resp.text

        # Check direct IIIF or /rep/ links in landing page
        m_v3 = re.search(r"https?://api\.onb\.ac\.at/iiif/presentation/v3/manifest/[A-Za-z0-9_+.-]+", html)
        if m_v3:
            return m_v3.group(0)
        m_rep = re.search(r"https?://data\.onb\.ac\.at/rep/([A-Za-z0-9_+.-]+)", html)
        if m_rep:
            return f"https://api.onb.ac.at/iiif/presentation/v3/manifest/{m_rep.group(1)}"

        # Resolve via Alma SRU using AC number from Primo redirect URL
        m_ac = re.search(r"\b(AC\d{6,10})\b", final_url)
        if m_ac:
            ac_num = m_ac.group(1)
            sru_url = (
                "https://obv-at-oenb.alma.exlibrisgroup.com/view/sru/43ACC_ONB"
                f"?version=1.2&operation=searchRetrieve&recordSchema=marcxml&query=alma.other_system_number={ac_num}"
            )
            sru_xml = _get_http_session().get(sru_url, timeout=20).text
            m_rep2 = re.search(r"https?://data\.onb\.ac\.at/rep/([A-Za-z0-9_+.-]+)", sru_xml)
            if m_rep2:
                return f"https://api.onb.ac.at/iiif/presentation/v3/manifest/{m_rep2.group(1)}"
            m_abo = re.search(r"https?://iiif\.onb\.ac\.at/presentation/[^\s\"'<>]+/manifest", sru_xml)
            if m_abo:
                return m_abo.group(0)
    except Exception:
        pass
    return url


def verify_iiif_manifest_and_extract_canvases(
    manifest_url: str,
    library: str,
    *,
    manifest_cache_path: Optional[Path] = None,
) -> Tuple[List[str], str, bool, str]:
    """Fetch IIIF/API manifest, enforce programmatic PDM / has_noc_nc=false gate, return (canvas_urls, rights, ok, reason)."""
    if manifest_cache_path and manifest_cache_path.is_file() and manifest_cache_path.stat().st_size > 100:
        raw_txt = manifest_cache_path.read_text(encoding="utf-8", errors="ignore")
    else:
        eff_url = resolve_onb_manifest_url(manifest_url) if library == "ONB" else manifest_url
        raw_bytes = http_get_bytes(eff_url, timeout=25)
        raw_txt = raw_bytes.decode("utf-8", errors="ignore")
        if manifest_cache_path:
            _write_atomic_text(manifest_cache_path, raw_txt)

    try:
        mj = json.loads(raw_txt)
    except json.JSONDecodeError:
        return [], "", False, "non_json_manifest"

    raw_low = raw_txt.lower()
    has_noc_nc = ("noc-nc" in raw_low) or ("by-nc" in raw_low) or ("non-commercial" in raw_low)

    rights = str(mj.get("rights") or mj.get("license") or "")
    if not rights and isinstance(mj.get("metadata"), list):
        for md in mj["metadata"]:
            lbl_obj = md.get("label", "")
            lbl = json.dumps(lbl_obj, ensure_ascii=False).lower() if isinstance(lbl_obj, (dict, list)) else str(lbl_obj).lower()
            if any(k in lbl for k in ("right", "license", "lizenz", "rechte")):
                val_obj = md.get("value", "")
                rights = json.dumps(val_obj, ensure_ascii=False) if isinstance(val_obj, (dict, list)) else str(val_obj)
                break
    low_r = rights.lower()

    # Programmatic host-specific + fail-closed universal rights gates:
    # Reject nc/sa/nd/3.0/inc and require explicit PDM 1.0 / CC0 / CC-BY-4.0 across ALL libraries.
    explicit_ok = is_commercial_clean_license(rights, iiif_only=True)
    if library == "BSB":
        if not explicit_ok:
            return [], rights[:200], False, "bsb_not_pdm10"
        if has_noc_nc:
            return [], rights[:200], False, "bsb_noc_nc"
    elif library == "ONB":
        if has_noc_nc:
            return [], rights[:200], False, "onb_has_noc_nc"
        if not explicit_ok:
            return [], rights[:200], False, "onb_not_commercial_clean"
    elif library == "Wienbibliothek":
        if has_noc_nc:
            return [], rights[:200], False, "wien_noc_nc"
        if not explicit_ok:
            return [], rights[:200], False, "wien_not_pdm10"
    else:
        if has_noc_nc or _FORBIDDEN_LICENSE_RE.search(low_r):
            return [], rights[:200], False, "rights_nc_or_copyright"
        if not explicit_ok:
            return [], rights[:200], False, "rights_missing_explicit_pd"

    img_urls: List[str] = []
    # IIIF v2
    seqs = mj.get("sequences") or []
    if seqs and isinstance(seqs, list):
        for canv in seqs[0].get("canvases") or []:
            imgs = canv.get("images") or []
            if not imgs:
                continue
            res = imgs[0].get("resource") or {}
            svc = res.get("service") or {}
            if isinstance(svc, list) and svc:
                svc = svc[0]
            svc_id = svc.get("@id") or svc.get("id") if isinstance(svc, dict) else None
            if svc_id:
                svc_id = str(svc_id).rstrip("/")
                img_urls.append(f"{svc_id}/full/1536,/0/default.jpg")
            elif res.get("@id") or res.get("id"):
                img_urls.append(str(res.get("@id") or res.get("id")))

    # IIIF v3
    if not img_urls and isinstance(mj.get("items"), list):
        for canv in mj["items"]:
            for ap in canv.get("items") or []:
                for ann in ap.get("items") or []:
                    body = ann.get("body") or {}
                    if isinstance(body, list) and body:
                        body = body[0]
                    svc = body.get("service") or []
                    if isinstance(svc, list) and svc:
                        svc = svc[0]
                    svc_id = (svc.get("id") or svc.get("@id")) if isinstance(svc, dict) else None
                    if svc_id:
                        svc_id = str(svc_id).rstrip("/")
                        img_urls.append(f"{svc_id}/full/1536,/0/default.jpg")
                    elif body.get("id") or body.get("@id"):
                        img_urls.append(str(body.get("id") or body.get("@id")))

    # LoC JSON API fallback
    if not img_urls and library == "LoC" and isinstance(mj.get("resources"), list):
        for res_blk in mj["resources"]:
            for file_group in res_blk.get("files") or []:
                if not isinstance(file_group, list):
                    continue
                jpgs = [f.get("url") for f in file_group if str(f.get("mimetype", "")).lower().startswith("image/jpeg") and f.get("url")]
                if jpgs:
                    img_urls.append(str(jpgs[-1]))

    if not img_urls:
        return [], rights[:200], False, "no_canvases_in_manifest"
    return img_urls, rights[:200], True, "ok"


def load_prior_downloaded_ids() -> Set[str]:
    """Collect upstream IDs already downloaded in prior waves to avoid duplicates."""
    seen: Set[str] = set()
    for d in PRIOR_DOWNLOAD_DIRS:
        if not d.is_dir():
            continue
        for child in d.iterdir():
            if child.is_dir():
                name = child.name.lower()
                seen.add(name)
                for m in re.findall(r"(ppn\d{6,12}|bsb\d{6,12}|id\d{6,12}|vlid\d{4,10}|[0-9a-f]{8})", name):
                    seen.add(m.lower())
    return seen


def slugify_work(library: str, upstream_id: str, composer: str, work_title: str) -> str:
    sur = norm_surname(composer) or "anon"
    uid = re.sub(r"[^A-Za-z0-9_-]+", "_", str(upstream_id or "noid")).strip("_")
    wt = re.sub(r"[^A-Za-z0-9]+", "_", strip_accents(work_title)).strip("_")[:36]
    return f"{library}_{uid}_{sur}_{wt}"


def download_top_paired_works(
    candidates: Sequence[Dict[str, Any]],
    *,
    max_works: int = 25,
    max_canvases_per_work: int = 20,
    workers: int = 4,
) -> Dict[str, Any]:
    """Download top verified 19c-20c paired (canvases + MusicXML) into D:\\tmp\\imslp_mss_gold_w2\\."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    MUSICXML_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)

    prior_ids = load_prior_downloaded_ids()
    # Filter to 19c & 20c_21c with concrete IIIF/API URL + readable MusicXML/MXL on disk
    eligible: List[Dict[str, Any]] = []
    seen_uid: Set[Tuple[str, str]] = set()
    for c in candidates:
        if c.get("era") not in ("20c_21c", "19c"):
            continue
        lib = c.get("library", "")
        uid = str(c.get("upstream_id") or "")
        url = str(c.get("iiif_or_api_url") or "")
        dpath = Path(str(c.get("digital_path") or ""))
        dfmt = str(c.get("digital_format") or dpath.suffix.lstrip(".")).lower()
        if not uid or not url:
            continue
        if lib not in ("SBB", "BSB", "SLUB", "Wienbibliothek", "ONB", "LoC"):
            continue
        if dfmt not in ("mxl", "musicxml", "xml") or not dpath.is_file():
            continue
        if uid.lower() in prior_ids:
            continue
        key = (lib, uid.lower())
        if key in seen_uid:
            continue
        seen_uid.add(key)
        eligible.append(c)

    # Prioritize 20c_21c first, then catalog matches over title matches, then SBB/BSB/SLUB/ONB/Wien
    lib_prio = {"ONB": 0, "Wienbibliothek": 1, "SBB": 2, "BSB": 3, "SLUB": 4, "LoC": 5}
    eligible.sort(
        key=lambda x: (
            0 if x["era"] == "20c_21c" else 1,
            0 if str(x.get("match_type", "")).startswith("catalog:") else 1,
            lib_prio.get(x["library"], 9),
            x.get("imslp_title", ""),
        )
    )

    print(f"[download] {len(eligible)} new verified 19c-20c IIIF+MusicXML candidates eligible (target max_works={max_works})", flush=True)

    paired_rows: List[Dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    total_canvases = 0

    for cand in eligible:
        if len(paired_rows) >= max_works:
            break
        lib = cand["library"]
        uid = cand["upstream_id"]
        url = cand["iiif_or_api_url"]
        slug = slugify_work(lib, uid, cand["composer"], cand["work_title"])
        mf_path = MANIFESTS_DIR / f"{slug}.json"

        try:
            img_urls, rights_str, ok, reason = verify_iiif_manifest_and_extract_canvases(
                url, lib, manifest_cache_path=mf_path
            )
        except Exception as e:
            skip_reasons[f"manifest_err:{type(e).__name__}"] += 1
            continue

        if not ok:
            skip_reasons[reason] += 1
            continue

        # Select interior canvases if > max_canvases_per_work (skip front/back covers when possible)
        if len(img_urls) > max_canvases_per_work:
            start_idx = 2 if len(img_urls) > max_canvases_per_work + 4 else 0
            selected_urls = img_urls[start_idx : start_idx + max_canvases_per_work]
        else:
            selected_urls = img_urls

        work_img_dir = IMAGES_DIR / slug
        work_img_dir.mkdir(parents=True, exist_ok=True)

        def _dl_one(idx_url: Tuple[int, str]) -> Optional[str]:
            idx, u = idx_url
            out_jpg = work_img_dir / f"c{idx:04d}.jpg"
            if out_jpg.is_file() and out_jpg.stat().st_size > 5000:
                try:
                    with out_jpg.open("rb") as fh:
                        if fh.read(2) == b"\xff\xd8":
                            return str(out_jpg)
                except OSError:
                    pass
            # Try requested URL (e.g. /full/1536,/0/default.jpg), then fall back to /full/full/0/default.jpg
            urls_to_try = [u]
            if "/full/1536,/0/default.jpg" in u:
                urls_to_try.append(u.replace("/full/1536,/0/default.jpg", "/full/full/0/default.jpg"))
            for cand_u in urls_to_try:
                try:
                    data = http_get_bytes(cand_u, timeout=25, retries=2)
                    if len(data) < 5000 or data[:2] != b"\xff\xd8":
                        continue
                    tmp_jpg = out_jpg.with_suffix(".jpg.tmp")
                    tmp_jpg.write_bytes(data)
                    os.replace(tmp_jpg, out_jpg)
                    return str(out_jpg)
                except Exception:
                    continue
            return None

        saved_paths: List[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for p_res in ex.map(_dl_one, enumerate(selected_urls)):
                if p_res:
                    saved_paths.append(p_res)

        if not saved_paths:
            skip_reasons["zero_canvases_downloaded"] += 1
            continue

        # Copy paired MusicXML/MXL into GOLD_W2_DIR/musicxml/
        src_xml = Path(cand["digital_path"])
        dst_xml = MUSICXML_DIR / f"{slug}{src_xml.suffix.lower()}"
        if not dst_xml.is_file():
            shutil.copy2(src_xml, dst_xml)

        total_canvases += len(saved_paths)
        paired_rows.append({
            "work_slug": slug,
            "imslp_pageid": cand["imslp_pageid"],
            "imslp_title": cand["imslp_title"],
            "work_title": cand["work_title"],
            "composer": cand["composer"],
            "composer_death_year": cand["composer_death_year"],
            "era": cand["era"],
            "library": lib,
            "upstream_id": uid,
            "iiif_manifest_url": url,
            "rights_detected": rights_str,
            "commercial_clean_verified": True,
            "match_type": cand["match_type"],
            "digital_source": cand["digital_source"],
            "digital_license": cand["digital_license"],
            "musicxml_path": str(dst_xml),
            "images_dir": str(work_img_dir),
            "n_manifest_canvases": len(img_urls),
            "n_downloaded_canvases": len(saved_paths),
            "canvas_paths": sorted(saved_paths),
        })
        print(
            f"  [paired #{len(paired_rows):02d}] [{cand['era']:7s}] {lib:14s} {uid:14s} "
            f"canvases={len(saved_paths):2d}/{len(img_urls):3d} | {cand['composer'][:20]} - {cand['work_title'][:32]}",
            flush=True,
        )

    _write_atomic_text(
        OUT_PAIRED_MANIFEST,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in paired_rows) + ("\n" if paired_rows else ""),
    )
    dl_summary = {
        "eligible_new_candidates": len(eligible),
        "downloaded_works": len(paired_rows),
        "downloaded_canvases": total_canvases,
        "by_era": dict(Counter(r["era"] for r in paired_rows)),
        "by_library": dict(Counter(r["library"] for r in paired_rows)),
        "skip_reasons": dict(skip_reasons),
        "paired_manifest": str(OUT_PAIRED_MANIFEST),
    }
    _write_atomic_text(OUT_DOWNLOAD_SUMMARY, json.dumps(dl_summary, indent=2, ensure_ascii=False) + "\n")
    return dl_summary


# ---------------------------------------------------------------------------
# 5. Main Orchestration
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="IMSLP Full Category:Manuscripts Upstream PDM Crosswalk & GOLD W2 Downloader")
    ap.add_argument("--max-new-wikitext", type=int, default=None, help="Optional cap on newly fetched Category:Manuscripts wikitext pages")
    ap.add_argument("--include-18c", action="store_true", help="Also fetch unscanned <=1800 composer pages from Category:Manuscripts")
    ap.add_argument("--skip-download", action="store_true", help="Only build crosswalk + candidates JSONL without downloading canvases")
    ap.add_argument("--max-works", type=int, default=25, help="Max newly verified 19c-20c works to download into imslp_mss_gold_w2")
    ap.add_argument("--max-canvases-per-work", type=int, default=20, help="Max canvases per downloaded work")
    ap.add_argument("--workers", type=int, default=4, help="Polite concurrent IIIF canvas download workers (<=4)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    CROSSWALK_DIR.mkdir(parents=True, exist_ok=True)
    GOLD_W2_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load previously cached 7,104 holograph/century manuscript pages
    pages_by_id: Dict[int, Dict[str, Any]] = {}
    legacy_era_hints: Dict[int, str] = {}
    for era_hint, _, fname in LEGACY_CACHE_FILES:
        fp = CACHE_DIR / fname
        if fp.is_file():
            with fp.open("r", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    pid = int(r["pageid"])
                    pages_by_id.setdefault(pid, r)
                    legacy_era_hints.setdefault(pid, era_hint)
    n_legacy = len(pages_by_id)
    print(f"[imslp] Loaded {n_legacy} previously cached century-tagged manuscript pages", flush=True)

    # 2. Enumerate ALL ~27,263 pages in Category:Manuscripts
    full_index = fetch_category_member_index("Category:Manuscripts")
    new_index = [r for r in full_index if int(r["pageid"]) not in pages_by_id]
    print(f"[imslp] Category:Manuscripts total={len(full_index)}, newly discovered unscanned={len(new_index)}", flush=True)

    # 3. Fetch composer birth & death years across ALL 27k pages
    all_composers = [extract_composer_from_title(r["title"])[1] for r in full_index]
    all_composers.extend(extract_composer_from_title(r["title"])[1] for r in pages_by_id.values())
    life_map = fetch_composer_life_years(all_composers)

    # 4. Pre-filter unscanned pages to death_year <= 1950 (prioritizing 1800s & 1900s composers!)
    eval_substrings, vault_bl = load_eval_blocklist_set()
    priority_19c20c_ids: List[int] = []
    secondary_18c_ids: List[int] = []
    pre_stats: Counter[str] = Counter()

    for r in new_index:
        pid = int(r["pageid"])
        wt, comp = extract_composer_from_title(r["title"])
        life = life_map.get(comp) or {}
        dy = life.get("death")
        by = life.get("birth")
        if dy is None:
            pre_stats["unscanned_skip_unknown_death"] += 1
            continue
        if dy > 1950:
            pre_stats["unscanned_skip_death_gt_1950"] += 1
            continue
        if is_eval_blocked(wt, comp, eval_substrings, vault_bl) is not None:
            pre_stats["unscanned_skip_eval_blocklist"] += 1
            continue
        if dy >= 1801 or (by is not None and by >= 1770):
            priority_19c20c_ids.append(pid)
        else:
            secondary_18c_ids.append(pid)

    print(
        f"[imslp] Unscanned Category:Manuscripts eligible (death<=1950): "
        f"19c-20c priority={len(priority_19c20c_ids)}, <=18c={len(secondary_18c_ids)} | "
        f"pre_skipped={dict(pre_stats)}",
        flush=True,
    )

    to_fetch_ids = list(priority_19c20c_ids)
    if args.include_18c:
        to_fetch_ids.extend(secondary_18c_ids)

    new_wt_cache = CACHE_DIR / "Category_Manuscripts_new_wikitext.jsonl"
    fetched_new = fetch_wikitext_for_pageids(to_fetch_ids, new_wt_cache, max_pages=args.max_new_wikitext)
    for pid, row in fetched_new.items():
        pages_by_id.setdefault(pid, row)

    print(f"[imslp] Total pages with wikitext to parse: {len(pages_by_id)} (legacy={n_legacy}, new={len(pages_by_id)-n_legacy})", flush=True)

    # 5. Build local commercial-clean digital index
    by_cat, by_surname, n_digital_indexed = build_local_digital_index()

    # 6. Parse all pages with strict V/V/V PD + death<=1950 + allowlisted PDM hosts + eval blocklist
    stats: Counter[str] = Counter()
    lib_counts_all: Counter[str] = Counter()
    lib_counts_new: Counter[str] = Counter()
    lib_counts_matched: Counter[str] = Counter()
    era_counts_all: Counter[str] = Counter()
    era_counts_new: Counter[str] = Counter()
    era_counts_matched: Counter[str] = Counter()

    all_allowlisted_mss: List[Dict[str, Any]] = []
    gold_candidates: List[Dict[str, Any]] = []

    for pid, p in pages_by_id.items():
        title = p["title"]
        work_title, composer = extract_composer_from_title(title)
        life = life_map.get(composer) or {}
        death_yr = life.get("death")
        birth_yr = life.get("birth")
        if death_yr is None:
            stats["skip_unknown_death_year"] += 1
            continue
        if death_yr > 1950:
            stats["skip_death_after_1950"] += 1
            continue
        if is_eval_blocked(work_title, composer, eval_substrings, vault_bl) is not None:
            stats["skip_eval_blocklist"] += 1
            continue

        mss_files = parse_imslp_manuscript_files(p.get("wikitext", ""))
        if not mss_files:
            stats["no_allowlisted_pd_mss_file"] += 1
            continue

        era = infer_work_era(p.get("wikitext", ""), death_yr, birth_yr, legacy_era_hints.get(pid))
        is_new_page = pid not in legacy_era_hints
        stats["pages_with_allowlisted_pd_mss"] += 1
        if is_new_page:
            stats["new_category_manuscripts_pages_with_pdm"] += 1
            era_counts_new[era] += 1
        era_counts_all[era] += 1

        seen_pairs: Set[Tuple[str, Optional[str]]] = set()
        for mf in mss_files:
            key = (mf["library"], mf["upstream_id"])
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            lib_counts_all[mf["library"]] += 1
            if is_new_page:
                lib_counts_new[mf["library"]] += 1
            all_allowlisted_mss.append({
                "imslp_pageid": pid,
                "imslp_title": title,
                "work_title": work_title,
                "composer": composer,
                "composer_birth_year": birth_yr,
                "composer_death_year": death_yr,
                "era": era,
                "is_new_category_manuscripts": is_new_page,
                "library": mf["library"],
                "upstream_id": mf["upstream_id"],
                "iiif_or_api_url": mf["iiif_or_api_url"],
                "copyright": mf["copyright"],
                "publisher_info": mf["publisher_info"],
            })

        dig_match = match_work_to_digital(work_title, composer, by_cat, by_surname)
        if dig_match is not None:
            best_mf = sorted(
                mss_files,
                key=lambda x: (0 if x["upstream_id"] else 1, 0 if x["iiif_or_api_url"] else 1),
            )[0]
            era_counts_matched[era] += 1
            lib_counts_matched[best_mf["library"]] += 1
            gold_candidates.append({
                "imslp_pageid": pid,
                "imslp_title": title,
                "work_title": work_title,
                "composer": composer,
                "composer_birth_year": birth_yr,
                "composer_death_year": death_yr,
                "era": era,
                "is_new_category_manuscripts": is_new_page,
                "library": best_mf["library"],
                "upstream_id": best_mf["upstream_id"],
                "iiif_or_api_url": best_mf["iiif_or_api_url"],
                "all_upstream_links": [
                    {"library": x["library"], "upstream_id": x["upstream_id"], "url": x["iiif_or_api_url"]}
                    for x in mss_files
                ],
                "copyright": best_mf["copyright"],
                **dig_match,
            })

    # 7. Write crosswalk & GOLD W2 candidates
    _write_atomic_text(
        OUT_FULL_ALLOWLISTED,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_allowlisted_mss) + ("\n" if all_allowlisted_mss else ""),
    )
    _write_atomic_text(
        OUT_CANDIDATES,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in gold_candidates) + ("\n" if gold_candidates else ""),
    )

    # 8. Download top verified 19c-20c paired (canvases + MusicXML)
    dl_summary: Dict[str, Any] = {}
    if not args.skip_download:
        dl_summary = download_top_paired_works(
            gold_candidates,
            max_works=args.max_works,
            max_canvases_per_work=args.max_canvases_per_work,
            workers=min(args.workers, 4),
        )

    summary = {
        "category_manuscripts_total_indexed": len(full_index),
        "legacy_holograph_century_pages": n_legacy,
        "new_category_manuscripts_wikitext_scanned": len(pages_by_id) - n_legacy,
        "total_pages_parsed": len(pages_by_id),
        "local_digital_scores_indexed": n_digital_indexed,
        "pre_filter_stats": dict(pre_stats),
        "filter_stats": dict(stats),
        "all_allowlisted_pd_mss_works_by_era": dict(era_counts_all),
        "new_category_manuscripts_pdm_works_by_era": dict(era_counts_new),
        "all_allowlisted_pd_mss_files_total": len(all_allowlisted_mss),
        "all_allowlisted_pd_mss_with_concrete_id": sum(1 for r in all_allowlisted_mss if r.get("upstream_id")),
        "all_allowlisted_by_library": dict(lib_counts_all.most_common()),
        "new_category_manuscripts_by_library": dict(lib_counts_new.most_common()),
        "gold_candidates_matched_total": len(gold_candidates),
        "gold_candidates_new_from_category_manuscripts": sum(1 for r in gold_candidates if r.get("is_new_category_manuscripts")),
        "gold_candidates_with_concrete_id": sum(1 for r in gold_candidates if r.get("upstream_id")),
        "gold_candidates_by_era": dict(era_counts_matched),
        "gold_candidates_by_library": dict(lib_counts_matched.most_common()),
        "gold_candidates_by_digital_source": dict(Counter(r["digital_source"] for r in gold_candidates).most_common()),
        "download_summary": dl_summary,
        "outputs": {
            "full_allowlisted_jsonl": str(OUT_FULL_ALLOWLISTED),
            "candidates_jsonl": str(OUT_CANDIDATES),
            "paired_manifest_jsonl": str(OUT_PAIRED_MANIFEST),
            "summary_json": str(OUT_FULL_SUMMARY),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    _write_atomic_text(OUT_FULL_SUMMARY, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print(f"\n[DONE] IMSLP Full Category:Manuscripts Crosswalk complete in {summary['elapsed_s']}s!", flush=True)
    print(f"  Total pages parsed:       {summary['total_pages_parsed']} (new={summary['new_category_manuscripts_wikitext_scanned']})", flush=True)
    print(f"  Allowlisted PDM works:    {dict(era_counts_all)} (NEW from Cat:Manuscripts={dict(era_counts_new)})", flush=True)
    print(f"  By library (all):         {dict(lib_counts_all.most_common())}", flush=True)
    print(f"  GOLD candidates matched:  {len(gold_candidates)} (NEW={summary['gold_candidates_new_from_category_manuscripts']}, by_era={dict(era_counts_matched)})", flush=True)
    if dl_summary:
        print(f"  Paired downloads (W2):    {dl_summary.get('downloaded_works', 0)} works, {dl_summary.get('downloaded_canvases', 0)} canvases ({dl_summary.get('by_era')})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Library of Congress (US-Wc) 19c-20c Commercial-Clean Paired HW Harvester.

Queries https://www.loc.gov/notated-music/?fo=json (or ingests an offline
--input-json dump), enforces strict commercial-clean Public Domain &
composer/lyricist death <= 1950 hygiene, blocks all suite31_hw / NorthStar v0.3 /
Vault-60 eval works, cross-matches manuscripts against local commercial-clean
digital scores (D:\\tmp\\mega_corpus_200gb\\digital_sources\\manifest.jsonl),
and caches paired (IIIF/JPEG canvases + MusicXML/KRN scores) + jobs.jsonl
into D:\\tmp\\loc_20c_gold\\ ready for scripts/align_cached_hw_symbolic.py.

Honest-bot policy: polite throttle (~15 req/min), retry/backoff on 429/5xx,
and clean abort without bypass if Cloudflare/anti-bot 403 is encountered.
CPU-only, TMP/TEMP forced to D:\\tmp\\, ZERO C:\\ writes.
"""
from __future__ import annotations

import os
from pathlib import Path

if os.name == "nt" and Path("D:/").exists():
    _TMP_DIR = r"D:\tmp\loc_20c_gold\tmp"
    os.environ["TEMP"] = _TMP_DIR
    os.environ["TMP"] = _TMP_DIR
    os.environ["TMPDIR"] = _TMP_DIR
    try:
        os.makedirs(_TMP_DIR, exist_ok=True)
    except OSError:
        pass

import argparse
import collections
import json
import re
import shutil
import sqlite3
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

try:
    import audit_hw_variance as awv  # type: ignore
except Exception:
    awv = None  # type: ignore

DEFAULT_OUT_DIR = Path(r"D:\tmp\loc_20c_gold")
DEFAULT_DIGITAL_MANIFEST = Path(r"D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl")
DEFAULT_DIGITAL_SQLITE = Path(r"D:\tmp\mega_corpus_200gb\digital_97k_meta_index.sqlite")
DEFAULT_V03_BLOCKLIST = Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json")

LOC_SEARCH_URL = "https://www.loc.gov/notated-music/"
USER_AGENT = "SheetMusicConverterBot/1.0 (+https://github.com/gregoreesmaa; commercial-clean PD OMR research)"

ALLOWED_DIGITAL_SOURCES: Set[str] = {
    "pdmx_curated",
    "openscore_lieder",
    "openscore_sq",
    "nifc_chopin",
    "nifc_polish",
    "bach_chorales_fb",
    "zenodo_hauptstimme",
    "zenodo_haydn_op20",
    "github_mutopia",
    "ossq_omr",
    "mutopia",
    "kernscores_pd",
}

ALLOWED_DIGITAL_FORMATS: Set[str] = {"mxl", "xml", "musicxml", "krn"}

ALLOWED_LIC_SUBS: Tuple[str, ...] = (
    "cc0",
    "pdm",
    "public domain",
    "cc-by-4",
    "cc-by 4",
    "mit",
    "apache",
    "bsd",
)

QUARANTINE_SUBS: Tuple[str, ...] = (
    "gallica",
    "bnf.fr",
    "btv1b",
    "debussy-omr",
    "cvc-muscima",
    "corpus10x-nc",
    "openewld",
    "doremi",
    "cc-by-nc",
    "cc-by-3.0",
    "mozart-k458",
)

# Strictly EXCLUDED creators (death > 1950 or protected lyricists/collaborators).
EXCLUDED_CREATORS: Dict[str, int] = {
    "aaron copland": 1990,
    "copland, aaron": 1990,
    "copland": 1990,
    "ira gershwin": 1983,
    "gershwin, ira": 1983,
    "igor stravinsky": 1971,
    "stravinsky, igor": 1971,
    "stravinsky": 1971,
    "sergei prokofiev": 1953,
    "prokofiev, sergei": 1953,
    "prokofiev": 1953,
    "arnold schoenberg": 1951,
    "schoenberg, arnold": 1951,
    "schonberg, arnold": 1951,
    "schoenberg": 1951,
    "jean sibelius": 1957,
    "sibelius": 1957,
    "ralph vaughan williams": 1958,
    "vaughan williams": 1958,
    "paul hindemith": 1963,
    "hindemith": 1963,
    "dmitri shostakovich": 1975,
    "shostakovich": 1975,
    "benjamin britten": 1976,
    "britten": 1976,
    "francis poulenc": 1963,
    "poulenc": 1963,
    "arthur honegger": 1955,
    "honegger": 1955,
    "darius milhaud": 1974,
    "milhaud": 1974,
    "zoltan kodaly": 1967,
    "kodaly": 1967,
    "bohuslav martinu": 1959,
    "martinu": 1959,
    "heitor villa-lobos": 1959,
    "villa-lobos": 1959,
    "samuel barber": 1981,
    "barber, samuel": 1981,
    "leonard bernstein": 1990,
    "bernstein, leonard": 1990,
    "john cage": 1992,
    "cage, john": 1992,
    "olivier messiaen": 1992,
    "messiaen": 1992,
    "william grant still": 1978,
    "florence price": 1953,
    "charles ives": 1954,
    "ives, charles": 1954,
    "irving berlin": 1989,
    "berlin, irving": 1989,
    "cole porter": 1964,
    "porter, cole": 1964,
    "richard rodgers": 1979,
    "rodgers, richard": 1979,
    "oscar hammerstein": 1960,
    "hammerstein, oscar": 1960,
    "ernest bloch": 1959,
    "bloch, ernest": 1959,
    "erich wolfgang korngold": 1957,
    "korngold": 1957,
    "duBose heyward": 1940,  # Note: Porgy & Bess also has Ira Gershwin lyrics (d.1983)
    "dubose heyward": 1940,
    "porgy and bess": 1983,
    "langston hughes": 1967,
    "w. h. auden": 1973,
    "t. s. eliot": 1965,
    "boris pasternak": 1960,
    "anna akhmatova": 1966,
    "ivan bunin": 1953,
    "konstantin balmont": 1942,
}

# Verified commercial-clean PD composers (death <= 1950): surname -> (death_year, era, instrumental_only_guard)
KNOWN_PD_COMPOSERS: Dict[str, Tuple[int, str, bool]] = {
    # 20c priority (death 1901..1950)
    "sousa": (1932, "20c_21c", False),
    "gershwin": (1937, "20c_21c", True),  # George Gershwin INSTRUMENTAL ONLY (exclude Ira Gershwin d.1983)
    "joplin": (1917, "20c_21c", False),
    "macdowell": (1908, "20c_21c", False),
    "beach": (1944, "20c_21c", False),
    "debussy": (1918, "20c_21c", False),
    "ravel": (1937, "20c_21c", False),
    "elgar": (1934, "20c_21c", False),
    "mahler": (1911, "20c_21c", False),
    "rachmaninoff": (1943, "20c_21c", True),  # Guard lyricist death <= 1950
    "rachmaninov": (1943, "20c_21c", True),
    "satie": (1925, "20c_21c", False),
    "faure": (1924, "20c_21c", False),
    "grieg": (1907, "20c_21c", False),
    "scriabin": (1915, "20c_21c", False),
    "holst": (1934, "20c_21c", False),
    "bartok": (1945, "20c_21c", False),
    "berg": (1935, "20c_21c", False),
    "webern": (1945, "20c_21c", False),
    "saint-saens": (1921, "20c_21c", False),
    "puccini": (1924, "20c_21c", False),
    "strauss": (1949, "20c_21c", False),
    "albeniz": (1909, "20c_21c", False),
    "granados": (1916, "20c_21c", False),
    "reger": (1916, "20c_21c", False),
    "janacek": (1928, "20c_21c", False),
    "nielsen": (1931, "20c_21c", False),
    "szymanowski": (1937, "20c_21c", False),
    "respighi": (1936, "20c_21c", False),
    "dukas": (1935, "20c_21c", False),
    "roussel": (1937, "20c_21c", False),
    "delius": (1934, "20c_21c", False),
    "busoni": (1924, "20c_21c", False),
    "dvorak": (1904, "20c_21c", False),
    "rimsky-korsakov": (1908, "20c_21c", False),
    "wolf": (1903, "20c_21c", False),
    "massenet": (1912, "20c_21c", False),
    "chadwick": (1931, "20c_21c", False),
    "griffes": (1920, "20c_21c", False),
    "foote": (1937, "20c_21c", False),
    "verdi": (1901, "20c_21c", False),
    # Late-19c priority (death 1825..1900)
    "brahms": (1897, "19c", False),
    "schumann": (1856, "19c", False),
    "liszt": (1886, "19c", False),
    "chopin": (1849, "19c", False),
    "tchaikovsky": (1893, "19c", False),
    "wagner": (1883, "19c", False),
    "franck": (1890, "19c", False),
    "bruckner": (1896, "19c", False),
    "mendelssohn": (1847, "19c", False),
    "schubert": (1828, "19c", False),
    "berlioz": (1869, "19c", False),
    "bizet": (1875, "19c", False),
    "smetana": (1884, "19c", False),
    "mussorgsky": (1881, "19c", False),
    "borodin": (1887, "19c", False),
    "rossini": (1868, "19c", False),
    "donizetti": (1848, "19c", False),
    "bellini": (1835, "19c", False),
    "paganini": (1840, "19c", False),
    "weber": (1826, "19c", False),
    "beethoven": (1827, "19c", False),
    "gottschalk": (1869, "19c", False),
    "foster": (1864, "19c", False),
}

DEFAULT_SEARCH_QUERIES: Tuple[Tuple[str, str], ...] = (
    # (composer_key, LoC query string)
    ("sousa", "manuscript sousa"),
    ("gershwin", "holograph george gershwin"),
    ("joplin", "manuscript scott joplin"),
    ("macdowell", "holograph macdowell"),
    ("beach", "manuscript amy beach"),
    ("brahms", "holograph brahms"),
    ("schumann", "holograph schumann"),
    ("liszt", "holograph liszt"),
    ("chopin", "holograph chopin"),
    ("dvorak", "holograph dvorak"),
    ("debussy", "holograph debussy"),
    ("ravel", "holograph ravel"),
    ("elgar", "holograph elgar"),
    ("mahler", "holograph mahler"),
    ("rachmaninoff", "holograph rachmaninoff"),
    ("satie", "manuscript satie"),
    ("faure", "holograph faure"),
    ("grieg", "holograph grieg"),
    ("tchaikovsky", "holograph tchaikovsky"),
    ("mendelssohn", "holograph mendelssohn"),
    ("schubert", "holograph schubert"),
    ("beethoven", "holograph beethoven"),
)

GENERIC_TITLE_WORDS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "from", "von", "der", "die", "das", "und", "mit",
    "les", "des", "pour", "sur", "dans", "une", "del", "della", "con", "per",
    "sonata", "sonate", "concerto", "konzert", "symphony", "symphonie", "sinfonie",
    "prelude", "praludium", "etude", "etuden", "nocturne", "mazurka", "mazurki",
    "waltz", "valse", "walzer", "polonaise", "fugue", "fuge", "fuga", "fantasia",
    "fantasie", "impromptu", "scherzo", "ballade", "rondo", "variation", "variations",
    "lieder", "lied", "songs", "song", "gesange", "quartet", "quartett", "quintet",
    "trio", "duo", "duet", "mass", "messe", "missa", "piano", "klavier", "violin",
    "violine", "cello", "organ", "orgel", "voice", "gesang", "choir", "chor",
    "strings", "orchestra", "major", "minor", "dur", "moll", "majeur", "mineur",
    "flat", "sharp", "allegro", "andante", "adagio", "presto", "largo", "moderato",
    "book", "heft", "band", "part", "teil", "movement", "arrangement", "arr",
    "score", "partitur", "edition", "ausgabe", "nr", "no", "op", "opus", "march",
    "holograph", "manuscript", "autograph", "sketch", "sketches", "music", "sheet",
    "original", "copy", "full", "short", "vocal", "instrumental", "solo", "band",
})

CATALOG_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("bwv", re.compile(r"\bbwv\.?\s*(\d{1,4}[a-z]?)\b", re.I)),
    ("kv", re.compile(r"\b(?:kv|k\.?v\.?|k\.)\s*(\d{1,3}[a-z]?)\b", re.I)),
    ("hob", re.compile(r"\bhob\.?\s*([ivx]+:\s*\d+[a-z]?)\b", re.I)),
    ("woo", re.compile(r"\bwoo\.?\s*(\d{1,3})\b", re.I)),
    ("hwv", re.compile(r"\bhwv\.?\s*(\d{1,3}[a-z]?)\b", re.I)),
    ("d", re.compile(r"\bd\.?\s*(\d{3,4})\b", re.I)),
    ("s", re.compile(r"\bs\.?\s*(\d{2,3}[a-z]?)\b", re.I)),
    ("l", re.compile(r"\bl\.?\s*(\d{2,3})\b", re.I)),
    ("op", re.compile(r"\bop(?:us)?\.?\s*(\d{1,3})(?:[\s,;/-]+(?:no\.?|nr\.?|n\.?)\s*(\d{1,2}))?\b", re.I)),
]


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(c))


def slugify(text: str, max_len: int = 64) -> str:
    s = strip_accents(text).lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return (s or "item")[:max_len]


def _flatten_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (list, tuple)):
        return " ; ".join(_flatten_str(x) for x in val if x)
    if isinstance(val, dict):
        return " ; ".join(_flatten_str(v) for v in val.values() if v)
    return str(val)


# ---------------------------------------------------------------------------
# 1. Strict LoC License, Manuscript, Era & Death <= 1950 Filters
# ---------------------------------------------------------------------------

def is_loc_public_domain(item: Dict[str, Any]) -> Tuple[bool, str]:
    """Verify LoC item has 'No known restrictions on publication' / US PD and no copyright restriction."""
    if item.get("access_restricted") is True:
        return False, "access_restricted"

    rights_fields = [
        _flatten_str(item.get("rights_advisory")),
        _flatten_str(item.get("rights")),
        _flatten_str(item.get("rights_information")),
    ]
    sub_item = item.get("item") if isinstance(item.get("item"), dict) else {}
    for k in ("rights_advisory", "rights", "rights_information"):
        if k in sub_item:
            rights_fields.append(_flatten_str(sub_item.get(k)))

    rights_blob = strip_accents(" | ".join(x for x in rights_fields if x)).lower()
    if not rights_blob.strip():
        return False, "missing_rights_advisory"

    # Negative restrictions take absolute precedence
    neg_phrases = (
        "in copyright",
        "under copyright",
        "copyrighted",
        "all rights reserved",
        "permission required",
        "rights assessment is your responsibility",
        "restricted",
        "cc-by-nc",
        "non-commercial",
        "noncommercial",
    )
    for neg in neg_phrases:
        if neg in rights_blob:
            # Allow "no known restrictions" even though it contains "restrictions"
            if neg == "restricted" and "not restricted" in rights_blob:
                continue
            return False, f"rights_negative:{neg}"

    pos_phrases = (
        "no known restrictions on publication",
        "no known restrictions",
        "public domain",
        "cc0",
        "pdm 1.0",
        "pdm-1.0",
        "free to use and reuse",
    )
    for pos in pos_phrases:
        if pos in rights_blob:
            return True, "ok"

    return False, "no_explicit_pd_statement"


def is_manuscript_item(item: Dict[str, Any]) -> Tuple[bool, str]:
    """Require manuscript / holograph / autograph format signal."""
    sub_item = item.get("item") if isinstance(item.get("item"), dict) else {}
    blob = strip_accents(
        " ".join(
            [
                _flatten_str(item.get("original_format")),
                _flatten_str(item.get("title")),
                _flatten_str(item.get("description")),
                _flatten_str(item.get("subject")),
                _flatten_str(sub_item.get("medium")),
                _flatten_str(sub_item.get("notes")),
                _flatten_str(sub_item.get("format")),
            ]
        )
    ).lower()
    for kw in ("manuscript", "holograph", "autograph", "handwritten"):
        if kw in blob:
            return True, kw
    return False, "not_manuscript"


def _parse_life_death_years(text: str) -> List[int]:
    """Extract death years from bibliographic life-date strings like '1854-1932' or '1900-1990'."""
    years: List[int] = []
    # Match YYYY-YYYY or YYYY–YYYY
    for m in re.finditer(r"\b(1[6-9]\d{2}|20\d{2})\s*[-–—]\s*(1[6-9]\d{2}|20\d{2})\b", text):
        y1, y2 = int(m.group(1)), int(m.group(2))
        if y2 >= y1 and (y2 - y1) <= 115:
            years.append(y2)
    # Match open-ended '1920-' (still alive or post-1950)
    for m in re.finditer(r"\b(19\d{2}|20\d{2})\s*[-–—]\s*(?:$|[.,;\)\]])", text):
        y1 = int(m.group(1))
        if y1 >= 1870:
            years.append(9999)
    return years


def check_composer_and_lyricist_death(
    item: Dict[str, Any], max_death_year: int = 1950
) -> Tuple[bool, str, Optional[str], Optional[int], str]:
    """Validate composer AND lyricist/collaborator death <= 1950.

    Returns (ok, reason, composer_surname, death_year, era).
    """
    sub_item = item.get("item") if isinstance(item.get("item"), dict) else {}
    contributors = _flatten_str(item.get("contributor")) + " ; " + _flatten_str(sub_item.get("contributors"))
    title = _flatten_str(item.get("title"))
    desc = _flatten_str(item.get("description")) + " ; " + _flatten_str(sub_item.get("notes"))
    full_blob = strip_accents(f"{contributors} {title} {desc}").lower()
    contrib_low = strip_accents(contributors).lower()

    # 1. Explicit exclusion list (Copland, Ira Gershwin, Stravinsky, Prokofiev, etc.)
    for banned_name, dy in EXCLUDED_CREATORS.items():
        if re.search(rf"\b{re.escape(banned_name)}\b", full_blob):
            if dy > max_death_year or banned_name == "porgy and bess":
                return False, f"excluded_creator:{banned_name}(d.{dy})", None, dy, "unknown"

    # 2. Check ALL parsed death years across contributors (catches any post-1950 lyricist/arranger/editor)
    parsed_deaths = _parse_life_death_years(contributors)
    for dy in parsed_deaths:
        if dy > max_death_year:
            return False, f"contributor_death_gt_{max_death_year}:{dy}", None, dy, "unknown"

    # 3. Identify primary PD composer
    matched_comp: Optional[str] = None
    matched_dy: Optional[int] = None
    matched_era: str = "unknown"
    needs_lyricist_guard = False

    for surname, (dy, era, guard) in KNOWN_PD_COMPOSERS.items():
        if re.search(rf"\b{re.escape(surname)}\b", f"{contrib_low} {strip_accents(title).lower()}"):
            canonical = "rachmaninoff" if surname == "rachmaninov" else surname
            matched_comp = canonical
            matched_dy = dy
            matched_era = era
            needs_lyricist_guard = guard
            break

    if matched_comp is None:
        # Fallback: if we have explicit parsed death year(s) all <= max_death_year in contributors
        if parsed_deaths and max(parsed_deaths) <= max_death_year:
            dy = max(parsed_deaths)
            era = "20c_21c" if dy >= 1901 else ("19c" if dy >= 1801 else "<=18c")
            # Extract first surname from contributor
            first_c = strip_accents(contributors).split(";")[0].strip().lower()
            sn = re.sub(r"[^a-z-]", "", first_c.split(",")[0].split()[0] if first_c.split() else "")
            return True, "ok_parsed_death", (sn or "unknown"), dy, era
        return False, "unknown_composer_death_year", None, None, "unknown"

    # 4. Special lyricist/vocal guards for Gershwin & Rachmaninoff
    if needs_lyricist_guard:
        if matched_comp == "gershwin":
            # Strictly require George Gershwin instrumental (reject songs/lyrics/vocal/operas)
            if "ira" in full_blob or "lyric" in full_blob or "lyrics" in full_blob or "vocal" in full_blob or "song" in full_blob or "libretto" in full_blob:
                return False, "gershwin_non_instrumental_or_ira", matched_comp, matched_dy, matched_era
        elif matched_comp == "rachmaninoff":
            # Reject vocal works unless all contributors have verified death <= 1950
            if any(w in full_blob for w in ("lyric", "lyrics", "text by", "poem by", "words by")):
                if not parsed_deaths or len(parsed_deaths) < 2:
                    return False, "rachmaninoff_unverified_lyricist", matched_comp, matched_dy, matched_era

    return True, "ok", matched_comp, matched_dy, matched_era


# ---------------------------------------------------------------------------
# 2. Eval Blocklist Guard (suite31_hw / NorthStar v0.3 / Vault-60)
# ---------------------------------------------------------------------------

class EvalBlocklistGuard:
    def __init__(self, v03_blocklist_path: Path = DEFAULT_V03_BLOCKLIST):
        self.vault_bl = awv.load_vault60_blocklist() if awv is not None else {}
        self.v03_tokens: Set[str] = set()
        if v03_blocklist_path.is_file():
            try:
                d = json.loads(v03_blocklist_path.read_text(encoding="utf-8"))
                for k in ("work_ids", "normalized_titles", "source_sha256s", "image_sha256s"):
                    for x in d.get(k) or []:
                        s = str(x).strip().lower()
                        if len(s) >= 6:
                            self.v03_tokens.add(s)
            except Exception:
                pass

    def is_blocked(self, title: str, composer: str = "", extra_id: str = "") -> bool:
        probe = {
            "image": f"{composer}_{title}_{extra_id}",
            "group": f"{composer}_{title}",
            "title": title,
            "composer": composer,
        }
        if awv is not None:
            if awv.check_eval_blocklist(probe):
                return True
            if self.vault_bl and awv.check_vault60_blocklist(probe, self.vault_bl):
                return True
        norm = re.sub(r"[^a-z0-9]+", "", strip_accents(f"{composer} {title}").lower())
        if len(norm) >= 6:
            for tok in self.v03_tokens:
                tok_n = re.sub(r"[^a-z0-9]+", "", tok)
                if len(tok_n) >= 8 and (tok_n in norm or norm in tok_n):
                    return True
        return False


# ---------------------------------------------------------------------------
# 3. Digital Score Catalog Index & Matcher
# ---------------------------------------------------------------------------

def extract_catalog_keys(text: str) -> List[str]:
    s = strip_accents(text)
    keys: List[str] = []
    for prefix, pat in CATALOG_PATTERNS:
        for m in pat.finditer(s):
            if prefix == "op":
                op_n = m.group(1).lstrip("0") or "0"
                no_n = (m.group(2) or "").lstrip("0")
                if no_n:
                    keys.append(f"op:{op_n}:no:{no_n}")
                keys.append(f"op:{op_n}")
            else:
                val = re.sub(r"\s+", "", m.group(1).lower()).lstrip("0") or "0"
                keys.append(f"{prefix}:{val}")
    return list(dict.fromkeys(keys))


def extract_distinctive_title_tokens(title: str) -> Set[str]:
    s = strip_accents(title).lower()
    return {t for t in re.findall(r"[a-z]{4,}", s) if t not in GENERIC_TITLE_WORDS}


def extract_composer_surname(raw_composer: str, title: str = "") -> str:
    s = strip_accents(f"{raw_composer} {title}").lower()
    for sn in KNOWN_PD_COMPOSERS:
        if re.search(rf"\b{re.escape(sn)}\b", s):
            return "rachmaninoff" if sn == "rachmaninov" else sn
    rc = strip_accents(raw_composer or "").strip().lower()
    if "," in rc:
        head = rc.split(",")[0].strip().split()
        if head:
            tok = re.sub(r"[^a-z-]", "", head[0])
            if len(tok) >= 4 and tok not in ("unknown", "anonymous", "various"):
                return tok
    return ""


@dataclass
class DigitalWork:
    work_id: str
    composer_surname: str
    composer_raw: str
    title: str
    source: str
    license_str: str
    fmt: str
    path: str
    catalog_keys: List[str] = field(default_factory=list)
    title_tokens: Set[str] = field(default_factory=set)
    norm_title: str = ""


class DigitalScoreCatalog:
    """In-memory index of commercial-clean local digital scores keyed by composer."""

    def __init__(self) -> None:
        self.by_composer: Dict[str, List[DigitalWork]] = collections.defaultdict(list)
        self.total_loaded: int = 0

    def add_work(self, work: DigitalWork) -> None:
        if not work.composer_surname:
            return
        self.by_composer[work.composer_surname].append(work)
        self.total_loaded += 1

    @classmethod
    def from_manifest(
        cls,
        manifest_path: Path = DEFAULT_DIGITAL_MANIFEST,
        sqlite_path: Path = DEFAULT_DIGITAL_SQLITE,
        check_file_exists: bool = True,
    ) -> "DigitalScoreCatalog":
        cat = cls()
        if manifest_path.is_file():
            with manifest_path.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    src = str(r.get("source", "")).strip().lower()
                    if src not in ALLOWED_DIGITAL_SOURCES:
                        continue
                    if r.get("commercial_use_allowed") is False:
                        continue
                    lic = str(r.get("license", "")).strip()
                    lic_low = lic.lower()
                    if any(q in lic_low for q in QUARANTINE_SUBS):
                        continue
                    if not any(a in lic_low for a in ALLOWED_LIC_SUBS):
                        continue
                    fmt = str(r.get("format", "")).strip().lower()
                    if fmt not in ALLOWED_DIGITAL_FORMATS:
                        continue
                    fp = str(r.get("path", "")).strip()
                    if not fp or any(q in fp.lower() for q in QUARANTINE_SUBS):
                        continue
                    if check_file_exists and not Path(fp).is_file():
                        continue
                    comp_raw = str(r.get("composer", ""))
                    title = str(r.get("title", ""))
                    sn = extract_composer_surname(comp_raw, title)
                    if not sn:
                        continue
                    cat.add_work(
                        DigitalWork(
                            work_id=str(r.get("work_id", Path(fp).stem)),
                            composer_surname=sn,
                            composer_raw=comp_raw,
                            title=title,
                            source=src,
                            license_str=lic,
                            fmt=fmt,
                            path=fp,
                            catalog_keys=extract_catalog_keys(f"{title} {Path(fp).stem}"),
                            title_tokens=extract_distinctive_title_tokens(f"{title} {Path(fp).stem}"),
                            norm_title=re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", strip_accents(title).lower())).strip(),
                        )
                    )
        elif sqlite_path.is_file() and sqlite_path.stat().st_size > 0:
            conn = sqlite3.connect(str(sqlite_path))
            try:
                tables = [t[0] for t in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                if "works" in tables:
                    cols = [c[1] for c in conn.execute("PRAGMA table_info(works)").fetchall()]
                    col_set = set(cols)
                    if {"commercial_clean", "eval_excluded"}.issubset(col_set):
                        for row in conn.execute(
                            "SELECT * FROM works WHERE commercial_clean = 1 AND eval_excluded = 0"
                        ):
                            r = dict(zip(cols, row))
                            src = str(r.get("source") or "").strip().lower()
                            if src not in ALLOWED_DIGITAL_SOURCES:
                                continue
                            lic = str(r.get("license_spdx") or r.get("license") or "").strip()
                            lic_low = lic.lower()
                            if not lic or any(q in lic_low for q in QUARANTINE_SUBS):
                                continue
                            if any(bad in lic_low for bad in ("by-nc", "noc-nc", "by-sa", "by-nd", "cc-by-3.0")):
                                continue
                            if not any(a in lic_low for a in ALLOWED_LIC_SUBS):
                                continue
                            fp = str(r.get("path") or "").strip()
                            if not fp or any(q in fp.lower() for q in QUARANTINE_SUBS):
                                continue
                            fmt = str(r.get("format") or Path(fp).suffix.lstrip(".")).strip().lower()
                            if fmt not in ALLOWED_DIGITAL_FORMATS:
                                continue
                            if check_file_exists and not Path(fp).is_file():
                                continue
                            comp_raw = str(
                                r.get("xml_composer")
                                or r.get("raw_composer")
                                or r.get("composer")
                                or r.get("composer_canon")
                                or ""
                            )
                            title = str(r.get("xml_title") or r.get("raw_title") or r.get("title") or "")
                            sn = extract_composer_surname(comp_raw, title)
                            if not sn:
                                continue
                            cat.add_work(
                                DigitalWork(
                                    work_id=str(r.get("work_id") or Path(fp).stem),
                                    composer_surname=sn,
                                    composer_raw=comp_raw,
                                    title=title,
                                    source=src,
                                    license_str=lic,
                                    fmt=fmt,
                                    path=fp,
                                    catalog_keys=extract_catalog_keys(f"{title} {Path(fp).stem}"),
                                    title_tokens=extract_distinctive_title_tokens(f"{title} {Path(fp).stem}"),
                                    norm_title=re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", strip_accents(title).lower())).strip(),
                                )
                            )
            finally:
                conn.close()
        return cat

    def match(
        self,
        composer_surname: str,
        title: str,
        description: str = "",
        max_candidates: int = 8,
    ) -> List[Tuple[float, str, DigitalWork]]:
        """Match a LoC manuscript against local digital works by composer + catalog/title."""
        pool = self.by_composer.get(composer_surname, [])
        if not pool:
            return []

        q_cat = set(extract_catalog_keys(f"{title} {description}"))
        q_toks = extract_distinctive_title_tokens(title)
        q_norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", strip_accents(title).lower())).strip()

        scored: List[Tuple[float, str, DigitalWork]] = []
        for w in pool:
            score = 0.0
            reason = ""
            # 1. Exact catalog key match (highest precision: op:N:no:M > op:N / bwv / kv / d / woo)
            common_cat = q_cat.intersection(w.catalog_keys)
            if common_cat:
                specific = [k for k in common_cat if ":no:" in k or not k.startswith("op:")]
                if specific:
                    score = 1.0
                    reason = f"exact_catalog:{specific[0]}"
                else:
                    score = 0.85
                    reason = f"opus_match:{sorted(common_cat)[0]}"

            # 2. Distinctive title token overlap
            common_toks = q_toks.intersection(w.title_tokens)
            if len(common_toks) >= 2:
                jacc = len(common_toks) / max(1, len(q_toks | w.title_tokens))
                tok_score = 0.65 + 0.30 * jacc
                if tok_score > score:
                    score = tok_score
                    reason = f"title_tokens:{','.join(sorted(common_toks)[:4])}"
            elif len(common_toks) == 1 and w.norm_title and len(w.norm_title) >= 6:
                # Single distinctive token only if whole normalized title matches as phrase
                if w.norm_title in q_norm or (len(q_norm) >= 6 and q_norm in w.norm_title):
                    if 0.70 > score:
                        score = 0.70
                        reason = f"title_phrase:{w.norm_title[:32]}"

            if score >= 0.65:
                # Slight preference for MusicXML/MXL over KRN and OpenScore/PDMX
                if w.fmt in ("mxl", "musicxml", "xml"):
                    score += 0.02
                scored.append((round(score, 4), reason, w))

        scored.sort(key=lambda x: x[0], reverse=True)
        # Deduplicate by path
        seen_paths: Set[str] = set()
        out: List[Tuple[float, str, DigitalWork]] = []
        for sc, rsn, w in scored:
            if w.path not in seen_paths:
                seen_paths.add(w.path)
                out.append((sc, rsn, w))
            if len(out) >= max_candidates:
                break
        return out


# ---------------------------------------------------------------------------
# 4. Polite LoC HTTP Client (Honest Bot, Clean Cloudflare 403 Detection)
# ---------------------------------------------------------------------------

class CloudflareBlockedError(RuntimeError):
    """Raised when www.loc.gov returns a Cloudflare anti-bot challenge (never bypassed)."""


class PoliteLocClient:
    def __init__(self, min_interval_s: float = 4.0, timeout_s: float = 25.0) -> None:
        self.min_interval_s = float(min_interval_s)
        self.timeout_s = float(timeout_s)
        self._last_req_ts: float = 0.0
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept": "application/json, */*;q=0.8",
            }
        )

    @staticmethod
    def _is_cloudflare_challenge(resp: requests.Response) -> bool:
        if resp.status_code != 403:
            return False
        srv = (resp.headers.get("server") or "").lower()
        cf_mit = (resp.headers.get("cf-mitigated") or "").lower()
        body_head = (resp.text or "")[:600].lower()
        if "challenge" in cf_mit:
            return True
        if "cloudflare" in srv and ("just a moment" in body_head or "cf-browser-verification" in body_head or "turnstile" in body_head):
            return True
        return False

    def get(self, url: str, params: Optional[Dict[str, Any]] = None, max_retries: int = 3) -> requests.Response:
        for attempt in range(max_retries):
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self.min_interval_s:
                time.sleep(self.min_interval_s - elapsed)
            self._last_req_ts = time.monotonic()
            resp = self.session.get(url, params=params, timeout=self.timeout_s)
            if resp.status_code == 200:
                return resp
            if self._is_cloudflare_challenge(resp):
                raise CloudflareBlockedError(
                    f"Cloudflare anti-bot challenge (HTTP 403, server={resp.headers.get('server')}) on {url}. "
                    "Stopping cleanly without bypass; supply --input-json from an unblocked session if available."
                )
            if resp.status_code in (429, 500, 502, 503, 504):
                backoff = min(60.0, (2.0 ** attempt) * 5.0)
                time.sleep(backoff)
                continue
            resp.raise_for_status()
        raise RuntimeError(f"Failed after {max_retries} retries: {url}")

    def search_notated_music(self, query: str, per_page: int = 25, max_pages: int = 2) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for sp in range(1, max_pages + 1):
            resp = self.get(
                LOC_SEARCH_URL,
                params={"q": query, "fo": "json", "c": str(per_page), "sp": str(sp)},
            )
            data = resp.json()
            batch = data.get("results") or []
            if not batch:
                break
            results.extend(batch)
            pagination = data.get("pagination") or {}
            if not pagination.get("next"):
                break
        return results

    def fetch_item_detail(self, item_url: str) -> Dict[str, Any]:
        sep = "&" if "?" in item_url else "?"
        resp = self.get(f"{item_url}{sep}fo=json")
        return resp.json()


def extract_loc_canvas_urls(item_detail: Dict[str, Any], max_canvases: int = 24) -> List[str]:
    """Extract ordered high-res JPEG/IIIF canvas URLs from a LoC item JSON payload."""
    urls: List[str] = []
    seen: Set[str] = set()
    resources = item_detail.get("resources") or []
    for res in resources:
        if not isinstance(res, dict):
            continue
        files = res.get("files") or []
        for page_variants in files:
            if not isinstance(page_variants, list):
                continue
            # Prefer full-size / high-res JPEG (avoid tiny thumbnails or giant uncompressed TIFFs)
            best_url: Optional[str] = None
            best_score = -1
            for var in page_variants:
                if not isinstance(var, dict):
                    continue
                u = str(var.get("url") or "")
                if not u:
                    continue
                mime = str(var.get("mimetype") or "").lower()
                if "jpeg" in mime or "jpg" in mime or u.lower().endswith(".jpg"):
                    w = int(var.get("width") or 0)
                    sc = w if w <= 3200 else 3200 - (w - 3200) // 10
                    if sc > best_score:
                        best_score = sc
                        best_url = u
            if best_url and best_url not in seen:
                seen.add(best_url)
                urls.append(best_url)
            if len(urls) >= max_canvases:
                return urls

    # Fallback: top-level image_url list
    for u in item_detail.get("image_url") or []:
        if isinstance(u, str) and u.startswith("http") and u not in seen:
            seen.add(u)
            urls.append(u)
            if len(urls) >= max_canvases:
                break
    return urls


def get_free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(str(path)).free / (1024.0 ** 3)


# ---------------------------------------------------------------------------
# 5. Main Harvest Pipeline
# ---------------------------------------------------------------------------

def harvest_items(
    raw_items: Sequence[Dict[str, Any]],
    catalog: DigitalScoreCatalog,
    eval_guard: EvalBlocklistGuard,
    out_dir: Path,
    *,
    client: Optional[PoliteLocClient] = None,
    download: bool = True,
    max_canvases_per_work: int = 16,
    min_free_gb: float = 15.0,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    canvases_root = out_dir / "canvases"
    scores_root = out_dir / "scores"
    canvases_root.mkdir(exist_ok=True)
    scores_root.mkdir(exist_ok=True)

    stats: collections.Counter[str] = collections.Counter()
    matched_works: List[Dict[str, Any]] = []
    jobs: List[Dict[str, Any]] = []
    seen_loc_ids: Set[str] = set()

    for item in raw_items:
        loc_id = str(item.get("id") or item.get("url") or "").strip()
        if not loc_id or loc_id in seen_loc_ids:
            continue
        seen_loc_ids.add(loc_id)
        stats["scanned"] += 1

        ok_pd, pd_rsn = is_loc_public_domain(item)
        if not ok_pd:
            stats[f"rej_rights:{pd_rsn.split(':')[0]}"] += 1
            continue

        ok_ms, _ms_kw = is_manuscript_item(item)
        if not ok_ms:
            stats["rej_not_manuscript"] += 1
            continue

        ok_death, death_rsn, comp_sn, death_yr, era = check_composer_and_lyricist_death(item, max_death_year=1950)
        if not ok_death or not comp_sn:
            stats[f"rej_death:{death_rsn.split(':')[0]}"] += 1
            continue

        title = _flatten_str(item.get("title"))
        desc = _flatten_str(item.get("description"))
        if eval_guard.is_blocked(title=title, composer=comp_sn, extra_id=loc_id):
            stats["rej_eval_blocklist"] += 1
            continue

        matches = catalog.match(comp_sn, title, desc, max_candidates=6)
        if not matches:
            stats["rej_no_digital_match"] += 1
            continue

        stats["matched_works"] += 1
        work_slug = slugify(f"loc_{comp_sn}_{title}_{loc_id.rstrip('/').split('/')[-1]}")
        work_canvas_dir = canvases_root / work_slug
        work_score_dir = scores_root / work_slug
        work_score_dir.mkdir(parents=True, exist_ok=True)

        # Copy/stage matched digital scores locally inside D:\tmp\loc_20c_gold\scores\<work_slug>\
        staged_cands: List[Dict[str, Any]] = []
        for idx, (sc, rsn, dw) in enumerate(matches):
            src_p = Path(dw.path)
            dst_p = work_score_dir / f"cand{idx:02d}_{slugify(dw.work_id, 40)}{src_p.suffix}"
            if src_p.is_file() and not dst_p.exists():
                shutil.copy2(src_p, dst_p)
            staged_cands.append(
                {
                    "cand_id": f"{work_slug}_c{idx:02d}_{dw.work_id}",
                    "part_id": None,
                    "title": dw.title,
                    "digital_path": str(dst_p if dst_p.is_file() else src_p),
                    "digital_source": dw.source,
                    "digital_license": dw.license_str,
                    "match_score": sc,
                    "match_reason": rsn,
                }
            )

        # Fetch item detail + download canvases if enabled and disk free > min_free_gb
        cached_imgs: List[Path] = []
        canvas_urls = extract_loc_canvas_urls(item, max_canvases=max_canvases_per_work)
        if download and client is not None and not canvas_urls and loc_id.startswith("http"):
            detail = client.fetch_item_detail(loc_id)
            canvas_urls = extract_loc_canvas_urls(detail, max_canvases=max_canvases_per_work)

        if download and client is not None and canvas_urls:
            work_canvas_dir.mkdir(parents=True, exist_ok=True)
            for c_idx, c_url in enumerate(canvas_urls, start=1):
                if get_free_gb(out_dir) < min_free_gb:
                    stats["stopped_disk_guard"] += 1
                    break
                dst_img = work_canvas_dir / f"c{c_idx:04d}.jpg"
                if not dst_img.is_file():
                    r = client.get(c_url)
                    tmp_img = dst_img.with_suffix(".jpg.tmp")
                    tmp_img.write_bytes(r.content)
                    tmp_img.replace(dst_img)
                cached_imgs.append(dst_img)
                stats["cached_canvases"] += 1

        matched_works.append(
            {
                "work_slug": work_slug,
                "loc_id": loc_id,
                "composer": comp_sn,
                "composer_death_year": death_yr,
                "era": era,
                "title": title,
                "n_digital_matches": len(staged_cands),
                "top_match": staged_cands[0],
                "n_cached_canvases": len(cached_imgs),
            }
        )

        for img_p in cached_imgs:
            jobs.append(
                {
                    "stem": f"{work_slug}_{img_p.stem}",
                    "image": str(img_p),
                    "candidates": staged_cands,
                    "source_archive": "loc_us_wc_pd",
                    "era": era,
                    "license": "PDM-1.0",
                    "work_group": work_slug,
                    "loc_id": loc_id,
                    "composer": comp_sn,
                    "composer_death_year": death_yr,
                }
            )

    jobs_path = out_dir / "jobs.jsonl"
    tmp_jobs = jobs_path.with_suffix(".jsonl.tmp")
    with tmp_jobs.open("w", encoding="utf-8") as fh:
        for j in jobs:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    tmp_jobs.replace(jobs_path)

    matched_path = out_dir / "matched_works.jsonl"
    tmp_m = matched_path.with_suffix(".jsonl.tmp")
    with tmp_m.open("w", encoding="utf-8") as fh:
        for mw in matched_works:
            fh.write(json.dumps(mw, ensure_ascii=False) + "\n")
    tmp_m.replace(matched_path)

    return {
        "stats": dict(stats),
        "matched_works_count": len(matched_works),
        "jobs_count": len(jobs),
        "jobs_jsonl": str(jobs_path),
        "matched_works_jsonl": str(matched_path),
        "free_gb_end": round(get_free_gb(out_dir), 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Harvest commercial-clean 19c-20c LoC (US-Wc) paired HW manuscripts.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--digital-manifest", type=Path, default=DEFAULT_DIGITAL_MANIFEST)
    ap.add_argument("--digital-sqlite", type=Path, default=DEFAULT_DIGITAL_SQLITE)
    ap.add_argument("--input-json", type=Path, default=None, help="Optional offline LoC JSON dump (list or {'results': [...]})")
    ap.add_argument("--max-pages-per-query", type=int, default=2)
    ap.add_argument("--max-canvases-per-work", type=int, default=16)
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--min-interval-s", type=float, default=4.0, help="Polite throttle (~15 req/min = 4.0s)")
    ap.add_argument("--no-download", action="store_true", help="Match metadata only without downloading canvases")
    args = ap.parse_args(argv)

    catalog = DigitalScoreCatalog.from_manifest(
        manifest_path=args.digital_manifest,
        sqlite_path=args.digital_sqlite,
        check_file_exists=True,
    )
    eval_guard = EvalBlocklistGuard()

    raw_items: List[Dict[str, Any]] = []
    client: Optional[PoliteLocClient] = None
    cloudflare_blocked = False
    block_error: Optional[str] = None

    if args.input_json is not None:
        payload = json.loads(args.input_json.read_text(encoding="utf-8"))
        raw_items = payload if isinstance(payload, list) else (payload.get("results") or [])
    else:
        client = PoliteLocClient(min_interval_s=args.min_interval_s)
        for _comp, q in DEFAULT_SEARCH_QUERIES:
            try:
                batch = client.search_notated_music(q, per_page=25, max_pages=args.max_pages_per_query)
                raw_items.extend(batch)
            except CloudflareBlockedError as exc:
                cloudflare_blocked = True
                block_error = str(exc)
                break
            except Exception as exc:
                print(f"[loc-harvest] query '{q}' failed: {exc}", file=sys.stderr)

    report = harvest_items(
        raw_items,
        catalog,
        eval_guard,
        args.out_dir,
        client=client,
        download=not args.no_download and not cloudflare_blocked,
        max_canvases_per_work=args.max_canvases_per_work,
        min_free_gb=args.min_free_gb,
    )
    report["digital_catalog_loaded"] = catalog.total_loaded
    report["cloudflare_blocked"] = cloudflare_blocked
    if block_error:
        report["block_error"] = block_error

    report_path = args.out_dir / "harvest_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 3 if cloudflare_blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())

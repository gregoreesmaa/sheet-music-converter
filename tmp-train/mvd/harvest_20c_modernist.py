#!/usr/bin/env python3
"""Early-20th-Century Modernist & Late-Romantic (1900-1950) HW Music Manuscript Harvester (CPU-only).

Sources up to 2,500+ real 20th-century (1900-1950) handwritten music manuscript pages into
`D:\\tmp\\hw-corpus-20c21c\\early20c_modernist\\` covering orchestral scores, chamber music,
string quartets, piano works, vocal/lieder, and pencil/fountain-pen composer sketches.

Strict Commercial-Legal & Safety Guarantees:
  1. CPU-only (`CUDA_VISIBLE_DEVICES=""` set before imports; never touches GPU).
  2. Commercial-Safe Licenses ONLY: verified `PDM 1.0`, `CC0`, or `CC-BY-4.0`
     (plus Polona's explicit commercial-safe `Domena Publiczna`).
  3. Composer Death Year <= 1950 (EU life+70 + US PD safe): every accepted work MUST
     resolve to a verified `composer_death_year <= 1950` (either curated registry or
     explicit `(YYYY-YYYY)` metadata with `death <= 1950`).
  4. 20th-Century Date Filter (1900-1950): rejects pre-1895 and post-1950 works; prefers
     explicit 1900-1950 dates and 20th-century modernist/late-romantic composers.
  5. HARD-BLOCK: ZERO `gallica.bnf.fr` / `bnf.fr`, ZERO `CC-BY-NC` / `ND` / `InC`,
     ZERO `CVC-MUSCIMA`, ZERO eval overlap (`suite31_hw`, `suite31`, `gate20`,
     `NorthStar`, `hw-mozart-k458`), ZERO duplicates of `D:\\tmp\\hw-corpus-50k\\`.
  6. Honest Bot & TDM Compliance: `SheetMusicConverterBot/1.0`, respects
     `TDM-Reservation: 1` headers, cleanly skips 403/anti-bot challenges.
  7. Inline CPU staffline + vertical barline + non-staff ink sanity check
     (`n_staves >= 2` and `n_bars >= 2`).
  8. Compact RGB JPEG `max_dim=1600`, `quality=85`, atomic `.tmp` + rename,
     `--min-free-gb 10.0` disk safety floor.

Usage:
    .\\.venv\\Scripts\\python.exe -u tmp-train/mvd/harvest_20c_modernist.py \\
        --target 2500 --out-dir D:\\tmp\\hw-corpus-20c21c\\early20c_modernist \\
        --workers 16 --min-free-gb 10.0 --resume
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

import requests
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from harvest_archives_pd_50k import (  # noqa: E402
    OAI_NS,
    check_music_page_sanity,
    encode_jpeg_max_dim,
    get_free_gb,
    is_eval_excluded,
    load_all_eval_slugs,
    normalize_text,
)

USER_AGENT = "SheetMusicConverterBot/1.0 (+https://github.com/gregoreesmaa/sheet-music-converter)"
RISM_API_BASE = "https://rism.online"
RISM_HEADERS = {
    "Accept": "application/ld+json",
    "User-Agent": USER_AGENT,
}

DEFAULT_OUT_DIR = Path(r"D:\tmp\hw-corpus-20c21c\early20c_modernist")
DEFAULT_DEDUP_ROOTS: Tuple[Path, ...] = (
    Path(r"D:\tmp\hw-corpus-50k"),
    Path(r"D:\tmp\unlabeled-10k-real"),
    Path(r"D:\tmp\rism-pdm-hw"),
    Path(r"D:\tmp\rism-pdm-hw-extra"),
)

# ---------------------------------------------------------------------------
# Strict Domain Allowlist & Blocklist (ZERO Gallica / BnF / CVC-MUSCIMA)
# ---------------------------------------------------------------------------

BLOCKED_DOMAIN_SUBSTRINGS: Tuple[str, ...] = (
    "gallica.bnf.fr",
    "bnf.fr",
    "cvc.uab.es",
    "muscima",
)

ALLOWED_DOMAIN_SUFFIXES: Tuple[str, ...] = (
    "slub-dresden.de",
    "digitale-sammlungen.de",
    "mdz-nbn-resolving.de",
    "staatsbibliothek-berlin.de",
    "onb.ac.at",
    "e-manuscripta.ch",
    "polona.pl",
    "polona2.pl",
    "zas.bn.org.pl",
    "rism.online",
    "commons.wikimedia.org",
    "upload.wikimedia.org",
)


def is_allowed_url(url: str) -> bool:
    if not url:
        return False
    low = url.strip().lower()
    if not low.startswith(("http://", "https://")):
        return False
    for blocked in BLOCKED_DOMAIN_SUBSTRINGS:
        if blocked in low:
            return False
    host = (urlparse(low).hostname or "").strip(".")
    return any(host == suf or host.endswith("." + suf) for suf in ALLOWED_DOMAIN_SUFFIXES)


# ---------------------------------------------------------------------------
# Strict Commercial-Safe License Gate (PDM 1.0 / CC0 / CC-BY-4.0 ONLY)
# ---------------------------------------------------------------------------

REJECT_LICENSE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"gallica", re.I),
    re.compile(r"bnf\.fr", re.I),
    re.compile(r"\bby-nc\b", re.I),
    re.compile(r"\bnoc-nc\b", re.I),
    re.compile(r"\bnc-nd\b", re.I),
    re.compile(r"\bnc-sa\b", re.I),
    re.compile(r"\bnc\b", re.I),
    re.compile(r"non[- ]?commercial", re.I),
    re.compile(r"in[- ]?copyright", re.I),
    re.compile(r"rightsstatements\.org/vocab/inc/", re.I),
    re.compile(r"all rights reserved", re.I),
    re.compile(r"urheberrecht", re.I),
    re.compile(r"benutzungsbestimmungen", re.I),
    re.compile(r"restricted", re.I),
    re.compile(r"\bby-nd\b", re.I),
    re.compile(r"\bnd\b", re.I),
    re.compile(r"chronion\w*\s+prawem\s+autorskim", re.I),
    re.compile(r"dozwolony\s+użytek", re.I),
    re.compile(r"cvc[- ]?muscima", re.I),
)

ACCEPT_LICENSE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"creativecommons\.org/publicdomain/mark/1\.0", re.I), "PDM 1.0"),
    (re.compile(r"public domain mark\s*1\.0", re.I), "PDM 1.0"),
    (re.compile(r"\bpdm\s*1\.0\b", re.I), "PDM 1.0"),
    (re.compile(r"rightsstatements\.org/vocab/pdm/", re.I), "PDM 1.0"),
    (re.compile(r"creativecommons\.org/publicdomain/zero/1\.0", re.I), "CC0"),
    (re.compile(r"\bcc0\b", re.I), "CC0"),
    (re.compile(r"creativecommons\.org/licenses/by/4\.0", re.I), "CC-BY-4.0"),
    (re.compile(r"\bcc[- ]?by[- ]?4\.0\b", re.I), "CC-BY-4.0"),
)


def verify_commercial_license(rights_strings: Sequence[str]) -> Tuple[bool, str]:
    """Strictly verify PDM 1.0 / CC0 / CC-BY-4.0 (or Polona commercial Domena Publiczna)."""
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
    for pat, canonical in ACCEPT_LICENSE_PATTERNS:
        if pat.search(joined):
            return True, canonical
    return False, f"unrecognized_license:{joined[:120]}"


# ---------------------------------------------------------------------------
# Verified Early-20th-Century Composer Registry (death_year <= 1950 ONLY)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ComposerSpec:
    canonical: str
    death_year: int
    rism_query: str
    aliases: Tuple[str, ...]
    birth_year: int = 1850


# Every single composer below died <= 1950 (verified EU life+70 & US PD safe)
# and was active in the 1900-1950 early-20c modernist / late-romantic period.
COMPOSER_REGISTRY: Tuple[ComposerSpec, ...] = (
    # Core prompt composers
    ComposerSpec("Mahler, Gustav", 1911, "Mahler, Gustav", ("mahler gustav", "gustav mahler", "mahler"), 1860),
    ComposerSpec("Reger, Max", 1916, "Reger, Max", ("reger max", "max reger", "reger"), 1873),
    ComposerSpec("Scriabin, Alexander", 1915, "Scriabin", ("scriabin", "skrjabin", "skriabin"), 1872),
    ComposerSpec("Busoni, Ferruccio", 1924, "Busoni, Ferruccio", ("busoni ferruccio", "ferruccio busoni", "busoni"), 1866),
    ComposerSpec("Faure, Gabriel", 1924, "Faure, Gabriel", ("faure gabriel", "gabriel faure"), 1845),
    ComposerSpec("Satie, Erik", 1925, "Satie, Erik", ("satie erik", "erik satie"), 1866),
    ComposerSpec("Puccini, Giacomo", 1924, "Puccini, Giacomo", ("puccini giacomo", "giacomo puccini", "puccini"), 1858),
    ComposerSpec("Janacek, Leos", 1928, "Janacek, Leos", ("janacek leos", "leos janacek", "janacek"), 1854),
    ComposerSpec("Nielsen, Carl", 1931, "Nielsen, Carl", ("nielsen carl", "carl nielsen"), 1865),
    ComposerSpec("Elgar, Edward", 1934, "Elgar, Edward", ("elgar edward", "edward elgar", "elgar"), 1857),
    ComposerSpec("Holst, Gustav", 1934, "Holst, Gustav", ("holst gustav", "gustav holst"), 1874),
    ComposerSpec("Berg, Alban", 1935, "Berg, Alban", ("berg alban", "alban berg"), 1885),
    ComposerSpec("Respighi, Ottorino", 1936, "Respighi, Ottorino", ("respighi ottorino", "ottorino respighi", "respighi"), 1879),
    ComposerSpec("Ravel, Maurice", 1937, "Ravel, Maurice", ("ravel maurice", "maurice ravel", "ravel"), 1875),
    ComposerSpec("Gershwin, George", 1937, "Gershwin, George", ("gershwin george", "george gershwin", "gershwin"), 1898),
    ComposerSpec("Szymanowski, Karol", 1937, "Szymanowski, Karol", ("szymanowski karol", "karol szymanowski", "szymanowski"), 1882),
    ComposerSpec("Rachmaninoff, Sergei", 1943, "Rachmaninoff", ("rachmaninoff", "rachmaninov", "rahmaninov"), 1873),
    ComposerSpec("Bartok, Bela", 1945, "Bartok, Bela", ("bartok bela", "bela bartok", "bartok"), 1881),
    ComposerSpec("Webern, Anton", 1945, "Webern, Anton", ("webern anton", "anton webern", "webern"), 1883),
    ComposerSpec("Strauss, Richard", 1949, "Strauss, Richard", ("strauss richard", "richard strauss"), 1864),
    ComposerSpec("Zemlinsky, Alexander", 1942, "Zemlinsky, Alexander", ("zemlinsky",), 1871),
    ComposerSpec("Boulanger, Lili", 1918, "Boulanger, Lili", ("boulanger lili", "lili boulanger"), 1893),
    ComposerSpec("Granados, Enrique", 1916, "Granados, Enrique", ("granados enrique", "enrique granados", "granados"), 1867),
    ComposerSpec("Parry, Hubert", 1918, "Parry, Hubert", ("parry hubert", "hubert parry", "parry charles hubert"), 1848),
    ComposerSpec("Mascagni, Pietro", 1945, "Mascagni, Pietro", ("mascagni pietro", "pietro mascagni", "mascagni"), 1863),
    ComposerSpec("Lehar, Franz", 1948, "Lehar, Franz", ("lehar franz", "franz lehar", "lehar"), 1870),
    # Rich European & Polish/Swiss/German/Austrian 1900-1950 composers (all death <= 1950)
    ComposerSpec("Humperdinck, Engelbert", 1921, "Humperdinck, Engelbert", ("humperdinck",), 1854),
    ComposerSpec("Schreker, Franz", 1934, "Schreker, Franz", ("schreker franz", "franz schreker", "schreker"), 1878),
    ComposerSpec("Schmidt, Franz", 1939, "Schmidt, Franz", ("schmidt franz", "franz schmidt"), 1874),
    ComposerSpec("Pfitzner, Hans", 1949, "Pfitzner, Hans", ("pfitzner hans", "hans pfitzner", "pfitzner"), 1869),
    ComposerSpec("Wolf-Ferrari, Ermanno", 1948, "Wolf-Ferrari, Ermanno", ("wolf ferrari",), 1876),
    ComposerSpec("Karg-Elert, Sigfrid", 1933, "Karg-Elert", ("karg elert",), 1877),
    ComposerSpec("Draeseke, Felix", 1913, "Draeseke, Felix", ("draeseke",), 1835),
    ComposerSpec("Karlowicz, Mieczyslaw", 1909, "Karlowicz, Mieczyslaw", ("karlowicz mieczyslaw", "mieczyslaw karlowicz"), 1876),
    ComposerSpec("Paderewski, Ignacy Jan", 1941, "Paderewski, Ignacy", ("paderewski",), 1860),
    ComposerSpec("Noskowski, Zygmunt", 1909, "Noskowski, Zygmunt", ("noskowski",), 1846),
    ComposerSpec("Statkowski, Roman", 1925, "Statkowski, Roman", ("statkowski",), 1859),
    ComposerSpec("Opienski, Henryk", 1942, "Opienski, Henryk", ("opienski",), 1870),
    ComposerSpec("Melcer-Szczawinski, Henryk", 1928, "Melcer", ("melcer szczawinski", "melcer henryk", "henryk melcer"), 1869),
    ComposerSpec("Huber, Hans", 1921, "Huber, Hans", ("huber hans", "hans huber"), 1852),
    ComposerSpec("Suter, Hermann", 1926, "Suter, Hermann", ("suter hermann", "hermann suter"), 1870),
    ComposerSpec("Klose, Friedrich", 1942, "Klose, Friedrich", ("klose friedrich", "friedrich klose"), 1862),
    ComposerSpec("Hegar, Friedrich", 1927, "Hegar, Friedrich", ("hegar friedrich", "friedrich hegar"), 1841),
    ComposerSpec("Glazunov, Alexander", 1936, "Glazunov", ("glazunov", "glasunow", "glazounov"), 1865),
    ComposerSpec("Roussel, Albert", 1937, "Roussel, Albert", ("roussel albert", "albert roussel"), 1869),
    ComposerSpec("Dukas, Paul", 1935, "Dukas, Paul", ("dukas paul", "paul dukas"), 1865),
    ComposerSpec("Indy, Vincent d'", 1931, "d'Indy, Vincent", ("vincent d indy", "indy vincent"), 1851),
    ComposerSpec("Ysaye, Eugene", 1931, "Ysaye, Eugene", ("ysaye",), 1858),
    ComposerSpec("Saint-Saens, Camille", 1921, "Saint-Saens, Camille", ("saint saens",), 1835),
    ComposerSpec("Stanford, Charles Villiers", 1924, "Stanford, Charles Villiers", ("stanford charles villiers", "charles villiers stanford"), 1852),
    ComposerSpec("Bridge, Frank", 1941, "Bridge, Frank", ("bridge frank", "frank bridge"), 1879),
    ComposerSpec("Suk, Josef", 1935, "Suk, Josef", ("suk josef", "josef suk"), 1874),
    ComposerSpec("Novak, Vitezslav", 1949, "Novak, Vitezslav", ("novak vitezslav", "vitezslav novak"), 1870),
    ComposerSpec("Stenhammar, Wilhelm", 1927, "Stenhammar, Wilhelm", ("stenhammar",), 1871),
    ComposerSpec("Weill, Kurt", 1950, "Weill, Kurt", ("weill kurt", "kurt weill"), 1900),
    ComposerSpec("Falla, Manuel de", 1946, "Falla, Manuel de", ("falla manuel", "manuel de falla"), 1876),
    ComposerSpec("Casella, Alfredo", 1947, "Casella, Alfredo", ("casella alfredo", "alfredo casella"), 1883),
    ComposerSpec("Turina, Joaquin", 1949, "Turina, Joaquin", ("turina joaquin", "joaquin turina"), 1882),
    ComposerSpec("Hahn, Reynaldo", 1947, "Hahn, Reynaldo", ("hahn reynaldo", "reynaldo hahn"), 1874),
    ComposerSpec("Koechlin, Charles", 1950, "Koechlin, Charles", ("koechlin",), 1867),
    ComposerSpec("Rontgen, Julius", 1932, "Rontgen, Julius", ("rontgen julius", "julius rontgen"), 1855),
    ComposerSpec("Diepenbrock, Alphons", 1921, "Diepenbrock, Alphons", ("diepenbrock",), 1862),
    ComposerSpec("Schillings, Max von", 1933, "Schillings, Max von", ("schillings max", "max von schillings", "max schillings"), 1868),
    ComposerSpec("Albert, Eugen d'", 1932, "Eugen d'Albert", ("eugen d albert", "albert eugen"), 1864),
    ComposerSpec("Schulhoff, Erwin", 1942, "Schulhoff, Erwin", ("schulhoff",), 1894),
    ComposerSpec("Ullmann, Viktor", 1944, "Ullmann, Viktor", ("ullmann viktor", "viktor ullmann"), 1898),
    ComposerSpec("Smyth, Ethel", 1944, "Smyth, Ethel", ("smyth ethel", "ethel smyth"), 1858),
    ComposerSpec("Beach, Amy", 1944, "Beach, Amy", ("beach amy", "amy beach"), 1867),
    ComposerSpec("Nicode, Jean Louis", 1919, "Nicode, Jean Louis", ("nicode",), 1853),
    ComposerSpec("Striegler, Kurt", 1938, "Striegler, Kurt", ("striegler",), 1886),
    ComposerSpec("Surzynski, Mieczyslaw", 1924, "Surzynski, Mieczyslaw", ("surzynski",), 1866),
    ComposerSpec("Zelenski, Wladyslaw", 1921, "Zelenski, Wladyslaw", ("zelenski",), 1837),
    ComposerSpec("Biernacki, Michal Marian", 1936, "Biernacki, Michal", ("biernacki michal",), 1855),
    ComposerSpec("Morawski, Eugeniusz", 1948, "Morawski, Eugeniusz", ("morawski eugeniusz", "eugeniusz morawski"), 1876),
    ComposerSpec("Nowowiejski, Feliks", 1946, "Nowowiejski, Feliks", ("nowowiejski feliks", "feliks nowowiejski", "nowowiejski"), 1877),
    ComposerSpec("Mlynarski, Emil", 1935, "Mlynarski, Emil", ("mlynarski emil", "emil mlynarski"), 1870),
    ComposerSpec("Stojowski, Zygmunt", 1946, "Stojowski, Zygmunt", ("stojowski",), 1870),
    ComposerSpec("Joteyko, Tadeusz", 1932, "Joteyko, Tadeusz", ("joteyko",), 1872),
    ComposerSpec("Niewiadomski, Stanislaw", 1932, "Niewiadomski", ("niewiadomski stanislaw", "stanislaw niewiadomski"), 1859),
    ComposerSpec("Koffler, Jozef", 1944, "Koffler, Jozef", ("koffler jozef", "jozef koffler"), 1896),
    ComposerSpec("Maliszewski, Witold", 1939, "Maliszewski, Witold", ("maliszewski witold", "witold maliszewski"), 1873),
    ComposerSpec("Wallek-Walewski, Boleslaw", 1944, "Wallek-Walewski", ("wallek walewski",), 1885),
    ComposerSpec("Maszynski, Piotr", 1934, "Maszynski, Piotr", ("maszynski piotr", "piotr maszynski"), 1855),
    ComposerSpec("Szopski, Felicjan", 1939, "Szopski, Felicjan", ("szopski",), 1865),
    ComposerSpec("Gablenz, Jerzy", 1937, "Gablenz, Jerzy", ("gablenz jerzy", "jerzy gablenz"), 1888),
    ComposerSpec("Soltys, Mieczyslaw", 1929, "Soltys, Mieczyslaw", ("soltys mieczyslaw", "mieczyslaw soltys"), 1863),
    ComposerSpec("Rzepko, Wladyslaw", 1932, "Rzepko, Wladyslaw", ("rzepko wladyslaw", "wladyslaw rzepko"), 1854),
    ComposerSpec("Jarecki, Henryk", 1918, "Jarecki, Henryk", ("jarecki henryk", "henryk jarecki"), 1846),
    ComposerSpec("Gall, Jan", 1912, "Gall, Jan", ("gall jan", "jan gall"), 1856),
    ComposerSpec("Friedman, Ignaz", 1948, "Friedman, Ignaz", ("friedman ignaz", "ignaz friedman", "friedman ignacy"), 1882),
    ComposerSpec("Godowski, Leopold", 1938, "Godowski, Leopold", ("godowski", "godowsky"), 1870),
    ComposerSpec("Grieg, Edvard", 1907, "Grieg, Edvard", ("grieg edvard", "edvard grieg"), 1843),
    ComposerSpec("Dvorak, Antonin", 1904, "Dvorak, Antonin", ("dvorak antonin", "antonin dvorak"), 1841),
    ComposerSpec("Rimsky-Korsakov, Nikolai", 1908, "Rimsky-Korsakov", ("rimsky korsakov", "rimskij korsakov"), 1844),
    ComposerSpec("Albeniz, Isaac", 1909, "Albeniz, Isaac", ("albeniz",), 1860),
    ComposerSpec("Massenet, Jules", 1912, "Massenet, Jules", ("massenet",), 1842),
    ComposerSpec("Wolf, Hugo", 1903, "Wolf, Hugo", ("wolf hugo", "hugo wolf"), 1860),
)

# Explicit death-year lookup for additional known 20c composers in Swiss/German/Polish archives
EXTRA_COMPOSER_DEATHS: Dict[str, int] = {
    "schoenberg arnold": 1951,  # > 1950 -> REJECT!
    "prokofiev sergei": 1953,   # > 1950 -> REJECT!
    "sibelius jean": 1957,      # > 1950 -> REJECT!
    "schoeck othmar": 1957,     # > 1950 -> REJECT!
    "vaughan williams": 1958,   # > 1950 -> REJECT!
    "martinu bohuslav": 1959,   # > 1950 -> REJECT!
    "hindemith paul": 1963,     # > 1950 -> REJECT!
    "poulenc francis": 1963,    # > 1950 -> REJECT!
    "stravinsky igor": 1971,    # > 1950 -> REJECT!
    "shostakovich dmitri": 1975,# > 1950 -> REJECT!
    "britten benjamin": 1976,   # > 1950 -> REJECT!
    "messiaen olivier": 1992,   # > 1950 -> REJECT!
    "andreae volkmar": 1962,    # > 1950 -> REJECT!
    "honegger arthur": 1955,    # > 1950 -> REJECT!
    "bax arnold": 1953,         # > 1950 -> REJECT!
    "enescu george": 1955,      # > 1950 -> REJECT!
    "korngold erich": 1957,     # > 1950 -> REJECT!
    "rozycki ludomir": 1953,    # > 1950 -> REJECT!
    "fitelberg grzegorz": 1953, # > 1950 -> REJECT!
    "bacewicz grazyna": 1969,   # > 1950 -> REJECT!
    "lutoslawski witold": 1994, # > 1950 -> REJECT!
    "penderecki krzysztof": 2020,# > 1950 -> REJECT!
    "gorecki henryk": 2010,     # > 1950 -> REJECT!
    "rytel piotr": 1970,        # > 1950 -> REJECT!
    "szeluto apolinary": 1966,  # > 1950 -> REJECT!
    "maklakiewicz jan": 1954,   # > 1950 -> REJECT!
    "rathaus karol": 1954,      # > 1950 -> REJECT!
    "szeligowski tadeusz": 1963,# > 1950 -> REJECT!
    "laks szymon": 1983,        # > 1950 -> REJECT!
    "lange julius": 1938,       # <= 1950 OK (Swiss composer in e-manuscripta)
}

_LIFE_SPAN_RE = re.compile(r"\(?\s*(\d{4})\s*[-–—]\s*(\d{4})\s*\)?")
_STILL_ALIVE_RE = re.compile(r"\(?\s*(19\d{2}|20\d{2})\s*[-–—]\s*\)")
_YEAR_RE = re.compile(r"\b(1[789]\d{2}|20[0-2]\d)\b")


def resolve_composer_and_death_year(
    composer_raw: str,
    title_raw: str = "",
) -> Tuple[Optional[str], Optional[int], bool]:
    """Resolve canonical composer name & verified death year.

    Returns `(canonical_name, death_year, is_safe_le_1950)`.
    If composer died > 1950 or is still alive or death year cannot be verified,
    returns `is_safe_le_1950=False`.
    """
    raw = (composer_raw or "").strip()
    norm = normalize_text(raw)
    if not norm:
        return None, None, False

    # 1. Hard-reject known post-1950 composers first
    for bad_alias, bad_death in EXTRA_COMPOSER_DEATHS.items():
        if bad_alias in norm:
            if bad_death > 1950:
                return raw, bad_death, False
            return raw, bad_death, True

    # 2. Check explicit "(YYYY-)" still-alive pattern
    if _STILL_ALIVE_RE.search(raw):
        return raw, None, False

    # 3. Check explicit "(YYYY-YYYY)" lifespan in creator metadata
    parsed_death: Optional[int] = None
    m_span = _LIFE_SPAN_RE.search(raw)
    if m_span:
        b_yr, d_yr = int(m_span.group(1)), int(m_span.group(2))
        if 1700 <= b_yr < d_yr <= 2030:
            parsed_death = d_yr
            if parsed_death > 1950:
                return raw, parsed_death, False

    # 4. Match against curated verified 20c COMPOSER_REGISTRY
    for spec in COMPOSER_REGISTRY:
        for alias in spec.aliases:
            if re.search(rf"\b{re.escape(alias)}\b", norm):
                # Guard against false matches like "Johann Strauss" for "Strauss, Richard"
                if spec.canonical == "Strauss, Richard" and "richard" not in norm:
                    continue
                if spec.canonical == "Berg, Alban" and "alban" not in norm:
                    continue
                if spec.canonical == "Schmidt, Franz" and "franz" not in norm:
                    continue
                if spec.canonical == "Wolf, Hugo" and "hugo" not in norm:
                    continue
                if spec.canonical == "Huber, Hans" and "hans" not in norm:
                    continue
                if spec.canonical == "Suter, Hermann" and "hermann" not in norm:
                    continue
                if spec.canonical == "Klose, Friedrich" and "friedrich" not in norm:
                    continue
                if spec.canonical == "Hegar, Friedrich" and "friedrich" not in norm:
                    continue
                if spec.canonical == "Albert, Eugen d'" and "eugen" not in norm:
                    continue
                if spec.canonical == "Ravel, Maurice" and "maurice" not in norm and "ravel" not in norm.split():
                    continue
                # If parsed_death was present and disagrees wildly (different person with same name)
                if parsed_death is not None and abs(parsed_death - spec.death_year) > 2:
                    continue
                return spec.canonical, spec.death_year, True

    # 5. Fallback: if explicit verified lifespan `(YYYY-YYYY)` has death_year in [1900, 1950]
    if parsed_death is not None and 1900 <= parsed_death <= 1950:
        clean_name = re.sub(r"\([^)]*\)", "", raw).strip(" ,;:")
        return clean_name or raw, parsed_death, True

    return raw, parsed_death, False


def extract_date_year(date_strings: Sequence[str]) -> Tuple[str, Optional[int]]:
    """Extract best representative date string and integer year from metadata strings."""
    cleaned = [str(s).strip() for s in date_strings if s and str(s).strip()]
    if not cleaned:
        return "", None
    joined = " ; ".join(cleaned)
    years = [int(y) for y in _YEAR_RE.findall(joined)]
    if not years:
        return cleaned[0][:32], None
    # Prefer a year inside 1900..1950 if present
    in_20c = [y for y in years if 1900 <= y <= 1950]
    if in_20c:
        return str(in_20c[0]), in_20c[0]
    return str(years[0]), years[0]


def is_20c_modernist_date_ok(
    date_year: Optional[int],
    composer_death_year: Optional[int],
    composer_canonical: Optional[str] = None,
) -> bool:
    """Enforce 1900-1950 20th-century window while allowing undated works of post-1905 20c composers."""
    if composer_death_year is None or composer_death_year > 1950:
        return False
    if composer_death_year < 1900:
        # Composer died before 1900 -> not a 20th-century composer manuscript
        return False
    if date_year is not None:
        return 1900 <= date_year <= 1950
    # Undated manuscript: allow only if composer's primary career was 20th-century (died >= 1911)
    # and is in our verified 20c registry
    if composer_canonical and composer_death_year >= 1911:
        return any(s.canonical == composer_canonical for s in COMPOSER_REGISTRY)
    return False


# ---------------------------------------------------------------------------
# Instrumentation / Style Classifier
# ---------------------------------------------------------------------------

STYLE_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("sketch_autograph", re.compile(r"\b(skizz\w*|sketch\w*|bosquejo\w*|esquisse\w*|entwurf|brouillon|szkic\w*)\b", re.I)),
    ("string_quartet", re.compile(r"(streichquartett|string\s+quartet|quatuor\s+[aà]\s+cordes|kwartet\s+smyczkowy|quartetto\s+d['’]archi|\bquartet\w*)", re.I)),
    ("orchestral", re.compile(r"(symphon\w*|sinfon\w*|orchest\w*|orkiestr\w*|\bkonzert|concerto|ouverture|overture|partitur\w*|partytur\w*|tone\s+poem)", re.I)),
    ("chamber", re.compile(r"(kammer\w*|\bchamber|quintet\w*|\w*trio\b|sextet\w*|oktet\w*|octet|\bduo\b|violinsonat\w*|cellosonat\w*|fl[oö]tensonat\w*|klarinettensonat\w*|sonat[ae]?\s+.*(viol|cello|fl[oö]t|klarin|oboe|horn|viola))", re.I)),
    ("piano", re.compile(r"(klavier\w*|piano\w*|fortepian\w*|pr[eé]lude|etude|mazurk\w*|walzer|valse|nocturne|\bsonat[ae]?\b|\bfug[aeu]\w*\b|variations|variationen)", re.I)),
    ("vocal_lied", re.compile(r"(\blied\w*|gesang|singstimme|\bvocal|pie[sś][nń]|chanson|m[eé]lodie|\baria\b|\barie\b|sopran|tenor|bariton|\bstimme)", re.I)),
    ("choral_opera", re.compile(r"(\boper[a\b]|musikdrama|\bchor\b|\bch[oö]r|choir|\bmesse\b|\bmass\b|requiem|kantat\w*|cantat\w*|oratori\w*|ballett|ballet)", re.I)),
)


def classify_instrumentation_style(title: str, extra_text: str = "") -> str:
    blob = f"{title} {extra_text}"
    for style, pat in STYLE_RULES:
        if pat.search(blob):
            return style
    return "other_instrumental"


# ---------------------------------------------------------------------------
# Polite Per-Host HTTP Client (Honest Bot, TDM-Reservation: 1, Clean 403 Skip)
# ---------------------------------------------------------------------------

_HOST_SEMS: Dict[str, threading.Semaphore] = {}
_HOST_SEMS_LOCK = threading.Lock()
_HOST_LIMITS: Dict[str, int] = {
    "rism.online": 6,
    "content.staatsbibliothek-berlin.de": 2,
    "resolver.staatsbibliothek-berlin.de": 2,
    "oai.sbb.berlin": 2,
    "polona2.pl": 8,
    "zas.bn.org.pl": 12,
    "www.e-manuscripta.ch": 10,
    "images.iiif.slub-dresden.de": 12,
    "iiif.slub-dresden.de": 8,
    "digital.slub-dresden.de": 6,
    "api.digitale-sammlungen.de": 8,
    "iiif.onb.ac.at": 6,
    "commons.wikimedia.org": 6,
    "upload.wikimedia.org": 8,
}

_TDM_OPTED_OUT_HOSTS: Set[str] = set()
_BLOCKED_403_HOSTS: Set[str] = set()
_HOST_STATE_LOCK = threading.Lock()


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
    with _HOST_STATE_LOCK:
        if host in _TDM_OPTED_OUT_HOSTS or host in _BLOCKED_403_HOSTS:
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
            # Respect EU DSM Art. 4 machine-readable TDM opt-out
            if r.headers.get("TDM-Reservation", "").strip() == "1":
                with _HOST_STATE_LOCK:
                    _TDM_OPTED_OUT_HOSTS.add(host)
                r.close()
                return None
            if r.status_code == 200:
                return r
            if r.status_code == 403:
                # Detect genuine Cloudflare/CAPTCHA anti-bot challenge -> skip host cleanly, NEVER bypass.
                # Do NOT host-block on normal per-item 403s (e.g. restricted single entity on Polona).
                srv = (r.headers.get("Server") or "").lower()
                hdr_keys = {k.lower() for k in r.headers}
                body_snip = ""
                try:
                    body_snip = r.text[:1000].lower()
                except Exception:
                    pass
                is_challenge = (
                    "cloudflare" in srv
                    or "cf-ray" in hdr_keys
                    or "just a moment" in body_snip
                    or "attention required" in body_snip
                    or "g-recaptcha" in body_snip
                    or "turnstile" in body_snip
                )
                if is_challenge:
                    with _HOST_STATE_LOCK:
                        _BLOCKED_403_HOSTS.add(host)
                r.close()
                return None
            if r.status_code in (400, 401, 404, 410, 451):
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
# Helpers for JSON/IIIF metadata extraction
# ---------------------------------------------------------------------------

def _flatten_strings(obj: Any) -> List[str]:
    out: List[str] = []
    if obj is None:
        return out
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            out.append(s)
    elif isinstance(obj, list):
        for x in obj:
            out.extend(_flatten_strings(x))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("@value", "value", "en", "de", "none", "fr", "it", "pl"):
                out.extend(_flatten_strings(v))
            elif isinstance(v, (str, list, dict)):
                out.extend(_flatten_strings(v))
    return out


def _pick_lang_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = [_pick_lang_text(x) for x in val]
        return "; ".join(p for p in parts if p)
    if isinstance(val, dict):
        for lang in ("none", "en", "de", "fr", "it", "pl"):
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


def _extract_iiif_metadata_field(manifest: Dict[str, Any], keys: Sequence[str]) -> str:
    for entry in manifest.get("metadata", []) or []:
        if not isinstance(entry, dict):
            continue
        lbl = " ".join(_flatten_strings(entry.get("label"))).lower()
        if any(k in lbl for k in keys):
            vals = _flatten_strings(entry.get("value"))
            if vals:
                return "; ".join(v.strip() for v in vals[:3] if v.strip())
    return ""


def archive_from_url(url: str) -> str:
    low = (url or "").lower()
    if "slub-dresden.de" in low:
        return "slub_dresden"
    if "digitale-sammlungen.de" in low or "mdz-nbn-resolving.de" in low:
        return "bsb_munich"
    if "staatsbibliothek-berlin.de" in low:
        return "sbb_berlin"
    if "onb.ac.at" in low:
        return "onb_vienna"
    if "e-manuscripta.ch" in low:
        return "e_manuscripta"
    if "polona" in low or "bn.org.pl" in low:
        return "polona_pl"
    return "rism_iiif"


# ---------------------------------------------------------------------------
# Work Candidate Structure
# ---------------------------------------------------------------------------

@dataclass
class Work20c:
    archive: str
    work_id: str
    manifest_url: str
    source_url: str
    title: str
    composer: str
    composer_death_year: int
    date: str
    instrumentation_style: str
    license_hint: str = ""
    priority: int = 0
    is_polona: bool = False
    is_rism_source: bool = False
    is_direct_image: bool = False


# ---------------------------------------------------------------------------
# Archive Discovery 1: RISM Online -> SLUB/BSB/SBB/ONB/e-manuscripta IIIF
# ---------------------------------------------------------------------------

def extract_iiif_manifest_from_rism(session: requests.Session, src_json: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """Return `(manifest_url, source_page_url)` from a RISM source record."""
    ext_items = src_json.get("externalResources", {}).get("items", [])
    if not isinstance(ext_items, list):
        return None, ""

    # 1. Direct IIIF manifest links
    for item in ext_items:
        url = str(item.get("url", "")).strip()
        rtype = str(item.get("resourceType", ""))
        if not url or not is_allowed_url(url):
            continue
        if "IIIFManifest" in rtype or "iiif" in url.lower() or "manifest" in url.lower():
            return url, url

    # 2. Institution resolver -> IIIF manifest
    for item in ext_items:
        url = str(item.get("url", "")).strip()
        if not url or not is_allowed_url(url):
            continue
        low = url.lower()

        if "slub-dresden.de" in low:
            m = re.search(r"/id(\d+)", url)
            if m:
                cand = f"https://iiif.slub-dresden.de/iiif/2/{m.group(1)}/manifest.json"
                if is_allowed_url(cand):
                    return cand, url

        if "bsb" in low and ("digitale-sammlungen.de" in low or "mdz-nbn-resolving.de" in low):
            m = re.search(r"(bsb\d{6,})", low)
            if m:
                cand = f"https://api.digitale-sammlungen.de/iiif/presentation/v2/{m.group(1)}/manifest"
                if is_allowed_url(cand):
                    return cand, url

        if "staatsbibliothek-berlin.de" in low:
            m = re.search(r"PPN=?(PPN[A-Za-z0-9]+|[0-9]{7,}[0-9Xx]?)", url)
            if not m:
                r = http_get(session, url, timeout=10.0, retries=1, allow_redirects=True)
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
                    return cand, url

        if "e-manuscripta.ch" in low:
            m = re.search(r"/(?:content/(?:titleinfo|pageview)|i3f/v20)/(\d+)", url)
            if m:
                cand = f"https://www.e-manuscripta.ch/i3f/v20/{m.group(1)}/manifest"
                if is_allowed_url(cand):
                    return cand, url

        if "onb.ac.at" in low and ("/dtl/" in low or "digital.onb.ac.at" in low):
            r = http_get(session, url, timeout=15.0, retries=2, allow_redirects=True)
            if r is not None:
                m = re.search(r"https?://iiif\.onb\.ac\.at/presentation/[^\s\"'<>]+/manifest", r.text)
                r.close()
                if m and is_allowed_url(m.group(0)):
                    return m.group(0), url

    return None, ""


def discover_rism_20c_works(
    session: requests.Session,
    eval_slugs: Set[str],
    max_pages_per_composer: int = 3,
) -> List[Work20c]:
    """Query RISM Online for IIIF-enabled manuscripts of verified death<=1950 20c composers."""
    works: List[Work20c] = []
    seen_ids: Set[str] = set()

    # Pass 1: has-iiif:true, Pass 2: has-digitization:true (captures SLUB/ONB/BSB/Polona digitization links)
    for fq_dig in ("has-iiif:true", "has-digitization:true"):
        for spec in COMPOSER_REGISTRY:
            for page in range(1, max_pages_per_composer + 1):
                params = [
                    ("mode", "sources"),
                    ("q", spec.rism_query),
                    ("fq", "source-type:manuscript"),
                    ("fq", fq_dig),
                    ("rows", "40"),
                    ("page", str(page)),
                ]
                r = http_get(session, f"{RISM_API_BASE}/search", params=params, headers=RISM_HEADERS, timeout=15.0, retries=2)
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
                    src_url = str(it.get("id") or "").strip()
                    if not src_url:
                        continue
                    rism_id = src_url.rstrip("/").split("/")[-1]
                    wid = f"rism20c_{rism_id}"
                    if wid in seen_ids:
                        continue
                    seen_ids.add(wid)

                    label = _pick_lang_text(it.get("label"))[:260]
                    if is_eval_excluded(label, spec.canonical, wid, eval_slugs)[0]:
                        continue

                    style = classify_instrumentation_style(label)
                    prio = 4 if style in ("string_quartet", "orchestral", "sketch_autograph") else 3
                    works.append(
                        Work20c(
                            archive="rism_iiif",
                            work_id=wid,
                            manifest_url="",
                            source_url=src_url,
                            title=label or f"RISM {rism_id}",
                            composer=spec.canonical,
                            composer_death_year=spec.death_year,
                            date="",
                            instrumentation_style=style,
                            priority=prio,
                            is_rism_source=True,
                        )
                    )

                total_pages = int(data.get("view", {}).get("totalPages") or 1)
                if page >= total_pages:
                    break

    return works


# ---------------------------------------------------------------------------
# Archive Discovery 2: e-manuscripta.ch SRU + OAI-PMH (1900-1950)
# ---------------------------------------------------------------------------

SRU_NS = {
    "srw": "http://www.loc.gov/zing/srw/",
    "dc": "http://purl.org/dc/elements/1.1/",
    "vl": "http://visuallibrary.net/vl",
}


def discover_emanuscripta_20c_works(
    session: requests.Session,
    eval_slugs: Set[str],
    max_oai_pages: int = 80,
) -> List[Work20c]:
    """Discover Swiss 1900-1950 PDM/CC0/CC-BY handwritten music manuscripts via e-manuscripta SRU."""
    works: List[Work20c] = []
    seen_ids: Set[str] = set()
    sru_base = "https://www.e-manuscripta.ch/sru"

    sru_queries = (
        "Hegar", "Huber", "Suter", "Klose", "Reger", "Busoni", "Mahler",
        "Strauss", "Webern", "Berg", "Bartok", "Ravel", "Faure", "Puccini",
        "Szymanowski", "Paderewski", "Draeseke", "Pfitzner", "Humperdinck",
        "Wolf", "Grieg", "Dvorak", "Saint-Saens", "Schreker", "Schmidt",
        "Streichquartett", "Symphonie", "Partitur", "Klaviersonate", "Klavier",
        "Lieder", "Konzert", "Quintett", "Trio", "Sonate", "Skizzen",
    )

    for q in sru_queries:
        for start_rec in (1, 101):
            r = http_get(
                session,
                sru_base,
                params={
                    "version": "1.1",
                    "operation": "searchRetrieve",
                    "query": q,
                    "startRecord": str(start_rec),
                    "maximumRecords": "100",
                    "recordSchema": "dc",
                },
                timeout=18.0,
                retries=2,
            )
            if r is None:
                break
            try:
                root = ET.fromstring(r.content)
            except ET.ParseError:
                break
            finally:
                r.close()

            recs = root.findall(".//srw:record", SRU_NS)
            if not recs:
                break

            for rec in recs:
                vl_id = rec.findtext(".//vl:id", "", SRU_NS).strip()
                if not vl_id or not vl_id.isdigit():
                    continue
                wid = f"emanus20c_{vl_id}"
                if wid in seen_ids:
                    continue

                types = [e.text.strip().lower() for e in rec.findall(".//dc:type", SRU_NS) if e.text]
                titles = [e.text.strip() for e in rec.findall(".//dc:title", SRU_NS) if e.text and e.text.strip()]
                title = titles[0] if titles else f"e-manuscripta {vl_id}"
                t_low = title.lower()

                # Skip letters / correspondence / photos
                if any("letter" in t or "brief" in t or "photo" in t or "bild" in t for t in types):
                    continue
                if "brief an " in t_low or "briefe an " in t_low or "postkarte" in t_low or "karte an " in t_low:
                    continue
                # Require music indicator in dc:type or title
                is_music = any("music" in t or "musik" in t or "noten" in t or "partitur" in t for t in types) or bool(
                    re.search(r"\b(op\.|partitur|klavier|quartett|symphon|sonat|lied|konzert|trio|quintett|skizz|chor|messe|oper|orchest|viol|cello|fuge|pr[eé]lud|walzer|mazurk)\w*", t_low)
                )
                if not is_music:
                    continue

                dates = [e.text.strip() for e in rec.findall(".//dc:date", SRU_NS) if e.text and e.text.strip()]
                date_str, date_yr = extract_date_year(dates)
                if date_yr is not None and not (1900 <= date_yr <= 1950):
                    continue

                creators = [e.text.strip() for e in rec.findall(".//dc:creator", SRU_NS) if e.text and e.text.strip()]
                creator_raw = "; ".join(creators[:2])
                comp_canon, death_yr, comp_ok = resolve_composer_and_death_year(creator_raw, title)
                if not comp_ok or death_yr is None:
                    continue
                if not is_20c_modernist_date_ok(date_yr, death_yr, comp_canon):
                    continue
                if is_eval_excluded(title, comp_canon or creator_raw, wid, eval_slugs)[0]:
                    continue

                seen_ids.add(wid)
                style = classify_instrumentation_style(title)
                works.append(
                    Work20c(
                        archive="e_manuscripta",
                        work_id=wid,
                        manifest_url=f"https://www.e-manuscripta.ch/i3f/v20/{vl_id}/manifest",
                        source_url=f"https://www.e-manuscripta.ch/content/titleinfo/{vl_id}",
                        title=title,
                        composer=comp_canon or creator_raw,
                        composer_death_year=death_yr,
                        date=date_str or f"<= {death_yr}",
                        instrumentation_style=style,
                        license_hint="",  # Verified strictly from IIIF manifest
                        priority=4 if style in ("string_quartet", "orchestral", "sketch_autograph") else 3,
                    )
                )

            if len(recs) < 100:
                break

    # Also scan e-manuscripta OAI set=noten & set=music_autograph (inline dc:rights == PDM 1.0)
    oai_base = "https://www.e-manuscripta.ch/oai"
    for set_spec, max_pg in (("noten", max_oai_pages), ("music_autograph", 120)):
        token: Optional[str] = None
        for _ in range(max_pg):
            params: Dict[str, str] = (
                {"verb": "ListRecords", "resumptionToken": token}
                if token
                else {"verb": "ListRecords", "metadataPrefix": "oai_dc", "set": set_spec}
            )
            r = http_get(session, oai_base, params=params, timeout=18.0, retries=2)
            if r is None:
                break
            try:
                root = ET.fromstring(r.content)
            except ET.ParseError:
                break
            finally:
                r.close()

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
                wid = f"emanus20c_{em_id}"
                if wid in seen_ids:
                    continue

                rights = [e.text.strip() for e in rec.findall(".//dc:rights", OAI_NS) if e.text and e.text.strip()]
                lic_ok, lic_norm = verify_commercial_license(rights)
                if not lic_ok:
                    continue

                dates = [e.text.strip() for e in rec.findall(".//dc:date", OAI_NS) if e.text and e.text.strip()]
                date_str, date_yr = extract_date_year(dates)
                if date_yr is not None and not (1900 <= date_yr <= 1950):
                    continue

                creators = [e.text.strip() for e in rec.findall(".//dc:creator", OAI_NS) if e.text and e.text.strip()]
                titles = [e.text.strip() for e in rec.findall(".//dc:title", OAI_NS) if e.text and e.text.strip()]
                title = titles[0] if titles else f"e-manuscripta {em_id}"
                creator_raw = "; ".join(creators[:2])

                comp_canon, death_yr, comp_ok = resolve_composer_and_death_year(creator_raw, title)
                if not comp_ok or death_yr is None:
                    continue
                if not is_20c_modernist_date_ok(date_yr, death_yr, comp_canon):
                    continue
                if is_eval_excluded(title, comp_canon or creator_raw, wid, eval_slugs)[0]:
                    continue

                seen_ids.add(wid)
                style = classify_instrumentation_style(title)
                works.append(
                    Work20c(
                        archive="e_manuscripta",
                        work_id=wid,
                        manifest_url=f"https://www.e-manuscripta.ch/i3f/v20/{em_id}/manifest",
                        source_url=f"https://www.e-manuscripta.ch/content/titleinfo/{em_id}",
                        title=title,
                        composer=comp_canon or creator_raw,
                        composer_death_year=death_yr,
                        date=date_str or f"<= {death_yr}",
                        instrumentation_style=style,
                        license_hint=lic_norm,
                        priority=4 if style in ("string_quartet", "orchestral", "sketch_autograph") else 3,
                    )
                )

            rt = root.find(".//oai:resumptionToken", OAI_NS)
            token = rt.text.strip() if (rt is not None and rt.text and rt.text.strip()) else None
            if not token:
                break

    return works


# ---------------------------------------------------------------------------
# Archive Discovery 3: Polona2 PL (STRICT categories=['manuscripts'], 1900-1950)
# ---------------------------------------------------------------------------

def discover_polona_20c_works(
    session: requests.Session,
    eval_slugs: Set[str],
    max_works: int = 2000,
) -> List[Work20c]:
    """Discover Polona (PL-Wn) 1900-1950 handwritten music manuscripts (NEVER printed scores)."""
    queries = (
        "Szymanowski", "Karłowicz", "Paderewski", "Noskowski", "Statkowski",
        "Opieński", "Melcer", "Żeleński", "Surzyński", "Biernacki",
        "Morawski", "Nowowiejski", "Młynarski", "Stojowski", "Joteyko",
        "Niewiadomski", "Koffler", "Maliszewski", "Wallek-Walewski", "Maszyński",
        "Szopski", "Gablenz", "Sołtys", "Rzepko", "Jarecki", "Gall",
        "Friedman", "Godowski", "Barcewicz", "Grossman", "Pankiewicz",
        "Świerzyński", "Puchalski", "Karasiński", "Brzeziński",
        "Busoni", "Reger", "Mahler", "Strauss", "Grieg", "Dvorak", "Ravel",
        "rękopis nuty", "partytura", "kwartet", "fortepian", "autograf nuty",
        "symfonia", "sonata", "koncert", "pieśń", "skrzypce", "wiolonczela",
        "orkiestra", "chór", "mazurka", "preludium", "etiuda", "nokturn",
        "walc", "polonez", "suita", "uwertura", "msza", "kantata", "opera",
        "trio", "kwintet", "wariacje", "fuga", "nuty", "kompozytor",
        # Musical key signatures & opus markers (high-precision music manuscript queries)
        "C-dur", "D-dur", "E-dur", "F-dur", "G-dur", "A-dur", "B-dur",
        "Es-dur", "As-dur", "Des-dur", "c-moll", "d-moll", "e-moll",
        "f-moll", "g-moll", "a-moll", "h-moll", "fis-moll", "cis-moll", "b-moll",
        "op. 1", "op. 2", "op. 3", "op. 4", "op. 5", "op. 6", "op. 7", "op. 8",
        "op. 10", "op. 12", "op. 15", "op. 20", "op. 25", "op. 30", "op. 40", "op. 50",
        "na fortepian", "na skrzypce", "na orkiestrę", "na chór", "na głos z fortepianem",
        "na kwartet", "na wiolonczelę", "wyciąg fortepianowy",
    )
    works: List[Work20c] = []
    seen_ids: Set[str] = set()
    lock = threading.Lock()
    base = "https://polona2.pl/api/entities/"

    def _scan_query(q: str) -> None:
        s = make_session()
        try:
            for page in range(0, 8):
                with lock:
                    if len(works) >= max_works:
                        return
                r = http_get(
                    s,
                    base,
                    params={"query": q, "filters": "public:true", "size": 100, "from": page * 100},
                    timeout=15.0,
                    retries=2,
                )
                if r is None:
                    return
                try:
                    data = r.json()
                except Exception:
                    return
                finally:
                    r.close()
                hits = data.get("hits", [])
                if not hits:
                    return
                for h in hits:
                    # CRITICAL: Polona2 must be an actual manuscript (NOT printed 'scores' or 'books')
                    cats = [str(c).lower() for c in (h.get("categories") or [])]
                    if "manuscripts" not in cats:
                        continue

                    pid = str(h.get("id", "")).strip()
                    if not pid:
                        continue
                    wid = f"polona20c_{pid}"
                    with lock:
                        if wid in seen_ids or len(works) >= max_works:
                            continue

                    rights = _flatten_strings(h.get("rights"))
                    if rights:
                        lic_ok, lic_norm = verify_commercial_license(rights)
                        if not lic_ok:
                            continue
                    else:
                        lic_norm = ""

                    date_str, date_yr = extract_date_year([str(h.get("date") or ""), str(h.get("date_descriptive") or "")])
                    if date_yr is not None and not (1900 <= date_yr <= 1950):
                        continue

                    creators = h.get("creator") or []
                    creator_raw = (
                        "; ".join(str(c).strip() for c in creators[:2] if c)
                        if isinstance(creators, list)
                        else str(creators).strip()
                    )
                    title = str(h.get("title") or f"Polona {pid}").strip()

                    comp_canon, death_yr, comp_ok = resolve_composer_and_death_year(creator_raw, title)
                    if not comp_ok or death_yr is None:
                        continue
                    if not is_20c_modernist_date_ok(date_yr, death_yr, comp_canon):
                        continue
                    if is_eval_excluded(title, comp_canon or creator_raw, wid, eval_slugs)[0]:
                        continue

                    style = classify_instrumentation_style(title)
                    w_obj = Work20c(
                        archive="polona_pl",
                        work_id=wid,
                        manifest_url=f"https://polona2.pl/api/entities/{pid}",
                        source_url=f"https://polona.pl/item/{pid}",
                        title=title,
                        composer=comp_canon or creator_raw,
                        composer_death_year=death_yr,
                        date=date_str or f"<= {death_yr}",
                        instrumentation_style=style,
                        license_hint=lic_norm,
                        priority=4 if style in ("string_quartet", "orchestral", "sketch_autograph") else 2,
                        is_polona=True,
                    )
                    with lock:
                        if wid not in seen_ids and len(works) < max_works:
                            seen_ids.add(wid)
                            works.append(w_obj)
                if len(hits) < 100:
                    return
        finally:
            s.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_scan_query, queries))

    return works


# ---------------------------------------------------------------------------
# Archive Discovery 4: SBB Berlin OAI-PMH (set=musiknoten, 1900-1950)
# ---------------------------------------------------------------------------

def discover_sbb_20c_works(
    session: requests.Session,
    eval_slugs: Set[str],
    max_oai_pages: int = 35,
) -> List[Work20c]:
    """Discover SBB Berlin 1900-1950 PDM/CC0/CC-BY handwritten music manuscripts."""
    works: List[Work20c] = []
    seen_ids: Set[str] = set()
    base = "https://oai.sbb.berlin/"
    token: Optional[str] = None

    for _ in range(max_oai_pages):
        params: Dict[str, str] = (
            {"verb": "ListRecords", "resumptionToken": token}
            if token
            else {"verb": "ListRecords", "metadataPrefix": "oai_dc", "set": "musiknoten"}
        )
        r = http_get(session, base, params=params, timeout=25.0)
        if r is None:
            break
        try:
            root = ET.fromstring(r.content)
        except ET.ParseError:
            break
        finally:
            r.close()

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
            lic_ok, lic_norm = verify_commercial_license(rights)
            if not lic_ok:
                continue

            ident = rec.findtext("oai:header/oai:identifier", "", OAI_NS)
            m = re.search(r"(PPN[0-9X]+)", ident)
            if not m:
                continue
            ppn = m.group(1)
            wid = f"sbb20c_{ppn}"
            if wid in seen_ids:
                continue

            dates = [e.text.strip() for e in rec.findall(".//dc:date", OAI_NS) if e.text and e.text.strip()]
            date_str, date_yr = extract_date_year(dates)
            if date_yr is not None and not (1900 <= date_yr <= 1950):
                continue

            creators = [e.text.strip() for e in rec.findall(".//dc:creator", OAI_NS) if e.text and e.text.strip()]
            titles = [e.text.strip() for e in rec.findall(".//dc:title", OAI_NS) if e.text and e.text.strip()]
            title = titles[0] if titles else f"SBB {ppn}"
            creator_raw = "; ".join(creators[:2])

            comp_canon, death_yr, comp_ok = resolve_composer_and_death_year(creator_raw, title)
            if not comp_ok or death_yr is None:
                continue
            if not is_20c_modernist_date_ok(date_yr, death_yr, comp_canon):
                continue
            if is_eval_excluded(title, comp_canon or creator_raw, wid, eval_slugs)[0]:
                continue

            seen_ids.add(wid)
            style = classify_instrumentation_style(title)
            works.append(
                Work20c(
                    archive="sbb_berlin",
                    work_id=wid,
                    manifest_url=f"https://content.staatsbibliothek-berlin.de/dc/{ppn}/manifest",
                    source_url=f"https://digital.staatsbibliothek-berlin.de/werkansicht/?PPN={ppn}",
                    title=title,
                    composer=comp_canon or creator_raw,
                    composer_death_year=death_yr,
                    date=date_str or f"<= {death_yr}",
                    instrumentation_style=style,
                    license_hint=lic_norm,
                    priority=3,
                )
            )

        rt = root.find(".//oai:resumptionToken", OAI_NS)
        token = rt.text.strip() if (rt is not None and rt.text and rt.text.strip()) else None
        if not token:
            break

    return works


# ---------------------------------------------------------------------------
# Archive Discovery 5: Wikimedia Commons (20c composer autographs, PDM/CC0/CC-BY)
# ---------------------------------------------------------------------------

def discover_commons_20c_works(
    session: requests.Session,
    eval_slugs: Set[str],
    max_per_composer: int = 30,
) -> List[Work20c]:
    """Discover 1900-1950 composer autograph/manuscript pages on Wikimedia Commons (PDM/CC0/CC-BY only)."""
    works: List[Work20c] = []
    seen_ids: Set[str] = set()
    api = "https://commons.wikimedia.org/w/api.php"

    commons_composers = (
        ("Mahler", "Mahler, Gustav", 1911),
        ("Reger", "Reger, Max", 1916),
        ("Bartok", "Bartok, Bela", 1945),
        ("Ravel", "Ravel, Maurice", 1937),
        ("Richard Strauss", "Strauss, Richard", 1949),
        ("Elgar", "Elgar, Edward", 1934),
        ("Scriabin", "Scriabin, Alexander", 1915),
        ("Faure", "Faure, Gabriel", 1924),
        ("Puccini", "Puccini, Giacomo", 1924),
        ("Satie", "Satie, Erik", 1925),
        ("Rachmaninoff", "Rachmaninoff, Sergei", 1943),
        ("Szymanowski", "Szymanowski, Karol", 1937),
        ("Busoni", "Busoni, Ferruccio", 1924),
        ("Webern", "Webern, Anton", 1945),
        ("Alban Berg", "Berg, Alban", 1935),
        ("Holst", "Holst, Gustav", 1934),
        ("Janacek", "Janacek, Leos", 1928),
        ("Carl Nielsen", "Nielsen, Carl", 1931),
        ("Respighi", "Respighi, Ottorino", 1936),
        ("Gershwin", "Gershwin, George", 1937),
        ("Granados", "Granados, Enrique", 1916),
        ("Lili Boulanger", "Boulanger, Lili", 1918),
        ("Mascagni", "Mascagni, Pietro", 1945),
        ("Lehar", "Lehar, Franz", 1948),
        ("Parry", "Parry, Hubert", 1918),
        ("Humperdinck", "Humperdinck, Engelbert", 1921),
        ("Zemlinsky", "Zemlinsky, Alexander", 1942),
    )

    for q_name, comp_canon, death_yr in commons_composers:
        r = http_get(
            session,
            api,
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f'"{q_name}" (manuscript OR autograph OR skizze OR partitur) filetype:bitmap',
                "gsrnamespace": "6",
                "gsrlimit": str(min(50, max_per_composer)),
                "prop": "imageinfo",
                "iiprop": "url|extmetadata",
                "iiurlwidth": "1600",
                "format": "json",
            },
            timeout=15.0,
            retries=2,
        )
        if r is None:
            continue
        try:
            data = r.json()
        except Exception:
            continue
        finally:
            r.close()

        pages = (data.get("query") or {}).get("pages") or {}
        for page_id, pinfo in pages.items():
            title = str(pinfo.get("title") or "").replace("File:", "").strip()
            wid = f"commons20c_{page_id}"
            if wid in seen_ids:
                continue

            iinfos = pinfo.get("imageinfo") or []
            if not iinfos:
                continue
            ii = iinfos[0]
            ext = ii.get("extmetadata") or {}

            # Strict license + source audit (ZERO Gallica / BnF / NC / ND / InC)
            lic_short = str((ext.get("LicenseShortName") or {}).get("value") or "")
            lic_url = str((ext.get("LicenseUrl") or {}).get("value") or "")
            credit = str((ext.get("Credit") or {}).get("value") or "")
            desc = str((ext.get("ImageDescription") or {}).get("value") or "")
            blob_check = f"{lic_short} {lic_url} {credit} {desc}"

            # Hard-block Gallica / BnF / NC / ND / InC anywhere in credit or description
            if any(pat.search(blob_check) for pat in REJECT_LICENSE_PATTERNS):
                continue

            # Accept explicit PD / PDM / CC0 / CC-BY-4.0
            lic_ok, lic_norm = verify_commercial_license([lic_url, lic_short])
            if not lic_ok:
                low_ls = lic_short.lower()
                if low_ls.startswith("public domain") or low_ls in ("pd", "pd-old", "pd-old-70", "pd-old-100", "pd-us"):
                    lic_ok, lic_norm = True, "PDM 1.0"
                elif low_ls in ("cc0", "cc-zero"):
                    lic_ok, lic_norm = True, "CC0"
                elif low_ls in ("cc by 4.0", "cc-by-4.0"):
                    lic_ok, lic_norm = True, "CC-BY-4.0"
            if not lic_ok:
                continue

            # Date check (reject explicit pre-1895 or post-1950)
            dt_val = str((ext.get("DateTimeOriginal") or {}).get("value") or "")
            date_str, date_yr = extract_date_year([dt_val, title])
            if date_yr is not None and not (1895 <= date_yr <= 1950):
                continue

            if is_eval_excluded(title, comp_canon, wid, eval_slugs)[0]:
                continue

            img_url = str(ii.get("thumburl") or ii.get("url") or "").strip()
            desc_url = str(ii.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/File:{title}").strip()
            if not img_url or not is_allowed_url(img_url):
                continue

            seen_ids.add(wid)
            style = classify_instrumentation_style(title, desc[:200])
            works.append(
                Work20c(
                    archive="commons_wikimedia",
                    work_id=wid,
                    manifest_url=img_url,
                    source_url=desc_url,
                    title=title,
                    composer=comp_canon,
                    composer_death_year=death_yr,
                    date=date_str or f"<= {death_yr}",
                    instrumentation_style=style,
                    license_hint=lic_norm,
                    priority=4,
                    is_direct_image=True,
                )
            )

    return works


# ---------------------------------------------------------------------------
# Manifest -> Canvas URL Extraction (IIIF v2/v3 + Polona2)
# ---------------------------------------------------------------------------

def extract_iiif_canvases(manifest: Dict[str, Any], max_pages: int) -> List[Tuple[int, List[str]]]:
    """Extract interior canvas image candidate URLs from IIIF v2 or v3 manifest."""
    raw_canvases: List[Tuple[int, str, str]] = []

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
                svc_id = str(svc.get("@id") or svc.get("id") or "").rstrip("/")
            elif isinstance(svc, list) and svc and isinstance(svc[0], dict):
                svc_id = str(svc[0].get("@id") or svc[0].get("id") or "").rstrip("/")
            res_id = str(res.get("@id") or res.get("id") or "")
            raw_canvases.append((idx, svc_id, res_id))

    if not raw_canvases and isinstance(manifest.get("items"), list):
        # IIIF Presentation v3
        for idx, c in enumerate(manifest.get("items") or []):
            if not isinstance(c, dict):
                continue
            for page in c.get("items") or []:
                for ann in page.get("items") or []:
                    body = ann.get("body")
                    if isinstance(body, list) and body:
                        body = body[0]
                    if not isinstance(body, dict):
                        continue
                    svc = body.get("service")
                    svc_id = ""
                    if isinstance(svc, dict):
                        svc_id = str(svc.get("id") or svc.get("@id") or "").rstrip("/")
                    elif isinstance(svc, list) and svc and isinstance(svc[0], dict):
                        svc_id = str(svc[0].get("id") or svc[0].get("@id") or "").rstrip("/")
                    res_id = str(body.get("id") or body.get("@id") or "")
                    if svc_id or res_id:
                        raw_canvases.append((idx, svc_id, res_id))
                        break
                else:
                    continue
                break

    if not raw_canvases:
        return []

    n = len(raw_canvases)
    start_idx = 2 if n >= 6 else (1 if n >= 3 else 0)
    end_idx = n - 1 if n >= 8 else n
    subset = raw_canvases[start_idx:max(start_idx + 1, end_idx)]

    cap = max_pages * 2
    if len(subset) > cap:
        step = len(subset) / float(cap)
        subset = [subset[int(i * step)] for i in range(cap)]

    out: List[Tuple[int, List[str]]] = []
    for idx, svc_id, res_id in subset:
        urls: List[str] = []
        if svc_id and is_allowed_url(svc_id):
            low = svc_id.lower()
            if "staatsbibliothek-berlin.de" in low:
                if res_id and is_allowed_url(res_id):
                    urls.append(res_id)
                urls.append(f"{svc_id}/full/full/0/default.jpg")
            elif "slub-dresden.de" in low:
                if ".tif.medium.jpg" in svc_id:
                    urls.append(f"{svc_id.replace('.tif.medium.jpg', '.tif.large.jpg')}/full/!1600,1600/0/default.jpg")
                urls.append(f"{svc_id}/full/!1600,1600/0/default.jpg")
                urls.append(f"{svc_id}/full/1600,/0/default.jpg")
            else:
                urls.append(f"{svc_id}/full/!1600,1600/0/default.jpg")
                urls.append(f"{svc_id}/full/1600,/0/default.jpg")
                urls.append(f"{svc_id}/full/full/0/default.jpg")
        if res_id and is_allowed_url(res_id) and res_id not in urls:
            urls.append(res_id)
        if urls:
            out.append((idx, urls))
    return out


def resolve_work_canvases(
    session: requests.Session,
    work: Work20c,
    max_pages: int,
    eval_slugs: Set[str],
) -> Optional[Tuple[Work20c, str, List[Tuple[int, List[str]]]]]:
    """Resolve a Work20c candidate to verified (updated_work, license, [(canvas_idx, [img_urls])])."""
    # 0. Direct verified image (e.g. Wikimedia Commons)
    if work.is_direct_image:
        if not work.license_hint or not is_allowed_url(work.manifest_url):
            return None
        return work, work.license_hint, [(0, [work.manifest_url])]

    # 1. If Polona2 work, fetch entity JSON
    if work.is_polona:
        r = http_get(session, work.manifest_url, timeout=25.0)
        if r is None:
            return None
        try:
            entity = r.json()
        except Exception:
            return None
        finally:
            r.close()

        cats = [str(c).lower() for c in (entity.get("categories") or [])]
        if "manuscripts" not in cats:
            return None

        rights = _flatten_strings(entity.get("rights"))
        lic_ok, lic_norm = verify_commercial_license(rights)
        if not lic_ok:
            return None

        title = str(entity.get("title") or work.title).strip()
        if is_eval_excluded(title, work.composer, work.work_id, eval_slugs)[0]:
            return None

        scans = entity.get("scans") or []
        if not scans:
            return None
        n = len(scans)
        start_idx = 2 if n >= 6 else (1 if n >= 3 else 0)
        end_idx = n - 1 if n >= 8 else n
        idxs = list(range(start_idx, max(start_idx + 1, end_idx)))
        cap = max_pages * 2
        if len(idxs) > cap:
            step = len(idxs) / float(cap)
            idxs = [idxs[int(i * step)] for i in range(cap)]

        out_urls: List[Tuple[int, List[str]]] = []
        for cidx in idxs:
            sc = scans[cidx]
            if not isinstance(sc, dict):
                continue
            cands: List[str] = []
            best_th = ""
            best_dim = 0
            for th in sc.get("thumbnails") or []:
                if not isinstance(th, dict):
                    continue
                dims = th.get("dimensions") or {}
                mdim = max(int(dims.get("width") or 0), int(dims.get("height") or 0))
                u = str(th.get("url", "")).strip()
                if u and is_allowed_url(u) and mdim >= 900 and mdim > best_dim:
                    best_th = u
                    best_dim = mdim
            if best_th:
                cands.append(best_th)
            for res in sc.get("resources") or []:
                if isinstance(res, dict) and str(res.get("mime", "")).lower() == "image/jpeg":
                    u = str(res.get("url", "")).strip()
                    if u and is_allowed_url(u) and u not in cands:
                        cands.append(u)
            if cands:
                out_urls.append((cidx, cands))

        work.title = title
        work.instrumentation_style = classify_instrumentation_style(title)
        return work, lic_norm, out_urls

    # 2. If RISM source, fetch RISM JSON-LD, verify manuscript + composer + date + IIIF URL
    manifest_url = work.manifest_url
    source_url = work.source_url
    if work.is_rism_source:
        r_src = http_get(session, work.source_url, headers=RISM_HEADERS, timeout=20.0, retries=2)
        if r_src is None:
            return None
        try:
            src_json = r_src.json()
        except Exception:
            return None
        finally:
            r_src.close()

        stype = src_json.get("sourceTypes", {}).get("sourceType", {}).get("type", "")
        if stype and "Manuscript" not in stype:
            return None

        # Verify actual creator in RISM source (prevents false keyword hits)
        creator_obj = src_json.get("creator")
        creator_str = ""
        if isinstance(creator_obj, dict):
            rel = creator_obj.get("relatedTo")
            if isinstance(rel, dict):
                creator_str = _pick_lang_text(rel.get("label"))
            elif isinstance(rel, list):
                creator_str = "; ".join(_pick_lang_text(x.get("label")) for x in rel if isinstance(x, dict))
            if not creator_str:
                creator_str = _pick_lang_text(creator_obj.get("value"))
        elif isinstance(creator_obj, list):
            creator_str = "; ".join(
                _pick_lang_text(x.get("relatedTo", {}).get("label"))
                for x in creator_obj
                if isinstance(x, dict) and isinstance(x.get("relatedTo"), dict)
            )
        title = _pick_lang_text(src_json.get("label"))[:260] or work.title

        comp_canon, death_yr, comp_ok = resolve_composer_and_death_year(creator_str, title)
        if not comp_ok or death_yr is None:
            return None

        date_vals = _flatten_strings(src_json.get("dates"))
        date_str, date_yr = extract_date_year(date_vals)
        if not is_20c_modernist_date_ok(date_yr, death_yr, comp_canon):
            return None

        if is_eval_excluded(title, comp_canon or creator_str, work.work_id, eval_slugs)[0]:
            return None

        m_url, ext_src_url = extract_iiif_manifest_from_rism(session, src_json)
        if not m_url:
            return None

        work.manifest_url = m_url
        work.source_url = ext_src_url or work.source_url
        work.archive = archive_from_url(m_url)
        work.composer = comp_canon or creator_str
        work.composer_death_year = death_yr
        work.title = title
        work.date = date_str or f"<= {death_yr}"
        work.instrumentation_style = classify_instrumentation_style(title)
        manifest_url = m_url

    if not manifest_url or not is_allowed_url(manifest_url):
        return None

    # 3. Fetch IIIF manifest and strictly verify commercial-safe license
    # Note: e-manuscripta.ch stores dc:rights (PDM 1.0) in OAI-PMH GetRecord rather than IIIF manifest
    if work.archive == "e_manuscripta" and not work.license_hint:
        m_em = re.search(r"/i3f/v20/(\d+)/manifest", manifest_url)
        if m_em:
            em_id = m_em.group(1)
            r_oai = http_get(
                session,
                "https://www.e-manuscripta.ch/oai",
                params={
                    "verb": "GetRecord",
                    "metadataPrefix": "oai_dc",
                    "identifier": f"oai:www.e-manuscripta.ch:{em_id}",
                },
                timeout=12.0,
                retries=2,
            )
            if r_oai is not None:
                try:
                    oai_root = ET.fromstring(r_oai.content)
                    oai_rights = [
                        e.text.strip()
                        for e in oai_root.findall(".//dc:rights", OAI_NS)
                        if e.text and e.text.strip()
                    ]
                    ok_r, norm_r = verify_commercial_license(oai_rights)
                    if ok_r:
                        work.license_hint = norm_r
                except ET.ParseError:
                    pass
                finally:
                    r_oai.close()

    r_man = http_get(session, manifest_url, timeout=25.0, retries=2)
    if r_man is None:
        return None
    try:
        m = r_man.json()
    except Exception:
        return None
    finally:
        r_man.close()

    rights_fields: List[str] = []
    for k in ("license", "rights", "attribution", "requiredStatement"):
        if m.get(k):
            rights_fields.extend(_flatten_strings(m.get(k)))
    seqs = m.get("sequences")
    if isinstance(seqs, list) and seqs and isinstance(seqs[0], dict):
        for k in ("license", "rights", "attribution"):
            if seqs[0].get(k):
                rights_fields.extend(_flatten_strings(seqs[0].get(k)))
    for entry in m.get("metadata", []) or []:
        if isinstance(entry, dict):
            lbl = " ".join(_flatten_strings(entry.get("label"))).lower()
            if any(k in lbl for k in ("license", "lizenz", "rights", "rechte", "copyright", "nutzung")):
                rights_fields.extend(_flatten_strings(entry.get("value")))
    if work.license_hint:
        rights_fields.append(work.license_hint)

    lic_ok, lic_norm = verify_commercial_license(rights_fields)
    if not lic_ok:
        return None

    # Enrich date from IIIF metadata if still empty
    if not work.date or work.date.startswith("<="):
        meta_date = _extract_iiif_metadata_field(m, ("date", "datum", "jahr", "year", "entstehung"))
        if meta_date:
            d_str, d_yr = extract_date_year([meta_date])
            if d_yr is not None:
                if not is_20c_modernist_date_ok(d_yr, work.composer_death_year, work.composer):
                    return None
                work.date = d_str

    if is_eval_excluded(work.title, work.composer, work.work_id, eval_slugs)[0]:
        return None

    canvases = extract_iiif_canvases(m, max_pages=max_pages)
    if not canvases:
        return None

    return work, lic_norm, canvases


# ---------------------------------------------------------------------------
# Deduplication against D:\tmp\hw-corpus-50k\ and prior/sibling manifests
# ---------------------------------------------------------------------------

def load_dedup_state(
    out_manifest: Path,
    extra_roots: Sequence[Path] = DEFAULT_DEDUP_ROOTS,
) -> Tuple[Set[Tuple[str, int]], Set[str], Set[str], Counter, Counter, Counter, Counter, int]:
    """Load existing manifest + all hw-corpus-50k / sibling manifests for strict zero-dup."""
    seen_pages: Set[Tuple[str, int]] = set()
    seen_hashes: Set[str] = set()
    seen_work_ids: Set[str] = set()
    archive_counts: Counter = Counter()
    composer_counts: Counter = Counter()
    style_counts: Counter = Counter()
    license_counts: Counter = Counter()
    existing_count = 0

    def _ingest_manifest(mp: Path, is_own: bool) -> None:
        nonlocal existing_count
        if not mp.is_file():
            return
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
                    sha = str(rec.get("sha256") or "")
                    if sha:
                        seen_hashes.add(sha)
                    wid = str(rec.get("work_id") or rec.get("rism_id") or "")
                    if wid and not is_own:
                        seen_work_ids.add(wid)
                    if is_own:
                        existing_count += 1
                        archive_counts[str(rec.get("archive") or "unknown")] += 1
                        composer_counts[str(rec.get("composer") or "unknown")] += 1
                        style_counts[str(rec.get("instrumentation_style") or "unknown")] += 1
                        license_counts[str(rec.get("license") or "unknown")] += 1
        except Exception:
            pass

    _ingest_manifest(out_manifest, is_own=True)

    # Scan all manifests in D:\tmp\hw-corpus-50k\, D:\tmp\unlabeled-10k-real\, and sibling dirs
    candidate_manifests: List[Path] = []
    for root in extra_roots:
        if root.is_dir():
            for mp in root.rglob("manifest*.jsonl"):
                if mp.resolve() != out_manifest.resolve():
                    candidate_manifests.append(mp)
    if out_manifest.parent.parent.is_dir():
        for sib in out_manifest.parent.parent.iterdir():
            if sib.is_dir() and sib.resolve() != out_manifest.parent.resolve():
                sm = sib / "manifest.jsonl"
                if sm.is_file():
                    candidate_manifests.append(sm)

    for mp in candidate_manifests:
        _ingest_manifest(mp, is_own=False)

    return (
        seen_pages,
        seen_hashes,
        seen_work_ids,
        archive_counts,
        composer_counts,
        style_counts,
        license_counts,
        existing_count,
    )


def interleave_works(works: List[Work20c]) -> List[Work20c]:
    """Interleave works across archives and composers for maximum 20c diversity."""
    by_arch: Dict[str, List[Work20c]] = defaultdict(list)
    for w in works:
        by_arch[w.archive].append(w)

    # Within each archive, round-robin across composers sorted by priority
    ordered_by_arch: Dict[str, List[Work20c]] = {}
    for arch, wlist in by_arch.items():
        by_comp: Dict[str, List[Work20c]] = defaultdict(list)
        for w in wlist:
            by_comp[w.composer].append(w)
        for c in by_comp:
            by_comp[c].sort(key=lambda x: (-x.priority, x.work_id))
        arch_out: List[Work20c] = []
        comps = sorted(by_comp.keys())
        cursors = {c: 0 for c in comps}
        while comps:
            nxt = []
            for c in comps:
                arch_out.append(by_comp[c][cursors[c]])
                cursors[c] += 1
                if cursors[c] < len(by_comp[c]):
                    nxt.append(c)
            comps = nxt
        ordered_by_arch[arch] = arch_out

    ordered: List[Work20c] = []
    archs = sorted(ordered_by_arch.keys())
    cursors = {a: 0 for a in archs}
    weights = {"e_manuscripta": 2, "rism_iiif": 3, "polona_pl": 2, "sbb_berlin": 1}
    while archs:
        nxt = []
        for a in archs:
            for _ in range(weights.get(a, 1)):
                if cursors[a] < len(ordered_by_arch[a]):
                    ordered.append(ordered_by_arch[a][cursors[a]])
                    cursors[a] += 1
            if cursors[a] < len(ordered_by_arch[a]):
                nxt.append(a)
        archs = nxt
    return ordered


# ---------------------------------------------------------------------------
# Main Harvester Orchestrator
# ---------------------------------------------------------------------------

def harvest_20c_modernist(
    target: int = 2500,
    out_dir: Path = DEFAULT_OUT_DIR,
    workers: int = 16,
    resume: bool = True,
    min_free_gb: float = 10.0,
    max_pages_per_work: int = 24,
    max_pages_priority_work: int = 36,
    sources_enabled: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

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
    print(f"[INIT] Loaded {len(eval_slugs)} eval exclusion slugs.", flush=True)

    if not resume and manifest_path.is_file():
        manifest_path.unlink()

    (
        seen_pages,
        seen_hashes,
        seen_other_work_ids,
        archive_counts,
        composer_counts,
        style_counts,
        license_counts,
        existing_count,
    ) = load_dedup_state(manifest_path)

    print(
        f"[INIT] Existing={existing_count} | dedup_pages={len(seen_pages)} "
        f"| dedup_hashes={len(seen_hashes)} | dedup_work_ids={len(seen_other_work_ids)}",
        flush=True,
    )
    if existing_count >= target:
        print(f"[DONE] Already reached target ({existing_count} >= {target}).", flush=True)
        return {"saved_total": existing_count, "stop_reason": "target_reached"}

    enabled = sources_enabled or {"rism_iiif", "e_manuscripta", "polona_pl", "sbb_berlin", "commons_wikimedia"}

    t_disc = time.perf_counter()
    all_works: List[Work20c] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futs = {}
        if "rism_iiif" in enabled:
            futs[ex.submit(discover_rism_20c_works, make_session(), eval_slugs, 3)] = "rism_iiif"
        if "e_manuscripta" in enabled:
            futs[ex.submit(discover_emanuscripta_20c_works, make_session(), eval_slugs, 250)] = "e_manuscripta"
        if "polona_pl" in enabled:
            futs[ex.submit(discover_polona_20c_works, make_session(), eval_slugs, 2000)] = "polona_pl"
        if "sbb_berlin" in enabled:
            futs[ex.submit(discover_sbb_20c_works, make_session(), eval_slugs, 35)] = "sbb_berlin"
        if "commons_wikimedia" in enabled:
            futs[ex.submit(discover_commons_20c_works, make_session(), eval_slugs, 40)] = "commons_wikimedia"

        for fut in concurrent.futures.as_completed(futs):
            src = futs[fut]
            try:
                ws = fut.result()
                all_works.extend(ws)
                print(f"[DISCOVER] {src:15s}: {len(ws):5d} 20c candidate works", flush=True)
            except Exception as e:
                print(f"[DISCOVER] {src:15s}: FAILED ({e})", flush=True)

    ordered_works = interleave_works(all_works)
    print(
        f"[DISCOVER] Total {len(ordered_works)} interleaved 20c works in {time.perf_counter() - t_disc:.1f}s",
        flush=True,
    )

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
    tls = threading.local()

    def get_tls_session() -> requests.Session:
        s = getattr(tls, "session", None)
        if s is None:
            s = make_session()
            tls.session = s
        return s

    def process_single_page(
        work: Work20c,
        lic_norm: str,
        cidx: int,
        img_urls: List[str],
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
        content: Optional[bytes] = None
        for u in img_urls:
            r = http_get(sess, u, timeout=30.0, retries=2)
            if r is not None:
                c_bytes = r.content
                r.close()
                if len(c_bytes) >= 4000:
                    content = c_bytes
                    break
        if content is None:
            with state_lock:
                rejected_reasons["http_fail"] += 1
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

        sha = hashlib.sha256(jpg_bytes).hexdigest()

        arch_dir = images_dir / work.archive
        arch_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{work.work_id}_c{cidx:04d}.jpg"
        final_path = arch_dir / fname
        tmp_path = arch_dir / f".{fname}.{threading.get_ident()}.tmp"

        with state_lock:
            if sha in seen_hashes:
                rejected_reasons["dup_sha256"] += 1
                return False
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
            seen_hashes.add(sha)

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
            "composer": work.composer,
            "composer_death_year": work.composer_death_year,
            "date": work.date,
            "instrumentation_style": work.instrumentation_style,
            "license": lic_norm,
            "source_url": work.source_url,
            "sha256": sha,
            "n_staves": n_staves,
            "n_bars": n_bars,
            "title": work.title,
            "manifest_url": work.manifest_url,
            "canvas_idx": cidx,
            "width": w,
            "height": h,
        }
        line = json.dumps(rec, ensure_ascii=False) + "\n"

        with state_lock:
            manifest_fh.write(line)
            manifest_fh.flush()
            saved_total += 1
            saved_session += 1
            bytes_written += len(jpg_bytes)
            archive_counts[work.archive] += 1
            composer_counts[work.composer] += 1
            style_counts[work.instrumentation_style] += 1
            license_counts[lic_norm] += 1
            if saved_total >= target:
                stop_reason = "target_reached"
                stop_event.set()
            if saved_session % 50 == 0:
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

    def process_work(work: Work20c) -> int:
        if stop_event.is_set():
            return 0
        # Skip if work_id already harvested in D:\tmp\hw-corpus-50k\
        base_id = work.work_id.replace("20c_", "_")
        if work.work_id in seen_other_work_ids or base_id in seen_other_work_ids:
            return 0

        sess = get_tls_session()
        cap = max_pages_priority_work if work.priority >= 4 else max_pages_per_work
        resolved = resolve_work_canvases(sess, work, max_pages=cap, eval_slugs=eval_slugs)
        if resolved is None:
            return 0
        upd_work, lic_norm, canvas_list = resolved
        if not canvas_list:
            return 0

        saved_here = 0
        consecutive_fails = 0
        for cidx, img_urls in canvas_list:
            if stop_event.is_set() or saved_here >= cap:
                break
            ok = process_single_page(upd_work, lic_norm, cidx, img_urls)
            if ok:
                saved_here += 1
                consecutive_fails = 0
            else:
                consecutive_fails += 1
                if saved_here == 0 and consecutive_fails >= 6:
                    break
        return saved_here

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            in_flight: Set[concurrent.futures.Future] = set()
            work_iter = iter(ordered_works)
            max_queued = workers * 3
            works_done = 0
            last_hb = time.perf_counter()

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
                    works_done += 1
                    try:
                        f.result()
                    except Exception:
                        pass

                now = time.perf_counter()
                if now - last_hb >= 30.0:
                    last_hb = now
                    with state_lock:
                        dt = max(1e-3, now - t_start)
                        print(
                            f"[HEARTBEAT] works={works_done}/{len(ordered_works)} | "
                            f"saved={saved_total}/{target} (+{saved_session}) | "
                            f"checked={checked_pages} | rate={saved_session/dt:.1f} p/s | "
                            f"arch={dict(archive_counts)}",
                            flush=True,
                        )

            for f in in_flight:
                f.cancel()
            concurrent.futures.wait(in_flight, timeout=15.0)
    finally:
        manifest_fh.close()

    elapsed = max(1e-3, time.perf_counter() - t_start)
    pass_rate = 100.0 * passed_pages / max(1, checked_pages)
    total_bytes = sum(p.stat().st_size for p in images_dir.rglob("*.jpg") if p.is_file())
    summary = {
        "saved_total": saved_total,
        "saved_session": saved_session,
        "target": target,
        "checked_pages": checked_pages,
        "passed_pages": passed_pages,
        "bar_sanity_pass_rate_pct": round(pass_rate, 2),
        "archive_counts": dict(sorted(archive_counts.items(), key=lambda kv: -kv[1])),
        "composer_counts": dict(sorted(composer_counts.items(), key=lambda kv: -kv[1])),
        "instrumentation_style_counts": dict(sorted(style_counts.items(), key=lambda kv: -kv[1])),
        "license_audit": dict(sorted(license_counts.items(), key=lambda kv: -kv[1])),
        "rejected_reasons": dict(sorted(rejected_reasons.items(), key=lambda kv: -kv[1])),
        "tdm_opted_out_hosts": sorted(_TDM_OPTED_OUT_HOSTS),
        "blocked_403_hosts": sorted(_BLOCKED_403_HOSTS),
        "gb_used_total": round(total_bytes / (1024.0 ** 3), 3),
        "free_gb_end": round(get_free_gb(out_dir), 2),
        "elapsed_sec": round(elapsed, 1),
        "stop_reason": stop_reason,
    }
    tmp_sum = out_dir / "summary.json.tmp"
    tmp_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_sum, out_dir / "summary.json")
    print(f"[SUMMARY] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Early-20th-Century Modernist & Late-Romantic (1900-1950) HW Manuscript Harvester (CPU-only)"
    )
    ap.add_argument("--target", type=int, default=2500, help="Target verified pages in out-dir")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    ap.add_argument("--workers", type=int, default=16, help="Concurrent CPU/network worker threads")
    ap.add_argument("--resume", action="store_true", help="Resume from existing manifest.jsonl")
    ap.add_argument("--min-free-gb", type=float, default=10.0, help="Disk free GB safety floor")
    ap.add_argument("--max-pages-per-work", type=int, default=48, help="Max verified pages per regular work")
    ap.add_argument("--max-pages-priority-work", type=int, default=64, help="Max verified pages per priority quartet/orchestral/sketch work")
    ap.add_argument(
        "--sources",
        type=str,
        default="rism_iiif,e_manuscripta,polona_pl,sbb_berlin",
        help="Comma-separated discovery sources",
    )
    args = ap.parse_args()

    enabled = {s.strip() for s in args.sources.split(",") if s.strip()}
    harvest_20c_modernist(
        target=args.target,
        out_dir=args.out_dir,
        workers=args.workers,
        resume=args.resume,
        min_free_gb=args.min_free_gb,
        max_pages_per_work=args.max_pages_per_work,
        max_pages_priority_work=args.max_pages_priority_work,
        sources_enabled=enabled,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

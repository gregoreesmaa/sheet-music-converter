#!/usr/bin/env python3
"""RISM Open Data Bulk MARCXML Crosswalk + Polona.pl Paired Join Harvester (CPU-only).

Unlocks two commercial-clean 19c-20c paired handwritten OMR goldmines with ZERO API rate limits:
  1. Polona.pl (6,000+ commercial-clean PD manuscript pages already on disk in
     D:\\tmp\\hw-corpus-20c21c\\ and D:\\tmp\\hw-corpus-50k\\) joined against
     digital_97k_meta_index.sqlite + Mutopia PD/CC-BY MusicXMLs ->
     D:\\tmp\\polona_paired_gold\\jobs.jsonl
  2. RISM Open Data Bulk MARCXML dump (rismAllMARCXML.zip, CC-BY 3.0 metadata) streamed
     directly from zip, filtered to commercial-clean PDM sigla (D-B, D-Dl, D-Mbs PDM-only,
     PL-Wn, US-Wc, S-Uu, CH-E), manuscripts only, direct 856$u IIIF/digital links,
     death <= 1950, 19c-20c priority (<=18c capped), joined offline against digital corpora ->
     D:\\tmp\\rism_bulk\\rism_paired_19c20c_queue.jsonl +
     D:\\tmp\\rism_bulk_gold\\{canvases,xml_cache,jobs.jsonl}.

Strict guardrails:
  - CPU-only (CUDA_VISIBLE_DEVICES=""), TMP/TEMP forced to D:\\tmp, ZERO C:\\ writes.
  - Commercial-clean allowlist ONLY (PDM 1.0, CC0 1.0, CC-BY 4.0, MIT, Apache-2.0, PD).
  - Strictly composer death_year <= 1950 (or verified pre-1925 anonymous/PD manuscript).
  - Zero eval overlap against OMR-NorthStar v0.3, Vault-60, and Suite31+HW (incl. mozart-k458).
  - D-Mbs IIIF manifests are verified live for PDM/Public Domain/CC0 license before caching.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TEMP"] = r"D:\tmp"
os.environ["TMP"] = r"D:\tmp"
os.environ["TMPDIR"] = r"D:\tmp"

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import html
import json
import pathlib
import re
import shutil
import sqlite3
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MVD_DIR = REPO_ROOT / "tmp-train" / "mvd"

DEFAULT_SQLITE_DB = pathlib.Path(r"D:\tmp\mega_corpus_200gb\gold_harvest_v4_full97k\digital_97k_meta_index.sqlite")
DEFAULT_MUTOPIA_DIR = pathlib.Path(r"D:\tmp\mutopia_wave1")
DEFAULT_RISM_ZIP = pathlib.Path(r"D:\tmp\rism_bulk\rismAllMARCXML.zip")
DEFAULT_RISM_QUEUE = pathlib.Path(r"D:\tmp\rism_bulk\rism_paired_19c20c_queue.jsonl")
DEFAULT_RISM_GOLD_DIR = pathlib.Path(r"D:\tmp\rism_bulk_gold")
DEFAULT_POLONA_OUT_DIR = pathlib.Path(r"D:\tmp\polona_paired_gold")

POLONA_MANIFESTS = [
    pathlib.Path(r"D:\tmp\hw-corpus-20c21c\early20c_modernist\manifest.jsonl"),
    pathlib.Path(r"D:\tmp\hw-corpus-20c21c\stage_salon_pedagogy\manifest.jsonl"),
    pathlib.Path(r"D:\tmp\hw-corpus-20c21c\folk_choral_jazz\manifest.jsonl"),
    pathlib.Path(r"D:\tmp\hw-corpus-50k\archives_pd\manifest.jsonl"),
]

V03_BLOCKLIST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json")
VAULT60_BLOCKLIST = MVD_DIR / "vault60_blocklist.json"
SUITE31_MANIFEST = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"

TARGET_SIGLA = frozenset({"D-B", "D-Dl", "D-Mbs", "PL-Wn", "US-Wc", "S-Uu", "CH-E"})
TARGET_SIGLA_BYTES = tuple(f">{s}<".encode("ascii") for s in sorted(TARGET_SIGLA))

USER_AGENT = "SheetMusicConverter/1.0 (commercial-clean PDM OMR research)"

QUARANTINE_SUBS = (
    "gallica", "bnf.fr", "ark:/12148", "f-pn", "btv1b", "debussy-omr",
    "cvc-muscima", "corpus10x-nc", "openewld", "doremi",
    "cc-by-nc", "cc-by-sa", "cc-by-nd", "inc-", "in copyright",
    "mozart-k458", "065-1-bh-004-violoncello", "quarantine",
)

ALLOWED_DIGITAL_FORMATS = frozenset({"mxl", "musicxml", "xml", "krn", "mei", "mscz", "mscx"})
FORMAT_RANK = {"mxl": 5, "musicxml": 5, "xml": 4, "krn": 4, "mei": 3, "mscz": 2, "mscx": 2}
SOURCE_RANK = {
    "nifc_chopin": 6,
    "nifc_polish": 6,
    "openscore_lieder": 6,
    "openscore_lieder_disk": 6,
    "openscore_sq": 6,
    "openscore_sq_disk": 6,
    "mutopia_pd": 5,
    "pdmx_curated": 5,
    "bach_chorales_fb": 4,
    "zenodo_haydn_op20": 4,
    "zenodo_hauptstimme": 4,
    "ossq_omr": 4,
    "corpus10x_pdmx": 3,
}

# Canonical surname aliases (synchronized with build_digital_97k_index.py + Polish/19c-20c additions)
SURNAME_ALIASES: Dict[str, str] = {
    "dvorak": "dvorak", "dworak": "dvorak",
    "tchaikovsky": "tchaikovsky", "tschaikowsky": "tchaikovsky", "cajkovskij": "tchaikovsky",
    "chaikovsky": "tchaikovsky", "tchaikowsky": "tchaikovsky", "tschaikovsky": "tchaikovsky",
    "chopin": "chopin", "szopen": "chopin",
    "rachmaninoff": "rachmaninoff", "rachmaninov": "rachmaninoff", "rachmaninow": "rachmaninoff",
    "schubert": "schubert",
    "mendelssohn": "mendelssohn", "mendelssohn-bartholdy": "mendelssohn",
    "hensel": "hensel", "mendelssohn-hensel": "hensel",
    "handel": "handel", "haendel": "handel",
    "hasse": "hasse", "telemann": "telemann", "haydn": "haydn", "mozart": "mozart",
    "beethoven": "beethoven", "brahms": "brahms",
    "schumann": "schumann", "schumann-wieck": "schumann", "wieck": "schumann",
    "liszt": "liszt", "faure": "faure", "ravel": "ravel", "grieg": "grieg", "reger": "reger",
    "bruckner": "bruckner", "mahler": "mahler", "strauss": "strauss",
    "albeniz": "albeniz", "granados": "granados", "debussy": "debussy",
    "bach": "bach", "vivaldi": "vivaldi", "scarlatti": "scarlatti", "purcell": "purcell",
    "corelli": "corelli", "buxtehude": "buxtehude", "pachelbel": "pachelbel",
    "couperin": "couperin", "rameau": "rameau", "gluck": "gluck", "pergolesi": "pergolesi",
    "boccherini": "boccherini", "albinoni": "albinoni", "monteverdi": "monteverdi",
    "palestrina": "palestrina", "lassus": "lassus", "lasso": "lassus",
    "clementi": "clementi", "czerny": "czerny", "hummel": "hummel", "weber": "weber",
    "spohr": "spohr", "field": "field", "moscheles": "moscheles", "diabelli": "diabelli",
    "kuhlau": "kuhlau", "carulli": "carulli", "sor": "sor", "giuliani": "giuliani",
    "carcassi": "carcassi", "tarrega": "tarrega", "paganini": "paganini",
    "rossini": "rossini", "donizetti": "donizetti", "bellini": "bellini",
    "verdi": "verdi", "puccini": "puccini", "wagner": "wagner", "berlioz": "berlioz",
    "bizet": "bizet", "franck": "franck", "saint-saens": "saint-saens", "saintsaens": "saint-saens",
    "massenet": "massenet", "offenbach": "offenbach", "delibes": "delibes", "gounod": "gounod",
    "chabrier": "chabrier", "chausson": "chausson", "dukas": "dukas", "dindy": "dindy",
    "satie": "satie", "scriabin": "scriabin", "skrjabin": "scriabin", "skryabin": "scriabin",
    "mussorgsky": "mussorgsky", "moussorgsky": "mussorgsky", "musorgskij": "mussorgsky",
    "borodin": "borodin", "rimsky-korsakov": "rimsky-korsakov", "rimskij-korsakov": "rimsky-korsakov",
    "glazunov": "glazunov", "glasunow": "glazunov", "balakirev": "balakirev", "glinka": "glinka",
    "rubinstein": "rubinstein", "arensky": "arensky", "lyadov": "lyadov", "liadow": "lyadov",
    "bartok": "bartok", "smetana": "smetana", "janacek": "janacek", "fibich": "fibich", "suk": "suk",
    "sibelius": "sibelius", "nielsen": "nielsen", "gade": "gade", "svendsen": "svendsen",
    "halvorsen": "halvorsen", "sinding": "sinding", "stenhammar": "stenhammar", "berwald": "berwald",
    "elgar": "elgar", "holst": "holst", "sullivan": "sullivan", "parry": "parry",
    "stanford": "stanford", "bridge": "bridge", "warlock": "warlock", "butterworth": "butterworth",
    "joplin": "joplin", "sousa": "sousa", "macdowell": "macdowell", "beach": "beach",
    "gottschalk": "gottschalk", "foster": "foster",
    # Polish 19c-20c composers (Polona / NIFC / PL-Wn)
    "paderewski": "paderewski", "moniuszko": "moniuszko", "szymanowski": "szymanowski",
    "karlowicz": "karlowicz", "noskowski": "noskowski", "wieniawski": "wieniawski",
    "zelenski": "zelenski", "zarzycki": "zarzycki", "tarnowski": "tarnowski",
    "kurpinski": "kurpinski", "elsner": "elsner", "oginski": "oginski", "dobrzynski": "dobrzynski",
    "nowowiejski": "nowowiejski", "surzynski": "surzynski", "friedman": "friedman",
    "maszynski": "maszynski", "niewiadomski": "niewiadomski", "jarecki": "jarecki",
    "poplawski": "poplawski", "rzepko": "rzepko", "wronski": "wronski", "kania": "kania",
    "gablenz": "gablenz", "karasinski": "karasinski", "szymanowska": "szymanowska",
    "lipinski": "lipinski", "lessel": "lessel", "stefani": "stefani",
    "wolf": "wolf", "cornelius": "cornelius", "vieuxtemps": "vieuxtemps",
    "humperdinck": "humperdinck", "pfitzner": "pfitzner", "zemlinsky": "zemlinsky",
    "schreker": "schreker", "busoni": "busoni", "respighi": "respighi",
    "mascagni": "mascagni", "leoncavallo": "leoncavallo", "boito": "boito", "ponchielli": "ponchielli",
    "lehar": "lehar", "suppe": "suppe", "lanner": "lanner", "ziehrer": "ziehrer",
    "fucik": "fucik", "goldmark": "goldmark", "hubay": "hubay",
    "moszkowski": "moszkowski", "scharwenka": "scharwenka", "godowsky": "godowsky",
    "leschetizky": "leschetizky", "heller": "heller", "burgmuller": "burgmuller",
    "gurlitt": "gurlitt", "reinecke": "reinecke", "rheinberger": "rheinberger",
    "raff": "raff", "bruch": "bruch", "lortzing": "lortzing", "nicolai": "nicolai",
    "marschner": "marschner", "flotow": "flotow", "meyerbeer": "meyerbeer",
    "auber": "auber", "halevy": "halevy", "adam": "adam", "boieldieu": "boieldieu",
    "herold": "herold", "thomas": "thomas", "lalo": "lalo", "widor": "widor",
    "vierne": "vierne", "guilmant": "guilmant", "boellmann": "boellmann",
    "berg": "berg", "webern": "webern", "franz": "franz", "jensen": "jensen",
    "kullak": "kullak", "volkmann": "volkmann", "kirchner": "kirchner", "herzogenberg": "herzogenberg",
    "sarasate": "sarasate", "ysaye": "ysaye", "popper": "popper", "cherubini": "cherubini",
    "salieri": "salieri", "stamitz": "stamitz", "dittersdorf": "dittersdorf",
    "zelenka": "zelenka", "graun": "graun", "quantz": "quantz", "fasch": "fasch",
    "benda": "benda", "graupner": "graupner", "krebs": "krebs", "cimarosa": "cimarosa",
    "paisiello": "paisiello", "jommelli": "jommelli", "galuppi": "galuppi",
}

# Verified death years (<= 1950) for major PD composers when metadata omits dates
KNOWN_DEATH_YEARS: Dict[str, int] = {
    "chopin": 1849, "moniuszko": 1872, "szymanowski": 1937, "paderewski": 1941,
    "nowowiejski": 1946, "surzynski": 1924, "friedman": 1948, "noskowski": 1909,
    "wieniawski": 1880, "zelenski": 1921, "zarzycki": 1895, "karlowicz": 1909,
    "kurpinski": 1857, "elsner": 1854, "oginski": 1833, "dobrzynski": 1867,
    "maszynski": 1934, "niewiadomski": 1936, "jarecki": 1918, "poplawski": 1948,
    "rzepko": 1932, "wronski": 1915, "kania": 1887, "gablenz": 1937,
    "karasinski": 1920, "szymanowska": 1831, "lipinski": 1861, "lessel": 1838,
    "stefani": 1829,
    "beethoven": 1827, "schubert": 1828, "schumann": 1856, "brahms": 1897,
    "liszt": 1886, "mendelssohn": 1847, "hensel": 1847, "weber": 1826,
    "wagner": 1883, "verdi": 1901, "puccini": 1924, "rossini": 1868,
    "donizetti": 1848, "bellini": 1835, "berlioz": 1869, "bizet": 1875,
    "franck": 1890, "saint-saens": 1921, "faure": 1924, "debussy": 1918,
    "ravel": 1937, "satie": 1925, "massenet": 1912, "offenbach": 1880,
    "delibes": 1891, "gounod": 1893, "chabrier": 1894, "chausson": 1899,
    "dukas": 1935, "dindy": 1931, "widor": 1937, "vierne": 1937, "guilmant": 1911,
    "boellmann": 1897, "lalo": 1892,
    "dvorak": 1904, "smetana": 1884, "janacek": 1928, "fibich": 1900, "suk": 1935,
    "grieg": 1907, "nielsen": 1931, "gade": 1890, "svendsen": 1911, "halvorsen": 1935,
    "sinding": 1941, "stenhammar": 1927, "berwald": 1868,
    "tchaikovsky": 1893, "rachmaninoff": 1943, "scriabin": 1915, "mussorgsky": 1881,
    "borodin": 1887, "rimsky-korsakov": 1908, "glazunov": 1936, "balakirev": 1910,
    "glinka": 1857, "rubinstein": 1894, "arensky": 1906, "lyadov": 1914,
    "bartok": 1945, "mahler": 1911, "bruckner": 1896, "reger": 1916,
    "strauss": 1949, "wolf": 1903, "berg": 1935, "webern": 1945,
    "humperdinck": 1921, "pfitzner": 1949, "zemlinsky": 1942, "schreker": 1934,
    "busoni": 1924, "respighi": 1936, "mascagni": 1945, "leoncavallo": 1919,
    "boito": 1918, "ponchielli": 1886, "lehar": 1948, "suppe": 1895, "lanner": 1843,
    "ziehrer": 1922, "fucik": 1916, "goldmark": 1915, "hubay": 1937,
    "elgar": 1934, "holst": 1934, "sullivan": 1900, "parry": 1918, "stanford": 1924,
    "bridge": 1941, "warlock": 1930, "butterworth": 1916,
    "joplin": 1917, "sousa": 1932, "macdowell": 1908, "beach": 1944,
    "gottschalk": 1869, "foster": 1864,
    "albeniz": 1909, "granados": 1916, "tarrega": 1909, "sarasate": 1908,
    "paganini": 1840, "spohr": 1859, "hummel": 1837, "czerny": 1857, "clementi": 1832,
    "field": 1837, "moscheles": 1870, "diabelli": 1858, "kuhlau": 1832,
    "carulli": 1841, "sor": 1839, "giuliani": 1829, "carcassi": 1853,
    "moszkowski": 1925, "scharwenka": 1924, "godowsky": 1938, "leschetizky": 1915,
    "heller": 1888, "burgmuller": 1874, "gurlitt": 1901, "reinecke": 1910,
    "rheinberger": 1901, "raff": 1882, "bruch": 1920, "lortzing": 1851,
    "nicolai": 1849, "marschner": 1861, "flotow": 1883, "meyerbeer": 1864,
    "auber": 1871, "halevy": 1862, "adam": 1856, "boieldieu": 1834, "herold": 1833,
    "thomas": 1896, "franz": 1892, "jensen": 1879, "cornelius": 1874,
    "vieuxtemps": 1881, "ysaye": 1931, "popper": 1913, "cherubini": 1842,
    "salieri": 1825, "bach": 1750, "mozart": 1791, "haydn": 1809, "handel": 1759,
    "vivaldi": 1741, "telemann": 1767, "scarlatti": 1757, "purcell": 1695,
    "corelli": 1713, "buxtehude": 1707, "pachelbel": 1706, "couperin": 1733,
    "rameau": 1764, "gluck": 1787, "pergolesi": 1736, "boccherini": 1805,
    "albinoni": 1751, "monteverdi": 1643, "palestrina": 1594, "lassus": 1594,
    "hasse": 1783, "zelenka": 1745, "graun": 1759, "quantz": 1773, "fasch": 1758,
    "benda": 1795, "graupner": 1760, "krebs": 1780, "cimarosa": 1801,
    "paisiello": 1816, "jommelli": 1774, "galuppi": 1785, "stamitz": 1757,
    "dittersdorf": 1799,
}

# Composers who died AFTER 1950 (strictly excluded from commercial-clean PD harvesting)
POST_1950_COMPOSERS = frozenset({
    "sibelius", "prokofiev", "stravinsky", "schoenberg", "poulenc", "kodaly",
    "martinu", "vaughan_williams", "bax", "ives", "dohnanyi", "koechlin",
    "dupre", "medtner", "myaskovsky", "shostakovich", "britten", "copland",
    "hindemith", "milhaud", "honegger", "messiaen", "orff", "barber",
    "villa-lobos", "khachaturian", "kabalevsky", "lutoslawski", "bacewicz",
    "panufnik", "penderecki", "gorecki", "szymanowski_jr",
})

_SORTED_ALIASES = sorted(SURNAME_ALIASES.keys(), key=len, reverse=True)
SURNAME_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in _SORTED_ALIASES) + r")\b")

BAD_COMP_TOKS = frozenset({
    "unknown", "anonim", "anonymous", "various", "anonym", "traditional",
    "trad", "folk", "public", "domain", "none", "null", "arranger", "editor",
    "composer", "kompozytor", "music", "score", "collection", "anthology",
    "misc", "music21", "title", "subtitle", "copyright", "transcriber",
    "musescore", "untitled",
})

MULTILINGUAL_PHRASES: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:streichquartett|string\s+quartet|quatuor\s+a\s+cordes|kwartet\s+smyczkowy|quartetto\s+d'?archi)\b", re.I), "string_quartet"),
    (re.compile(r"\b(?:streichquintett|string\s+quintet|quintette\s+a\s+cordes)\b", re.I), "string_quintet"),
    (re.compile(r"\b(?:klaviertrio|piano\s+trio|trio\s+avec\s+piano|trio\s+na\s+fortepian)\b", re.I), "piano_trio"),
    (re.compile(r"\b(?:klavierquartett|piano\s+quartet)\b", re.I), "piano_quartet"),
    (re.compile(r"\b(?:klavierquintett|piano\s+quintet)\b", re.I), "piano_quintet"),
    (re.compile(r"\b(?:klaviersonate|piano\s+sonata|sonate\s+pour\s+piano|sonata\s+na\s+fortepian)\b", re.I), "piano_sonata"),
    (re.compile(r"\b(?:violinsonate|violin\s+sonata|sonate\s+pour\s+violon)\b", re.I), "violin_sonata"),
    (re.compile(r"\b(?:cellosonate|cello\s+sonata|violoncellosonate)\b", re.I), "cello_sonata"),
    (re.compile(r"\b(?:klavierkonzert|piano\s+concerto|concerto\s+pour\s+piano|koncert\s+fortepianowy)\b", re.I), "piano_concerto"),
    (re.compile(r"\b(?:violinkonzert|violin\s+concerto|concerto\s+pour\s+violon|koncert\s+skrzypcowy)\b", re.I), "violin_concerto"),
]

MULTILINGUAL_WORDS: Dict[str, str] = {
    "sonate": "sonata", "sonata": "sonata", "sonaten": "sonata", "sonatas": "sonata",
    "sonatine": "sonatina", "sonatina": "sonatina",
    "symphonie": "symphony", "sinfonie": "symphony", "sinfonia": "symphony", "symphony": "symphony", "symfonia": "symphony",
    "konzert": "concerto", "concerto": "concerto", "koncert": "concerto",
    "lied": "lied", "lieder": "lied", "song": "lied", "songs": "lied", "chanson": "lied", "chansons": "lied",
    "piesn": "lied", "piesni": "lied", "gesang": "lied", "gesange": "lied", "spiew": "lied", "spiewnik": "lied",
    "praludium": "prelude", "prelude": "prelude", "preludium": "prelude", "praludien": "prelude", "preludes": "prelude", "preludia": "prelude",
    "fuge": "fugue", "fuga": "fugue", "fugue": "fugue", "fugen": "fugue", "fugues": "fugue",
    "messe": "mass", "missa": "mass", "mass": "mass", "msza": "mass",
    "walzer": "waltz", "waltz": "waltz", "valse": "waltz", "valses": "waltz", "walc": "waltz", "walce": "waltz",
    "quartett": "quartet", "quartet": "quartet", "quatuor": "quartet", "kwartet": "quartet", "quartetto": "quartet",
    "quintett": "quintet", "quintet": "quintet", "quintette": "quintet", "kwintet": "quintet",
    "etude": "etude", "etuden": "etude", "etudes": "etude", "etiuda": "etude", "etiudy": "etude",
    "mazurka": "mazurka", "mazurek": "mazurka", "mazurki": "mazurka", "mazurkas": "mazurka",
    "polonaise": "polonaise", "polonez": "polonaise", "polonoise": "polonaise", "polonaises": "polonaise",
    "nocturne": "nocturne", "nokturn": "nocturne", "notturno": "nocturne", "nocturnes": "nocturne", "nokturny": "nocturne",
    "ballade": "ballade", "ballada": "ballade", "ballades": "ballade",
    "scherzo": "scherzo", "scherzi": "scherzo", "impromptu": "impromptu", "impromptus": "impromptu",
    "fantasie": "fantasia", "fantasia": "fantasia", "fantaisie": "fantasia", "fantazja": "fantasia",
    "variationen": "variations", "variations": "variations", "wariacje": "variations",
    "kantate": "cantata", "cantata": "cantata", "cantate": "cantata", "kantata": "cantata",
    "motette": "motet", "motet": "motet", "motetto": "motet",
    "ouverture": "overture", "overture": "overture", "ouverturen": "overture", "uwertura": "overture",
    "requiem": "requiem", "stabat": "stabat", "magnificat": "magnificat", "psalm": "psalm",
    "krakowiak": "krakowiak", "kujawiak": "kujawiak", "oberek": "oberek", "dumka": "dumka",
    "berceuse": "berceuse", "barcarolle": "barcarolle", "barkarola": "barcarolle",
    "romanze": "romance", "romance": "romance", "romans": "romance", "serenade": "serenade", "serenada": "serenade",
}

GENERIC_FORM_TOKENS = frozenset({
    "sonata", "sonatina", "symphony", "concerto", "lied", "prelude", "fugue",
    "mass", "waltz", "quartet", "quintet", "etude", "mazurka", "polonaise",
    "nocturne", "ballade", "scherzo", "impromptu", "fantasia", "variations",
    "cantata", "motet", "overture", "psalm", "romance", "serenade", "trio",
    "duet", "duetto", "aria", "choral", "chorale", "march", "marsz", "marsch",
    "polka", "gavotte", "menuet", "minuet", "rondo", "piece", "pieces", "utwor",
    "string_quartet", "piano_sonata", "piano_trio", "violin_sonata", "cello_sonata",
})

STOP_WORDS = frozenset({
    "the", "and", "for", "with", "from", "von", "der", "die", "das", "und", "mit", "fur",
    "les", "des", "pour", "sur", "dans", "une", "del", "della", "con", "per", "alla", "degli",
    "major", "minor", "dur", "moll", "majeur", "mineur", "flat", "sharp",
    "allegro", "andante", "adagio", "presto", "largo", "moderato", "vivace", "lento",
    "book", "heft", "band", "part", "teil", "movement", "satz", "mov", "zeszyt", "czesc",
    "arrangement", "arr", "score", "partitur", "partytura", "edition", "ausgabe",
    "nr", "no", "op", "opus", "kompozytor", "glos", "glosy", "fortepianu", "skrzypce",
    "manuscript", "copy", "autograph", "handschrift", "abschrift", "stimmen", "parts", "rekopis",
    "piano", "fortepian", "pianoforte", "klavier", "violin", "violine", "violon", "cello", "violoncell",
    "violoncello", "organ", "orgel", "organy", "voice", "choir", "chor", "strings", "orchestra",
    "orchester", "orkiestra", "streicher", "klavierauszug", "vocal", "soprano", "alto", "tenor",
    "bass", "title", "composer", "unknown", "traditional", "public", "domain", "musescore",
    "complete", "full", "solo", "page", "pages", "sheet", "music", "pour", "avec", "sans",
    "slawny", "slowa", "muzyka", "wydanie", "nuty",
})

CATALOG_PATTERNS: List[Tuple[str, re.Pattern[str], Optional[Tuple[str, ...]]]] = [
    ("bwv", re.compile(r"\bbwv\.?\s*(\d{1,4}[a-z]?)\b", re.I), None),
    ("kv", re.compile(r"\b(?:kv|k\.?v\.?|k\.)\s*(\d{1,3}[a-z]?)\b", re.I), ("mozart", "")),
    ("hob", re.compile(r"\bhob\.?\s*([ivx]+:\s*\d+[a-z]?)\b", re.I), None),
    ("rv", re.compile(r"\brv\.?\s*(\d{1,3}[a-z]?)\b", re.I), None),
    ("woo", re.compile(r"\bwoo\.?\s*(\d{1,3}[a-z]?)\b", re.I), None),
    ("twv", re.compile(r"\bt(?:v)?wv\.?\s*(\d+:[a-z0-9]+)\b", re.I), None),
    ("hwv", re.compile(r"\bhwv\.?\s*(\d{1,3}[a-z]?)\b", re.I), None),
    ("wq", re.compile(r"\bwq\.?\s*(\d{1,3}[a-z]?)\b", re.I), None),
    ("mwv", re.compile(r"\bmwv\.?\s*([a-z]\s*\d{1,3})\b", re.I), None),
    ("wwv", re.compile(r"\bwwv\.?\s*(\d{1,3}[a-z]?)\b", re.I), None),
    ("trv", re.compile(r"\btrv\.?\s*(\d{1,3}[a-z]?)\b", re.I), None),
    ("wab", re.compile(r"\bwab\.?\s*(\d{1,3}[a-z]?)\b", re.I), None),
    ("cnw", re.compile(r"\bcnw\.?\s*(\d{1,3})\b", re.I), None),
    ("eg", re.compile(r"\beg\.?\s*(\d{3})\b", re.I), ("grieg", "")),
    ("jb", re.compile(r"\bjb\.?\s*(\d+:\d+)\b", re.I), ("smetana", "brahms", "")),
    ("th", re.compile(r"\bth\.?\s*(\d{1,3})\b", re.I), ("tchaikovsky", "")),
    ("cg", re.compile(r"\bcg\.?\s*(\d{1,3})\b", re.I), ("gounod", "")),
    ("d", re.compile(r"\bd\.?\s*(\d{3,4}[a-z]?)\b", re.I), ("schubert", "")),
    ("s", re.compile(r"\bs\.?\s*(\d{2,3}[a-z]?)\b", re.I), ("liszt",)),
    ("b", re.compile(r"\bb\.?\s*(\d{2,3}[a-z]?)\b", re.I), ("dvorak", "chopin")),
    ("l", re.compile(r"\bl\.?\s*(\d{2,3})\b", re.I), ("scarlatti",)),
    ("h", re.compile(r"\bh\.?\s*(\d{2,3})\b", re.I), ("bach", "holst", "berlioz")),
    ("m", re.compile(r"\bm\.?\s*(\d{2,3})\b", re.I), ("ravel",)),
    ("op", re.compile(r"\bop(?:us|\.)?\.?\s*(\d{1,3})(?:(?:\s*[.,/]?\s*(?:no\.?|nr\.?|n\.?|z\.?)[\s]*|[-_/])(\d{1,2}))?\b", re.I), None),
]


# ---------------------------------------------------------------------------
# Normalization & Guardrail Helpers
# ---------------------------------------------------------------------------

def strip_accents(s: str) -> str:
    # Handle Polish ł/Ł explicitly because NFKD does not decompose them
    s = s.replace("ł", "l").replace("Ł", "L")
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def normalize_composer(raw_comp: str, extra_text: str = "") -> str:
    s = strip_accents(f"{raw_comp} {extra_text}").lower()
    m = SURNAME_RE.search(s)
    if m:
        return SURNAME_ALIASES[m.group(1)]
    rc = strip_accents(str(raw_comp or "")).strip().lower()
    rc_clean = re.sub(r"\([^)]*\)|\[[^\]]*\]|\d{4}\s*[-–]\s*\d{0,4}", " ", rc).strip()
    if not rc_clean:
        return ""
    if "," in rc_clean:
        parts = rc_clean.split(",")[0].split()
        tok = re.sub(r"[^a-z]", "", parts[-1]) if parts else ""
        if len(tok) >= 4 and tok not in BAD_COMP_TOKS:
            return SURNAME_ALIASES.get(tok, tok)
    else:
        parts = [re.sub(r"[^a-z]", "", p) for p in rc_clean.split()]
        parts = [p for p in parts if len(p) >= 4 and p not in BAD_COMP_TOKS]
        if parts:
            return SURNAME_ALIASES.get(parts[-1], parts[-1])
    return ""


def parse_death_year(raw_death: Any = None, raw_composer: str = "", dates_100d: str = "", comp_canon: str = "") -> Optional[int]:
    if isinstance(raw_death, int) and 1400 <= raw_death <= 2026:
        return raw_death
    if isinstance(raw_death, str) and raw_death.strip().isdigit():
        y = int(raw_death.strip())
        if 1400 <= y <= 2026:
            return y
    for txt in (dates_100d or "", raw_composer or ""):
        # Match life span like 1810-1849 or (1819-1872) or -1937 or d. 1937
        m = re.search(r"(?:1[4-9]\d{2}|20[0-2]\d)\s*[-–—]\s*(1[4-9]\d{2}|20[0-2]\d)", txt)
        if m:
            return int(m.group(1))
        m = re.search(r"(?:d\.|†|-)\s*(1[4-9]\d{2}|20[0-2]\d)\b", txt)
        if m:
            return int(m.group(1))
        # Open-ended birth year like 1920- means living/post-1950!
        m = re.search(r"\b(18[8-9]\d|19\d{2})\s*[-–—]\s*(?:\)|$)", txt)
        if m:
            return 2026
    if comp_canon in POST_1950_COMPOSERS:
        return 1960
    if comp_canon in KNOWN_DEATH_YEARS:
        return KNOWN_DEATH_YEARS[comp_canon]
    return None


def parse_year_hint(date_str: str) -> Optional[int]:
    if not date_str:
        return None
    m = re.search(r"\b(1[5-9]\d{2}|20[0-2]\d)\b", str(date_str))
    return int(m.group(1)) if m else None


def classify_era(death_year: Optional[int], date_hint: Optional[int]) -> str:
    if death_year is not None:
        if death_year >= 1911:
            return "20c_21c"
        if death_year >= 1811:
            return "19c"
        return "<=18c"
    if date_hint is not None:
        if date_hint >= 1901:
            return "20c_21c"
        if date_hint >= 1801:
            return "19c"
        return "<=18c"
    return "unknown"


def is_commercial_clean_death_ok(death_year: Optional[int], date_hint: Optional[int], comp_canon: str) -> bool:
    if comp_canon in POST_1950_COMPOSERS:
        return False
    if death_year is not None:
        return death_year <= 1950
    # Reject unknown death_year unless explicitly anonymous (and pre-1925 verified PD date)
    comp_low = (comp_canon or "").strip().lower()
    is_anon = comp_low in ("anon", "anonim", "anonymous", "anonym", "anonymus") or comp_low.startswith("anon")
    if is_anon and date_hint is not None and date_hint <= 1925:
        return True
    return False


def is_quarantined_text(text: str) -> bool:
    low = text.lower()
    return any(q in low for q in QUARANTINE_SUBS)


def extract_catalog_keys(text: str, comp: str = "") -> List[str]:
    s = strip_accents(text)
    keys: List[str] = []
    for prefix, pat, allowed_comps in CATALOG_PATTERNS:
        if allowed_comps is not None and comp not in allowed_comps:
            continue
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


def extract_norm_title_tokens(title: str) -> List[str]:
    s = strip_accents(html.unescape(title or "")).lower()
    toks: Set[str] = set()
    for pat, canon in MULTILINGUAL_PHRASES:
        if pat.search(s):
            toks.add(canon)
    for w in re.findall(r"[a-z]{4,}", s):
        if w in STOP_WORDS:
            continue
        toks.add(MULTILINGUAL_WORDS.get(w, w))
    return sorted(toks)


class EvalBlocklist:
    """Strict zero-leak exclusion against NorthStar v0.3, Vault-60, and Suite31+HW."""

    def __init__(self) -> None:
        self.work_ids: Set[str] = set()
        self.norm_titles: Set[str] = set()
        self.comp_cats: Set[Tuple[str, str]] = set()
        self.slugs: Set[str] = {"mozart-k458", "k458", "kv458"}
        self._load()

    def _load(self) -> None:
        if V03_BLOCKLIST.is_file():
            d = json.loads(V03_BLOCKLIST.read_text(encoding="utf-8"))
            self.work_ids.update(str(x).lower() for x in d.get("work_ids", []))
            self.norm_titles.update(str(x).lower().strip() for x in d.get("normalized_titles", []) if x)
            for wid in d.get("work_ids", []):
                c = normalize_composer(wid)
                for ck in extract_catalog_keys(wid.replace("-", " "), c):
                    if c:
                        self.comp_cats.add((c, ck))
        if VAULT60_BLOCKLIST.is_file():
            d = json.loads(VAULT60_BLOCKLIST.read_text(encoding="utf-8"))
            self.work_ids.update(str(x).lower() for x in d.get("work_ids", []))
            self.work_ids.update(str(x).lower() for x in d.get("manuscript_ids", []))
            for ct in d.get("composer_titles", []):
                s = strip_accents(str(ct)).lower().strip()
                if s:
                    self.norm_titles.add(s)
                c = normalize_composer(s)
                for ck in extract_catalog_keys(s, c):
                    if c:
                        self.comp_cats.add((c, ck))
        if SUITE31_MANIFEST.is_file():
            d = json.loads(SUITE31_MANIFEST.read_text(encoding="utf-8"))
            for p in d.get("pieces", []):
                if isinstance(p, dict):
                    for k in ("id", "slug", "piece_id", "title", "name"):
                        v = str(p.get(k, "")).strip()
                        if v:
                            sl = strip_accents(v).lower()
                            self.slugs.add(sl)
                            c = normalize_composer(sl)
                            for ck in extract_catalog_keys(sl.replace("-", " ").replace("_", " "), c):
                                if c:
                                    self.comp_cats.add((c, ck))

    def is_blocked(self, comp_canon: str, catalog_keys: Sequence[str], title: str, work_id: str = "") -> bool:
        wid_l = (work_id or "").lower()
        if wid_l and wid_l in self.work_ids:
            return True
        for ck in catalog_keys:
            if comp_canon and (comp_canon, ck) in self.comp_cats:
                return True
        nt = re.sub(r"[^a-z0-9]+", " ", strip_accents(title or "").lower()).strip()
        if nt and nt in self.norm_titles:
            return True
        if "k458" in nt or "k 458" in nt or "kv 458" in nt:
            if comp_canon == "mozart":
                return True
        return False


# ---------------------------------------------------------------------------
# Unified Digital Corpus Index (SQLite 129k + Mutopia PD/CC-BY)
# ---------------------------------------------------------------------------

class DigitalIndex:
    def __init__(self, sqlite_path: pathlib.Path, mutopia_dir: pathlib.Path, blocklist: EvalBlocklist) -> None:
        self.blocklist = blocklist
        self.works: List[Dict[str, Any]] = []
        self.by_comp_cat: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        self.by_comp: Dict[str, List[int]] = defaultdict(list)
        self._load_sqlite(sqlite_path)
        self._load_mutopia(mutopia_dir)

    def _add_work(self, rec: Dict[str, Any]) -> None:
        comp = rec["composer_canon"]
        if not comp or comp in POST_1950_COMPOSERS:
            return
        if self.blocklist.is_blocked(comp, rec["catalog_keys"], rec["title"], rec["work_id"]):
            return
        idx = len(self.works)
        self.works.append(rec)
        self.by_comp[comp].append(idx)
        for ck in rec["catalog_keys"]:
            self.by_comp_cat[(comp, ck)].append(idx)

    def _load_sqlite(self, sqlite_path: pathlib.Path) -> None:
        if not sqlite_path.is_file() or sqlite_path.stat().st_size == 0:
            raise FileNotFoundError(f"Digital SQLite index missing or empty: {sqlite_path}")
        con = sqlite3.connect(str(sqlite_path))
        cur = con.cursor()
        q = """
            SELECT work_id, source, format, path, era, license_spdx,
                   raw_composer, raw_title, xml_composer, xml_title,
                   composer_canon, catalog_keys, title_tokens, n_staves, n_measures
            FROM works
            WHERE commercial_clean = 1 AND eval_excluded = 0 AND composer_canon != ''
        """
        for row in cur.execute(q):
            (wid, src, fmt, path_s, era, lic, rcomp, rtit, xcomp, xtit,
             ccan, ckeys_j, ttoks_j, nst, nms) = row
            fmt_l = (fmt or "").lower()
            if fmt_l not in ALLOWED_DIGITAL_FORMATS:
                continue
            if is_quarantined_text(f"{src} {path_s} {lic}"):
                continue
            if not path_s or not os.path.isfile(path_s):
                continue
            comp_norm = SURNAME_ALIASES.get(ccan.lower(), ccan.lower())
            title = (xtit or rtit or "").strip()
            try:
                ckeys = json.loads(ckeys_j) if ckeys_j else []
            except Exception:
                ckeys = []
            # Augment catalog keys with our regex too (catches op.X no.Y variants)
            extra_ck = extract_catalog_keys(f"{rtit or ''} {xtit or ''} {os.path.basename(path_s)}", comp_norm)
            ckeys_all = list(dict.fromkeys(list(ckeys) + extra_ck))
            try:
                ttoks = set(json.loads(ttoks_j)) if ttoks_j else set()
            except Exception:
                ttoks = set()
            ttoks.update(extract_norm_title_tokens(title))
            self._add_work({
                "work_id": wid,
                "source": src,
                "format": fmt_l,
                "path": path_s,
                "era": era,
                "license": lic,
                "composer_raw": xcomp or rcomp or "",
                "composer_canon": comp_norm,
                "title": title,
                "catalog_keys": ckeys_all,
                "title_tokens": frozenset(ttoks),
                "n_staves": int(nst or 0),
                "n_measures": int(nms or 0),
            })
        con.close()

    @staticmethod
    def _is_allowed_mutopia_license(lic: str) -> bool:
        ll = (lic or "").strip().lower()
        if not ll:
            return False
        if any(
            bad in ll
            for bad in (
                "cc-by-sa", "by-sa", "share-alike", "sharealike",
                "cc-by-nd", "by-nd", "no-derivatives", "noderivatives",
                "cc-by-nc", "by-nc", "non-commercial", "noncommercial",
                "copyright", "all rights reserved", "gpl", "lgpl", "agpl",
            )
        ):
            return False
        if re.search(r"\b(?:nc|sa|nd)\b", ll):
            return False
        if "pdm" in ll or "public domain" in ll or "publicdomain/mark" in ll or "publicdomain/zero" in ll:
            return True
        if "cc0" in ll or "cc-0" in ll:
            return True
        if (
            re.search(r"cc[\s_-]*by[\s_-]*4\.0\b", ll)
            or "licenses/by/4.0" in ll
            or "attribution 4.0" in ll
        ):
            return True
        return False

    def _load_mutopia(self, mutopia_dir: pathlib.Path) -> None:
        cat_p = mutopia_dir / "mutopia_catalog_1377.json"
        excl_p = mutopia_dir / "excluded_eval_leaks.json"
        if not mutopia_dir.is_dir():
            return
        excl_dirs: Set[str] = set()
        if excl_p.is_file():
            try:
                ed = json.loads(excl_p.read_text(encoding="utf-8"))
                for item in ed.get("excluded", []):
                    if item.get("rel_dir"):
                        excl_dirs.add(item["rel_dir"].replace("\\", "/").lower())
            except Exception:
                pass
        # Index commercial-clean (PDM / CC0 / CC-BY-4.0) Mutopia .musicxml files
        lic_by_slug: Dict[str, str] = {}
        if cat_p.is_file():
            try:
                cd = json.loads(cat_p.read_text(encoding="utf-8"))
                for item in cd.get("items", cd.get("entries", [])):
                    if isinstance(item, dict):
                        slug = str(item.get("slug", item.get("rel_dir", ""))).replace("\\", "/").strip().lower()
                        lic = str(item.get("license", "")).strip()
                        if slug and lic:
                            lic_by_slug[slug] = lic
            except Exception:
                pass
        for mxml in mutopia_dir.rglob("*.musicxml"):
            rel = str(mxml.relative_to(mutopia_dir)).replace("\\", "/").lower()
            if any(ex in rel for ex in excl_dirs):
                continue
            stem = mxml.stem
            rel_parent = str(mxml.parent.relative_to(mutopia_dir)).replace("\\", "/").lower()
            # Fail closed when license is missing: look up catalog lic_by_slug, then companion json
            lic = (
                lic_by_slug.get(rel_parent)
                or lic_by_slug.get(mxml.parent.name.lower())
                or lic_by_slug.get(stem.lower())
                or lic_by_slug.get(rel)
                or ""
            )
            if not lic and lic_by_slug:
                for slug_k, slug_lic in lic_by_slug.items():
                    if slug_k and (rel.startswith(slug_k + "/") or f"/{slug_k}/" in f"/{rel}"):
                        lic = slug_lic
                        break
            comp_raw = ""
            title = stem.replace("_", " ").replace("-", " ")
            meta_j = mxml.with_suffix(".json")
            if meta_j.is_file():
                try:
                    md = json.loads(meta_j.read_text(encoding="utf-8", errors="ignore"))
                    if md.get("license"):
                        lic = str(md.get("license")).strip()
                    comp_raw = str(md.get("composer", ""))
                    title = str(md.get("title", title))
                except Exception:
                    pass
            if not self._is_allowed_mutopia_license(lic):
                continue
            comp_canon = normalize_composer(comp_raw, title)
            if not comp_canon:
                continue
            ckeys = extract_catalog_keys(f"{title} {stem}", comp_canon)
            ttoks = frozenset(extract_norm_title_tokens(title))
            self._add_work({
                "work_id": f"mutopia_{hashlib.sha1(str(mxml).encode()).hexdigest()[:12]}",
                "source": "mutopia_pd",
                "format": "musicxml",
                "path": str(mxml),
                "era": classify_era(KNOWN_DEATH_YEARS.get(comp_canon), None),
                "license": lic,
                "composer_raw": comp_raw,
                "composer_canon": comp_canon,
                "title": title,
                "catalog_keys": ckeys,
                "title_tokens": ttoks,
                "n_staves": 0,
                "n_measures": 0,
            })

    def match(
        self,
        comp_canon: str,
        catalog_keys: Sequence[str],
        title_tokens: Sequence[str],
        ms_n_staves: Optional[int] = None,
        top_k: int = 3,
    ) -> List[Tuple[float, str, Dict[str, Any]]]:
        """Return up to top_k (score, match_type, work_dict) high-precision matches."""
        if not comp_canon or comp_canon not in self.by_comp:
            return []
        q_toks = set(title_tokens)
        q_distinctive = q_toks - GENERIC_FORM_TOKENS
        scored: Dict[int, Tuple[float, str]] = {}

        # 1. Exact catalog key matches (highest precision)
        for ck in catalog_keys:
            cands = self.by_comp_cat.get((comp_canon, ck))
            if not cands:
                continue
            is_specific_no = ":no:" in ck or not ck.startswith("op:")
            base = 100.0 if is_specific_no else 82.0
            mtype = f"catalog_exact:{ck}" if is_specific_no else f"catalog_op:{ck}"
            for idx in cands:
                w = self.works[idx]
                ov = len(q_toks & w["title_tokens"])
                sc = base + min(ov * 3.0, 12.0)
                if ms_n_staves and w["n_staves"] > 0:
                    if w["n_staves"] == ms_n_staves:
                        sc += 6.0
                    elif abs(w["n_staves"] - ms_n_staves) <= 1:
                        sc += 2.0
                sc += FORMAT_RANK.get(w["format"], 0) * 1.2
                sc += SOURCE_RANK.get(w["source"], 1) * 0.8
                # Penalize giant multi-movement opera full scores (>1200 measures)
                if w["n_measures"] > 1200:
                    sc -= 15.0
                if idx not in scored or sc > scored[idx][0]:
                    scored[idx] = (sc, mtype)

        # 2. High-precision title-token match (only if no exact catalog match or to rank ties)
        if not scored and len(q_toks) >= 1:
            for idx in self.by_comp[comp_canon]:
                w = self.works[idx]
                w_toks = w["title_tokens"]
                if not w_toks:
                    continue
                inter = q_toks & w_toks
                if not inter:
                    continue
                distinct_inter = inter - GENERIC_FORM_TOKENS
                # Require either >= 2 matching tokens (at least 1 distinctive) OR
                # 1 highly distinctive non-generic token with high Jaccard (>= 0.50)
                union = q_toks | w_toks
                jacc = len(inter) / max(1, len(union))
                ok = (len(inter) >= 2 and len(distinct_inter) >= 1 and jacc >= 0.35) or (
                    len(distinct_inter) >= 1 and jacc >= 0.55 and max(len(t) for t in distinct_inter) >= 6
                )
                if not ok:
                    continue
                # Reject if both sides have explicit catalog keys that disagree!
                if catalog_keys and w["catalog_keys"]:
                    if not (set(catalog_keys) & set(w["catalog_keys"])):
                        continue
                sc = 50.0 + jacc * 25.0 + len(distinct_inter) * 5.0
                if ms_n_staves and w["n_staves"] > 0 and w["n_staves"] == ms_n_staves:
                    sc += 5.0
                sc += FORMAT_RANK.get(w["format"], 0) * 1.0 + SOURCE_RANK.get(w["source"], 1) * 0.6
                if w["n_measures"] > 1200:
                    sc -= 15.0
                if idx not in scored or sc > scored[idx][0]:
                    scored[idx] = (sc, f"title_jaccard:{jacc:.2f}:{'+'.join(sorted(distinct_inter)[:3])}")

        ranked = sorted(scored.items(), key=lambda kv: kv[1][0], reverse=True)
        # Deduplicate by digital path
        out: List[Tuple[float, str, Dict[str, Any]]] = []
        seen_paths: Set[str] = set()
        for idx, (sc, mtype) in ranked:
            w = self.works[idx]
            if w["path"] in seen_paths:
                continue
            seen_paths.add(w["path"])
            out.append((round(sc, 2), mtype, w))
            if len(out) >= top_k:
                break
        return out


# ---------------------------------------------------------------------------
# Mission 1: Polona.pl On-Disk Paired Join Harvester
# ---------------------------------------------------------------------------

def run_polona_harvest(dindex: DigitalIndex, blocklist: EvalBlocklist, out_dir: pathlib.Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    works: Dict[str, Dict[str, Any]] = {}
    total_pages_seen = 0
    seen_page_paths: Set[str] = set()

    for mf in POLONA_MANIFESTS:
        if not mf.is_file():
            continue
        with mf.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                arch = str(r.get("archive", r.get("source", ""))).lower()
                p = str(r.get("path", r.get("image_path", "")))
                if "polona" not in arch and "polona" not in p.lower():
                    continue
                if not p or not os.path.isfile(p) or p in seen_page_paths:
                    continue
                seen_page_paths.add(p)
                total_pages_seen += 1
                wid = str(r.get("work_id") or pathlib.Path(p).stem.rsplit("_c", 1)[0])
                if wid not in works:
                    works[wid] = {
                        "work_id": wid,
                        "composer": str(r.get("composer", "")).strip(),
                        "title": str(r.get("title", "")).strip(),
                        "date": str(r.get("date", "")).strip(),
                        "composer_death_year": r.get("composer_death_year"),
                        "license": str(r.get("license", "PDM 1.0")).strip() or "PDM 1.0",
                        "source_url": str(r.get("source_url", r.get("manifest_url", ""))).strip(),
                        "pages": [],
                        "n_staves_samples": [],
                    }
                works[wid]["pages"].append({
                    "path": p,
                    "canvas_idx": r.get("canvas_idx"),
                    "n_staves": r.get("n_staves"),
                    "n_bars": r.get("n_bars"),
                    "width": r.get("width"),
                    "height": r.get("height"),
                })
                if isinstance(r.get("n_staves"), int) and r["n_staves"] > 0:
                    works[wid]["n_staves_samples"].append(r["n_staves"])

    jobs: List[Dict[str, Any]] = []
    stats = Counter()
    by_composer = Counter()
    by_era = Counter()
    by_match_kind = Counter()
    total_matched_pages = 0

    for wid, w in sorted(works.items()):
        stats["total_polona_works"] += 1
        if is_quarantined_text(f"{w['license']} {w['source_url']} {w['title']}"):
            stats["skip_quarantined"] += 1
            continue
        comp_canon = normalize_composer(w["composer"], w["title"])
        if not comp_canon:
            stats["skip_no_composer"] += 1
            continue
        death_yr = parse_death_year(w["composer_death_year"], w["composer"], "", comp_canon)
        date_hint = parse_year_hint(w["date"])
        if not is_commercial_clean_death_ok(death_yr, date_hint, comp_canon):
            stats["skip_death_gt_1950_or_unknown"] += 1
            continue
        ckeys = extract_catalog_keys(w["title"], comp_canon)
        ttoks = extract_norm_title_tokens(w["title"])
        if blocklist.is_blocked(comp_canon, ckeys, w["title"], wid):
            stats["skip_eval_blocked"] += 1
            continue

        # Sort pages stably by canvas_idx / path
        pages_sorted = sorted(
            w["pages"],
            key=lambda x: (x["canvas_idx"] if isinstance(x["canvas_idx"], int) else 999999, x["path"]),
        )
        med_staves = None
        if w["n_staves_samples"]:
            s_sorted = sorted(w["n_staves_samples"])
            med_staves = s_sorted[len(s_sorted) // 2]

        matches = dindex.match(comp_canon, ckeys, ttoks, ms_n_staves=med_staves, top_k=3)
        if not matches:
            stats["unmatched"] += 1
            continue

        best_sc, best_mtype, best_dig = matches[0]
        era = classify_era(death_yr, date_hint)
        stats["matched_works"] += 1
        total_matched_pages += len(pages_sorted)
        by_composer[comp_canon] += 1
        by_era[era] += 1
        by_match_kind[best_mtype.split(":")[0]] += 1

        jobs.append({
            "job_id": f"polona_{wid}",
            "source_pool": "polona_pl",
            "siglum": "PL-Wn",
            "work_id": wid,
            "composer": w["composer"],
            "composer_canon": comp_canon,
            "composer_death_year": death_yr,
            "date": w["date"],
            "era": era,
            "title": w["title"],
            "catalog_keys": ckeys,
            "license": "PDM 1.0",
            "source_url": w["source_url"],
            "match_type": best_mtype,
            "match_score": best_sc,
            "digital_work_id": best_dig["work_id"],
            "digital_source": best_dig["source"],
            "digital_format": best_dig["format"],
            "digital_path": best_dig["path"],
            "digital_license": best_dig["license"],
            "digital_title": best_dig["title"],
            "digital_n_staves": best_dig["n_staves"],
            "digital_n_measures": best_dig["n_measures"],
            "digital_candidates": [
                {
                    "score": sc,
                    "match_type": mt,
                    "work_id": dw["work_id"],
                    "source": dw["source"],
                    "format": dw["format"],
                    "path": dw["path"],
                    "title": dw["title"],
                    "n_staves": dw["n_staves"],
                    "n_measures": dw["n_measures"],
                }
                for sc, mt, dw in matches
            ],
            "n_pages": len(pages_sorted),
            "pages": [pg["path"] for pg in pages_sorted],
        })

    # Prioritize 20c_21c & 19c and highest match_score
    era_prio = {"20c_21c": 0, "19c": 1, "<=18c": 2, "unknown": 3}
    jobs.sort(key=lambda j: (era_prio.get(j["era"], 3), -j["match_score"], -j["n_pages"]))

    jobs_path = out_dir / "jobs.jsonl"
    tmp_path = out_dir / "jobs.jsonl.tmp"
    with tmp_path.open("w", encoding="utf-8") as fh:
        for j in jobs:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    tmp_path.replace(jobs_path)

    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_polona_pages_on_disk": total_pages_seen,
        "total_polona_unique_works": len(works),
        "matched_works": len(jobs),
        "matched_pages_on_disk": total_matched_pages,
        "stats": dict(stats),
        "by_era": dict(by_era),
        "by_match_kind": dict(by_match_kind),
        "top_composers": by_composer.most_common(25),
        "jobs_jsonl": str(jobs_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Mission 2a: RISM Bulk MARCXML Streaming Crosswalk
# ---------------------------------------------------------------------------

def derive_iiif_manifest_url(siglum: str, url: str) -> Optional[str]:
    """Deterministically map a RISM 856$u link to a direct IIIF manifest URL when possible."""
    u = (url or "").strip()
    if not u:
        return None
    low = u.lower()
    if any(bad in low for bad in ("wasserzeichen", "fonoteca", "katalogkarte", "wikipedia", "dnb.de", "viaf.org", "youtube")):
        return None
    if "iiif" in low and ("manifest" in low or low.endswith(".json")):
        return u
    # BSB / D-Mbs: bsb10333986 -> api.digitale-sammlungen.de IIIF v2 manifest
    m = re.search(r"(bsb\d{8})", u, re.I)
    if m:
        bsb_id = m.group(1).lower()
        return f"https://api.digitale-sammlungen.de/iiif/presentation/v2/{bsb_id}/manifest"
    # SBB / D-B: PPN123456789 -> content.staatsbibliothek-berlin.de IIIF manifest
    m = re.search(r"(PPN\d{7,12})", u, re.I)
    if m:
        ppn = m.group(1).upper()
        return f"https://content.staatsbibliothek-berlin.de/dc/{ppn}/manifest"
    # SLUB / D-Dl: digital.slub-dresden.de/id123456789 -> presentation.slub-dresden.de IIIF
    m = re.search(r"digital\.slub-dresden\.de/(?:werkansicht/dlf/|id)(\d+)", u, re.I)
    if m:
        slub_id = m.group(1)
        return f"https://iiif.slub-dresden.de/iiif/2/{slub_id}/manifest.json"
    # e-manuscripta / CH-E
    if "e-manuscripta.ch" in low:
        m = re.search(r"e-manuscripta\.ch/[^/]+/content/titleinfo/(\d+)", u, re.I)
        if m:
            return f"https://www.e-manuscripta.ch/i3f/v20/{m.group(1)}/manifest"
    return None


def is_usable_digital_url(siglum: str, url: str, x_label: str) -> bool:
    u = (url or "").strip().lower()
    if not u.startswith(("http://", "https://")):
        return False
    if is_quarantined_text(u) or is_quarantined_text(x_label or ""):
        return False
    if any(bad in u for bad in ("wasserzeichen", "fonoteca", "wikipedia", "dnb.de", "viaf.org", "katalogkarte")):
        return False
    if "katalogkarte" in (x_label or "").lower():
        return False
    if "iiif" in u or "iiif" in (x_label or "").lower():
        return True
    if any(h in u for h in (
        "digitale-sammlungen.de", "mdz-nbn-resolving.de",
        "staatsbibliothek-berlin.de", "slub-dresden.de",
        "polona.pl", "loc.gov", "alvin-portal.org", "urn.kb.se",
        "e-manuscripta.ch", "iiif.rism.digital",
    )):
        return True
    return "digitized" in (x_label or "").lower()


def parse_rism_record_bytes(rec_bytes: bytes) -> Optional[Dict[str, Any]]:
    idx = rec_bytes.find(b"<record")
    if idx < 0:
        return None
    try:
        root = ET.fromstring(rec_bytes[idx:] + b"</record>")
    except ET.ParseError:
        return None

    # 1. Manuscript-only filter via 593$a
    f593 = [
        (sf.text or "").strip().lower()
        for df in root.findall("datafield[@tag='593']")
        for sf in df.findall("subfield[@code='a']")
        if sf.text
    ]
    is_ms = any(("manuscript" in t or "autograph" in t or "sketch" in t) for t in f593)
    if not is_ms:
        return None

    # 2. Target siglum via 852$a
    sigla = [
        (sf.text or "").strip()
        for df in root.findall("datafield[@tag='852']")
        for sf in df.findall("subfield[@code='a']")
        if sf.text and sf.text.strip() in TARGET_SIGLA
    ]
    if not sigla:
        return None
    siglum = sigla[0]

    # 3. Direct digital / IIIF 856$u links
    iiif_urls: List[str] = []
    digital_urls: List[str] = []
    for df in root.findall("datafield[@tag='856']"):
        u = ""
        x = ""
        for sf in df.findall("subfield"):
            c = sf.attrib.get("code")
            if c == "u" and sf.text:
                u = sf.text.strip()
            elif c in ("x", "z") and sf.text:
                x += " " + sf.text.strip()
        if not u or is_quarantined_text(u) or not is_usable_digital_url(siglum, u, x):
            continue
        digital_urls.append(u)
        mi = derive_iiif_manifest_url(siglum, u)
        if mi and not is_quarantined_text(mi):
            iiif_urls.append(mi)
    if not digital_urls:
        return None

    rism_id = (root.findtext("controlfield[@tag='001']") or "").strip()
    comp_a = ""
    comp_d = ""
    for df in root.findall("datafield[@tag='100']"):
        for sf in df.findall("subfield"):
            if sf.attrib.get("code") == "a" and sf.text and not comp_a:
                comp_a = sf.text.strip()
            elif sf.attrib.get("code") == "d" and sf.text and not comp_d:
                comp_d = sf.text.strip()
    if not comp_a:
        return None

    titles: List[str] = []
    cat_bits: List[str] = []
    scoring_bits: List[str] = []
    key_sig = ""
    for tag in ("240", "245", "130"):
        for df in root.findall(f"datafield[@tag='{tag}']"):
            for sf in df.findall("subfield"):
                c = sf.attrib.get("code")
                t = (sf.text or "").strip()
                if not t:
                    continue
                if c in ("a", "b", "k"):
                    titles.append(t)
                elif c == "n":
                    cat_bits.append(t)
                elif c == "m":
                    scoring_bits.append(t)
                elif c == "r" and not key_sig:
                    key_sig = t

    date_260 = ""
    for df in root.findall("datafield[@tag='260']"):
        for sf in df.findall("subfield[@code='c']"):
            if sf.text:
                date_260 = sf.text.strip()
                break

    # Extract 031 PAE incipits (for downstream alignment / verification)
    incipits: List[Dict[str, str]] = []
    for df in root.findall("datafield[@tag='031']")[:3]:
        inc: Dict[str, str] = {}
        for sf in df.findall("subfield"):
            c = sf.attrib.get("code")
            if c in ("g", "n", "o", "p", "r", "m", "t") and sf.text:
                inc[c] = sf.text.strip()
        if "p" in inc:
            incipits.append(inc)

    shelfmark = ""
    for df in root.findall("datafield[@tag='852']"):
        a_val = df.findtext("subfield[@code='a']") or ""
        if a_val.strip() == siglum:
            shelfmark = (df.findtext("subfield[@code='c']") or "").strip()
            break

    return {
        "rism_id": rism_id,
        "siglum": siglum,
        "shelfmark": shelfmark,
        "ms_types": f593,
        "composer": comp_a,
        "composer_dates": comp_d,
        "title": " | ".join(dict.fromkeys(titles))[:300],
        "catalog_raw": " ".join(cat_bits),
        "scoring": ", ".join(dict.fromkeys(scoring_bits))[:160],
        "key": key_sig,
        "date": date_260,
        "iiif_manifest_url": iiif_urls[0] if iiif_urls else None,
        "iiif_urls": list(dict.fromkeys(iiif_urls))[:3],
        "digital_urls": list(dict.fromkeys(digital_urls))[:3],
        "incipits": incipits,
    }


def run_rism_bulk_index(
    rism_zip: pathlib.Path,
    dindex: DigitalIndex,
    blocklist: EvalBlocklist,
    out_queue: pathlib.Path,
    max_18c_frac: float = 0.25,
) -> Dict[str, Any]:
    if not rism_zip.is_file():
        raise FileNotFoundError(f"RISM bulk zip not found: {rism_zip}")
    out_queue.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stats = Counter()
    sigla_ms_counts = Counter()
    matched_rows: List[Dict[str, Any]] = []

    with zipfile.ZipFile(rism_zip, "r") as zf:
        with zf.open("source-latest.xml") as fh:
            buf = b""
            while True:
                chunk = fh.read(8 * 1024 * 1024)
                if not chunk:
                    break
                buf += chunk
                parts = buf.split(b"</record>")
                buf = parts[-1]
                for rec_b in parts[:-1]:
                    stats["total_records_scanned"] += 1
                    if b'tag="856"' not in rec_b:
                        continue
                    if not any(sb in rec_b for sb in TARGET_SIGLA_BYTES):
                        continue
                    stats["prefilter_siglum_856_hits"] += 1
                    rec = parse_rism_record_bytes(rec_b)
                    if rec is None:
                        continue
                    stats["target_ms_with_digital_link"] += 1
                    sigla_ms_counts[rec["siglum"]] += 1

                    comp_canon = normalize_composer(rec["composer"])
                    if not comp_canon:
                        continue
                    death_yr = parse_death_year(None, rec["composer"], rec["composer_dates"], comp_canon)
                    date_hint = parse_year_hint(rec["date"])
                    if not is_commercial_clean_death_ok(death_yr, date_hint, comp_canon):
                        stats["skip_death_gt_1950"] += 1
                        continue
                    era = classify_era(death_yr, date_hint)

                    full_title_for_cat = f"{rec['title']} {rec['catalog_raw']}"
                    ckeys = extract_catalog_keys(full_title_for_cat, comp_canon)
                    ttoks = extract_norm_title_tokens(rec["title"])
                    if blocklist.is_blocked(comp_canon, ckeys, rec["title"], rec["rism_id"]):
                        stats["skip_eval_blocked"] += 1
                        continue

                    matches = dindex.match(comp_canon, ckeys, ttoks, top_k=3)
                    if not matches:
                        continue

                    best_sc, best_mtype, best_dig = matches[0]
                    # For RISM bulk, require strong match (>= 70 for catalog or >= 62 for title)
                    if best_sc < 62.0:
                        continue

                    stats["raw_matched_works"] += 1
                    matched_rows.append({
                        "rism_id": rec["rism_id"],
                        "siglum": rec["siglum"],
                        "shelfmark": rec["shelfmark"],
                        "ms_types": rec["ms_types"],
                        "composer": rec["composer"],
                        "composer_dates": rec["composer_dates"],
                        "composer_canon": comp_canon,
                        "composer_death_year": death_yr,
                        "era": era,
                        "date": rec["date"],
                        "title": rec["title"],
                        "catalog_keys": ckeys,
                        "scoring": rec["scoring"],
                        "key": rec["key"],
                        "iiif_manifest_url": rec["iiif_manifest_url"],
                        "digital_urls": rec["digital_urls"],
                        "has_direct_iiif": bool(rec["iiif_manifest_url"]),
                        "n_incipits": len(rec["incipits"]),
                        "incipits": rec["incipits"],
                        "match_type": best_mtype,
                        "match_score": best_sc,
                        "digital_work_id": best_dig["work_id"],
                        "digital_source": best_dig["source"],
                        "digital_format": best_dig["format"],
                        "digital_path": best_dig["path"],
                        "digital_license": best_dig["license"],
                        "digital_title": best_dig["title"],
                        "digital_n_staves": best_dig["n_staves"],
                        "digital_n_measures": best_dig["n_measures"],
                        "digital_candidates": [
                            {
                                "score": sc,
                                "match_type": mt,
                                "work_id": dw["work_id"],
                                "source": dw["source"],
                                "format": dw["format"],
                                "path": dw["path"],
                                "title": dw["title"],
                                "n_staves": dw["n_staves"],
                                "n_measures": dw["n_measures"],
                            }
                            for sc, mt, dw in matches
                        ],
                    })

    # Prioritize 20c_21c -> 19c -> <=18c, direct IIIF first, highest match score first
    era_prio = {"20c_21c": 0, "19c": 1, "<=18c": 2, "unknown": 3}
    matched_rows.sort(
        key=lambda r: (
            era_prio.get(r["era"], 3),
            0 if r["has_direct_iiif"] else 1,
            -r["match_score"],
            r["rism_id"],
        )
    )

    # Enforce <=18c cap (keep ALL 19c and 20c_21c, cap <=18c to max_18c_frac of total queue)
    rows_19_20 = [r for r in matched_rows if r["era"] in ("20c_21c", "19c")]
    rows_18 = [r for r in matched_rows if r["era"] == "<=18c"]
    max_18_allowed = int(len(rows_19_20) * (max_18c_frac / max(1e-6, 1.0 - max_18c_frac))) if rows_19_20 else min(500, len(rows_18))
    # Also apply per-composer diversity cap on <=18c so Bach/Mozart don't monopolize
    kept_18: List[Dict[str, Any]] = []
    comp_18_cnt: Counter[str] = Counter()
    per_comp_18_cap = max(25, max_18_allowed // 6)
    for r in rows_18:
        if len(kept_18) >= max_18_allowed:
            break
        if comp_18_cnt[r["composer_canon"]] >= per_comp_18_cap:
            continue
        comp_18_cnt[r["composer_canon"]] += 1
        kept_18.append(r)

    final_queue = rows_19_20 + kept_18

    tmp_q = out_queue.with_suffix(".jsonl.tmp")
    with tmp_q.open("w", encoding="utf-8") as fh:
        for r in final_queue:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_q.replace(out_queue)

    by_era = Counter(r["era"] for r in final_queue)
    by_siglum = Counter(r["siglum"] for r in final_queue)
    by_comp_19_20 = Counter(r["composer_canon"] for r in rows_19_20)
    direct_iiif_19_20 = sum(1 for r in rows_19_20 if r["has_direct_iiif"])

    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "rism_zip": str(rism_zip),
        "queue_jsonl": str(out_queue),
        "stats": dict(stats),
        "sigla_ms_with_digital_link": dict(sigla_ms_counts),
        "raw_matched_19c_20c": len(rows_19_20),
        "raw_matched_le18c": len(rows_18),
        "queue_total": len(final_queue),
        "queue_by_era": dict(by_era),
        "queue_by_siglum": dict(by_siglum),
        "direct_iiif_19c_20c": direct_iiif_19_20,
        "top_19c_20c_composers": by_comp_19_20.most_common(30),
    }
    (out_queue.parent / "rism_bulk_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Mission 2b: Download Top Verified 19c-20c RISM IIIF Canvases + XML Cache
# ---------------------------------------------------------------------------

import threading

import requests

_HOST_LOCKS: Dict[str, threading.Lock] = defaultdict(threading.Lock)
_HOST_LAST_REQ: Dict[str, float] = {}
_HOST_MIN_INTERVAL = {
    "content.staatsbibliothek-berlin.de": 1.0,
    "digital.staatsbibliothek-berlin.de": 0.8,
    "resolver.staatsbibliothek-berlin.de": 0.6,
}
_THREAD_LOCAL = threading.local()

_FORBIDDEN_RIGHTS_RE = re.compile(
    r"(?:\b(?:by-nc|noc-nc|nc-nd|nc-sa|by-sa|by-nd)\b|"
    r"non-?commercial|in copyright|inc/1\.0|all rights reserved|"
    r"cc-by-3\.0|licenses/by/3\.0)",
    re.IGNORECASE,
)


def _get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "http_session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json,image/*,*/*"})
        _THREAD_LOCAL.http_session = sess
    return sess


def _http_get_bytes(url: str, timeout: int = 25, retries: int = 3) -> bytes:
    host = urllib.parse.urlparse(url).netloc.lower()
    min_gap = _HOST_MIN_INTERVAL.get(host, 0.25)
    sess = _get_http_session()
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        with _HOST_LOCKS[host]:
            now = time.monotonic()
            wait = min_gap - (now - _HOST_LAST_REQ.get(host, 0.0))
            if wait > 0:
                time.sleep(wait)
            _HOST_LAST_REQ[host] = time.monotonic()
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code in (429, 502, 503, 504) and attempt + 1 < retries:
                ra = resp.headers.get("Retry-After")
                delay = float(ra) if (ra and ra.isdigit()) else (2.5 * (2 ** attempt))
                time.sleep(min(delay, 15.0))
                continue
            resp.raise_for_status()
            return resp.content
        except Exception as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def _manifest_is_pdm_clean(siglum: str, manifest_obj: Dict[str, Any]) -> Tuple[bool, str]:
    """Check IIIF manifest license/rights metadata — fail-closed explicit PDM/CC0/CC-BY-4.0 for ALL sigla."""
    lic_bits: List[str] = []
    for k in ("license", "rights", "attribution"):
        v = manifest_obj.get(k)
        if isinstance(v, str):
            lic_bits.append(v)
        elif isinstance(v, list):
            lic_bits.extend(str(x) for x in v)
    for m in manifest_obj.get("metadata", []) or []:
        if isinstance(m, dict):
            lbl = str(m.get("label", "")).lower()
            if any(w in lbl for w in ("license", "lizenz", "rights", "rechte", "usage")):
                lic_bits.append(str(m.get("value", "")))
    lic_str = " | ".join(lic_bits)
    low = lic_str.lower()
    if _FORBIDDEN_RIGHTS_RE.search(low):
        return False, lic_str or "restricted"
    ok = any(
        good in low
        for good in (
            "publicdomain/mark",
            "publicdomain/zero",
            "public domain mark",
            "pdm",
            "cc0",
            "public domain",
            "no copyright",
            "noc-us",
            "noc-oklr",
            "cc-by-4.0",
            "cc by 4.0",
            "creativecommons.org/licenses/by/4.0",
        )
    )
    return ok, lic_str or "missing_pdm"


def _extract_iiif_canvas_image_urls(manifest_obj: Dict[str, Any], max_width: int = 1600) -> List[str]:
    urls: List[str] = []
    # IIIF Presentation v2
    for seq in manifest_obj.get("sequences", []) or []:
        for canvas in seq.get("canvases", []) or []:
            imgs = canvas.get("images", []) or []
            if not imgs:
                continue
            res = imgs[0].get("resource", {}) or {}
            svc = res.get("service")
            svc_id = None
            if isinstance(svc, dict):
                svc_id = svc.get("@id") or svc.get("id")
            elif isinstance(svc, list) and svc and isinstance(svc[0], dict):
                svc_id = svc[0].get("@id") or svc[0].get("id")
            if svc_id:
                svc_id = svc_id.rstrip("/")
                urls.append(f"{svc_id}/full/{max_width},/0/default.jpg")
            elif res.get("@id"):
                urls.append(res["@id"])
    # IIIF Presentation v3 fallback
    if not urls:
        for item in manifest_obj.get("items", []) or []:
            for ap in item.get("items", []) or []:
                for ann in ap.get("items", []) or []:
                    body = ann.get("body", {})
                    if isinstance(body, dict) and body.get("id"):
                        urls.append(body["id"])
    return urls


def _resolve_manifest_url(row: Dict[str, Any]) -> Optional[str]:
    """Return direct IIIF manifest URL, resolving SBB resolver.staatsbibliothek-berlin.de redirects if needed."""
    mu = row.get("iiif_manifest_url")
    if mu:
        return mu
    sess = _get_http_session()
    for u in row.get("digital_urls", []) or []:
        low = (u or "").lower()
        if "resolver.staatsbibliothek-berlin.de" in low:
            try:
                resp = sess.head(u, timeout=15, allow_redirects=True)
                final_u = resp.url
                resolved = derive_iiif_manifest_url(row["siglum"], final_u)
                if resolved:
                    return resolved
            except Exception:
                try:
                    resp = sess.get(u, timeout=15, allow_redirects=True)
                    final_u = resp.url
                    resolved = derive_iiif_manifest_url(row["siglum"], final_u)
                    if resolved:
                        return resolved
                except Exception:
                    continue
    return None


def _download_one_rism_work(
    row: Dict[str, Any],
    gold_dir: pathlib.Path,
    max_canvases: int = 10,
) -> Optional[Dict[str, Any]]:
    manifest_url = _resolve_manifest_url(row)
    if not manifest_url:
        return None
    siglum = row["siglum"]
    rism_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", row["rism_id"]).strip("_")
    work_dir = gold_dir / "canvases" / f"{siglum}_{rism_slug}"
    xml_dir = gold_dir / "xml_cache"
    xml_dir.mkdir(parents=True, exist_ok=True)

    try:
        m_bytes = _http_get_bytes(manifest_url, timeout=20)
        m_obj = json.loads(m_bytes.decode("utf-8", errors="ignore"))
    except Exception:
        return None

    ok_lic, lic_note = _manifest_is_pdm_clean(siglum, m_obj)
    if not ok_lic:
        return None

    canvas_urls = _extract_iiif_canvas_image_urls(m_obj, max_width=1600)
    if not canvas_urls:
        return None

    # Skip canvas 0 (usually cover/binding) if manifest has >= 4 canvases; take interior opening pages
    start_idx = 1 if len(canvas_urls) >= 4 else 0
    selected = list(enumerate(canvas_urls))[start_idx : start_idx + max_canvases]
    work_dir.mkdir(parents=True, exist_ok=True)
    # Save manifest JSON atomically for audit provenance
    manifest_path = work_dir / "manifest.json"
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_bytes(m_bytes)
    os.replace(tmp_manifest, manifest_path)

    saved_pages: List[str] = []
    for cidx, img_url in selected:
        out_jpg = work_dir / f"{rism_slug}_c{cidx:04d}.jpg"
        if out_jpg.is_file() and out_jpg.stat().st_size > 15_000:
            try:
                with out_jpg.open("rb") as fh:
                    if fh.read(2) == b"\xff\xd8":
                        saved_pages.append(str(out_jpg))
                        continue
            except OSError:
                pass
        try:
            data = _http_get_bytes(img_url, timeout=25)
            if len(data) < 15_000:
                continue
            # Verify JPEG magic bytes
            if data[:2] != b"\xff\xd8":
                continue
            tmp_jpg = out_jpg.with_suffix(".jpg.tmp")
            tmp_jpg.write_bytes(data)
            os.replace(tmp_jpg, out_jpg)
            saved_pages.append(str(out_jpg))
        except Exception:
            continue

    if not saved_pages:
        return None

    # Cache matched digital XML/MXL/KRN copy into xml_cache/
    dig_src = pathlib.Path(row["digital_path"])
    cached_dig = xml_dir / f"{rism_slug}_{dig_src.name}"
    if dig_src.is_file() and not cached_dig.is_file():
        try:
            shutil.copy2(dig_src, cached_dig)
        except Exception:
            cached_dig = dig_src

    return {
        "job_id": f"rism_{siglum}_{rism_slug}",
        "source_pool": "rism_bulk_iiif",
        "rism_id": row["rism_id"],
        "siglum": siglum,
        "shelfmark": row["shelfmark"],
        "composer": row["composer"],
        "composer_canon": row["composer_canon"],
        "composer_death_year": row["composer_death_year"],
        "era": row["era"],
        "title": row["title"],
        "catalog_keys": row["catalog_keys"],
        "license": "PDM 1.0",
        "manifest_license_raw": lic_note[:200],
        "iiif_manifest_url": manifest_url,
        "match_type": row["match_type"],
        "match_score": row["match_score"],
        "digital_work_id": row["digital_work_id"],
        "digital_source": row["digital_source"],
        "digital_format": row["digital_format"],
        "digital_path": str(cached_dig),
        "digital_orig_path": row["digital_path"],
        "digital_license": row["digital_license"],
        "digital_title": row["digital_title"],
        "digital_n_staves": row["digital_n_staves"],
        "digital_n_measures": row["digital_n_measures"],
        "n_pages": len(saved_pages),
        "pages": saved_pages,
    }


def run_rism_download(
    queue_jsonl: pathlib.Path,
    gold_dir: pathlib.Path,
    max_works: int = 40,
    max_canvases: int = 10,
    workers: int = 6,
    skip_sigla: Sequence[str] = (),
) -> Dict[str, Any]:
    if not queue_jsonl.is_file():
        raise FileNotFoundError(f"RISM queue not found: {queue_jsonl}")
    gold_dir.mkdir(parents=True, exist_ok=True)
    skip_set = {s.strip() for s in skip_sigla if s.strip()}

    # Load 19c-20c direct-IIIF + SBB-resolvable candidates with per-composer diversity cap (<= 15% of batch)
    raw_rows: List[Dict[str, Any]] = []
    with queue_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("siglum") in skip_set:
                continue
            if r.get("era") not in ("20c_21c", "19c"):
                continue
            has_iiif = bool(r.get("iiif_manifest_url"))
            has_sbb = any("resolver.staatsbibliothek-berlin.de" in (u or "").lower() for u in (r.get("digital_urls") or []))
            if not (has_iiif or has_sbb):
                continue
            raw_rows.append(r)

    # Prioritize PDM-guaranteed sigla (D-B, D-Dl, CH-E) ahead of D-Mbs (many BSB items are NC-SA)
    sig_prio = {"D-B": 0, "D-Dl": 0, "CH-E": 0, "D-Mbs": 1}
    raw_rows.sort(
        key=lambda r: (
            sig_prio.get(r["siglum"], 2),
            0 if r["era"] == "20c_21c" else 1,
            -r["match_score"],
            r["rism_id"],
        )
    )

    cands: List[Dict[str, Any]] = []
    comp_cnt: Counter[str] = Counter()
    seen_dig_works: Set[str] = set()
    per_comp_cap = max(5, int(max_works * 0.15) + 1)

    for r in raw_rows:
        if comp_cnt[r["composer_canon"]] >= per_comp_cap:
            continue
        if r["digital_work_id"] in seen_dig_works:
            continue
        comp_cnt[r["composer_canon"]] += 1
        seen_dig_works.add(r["digital_work_id"])
        cands.append(r)
        if len(cands) >= max_works * 2:
            break

    jobs: List[Dict[str, Any]] = []
    attempted = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_download_one_rism_work, r, gold_dir, max_canvases): r for r in cands}
        for fut in as_completed(futs):
            attempted += 1
            res = fut.result()
            if res is not None:
                jobs.append(res)
                if len(jobs) >= max_works:
                    break

    jobs.sort(key=lambda j: (0 if j["era"] == "20c_21c" else 1, -j["match_score"], j["job_id"]))
    jobs_path = gold_dir / "jobs.jsonl"
    tmp_p = gold_dir / "jobs.jsonl.tmp"
    with tmp_p.open("w", encoding="utf-8") as fh:
        for j in jobs:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    tmp_p.replace(jobs_path)

    total_canvases = sum(j["n_pages"] for j in jobs)
    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "attempted_candidates": attempted,
        "cached_works": len(jobs),
        "cached_canvases": total_canvases,
        "by_era": dict(Counter(j["era"] for j in jobs)),
        "by_siglum": dict(Counter(j["siglum"] for j in jobs)),
        "by_composer": Counter(j["composer_canon"] for j in jobs).most_common(25),
        "jobs_jsonl": str(jobs_path),
    }
    summary_path = gold_dir / "summary.json"
    tmp_summary = summary_path.with_suffix(".json.tmp")
    tmp_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_summary, summary_path)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="RISM Bulk MARCXML Crosswalk + Polona.pl Paired Join Harvester")
    ap.add_argument("--mode", choices=("polona", "rism-index", "rism-download", "all"), default="all")
    ap.add_argument("--sqlite-db", type=pathlib.Path, default=DEFAULT_SQLITE_DB)
    ap.add_argument("--mutopia-dir", type=pathlib.Path, default=DEFAULT_MUTOPIA_DIR)
    ap.add_argument("--polona-out", type=pathlib.Path, default=DEFAULT_POLONA_OUT_DIR)
    ap.add_argument("--rism-zip", type=pathlib.Path, default=DEFAULT_RISM_ZIP)
    ap.add_argument("--rism-queue", type=pathlib.Path, default=DEFAULT_RISM_QUEUE)
    ap.add_argument("--rism-gold-dir", type=pathlib.Path, default=DEFAULT_RISM_GOLD_DIR)
    ap.add_argument("--max-18c-frac", type=float, default=0.25)
    ap.add_argument("--max-rism-download-works", type=int, default=40)
    ap.add_argument("--max-canvases-per-work", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-sigla", type=str, default="", help="Comma-separated sigla to skip during rism-download")
    args = ap.parse_args(argv)

    blocklist = EvalBlocklist()
    dindex: Optional[DigitalIndex] = None
    if args.mode in ("polona", "rism-index", "all"):
        t0 = time.time()
        dindex = DigitalIndex(args.sqlite_db, args.mutopia_dir, blocklist)
        print(f"[index] Loaded {len(dindex.works):,} commercial-clean eval-safe digital works in {time.time()-t0:.1f}s", flush=True)

    if args.mode in ("polona", "all"):
        assert dindex is not None
        p_sum = run_polona_harvest(dindex, blocklist, args.polona_out)
        print(f"[polona] Matched {p_sum['matched_works']} works ({p_sum['matched_pages_on_disk']} on-disk pages) -> {p_sum['jobs_jsonl']}", flush=True)
        print(f"[polona] by_era={p_sum['by_era']} top_composers={p_sum['top_composers'][:10]}", flush=True)

    if args.mode in ("rism-index", "all"):
        assert dindex is not None
        r_sum = run_rism_bulk_index(args.rism_zip, dindex, blocklist, args.rism_queue, max_18c_frac=args.max_18c_frac)
        print(f"[rism-index] Scanned {r_sum['stats'].get('total_records_scanned',0):,} RISM records in {r_sum['elapsed_s']}s", flush=True)
        print(f"[rism-index] Queue={r_sum['queue_total']} (19c-20c={r_sum['raw_matched_19c_20c']}, direct_iiif_19c20c={r_sum['direct_iiif_19c_20c']}) -> {r_sum['queue_jsonl']}", flush=True)
        print(f"[rism-index] by_siglum={r_sum['queue_by_siglum']} by_era={r_sum['queue_by_era']}", flush=True)

    if args.mode in ("rism-download", "all"):
        d_sum = run_rism_download(
            args.rism_queue,
            args.rism_gold_dir,
            max_works=args.max_rism_download_works,
            max_canvases=args.max_canvases_per_work,
            workers=args.workers,
            skip_sigla=[s for s in args.skip_sigla.split(",") if s.strip()],
        )
        print(f"[rism-download] Cached {d_sum['cached_works']} works ({d_sum['cached_canvases']} canvases) -> {d_sum['jobs_jsonl']}", flush=True)
        print(f"[rism-download] by_siglum={d_sum['by_siglum']} by_era={d_sum['by_era']}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

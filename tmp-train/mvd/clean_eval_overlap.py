#!/usr/bin/env python3
"""Programmatic 5-Layer Training-Data Eval Overlap Cleaner.

Audits and cleans any UniOMR training manifest (``.jsonl``) or symbolic JIT
catalog (``.jsonl``) against ``omr-northstar/eval_contamination_manifest.json``
(with graceful fallback to ``v03_eval_blocklist.json`` and
``vault60_blocklist.json`` when the unified manifest has not been generated yet).

Detection layers:
  1. Exact IDs & Hashes:
     ``image_sha256``, ``source_sha256``, ``gt_sha256``, ``sha16`` (including
     renamed ``<sha16>.mxl``), OpenScore ``lc*``/``sq*``, PDMX ``Qm*``,
     RISM IDs, NIFC stems, Gallica ARKs (``btv1b*``), and normalized stems.
  2. Typo-Tolerant & Slight-Mismatch Metadata Matching:
     NFKD ASCII-folded normalization + stopword stripping, Damerau-Levenshtein
     similarity (``>= 0.86``), char 3-gram Jaccard (``>= 0.65``), token-set
     overlap on ``(composer, title)``, and composer + catalog-key extraction
     (``bwv``, ``k``/``kv``, ``op``/``no``, ``d``, ``hob``), while guarding
     against false positives on generic titles (``Sonata``, ``Prelude``).
  3. Symbolic Musical Content Fingerprinting:
     10-note ``(pitch, dur)`` (``pd10``) and 12-note pitch-contour (``p12``)
     blake2b-64 shingle hashes extracted from ``.bekern`` or
     ``.musicxml``/``.mxl``/``.xml``/``.musicxml.gz``/``.mscx``; flags rows
     with ``>= 4`` shared ``pd10`` hashes or ``>= 10%`` containment.
  4. Perceptual Image Hash Matching:
     ``dhash64`` Hamming distance ``<= 4`` with secondary ``phash_dct <= 6``
     confirmation (and low-entropy blank-paper filtering) to prevent
     white-paper false positives.
  5. Programmatic API & Atomic JSONL Cleaner CLI:
     ``EvalOverlapCleaner.check_row(...) -> Optional[OverlapMatch]`` and
     ``EvalOverlapCleaner.clean_jsonl(...)`` with atomic ``.tmp`` + replace.

Strictly CPU-only.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import unicodedata
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)
import xml.etree.ElementTree as ET
import zipfile

try:
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover
    Image = None

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None


MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent

DEFAULT_MANIFEST_PATH = Path(
    r"C:\Users\grego\projects\omr-northstar\eval_contamination_manifest.json"
)
FALLBACK_V03_BLOCKLIST_PATHS: Tuple[Path, ...] = (
    MVD_DIR / "v03_eval_blocklist.json",
    Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json"),
)
FALLBACK_VAULT60_BLOCKLIST_PATHS: Tuple[Path, ...] = (
    MVD_DIR / "vault60_blocklist.json",
)

# Layer thresholds
DEFAULT_DL_THRESHOLD = 0.86
DEFAULT_JACCARD_THRESHOLD = 0.65
DEFAULT_PD10_MIN_SHARED = 4
DEFAULT_CONTAINMENT_MIN = 0.10
DEFAULT_CONTAINMENT_MIN_SHARED = 2
DEFAULT_DHASH_MAX_HAMMING = 4
DEFAULT_PHASH_DCT_MAX_HAMMING = 6

# ---------------------------------------------------------------------------
# Public Match Record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OverlapMatch:
    """Result returned by ``EvalOverlapCleaner.check_row`` on a contamination hit."""

    layer: int
    eval_pack: str
    eval_page_id: str
    reason: str
    score: float

    def as_tuple(self) -> Tuple[int, str, str, str, float]:
        return (self.layer, self.eval_pack, self.eval_page_id, self.reason, self.score)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer": self.layer,
            "eval_pack": self.eval_pack,
            "eval_page_id": self.eval_page_id,
            "reason": self.reason,
            "score": round(float(self.score), 6),
        }


# ---------------------------------------------------------------------------
# Text Normalization, Transliteration & Fuzzy String Primitives (Layer 2)
# ---------------------------------------------------------------------------

_TRANSLIT_MAP = str.maketrans(
    {
        "ł": "l",
        "Ł": "l",
        "ø": "o",
        "Ø": "o",
        "ß": "ss",
        "œ": "oe",
        "Œ": "oe",
        "æ": "ae",
        "Æ": "ae",
        "đ": "d",
        "Đ": "d",
        "ð": "d",
        "Ð": "d",
        "þ": "th",
        "Þ": "th",
    }
)

_EXT_RE = re.compile(
    r"\.(?:musicxml\.gz|musicxml|mxl|xml|mscx|mscz|krn|abc|mei|png|jpe?g|webp|tiff?|txt|json)$",
    re.IGNORECASE,
)

_TITLE_STOPWORDS: FrozenSet[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "by",
        "with",
        "from",
        "and",
        "or",
        "der",
        "die",
        "das",
        "ein",
        "eine",
        "eines",
        "einem",
        "einen",
        "des",
        "dem",
        "den",
        "im",
        "am",
        "zu",
        "zur",
        "zum",
        "aus",
        "von",
        "vom",
        "und",
        "mit",
        "le",
        "la",
        "les",
        "l",
        "un",
        "une",
        "du",
        "de",
        "d",
        "et",
        "pour",
        "dans",
        "sur",
        "au",
        "aux",
        "il",
        "lo",
        "gli",
        "i",
        "di",
        "da",
        "del",
        "della",
        "dell",
        "e",
        "o",
        "w",
        "z",
        "na",
        "do",
        "s",
    }
)

_GENERIC_WORK_FORMS: FrozenSet[str] = frozenset(
    {
        "sonata",
        "sonate",
        "sonatina",
        "sonatine",
        "prelude",
        "preludio",
        "praeludium",
        "fugue",
        "fuga",
        "fuge",
        "symphony",
        "symphonie",
        "sinfonia",
        "etude",
        "study",
        "waltz",
        "valse",
        "walzer",
        "nocturne",
        "mazurka",
        "polonaise",
        "quartet",
        "quartett",
        "quatuor",
        "quintet",
        "quintett",
        "trio",
        "duo",
        "duet",
        "concerto",
        "concertino",
        "mass",
        "messe",
        "missa",
        "requiem",
        "march",
        "marche",
        "marsch",
        "hymn",
        "song",
        "lied",
        "lieder",
        "aria",
        "partita",
        "suite",
        "overture",
        "ouverture",
        "ballade",
        "impromptu",
        "scherzo",
        "rondo",
        "fantasia",
        "fantasy",
        "variations",
        "variation",
        "excerpt",
        "melody",
        "tune",
        "reel",
        "jig",
        "hornpipe",
        "strathspey",
        "chorale",
        "choral",
        "motet",
        "cantata",
        "sanctus",
        "kyrie",
        "gloria",
        "credo",
        "agnus",
        "magnificat",
        "caprice",
        "capriccio",
        "intermezzo",
        "romance",
        "romanze",
        "serenade",
        "divertimento",
        "bagatelle",
        "arabesque",
        "barcarolle",
        "berceuse",
        "elegie",
        "elegy",
        "chanson",
        "madrigal",
        "canon",
        "toccata",
        "passacaglia",
        "chaconne",
        "invention",
        "minuet",
        "menuet",
        "gavotte",
        "gigue",
        "sarabande",
        "allemande",
        "courante",
        "bourree",
        "op",
        "opus",
        "no",
        "nr",
        "number",
        "movement",
        "mov",
        "major",
        "minor",
        "dur",
        "moll",
        "majeur",
        "mineur",
        "flat",
        "sharp",
        "bemol",
        "diese",
        "es",
        "is",
        "as",
        "c",
        "d",
        "e",
        "f",
        "g",
        "a",
        "b",
        "h",
        "piano",
        "violin",
        "violon",
        "viola",
        "cello",
        "violoncello",
        "violoncelle",
        "flute",
        "clarinet",
        "oboe",
        "bassoon",
        "horn",
        "trumpet",
        "trombone",
        "tuba",
        "string",
        "strings",
        "woodwind",
        "brass",
        "orchestra",
        "orchestral",
        "ensemble",
        "band",
        "solo",
        "part",
        "voice",
        "vocal",
        "choir",
        "chorus",
        "satb",
        "organ",
        "guitar",
        "harp",
        "harpsichord",
        "continuo",
        "lead",
        "sheet",
        "chart",
        "groove",
        "grooves",
        "edition",
        "version",
        "first",
        "second",
        "third",
        "work",
    }
)

# Canonical surname aliases for common spelling variations across languages/editions.
_COMPOSER_CANON_MAP: Dict[str, str] = {
    "rachmaninoff": "rachmaninoff",
    "rachmaninov": "rachmaninoff",
    "rahmaninov": "rachmaninoff",
    "rakmaninov": "rachmaninoff",
    "tchaikovsky": "tchaikovsky",
    "tschaikowsky": "tchaikovsky",
    "tschaikovsky": "tchaikovsky",
    "chaikovsky": "tchaikovsky",
    "mussorgsky": "mussorgsky",
    "moussorgsky": "mussorgsky",
    "musorgsky": "mussorgsky",
    "schoenberg": "schoenberg",
    "schonberg": "schoenberg",
    "handel": "handel",
    "haendel": "handel",
    "dvorak": "dvorak",
    "dvorzak": "dvorak",
    "prokofiev": "prokofiev",
    "prokofieff": "prokofiev",
    "stravinsky": "stravinsky",
    "strawinsky": "stravinsky",
    "scriabin": "scriabin",
    "skrjabin": "scriabin",
    "shostakovich": "shostakovich",
    "schostakowitsch": "shostakovich",
    "glazunov": "glazunov",
    "glazounov": "glazunov",
    "glasunow": "glazunov",
    "bartok": "bartok",
    "faure": "faure",
    "saint-saens": "saintsaens",
    "saintsaens": "saintsaens",
    "rimsky-korsakov": "rimskykorsakov",
    "vaughan-williams": "vaughanwilliams",
    "cpebach": "bach",
}

_KNOWN_COMPOSERS: FrozenSet[str] = frozenset(
    set(_COMPOSER_CANON_MAP.keys())
    | {
        "bach",
        "beethoven",
        "mozart",
        "haydn",
        "schubert",
        "schumann",
        "brahms",
        "chopin",
        "liszt",
        "mendelssohn",
        "hensel",
        "debussy",
        "ravel",
        "mahler",
        "verdi",
        "puccini",
        "wagner",
        "rossini",
        "vivaldi",
        "corelli",
        "scarlatti",
        "telemann",
        "purcell",
        "lully",
        "palestrina",
        "dowland",
        "elgar",
        "holst",
        "sibelius",
        "grieg",
        "franck",
        "bizet",
        "berlioz",
        "czerny",
        "hummel",
        "chaminade",
        "cornelius",
        "joplin",
        "foster",
        "hume",
        "satie",
        "poulenc",
        "hindemith",
        "reger",
        "bruckner",
        "weber",
        "donizetti",
        "bellini",
        "paganini",
        "sarasate",
        "wieniawski",
        "moniuszko",
        "szymanowski",
        "paderewski",
        "albeniz",
        "granados",
        "falla",
        "respighi",
        "ives",
        "gershwin",
        "copland",
        "beach",
        "jarecki",
        "luca",
    }
)

_COMPOSER_FIRST_NAMES: FrozenSet[str] = frozenset(
    {
        "johann",
        "sebastian",
        "ludwig",
        "van",
        "wolfgang",
        "amadeus",
        "franz",
        "joseph",
        "franziska",
        "frederic",
        "fryderyk",
        "robert",
        "clara",
        "johannes",
        "felix",
        "fanny",
        "claude",
        "maurice",
        "sergei",
        "sergey",
        "serge",
        "piotr",
        "pyotr",
        "ilyich",
        "modest",
        "arnold",
        "edward",
        "gustav",
        "gabriel",
        "jean",
        "baptiste",
        "giuseppe",
        "john",
        "stephen",
        "scott",
        "cecile",
        "peter",
        "tobias",
        "george",
        "frideric",
        "georg",
        "antonio",
        "giovanni",
        "pierluigi",
        "da",
        "carl",
        "philipp",
        "emanuel",
        "richard",
        "edvard",
        "igor",
        "bela",
        "antonin",
        "jozef",
    }
)

# Ambiguous titles that should not match without composer or catalog key
_AMBIGUOUS_TITLES: FrozenSet[str] = frozenset(
    {
        "vocalise",
        "krakowiak",
        "botschaft",
        "melody chain",
        "march in c",
        "march c",
        "sonata b minor",
        "sonata g minor",
        "sonate pour piano et violoncelle",
        "first grand trio",
        "prelude in g minor",
        "prelude g minor",
        "sanctus",
        "agnus dei",
        "gloria",
        "kyrie",
        "herbstlied",
        "morgengruss",
        "im herbste",
        "titel",
    }
)

# Fallback enrichment for known ambiguous titles in v03_eval_blocklist.json
_FALLBACK_TITLE_COMPOSER_HINTS: Dict[str, Tuple[str, ...]] = {
    "vocalise": ("rachmaninoff", "rachmaninov"),
    "yczenie": ("chopin",),
    "smutna rzeka": ("chopin",),
    "krakowiak": ("chopin",),
    "les r ves": ("chaminade",),
    "enigma variations": ("elgar",),
    "i mars the bringer of war": ("holst",),
    "tableaux d une exposition": ("mussorgsky", "ravel"),
    "botschaft": ("cornelius",),
    "sonate pour piano et violoncelle": ("chopin",),
    "lindenbaum": ("schubert",),
}


def normalize_ascii(text: Any) -> str:
    """NFKD ASCII-folded lowercase alphanumeric normalization."""
    if text is None:
        return ""
    s = str(text).translate(_TRANSLIT_MAP)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def strip_stopwords(norm_text: str) -> str:
    """Remove common multilingual title stopwords from an already-normalized string."""
    if not norm_text:
        return ""
    toks = [t for t in norm_text.split() if t not in _TITLE_STOPWORDS]
    return " ".join(toks)


def _norm_id_token(text: Any) -> str:
    """Lowercase ASCII alphanumeric-hyphen normalization for IDs and stems."""
    if text is None:
        return ""
    s = str(text).translate(_TRANSLIT_MAP)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = _EXT_RE.sub("", s.strip().lower())
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s


def damerau_levenshtein_similarity(a: str, b: str, min_sim: float = 0.0) -> float:
    """Normalized optimal-string-alignment (Damerau-Levenshtein) similarity in [0, 1].

    When ``min_sim > 0.0``, applies exact mathematical lower-bound pruning
    (length ratio, character multiset overlap, and per-row DP floor) and returns
    ``0.0`` whenever the true similarity is guaranteed ``< min_sim``.
    """
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    max_len = la if la >= lb else lb
    max_dist: Optional[int] = None
    if min_sim > 0.0:
        max_dist = int(math.floor((1.0 - min_sim) * max_len + 1e-9))
        if abs(la - lb) > max_dist:
            return 0.0
        # Exact character-multiset upper bound: every unmatched char requires >= 1 edit
        common = 0
        for ch in set(a):
            cb = b.count(ch)
            if cb:
                ca = a.count(ch)
                common += ca if ca < cb else cb
        if (max_len - common) > max_dist:
            return 0.0
    # Fast DP matrix
    prev2: List[int] = []
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ai = a[i - 1]
        row_min = i
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            best = prev1[j] + 1  # deletion
            ins = curr[j - 1] + 1
            if ins < best:
                best = ins
            sub = prev1[j - 1] + cost
            if sub < best:
                best = sub
            if (
                i > 1
                and j > 1
                and ai == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                trans = prev2[j - 2] + 1
                if trans < best:
                    best = trans
            curr[j] = best
            if best < row_min:
                row_min = best
        if max_dist is not None and row_min > max_dist:
            return 0.0
        prev2 = prev1
        prev1 = curr
    dist = prev1[lb]
    return 1.0 - (dist / max_len)


def char_ngrams(text: str, n: int = 3) -> FrozenSet[str]:
    """Return character n-grams (without spaces removed, or compact) for fuzzy Jaccard."""
    if not text:
        return frozenset()
    if len(text) < n:
        return frozenset((text,))
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


def char_3gram_jaccard(a: str, b: str) -> float:
    """Character 3-gram Jaccard similarity in [0, 1]."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ga = char_ngrams(a, 3)
    gb = char_ngrams(b, 3)
    if not ga or not gb:
        return 0.0
    inter = len(ga & gb)
    if inter == 0:
        return 0.0
    return inter / len(ga | gb)


def token_set_overlap(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
    """Token-set overlap F1 allowing single-word typo tolerance (DL >= 0.85 for len>=5)."""
    sa = [t for t in dict.fromkeys(tokens_a) if t]
    sb = [t for t in dict.fromkeys(tokens_b) if t]
    if not sa or not sb:
        return 0.0
    set_b = set(sb)
    matched = 0.0
    used_b: Set[str] = set()
    for ta in sa:
        if ta in set_b and ta not in used_b:
            matched += 1.0
            used_b.add(ta)
            continue
        if len(ta) >= 5:
            best_sim = 0.0
            best_tb = ""
            for tb in sb:
                if tb in used_b or len(tb) < 5:
                    continue
                sim = damerau_levenshtein_similarity(ta, tb, min_sim=0.85)
                if sim > best_sim:
                    best_sim = sim
                    best_tb = tb
            if best_sim >= 0.85 and best_tb:
                matched += best_sim
                used_b.add(best_tb)
    if matched <= 0.0:
        return 0.0
    return (2.0 * matched) / (len(sa) + len(sb))


def _canonicalize_composer_token(tok: str) -> str:
    if not tok:
        return ""
    if tok in _COMPOSER_CANON_MAP:
        return _COMPOSER_CANON_MAP[tok]
    # Generic Slavic -ov / -off normalization (len >= 6)
    if len(tok) >= 6 and tok.endswith("off"):
        cand = tok[:-3] + "ov"
        if cand in _COMPOSER_CANON_MAP:
            return _COMPOSER_CANON_MAP[cand]
    return tok


def _extract_composer_surnames(raw_composer: str) -> List[str]:
    norm = normalize_ascii(raw_composer)
    if not norm:
        return []
    toks = [t for t in norm.split() if len(t) >= 3 and t not in _COMPOSER_FIRST_NAMES]
    if not toks:
        toks = [t for t in norm.split() if len(t) >= 3]
    out: List[str] = []
    for t in toks:
        c = _canonicalize_composer_token(t)
        if c not in out:
            out.append(c)
        if t not in out:
            out.append(t)
    return out


# Catalog key regexes (applied on NFKD-folded lowercase text)
_BWV_RE = re.compile(r"\bbwv[\s._-]*0*(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_KV_RE = re.compile(r"\bkv?[\s._-]*0*(\d{1,4}[a-z]?)\b", re.IGNORECASE)
_OP_NO_RE = re.compile(
    r"\b(?:op|opus)[\s._-]*0*(\d+)(?:[\s._-]*(?:no|nr|n)[\s._-]*0*(\d+))?\b",
    re.IGNORECASE,
)
_OP_COMPACT_RE = re.compile(r"\bop0*(\d+)n0*(\d+)\b", re.IGNORECASE)
_D_NUM_RE = re.compile(r"(?:^|[\s._/-])d(?:\.|\s*[\s._-])\s*0*(\d{2,4}[a-z]?)\b", re.IGNORECASE)
_HOB_RE = re.compile(
    r"\bhob[\s._-]*([ivx]+)[\s.:/_-]*0*(\d+)\b", re.IGNORECASE
)
_WORK_NO_RE = re.compile(
    r"\b(?:no|nr|symphony|sonata|quartet|concertino|study|chart)[\s._-]*(?:no[\s._-]*)?(\d{1,3})\b",
    re.IGNORECASE,
)


def extract_catalog_keys(text: str) -> Tuple[FrozenSet[Tuple[str, ...]], FrozenSet[str]]:
    """Extract canonical catalog keys and explicit sub-numbers for conflict guards."""
    if not text:
        return frozenset(), frozenset()
    s = unicodedata.normalize("NFKD", str(text).translate(_TRANSLIT_MAP))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()

    keys: Set[Tuple[str, ...]] = set()
    sub_nums: Set[str] = set()

    for m in _BWV_RE.finditer(s):
        num = m.group(1)
        keys.add(("bwv", num))
        if "." in num:
            keys.add(("bwv_base", num.split(".", 1)[0]))
        sub_nums.add(f"bwv:{num}")

    for m in _KV_RE.finditer(s):
        num = m.group(1)
        keys.add(("k", num))
        sub_nums.add(f"k:{num}")

    for m in _OP_NO_RE.finditer(s):
        op_n = m.group(1)
        no_n = m.group(2)
        keys.add(("op", op_n))
        if no_n:
            keys.add(("op_no", op_n, no_n))
            sub_nums.add(f"op:{op_n}:{no_n}")
        else:
            sub_nums.add(f"op:{op_n}")

    for m in _OP_COMPACT_RE.finditer(s):
        op_n, no_n = m.group(1), m.group(2)
        keys.add(("op", op_n))
        keys.add(("op_no", op_n, no_n))
        sub_nums.add(f"op:{op_n}:{no_n}")

    for m in _D_NUM_RE.finditer(s):
        num = m.group(1)
        keys.add(("d", num))
        sub_nums.add(f"d:{num}")

    for m in _HOB_RE.finditer(s):
        roman, num = m.group(1).lower(), m.group(2)
        keys.add(("hob", roman, num))
        sub_nums.add(f"hob:{roman}:{num}")

    for m in _WORK_NO_RE.finditer(s):
        sub_nums.add(f"no:{m.group(1)}")

    return frozenset(keys), frozenset(sub_nums)


def _split_composer_and_title(raw_title: str, raw_composer: str = "") -> Tuple[str, str]:
    """Split combined strings like 'Rachmaninov - Vocalisse' or 'Mozart KV 421'."""
    comp = str(raw_composer or "").strip()
    title = str(raw_title or "").strip()
    if not comp and title:
        for sep in (" -- ", " - ", ": ", " / ", " – ", " — "):
            if sep in title:
                left, right = title.split(sep, 1)
                left_norm = normalize_ascii(left)
                left_toks = left_norm.split()
                if left_toks and (
                    any(_canonicalize_composer_token(t) in _KNOWN_COMPOSERS for t in left_toks)
                    or len(left_toks) <= 3
                ):
                    comp = left.strip()
                    title = right.strip()
                    break
    if not comp and title:
        tnorm = normalize_ascii(title)
        ttoks = tnorm.split()
        # Leading known composer surname, e.g. "Bach Prelude in C" or "Mozart KV 421"
        if ttoks and _canonicalize_composer_token(ttoks[0]) in _KNOWN_COMPOSERS and len(ttoks) >= 2:
            comp = ttoks[0]
            title = " ".join(ttoks[1:])
        else:
            # Check anywhere in title tokens (e.g. "Prelude in G minor Rachmaninoff ...")
            for tok in ttoks:
                ctok = _canonicalize_composer_token(tok)
                if ctok in _KNOWN_COMPOSERS:
                    comp = ctok
                    break
    return comp, title


def _is_generic_only_title(title_norm: str, cat_keys: FrozenSet[Tuple[str, ...]]) -> bool:
    """Return True if a title consists purely of generic musical form/key/instrument words."""
    if cat_keys:
        return False
    toks = [t for t in strip_stopwords(title_norm).split() if t]
    if not toks:
        return True
    non_generic = [
        t for t in toks if t not in _GENERIC_WORK_FORMS and not t.isdigit() and len(t) >= 3
    ]
    return len(non_generic) == 0


def _composers_match(
    row_surnames: Sequence[str], eval_surnames: Sequence[str]
) -> Tuple[bool, float]:
    """Return (matched, score) between row and eval composer surname lists."""
    if not row_surnames or not eval_surnames:
        return False, 0.0
    best = 0.0
    for rs in row_surnames:
        if len(rs) < 3:
            continue
        rs_can = _canonicalize_composer_token(rs)
        for es in eval_surnames:
            if len(es) < 3:
                continue
            es_can = _canonicalize_composer_token(es)
            if rs_can == es_can or rs == es:
                return True, 1.0
            dl = damerau_levenshtein_similarity(rs, es)
            j3 = char_3gram_jaccard(rs, es)
            if dl >= DEFAULT_DL_THRESHOLD or (j3 >= DEFAULT_JACCARD_THRESHOLD and dl >= 0.78):
                score = max(dl, j3)
                if score > best:
                    best = score
    return (best > 0.0), best


def _catalog_keys_match(
    row_keys: FrozenSet[Tuple[str, ...]],
    row_nums: FrozenSet[str],
    eval_keys: FrozenSet[Tuple[str, ...]],
    eval_nums: FrozenSet[str],
) -> Tuple[bool, bool]:
    """Return (matched, conflict) between two sets of catalog keys."""
    if not row_keys or not eval_keys:
        # Check sub-number conflict even without full catalog keys (e.g. "no:1" vs "no:2")
        r_nos = {x for x in row_nums if x.startswith("no:")}
        e_nos = {x for x in eval_nums if x.startswith("no:")}
        if r_nos and e_nos and not (r_nos & e_nos):
            return False, True
        return False, False

    # Check exact conflicts per prefix
    for prefix in ("bwv", "k", "d"):
        r_vals = {k[1] for k in row_keys if k[0] == prefix}
        e_vals = {k[1] for k in eval_keys if k[0] == prefix}
        if r_vals and e_vals:
            if r_vals & e_vals:
                return True, False
            return False, True

    # Hob conflict/match
    r_hobs = {k for k in row_keys if k[0] == "hob"}
    e_hobs = {k for k in eval_keys if k[0] == "hob"}
    if r_hobs and e_hobs:
        if r_hobs & e_hobs:
            return True, False
        return False, True

    # Opus + No handling: op_no (18, 1) must not match op_no (18, 2),
    # whereas bare ("op", 20) in eval matches ("op_no", 20, 3) when entire op.20 is blocked.
    r_op_nos = {k for k in row_keys if k[0] == "op_no"}
    e_op_nos = {k for k in eval_keys if k[0] == "op_no"}
    r_ops = {k[1] for k in row_keys if k[0] == "op"}
    e_ops = {k[1] for k in eval_keys if k[0] == "op"}
    if r_ops and e_ops:
        if not (r_ops & e_ops):
            return False, True
        if r_op_nos and e_op_nos:
            if r_op_nos & e_op_nos:
                return True, False
            # Same op number, different explicit No. -> conflict!
            return False, True
        return True, False

    return False, False


# ---------------------------------------------------------------------------
# Layer 1 ID & Hash Extraction Regexes
# ---------------------------------------------------------------------------

_SHA256_RE = re.compile(r"(?<![0-9a-f])([0-9a-f]{64})(?![0-9a-f])", re.IGNORECASE)
_SHA16_RE = re.compile(r"(?<![0-9a-f])([0-9a-f]{16})(?![0-9a-f])", re.IGNORECASE)
_OPENSCORE_RE = re.compile(r"(?<![a-z0-9])((?:lc|sq)\d{4,10})(?![a-z0-9])", re.IGNORECASE)
_PDMX_CASE_RE = re.compile(r"(?<![A-Za-z0-9])(Qm[1-9A-HJ-NP-Za-km-z]{44})(?![A-Za-z0-9])")
_PDMX_LOW_RE = re.compile(r"(?<![a-z0-9])(qm[a-z0-9]{44})(?![a-z0-9])")
_GALLICA_RE = re.compile(r"(?<![a-z0-9])(btv1b[0-9a-z]+)(?![a-z0-9])", re.IGNORECASE)
_RISM_EXPLICIT_RE = re.compile(
    r"(?:rism[_:-]+(?:[a-z-]+[_:-]+)?|slub[-_]dresden[_-]|e[-_]manuscripta[_-]|"
    r"fleet[-_]\d{2}[-_][a-z]+[-_])([0-9a-z-]{5,})",
    re.IGNORECASE,
)
_GENERIC_PAGE_STEM_RE = re.compile(r"^(?:p|c|page|img|scan)[_-]?\d{1,5}$", re.IGNORECASE)
_STEM_VAR_SUFFIX_RE = re.compile(
    r"(?:[-_](?:photo|clean|degraded|phone|deg|bekern)|[-_](?:p|s|c|v)\d+)$",
    re.IGNORECASE,
)
_RISM_DIGITS_RE = re.compile(r"(?<!\d)(\d{7,12})(?!\d)")


def _strip_stem_variants(stem: str) -> str:
    s = _norm_id_token(stem)
    while s:
        nxt = _STEM_VAR_SUFFIX_RE.sub("", s)
        if nxt == s:
            break
        s = nxt
    return s


# ---------------------------------------------------------------------------
# Layer 3: Symbolic Musical Content Fingerprinting (pd10 + p12)
# ---------------------------------------------------------------------------

_BEKERN_DUR_QUARTER: Dict[str, float] = {
    "breve": 8.0,
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
    "128th": 0.03125,
}
_BEKERN_DURS: FrozenSet[str] = frozenset(_BEKERN_DUR_QUARTER.keys())
_BEKERN_STEPS: Dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}
_BEKERN_ALTERS: Dict[str, int] = {
    "a-2": -2,
    "a-1": -1,
    "a0": 0,
    "a1": 1,
    "a2": 2,
}
_BEKERN_BAR_CLOSING: FrozenSet[str] = frozenset(
    {"bar", "bar-double", "bar-light-heavy", "bar-repeat-right"}
)
_BEKERN_SPAN_OPENS: FrozenSet[str] = frozenset(
    {"<sys_lyr>", "<harm>", "<tempo>", "<dir>", "<reh>", "<fb>", "<part_name>", "<score_meta>"}
)


def _canonical_dur_ticks24(dur_q: float) -> int:
    """Convert quarter-note duration to canonical 24-TPQ integer ticks."""
    if dur_q <= 0.0 or not math.isfinite(dur_q):
        return 0
    return max(1, int(round(dur_q * 24.0)))


def _collapse_onset_skyline(
    events: Sequence[Tuple[int, int, int]]
) -> List[Tuple[int, int]]:
    """Keep highest MIDI pitch per distinct onset_ticks24 -> [(midi, dur_ticks24)]."""
    by_onset: Dict[int, Tuple[int, int]] = {}
    for onset_t, midi, dur_t in events:
        prev = by_onset.get(onset_t)
        if prev is None or midi > prev[0]:
            by_onset[onset_t] = (midi, dur_t)
    return [by_onset[k] for k in sorted(by_onset.keys())]


def extract_note_streams_from_bekern(
    bekern_data: Union[str, Sequence[str]],
) -> List[List[Tuple[int, int]]]:
    """Extract per-(staff, voice) skyline note streams [(midi, dur_ticks24), ...].

    Supports ``v1``, ``v2a``, and ``<schema:full>`` tokens, strips Layer-3
    ``<...> </text_span>`` text blocks, ignores grace notes, handles ``<chord>``
    / ``chord``, and concatenates matching ``(staff, voice)`` streams across
    ``<sys>`` boundaries so layout/system-break differences never hide overlap.
    """
    if isinstance(bekern_data, str):
        s_stripped = bekern_data.strip()
        if (
            s_stripped
            and len(s_stripped) < 300
            and "\n" not in s_stripped
            and " " not in s_stripped
            and (s_stripped.endswith(".txt") or s_stripped.endswith(".bekern") or "/" in s_stripped or "\\" in s_stripped)
        ):
            p = Path(s_stripped)
            if p.is_file():
                s_stripped = p.read_text(encoding="utf-8", errors="ignore")
        systems_toks = [
            part.split()
            for part in re.split(r"(?:^|\s)<sys>(?=\s|$)", s_stripped)
            if part.strip()
        ]
    else:
        systems_toks = []
        for item in bekern_data:
            s = str(item or "").strip()
            if not s:
                continue
            # Item may be a path to a .txt/.bekern file or inline tokens
            if (
                len(s) < 300
                and "\n" not in s
                and " " not in s
                and (s.endswith(".txt") or s.endswith(".bekern") or "/" in s or "\\" in s)
            ):
                p = Path(s)
                if p.is_file():
                    s = p.read_text(encoding="utf-8", errors="ignore")
                else:
                    continue
            for part in re.split(r"(?:^|\s)<sys>(?=\s|$)", s):
                if part.strip():
                    systems_toks.append(part.split())

    merged_streams: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)

    for toks in systems_toks:
        n = len(toks)
        i = 0
        staff_idx = 0
        voice_idx = 1
        cur_onset = 0
        last_onset = 0
        measure_start = 0
        measure_end = 0
        pending_chord = False
        pending_grace = False
        in_text_span = False
        # Per-measure events keyed by (staff_idx, voice_idx)
        measure_events: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = defaultdict(list)

        def _flush_measure() -> None:
            nonlocal measure_events, measure_start, measure_end, cur_onset, last_onset
            nonlocal staff_idx, voice_idx, pending_chord, pending_grace
            for sv_key, evs in measure_events.items():
                merged_streams[sv_key].extend(_collapse_onset_skyline(evs))
            measure_events = defaultdict(list)
            staff_idx = 0
            voice_idx = 1
            measure_start = 0
            measure_end = 0
            cur_onset = 0
            last_onset = 0
            pending_chord = False
            pending_grace = False

        while i < n:
            tok = toks[i]
            if in_text_span:
                if tok in ("</text_span>", "</prev_state>", "</score_meta>"):
                    in_text_span = False
                i += 1
                continue

            if tok in _BEKERN_SPAN_OPENS or tok == "<prev_state>":
                in_text_span = True
                i += 1
                continue
            if tok == "<transpose>":
                i += 3
                continue
            if tok == "<multirest>":
                i += 2
                continue
            if tok == "<part_name>":
                in_text_span = True
                i += 1
                continue
            if tok in _BEKERN_BAR_CLOSING:
                _flush_measure()
                i += 1
                continue
            if tok == "bar-repeat-left":
                if measure_events:
                    _flush_measure()
                i += 1
                continue
            if tok == "<staff>":
                staff_idx += 1
                voice_idx = 1
                cur_onset = measure_start
                last_onset = measure_start
                pending_chord = False
                pending_grace = False
                i += 1
                continue
            if tok.startswith("voice-"):
                try:
                    v = int(tok[6:])
                    if v >= 1:
                        voice_idx = v
                except ValueError:
                    pass
                cur_onset = measure_start
                last_onset = measure_start
                pending_chord = False
                pending_grace = False
                i += 1
                continue
            if tok in ("<chord>", "chord"):
                pending_chord = True
                i += 1
                continue
            if tok in ("grace", "<grace>"):
                pending_grace = True
                i += 1
                continue
            if tok == "bar-rest":
                pending_chord = False
                pending_grace = False
                i += 1
                continue
            if tok == "rest":
                pending_chord = False
                pending_grace = False
                dur_q = 1.0
                adv = 1
                if i + 1 < n and toks[i + 1] in _BEKERN_DURS:
                    dur_q = _BEKERN_DUR_QUARTER[toks[i + 1]]
                    adv = 2
                    dots = 0
                    while i + adv < n and toks[i + adv] == "dot":
                        dots += 1
                        adv += 1
                    if dots == 1:
                        dur_q *= 1.5
                    elif dots >= 2:
                        dur_q *= 1.75
                dur_t = _canonical_dur_ticks24(dur_q)
                cur_onset += dur_t
                if cur_onset > measure_end:
                    measure_end = cur_onset
                i += adv
                continue

            if tok in _BEKERN_DURS:
                base_dur = _BEKERN_DUR_QUARTER[tok]
                j = i + 1
                dots = 0
                while j < n and toks[j] == "dot":
                    dots += 1
                    j += 1
                if (
                    j + 1 < n
                    and toks[j] in _BEKERN_STEPS
                    and toks[j + 1].lstrip("-").isdigit()
                ):
                    step = toks[j]
                    try:
                        octave = int(toks[j + 1])
                    except ValueError:
                        i += 1
                        continue
                    j += 2
                    alt = 0
                    if j < n and toks[j] in _BEKERN_ALTERS:
                        alt = _BEKERN_ALTERS[toks[j]]
                        j += 1
                    while j < n and toks[j] == "dot":
                        dots += 1
                        j += 1
                    dur_q = base_dur * (1.75 if dots >= 2 else (1.5 if dots == 1 else 1.0))
                    dur_t = _canonical_dur_ticks24(dur_q)
                    midi = (octave + 1) * 12 + _BEKERN_STEPS[step] + alt
                    if pending_grace:
                        pending_grace = False
                        pending_chord = False
                        i = j
                        continue
                    if pending_chord:
                        onset_t = last_onset
                    else:
                        onset_t = cur_onset
                        last_onset = cur_onset
                        cur_onset += dur_t
                        if cur_onset > measure_end:
                            measure_end = cur_onset
                    pending_chord = False
                    measure_events[(staff_idx, voice_idx)].append((onset_t, midi, dur_t))
                    i = j
                    continue
                pending_grace = False
                pending_chord = False
            i += 1

        if measure_events:
            _flush_measure()

    return [merged_streams[k] for k in sorted(merged_streams.keys()) if merged_streams[k]]


def _strip_ns(tag: str) -> str:
    idx = tag.rfind("}")
    return tag[idx + 1 :] if idx != -1 else tag


def _load_xml_root(path_or_bytes: Union[str, Path, bytes]) -> Optional[ET.Element]:
    try:
        if isinstance(path_or_bytes, bytes):
            return ET.fromstring(path_or_bytes)
        p = Path(path_or_bytes)
        if not p.is_file():
            return None
        low = p.name.lower()
        if low.endswith(".mxl"):
            with zipfile.ZipFile(p, "r") as zf:
                target: Optional[str] = None
                if "META-INF/container.xml" in zf.namelist():
                    croot = ET.fromstring(zf.read("META-INF/container.xml"))
                    for el in croot.iter():
                        if _strip_ns(el.tag) == "rootfile" and "full-path" in el.attrib:
                            target = el.attrib["full-path"]
                            break
                if not target or target not in zf.namelist():
                    for name in zf.namelist():
                        nl = name.lower()
                        if not nl.startswith("meta-inf/") and (
                            nl.endswith(".xml") or nl.endswith(".musicxml")
                        ):
                            target = name
                            break
                if not target:
                    return None
                return ET.fromstring(zf.read(target))
        if low.endswith(".gz"):
            with gzip.open(p, "rb") as gz:
                return ET.fromstring(gz.read())
        return ET.parse(p).getroot()
    except Exception:
        return None


def _extract_from_mscx_root(root: ET.Element) -> List[List[Tuple[int, int]]]:
    """Extract note streams from MuseScore .mscx XML."""
    dur_map = {
        "breve": 8.0,
        "whole": 4.0,
        "half": 2.0,
        "quarter": 1.0,
        "eighth": 0.5,
        "16th": 0.25,
        "32nd": 0.125,
        "64th": 0.0625,
        "128th": 0.03125,
    }
    streams: List[List[Tuple[int, int]]] = []
    for staff in root.iter():
        if _strip_ns(staff.tag) != "Staff":
            continue
        if not any(_strip_ns(ch.tag) == "Measure" for ch in staff):
            continue
        voice_streams: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for measure in staff:
            if _strip_ns(measure.tag) != "Measure":
                continue
            for v_idx, voice_el in enumerate(
                [ch for ch in measure if _strip_ns(ch.tag) == "voice"], start=1
            ):
                onset_t = 0
                events: List[Tuple[int, int, int]] = []
                for ch in voice_el:
                    tag = _strip_ns(ch.tag)
                    if tag not in ("Chord", "Rest"):
                        continue
                    dur_type = "quarter"
                    dots = 0
                    is_grace = False
                    pitches: List[int] = []
                    for sub in ch:
                        stag = _strip_ns(sub.tag)
                        if stag == "durationType" and sub.text:
                            dur_type = sub.text.strip().lower()
                        elif stag == "dots" and sub.text:
                            try:
                                dots = int(sub.text.strip())
                            except ValueError:
                                pass
                        elif stag.startswith("grace"):
                            is_grace = True
                        elif stag == "Note":
                            for nsub in sub:
                                if _strip_ns(nsub.tag) == "pitch" and nsub.text:
                                    try:
                                        pitches.append(int(nsub.text.strip()))
                                    except ValueError:
                                        pass
                    base = dur_map.get(dur_type, 1.0)
                    dur_q = base * (1.75 if dots >= 2 else (1.5 if dots == 1 else 1.0))
                    dur_t = _canonical_dur_ticks24(dur_q)
                    if tag == "Chord" and pitches and not is_grace:
                        for mp in pitches:
                            events.append((onset_t, mp, dur_t))
                    if not is_grace:
                        onset_t += dur_t
                if events:
                    voice_streams[v_idx].extend(_collapse_onset_skyline(events))
        for vk in sorted(voice_streams.keys()):
            if voice_streams[vk]:
                streams.append(voice_streams[vk])
    return streams


def extract_note_streams_from_musicxml(
    path_or_bytes: Union[str, Path, bytes],
) -> List[List[Tuple[int, int]]]:
    """Extract per-(part, staff, voice) skyline note streams [(midi, dur_ticks24)]."""
    root = _load_xml_root(path_or_bytes)
    if root is None:
        return []
    if _strip_ns(root.tag) == "museScore":
        return _extract_from_mscx_root(root)

    parts = [ch for ch in root if _strip_ns(ch.tag) == "part"]
    if not parts:
        parts = [el for el in root.iter() if _strip_ns(el.tag) == "part"]

    streams: List[List[Tuple[int, int]]] = []
    for part in parts:
        divisions = Fraction(1)
        voice_streams: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)

        for measure in part:
            if _strip_ns(measure.tag) != "measure":
                continue
            cursor = Fraction(0)
            last_onset = Fraction(0)
            measure_end = Fraction(0)
            m_events: Dict[Tuple[str, str], List[Tuple[int, int, int]]] = defaultdict(list)

            for child in measure:
                tag = _strip_ns(child.tag)
                if tag == "attributes":
                    for sub in child:
                        if _strip_ns(sub.tag) == "divisions" and sub.text:
                            try:
                                d = Fraction(sub.text.strip())
                                if d > 0:
                                    divisions = d
                            except (ValueError, ZeroDivisionError):
                                pass
                elif tag == "backup":
                    for sub in child:
                        if _strip_ns(sub.tag) == "duration" and sub.text:
                            try:
                                d = Fraction(sub.text.strip())
                                if d >= 0:
                                    cursor = max(Fraction(0), cursor - (d / divisions))
                                    last_onset = cursor
                            except (ValueError, ZeroDivisionError):
                                pass
                elif tag == "forward":
                    for sub in child:
                        if _strip_ns(sub.tag) == "duration" and sub.text:
                            try:
                                d = Fraction(sub.text.strip())
                                if d >= 0:
                                    cursor += d / divisions
                                    last_onset = cursor
                                    if cursor > measure_end:
                                        measure_end = cursor
                            except (ValueError, ZeroDivisionError):
                                pass
                elif tag == "note":
                    is_grace = False
                    is_chord = False
                    is_rest = False
                    dur_val: Optional[Fraction] = None
                    step = ""
                    octave: Optional[int] = None
                    alter = 0
                    staff = "1"
                    voice = "1"

                    for sub in child:
                        stag = _strip_ns(sub.tag)
                        if stag == "grace":
                            is_grace = True
                        elif stag == "chord":
                            is_chord = True
                        elif stag == "rest":
                            is_rest = True
                        elif stag == "duration" and sub.text and not is_grace:
                            try:
                                dur_val = Fraction(sub.text.strip())
                            except (ValueError, ZeroDivisionError):
                                pass
                        elif stag == "staff" and sub.text and sub.text.strip():
                            staff = sub.text.strip()
                        elif stag == "voice" and sub.text and sub.text.strip():
                            voice = sub.text.strip()
                        elif stag == "pitch":
                            for psub in sub:
                                ptag = _strip_ns(psub.tag)
                                if ptag == "step" and psub.text:
                                    step = psub.text.strip().upper()
                                elif ptag == "octave" and psub.text:
                                    try:
                                        octave = int(psub.text.strip())
                                    except ValueError:
                                        pass
                                elif ptag == "alter" and psub.text:
                                    try:
                                        alter = int(round(Fraction(psub.text.strip())))
                                    except (ValueError, ZeroDivisionError):
                                        pass

                    dur_q = (dur_val / divisions) if (dur_val is not None and not is_grace) else Fraction(0)
                    if is_chord:
                        onset = last_onset
                    else:
                        onset = cursor
                        last_onset = cursor
                        cursor += dur_q
                        if cursor > measure_end:
                            measure_end = cursor

                    if is_grace or is_rest or octave is None or step not in _BEKERN_STEPS:
                        continue
                    midi = (octave + 1) * 12 + _BEKERN_STEPS[step] + alter
                    onset_t = int(round(float(onset) * 24.0))
                    dur_t = _canonical_dur_ticks24(float(dur_q))
                    m_events[(staff, voice)].append((onset_t, midi, dur_t))

            for sv_key, evs in m_events.items():
                voice_streams[sv_key].extend(_collapse_onset_skyline(evs))

        for sv_key in sorted(voice_streams.keys()):
            if voice_streams[sv_key]:
                streams.append(voice_streams[sv_key])

    return streams


def compute_pd10_hashes(streams: Sequence[Sequence[Tuple[int, int]]]) -> List[str]:
    """Compute 10-note ``(pitch, dur_ticks24)`` blake2b-64 hex shingle hashes."""
    hashes: List[str] = []
    seen: Set[str] = set()
    for stream in streams:
        n = len(stream)
        if n < 10:
            continue
        for start in range(n - 9):
            win = stream[start : start + 10]
            payload = "|".join(f"{m}@{d}" for m, d in win)
            h = hashlib.blake2b(f"pd10:{payload}".encode("ascii"), digest_size=8).hexdigest()
            if h not in seen:
                seen.add(h)
                hashes.append(h)
    return hashes


def compute_p12_hashes(streams: Sequence[Sequence[Tuple[int, int]]]) -> List[str]:
    """Compute 12-note pitch-contour interval blake2b-64 hex shingle hashes."""
    hashes: List[str] = []
    seen: Set[str] = set()
    for stream in streams:
        n = len(stream)
        if n < 12:
            continue
        intervals = [stream[k + 1][0] - stream[k][0] for k in range(n - 1)]
        for start in range(n - 11):
            win = intervals[start : start + 11]
            # Skip degenerate constant-pitch repeats (0,0,...,0) to prevent false positives
            if not any(win):
                continue
            payload = ",".join(str(d) for d in win)
            h = hashlib.blake2b(f"p12:{payload}".encode("ascii"), digest_size=8).hexdigest()
            if h not in seen:
                seen.add(h)
                hashes.append(h)
    return hashes


# ---------------------------------------------------------------------------
# Layer 4: Perceptual Image Hashing (dhash64 + phash_dct)
# ---------------------------------------------------------------------------


def compute_dhash64(img_path: Union[str, Path]) -> Optional[str]:
    """Compute 64-bit horizontal difference hash (16 hex chars) matching audit_hw_variance."""
    if Image is None:
        return None
    p = Path(img_path)
    if not p.is_file():
        return None
    try:
        with Image.open(p) as im:
            g = im.convert("L").resize((9, 8))
            px = list(g.get_flattened_data() if hasattr(g, "get_flattened_data") else g.getdata())
        bits = 0
        for r in range(8):
            off = r * 9
            for c in range(8):
                bits = (bits << 1) | (1 if px[off + c] > px[off + c + 1] else 0)
        return f"{bits:016x}"
    except Exception:
        return None


def compute_phash_dct(img_path: Union[str, Path]) -> Optional[str]:
    """Compute 64-bit 2D-DCT perceptual hash (16 hex chars) over 32x32 grayscale."""
    if Image is None:
        return None
    p = Path(img_path)
    if not p.is_file():
        return None
    try:
        with Image.open(p) as im:
            g = im.convert("L").resize((32, 32))
            if np is not None:
                arr = np.asarray(g, dtype=np.float64)
                n = 32
                k = np.arange(8, dtype=np.float64)[:, None]
                x = np.arange(n, dtype=np.float64)[None, :]
                c = np.cos((math.pi / n) * (x + 0.5) * k)
                dct = (c @ arr) @ c.T
                low = dct[:8, :8].flatten()
            else:
                px = list(g.get_flattened_data() if hasattr(g, "get_flattened_data") else g.getdata())
                mat = [px[r * 32 : (r + 1) * 32] for r in range(32)]
                cos_t = [
                    [math.cos((math.pi / 32.0) * (x + 0.5) * k) for x in range(32)]
                    for k in range(8)
                ]
                tmp = [
                    [
                        sum(mat[r][x] * cos_t[u][x] for x in range(32))
                        for u in range(8)
                    ]
                    for r in range(32)
                ]
                low = []
                for v in range(8):
                    for u in range(8):
                        low.append(sum(tmp[r][u] * cos_t[v][r] for r in range(32)))
        ac = [float(v) for v in low[1:]]
        s_ac = sorted(ac)
        med = s_ac[len(s_ac) // 2]
        bits = 0
        for idx, val in enumerate(low):
            # Include all 64 bits relative to AC median
            if idx == 0:
                bit = 1 if float(val) > med * 64.0 else 0
            else:
                bit = 1 if float(val) > med else 0
            bits = (bits << 1) | bit
        return f"{bits:016x}"
    except Exception:
        return None


def _parse_hex64(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, int) and not isinstance(val, bool) and 0 <= val < (1 << 64):
        return val
    s = str(val).strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    if len(s) == 16 and all(ch in "0123456789abcdef" for ch in s):
        return int(s, 16)
    return None


def _is_low_entropy_hash64(h_int: int) -> bool:
    """Detect degenerate blank-paper / all-constant 64-bit hashes."""
    pop = h_int.bit_count()
    if pop < 6 or pop > 58:
        return True
    # Count bit transitions
    transitions = (h_int ^ (h_int >> 1)).bit_count()
    return transitions <= 4


# ---------------------------------------------------------------------------
# Internal Eval Index Entry
# ---------------------------------------------------------------------------


@dataclass
class _EvalEntry:
    eval_pack: str
    eval_page_id: str
    composer_aliases: Tuple[str, ...] = ()
    composer_surnames: Tuple[str, ...] = ()
    title_aliases: Tuple[str, ...] = ()
    title_norms: Tuple[str, ...] = ()
    title_stripped: Tuple[str, ...] = ()
    title_tokens: Tuple[Tuple[str, ...], ...] = ()
    title_3grams: Tuple[FrozenSet[str], ...] = ()
    title_is_ambiguous: bool = False
    title_is_generic_only: bool = False
    catalog_keys: FrozenSet[Tuple[str, ...]] = frozenset()
    work_nums: FrozenSet[str] = frozenset()
    pd10_hashes: FrozenSet[str] = frozenset()
    p12_hashes: FrozenSet[str] = frozenset()
    dhash64_ints: Tuple[int, ...] = ()
    phash_dct_ints: Tuple[int, ...] = ()


# ---------------------------------------------------------------------------
# EvalOverlapCleaner
# ---------------------------------------------------------------------------


class EvalOverlapCleaner:
    """5-layer eval contamination detector and atomic JSONL cleaner."""

    def __init__(
        self,
        entries: Sequence[_EvalEntry],
        *,
        loaded_manifests: Sequence[str] = (),
        image_sha256_idx: Optional[Dict[str, Tuple[str, str]]] = None,
        source_sha256_idx: Optional[Dict[str, Tuple[str, str]]] = None,
        sha16_idx: Optional[Dict[str, Tuple[str, str]]] = None,
        openscore_idx: Optional[Dict[str, Tuple[str, str]]] = None,
        pdmx_idx: Optional[Dict[str, Tuple[str, str]]] = None,
        rism_idx: Optional[Dict[str, Tuple[str, str]]] = None,
        nifc_idx: Optional[Dict[str, Tuple[str, str]]] = None,
        gallica_idx: Optional[Dict[str, Tuple[str, str]]] = None,
        stem_idx: Optional[Dict[str, Tuple[str, str]]] = None,
        dl_threshold: float = DEFAULT_DL_THRESHOLD,
        jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
        pd10_min_shared: int = DEFAULT_PD10_MIN_SHARED,
        containment_min: float = DEFAULT_CONTAINMENT_MIN,
        dhash_max_hamming: int = DEFAULT_DHASH_MAX_HAMMING,
        phash_dct_max_hamming: int = DEFAULT_PHASH_DCT_MAX_HAMMING,
    ) -> None:
        self.entries: List[_EvalEntry] = list(entries)
        self.loaded_manifests: List[str] = list(loaded_manifests)
        self.dl_threshold = dl_threshold
        self.jaccard_threshold = jaccard_threshold
        self.pd10_min_shared = pd10_min_shared
        self.containment_min = containment_min
        self.dhash_max_hamming = dhash_max_hamming
        self.phash_dct_max_hamming = phash_dct_max_hamming

        # Layer 1 O(1) lookup tables -> (eval_pack, eval_page_id)
        self.image_sha256_idx: Dict[str, Tuple[str, str]] = image_sha256_idx or {}
        self.source_sha256_idx: Dict[str, Tuple[str, str]] = source_sha256_idx or {}
        self.sha16_idx: Dict[str, Tuple[str, str]] = sha16_idx or {}
        self.openscore_idx: Dict[str, Tuple[str, str]] = openscore_idx or {}
        self.pdmx_idx: Dict[str, Tuple[str, str]] = pdmx_idx or {}
        self.rism_idx: Dict[str, Tuple[str, str]] = rism_idx or {}
        self.nifc_idx: Dict[str, Tuple[str, str]] = nifc_idx or {}
        self.gallica_idx: Dict[str, Tuple[str, str]] = gallica_idx or {}
        self.stem_idx: Dict[str, Tuple[str, str]] = stem_idx or {}

        # Layer 3 inverted indices: hash -> list[entry_idx]
        self.pd10_inv: Dict[str, List[int]] = defaultdict(list)
        self.p12_inv: Dict[str, List[int]] = defaultdict(list)
        for idx, ent in enumerate(self.entries):
            for h in ent.pd10_hashes:
                self.pd10_inv[h].append(idx)
            for h in ent.p12_hashes:
                self.p12_inv[h].append(idx)

        # Layer 2 entries that actually carry metadata/catalog keys
        self._meta_entry_indices: List[int] = [
            idx
            for idx, ent in enumerate(self.entries)
            if ent.title_norms or ent.catalog_keys or ent.composer_surnames
        ]

        # Layer 4 entries with image hashes
        self._img_hash_records: List[Tuple[int, int, Optional[int]]] = []
        for idx, ent in enumerate(self.entries):
            if not ent.dhash64_ints and not ent.phash_dct_ints:
                continue
            if ent.dhash64_ints:
                for pos, dh in enumerate(ent.dhash64_ints):
                    ph = (
                        ent.phash_dct_ints[pos]
                        if pos < len(ent.phash_dct_ints)
                        else (ent.phash_dct_ints[0] if ent.phash_dct_ints else None)
                    )
                    self._img_hash_records.append((idx, dh, ph))
            else:
                for ph in ent.phash_dct_ints:
                    # Only phash_dct present (e.g. legacy vault60 image_phashes)
                    self._img_hash_records.append((idx, -1, ph))

    @classmethod
    def from_manifest(
        cls,
        manifest_path: Optional[Union[str, Path]] = None,
        *,
        fallback_paths: Optional[Sequence[Union[str, Path]]] = None,
        extra_blocklists: Optional[Sequence[Union[str, Path]]] = None,
        dl_threshold: float = DEFAULT_DL_THRESHOLD,
        jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
        pd10_min_shared: int = DEFAULT_PD10_MIN_SHARED,
        containment_min: float = DEFAULT_CONTAINMENT_MIN,
        dhash_max_hamming: int = DEFAULT_DHASH_MAX_HAMMING,
        phash_dct_max_hamming: int = DEFAULT_PHASH_DCT_MAX_HAMMING,
    ) -> "EvalOverlapCleaner":
        """Build cleaner from ``eval_contamination_manifest.json`` or fallback blocklists."""
        builder = _IndexBuilder()
        loaded: List[str] = []

        target = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH
        if target.is_file():
            builder.ingest_file(target)
            loaded.append(str(target))
        else:
            use_fallbacks = (
                manifest_path is None
                or target.name == "eval_contamination_manifest.json"
                or fallback_paths is not None
            )
            if not use_fallbacks:
                raise FileNotFoundError(f"Contamination manifest not found: {target}")
            fb_list: List[Path] = []
            if fallback_paths is not None:
                fb_list.extend(Path(p) for p in fallback_paths)
            else:
                for p in FALLBACK_V03_BLOCKLIST_PATHS:
                    if p.is_file():
                        fb_list.append(p)
                        break
                for p in FALLBACK_VAULT60_BLOCKLIST_PATHS:
                    if p.is_file():
                        fb_list.append(p)
                        break
            for fp in fb_list:
                if fp.is_file():
                    builder.ingest_file(fp)
                    loaded.append(str(fp))

        if extra_blocklists:
            for ep in extra_blocklists:
                p = Path(ep)
                if not p.is_file():
                    raise FileNotFoundError(f"Extra blocklist not found: {p}")
                builder.ingest_file(p)
                loaded.append(str(p))

        return cls(
            builder.entries,
            loaded_manifests=loaded,
            image_sha256_idx=builder.image_sha256_idx,
            source_sha256_idx=builder.source_sha256_idx,
            sha16_idx=builder.sha16_idx,
            openscore_idx=builder.openscore_idx,
            pdmx_idx=builder.pdmx_idx,
            rism_idx=builder.rism_idx,
            nifc_idx=builder.nifc_idx,
            gallica_idx=builder.gallica_idx,
            stem_idx=builder.stem_idx,
            dl_threshold=dl_threshold,
            jaccard_threshold=jaccard_threshold,
            pd10_min_shared=pd10_min_shared,
            containment_min=containment_min,
            dhash_max_hamming=dhash_max_hamming,
            phash_dct_max_hamming=phash_dct_max_hamming,
        )

    def summary(self) -> Dict[str, Any]:
        """Return index counts across all 4 detection layers."""
        return {
            "loaded_manifests": list(self.loaded_manifests),
            "entries": len(self.entries),
            "layer1_image_sha256": len(self.image_sha256_idx),
            "layer1_source_sha256": len(self.source_sha256_idx),
            "layer1_sha16": len(self.sha16_idx),
            "layer1_openscore": len(self.openscore_idx),
            "layer1_pdmx": len(self.pdmx_idx),
            "layer1_rism": len(self.rism_idx),
            "layer1_nifc": len(self.nifc_idx),
            "layer1_gallica": len(self.gallica_idx),
            "layer1_stems": len(self.stem_idx),
            "layer2_metadata_entries": len(self._meta_entry_indices),
            "layer3_pd10_shingles": len(self.pd10_inv),
            "layer3_p12_shingles": len(self.p12_inv),
            "layer4_image_hashes": len(self._img_hash_records),
        }

    # ------------------------------------------------------------------
    # Layer 1 Check
    # ------------------------------------------------------------------

    def _check_layer1(self, row: Mapping[str, Any]) -> Optional[OverlapMatch]:
        # 1a. Exact SHA-256 checks
        img_shas: List[str] = []
        src_shas: List[str] = []
        for k in ("image_sha256", "sha256"):
            v = row.get(k)
            if isinstance(v, str) and len(v.strip()) == 64:
                img_shas.append(v.strip().lower())
        for k in ("source_sha256", "gt_sha256", "canonical_xml_sha256", "orig_sha256"):
            v = row.get(k)
            if isinstance(v, str) and len(v.strip()) == 64:
                src_shas.append(v.strip().lower())
        for nested_k in ("xml_ref", "provenance"):
            sub = row.get(nested_k)
            if isinstance(sub, Mapping):
                for sk in ("sha256", "source_sha256", "canonical_xml_sha256"):
                    v = sub.get(sk)
                    if isinstance(v, str) and len(v.strip()) == 64:
                        src_shas.append(v.strip().lower())

        for h in img_shas:
            hit = self.image_sha256_idx.get(h) or self.source_sha256_idx.get(h)
            if hit:
                return OverlapMatch(1, hit[0], hit[1], f"image_sha256:{h[:16]}", 1.0)
        for h in src_shas:
            hit = self.source_sha256_idx.get(h) or self.image_sha256_idx.get(h)
            if hit:
                return OverlapMatch(1, hit[0], hit[1], f"source_sha256:{h[:16]}", 1.0)

        # 1b. sha16 checks (explicit field, hash prefix, or renamed <sha16>.mxl)
        cand_sha16: List[str] = []
        if isinstance(row.get("sha16"), str):
            cand_sha16.append(row["sha16"].strip().lower())
        for h in img_shas + src_shas:
            cand_sha16.append(h[:16])

        # Gather all ID / path strings from row
        id_strings: List[str] = []
        path_strings: List[str] = []
        for k in (
            "work_id",
            "source_id",
            "page_id",
            "manuscript_id",
            "rism_id",
            "archive_work_id",
            "digital_work_id",
            "slug",
            "group",
            "stem",
            "gallica_ark",
            "ark",
            "openscore_id",
            "pdmx_id",
            "nifc_stem",
        ):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                id_strings.append(v.strip())

        for k in (
            "image",
            "image_path",
            "path",
            "source_image",
            "source_image_orig",
            "orig_image_path",
            "source_score",
            "matched_digital_score_path",
            "work_source_path",
            "image_rel",
        ):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                path_strings.append(v.strip())

        xref = row.get("xml_ref")
        if isinstance(xref, Mapping) and isinstance(xref.get("xml_entry"), str):
            path_strings.append(xref["xml_entry"].strip())
        prov = row.get("provenance")
        if isinstance(prov, Mapping):
            for pk in ("source_id", "source_score", "xml_entry"):
                pv = prov.get(pk)
                if isinstance(pv, str) and pv.strip():
                    path_strings.append(pv.strip())
        strips = row.get("constituent_strips")
        if isinstance(strips, list):
            for st in strips:
                if isinstance(st, Mapping):
                    for sk in ("source_page", "strip_id"):
                        sv = st.get(sk)
                        if isinstance(sv, str) and sv.strip():
                            path_strings.append(sv.strip())

        all_blobs = id_strings + path_strings
        for blob in all_blobs:
            for m in _SHA256_RE.finditer(blob):
                h64 = m.group(1).lower()
                hit = self.source_sha256_idx.get(h64) or self.image_sha256_idx.get(h64)
                if hit:
                    return OverlapMatch(1, hit[0], hit[1], f"sha256:{h64[:16]}", 1.0)
                cand_sha16.append(h64[:16])
            for m in _SHA16_RE.finditer(blob):
                cand_sha16.append(m.group(1).lower())

        for s16 in cand_sha16:
            if len(s16) == 16 and s16 in self.sha16_idx:
                hit = self.sha16_idx[s16]
                return OverlapMatch(1, hit[0], hit[1], f"sha16:{s16}", 1.0)

        # 1c. OpenScore lc*/sq*, PDMX Qm*, Gallica btv1b*, RISM, NIFC stems, file stems
        for blob in all_blobs:
            for m in _OPENSCORE_RE.finditer(blob):
                oid = m.group(1).lower()
                if oid in self.openscore_idx:
                    hit = self.openscore_idx[oid]
                    return OverlapMatch(1, hit[0], hit[1], f"openscore_id:{oid}", 1.0)

            for m in _PDMX_CASE_RE.finditer(blob):
                pid = m.group(1)
                hit = self.pdmx_idx.get(pid) or self.pdmx_idx.get(pid.lower())
                if hit:
                    return OverlapMatch(1, hit[0], hit[1], f"pdmx_id:{pid}", 1.0)
            for m in _PDMX_LOW_RE.finditer(blob.lower()):
                pid = m.group(1)
                if pid in self.pdmx_idx:
                    hit = self.pdmx_idx[pid]
                    return OverlapMatch(1, hit[0], hit[1], f"pdmx_id:{pid}", 1.0)

            for m in _GALLICA_RE.finditer(blob):
                gid = m.group(1).lower()
                if gid in self.gallica_idx:
                    hit = self.gallica_idx[gid]
                    return OverlapMatch(1, hit[0], hit[1], f"gallica_ark:{gid}", 1.0)

            # Check RISM / NIFC / normalized stems on full token and path stem
            parts_to_check = [blob]
            try:
                norm_p = blob.replace("\\", "/")
                if "/" in norm_p:
                    parts_to_check.append(norm_p.rsplit("/", 1)[-1])
            except Exception:
                pass

            for part in parts_to_check:
                norm_tok = _norm_id_token(part)
                if not norm_tok:
                    continue
                if norm_tok in self.rism_idx:
                    hit = self.rism_idx[norm_tok]
                    return OverlapMatch(1, hit[0], hit[1], f"rism_id:{norm_tok}", 1.0)
                if norm_tok in self.nifc_idx:
                    hit = self.nifc_idx[norm_tok]
                    return OverlapMatch(1, hit[0], hit[1], f"nifc_stem:{norm_tok}", 1.0)
                if norm_tok in self.stem_idx:
                    hit = self.stem_idx[norm_tok]
                    return OverlapMatch(1, hit[0], hit[1], f"stem:{norm_tok}", 1.0)

                stripped = _strip_stem_variants(part)
                if stripped and stripped != norm_tok:
                    if stripped in self.rism_idx:
                        hit = self.rism_idx[stripped]
                        return OverlapMatch(1, hit[0], hit[1], f"rism_id:{stripped}", 1.0)
                    if stripped in self.nifc_idx:
                        hit = self.nifc_idx[stripped]
                        return OverlapMatch(1, hit[0], hit[1], f"nifc_stem:{stripped}", 1.0)
                    if stripped in self.stem_idx:
                        hit = self.stem_idx[stripped]
                        return OverlapMatch(1, hit[0], hit[1], f"stem:{stripped}", 1.0)

                # Sub-tokens inside composite strings (e.g. rism_pae_gold_v2_211009089_...)
                for m in _RISM_EXPLICIT_RE.finditer(part):
                    rid = _norm_id_token(m.group(1))
                    if rid and rid in self.rism_idx:
                        hit = self.rism_idx[rid]
                        return OverlapMatch(1, hit[0], hit[1], f"rism_id:{rid}", 1.0)
                    rid_stripped = _strip_stem_variants(part)
                    if rid_stripped and rid_stripped in self.rism_idx:
                        hit = self.rism_idx[rid_stripped]
                        return OverlapMatch(1, hit[0], hit[1], f"rism_id:{rid_stripped}", 1.0)

                if any(k in part.lower() for k in ("rism", "slub", "bsb", "onb", "ppn", "manuscript")):
                    for dm in _RISM_DIGITS_RE.finditer(part):
                        d_tok = dm.group(1)
                        if d_tok in self.rism_idx:
                            hit = self.rism_idx[d_tok]
                            return OverlapMatch(1, hit[0], hit[1], f"rism_id:{d_tok}", 1.0)

                for sub_tok in re.split(r"[\s:/]+", norm_tok):
                    if sub_tok in self.rism_idx:
                        hit = self.rism_idx[sub_tok]
                        return OverlapMatch(1, hit[0], hit[1], f"rism_id:{sub_tok}", 1.0)
                    if sub_tok in self.nifc_idx:
                        hit = self.nifc_idx[sub_tok]
                        return OverlapMatch(1, hit[0], hit[1], f"nifc_stem:{sub_tok}", 1.0)

        # Direct explicit rism_id numeric check (e.g. rism_id="211009089")
        for rk in ("rism_id", "manuscript_id", "archive_work_id"):
            rv = row.get(rk)
            if isinstance(rv, (str, int)) and str(rv).strip():
                rn = _norm_id_token(rv)
                if rn in self.rism_idx:
                    hit = self.rism_idx[rn]
                    return OverlapMatch(1, hit[0], hit[1], f"rism_id:{rn}", 1.0)
                rn_clean = re.sub(r"^rism[-_]*", "", rn)
                if rn_clean and rn_clean in self.rism_idx:
                    hit = self.rism_idx[rn_clean]
                    return OverlapMatch(1, hit[0], hit[1], f"rism_id:{rn_clean}", 1.0)

        return None

    # ------------------------------------------------------------------
    # Layer 2 Check
    # ------------------------------------------------------------------

    def _extract_row_metadata(
        self, row: Mapping[str, Any]
    ) -> Tuple[List[str], str, str, Tuple[str, ...], FrozenSet[str], FrozenSet[Tuple[str, ...]], FrozenSet[str]]:
        raw_comp = ""
        for k in ("composer", "artist", "author"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                raw_comp = v.strip()
                break
        if not raw_comp and isinstance(row.get("metadata"), Mapping):
            v = row["metadata"].get("composer")
            if isinstance(v, str) and v.strip():
                raw_comp = v.strip()

        raw_title = ""
        for k in ("title", "work_title", "winning_title", "piece_title"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                raw_title = v.strip()
                break
        if not raw_title and isinstance(row.get("metadata"), Mapping):
            v = row["metadata"].get("title")
            if isinstance(v, str) and v.strip():
                raw_title = v.strip()

        # Optional catalog/opus fields appended for catalog extraction
        extra_cat_parts: List[str] = []
        for k in ("opus", "catalog", "catalog_number", "work_id", "slug", "title", "path", "source_score"):
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                extra_cat_parts.append(v.strip())

        if not raw_title and not raw_comp:
            # Check if work_id / slug looks like "composer--title"
            for k in ("work_id", "slug"):
                v = row.get(k)
                if isinstance(v, str) and "--" in v:
                    c_part, t_part = v.split("--", 1)
                    raw_comp = c_part.replace("-", " ")
                    raw_title = t_part.replace("-", " ")
                    break

        comp_str, title_str = _split_composer_and_title(raw_title, raw_comp)
        comp_surnames = _extract_composer_surnames(comp_str)

        title_norm = normalize_ascii(title_str)
        title_stripped = strip_stopwords(title_norm)
        # Strip leading/trailing composer surname from title_stripped if embedded
        if comp_surnames and title_stripped:
            comp_set = set(comp_surnames)
            toks = title_stripped.split()
            if len(toks) >= 2 and _canonicalize_composer_token(toks[0]) in comp_set:
                title_stripped = " ".join(toks[1:])

        title_toks = tuple(t for t in title_stripped.split() if t)
        title_3grams = char_ngrams(title_stripped or title_norm, 3)

        cat_blob = " ".join([comp_str, title_str] + extra_cat_parts)
        cat_keys, work_nums = extract_catalog_keys(cat_blob)

        return (
            comp_surnames,
            title_norm,
            title_stripped,
            title_toks,
            title_3grams,
            cat_keys,
            work_nums,
        )

    def _check_layer2(self, row: Mapping[str, Any]) -> Optional[OverlapMatch]:
        (
            row_comps,
            row_title_norm,
            row_title_strip,
            row_title_toks,
            row_title_3g,
            row_cat_keys,
            row_work_nums,
        ) = self._extract_row_metadata(row)

        if not row_title_norm and not row_cat_keys and not row_comps:
            return None

        cache_key = (
            tuple(row_comps),
            row_title_norm,
            tuple(sorted(row_cat_keys)),
            tuple(sorted(row_work_nums)),
        )
        if not hasattr(self, "_layer2_cache"):
            self._layer2_cache: Dict[Any, Optional[OverlapMatch]] = {}
        if cache_key in self._layer2_cache:
            return self._layer2_cache[cache_key]

        row_generic_only = _is_generic_only_title(row_title_norm, row_cat_keys)
        best_match: Optional[OverlapMatch] = None

        for idx in self._meta_entry_indices:
            ent = self.entries[idx]
            comp_ok, comp_score = _composers_match(row_comps, ent.composer_surnames)
            # Active composer conflict if both sides specify composers and they differ
            comp_conflict = bool(row_comps and ent.composer_surnames and not comp_ok)

            cat_match, cat_conflict = _catalog_keys_match(
                row_cat_keys, row_work_nums, ent.catalog_keys, ent.work_nums
            )
            if cat_conflict:
                continue

            # 1) Composer + Catalog Key match
            if cat_match and (comp_ok or (not row_comps and not ent.composer_surnames)):
                cand = OverlapMatch(
                    2,
                    ent.eval_pack,
                    ent.eval_page_id,
                    f"composer_catalog:{'+'.join(row_comps or ['_'])}|{'_'.join(next(iter(row_cat_keys & ent.catalog_keys)) if (row_cat_keys & ent.catalog_keys) else ['cat'])}",
                    round(0.96 * max(0.95, comp_score or 1.0), 4),
                )
                if best_match is None or cand.score > best_match.score:
                    best_match = cand
                continue

            if comp_conflict:
                continue

            if not row_title_norm or not ent.title_norms:
                continue

            # Protect generic-only titles (e.g. "Sonata No. 1", "Bach Prelude in C")
            if row_generic_only and not comp_ok:
                continue

            # Compare against all title aliases of this eval entry
            for t_idx, e_tnorm in enumerate(ent.title_norms):
                e_tstrip = ent.title_stripped[t_idx]
                e_toks = ent.title_tokens[t_idx]
                e_3g = ent.title_3grams[t_idx]

                a = row_title_strip or row_title_norm
                b = e_tstrip or e_tnorm
                if not a or not b:
                    continue

                if row_generic_only and not (
                    comp_ok and (a == b or damerau_levenshtein_similarity(a, b, min_sim=0.90) >= 0.90)
                ):
                    continue

                # Exact length & multiset bound pruning inside DL
                len_max = max(len(a), len(b))
                if len_max == 0:
                    continue

                dl_sim = damerau_levenshtein_similarity(a, b, min_sim=self.dl_threshold)
                raw_dl = damerau_levenshtein_similarity(row_title_norm, e_tnorm, min_sim=self.dl_threshold)
                dl_best = max(dl_sim, raw_dl)

                inter_3g = len(row_title_3g & e_3g)
                union_3g = len(row_title_3g | e_3g)
                j3 = (inter_3g / union_3g) if union_3g > 0 else 0.0

                if dl_best < self.dl_threshold and j3 < self.jaccard_threshold and not comp_ok:
                    continue

                tok_ov = token_set_overlap(row_title_toks, e_toks)

                title_matched = False
                if dl_best >= self.dl_threshold:
                    title_matched = True
                elif j3 >= self.jaccard_threshold and tok_ov >= 0.50:
                    title_matched = True
                elif comp_ok and tok_ov >= 0.80 and len(row_title_toks) >= 2:
                    title_matched = True

                if not title_matched:
                    continue

                # Compute exact dl_best for scoring if pruned earlier
                if dl_best == 0.0:
                    dl_best = max(
                        damerau_levenshtein_similarity(a, b),
                        damerau_levenshtein_similarity(row_title_norm, e_tnorm),
                    )

                # Require composer match if title is short/ambiguous and both sides or eval has composer
                if (ent.title_is_ambiguous or len(b) < 7) and ent.composer_surnames and not comp_ok:
                    continue

                combined = (
                    0.5 * dl_best + 0.3 * j3 + 0.2 * tok_ov
                    if not comp_ok
                    else 0.4 * comp_score + 0.4 * dl_best + 0.2 * max(j3, tok_ov)
                )
                reason_tag = "fuzzy_composer_title" if comp_ok else "fuzzy_title"
                cand = OverlapMatch(
                    2,
                    ent.eval_pack,
                    ent.eval_page_id,
                    f"{reason_tag}:{a[:32]}~{b[:32]}",
                    round(min(1.0, max(dl_best, combined)), 4),
                )
                if best_match is None or cand.score > best_match.score:
                    best_match = cand

        self._layer2_cache[cache_key] = best_match
        return best_match

    # ------------------------------------------------------------------
    # Layer 3 Check
    # ------------------------------------------------------------------

    def _get_row_symbolic_hashes(
        self, row: Mapping[str, Any]
    ) -> Tuple[List[str], List[str]]:
        pre_pd10 = row.get("pd10_hashes")
        pre_p12 = row.get("p12_hashes")
        if isinstance(pre_pd10, list) or isinstance(pre_p12, list):
            pd10_list = [str(x).strip().lower() for x in (pre_pd10 or []) if x]
            p12_list = [str(x).strip().lower() for x in (pre_p12 or []) if x]
            return pd10_list, p12_list

        # Only spend CPU parsing bekern/MusicXML if the loaded manifest has symbolic shingles
        if not self.pd10_inv and not self.p12_inv:
            return [], []

        streams: List[List[Tuple[int, int]]] = []
        bekerns = row.get("bekerns")
        if isinstance(bekerns, list) and bekerns:
            streams = extract_note_streams_from_bekern(bekerns)
        elif isinstance(row.get("bekern"), str) and row["bekern"].strip():
            streams = extract_note_streams_from_bekern(row["bekern"])

        if not streams:
            for pk in ("path", "source_score", "matched_digital_score_path", "work_source_path"):
                pv = row.get(pk)
                if isinstance(pv, str) and pv.strip():
                    p = Path(pv.strip())
                    if p.is_file():
                        low = p.name.lower()
                        if low.endswith((".txt", ".bekern", ".krn")):
                            streams = extract_note_streams_from_bekern([str(p)])
                        elif low.endswith((".musicxml", ".mxl", ".xml", ".musicxml.gz", ".mscx")):
                            streams = extract_note_streams_from_musicxml(p)
                        if streams:
                            break
        if not streams and isinstance(row.get("xml_ref"), Mapping):
            xe = row["xml_ref"].get("xml_entry")
            if isinstance(xe, str) and xe.strip() and Path(xe.strip()).is_file():
                streams = extract_note_streams_from_musicxml(xe.strip())

        if not streams:
            return [], []
        return compute_pd10_hashes(streams), compute_p12_hashes(streams)

    def _check_layer3(self, row: Mapping[str, Any]) -> Optional[OverlapMatch]:
        if not self.pd10_inv and not self.p12_inv:
            return None
        row_pd10, row_p12 = self._get_row_symbolic_hashes(row)
        if not row_pd10 and not row_p12:
            return None

        best: Optional[OverlapMatch] = None

        if row_pd10 and self.pd10_inv:
            counts: Counter[int] = Counter()
            for h in set(row_pd10):
                for ent_idx in self.pd10_inv.get(h, ()):
                    counts[ent_idx] += 1
            for ent_idx, shared in counts.most_common(5):
                ent = self.entries[ent_idx]
                denom = max(1, len(ent.pd10_hashes))
                containment = shared / denom
                if shared >= self.pd10_min_shared or (
                    containment >= self.containment_min
                    and shared >= DEFAULT_CONTAINMENT_MIN_SHARED
                ):
                    score = max(containment, min(1.0, shared / max(4, self.pd10_min_shared)))
                    cand = OverlapMatch(
                        3,
                        ent.eval_pack,
                        ent.eval_page_id,
                        f"pd10_shingles:{shared}/{denom} ({containment:.2f})",
                        round(min(1.0, score), 4),
                    )
                    if best is None or cand.score > best.score:
                        best = cand

        if best is not None:
            return best

        if row_p12 and self.p12_inv:
            counts_p12: Counter[int] = Counter()
            for h in set(row_p12):
                for ent_idx in self.p12_inv.get(h, ()):
                    counts_p12[ent_idx] += 1
            for ent_idx, shared in counts_p12.most_common(5):
                ent = self.entries[ent_idx]
                denom = max(1, len(ent.p12_hashes))
                containment = shared / denom
                if shared >= self.pd10_min_shared or (
                    containment >= self.containment_min
                    and shared >= DEFAULT_CONTAINMENT_MIN_SHARED
                ):
                    score = max(containment, min(1.0, shared / max(4, self.pd10_min_shared)))
                    cand = OverlapMatch(
                        3,
                        ent.eval_pack,
                        ent.eval_page_id,
                        f"p12_contour:{shared}/{denom} ({containment:.2f})",
                        round(min(1.0, score), 4),
                    )
                    if best is None or cand.score > best.score:
                        best = cand

        return best

    # ------------------------------------------------------------------
    # Layer 4 Check
    # ------------------------------------------------------------------

    def _check_layer4(
        self, row: Mapping[str, Any], *, compute_from_disk: bool = True
    ) -> Optional[OverlapMatch]:
        if not self._img_hash_records:
            return None

        row_dhash: Optional[int] = None
        for k in ("dhash64", "dhash", "image_dhash"):
            parsed = _parse_hex64(row.get(k))
            if parsed is not None:
                row_dhash = parsed
                break

        row_phash_dct: Optional[int] = None
        for k in ("phash_dct", "phash", "image_phash"):
            parsed = _parse_hex64(row.get(k))
            if parsed is not None:
                row_phash_dct = parsed
                break

        if compute_from_disk and (row_dhash is None or row_phash_dct is None):
            img_path = None
            for k in ("image", "image_path", "orig_image_path", "source_image"):
                v = row.get(k)
                if isinstance(v, str) and v.strip() and Path(v.strip()).is_file():
                    img_path = v.strip()
                    break
            if img_path is not None:
                if row_dhash is None:
                    row_dhash = _parse_hex64(compute_dhash64(img_path))
                if row_phash_dct is None:
                    row_phash_dct = _parse_hex64(compute_phash_dct(img_path))

        if row_dhash is None and row_phash_dct is None:
            return None

        best: Optional[OverlapMatch] = None
        for ent_idx, e_dhash, e_phash_dct in self._img_hash_records:
            ent = self.entries[ent_idx]
            if row_dhash is not None and e_dhash >= 0:
                if _is_low_entropy_hash64(row_dhash) or _is_low_entropy_hash64(e_dhash):
                    continue
                d_dist = (row_dhash ^ e_dhash).bit_count()
                if d_dist > self.dhash_max_hamming:
                    continue
                # Secondary phash_dct confirmation when both sides have phash_dct
                if row_phash_dct is not None and e_phash_dct is not None:
                    p_dist = (row_phash_dct ^ e_phash_dct).bit_count()
                    if p_dist > self.phash_dct_max_hamming:
                        continue
                    score = 1.0 - ((d_dist + p_dist) / 128.0)
                    reason = f"dhash64_phash_dct:d={d_dist},p={p_dist}"
                else:
                    score = 1.0 - (d_dist / 64.0)
                    reason = f"dhash64:d={d_dist}"
                cand = OverlapMatch(4, ent.eval_pack, ent.eval_page_id, reason, round(score, 4))
                if best is None or cand.score > best.score:
                    best = cand
            elif row_phash_dct is not None and e_phash_dct is not None and e_dhash < 0:
                # Fallback when legacy blocklist only provides image_phashes
                if _is_low_entropy_hash64(row_phash_dct) or _is_low_entropy_hash64(e_phash_dct):
                    continue
                p_dist = (row_phash_dct ^ e_phash_dct).bit_count()
                if p_dist <= self.dhash_max_hamming:
                    score = 1.0 - (p_dist / 64.0)
                    cand = OverlapMatch(
                        4,
                        ent.eval_pack,
                        ent.eval_page_id,
                        f"phash:d={p_dist}",
                        round(score, 4),
                    )
                    if best is None or cand.score > best.score:
                        best = cand

        return best

    # ------------------------------------------------------------------
    # Layer 5 Public API
    # ------------------------------------------------------------------

    def check_row(
        self,
        row: Mapping[str, Any],
        *,
        check_symbolic: bool = True,
        check_image_hash: bool = True,
        compute_image_hashes: bool = True,
    ) -> Optional[OverlapMatch]:
        """Run Layers 1->4 in cheapest-first order; return first OverlapMatch or None."""
        m1 = self._check_layer1(row)
        if m1 is not None:
            return m1

        m2 = self._check_layer2(row)
        if m2 is not None:
            return m2

        if check_symbolic:
            m3 = self._check_layer3(row)
            if m3 is not None:
                return m3

        if check_image_hash:
            m4 = self._check_layer4(row, compute_from_disk=compute_image_hashes)
            if m4 is not None:
                return m4

        return None

    def clean_jsonl(
        self,
        in_path: Union[str, Path],
        out_path: Optional[Union[str, Path]] = None,
        *,
        in_place: bool = False,
        dry_run: bool = False,
        report_json: Optional[Union[str, Path]] = None,
        check_symbolic: bool = True,
        check_image_hash: bool = True,
        compute_image_hashes: bool = True,
        max_report_matches: int = 5000,
    ) -> Dict[str, Any]:
        """Stream-clean a JSONL manifest or JIT catalog with atomic ``.tmp`` + replace."""
        src = Path(in_path)
        if not src.is_file():
            raise FileNotFoundError(f"Input JSONL not found: {src}")

        target: Optional[Path] = None
        if not dry_run:
            if in_place:
                if out_path is not None and Path(out_path).resolve() != src.resolve():
                    raise ValueError("Cannot specify both in_place=True and a different out_path.")
                target = src
            elif out_path is not None:
                target = Path(out_path)
            else:
                raise ValueError("Must specify out_path, in_place=True, or dry_run=True.")

        t0 = time.monotonic()
        total_rows = 0
        kept_rows = 0
        dropped_rows = 0
        parse_errors = 0
        by_layer: Counter[str] = Counter()
        by_eval_pack: Counter[str] = Counter()
        by_eval_page_id: Counter[str] = Counter()
        matches: List[Dict[str, Any]] = []

        tmp_out: Optional[Path] = None
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = target.with_name(f".{target.name}.tmp.{os.getpid()}")

        try:
            out_fh = tmp_out.open("w", encoding="utf-8", newline="\n") if tmp_out else None
            try:
                with src.open("r", encoding="utf-8") as in_fh:
                    for line_idx, raw_line in enumerate(in_fh):
                        stripped = raw_line.strip()
                        if not stripped:
                            continue
                        total_rows += 1
                        try:
                            row = json.loads(stripped)
                        except json.JSONDecodeError:
                            parse_errors += 1
                            kept_rows += 1
                            if out_fh is not None:
                                out_fh.write(stripped + "\n")
                            continue

                        if not isinstance(row, dict):
                            kept_rows += 1
                            if out_fh is not None:
                                out_fh.write(stripped + "\n")
                            continue

                        match = self.check_row(
                            row,
                            check_symbolic=check_symbolic,
                            check_image_hash=check_image_hash,
                            compute_image_hashes=compute_image_hashes,
                        )
                        if match is None:
                            kept_rows += 1
                            if out_fh is not None:
                                out_fh.write(stripped + "\n")
                        else:
                            dropped_rows += 1
                            by_layer[str(match.layer)] += 1
                            by_eval_pack[match.eval_pack] += 1
                            by_eval_page_id[match.eval_page_id] += 1
                            if len(matches) < max_report_matches:
                                rec = match.to_dict()
                                rec["row_index"] = line_idx
                                rec["row_id"] = str(
                                    row.get("work_id")
                                    or row.get("source_id")
                                    or row.get("path")
                                    or row.get("image")
                                    or ""
                                )[:180]
                                matches.append(rec)
            finally:
                if out_fh is not None:
                    out_fh.close()

            if tmp_out is not None and target is not None:
                os.replace(tmp_out, target)
                tmp_out = None
        finally:
            if tmp_out is not None and tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass

        elapsed = round(time.monotonic() - t0, 4)
        report: Dict[str, Any] = {
            "in_path": str(src),
            "out_path": str(target) if target is not None else None,
            "dry_run": dry_run,
            "in_place": in_place,
            "manifests_loaded": list(self.loaded_manifests),
            "total_rows": total_rows,
            "kept_rows": kept_rows,
            "dropped_rows": dropped_rows,
            "parse_errors": parse_errors,
            "drop_rate": round((dropped_rows / total_rows), 6) if total_rows else 0.0,
            "by_layer": dict(sorted(by_layer.items())),
            "by_eval_pack": dict(by_eval_pack.most_common()),
            "by_eval_page_id": dict(by_eval_page_id.most_common()),
            "matches": matches,
            "elapsed_sec": elapsed,
        }

        if report_json is not None:
            rep_path = Path(report_json)
            rep_path.parent.mkdir(parents=True, exist_ok=True)
            rep_tmp = rep_path.with_name(f".{rep_path.name}.tmp.{os.getpid()}")
            try:
                rep_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
                os.replace(rep_tmp, rep_path)
            finally:
                if rep_tmp.exists():
                    try:
                        rep_tmp.unlink()
                    except OSError:
                        pass

        return report


# ---------------------------------------------------------------------------
# Manifest & Fallback Blocklist Index Builder
# ---------------------------------------------------------------------------


class _IndexBuilder:
    def __init__(self) -> None:
        self.entries: List[_EvalEntry] = []
        self.image_sha256_idx: Dict[str, Tuple[str, str]] = {}
        self.source_sha256_idx: Dict[str, Tuple[str, str]] = {}
        self.sha16_idx: Dict[str, Tuple[str, str]] = {}
        self.openscore_idx: Dict[str, Tuple[str, str]] = {}
        self.pdmx_idx: Dict[str, Tuple[str, str]] = {}
        self.rism_idx: Dict[str, Tuple[str, str]] = {}
        self.nifc_idx: Dict[str, Tuple[str, str]] = {}
        self.gallica_idx: Dict[str, Tuple[str, str]] = {}
        self.stem_idx: Dict[str, Tuple[str, str]] = {}

    def _reg_sha256(
        self, raw: Any, target_idx: Dict[str, Tuple[str, str]], ref: Tuple[str, str]
    ) -> None:
        s = str(raw or "").strip().lower()
        if len(s) == 64 and all(c in "0123456789abcdef" for c in s):
            target_idx.setdefault(s, ref)
            self.sha16_idx.setdefault(s[:16], ref)

    def _reg_sha16(self, raw: Any, ref: Tuple[str, str]) -> None:
        s = str(raw or "").strip().lower()
        if len(s) == 16 and all(c in "0123456789abcdef" for c in s):
            self.sha16_idx.setdefault(s, ref)

    def _reg_stem(self, raw: Any, ref: Tuple[str, str], *, is_nifc: bool = False) -> None:
        s = str(raw or "").strip()
        if not s:
            return
        norm_p = s.replace("\\", "/")
        base = norm_p.rsplit("/", 1)[-1]
        norm = _norm_id_token(base)
        if norm and len(norm) >= 4 and not _GENERIC_PAGE_STEM_RE.match(norm):
            self.stem_idx.setdefault(norm, ref)
            if is_nifc:
                self.nifc_idx.setdefault(norm, ref)
        stripped = _strip_stem_variants(base)
        if stripped and len(stripped) >= 4 and not _GENERIC_PAGE_STEM_RE.match(stripped):
            self.stem_idx.setdefault(stripped, ref)
            if is_nifc:
                self.nifc_idx.setdefault(stripped, ref)

    def _reg_identifiers_from_blob(self, raw: Any, ref: Tuple[str, str]) -> None:
        s = str(raw or "").strip()
        if not s:
            return
        for m in _OPENSCORE_RE.finditer(s):
            self.openscore_idx.setdefault(m.group(1).lower(), ref)
        for m in _PDMX_CASE_RE.finditer(s):
            pid = m.group(1)
            self.pdmx_idx.setdefault(pid, ref)
            self.pdmx_idx.setdefault(pid.lower(), ref)
        for m in _PDMX_LOW_RE.finditer(s.lower()):
            self.pdmx_idx.setdefault(m.group(1), ref)
        for m in _GALLICA_RE.finditer(s):
            self.gallica_idx.setdefault(m.group(1).lower(), ref)
        for m in _SHA256_RE.finditer(s):
            self.source_sha256_idx.setdefault(m.group(1).lower(), ref)
            self.sha16_idx.setdefault(m.group(1).lower()[:16], ref)

    def _build_entry(
        self,
        *,
        eval_pack: str,
        eval_page_id: str,
        composers: Iterable[str] = (),
        titles: Iterable[str] = (),
        pd10_hashes: Iterable[str] = (),
        p12_hashes: Iterable[str] = (),
        dhash64_list: Iterable[Any] = (),
        phash_dct_list: Iterable[Any] = (),
        extra_cat_strings: Iterable[str] = (),
    ) -> _EvalEntry:
        comp_aliases = tuple(dict.fromkeys(str(c).strip() for c in composers if str(c).strip()))
        comp_surnames: List[str] = []
        for ca in comp_aliases:
            for s in _extract_composer_surnames(ca):
                if s not in comp_surnames:
                    comp_surnames.append(s)

        title_aliases = tuple(dict.fromkeys(str(t).strip() for t in titles if str(t).strip()))
        title_norms: List[str] = []
        title_stripped: List[str] = []
        title_toks: List[Tuple[str, ...]] = []
        title_3g: List[FrozenSet[str]] = []

        cat_keys: Set[Tuple[str, ...]] = set()
        work_nums: Set[str] = set()

        for ta in title_aliases:
            tn = normalize_ascii(ta)
            if not tn:
                continue
            ts = strip_stopwords(tn)
            if comp_surnames and ts:
                toks = ts.split()
                if len(toks) >= 2 and _canonicalize_composer_token(toks[0]) in set(comp_surnames):
                    ts = " ".join(toks[1:])
            title_norms.append(tn)
            title_stripped.append(ts)
            title_toks.append(tuple(t for t in (ts or tn).split() if t))
            title_3g.append(char_ngrams(ts or tn, 3))
            ck, wn = extract_catalog_keys(ta)
            cat_keys.update(ck)
            work_nums.update(wn)

        for ex in extra_cat_strings:
            ck, wn = extract_catalog_keys(ex)
            cat_keys.update(ck)
            work_nums.update(wn)

        is_ambig = any(
            tn in _AMBIGUOUS_TITLES or ts in _AMBIGUOUS_TITLES
            for tn, ts in zip(title_norms, title_stripped)
        )
        is_generic = bool(title_norms) and all(
            _is_generic_only_title(tn, frozenset(cat_keys)) for tn in title_norms
        )

        dh_ints = tuple(
            x for x in (_parse_hex64(v) for v in dhash64_list) if x is not None
        )
        ph_ints = tuple(
            x for x in (_parse_hex64(v) for v in phash_dct_list) if x is not None
        )

        return _EvalEntry(
            eval_pack=eval_pack,
            eval_page_id=eval_page_id,
            composer_aliases=comp_aliases,
            composer_surnames=tuple(comp_surnames),
            title_aliases=title_aliases,
            title_norms=tuple(title_norms),
            title_stripped=tuple(title_stripped),
            title_tokens=tuple(title_toks),
            title_3grams=tuple(title_3g),
            title_is_ambiguous=is_ambig,
            title_is_generic_only=is_generic,
            catalog_keys=frozenset(cat_keys),
            work_nums=frozenset(work_nums),
            pd10_hashes=frozenset(str(h).strip().lower() for h in pd10_hashes if h),
            p12_hashes=frozenset(str(h).strip().lower() for h in p12_hashes if h),
            dhash64_ints=dh_ints,
            phash_dct_ints=ph_ints,
        )

    def _ingest_rich_entry(self, item: Mapping[str, Any], default_pack: str) -> None:
        eval_pack = str(
            item.get("eval_pack")
            or item.get("pack")
            or item.get("suite")
            or item.get("domain")
            or default_pack
        )
        eval_page_id = str(
            item.get("eval_page_id")
            or item.get("page_id")
            or item.get("work_id")
            or item.get("id")
            or "unknown"
        )
        ref = (eval_pack, eval_page_id)

        # Layer 1 IDs & Hashes
        for k in ("image_sha256", "image_sha256s"):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                self._reg_sha256(v, self.image_sha256_idx, ref)
        for k in ("source_sha256", "source_sha256s", "gt_sha256", "gt_sha256s", "sha256", "sha256s"):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                self._reg_sha256(v, self.source_sha256_idx, ref)
        for k in ("sha16", "sha16s"):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                self._reg_sha16(v, ref)

        for k in ("openscore_id", "openscore_ids"):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                if v:
                    self.openscore_idx.setdefault(str(v).strip().lower(), ref)
        for k in ("pdmx_id", "pdmx_ids"):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                if v:
                    sv = str(v).strip()
                    self.pdmx_idx.setdefault(sv, ref)
                    self.pdmx_idx.setdefault(sv.lower(), ref)
        for k in ("rism_id", "rism_ids", "manuscript_id", "manuscript_ids"):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                if v:
                    sv = str(v).strip()
                    rn = _norm_id_token(sv)
                    if rn:
                        self.rism_idx.setdefault(rn, ref)
                        stripped_r = re.sub(r"^rism[-_]*", "", rn)
                        if stripped_r:
                            self.rism_idx.setdefault(stripped_r, ref)
                    for dm in _RISM_DIGITS_RE.finditer(sv):
                        self.rism_idx.setdefault(dm.group(1), ref)
        for k in ("nifc_stem", "nifc_stems"):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                if v:
                    self._reg_stem(v, ref, is_nifc=True)
        for k in ("gallica_ark", "gallica_arks"):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                if v:
                    for m in _GALLICA_RE.finditer(str(v)):
                        self.gallica_idx.setdefault(m.group(1).lower(), ref)
                    self.gallica_idx.setdefault(_norm_id_token(v), ref)

        for k in (
            "page_id",
            "eval_page_id",
            "work_id",
            "stem",
            "stems",
            "file_stem",
            "file_stems",
            "image_stem",
            "image_stems",
            "source_path",
            "source_paths",
            "image_path",
            "gt_musicxml",
        ):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                if v:
                    sv = str(v)
                    self._reg_identifiers_from_blob(sv, ref)
                    self._reg_stem(sv, ref, is_nifc=("nifc" in sv.lower()))

        # Layer 2 Metadata
        composers: List[str] = []
        for k in ("composer", "composer_aliases"):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                if v:
                    composers.append(str(v))
        titles: List[str] = []
        for k in ("title", "title_aliases", "normalized_titles"):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                if v:
                    c_split, t_split = _split_composer_and_title(str(v))
                    if c_split and not composers:
                        composers.append(c_split)
                    titles.append(t_split or str(v))
        extra_cats: List[str] = []
        for k in ("catalog_key", "catalog_keys", "opus", "work_id", "eval_page_id"):
            vals = item.get(k)
            for v in (vals if isinstance(vals, list) else [vals]):
                if v:
                    extra_cats.append(str(v))

        # Layer 3 & 4
        pd10 = item.get("pd10_hashes") or []
        p12 = item.get("p12_hashes") or []
        dhashes = []
        for k in ("dhash64", "dhash", "dhashes", "dhash64s"):
            v = item.get(k)
            if isinstance(v, list):
                dhashes.extend(v)
            elif v:
                dhashes.append(v)
        phashes = []
        for k in ("phash_dct", "phash", "phashes", "phash_dcts", "image_phashes"):
            v = item.get(k)
            if isinstance(v, list):
                phashes.extend(v)
            elif v:
                phashes.append(v)

        ent = self._build_entry(
            eval_pack=eval_pack,
            eval_page_id=eval_page_id,
            composers=composers,
            titles=titles,
            pd10_hashes=pd10 if isinstance(pd10, list) else [],
            p12_hashes=p12 if isinstance(p12, list) else [],
            dhash64_list=dhashes,
            phash_dct_list=phashes,
            extra_cat_strings=extra_cats,
        )
        self.entries.append(ent)

    def _ingest_flat_blocklist(self, data: Mapping[str, Any], path: Path) -> None:
        schema = str(data.get("schema_version") or "").lower()
        is_vault = "vault60" in schema or "vault60" in path.name.lower()
        pack = "vault60" if is_vault else "northstar_v03"

        for h in data.get("image_sha256s", []):
            self._reg_sha256(h, self.image_sha256_idx, (pack, f"{pack}-sha256"))
        for k in ("source_sha256s", "gt_sha256s", "sha256s"):
            for h in data.get(k, []):
                self._reg_sha256(h, self.source_sha256_idx, (pack, f"{pack}-src-sha256"))
        for s16 in data.get("sha16s", []):
            self._reg_sha16(s16, (pack, f"{pack}-sha16"))

        for oid in data.get("openscore_ids", []):
            self.openscore_idx.setdefault(str(oid).strip().lower(), (pack, str(oid)))
        for pid in data.get("pdmx_ids", []):
            sp = str(pid).strip()
            self.pdmx_idx.setdefault(sp, (pack, sp))
            self.pdmx_idx.setdefault(sp.lower(), (pack, sp))
        for rid in data.get("rism_ids", []):
            rn = _norm_id_token(rid)
            if rn:
                self.rism_idx.setdefault(rn, (pack, rn))
        for ns in data.get("nifc_stems", []):
            self._reg_stem(ns, (pack, str(ns)), is_nifc=True)
        for g in data.get("gallica_arks", []):
            for m in _GALLICA_RE.finditer(str(g)):
                self.gallica_idx.setdefault(m.group(1).lower(), (pack, m.group(1).lower()))

        for field_name in ("page_ids", "work_ids", "manuscript_ids", "image_stems", "source_paths"):
            for raw in data.get(field_name, []):
                s = str(raw or "").strip()
                if not s:
                    continue
                ref = (pack, s if len(s) <= 80 else Path(s).stem)
                self._reg_identifiers_from_blob(s, ref)
                self._reg_stem(s, ref, is_nifc=("nifc" in s.lower()))
                if field_name == "manuscript_ids":
                    rn = _norm_id_token(s)
                    if rn:
                        self.rism_idx.setdefault(rn, ref)
                # Extract composer+catalog/title from work_ids like "work-mozart-k421-1"
                if field_name == "work_ids" and s.startswith("work-"):
                    parts = s[5:].split("-")
                    if len(parts) >= 2 and _canonicalize_composer_token(parts[0]) in _KNOWN_COMPOSERS:
                        comp = parts[0]
                        rest = " ".join(parts[1:])
                        self.entries.append(
                            self._build_entry(
                                eval_pack=pack,
                                eval_page_id=s,
                                composers=[comp],
                                titles=[rest],
                                extra_cat_strings=[s],
                            )
                        )
                elif field_name == "source_paths" and "/" in s.replace("\\", "/"):
                    # Parse paths like ".../Chaminade,_Cécile/_/Les_rêves/lc4999602.mxl"
                    norm_s = s.replace("\\", "/")
                    if "openscore" in norm_s.lower():
                        segs = norm_s.split("/")
                        if len(segs) >= 4:
                            self.entries.append(
                                self._build_entry(
                                    eval_pack=pack,
                                    eval_page_id=Path(norm_s).stem,
                                    composers=[segs[-4].replace("_", " ")],
                                    titles=[segs[-2].replace("_", " ")],
                                    extra_cat_strings=[norm_s],
                                )
                            )

        for ct in data.get("composer_titles", []):
            s = str(ct or "").strip()
            if not s:
                continue
            if "--" in s:
                c_part, t_part = s.split("--", 1)
                comps = [] if c_part.strip().lower() == "unknown" else [c_part.replace("-", " ")]
                self.entries.append(
                    self._build_entry(
                        eval_pack=pack,
                        eval_page_id=s,
                        composers=comps,
                        titles=[t_part.replace("-", " ")],
                        extra_cat_strings=[s],
                    )
                )
            else:
                self.entries.append(
                    self._build_entry(
                        eval_pack=pack,
                        eval_page_id=s,
                        titles=[s.replace("-", " ")],
                    )
                )

        for nt in data.get("normalized_titles", []):
            s = str(nt or "").strip()
            if not s:
                continue
            comp, tit = _split_composer_and_title(s)
            comps = [comp] if comp else list(_FALLBACK_TITLE_COMPOSER_HINTS.get(normalize_ascii(s), ()))
            self.entries.append(
                self._build_entry(
                    eval_pack=pack,
                    eval_page_id=f"{pack}:{normalize_ascii(s)[:48]}",
                    composers=comps,
                    titles=[tit or s],
                    extra_cat_strings=[s],
                )
            )

        # Legacy image_phashes / dhash64
        v_phashes = data.get("image_phashes", [])
        v_dhashes = data.get("image_dhashes", []) or data.get("dhash64s", [])
        if v_dhashes or v_phashes:
            self.entries.append(
                self._build_entry(
                    eval_pack=pack,
                    eval_page_id=f"{pack}:image_hashes",
                    dhash64_list=v_dhashes,
                    phash_dct_list=v_phashes,
                )
            )

    def ingest_file(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        default_pack = path.stem
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, Mapping):
                    self._ingest_rich_entry(item, default_pack)
            return
        if not isinstance(raw, Mapping):
            return

        # Structured manifest with per-page / per-work entries
        ingested_entries = False
        for key in ("pages", "entries", "items", "works"):
            arr = raw.get(key)
            if isinstance(arr, list) and arr:
                ingested_entries = True
                for item in arr:
                    if isinstance(item, Mapping):
                        self._ingest_rich_entry(item, str(raw.get("eval_pack") or default_pack))

        # Also ingest top-level flat lists (handles hybrid manifests or legacy blocklists)
        if not ingested_entries or any(
            k in raw
            for k in (
                "composer_titles",
                "normalized_titles",
                "image_sha256s",
                "source_sha256s",
                "work_ids",
                "image_phashes",
            )
        ):
            self._ingest_flat_blocklist(raw, path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="5-layer eval contamination cleaner for UniOMR manifests & JIT catalogs (CPU-only)."
    )
    ap.add_argument("-i", "--input", required=True, help="Input .jsonl manifest or JIT catalog.")
    ap.add_argument("-o", "--output", default=None, help="Output cleaned .jsonl path.")
    ap.add_argument("--in-place", action="store_true", help="Atomically overwrite input file.")
    ap.add_argument("--dry-run", action="store_true", help="Audit only without writing cleaned JSONL.")
    ap.add_argument(
        "-m",
        "--manifest",
        default=None,
        help=f"Contamination manifest JSON (default: {DEFAULT_MANIFEST_PATH}, falls back to v03/vault60).",
    )
    ap.add_argument(
        "--extra-blocklist",
        action="append",
        default=[],
        help="Optional additional blocklist JSON path (repeatable).",
    )
    ap.add_argument("--report-json", default=None, help="Optional JSON summary report path.")
    ap.add_argument("--no-symbolic", action="store_true", help="Disable Layer 3 symbolic shingles.")
    ap.add_argument("--no-image-hash", action="store_true", help="Disable Layer 4 perceptual hashes.")
    ap.add_argument(
        "--no-compute-image-hashes",
        action="store_true",
        help="Only check image hashes already present on manifest rows.",
    )
    ap.add_argument(
        "--fail-on-overlap",
        action="store_true",
        help="Exit with code 2 if any overlapping rows were detected.",
    )
    ap.add_argument("-q", "--quiet", action="store_true", help="Suppress stdout summary.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args = _build_arg_parser().parse_args(argv)
    cleaner = EvalOverlapCleaner.from_manifest(
        args.manifest,
        extra_blocklists=args.extra_blocklist or None,
    )
    report = cleaner.clean_jsonl(
        args.input,
        args.output,
        in_place=args.in_place,
        dry_run=args.dry_run,
        report_json=args.report_json,
        check_symbolic=not args.no_symbolic,
        check_image_hash=not args.no_image_hash,
        compute_image_hashes=not args.no_compute_image_hashes,
    )
    if not args.quiet:
        print(
            json.dumps(
                {k: v for k, v in report.items() if k != "matches"},
                indent=2,
            )
        )
    if args.fail_on_overlap and report["dropped_rows"] > 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

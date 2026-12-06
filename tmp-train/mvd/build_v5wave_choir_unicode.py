#!/usr/bin/env python3
"""V5Wave-Choir-Unicode-Lyrics — Reusable Builder & Audit Script for iter27+.

Filters, audits, and normalizes commercial-clean public-domain vocal/SATB/choral
MusicXML and bekern-full JSONL rows targeting `text_decoder` + `<sys_lyr>` on:
  - Multi-verse stacked lyrics (`v1..v4+`, `<sys_lyr>` / `<sys_lyr:2..9>`)
  - Melisma underscores & elision extenders (`___` / `‿`)
  - Unicode diacritics & multilingual scripts (Estonian/Finnish/German/French/
    Italian/Latin/Polish/Cyrillic/Greek/CJK/RTL), NFC-normalized
  - Strict commercial-clean PD allowlist (CPDL-PD, OpenScore Lieder, PDMX-CC0,
    Polona, Mutopia-CC0, IMSLP-PDM — ZERO `CC-BY-NC`, non-PD, or quarantined)
  - Strict hygiene: `layer_mask == 15`, ZERO `U+FFFD` / `U+26A0`, ZERO copyright
    `<dir>` leaks, ZERO `<harm>`-in-`<dir>` leaks
  - VARIANCE.md v5 14-field Canonical Row Schema + `var10` 10D Hypercube object

Usage:
  .\\.venv\\Scripts\\python.exe tmp-train/mvd/build_v5wave_choir_unicode.py \\
      --input D:\\tmp\\sources\\choir_candidates.jsonl \\
      --out D:\\tmp\\v5wave_choir_unicode\\manifest.jsonl \\
      --report-out D:\\tmp\\v5wave_choir_unicode\\audit_report.json
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import pathlib
import re
import sys
import unicodedata
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import audit_hw_variance as ahv  # noqa: E402
import variance_v5_10d as v5  # noqa: E402

# ---------------------------------------------------------------------------
# Constants, Allowlists & Compiled Regexes
# ---------------------------------------------------------------------------

GENERATOR_DEFAULT = "v5wave_choir_unicode@1.0"

# VARIANCE.md §6.1 commercial-clean allowlist (canonical normalized forms)
COMMERCIAL_LICENSE_CANONICAL: Dict[str, str] = {
    "cc0": "CC0 1.0",
    "cc0 1.0": "CC0 1.0",
    "cc0-1.0": "CC0 1.0",
    "cc0 1.0 universal": "CC0 1.0",
    "pdm": "PDM 1.0",
    "pdm 1.0": "PDM 1.0",
    "pdm-1.0": "PDM 1.0",
    "public domain": "PDM 1.0",
    "public domain mark": "PDM 1.0",
    "public domain mark 1.0": "PDM 1.0",
    "pd": "PDM 1.0",
    "cpdl-pd": "PDM 1.0",
    "cc-by 4.0": "CC-BY 4.0",
    "cc-by-4.0": "CC-BY 4.0",
    "cc by 4.0": "CC-BY 4.0",
    "cc-by": "CC-BY 4.0",
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause",
}

RE_FORBIDDEN_LICENSE = re.compile(
    r"(?:\bnc\b|non[- ]?commercial|cc[- ]?by[- ]?nc|cc[- ]?by[- ]?sa|\bsa\b|"
    r"\bgpl\b|\bagpl\b|\blgpl\b|all rights reserved|in copyright|"
    r"copyrighted|restricted|proprietary|unknown|none)",
    re.IGNORECASE,
)

# VARIANCE.md §6.1 hard quarantine substrings
QUARANTINE_SUBSTRINGS: Tuple[str, ...] = (
    "cvc-muscima",
    "muscima",
    "debussy-omr",
    "real-hw-train-debussy",
    "gallica",
    "btv1b",
    "doremi",
    "rism-pdm-hw-intl",
    "hw-mozart-k458",
    "mozart-k458",
    "stage2_strips",
    "_quarantine",
)

RE_DEB_PREFIX = re.compile(r"(?:^|[/\\_\-])deb_", re.IGNORECASE)
RE_OPENEWLD = re.compile(r"openewld", re.IGNORECASE)

# Recognized commercial-clean choral/vocal provenance tags
APPROVED_CHOIR_SOURCES: Tuple[str, ...] = (
    "cpdl-pd",
    "cpdl_pd",
    "openscore-lieder",
    "openscore_lieder",
    "pdmx-cc0",
    "pdmx_cc0",
    "polona",
    "mutopia-cc0",
    "mutopia_cc0",
    "imslp-pdm",
    "imslp_pdm",
    "v5wave_choir_unicode",
)

# Corrupt Unicode characters forbidden by VARIANCE.md §1.4 & §5.2
CORRUPT_UNICODE_CHARS: Tuple[str, ...] = ("\ufffd", "\u26a0")

# Copyright / rights / web-portal leak patterns forbidden inside <dir> spans
RE_DIR_SPAN = re.compile(r"<dir>\s*(.*?)\s*</text_span>", re.DOTALL)
RE_COPYRIGHT_LEAK = re.compile(
    r"(?:©|\u00a9|\(c\)\s*\d{4}|\bcopyright\b|\ball rights reserved\b|"
    r"\bccli\b|\bunauthorized copying\b|\bused by permission\b|"
    r"\bprinted in\b|\bcpdl\.org\b|\bimslp\.org\b|\bmusescore\.com\b|"
    r"\bcreative commons\b|\bcc[- ]?by\b)",
    re.IGNORECASE,
)

# Lyric span extraction & verse detection (matches variance_v5_10d.py)
RE_SYS_LYR_SPAN = re.compile(r"<sys_lyr(?::(\d+))?>\s*(.*?)\s*</text_span>", re.DOTALL)
RE_SYS_LYR_TAG = re.compile(r"<sys_lyr(?::(\d+))?>")
RE_MELISMA_TOKEN = re.compile(r"(?:___|‿)")
RE_HYPHEN_SYLLABLE = re.compile(r"(?:[^\s\-]-|-[^\s\-])")

# MusicXML lyric & rights extraction
RE_XML_LYRIC_BLOCK = re.compile(r"<lyric\b([^>]*)>(.*?)</lyric>", re.DOTALL | re.IGNORECASE)
RE_XML_VERSE_NUM = re.compile(r'number\s*=\s*["\'](\d+)["\']', re.IGNORECASE)
RE_XML_TEXT = re.compile(r"<text\b[^>]*>(.*?)</text>", re.DOTALL | re.IGNORECASE)
RE_XML_EXTEND = re.compile(r"<extend\b", re.IGNORECASE)
RE_XML_ELISION = re.compile(r"<elision\b", re.IGNORECASE)
RE_XML_SYLLABIC_HYPH = re.compile(r"<syllabic>\s*(?:begin|middle)\s*</syllabic>", re.IGNORECASE)
RE_XML_RIGHTS = re.compile(r"<rights\b[^>]*>(.*?)</rights>", re.DOTALL | re.IGNORECASE)
RE_XML_WORDS = re.compile(r"<words\b[^>]*>(.*?)</words>", re.DOTALL | re.IGNORECASE)

# Script / diacritic regexes aligned with VARIANCE.md §1.4 & variance_v5_10d.py
RE_LATIN_EXT = re.compile(r"[\u00C0-\u024F]")
RE_ESTONIAN_FINNISH = re.compile(r"[äöüõšžåÄÖÜÕŠŽÅ]")
RE_GERMAN = re.compile(r"[äöüßÄÖÜ]")
RE_FRENCH = re.compile(r"[éèêëàâçùûôîïœÉÈÊËÀÂÇÙÛÔÎÏŒ]")
RE_ITALIAN = re.compile(r"[àèéìòùÀÈÉÌÒÙ]")
RE_POLISH = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]")
RE_CYRILLIC = re.compile(r"[\u0400-\u04FF]")
RE_GREEK = re.compile(r"[\u0370-\u03FF]")
RE_CJK = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]")
RE_RTL = re.compile(r"[\u0590-\u05FF\u0600-\u06FF]")
RE_NONLATIN = re.compile(
    r"[\u0370-\u03FF\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)

RE_CHORAL_VOCAL_HINT = re.compile(
    r"\b(?:soprano|alto|tenor|bass|baritone|mezzo|satb|ssa|ttbb|ssaa|ssaattbb|"
    r"choir|chorus|choral|chorale|vocal|voice|cantus|altus|bassus|lied|lieder|"
    r"hymn|hymnal|motet|madrigal|mass|requiem|cantata|anthem|psalm)\b",
    re.IGNORECASE,
)

# Quotas from VARIANCE.md v5 & todo.md:457
TARGET_CHORAL_MELISMA_MULTIVERSE_PAGES = 150
TARGET_CHORAL_V3PLUS_PCT = 2.0
TARGET_DIACRITICS_PCT = 25.0


# ---------------------------------------------------------------------------
# License, Quarantine & 20c-PD Hygiene Gate
# ---------------------------------------------------------------------------

def normalize_commercial_license(raw_license: Any) -> Tuple[bool, str, str]:
    """Validate and canonicalize a license string against VARIANCE.md §6.1.

    Returns `(is_allowed, canonical_license, reject_reason)`.
    """
    if not isinstance(raw_license, str) or not raw_license.strip():
        return False, "", "license_missing_or_empty"

    cleaned = unicodedata.normalize("NFC", raw_license).strip()
    low = re.sub(r"\s+", " ", cleaned.lower())

    # Reject any forbidden NC/SA/GPL/copyright token before allowlist lookup
    if RE_FORBIDDEN_LICENSE.search(low):
        return False, "", f"license_forbidden:{cleaned}"

    if low in COMMERCIAL_LICENSE_CANONICAL:
        return True, COMMERCIAL_LICENSE_CANONICAL[low], ""

    return False, "", f"license_not_in_allowlist:{cleaned}"


def check_quarantine_and_pd(row: Dict[str, Any]) -> Tuple[bool, str]:
    """Check VARIANCE.md §6.1 hard quarantine and 20c-PD gate."""
    fields = (
        row.get("image", ""),
        row.get("source_id", ""),
        row.get("source", ""),
        row.get("dataset", ""),
        row.get("work_id", ""),
        row.get("license", ""),
        (row.get("xml_ref") or {}).get("xml_entry", "") if isinstance(row.get("xml_ref"), dict) else "",
    )
    blob = " ".join(str(x or "").replace("\\", "/") for x in fields)
    blob_low = blob.lower()

    for bad in QUARANTINE_SUBSTRINGS:
        if bad in blob_low:
            return False, f"quarantined_source:{bad}"

    if RE_DEB_PREFIX.search(blob):
        return False, "quarantined_source:deb_prefix"

    if RE_OPENEWLD.search(blob):
        c_death = row.get("composer_death")
        l_death = row.get("lyricist_death")
        if not (
            isinstance(c_death, int)
            and isinstance(l_death, int)
            and c_death <= 1950
            and l_death <= 1950
        ):
            return False, "quarantined_source:openewld"

    # 20c PD gate: if composer_death or lyricist_death explicitly provided > 1950
    # and license is PD/PDM (not explicit modern CC0/CC-BY/MIT/Apache), reject.
    lic_low = str(row.get("license") or "").lower()
    if any(tok in lic_low for tok in ("pdm", "public domain", "pd")):
        for death_key in ("composer_death", "lyricist_death"):
            val = row.get(death_key)
            if isinstance(val, int) and val > 1950:
                return False, f"20c_pd_gate_failed:{death_key}={val}"

    return True, ""


# ---------------------------------------------------------------------------
# Unicode, Multi-Verse, Melisma & Copyright Hygiene Analysis
# ---------------------------------------------------------------------------

def detect_scripts(text: str) -> List[str]:
    """Identify Unicode diacritic / script categories present in `text`."""
    scripts: List[str] = []
    if RE_LATIN_EXT.search(text):
        scripts.append("latin_ext")
    if RE_ESTONIAN_FINNISH.search(text):
        scripts.append("estonian_finnish")
    if RE_GERMAN.search(text):
        scripts.append("german")
    if RE_FRENCH.search(text):
        scripts.append("french")
    if RE_ITALIAN.search(text):
        scripts.append("italian")
    if RE_POLISH.search(text):
        scripts.append("polish")
    if RE_CYRILLIC.search(text):
        scripts.append("cyrillic")
    if RE_GREEK.search(text):
        scripts.append("greek")
    if RE_CJK.search(text):
        scripts.append("cjk")
    if RE_RTL.search(text):
        scripts.append("rtl")
    return scripts


def has_corrupt_unicode(text: str) -> Optional[str]:
    """Return the codepoint label if any forbidden replacement/warning char is present."""
    for ch in CORRUPT_UNICODE_CHARS:
        if ch in text:
            return f"U+{ord(ch):04X}"
    return None


def find_copyright_dir_leaks(joined_bk: str) -> List[str]:
    """Return any `<dir>` span payloads that leak copyright / rights notices."""
    leaks: List[str] = []
    if "<dir>" not in joined_bk:
        return leaks
    for m in RE_DIR_SPAN.finditer(joined_bk):
        body = m.group(1).strip()
        if body and RE_COPYRIGHT_LEAK.search(body):
            leaks.append(body[:80])
    return leaks


def analyze_bekern_lyrics(bekerns: Sequence[str]) -> Dict[str, Any]:
    """Extract multi-verse, melisma, diacritic, and hygiene features from bekern strings."""
    joined = "\n".join(bekerns)
    verse_numbers: Set[int] = set()
    lyric_texts: List[str] = []

    for m in RE_SYS_LYR_TAG.finditer(joined):
        v_str = m.group(1)
        verse_numbers.add(int(v_str) if v_str is not None else 1)

    for m in RE_SYS_LYR_SPAN.finditer(joined):
        v_str, body = m.group(1), m.group(2)
        verse_numbers.add(int(v_str) if v_str is not None else 1)
        if body:
            lyric_texts.append(body)

    lyr_joined = " ".join(lyric_texts)
    max_verse = max(verse_numbers) if verse_numbers else 0
    has_sys_lyr = bool(verse_numbers) or ("<sys_lyr" in joined)
    has_melisma = bool(has_sys_lyr and v5._RE_MELISMA.search(joined))
    has_v3plus = bool(has_sys_lyr and v5._RE_LYR_V3PLUS.search(joined))
    has_hyphenated = bool(RE_HYPHEN_SYLLABLE.search(lyr_joined))

    scripts = detect_scripts(lyr_joined)
    has_latin_ext = bool(RE_LATIN_EXT.search(lyr_joined))
    has_nonlatin = bool(RE_NONLATIN.search(lyr_joined))
    has_diacritics = has_latin_ext or has_nonlatin

    # Check <harm> leaked into <dir> using variance_v5_10d canonical rule
    harm_in_dir = False
    if "<dir>" in joined:
        for m in RE_DIR_SPAN.finditer(joined):
            body = m.group(1).strip()
            if body and len(body) <= 14 and v5._RE_HARM_IN_DIR.match(body):
                harm_in_dir = True
                break

    return {
        "has_sys_lyr": has_sys_lyr,
        "verse_numbers": sorted(verse_numbers),
        "max_verse": max_verse,
        "has_multiverse": max_verse >= 2,
        "has_v3plus": has_v3plus,
        "has_melisma": has_melisma,
        "is_choral_melisma_multiverse": bool(has_melisma and has_v3plus),
        "has_hyphenated_syllables": has_hyphenated,
        "has_latin_ext": has_latin_ext,
        "has_nonlatin": has_nonlatin,
        "has_diacritics": has_diacritics,
        "scripts": scripts,
        "copyright_dir_leaks": find_copyright_dir_leaks(joined),
        "harm_leaked_into_dir": harm_in_dir,
        "corrupt_unicode": has_corrupt_unicode(joined),
    }


def analyze_musicxml_text(xml_text: str) -> Dict[str, Any]:
    """Extract multi-verse, melisma, diacritic, and copyright features from raw MusicXML."""
    nfc_xml = unicodedata.normalize("NFC", xml_text)
    corrupt = has_corrupt_unicode(nfc_xml)

    verse_numbers: Set[int] = set()
    lyric_texts: List[str] = []
    has_melisma = False
    has_hyphenated = False

    for m in RE_XML_LYRIC_BLOCK.finditer(nfc_xml):
        attrs, body = m.group(1), m.group(2)
        vm = RE_XML_VERSE_NUM.search(attrs)
        verse_numbers.add(int(vm.group(1)) if vm else 1)

        if RE_XML_EXTEND.search(body) or RE_XML_ELISION.search(body):
            has_melisma = True
        if RE_XML_SYLLABIC_HYPH.search(body):
            has_hyphenated = True

        for tm in RE_XML_TEXT.finditer(body):
            txt = tm.group(1).strip()
            if txt:
                lyric_texts.append(txt)
                if RE_MELISMA_TOKEN.search(txt):
                    has_melisma = True
                if RE_HYPHEN_SYLLABLE.search(txt):
                    has_hyphenated = True

    rights_leaks: List[str] = []
    for rm in RE_XML_RIGHTS.finditer(nfc_xml):
        rtxt = rm.group(1).strip()
        if rtxt and RE_COPYRIGHT_LEAK.search(rtxt) and "public domain" not in rtxt.lower() and "cc0" not in rtxt.lower():
            rights_leaks.append(rtxt[:80])

    dir_leaks: List[str] = []
    for wm in RE_XML_WORDS.finditer(nfc_xml):
        wtxt = wm.group(1).strip()
        if wtxt and RE_COPYRIGHT_LEAK.search(wtxt):
            dir_leaks.append(wtxt[:80])

    lyr_joined = " ".join(lyric_texts)
    max_verse = max(verse_numbers) if verse_numbers else 0
    has_v3plus = max_verse >= 3
    scripts = detect_scripts(lyr_joined)
    has_latin_ext = bool(RE_LATIN_EXT.search(lyr_joined))
    has_nonlatin = bool(RE_NONLATIN.search(lyr_joined))

    return {
        "has_sys_lyr": bool(verse_numbers),
        "verse_numbers": sorted(verse_numbers),
        "max_verse": max_verse,
        "has_multiverse": max_verse >= 2,
        "has_v3plus": has_v3plus,
        "has_melisma": has_melisma,
        "is_choral_melisma_multiverse": bool(has_melisma and has_v3plus),
        "has_hyphenated_syllables": has_hyphenated,
        "has_latin_ext": has_latin_ext,
        "has_nonlatin": has_nonlatin,
        "has_diacritics": has_latin_ext or has_nonlatin,
        "scripts": scripts,
        "copyright_rights_leaks": rights_leaks,
        "copyright_dir_leaks": dir_leaks,
        "corrupt_unicode": corrupt,
    }


def read_musicxml_file(path: pathlib.Path) -> str:
    """Read `.musicxml`, `.xml`, `.musicxml.gz`, or `.mxl` to a UTF-8 string."""
    low = path.name.lower()
    if low.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    if low.endswith(".mxl"):
        with zipfile.ZipFile(path, "r") as zf:
            xml_names = [
                n for n in zf.namelist()
                if n.lower().endswith((".xml", ".musicxml")) and not n.startswith("META-INF/")
            ]
            if not xml_names:
                return ""
            return zf.read(xml_names[0]).decode("utf-8", errors="replace")
    return path.read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Row Filtering, Normalization & VARIANCE.md v5 Construction
# ---------------------------------------------------------------------------

def _infer_max_staves(row: Dict[str, Any], bekerns: Sequence[str]) -> int:
    if isinstance(row.get("max_staves"), int) and row["max_staves"] > 0:
        return int(row["max_staves"])
    max_st = 1
    for bk in bekerns:
        # Count staff declarations or <staff> markers
        n_part = bk.count("<part>")
        n_staff = bk.count("<staff>")
        st = max(n_part, n_staff, 1)
        if st > max_st:
            max_st = st
    return max_st


def _infer_tier(max_staves: int, explicit_tier: Optional[str]) -> str:
    if explicit_tier in ahv.CANONICAL_TIERS:
        return str(explicit_tier)
    if max_staves >= 8:
        return "T6_large_band_orch"
    if max_staves in (3, 5, 6, 7):
        return "T5_ensemble"
    if max_staves == 4:
        return "T4_quartet_satb"
    if max_staves == 2:
        return "T3_keyboard"
    return "T1_solo"


def _is_choral_or_vocal(row: Dict[str, Any], joined_bk: str, lyr_info: Dict[str, Any]) -> bool:
    if lyr_info["has_sys_lyr"]:
        return True
    meta_blob = " ".join(
        str(row.get(k, "") or "")
        for k in ("style", "purpose", "source_id", "tier", "work_id")
    )
    return bool(RE_CHORAL_VOCAL_HINT.search(meta_blob) or RE_CHORAL_VOCAL_HINT.search(joined_bk))


_BEKERN_FILE_CACHE: Dict[str, str] = {}


def _resolve_bekern_contents(raw_bekerns: Sequence[str]) -> Tuple[List[str], bool]:
    """Resolve `bekerns` entries that may be either inline token strings OR on-disk `.bekern`/`.txt` paths."""
    contents: List[str] = []
    any_path = False
    for item in raw_bekerns:
        s = item.strip()
        if (
            "\n" not in s
            and len(s) < 512
            and (s.lower().endswith(".bekern") or s.lower().endswith(".txt"))
            and ("<schema:" not in s and "clef-" not in s)
        ):
            cached = _BEKERN_FILE_CACHE.get(s)
            if cached is None:
                p = pathlib.Path(s)
                cached = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
                if len(_BEKERN_FILE_CACHE) > 200_000:
                    _BEKERN_FILE_CACHE.clear()
                _BEKERN_FILE_CACHE[s] = cached
            contents.append(unicodedata.normalize("NFC", cached))
            any_path = True
        else:
            contents.append(unicodedata.normalize("NFC", item))
    return contents, any_path


def filter_and_normalize_row(
    row: Dict[str, Any],
    *,
    require_choir: bool = True,
    min_verse: int = 1,
    require_melisma: bool = False,
    require_diacritics: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate a candidate row and return `(v5_compliant_row, None)` or `(None, reason)`."""
    # 1. Enforce layer_mask == 15 strictly
    lm = row.get("layer_mask")
    if not isinstance(lm, int) or isinstance(lm, bool) or lm != 15:
        return None, f"invalid_layer_mask:{lm}"

    # 2. Strict commercial-clean license allowlist
    lic_ok, canon_lic, lic_err = normalize_commercial_license(row.get("license"))
    if not lic_ok:
        return None, lic_err

    # 3. Hard quarantine & 20c-PD gate
    q_ok, q_err = check_quarantine_and_pd(row)
    if not q_ok:
        return None, q_err

    # 4. Validate image & bekerns presence
    image = row.get("image")
    if not isinstance(image, str) or not image.strip():
        return None, "missing_image"
    raw_bekerns = row.get("bekerns")
    if not isinstance(raw_bekerns, list) or not raw_bekerns or not all(isinstance(x, str) for x in raw_bekerns):
        return None, "missing_or_empty_bekerns"

    # 5. Resolve on-disk .bekern paths if needed, NFC normalize & check corrupt Unicode (U+FFFD / U+26A0)
    bekerns, were_paths = _resolve_bekern_contents(raw_bekerns)
    if not any(bk.strip() for bk in bekerns):
        return None, "missing_or_empty_bekerns"
    joined_bk = "\n".join(bekerns)

    lyr_info = analyze_bekern_lyrics(bekerns)
    if lyr_info["corrupt_unicode"]:
        return None, f"corrupt_unicode:{lyr_info['corrupt_unicode']}"

    # 6. Zero copyright <dir> leaks & zero <harm>-in-<dir> leaks
    if lyr_info["copyright_dir_leaks"]:
        return None, f"copyright_dir_leak:{lyr_info['copyright_dir_leaks'][0]}"
    if lyr_info["harm_leaked_into_dir"]:
        return None, "harm_leaked_into_dir"

    # Optional raw MusicXML check if path provided in row["musicxml_path"]
    xml_path_str = row.get("musicxml_path")
    if isinstance(xml_path_str, str) and xml_path_str.strip():
        xml_p = pathlib.Path(xml_path_str)
        if xml_p.is_file():
            xml_info = analyze_musicxml_text(read_musicxml_file(xml_p))
            if xml_info["corrupt_unicode"]:
                return None, f"musicxml_corrupt_unicode:{xml_info['corrupt_unicode']}"
            if xml_info["copyright_rights_leaks"]:
                return None, f"musicxml_copyright_rights:{xml_info['copyright_rights_leaks'][0]}"
            if xml_info["copyright_dir_leaks"]:
                return None, f"musicxml_copyright_dir:{xml_info['copyright_dir_leaks'][0]}"

    # 7. Choral / vocal, verse, melisma, and diacritic filters
    if require_choir and not _is_choral_or_vocal(row, joined_bk, lyr_info):
        return None, "not_choral_or_vocal"
    if not lyr_info["has_sys_lyr"]:
        return None, "missing_sys_lyr"
    if lyr_info["max_verse"] < min_verse:
        return None, f"verse_below_min:{lyr_info['max_verse']}<{min_verse}"
    if require_melisma and not lyr_info["has_melisma"]:
        return None, "missing_melisma"
    if require_diacritics and not lyr_info["has_diacritics"]:
        return None, "missing_diacritics"

    # 8. Assemble 14-field Canonical Row Schema + var10 + choir_unicode_meta
    max_staves = _infer_max_staves(row, bekerns)
    domain = row.get("domain") if row.get("domain") in ahv.CANONICAL_DOMAINS else "printed"
    if domain == "neg_control":
        return None, "neg_control_excluded"
    capture = row.get("capture") if row.get("capture") in ahv.CANONICAL_CAPTURES else (
        "photo" if image.lower().endswith("_photo.jpg") else "clean"
    )
    era = row.get("era") if row.get("era") in ahv.CANONICAL_ERAS else "19c"
    orientation = row.get("orientation") if row.get("orientation") in ahv.CANONICAL_ORIENTATIONS else "portrait"
    tier = _infer_tier(max_staves, row.get("tier"))

    generator = row.get("generator")
    if not isinstance(generator, str) or "@" not in generator or not generator.split("@", 1)[0].strip() or not generator.split("@", 1)[1].strip():
        generator = GENERATOR_DEFAULT

    source_id = str(row.get("source_id") or "v5wave_choir_unicode").strip()
    style = str(row.get("style") or "choral_vocal").strip()
    purpose = str(row.get("purpose") or "vocal_choral_satb").strip()
    xml_ref = row.get("xml_ref") if isinstance(row.get("xml_ref"), dict) else None

    out_row: Dict[str, Any] = {
        "image": image.strip(),
        "bekerns": list(raw_bekerns) if were_paths else bekerns,
        "layer_mask": 15,
        "domain": domain,
        "license": canon_lic,
        "source_id": source_id,
        "xml_ref": xml_ref,
        "generator": generator,
        "capture": capture,
        "era": era,
        "style": style,
        "purpose": purpose,
        "tier": tier,
        "orientation": orientation,
    }

    # Preserve optional metadata fields if present
    for opt_k in ("work_id", "composer", "title", "dpi", "width", "height", "font", "music_font", "text_font", "hw_meta"):
        if opt_k in row and row[opt_k] is not None:
            out_row[opt_k] = row[opt_k]

    # Compute v5 10D Hypercube coordinates (`var10`)
    v5_feat = v5.extract_v5_notation_features(
        joined_bk=joined_bk,
        max_staves=max_staves,
        has_pedaling=("ped" in joined_bk or "pedal-" in joined_bk),
        has_cue=("cue" in joined_bk),
        dual_std_tab=False,
        has_hopo=False,
        has_bend=False,
        tab_empty_fret=False,
        is_cutaway=False,
        has_multirest_ge2=bool(v5._RE_MULTIREST_SPAN.search(joined_bk)),
    )
    v10 = v5.backfill_var10(
        out_row,
        domain=domain,
        era=era,
        style=style,
        orientation=orientation,
        capture=capture,
        max_staves=max_staves,
        joined_bk=joined_bk,
        v5_feat=v5_feat,
    )
    out_row["var10"] = {
        "genre": v10["D1_genre"],
        "era": v10["D2_era"],
        "tier_staves": v10["D3_tier_staves"],
        "engraver_style": v10["D4_engraver_style"],
        "idiom": list(v10["D5_idiom"]),
        "font_script": v10["D6_font_script"],
        "scale_dpi": v10["D7_scale_dpi"],
        "media_binding": v10["D8_media_binding"],
        "capture_geom": v10["D9_capture_geom"],
        "l3_control": v10["D10_l3_control"],
    }
    out_row["choir_unicode_meta"] = {
        "max_verse": lyr_info["max_verse"],
        "verse_numbers": lyr_info["verse_numbers"],
        "has_multiverse": lyr_info["has_multiverse"],
        "has_v3plus": lyr_info["has_v3plus"],
        "has_melisma": lyr_info["has_melisma"],
        "is_choral_melisma_multiverse": lyr_info["is_choral_melisma_multiverse"],
        "has_hyphenated_syllables": lyr_info["has_hyphenated_syllables"],
        "has_latin_ext": lyr_info["has_latin_ext"],
        "has_nonlatin": lyr_info["has_nonlatin"],
        "has_diacritics": lyr_info["has_diacritics"],
        "scripts": lyr_info["scripts"],
    }

    # Final 14-field canonical schema verification
    schema_errs = ahv.validate_v3_row_schema(out_row)
    if schema_errs:
        return None, f"schema_validation_failed:{','.join(schema_errs)}"

    return out_row, None


# ---------------------------------------------------------------------------
# Batch Builder & Audit Runner
# ---------------------------------------------------------------------------

def _work_id_for_row(row: Dict[str, Any]) -> str:
    if row.get("work_id"):
        return str(row["work_id"])
    xr = row.get("xml_ref")
    if isinstance(xr, dict) and xr.get("sha256"):
        return str(xr["sha256"])[:16]
    return hashlib.sha256(str(row.get("image", "")).encode("utf-8")).hexdigest()[:16]


def build_wave(
    rows: Iterable[Dict[str, Any]],
    *,
    require_choir: bool = True,
    min_verse: int = 1,
    require_melisma: bool = False,
    require_diacritics: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Filter, normalize, and audit a stream of candidate rows into a v5 wave."""
    kept: List[Dict[str, Any]] = []
    reject_counts: collections.Counter[str] = collections.Counter()
    license_counts: collections.Counter[str] = collections.Counter()
    source_counts: collections.Counter[str] = collections.Counter()
    script_counts: collections.Counter[str] = collections.Counter()

    acc = v5.Variance10DAccumulator(min_pages=15, min_works=5, min_joint_rows=10000)

    total_in = 0
    n_diacritics = 0
    n_nonlatin = 0
    n_multiverse = 0
    n_v3plus = 0
    n_melisma = 0
    n_melisma_multiverse = 0
    n_hyphenated = 0

    for row in rows:
        total_in += 1
        norm, err = filter_and_normalize_row(
            row,
            require_choir=require_choir,
            min_verse=min_verse,
            require_melisma=require_melisma,
            require_diacritics=require_diacritics,
        )
        if norm is None:
            reason_key = (err or "unknown").split(":", 1)[0]
            reject_counts[reason_key] += 1
            continue

        kept.append(norm)
        license_counts[norm["license"]] += 1
        source_counts[norm["source_id"]] += 1

        meta = norm["choir_unicode_meta"]
        if meta["has_diacritics"]:
            n_diacritics += 1
        if meta["has_nonlatin"]:
            n_nonlatin += 1
        if meta["has_multiverse"]:
            n_multiverse += 1
        if meta["has_v3plus"]:
            n_v3plus += 1
        if meta["has_melisma"]:
            n_melisma += 1
        if meta["is_choral_melisma_multiverse"]:
            n_melisma_multiverse += 1
        if meta["has_hyphenated_syllables"]:
            n_hyphenated += 1
        for sc in meta["scripts"]:
            script_counts[sc] += 1

        joined_bk = "\n".join(norm["bekerns"])
        acc.add_row(
            norm,
            work_id=_work_id_for_row(norm),
            domain=norm["domain"],
            era=norm["era"],
            style=norm["style"],
            orientation=norm["orientation"],
            capture=norm["capture"],
            max_staves=_infer_max_staves(norm, norm["bekerns"]),
            joined_bk=joined_bk,
            has_pedaling=("ped" in joined_bk or "pedal-" in joined_bk),
            has_cue=("cue" in joined_bk),
            dual_std_tab=False,
            has_hopo=False,
            has_bend=False,
            tab_empty_fret=False,
            is_cutaway=False,
            has_multirest_ge2=bool(v5._RE_MULTIREST_SPAN.search(joined_bk)),
        )

    v5_summary = acc.finalize()
    n_kept = len(kept)
    denom = max(1, n_kept)
    diacritics_pct = round(100.0 * n_diacritics / denom, 2)
    nonlatin_pct = round(100.0 * n_nonlatin / denom, 2)
    v3plus_pct = round(100.0 * n_v3plus / denom, 2)
    melisma_pct = round(100.0 * n_melisma / denom, 2)

    report: Dict[str, Any] = {
        "wave": "V5Wave-Choir-Unicode-Lyrics",
        "schema_version": "variance_v5",
        "total_input_rows": total_in,
        "kept_rows": n_kept,
        "rejected_rows": total_in - n_kept,
        "reject_reasons": dict(reject_counts),
        "licenses": dict(license_counts),
        "sources": dict(source_counts),
        "metrics": {
            "diacritics_pages": n_diacritics,
            "diacritics_pct": diacritics_pct,
            "nonlatin_pages": n_nonlatin,
            "nonlatin_pct": nonlatin_pct,
            "multiverse_v2plus_pages": n_multiverse,
            "choral_v3plus_pages": n_v3plus,
            "choral_v3plus_pct": v3plus_pct,
            "choral_melisma_pages": n_melisma,
            "choral_melisma_pct": melisma_pct,
            "choral_melisma_multiverse_pages": n_melisma_multiverse,
            "hyphenated_syllables_pages": n_hyphenated,
            "scripts": dict(script_counts),
        },
        "hygiene": {
            "layer_mask_15_enforced": True,
            "corrupt_unicode_leaks": 0,
            "copyright_dir_leaks": 0,
            "harm_leaked_into_dir_pages": v5_summary["hygiene"]["harm_leaked_into_dir_pages"],
        },
        "quotas": {
            "diacritics_ge_25pct": diacritics_pct >= TARGET_DIACRITICS_PCT,
            "choral_v3plus_ge_2pct": v3plus_pct >= TARGET_CHORAL_V3PLUS_PCT,
            "choral_melisma_multiverse_ge_150p": n_melisma_multiverse >= TARGET_CHORAL_MELISMA_MULTIVERSE_PAGES,
        },
        "v5_10d": {
            "choral_melisma_multiverse": v5_summary["t3_risk_slices"]["slices"]["choral_melisma_multiverse"],
            "choral_melisma": v5_summary["v5_primitives"]["choral_melisma"],
            "choral_v3plus": v5_summary["v5_primitives"]["choral_v3plus"],
        },
    }
    return kept, report


def _iter_jsonl_rows(paths: Sequence[pathlib.Path]) -> Iterable[Dict[str, Any]]:
    for p in paths:
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build & audit V5Wave-Choir-Unicode-Lyrics JSONL manifest (VARIANCE.md v5)."
    )
    ap.add_argument("--input", nargs="+", required=True, help="Input candidate JSONL manifest(s).")
    ap.add_argument("--out", required=True, help="Output VARIANCE.md v5 JSONL manifest path.")
    ap.add_argument("--report-out", default="", help="Optional JSON audit report path.")
    ap.add_argument("--min-verse", type=int, default=1, help="Minimum verse count required (default: 1).")
    ap.add_argument("--require-melisma", action="store_true", help="Keep only rows with melisma (___ / ‿).")
    ap.add_argument("--require-diacritics", action="store_true", help="Keep only rows with diacritics/Non-Latin.")
    ap.add_argument("--no-require-choir", action="store_true", help="Allow non-choral vocal rows with <sys_lyr>.")
    ap.add_argument(
        "--strict-quotas",
        action="store_true",
        help="Exit with code 2 if wave quotas (diacritics>=25%%, v3plus>=2%%, melisma_multiverse>=150p) fail.",
    )
    args = ap.parse_args(argv)

    in_paths = [pathlib.Path(p) for p in args.input]
    kept, report = build_wave(
        _iter_jsonl_rows(in_paths),
        require_choir=not args.no_require_choir,
        min_verse=args.min_verse,
        require_melisma=args.require_melisma,
        require_diacritics=args.require_diacritics,
    )

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(out_path)

    if args.report_out:
        rep_path = pathlib.Path(args.report_out)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_tmp = rep_path.with_suffix(rep_path.suffix + ".tmp")
        rep_tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        rep_tmp.replace(rep_path)

    print(
        f"[V5Wave-Choir-Unicode-Lyrics] in={report['total_input_rows']} "
        f"kept={report['kept_rows']} rejected={report['rejected_rows']} "
        f"diacritics={report['metrics']['diacritics_pct']}% "
        f"v3plus={report['metrics']['choral_v3plus_pct']}% "
        f"melisma_multiverse={report['metrics']['choral_melisma_multiverse_pages']}"
    )

    if args.strict_quotas and not all(report["quotas"].values()):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

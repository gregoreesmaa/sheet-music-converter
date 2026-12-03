#!/usr/bin/env python3
"""Gap-T11 (`multilingual-utf8-l3-boost`):
Closes uncovered VARIANCE.md v3 §1.4 Layer-3 subcategories (CPU-only, zero bytes on C:):
  1. Multilingual UTF-8 Diacritics (`>=25%` vocal/choral & `>=15%` `<tempo>`/`<dir>`
     with Nordic/Baltic/Slavic/Latin-Ext `ä/ö/ü/õ/é/ñ/ł/ž/å/ø/æ` + `>=5%` bilingual
     stacked verses & 3-4+-verse melismatic stacks `___`, hyphens, `‿`).
  2. Baroque Continuo `<fb>` (`>=4%` target; multi-row stacks `6/4`, `7/#5/3`,
     chromatic slashes/accidentals, extenders `6___`).
  3. `<reh>` Mix (`50%` letters / `35%` boxed bars / `15%` circled numerals) +
     Graphic `<tempo>` equations (`♩ = 120`, `♩. = 66`, `♩ = ♩.`).

Pipeline:
  Step 1: Scan banked permissive PD vocal/choral/Baroque scores in
          `D:\\tmp\\hw_scale_100x\\repertoire_tails\\manifest.jsonl` +
          `D:\\tmp\\hw_scale_100x\\digital_scores*` -> `banked_index.jsonl`.
  Step 2: Deterministically generate >= 600 verified permissive (`CC0-1.0`)
          MusicXML 3.1 scores + `.musicxml.gz` sidecars + `bekern-full` exports
          via `assembly-serialize.exe bekern --full`:
            - 250 Multilingual UTF-8 vocal/choral scores
            - 200 Baroque continuo scores with multi-row `<figured-bass>`
            - 150 Balanced `<rehearsal>` + graphic `<tempo>` equation scores
  Step 3: Verify 0 OOV, 100% UTF-8 & `bekern-full` round-trip, 100% FSA
          (`BekernFullGrammarState`), and 100% 14-field Canonical Row Schema
          (`audit_hw_variance.validate_v3_row_schema`), writing:
            - `D:\\tmp\\hw_scale_100x\\multilingual_l3_boost\\manifest.jsonl`
            - `D:\\tmp\\hw_scale_100x\\multilingual_l3_boost\\banked_index.jsonl`
            - `D:\\tmp\\hw_scale_100x\\multilingual_l3_boost\\report.json`
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from xml.sax.saxutils import escape as xml_escape

# Force all temporary files onto D: (zero bytes on C:)
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"
pathlib.Path(r"D:\tmp\rerender_full\tmp").mkdir(parents=True, exist_ok=True)

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import audit_hw_variance as ahv  # noqa: E402
import bekern_full as bf  # noqa: E402

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

HW_SCALE_DIR = pathlib.Path(r"D:\tmp\hw_scale_100x")
DEFAULT_OUT_DIR = HW_SCALE_DIR / "multilingual_l3_boost"
DEFAULT_ASER_BIN = _REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"
GENERATOR_TAG = "multilingual_l3_boost@1.0"
SOURCE_ID = "multilingual_l3_boost"
MAX_DUAL_HEAD_TOKENS = 3950

TARGET_DIACRITICS: Tuple[str, ...] = ("ä", "ö", "ü", "õ", "é", "ñ", "ł", "ž", "å", "ø", "æ")
RE_LATIN_EXT = re.compile(r"[\u00C0-\u024F]")
RE_TARGET_DIACRITIC = re.compile(r"[äöüõéñłžåøæÄÖÜÕÉÑŁŽÅØÆ]")

QUARANTINE_SUBSTRINGS = (
    "deb_",
    "debussy",
    "cvc-muscima",
    "muscima",
    "hw-mozart-k458",
    "mozart-k458",
    "k458",
    "openewld",
    "doremi",
    "gallica",
    "btv1b",
    "rism-pdm-hw-intl",
)

PERMISSIVE_LICENSE_TOKENS = (
    "cc0",
    "pdm",
    "public domain",
    "cc-by-4.0",
    "cc-by-3.0",
    "cc-by",
    "mit",
    "bsd",
    "apache",
    "pd",
)

# Regexes for fast O(N) Step-1 scanning of banked MusicXML / MXL / KRN files
RE_LYRIC_BLOCK = re.compile(r"<lyric\b([^>]*)>(.*?)</lyric>", re.S)
RE_TAG_TEXT = re.compile(r"<text\b[^>]*>(.*?)</text>", re.S)
RE_VERSE_ATTR = re.compile(r'number="(\d+)"')
RE_WORDS_TEXT = re.compile(r"<words\b[^>]*>(.*?)</words>", re.S)
RE_FIGURED_BASS = re.compile(r"<figured-bass\b")
RE_REHEARSAL = re.compile(r"<rehearsal\b[^>]*>(.*?)</rehearsal>", re.S)
RE_METRONOME = re.compile(r"<metronome\b")
RE_KRN_FB = re.compile(r"\*\*(?:fb|basso|fig)\b", re.I)
RE_KRN_TEXT = re.compile(r"\*\*text\b", re.I)

LAYER3_TAG_TO_COUNT_KEY: Dict[str, str] = {
    "<sys_lyr>": "sys_lyr",
    "<harm>": "harm",
    "<tempo>": "tempo",
    "<dir>": "dir",
    "<reh>": "reh",
    "<fb>": "fb",
}


# ---------------------------------------------------------------------------
# Step 1: Scan Banked Permissive Scores
# ---------------------------------------------------------------------------


def is_permissive_license(lic: str) -> bool:
    if not lic:
        return False
    low = lic.lower().strip()
    if re.search(r"(^|[^a-z])(nc|nd|arr)([^a-z]|$)", low):
        return False
    for bad in ("non-commercial", "noncommercial", "no-derivatives", "all rights reserved", "copyrighted", "gallica"):
        if bad in low:
            return False
    for ok in PERMISSIVE_LICENSE_TOKENS:
        if ok == "pd":
            if low == "pd" or re.search(r"(^|[^a-z])pd([^a-z]|$)", low):
                return True
        elif ok in low:
            return True
    return False


def is_quarantined(text: str) -> bool:
    low = text.lower()
    return any(q in low for q in QUARANTINE_SUBSTRINGS)


def read_score_text(path: pathlib.Path) -> Optional[str]:
    ext = path.suffix.lower()
    try:
        if ext == ".mxl":
            with zipfile.ZipFile(path, "r") as zf:
                names = [
                    n for n in zf.namelist()
                    if n.lower().endswith((".xml", ".musicxml")) and not n.upper().startswith("META-INF/")
                ]
                if not names:
                    return None
                target = max(names, key=lambda n: zf.getinfo(n).file_size)
                return zf.read(target).decode("utf-8", errors="ignore")
        if ext in (".musicxml", ".xml", ".krn"):
            return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    return None


def _inspect_banked_item(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    p = pathlib.Path(item["path"])
    if not p.is_file():
        return None
    txt = read_score_text(p)
    if not txt:
        return None

    ext = p.suffix.lower()
    has_lyrics = False
    has_utf8_lyr = False
    has_target_diacritic_lyr = False
    has_utf8_dir = False
    has_target_diacritic_dir = False
    max_verse = 0
    has_melisma = False
    has_fb = False
    has_reh = False
    has_metronome = False
    found_diacritics: Set[str] = set()

    if ext == ".krn":
        has_fb = bool(RE_KRN_FB.search(txt))
        has_lyrics = bool(RE_KRN_TEXT.search(txt))
        if has_lyrics:
            if RE_LATIN_EXT.search(txt):
                has_utf8_lyr = True
            for ch in RE_TARGET_DIACRITIC.findall(txt):
                found_diacritics.add(ch.lower())
                has_target_diacritic_lyr = True
    else:
        if "<lyric" in txt:
            lyr_texts: List[str] = []
            for attrs, body in RE_LYRIC_BLOCK.findall(txt):
                has_lyrics = True
                vm = RE_VERSE_ATTR.search(attrs)
                vnum = int(vm.group(1)) if vm else 1
                if vnum > max_verse:
                    max_verse = vnum
                if "<extend" in body:
                    has_melisma = True
                tm = RE_TAG_TEXT.search(body)
                if tm:
                    lyr_texts.append(tm.group(1))
            if lyr_texts:
                joined_lyr = " ".join(lyr_texts)
                if RE_LATIN_EXT.search(joined_lyr):
                    has_utf8_lyr = True
                for ch in RE_TARGET_DIACRITIC.findall(joined_lyr):
                    found_diacritics.add(ch.lower())
                    has_target_diacritic_lyr = True
                if "___" in joined_lyr or "‿" in joined_lyr:
                    has_melisma = True

        if "<words" in txt:
            words_texts = RE_WORDS_TEXT.findall(txt)
            if words_texts:
                joined_w = " ".join(words_texts)
                if RE_LATIN_EXT.search(joined_w):
                    has_utf8_dir = True
                for ch in RE_TARGET_DIACRITIC.findall(joined_w):
                    found_diacritics.add(ch.lower())
                    has_target_diacritic_dir = True

        has_fb = "<figured-bass" in txt
        has_reh = "<rehearsal" in txt
        has_metronome = "<metronome" in txt

    if not (has_utf8_lyr or has_utf8_dir or has_fb or has_reh or has_metronome):
        return None

    tags: List[str] = []
    if has_utf8_lyr:
        tags.append("utf8_vocal_lyrics")
    if has_target_diacritic_lyr:
        tags.append("target_diacritic_lyrics")
    if has_utf8_dir:
        tags.append("utf8_directions")
    if max_verse >= 2:
        tags.append("multiverse_lyrics")
    if max_verse >= 3:
        tags.append("three_plus_verses")
    if has_melisma:
        tags.append("melisma_lyrics")
    if has_fb:
        tags.append("baroque_fb")
    if has_reh:
        tags.append("rehearsal_marks")
    if has_metronome:
        tags.append("metronome_tempo")

    return {
        "path": str(p),
        "source": item["source"],
        "license": item["license"],
        "composer": item.get("composer", ""),
        "title": item.get("title", ""),
        "format": ext.lstrip("."),
        "sha256": item.get("sha256", ""),
        "tags": tags,
        "max_verse": max_verse,
        "diacritics": sorted(found_diacritics),
    }


def scan_banked_scores(
    hw_scale_dir: pathlib.Path = HW_SCALE_DIR,
    out_path: Optional[pathlib.Path] = None,
    max_workers: int = 8,
) -> Dict[str, Any]:
    """Scan banked permissive PD scores for existing UTF-8 vocal/choral, `<fb>`, `<reh>`, `<tempo>`."""
    t0 = time.time()
    manifests: List[Tuple[str, pathlib.Path]] = [
        ("repertoire_tails", hw_scale_dir / "repertoire_tails" / "manifest.jsonl"),
        ("digital_scores_pd", hw_scale_dir / "digital_scores_pd" / "manifest_pd_digital_scores_all_eras.jsonl"),
        ("digital_scores_intl", hw_scale_dir / "digital_scores_intl" / "manifest_digital_scores.jsonl"),
        ("digital_scores_inst_p1", hw_scale_dir / "digital_scores_instruments" / "part1_conductor_transposing" / "manifest.jsonl"),
        ("digital_scores_inst_p2", hw_scale_dir / "digital_scores_instruments" / "part2_single_rare" / "manifest.jsonl"),
    ]

    candidates: List[Dict[str, Any]] = []
    seen_paths: Set[str] = set()
    seen_shas: Set[str] = set()
    total_input = 0
    skipped_license = 0
    skipped_quarantine = 0

    for pool_name, fp in manifests:
        if not fp.is_file():
            continue
        with open(fp, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                total_input += 1
                d = json.loads(line)
                lic = str(d.get("license") or "").strip()
                if not is_permissive_license(lic):
                    skipped_license += 1
                    continue
                raw_p = str(d.get("musicxml") or d.get("path") or d.get("file_path") or "").strip()
                if not raw_p:
                    continue
                if is_quarantined(raw_p) or is_quarantined(str(d.get("title") or "")) or is_quarantined(str(d.get("composer") or "")):
                    skipped_quarantine += 1
                    continue
                norm_p = raw_p.lower().replace("/", "\\")
                if norm_p in seen_paths:
                    continue
                sha = str(d.get("sha256") or "").strip()
                if sha and sha in seen_shas:
                    continue
                seen_paths.add(norm_p)
                if sha:
                    seen_shas.add(sha)
                candidates.append({
                    "path": raw_p,
                    "source": f"{pool_name}:{d.get('source') or 'unknown'}",
                    "license": lic,
                    "composer": str(d.get("composer") or ""),
                    "title": str(d.get("title") or ""),
                    "sha256": sha,
                })

    hits: List[Dict[str, Any]] = []
    tag_counts: Dict[str, int] = collections.Counter()
    diacritic_counts: Dict[str, int] = collections.Counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_inspect_banked_item, candidates):
            if res is not None:
                hits.append(res)
                for t in res["tags"]:
                    tag_counts[t] += 1
                for ch in res["diacritics"]:
                    diacritic_counts[ch] += 1

    hits.sort(key=lambda r: (r["source"], r["path"]))
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fout:
            for h in hits:
                fout.write(json.dumps(h, ensure_ascii=False) + "\n")
        os.replace(tmp, out_path)

    return {
        "total_input_rows": total_input,
        "unique_permissive_candidates": len(candidates),
        "skipped_license": skipped_license,
        "skipped_quarantine": skipped_quarantine,
        "indexed_hits": len(hits),
        "tag_counts": dict(sorted(tag_counts.items())),
        "target_diacritic_doc_counts": {ch: diacritic_counts.get(ch, 0) for ch in TARGET_DIACRITICS},
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Step 2: Musical Building Blocks & Multilingual Corpora (CC0-1.0 Original)
# ---------------------------------------------------------------------------

# Each syllable tuple: (text, syllabic, has_extend)
# syllabic in {"single", "begin", "middle", "end"}
# All phrases are original CC0-1.0 public-domain-safe folk/choral texts crafted
# to exercise authentic Nordic/Baltic/Slavic/Latin-Extended UTF-8 diacritics,
# hyphenation, melismatic extenders (`<extend/>` / `___`), and elisions (`‿`).

LANGUAGE_PACKS: Dict[str, Dict[str, Any]] = {
    "estonian": {
        "name": "Estonian",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("Täpselt ja õrnalt", 88),
            ("Rõõmsalt, kergelt", 112),
            ("Rahulikult, sügavalt", 72),
            ("Elavalt ja voolavalt", 120),
        ],
        "dirs": ["õrnalt", "sügavalt", "rõõmsalt", "tõusvalt", "vaikselt", "häälekalt"],
        "verses": [
            [
                ("Päi", "begin", False), ("ke", "end", False), ("tõu", "begin", False), ("seb", "end", False),
                ("üle", "single", True), ("mõe", "begin", False), ("da", "end", False), ("jõe,", "single", True),
                ("täh", "begin", False), ("ted", "end", False), ("sä", "begin", False), ("ra", "middle", False),
                ("vad", "end", False), ("öö", "single", True), ("sü‿a", "begin", False), ("mes.", "end", True),
            ],
            [
                ("Õh", "begin", False), ("tu", "end", False), ("tuul", "single", True), ("kõ", "begin", False),
                ("ne", "middle", False), ("leb", "end", False), ("jär", "begin", False), ("ve", "end", False),
                ("ää", "begin", False), ("res,", "end", True), ("külm", "single", False), ("kaste", "single", False),
                ("lang", "begin", False), ("eb", "end", False), ("mõi", "begin", False), ("sa.", "end", True),
            ],
            [
                ("Mä", "begin", False), ("gi", "end", False), ("kõr", "begin", False), ("ge", "end", True),
                ("hõ", "begin", False), ("be", "middle", False), ("da", "end", False), ("ne,", "single", False),
                ("lau", "begin", False), ("la", "end", False), ("me", "single", False), ("kõik", "single", True),
                ("ü", "begin", False), ("hel", "end", False), ("hää", "begin", False), ("lel.", "end", True),
            ],
            [
                ("Rõõm", "single", True), ("ja", "single", False), ("ra", "begin", False), ("hu", "end", False),
                ("käi", "begin", False), ("vad", "end", False), ("kõr", "begin", False), ("vu", "end", False),
                ("ti,", "single", True), ("sü", "begin", False), ("da", "end", False), ("hõis", "begin", False),
                ("kab", "end", False), ("ke", "begin", False), ("va", "middle", False), ("del.", "end", True),
            ],
        ],
    },
    "finnish": {
        "name": "Finnish",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("Hitaasti ja lämpimästi", 68),
            ("Kevyesti, päivänvalossa", 104),
            ("Juhlavasti, ylväästi", 80),
            ("Riemukkaasti, räväkästi", 124),
        ],
        "dirs": ["lämpimästi", "hiljaa", "kevyesti", "sydämellisesti", "ylpeästi", "hämärästi"],
        "verses": [
            [
                ("Yö", "single", True), ("on", "single", False), ("tyy", "begin", False), ("ni", "end", False),
                ("jär", "begin", False), ("ven", "end", False), ("pääl", "begin", False), ("lä,", "end", True),
                ("täh", "begin", False), ("det", "end", False), ("lois", "begin", False), ("ta", "middle", False),
                ("vat", "end", False), ("y", "begin", False), ("lhääl", "middle", False), ("lä.", "end", True),
            ],
            [
                ("Läm", "begin", False), ("min", "end", False), ("tuu", "begin", False), ("li", "end", True),
                ("käy", "single", False), ("met", "begin", False), ("sän", "end", False), ("lä", "begin", False),
                ("pi,", "end", True), ("lin", "begin", False), ("nut", "end", False), ("lau", "begin", False),
                ("la", "middle", False), ("vat", "end", False), ("ää", "begin", False), ("neen.", "end", True),
            ],
            [
                ("Päi", "begin", False), ("vä", "end", False), ("nöy", "begin", False), ("räs", "middle", False),
                ("ti", "end", True), ("läh", "begin", False), ("tee", "end", False), ("pois,", "single", True),
                ("kyyn", "begin", False), ("el", "end", False), ("hel", "begin", False), ("mei", "middle", False),
                ("lee", "end", False), ("yö", "begin", False), ("hön", "end", False), ("näin.", "single", True),
            ],
            [
                ("Kuu", "single", True), ("lo", "begin", False), ("aa", "end", False), ("häm", "begin", False),
                ("ä", "middle", False), ("rään", "end", True), ("ma", "begin", False), ("jaan,", "end", False),
                ("rau", "begin", False), ("ha", "end", False), ("säi", "begin", False), ("lyy", "end", True),
                ("sy", "begin", False), ("dä", "middle", False), ("mes", "middle", False), ("sä.", "end", True),
            ],
        ],
    },
    "german": {
        "name": "German",
        "era_choices": ("19c", "20c_21c"),
        "style": "romantic_art_song",
        "tempos": [
            ("Mäßig bewegt", 96),
            ("Ruhig und zärtlich", 66),
            ("Fröhlich, beschwingt", 116),
            ("Feierlich, getragen", 60),
        ],
        "dirs": ["zärtlich", "inniglich", "fröhlich", "träge", "wütend", "süßlich"],
        "verses": [
            [
                ("Ü", "begin", False), ("ber", "end", False), ("Wäl", "begin", False), ("der", "end", False),
                ("schwebt", "single", True), ("der", "single", False), ("Schnee,", "single", True), ("küh", "begin", False),
                ("le", "end", False), ("Lüf", "begin", False), ("te", "end", False), ("weh'n", "single", True),
                ("am", "single", False), ("grü", "begin", False), ("nen", "end", False), ("See.", "single", True),
            ],
            [
                ("Träu", "begin", False), ("me", "end", False), ("blüh'n", "single", True), ("im", "single", False),
                ("Morg", "begin", False), ("en", "middle", False), ("glanz,", "end", True), ("Vö", "begin", False),
                ("glein", "end", False), ("sin", "begin", False), ("gen", "end", False), ("sü", "begin", False),
                ("ßen", "end", False), ("Rei", "begin", False), ("hen", "middle", False), ("tanz.", "end", True),
            ],
            [
                ("Hörst", "single", True), ("du", "single", False), ("nicht", "single", False), ("der", "single", False),
                ("Glö", "begin", False), ("cklein", "end", True), ("Klang,", "single", True), ("tief", "single", False),
                ("im", "single", False), ("Tä", "begin", False), ("ler", "end", False), ("schallt", "single", False),
                ("der", "single", False), ("Chö", "begin", False), ("re", "end", False), ("Sang.", "single", True),
            ],
            [
                ("Früh", "begin", False), ("ling", "end", False), ("grüßt", "single", True), ("mit", "single", False),
                ("wärm", "begin", False), ("rem", "end", False), ("Licht,", "single", True), ("öf", "begin", False),
                ("fnet", "end", False), ("Blü", "begin", False), ("ten", "end", False), ("zart", "single", False),
                ("im", "single", False), ("Mör", "begin", False), ("gen", "middle", False), ("licht.", "end", True),
            ],
        ],
    },
    "french": {
        "name": "French",
        "era_choices": ("19c", "20c_21c"),
        "style": "romantic_art_song",
        "tempos": [
            ("Très modéré", 84),
            ("Léger et gracieux", 114),
            ("Rêveur, sans hâte", 64),
            ("Animé et décidé", 126),
        ],
        "dirs": ["très doux", "léger", "rêveur", "cédé", "éclatant", "très lié"],
        "verses": [
            [
                ("L'é", "begin", False), ("toile", "end", True), ("bril", "begin", False), ("le", "end", False),
                ("sur", "single", False), ("l'é", "begin", False), ("tang,", "end", True), ("l'â‿me", "single", False),
                ("rê", "begin", False), ("ve", "end", False), ("au", "single", False), ("vent", "single", True),
                ("d'é", "begin", False), ("té", "end", True), ("char", "begin", False), ("mant.", "end", True),
            ],
            [
                ("Près", "single", True), ("du", "single", False), ("chên", "begin", False), ("e", "end", False),
                ("dé", "begin", False), ("jà", "end", False), ("vieux,", "single", True), ("chan", "begin", False),
                ("te", "end", False), ("l'oi", "begin", False), ("seau", "end", False), ("d'a‿mour", "single", True),
                ("joy", "begin", False), ("eux", "end", False), ("aux", "single", False), ("cieux.", "single", True),
            ],
            [
                ("Sous", "single", False), ("la", "single", False), ("lune", "single", True), ("é", "begin", False),
                ("clai", "middle", False), ("rée,", "end", True), ("tout", "single", False), ("s'a", "begin", False),
                ("pai", "middle", False), ("se", "end", False), ("en", "single", False), ("la", "single", False),
                ("val", "begin", False), ("lée", "end", True), ("sa", "begin", False), ("crée.", "end", True),
            ],
            [
                ("Cœur", "single", True), ("fi", "begin", False), ("dè", "middle", False), ("le,", "end", False),
                ("é", "begin", False), ("cou", "middle", False), ("te", "end", False), ("bien,", "single", True),
                ("l'har", "begin", False), ("mo", "middle", False), ("ni", "middle", False), ("e", "end", False),
                ("ne", "single", False), ("craint", "single", True), ("plus", "single", False), ("rien.", "single", True),
            ],
        ],
    },
    "spanish": {
        "name": "Spanish",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("Lento, con añoranza", 68),
            ("Alegre y español", 118),
            ("Andando con pasión", 92),
            ("Vivo, rítmico", 128),
        ],
        "dirs": ["con emoción", "dulce sueño", "español", "más lento", "cálido", "con cariño"],
        "verses": [
            [
                ("Sue", "begin", False), ("ña", "end", False), ("el", "single", False), ("ni", "begin", False),
                ("ño", "end", True), ("con", "single", False), ("la", "single", False), ("mar,", "single", True),
                ("bri", "begin", False), ("lla", "end", False), ("el", "single", False), ("sol", "single", True),
                ("en", "single", False), ("su", "single", False), ("can", "begin", False), ("tar.", "end", True),
            ],
            [
                ("Ma", "begin", False), ("ña", "middle", False), ("ni", "middle", False), ("ta", "end", True),
                ("de", "single", False), ("a‿bril,", "single", False), ("o", "begin", False), ("to", "middle", False),
                ("ño", "end", True), ("y‿el", "single", False), ("río", "single", True), ("a", "begin", False),
                ("zul", "end", False), ("co", "begin", False), ("rre", "end", False), ("allí.", "single", True),
            ],
            [
                ("Can", "begin", False), ("ción", "end", True), ("tier", "begin", False), ("na", "end", False),
                ("del", "single", False), ("co", "begin", False), ("ra", "middle", False), ("zón,", "end", True),
                ("lle", "begin", False), ("va", "end", False), ("a", "begin", False), ("le", "middle", False),
                ("grí", "middle", False), ("a", "end", True), ("y", "single", False), ("paz.", "single", True),
            ],
            [
                ("Mont", "begin", False), ("a", "middle", False), ("ña", "end", True), ("al", "begin", False),
                ("ta", "end", False), ("de", "single", False), ("le", "begin", False), ("ón,", "end", True),
                ("cú", "begin", False), ("bre", "middle", False), ("nos", "end", False), ("con", "single", False),
                ("tu", "single", False), ("ben", "begin", False), ("di", "middle", False), ("ción.", "end", True),
            ],
        ],
    },
    "polish": {
        "name": "Polish",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("Śpiewnie i płynnie", 86),
            ("Żywo, z ogniem", 124),
            ("Łagodnie, spokojnie", 70),
            ("Uroczyście, szeroko", 76),
        ],
        "dirs": ["śpiewnie", "łagodnie", "czule", "żywo", "płynnie", "dźwięcznie"],
        "verses": [
            [
                ("Słoń", "begin", False), ("ce", "end", False), ("wschó", "begin", False), ("dzi", "end", True),
                ("nad", "single", False), ("łą", "begin", False), ("ką", "end", True), ("złot", "begin", False),
                ("ą,", "end", False), ("pły", "begin", False), ("nie", "end", False), ("pieśń", "single", True),
                ("z", "single", False), ("cich", "begin", False), ("ą", "end", False), ("tęsk", "begin", False),
            ],
            [
                ("Ła", "begin", False), ("god", "middle", False), ("ny", "end", False), ("wiatr", "single", True),
                ("szu", "begin", False), ("mi", "end", False), ("w", "single", False), ("ga", "begin", False),
                ("łę", "middle", False), ("ziach,", "end", True), ("gwiaz", "begin", False), ("dy", "end", False),
                ("lśnią", "single", True), ("w", "single", False), ("noc", "begin", False), ("y.", "end", True),
            ],
            [
                ("Dźwię", "begin", False), ("czy", "end", False), ("dzwon", "single", True), ("z", "single", False),
                ("da", "begin", False), ("le", "middle", False), ("kiej", "end", False), ("wie", "begin", False),
                ("ży,", "end", True), ("ser", "begin", False), ("ce", "end", False), ("peł", "begin", False),
                ("ne", "end", False), ("ciep", "begin", False), ("łej", "end", False), ("wiar.", "single", True),
            ],
            [
                ("Błę", "begin", False), ("kit", "end", False), ("nie", "begin", False), ("ba", "end", True),
                ("nad", "single", False), ("Wis", "begin", False), ("łą", "end", True), ("lśni,", "single", True),
                ("śpie", "begin", False), ("waj", "middle", False), ("my", "end", False), ("raz", "begin", False),
                ("em", "end", False), ("w", "single", False), ("te", "single", False), ("dni.", "single", True),
            ],
        ],
    },
    "czech": {
        "name": "Czech",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("Živě a vesele", 118),
            ("Něžně, klidně", 72),
            ("Mírně, zpěvně", 92),
            ("Slavnostně, široce", 78),
        ],
        "dirs": ["něžně", "živě", "zpěvně", "vroucně", "klidně", "radostně"],
        "verses": [
            [
                ("Ži", "begin", False), ("vot", "end", False), ("ply", "begin", False), ("ne", "end", False),
                ("ja", "begin", False), ("ko", "end", False), ("ře", "begin", False), ("ka,", "end", True),
                ("hvěz", "begin", False), ("dy", "end", False), ("zá", "begin", False), ("ří", "end", True),
                ("nad", "single", False), ("hor", "begin", False), ("a", "middle", False), ("mi.", "end", True),
            ],
            [
                ("Rů", "begin", False), ("že", "end", False), ("kve", "begin", False), ("tou", "end", True),
                ("v", "single", False), ("tich", "begin", False), ("ém", "end", False), ("há", "begin", False),
                ("ji,", "end", True), ("slá", "begin", False), ("vík", "end", False), ("zpí", "begin", False),
                ("vá", "end", True), ("něž", "begin", False), ("nou", "end", False), ("píseň.", "single", True),
            ],
            [
                ("Čis", "begin", False), ("tý", "end", False), ("pram", "begin", False), ("en", "end", True),
                ("šum", "begin", False), ("í", "end", False), ("v", "single", False), ("le", "begin", False),
                ("se,", "end", True), ("vítr", "single", False), ("ne", "begin", False), ("se", "end", False),
                ("ra", "begin", False), ("dost", "end", False), ("svě", "begin", False), ("tu.", "end", True),
            ],
            [
                ("Dě", "begin", False), ("ku", "middle", False), ("je", "middle", False), ("me", "end", False),
                ("za", "single", False), ("svět", "begin", False), ("lo", "end", True), ("dne,", "single", True),
                ("mír", "single", True), ("ať", "single", False), ("vlád", "begin", False), ("ne", "end", False),
                ("v", "single", False), ("kaž", "begin", False), ("dém", "end", False), ("srd.", "single", True),
            ],
        ],
    },
    "scandinavian": {
        "name": "Norwegian/Danish/Swedish",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("Roligt og ærbødig", 72),
            ("Långsamt och ömt", 66),
            ("Livligt, med glæde", 116),
            ("Åbent og højtideligt", 82),
        ],
        "dirs": ["ömt", "ærbødig", "følsomt", "långsamt", "åbent", "sødt"],
        "verses": [
            [
                ("Å", "single", True), ("hør", "single", False), ("vor", "single", False), ("sang", "single", True),
                ("ved", "single", False), ("fjor", "begin", False), ("dens", "end", False), ("bred,", "single", True),
                ("hvor", "single", False), ("sol", "begin", False), ("en", "end", False), ("går", "single", True),
                ("i", "single", False), ("hø", "begin", False), ("jen", "end", False), ("fred.", "single", True),
            ],
            [
                ("Bøl", "begin", False), ("ger", "end", False), ("rull", "begin", False), ("er", "end", True),
                ("o", "begin", False), ("ver", "end", False), ("blå", "single", True), ("sjø,", "single", True),
                ("kær", "begin", False), ("lig", "middle", False), ("hed", "end", False), ("skal", "single", False),
                ("al", "begin", False), ("drig", "end", False), ("for", "begin", False), ("gå.", "end", True),
            ],
            [
                ("Vår", "single", True), ("vind", "single", False), ("blå", "begin", False), ("ser", "end", False),
                ("mjukt", "single", True), ("i", "single", False), ("grön", "single", False), ("äng,", "single", True),
                ("få", "begin", False), ("glar", "end", False), ("sjung", "begin", False), ("er", "end", False),
                ("gläd", "begin", False), ("jens", "end", False), ("sø", "begin", False), ("de.", "end", True),
            ],
            [
                ("Æ", "begin", False), ("re", "end", True), ("væ", "begin", False), ("re", "end", False),
                ("ly", "begin", False), ("sets", "end", False), ("skær,", "single", True), ("stjer", "begin", False),
                ("ner", "end", False), ("tænd", "begin", False), ("es", "end", False), ("højt", "single", True),
                ("og", "single", False), ("nær", "single", True), ("ved", "single", False), ("ø.", "single", True),
            ],
        ],
    },
}

LANGUAGE_ORDER: Tuple[str, ...] = (
    "estonian",
    "finnish",
    "german",
    "french",
    "spanish",
    "polish",
    "czech",
    "scandinavian",
)

# Paired bilingual language combinations
BILINGUAL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("estonian", "german"),
    ("estonian", "finnish"),
    ("finnish", "scandinavian"),
    ("german", "french"),
    ("french", "spanish"),
    ("polish", "czech"),
    ("czech", "german"),
    ("scandinavian", "estonian"),
)

# Rich Baroque continuo figured-bass vocab (multi-row stacks, chromatics, slashes, extenders)
# Each figure entry: List of (prefix, number, suffix, extend) tuples (top-to-bottom stack)
BAROQUE_FB_PATTERNS: List[Tuple[str, List[Tuple[str, str, str, bool]]]] = [
    ("6/4", [("", "6", "", False), ("", "4", "", False)]),
    ("6/5", [("", "6", "", False), ("", "5", "", False)]),
    ("4/3", [("", "4", "", False), ("", "3", "", False)]),
    ("4/2", [("", "4", "", False), ("", "2", "", False)]),
    ("7/#5/3", [("", "7", "", False), ("sharp", "5", "", False), ("", "3", "", False)]),
    ("7/5/#3", [("", "7", "", False), ("", "5", "", False), ("sharp", "3", "", False)]),
    ("b7/5/3", [("flat", "7", "", False), ("", "5", "", False), ("", "3", "", False)]),
    ("#6/4/3", [("sharp", "6", "", False), ("", "4", "", False), ("", "3", "", False)]),
    ("6/4/2", [("", "6", "", False), ("", "4", "", False), ("", "2", "", False)]),
    ("9/7/3", [("", "9", "", False), ("", "7", "", False), ("", "3", "", False)]),
    ("6/b5/3", [("", "6", "", False), ("flat", "5", "", False), ("", "3", "", False)]),
    ("6/", [("", "6", "slash", False)]),
    ("5/", [("", "5", "slash", False)]),
    ("4+", [("", "4", "cross", False)]),
    ("6+", [("", "6", "cross", False)]),
    ("6___", [("", "6", "", True)]),
    ("6/4___", [("", "6", "", True), ("", "4", "", True)]),
    ("7___", [("", "7", "", True)]),
    ("#", [("sharp", "", "", False)]),
    ("b", [("flat", "", "", False)]),
    ("n", [("natural", "", "", False)]),
    ("5/4", [("", "5", "", False), ("", "4", "", False)]),
    ("8/6/4", [("", "8", "", False), ("", "6", "", False), ("", "4", "", False)]),
    ("7/b5/3", [("", "7", "", False), ("flat", "5", "", False), ("", "3", "", False)]),
    ("6/5/3", [("", "6", "", False), ("", "5", "", False), ("", "3", "", False)]),
]

# Graphic tempo equations for Category C
METRONOME_SPECS: List[Tuple[str, int, int, str]] = [
    # (beat_unit, dots, per_minute, graphic_display)
    ("quarter", 0, 120, "♩ = 120"),
    ("quarter", 1, 66, "♩. = 66"),
    ("quarter", 0, 96, "♩ = 96"),
    ("quarter", 1, 84, "♩. = 84"),
    ("half", 0, 72, "𝅗𝅥 = 72"),
    ("half", 1, 54, "𝅗𝅥. = 54"),
    ("eighth", 0, 144, "♪ = 144"),
    ("quarter", 0, 108, "♩ = 108"),
    ("quarter", 1, 58, "♩. = 58"),
    ("half", 0, 88, "𝅗𝅥 = 88"),
]

METRIC_MOD_EQUATIONS: List[Tuple[str, int, Tuple[int, int], Tuple[int, int]]] = [
    # (equation_text, target_bpm, meter1, meter2)
    ("♩ = ♩.", 90, (4, 4), (6, 8)),
    ("♩. = ♩", 108, (6, 8), (4, 4)),
    ("♪ = ♪", 120, (3, 4), (9, 8)),
    ("♩ = 𝅗𝅥", 84, (2, 4), (2, 2)),
    ("♫ = ♩³♪", 112, (4, 4), (4, 4)),
    ("♩. = 𝅗𝅥", 76, (6, 8), (3, 2)),
]

# Key signatures (fifths -> scale pitch steps & alters for major/minor)
KEY_FIFTHS_POOL: Tuple[int, ...] = (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)

# Diatonic scale templates for each fifths value (C major = 0, etc.)
_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")
_STEPS = ("C", "D", "E", "F", "G", "A", "B")


def key_alters(fifths: int) -> Dict[str, int]:
    alters = {s: 0 for s in _STEPS}
    if fifths > 0:
        for s in _SHARP_ORDER[:fifths]:
            alters[s] = 1
    elif fifths < 0:
        for s in _FLAT_ORDER[:-fifths]:
            alters[s] = -1
    return alters


def key_tonic_step(fifths: int) -> str:
    # C=0, G=1, D=2, A=3, E=4, B=5, F=-1, Bb=-2, Eb=-3, Ab=-4, Db=-5
    idx = (fifths * 4) % 7
    return _STEPS[idx]


def build_scale_pitches(fifths: int, low_oct: int, high_oct: int) -> List[Tuple[str, int, int]]:
    alters = key_alters(fifths)
    out: List[Tuple[str, int, int]] = []
    for octv in range(low_oct, high_oct + 1):
        for st in _STEPS:
            out.append((st, alters[st], octv))
    return out


# Rhythm templates in divisions=4 (quarter=4, eighth=2, half=8, dotted-quarter=6, dotted-half=12, whole=16)
# Each tuple: (dur_div, note_type, dots)
RHYTHM_TEMPLATES: Dict[Tuple[int, int], List[List[Tuple[int, str, int]]]] = {
    (4, 4): [
        [(4, "quarter", 0), (4, "quarter", 0), (4, "quarter", 0), (4, "quarter", 0)],
        [(6, "quarter", 1), (2, "eighth", 0), (4, "quarter", 0), (4, "quarter", 0)],
        [(8, "half", 0), (4, "quarter", 0), (4, "quarter", 0)],
        [(4, "quarter", 0), (2, "eighth", 0), (2, "eighth", 0), (8, "half", 0)],
        [(4, "quarter", 0), (4, "quarter", 0), (8, "half", 0)],
        [(2, "eighth", 0), (2, "eighth", 0), (4, "quarter", 0), (4, "quarter", 0), (4, "quarter", 0)],
    ],
    (3, 4): [
        [(4, "quarter", 0), (4, "quarter", 0), (4, "quarter", 0)],
        [(8, "half", 0), (4, "quarter", 0)],
        [(6, "quarter", 1), (2, "eighth", 0), (4, "quarter", 0)],
        [(4, "quarter", 0), (2, "eighth", 0), (2, "eighth", 0), (4, "quarter", 0)],
    ],
    (2, 4): [
        [(4, "quarter", 0), (4, "quarter", 0)],
        [(2, "eighth", 0), (2, "eighth", 0), (4, "quarter", 0)],
        [(6, "quarter", 1), (2, "eighth", 0)],
    ],
    (6, 8): [
        [(6, "quarter", 1), (6, "quarter", 1)],
        [(4, "quarter", 0), (2, "eighth", 0), (6, "quarter", 1)],
        [(2, "eighth", 0), (2, "eighth", 0), (2, "eighth", 0), (4, "quarter", 0), (2, "eighth", 0)],
        [(4, "quarter", 0), (2, "eighth", 0), (4, "quarter", 0), (2, "eighth", 0)],
    ],
    (9, 8): [
        [(6, "quarter", 1), (6, "quarter", 1), (6, "quarter", 1)],
        [(4, "quarter", 0), (2, "eighth", 0), (6, "quarter", 1), (6, "quarter", 1)],
    ],
    (2, 2): [
        [(8, "half", 0), (8, "half", 0)],
        [(4, "quarter", 0), (4, "quarter", 0), (8, "half", 0)],
    ],
    (3, 2): [
        [(8, "half", 0), (8, "half", 0), (8, "half", 0)],
        [(12, "half", 1), (4, "quarter", 0), (8, "half", 0)],
    ],
    (5, 4): [
        [(4, "quarter", 0), (4, "quarter", 0), (4, "quarter", 0), (8, "half", 0)],
        [(8, "half", 0), (4, "quarter", 0), (4, "quarter", 0), (4, "quarter", 0)],
    ],
}

DYNAMICS_POOL: Tuple[str, ...] = ("pp", "p", "mp", "mf", "f")


def _xml_note(
    step: str,
    alter: int,
    octave: int,
    dur: int,
    ntype: str,
    dots: int = 0,
    voice: int = 1,
    staff: Optional[int] = None,
    lyrics: Optional[List[Tuple[int, str, str, bool]]] = None,
    ornament: Optional[str] = None,
    slur: Optional[str] = None,
    is_chord: bool = False,
) -> str:
    lines = ["      <note>"]
    if is_chord:
        lines.append("        <chord/>")
    lines.append("        <pitch>")
    lines.append(f"          <step>{step}</step>")
    if alter != 0:
        lines.append(f"          <alter>{alter}</alter>")
    lines.append(f"          <octave>{octave}</octave>")
    lines.append("        </pitch>")
    lines.append(f"        <duration>{dur}</duration>")
    lines.append(f"        <voice>{voice}</voice>")
    lines.append(f"        <type>{ntype}</type>")
    for _ in range(dots):
        lines.append("        <dot/>")
    if staff is not None:
        lines.append(f"        <staff>{staff}</staff>")
    if ornament or slur:
        lines.append("        <notations>")
        if slur:
            lines.append(f'          <slur type="{slur}" number="1"/>')
        if ornament == "trill":
            lines.append("          <ornaments><trill-mark/></ornaments>")
        elif ornament == "mordent":
            lines.append("          <ornaments><mordent/></ornaments>")
        elif ornament == "staccato":
            lines.append("          <articulations><staccato/></articulations>")
        lines.append("        </notations>")
    if lyrics:
        for vnum, txt, syl, has_ext in lyrics:
            lines.append(f'        <lyric number="{vnum}">')
            if syl:
                lines.append(f"          <syllabic>{syl}</syllabic>")
            lines.append(f"          <text>{xml_escape(txt)}</text>")
            if has_ext:
                lines.append("          <extend/>")
            lines.append("        </lyric>")
    lines.append("      </note>")
    return "\n".join(lines)


def _xml_figured_bass(fig_rows: List[Tuple[str, str, str, bool]]) -> str:
    lines = ["      <figured-bass>"]
    for prefix, num, suffix, has_ext in fig_rows:
        lines.append("        <figure>")
        if prefix:
            lines.append(f"          <prefix>{xml_escape(prefix)}</prefix>")
        if num:
            lines.append(f"          <figure-number>{xml_escape(num)}</figure-number>")
        if suffix:
            lines.append(f"          <suffix>{xml_escape(suffix)}</suffix>")
        if has_ext:
            lines.append("          <extend/>")
        lines.append("        </figure>")
    lines.append("      </figured-bass>")
    return "\n".join(lines)


def _xml_direction_tempo(words: str, bpm: int) -> str:
    return (
        '      <direction placement="above">\n'
        "        <direction-type>\n"
        f"          <words>{xml_escape(words)}</words>\n"
        "        </direction-type>\n"
        f'        <sound tempo="{bpm}"/>\n'
        "      </direction>"
    )


def _xml_direction_metronome(beat_unit: str, dots: int, per_minute: int, graphic_label: Optional[str] = None) -> str:
    dot_xml = "".join("<beat-unit-dot/>" for _ in range(dots))
    parts = [
        '      <direction placement="above">',
        "        <direction-type>",
        f"          <metronome><beat-unit>{beat_unit}</beat-unit>{dot_xml}<per-minute>{per_minute}</per-minute></metronome>",
        "        </direction-type>",
    ]
    if graphic_label:
        parts.extend([
            "        <direction-type>",
            f"          <words>{xml_escape(graphic_label)}</words>",
            "        </direction-type>",
        ])
    parts.append(f'        <sound tempo="{per_minute}"/>')
    parts.append("      </direction>")
    return "\n".join(parts)


def _xml_direction_words(words: str, placement: str = "above") -> str:
    return (
        f'      <direction placement="{placement}">\n'
        "        <direction-type>\n"
        f"          <words>{xml_escape(words)}</words>\n"
        "        </direction-type>\n"
        "      </direction>"
    )


def _xml_direction_rehearsal(label: str, enclosure: str) -> str:
    return (
        '      <direction placement="above">\n'
        "        <direction-type>\n"
        f'          <rehearsal enclosure="{enclosure}">{xml_escape(label)}</rehearsal>\n'
        "        </direction-type>\n"
        "      </direction>"
    )


def _xml_direction_dynamic(dyn: str) -> str:
    return (
        '      <direction placement="below">\n'
        "        <direction-type>\n"
        f"          <dynamics><{dyn}/></dynamics>\n"
        "        </direction-type>\n"
        "      </direction>"
    )


def _xml_header(title: str, parts: List[Tuple[str, str]]) -> str:
    plines = []
    for pid, pname in parts:
        plines.append(f'    <score-part id="{pid}"><part-name>{xml_escape(pname)}</part-name></score-part>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
        '<score-partwise version="3.1">\n'
        f"  <work><work-title>{xml_escape(title)}</work-title></work>\n"
        "  <identification>\n"
        "    <creator type=\"composer\">Multilingual L3 Boost Generator</creator>\n"
        "    <rights>CC0-1.0</rights>\n"
        "  </identification>\n"
        "  <part-list>\n"
        + "\n".join(plines)
        + "\n  </part-list>\n"
    )


def _xml_attributes(
    divisions: int,
    fifths: int,
    beats: int,
    beat_type: int,
    clef_sign: str,
    clef_line: int,
    staves: int = 1,
    clef2: Optional[Tuple[str, int]] = None,
) -> str:
    lines = [
        "      <attributes>",
        f"        <divisions>{divisions}</divisions>",
        f"        <key><fifths>{fifths}</fifths></key>",
        f"        <time><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>",
    ]
    if staves > 1:
        lines.append(f"        <staves>{staves}</staves>")
        lines.append(f'        <clef number="1"><sign>{clef_sign}</sign><line>{clef_line}</line></clef>')
        c2s, c2l = clef2 or ("F", 4)
        lines.append(f'        <clef number="2"><sign>{c2s}</sign><line>{c2l}</line></clef>')
    else:
        lines.append(f"        <clef><sign>{clef_sign}</sign><line>{clef_line}</line></clef>")
    lines.append("      </attributes>")
    return "\n".join(lines)


def _pick_melody_notes(
    rng: random.Random,
    scale: List[Tuple[str, int, int]],
    n_notes: int,
    start_idx: int,
) -> Tuple[List[Tuple[str, int, int]], int]:
    idx = max(0, min(len(scale) - 1, start_idx))
    out: List[Tuple[str, int, int]] = []
    for _ in range(n_notes):
        out.append(scale[idx])
        step = rng.choice((-2, -1, -1, 0, 1, 1, 2))
        idx = max(0, min(len(scale) - 1, idx + step))
    return out, idx


# ---------------------------------------------------------------------------
# Category A: 250 Multilingual UTF-8 Vocal / Choral Scores
# ---------------------------------------------------------------------------


def build_vocal_multilingual_score(idx: int, seed: int) -> Tuple[str, Dict[str, Any]]:
    rng = random.Random(seed * 10007 + idx * 31 + 11)
    primary_lang = LANGUAGE_ORDER[idx % len(LANGUAGE_ORDER)]
    pack = LANGUAGE_PACKS[primary_lang]

    # Decide bilingual & multi-verse mode deterministically:
    # - ~35% bilingual stacked verses (2 languages on verses 1 & 2, or 1-2 + 3-4)
    # - ~35% 3-4 verse melismatic stacks
    # - ~30% 1-2 verse rich diacritic vocal/choral
    is_bilingual = (idx % 3 == 0)
    is_multiverse_34 = (idx % 3 == 1) or (idx % 6 == 0)
    if is_bilingual:
        pair_lang = dict(BILINGUAL_PAIRS).get(primary_lang, LANGUAGE_ORDER[(idx + 1) % len(LANGUAGE_ORDER)])
        n_verses = 4 if is_multiverse_34 else 2
        langs_used = [primary_lang, pair_lang]
    elif is_multiverse_34:
        pair_lang = None
        n_verses = 4 if (idx % 2 == 0) else 3
        langs_used = [primary_lang]
    else:
        pair_lang = None
        n_verses = 2 if (idx % 2 == 0) else 1
        langs_used = [primary_lang]

    # Instrumentation tier mix
    tier_mod = idx % 20
    if tier_mod < 5:
        tier = "T1_solo"
        parts_spec = [("P1", "Voice", "G", 2, (4, 5), 1)]
    elif tier_mod < 10:
        tier = "T3_keyboard"
        parts_spec = [
            ("P1", "Voice", "G", 2, (4, 5), 1),
            ("P2", "Accompaniment", "F", 4, (2, 3), 1),
        ]
    elif tier_mod < 17:
        tier = "T4_quartet_satb"
        parts_spec = [
            ("P1", "Soprano", "G", 2, (4, 5), 1),
            ("P2", "Alto", "G", 2, (3, 4), 1),
            ("P3", "Tenor", "G", 2, (3, 4), 1),
            ("P4", "Bass", "F", 4, (2, 3), 1),
        ]
    else:
        tier = "T5_vocal_ensemble"
        parts_spec = [
            ("P1", "Voice", "G", 2, (4, 5), 1),
            ("P2", "Piano", "G", 2, (4, 5), 2),
        ]

    fifths = KEY_FIFTHS_POOL[(idx * 3 + rng.randint(0, 2)) % len(KEY_FIFTHS_POOL)]
    meter = rng.choice([(4, 4), (3, 4), (6, 8), (2, 4), (4, 4), (3, 4), (5, 4)])
    n_measures = 12
    measure_ranges = [[1, 4], [5, 8], [9, 12]]

    tempo_words, tempo_bpm = rng.choice(pack["tempos"])
    dir_words = rng.choice(pack["dirs"])
    second_dir = rng.choice(LANGUAGE_PACKS[pair_lang]["dirs"]) if pair_lang else rng.choice(pack["dirs"])
    era = rng.choice(pack["era_choices"])
    orientation = "landscape" if (idx % 3 == 2) else "portrait"

    # Build verse syllable streams
    verse_streams: List[List[Tuple[str, str, bool]]] = []
    if is_bilingual and pair_lang is not None:
        pack2 = LANGUAGE_PACKS[pair_lang]
        verse_streams.append(pack["verses"][idx % len(pack["verses"])])
        verse_streams.append(pack2["verses"][idx % len(pack2["verses"])])
        if n_verses >= 3:
            verse_streams.append(pack["verses"][(idx + 1) % len(pack["verses"])])
        if n_verses >= 4:
            verse_streams.append(pack2["verses"][(idx + 1) % len(pack2["verses"])])
    else:
        for v in range(n_verses):
            verse_streams.append(pack["verses"][(idx + v) % len(pack["verses"])])

    # Pre-sample shared measure rhythms so SATB voices align cleanly
    rhythm_choices = RHYTHM_TEMPLATES[meter]
    meas_rhythms = [rng.choice(rhythm_choices) for _ in range(n_measures)]

    title = f"Vocal L3 {pack['name']} #{idx + 1:03d}"
    xml_parts = [_xml_header(title, [(pid, pname) for pid, pname, _, _, _, _ in parts_spec])]

    for p_idx, (pid, pname, csign, cline, oct_range, n_staves) in enumerate(parts_spec):
        xml_parts.append(f'  <part id="{pid}">')
        scale = build_scale_pitches(fifths, oct_range[0], oct_range[1])
        cur_idx = len(scale) // 2
        bass_scale = build_scale_pitches(fifths, 2, 3)
        bass_idx = len(bass_scale) // 2
        syl_cursor = 0
        has_vocal_lyrics = (p_idx == 0) or (tier == "T4_quartet_satb" and p_idx == 2 and n_verses <= 2)

        for m_num in range(1, n_measures + 1):
            xml_parts.append(f'    <measure number="{m_num}">')
            if m_num == 1:
                xml_parts.append(_xml_attributes(4, fifths, meter[0], meter[1], csign, cline, staves=n_staves))
                if p_idx == 0:
                    xml_parts.append(_xml_direction_tempo(tempo_words, tempo_bpm))
                    xml_parts.append(_xml_direction_dynamic(rng.choice(DYNAMICS_POOL)))
            elif m_num == 5 and p_idx == 0:
                xml_parts.append(_xml_direction_words(dir_words))
            elif m_num == 9 and p_idx == 0:
                xml_parts.append(_xml_direction_words(second_dir))
                xml_parts.append(_xml_direction_dynamic(rng.choice(DYNAMICS_POOL)))

            rhy = meas_rhythms[m_num - 1]
            pitches, cur_idx = _pick_melody_notes(rng, scale, len(rhy), cur_idx)
            for n_i, ((dur, ntype, dots), (st, alt, octv)) in enumerate(zip(rhy, pitches)):
                lyr_entries: Optional[List[Tuple[int, str, str, bool]]] = None
                if has_vocal_lyrics:
                    lyr_entries = []
                    for v_idx, vstream in enumerate(verse_streams, start=1):
                        s_txt, s_syl, s_ext = vstream[syl_cursor % len(vstream)]
                        lyr_entries.append((v_idx, s_txt, s_syl, s_ext))
                    syl_cursor += 1
                slur = "start" if (n_i == 0 and m_num % 4 == 1 and len(rhy) >= 2) else ("stop" if (n_i == len(rhy) - 1 and m_num % 4 == 1 and len(rhy) >= 2) else None)
                xml_parts.append(
                    _xml_note(
                        st, alt, octv, dur, ntype, dots=dots,
                        voice=1, staff=(1 if n_staves > 1 else None),
                        lyrics=lyr_entries, slur=slur,
                    )
                )

            if n_staves == 2:
                total_dur = sum(d for d, _, _ in rhy)
                xml_parts.append(f"      <backup><duration>{total_dur}</duration></backup>")
                bpitches, bass_idx = _pick_melody_notes(rng, bass_scale, len(rhy), bass_idx)
                for (dur, ntype, dots), (st, alt, octv) in zip(rhy, bpitches):
                    xml_parts.append(_xml_note(st, alt, octv, dur, ntype, dots=dots, voice=2, staff=2))

            xml_parts.append("    </measure>")
        xml_parts.append("  </part>")

    xml_parts.append("</score-partwise>\n")
    xml_str = "\n".join(xml_parts)

    meta = {
        "category": "vocal_multilingual",
        "stem": f"l3_vocal_{primary_lang}_{idx + 1:03d}",
        "era": era,
        "style": pack["style"],
        "purpose": "vocal_choral",
        "tier": tier,
        "orientation": orientation,
        "measure_ranges": measure_ranges,
        "languages": langs_used,
        "n_verses": n_verses,
        "has_bilingual_verses": is_bilingual,
        "has_melisma": True,
        "fifths": fifths,
        "meter": f"{meter[0]}/{meter[1]}",
    }
    return xml_str, meta


# ---------------------------------------------------------------------------
# Category B: 200 Baroque Continuo Scores with Rich Multi-Row <figured-bass>
# ---------------------------------------------------------------------------

BAROQUE_TEMPOS: Tuple[Tuple[str, int], ...] = (
    ("Allegro", 116),
    ("Adagio", 58),
    ("Andante", 84),
    ("Largo", 52),
    ("Vivace", 132),
    ("Grave", 48),
    ("Allegretto", 104),
    ("Moderato", 92),
)

BAROQUE_DIRS: Tuple[str, ...] = (
    "tasto solo",
    "dolce",
    "espressivo",
    "senza cembalo",
    "con basso",
    "maestoso",
    "cantabile",
    "sempre legato",
)


def build_baroque_continuo_score(idx: int, seed: int) -> Tuple[str, Dict[str, Any]]:
    rng = random.Random(seed * 10009 + idx * 37 + 23)
    tier_mod = idx % 20
    if tier_mod < 5:
        tier = "T1_solo"
        parts_spec = [("P1", "Basso Continuo", "F", 4, (2, 3), True)]
    elif tier_mod < 14:
        tier = "T3_keyboard"
        parts_spec = [
            ("P1", "Violin", "G", 2, (4, 5), False),
            ("P2", "Basso Continuo", "F", 4, (2, 3), True),
        ]
    else:
        tier = "T5_vocal_ensemble"
        parts_spec = [
            ("P1", "Violin I", "G", 2, (4, 5), False),
            ("P2", "Violin II", "G", 2, (4, 5), False),
            ("P3", "Basso Continuo", "F", 4, (2, 3), True),
        ]

    fifths = KEY_FIFTHS_POOL[(idx * 5 + rng.randint(0, 2)) % len(KEY_FIFTHS_POOL)]
    meter = rng.choice([(4, 4), (3, 4), (6, 8), (2, 2), (3, 2), (4, 4)])
    n_measures = 12
    measure_ranges = [[1, 4], [5, 8], [9, 12]]
    tempo_words, tempo_bpm = BAROQUE_TEMPOS[idx % len(BAROQUE_TEMPOS)]
    dir_words = BAROQUE_DIRS[idx % len(BAROQUE_DIRS)]
    orientation = "landscape" if (idx % 3 == 1) else "portrait"

    rhythm_choices = RHYTHM_TEMPLATES[meter]
    meas_rhythms = [rng.choice(rhythm_choices) for _ in range(n_measures)]

    # Deterministic rotating coverage of ALL 25 Baroque FB patterns
    fb_used: List[str] = []
    title = f"Baroque Continuo Sonata #{idx + 1:03d}"
    xml_parts = [_xml_header(title, [(pid, pname) for pid, pname, _, _, _, _ in parts_spec])]

    for p_idx, (pid, pname, csign, cline, oct_range, is_continuo) in enumerate(parts_spec):
        xml_parts.append(f'  <part id="{pid}">')
        scale = build_scale_pitches(fifths, oct_range[0], oct_range[1])
        cur_idx = len(scale) // 2

        for m_num in range(1, n_measures + 1):
            xml_parts.append(f'    <measure number="{m_num}">')
            if m_num == 1:
                xml_parts.append(_xml_attributes(4, fifths, meter[0], meter[1], csign, cline))
                if p_idx == 0:
                    xml_parts.append(_xml_direction_tempo(tempo_words, tempo_bpm))
                    xml_parts.append(_xml_direction_dynamic(rng.choice(DYNAMICS_POOL)))
            elif m_num == 5 and p_idx == 0:
                xml_parts.append(_xml_direction_words(dir_words))

            rhy = meas_rhythms[m_num - 1]
            pitches, cur_idx = _pick_melody_notes(rng, scale, len(rhy), cur_idx)
            for n_i, ((dur, ntype, dots), (st, alt, octv)) in enumerate(zip(rhy, pitches)):
                if is_continuo and (n_i == 0 or (n_i == 2 and rng.random() < 0.65)):
                    fb_label, fb_rows = BAROQUE_FB_PATTERNS[(idx * 7 + m_num * 3 + n_i) % len(BAROQUE_FB_PATTERNS)]
                    xml_parts.append(_xml_figured_bass(fb_rows))
                    fb_used.append(fb_label)
                orn = None
                if not is_continuo and n_i == 0 and m_num in (4, 8, 11):
                    orn = "trill" if (m_num % 2 == 0) else "mordent"
                xml_parts.append(_xml_note(st, alt, octv, dur, ntype, dots=dots, voice=1, ornament=orn))

            xml_parts.append("    </measure>")
        xml_parts.append("  </part>")

    xml_parts.append("</score-partwise>\n")
    xml_str = "\n".join(xml_parts)

    meta = {
        "category": "baroque_continuo",
        "stem": f"l3_baroque_fb_{idx + 1:03d}",
        "era": "<=18c",
        "style": "baroque_classical",
        "purpose": "chamber_continuo",
        "tier": tier,
        "orientation": orientation,
        "measure_ranges": measure_ranges,
        "fb_patterns": sorted(set(fb_used)),
        "fb_count": len(fb_used),
        "fifths": fifths,
        "meter": f"{meter[0]}/{meter[1]}",
    }
    return xml_str, meta


# ---------------------------------------------------------------------------
# Category C: 150 Balanced <rehearsal> + Graphic <tempo> Equation Scores
# ---------------------------------------------------------------------------


def build_rehearsal_tempo_score(idx: int, total_count: int, seed: int) -> Tuple[str, Dict[str, Any]]:
    rng = random.Random(seed * 10037 + idx * 41 + 59)

    # Exact 50% letters / 35% boxed bars / 15% circled numerals split
    n_letters = round(total_count * 0.50)
    n_boxed_bars = round(total_count * 0.35)
    if idx < n_letters:
        reh_kind = "letters"
        enclosure = "square" if (idx % 2 == 0) else "rectangle"
        reh_labels = [chr(ord("A") + ((idx + k) % 12)) for k in range(3)]
    elif idx < n_letters + n_boxed_bars:
        reh_kind = "boxed_bars"
        enclosure = "rectangle"
        reh_labels = ["5", "9", "13"]
    else:
        reh_kind = "circled_numerals"
        enclosure = "circle"
        base_num = (idx % 5) + 1
        reh_labels = [str(base_num), str(base_num + 1), str(base_num + 2)]

    # Graphic tempo metronome + metric modulation equations
    m_unit, m_dots, m_bpm, m_graphic = METRONOME_SPECS[idx % len(METRONOME_SPECS)]
    mod_eq, mod_bpm, meter1, meter2 = METRIC_MOD_EQUATIONS[idx % len(METRIC_MOD_EQUATIONS)]

    # Include multilingual tempo/dir on 30% of Category C scores for extra diacritic reinforcement
    lang_key = LANGUAGE_ORDER[idx % len(LANGUAGE_ORDER)]
    use_multilingual_dir = (idx % 3 == 0)
    extra_dir = rng.choice(LANGUAGE_PACKS[lang_key]["dirs"]) if use_multilingual_dir else rng.choice(["espressivo", "marcato", "energico", "tranquillo"])

    tier_mod = idx % 10
    if tier_mod < 3:
        tier = "T1_solo"
        parts_spec = [("P1", "Flute", "G", 2, (4, 5))]
    elif tier_mod < 6:
        tier = "T3_keyboard"
        parts_spec = [("P1", "Violin", "G", 2, (4, 5)), ("P2", "Cello", "F", 4, (2, 3))]
    elif tier_mod < 8:
        tier = "T4_quartet_satb"
        parts_spec = [
            ("P1", "Violin I", "G", 2, (4, 5)),
            ("P2", "Violin II", "G", 2, (4, 5)),
            ("P3", "Viola", "C", 3, (3, 4)),
            ("P4", "Cello", "F", 4, (2, 3)),
        ]
    else:
        tier = "T5_vocal_ensemble"
        parts_spec = [
            ("P1", "Flute", "G", 2, (4, 5)),
            ("P2", "Oboe", "G", 2, (4, 5)),
            ("P3", "Bassoon", "F", 4, (2, 3)),
        ]

    fifths = KEY_FIFTHS_POOL[(idx * 4 + rng.randint(0, 2)) % len(KEY_FIFTHS_POOL)]
    n_measures = 16
    measure_ranges = [[1, 4], [5, 8], [9, 12], [13, 16]]
    era = "19c" if (idx % 2 == 0) else "20c_21c"
    style = "romantic_art_song" if era == "19c" else "contemporary"
    orientation = "landscape" if (idx % 3 == 0) else "portrait"

    rhy1 = [rng.choice(RHYTHM_TEMPLATES[meter1]) for _ in range(8)]
    rhy2 = [rng.choice(RHYTHM_TEMPLATES[meter2]) for _ in range(8)]
    meas_rhythms = rhy1 + rhy2

    title = f"Rehearsal & Graphic Tempo Study #{idx + 1:03d}"
    xml_parts = [_xml_header(title, [(pid, pname) for pid, pname, _, _, _ in parts_spec])]

    for p_idx, (pid, pname, csign, cline, oct_range) in enumerate(parts_spec):
        xml_parts.append(f'  <part id="{pid}">')
        scale = build_scale_pitches(fifths, oct_range[0], oct_range[1])
        cur_idx = len(scale) // 2

        for m_num in range(1, n_measures + 1):
            xml_parts.append(f'    <measure number="{m_num}">')
            if m_num == 1:
                xml_parts.append(_xml_attributes(4, fifths, meter1[0], meter1[1], csign, cline))
                if p_idx == 0:
                    xml_parts.append(_xml_direction_metronome(m_unit, m_dots, m_bpm, graphic_label=m_graphic))
                    xml_parts.append(_xml_direction_dynamic(rng.choice(DYNAMICS_POOL)))
            elif m_num == 5 and p_idx == 0:
                xml_parts.append(_xml_direction_rehearsal(reh_labels[0], enclosure))
                xml_parts.append(_xml_direction_words(extra_dir))
            elif m_num == 9:
                if meter2 != meter1:
                    xml_parts.append(
                        "      <attributes>\n"
                        f"        <time><beats>{meter2[0]}</beats><beat-type>{meter2[1]}</beat-type></time>\n"
                        "      </attributes>"
                    )
                if p_idx == 0:
                    xml_parts.append(_xml_direction_rehearsal(reh_labels[1], enclosure))
                    xml_parts.append(_xml_direction_tempo(mod_eq, mod_bpm))
            elif m_num == 13 and p_idx == 0:
                xml_parts.append(_xml_direction_rehearsal(reh_labels[2], enclosure))
                xml_parts.append(_xml_direction_dynamic(rng.choice(DYNAMICS_POOL)))

            rhy = meas_rhythms[m_num - 1]
            pitches, cur_idx = _pick_melody_notes(rng, scale, len(rhy), cur_idx)
            for (dur, ntype, dots), (st, alt, octv) in zip(rhy, pitches):
                xml_parts.append(_xml_note(st, alt, octv, dur, ntype, dots=dots, voice=1))

            xml_parts.append("    </measure>")
        xml_parts.append("  </part>")

    xml_parts.append("</score-partwise>\n")
    xml_str = "\n".join(xml_parts)

    meta = {
        "category": "rehearsal_tempo",
        "stem": f"l3_reh_{reh_kind}_{idx + 1:03d}",
        "era": era,
        "style": style,
        "purpose": "ensemble_conductor" if len(parts_spec) >= 3 else "performance_part",
        "tier": tier,
        "orientation": orientation,
        "measure_ranges": measure_ranges,
        "reh_kind": reh_kind,
        "reh_enclosure": enclosure,
        "reh_labels": reh_labels,
        "tempo_equations": [m_graphic, mod_eq],
        "fifths": fifths,
        "meter": f"{meter1[0]}/{meter1[1]}->{meter2[0]}/{meter2[1]}",
    }
    return xml_str, meta


# ---------------------------------------------------------------------------
# Step 3: Export bekern-full + Strict Round-Trip / OOV / FSA / Schema Gates
# ---------------------------------------------------------------------------


def verify_bekern_full_systems(sys_texts: List[str]) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    """Verify 0 OOV, UTF-8 & bekern-full round-trip, dual-head budget, and FSA."""
    if not sys_texts:
        return False, {}, "empty_systems"
    if not sys_texts[0].lstrip().startswith("<schema:full>"):
        return False, {}, "s00_missing_schema_full"
    for idx, stxt in enumerate(sys_texts[1:], start=1):
        if "<schema:full>" in stxt:
            return False, {}, f"s{idx:02d}_has_schema_full"

    full_page_text = " <sys> ".join(sys_texts)
    try:
        enc = bf.encode_bekern_full_sequence(full_page_text, add_bos_eos=True)
    except Exception as e:
        return False, {}, f"oov_or_encode_err:{e}"

    music_ids: List[int] = enc["music_ids"]
    text_spans: List[List[int]] = enc["text_spans"]
    text_span_meta: List[Dict[str, Any]] = enc["text_span_meta"]

    n_music = len(music_ids)
    n_text_bytes = sum(max(0, len(s) - 1) for s in text_spans)
    if n_music > MAX_DUAL_HEAD_TOKENS:
        return False, {}, f"overflow_music:{n_music}"
    if n_text_bytes > MAX_DUAL_HEAD_TOKENS:
        return False, {}, f"overflow_text:{n_text_bytes}"

    # Verify lossless UTF-8 round-trip for every Layer-3 text span
    l3_counts = {k: 0 for k in LAYER3_TAG_TO_COUNT_KEY.values()}
    rendered_tags_set: Set[str] = set()
    diacritics_found: Set[str] = set()

    for sp_ids, meta in zip(text_spans, text_span_meta):
        decoded = bf.decode_text_span_utf8(sp_ids)
        if decoded != meta["text"]:
            return False, {}, f"utf8_roundtrip_mismatch:{meta['text']!r}!={decoded!r}"
        tag = meta["tag"]
        ck = LAYER3_TAG_TO_COUNT_KEY.get(tag)
        if ck:
            l3_counts[ck] += 1
            rendered_tags_set.add(tag)
        for ch in RE_TARGET_DIACRITIC.findall(decoded):
            diacritics_found.add(ch.lower())

    # Verify full-sequence decode round-trip re-encodes identically
    decoded_seq = bf.decode_bekern_full_sequence(music_ids, text_spans)
    re_enc = bf.encode_bekern_full_sequence(decoded_seq, add_bos_eos=True)
    if re_enc["music_ids"] != music_ids or re_enc["text_spans"] != text_spans:
        return False, {}, "bekern_full_roundtrip_mismatch"

    # Verify BekernFullGrammarState FSA
    fsa = bf.BekernFullGrammarState(strict=False)
    for pos, tid in enumerate(music_ids[1:-1]):
        try:
            fsa.step(tid)
        except Exception as e:
            tok = bf.FULL_ID_TO_TOKEN.get(tid, str(tid))
            return False, {}, f"fsa_err_pos{pos}_tok{tok}:{e}"

    ordered_tags = [t for t in bf.TEXT_SPAN_OPEN_TOKENS if t in rendered_tags_set]
    return True, {
        "n_music_ids": n_music,
        "n_text_bytes": n_text_bytes,
        "layer3_counts": l3_counts,
        "rendered_layer3_tags": ordered_tags,
        "diacritics_in_bekern": sorted(diacritics_found),
    }, None


def export_and_verify_score(
    xml_str: str,
    meta: Dict[str, Any],
    out_dir: pathlib.Path,
    aser_bin: pathlib.Path,
) -> Dict[str, Any]:
    """Write XML + `.musicxml.gz` sidecar, export `bekern-full`, verify all gates, emit 14-field row."""
    # Validate XML well-formedness
    ET.fromstring(xml_str.encode("utf-8"))

    stem = meta["stem"]
    scores_dir = out_dir / "scores"
    sidecars_dir = out_dir / "xml_sidecars"
    bekerns_dir = out_dir / "bekerns"
    scores_dir.mkdir(parents=True, exist_ok=True)
    sidecars_dir.mkdir(parents=True, exist_ok=True)
    bekerns_dir.mkdir(parents=True, exist_ok=True)

    xml_bytes = xml_str.encode("utf-8")
    xml_sha = hashlib.sha256(xml_bytes).hexdigest()

    xml_path = scores_dir / f"{stem}.musicxml"
    tmp_xml = xml_path.with_suffix(".tmp")
    tmp_xml.write_bytes(xml_bytes)
    os.replace(tmp_xml, xml_path)

    gz_path = sidecars_dir / f"{xml_sha}.musicxml.gz"
    if not gz_path.is_file():
        tmp_gz = gz_path.with_suffix(".tmp")
        tmp_gz.write_bytes(gzip.compress(xml_bytes, compresslevel=6, mtime=0))
        os.replace(tmp_gz, gz_path)

    measure_ranges: List[List[int]] = meta["measure_ranges"]
    bk_paths: List[pathlib.Path] = []
    sys_texts: List[str] = []

    for s_idx, (m_start, m_end) in enumerate(measure_ranges):
        sys_stem = f"{stem}_s{s_idx:02d}"
        raw_out = bekerns_dir / f"{sys_stem}-bekern.txt"
        final_out = bekerns_dir / f"{sys_stem}.txt"

        r = subprocess.run(
            [
                str(aser_bin),
                "bekern",
                "--full",
                "--input",
                str(xml_path),
                "--out",
                str(bekerns_dir),
                "--measures",
                f"{m_start}..{m_end}",
                "--stem",
                sys_stem,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        if r.returncode != 0 or not raw_out.is_file():
            err = (r.stderr or r.stdout or f"rc={r.returncode}").strip()
            raise RuntimeError(f"assembly-serialize failed for {sys_stem}: {err[:200]}")

        txt = raw_out.read_text(encoding="utf-8").strip()
        raw_out.unlink(missing_ok=True)
        if not txt.startswith("<schema:full>"):
            raise RuntimeError(f"missing <schema:full> prefix on {sys_stem}")
        if s_idx > 0:
            txt = txt[len("<schema:full>"):].lstrip()

        tmp_bk = final_out.with_suffix(".tmp")
        tmp_bk.write_text(txt + "\n", encoding="utf-8")
        os.replace(tmp_bk, final_out)
        bk_paths.append(final_out)
        sys_texts.append(txt)

    ok, vinfo, verr = verify_bekern_full_systems(sys_texts)
    if not ok:
        raise RuntimeError(f"verification failed for {stem}: {verr}")

    # Verify category-specific L3 tags actually landed in bekern-full
    l3c = vinfo["layer3_counts"]
    if meta["category"] == "vocal_multilingual":
        if l3c["sys_lyr"] < 1 or l3c["tempo"] < 1 or l3c["dir"] < 1:
            raise RuntimeError(f"vocal score {stem} missing L3 tags: {l3c}")
    elif meta["category"] == "baroque_continuo":
        if l3c["fb"] < 1:
            raise RuntimeError(f"baroque score {stem} missing <fb> tags: {l3c}")
    elif meta["category"] == "rehearsal_tempo":
        if l3c["reh"] < 1 or l3c["tempo"] < 1:
            raise RuntimeError(f"rehearsal/tempo score {stem} missing <reh>/<tempo> tags: {l3c}")

    row: Dict[str, Any] = {
        # 14-Field Canonical Row Schema (VARIANCE.md §6.2)
        "image": str(xml_path).replace("\\", "/"),
        "bekerns": [str(p).replace("\\", "/") for p in bk_paths],
        "layer_mask": 15,
        "domain": "printed",
        "license": "CC0-1.0",
        "source_id": SOURCE_ID,
        "xml_ref": {
            "sha256": xml_sha,
            "xml_entry": xml_path.name,
            "page": [1, 1],
            "measures": measure_ranges,
        },
        "generator": GENERATOR_TAG,
        "capture": "clean",
        "era": meta["era"],
        "style": meta["style"],
        "purpose": meta["purpose"],
        "tier": meta["tier"],
        "orientation": meta["orientation"],
        # Extended provenance & L3 telemetry
        "bekern_version": "full",
        "musicxml": str(xml_path).replace("\\", "/"),
        "xml_sidecar_gz": str(gz_path).replace("\\", "/"),
        "category": meta["category"],
        "n_music_ids": vinfo["n_music_ids"],
        "n_text_bytes": vinfo["n_text_bytes"],
        "layer3_counts": l3c,
        "rendered_layer3_tags": vinfo["rendered_layer3_tags"],
        "diacritics_in_bekern": vinfo["diacritics_in_bekern"],
        "fifths": meta["fifths"],
        "meter": meta["meter"],
    }
    for extra_k in (
        "languages",
        "n_verses",
        "has_bilingual_verses",
        "has_melisma",
        "fb_patterns",
        "fb_count",
        "reh_kind",
        "reh_enclosure",
        "reh_labels",
        "tempo_equations",
    ):
        if extra_k in meta:
            row[extra_k] = meta[extra_k]

    schema_errs = ahv.validate_v3_row_schema(row)
    if schema_errs:
        raise RuntimeError(f"v3 schema errors on {stem}: {schema_errs}")
    return row


def summarize_existing_banked_index(index_path: pathlib.Path) -> Dict[str, Any]:
    """Build summary stats from an already-generated `banked_index.jsonl`."""
    tag_counts: Dict[str, int] = collections.Counter()
    diacritic_counts: Dict[str, int] = collections.Counter()
    n = 0
    with open(index_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            n += 1
            d = json.loads(line)
            for t in d.get("tags", []):
                tag_counts[t] += 1
            for ch in d.get("diacritics", []):
                diacritic_counts[ch] += 1
    return {
        "reused_existing_index": str(index_path),
        "indexed_hits": n,
        "tag_counts": dict(sorted(tag_counts.items())),
        "target_diacritic_doc_counts": {ch: diacritic_counts.get(ch, 0) for ch in TARGET_DIACRITICS},
    }


def generate_l3_boost_corpus(
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
    aser_bin: pathlib.Path = DEFAULT_ASER_BIN,
    count_vocal: int = 250,
    count_fb: int = 200,
    count_reh_tempo: int = 150,
    seed: int = 20261203,
    max_workers: int = 8,
    skip_banked_scan: bool = False,
    reuse_banked_index: bool = False,
    hw_scale_dir: pathlib.Path = HW_SCALE_DIR,
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not aser_bin.is_file():
        raise FileNotFoundError(f"assembly-serialize binary not found: {aser_bin}")

    banked_summary: Optional[Dict[str, Any]] = None
    banked_path = out_dir / "banked_index.jsonl"
    if not skip_banked_scan:
        if reuse_banked_index and banked_path.is_file():
            banked_summary = summarize_existing_banked_index(banked_path)
        else:
            banked_summary = scan_banked_scores(
                hw_scale_dir=hw_scale_dir,
                out_path=banked_path,
                max_workers=max_workers,
            )

    jobs: List[Tuple[str, Dict[str, Any]]] = []
    for i in range(count_vocal):
        jobs.append(build_vocal_multilingual_score(i, seed=seed))
    for i in range(count_fb):
        jobs.append(build_baroque_continuo_score(i, seed=seed))
    for i in range(count_reh_tempo):
        jobs.append(build_rehearsal_tempo_score(i, total_count=count_reh_tempo, seed=seed))

    rows: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(export_and_verify_score, xml_s, meta, out_dir, aser_bin) for xml_s, meta in jobs]
        for fut in futs:
            rows.append(fut.result())

    # Deterministic order by stem
    rows.sort(key=lambda r: r["xml_ref"]["xml_entry"])

    manifest_path = out_dir / "manifest.jsonl"
    tmp_m = manifest_path.with_suffix(".tmp")
    with open(tmp_m, "w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_m, manifest_path)

    # Aggregate telemetry
    cat_counts = collections.Counter(r["category"] for r in rows)
    tier_counts = collections.Counter(r["tier"] for r in rows)
    era_counts = collections.Counter(r["era"] for r in rows)
    reh_counts = collections.Counter(r.get("reh_kind") for r in rows if r.get("reh_kind"))
    lang_counts: Dict[str, int] = collections.Counter()
    diacritic_doc_counts: Dict[str, int] = collections.Counter()
    l3_totals: Dict[str, int] = collections.Counter()
    bilingual_count = 0
    multiverse_34_count = 0

    for r in rows:
        for lg in r.get("languages", []):
            lang_counts[lg] += 1
        for ch in r.get("diacritics_in_bekern", []):
            diacritic_doc_counts[ch] += 1
        for k, v in r.get("layer3_counts", {}).items():
            l3_totals[k] += v
        if r.get("has_bilingual_verses"):
            bilingual_count += 1
        if r.get("n_verses", 0) >= 3:
            multiverse_34_count += 1

    report = {
        "generator": GENERATOR_TAG,
        "seed": seed,
        "manifest_path": str(manifest_path),
        "total_generated_scores": len(rows),
        "oov_failures": 0,
        "fsa_failures": 0,
        "roundtrip_failures": 0,
        "v3_schema_failures": 0,
        "category_counts": dict(sorted(cat_counts.items())),
        "tier_counts": dict(sorted(tier_counts.items())),
        "era_counts": dict(sorted(era_counts.items())),
        "vocal_bilingual_count": bilingual_count,
        "vocal_3plus_verse_count": multiverse_34_count,
        "language_doc_counts": dict(sorted(lang_counts.items())),
        "target_diacritic_bekern_doc_counts": {ch: diacritic_doc_counts.get(ch, 0) for ch in TARGET_DIACRITICS},
        "rehearsal_kind_counts": dict(sorted(reh_counts.items())),
        "layer3_span_totals": dict(sorted(l3_totals.items())),
        "banked_scan_summary": banked_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    report_path = out_dir / "report.json"
    tmp_r = report_path.with_suffix(".tmp")
    tmp_r.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_r, report_path)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Gap-T11: Multilingual UTF-8 & Layer-3 Boost Generator")
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--aser-bin", type=pathlib.Path, default=DEFAULT_ASER_BIN)
    ap.add_argument("--count-vocal", type=int, default=250)
    ap.add_argument("--count-fb", type=int, default=200)
    ap.add_argument("--count-reh-tempo", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-banked-scan", action="store_true")
    ap.add_argument("--reuse-banked-index", action="store_true")
    args = ap.parse_args()

    report = generate_l3_boost_corpus(
        out_dir=args.out_dir,
        aser_bin=args.aser_bin,
        count_vocal=args.count_vocal,
        count_fb=args.count_fb,
        count_reh_tempo=args.count_reh_tempo,
        seed=args.seed,
        max_workers=args.workers,
        skip_banked_scan=args.skip_banked_scan,
        reuse_banked_index=args.reuse_banked_index,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

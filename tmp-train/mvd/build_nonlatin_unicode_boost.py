#!/usr/bin/env python3
"""Non-Latin Unicode & NFC Boost Generator (`nonlatin_unicode_boost`).

Closes the VARIANCE.md v3 §1.4 Non-Latin script quota (`>= 6%` of vocal/choral
`<sys_lyr>` across Cyrillic, Greek, CJK, and RTL + European typographic
ligatures/punctuation `ß`, `œ`, `„…“`, `«…»`, `—`) and `[P0]` Unicode NFC
normalization requirement (CPU-only, zero bytes on C:).

Generates 240 verified `CC0 1.0` MusicXML 3.1 + per-system `.txt` `bekern-full`
(`bekern_version="full"`, `layer_mask=15`, 14-field Canonical Row Schema,
100% NFC-normalized) vocal/choral scores into
`D:\\tmp\\hw_scale_100x\\nonlatin_unicode_boost\\`:
  - 80 Cyrillic (Russian / Ukrainian / Bulgarian art songs & choral, incl. bilingual stacked verses)
  - 40 Greek (modern & classical Greek choral/vocal)
  - 80 CJK (Japanese Hiragana/Katakana/Kanji, Chinese Hanzi, Korean Hangul vocal/choral)
  - 40 RTL (Hebrew & Arabic vocal/choral)

Every generated score is verified for:
  - 0 OOV in `bekern_full` dual-head tokenizer
  - 100% `BekernFullGrammarState(strict=False)` FSA pass
  - 100% NFC-normalized UTF-8 round-trip (`unicodedata.is_normalized("NFC", ...)`)
  - 100% `audit_hw_variance.validate_v3_row_schema` pass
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
from typing import Any, Dict, List, Optional, Set, Tuple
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
# Constants & Paths
# ---------------------------------------------------------------------------

HW_SCALE_DIR = pathlib.Path(r"D:\tmp\hw_scale_100x")
DEFAULT_OUT_DIR = HW_SCALE_DIR / "nonlatin_unicode_boost"
DEFAULT_ASER_BIN = (
    _REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe"
)
GENERATOR_TAG = "nonlatin_unicode_boost@1.0"
SOURCE_ID = "nonlatin_unicode_boost"
MAX_DUAL_HEAD_TOKENS = 3950

TARGET_SCRIPTS: Tuple[str, ...] = ("cyrillic", "greek", "cjk", "rtl")
TARGET_TYPOGRAPHY: Tuple[str, ...] = ("ß", "œ", "„", "“", "«", "»", "—")

LAYER3_TAG_TO_COUNT_KEY: Dict[str, str] = {
    "<sys_lyr>": "sys_lyr",
    "<harm>": "harm",
    "<tempo>": "tempo",
    "<dir>": "dir",
    "<reh>": "reh",
    "<fb>": "fb",
}

KEY_FIFTHS_POOL: Tuple[int, ...] = (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5)
DYNAMICS_POOL: Tuple[str, ...] = ("pp", "p", "mp", "mf", "f")

# European typographic ligatures & punctuation pool (all NFC-normalized)
TYPOGRAPHIC_TEMPOS: Tuple[Tuple[str, int], ...] = (
    ("Mäßig bewegt — «dolce»", 92),
    ("Avec cœur — „ruhig“", 76),
    ("Fließend — «avec cœur»", 104),
    ("Süß und ruhig — „getragen“", 68),
    ("Bewegt — «cœur léger»", 112),
    ("Heiß und innig — „sehr weich“", 84),
)

TYPOGRAPHIC_DIRS: Tuple[str, ...] = (
    "süß — «dolce»",
    "avec cœur — „zart“",
    "fließend — «calme»",
    "groß — „feierlich“",
    "cœur ouvert — «espressivo»",
    "weiß und leise — „immer ruhig“",
)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


# ---------------------------------------------------------------------------
# Original CC0 1.0 Non-Latin Vocal / Choral Language Packs
# ---------------------------------------------------------------------------
# Each syllable tuple: (text, syllabic, has_extend)
# syllabic in {"single", "begin", "middle", "end"}
# All texts are original CC0 1.0 choral/art-song lyrics crafted for clean
# syllable alignment, authentic script coverage, melismas, and NFC normalization.

SCRIPT_PACKS: Dict[str, Dict[str, Any]] = {
    # --- CYRILLIC (Russian, Ukrainian, Bulgarian) ---
    "russian": {
        "script": "cyrillic",
        "name": "Russian",
        "era_choices": ("19c", "20c_21c"),
        "style": "romantic_art_song",
        "tempos": [
            ("Спокойно — «нежно»", 72),
            ("Протяжно — „ruhig“", 66),
            ("Светло и живо — «avec cœur»", 108),
            ("Торжественно — Mäßig", 84),
        ],
        "dirs": [
            "нежно — «dolce»",
            "с чувством — „zart“",
            "тихо и ровно — süß",
            "широко — «cœur»",
        ],
        "verses": [
            [
                ("Ти", "begin", False), ("хий", "end", False), ("ве", "begin", False), ("чер", "end", True),
                ("над", "single", False), ("ре", "begin", False), ("кой,", "end", True), ("«свет»", "single", False),
                ("да", "begin", False), ("лё", "middle", False), ("кий", "end", False), ("—", "single", False),
                ("над", "single", False), ("вол", "begin", False), ("ной.", "end", True), ("Ах!", "single", True),
            ],
            [
                ("Звон", "single", True), ("ле", "begin", False), ("тит", "end", False), ("че", "begin", False),
                ("рез", "end", False), ("по", "begin", False), ("ля,", "end", True), ("«спит»", "single", False),
                ("ту", "begin", False), ("ман", "end", False), ("ная", "single", False), ("зем", "begin", False),
                ("ля,", "end", True), ("звёз", "begin", False), ("ды", "end", False), ("ввысь.", "single", True),
            ],
            [
                ("Снег", "single", True), ("ло", "begin", False), ("жит", "middle", False), ("ся", "end", False),
                ("на", "single", False), ("по", "begin", False), ("рог,", "end", True), ("ве", "begin", False),
                ("тер", "end", False), ("по", "begin", False), ("ёт", "end", True), ("вдоль", "single", False),
                ("до", "begin", False), ("рог", "end", False), ("—", "single", False), ("по", "begin", False),
            ],
        ],
    },
    "ukrainian": {
        "script": "cyrillic",
        "name": "Ukrainian",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("Лагідно — «спокійно»", 76),
            ("Співучо — „weich“", 82),
            ("Жваво і ясно — «cœur»", 112),
            ("Повільно — Mäßig", 64),
        ],
        "dirs": [
            "співучо — «dolce»",
            "ніжно — „süß“",
            "широко — avec cœur",
            "тихо — «espressivo»",
        ],
        "verses": [
            [
                ("Мі", "begin", False), ("сяць", "end", True), ("яс", "begin", False), ("ний", "end", False),
                ("над", "single", False), ("сте", "begin", False), ("пом,", "end", True), ("«піс", "begin", False),
                ("ня»", "end", False), ("ли", "begin", False), ("не", "end", False), ("—", "single", False),
                ("під", "single", False), ("не", "begin", False), ("бом.", "end", True), ("Ой!", "single", True),
            ],
            [
                ("Ві", "begin", False), ("тер", "end", False), ("грі", "begin", False), ("є", "end", True),
                ("зе", "begin", False), ("лен", "end", False), ("гай,", "single", True), ("ї", "begin", False),
                ("де", "end", False), ("ра", "begin", False), ("нок", "end", False), ("у", "single", False),
                ("наш", "single", False), ("край,", "single", True), ("сві", "begin", False), ("тить.", "end", True),
            ],
            [
                ("Зор", "begin", False), ("і", "end", True), ("ся", "begin", False), ("ють", "end", False),
                ("вда", "begin", False), ("ли", "middle", False), ("ні,", "end", True), ("«ти", "begin", False),
                ("хо»", "end", False), ("в", "single", False), ("си", "begin", False), ("ній", "end", False),
                ("ви", "begin", False), ("ши", "middle", False), ("ні.", "end", True), ("Гей!", "single", True),
            ],
        ],
    },
    "bulgarian": {
        "script": "cyrillic",
        "name": "Bulgarian",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("Бавно и топло — «тихо»", 70),
            ("Игриво — „bewegt“", 116),
            ("Песенно — «avec cœur»", 88),
            ("Тържествено — Mäßig", 78),
        ],
        "dirs": [
            "топло — «dolce»",
            "песенно — „süß“",
            "ясно — cœur",
            "тихо — «legato»",
        ],
        "verses": [
            [
                ("Слън", "begin", False), ("це", "end", True), ("гре", "begin", False), ("е", "end", False),
                ("над", "single", False), ("го", "begin", False), ("ра,", "end", True), ("«пе", "begin", False),
                ("сен»", "end", False), ("е", "begin", False), ("чи", "end", False), ("—", "single", False),
                ("в", "single", False), ("ве", "begin", False), ("чер", "middle", False), ("та.", "end", True),
            ],
            [
                ("Пла", "begin", False), ("ни", "middle", False), ("на", "end", True), ("та", "single", False),
                ("шеп", "begin", False), ("не", "end", False), ("знак,", "single", True), ("ро", "begin", False),
                ("са", "end", False), ("па", "begin", False), ("да", "end", False), ("в", "single", False),
                ("ме", "begin", False), ("кий", "end", False), ("мрак.", "single", True), ("Ах!", "single", True),
            ],
        ],
    },
    # --- GREEK (Modern & Classical Choral/Vocal) ---
    "greek_modern": {
        "script": "greek",
        "name": "Greek Modern",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("Ήρεμα — «με πάθος»", 74),
            ("Ζωηρά — „bewegt“", 108),
            ("Αργά και γλυκά — «avec cœur»", 66),
            ("Μέτρια — Mäßig", 88),
        ],
        "dirs": [
            "γλυκά — «dolce»",
            "με θέρμη — „süß“",
            "ήρεμα — cœur",
            "φωτεινά — «legato»",
        ],
        "verses": [
            [
                ("Θά", "begin", False), ("λασ", "middle", False), ("σα", "end", True), ("βα", "begin", False),
                ("θιά", "end", False), ("κι", "single", False), ("αυ", "begin", False), ("γή,", "end", True),
                ("«φως»", "single", False), ("λαμ", "begin", False), ("πρό", "end", False), ("—", "single", False),
                ("στη", "single", False), ("σι", "begin", False), ("ω", "middle", False), ("πή.", "end", True),
            ],
            [
                ("Ά", "begin", False), ("νε", "middle", False), ("μος", "end", True), ("φυ", "begin", False),
                ("σά", "end", False), ("α", "begin", False), ("πα", "middle", False), ("λά,", "end", True),
                ("«τραγ", "begin", False), ("ού", "middle", False), ("δι»", "end", False), ("πά", "begin", False),
                ("ει", "end", False), ("στα", "single", False), ("βου", "begin", False), ("νά.", "end", True),
            ],
            [
                ("Νύχ", "begin", False), ("τα", "end", True), ("γε", "begin", False), ("μά", "middle", False),
                ("τη", "end", False), ("ασ", "begin", False), ("τέ", "middle", False), ("ρια,", "end", True),
                ("πλέ", "begin", False), ("κει", "end", False), ("όν", "begin", False), ("ει", "middle", False),
                ("ρα", "end", False), ("στα", "single", False), ("χέ", "begin", False), ("ρια.", "end", True),
            ],
        ],
    },
    "greek_classical": {
        "script": "greek",
        "name": "Greek Classical",
        "era_choices": ("<=18c", "19c", "20c_21c"),
        "style": "baroque_classical",
        "tempos": [
            ("Σεμνῶς — «solemne»", 64),
            ("Ἡσύχως — „ruhig“", 72),
            ("Μετρίως — Mäßig", 84),
            ("Εὐρύθμως — «avec cœur»", 96),
        ],
        "dirs": [
            "σεμνῶς — «dolce»",
            "ἡσύχως — „zart“",
            "λαμπρῶς — süß",
            "πράως — «cœur»",
        ],
        "verses": [
            [
                ("Μοῦ", "begin", False), ("σα", "end", True), ("κα", "begin", False), ("λή,", "end", True),
                ("«ὕ", "begin", False), ("μνον»", "end", False), ("ἄ", "begin", False), ("δε,", "end", True),
                ("φῶς", "single", True), ("ἱ", "begin", False), ("λα", "middle", False), ("ρόν", "end", False),
                ("—", "single", False), ("νῦν", "single", False), ("λάμ", "begin", False), ("πει.", "end", True),
            ],
            [
                ("Χαῖ", "begin", False), ("ρε", "end", True), ("φά", "begin", False), ("ος", "end", False),
                ("οὐ", "begin", False), ("ρα", "middle", False), ("νοῦ,", "end", True), ("«εἰ", "begin", False),
                ("ρή", "middle", False), ("νη»", "end", False), ("ψυ", "begin", False), ("χῆς", "end", True),
                ("καὶ", "single", False), ("νο", "begin", False), ("ός,", "end", True), ("ᾄ", "begin", False),
            ],
        ],
    },
    # --- CJK (Japanese, Chinese, Korean) ---
    "japanese": {
        "script": "cjk",
        "name": "Japanese",
        "era_choices": ("19c", "20c_21c"),
        "style": "romantic_art_song",
        "tempos": [
            ("静かに — «dolce»", 72),
            ("心を込めて — „ruhig“", 68),
            ("軽やかに — «avec cœur»", 108),
            ("ゆったりと — Mäßig", 80),
        ],
        "dirs": [
            "やさしく — «dolce»",
            "静かに — „süß“",
            "歌うように — cœur",
            "のびやかに — «legato»",
        ],
        "verses": [
            [
                ("さ", "single", False), ("く", "single", False), ("ら", "single", True), ("花", "single", False),
                ("が", "single", False), ("咲", "single", False), ("く", "single", True), ("春", "single", False),
                ("の", "single", False), ("風", "single", True), ("—", "single", False), ("ソ", "single", False),
                ("ラ", "single", False), ("へ", "single", False), ("舞", "single", False), ("う。", "single", True),
            ],
            [
                ("月", "single", True), ("の", "single", False), ("光", "single", True), ("が", "single", False),
                ("海", "single", False), ("を", "single", False), ("照", "single", False), ("ら", "single", False),
                ("す", "single", True), ("«波", "single", False), ("音»", "single", False), ("静", "single", False),
                ("か", "single", False), ("に", "single", False), ("響", "single", False), ("く。", "single", True),
            ],
            [
                ("朝", "single", False), ("露", "single", True), ("キ", "single", False), ("ラ", "single", False),
                ("リ", "single", False), ("山", "single", False), ("の", "single", False), ("道", "single", True),
                ("鳥", "single", False), ("た", "single", False), ("ち", "single", False), ("歌", "single", False),
                ("う", "single", True), ("美", "single", False), ("し", "single", False), ("く。", "single", True),
            ],
        ],
    },
    "chinese": {
        "script": "cjk",
        "name": "Chinese",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("舒缓 — «dolce»", 70),
            ("明朗 — „bewegt“", 104),
            ("深情 — «avec cœur»", 76),
            ("中速 — Mäßig", 88),
        ],
        "dirs": [
            "柔美 — «dolce»",
            "轻声 — „süß“",
            "宽广 — cœur",
            "如歌 — «cantabile»",
        ],
        "verses": [
            [
                ("春", "single", False), ("风", "single", True), ("轻", "single", False), ("拂", "single", False),
                ("碧", "single", False), ("水", "single", True), ("长，", "single", True), ("«明", "single", False),
                ("月»", "single", False), ("高", "single", False), ("悬", "single", False), ("—", "single", False),
                ("照", "single", False), ("故", "single", False), ("乡。", "single", True), ("啊！", "single", True),
            ],
            [
                ("山", "single", False), ("色", "single", True), ("青", "single", False), ("青", "single", False),
                ("云", "single", False), ("海", "single", True), ("间，", "single", True), ("清", "single", False),
                ("泉", "single", False), ("流", "single", False), ("淌", "single", False), ("过", "single", False),
                ("林", "single", False), ("峦。", "single", True), ("歌", "single", False), ("声。", "single", True),
            ],
            [
                ("星", "single", False), ("光", "single", True), ("点", "single", False), ("点", "single", False),
                ("夜", "single", False), ("未", "single", False), ("央，", "single", True), ("远", "single", False),
                ("方", "single", False), ("灯", "single", False), ("火", "single", False), ("暖", "single", False),
                ("心", "single", False), ("房。", "single", True), ("悠", "single", False), ("扬。", "single", True),
            ],
        ],
    },
    "korean": {
        "script": "cjk",
        "name": "Korean",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("고요하게 — «dolce»", 72),
            ("밝고 가볍게 — „bewegt“", 112),
            ("정성스럽게 — «avec cœur»", 78),
            ("보통 빠르기 — Mäßig", 90),
        ],
        "dirs": [
            "부드럽게 — «dolce»",
            "여리게 — „süß“",
            "노래하듯 — cœur",
            "넓게 — «espressivo»",
        ],
        "verses": [
            [
                ("봄", "single", True), ("바", "begin", False), ("람", "end", False), ("불", "begin", False),
                ("어", "end", False), ("오", "begin", False), ("네,", "end", True), ("«꽃", "single", False),
                ("잎»", "single", False), ("날", "begin", False), ("리", "end", False), ("—", "single", False),
                ("는", "single", False), ("하", "begin", False), ("늘.", "end", True), ("아!", "single", True),
            ],
            [
                ("달", "single", True), ("빛", "single", False), ("이", "single", False), ("강", "begin", False),
                ("물", "end", False), ("위", "single", False), ("에,", "single", True), ("조", "begin", False),
                ("용", "end", False), ("히", "single", False), ("흐", "begin", False), ("르", "middle", False),
                ("는", "end", False), ("노", "begin", False), ("래.", "end", True), ("음!", "single", True),
            ],
            [
                ("새", "begin", False), ("벽", "end", True), ("별", "single", False), ("반", "begin", False),
                ("짝", "end", False), ("이", "begin", False), ("면,", "end", True), ("산", "single", False),
                ("새", "single", False), ("가", "single", False), ("노", "begin", False), ("래", "end", False),
                ("하", "begin", False), ("네.", "end", True), ("아", "begin", False), ("침.", "end", True),
            ],
        ],
    },
    # --- RTL (Hebrew & Arabic) ---
    "hebrew": {
        "script": "rtl",
        "name": "Hebrew",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("בנחת — «dolce»", 74),
            ("בשמחה — „bewegt“", 110),
            ("ברוך — «avec cœur»", 68),
            ("בקצב מתון — Mäßig", 86),
        ],
        "dirs": [
            "ברוך — «dolce»",
            "בשקט — „süß“",
            "בשירה — cœur",
            "ברגש — «espressivo»",
        ],
        "verses": [
            [
                ("ש", "begin", False), ("לום", "end", True), ("ע", "begin", False), ("לי", "middle", False),
                ("כם,", "end", True), ("אור", "single", True), ("«חדש»", "single", False), ("זו", "begin", False),
                ("רח", "end", False), ("—", "single", False), ("על", "single", False), ("ה", "begin", False),
                ("ה", "middle", False), ("רים.", "end", True), ("ה", "begin", False), ("ללו.", "end", True),
            ],
            [
                ("רו", "begin", False), ("ח", "end", True), ("ע", "begin", False), ("רב", "end", False),
                ("נו", "begin", False), ("ש", "middle", False), ("בת,", "end", True), ("כוכ", "begin", False),
                ("בים", "end", False), ("ב", "begin", False), ("ש", "middle", False), ("מים,", "end", True),
                ("שיר", "single", True), ("ש", "begin", False), ("קט", "end", False), ("עולה.", "single", True),
            ],
            [
                ("מ", "begin", False), ("ים", "end", True), ("ז", "begin", False), ("ור", "middle", False),
                ("מים", "end", False), ("ב", "begin", False), ("נ", "middle", False), ("חל,", "end", True),
                ("ש", "begin", False), ("מש", "end", False), ("ת", "begin", False), ("זרח", "end", False),
                ("ב", "begin", False), ("בו", "middle", False), ("קר.", "end", True), ("שיר!", "single", True),
            ],
        ],
    },
    "arabic": {
        "script": "rtl",
        "name": "Arabic",
        "era_choices": ("19c", "20c_21c"),
        "style": "folk_hymnal",
        "tempos": [
            ("بهدوء — «dolce»", 72),
            ("بنشاط — „bewegt“", 108),
            ("بعذوبة — «avec cœur»", 76),
            ("معتدل — Mäßig", 88),
        ],
        "dirs": [
            "بعذوبة — «dolce»",
            "بهمس — „süß“",
            "بغناء — cœur",
            "بتعبير — «espressivo»",
        ],
        "verses": [
            [
                ("س", "begin", False), ("لام", "end", True), ("ع", "begin", False), ("لى", "end", False),
                ("ال", "begin", False), ("ن", "middle", False), ("هر،", "end", True), ("«نور»", "single", False),
                ("ال", "begin", False), ("ف", "middle", False), ("جر", "end", False), ("—", "single", False),
                ("ي", "begin", False), ("ش", "middle", False), ("رق.", "end", True), ("آه!", "single", True),
            ],
            [
                ("ن", "begin", False), ("سيم", "end", True), ("ال", "begin", False), ("م", "middle", False),
                ("ساء", "end", False), ("ي", "begin", False), ("غ", "middle", False), ("ني،", "end", True),
                ("ق", "begin", False), ("مر", "end", False), ("ال", "begin", False), ("ل", "middle", False),
                ("يل", "end", False), ("ص", "begin", False), ("افي.", "end", True), ("يا!", "single", True),
            ],
            [
                ("ط", "begin", False), ("يور", "end", True), ("ال", "begin", False), ("ص", "middle", False),
                ("باح", "end", False), ("ت", "begin", False), ("ش", "middle", False), ("دو،", "end", True),
                ("فوق", "single", False), ("ال", "begin", False), ("ج", "middle", False), ("بال", "end", True),
                ("ال", "begin", False), ("ع", "middle", False), ("ليا.", "end", True), ("آه!", "single", True),
            ],
        ],
    },
}

# Bilingual Latin verse with European typographic ligatures & punctuation (`ß`, `œ`, `„…“`, `«…»`, `—`)
EUROPEAN_TYPO_VERSE: List[Tuple[str, str, bool]] = [
    ("Sü", "begin", False), ("ßer", "end", False), ("Klang", "single", True), ("—", "single", False),
    ("«cœur»", "single", False), ("in", "single", False), ("„Ru", "begin", False), ("he“,", "end", True),
    ("gro", "begin", False), ("ße", "end", False), ("Nacht", "single", True), ("vœu", "single", False),
    ("du", "single", False), ("soir", "single", True), ("«doux»", "single", False), ("fin.", "single", True),
]

BILINGUAL_PAIRS: Dict[str, str] = {
    "russian": "ukrainian",
    "ukrainian": "russian",
    "bulgarian": "russian",
    "greek_modern": "greek_classical",
    "greek_classical": "greek_modern",
    "japanese": "chinese",
    "chinese": "korean",
    "korean": "japanese",
    "hebrew": "arabic",
    "arabic": "hebrew",
}

CYRILLIC_LANGS: Tuple[str, ...] = ("russian", "ukrainian", "bulgarian")
GREEK_LANGS: Tuple[str, ...] = ("greek_modern", "greek_classical")
CJK_LANGS: Tuple[str, ...] = ("japanese", "chinese", "korean")
RTL_LANGS: Tuple[str, ...] = ("hebrew", "arabic")


# ---------------------------------------------------------------------------
# Musical Building Blocks (pure MusicXML 3.1)
# ---------------------------------------------------------------------------

_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")
_STEPS = ("C", "D", "E", "F", "G", "A", "B")


def build_scale_pitches(fifths: int, oct_lo: int, oct_hi: int) -> List[Tuple[str, int, int]]:
    alters: Dict[str, int] = {s: 0 for s in _STEPS}
    if fifths > 0:
        for s in _SHARP_ORDER[:fifths]:
            alters[s] = 1
    elif fifths < 0:
        for s in _FLAT_ORDER[:(-fifths)]:
            alters[s] = -1
    out: List[Tuple[str, int, int]] = []
    for octv in range(oct_lo, oct_hi + 1):
        for st in _STEPS:
            out.append((st, alters[st], octv))
    return out


RHYTHM_TEMPLATES: Dict[Tuple[int, int], List[List[Tuple[int, str, int]]]] = {
    (4, 4): [
        [(4, "quarter", 0), (4, "quarter", 0), (4, "quarter", 0), (4, "quarter", 0)],
        [(6, "quarter", 1), (2, "eighth", 0), (4, "quarter", 0), (4, "quarter", 0)],
        [(8, "half", 0), (4, "quarter", 0), (4, "quarter", 0)],
        [(4, "quarter", 0), (2, "eighth", 0), (2, "eighth", 0), (8, "half", 0)],
        [(4, "quarter", 0), (4, "quarter", 0), (8, "half", 0)],
    ],
    (3, 4): [
        [(4, "quarter", 0), (4, "quarter", 0), (4, "quarter", 0)],
        [(8, "half", 0), (4, "quarter", 0)],
        [(6, "quarter", 1), (2, "eighth", 0), (4, "quarter", 0)],
    ],
    (2, 4): [
        [(4, "quarter", 0), (4, "quarter", 0)],
        [(2, "eighth", 0), (2, "eighth", 0), (4, "quarter", 0)],
    ],
    (6, 8): [
        [(6, "quarter", 1), (6, "quarter", 1)],
        [(4, "quarter", 0), (2, "eighth", 0), (6, "quarter", 1)],
        [(4, "quarter", 0), (2, "eighth", 0), (4, "quarter", 0), (2, "eighth", 0)],
    ],
    (5, 4): [
        [(4, "quarter", 0), (4, "quarter", 0), (4, "quarter", 0), (8, "half", 0)],
        [(8, "half", 0), (4, "quarter", 0), (4, "quarter", 0), (4, "quarter", 0)],
    ],
}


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
    if lyrics:
        for vnum, txt, syl, has_ext in lyrics:
            lines.append(f'        <lyric number="{vnum}">')
            if syl:
                lines.append(f"          <syllabic>{syl}</syllabic>")
            lines.append(f"          <text>{xml_escape(_nfc(txt))}</text>")
            if has_ext:
                lines.append("          <extend/>")
            lines.append("        </lyric>")
    lines.append("      </note>")
    return "\n".join(lines)


def _xml_direction_tempo(words: str, bpm: int) -> str:
    return (
        '      <direction placement="above">\n'
        "        <direction-type>\n"
        f"          <words>{xml_escape(_nfc(words))}</words>\n"
        "        </direction-type>\n"
        f'        <sound tempo="{bpm}"/>\n'
        "      </direction>"
    )


def _xml_direction_words(words: str, placement: str = "above") -> str:
    return (
        f'      <direction placement="{placement}">\n'
        "        <direction-type>\n"
        f"          <words>{xml_escape(_nfc(words))}</words>\n"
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
    plines = [
        f'    <score-part id="{pid}"><part-name>{xml_escape(_nfc(pname))}</part-name></score-part>'
        for pid, pname in parts
    ]
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">\n'
        '<score-partwise version="3.1">\n'
        f"  <work><work-title>{xml_escape(_nfc(title))}</work-title></work>\n"
        "  <identification>\n"
        '    <creator type="composer">Non-Latin Unicode Boost Generator</creator>\n'
        "    <rights>CC0 1.0</rights>\n"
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
# Score Builder (Cyrillic / Greek / CJK / RTL + European Typography)
# ---------------------------------------------------------------------------


def build_nonlatin_vocal_score(
    script_group: str,
    idx: int,
    seed: int,
) -> Tuple[str, Dict[str, Any]]:
    """Deterministically build a CC0 1.0 MusicXML 3.1 vocal/choral score for `script_group`."""
    if script_group == "cyrillic":
        lang_pool = CYRILLIC_LANGS
    elif script_group == "greek":
        lang_pool = GREEK_LANGS
    elif script_group == "cjk":
        lang_pool = CJK_LANGS
    elif script_group == "rtl":
        lang_pool = RTL_LANGS
    else:
        raise ValueError(f"Unsupported script_group: {script_group}")

    rng = random.Random(seed * 10009 + hash(script_group) % 997 + idx * 47 + 19)
    primary_lang = lang_pool[idx % len(lang_pool)]
    pack = SCRIPT_PACKS[primary_lang]

    # Bilingual stacked verses (~45% of scores, incl. Russian/Ukrainian, Greek mod/class,
    # CJK cross-language, Hebrew/Arabic, and European typographic verse pairings).
    is_bilingual = (idx % 2 == 0)
    include_eu_typo_verse = (idx % 4 == 0)
    pair_lang: Optional[str] = None
    verse_streams: List[List[Tuple[str, str, bool]]] = []
    langs_used: List[str] = [primary_lang]

    verse_streams.append(pack["verses"][idx % len(pack["verses"])])
    if is_bilingual:
        if include_eu_typo_verse:
            verse_streams.append(EUROPEAN_TYPO_VERSE)
            langs_used.append("european_typo")
        else:
            pair_lang = BILINGUAL_PAIRS[primary_lang]
            pack2 = SCRIPT_PACKS[pair_lang]
            verse_streams.append(pack2["verses"][idx % len(pack2["verses"])])
            langs_used.append(pair_lang)
        if idx % 6 == 0 and len(pack["verses"]) >= 2:
            verse_streams.append(pack["verses"][(idx + 1) % len(pack["verses"])])
    elif idx % 3 == 1 and len(pack["verses"]) >= 2:
        verse_streams.append(pack["verses"][(idx + 1) % len(pack["verses"])])

    n_verses = len(verse_streams)

    # Instrumentation tier mix across T1/T3/T4/T5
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
    elif tier_mod < 16:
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

    # Mix native script + European typographic ligatures/punctuation across <tempo> & <dir>
    if idx % 3 == 0:
        tempo_words, tempo_bpm = TYPOGRAPHIC_TEMPOS[idx % len(TYPOGRAPHIC_TEMPOS)]
    else:
        tempo_words, tempo_bpm = rng.choice(pack["tempos"])
    dir_words = rng.choice(pack["dirs"])
    second_dir = TYPOGRAPHIC_DIRS[idx % len(TYPOGRAPHIC_DIRS)]

    era = rng.choice(pack["era_choices"])
    orientation = "landscape" if (idx % 3 == 2) else "portrait"
    rhythm_choices = RHYTHM_TEMPLATES[meter]
    meas_rhythms = [rng.choice(rhythm_choices) for _ in range(n_measures)]

    stem = f"nl_{script_group}_{primary_lang}_{idx + 1:03d}"
    title = _nfc(f"Non-Latin Vocal {pack['name']} #{idx + 1:03d}")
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
                xml_parts.append(_xml_direction_dynamic(rng.choice(DYNAMICS_POOL)))
            elif m_num == 9 and p_idx == 0:
                xml_parts.append(_xml_direction_words(second_dir))

            rhy = meas_rhythms[m_num - 1]
            pitches, cur_idx = _pick_melody_notes(rng, scale, len(rhy), cur_idx)
            for (dur, ntype, dots), (st, alt, octv) in zip(rhy, pitches):
                note_lyrics: Optional[List[Tuple[int, str, str, bool]]] = None
                if has_vocal_lyrics:
                    note_lyrics = []
                    for v_i, v_stream in enumerate(verse_streams, start=1):
                        ltxt, lsyl, lext = v_stream[syl_cursor % len(v_stream)]
                        note_lyrics.append((v_i, ltxt, lsyl, lext))
                    syl_cursor += 1
                xml_parts.append(
                    _xml_note(
                        st,
                        alt,
                        octv,
                        dur,
                        ntype,
                        dots=dots,
                        voice=1,
                        staff=1 if n_staves > 1 else None,
                        lyrics=note_lyrics,
                    )
                )

            if n_staves == 2:
                bar_dur = sum(d for d, _, _ in rhy)
                xml_parts.append(f"      <backup><duration>{bar_dur}</duration></backup>")
                bp, bass_idx = _pick_melody_notes(rng, bass_scale, len(rhy), bass_idx)
                for (dur, ntype, dots), (st, alt, octv) in zip(rhy, bp):
                    xml_parts.append(_xml_note(st, alt, octv, dur, ntype, dots=dots, voice=2, staff=2))

            xml_parts.append("    </measure>")
        xml_parts.append("  </part>")

    xml_parts.append("</score-partwise>\n")
    xml_str = _nfc("\n".join(xml_parts))

    meta: Dict[str, Any] = {
        "stem": stem,
        "script_group": script_group,
        "primary_language": primary_lang,
        "languages": langs_used,
        "n_verses": n_verses,
        "has_bilingual_verses": is_bilingual,
        "era": era,
        "style": pack["style"],
        "purpose": "vocal_pvg_choral",
        "tier": tier,
        "orientation": orientation,
        "measure_ranges": measure_ranges,
        "fifths": fifths,
        "meter": f"{meter[0]}/{meter[1]}",
    }
    return xml_str, meta


# ---------------------------------------------------------------------------
# Verification & Export
# ---------------------------------------------------------------------------


def verify_bekern_full_systems(sys_texts: List[str]) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    """Verify 0 OOV, 100% NFC-normalized UTF-8 round-trip, dual-head budget, and FSA."""
    if not sys_texts:
        return False, {}, "empty_systems"
    if not sys_texts[0].lstrip().startswith("<schema:full>"):
        return False, {}, "s00_missing_schema_full"
    for idx, stxt in enumerate(sys_texts):
        if idx > 0 and "<schema:full>" in stxt:
            return False, {}, f"s{idx:02d}_has_schema_full"
        if not unicodedata.is_normalized("NFC", stxt):
            return False, {}, f"s{idx:02d}_not_nfc"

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

    l3_counts = {k: 0 for k in LAYER3_TAG_TO_COUNT_KEY.values()}
    rendered_tags_set: Set[str] = set()
    scripts_in_lyr: Set[str] = set()
    typo_found: Set[str] = {ch for ch in TARGET_TYPOGRAPHY if ch in full_page_text}

    for sp_ids, smeta in zip(text_spans, text_span_meta):
        decoded = bf.decode_text_span_utf8(sp_ids)
        if decoded != smeta["text"]:
            return False, {}, f"utf8_roundtrip_mismatch:{smeta['text']!r}!={decoded!r}"
        if not unicodedata.is_normalized("NFC", decoded):
            return False, {}, f"span_not_nfc:{smeta['tag']}:{decoded[:30]!r}"
        tag = smeta["tag"]
        ck = LAYER3_TAG_TO_COUNT_KEY.get(tag)
        if ck:
            l3_counts[ck] += 1
            rendered_tags_set.add(tag)
        if tag == "<sys_lyr>":
            scripts_in_lyr.update(ahv.detect_nonlatin_scripts(decoded))

    decoded_seq = bf.decode_bekern_full_sequence(music_ids, text_spans)
    if not unicodedata.is_normalized("NFC", decoded_seq):
        return False, {}, "decoded_seq_not_nfc"
    re_enc = bf.encode_bekern_full_sequence(decoded_seq, add_bos_eos=True)
    if re_enc["music_ids"] != music_ids or re_enc["text_spans"] != text_spans:
        return False, {}, "bekern_full_roundtrip_mismatch"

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
        "scripts_in_sys_lyr": sorted(scripts_in_lyr),
        "typography_in_bekern": sorted(typo_found),
    }, None


def export_and_verify_score(
    xml_str: str,
    meta: Dict[str, Any],
    out_dir: pathlib.Path,
    aser_bin: pathlib.Path,
) -> Dict[str, Any]:
    """Write XML + `.musicxml.gz`, export NFC `bekern-full`, verify all gates, emit 14-field row."""
    xml_str = _nfc(xml_str)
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

        txt = _nfc(raw_out.read_text(encoding="utf-8").strip())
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

    l3c = vinfo["layer3_counts"]
    if l3c["sys_lyr"] < 1 or l3c["tempo"] < 1 or l3c["dir"] < 1:
        raise RuntimeError(f"score {stem} missing required L3 tags: {l3c}")
    if meta["script_group"] not in vinfo["scripts_in_sys_lyr"]:
        raise RuntimeError(
            f"score {stem} missing expected script {meta['script_group']!r} in <sys_lyr>: {vinfo['scripts_in_sys_lyr']}"
        )

    row: Dict[str, Any] = {
        # 14-Field Canonical Row Schema (VARIANCE.md §6.2)
        "image": str(xml_path).replace("\\", "/"),
        "bekerns": [str(p).replace("\\", "/") for p in bk_paths],
        "layer_mask": 15,
        "domain": "printed",
        "license": "CC0 1.0",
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
        # Extended provenance & Unicode telemetry
        "bekern_version": "full",
        "unicode_nfc": True,
        "musicxml": str(xml_path).replace("\\", "/"),
        "xml_sidecar_gz": str(gz_path).replace("\\", "/"),
        "script_group": meta["script_group"],
        "primary_language": meta["primary_language"],
        "languages": meta["languages"],
        "n_verses": meta["n_verses"],
        "has_bilingual_verses": meta["has_bilingual_verses"],
        "n_music_ids": vinfo["n_music_ids"],
        "n_text_bytes": vinfo["n_text_bytes"],
        "layer3_counts": l3c,
        "rendered_layer3_tags": vinfo["rendered_layer3_tags"],
        "scripts_in_sys_lyr": vinfo["scripts_in_sys_lyr"],
        "typography_in_bekern": vinfo["typography_in_bekern"],
        "fifths": meta["fifths"],
        "meter": meta["meter"],
    }

    schema_errs = ahv.validate_v3_row_schema(row)
    if schema_errs:
        raise RuntimeError(f"v3 schema errors on {stem}: {schema_errs}")
    return row


def generate_nonlatin_unicode_boost(
    out_dir: pathlib.Path = DEFAULT_OUT_DIR,
    aser_bin: pathlib.Path = DEFAULT_ASER_BIN,
    count_cyrillic: int = 80,
    count_greek: int = 40,
    count_cjk: int = 80,
    count_rtl: int = 40,
    seed: int = 20261203,
    max_workers: int = 8,
) -> Dict[str, Any]:
    """Generate the Non-Latin Unicode & NFC boost corpus and write manifest + report."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not aser_bin.is_file():
        raise FileNotFoundError(f"assembly-serialize binary not found: {aser_bin}")

    jobs: List[Tuple[str, Dict[str, Any]]] = []
    for script_group, count in (
        ("cyrillic", count_cyrillic),
        ("greek", count_greek),
        ("cjk", count_cjk),
        ("rtl", count_rtl),
    ):
        for i in range(count):
            jobs.append(build_nonlatin_vocal_score(script_group, i, seed=seed))

    rows: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(export_and_verify_score, xml_s, meta, out_dir, aser_bin) for xml_s, meta in jobs]
        for fut in futs:
            rows.append(fut.result())

    rows.sort(key=lambda r: r["xml_ref"]["xml_entry"])

    manifest_path = out_dir / "manifest.jsonl"
    tmp_m = manifest_path.with_suffix(".tmp")
    with open(tmp_m, "w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_m, manifest_path)

    # Audit with audit_hw_variance (NFC + Non-Latin script coverage + v3 schema)
    ahv_rep = ahv.audit_rows(
        rows,
        name="nonlatin_unicode_boost",
        require_v3_schema=True,
        require_bekern_full=True,
        check_pixels=False,
    )

    script_counts = collections.Counter(r["script_group"] for r in rows)
    lang_counts = collections.Counter(r["primary_language"] for r in rows)
    tier_counts = collections.Counter(r["tier"] for r in rows)
    era_counts = collections.Counter(r["era"] for r in rows)
    typo_doc_counts: Dict[str, int] = collections.Counter()
    l3_totals: Dict[str, int] = collections.Counter()
    bilingual_count = 0

    for r in rows:
        for ch in r.get("typography_in_bekern", []):
            typo_doc_counts[ch] += 1
        for k, v in r.get("layer3_counts", {}).items():
            l3_totals[k] += v
        if r.get("has_bilingual_verses"):
            bilingual_count += 1

    report: Dict[str, Any] = {
        "generator": GENERATOR_TAG,
        "seed": seed,
        "manifest_path": str(manifest_path),
        "total_generated_scores": len(rows),
        "oov_failures": 0,
        "fsa_failures": 0,
        "nfc_failures": ahv_rep["unicode_nfc_audit"]["non_nfc_span_count"],
        "roundtrip_failures": 0,
        "v3_schema_failures": ahv_rep["v3_schema_audit"]["violation_count"],
        "bekern_full_non_full_count": ahv_rep["bekern_full_audit"]["non_full_music_count"],
        "script_group_counts": {sc: script_counts.get(sc, 0) for sc in TARGET_SCRIPTS},
        "primary_language_counts": dict(sorted(lang_counts.items())),
        "tier_counts": dict(sorted(tier_counts.items())),
        "era_counts": dict(sorted(era_counts.items())),
        "bilingual_count": bilingual_count,
        "typography_bekern_doc_counts": {ch: typo_doc_counts.get(ch, 0) for ch in TARGET_TYPOGRAPHY},
        "layer3_span_totals": dict(sorted(l3_totals.items())),
        "audit_nonlatin_script_coverage": ahv_rep["nonlatin_script_coverage"],
        "elapsed_sec": round(time.time() - t0, 2),
    }

    report_path = out_dir / "report.json"
    tmp_r = report_path.with_suffix(".tmp")
    tmp_r.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_r, report_path)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Non-Latin Unicode & NFC Boost Generator")
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--aser-bin", type=pathlib.Path, default=DEFAULT_ASER_BIN)
    ap.add_argument("--count-cyrillic", type=int, default=80)
    ap.add_argument("--count-greek", type=int, default=40)
    ap.add_argument("--count-cjk", type=int, default=80)
    ap.add_argument("--count-rtl", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    report = generate_nonlatin_unicode_boost(
        out_dir=args.out_dir,
        aser_bin=args.aser_bin,
        count_cyrillic=args.count_cyrillic,
        count_greek=args.count_greek,
        count_cjk=args.count_cjk,
        count_rtl=args.count_rtl,
        seed=args.seed,
        max_workers=args.workers,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

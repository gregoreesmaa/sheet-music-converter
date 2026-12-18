#!/usr/bin/env python3
"""VARIANCE.md v3 6-Axis CI Auditor for OMR training manifests.

Enforces ALL `[P0]` hard CI blockers (`--strict` Exit 2) and tracks `[P1]`
target quotas (`WARN`) across all 6 axes of `VARIANCE.md` v3:
  - Axis 1: Musical Content, Domain Mix, `<harm>` Hygiene & `neg_control`
  - Axis 2: Page Layout, Live vs. Pre-Engraved Split & Valid Dims
  - Axis 3: Unified 18c-21c Era Floors/Caps (Real HW & Synth HW)
  - Axis 4: Resolution, Staff-Space Floor, 65/35 `p_eff` Parity & Zero-Double-Deg
  - Axis 5: Anti-Collapse, Concentration Caps, Split/dHash Dedup, `bekern_canon`,
            Strip Overlap, Pixel Hygiene, Cross-Modal Alignment & L3 Non-Poisoning
  - Axis 6: Commercial Allowlist, 4-Line Quarantine, 20c-PD Gate, `EvalBlocklist`,
            & 14-Field Canonical Row Schema (`--require-v3-schema`)

100% CPU, stdlib + optional Pillow only (zero torch), designed for < 50s on 60k rows.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover
    Image = None

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None

# Optional local bekern_canon import (same directory)
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    import bekern_canon as _bekern_canon  # type: ignore
except Exception:  # pragma: no cover
    _bekern_canon = None


# ---------------------------------------------------------------------------
# Constants & Thresholds (VARIANCE.md v3 Axes 1-6)
# ---------------------------------------------------------------------------

# Axis 1 caps & bands
PSEUDO_SHARE_CAP = 0.15
NEG_CONTROL_MIN = 0.02
NEG_CONTROL_MAX = 0.035
NEG_CONTROL_HARD_CAP = 0.04
HARM_RATE_MIN = 0.08
HARM_RATE_MAX = 0.16
NONLATIN_LYR_QUOTA_MIN = 0.06
NONLATIN_SCRIPTS: Tuple[str, ...] = ("cyrillic", "greek", "cjk", "rtl")

# VARIANCE.md v4 Joint-Coverage & Zero-Blind-Spot Constants
TAB_EMPTY_FRET_MAX_RATE = 0.05
DEFAULT_MIN_JOINT_ROWS = 10000
STAFF_BANDS: Tuple[str, ...] = (
    "0_nc",
    "1",
    "2",
    "3",
    "4",
    "5-7",
    "8-11",
    "12-15",
    "16-19",
    "20-24",
    "25+",
)
JOINT_MODALITIES: Tuple[str, ...] = ("printed", "hw_sim", "real_hw", "neg_control")
JOINT_V4_PRIMITIVES: Tuple[str, ...] = (
    "mrep",
    "nh_slash",
    "percussion",
    "tab",
    "multirest_ge2",
    "cue",
    "cutaway",
    "pedaling",
    "ottava_ext",
    "tup_57911",
    "harmonics",
    "breath_caesura",
    "reh",
    "orch_markings",
)
JOINT_V4_TRIPLES: Tuple[str, ...] = (
    "t6_landscape_band",
    "pvg_chord_box",
    "dual_std_tab",
    "drumkit_perc",
    "closed_satb_hymnal",
    "cutaway_vocal_orch",
    "dense_1st_part_multirest_cue",
    "contemporary_hw_meta",
)
PURPOSE_ALIASES: Dict[str, str] = {
    "performance_parts": "performance_part",
    "conductor_ensemble": "conductor_full_score",
}

# Axis 2 layout & engraver targets
LANDSCAPE_TARGET_MIN = 0.30
LANDSCAPE_TARGET_MAX = 0.38
LIVE_PRINTED_TARGET_MIN = 0.58
LIVE_PRINTED_TARGET_MAX = 0.72

# Axis 2 10x Rough-Shape Font Diversity targets (§2.1, font_diversity_v4)
FONT_DIV_MIN_PRINTED_ROWS = 1000
FONT_DIV_MIN_UNIQUE_MUSIC = 25
FONT_DIV_TARGET_UNIQUE_MUSIC = 40
FONT_DIV_MIN_UNIQUE_TEXT = 40
FONT_DIV_TARGET_UNIQUE_TEXT = 75
FONT_DIV_MAX_SINGLE_MUSIC_WARN = 0.25
FONT_DIV_MAX_SINGLE_MUSIC_TARGET = 0.20
FONT_DIV_MAX_SINGLE_TEXT_TARGET = 0.15
FONT_DIV_MIN_DISTINCTIVE_MUSIC_WARN = 0.35
FONT_DIV_MIN_DISTINCTIVE_MUSIC_TARGET = 0.40
FONT_DIV_MIN_DISTINCTIVE_TEXT_TARGET = 0.45

_DISTINCTIVE_MUSIC_FONT_RE = re.compile(
    r"(?:musejazz|petaluma|broadway|lilyjazz|jazz|copyist|baroque|sebastian|gutenberg|"
    r"beethoven|haydn|paganini|improviso|goldenage|ash\b|leipzig|emmentaler|cadence|"
    r"morph|condensed|expanded|oblique|heavy|hairline|jitter|vintage|hand|ink|sketch|rough|slanted)",
    re.IGNORECASE,
)

# Axis 3 era floors & caps (§3.1)
REAL_HW_ERA_18C_CAP = 0.45
REAL_HW_ERA_19C_FLOOR = 0.20
REAL_HW_ERA_20C_21C_FLOOR = 0.35
ERA_UNKNOWN_CAP = 0.05
SYNTH_HW_ERA_20C_21C_MIN = 0.50
SYNTH_HW_ERA_20C_21C_MAX = 0.65
REAL_HW_SCARCITY_ADVISORY_TAG = (
    "[P1 / Advisory — Real-HW Scarcity Policy: keep all verified real HW; balance via sampler + synth-HW]"
)

# Legacy aliases kept for backward compatibility
ERA_19_21_FLOOR = 0.35
ERA_18C_CEILING = 0.45

# Axis 4 resolution & capture (§4.1-4.2)
MAX_WIDTH_PX = 2480
MIN_STAFF_SPACE_RAW_PX = 6.5
MIN_STAFF_SPACE_1024_PX = 4.5
P_EFF_MIN = 0.55
P_EFF_MAX = 0.68
P_EFF_HARD_CAP = 0.70
PHOTO_TARGET_MIN = 0.55

# Axis 5 distribution & hygiene (§5.1-5.2)
COMPOSER_CAP = 0.15
WORK_CAP = 0.05
VARIANCE_RATIO_P0_FLOOR = 0.35
VARIANCE_RATIO_P1_MIN = 0.85
VARIANCE_RATIO_P1_MAX = 1.25
WITHIN_PAGE_STD_P0_FLOOR = 0.60
WITHIN_PAGE_STD_P1_FLOOR = 0.85
PSEUDO_MIN_MTP_ACC = 0.93
PSEUDO_MIN_LOGPROB = -0.09
MAX_TOKENS_PER_HEAD = 3950
MAX_STITCHED_PAGES_PER_STRIP = 8

# Canonical domain taxonomy (§6.2)
CANONICAL_DOMAINS = frozenset({
    "printed",
    "pre_engraved",
    "hw_sim",
    "real_hw_gold",
    "real_hw_pseudo",
    "real_hw_stitched",
    "neg_control",
})
REAL_HW_DOMAINS = frozenset({"real_hw_gold", "real_hw_pseudo", "real_hw_stitched"})
SYNTH_HW_DOMAINS = frozenset({"hw_sim"})
PRINTED_DOMAINS = frozenset({"printed", "pre_engraved"})
CLEAN_SOURCE_DOMAINS = frozenset({
    "printed",
    "pre_engraved",
    "hw_sim",
    "real_hw_gold",
    "real_hw_pseudo",
    "real_hw_stitched",
})

CANONICAL_ERAS = frozenset({
    "<=18c",
    "19c",
    "20c_21c",
    "early_20c_1900_1959",
    "contemporary_1960_2026",
    "unknown",
})
CANONICAL_CAPTURES = frozenset({"clean", "photo"})
CANONICAL_ORIENTATIONS = frozenset({"portrait", "landscape"})
CANONICAL_LAYER_MASKS = frozenset({0, 14, 15})
CANONICAL_TIERS = frozenset({
    "T1_solo",
    "T3_keyboard",
    "T4_quartet_satb",
    "T5_vocal_ensemble",
    "T5_ensemble",
    "T6_large_band_orch",
    "T1",
    "T3",
    "T4",
    "T5",
    "neg_control",
})

V3_REQUIRED_FIELDS: Tuple[str, ...] = (
    "image",
    "bekerns",
    "layer_mask",
    "domain",
    "license",
    "source_id",
    "xml_ref",
    "generator",
    "capture",
    "era",
    "style",
    "purpose",
    "tier",
    "orientation",
)

# Axis 6 3-Tier Commercial Allowlist, Art. 4 / § 107 Private-Training Lane & Hard Denylist (§6.1)
# Tier 2 — Art. 4 / § 107 Private-Training-Only Lane (lawfully accessed, zero-opt-out, zero-click-wrap,
# documented in harvests/<slug>/REASONING.md; NEVER redistributed publicly, zero NorthStar v0.3 leakage)
ART4_PRIVATE_TRAIN_SLUGS: Tuple[str, ...] = (
    "musicorpus",
    "cvc-muscima",
    "muscima++",
    "meertens-mtc",
    "praig-smb",
)
_ART4_SLUG_ALIASES: Dict[str, str] = {
    "musicorpus": "musicorpus",
    "cvc-muscima": "cvc-muscima",
    "cvc_muscima": "cvc-muscima",
    "muscima++": "muscima++",
    "muscima_pp": "muscima++",
    "muscima-pp": "muscima++",
    "muscimapp": "muscima++",
    "meertens-mtc": "meertens-mtc",
    "meertens_mtc": "meertens-mtc",
    "praig-smb": "praig-smb",
    "praig_smb": "praig-smb",
}
_ART4_REASONING_DIR_MAP: Dict[str, str] = {
    "muscima++": "cvc-muscima",
}
_ART4_DECISION_LINE_RE = re.compile(
    r"^\s*[-*]?\s*\*{0,2}Decision:\*{0,2}\s*`?PULLED\s*\(Private Training Only",
    re.IGNORECASE,
)
_ART4_SLUG_RE = re.compile(
    "|".join(re.escape(k) for k in sorted(_ART4_SLUG_ALIASES, key=len, reverse=True)),
    re.IGNORECASE,
)
ART4_ALLOWED_LICENSE_RE = re.compile(
    r"^(?:"
    r"cc[\s\-]*by[\s\-]*nc(?:[\s\-]*sa)?(?:[\s\-]*(?:3\.0|4\.0))?(?:\s*\([^)]*\))?"
    r"|mit[\s\-]*us[\s\-]*pd[\s\-]*art4(?:\s*\([^)]*\))?"
    r"|art4[\s_\-]*fair[\s_\-]*use[\s_\-]*private[\s_\-]*train(?:\s*\([^)]*\))?"
    r")$",
    re.IGNORECASE,
)
ART4_PASS_STATUS = "PASS (Private Training Only — Do Not Redistribute)"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._+-]{1,63}$", re.IGNORECASE)

# Tier 3 — Permanent HARD-BLOCKED [P0] Denylist (NEVER allow, even with private_train_art4=True)
QUARANTINED_SUBSTRINGS: Tuple[str, ...] = (
    "corpus10x-nc",
    "debussy-omr",
    "real-hw-train-debussy",
    "hw-debussy-",
    "gallica",
    "bnf-gallica",
    "bnf.fr",
    "btv1b",
    "12148_btv1b",
    "collabscore",
    "beethoven-haus",
    "beethoven_haus",
    "beethovens-werkstatt",
    "beethovens_werkstatt",
    "morgan-library",
    "morgan_library",
    "themorgan.org",
    "musescore-live",
    "musescore_live",
    "adactio/thesession-data",
    "thesession-data",
    "_quarantine",
    "doremi",
    "openewld",
    "jazzmus",
    "rism-pdm-hw-intl",
    "hw-sim-train-v03-clean/stage2_strips",
)
_QUARANTINE_HARD_SUBSTRINGS: Tuple[str, ...] = QUARANTINED_SUBSTRINGS
_QUARANTINE_HARD_RE = re.compile(
    "|".join(re.escape(s) for s in _QUARANTINE_HARD_SUBSTRINGS),
    re.IGNORECASE,
)
# Purged EU life+70 copyrighted OpenScore Lieder poets (death > 1950):
# lc6245973 (Erich Jansen, d.1968), lc6198815 (Bruce Blunt, d.1957), lc6990723 (Jean Cocteau, d.1963)
EU_BANNED_POET_IDS: Tuple[str, ...] = (
    "lc6245973",
    "lc6198815",
    "lc6990723",
)
_EU_BANNED_POET_RE = re.compile(
    "|".join(re.escape(s) for s in EU_BANNED_POET_IDS),
    re.IGNORECASE,
)
LEGAL_CHAIN_REQUIRED_STR_FIELDS: Tuple[str, ...] = (
    "license_spdx",
    "source_url",
    "rights_statement_raw",
    "fetched_at_utc",
    "sha256",
)
_DEB_PREFIX_RE = re.compile(r"(?:^|[/\\\s])deb_[a-z0-9]", re.IGNORECASE)
_OPENEWLD_RE = re.compile(r"openewld", re.IGNORECASE)

BLOCKED_LICENSE_RE = re.compile(
    r"(?:\bnc\b|non[- ]?commercial|cc[- ]?by[- ]?nc|all rights reserved|copyright|gallica|restricted|in copyright)",
    re.IGNORECASE,
)

ALLOWED_LICENSE_RE = re.compile(
    r"(?:"
    r"^(?:cc0|cc[\s\-]*zero)(?:[\s\-]*1\.0)?(?:\s*\([^)]*\))?$"
    r"|^pdm(?:[\s\-]*1\.0)?(?:\s*\([^)]*\))?$"
    r"|^domena\s+publiczna(?:\s*\([^)]*pdm[^)]*\))?$"
    r"|^public\s*domain(?:\s+mark(?:\s+1\.0)?)?(?:\s*\([^)]*\))?$"
    r"|creativecommons\.org/publicdomain/(?:mark|zero)/1\.0"
    r"|^pd(?:\s*\((?:pre-\d{4}_ms|author_death<=19[0-5]\d|verified[^)]*)\))$"
    r"|^eu-popc2-pd-art14$"
    r"|^cc[\s\-]*by(?:[\s\-]*4\.0)?(?:\s*\([^)]*\))?$"
    r"|^mit(?:\s*\([^)]*\))?$"
    r"|^bsd(?:[\s\-]*[23][\s\-]*clause)?(?:\s*\([^)]*\))?$"
    r"|^apache[\s\-]*2\.0(?:\s*\([^)]*\))?$"
    r")",
    re.IGNORECASE,
)

MODERN_OPEN_LICENSE_RE = re.compile(
    r"(?:^(?:cc0|cc[\s\-]*zero|cc[\s\-]*by|mit|bsd|apache[\s\-]*2\.0)\b|creativecommons\.org/publicdomain/zero/1\.0)",
    re.IGNORECASE,
)

COPYRIGHT_MARKER_RE = re.compile(
    r"(?:©|\(c\)|\bcopyright\b|\ball\s+rights\s+reserved\b)",
    re.IGNORECASE,
)
NO_COPYRIGHT_EXEMPT_RE = re.compile(
    r"(?:no\s+copyright|public\s+domain|cc0|pdm)",
    re.IGNORECASE,
)

# Exact `_PRE_DEGRADED_RE` from `uni_omr.py` (§4.2)
_PRE_DEGRADED_RE = re.compile(r"(?:degraded|photo|_d\d+)", re.IGNORECASE)
_DOUBLE_DEG_NAME_RE = re.compile(
    r"(?:_photo.*_photo|degraded.*photo|photo.*degraded|_photo_d\d+|_d\d+_photo|_d\d+.*_d\d+)",
    re.IGNORECASE,
)
PHOTO_PATH_RE = re.compile(r"(?:_photo(?:_\d+)?\.(?:jpg|jpeg|png|webp)$|[/\\]photo[/\\])", re.IGNORECASE)
PHOTO_JPG_SUFFIX_RE = re.compile(r"_photo\.jpg$", re.IGNORECASE)

# Live vs pre-engraved markers (§2.1)
_LIVE_RENDERER_RE = re.compile(r"\b(?:musescore|score[-_]?render|verovio|osmd)\b", re.IGNORECASE)
_PRE_ENGRAVED_ENGRAVER_RE = re.compile(
    r"\b(?:lilypond|mutopia|deepscores|dorico|sibelius|finale|capella|breitkopf|peters|schirmer|boosey|ricordi|dover|metal[-_]?plate)\b",
    re.IGNORECASE,
)

# Strict `<harm>` negative regexes (§1.4)
_ANCHOR_TOK_RE = re.compile(r"^(?:@\d+|s=\d+|v=\d+)$")
HARM_VALID_ROOT_RE = re.compile(r"^(?:[A-G]|N\.C\.|NC)")
HARM_DOUBLE_ROOT_RE = re.compile(r"^[A-G](?:##|bb|[#b])?[A-G]")
HARM_LEAKED_ENUM_RE = re.compile(
    r"(?:dominant-|major-|minor-|diminished|augmented|suspended-|half-diminished)",
    re.IGNORECASE,
)
_HARM_TAG_SPAN_RE = re.compile(r"<harm>\s*(.*?)\s*(?:</harm>|</text_span>|<end_harm>|(?=<[a-z_]+>)|$)")
_BEKERN_PATH_RE = re.compile(r"^[^\r\n]{1,512}\.(?:txt|bekern)$", re.IGNORECASE)

# Layer-3 text span & Unicode NFC / Non-Latin script regexes (§1.4)
_L3_TEXT_SPAN_RE = re.compile(
    r"(<(?:sys_lyr|harm|tempo|dir|reh|fb|part_name)>)\s*(.*?)\s*(?:</text_span>|(?=<(?:sys_lyr|harm|tempo|dir|reh|fb|part_name)>)|$)",
    re.S,
)
_SYS_LYR_SPAN_RE = re.compile(
    r"<sys_lyr>\s*(.*?)\s*(?:</text_span>|(?=<(?:sys_lyr|harm|tempo|dir|reh|fb|part_name)>)|$)",
    re.S,
)
_SCRIPT_CYRILLIC_RE = re.compile(r"[\u0400-\u052F\u2DE0-\u2DFF\uA640-\uA69F]")
_SCRIPT_GREEK_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
_SCRIPT_CJK_RE = re.compile(
    r"[\u3040-\u30FF\u31F0-\u31FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F\uFF66-\uFF9F]"
)
_SCRIPT_RTL_RE = re.compile(
    r"[\u0590-\u05FF\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFF]"
)

# VARIANCE.md v4 Multilingual European <sys_lyr> regexes (Italian, Latin, Polish)
_LYR_POLISH_RE = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]")
_LYR_ITALIAN_RE = re.compile(
    r"(?:[àèìòùÀÈÌÒÙ]|\b(?:amore|cuore|dolce|notte|cielo|sempre|senza|pietà|perché|così|donna|anima|gioia|cantare|stelle)\b)",
    re.IGNORECASE,
)
_LYR_LATIN_RE = re.compile(
    r"\b(?:kyrie|eleison|gloria|excelsis|credo|sanctus|benedictus|agnus|dei|requiem|aeternam|dona|nobis|pacem|alleluia|ave|maria|dominus|domine|christe|miserere|stabat|mater|laudate|magnificat)\b",
    re.IGNORECASE,
)

# VARIANCE.md v4 Structural & 14 Mandatory Notation Primitive Regexes (single-pass, zero extra I/O)
_V4_MREP_RE = re.compile(r"\bmrep-(?:1|2|4)\b")
_V4_NH_SLASH_RE = re.compile(r"\bnh-slash\b")
_V4_PERC_RE = re.compile(r"\b(?:clef-p-2|lines-[1234])\b")
_V4_CLEF_G2_RE = re.compile(r"\bclef-G-2\b")
_V4_PERC_HINT_RE = re.compile(r"\b(?:perc|percussion|drum|drums|drumkit|snare|timpani|cymbal|marimba|xylophone|battery)\b", re.IGNORECASE)
_V4_CLEF_T_RE = re.compile(r"\bclef-T-\d+\b")
_V4_FRET_RE = re.compile(r"\bfret-\d+\b")
_V4_STD_CLEF_RE = re.compile(r"\bclef-[GFC](?:-\d+)?\b")
_V4_NOTE_DUR_RE = re.compile(r"\b(?:breve|double-whole|whole|half|quarter|eighth|16th|32nd|64th)\b")
_V4_HOPO_RE = re.compile(r"\bhopo\b")
_V4_BEND_RE = re.compile(r"\bbend\b")
_V4_MULTIREST_RE = re.compile(r"(?:<multirest>\s+(?:multirest-)?(\d+)|\bmultirest-(\d+)\b)")
_V4_GRACE_RE = re.compile(r"\bgrace(?:-slash)?\b")
_V4_CUE_RE = re.compile(r"\bcue\b")
_V4_PEDAL_TOK_RE = re.compile(r"\b(?:pedal-sost-open|pedal-uc-open)\b")
_V4_DIR_SPAN_RE = re.compile(
    r"<dir>\s*(.*?)\s*(?:</text_span>|(?=<(?:sys_lyr|harm|tempo|dir|reh|fb|part_name)>)|$)",
    re.S,
)
_V4_PEDAL_DIR_RE = re.compile(r"(?:\bped\.?(?:\s|$)|una\s+corda|tre\s+corde)", re.IGNORECASE)
_V4_OTTAVA_EXT_RE = re.compile(r"\b(?:ottava-8vb|15ma-open|15mb-open)\b")
_V4_TUP_57911_RE = re.compile(r"\btup-open-(?:5|7|9|11):|\btup-open\s+(?:5|7|9|11)\s*:")
_V4_HARMONICS_RE = re.compile(r"\b(?:harmonics|nh-diamond)\b")
_V4_BREATH_RE = re.compile(r"\bbreath\b")
_V4_CAESURA_RE = re.compile(r"\bcaesura\b")
_V4_ORCH_DIR_RE = re.compile(r"\b(?:a2|a\s*2|div\.?|unis\.?)\b", re.IGNORECASE)
_V4_FRAME_RE = re.compile(r"<frame>")

# VARIANCE.md §0.4 Rare-Token & Structural Primitive Minimum Training-Share Floors ([P1] non-breaking)
RARE_TOKEN_FLOORS: Dict[str, float] = {
    "pedal_damper": 0.020,
    "multirest_ge2": 0.025,
    "staff_hidden_cutaway": 0.010,
    "clef_octave_ext": 0.003,
    "slash_notation": 0.015,
    "mrep": 0.015,
    "cue": 0.010,
    "tab": 0.015,
    "drumkit_2voice": 0.015,
    "orchestral_8plus": 0.050,
}
_RARE_PEDAL_DAMPER_RE = re.compile(r"\bpedal-(?:start|stop|change)\b")
_RARE_STAFF_HIDDEN_RE = re.compile(r"<staff-hidden>")
_RARE_CLEF_OCT_EXT_RE = re.compile(r"\b(?:clef-G-2-15ma|clef-F-4-8va)\b")
_RARE_SLASH_TOK_RE = re.compile(r"(?:<slash-start>|<slash-stop>|\bnh-slash\b)")
_RARE_TAB_TOK_RE = re.compile(r"\b(?:clef-T-\d+|fret-\d+|tuning-guitar-std|tuning-lute-ren)\b")
_RARE_VOICE2_RE = re.compile(r"\bvoice-2\b")
_RARE_DRUM_NH_RE = re.compile(r"\b(?:nh-x|nh-circle-x)\b")

# VARIANCE.md v6.5 Rare-Token / Symbol-Soup Coverage & Sim2Real Anchor Guard
SIM2REAL_RAW_ANCHOR_MIN = 0.35
V65_RARE_TOKEN_FAMILIES: Dict[str, re.Pattern[str]] = {
    "mrep": re.compile(r"\bmrep-[a-z0-9_-]+\b"),
    "harm": re.compile(r"<harm>"),
    "slash": re.compile(r"(?:<slash-start>|<slash-stop>|\bnh-slash\b)"),
    "pedal": re.compile(r"\bpedal-[a-z0-9_-]+\b"),
    "ottava_15ma": re.compile(
        r"(?:\b15ma\b|\b15mb\b|\bclef-[A-G]-\d-15ma\b|\bottava-15(?:ma|mb)\b)",
        re.IGNORECASE,
    ),
    "coda_segno": re.compile(
        r"(?:\bnav-(?:coda|segno|to-coda|ds-al-coda|ds-al-fine)\b|\bcoda\b|\bsegno\b)",
        re.IGNORECASE,
    ),
}
_SIM2REAL_REFINED_RE = re.compile(
    r"(?:sim2real[_-]?refined|hw[_-]?sim[_-]?refined|epe[_-]?ink[_-]?refiner|epe[_-]?refiner)",
    re.IGNORECASE,
)
_SYMBOL_SOUP_RE = re.compile(r"symbol[_-]?soup", re.IGNORECASE)

# G7 corpus-level [P0-Manifest CI] thresholds (VARIANCE.md v6.3)
PHYS_V7_POLARITY_INV_MAX = 0.04
PHYS_V7_CLEAN_ANCHOR_MIN = 0.35

# G9 Cross-Renderer Anti-Fingerprinting & G6 FFT HF/MF IQR thresholds (VARIANCE.md v6.3)
G9_PRINTED_GEN_AUC_P0 = 0.75
G9_PRINTED_GEN_AUC_P1 = 0.65
G9_HW_SIM_VS_REAL_AUC_P0 = 0.82
G9_HW_SIM_VS_REAL_AUC_P1 = 0.72
G9_NEG_CONTROL_AUC_P0 = 0.60
G9_LAYER_MASK_AUC_P0 = 0.60
G9_PATCH16_AUC_P0 = 0.80
G9_PATCH16_AUC_P1 = 0.72
G9_NMI_VISUAL_18D_P0 = 0.15
G9_NMI_GEN_LABELS_P0 = 0.10
G6_FFT_HF_MF_IQR_MIN = 0.15

# Corpus-ratio P0 codes evaluated on COMBINED_ALL_MANIFESTS in multi-manifest --strict mode
CORPUS_RATIO_P0_CODES = frozenset({
    "pseudo_share_cap",
    "neg_control_hard_cap",
    "neg_control_band",
    "harm_page_rate",
    "synth_hw_era_unknown_cap",
    "synth_hw_era_20c_21c_band",
    "global_p_eff_band",
    "composer_cap_exceeded",
    "work_cap_exceeded",
    "micro_v6_phys_polarity_cap_exceeded",
    "micro_v6_phys_clean_anchor_floor",
})

# EvalBlocklist explicit tokens (§6.1 — suite31_hw 45p + NorthStar v0.2 + gate20 + mozart-k458)
EXPLICIT_EVAL_SUBSTRINGS: Tuple[str, ...] = (
    "mozart-k458", "k458", "k.458", "k_458", "k155", "k.155", "k_155",
    "k464", "k.464", "k_464", "k387", "k.387", "k_387", "k421", "k.421", "k_421",
    "dichterliebe", "lindenbaum", "grosse-fuge", "grosse_fuge", "op133", "op.133",
    "op18n1", "op.18_no.1", "op18_no1", "op135", "op.135",
    "op74n1", "op.74_no.1", "op41n1", "op.41_no.1",
    "bwv66.6", "bwv_66.6", "bwv066", "mazurka06-2", "op6_no2", "op.6_no.2",
    "foster-leadsheet", "beach-prayer", "aloha-oe", "airds-air", "maple-leaf",
    "schoenberg-op19", "clara-polonaise", "clara-op17", "cpebach-h186",
    "verdi-la-donna", "la_donna_e_mobile", "handel-lascia", "lascia_ch_io_pianga",
    "palestrina-agnus", "luca-gloria", "weber-concertino",
    "ryans-jig", "ryans-hornpipe", "oneills-tune", "essen-altdeu", "essen-ballad",
    "fiddle-strathspey", "repeats-melody",
    "d810", "d.810", "death_and_the_maiden", "tod_und_das_madchen",
    "morgengruss", "herbstlied", "das_blumchen_wunderhold", "blumchen_wunderhold",
    "botschaft", "im_herbste", "vetement_du_blesse", "berceuse_heroique",
    "la_plus_que_lente", "lindaraja",
    "065-1-bh-004-violoncello",
)

YEAR_RANGE_RE = re.compile(r"\b(1[5-9]\d{2}|20[0-2]\d)c?\s*[-–—]\s*(1[5-9]\d{2}|20[0-2]\d)c?\b")
SINGLE_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20[0-2]\d)\b")
STRIP_CANVAS_RE = re.compile(r"(?:_c\d+|_p\d+|_page_\d+|_s\d+|_clean|_photo)$", re.IGNORECASE)

# Curated composer -> era_bucket mapping (lowercase last name or full key)
COMPOSER_ERA_MAP: Dict[str, str] = {
    # <= 18c (Baroque & Classical, death <= 1805 or primary activity 17c-18c)
    "bach": "<=18c",
    "handel": "<=18c",
    "händel": "<=18c",
    "vivaldi": "<=18c",
    "telemann": "<=18c",
    "corelli": "<=18c",
    "scarlatti": "<=18c",
    "pergolesi": "<=18c",
    "sammartini": "<=18c",
    "haydn": "<=18c",
    "mozart": "<=18c",
    "gluck": "<=18c",
    "boccherini": "<=18c",
    "saint-georges": "<=18c",
    "purcell": "<=18c",
    "rameau": "<=18c",
    "couperin": "<=18c",
    "albinoni": "<=18c",
    "tartini": "<=18c",
    "salieri": "<=18c",
    "stamitz": "<=18c",
    "myslivecek": "<=18c",
    "mysliveček": "<=18c",
    "hasse": "<=18c",
    "graun": "<=18c",
    "zelenka": "<=18c",
    "buxtehude": "<=18c",
    "pachelbel": "<=18c",
    "monteverdi": "<=18c",
    "lully": "<=18c",
    "quantz": "<=18c",
    "dittersdorf": "<=18c",
    "vanhal": "<=18c",
    "pleyel": "<=18c",
    "paisiello": "<=18c",
    "cimarosa": "<=18c",
    "cherubini": "<=18c",
    "clementi": "<=18c",
    "galuppi": "<=18c",
    "jommelli": "<=18c",
    "porpora": "<=18c",
    "caldera": "<=18c",
    "caldara": "<=18c",
    "fux": "<=18c",
    "heinichen": "<=18c",
    "fasch": "<=18c",
    "pisendel": "<=18c",
    "benda": "<=18c",
    "albrechtsberger": "<=18c",
    "naumann": "<=18c",
    "schuster": "<=18c",
    "kraus": "<=18c",
    "viotti": "<=18c",
    "cambini": "<=18c",
    "gossec": "<=18c",
    "gretry": "<=18c",
    "grétry": "<=18c",
    # 19c (Late Classical / Romantic)
    "beethoven": "19c",
    "schubert": "19c",
    "schumann": "19c",
    "mendelssohn": "19c",
    "chopin": "19c",
    "liszt": "19c",
    "brahms": "19c",
    "wagner": "19c",
    "verdi": "19c",
    "berlioz": "19c",
    "rossini": "19c",
    "bellini": "19c",
    "donizetti": "19c",
    "paganini": "19c",
    "weber": "19c",
    "bruckner": "19c",
    "dvorak": "19c",
    "dvořák": "19c",
    "tchaikovsky": "19c",
    "tschaikowsky": "19c",
    "mussorgsky": "19c",
    "rimsky-korsakov": "19c",
    "borodin": "19c",
    "grieg": "19c",
    "franck": "19c",
    "bizet": "19c",
    "saint-saens": "19c",
    "saint-saëns": "19c",
    "faure": "19c",
    "fauré": "19c",
    "offenbach": "19c",
    "strauss": "19c",
    "czerny": "19c",
    "hummel": "19c",
    "moscheles": "19c",
    "field": "19c",
    "alkan": "19c",
    "smetana": "19c",
    "wolf": "19c",
    "puccini": "19c",
    "meyerbeer": "19c",
    "gounod": "19c",
    "massenet": "19c",
    "delibes": "19c",
    "chabrier": "19c",
    "lalo": "19c",
    "rubinstein": "19c",
    "balakirev": "19c",
    "spohr": "19c",
    "hensel": "19c",
    "heller": "19c",
    "kalkbrenner": "19c",
    "lortzing": "19c",
    "marschner": "19c",
    "nicolai": "19c",
    "reinecke": "19c",
    "rheinberger": "19c",
    "wieniawski": "19c",
    "sarasate": "19c",
    "moniuszko": "19c",
    "karlowicz": "19c",
    "paderewski": "19c",
    "glazunov": "19c",
    "chausson": "19c",
    "dukas": "19c",
    "humperdinck": "19c",
    "gottchalk": "19c",
    "gottschalk": "19c",
    "macdowell": "19c",
    "sousa": "19c",
    # 20c_21c (Early 20c PD & Contemporary)
    "mahler": "20c_21c",
    "debussy": "20c_21c",
    "ravel": "20c_21c",
    "bartok": "20c_21c",
    "bartók": "20c_21c",
    "rachmaninoff": "20c_21c",
    "rachmaninov": "20c_21c",
    "scriabin": "20c_21c",
    "stravinsky": "20c_21c",
    "schoenberg": "20c_21c",
    "schönberg": "20c_21c",
    "webern": "20c_21c",
    "berg": "20c_21c",
    "elgar": "20c_21c",
    "holst": "20c_21c",
    "vaughan williams": "20c_21c",
    "sibelius": "20c_21c",
    "nielsen": "20c_21c",
    "janacek": "20c_21c",
    "janáček": "20c_21c",
    "prokofiev": "20c_21c",
    "shostakovich": "20c_21c",
    "gershwin": "20c_21c",
    "joplin": "20c_21c",
    "ives": "20c_21c",
    "copland": "20c_21c",
    "satie": "20c_21c",
    "poulenc": "20c_21c",
    "milhaud": "20c_21c",
    "hindemith": "20c_21c",
    "reger": "20c_21c",
    "busoni": "20c_21c",
    "respighi": "20c_21c",
    "falla": "20c_21c",
    "granados": "20c_21c",
    "albeniz": "20c_21c",
    "albéniz": "20c_21c",
    "szymanowski": "20c_21c",
    "kodaly": "20c_21c",
    "kodály": "20c_21c",
    "enescu": "20c_21c",
    "villa-lobos": "20c_21c",
    "bridge": "20c_21c",
    "bax": "20c_21c",
    "warlock": "20c_21c",
    "delius": "20c_21c",
    "zemlinsky": "20c_21c",
    "korngold": "20c_21c",
    "kreisler": "20c_21c",
    "tobias": "20c_21c",
    "saar": "20c_21c",
    "kreek": "20c_21c",
    "eller": "20c_21c",
    "tubin": "20c_21c",
    "kapp": "20c_21c",
    "härma": "20c_21c",
    "harma": "20c_21c",
    "lüdig": "20c_21c",
    "ludig": "20c_21c",
    "läte": "20c_21c",
    "late": "20c_21c",
    "ponce": "20c_21c",
    "revueltas": "20c_21c",
    "chavez": "20c_21c",
    "chávez": "20c_21c",
    "castro": "20c_21c",
}

_COMPOSER_ERA_LONG_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(COMPOSER_ERA_MAP, key=len, reverse=True) if len(k) >= 5) + r")\b",
    re.IGNORECASE,
)


def _compile_eval_blocklist_re(extra_tokens: Iterable[str] = ()) -> re.Pattern[str]:
    norm_toks: Set[str] = set()
    for t in list(EXPLICIT_EVAL_SUBSTRINGS) + list(extra_tokens):
        s = re.sub(r"[^a-z0-9]+", "-", str(t).strip().lower()).strip("-")
        if len(s) >= 4:
            norm_toks.add(s)
    # Match bounded by `-` on normalized string `-...-`
    parts = [re.escape(t) for t in sorted(norm_toks, key=len, reverse=True)]
    return re.compile(r"-(?:" + "|".join(parts) + r")-")


_DEFAULT_EVAL_BLOCKLIST_RE = _compile_eval_blocklist_re()

DEFAULT_VAULT60_BLOCKLIST = Path(__file__).resolve().parent / "vault60_blocklist.json"


def _hamming64_hex(a: str, b: str) -> int:
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except Exception:
        return 64


def load_vault60_blocklist(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load sealed NorthStar-Vault-60 blocklist (SHA-256 + pHash + IDs + composer+title)."""
    p = path if path is not None else DEFAULT_VAULT60_BLOCKLIST
    empty: Dict[str, Any] = {
        "path": str(p),
        "loaded": False,
        "token_re": None,
        "composer_titles": set(),
        "sha256s": set(),
        "phashes": [],
    }
    if not p or not p.is_file():
        return empty
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return empty

    norm_toks: Set[str] = set()
    for field in ("page_ids", "work_ids", "manuscript_ids", "image_stems"):
        for raw in data.get(field, []):
            s = re.sub(r"[^a-z0-9]+", "-", str(raw or "").strip().lower()).strip("-")
            if len(s) >= 4:
                norm_toks.add(s)
    composer_titles = {
        re.sub(r"[^a-z0-9]+", "-", str(ct or "").strip().lower()).strip("-")
        for ct in data.get("composer_titles", [])
        if len(str(ct or "").strip()) >= 6
    }
    sha256s: Set[str] = set()
    for field in ("image_sha256s", "source_sha256s", "gt_sha256s"):
        for h in data.get(field, []):
            hs = str(h or "").strip().lower()
            if len(hs) == 64:
                sha256s.add(hs)
    phashes = [
        str(h).strip().lower()
        for h in data.get("image_phashes", [])
        if len(str(h or "").strip()) == 16
    ]
    token_re = None
    if norm_toks:
        parts = [re.escape(t) for t in sorted(norm_toks, key=len, reverse=True)]
        token_re = re.compile(r"-(?:" + "|".join(parts) + r")-")

    return {
        "path": str(p),
        "loaded": True,
        "token_re": token_re,
        "composer_titles": composer_titles,
        "sha256s": sha256s,
        "phashes": phashes,
    }


_DEFAULT_VAULT60_BLOCKLIST = load_vault60_blocklist()


def check_vault60_blocklist(
    row: Dict[str, Any],
    vault_bl: Optional[Dict[str, Any]] = None,
    phash_max_hamming: int = 4,
) -> Optional[str]:
    """Return matched Vault-60 reason if row leaks any sealed NorthStar-Vault-60 work/image/hash."""
    vbl = vault_bl if vault_bl is not None else _DEFAULT_VAULT60_BLOCKLIST
    if not vbl or not vbl.get("loaded"):
        return None

    # 1. Exact SHA-256 checks
    sha_set: Set[str] = vbl.get("sha256s", set())
    if sha_set:
        cand_shas = [
            row.get("sha256"),
            row.get("image_sha256"),
            row.get("source_sha256"),
        ]
        xref = row.get("xml_ref")
        if isinstance(xref, dict):
            cand_shas.append(xref.get("sha256"))
        for s in cand_shas:
            hs = str(s or "").strip().lower()
            if len(hs) == 64 and hs in sha_set:
                return f"vault60_sha256:{hs[:12]}"

    # 2. Perceptual hash (64-bit dHash/pHash) check
    v_phashes: List[str] = vbl.get("phashes", [])
    if v_phashes:
        for pk in ("phash", "dhash", "image_phash"):
            pv = str(row.get(pk) or "").strip().lower()
            if len(pv) == 16:
                for vh in v_phashes:
                    if _hamming64_hex(pv, vh) <= phash_max_hamming:
                        return f"vault60_phash:{vh}"

    # 3. Normalized composer+title check
    ct_set: Set[str] = vbl.get("composer_titles", set())
    if ct_set:
        c = re.sub(r"[^a-z0-9]+", "-", str(row.get("composer") or "").strip().lower()).strip("-")
        t = re.sub(r"[^a-z0-9]+", "-", str(row.get("title") or "").strip().lower()).strip("-")
        ct_key = f"{c}--{t}" if (c and t) else (t or c)
        ct_norm = re.sub(r"[^a-z0-9]+", "-", ct_key).strip("-")
        if len(ct_norm) >= 6 and ct_norm in ct_set:
            return f"vault60_composer_title:{ct_norm[:40]}"

    # 4. ID / path / stem token regex
    token_re: Optional[re.Pattern[str]] = vbl.get("token_re")
    if token_re is not None:
        fields = [
            row.get(k)
            for k in (
                "image",
                "image_path",
                "source_image",
                "source_image_orig",
                "orig_image_path",
                "source_id",
                "work_id",
                "manuscript_id",
                "rism_id",
                "archive_work_id",
                "slug",
                "page_id",
                "matched_digital_score_path",
                "work_source_path",
                "source_score",
            )
        ]
        strips = row.get("constituent_strips")
        if isinstance(strips, list):
            for st in strips:
                if isinstance(st, dict):
                    fields.append(st.get("source_page"))
                    fields.append(st.get("strip_id"))
        blob = " ".join(str(f) for f in fields if f)
        if blob:
            norm = "-" + re.sub(r"[^a-z0-9]+", "-", blob.lower()).strip("-") + "-"
            m = token_re.search(norm)
            if m:
                return f"vault60_id:{m.group(0).strip('-')}"

    return None


def load_eval_blocklist_tokens(
    suite31_path: Optional[Path] = None,
    northstar_path: Optional[Path] = None,
    gate20_path: Optional[Path] = None,
) -> Set[str]:
    """Load additional eval slug/work_id tokens from eval manifests if present."""
    tokens: Set[str] = set()
    if suite31_path and suite31_path.is_file():
        try:
            obj = json.loads(suite31_path.read_text(encoding="utf-8"))
            pieces = obj if isinstance(obj, list) else obj.get("pieces", [])
            for p in pieces:
                slug = str(p.get("slug", "")).strip().lower()
                if len(slug) >= 4:
                    tokens.add(slug)
                    if slug.startswith("hw-") and len(slug) >= 7:
                        tokens.add(slug[3:])
        except Exception:
            pass
    if northstar_path and northstar_path.is_file():
        try:
            dns = json.loads(northstar_path.read_text(encoding="utf-8"))
            pages = dns if isinstance(dns, list) else dns.get("pages", [])
            for pg in pages:
                if pg.get("is_negative_control"):
                    continue
                for k in ("page_id", "work_id", "paired_anchor_id"):
                    val = str(pg.get(k) or "").strip().lower()
                    if len(val) >= 5:
                        tokens.add(val)
                        stripped = re.sub(r"^(?:cdr|rwp|als|hwm|work|anchor)-", "", val)
                        if len(stripped) >= 5:
                            tokens.add(stripped)
        except Exception:
            pass
    if gate20_path and gate20_path.is_file():
        try:
            g20 = json.loads(gate20_path.read_text(encoding="utf-8"))
            vals = g20 if isinstance(g20, list) else [x for v in g20.values() if isinstance(v, list) for x in v]
            for item in vals:
                s = str(item).strip().lower()
                if len(s) >= 4:
                    tokens.add(s)
        except Exception:
            pass
    return tokens


# ---------------------------------------------------------------------------
# Normalization & Inference Helpers
# ---------------------------------------------------------------------------

def _is_garbage_composer(val: str) -> bool:
    s = val.strip().lower()
    if not s:
        return True
    if s.startswith("http://") or s.startswith("https://"):
        return True
    if s in {
        "unknown",
        "anonymous",
        "anonymus",
        "anonyme",
        "anonimo",
        "anon",
        "anon.",
        "various",
        "n/a",
        "none",
        "null",
    }:
        return True
    if re.match(r"^\d+\s+", s):
        return True
    return False


def _clean_composer_name(raw: str) -> str:
    s = raw.strip()
    s = re.sub(r"\([^)]*\)", "", s).strip()
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip(" ,;-")
    if "," in s:
        last = s.split(",", 1)[0].strip()
    else:
        parts = s.split()
        last = parts[-1] if parts else s
    return last.lower()


def extract_composer(row: Dict[str, Any]) -> Tuple[str, str]:
    """Return (normalized_composer_key, raw_composer_text) or ('unknown', '')."""
    raw_candidates: List[str] = []
    for k in ("composer", "query_composer"):
        v = row.get(k)
        if isinstance(v, str) and not _is_garbage_composer(v):
            raw_candidates.append(v.strip())

    for k in ("matched_digital_score_path", "work_source_path", "source_score"):
        p = row.get(k)
        if isinstance(p, str) and p:
            parts = re.split(r"[/\\]", p)
            for idx, part in enumerate(parts):
                if part.lower() in {"scores", "lieder", "quartets", "sq"} and idx + 1 < len(parts):
                    cand = parts[idx + 1]
                    if cand and not _is_garbage_composer(cand):
                        raw_candidates.append(cand)
                        break

    if not raw_candidates and isinstance(row.get("constituent_strips"), list):
        for st in row["constituent_strips"]:
            if isinstance(st, dict):
                sp = str(st.get("source_page", "")).lower()
                m = _COMPOSER_ERA_LONG_RE.search(sp)
                if m:
                    c = m.group(1).lower()
                    return c, c

    if raw_candidates:
        raw = raw_candidates[0]
        norm = _clean_composer_name(raw)
        if norm and not _is_garbage_composer(norm):
            return norm, raw
    return "unknown", ""


def _get_field(row: Dict[str, Any], *keys: str) -> Any:
    """Look up keys at top-level of `row`, falling back to nested `row['provenance']`."""
    for k in keys:
        v = row.get(k)
        if v is not None:
            return v
    prov = row.get("provenance")
    if isinstance(prov, dict):
        for k in keys:
            v = prov.get(k)
            if v is not None:
                return v
    return None


def resolve_bekern_entry(
    entry: Any,
    cache: Optional[Dict[str, Optional[str]]] = None,
    max_bytes: int = 512 * 1024,
) -> Optional[str]:
    """Resolve a `bekerns` entry: inline bekern text, or read `.txt`/`.bekern` file on disk.

    Returns None when `entry` is not a str or is a `.txt`/`.bekern` path not present on disk.
    """
    if not isinstance(entry, str):
        return None
    s = entry.strip()
    if not s:
        return ""
    if _BEKERN_PATH_RE.match(s):
        if cache is not None and s in cache:
            return cache[s]
        val: Optional[str] = None
        if os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    raw = fh.read(max_bytes)
                val = raw.decode("utf-8", errors="replace").strip()
            except Exception:
                val = None
        if cache is not None and len(cache) < 50000:
            cache[s] = val
        return val
    return s


def normalize_license(lic: str) -> str:
    """Normalize equivalent permissive license spellings (CC0-1.0 == CC0 1.0, PDM-1.0 == PDM 1.0, CC-BY-4.0 == CC-BY 4.0)."""
    s = re.sub(r"\s+", " ", (lic or "").strip())
    if not s or BLOCKED_LICENSE_RE.search(s):
        return s
    s = re.sub(r"^(?:cc0|cc[\s\-]*zero)(?:[\s\-]*1\.0)?(?=$|\s|\()", "CC0 1.0", s, flags=re.IGNORECASE)
    s = re.sub(r"^pdm(?:[\s\-]*1\.0)?(?=$|\s|\()", "PDM 1.0", s, flags=re.IGNORECASE)
    s = re.sub(r"^cc[\s\-]*by(?:[\s\-]*4\.0)?(?=$|\s|\()", "CC-BY 4.0", s, flags=re.IGNORECASE)
    s = re.sub(r"^apache[\s\-]*2\.0(?=$|\s|\()", "Apache 2.0", s, flags=re.IGNORECASE)
    return s


def extract_work_id(row: Dict[str, Any]) -> str:
    """Return a canonical work-level identifier for per-work concentration checks."""
    for k in ("archive_work_id", "work_id", "digital_work_id", "rism_id", "catalog_id", "slub_id"):
        v = row.get(k)
        if v is not None and str(v).strip():
            return f"{k}:{str(v).strip()}"
    xml_ref = row.get("xml_ref")
    if isinstance(xml_ref, dict) and xml_ref.get("sha256"):
        return f"xml:{str(xml_ref['sha256']).strip()}"
    if row.get("group"):
        return f"group:{str(row['group']).strip()}"
    if row.get("slug"):
        base = STRIP_CANVAS_RE.sub("", str(row["slug"]).strip())
        return f"slug:{base}"
    img = get_image_path(row)
    if img:
        stem = Path(img).stem
        base = STRIP_CANVAS_RE.sub("", stem)
        return f"img:{base}"
    return "unknown_work"


def get_image_path(row: Dict[str, Any]) -> str:
    for k in ("image", "image_path", "manuscript_page_path", "path"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def infer_domain(row: Dict[str, Any]) -> str:
    """Infer canonical VARIANCE.md v3 domain."""
    raw = row.get("domain")
    if isinstance(raw, str) and raw.strip():
        s = raw.strip().lower().replace("-", "_")
        if s in CANONICAL_DOMAINS:
            return s
        if s in {"synth_hw", "hw_synth", "hw_score_sim", "sim2real_refined", "hw_sim_refined", "hw_sim_sim2real"}:
            return "hw_sim"
        if s in {"real_hw_archival", "gold", "real_hw"}:
            return "real_hw_gold"
        if s in {"pseudo", "noisy_student", "pseudo_hw"}:
            return "real_hw_pseudo"
        if s in {"stitched", "stitched_hw"}:
            return "real_hw_stitched"
        if s in {"negative_control", "nc", "neg"}:
            return "neg_control"
        if s in {"printed_live", "live_printed", "render"}:
            return "printed"
        if s in {"preengraved", "external_printed", "metal_plate"}:
            return "pre_engraved"

    if row.get("is_negative_control"):
        return "neg_control"

    blob = " ".join(
        str(row.get(k, "") or "")
        for k in ("generator", "source", "archive", "digital_corpus", "image", "image_path", "source_id")
    ).lower()

    if "neg_control" in blob or "negative_control" in blob:
        return "neg_control"
    if isinstance(row.get("constituent_strips"), list) and row["constituent_strips"]:
        return "real_hw_stitched"
    if "stitched" in blob:
        return "real_hw_stitched"
    if "pseudo" in blob or "min_mtp_acc" in row or "mtp_acc" in row:
        return "real_hw_pseudo"
    if "hw_sim" in blob or "hw-sim" in blob or "hw-score-sim" in blob or "synth_hw" in blob:
        return "hw_sim"
    if "pre_engraved" in blob or _PRE_ENGRAVED_ENGRAVER_RE.search(blob):
        return "pre_engraved"
    if _LIVE_RENDERER_RE.search(blob):
        return "printed"
    if any(k in row for k in ("archive", "rism_id", "slub_id", "manuscript_license", "manuscript_page_path")):
        return "real_hw_gold"
    return "real_hw_gold"


def _year_to_era(year: int) -> str:
    if year <= 1805:
        return "<=18c"
    if year <= 1905:
        return "19c"
    return "20c_21c"


def infer_era(row: Dict[str, Any], composer_key: str, composer_raw: str) -> str:
    """Return one of '<=18c', '19c', '20c_21c', 'unknown'."""
    for k in ("era_bucket", "era"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            s = v.strip().lower()
            if s in {"<=18c", "18c", "17c", "16c", "baroque", "classical"}:
                return "<=18c"
            if s in {"19c", "romantic"}:
                return "19c"
            if s in {
                "20c_21c",
                "20c",
                "21c",
                "modern",
                "modern_20c_21c",
                "contemporary",
                "early_20c_1900_1959",
                "contemporary_1960_2026",
            }:
                return "20c_21c"
            if s == "unknown":
                return "unknown"

    text_for_dates = " ".join(
        str(row.get(k, "") or "")
        for k in ("composer", "license_evidence", "date", "year", "title")
    )
    m_range = YEAR_RANGE_RE.search(text_for_dates)
    if m_range:
        birth, death = int(m_range.group(1)), int(m_range.group(2))
        if 1500 <= birth <= death <= 2026:
            return _year_to_era(death)

    if composer_key in COMPOSER_ERA_MAP:
        return COMPOSER_ERA_MAP[composer_key]
    low_raw = (composer_raw + " " + str(row.get("title", ""))).lower()
    m_comp = _COMPOSER_ERA_LONG_RE.search(low_raw)
    if m_comp:
        return COMPOSER_ERA_MAP[m_comp.group(1).lower()]

    for k in ("license_evidence", "date", "year"):
        v = str(row.get(k, "") or "")
        m_yr = SINGLE_YEAR_RE.search(v)
        if m_yr:
            return _year_to_era(int(m_yr.group(1)))

    archive_low = str(row.get("archive", "") or "").lower()
    if any(tok in archive_low for tok in ("estonian", "etmm", "gaylord", "contemporary", "20c", "21c")):
        return "20c_21c"

    return "unknown"


def infer_instrumentation_tier(row: Dict[str, Any]) -> str:
    """Return one of 'T4', 'T5', 'T3', 'T1', 'other_multistaff', 'single_or_unknown'."""
    for k in ("tier", "instrumentation_tier", "priority_tier"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            up = v.strip().upper()
            if up.startswith("T4"):
                return "T4"
            if up.startswith("T5"):
                return "T5"
            if up.startswith("T3"):
                return "T3"
            if up.startswith("T1"):
                return "T1"
            if up in {"OTHER_MULTISTAFF", "MULTISTAFF"}:
                return "other_multistaff"
            if up in {"SINGLE_OR_UNKNOWN", "SINGLE"}:
                return "single_or_unknown"

    corpus = str(row.get("digital_corpus", "") or "").lower()
    if "openscore_sq" in corpus or "quartet" in corpus:
        return "T4"
    if "openscore_lieder" in corpus or "lieder" in corpus:
        return "T5"

    title_blob = " ".join(
        str(row.get(k, "") or "")
        for k in ("title", "work_source_path", "matched_digital_score_path")
    ).lower()

    if any(w in title_blob for w in ("quartet", "quartett", "quatuor", "satb", "string_quartet")):
        return "T4"
    if any(
        w in title_blob
        for w in (
            "lied",
            "song",
            "vocal",
            "voice",
            "cantata",
            "mass",
            "messe",
            "missa",
            "opera",
            "singspiel",
            "requiem",
            "choir",
            "choral",
            "chorus",
            "symphon",
            "sinfonia",
            "orchestr",
            "concerto",
            "oratorio",
            "band",
        )
    ):
        return "T5"
    if any(w in title_blob for w in ("piano", "klavier", "clavier", "harpsichord", "cembalo", "organ", "orgel", "keyboard")):
        return "T3"

    n_staves = None
    for k in ("work_n_staves", "n_staves", "n_staves_est", "ms_n_staves"):
        v = row.get(k)
        if isinstance(v, (int, float)) and v > 0:
            n_staves = int(v)
            break

    if n_staves is not None:
        if n_staves == 1:
            return "T1"
        if n_staves == 4:
            return "T4"
        if n_staves == 3 or n_staves >= 5:
            return "T5"
        if n_staves == 2:
            return "T3"
    return "single_or_unknown"


def infer_style_bucket(row: Dict[str, Any], era: str) -> str:
    for k in ("style_bucket", "style"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip().lower()

    blob = " ".join(
        str(row.get(k, "") or "")
        for k in ("title", "archive", "digital_corpus", "source", "work_source_path")
    ).lower()

    if any(w in blob for w in ("jazz", "swing", "ragtime", "blues", "lead sheet", "real book", "big band")):
        return "jazz_lead_sheet"
    if any(w in blob for w in ("folk", "hymn", "choral", "mass", "messe", "missa", "requiem", "psalm", "liturg", "sacred", "traditional")):
        return "folk_hymnal_liturgical"
    if any(w in blob for w in ("band", "march", "wind ensemble", "symphon", "sinfonia", "orchestr", "overture", "ouvert")):
        return "band_orchestral"
    if era == "20c_21c":
        return "contemporary_20c_21c"
    if era == "19c":
        return "romantic"
    if era == "<=18c":
        return "baroque_classical"
    return "unknown"


def normalize_purpose(val: str) -> str:
    """Normalize known purpose aliases (VarAudit-07)."""
    s = (val or "").strip().lower()
    return PURPOSE_ALIASES.get(s, s)


def infer_purpose_bucket(row: Dict[str, Any], tier: str) -> str:
    for k in ("purpose_bucket", "purpose"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return normalize_purpose(v)

    blob = " ".join(
        str(row.get(k, "") or "")
        for k in ("title", "archive", "digital_corpus", "work_source_path")
    ).lower()

    if any(w in blob for w in ("lead sheet", "fake book", "chord chart")):
        return "lead_sheet"
    if any(w in blob for w in ("etude", "étude", "exercise", "method", "school", "study", "studies", "solfeg")):
        return "pedagogical"
    if any(w in blob for w in ("sketch", "draft", "skizze", "autograph")):
        return "composer_draft"
    if any(w in blob for w in ("part", "stimme", "parte", "violino i", "violino ii", "basso")):
        return "performance_part"
    if tier == "T4":
        return "chamber_quartet"
    if tier == "T3":
        return "solo_piano"
    if tier == "T5":
        if any(w in blob for w in ("symphon", "sinfonia", "orchestr", "band", "overture", "opera", "singspiel")):
            return "conductor_full_score"
        return "vocal_pvg_choral"
    return "unknown"


def infer_orientation(row: Dict[str, Any], read_image_dims: bool = False) -> str:
    for k in ("orientation", "aspect_orientation"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            s = v.strip().lower()
            if s in {"portrait", "landscape", "square"}:
                return s

    w = row.get("width")
    h = row.get("height")
    if (not isinstance(w, (int, float)) or not isinstance(h, (int, float))) and read_image_dims and Image is not None:
        p = get_image_path(row)
        if p and os.path.exists(p):
            try:
                with Image.open(p) as im:
                    w, h = im.size
            except Exception:
                w, h = None, None

    if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
        if w > h * 1.02:
            return "landscape"
        if h > w * 1.02:
            return "portrait"
        return "square"
    return "unknown"


def infer_photo_or_clean(row: Dict[str, Any]) -> str:
    for k in ("capture", "photo_or_clean", "variation"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            s = v.strip().lower()
            if "photo" in s:
                return "photo"
            if "clean" in s or "scan" in s:
                return "clean"

    img = get_image_path(row)
    if img:
        if PHOTO_PATH_RE.search(img):
            return "photo"
        return "clean"
    return "unknown"


# ---------------------------------------------------------------------------
# Axis-Specific Validators (v3 P0)
# ---------------------------------------------------------------------------

def validate_harm_span(text: str) -> Optional[str]:
    """Validate a single `<harm>` text span against §1.4 negative regexes."""
    raw = (text or "").strip()
    if not raw:
        return "harm_empty"
    chords = [t for t in raw.split() if not _ANCHOR_TOK_RE.match(t)]
    if not chords:
        return "harm_empty"
    for s in chords:
        if s in {"N.C.", "NC"}:
            continue
        if not HARM_VALID_ROOT_RE.match(s):
            return f"harm_rootless:{s[:40]}"
        if HARM_DOUBLE_ROOT_RE.match(s):
            return f"harm_double_root:{s[:40]}"
        if HARM_LEAKED_ENUM_RE.search(s):
            return f"harm_leaked_enum:{s[:40]}"
    return None


def extract_harm_spans(
    row: Dict[str, Any],
    bekern_cache: Optional[Dict[str, Optional[str]]] = None,
) -> List[str]:
    spans: List[str] = []
    if isinstance(row.get("harm_spans"), list):
        for s in row["harm_spans"]:
            if isinstance(s, str):
                spans.append(s)
    bekerns = row.get("bekerns")
    if isinstance(bekerns, list):
        for sys_entry in bekerns:
            sys_txt = resolve_bekern_entry(sys_entry, cache=bekern_cache)
            if isinstance(sys_txt, str) and "<harm>" in sys_txt:
                for m in _HARM_TAG_SPAN_RE.finditer(sys_txt):
                    spans.append(m.group(1))
    return spans


def is_nfc_normalized(text: str) -> bool:
    """Return True iff `text` is Unicode NFC-normalized (fast ASCII short-circuit)."""
    if not text or text.isascii():
        return True
    return unicodedata.is_normalized("NFC", text)


def find_non_nfc_text_spans(sys_txt: str) -> List[Tuple[str, str]]:
    """Return list of `(tag, snippet)` for any Layer-3 text span in `sys_txt` that is not NFC."""
    if not sys_txt or sys_txt.isascii():
        return []
    bad: List[Tuple[str, str]] = []
    for m in _L3_TEXT_SPAN_RE.finditer(sys_txt):
        tag = m.group(1)
        span_body = m.group(2)
        if not is_nfc_normalized(span_body):
            bad.append((tag, span_body[:40]))
    return bad


def detect_nonlatin_scripts(text: str) -> Set[str]:
    """Detect presence of Cyrillic, Greek, CJK, and RTL (Hebrew/Arabic) scripts in `text`."""
    if not text or text.isascii():
        return set()
    found: Set[str] = set()
    if _SCRIPT_CYRILLIC_RE.search(text):
        found.add("cyrillic")
    if _SCRIPT_GREEK_RE.search(text):
        found.add("greek")
    if _SCRIPT_CJK_RE.search(text):
        found.add("cjk")
    if _SCRIPT_RTL_RE.search(text):
        found.add("rtl")
    return found


def detect_multilingual_lyr_tags(text: str) -> Set[str]:
    """Detect non-Latin scripts + European vocal languages (Italian, Latin, Polish, Cyrillic, etc.) in `<sys_lyr>`."""
    if not text:
        return set()
    found: Set[str] = set(detect_nonlatin_scripts(text))
    if _LYR_POLISH_RE.search(text):
        found.add("polish")
    if _LYR_ITALIAN_RE.search(text):
        found.add("italian")
    if _LYR_LATIN_RE.search(text):
        found.add("latin")
    return found


def staves_to_band(max_staves: Optional[int], is_nc: bool = False) -> str:
    """Map exact max_staves to canonical VARIANCE.md v4 staff_band."""
    if is_nc or max_staves == 0:
        return "0_nc"
    if max_staves is None or max_staves < 0:
        return "unknown"
    if max_staves == 1:
        return "1"
    if max_staves == 2:
        return "2"
    if max_staves == 3:
        return "3"
    if max_staves == 4:
        return "4"
    if max_staves <= 7:
        return "5-7"
    if max_staves <= 11:
        return "8-11"
    if max_staves <= 15:
        return "12-15"
    if max_staves <= 19:
        return "16-19"
    if max_staves <= 24:
        return "20-24"
    return "25+"


def domain_to_modality(domain: str) -> str:
    """Map canonical domain to coarse v4 joint-matrix modality."""
    if domain in PRINTED_DOMAINS:
        return "printed"
    if domain in SYNTH_HW_DOMAINS:
        return "hw_sim"
    if domain in REAL_HW_DOMAINS:
        return "real_hw"
    return "neg_control"


def _multirest_bucket(n: int) -> str:
    if n <= 3:
        return "2-3"
    if n <= 7:
        return "4-7"
    if n <= 15:
        return "8-15"
    if n <= 31:
        return "16-31"
    return "32+"


def extract_bekern_structural_features(
    resolved_sys: Sequence[Tuple[int, str]],
    joined_bk: str,
) -> Dict[str, Any]:
    """Single-pass structural & 14-primitive extraction from already-resolved bekern systems."""
    n_sys = len(resolved_sys)
    sys_staves: List[int] = []
    for _, sys_txt in resolved_sys:
        n_sd = sys_txt.count("<staff-def>")
        if n_sd > 0:
            sys_staves.append(n_sd)
        else:
            # Fallback for legacy rows without <staff-def>
            n_st = sys_txt.count("<staff>")
            if n_st > 0:
                sys_staves.append(n_st + 1)
            else:
                sys_staves.append(1)

    max_staves: Optional[int] = max(sys_staves) if sys_staves else None
    min_staves: Optional[int] = min(sys_staves) if sys_staves else None
    is_cutaway = bool(
        n_sys >= 2
        and max_staves is not None
        and min_staves is not None
        and min_staves < max_staves
    )

    has_mrep = bool(_V4_MREP_RE.search(joined_bk))
    has_nh_slash = bool(_V4_NH_SLASH_RE.search(joined_bk))
    has_percussion = bool(_V4_PERC_RE.search(joined_bk))
    has_clef_g2 = bool(_V4_CLEF_G2_RE.search(joined_bk))

    has_clef_t = bool(_V4_CLEF_T_RE.search(joined_bk))
    has_fret = bool(_V4_FRET_RE.search(joined_bk))
    has_std_clef = bool(_V4_STD_CLEF_RE.search(joined_bk))
    has_notes = bool(_V4_NOTE_DUR_RE.search(joined_bk))
    has_tab = has_clef_t or has_fret
    dual_std_tab = has_std_clef and has_clef_t
    tab_empty_fret = has_clef_t and has_notes and (not has_fret)
    has_hopo = bool(_V4_HOPO_RE.search(joined_bk))
    has_bend = bool(_V4_BEND_RE.search(joined_bk))

    has_multirest_ge2 = False
    has_multirest_eq1 = False
    multirest_inline_bar_rest = 0
    multirest_uncollapsed_tail = 0
    multirest_buckets: Set[str] = set()
    if "multirest" in joined_bk:
        for m_mr in _V4_MULTIREST_RE.finditer(joined_bk):
            raw_n = m_mr.group(1) or m_mr.group(2)
            if raw_n:
                n_mr = int(raw_n)
                if n_mr == 1:
                    has_multirest_eq1 = True
                elif n_mr >= 2:
                    has_multirest_ge2 = True
                    multirest_buckets.add(_multirest_bucket(n_mr))
        if _bekern_canon is not None and hasattr(_bekern_canon, "detect_multirest_hygiene_violations"):
            for _, sys_txt in resolved_sys:
                if "multirest" in sys_txt:
                    mv = _bekern_canon.detect_multirest_hygiene_violations(sys_txt)
                    multirest_inline_bar_rest += int(mv.get("multirest_inline_bar_rest", 0))
                    multirest_uncollapsed_tail += int(mv.get("multirest_uncollapsed_tail", 0))

    has_grace = bool(_V4_GRACE_RE.search(joined_bk))
    has_cue = bool(_V4_CUE_RE.search(joined_bk))
    multirest_plus_cue = bool(max_staves == 1 and has_multirest_ge2 and has_cue)

    has_pedaling = bool(_V4_PEDAL_TOK_RE.search(joined_bk))
    has_orch_dir = False
    if "<dir>" in joined_bk:
        for m_dir in _V4_DIR_SPAN_RE.finditer(joined_bk):
            dir_body = m_dir.group(1)
            if not has_pedaling and _V4_PEDAL_DIR_RE.search(dir_body):
                has_pedaling = True
            if not has_orch_dir and _V4_ORCH_DIR_RE.search(dir_body):
                has_orch_dir = True

    has_ottava_ext = bool(_V4_OTTAVA_EXT_RE.search(joined_bk))
    has_tup_57911 = bool(_V4_TUP_57911_RE.search(joined_bk))
    has_harmonics = bool(_V4_HARMONICS_RE.search(joined_bk))
    has_breath = bool(_V4_BREATH_RE.search(joined_bk))
    has_caesura = bool(_V4_CAESURA_RE.search(joined_bk))
    has_breath_caesura = has_breath or has_caesura
    has_reh = "<reh>" in joined_bk
    has_inst_change = "<inst-change>" in joined_bk
    has_orch_markings = has_orch_dir or has_inst_change
    has_frame = bool(_V4_FRAME_RE.search(joined_bk))

    return {
        "n_sys": n_sys,
        "max_staves": max_staves,
        "min_staves": min_staves,
        "is_cutaway": is_cutaway,
        "has_mrep": has_mrep,
        "has_nh_slash": has_nh_slash,
        "has_percussion": has_percussion,
        "has_clef_g2": has_clef_g2,
        "has_clef_t": has_clef_t,
        "has_fret": has_fret,
        "has_tab": has_tab,
        "dual_std_tab": dual_std_tab,
        "tab_empty_fret": tab_empty_fret,
        "has_hopo": has_hopo,
        "has_bend": has_bend,
        "has_multirest_ge2": has_multirest_ge2,
        "has_multirest_eq1": has_multirest_eq1,
        "multirest_inline_bar_rest": multirest_inline_bar_rest,
        "multirest_uncollapsed_tail": multirest_uncollapsed_tail,
        "multirest_buckets": multirest_buckets,
        "has_grace": has_grace,
        "has_cue": has_cue,
        "multirest_plus_cue": multirest_plus_cue,
        "has_pedaling": has_pedaling,
        "has_ottava_ext": has_ottava_ext,
        "has_tup_57911": has_tup_57911,
        "has_harmonics": has_harmonics,
        "has_breath": has_breath,
        "has_caesura": has_caesura,
        "has_breath_caesura": has_breath_caesura,
        "has_reh": has_reh,
        "has_orch_dir": has_orch_dir,
        "has_inst_change": has_inst_change,
        "has_orch_markings": has_orch_markings,
        "has_frame": has_frame,
    }


def _extract_death_year(row: Dict[str, Any]) -> Optional[int]:
    for k in ("composer_death_year", "author_death_year", "death_year"):
        v = row.get(k)
        if isinstance(v, (int, float)) and 1400 <= int(v) <= 2026:
            return int(v)
    comp = str(row.get("composer") or "")
    m = YEAR_RANGE_RE.search(comp)
    if m:
        b, d = int(m.group(1)), int(m.group(2))
        if 1400 <= b <= d <= 2026:
            return d
    return None


def _has_art4_reasoning_doc(slug: str, repo_root: Optional[Path] = None) -> bool:
    """Return True ONLY if `slug` is in `ART4_PRIVATE_TRAIN_SLUGS` AND its
    `harvests/<slug>/REASONING.md` contains `PULLED (Private Training Only` in its `Decision:` line.
    """
    s = str(slug or "").strip().lower()
    if not s or not _SAFE_SLUG_RE.match(s):
        return False
    canon = _ART4_SLUG_ALIASES.get(s, s)
    if canon not in ART4_PRIVATE_TRAIN_SLUGS:
        return False
    root = repo_root if repo_root is not None else _REPO_ROOT
    doc_dir = _ART4_REASONING_DIR_MAP.get(canon, canon)
    doc_path = root / "harvests" / doc_dir / "REASONING.md"
    if not doc_path.is_file():
        return False
    try:
        for line in doc_path.read_text(encoding="utf-8", errors="ignore").splitlines()[:40]:
            if _ART4_DECISION_LINE_RE.search(line):
                return True
    except OSError:
        return False
    return False


def _detect_art4_slug(
    blob: str,
    row: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
) -> Optional[str]:
    """Match a cleared Tier-2 Art. 4 / § 107 private-training-only slug."""
    m = _ART4_SLUG_RE.search(blob)
    if m:
        canon = _ART4_SLUG_ALIASES[m.group(0).lower()]
        if _has_art4_reasoning_doc(canon, repo_root=repo_root):
            return canon
        return None
    if isinstance(row, dict):
        for k in ("slug", "source", "source_id", "archive", "archive_source"):
            cand = str(row.get(k, "") or "").strip()
            if cand and _has_art4_reasoning_doc(cand, repo_root=repo_root):
                return _ART4_SLUG_ALIASES.get(cand.lower(), cand.lower())
    return None


def _is_valid_art4_license(lic: str) -> bool:
    """Return True if `lic` is an allowlisted Tier-2 Art. 4 or Tier-1 license (never All Rights Reserved)."""
    s = (lic or "").strip()
    if not s:
        return False
    if ART4_ALLOWED_LICENSE_RE.match(s):
        return True
    if BLOCKED_LICENSE_RE.search(s):
        return False
    return bool(ALLOWED_LICENSE_RE.match(normalize_license(s)))


def check_license_compliance(row: Dict[str, Any]) -> Tuple[bool, str]:
    """Return (is_compliant, reason_or_license) enforcing VARIANCE.md §6.1 3-Tier Policy.

    Tier 1: Public Commercial Allowlist (PDM-1.0, CC0-1.0, CC-BY-4.0, MIT, BSD, Apache-2.0).
    Tier 2: Art. 4 / § 107 Private-Training-Only Lane (`ART4_FAIR_USE_PRIVATE_TRAIN:<slug>`)
            for cleared zero-opt-out datasets in `ART4_PRIVATE_TRAIN_SLUGS` or with
            `harvests/<slug>/REASONING.md`, explicitly tagged with an Art. 4 license or
            `private_train_art4=True`.
    Tier 3: Permanent HARD-BLOCKED [P0] Denylist (NEVER allowed).
    """
    quarantine_fields = (
        "image",
        "image_path",
        "manuscript_page_path",
        "path",
        "archive",
        "archive_source",
        "source",
        "source_id",
        "slug",
        "digital_corpus",
        "generator",
        "iiif_manifest",
        "manifest_url",
    )
    quarantine_blob = " ".join(
        str(row.get(k, "") or "").replace("\\", "/") for k in quarantine_fields
    )

    # --- Tier 3: Permanent HARD-BLOCKED [P0] Denylist (checked FIRST, never overridable) ---
    m_hard = _QUARANTINE_HARD_RE.search(quarantine_blob)
    if m_hard:
        return False, f"quarantined_source:{m_hard.group(0).lower()}"

    poet_blob = " ".join(
        str(row.get(k, "") or "").replace("\\", "/")
        for k in (
            *quarantine_fields,
            "work_id",
            "archive_work_id",
            "title",
            "matched_digital_score_path",
            "work_source_path",
            "source_score",
        )
    )
    m_poet = _EU_BANNED_POET_RE.search(poet_blob)
    if m_poet:
        return False, f"eu_life70_banned_poet:{m_poet.group(0).lower()}"

    # Check `deb_*` prefix on path / stem / source_id / slug
    for k in ("image", "image_path", "manuscript_page_path", "path", "source_id", "slug"):
        val = str(row.get(k, "") or "").replace("\\", "/")
        if val and _DEB_PREFIX_RE.search(val):
            return False, "quarantined_source:deb_prefix"

    art4_slug = _detect_art4_slug(quarantine_blob, row=row)
    is_art4_flag = row.get("private_train_art4") is True

    licenses_found: List[str] = []
    for k in ("license", "manuscript_license", "digital_license"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            licenses_found.append(v.strip())

    strip_art4_slug: Optional[str] = None
    strips = row.get("constituent_strips")
    if isinstance(strips, list):
        for st in strips:
            if isinstance(st, dict):
                st_blob = (
                    f"{st.get('source_pool', '')} {st.get('source_page', '')} {st.get('archive', '')}"
                ).replace("\\", "/")
                mh = _QUARANTINE_HARD_RE.search(st_blob)
                if mh:
                    return False, f"quarantined_strip:{mh.group(0).lower()}"
                mp = _EU_BANNED_POET_RE.search(st_blob)
                if mp:
                    return False, f"eu_life70_banned_poet_strip:{mp.group(0).lower()}"
                if _DEB_PREFIX_RE.search(st_blob):
                    return False, "quarantined_strip:deb_prefix"
                sl = st.get("license")
                sl_str = sl.strip() if isinstance(sl, str) and sl.strip() else ""
                if sl_str:
                    licenses_found.append(sl_str)
                st_art4 = _detect_art4_slug(st_blob, row=st)
                if st_art4:
                    st_flag = (st.get("private_train_art4") is True) or is_art4_flag
                    st_has_art4_lic = bool(sl_str and ART4_ALLOWED_LICENSE_RE.match(sl_str))
                    if st_has_art4_lic or st_flag:
                        strip_art4_slug = strip_art4_slug or st_art4
                    else:
                        return False, f"quarantined_strip:{st_art4}"

    if not licenses_found:
        return False, "missing_or_unknown_license"

    # --- Tier 2: Art. 4 / § 107 Private-Training-Only Lane ---
    effective_art4_slug = art4_slug or strip_art4_slug
    if effective_art4_slug:
        has_art4_license = any(bool(ART4_ALLOWED_LICENSE_RE.match(l)) for l in licenses_found)
        if has_art4_license or is_art4_flag:
            for lic in licenses_found:
                if not _is_valid_art4_license(lic):
                    if BLOCKED_LICENSE_RE.search(lic):
                        return False, f"blocked_license:{lic}"
                    return False, f"non_allowlisted_license:{lic}"
            return True, f"ART4_FAIR_USE_PRIVATE_TRAIN:{effective_art4_slug}"
        elif effective_art4_slug in ("cvc-muscima", "muscima++"):
            # NC-licensed datasets mislabelled as PDM/CC0 without Art. 4 tagging must fail P0
            return False, f"quarantined_source:{effective_art4_slug}"

    # --- Tier 1: Public Commercial Allowlist ---
    norm_licenses: List[str] = []
    for lic in licenses_found:
        if BLOCKED_LICENSE_RE.search(lic):
            return False, f"blocked_license:{lic}"
        lic_norm = normalize_license(lic)
        if not ALLOWED_LICENSE_RE.match(lic_norm):
            return False, f"non_allowlisted_license:{lic}"
        norm_licenses.append(lic_norm)

    # 20c PD gate (§6.1)
    # 1. Check XML/row rights/creator text for copyright markers
    for rk in ("rights", "xml_rights", "xml_creator", "copyright"):
        rv = row.get(rk)
        if isinstance(rv, str) and rv.strip():
            if COPYRIGHT_MARKER_RE.search(rv) and not NO_COPYRIGHT_EXEMPT_RE.search(rv):
                return False, f"pd_20c_copyright_marker:{rk}"

    # 2. If relying on PD/PDM (not CC0/CC-BY/MIT/BSD/Apache-2.0) and death_year > 1950 -> reject
    all_modern_open = all(bool(MODERN_OPEN_LICENSE_RE.match(l.strip())) for l in norm_licenses)
    if not all_modern_open:
        death_yr = _extract_death_year(row)
        if death_yr is not None and death_yr > 1950:
            is_trad = bool(
                re.search(
                    r"\b(?:traditional|folk|hymn)\b",
                    f"{row.get('composer', '')} {row.get('style', '')} {row.get('title', '')}",
                    re.IGNORECASE,
                )
            )
            if not is_trad:
                return False, f"pd_20c_death_after_1950:{death_yr}"

    return True, norm_licenses[0]


def validate_legal_chain(row: Dict[str, Any]) -> List[str]:
    """Validate mandatory legal chain-of-custody fields for `--require-legal-chain`."""
    errs: List[str] = []
    for k in LEGAL_CHAIN_REQUIRED_STR_FIELDS:
        v = row.get(k)
        if not isinstance(v, str) or not v.strip():
            errs.append(f"missing:{k}")
    if row.get("commercial_use_allowed") is not True:
        errs.append("invalid:commercial_use_allowed_must_be_true")
    return errs


def check_eval_blocklist(
    row: Dict[str, Any],
    blocklist_re: re.Pattern[str] = _DEFAULT_EVAL_BLOCKLIST_RE,
) -> Optional[str]:
    """Return matched eval token if row leaks suite31_hw / NorthStar / gate20 / mozart-k458."""
    fields = [
        row.get(k)
        for k in (
            "image",
            "image_path",
            "source_id",
            "work_id",
            "archive_work_id",
            "slug",
            "title",
            "matched_digital_score_path",
            "work_source_path",
            "source_score",
        )
    ]
    strips = row.get("constituent_strips")
    if isinstance(strips, list):
        for st in strips:
            if isinstance(st, dict):
                fields.append(st.get("source_page"))
                fields.append(st.get("strip_id"))
    blob = " ".join(str(f) for f in fields if f)
    if not blob:
        return None
    norm = "-" + re.sub(r"[^a-z0-9]+", "-", blob.lower()).strip("-") + "-"
    m = blocklist_re.search(norm)
    if m:
        return m.group(0).strip("-")
    return None


def check_pre_engraved_consistency(row: Dict[str, Any], domain: str) -> Optional[str]:
    """Enforce §2.1: 0 MuseScore/Verovio/OSMD mislabels in `pre_engraved` and generator vs source consistency."""
    gen = str(row.get("generator") or "")
    src = " ".join(
        str(row.get(k) or "") for k in ("source", "source_id", "archive", "digital_corpus")
    )
    if domain == "pre_engraved":
        if _LIVE_RENDERER_RE.search(gen):
            return f"pre_engraved_live_generator:{gen}"
        if _LIVE_RENDERER_RE.search(src):
            return f"pre_engraved_live_source:{src[:60]}"
    elif domain == "printed":
        if _PRE_ENGRAVED_ENGRAVER_RE.search(gen):
            return f"printed_pre_engraved_generator:{gen}"
    return None


def validate_v3_row_schema(row: Dict[str, Any]) -> List[str]:
    """Validate the 14-field Canonical Row Schema (VARIANCE.md §6.2)."""
    errs: List[str] = []
    for f in V3_REQUIRED_FIELDS:
        if f not in row:
            errs.append(f"missing:{f}")
    if errs:
        return errs

    if not isinstance(row["image"], str) or not row["image"].strip():
        errs.append("invalid:image")
    if not isinstance(row["bekerns"], list) or not all(isinstance(x, str) for x in row["bekerns"]):
        errs.append("invalid:bekerns")
    if not isinstance(row["layer_mask"], int) or isinstance(row["layer_mask"], bool) or row["layer_mask"] not in CANONICAL_LAYER_MASKS:
        errs.append("invalid:layer_mask")
    if row["domain"] not in CANONICAL_DOMAINS:
        errs.append(f"invalid:domain={row['domain']}")
    if not isinstance(row["license"], str) or not row["license"].strip():
        errs.append("invalid:license")
    if not isinstance(row["source_id"], str) or not row["source_id"].strip():
        errs.append("invalid:source_id")

    xr = row["xml_ref"]
    if xr is not None:
        if not isinstance(xr, dict):
            errs.append("invalid:xml_ref")
        else:
            for k in ("sha256", "xml_entry", "page", "measures"):
                if k not in xr:
                    errs.append(f"invalid:xml_ref.{k}")
            if "page" in xr and (
                not isinstance(xr["page"], list)
                or len(xr["page"]) != 2
                or not all(isinstance(v, int) for v in xr["page"])
            ):
                errs.append("invalid:xml_ref.page")
            if "measures" in xr and not isinstance(xr["measures"], list):
                errs.append("invalid:xml_ref.measures")

    gen = row["generator"]
    if not isinstance(gen, str) or "@" not in gen or not gen.split("@", 1)[0].strip() or not gen.split("@", 1)[1].strip():
        errs.append("invalid:generator")
    if row["capture"] not in CANONICAL_CAPTURES:
        errs.append(f"invalid:capture={row['capture']}")
    if row["era"] not in CANONICAL_ERAS:
        errs.append(f"invalid:era={row['era']}")
    if not isinstance(row["style"], str) or not row["style"].strip():
        errs.append("invalid:style")
    if not isinstance(row["purpose"], str) or not row["purpose"].strip():
        errs.append("invalid:purpose")
    if not isinstance(row["tier"], str) or row["tier"] not in CANONICAL_TIERS:
        errs.append(f"invalid:tier={row['tier']}")
    if row["orientation"] not in CANONICAL_ORIENTATIONS:
        errs.append(f"invalid:orientation={row['orientation']}")
    return errs


def compute_dhash64(img_path: str) -> Optional[str]:
    """Compute 64-bit difference hash (16 hex chars) via Pillow."""
    if Image is None or not img_path or not os.path.exists(img_path):
        return None
    try:
        with Image.open(img_path) as im:
            g = im.convert("L").resize((9, 8))
            px = list(g.getdata())
        bits = 0
        for row_idx in range(8):
            off = row_idx * 9
            for col_idx in range(8):
                bits = (bits << 1) | (1 if px[off + col_idx] > px[off + col_idx + 1] else 0)
        return f"{bits:016x}"
    except Exception:
        return None


def _hamming_hex64(a: str, b: str) -> int:
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except Exception:
        return 64


# ---------------------------------------------------------------------------
# Core Audit Engine
# ---------------------------------------------------------------------------

def _pct(count: int, total: int) -> float:
    return round(count / total, 4) if total > 0 else 0.0


def _dist_dict(counter: Counter, total: int) -> Dict[str, Dict[str, Any]]:
    return {
        k: {"count": v, "share": _pct(v, total)}
        for k, v in counter.most_common()
    }


def _extract_group_keys(row: Dict[str, Any]) -> List[str]:
    keys: List[str] = []
    sha = _get_field(row, "canonical_xml_sha256")
    if not sha and isinstance(row.get("xml_ref"), dict):
        sha = row["xml_ref"].get("sha256")
    if isinstance(sha, str) and sha.strip():
        keys.append(f"xml:{sha.strip()}")
    for k in ("work_id", "archive_work_id", "digital_work_id", "rism_id", "manuscript_id", "scribe_id"):
        v = row.get(k)
        if v is not None and str(v).strip():
            keys.append(f"{k}:{str(v).strip()}")
    return keys


def _strip_key(st: Dict[str, Any]) -> str:
    for k in ("strip_id", "id", "path", "image"):
        v = st.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    sp = str(st.get("source_page") or "").strip()
    idx = st.get("strip_idx", st.get("sys_idx", ""))
    if sp:
        return f"{sp}#{idx}"
    return ""


def _spot_check_pixels(
    rows: Sequence[Dict[str, Any]],
    sample_n: int = 200,
) -> Dict[str, Any]:
    """Spot-check up to `sample_n` existing local images for corrupt/EXIF/RGBA/dims."""
    result: Dict[str, Any] = {
        "checked": 0,
        "corrupt_count": 0,
        "exif_unbaked_count": 0,
        "rgba_uncomposited_count": 0,
        "max_width_exceeded_count": 0,
        "invalid_dims_count": 0,
        "samples": [],
    }
    if Image is None or sample_n <= 0:
        return result

    existing: List[Tuple[int, str]] = []
    for idx, r in enumerate(rows):
        p = get_image_path(r)
        if p and os.path.isfile(p):
            existing.append((idx, p))

    if not existing:
        return result

    if len(existing) > sample_n:
        step = len(existing) / sample_n
        picked = [existing[int(i * step)] for i in range(sample_n)]
    else:
        picked = existing

    for row_idx, path in picked:
        result["checked"] += 1
        try:
            with Image.open(path) as im:
                mode = im.mode
                w, h = im.size
                exif_ori = None
                try:
                    exif = im.getexif()
                    if exif:
                        exif_ori = exif.get(274)
                except Exception:
                    exif_ori = None
                has_alpha_info = (
                    path.lower().endswith(".png")
                    and (mode in {"RGBA", "LA", "PA"} or "transparency" in im.info)
                )
                im.load()
            if w <= 0 or h <= 0:
                result["invalid_dims_count"] += 1
                if len(result["samples"]) < 10:
                    result["samples"].append(f"row {row_idx}: invalid_dims {w}x{h}")
            if w > MAX_WIDTH_PX:
                result["max_width_exceeded_count"] += 1
                if len(result["samples"]) < 10:
                    result["samples"].append(f"row {row_idx}: width={w}>{MAX_WIDTH_PX}")
            if exif_ori is not None and int(exif_ori) != 1:
                result["exif_unbaked_count"] += 1
                if len(result["samples"]) < 10:
                    result["samples"].append(f"row {row_idx}: exif_orientation={exif_ori}")
            if mode in {"RGBA", "LA", "PA"} or has_alpha_info:
                result["rgba_uncomposited_count"] += 1
                if len(result["samples"]) < 10:
                    result["samples"].append(f"row {row_idx}: rgba_mode={mode}")
        except Exception as exc:
            result["corrupt_count"] += 1
            if len(result["samples"]) < 10:
                result["samples"].append(f"row {row_idx}: corrupt:{type(exc).__name__}")
    return result


_LEGACY_SCHEMA_TOKENS = frozenset({"<schema:v1>", "<schema:v2>", "<schema:v2a>"})


def validate_strict_bekern_full_system(s0_txt: str, all_sys_texts: Sequence[str]) -> List[str]:
    """Strict bekern-full structural validator (rejects fake `<schema:full>` and double-schema rows).

    Checks:
      1. `toks[0] == "<schema:full>"` on system 0.
      2. Zero legacy `<schema:v1>`/`<schema:v2>`/`<schema:v2a>` tokens and zero extra `<schema:full>` tokens.
      3. `<staff-def>` present in system 0 header (before first `=` or `voice-` or `<sys>`).
      4. If system 0 header has >= 2 `clef-*` tokens, body MUST contain `<staff>` delimiters.
    """
    errs: List[str] = []
    toks0 = (s0_txt or "").split()
    if not toks0 or toks0[0] != "<schema:full>":
        errs.append("missing_schema_full_on_s0")
        return errs

    # Check for legacy/duplicate schema tokens across all systems
    for s_i, st in enumerate(all_sys_texts):
        st_toks = (st or "").split()
        for t_i, tok in enumerate(st_toks):
            if tok in _LEGACY_SCHEMA_TOKENS:
                errs.append(f"legacy_schema_token:{tok}")
                break
            if tok == "<schema:full>" and not (s_i == 0 and t_i == 0):
                errs.append("duplicate_schema_full")
                break
        if errs:
            return errs

    # Header = tokens before first barline `=`, `voice-`, or `<sys>`
    hdr: List[str] = []
    for tok in toks0[1:]:
        if tok.startswith("=") or tok.startswith("voice-") or tok == "<sys>":
            break
        hdr.append(tok)

    if "<staff-def>" not in hdr:
        errs.append("missing_staff_def_in_header")

    clefs_in_hdr = [t for t in hdr if t.startswith("clef-")]
    if len(clefs_in_hdr) >= 2:
        joined_all = " ".join(all_sys_texts)
        if "<staff>" not in joined_all.split():
            errs.append("multi_clef_missing_staff_delim")

    return errs


def _spot_check_bekern_canon(
    rows: Sequence[Dict[str, Any]],
    sample_n: int = 500,
    bekern_cache: Optional[Dict[str, Optional[str]]] = None,
) -> Dict[str, Any]:
    """Sample up to `sample_n` rows with non-empty `bekerns` and verify `bekern_canon` idempotency."""
    res: Dict[str, Any] = {
        "checked_rows": 0,
        "checked_systems": 0,
        "non_idempotent_rows": 0,
        "samples": [],
    }
    if _bekern_canon is None or sample_n <= 0:
        return res

    candidates: List[Tuple[int, List[str]]] = []
    for idx, r in enumerate(rows):
        bk = r.get("bekerns")
        if isinstance(bk, list) and bk and any(isinstance(s, str) and s.strip() for s in bk):
            candidates.append((idx, bk))

    if not candidates:
        return res

    if len(candidates) > sample_n:
        step = len(candidates) / sample_n
        picked = [candidates[int(i * step)] for i in range(sample_n)]
    else:
        picked = candidates

    for row_idx, bk in picked:
        row_checked = False
        row_bad = False
        for sys_idx, entry in enumerate(bk):
            s = resolve_bekern_entry(entry, cache=bekern_cache)
            if not isinstance(s, str) or not s.strip():
                continue
            row_checked = True
            res["checked_systems"] += 1
            canon = _bekern_canon.canonicalize_bekern_text(s)
            if canon != s:
                row_bad = True
                if len(res["samples"]) < 10:
                    res["samples"].append(f"row {row_idx} sys {sys_idx}: non_idempotent")
                break
        if row_checked:
            res["checked_rows"] += 1
        if row_bad:
            res["non_idempotent_rows"] += 1
    return res


def build_gap_report(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Produce prioritized, actionable variance gap items from P0 blockers & P1 warnings."""
    gaps: List[Dict[str, Any]] = []
    if summary["row_count"] == 0:
        return [{"priority": "HIGH", "category": "empty", "message": "Manifest has 0 rows."}]

    # Preserve legacy category names expected by downstream callers/tests
    lic = summary["license_compliance"]
    if lic["non_compliant_count"] > 0:
        gaps.append({
            "priority": "CRITICAL",
            "category": "license_allowlist",
            "message": (
                f"{lic['non_compliant_count']} rows ({lic['non_compliant_share']*100:.1f}%) failed "
                f"commercial allowlist / quarantine checks: {lic['violation_reasons']}."
            ),
        })

    if summary["composer_cap_flagged"]:
        top_c = summary["top_composers"][0] if summary["top_composers"] else {}
        if summary.get("real_hw_scarcity_advisory"):
            gaps.append({
                "priority": "MEDIUM",
                "category": "composer_cap",
                "message": (
                    f"{REAL_HW_SCARCITY_ADVISORY_TAG} "
                    f"Top composer '{top_c.get('name')}' accounts for {top_c.get('share', 0)*100:.1f}% "
                    "(exceeds <=15% advisory cap)."
                ),
            })
        else:
            gaps.append({
                "priority": "CRITICAL",
                "category": "composer_cap",
                "message": (
                    f"Top composer '{top_c.get('name')}' accounts for {top_c.get('share', 0)*100:.1f}% "
                    "(exceeds <=15% P0 cap)."
                ),
            })
    if summary["work_cap_flagged"]:
        top_w = summary["top_works"][0] if summary["top_works"] else {}
        if summary.get("real_hw_scarcity_advisory"):
            gaps.append({
                "priority": "MEDIUM",
                "category": "work_cap",
                "message": (
                    f"{REAL_HW_SCARCITY_ADVISORY_TAG} "
                    f"Top work '{top_w.get('work_id')}' accounts for {top_w.get('share', 0)*100:.1f}% "
                    "(exceeds <=5% advisory cap)."
                ),
            })
        else:
            gaps.append({
                "priority": "CRITICAL",
                "category": "work_cap",
                "message": (
                    f"Top work '{top_w.get('work_id')}' accounts for {top_w.get('share', 0)*100:.1f}% "
                    "(exceeds <=5% P0 cap)."
                ),
            })

    seen_codes = {"license_allowlist", "composer_cap_exceeded", "work_cap_exceeded"}
    for b in summary.get("p0_blockers", []):
        if b["code"] in seen_codes:
            continue
        gaps.append({
            "priority": "CRITICAL",
            "category": b["code"],
            "message": f"[Axis {b['axis']} P0] {b['message']}",
        })
    for w in summary.get("p1_warnings", []):
        if w["code"] in seen_codes:
            continue
        gaps.append({
            "priority": "MEDIUM",
            "category": w["code"],
            "message": f"[Axis {w['axis']} P1] {w['message']}",
        })
    return gaps


# ---------------------------------------------------------------------------
# VARIANCE.md v6.3 Micro-Variation (M0-M10) & G2/G3/G5/G7/G10 Auditor
# ---------------------------------------------------------------------------

MICRO_V6_MIN_ENTROPY_ROWS = 5000
MICRO_V6_ENTROPY_THRESHOLD = 0.25
_MICRO_V6_FAMILY_PREFIX_RE = re.compile(r"^m(10|[0-9])_")
_MICRO_V6_SKIP_KNOB_KEYS = frozenset({
    "schema",
    "hide_empty_staves",
    "gt_invariance_ok",
    "svg_perturbed",
    "spatial_v6",
    "intra_page_v6",
    "context_g5",
    "phys_v7",
    "sym_v7",
})


def _normalized_shannon_entropy(counter: Counter) -> float:
    """Compute normalized Shannon entropy H_norm(k) in [0.0, 1.0].

    Returns 0.0 when <= 1 distinct value is observed (frozen / dead knob).
    """
    total = sum(counter.values())
    k = len(counter)
    if total <= 0 or k <= 1:
        return 0.0
    h = 0.0
    for c in counter.values():
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    max_h = math.log2(k)
    return min(1.0, max(0.0, h / max_h)) if max_h > 0.0 else 0.0


def audit_micro_v6(
    rows: Iterable[Dict[str, Any]],
    *,
    mode: str = "warn",
    min_entropy_rows: int = MICRO_V6_MIN_ENTROPY_ROWS,
    entropy_threshold: float = MICRO_V6_ENTROPY_THRESHOLD,
) -> Dict[str, Any]:
    """Audit VARIANCE.md v6.3 `micro_v6` + `spatial_v6`/`context_g5`/`phys_v7` metadata.

    - Gracefully skips legacy v4/v5 rows lacking `micro_v6` and v6.3 meta sub-dicts (0 false positives).
    - Fires immediate per-row `[P0-Manifest CI]` on:
      * `hide_empty_staves == True`
      * `gt_invariance_ok == False`
      * `spatial_v6.min_onset_gap_sp < 0.9`
      * `spatial_v6.onset_inversions > 0`
      * `spatial_v6.max_core_occlusion_frac > 0.35`
      * `context_g5.non_gt_text_leak == True`
      * `context_g5.erased_noteheads == True`
      * `phys_v7.double_transfer == True` on `real_hw_*`
    - Computes normalized Shannon entropy H_norm(k) across all observed `micro_v6`
      categorical knobs (G10 dead-knob detector: flags any active knob with 0%
      variant or H_norm < 0.25 when n_micro_v6 >= min_entropy_rows).
    - Reports M0-M10 empirical distributions.
    """
    total = 0
    n_micro_v6 = 0
    n_legacy_skipped = 0

    sub_dict_counts: Counter = Counter()
    knob_counters: Dict[str, Counter] = defaultdict(Counter)

    p0_counts: Counter = Counter()
    p0_samples: Dict[str, List[str]] = defaultdict(list)

    phys_polarity_inv_count = 0
    phys_clean_anchor_count = 0

    def _record_p0(key: str, tag: str) -> None:
        p0_counts[key] += 1
        if len(p0_samples[key]) < 10:
            p0_samples[key].append(tag)

    for idx, row in enumerate(rows):
        total += 1
        if not isinstance(row, dict):
            n_legacy_skipped += 1
            continue

        mv6 = row.get("micro_v6") if isinstance(row.get("micro_v6"), dict) else None
        spatial = (
            row.get("spatial_v6")
            if isinstance(row.get("spatial_v6"), dict)
            else (mv6.get("spatial_v6") if mv6 and isinstance(mv6.get("spatial_v6"), dict) else None)
        )
        intra = (
            row.get("intra_page_v6")
            if isinstance(row.get("intra_page_v6"), dict)
            else (mv6.get("intra_page_v6") if mv6 and isinstance(mv6.get("intra_page_v6"), dict) else None)
        )
        ctx = (
            row.get("context_g5")
            if isinstance(row.get("context_g5"), dict)
            else (mv6.get("context_g5") if mv6 and isinstance(mv6.get("context_g5"), dict) else None)
        )
        phys = (
            row.get("phys_v7")
            if isinstance(row.get("phys_v7"), dict)
            else (mv6.get("phys_v7") if mv6 and isinstance(mv6.get("phys_v7"), dict) else None)
        )
        sym = (
            row.get("sym_v7")
            if isinstance(row.get("sym_v7"), dict)
            else (mv6.get("sym_v7") if mv6 and isinstance(mv6.get("sym_v7"), dict) else None)
        )

        has_top_level_guard = (row.get("hide_empty_staves") is True) or (row.get("gt_invariance_ok") is False)
        if (
            mv6 is None
            and spatial is None
            and intra is None
            and ctx is None
            and phys is None
            and sym is None
            and not has_top_level_guard
        ):
            n_legacy_skipped += 1
            continue

        tag = f"row {idx}:{row.get('source_id') or row.get('image') or 'unknown'}"

        if spatial is not None:
            sub_dict_counts["spatial_v6"] += 1
        if intra is not None:
            sub_dict_counts["intra_page_v6"] += 1
        if ctx is not None:
            sub_dict_counts["context_g5"] += 1
        if phys is not None:
            sub_dict_counts["phys_v7"] += 1
        if sym is not None:
            sub_dict_counts["sym_v7"] += 1

        # Immediate per-row [P0-Manifest CI] guards
        if (mv6 is not None and mv6.get("hide_empty_staves") is True) or row.get("hide_empty_staves") is True:
            _record_p0("micro_v6_hide_empty_staves", tag)
        if (mv6 is not None and mv6.get("gt_invariance_ok") is False) or row.get("gt_invariance_ok") is False:
            _record_p0("micro_v6_gt_invariance_failed", tag)

        if spatial is not None:
            min_gap = spatial.get("min_onset_gap_sp")
            if min_gap is not None and not isinstance(min_gap, bool):
                try:
                    if float(min_gap) < 0.9:
                        _record_p0("micro_v6_spatial_min_onset_gap", f"{tag} (gap={min_gap})")
                except (TypeError, ValueError):
                    pass
            inv = spatial.get("onset_inversions")
            if inv is not None and not isinstance(inv, bool):
                try:
                    if int(inv) > 0:
                        _record_p0("micro_v6_spatial_onset_inversions", f"{tag} (inv={inv})")
                except (TypeError, ValueError):
                    pass
            occ = spatial.get("max_core_occlusion_frac")
            if occ is not None and not isinstance(occ, bool):
                try:
                    if float(occ) > 0.35:
                        _record_p0("micro_v6_spatial_core_occlusion", f"{tag} (occ={occ})")
                except (TypeError, ValueError):
                    pass

        if ctx is not None:
            if ctx.get("non_gt_text_leak") is True:
                _record_p0("micro_v6_context_non_gt_text_leak", tag)
            if ctx.get("erased_noteheads") is True:
                _record_p0("micro_v6_context_erased_noteheads", tag)

        if phys is not None:
            if phys.get("double_transfer") is True:
                dom = infer_domain(row)
                if dom in REAL_HW_DOMAINS:
                    _record_p0("micro_v6_phys_real_hw_double_transfer", tag)
            hollow = phys.get("min_hollow_counter_frac")
            if hollow is not None and not isinstance(hollow, bool):
                try:
                    if float(hollow) < 0.18:
                        _record_p0(
                            "micro_v6_phys_hollow_counter_frac",
                            f"{tag} (min_hollow_counter_frac={hollow})",
                        )
                except (TypeError, ValueError):
                    pass
            vis_lines = phys.get("visible_staff_lines_ge10pct")
            if vis_lines is not None and not isinstance(vis_lines, bool):
                try:
                    if int(vis_lines) < 3:
                        _record_p0(
                            "micro_v6_phys_visible_staff_lines",
                            f"{tag} (visible_staff_lines_ge10pct={vis_lines})",
                        )
                except (TypeError, ValueError):
                    pass
            layer_dy = phys.get("layer_dy_rel_sp")
            if layer_dy is not None and not isinstance(layer_dy, bool):
                try:
                    if abs(float(layer_dy)) > 0.14:
                        _record_p0(
                            "micro_v6_phys_layer_dy_rel_sp",
                            f"{tag} (layer_dy_rel_sp={layer_dy})",
                        )
                except (TypeError, ValueError):
                    pass
            pol = phys.get("polarity")
            if pol == -1:
                phys_polarity_inv_count += 1
            if phys.get("phi_clean_anchor") is True:
                phys_clean_anchor_count += 1

        if mv6 is not None:
            n_micro_v6 += 1
            for k, v in mv6.items():
                if k in _MICRO_V6_SKIP_KNOB_KEYS or v is None or isinstance(v, dict):
                    continue
                if isinstance(v, (list, tuple)):
                    if len(v) == 0:
                        knob_counters[k]["none"] += 1
                    else:
                        for item in v:
                            if item is not None:
                                s = str(item).strip()
                                if s:
                                    knob_counters[k][s] += 1
                elif isinstance(v, bool):
                    knob_counters[k]["true" if v else "false"] += 1
                elif isinstance(v, float):
                    knob_counters[k][f"{v:.3g}"] += 1
                else:
                    s = str(v).strip()
                    if s:
                        knob_counters[k][s] += 1

    entropy_gate_active = n_micro_v6 >= max(1, int(min_entropy_rows))
    families: Dict[str, Dict[str, Any]] = {f"M{i}": {} for i in range(11)}
    meta_distributions: Dict[str, Any] = {}
    knob_entropy: Dict[str, Dict[str, Any]] = {}
    dead_knobs: List[Dict[str, Any]] = []

    for k in sorted(knob_counters.keys()):
        ctr = knob_counters[k]
        n_obs = sum(ctr.values())
        n_unique = len(ctr)
        h_norm = _normalized_shannon_entropy(ctr)
        entry = {
            "n_obs": n_obs,
            "n_unique": n_unique,
            "h_norm": round(h_norm, 4),
            "distribution": _dist_dict(ctr, n_obs),
        }
        knob_entropy[k] = {
            "n_obs": n_obs,
            "n_unique": n_unique,
            "h_norm": round(h_norm, 4),
        }
        m = _MICRO_V6_FAMILY_PREFIX_RE.match(k)
        if m:
            families[f"M{m.group(1)}"][k] = entry
        else:
            meta_distributions[k] = entry

        if entropy_gate_active and n_obs >= 2:
            if n_unique <= 1 or h_norm < entropy_threshold:
                dead_knobs.append({
                    "knob": k,
                    "n_obs": n_obs,
                    "n_unique": n_unique,
                    "h_norm": round(h_norm, 4),
                    "threshold": entropy_threshold,
                    "reason": "frozen_single_value" if n_unique <= 1 else "low_entropy",
                })

    _P0_MESSAGES: Dict[str, str] = {
        "micro_v6_hide_empty_staves": "rows have `micro_v6.hide_empty_staves == True` (banned by VARIANCE.md v6 GT-invariance).",
        "micro_v6_gt_invariance_failed": "rows have `micro_v6.gt_invariance_ok == False` (GT-invariance violation).",
        "micro_v6_spatial_min_onset_gap": "rows violate `spatial_v6.min_onset_gap_sp < 0.9` (G2 spatial floor).",
        "micro_v6_spatial_onset_inversions": "rows have `spatial_v6.onset_inversions > 0` (G2 onset inversion).",
        "micro_v6_spatial_core_occlusion": "rows violate `spatial_v6.max_core_occlusion_frac > 0.35` (G3 core occlusion cap).",
        "micro_v6_context_non_gt_text_leak": "rows have `context_g5.non_gt_text_leak == True` (G5 text leak).",
        "micro_v6_context_erased_noteheads": "rows have `context_g5.erased_noteheads == True` (G5 erased noteheads).",
        "micro_v6_phys_real_hw_double_transfer": "real_hw_* rows have `phys_v7.double_transfer == True` (G7 zero double-transfer guard).",
        "micro_v6_phys_hollow_counter_frac": "rows violate `phys_v7.min_hollow_counter_frac < 0.18` (G7 hollow-notehead counter floor).",
        "micro_v6_phys_visible_staff_lines": "rows violate `phys_v7.visible_staff_lines_ge10pct < 3` (G7 visible staff-line floor).",
        "micro_v6_phys_layer_dy_rel_sp": "rows violate `|phys_v7.layer_dy_rel_sp| > 0.14` (G7 two-layer vertical registration cap).",
    }

    p0_violations: List[Dict[str, Any]] = []
    for code, msg_suffix in _P0_MESSAGES.items():
        cnt = p0_counts.get(code, 0)
        if cnt > 0:
            p0_violations.append({
                "code": code,
                "count": cnt,
                "message": f"{cnt} {msg_suffix}",
                "samples": p0_samples[code],
                "per_row": True,
            })

    if dead_knobs:
        knob_names = ", ".join(d["knob"] for d in dead_knobs[:10])
        p0_violations.append({
            "code": "micro_v6_dead_knob_entropy",
            "count": len(dead_knobs),
            "message": (
                f"{len(dead_knobs)} active `micro_v6` knobs failed G10 dead-knob / entropy guard "
                f"(H_norm < {entropy_threshold} or 0% variant over n_micro_v6={n_micro_v6} >= {min_entropy_rows}): "
                f"{knob_names}."
            ),
            "samples": dead_knobs[:20],
            "per_row": False,
        })

    # G7 corpus-level [P0-Manifest CI] guards when phys_v7 is populated
    n_phys_v7 = sub_dict_counts.get("phys_v7", 0)
    if n_phys_v7 > 0:
        pol_inv_share = phys_polarity_inv_count / n_phys_v7
        clean_anchor_share = phys_clean_anchor_count / n_phys_v7
        if pol_inv_share > PHYS_V7_POLARITY_INV_MAX:
            p0_violations.append({
                "code": "micro_v6_phys_polarity_cap_exceeded",
                "count": phys_polarity_inv_count,
                "share": round(pol_inv_share, 4),
                "message": (
                    f"G7 inverted polarity (`phys_v7.polarity == -1`) share is "
                    f"{pol_inv_share*100:.2f}% ({phys_polarity_inv_count}/{n_phys_v7} > "
                    f"{PHYS_V7_POLARITY_INV_MAX*100:.1f}% [P0-Manifest CI] cap)."
                ),
                "samples": [],
                "per_row": False,
                "corpus_p0": True,
            })
        if clean_anchor_share < PHYS_V7_CLEAN_ANCHOR_MIN:
            p0_violations.append({
                "code": "micro_v6_phys_clean_anchor_floor",
                "count": phys_clean_anchor_count,
                "share": round(clean_anchor_share, 4),
                "message": (
                    f"G7 clean anchor (`phys_v7.phi_clean_anchor == True`) share is "
                    f"{clean_anchor_share*100:.2f}% ({phys_clean_anchor_count}/{n_phys_v7} < "
                    f"{PHYS_V7_CLEAN_ANCHOR_MIN*100:.1f}% [P0-Manifest CI] floor)."
                ),
                "samples": [],
                "per_row": False,
                "corpus_p0": True,
            })

    return {
        "enabled": True,
        "mode": mode,
        "total_rows": total,
        "n_micro_v6": n_micro_v6,
        "n_legacy_skipped": n_legacy_skipped,
        "entropy_gate_active": entropy_gate_active,
        "min_entropy_rows": min_entropy_rows,
        "entropy_threshold": entropy_threshold,
        "p0_pass": len(p0_violations) == 0,
        "p0_violation_count": len(p0_violations),
        "p0_violations": p0_violations,
        "dead_knob_count": len(dead_knobs),
        "dead_knobs": dead_knobs,
        "knob_entropy": knob_entropy,
        "families": families,
        "meta_distributions": meta_distributions,
        "sub_dicts_present": {
            k: sub_dict_counts.get(k, 0)
            for k in ("spatial_v6", "intra_page_v6", "context_g5", "phys_v7", "sym_v7")
        },
        "phys_v7_summary": {
            "rows": sub_dict_counts.get("phys_v7", 0),
            "polarity_inverted_count": phys_polarity_inv_count,
            "polarity_inverted_share": _pct(phys_polarity_inv_count, sub_dict_counts.get("phys_v7", 0)),
            "phi_clean_anchor_count": phys_clean_anchor_count,
            "phi_clean_anchor_share": _pct(phys_clean_anchor_count, sub_dict_counts.get("phys_v7", 0)),
        },
    }


# ---------------------------------------------------------------------------
# VARIANCE.md v6.3 G10 Stream Telemetry & G9 Anti-Fingerprinting + G6 FFT IQR
# ---------------------------------------------------------------------------

VISUAL_18D_NAMES: Tuple[str, ...] = (
    "mean_luma",
    "std_luma",
    "p05_luma",
    "p50_luma",
    "p95_luma",
    "ink_frac",
    "bg_clip_frac",
    "margin_top_luma",
    "margin_bot_luma",
    "margin_left_luma",
    "margin_right_luma",
    "grad_h_mean",
    "grad_v_mean",
    "grad_anisotropy",
    "laplacian_energy",
    "fft_lf_ratio",
    "fft_mf_ratio",
    "fft_hf_mf_ratio",
)


def audit_stream_telemetry(
    stream_path: Union[str, Path],
    *,
    min_samples: int = 5000,
    entropy_threshold: float = 0.25,
    jit_fallback_max: float = 0.15,
    p_eff_bounds: Tuple[float, float] = (0.55, 0.68),
    repeat_cap: int = 4,
    expected_variants: Optional[Dict[str, Any]] = None,
    window_size: int = 100_000,
) -> Dict[str, Any]:
    """Replay `stream_telemetry.jsonl` via `stream_variance_telemetry.audit_stream_telemetry_jsonl`
    and evaluate G10 `[P0-Stream CI]` gates.
    """
    import stream_variance_telemetry as svt  # type: ignore

    summary = svt.audit_stream_telemetry_jsonl(
        stream_path,
        min_samples=int(min_samples),
        entropy_threshold=float(entropy_threshold),
        expected_variants=expected_variants,
        window_size=int(window_size),
    )

    win_n = int(summary.get("window_samples", 0))
    jit_fb = float(summary.get("jit_fallback_rate", 0.0))
    p_eff = float(summary.get("p_eff", 0.0))
    max_rep = int(summary.get("max_repeat_count", 0))
    dead_knobs = list(summary.get("dead_knobs", []))

    p_eff_min, p_eff_max = float(p_eff_bounds[0]), float(p_eff_bounds[1])
    p0_violations: List[Dict[str, Any]] = []

    if jit_fb > float(jit_fallback_max):
        p0_violations.append({
            "code": "stream_jit_fallback_rate",
            "value": round(jit_fb, 6),
            "threshold": float(jit_fallback_max),
            "message": (
                f"[P0-Stream CI] JIT fallback rate is {jit_fb*100:.2f}% "
                f"(> {jit_fallback_max*100:.1f}% cap)."
            ),
        })
    if win_n > 0 and not (p_eff_min <= p_eff <= p_eff_max):
        p0_violations.append({
            "code": "stream_p_eff_band",
            "value": round(p_eff, 6),
            "bounds": [p_eff_min, p_eff_max],
            "message": (
                f"[P0-Stream CI] Post-sampler p_eff is {p_eff*100:.2f}% "
                f"(outside [{p_eff_min*100:.1f}%, {p_eff_max*100:.1f}%])."
            ),
        })
    if max_rep > int(repeat_cap):
        p0_violations.append({
            "code": "stream_repeat_cap",
            "value": max_rep,
            "threshold": int(repeat_cap),
            "message": (
                f"[P0-Stream CI] Max per-epoch sample repeat count is {max_rep}x "
                f"(> {repeat_cap}x cap)."
            ),
        })
    if dead_knobs:
        p0_violations.append({
            "code": "stream_dead_knob_entropy",
            "count": len(dead_knobs),
            "dead_knobs": dead_knobs,
            "threshold": float(entropy_threshold),
            "min_samples": int(min_samples),
            "message": (
                f"[P0-Stream CI] {len(dead_knobs)} dead micro_v6 knob(s) detected "
                f"(H_norm < {entropy_threshold} or 0% variant over >= {min_samples} rows): "
                f"{', '.join(dead_knobs[:10])}."
            ),
        })

    return {
        "enabled": True,
        "stream_path": str(stream_path),
        "p0_pass": len(p0_violations) == 0,
        "p0_violation_count": len(p0_violations),
        "p0_violations": p0_violations,
        "summary": summary,
    }


def _load_gray_float_array(img_or_path: Any, max_dim: int = 512) -> Optional[Any]:
    """Load an image path, PIL.Image, or 2D numpy array as float32 grayscale in [0, 1]."""
    if np is None:
        return None
    if isinstance(img_or_path, np.ndarray):
        arr = img_or_path.astype(np.float32)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2)
        if arr.max() > 1.5:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0)
    if Image is None:
        return None
    try:
        if isinstance(img_or_path, (str, Path)):
            p = Path(img_or_path)
            if not p.is_file():
                return None
            with Image.open(p) as im:
                g = im.convert("L")
                if max(g.size) > max_dim:
                    scale = max_dim / float(max(g.size))
                    nw = max(32, int(round(g.size[0] * scale)))
                    nh = max(32, int(round(g.size[1] * scale)))
                    g = g.resize((nw, nh), Image.Resampling.BILINEAR)
                return np.asarray(g, dtype=np.float32) / 255.0
        elif hasattr(img_or_path, "convert"):
            g = img_or_path.convert("L")
            if max(g.size) > max_dim:
                scale = max_dim / float(max(g.size))
                nw = max(32, int(round(g.size[0] * scale)))
                nh = max(32, int(round(g.size[1] * scale)))
                g = g.resize((nw, nh), Image.Resampling.BILINEAR)
            return np.asarray(g, dtype=np.float32) / 255.0
    except Exception:
        return None
    return None


def extract_visual_18d_features(img_or_arr: Any, max_dim: int = 512) -> Optional[List[float]]:
    """Fast CPU 18-D visual feature extractor for G9 anti-fingerprinting & G6 FFT HF/MF IQR."""
    arr = _load_gray_float_array(img_or_arr, max_dim=max_dim)
    if arr is None or arr.ndim != 2 or arr.shape[0] < 16 or arr.shape[1] < 16:
        return None

    h, w = arr.shape
    mean_luma = float(arr.mean())
    std_luma = float(arr.std())
    p05, p50, p95 = [float(x) for x in np.percentile(arr, (5.0, 50.0, 95.0))]
    ink_frac = float(np.mean(arr < (p50 - 0.15)))
    bg_clip_frac = float(np.mean(arr >= 0.99))

    mh = max(1, int(round(h * 0.05)))
    mw = max(1, int(round(w * 0.05)))
    margin_top = float(arr[:mh, :].mean())
    margin_bot = float(arr[h - mh :, :].mean())
    margin_left = float(arr[:, :mw].mean())
    margin_right = float(arr[:, w - mw :].mean())

    gx = np.abs(arr[:, 1:] - arr[:, :-1])
    gy = np.abs(arr[1:, :] - arr[:-1, :])
    grad_h = float(gx.mean())
    grad_v = float(gy.mean())
    grad_aniso = float((grad_v - grad_h) / (grad_v + grad_h + 1e-6))

    lap = np.abs(
        arr[1:-1, 1:-1] * 4.0
        - arr[:-2, 1:-1]
        - arr[2:, 1:-1]
        - arr[1:-1, :-2]
        - arr[1:-1, 2:]
    )
    lap_energy = float(lap.mean())

    # 2D FFT radial power spectrum on 128x128 center/strided view for speed
    fh = min(128, h)
    fw = min(128, w)
    ys = np.linspace(0, h - 1, fh).astype(np.int32)
    xs = np.linspace(0, w - 1, fw).astype(np.int32)
    sub = arr[np.ix_(ys, xs)]
    sub = sub - float(sub.mean())
    spec = np.abs(np.fft.fft2(sub)) ** 2
    fy = np.fft.fftfreq(fh)[:, None]
    fx = np.fft.fftfreq(fw)[None, :]
    rad = np.sqrt(fx * fx + fy * fy)

    tot_pow = float(spec[rad >= 0.02].sum()) + 1e-12
    lf_pow = float(spec[(rad >= 0.02) & (rad < 0.12)].sum())
    mf_pow = float(spec[(rad >= 0.12) & (rad < 0.30)].sum())
    hf_pow = float(spec[(rad >= 0.30) & (rad <= 0.50)].sum())

    fft_lf_ratio = lf_pow / tot_pow
    fft_mf_ratio = mf_pow / tot_pow
    fft_hf_mf_ratio = hf_pow / (mf_pow + 1e-8)

    return [
        mean_luma,
        std_luma,
        p05,
        p50,
        p95,
        ink_frac,
        bg_clip_frac,
        margin_top,
        margin_bot,
        margin_left,
        margin_right,
        grad_h,
        grad_v,
        grad_aniso,
        lap_energy,
        fft_lf_ratio,
        fft_mf_ratio,
        fft_hf_mf_ratio,
    ]


def extract_patch16_descriptors(
    img_or_arr: Any,
    *,
    n_patches: int = 8,
    max_dim: int = 512,
) -> List[List[float]]:
    """Extract deterministic 16x16 local crop descriptors (24-D each) for G9 Patch-16 probe."""
    arr = _load_gray_float_array(img_or_arr, max_dim=max_dim)
    if arr is None or arr.ndim != 2 or arr.shape[0] < 16 or arr.shape[1] < 16:
        return []

    h, w = arr.shape
    gh = max(1, h // 16)
    gw = max(1, w // 16)
    candidates: List[Tuple[float, int, int]] = []
    step_r = max(1, gh // 6)
    step_c = max(1, gw // 6)
    for r in range(0, gh, step_r):
        y0 = min(h - 16, r * 16)
        for c in range(0, gw, step_c):
            x0 = min(w - 16, c * 16)
            patch = arr[y0 : y0 + 16, x0 : x0 + 16]
            candidates.append((float(patch.std()), y0, x0))

    if not candidates:
        return []
    # Prefer informative ink/edge patches deterministically
    candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
    chosen = candidates[: max(1, int(n_patches))]

    out: List[List[float]] = []
    for _, y0, x0 in chosen:
        p = arr[y0 : y0 + 16, x0 : x0 + 16]
        # 4x4 pooled block means (16 dims)
        pooled = p.reshape(4, 4, 4, 4).mean(axis=(1, 3)).ravel()
        gx = float(np.abs(p[:, 1:] - p[:, :-1]).mean())
        gy = float(np.abs(p[1:, :] - p[:-1, :]).mean())
        lap = float(
            np.abs(
                p[1:-1, 1:-1] * 4.0
                - p[:-2, 1:-1]
                - p[2:, 1:-1]
                - p[1:-1, :-2]
                - p[1:-1, 2:]
            ).mean()
        )
        p_mean = float(p.mean())
        p_std = float(p.std())
        p_min = float(p.min())
        p_max = float(p.max())
        # High-freq vs mid-freq ratio on 16x16 patch
        ps = p - p_mean
        sp = np.abs(np.fft.fft2(ps)) ** 2
        fy = np.fft.fftfreq(16)[:, None]
        fx = np.fft.fftfreq(16)[None, :]
        rad = np.sqrt(fx * fx + fy * fy)
        mf = float(sp[(rad >= 0.12) & (rad < 0.30)].sum())
        hf = float(sp[(rad >= 0.30) & (rad <= 0.50)].sum())
        hf_mf = hf / (mf + 1e-8)

        desc = [float(x) for x in pooled] + [p_mean, p_std, p_min, p_max, gx, gy, lap, hf_mf]
        out.append(desc)
    return out


def _roc_auc_binary(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact rank-based binary ROC-AUC handling ties via average ranks."""
    n = len(y_true)
    if n == 0:
        return 0.5
    n_pos = sum(1 for v in y_true if v == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = sorted(range(n), key=lambda i: float(y_score[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        s_i = float(y_score[order[i]])
        while j + 1 < n and float(y_score[order[j + 1]]) == s_i:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    sum_pos_ranks = sum(ranks[idx] for idx in range(n) if y_true[idx] == 1)
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def _stratified_kfold_indices(
    labels: Sequence[str],
    n_folds: int = 5,
    seed: int = 42,
    groups: Optional[Sequence[int]] = None,
) -> List[List[int]]:
    """Deterministic stratified (and optionally group-aware) K-fold index split."""
    import random as _rnd

    rng = _rnd.Random(int(seed))
    folds: List[List[int]] = [[] for _ in range(n_folds)]

    if groups is None:
        by_cls: Dict[str, List[int]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            by_cls[str(lbl)].append(idx)
        for cls in sorted(by_cls.keys()):
            idxs = by_cls[cls]
            rng.shuffle(idxs)
            for pos, idx in enumerate(idxs):
                folds[pos % n_folds].append(idx)
        return folds

    # Group-aware stratified split (keeps all patches from same image in one fold)
    grp_members: Dict[int, List[int]] = defaultdict(list)
    grp_label: Dict[int, str] = {}
    for idx, (g, lbl) in enumerate(zip(groups, labels)):
        grp_members[int(g)].append(idx)
        grp_label[int(g)] = str(lbl)

    by_cls_grp: Dict[str, List[int]] = defaultdict(list)
    for g in sorted(grp_members.keys()):
        by_cls_grp[grp_label[g]].append(g)

    for cls in sorted(by_cls_grp.keys()):
        gs = by_cls_grp[cls]
        rng.shuffle(gs)
        for pos, g in enumerate(gs):
            folds[pos % n_folds].extend(grp_members[g])
    return folds


def linear_probe_cv_auc(
    X: Any,
    y: Sequence[str],
    *,
    n_folds: int = 5,
    l2_reg: float = 1.0,
    seed: int = 42,
    groups: Optional[Sequence[int]] = None,
) -> Optional[float]:
    """5-fold stratified L2-regularized linear probe ROC-AUC (binary or OvR macro)."""
    if np is None:
        return None
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] != len(y):
        return None
    y_list = [str(v) for v in y]
    counts = Counter(y_list)
    classes = sorted(counts.keys())
    if len(classes) < 2:
        return None

    min_cls_count = min(counts.values())
    if groups is not None:
        grp_cls = {int(g): str(lbl) for g, lbl in zip(groups, y_list)}
        min_cls_count = min(Counter(grp_cls.values()).values())
    k_folds = min(int(n_folds), min_cls_count)
    if k_folds < 2:
        return None

    folds = _stratified_kfold_indices(y_list, n_folds=k_folds, seed=seed, groups=groups)
    n, d = X_arr.shape
    eye_d = np.eye(d + 1, dtype=np.float64) * float(l2_reg)
    eye_d[-1, -1] = 1e-6  # unpenalized intercept

    def _fit_predict_binary(pos_cls: str) -> float:
        oof_scores = np.zeros(n, dtype=np.float64)
        y_bin = np.array([1.0 if lbl == pos_cls else 0.0 for lbl in y_list], dtype=np.float64)
        for f_idx in range(k_folds):
            val_idx = folds[f_idx]
            if not val_idx:
                continue
            val_set = set(val_idx)
            tr_idx = [i for i in range(n) if i not in val_set]
            if not tr_idx:
                continue
            X_tr = X_arr[tr_idx]
            X_va = X_arr[val_idx]
            mu = X_tr.mean(axis=0)
            sd = X_tr.std(axis=0)
            sd = np.where(sd < 1e-8, 1.0, sd)
            X_tr_n = np.hstack([(X_tr - mu) / sd, np.ones((len(tr_idx), 1), dtype=np.float64)])
            X_va_n = np.hstack([(X_va - mu) / sd, np.ones((len(val_idx), 1), dtype=np.float64)])
            # Ridge regression closed-form linear probe
            A = X_tr_n.T @ X_tr_n + eye_d
            b = X_tr_n.T @ y_bin[tr_idx]
            w = np.linalg.solve(A, b)
            oof_scores[val_idx] = X_va_n @ w
        return _roc_auc_binary([int(v) for v in y_bin], oof_scores.tolist())

    if len(classes) == 2:
        return round(_fit_predict_binary(classes[1]), 4)

    aucs = [_fit_predict_binary(c) for c in classes]
    return round(sum(aucs) / float(len(aucs)), 4)


def discrete_nmi(u: Sequence[Any], v: Sequence[Any]) -> float:
    """Normalized Mutual Information NMI(U; V) = I(U; V) / sqrt(H(U) * H(V)) in [0, 1]."""
    n = min(len(u), len(v))
    if n <= 1:
        return 0.0
    cu: Counter = Counter()
    cv: Counter = Counter()
    cuv: Counter = Counter()
    for a, b in zip(u, v):
        sa, sb = str(a), str(b)
        cu[sa] += 1
        cv[sb] += 1
        cuv[(sa, sb)] += 1
    if len(cu) <= 1 or len(cv) <= 1:
        return 0.0
    inv_n = 1.0 / float(n)
    hu = -sum((c * inv_n) * math.log(c * inv_n) for c in cu.values() if c > 0)
    hv = -sum((c * inv_n) * math.log(c * inv_n) for c in cv.values() if c > 0)
    if hu <= 1e-12 or hv <= 1e-12:
        return 0.0
    mi = 0.0
    for (a, b), cab in cuv.items():
        pab = cab * inv_n
        pa = cu[a] * inv_n
        pb = cv[b] * inv_n
        mi += pab * math.log(pab / (pa * pb))
    nmi = mi / math.sqrt(hu * hv)
    return float(max(0.0, min(1.0, nmi)))


def _cluster_features_kmeans(X: Any, n_clusters: int = 8, n_iter: int = 15) -> List[int]:
    """Deterministic lightweight NumPy k-means for NMI(visual_18d; target)."""
    X_arr = np.asarray(X, dtype=np.float64)
    n = X_arr.shape[0]
    if n <= 1:
        return [0] * n
    k = min(max(2, int(n_clusters)), n)
    mu = X_arr.mean(axis=0)
    sd = X_arr.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xn = (X_arr - mu) / sd

    # Deterministic spread initialization along first principal-like axis (feature sum)
    order = np.argsort(Xn.sum(axis=1))
    init_idx = [int(order[int(round(i * (n - 1) / float(k - 1)))]) for i in range(k)]
    centers = Xn[init_idx].copy()
    assign = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        # Squared Euclidean distance (n, k)
        dists = ((Xn[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_assign = np.argmin(dists, axis=1)
        if np.array_equal(new_assign, assign):
            break
        assign = new_assign
        for c in range(k):
            mask = assign == c
            if np.any(mask):
                centers[c] = Xn[mask].mean(axis=0)
    return assign.tolist()


def audit_anti_fingerprint(
    rows: Sequence[Dict[str, Any]],
    *,
    sample_n: int = 400,
    min_group: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """G9 Cross-Renderer Anti-Fingerprinting & G6 FFT HF/MF IQR audit.

    Computes:
      - Fast CPU 18-D visual features (from local images or precomputed `row["visual_18d"]`)
      - 5-fold linear probe AUC:
          * printed `generator` (<= 0.75 P0 / <= 0.65 P1)
          * `hw_sim` vs `real_hw` (<= 0.82 P0 / <= 0.72 P1)
          * `neg_control` (<= 0.60 P0)
          * `layer_mask` (<= 0.60 P0)
      - `NMI(visual_18d; domain|generator|layer_mask|neg_control)` (<= 0.15 P0)
      - `NMI(generator; labels)` (<= 0.10 P0)
      - Lightweight Patch-16 crop probe AUC (<= 0.80 P0 / <= 0.72 P1)
      - G6 FFT `HF/MF` IQR (>= 0.15)
    """
    if np is None:
        return {
            "enabled": False,
            "error": "numpy_unavailable",
            "p0_pass": True,
            "p0_violations": [],
            "p1_warnings": [],
        }

    row_list = list(rows)
    n_total = len(row_list)
    if n_total == 0:
        return {
            "enabled": True,
            "n_rows": 0,
            "n_visual_extracted": 0,
            "p0_pass": True,
            "p0_violations": [],
            "p1_warnings": [],
        }

    # Stratified subsample up to sample_n by (domain, generator) so all groups are represented
    if n_total > sample_n:
        import random as _rnd

        rng = _rnd.Random(int(seed))
        buckets: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        for i, r in enumerate(row_list):
            dom = infer_domain(r)
            gen = str(r.get("generator") or "unknown").strip().lower()
            buckets[(dom, gen)].append(i)
        chosen_idx: List[int] = []
        keys = sorted(buckets.keys())
        per_b = max(1, sample_n // max(1, len(keys)))
        leftover: List[int] = []
        for k in keys:
            idxs = buckets[k]
            rng.shuffle(idxs)
            chosen_idx.extend(idxs[:per_b])
            leftover.extend(idxs[per_b:])
        if len(chosen_idx) < sample_n and leftover:
            rng.shuffle(leftover)
            chosen_idx.extend(leftover[: sample_n - len(chosen_idx)])
        chosen_idx = sorted(chosen_idx[:sample_n])
    else:
        chosen_idx = list(range(n_total))

    vis_rows: List[Tuple[int, Dict[str, Any], List[float]]] = []
    patch_X: List[List[float]] = []
    patch_gen_printed: List[str] = []
    patch_grp_printed: List[int] = []
    patch_hw_X: List[List[float]] = []
    patch_hw_y: List[str] = []
    patch_hw_grp: List[int] = []

    for idx in chosen_idx:
        r = row_list[idx]
        dom = infer_domain(r)
        gen = str(r.get("generator") or "unknown").strip().lower()

        feat18: Optional[List[float]] = None
        raw_v18 = r.get("visual_18d")
        if isinstance(raw_v18, (list, tuple)) and len(raw_v18) == 18:
            try:
                feat18 = [float(x) for x in raw_v18]
            except (TypeError, ValueError):
                feat18 = None

        img_path = r.get("image") or r.get("image_path")
        arr_cache = None
        if feat18 is None and img_path:
            arr_cache = _load_gray_float_array(img_path, max_dim=512)
            if arr_cache is not None:
                feat18 = extract_visual_18d_features(arr_cache)

        if feat18 is not None:
            vis_rows.append((idx, r, feat18))

        # Patch-16 features (precomputed or extracted from image)
        p_descs: List[List[float]] = []
        raw_p16 = r.get("patch16_features")
        if isinstance(raw_p16, list) and raw_p16:
            if isinstance(raw_p16[0], (list, tuple)):
                p_descs = [[float(x) for x in vec] for vec in raw_p16]
            else:
                p_descs = [[float(x) for x in raw_p16]]
        elif arr_cache is not None:
            p_descs = extract_patch16_descriptors(arr_cache, n_patches=8)
        elif img_path and feat18 is not None:
            p_descs = extract_patch16_descriptors(img_path, n_patches=8)

        if p_descs:
            if dom in PRINTED_DOMAINS and gen and gen != "unknown":
                for vec in p_descs:
                    patch_X.append(vec)
                    patch_gen_printed.append(gen)
                    patch_grp_printed.append(idx)
            if dom == "hw_sim" or dom in REAL_HW_DOMAINS:
                hw_lbl = "hw_sim" if dom == "hw_sim" else "real_hw"
                for vec in p_descs:
                    patch_hw_X.append(vec)
                    patch_hw_y.append(hw_lbl)
                    patch_hw_grp.append(idx)

    p0_violations: List[Dict[str, Any]] = []
    p1_warnings: List[Dict[str, Any]] = []
    probes: Dict[str, Any] = {}

    def _run_probe(
        name: str,
        subset: List[Tuple[List[float], str]],
        p0_thresh: float,
        p1_thresh: Optional[float] = None,
    ) -> Optional[float]:
        cnts = Counter(lbl for _, lbl in subset)
        valid_classes = {c for c, n_c in cnts.items() if n_c >= int(min_group)}
        filtered = [(x, lbl) for x, lbl in subset if lbl in valid_classes]
        if len(valid_classes) < 2:
            probes[name] = {
                "evaluated": False,
                "reason": "insufficient_classes_or_samples",
                "class_counts": dict(cnts),
            }
            return None
        X_sub = [x for x, _ in filtered]
        y_sub = [lbl for _, lbl in filtered]
        auc = linear_probe_cv_auc(X_sub, y_sub, n_folds=5, seed=seed)
        probes[name] = {
            "evaluated": auc is not None,
            "auc": auc,
            "p0_threshold": p0_thresh,
            "p1_threshold": p1_thresh,
            "n_samples": len(filtered),
            "class_counts": dict(Counter(y_sub)),
            "p0_pass": (auc is None) or (auc <= p0_thresh),
        }
        if auc is not None:
            if auc > p0_thresh:
                p0_violations.append({
                    "code": f"g9_{name}_auc_p0",
                    "probe": name,
                    "auc": auc,
                    "threshold": p0_thresh,
                    "message": (
                        f"[P0-Manifest CI] G9 18-D linear probe `{name}` AUC = {auc:.4f} "
                        f"(> {p0_thresh:.2f} P0 ceiling)."
                    ),
                })
            elif p1_thresh is not None and auc > p1_thresh:
                p1_warnings.append({
                    "code": f"g9_{name}_auc_p1",
                    "probe": name,
                    "auc": auc,
                    "threshold": p1_thresh,
                    "message": (
                        f"[P1] G9 18-D linear probe `{name}` AUC = {auc:.4f} "
                        f"(> {p1_thresh:.2f} P1 target)."
                    ),
                })
        return auc

    # 1. Printed generator 18-D linear probe
    printed_gen_sub = [
        (f18, str(r.get("generator") or "unknown").strip().lower())
        for _, r, f18 in vis_rows
        if infer_domain(r) in PRINTED_DOMAINS and str(r.get("generator") or "").strip()
    ]
    _run_probe("printed_generator", printed_gen_sub, G9_PRINTED_GEN_AUC_P0, G9_PRINTED_GEN_AUC_P1)

    # 2. hw_sim vs real_hw 18-D linear probe
    hw_sub = [
        (f18, "hw_sim" if infer_domain(r) == "hw_sim" else "real_hw")
        for _, r, f18 in vis_rows
        if infer_domain(r) == "hw_sim" or infer_domain(r) in REAL_HW_DOMAINS
    ]
    _run_probe("hw_sim_vs_real_hw", hw_sub, G9_HW_SIM_VS_REAL_AUC_P0, G9_HW_SIM_VS_REAL_AUC_P1)

    # 3. neg_control 18-D linear probe
    nc_sub = [
        (f18, "neg_control" if infer_domain(r) == "neg_control" else "music")
        for _, r, f18 in vis_rows
    ]
    _run_probe("neg_control", nc_sub, G9_NEG_CONTROL_AUC_P0, None)

    # 4. layer_mask 18-D linear probe
    lm_sub = [
        (f18, str(r.get("layer_mask")))
        for _, r, f18 in vis_rows
        if r.get("layer_mask") is not None
    ]
    _run_probe("layer_mask", lm_sub, G9_LAYER_MASK_AUC_P0, None)

    # 5. Lightweight Patch-16 crop probe (group-aware 5-fold CV)
    patch16_results: Dict[str, Any] = {"evaluated": False, "max_auc": None, "probes": {}}
    patch_aucs: List[float] = []
    for p_name, pX, py, pg in (
        ("printed_generator", patch_X, patch_gen_printed, patch_grp_printed),
        ("hw_sim_vs_real_hw", patch_hw_X, patch_hw_y, patch_hw_grp),
    ):
        if pX:
            grp_cls = {int(g): lbl for g, lbl in zip(pg, py)}
            g_cnts = Counter(grp_cls.values())
            valid_c = {c for c, n_c in g_cnts.items() if n_c >= int(min_group)}
            if len(valid_c) >= 2:
                f_idx = [i for i, lbl in enumerate(py) if lbl in valid_c]
                auc_p16 = linear_probe_cv_auc(
                    [pX[i] for i in f_idx],
                    [py[i] for i in f_idx],
                    n_folds=5,
                    seed=seed,
                    groups=[pg[i] for i in f_idx],
                )
                patch16_results["probes"][p_name] = {
                    "auc": auc_p16,
                    "n_patches": len(f_idx),
                    "n_images": len({pg[i] for i in f_idx}),
                }
                if auc_p16 is not None:
                    patch_aucs.append(auc_p16)
    if patch_aucs:
        max_p16_auc = round(max(patch_aucs), 4)
        patch16_results["evaluated"] = True
        patch16_results["max_auc"] = max_p16_auc
        patch16_results["p0_threshold"] = G9_PATCH16_AUC_P0
        patch16_results["p1_threshold"] = G9_PATCH16_AUC_P1
        patch16_results["p0_pass"] = max_p16_auc <= G9_PATCH16_AUC_P0
        if max_p16_auc > G9_PATCH16_AUC_P0:
            p0_violations.append({
                "code": "g9_patch16_auc_p0",
                "auc": max_p16_auc,
                "threshold": G9_PATCH16_AUC_P0,
                "message": (
                    f"[P0-Manifest CI] G9 Patch-16 crop probe AUC = {max_p16_auc:.4f} "
                    f"(> {G9_PATCH16_AUC_P0:.2f} P0 ceiling)."
                ),
            })
        elif max_p16_auc > G9_PATCH16_AUC_P1:
            p1_warnings.append({
                "code": "g9_patch16_auc_p1",
                "auc": max_p16_auc,
                "threshold": G9_PATCH16_AUC_P1,
                "message": (
                    f"[P1] G9 Patch-16 crop probe AUC = {max_p16_auc:.4f} "
                    f"(> {G9_PATCH16_AUC_P1:.2f} P1 target)."
                ),
            })

    # 6. NMI(visual_18d; domain | generator | layer_mask | neg_control) <= 0.15 P0
    nmi_vis_targets: Dict[str, float] = {}
    if len(vis_rows) >= max(8, int(min_group)):
        X_all = np.asarray([f18 for _, _, f18 in vis_rows], dtype=np.float64)
        k_clust = min(12, max(4, len(vis_rows) // 10))
        clusters = _cluster_features_kmeans(X_all, n_clusters=k_clust)

        target_extractors = {
            "domain": [infer_domain(r) for _, r, _ in vis_rows],
            "generator": [str(r.get("generator") or "unknown").strip().lower() for _, r, _ in vis_rows],
            "layer_mask": [str(r.get("layer_mask", "none")) for _, r, _ in vis_rows],
            "neg_control": ["neg_control" if infer_domain(r) == "neg_control" else "music" for _, r, _ in vis_rows],
        }
        for tname, tvals in target_extractors.items():
            tcnt = Counter(tvals)
            if sum(1 for c in tcnt.values() if c >= int(min_group)) >= 2:
                nmi_val = round(discrete_nmi(clusters, tvals), 4)
                nmi_vis_targets[tname] = nmi_val
                if nmi_val > G9_NMI_VISUAL_18D_P0:
                    p0_violations.append({
                        "code": f"g9_nmi_visual_18d_{tname}_p0",
                        "target": tname,
                        "nmi": nmi_val,
                        "threshold": G9_NMI_VISUAL_18D_P0,
                        "message": (
                            f"[P0-Manifest CI] G9 NMI(visual_18d; {tname}) = {nmi_val:.4f} "
                            f"(> {G9_NMI_VISUAL_18D_P0:.2f} P0 ceiling)."
                        ),
                    })

    # 7. NMI(generator; labels) <= 0.10 P0 (evaluated on all rows with generator)
    nmi_gen_labels: Dict[str, float] = {}
    gen_rows = [r for r in row_list if str(r.get("generator") or "").strip()]
    if len(gen_rows) >= max(8, int(min_group) * 2):
        gens = [str(r.get("generator") or "").strip().lower() for r in gen_rows]
        if sum(1 for c in Counter(gens).values() if c >= int(min_group)) >= 2:
            for lbl_field in ("era", "tier", "style", "purpose", "orientation"):
                lvals = [str(r.get(lbl_field) or "unknown").strip().lower() for r in gen_rows]
                if sum(1 for c in Counter(lvals).values() if c >= int(min_group)) >= 2:
                    nmi_gl = round(discrete_nmi(gens, lvals), 4)
                    nmi_gen_labels[lbl_field] = nmi_gl
                    if nmi_gl > G9_NMI_GEN_LABELS_P0:
                        p0_violations.append({
                            "code": f"g9_nmi_generator_{lbl_field}_p0",
                            "label": lbl_field,
                            "nmi": nmi_gl,
                            "threshold": G9_NMI_GEN_LABELS_P0,
                            "message": (
                                f"[P0-Manifest CI] G9 NMI(generator; {lbl_field}) = {nmi_gl:.4f} "
                                f"(> {G9_NMI_GEN_LABELS_P0:.2f} P0 ceiling)."
                            ),
                        })

    # 8. G6 FFT HF/MF IQR (>= 0.15)
    hf_mf_vals = [f18[17] for _, _, f18 in vis_rows]
    if len(hf_mf_vals) >= 4:
        q25, q50, q75 = [float(x) for x in np.percentile(hf_mf_vals, (25.0, 50.0, 75.0))]
        iqr = round(q75 - q25, 4)
        g6_pass = iqr >= G6_FFT_HF_MF_IQR_MIN
        g6_fft_iqr: Dict[str, Any] = {
            "evaluated": True,
            "n_samples": len(hf_mf_vals),
            "q25": round(q25, 4),
            "q50": round(q50, 4),
            "q75": round(q75, 4),
            "iqr": iqr,
            "threshold": G6_FFT_HF_MF_IQR_MIN,
            "pass": g6_pass,
        }
        if not g6_pass:
            p1_warnings.append({
                "code": "g6_fft_hf_mf_iqr_low",
                "iqr": iqr,
                "threshold": G6_FFT_HF_MF_IQR_MIN,
                "message": (
                    f"[P1] G6 FFT HF/MF IQR is {iqr:.4f} "
                    f"(< {G6_FFT_HF_MF_IQR_MIN:.2f} spectral diversity floor)."
                ),
            })
    else:
        g6_fft_iqr = {"evaluated": False, "n_samples": len(hf_mf_vals), "pass": True}

    return {
        "enabled": True,
        "n_rows": n_total,
        "n_visual_extracted": len(vis_rows),
        "p0_pass": len(p0_violations) == 0,
        "p0_violation_count": len(p0_violations),
        "p0_violations": p0_violations,
        "p1_warning_count": len(p1_warnings),
        "p1_warnings": p1_warnings,
        "probes_18d": probes,
        "patch16_probe": patch16_results,
        "nmi_visual_18d": nmi_vis_targets,
        "nmi_generator_labels": nmi_gen_labels,
        "g6_fft_hf_mf_iqr": g6_fft_iqr,
    }


def audit_rows(
    rows: Iterable[Dict[str, Any]],
    name: str = "manifest",
    read_image_dims: bool = False,
    *,
    p_on: float = 0.0,
    min_distribution_rows: int = 20,
    require_v3_schema: bool = False,
    require_bekern_full: bool = False,
    require_legal_chain: bool = False,
    tier1_only: bool = False,
    joint_coverage_mode: str = "warn",
    min_joint_rows: int = DEFAULT_MIN_JOINT_ROWS,
    v5_10d: bool = False,
    v6_micro_mode: str = "warn",
    knob_entropy: bool = False,
    knob_entropy_min_rows: int = MICRO_V6_MIN_ENTROPY_ROWS,
    anti_fingerprint: bool = False,
    anti_fingerprint_sample_n: int = 400,
    anti_fingerprint_min_group: int = 10,
    check_v65: bool = False,
    check_pixels: bool = True,
    pixel_sample_n: int = 200,
    canon_sample_n: int = 500,
    eval_blocklist_re: Optional[re.Pattern[str]] = None,
    vault60_blocklist: Optional[Dict[str, Any]] = None,
    variance_stats: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Audit an iterable of manifest row dicts against VARIANCE.md v3/v4 (Axes 1-6 + Joint Coverage)."""
    row_list = list(rows)
    total = len(row_list)
    bl_re = eval_blocklist_re or _DEFAULT_EVAL_BLOCKLIST_RE
    v60_bl = vault60_blocklist if vault60_blocklist is not None else _DEFAULT_VAULT60_BLOCKLIST
    bekern_cache: Dict[str, Optional[str]] = {}
    jc_mode = str(joint_coverage_mode or "warn").strip().lower()
    if jc_mode not in ("off", "warn", "strict"):
        jc_mode = "warn"
    v6_mode = str(v6_micro_mode or "warn").strip().lower()
    if v6_mode not in ("off", "warn", "strict"):
        v6_mode = "warn"

    v5_acc = None
    if v5_10d:
        try:
            from variance_v5_10d import Variance10DAccumulator
        except ImportError:
            import sys as _sys
            _here = str(Path(__file__).resolve().parent)
            if _here not in _sys.path:
                _sys.path.insert(0, _here)
            from variance_v5_10d import Variance10DAccumulator
        v5_acc = Variance10DAccumulator(min_joint_rows=min_joint_rows)

    composer_counts: Counter = Counter()
    work_counts: Counter = Counter()
    domain_counts: Counter = Counter()
    era_counts: Counter = Counter()
    real_hw_era_counts: Counter = Counter()
    synth_hw_era_counts: Counter = Counter()
    tier_counts: Counter = Counter()
    style_counts: Counter = Counter()
    purpose_counts: Counter = Counter()
    orientation_counts: Counter = Counter()
    photo_counts: Counter = Counter()
    domain_photo_counts: Dict[str, Counter] = defaultdict(Counter)
    archive_counts: Counter = Counter()
    dpi_bucket_counts: Counter = Counter()
    notation_tail_counts: Counter = Counter()
    provenance_present: Counter = Counter()

    # VARIANCE.md v4 Joint-Coverage & Structural trackers
    staff_band_counts: Counter = Counter()
    tier_nst_mismatch_count = 0
    tier_nst_mismatch_samples: List[str] = []
    hw_sim_percussion_fallback_count = 0
    hw_sim_percussion_fallback_samples: List[str] = []
    v4_primitive_counts: Counter = Counter()
    multirest_bucket_counts: Counter = Counter()
    matrix_staff_x_ori: Dict[str, Counter] = defaultdict(Counter)
    matrix_staff_x_mod: Dict[str, Counter] = defaultdict(Counter)
    matrix_mod_x_cap: Dict[str, Counter] = defaultdict(Counter)
    v4_triple_counts: Counter = Counter()
    hw_meta_rows = 0
    hw_meta_subera: Counter = Counter()
    hw_meta_implement: Counter = Counter()
    hw_meta_substrate: Counter = Counter()
    hw_meta_binding: Counter = Counter()
    hw_meta_tablet_stylus = 0
    hw_meta_rehearsal_marks = 0
    capture_profile_counts: Counter = Counter()
    binding_mode_counts: Counter = Counter()
    multiling_lyr_by_domain: Dict[str, Dict[str, Any]] = {
        "printed": {"sys_lyr_pages": 0, "nonlatin_pages": 0, "tags": Counter()},
        "hw_sim": {"sys_lyr_pages": 0, "nonlatin_pages": 0, "tags": Counter()},
        "real_hw": {"sys_lyr_pages": 0, "nonlatin_pages": 0, "tags": Counter()},
    }

    # VARIANCE.md §2.1 10x Font Diversity trackers (font_diversity_v4, printed rows)
    printed_music_font_counts: Counter = Counter()
    printed_text_font_counts: Counter = Counter()
    printed_distinctive_music_rows = 0
    printed_distinctive_text_rows = 0

    # Per-row P0 violation trackers
    license_ok = 0
    license_bad = 0
    art4_private_train_rows = 0
    art4_slug_counts: Counter = Counter()
    license_counts: Counter = Counter()
    violation_reasons: Counter = Counter()
    legal_chain_fail_count = 0
    legal_chain_samples: List[str] = []
    eval_leak_count = 0
    eval_leak_samples: List[str] = []
    pre_engraved_mislabel_count = 0
    pre_engraved_samples: List[str] = []
    invalid_dims_count = 0
    max_width_exceeded_count = 0
    staff_space_raw_fail_count = 0
    staff_space_1024_fail_count = 0
    double_deg_count = 0
    do_archival_hw_count = 0
    photo_missing_marker_count = 0
    photo_not_jpg_count = 0
    clean_false_marker_count = 0
    neg_control_bad_bekerns_count = 0
    neg_control_bad_mask_count = 0
    harm_leak_count = 0
    harm_leak_samples: List[str] = []
    unicode_non_nfc_count = 0
    unicode_non_nfc_samples: List[str] = []
    sys_lyr_pages = 0
    nonlatin_sys_lyr_pages = 0
    nonlatin_script_counts: Counter = Counter()
    printed_bekern_pages = 0
    printed_harm_pages = 0
    l3_bad_mask_count = 0
    l3_mask15_incomplete_count = 0
    l3_schema_full_leak_count = 0
    pre_bekern_full_l3_poison_count = 0
    pre_bekern_full_l3_poison_samples: List[str] = []
    non_bekern_full_count = 0
    non_bekern_full_samples: List[str] = []
    l3_oov_count = 0
    l3_fsa_fail_count = 0
    l3_tok_overflow_count = 0
    l3_decorative_text_count = 0
    alignment_fail_count = 0
    pseudo_recursive_count = 0
    pseudo_mtp_fail_count = 0
    pseudo_logprob_fail_count = 0
    v3_schema_fail_count = 0
    v3_schema_samples: List[str] = []
    jpeg_q_low_count = 0
    jpeg_q_total = 0
    bekern_pages_total = 0
    multirest_inline_bar_rest_rows = 0
    multirest_inline_bar_rest_samples: List[str] = []
    multirest_uncollapsed_tail_rows = 0
    multirest_uncollapsed_tail_samples: List[str] = []

    # Cross-split & strip overlap trackers
    group_splits: Dict[str, Set[str]] = defaultdict(set)
    dhash_splits: Dict[str, Set[str]] = defaultdict(set)
    dhash_by_split: Dict[str, Set[str]] = defaultdict(set)
    strip_splits: Dict[str, Set[str]] = defaultdict(set)
    strip_page_counts: Counter = Counter()

    # Variance stats (can come from explicit dict or row-level summary metadata)
    var_ratios: List[float] = []
    within_std_ratios: List[float] = []
    if variance_stats:
        if "variance_ratio" in variance_stats and variance_stats["variance_ratio"] is not None:
            var_ratios.append(float(variance_stats["variance_ratio"]))
        if "within_page_std_ratio" in variance_stats and variance_stats["within_page_std_ratio"] is not None:
            within_std_ratios.append(float(variance_stats["within_page_std_ratio"]))

    prov_fields = (
        "era_bucket",
        "instrumentation_tier",
        "style_bucket",
        "purpose_bucket",
        "orientation",
        "license",
        "archive",
        "photo_or_clean",
    )

    for idx, row in enumerate(row_list):
        domain = infer_domain(row)
        domain_counts[domain] += 1

        comp_key, comp_raw = extract_composer(row)
        if domain != "neg_control":
            composer_counts[comp_key] += 1

        work_id = extract_work_id(row)
        if domain != "neg_control":
            work_counts[work_id] += 1

        era = infer_era(row, comp_key, comp_raw)
        era_counts[era] += 1
        if domain in REAL_HW_DOMAINS:
            real_hw_era_counts[era] += 1
        elif domain in SYNTH_HW_DOMAINS:
            synth_hw_era_counts[era] += 1

        tier = infer_instrumentation_tier(row)
        tier_counts[tier] += 1

        style = infer_style_bucket(row, era)
        style_counts[style] += 1

        purpose = infer_purpose_bucket(row, tier)
        purpose_counts[purpose] += 1

        orientation = infer_orientation(row, read_image_dims=read_image_dims)
        orientation_counts[orientation] += 1

        p_or_c = infer_photo_or_clean(row)
        photo_counts[p_or_c] += 1
        domain_photo_counts[domain][p_or_c] += 1

        arch = str(row.get("archive") or row.get("archive_source") or row.get("source") or "unknown")
        archive_counts[arch] += 1

        # Axis 2: §2.1 10x Font Diversity tracking (printed rows)
        if domain == "printed":
            raw_mfont = _get_field(row, "music_font", "font", "engraving_font", "smufl_font")
            if raw_mfont is not None:
                mfont = str(raw_mfont).strip()
                if mfont and mfont.lower() not in ("unknown", "none", "null"):
                    printed_music_font_counts[mfont] += 1
                    m_tier = str(_get_field(row, "music_font_tier", "font_tier") or "").strip().lower()
                    if m_tier in ("distinctive", "morphed") or (
                        not m_tier and bool(_DISTINCTIVE_MUSIC_FONT_RE.search(mfont))
                    ):
                        printed_distinctive_music_rows += 1
            raw_tfont = _get_field(row, "text_font", "lyric_font", "title_font")
            if raw_tfont is not None:
                tfont = str(raw_tfont).strip()
                if tfont and tfont.lower() not in ("unknown", "none", "null"):
                    printed_text_font_counts[tfont] += 1
                    t_tier = str(_get_field(row, "text_font_tier") or "").strip().lower()
                    if t_tier == "distinctive":
                        printed_distinctive_text_rows += 1

        # Axis 6: License & quarantine & 20c-PD (3-Tier Policy)
        ok, reason = check_license_compliance(row)
        if ok:
            license_ok += 1
            license_counts[reason] += 1
            if reason.startswith("ART4_FAIR_USE_PRIVATE_TRAIN:"):
                art4_private_train_rows += 1
                art4_slug_counts[reason.split(":", 1)[1]] += 1
        else:
            license_bad += 1
            violation_reasons[reason] += 1
            license_counts[f"NON_COMPLIANT:{reason}"] += 1

        # Axis 6: Opt-in Legal Chain-of-Custody gate
        if require_legal_chain:
            lc_errs = validate_legal_chain(row)
            if lc_errs:
                legal_chain_fail_count += 1
                if len(legal_chain_samples) < 10:
                    legal_chain_samples.append(f"row {idx}:{','.join(lc_errs[:4])}")

        # Axis 6: EvalBlocklist leakage (including sealed NorthStar-Vault-60 for ALL domains incl. neg_control)
        vault_hit = check_vault60_blocklist(row, v60_bl)
        if vault_hit:
            eval_leak_count += 1
            if len(eval_leak_samples) < 10:
                eval_leak_samples.append(f"row {idx}:{vault_hit}")
        elif domain != "neg_control":
            eval_hit = check_eval_blocklist(row, bl_re)
            if eval_hit:
                eval_leak_count += 1
                if len(eval_leak_samples) < 10:
                    eval_leak_samples.append(f"row {idx}:{eval_hit}")

        # Axis 6: v3 Canonical Row Schema
        if require_v3_schema:
            s_errs = validate_v3_row_schema(row)
            if s_errs:
                v3_schema_fail_count += 1
                if len(v3_schema_samples) < 10:
                    v3_schema_samples.append(f"row {idx}:{','.join(s_errs[:4])}")

        # Axis 2: pre_engraved mislabel check
        pe_err = check_pre_engraved_consistency(row, domain)
        if pe_err:
            pre_engraved_mislabel_count += 1
            if len(pre_engraved_samples) < 10:
                pre_engraved_samples.append(f"row {idx}:{pe_err}")

        # Axis 2 & 4: Dims, max_width, staff_space, DPI, JPEG q
        w = row.get("width")
        h = row.get("height")
        if w is not None or h is not None:
            if not isinstance(w, (int, float)) or not isinstance(h, (int, float)) or w <= 0 or h <= 0:
                invalid_dims_count += 1
            elif w > MAX_WIDTH_PX:
                max_width_exceeded_count += 1

        sp_raw = _get_field(row, "min_staff_space_px", "staff_space_px")
        sp_1024 = _get_field(row, "sp_at_1024", "staff_space_at_1024", "sp1024")
        if isinstance(sp_raw, (int, float)):
            if sp_raw < MIN_STAFF_SPACE_RAW_PX:
                staff_space_raw_fail_count += 1
            if (
                sp_1024 is None
                and isinstance(w, (int, float))
                and isinstance(h, (int, float))
                and max(w, h) > 1024
            ):
                sp_1024_est = float(sp_raw) * (1024.0 / float(max(w, h)))
                if sp_1024_est < MIN_STAFF_SPACE_1024_PX:
                    staff_space_1024_fail_count += 1
        if isinstance(sp_1024, (int, float)) and sp_1024 < MIN_STAFF_SPACE_1024_PX:
            staff_space_1024_fail_count += 1

        dpi = _get_field(row, "dpi")
        if isinstance(dpi, (int, float)) and dpi > 0:
            if dpi > 300:
                dpi_bucket_counts[">300"] += 1
            elif dpi >= 250:
                dpi_bucket_counts["250-300"] += 1
            elif dpi >= 190:
                dpi_bucket_counts["190-240"] += 1
            elif dpi >= 150:
                dpi_bucket_counts["150-185"] += 1
            elif dpi >= 115:
                dpi_bucket_counts["115-145"] += 1
            else:
                dpi_bucket_counts["<115"] += 1

        jq = _get_field(row, "jpeg_quality", "jpeg_q")
        if isinstance(jq, (int, float)):
            jpeg_q_total += 1
            if jq < 65:
                jpeg_q_low_count += 1

        # Axis 4.2: Double-degradation & `*_photo.jpg` / `_PRE_DEGRADED_RE` consistency
        img_path = get_image_path(row)
        img_name = Path(img_path).name if img_path else ""
        if _get_field(row, "double_degraded") or (img_name and _DOUBLE_DEG_NAME_RE.search(img_name)):
            double_deg_count += 1
        if row.get("do_archival") and (domain in REAL_HW_DOMAINS or domain in SYNTH_HW_DOMAINS):
            do_archival_hw_count += 1

        explicit_cap = None
        for ck in ("capture", "photo_or_clean", "variation"):
            cv = row.get(ck)
            if isinstance(cv, str) and cv.strip():
                low_c = cv.strip().lower()
                if "photo" in low_c:
                    explicit_cap = "photo"
                    break
                if "clean" in low_c or "scan" in low_c:
                    explicit_cap = "clean"
                    break

        if img_name:
            matches_pre_deg = bool(_PRE_DEGRADED_RE.search(img_name))
            if explicit_cap == "photo":
                if not matches_pre_deg:
                    photo_missing_marker_count += 1
                is_offline_photo = bool(
                    row.get("capture") == "photo"
                    or _get_field(row, "offline_degraded", "degraded")
                    or "photo-degrade" in str(row.get("generator") or "").lower()
                    or "photo_degrade" in str(row.get("generator") or "").lower()
                )
                if is_offline_photo and not PHOTO_JPG_SUFFIX_RE.search(img_name):
                    photo_not_jpg_count += 1
            elif explicit_cap == "clean":
                if matches_pre_deg:
                    clean_false_marker_count += 1

        # Axis 1.4: neg_control row hygiene
        bekerns = row.get("bekerns")
        lmask = row.get("layer_mask")
        if domain == "neg_control":
            if bekerns is not None and bekerns != []:
                neg_control_bad_bekerns_count += 1
            if lmask is not None and lmask != 15:
                neg_control_bad_mask_count += 1

        # Axis 1.4: <harm> rate & regex leaks
        harm_spans = extract_harm_spans(row, bekern_cache=bekern_cache)
        for hs in harm_spans:
            herr = validate_harm_span(hs)
            if herr:
                harm_leak_count += 1
                if len(harm_leak_samples) < 10:
                    harm_leak_samples.append(f"row {idx}:{herr}")

        l3c_raw = _get_field(row, "layer3_counts")
        l3c = l3c_raw if isinstance(l3c_raw, dict) else {}
        if domain == "printed":
            has_harm_meta = ("has_harm" in row) or isinstance(l3c_raw, dict)
            has_resolved_bk = False
            if not has_harm_meta and isinstance(bekerns, list) and len(bekerns) > 0:
                for sys_entry in bekerns:
                    sys_txt = resolve_bekern_entry(sys_entry, cache=bekern_cache)
                    if isinstance(sys_txt, str) and sys_txt:
                        has_resolved_bk = True
                        break
            if has_harm_meta or has_resolved_bk:
                printed_bekern_pages += 1
                if harm_spans or row.get("has_harm") or int(l3c.get("harm", 0) or 0) > 0:
                    printed_harm_pages += 1

        # Axis 5.2: L3 non-poisoning & pre-bekern-full guards
        if lmask is not None:
            if not isinstance(lmask, int) or isinstance(lmask, bool) or lmask not in CANONICAL_LAYER_MASKS:
                l3_bad_mask_count += 1
            elif lmask == 15 and domain != "neg_control":
                if row.get("l3_all_6_rendered") is False:
                    l3_mask15_incomplete_count += 1
                elif isinstance(row.get("l3_tags_rendered_count"), int) and row["l3_tags_rendered_count"] < 6:
                    l3_mask15_incomplete_count += 1

        if domain != "neg_control":
            bv_norm = str(row.get("bekern_version") or "").strip().lower()
            has_beks = isinstance(bekerns, list) and len(bekerns) > 0
            s0_txt = resolve_bekern_entry(bekerns[0], cache=bekern_cache) if has_beks else None
            s0_has_schema_full = isinstance(s0_txt, str) and s0_txt.startswith("<schema:full>")
            declares_full = (lmask == 15) or (bv_norm in ("full", "bekern-full"))

            # Always-on [P0]: music row declaring layer_mask==15 or bekern_version=="full"
            # MUST start with <schema:full> on bekerns[0].
            if has_beks and declares_full and s0_txt is not None and not s0_has_schema_full:
                pre_bekern_full_l3_poison_count += 1
                if len(pre_bekern_full_l3_poison_samples) < 10:
                    head_snip = s0_txt[:32].replace("\n", " ")
                    pre_bekern_full_l3_poison_samples.append(
                        f"row {idx}:layer_mask={lmask},bv={bv_norm or 'unset'},s0={head_snip!r}"
                    )

            # Opt-in [P0] (--require-bekern-full): reject ANY pre-bekern-full or fake-<schema:full> music row.
            if require_bekern_full:
                nf_reasons: List[str] = []
                if not has_beks:
                    nf_reasons.append("empty_bekerns")
                elif s0_txt is None:
                    nf_reasons.append("unresolved_bekern_s0")
                else:
                    all_sys_resolved: List[str] = []
                    for _se in bekerns:
                        _st = resolve_bekern_entry(_se, cache=bekern_cache)
                        if isinstance(_st, str):
                            all_sys_resolved.append(_st)
                    nf_reasons.extend(validate_strict_bekern_full_system(s0_txt, all_sys_resolved))
                if bv_norm not in ("full", "bekern-full"):
                    nf_reasons.append(f"bekern_version={bv_norm or 'unset'}")
                if lmask != 15:
                    nf_reasons.append(f"layer_mask={lmask}")
                if nf_reasons:
                    non_bekern_full_count += 1
                    if len(non_bekern_full_samples) < 10:
                        non_bekern_full_samples.append(f"row {idx}:{','.join(nf_reasons)}")

        row_feat: Optional[Dict[str, Any]] = None
        row_has_sys_lyr = False
        row_has_multi_voice = False
        modality = domain_to_modality(domain)

        if isinstance(bekerns, list) and bekerns:
            resolved_sys: List[Tuple[int, str]] = []
            for s_idx, sys_entry in enumerate(bekerns):
                sys_txt = resolve_bekern_entry(sys_entry, cache=bekern_cache)
                if isinstance(sys_txt, str) and sys_txt:
                    resolved_sys.append((s_idx, sys_txt))
                    if s_idx > 0 and "<schema:full>" in sys_txt:
                        l3_schema_full_leak_count += 1
            if resolved_sys:
                bekern_pages_total += 1
                is_schema_full_row = resolved_sys[0][0] == 0 and resolved_sys[0][1].startswith("<schema:full>")
                if is_schema_full_row:
                    for s_idx, sys_txt in resolved_sys:
                        for tag, snip in find_non_nfc_text_spans(sys_txt):
                            unicode_non_nfc_count += 1
                            if len(unicode_non_nfc_samples) < 10:
                                unicode_non_nfc_samples.append(f"row {idx} sys {s_idx}:{tag}:{snip!r}")
                joined_bk = " ".join(txt for _, txt in resolved_sys)
                if "<sys_lyr>" in joined_bk:
                    row_has_sys_lyr = True
                    sys_lyr_pages += 1
                    row_scripts: Set[str] = set()
                    row_ml_tags: Set[str] = set()
                    for m_lyr in _SYS_LYR_SPAN_RE.finditer(joined_bk):
                        lyr_body = m_lyr.group(1)
                        row_scripts.update(detect_nonlatin_scripts(lyr_body))
                        row_ml_tags.update(detect_multilingual_lyr_tags(lyr_body))
                    if row_scripts:
                        nonlatin_sys_lyr_pages += 1
                        for sc in row_scripts:
                            nonlatin_script_counts[sc] += 1
                    if modality in multiling_lyr_by_domain:
                        dom_ml = multiling_lyr_by_domain[modality]
                        dom_ml["sys_lyr_pages"] += 1
                        if row_scripts:
                            dom_ml["nonlatin_pages"] += 1
                        for tg in row_ml_tags:
                            dom_ml["tags"][tg] += 1
                if len(joined_bk.split()) > MAX_TOKENS_PER_HEAD:
                    l3_tok_overflow_count += 1

                # Single-pass v4 structural & 14-primitive extraction (zero extra disk I/O)
                row_feat = extract_bekern_structural_features(resolved_sys, joined_bk)

                # Axis 5 P0 static multirest GT hygiene gate (always active regardless of joint_coverage_mode)
                if row_feat.get("multirest_inline_bar_rest", 0) > 0:
                    multirest_inline_bar_rest_rows += 1
                    if len(multirest_inline_bar_rest_samples) < 10:
                        multirest_inline_bar_rest_samples.append(
                            f"row {idx}:{row.get('source_id') or row.get('work_id') or row.get('image') or 'multirest'}"
                        )
                if row_feat.get("multirest_uncollapsed_tail", 0) > 0:
                    multirest_uncollapsed_tail_rows += 1
                    if len(multirest_uncollapsed_tail_samples) < 10:
                        multirest_uncollapsed_tail_samples.append(
                            f"row {idx}:{row.get('source_id') or row.get('work_id') or row.get('image') or 'multirest'}"
                        )

                # P1 notation tails (decoupling `cue` from `grace`, keeping `grace_cue` for legacy compat)
                if "voice-2" in joined_bk:
                    row_has_multi_voice = True
                    notation_tail_counts["multi_voice"] += 1
                if "xstaff-" in joined_bk:
                    notation_tail_counts["xstaff"] += 1
                if row_feat["has_grace"]:
                    notation_tail_counts["grace"] += 1
                if row_feat["has_cue"]:
                    notation_tail_counts["cue"] += 1
                if row_feat["has_grace"] or row_feat["has_cue"]:
                    notation_tail_counts["grace_cue"] += 1
                if "tup-open" in joined_bk:
                    notation_tail_counts["tuplet"] += 1
                if "tremolo" in joined_bk:
                    notation_tail_counts["tremolo"] += 1
                if "bar-repeat" in joined_bk or "volta-" in joined_bk:
                    notation_tail_counts["repeat"] += 1
                if row_feat["has_mrep"]:
                    notation_tail_counts["mrep"] += 1
                if row_feat["has_percussion"] or "nh-x" in joined_bk:
                    notation_tail_counts["percussion"] += 1
                if row_feat["has_nh_slash"]:
                    notation_tail_counts["slash"] += 1

        # VARIANCE.md v5 10D Hypercube bookkeeping (opt-in via --v5-10d)
        if v5_acc is not None:
            _v5_rf = row_feat or {}
            _v5_max_st = _v5_rf.get("max_staves")
            if _v5_max_st is None and domain != "neg_control":
                _raw_st = _get_field(row, "max_staves", "n_staves", "staves")
                if _raw_st is not None:
                    try:
                        _v5_max_st = int(_raw_st)
                    except Exception:
                        _v5_max_st = None
            v5_acc.add_row(
                row,
                work_id=work_id,
                domain=domain,
                era=era,
                style=style,
                orientation=orientation,
                capture=p_or_c,
                max_staves=_v5_max_st,
                joined_bk=joined_bk if resolved_sys else "",
                has_pedaling=bool(_v5_rf.get("has_pedaling", False)),
                has_cue=bool(_v5_rf.get("has_cue", False)),
                dual_std_tab=bool(_v5_rf.get("dual_std_tab", False)),
                has_hopo=bool(_v5_rf.get("has_hopo", False)),
                has_bend=bool(_v5_rf.get("has_bend", False)),
                tab_empty_fret=bool(_v5_rf.get("tab_empty_fret", False)),
                is_cutaway=bool(_v5_rf.get("is_cutaway", False)),
                has_multirest_ge2=bool(_v5_rf.get("has_multirest_ge2", False)),
            )

        # VARIANCE.md v4 Joint-Coverage bookkeeping (runs on all rows when jc_mode != 'off')
        if jc_mode != "off":
            row_max_staves: Optional[int] = None
            if domain == "neg_control":
                row_max_staves = 0
            elif row_feat is not None and row_feat["max_staves"] is not None:
                row_max_staves = row_feat["max_staves"]
            else:
                for sk in ("work_n_staves", "n_staves", "n_staves_est", "ms_n_staves"):
                    sv = row.get(sk)
                    if isinstance(sv, (int, float)) and sv > 0:
                        row_max_staves = int(sv)
                        break

            staff_band = staves_to_band(row_max_staves, is_nc=(domain == "neg_control"))
            staff_band_counts[staff_band] += 1
            matrix_staff_x_ori[staff_band][orientation] += 1
            matrix_staff_x_mod[staff_band][modality] += 1
            matrix_mod_x_cap[modality][p_or_c] += 1

            # Flag tier_nst_mismatch ([P1] warn): T1_solo / T1 with exact max_staves != 1
            raw_tier_str = str(row.get("tier") or "").strip()
            if (
                domain != "neg_control"
                and (raw_tier_str == "T1_solo" or tier == "T1")
                and row_max_staves is not None
                and row_max_staves > 0
                and row_max_staves != 1
            ):
                tier_nst_mismatch_count += 1
                if len(tier_nst_mismatch_samples) < 10:
                    tier_nst_mismatch_samples.append(f"row {idx}:tier={raw_tier_str or tier},max_staves={row_max_staves}")

            # hw_meta sub-schema & capture_profile / binding_mode
            hw_meta = row.get("hw_meta")
            has_hw_meta = isinstance(hw_meta, dict) and len(hw_meta) > 0
            if has_hw_meta:
                hw_meta_rows += 1
                if isinstance(hw_meta.get("subera"), str) and hw_meta["subera"].strip():
                    hw_meta_subera[hw_meta["subera"].strip().lower()] += 1
                if isinstance(hw_meta.get("implement"), str) and hw_meta["implement"].strip():
                    hw_meta_implement[hw_meta["implement"].strip().lower()] += 1
                if isinstance(hw_meta.get("substrate"), str) and hw_meta["substrate"].strip():
                    hw_meta_substrate[hw_meta["substrate"].strip().lower()] += 1
                if isinstance(hw_meta.get("binding"), str) and hw_meta["binding"].strip():
                    hw_meta_binding[hw_meta["binding"].strip().lower()] += 1
                if hw_meta.get("is_tablet_stylus") is True:
                    hw_meta_tablet_stylus += 1
                if hw_meta.get("has_rehearsal_marks") is True:
                    hw_meta_rehearsal_marks += 1

            cap_prof = _get_field(row, "capture_profile")
            if isinstance(cap_prof, str) and cap_prof.strip():
                capture_profile_counts[cap_prof.strip().lower()] += 1
            bind_mode = _get_field(row, "binding_mode")
            if not bind_mode and has_hw_meta:
                bind_mode = hw_meta.get("binding")
            if isinstance(bind_mode, str) and bind_mode.strip():
                binding_mode_counts[bind_mode.strip().lower()] += 1

            has_chord_diagrams = bool(
                (row_feat and row_feat["has_frame"])
                or row.get("has_chord_diagrams")
                or int(l3c.get("frame", 0) or 0) > 0
            )
            if has_chord_diagrams:
                v4_primitive_counts["has_chord_diagrams"] += 1

            if row_feat is not None:
                if row_feat["has_mrep"]:
                    v4_primitive_counts["mrep"] += 1
                if row_feat["has_nh_slash"]:
                    v4_primitive_counts["nh_slash"] += 1
                if row_feat["has_percussion"]:
                    v4_primitive_counts["percussion"] += 1
                if row_feat["has_tab"]:
                    v4_primitive_counts["tab"] += 1
                if row_feat["has_clef_t"]:
                    v4_primitive_counts["tab_clef_pages"] += 1
                if row_feat["dual_std_tab"]:
                    v4_primitive_counts["dual_std_tab"] += 1
                if row_feat["tab_empty_fret"]:
                    v4_primitive_counts["tab_empty_fret"] += 1
                if row_feat["has_hopo"]:
                    v4_primitive_counts["hopo"] += 1
                if row_feat["has_bend"]:
                    v4_primitive_counts["bend"] += 1
                if row_feat["has_multirest_ge2"]:
                    v4_primitive_counts["multirest_ge2"] += 1
                    for mb in row_feat["multirest_buckets"]:
                        multirest_bucket_counts[mb] += 1
                if row_feat["has_multirest_eq1"]:
                    v4_primitive_counts["multirest_eq1"] += 1
                if row_feat["has_cue"]:
                    v4_primitive_counts["cue"] += 1
                if row_feat["multirest_plus_cue"]:
                    v4_primitive_counts["multirest_plus_cue"] += 1
                if row_feat["is_cutaway"]:
                    v4_primitive_counts["cutaway"] += 1
                if row_feat["has_pedaling"]:
                    v4_primitive_counts["pedaling"] += 1
                if row_feat["has_ottava_ext"]:
                    v4_primitive_counts["ottava_ext"] += 1
                if row_feat["has_tup_57911"]:
                    v4_primitive_counts["tup_57911"] += 1
                if row_feat["has_harmonics"]:
                    v4_primitive_counts["harmonics"] += 1
                if row_feat["has_breath"]:
                    v4_primitive_counts["breath"] += 1
                if row_feat["has_caesura"]:
                    v4_primitive_counts["caesura"] += 1
                if row_feat["has_breath_caesura"]:
                    v4_primitive_counts["breath_caesura"] += 1
                if row_feat["has_reh"]:
                    v4_primitive_counts["reh"] += 1
                if row_feat["has_orch_dir"]:
                    v4_primitive_counts["orch_dir_markings"] += 1
                if row_feat["has_inst_change"]:
                    v4_primitive_counts["inst_change"] += 1
                if row_feat["has_orch_markings"]:
                    v4_primitive_counts["orch_markings"] += 1

                # hw_sim percussion fallback check (perc part using clef-G-2 instead of clef-p-2 / lines-1..4)
                if domain == "hw_sim" and (not row_feat["has_percussion"]) and row_feat["has_clef_g2"]:
                    perc_blob = " ".join(
                        str(row.get(pk) or "")
                        for pk in ("title", "source_id", "style", "part_name", "instrument")
                    )
                    if row.get("is_percussion") or _V4_PERC_HINT_RE.search(perc_blob):
                        hw_sim_percussion_fallback_count += 1
                        if len(hw_sim_percussion_fallback_samples) < 10:
                            hw_sim_percussion_fallback_samples.append(f"row {idx}:{row.get('source_id') or row.get('title') or 'perc'}")

            # 8 Surgical Production Triples
            row_has_harm = bool(harm_spans or row.get("has_harm") or int(l3c.get("harm", 0) or 0) > 0)
            if row_max_staves is not None and row_max_staves >= 12 and orientation == "landscape":
                v4_triple_counts["t6_landscape_band"] += 1
            if (row_max_staves == 3 or purpose == "vocal_pvg_choral") and (row_has_harm or has_chord_diagrams):
                v4_triple_counts["pvg_chord_box"] += 1
            if row_feat and row_feat["dual_std_tab"]:
                v4_triple_counts["dual_std_tab"] += 1
            if row_feat and row_feat["has_percussion"]:
                v4_triple_counts["drumkit_perc"] += 1
            if (
                (row_max_staves == 2 and row_has_multi_voice and row_has_sys_lyr)
                or (style == "folk_hymnal_liturgical" and row_max_staves in (2, 4) and row_has_sys_lyr)
            ):
                v4_triple_counts["closed_satb_hymnal"] += 1
            if row_feat and row_feat["is_cutaway"] and (
                (row_max_staves is not None and row_max_staves >= 5)
                or row_has_sys_lyr
                or style == "band_orchestral"
                or purpose in ("conductor_full_score", "vocal_pvg_choral")
            ):
                v4_triple_counts["cutaway_vocal_orch"] += 1
            if row_feat and row_feat["multirest_plus_cue"]:
                v4_triple_counts["dense_1st_part_multirest_cue"] += 1
            if (domain in REAL_HW_DOMAINS or domain in SYNTH_HW_DOMAINS) and era == "20c_21c" and has_hw_meta:
                v4_triple_counts["contemporary_hw_meta"] += 1

        if isinstance(row.get("n_music_ids"), int) and row["n_music_ids"] > MAX_TOKENS_PER_HEAD:
            l3_tok_overflow_count += 1
        if isinstance(row.get("n_text_bytes"), int) and row["n_text_bytes"] > MAX_TOKENS_PER_HEAD:
            l3_tok_overflow_count += 1
        if isinstance(row.get("oov_count"), int) and row["oov_count"] > 0:
            l3_oov_count += 1
        if row.get("fsa_valid") is False:
            l3_fsa_fail_count += 1
        if row.get("decorative_text_overlay") or (
            isinstance(row.get("decorative_text_prob"), (int, float)) and row["decorative_text_prob"] > 0
        ):
            l3_decorative_text_count += 1

        # Axis 5.2: Cross-modal alignment
        if domain in {"real_hw_gold", "pre_engraved", "real_hw_stitched"}:
            v_sys = row.get("visual_system_count", row.get("detected_systems"))
            if isinstance(v_sys, int) and isinstance(bekerns, list) and v_sys != len(bekerns):
                alignment_fail_count += 1
            if row.get("is_blank_ink") and isinstance(bekerns, list) and len(bekerns) > 0:
                alignment_fail_count += 1
            if row.get("is_unsliced_multipage"):
                alignment_fail_count += 1

        # Axis 5.2: Pseudo-label drift guard
        if domain == "real_hw_pseudo":
            if row.get("recursive_pseudo") or str(row.get("source_domain") or "").lower() == "real_hw_pseudo":
                pseudo_recursive_count += 1
            mtp = row.get("min_mtp_acc", row.get("mtp_acc"))
            if isinstance(mtp, (int, float)) and mtp < PSEUDO_MIN_MTP_ACC:
                pseudo_mtp_fail_count += 1
            lp = row.get("min_logprob", row.get("mean_logprob"))
            if isinstance(lp, (int, float)) and lp < PSEUDO_MIN_LOGPROB:
                pseudo_logprob_fail_count += 1

        # Axis 5.1: Group-split & dHash cross-split dedup
        split = str(row.get("split") or "").strip().lower()
        if split:
            for gk in _extract_group_keys(row):
                group_splits[gk].add(split)
            dh = row.get("dhash") or row.get("phash")
            if isinstance(dh, str) and dh.strip():
                dh_norm = dh.strip().lower()
                dhash_splits[dh_norm].add(split)
                dhash_by_split[split].add(dh_norm)

        # Axis 5.2: Constituent strip overlap in stitched rows
        strips = row.get("constituent_strips")
        if isinstance(strips, list):
            for st in strips:
                if isinstance(st, dict):
                    sk = _strip_key(st)
                    if sk:
                        strip_page_counts[sk] += 1
                        if split:
                            strip_splits[sk].add(split)

        # Optional row-level variance stats
        if isinstance(row.get("variance_ratio"), (int, float)):
            var_ratios.append(float(row["variance_ratio"]))
        if isinstance(row.get("within_page_std_ratio"), (int, float)):
            within_std_ratios.append(float(row["within_page_std_ratio"]))

        for pf in prov_fields:
            if row.get(pf) not in (None, ""):
                provenance_present[pf] += 1

    # Spot checks: bekern_canon idempotency & pixel hygiene
    canon_audit = _spot_check_bekern_canon(row_list, sample_n=canon_sample_n, bekern_cache=bekern_cache)
    pixel_audit = _spot_check_pixels(row_list, sample_n=pixel_sample_n) if check_pixels else {
        "checked": 0,
        "corrupt_count": 0,
        "exif_unbaked_count": 0,
        "rgba_uncomposited_count": 0,
        "max_width_exceeded_count": 0,
        "invalid_dims_count": 0,
        "samples": [],
    }
    max_width_exceeded_count += pixel_audit["max_width_exceeded_count"]
    invalid_dims_count += pixel_audit["invalid_dims_count"]

    # Cross-split leak counts
    group_leak_keys = [k for k, sp in group_splits.items() if len(sp) > 1]
    dhash_leak_keys = [k for k, sp in dhash_splits.items() if len(sp) > 1]
    # Also check near-duplicate 64-bit hex dHashes (Hamming <= 4) across splits if small enough
    if not dhash_leak_keys and len(dhash_by_split) >= 2:
        split_names = sorted(dhash_by_split.keys())
        # Band-indexed 4x16-bit pigeonhole lookup for fast O(N) Hamming <= 3 detection
        band_index: Dict[Tuple[int, str], List[Tuple[str, str]]] = defaultdict(list)
        for sp_name in split_names:
            for h in dhash_by_split[sp_name]:
                if len(h) == 16:
                    for b in range(4):
                        band = h[b * 4 : (b + 1) * 4]
                        for other_sp, other_h in band_index.get((b, band), ()):
                            if other_sp != sp_name and _hamming_hex64(h, other_h) <= 4:
                                dhash_leak_keys.append(f"{h}~{other_h}")
                                break
                        band_index[(b, band)].append((sp_name, h))
                        if len(dhash_leak_keys) >= 20:
                            break
                if len(dhash_leak_keys) >= 20:
                    break

    strip_overlap_keys = [k for k, sp in strip_splits.items() if len(sp) > 1]
    strip_overused = [k for k, cnt in strip_page_counts.items() if cnt > MAX_STITCHED_PAGES_PER_STRIP]

    # Concentration metrics (over non-neg_control rows, or total if all nc)
    non_nc_total = total - domain_counts.get("neg_control", 0)
    conc_denom = non_nc_total if non_nc_total > 0 else total

    known_composers = [(k, v) for k, v in composer_counts.most_common() if k != "unknown"]
    top_composers = [
        {"name": k, "count": v, "share": _pct(v, conc_denom)}
        for k, v in known_composers[:10]
    ]
    top_composer_share = top_composers[0]["share"] if top_composers else 0.0
    unknown_composer_share = _pct(composer_counts.get("unknown", 0), conc_denom)

    top_works = [
        {"work_id": k, "count": v, "share": _pct(v, conc_denom)}
        for k, v in work_counts.most_common(10)
    ]
    top_work_share = top_works[0]["share"] if top_works else 0.0

    # Global & per-domain p_eff (§4.2)
    def _calc_p_eff(c: Counter) -> Tuple[float, float, int]:
        n_pc = c.get("photo", 0) + c.get("clean", 0)
        if n_pc == 0:
            return 0.0, 0.0, 0
        p_off = c.get("photo", 0) / n_pc
        p_eff = p_off + (1.0 - p_off) * p_on
        return round(p_off, 4), round(p_eff, 4), n_pc

    non_nc_photo_counts: Counter = Counter()
    for dom, c in domain_photo_counts.items():
        if dom != "neg_control":
            non_nc_photo_counts += c
    global_p_off, global_p_eff, global_pc_n = _calc_p_eff(non_nc_photo_counts)
    per_domain_p_eff: Dict[str, Dict[str, Any]] = {}
    for dom in sorted(domain_photo_counts.keys()):
        d_off, d_eff, d_n = _calc_p_eff(domain_photo_counts[dom])
        per_domain_p_eff[dom] = {"n": d_n, "p_off": d_off, "p_eff": d_eff}

    # -----------------------------------------------------------------------
    # Assemble ALL [P0] Hard Blockers & [P1] Warnings
    # -----------------------------------------------------------------------
    p0_blockers: List[Dict[str, Any]] = []
    p1_warnings: List[Dict[str, Any]] = []

    def add_p0(axis: int, code: str, message: str, details: Any = None) -> None:
        entry: Dict[str, Any] = {"axis": axis, "code": code, "message": message}
        if details is not None:
            entry["details"] = details
        p0_blockers.append(entry)

    def add_p1(axis: int, code: str, message: str, details: Any = None) -> None:
        entry: Dict[str, Any] = {"axis": axis, "code": code, "message": message}
        if details is not None:
            entry["details"] = details
        p1_warnings.append(entry)

    # --- AXIS 1 P0 ---
    if total >= min_distribution_rows:
        pseudo_share = domain_counts.get("real_hw_pseudo", 0) / total
        if pseudo_share > PSEUDO_SHARE_CAP:
            add_p0(1, "pseudo_share_cap", f"real_hw_pseudo share is {pseudo_share*100:.2f}% (> {PSEUDO_SHARE_CAP*100:.1f}% P0 cap).")

        nc_count = domain_counts.get("neg_control", 0)
        nc_share = nc_count / total
        if nc_share > NEG_CONTROL_HARD_CAP:
            add_p0(1, "neg_control_hard_cap", f"neg_control share is {nc_share*100:.2f}% (> {NEG_CONTROL_HARD_CAP*100:.1f}% hard cap).")
        elif total >= 30 and len(domain_counts) > 1 and (nc_share < NEG_CONTROL_MIN or nc_share > NEG_CONTROL_MAX):
            add_p0(
                1,
                "neg_control_band",
                f"neg_control share is {nc_share*100:.2f}% (outside [{NEG_CONTROL_MIN*100:.1f}%, {NEG_CONTROL_MAX*100:.1f}%] P0 band).",
            )

    if neg_control_bad_bekerns_count > 0:
        add_p0(1, "neg_control_nonempty_bekerns", f"{neg_control_bad_bekerns_count} neg_control rows have non-empty `bekerns`.")
    if neg_control_bad_mask_count > 0:
        add_p0(1, "neg_control_layer_mask", f"{neg_control_bad_mask_count} neg_control rows have `layer_mask != 15`.")
    if harm_leak_count > 0:
        add_p0(1, "harm_regex_leak", f"{harm_leak_count} `<harm>` spans failed §1.4 negative regexes.", harm_leak_samples)
    if unicode_non_nfc_count > 0:
        add_p0(
            1,
            "unicode_non_nfc_text_span",
            f"{unicode_non_nfc_count} `<schema:full>` text spans are not Unicode NFC-normalized (§1.4).",
            unicode_non_nfc_samples,
        )
    if printed_bekern_pages >= min_distribution_rows:
        harm_rate = printed_harm_pages / printed_bekern_pages
        if harm_rate < HARM_RATE_MIN or harm_rate > HARM_RATE_MAX:
            add_p0(
                1,
                "harm_page_rate",
                f"Printed `<harm>` page rate is {harm_rate*100:.2f}% (outside [{HARM_RATE_MIN*100:.0f}%, {HARM_RATE_MAX*100:.0f}%] P0 band).",
            )

    # --- AXIS 2 P0 ---
    if pre_engraved_mislabel_count > 0:
        add_p0(
            2,
            "pre_engraved_mislabel",
            f"{pre_engraved_mislabel_count} rows have `pre_engraved` / `printed` generator-vs-source mislabels.",
            pre_engraved_samples,
        )
    if invalid_dims_count > 0:
        add_p0(2, "invalid_dims", f"{invalid_dims_count} rows have invalid image dimensions (<= 0).")

    # --- AXIS 3: Real-HW Era (P1 / Advisory — Real-HW Scarcity Policy) & Synth-HW Era (P0) ---
    n_real_hw = sum(real_hw_era_counts.values())
    is_real_hw_only_manifest = conc_denom > 0 and n_real_hw == conc_denom
    if n_real_hw >= min_distribution_rows:
        unk_real = real_hw_era_counts.get("unknown", 0) / n_real_hw
        if unk_real > ERA_UNKNOWN_CAP:
            add_p1(
                3,
                "real_hw_era_unknown_cap",
                f"{REAL_HW_SCARCITY_ADVISORY_TAG} Real-HW `era=unknown` is {unk_real*100:.2f}% (> 5.0% advisory cap).",
            )
        known_real = n_real_hw - real_hw_era_counts.get("unknown", 0)
        if known_real > 0:
            s18 = real_hw_era_counts.get("<=18c", 0) / known_real
            s19 = real_hw_era_counts.get("19c", 0) / known_real
            s20 = real_hw_era_counts.get("20c_21c", 0) / known_real
            if s18 > REAL_HW_ERA_18C_CAP:
                add_p1(
                    3,
                    "real_hw_era_18c_cap",
                    f"{REAL_HW_SCARCITY_ADVISORY_TAG} Real-HW `<=18c` is {s18*100:.2f}% (> 45.0% advisory cap).",
                )
            if s19 < REAL_HW_ERA_19C_FLOOR:
                add_p1(
                    3,
                    "real_hw_era_19c_floor",
                    f"{REAL_HW_SCARCITY_ADVISORY_TAG} Real-HW `19c` is {s19*100:.2f}% (< 20.0% advisory floor).",
                )
            if s20 < REAL_HW_ERA_20C_21C_FLOOR:
                add_p1(
                    3,
                    "real_hw_era_20c_21c_floor",
                    f"{REAL_HW_SCARCITY_ADVISORY_TAG} Real-HW `20c_21c` is {s20*100:.2f}% (< 35.0% advisory floor).",
                )

    n_synth_hw = sum(synth_hw_era_counts.values())
    if n_synth_hw >= min_distribution_rows:
        unk_synth = synth_hw_era_counts.get("unknown", 0) / n_synth_hw
        if unk_synth > ERA_UNKNOWN_CAP:
            add_p0(3, "synth_hw_era_unknown_cap", f"Synth-HW `era=unknown` is {unk_synth*100:.2f}% (> 5.0% P0 cap).")
        known_synth = n_synth_hw - synth_hw_era_counts.get("unknown", 0)
        if known_synth > 0:
            s20_s = synth_hw_era_counts.get("20c_21c", 0) / known_synth
            if s20_s < SYNTH_HW_ERA_20C_21C_MIN or s20_s > SYNTH_HW_ERA_20C_21C_MAX:
                add_p0(
                    3,
                    "synth_hw_era_20c_21c_band",
                    f"Synth-HW `20c_21c` is {s20_s*100:.2f}% (outside [50.0%, 65.0%] P0 band).",
                )

    # --- AXIS 4 P0 ---
    if max_width_exceeded_count > 0:
        add_p0(4, "max_width_exceeded", f"{max_width_exceeded_count} rows exceed `max_width <= {MAX_WIDTH_PX}` px.")
    if staff_space_raw_fail_count > 0:
        add_p0(4, "staff_space_raw_floor", f"{staff_space_raw_fail_count} rows have `min_staff_space_px < {MIN_STAFF_SPACE_RAW_PX}`.")
    if staff_space_1024_fail_count > 0:
        add_p0(4, "staff_space_1024_floor", f"{staff_space_1024_fail_count} rows have `sp@1024 < {MIN_STAFF_SPACE_1024_PX}`.")
    if double_deg_count > 0:
        add_p0(4, "double_degraded", f"{double_deg_count} double-degraded rows detected (must be 0).")
    if do_archival_hw_count > 0:
        add_p0(4, "do_archival_on_hw", f"{do_archival_hw_count} real/synth HW rows have `do_archival=True` (must be 0).")
    if photo_missing_marker_count > 0:
        add_p0(
            4,
            "photo_missing_pre_degraded_marker",
            f"{photo_missing_marker_count} photo rows do not match `_PRE_DEGRADED_RE` (risk of online double-degradation).",
        )
    if photo_not_jpg_count > 0:
        add_p0(
            4,
            "photo_naming_not_photo_jpg",
            f"{photo_not_jpg_count} offline photo-degraded rows do not end in `*_photo.jpg`.",
        )
    if clean_false_marker_count > 0:
        add_p0(
            4,
            "clean_false_pre_degraded_match",
            f"{clean_false_marker_count} clean rows match `_PRE_DEGRADED_RE` (causes false online aug skip).",
        )
    if global_pc_n >= min_distribution_rows:
        if global_p_eff < P_EFF_MIN or global_p_eff > P_EFF_MAX:
            add_p0(
                4,
                "global_p_eff_band",
                f"Global `p_eff`={global_p_eff:.4f} (p_off={global_p_off:.4f}, p_on={p_on:.2f}) outside [{P_EFF_MIN}, {P_EFF_MAX}].",
            )
    for dom in sorted(CLEAN_SOURCE_DOMAINS):
        info = per_domain_p_eff.get(dom)
        if info and info["n"] >= min_distribution_rows:
            if info["p_eff"] < P_EFF_MIN or info["p_eff"] > P_EFF_MAX:
                add_p0(
                    4,
                    f"domain_p_eff_band:{dom}",
                    f"Domain `{dom}` `p_eff`={info['p_eff']:.4f} (n={info['n']}) outside [{P_EFF_MIN}, {P_EFF_MAX}].",
                )

    # --- AXIS 5 P0 ---
    if var_ratios:
        vr_min = min(var_ratios)
        if vr_min < VARIANCE_RATIO_P0_FLOOR:
            add_p0(5, "anti_collapse_variance_ratio", f"`variance_ratio`={vr_min:.4f} (< {VARIANCE_RATIO_P0_FLOOR} P0 floor).")
        elif vr_min < VARIANCE_RATIO_P1_MIN or max(var_ratios) > VARIANCE_RATIO_P1_MAX:
            add_p1(5, "anti_collapse_variance_ratio_band", f"`variance_ratio` outside [{VARIANCE_RATIO_P1_MIN}, {VARIANCE_RATIO_P1_MAX}] P1 target.")
    if within_std_ratios:
        ws_min = min(within_std_ratios)
        if ws_min < WITHIN_PAGE_STD_P0_FLOOR:
            add_p0(5, "anti_collapse_within_page_std", f"`within_page_std_ratio`={ws_min:.4f} (< {WITHIN_PAGE_STD_P0_FLOOR} P0 floor).")
        elif ws_min < WITHIN_PAGE_STD_P1_FLOOR:
            add_p1(5, "anti_collapse_within_page_std_band", f"`within_page_std_ratio`={ws_min:.4f} (< {WITHIN_PAGE_STD_P1_FLOOR} P1 target).")

    if conc_denom >= min_distribution_rows:
        if top_composer_share > COMPOSER_CAP:
            if is_real_hw_only_manifest:
                add_p1(
                    5,
                    "composer_cap_exceeded",
                    f"{REAL_HW_SCARCITY_ADVISORY_TAG} Top real-HW composer '{top_composers[0]['name']}' share is {top_composer_share*100:.2f}% (> 15.0% advisory cap).",
                )
            else:
                add_p0(
                    5,
                    "composer_cap_exceeded",
                    f"Top composer '{top_composers[0]['name']}' share is {top_composer_share*100:.2f}% (> 15.0% P0 cap).",
                )
        if top_work_share > WORK_CAP:
            if is_real_hw_only_manifest:
                add_p1(
                    5,
                    "work_cap_exceeded",
                    f"{REAL_HW_SCARCITY_ADVISORY_TAG} Top real-HW work '{top_works[0]['work_id']}' share is {top_work_share*100:.2f}% (> 5.0% advisory cap).",
                )
            else:
                add_p0(
                    5,
                    "work_cap_exceeded",
                    f"Top work '{top_works[0]['work_id']}' share is {top_work_share*100:.2f}% (> 5.0% P0 cap).",
                )

    if group_leak_keys:
        add_p0(5, "group_split_leak", f"{len(group_leak_keys)} group keys leaked across train/val/eval splits.", group_leak_keys[:10])
    if dhash_leak_keys:
        add_p0(5, "dhash_cross_split_leak", f"{len(dhash_leak_keys)} perceptual dHash/pHash collisions across splits.", dhash_leak_keys[:10])
    if strip_overlap_keys:
        add_p0(5, "stitched_strip_cross_split_overlap", f"{len(strip_overlap_keys)} constituent strips overlap across splits.", strip_overlap_keys[:10])
    if canon_audit["non_idempotent_rows"] > 0:
        add_p0(
            5,
            "bekern_canon_non_idempotent",
            f"{canon_audit['non_idempotent_rows']}/{canon_audit['checked_rows']} sampled rows failed `bekern_canon` idempotency.",
            canon_audit["samples"],
        )
    if multirest_inline_bar_rest_rows > 0:
        add_p0(
            5,
            "multirest_inline_bar_rest",
            f"{multirest_inline_bar_rest_rows} rows contain `<multirest> multirest-N` measures with redundant inline `bar-rest` / pure-rest tokens.",
            multirest_inline_bar_rest_samples,
        )
    if multirest_uncollapsed_tail_rows > 0:
        add_p0(
            5,
            "multirest_uncollapsed_tail",
            f"{multirest_uncollapsed_tail_rows} rows contain `<multirest> multirest-N` measures followed by uncollapsed trailing pure-rest measures.",
            multirest_uncollapsed_tail_samples,
        )
    if pixel_audit["corrupt_count"] > 0:
        add_p0(5, "pixel_corrupt_image", f"{pixel_audit['corrupt_count']} corrupt/truncated images found in pixel spot-check.", pixel_audit["samples"])
    if pixel_audit["exif_unbaked_count"] > 0:
        add_p0(5, "pixel_unbaked_exif_orientation", f"{pixel_audit['exif_unbaked_count']} images have unbaked EXIF orientation != 1.", pixel_audit["samples"])
    if pixel_audit["rgba_uncomposited_count"] > 0:
        add_p0(5, "pixel_uncomposited_rgba", f"{pixel_audit['rgba_uncomposited_count']} uncomposited RGBA/alpha images found.", pixel_audit["samples"])
    if alignment_fail_count > 0:
        add_p0(5, "cross_modal_alignment_fail", f"{alignment_fail_count} rows failed cross-modal image<->GT alignment checks.")
    if pseudo_recursive_count > 0:
        add_p0(5, "pseudo_recursive_label", f"{pseudo_recursive_count} recursive pseudo-on-pseudo rows detected.")
    if pseudo_mtp_fail_count > 0:
        add_p0(5, "pseudo_mtp_acc_floor", f"{pseudo_mtp_fail_count} pseudo rows have `min_mtp_acc < {PSEUDO_MIN_MTP_ACC}`.")
    if pseudo_logprob_fail_count > 0:
        add_p0(5, "pseudo_logprob_floor", f"{pseudo_logprob_fail_count} pseudo rows have `min_logprob < {PSEUDO_MIN_LOGPROB}`.")
    if l3_bad_mask_count > 0:
        add_p0(5, "l3_invalid_layer_mask", f"{l3_bad_mask_count} rows have `layer_mask` outside {{0, 14, 15}}.")
    if l3_mask15_incomplete_count > 0:
        add_p0(5, "l3_mask15_incomplete", f"{l3_mask15_incomplete_count} rows have `layer_mask=15` without all 6 L3 tags rendered.")
    if l3_schema_full_leak_count > 0:
        add_p0(5, "l3_schema_full_not_s00_only", f"{l3_schema_full_leak_count} systems have `<schema:full>` outside `bekerns[0]`.")
    if pre_bekern_full_l3_poison_count > 0:
        add_p0(
            5,
            "pre_bekern_full_l3_poison",
            f"{pre_bekern_full_l3_poison_count} music rows declare `layer_mask=15` or `bekern_version=full` without `<schema:full>` on `bekerns[0]`.",
            pre_bekern_full_l3_poison_samples,
        )
    if require_bekern_full and non_bekern_full_count > 0:
        add_p0(
            5,
            "require_bekern_full_violation",
            f"{non_bekern_full_count} music rows are pre-bekern-full (missing `<schema:full>` on `bekerns[0]`, `bekern_version != 'full'`, or `layer_mask != 15`).",
            non_bekern_full_samples,
        )
    if l3_oov_count > 0:
        add_p0(5, "l3_oov_tokens", f"{l3_oov_count} rows have OOV tokens (`oov_count > 0`).")
    if l3_fsa_fail_count > 0:
        add_p0(5, "l3_fsa_invalid", f"{l3_fsa_fail_count} rows failed FSA grammar validation.")
    if l3_tok_overflow_count > 0:
        add_p0(5, "l3_token_budget_exceeded", f"{l3_tok_overflow_count} rows exceed `<= {MAX_TOKENS_PER_HEAD}` tokens/head.")
    if l3_decorative_text_count > 0:
        add_p0(5, "l3_decorative_text_overlay", f"{l3_decorative_text_count} rows have decorative text overlays enabled (must be 0.0).")

    # --- AXIS 6 P0 ---
    if license_bad > 0:
        add_p0(
            6,
            "license_allowlist",
            f"{license_bad} rows failed §6.1 commercial allowlist / quarantine / 20c-PD gate.",
            dict(violation_reasons.most_common(20)),
        )
    if eval_leak_count > 0:
        add_p0(6, "eval_leakage", f"{eval_leak_count} rows matched Global EvalBlocklist.", eval_leak_samples)
    if require_v3_schema and v3_schema_fail_count > 0:
        add_p0(
            6,
            "v3_schema_violation",
            f"{v3_schema_fail_count} rows failed the 14-field Canonical Row Schema (§6.2).",
            v3_schema_samples,
        )
    if require_legal_chain and legal_chain_fail_count > 0:
        add_p0(
            6,
            "legal_chain_violation",
            f"{legal_chain_fail_count} rows failed --require-legal-chain custody requirements.",
            legal_chain_samples,
        )
    if tier1_only and art4_private_train_rows > 0:
        add_p0(
            6,
            "tier1_only_art4_disallowed",
            f"--tier1-only enforced: {art4_private_train_rows} Tier-2 Art. 4 / § 107 private-training-only rows detected ({dict(art4_slug_counts.most_common())}).",
            dict(art4_slug_counts.most_common()),
        )

    # -----------------------------------------------------------------------
    # Assemble [P1] WARN Trackers (never Exit 2)
    # -----------------------------------------------------------------------
    if total >= min_distribution_rows:
        # §1.1 Instrumentation Tier targets (T1 22-28%, T3 26-32%, T4 18-24%, T5 22-28%)
        tier_targets = {
            "T1": (0.22, 0.28),
            "T3": (0.26, 0.32),
            "T4": (0.18, 0.24),
            "T5": (0.22, 0.28),
        }
        for tk, (lo, hi) in tier_targets.items():
            sh = tier_counts.get(tk, 0) / total
            if sh < lo or sh > hi:
                add_p1(1, f"tier_quota:{tk}", f"Tier `{tk}` share is {sh*100:.1f}% (target {lo*100:.0f}-{hi*100:.0f}%).")

        # §2.1 Live vs Pre-Engraved 65/35 split (among printed + pre_engraved)
        n_pr_total = domain_counts.get("printed", 0) + domain_counts.get("pre_engraved", 0)
        if n_pr_total >= min_distribution_rows:
            live_sh = domain_counts.get("printed", 0) / n_pr_total
            if live_sh < LIVE_PRINTED_TARGET_MIN or live_sh > LIVE_PRINTED_TARGET_MAX:
                add_p1(
                    2,
                    "printed_engraver_split",
                    f"Live printed share among printed+pre_engraved is {live_sh*100:.1f}% (target ~65/35).",
                )

        # §2.2 Landscape 30-38%
        known_ori = total - orientation_counts.get("unknown", 0)
        if known_ori >= min_distribution_rows:
            land_sh = orientation_counts.get("landscape", 0) / known_ori
            if land_sh < LANDSCAPE_TARGET_MIN or land_sh > LANDSCAPE_TARGET_MAX:
                add_p1(
                    2,
                    "landscape_quota",
                    f"Landscape share is {land_sh*100:.1f}% (target 30-38%).",
                )

        # §4.1 4 DPI buckets
        n_dpi = sum(dpi_bucket_counts.values())
        if n_dpi >= min_distribution_rows:
            if dpi_bucket_counts.get(">300", 0) > 0:
                add_p1(4, "dpi_over_300", f"{dpi_bucket_counts['>300']} rows have DPI > 300 (target 0% waste).")
            if dpi_bucket_counts.get("115-145", 0) / n_dpi > 0.15:
                add_p1(4, "dpi_115_145_cap", f"DPI 115-145 share is {dpi_bucket_counts['115-145']/n_dpi*100:.1f}% (> 15% target cap).")

        # §4.1 JPEG quality tail
        if jpeg_q_total >= min_distribution_rows and jpeg_q_low_count / jpeg_q_total > 0.03:
            add_p1(4, "jpeg_q_low_tail", f"JPEG q<65 share is {jpeg_q_low_count/jpeg_q_total*100:.1f}% (> 3% target cap).")

        # §1.2 Notation tails (when bekerns present)
        if bekern_pages_total >= min_distribution_rows:
            tail_floors = {
                "multi_voice": 0.15,
                "xstaff": 0.04,
                "grace_cue": 0.08,
                "tuplet": 0.06,
                "tremolo": 0.04,
                "repeat": 0.08,
                "mrep": 0.03,
                "percussion": 0.03,
                "slash": 0.03,
            }
            for k, floor in tail_floors.items():
                sh = notation_tail_counts.get(k, 0) / bekern_pages_total
                if sh < floor:
                    add_p1(1, f"notation_tail:{k}", f"Notation tail `{k}` is {sh*100:.1f}% (< {floor*100:.0f}% P1 target).")

        # §1.4 Non-Latin script coverage in <sys_lyr> (>= 6% target + Cyrillic/Greek/CJK/RTL)
        if sys_lyr_pages >= min_distribution_rows:
            nl_share = nonlatin_sys_lyr_pages / sys_lyr_pages
            missing_scripts = [sc for sc in NONLATIN_SCRIPTS if nonlatin_script_counts.get(sc, 0) == 0]
            if nl_share < NONLATIN_LYR_QUOTA_MIN or missing_scripts:
                msg = (
                    f"Non-Latin `<sys_lyr>` share is {nl_share*100:.2f}% "
                    f"(target >= {NONLATIN_LYR_QUOTA_MIN*100:.0f}%)"
                )
                if missing_scripts:
                    msg += f"; missing scripts: {', '.join(missing_scripts)}."
                else:
                    msg += "."
                add_p1(
                    1,
                    "nonlatin_script_coverage",
                    msg,
                    {
                        "sys_lyr_pages": sys_lyr_pages,
                        "nonlatin_sys_lyr_pages": nonlatin_sys_lyr_pages,
                        "nonlatin_share": round(nl_share, 4),
                        "script_counts": {sc: nonlatin_script_counts.get(sc, 0) for sc in NONLATIN_SCRIPTS},
                        "missing_scripts": missing_scripts,
                    },
                )

        # §5.1 Stitched strip reuse cap
        if strip_overused:
            add_p1(5, "stitched_strip_reuse_cap", f"{len(strip_overused)} unique strips used in > {MAX_STITCHED_PAGES_PER_STRIP} stitched pages.")

    # -----------------------------------------------------------------------
    # VARIANCE.md §2.1 10x Rough-Shape Font Diversity (`font_diversity_v4`)
    # -----------------------------------------------------------------------
    n_printed_rows = domain_counts.get("printed", 0)
    n_music_labeled = sum(printed_music_font_counts.values())
    n_text_labeled = sum(printed_text_font_counts.values())
    unique_music_fonts = len(printed_music_font_counts)
    unique_text_fonts = len(printed_text_font_counts)
    distinctive_music_font_share = _pct(printed_distinctive_music_rows, n_music_labeled)
    distinctive_text_font_share = _pct(printed_distinctive_text_rows, n_text_labeled)
    top_music_common = printed_music_font_counts.most_common(10)
    top_text_common = printed_text_font_counts.most_common(10)
    max_single_music_font_share = _pct(top_music_common[0][1], n_music_labeled) if top_music_common else 0.0
    max_single_text_font_share = _pct(top_text_common[0][1], n_text_labeled) if top_text_common else 0.0
    top_10_music_fonts = [
        {"font": k, "count": v, "share": _pct(v, n_music_labeled)}
        for k, v in top_music_common
    ]
    top_10_text_fonts = [
        {"font": k, "count": v, "share": _pct(v, n_text_labeled)}
        for k, v in top_text_common
    ]
    font_div_gate_active = n_printed_rows >= FONT_DIV_MIN_PRINTED_ROWS
    if font_div_gate_active:
        if unique_music_fonts < FONT_DIV_MIN_UNIQUE_MUSIC:
            add_p1(
                2,
                "font_diversity_v4:unique_music_fonts",
                f"Printed unique music fonts = {unique_music_fonts} "
                f"(< {FONT_DIV_MIN_UNIQUE_MUSIC} floor; target >= {FONT_DIV_TARGET_UNIQUE_MUSIC}).",
            )
        if unique_text_fonts < FONT_DIV_MIN_UNIQUE_TEXT:
            add_p1(
                2,
                "font_diversity_v4:unique_text_fonts",
                f"Printed unique text fonts = {unique_text_fonts} "
                f"(< {FONT_DIV_MIN_UNIQUE_TEXT} floor; target >= {FONT_DIV_TARGET_UNIQUE_TEXT}).",
            )
        if max_single_music_font_share > FONT_DIV_MAX_SINGLE_MUSIC_WARN:
            top_mf_name = top_music_common[0][0] if top_music_common else "unknown"
            add_p1(
                2,
                "font_diversity_v4:music_font_monopoly",
                f"Top music font `{top_mf_name}` holds {max_single_music_font_share*100:.1f}% "
                f"(> {FONT_DIV_MAX_SINGLE_MUSIC_WARN*100:.0f}% warn cap; target <= {FONT_DIV_MAX_SINGLE_MUSIC_TARGET*100:.0f}%).",
            )
        if distinctive_music_font_share < FONT_DIV_MIN_DISTINCTIVE_MUSIC_WARN:
            add_p1(
                2,
                "font_diversity_v4:distinctive_music_font_share",
                f"Distinctive/morphed music font share is {distinctive_music_font_share*100:.1f}% "
                f"(< {FONT_DIV_MIN_DISTINCTIVE_MUSIC_WARN*100:.0f}% warn floor; target >= {FONT_DIV_MIN_DISTINCTIVE_MUSIC_TARGET*100:.0f}%).",
            )

    font_diversity_v4: Dict[str, Any] = {
        "printed_rows": n_printed_rows,
        "gate_active": font_div_gate_active,
        "min_printed_rows": FONT_DIV_MIN_PRINTED_ROWS,
        "music_font_labeled_rows": n_music_labeled,
        "text_font_labeled_rows": n_text_labeled,
        "unique_music_fonts": unique_music_fonts,
        "unique_text_fonts": unique_text_fonts,
        "distinctive_music_font_share": distinctive_music_font_share,
        "distinctive_text_font_share": distinctive_text_font_share,
        "max_single_music_font_share": max_single_music_font_share,
        "max_single_text_font_share": max_single_text_font_share,
        "top_10_music_fonts": top_10_music_fonts,
        "top_10_text_fonts": top_10_text_fonts,
    }

    # -----------------------------------------------------------------------
    # VARIANCE.md v4 Joint-Coverage & Zero-Blind-Spot Evaluation
    # -----------------------------------------------------------------------
    if jc_mode == "off":
        joint_coverage_v4: Dict[str, Any] = {
            "mode": "off",
            "enabled": False,
            "p0_pass": True,
        }
    else:
        tab_clef_pages = v4_primitive_counts.get("tab_clef_pages", 0)
        tab_empty_fret_pages = v4_primitive_counts.get("tab_empty_fret", 0)
        tab_empty_fret_rate = round(tab_empty_fret_pages / tab_clef_pages, 4) if tab_clef_pages > 0 else 0.0
        tab_empty_fret_fail = tab_clef_pages > 0 and tab_empty_fret_rate > TAB_EMPTY_FRET_MAX_RATE

        zero_cell_blind_spots: List[Dict[str, Any]] = []
        for prim in JOINT_V4_PRIMITIVES:
            cnt = v4_primitive_counts.get(prim, 0)
            if cnt < 1:
                zero_cell_blind_spots.append({"kind": "primitive", "key": prim, "pages": cnt, "min_pages": 1})
        for tr in JOINT_V4_TRIPLES:
            cnt = v4_triple_counts.get(tr, 0)
            if cnt < 1:
                zero_cell_blind_spots.append({"kind": "triple", "key": tr, "pages": cnt, "min_pages": 1})
        for mod in ("printed", "hw_sim", "real_hw"):
            for cap in ("clean", "photo"):
                cnt = matrix_mod_x_cap[mod].get(cap, 0)
                if cnt < 1:
                    zero_cell_blind_spots.append({"kind": "modality_x_capture", "key": f"{mod}:{cap}", "pages": cnt, "min_pages": 1})
        for band in ("1", "2", "4"):
            for ori in ("portrait", "landscape"):
                cnt = matrix_staff_x_ori[band].get(ori, 0)
                if cnt < 1:
                    zero_cell_blind_spots.append({"kind": "staff_band_x_orientation", "key": f"{band}:{ori}", "pages": cnt, "min_pages": 1})

        joint_p0_fail_reasons: List[str] = []
        if tier_nst_mismatch_count > 0:
            add_p1(
                1,
                "tier_nst_mismatch",
                f"{tier_nst_mismatch_count} rows declare `T1_solo`/`T1` but have structural `max_staves != 1`.",
                tier_nst_mismatch_samples,
            )
        if hw_sim_percussion_fallback_count > 0:
            msg_perc_fb = (
                f"{hw_sim_percussion_fallback_count} `hw_sim` percussion rows fell back to `clef-G-2` "
                f"without `clef-p-2`/`lines-1..4`."
            )
            add_p0(
                1,
                "hw_sim_percussion_fallback",
                msg_perc_fb,
                hw_sim_percussion_fallback_samples,
            )
            if jc_mode == "strict":
                joint_p0_fail_reasons.append("hw_sim_percussion_fallback")
            else:
                # Preserve legacy warn-mode p1 visibility alongside P0 enforcement.
                add_p1(
                    1,
                    "hw_sim_percussion_fallback",
                    msg_perc_fb,
                    hw_sim_percussion_fallback_samples,
                )

        multirest_eq1_count = v4_primitive_counts.get("multirest_eq1", 0)
        if multirest_eq1_count > 0:
            add_p0(
                1,
                "degenerate_multirest_eq1",
                f"{multirest_eq1_count} pages contain degenerate `<multirest> 1` (banned by VARIANCE.md §0.3 / §1.2).",
            )
            if jc_mode == "strict":
                joint_p0_fail_reasons.append("degenerate_multirest_eq1")

        if tab_empty_fret_fail:
            msg_tab = (
                f"TAB empty-fret rate is {tab_empty_fret_rate*100:.2f}% "
                f"({tab_empty_fret_pages}/{tab_clef_pages} TAB pages > {TAB_EMPTY_FRET_MAX_RATE*100:.0f}% cap)."
            )
            if jc_mode == "strict":
                add_p0(1, "joint_v4_tab_empty_fret_guard", msg_tab)
                joint_p0_fail_reasons.append("tab_empty_fret_guard")
            else:
                add_p1(1, "joint_v4_tab_empty_fret_guard", msg_tab)

        enforced_zero_cells = total >= min_joint_rows
        if enforced_zero_cells and zero_cell_blind_spots:
            sample_keys = [f"{z['kind']}:{z['key']}" for z in zero_cell_blind_spots[:12]]
            msg_zc = (
                f"{len(zero_cell_blind_spots)} VARIANCE.md v4 zero-cell blind spots detected "
                f"(total={total} >= min_joint_rows={min_joint_rows}): {', '.join(sample_keys)}."
            )
            if jc_mode == "strict":
                add_p0(1, "joint_v4_zero_cell_blind_spots", msg_zc, zero_cell_blind_spots[:30])
                joint_p0_fail_reasons.append("zero_cell_blind_spots")
            else:
                add_p1(1, "joint_v4_zero_cell_blind_spots", msg_zc, zero_cell_blind_spots[:30])

        joint_p0_pass = len(joint_p0_fail_reasons) == 0

        joint_coverage_v4 = {
            "mode": jc_mode,
            "enabled": True,
            "min_joint_rows": min_joint_rows,
            "zero_cell_gate_active": enforced_zero_cells,
            "p0_pass": joint_p0_pass,
            "p0_fail_reasons": joint_p0_fail_reasons,
            "zero_cell_blind_spot_count": len(zero_cell_blind_spots),
            "zero_cell_blind_spots": zero_cell_blind_spots,
            "staff_band_distribution": {
                b: {"count": staff_band_counts.get(b, 0), "share": _pct(staff_band_counts.get(b, 0), total)}
                for b in STAFF_BANDS
                if staff_band_counts.get(b, 0) > 0
            },
            "tier_nst_mismatch": {
                "count": tier_nst_mismatch_count,
                "samples": tier_nst_mismatch_samples,
            },
            "hw_sim_percussion_fallback": {
                "count": hw_sim_percussion_fallback_count,
                "samples": hw_sim_percussion_fallback_samples,
            },
            "primitives": {
                p: {
                    "pages": v4_primitive_counts.get(p, 0),
                    "share": _pct(v4_primitive_counts.get(p, 0), bekern_pages_total),
                }
                for p in JOINT_V4_PRIMITIVES
            },
            "primitive_details": {
                "multirest_eq1_degenerate_pages": v4_primitive_counts.get("multirest_eq1", 0),
                "multirest_length_buckets": {
                    b: multirest_bucket_counts.get(b, 0) for b in ("2-3", "4-7", "8-15", "16-31", "32+")
                },
                "multirest_plus_cue_1staff_pages": v4_primitive_counts.get("multirest_plus_cue", 0),
                "dual_std_tab_pages": v4_primitive_counts.get("dual_std_tab", 0),
                "hopo_pages": v4_primitive_counts.get("hopo", 0),
                "bend_pages": v4_primitive_counts.get("bend", 0),
                "breath_pages": v4_primitive_counts.get("breath", 0),
                "caesura_pages": v4_primitive_counts.get("caesura", 0),
                "orch_dir_markings_pages": v4_primitive_counts.get("orch_dir_markings", 0),
                "inst_change_pages": v4_primitive_counts.get("inst_change", 0),
                "has_chord_diagrams_pages": v4_primitive_counts.get("has_chord_diagrams", 0),
            },
            "tab_empty_fret_guard": {
                "tab_clef_pages": tab_clef_pages,
                "tab_empty_fret_pages": tab_empty_fret_pages,
                "tab_empty_fret_rate": tab_empty_fret_rate,
                "max_allowed_rate": TAB_EMPTY_FRET_MAX_RATE,
                "pass": not tab_empty_fret_fail,
            },
            "matrices": {
                "staff_band_x_orientation": {
                    b: dict(matrix_staff_x_ori[b])
                    for b in STAFF_BANDS
                    if matrix_staff_x_ori.get(b)
                },
                "staff_band_x_modality": {
                    b: dict(matrix_staff_x_mod[b])
                    for b in STAFF_BANDS
                    if matrix_staff_x_mod.get(b)
                },
                "modality_x_capture": {
                    m: dict(matrix_mod_x_cap[m])
                    for m in JOINT_MODALITIES
                    if matrix_mod_x_cap.get(m)
                },
            },
            "surgical_triples": {
                tr: {"pages": v4_triple_counts.get(tr, 0), "share": _pct(v4_triple_counts.get(tr, 0), total)}
                for tr in JOINT_V4_TRIPLES
            },
            "hw_meta_coverage": {
                "rows_with_hw_meta": hw_meta_rows,
                "share": _pct(hw_meta_rows, total),
                "subera": dict(hw_meta_subera.most_common()),
                "implement": dict(hw_meta_implement.most_common()),
                "substrate": dict(hw_meta_substrate.most_common()),
                "binding": dict(hw_meta_binding.most_common()),
                "is_tablet_stylus_count": hw_meta_tablet_stylus,
                "has_rehearsal_marks_count": hw_meta_rehearsal_marks,
            },
            "capture_profile_distribution": dict(capture_profile_counts.most_common()),
            "binding_mode_distribution": dict(binding_mode_counts.most_common()),
            "multilingual_sys_lyr_by_domain": {
                dom: {
                    "sys_lyr_pages": info["sys_lyr_pages"],
                    "nonlatin_pages": info["nonlatin_pages"],
                    "nonlatin_share": _pct(info["nonlatin_pages"], info["sys_lyr_pages"]),
                    "tag_counts": dict(info["tags"].most_common()),
                }
                for dom, info in multiling_lyr_by_domain.items()
            },
        }

    # -----------------------------------------------------------------------
    # VARIANCE.md v5 10D Hypercube Finalization & Exit-2 P0 Wiring
    # -----------------------------------------------------------------------
    v5_report = v5_acc.finalize() if v5_acc is not None else None
    if v5_report is not None:
        for hv in v5_report.get("hygiene", {}).get("p0_violations", []):
            vcode = str(hv.get("code") or "v5_hygiene_violation")
            add_p0(1, vcode, f"VARIANCE.md v5 hygiene P0 violation: {vcode} ({hv}).", hv)
        if v5_report.get("enforce_p0"):
            t2_zc = int(v5_report.get("t2_covering_array", {}).get("zero_cells_count", 0))
            if t2_zc > 0:
                add_p0(
                    1,
                    "v5_t2_zero_cells",
                    f"VARIANCE.md v5 10D has {t2_zc} zero-coverage t=2 cells (total={total} >= min_joint_rows={min_joint_rows}).",
                    v5_report.get("t2_covering_array", {}).get("top_zero_cells", [])[:20],
                )
            t3_defs = v5_report.get("t3_risk_slices", {}).get("deficits", [])
            if t3_defs:
                add_p0(
                    1,
                    "v5_t3_slice_deficits",
                    f"VARIANCE.md v5 10D has {len(t3_defs)} under-covered t=3 risk slices.",
                    t3_defs[:15],
                )

    # -----------------------------------------------------------------------
    # VARIANCE.md v6.3 Micro-Variation (M0-M10) & G2/G3/G5/G7/G10 Audit
    # -----------------------------------------------------------------------
    if v6_mode == "off":
        micro_v6_audit: Dict[str, Any] = {
            "enabled": False,
            "mode": "off",
            "p0_pass": True,
            "n_micro_v6": 0,
            "n_legacy_skipped": total,
            "p0_violations": [],
            "dead_knobs": [],
        }
    else:
        micro_v6_audit = audit_micro_v6(
            row_list,
            mode=v6_mode,
            min_entropy_rows=knob_entropy_min_rows,
        )
        for v6v in micro_v6_audit.get("p0_violations", []):
            code = str(v6v.get("code", ""))
            msg = str(v6v.get("message", ""))
            samples = v6v.get("samples")
            if v6v.get("per_row", True) or v6v.get("corpus_p0", False):
                add_p0(2, code, msg, samples)
            else:
                # Corpus-level G10 dead-knob entropy blocker
                if v6_mode == "strict" or knob_entropy:
                    add_p0(2, code, msg, samples)
                else:
                    add_p1(2, code, msg, samples)

    # -----------------------------------------------------------------------
    # VARIANCE.md v6.3 G9 Anti-Fingerprinting & G6 FFT HF/MF IQR Audit
    # -----------------------------------------------------------------------
    if anti_fingerprint:
        anti_fingerprint_audit = audit_anti_fingerprint(
            row_list,
            sample_n=int(anti_fingerprint_sample_n),
            min_group=int(anti_fingerprint_min_group),
        )
        for g9v in anti_fingerprint_audit.get("p0_violations", []):
            add_p0(5, str(g9v.get("code", "g9_p0")), str(g9v.get("message", "")), g9v)
        for g9w in anti_fingerprint_audit.get("p1_warnings", []):
            add_p1(5, str(g9w.get("code", "g9_p1")), str(g9w.get("message", "")), g9w)
    else:
        anti_fingerprint_audit = {
            "enabled": False,
            "p0_pass": True,
            "p0_violations": [],
            "p1_warnings": [],
        }

    # -----------------------------------------------------------------------
    # VARIANCE.md v6.5 Rare-Token / Symbol-Soup Coverage & Sim2Real Anchor Audit
    # -----------------------------------------------------------------------
    variance_v65_audit = audit_v65_coverage_and_sim2real(
        row_list,
        enforce=bool(check_v65),
    )
    if check_v65:
        for v65v in variance_v65_audit.get("violations", []):
            vcode = str(v65v.get("code") or "v65_violation")
            vaxis = int(v65v.get("axis", 3 if "sim2real" in vcode else 1))
            add_p0(vaxis, vcode, str(v65v.get("message", "")), v65v)

    summary: Dict[str, Any] = {
        "name": name,
        "schema_version": "variance_v6.3",
        "row_count": total,
        "p0_pass": len(p0_blockers) == 0,
        "p0_blocker_count": len(p0_blockers),
        "p0_blockers": p0_blockers,
        "p1_warning_count": len(p1_warnings),
        "p1_warnings": p1_warnings,
        "unique_works": len(work_counts),
        "unique_composers_known": len(known_composers),
        "unknown_composer_share": unknown_composer_share,
        "top_composer_share": top_composer_share,
        "composer_cap_flagged": top_composer_share > COMPOSER_CAP,
        "top_composers": top_composers,
        "top_work_share": top_work_share,
        "work_cap_flagged": top_work_share > WORK_CAP,
        "top_works": top_works,
        "real_hw_scarcity_advisory": is_real_hw_only_manifest,
        "domain_distribution": _dist_dict(domain_counts, total),
        "era_distribution": _dist_dict(era_counts, total),
        "real_hw_era_distribution": _dist_dict(real_hw_era_counts, n_real_hw),
        "synth_hw_era_distribution": _dist_dict(synth_hw_era_counts, n_synth_hw),
        "instrumentation_tier_distribution": _dist_dict(tier_counts, total),
        "style_distribution": _dist_dict(style_counts, total),
        "purpose_distribution": _dist_dict(purpose_counts, total),
        "orientation_distribution": _dist_dict(orientation_counts, total),
        "photo_or_clean_distribution": _dist_dict(photo_counts, total),
        "p_eff_summary": {
            "p_on": p_on,
            "global_p_off": global_p_off,
            "global_p_eff": global_p_eff,
            "per_domain": per_domain_p_eff,
        },
        "dpi_distribution": _dist_dict(dpi_bucket_counts, sum(dpi_bucket_counts.values())),
        "notation_tail_distribution": _dist_dict(notation_tail_counts, bekern_pages_total),
        "archive_distribution": _dist_dict(archive_counts, total),
        "harm_audit": {
            "printed_bekern_pages": printed_bekern_pages,
            "printed_harm_pages": printed_harm_pages,
            "printed_harm_rate": _pct(printed_harm_pages, printed_bekern_pages),
            "regex_leak_count": harm_leak_count,
            "leak_samples": harm_leak_samples,
        },
        "unicode_nfc_audit": {
            "non_nfc_span_count": unicode_non_nfc_count,
            "samples": unicode_non_nfc_samples,
        },
        "nonlatin_script_coverage": {
            "sys_lyr_pages": sys_lyr_pages,
            "nonlatin_sys_lyr_pages": nonlatin_sys_lyr_pages,
            "nonlatin_share": _pct(nonlatin_sys_lyr_pages, sys_lyr_pages),
            "script_counts": {sc: nonlatin_script_counts.get(sc, 0) for sc in NONLATIN_SCRIPTS},
        },
        "bekern_canon_audit": canon_audit,
        "multirest_hygiene_audit": {
            "inline_bar_rest_rows": multirest_inline_bar_rest_rows,
            "uncollapsed_tail_rows": multirest_uncollapsed_tail_rows,
            "inline_bar_rest_samples": multirest_inline_bar_rest_samples,
            "uncollapsed_tail_samples": multirest_uncollapsed_tail_samples,
        },
        "pixel_hygiene_audit": pixel_audit,
        "split_dedup_audit": {
            "group_leak_count": len(group_leak_keys),
            "dhash_leak_count": len(dhash_leak_keys),
            "strip_overlap_count": len(strip_overlap_keys),
        },
        "eval_blocklist_audit": {
            "leak_count": eval_leak_count,
            "samples": eval_leak_samples,
        },
        "v3_schema_audit": {
            "enforced": require_v3_schema,
            "violation_count": v3_schema_fail_count,
            "samples": v3_schema_samples,
        },
        "bekern_full_audit": {
            "enforced": require_bekern_full,
            "l3_poison_count": pre_bekern_full_l3_poison_count,
            "l3_poison_samples": pre_bekern_full_l3_poison_samples,
            "non_full_music_count": non_bekern_full_count,
            "non_full_music_samples": non_bekern_full_samples,
        },
        "manifest_lineage_tier": (
            "TIER2_ART4_PRIVATE_TRAIN" if art4_private_train_rows > 0 else "TIER1_CLEAN_ROOM"
        ),
        "art4_private_train_rows": art4_private_train_rows,
        "art4_private_train_status": ART4_PASS_STATUS if art4_private_train_rows > 0 else "NONE",
        "license_compliance": {
            "compliant_count": license_ok,
            "non_compliant_count": license_bad,
            "non_compliant_share": _pct(license_bad, total),
            "pass": license_bad == 0,
            "art4_private_train_rows": art4_private_train_rows,
            "art4_private_train_status": ART4_PASS_STATUS if art4_private_train_rows > 0 else "NONE",
            "art4_private_train_slugs": dict(art4_slug_counts.most_common()),
            "violation_reasons": dict(violation_reasons.most_common(20)),
            "license_distribution": _dist_dict(license_counts, total),
        },
        "legal_chain_audit": {
            "enforced": require_legal_chain,
            "violation_count": legal_chain_fail_count,
            "samples": legal_chain_samples,
        },
        "explicit_provenance_coverage": {
            pf: _pct(provenance_present.get(pf, 0), total) for pf in prov_fields
        },
        "font_diversity_v4": font_diversity_v4,
        "joint_coverage_v4": joint_coverage_v4,
        "variance_v5_10d": v5_report,
        "micro_v6_audit": micro_v6_audit,
        "anti_fingerprint_audit": anti_fingerprint_audit,
        "rare_token_audit": audit_rare_tokens(rows),
        "variance_v65_audit": variance_v65_audit,
    }
    summary["gap_report"] = build_gap_report(summary)
    return summary


def audit_rare_tokens(
    rows: Sequence[Dict[str, Any]],
    floors: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Non-breaking [P1] rare-token & structural primitive training-share audit (VARIANCE.md §0.4).

    Reports per-token coverage, share, floor, deficit, pages_needed, and deficit
    warnings across all flagged rare tokens/primitives without ever failing P0.
    """
    active_floors = dict(RARE_TOKEN_FLOORS if floors is None else floors)
    total = len(rows)
    counts: Counter[str] = Counter()

    for row in rows:
        raw_bk = row.get("bekerns")
        sys_texts: List[str] = []
        if isinstance(raw_bk, str):
            sys_texts = [raw_bk]
        elif isinstance(raw_bk, (list, tuple)):
            for entry in raw_bk:
                if isinstance(entry, str) and entry:
                    resolved = resolve_bekern_entry(entry)
                    sys_texts.append(resolved if resolved else entry)
        joined = "\n".join(sys_texts)

        if _RARE_PEDAL_DAMPER_RE.search(joined):
            counts["pedal_damper"] += 1

        has_mr_ge2 = False
        for m in _V4_MULTIREST_RE.finditer(joined):
            g = m.group(1) or m.group(2)
            if g and int(g) >= 2:
                has_mr_ge2 = True
                break
        if has_mr_ge2:
            counts["multirest_ge2"] += 1

        # Cutaway: explicit <staff-hidden> token OR varying staff count across systems (min_st < max_st)
        per_sys_staves: List[int] = []
        for stxt in sys_texts:
            if not stxt.strip():
                continue
            n_def = stxt.count("<staff-def>")
            if n_def > 0:
                per_sys_staves.append(n_def)
            else:
                # Count staves in first bar via <staff> separators (+1)
                first_bar = stxt.split(" bar")[0]
                per_sys_staves.append(first_bar.count("<staff>") + 1)
        is_cutaway = bool(_RARE_STAFF_HIDDEN_RE.search(joined)) or (
            len(per_sys_staves) >= 2 and min(per_sys_staves) < max(per_sys_staves)
        )
        if is_cutaway:
            counts["staff_hidden_cutaway"] += 1

        if _RARE_CLEF_OCT_EXT_RE.search(joined):
            counts["clef_octave_ext"] += 1

        if _RARE_SLASH_TOK_RE.search(joined):
            counts["slash_notation"] += 1

        if _V4_MREP_RE.search(joined):
            counts["mrep"] += 1

        if _V4_CUE_RE.search(joined):
            counts["cue"] += 1

        if _RARE_TAB_TOK_RE.search(joined):
            counts["tab"] += 1

        if (
            _V4_PERC_RE.search(joined)
            and _RARE_VOICE2_RE.search(joined)
            and _RARE_DRUM_NH_RE.search(joined)
        ):
            counts["drumkit_2voice"] += 1

        max_st = max(per_sys_staves) if per_sys_staves else 0
        for mk in ("max_staves", "n_staves", "staves"):
            mv = row.get(mk)
            if isinstance(mv, (int, float)) and not isinstance(mv, bool):
                max_st = max(max_st, int(mv))
        if max_st >= 8 or str(row.get("tier") or "") == "T6_large_band_orch":
            counts["orchestral_8plus"] += 1

    per_token: Dict[str, Dict[str, Any]] = {}
    warnings: List[Dict[str, Any]] = []
    for key, floor in active_floors.items():
        cnt = int(counts.get(key, 0))
        share = (cnt / total) if total > 0 else 0.0
        deficit = max(0.0, float(floor) - share) if total > 0 else float(floor)
        pages_needed = max(0, int(math.ceil(float(floor) * total)) - cnt) if total > 0 else 0
        ok = (share >= float(floor)) if total > 0 else True
        per_token[key] = {
            "count": cnt,
            "share": round(share, 6),
            "floor": float(floor),
            "deficit": round(deficit, 6),
            "pages_needed": pages_needed,
            "pass": ok,
        }
        if total > 0 and not ok:
            warnings.append(
                {
                    "code": f"rare_token_deficit:{key}",
                    "token": key,
                    "count": cnt,
                    "share": round(share, 6),
                    "floor": float(floor),
                    "deficit": round(deficit, 6),
                    "pages_needed": pages_needed,
                    "message": (
                        f"Rare token '{key}' share {share * 100:.2f}% ({cnt}/{total}) "
                        f"below VARIANCE.md §0.4 floor {floor * 100:.2f}% "
                        f"(need +{pages_needed} pages)"
                    ),
                }
            )

    return {
        "row_count": total,
        "p0_pass": True,  # Strictly non-breaking [P1] coverage guarantee
        "all_pass": len(warnings) == 0,
        "deficit_count": len(warnings),
        "per_token": per_token,
        "warnings": warnings,
    }


def is_sim2real_refined_row(row: Dict[str, Any]) -> bool:
    """Return True if a manifest row represents a Sim2Real-refined (EpeInkRefiner) hw_sim page."""
    if row.get("sim2real_refined") is True:
        return True
    hw_meta = row.get("hw_meta")
    if isinstance(hw_meta, dict):
        if hw_meta.get("sim2real_refined") is True:
            return True
        if _SIM2REAL_REFINED_RE.search(str(hw_meta.get("refiner") or "")):
            return True
    for key in ("domain", "generator", "source_id", "stage", "sim2real_stage"):
        val = row.get(key)
        if isinstance(val, str) and val and _SIM2REAL_REFINED_RE.search(val):
            return True
    return False


def audit_v65_coverage_and_sim2real(
    rows: Sequence[Dict[str, Any]],
    *,
    enforce: bool = False,
) -> Dict[str, Any]:
    """VARIANCE.md v6.5 Rare-Token / Symbol-Soup Coverage & Sim2Real Anchor Check.

    Non-breaking summary metric by default; enforced as [P0] Exit 2 when ``--check-v65``
    (``enforce=True``) is enabled:
      1. Checks presence of rare BigBand/piano token families (``mrep-``, ``<harm>``,
         ``<slash-start>``/``nh-slash``, ``pedal-``, ``15ma``, ``Coda``/``Segno``).
      2. If any ``sim2real_refined`` rows are present in the manifest, verifies that:
         - raw ``hw_sim`` anchor ratio is ``>= 35%`` of the combined ``hw_sim`` pool, and
         - ``18c-21c`` era floors still hold (``era=unknown <= 5%`` and known-era
           ``20c_21c`` share in ``[50%, 65%]``).
    """
    total = len(rows)
    n_music_rows = 0
    symbol_soup_rows = 0
    family_counts: Counter[str] = Counter()

    n_sim2real_refined = 0
    n_raw_hw_sim = 0
    hw_sim_era_counts: Counter[str] = Counter()

    for row in rows:
        dom = infer_domain(row)
        is_nc = (dom == "neg_control") or bool(row.get("is_negative_control"))

        # Track symbol_soup provenance
        if row.get("is_symbol_soup") is True or any(
            isinstance(row.get(k), str) and _SYMBOL_SOUP_RE.search(str(row.get(k)))
            for k in ("generator", "source_id", "style", "source")
        ):
            symbol_soup_rows += 1

        # Track Sim2Real refined vs raw hw_sim anchor pool & era distribution
        is_refined = is_sim2real_refined_row(row)
        if is_refined or dom in SYNTH_HW_DOMAINS:
            if is_refined:
                n_sim2real_refined += 1
            else:
                n_raw_hw_sim += 1
            comp_raw = str(row.get("composer") or "")
            comp_key = _norm_composer(comp_raw) if "_norm_composer" in globals() else comp_raw.strip().lower()
            era = infer_era(row, comp_key, comp_raw)
            hw_sim_era_counts[era] += 1

        if is_nc:
            continue
        n_music_rows += 1

        raw_bk = row.get("bekerns")
        sys_texts: List[str] = []
        if isinstance(raw_bk, str):
            sys_texts = [raw_bk]
        elif isinstance(raw_bk, (list, tuple)):
            for entry in raw_bk:
                if isinstance(entry, str) and entry:
                    resolved = resolve_bekern_entry(entry)
                    sys_texts.append(resolved if resolved else entry)
        joined = "\n".join(sys_texts)

        for fam_name, pat in V65_RARE_TOKEN_FAMILIES.items():
            if pat.search(joined):
                family_counts[fam_name] += 1

    missing_families = [
        fam for fam in V65_RARE_TOKEN_FAMILIES if n_music_rows > 0 and family_counts.get(fam, 0) == 0
    ]

    violations: List[Dict[str, Any]] = []
    if missing_families:
        violations.append(
            {
                "axis": 1,
                "code": "v65_missing_rare_token_families",
                "missing_families": list(missing_families),
                "message": (
                    f"VARIANCE.md v6.5 missing rare BigBand/piano token families "
                    f"({len(missing_families)}/{len(V65_RARE_TOKEN_FAMILIES)}): "
                    f"{', '.join(missing_families)}."
                ),
            }
        )

    n_hw_sim_total = n_raw_hw_sim + n_sim2real_refined
    has_sim2real = n_sim2real_refined > 0
    raw_anchor_ratio: Optional[float] = (
        (n_raw_hw_sim / float(n_hw_sim_total)) if n_hw_sim_total > 0 else None
    )
    raw_anchor_pass = True
    era_floors_pass = True
    era_unknown_share: Optional[float] = None
    era_20c_21c_share: Optional[float] = None

    if has_sim2real:
        if raw_anchor_ratio is None or raw_anchor_ratio < SIM2REAL_RAW_ANCHOR_MIN - 1e-9:
            raw_anchor_pass = False
            violations.append(
                {
                    "axis": 3,
                    "code": "v65_sim2real_raw_anchor_floor",
                    "raw_hw_sim_rows": n_raw_hw_sim,
                    "sim2real_refined_rows": n_sim2real_refined,
                    "total_hw_sim_pool": n_hw_sim_total,
                    "raw_anchor_ratio": round(raw_anchor_ratio or 0.0, 6),
                    "min_required": SIM2REAL_RAW_ANCHOR_MIN,
                    "message": (
                        f"VARIANCE.md v6.5 Sim2Real raw hw_sim anchor ratio is "
                        f"{(raw_anchor_ratio or 0.0) * 100:.2f}% ({n_raw_hw_sim}/{n_hw_sim_total}) "
                        f"< {SIM2REAL_RAW_ANCHOR_MIN * 100:.0f}% floor."
                    ),
                }
            )

        era_unknown_share = hw_sim_era_counts.get("unknown", 0) / float(n_hw_sim_total)
        if era_unknown_share > ERA_UNKNOWN_CAP + 1e-9:
            era_floors_pass = False
            violations.append(
                {
                    "axis": 3,
                    "code": "v65_sim2real_era_unknown_cap",
                    "era_unknown_share": round(era_unknown_share, 6),
                    "max_allowed": ERA_UNKNOWN_CAP,
                    "message": (
                        f"VARIANCE.md v6.5 Sim2Real hw_sim pool `era=unknown` is "
                        f"{era_unknown_share * 100:.2f}% (> {ERA_UNKNOWN_CAP * 100:.1f}% cap)."
                    ),
                }
            )

        known_hw_sim = n_hw_sim_total - hw_sim_era_counts.get("unknown", 0)
        if known_hw_sim > 0:
            era_20c_21c_share = hw_sim_era_counts.get("20c_21c", 0) / float(known_hw_sim)
            if (
                era_20c_21c_share < SYNTH_HW_ERA_20C_21C_MIN - 1e-9
                or era_20c_21c_share > SYNTH_HW_ERA_20C_21C_MAX + 1e-9
            ):
                era_floors_pass = False
                violations.append(
                    {
                        "axis": 3,
                        "code": "v65_sim2real_era_20c_21c_band",
                        "era_20c_21c_share": round(era_20c_21c_share, 6),
                        "min_allowed": SYNTH_HW_ERA_20C_21C_MIN,
                        "max_allowed": SYNTH_HW_ERA_20C_21C_MAX,
                        "message": (
                            f"VARIANCE.md v6.5 Sim2Real hw_sim pool `20c_21c` share is "
                            f"{era_20c_21c_share * 100:.2f}% (outside "
                            f"[{SYNTH_HW_ERA_20C_21C_MIN * 100:.0f}%, {SYNTH_HW_ERA_20C_21C_MAX * 100:.0f}%] band)."
                        ),
                    }
                )
        else:
            era_floors_pass = False
            violations.append(
                {
                    "axis": 3,
                    "code": "v65_sim2real_era_20c_21c_band",
                    "era_20c_21c_share": 0.0,
                    "min_allowed": SYNTH_HW_ERA_20C_21C_MIN,
                    "max_allowed": SYNTH_HW_ERA_20C_21C_MAX,
                    "message": (
                        "VARIANCE.md v6.5 Sim2Real hw_sim pool has 0 known-era rows "
                        "(cannot satisfy 18c-21c era floors)."
                    ),
                }
            )

    return {
        "schema_version": "variance_v6.5",
        "enforced": bool(enforce),
        "row_count": total,
        "music_row_count": n_music_rows,
        "symbol_soup_rows": symbol_soup_rows,
        "rare_token_families": {
            fam: {
                "count": int(family_counts.get(fam, 0)),
                "share": _pct(family_counts.get(fam, 0), n_music_rows),
                "present": family_counts.get(fam, 0) > 0,
            }
            for fam in V65_RARE_TOKEN_FAMILIES
        },
        "missing_rare_token_families": missing_families,
        "all_rare_families_present": len(missing_families) == 0,
        "sim2real": {
            "has_sim2real_refined": has_sim2real,
            "sim2real_refined_rows": n_sim2real_refined,
            "raw_hw_sim_rows": n_raw_hw_sim,
            "total_hw_sim_pool": n_hw_sim_total,
            "raw_anchor_ratio": round(raw_anchor_ratio, 6) if raw_anchor_ratio is not None else None,
            "raw_anchor_min": SIM2REAL_RAW_ANCHOR_MIN,
            "raw_anchor_pass": raw_anchor_pass,
            "era_distribution": _dist_dict(hw_sim_era_counts, n_hw_sim_total),
            "era_unknown_share": round(era_unknown_share, 6) if era_unknown_share is not None else None,
            "era_20c_21c_share": round(era_20c_21c_share, 6) if era_20c_21c_share is not None else None,
            "era_floors_pass": era_floors_pass,
        },
        "p0_pass": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
    }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = ["# VARIANCE.md v3 — 6-Axis CI Audit Report", ""]
    sections = list(report["manifests"].values())
    if "combined" in report and report["combined"]:
        sections.append(report["combined"])

    for sec in sections:
        verdict = "PASS" if sec.get("p0_pass", True) else f"FAIL ({sec.get('p0_blocker_count', 0)} P0 blockers)"
        lines.append(f"## {sec['name']} (`{sec['row_count']:,}` rows) — **{verdict}**")
        lines.append(
            f"- **Works / Composers:** {sec['unique_works']:,} unique works | "
            f"{sec['unique_composers_known']:,} known composers "
            f"(unknown composer: {sec['unknown_composer_share']*100:.1f}%)"
        )
        tc = sec["top_composers"][0] if sec["top_composers"] else {"name": "none", "share": 0.0}
        tw = sec["top_works"][0] if sec["top_works"] else {"work_id": "none", "share": 0.0}
        cap_tier = "P1 Advisory — Real-HW Scarcity Policy" if sec.get("real_hw_scarcity_advisory") else "P0"
        cap_fail_lbl = "ADVISORY" if sec.get("real_hw_scarcity_advisory") else "FAIL"
        lines.append(
            f"- **Concentration Caps ({cap_tier}):** top composer `{tc['name']}` = {tc['share']*100:.1f}% "
            f"({f'{cap_fail_lbl} >15%' if sec['composer_cap_flagged'] else 'OK <=15%'}) | "
            f"top work `{tw['work_id']}` = {tw['share']*100:.1f}% "
            f"({f'{cap_fail_lbl} >5%' if sec['work_cap_flagged'] else 'OK <=5%'})"
        )
        era_str = ", ".join(
            f"{k}={sec['era_distribution'].get(k, {}).get('share', 0)*100:.1f}%"
            for k in ("<=18c", "19c", "20c_21c", "unknown")
        )
        lines.append(f"- **Era (All):** {era_str}")
        pe = sec.get("p_eff_summary", {})
        lines.append(
            f"- **Photo / Clean (`p_eff`):** p_off={pe.get('global_p_off', 0)*100:.1f}%, "
            f"p_on={pe.get('p_on', 0)*100:.1f}%, p_eff={pe.get('global_p_eff', 0)*100:.1f}%"
        )
        lic = sec["license_compliance"]
        lines.append(
            f"- **License & Quarantine (P0):** {'PASS' if lic['pass'] else 'FAIL'} "
            f"({lic['compliant_count']:,} ok, {lic['non_compliant_count']:,} violations)"
        )
        if sec.get("art4_private_train_rows", 0) > 0:
            lines.append(
                f"- **Tier-2 Art. 4 / § 107 Private-Training-Only:** {ART4_PASS_STATUS} "
                f"({sec['art4_private_train_rows']:,} rows: {lic.get('art4_private_train_slugs', {})})"
            )
        jc = sec.get("joint_coverage_v4")
        if isinstance(jc, dict) and jc.get("enabled"):
            jc_verdict = "PASS" if jc.get("p0_pass", True) else "FAIL"
            zc_cnt = jc.get("zero_cell_blind_spot_count", 0)
            tab_g = jc.get("tab_empty_fret_guard", {})
            lines.append(
                f"- **Joint Coverage v4 (`{jc.get('mode')}`):** {jc_verdict} | "
                f"zero-cell blind spots={zc_cnt} | "
                f"tab_empty_fret={tab_g.get('tab_empty_fret_pages', 0)}/{tab_g.get('tab_clef_pages', 0)} "
                f"({tab_g.get('tab_empty_fret_rate', 0.0)*100:.1f}%) | "
                f"tier_nst_mismatch={jc.get('tier_nst_mismatch', {}).get('count', 0)}"
            )
        fd = sec.get("font_diversity_v4")
        if isinstance(fd, dict) and (fd.get("music_font_labeled_rows", 0) > 0 or fd.get("gate_active")):
            lines.append(
                f"- **Font Diversity v4 (printed={fd.get('printed_rows', 0):,}):** "
                f"music={fd.get('unique_music_fonts', 0)} unique "
                f"(distinctive={fd.get('distinctive_music_font_share', 0.0)*100:.1f}%, "
                f"max_single={fd.get('max_single_music_font_share', 0.0)*100:.1f}%) | "
                f"text={fd.get('unique_text_fonts', 0)} unique "
                f"(distinctive={fd.get('distinctive_text_font_share', 0.0)*100:.1f}%, "
                f"max_single={fd.get('max_single_text_font_share', 0.0)*100:.1f}%)"
            )
        mv6 = sec.get("micro_v6_audit")
        if isinstance(mv6, dict) and mv6.get("enabled") and (
            mv6.get("n_micro_v6", 0) > 0 or mv6.get("p0_violation_count", 0) > 0
        ):
            mv6_verdict = "PASS" if mv6.get("p0_pass", True) else "FAIL"
            lines.append(
                f"- **Micro-Variation v6.3 (`{mv6.get('mode')}`):** {mv6_verdict} | "
                f"n_micro_v6={mv6.get('n_micro_v6', 0):,} "
                f"(legacy_skipped={mv6.get('n_legacy_skipped', 0):,}) | "
                f"dead_knobs={mv6.get('dead_knob_count', 0)} "
                f"(entropy_gate={'ON' if mv6.get('entropy_gate_active') else 'OFF'})"
            )
        af = sec.get("anti_fingerprint_audit")
        if isinstance(af, dict) and af.get("enabled"):
            af_verdict = "PASS" if af.get("p0_pass", True) else "FAIL"
            g6 = af.get("g6_fft_hf_mf_iqr", {})
            iqr_str = f"{g6.get('iqr'):.4f}" if isinstance(g6.get("iqr"), (int, float)) else "n/a"
            lines.append(
                f"- **Anti-Fingerprinting G9 / G6 FFT (`n={af.get('n_visual_extracted', 0)}`):** "
                f"{af_verdict} | p0_violations={af.get('p0_violation_count', 0)} | "
                f"FFT HF/MF IQR={iqr_str}"
            )
        v65 = sec.get("variance_v65_audit")
        if isinstance(v65, dict) and (
            v65.get("enforced")
            or v65.get("sim2real", {}).get("has_sim2real_refined")
            or v65.get("symbol_soup_rows", 0) > 0
        ):
            v65_verdict = "PASS" if v65.get("p0_pass", True) else "FAIL"
            s2r = v65.get("sim2real", {})
            anchor_str = (
                f"{s2r.get('raw_anchor_ratio') * 100:.1f}%"
                if isinstance(s2r.get("raw_anchor_ratio"), (int, float))
                else "n/a"
            )
            lines.append(
                f"- **VARIANCE v6.5 (Rare Tokens / Symbol-Soup / Sim2Real):** {v65_verdict} | "
                f"missing_families={len(v65.get('missing_rare_token_families', []))} | "
                f"symbol_soup={v65.get('symbol_soup_rows', 0):,} | "
                f"sim2real_refined={s2r.get('sim2real_refined_rows', 0):,} "
                f"(raw_anchor={anchor_str})"
            )
        if sec.get("p0_blockers"):
            lines.append("- **[P0] Hard Blockers (Exit 2):**")
            for b in sec["p0_blockers"]:
                lines.append(f"  - **[Axis {b['axis']}] `{b['code']}`:** {b['message']}")
        if sec.get("p1_warnings"):
            lines.append(f"- **[P1] Quota Warnings ({len(sec['p1_warnings'])}):**")
            for w in sec["p1_warnings"][:15]:
                lines.append(f"  - **[Axis {w['axis']}] `{w['code']}`:** {w['message']}")
        lines.append("")
    st_aud = report.get("stream_telemetry_audit")
    if isinstance(st_aud, dict) and st_aud.get("enabled"):
        st_verdict = "PASS" if st_aud.get("p0_pass", True) else f"FAIL ({st_aud.get('p0_violation_count', 0)} P0-Stream CI violations)"
        st_sum = st_aud.get("summary", {})
        lines.append(f"## Stream Telemetry (`{st_aud.get('stream_path', '')}`) — **{st_verdict}**")
        lines.append(
            f"- **Window / Total:** {st_sum.get('window_samples', 0):,} / {st_sum.get('total_samples', 0):,} | "
            f"jit_fallback={st_sum.get('jit_fallback_rate', 0.0)*100:.2f}% | "
            f"p_eff={st_sum.get('p_eff', 0.0)*100:.2f}% | "
            f"max_repeat={st_sum.get('max_repeat_count', 0)}x | "
            f"dead_knobs={len(st_sum.get('dead_knobs', []))}"
        )
        for v in st_aud.get("p0_violations", []):
            lines.append(f"  - **[P0-Stream CI] `{v.get('code')}`:** {v.get('message')}")
        lines.append("")
    return "\n".join(lines)


_CC_BY_RE = re.compile(
    r"\bcc[\s\-]*by(?![\s\-]*nc\b)(?![\s\-]*nd\b)(?![\s\-]*sa\b)\b",
    re.IGNORECASE,
)


def emit_legal_ledger(
    out_dir: Path,
    rows: Sequence[Dict[str, Any]],
    report: Dict[str, Any],
) -> Tuple[Path, Path]:
    """Write EU AI Act Art. 53(1)(d) summary JSON and CC-BY attribution markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    primary = report.get("combined")
    if primary is None:
        m_vals = list(report.get("manifests", {}).values())
        primary = m_vals[0] if m_vals else {}

    source_counts: Counter = Counter()
    cc_by_sources: Counter = Counter()
    cc_by_attributions: Dict[str, Set[str]] = defaultdict(set)
    for r in rows:
        src = str(
            r.get("archive_institution")
            or r.get("archive")
            or r.get("archive_source")
            or r.get("source")
            or "unknown"
        )
        source_counts[src] += 1
        lic_str = " ".join(
            str(r.get(k) or "")
            for k in ("license_spdx", "license", "manuscript_license", "digital_license")
        )
        is_art4_row = (
            r.get("private_train_art4") is True
            or "art4_fair_use_private_train" in lic_str.lower()
            or bool(BLOCKED_LICENSE_RE.search(lic_str))
            or any(
                bool(ART4_ALLOWED_LICENSE_RE.match(str(r.get(k) or "").strip()))
                for k in ("license_spdx", "license", "manuscript_license", "digital_license")
            )
        )
        if not is_art4_row and _CC_BY_RE.search(lic_str):
            cc_by_sources[src] += 1
            attr = r.get("attribution_text")
            if isinstance(attr, str) and attr.strip():
                cc_by_attributions[src].add(attr.strip())

    art4_rows = int(primary.get("art4_private_train_rows", 0) or 0)
    art4_slugs = primary.get("license_compliance", {}).get("art4_private_train_slugs", {})
    lineage_tier = "TIER2_ART4_PRIVATE_TRAIN" if art4_rows > 0 else "TIER1_CLEAN_ROOM"

    summary_payload = {
        "schema_version": "eu_ai_act_art53_v1",
        "generated_at_utc": generated_at,
        "total_rows": len(rows),
        "manifests": list(report.get("manifests", {}).keys()),
        "p0_pass": bool(primary.get("p0_pass", True)),
        "manifest_lineage_tier": lineage_tier,
        "art4_private_train_slugs": art4_slugs,
        "corpus_source_counts": dict(source_counts.most_common()),
        "license_breakdown": primary.get("license_compliance", {}).get("license_distribution", {}),
        "license_compliance": {
            "compliant_count": primary.get("license_compliance", {}).get("compliant_count", 0),
            "non_compliant_count": primary.get("license_compliance", {}).get("non_compliant_count", 0),
            "pass": bool(primary.get("license_compliance", {}).get("pass", True)),
            "manifest_lineage_tier": lineage_tier,
            "art4_private_train_rows": art4_rows,
            "art4_private_train_status": primary.get("art4_private_train_status", "NONE"),
            "art4_private_train_slugs": art4_slugs,
        },
        "era_breakdown": primary.get("era_distribution", {}),
        "domain_breakdown": primary.get("domain_distribution", {}),
    }

    summary_path = out_dir / "eu_ai_act_art53_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    md_lines = [
        "# CC-BY Attribution Ledger",
        "",
        f"- **Generated (UTC):** `{generated_at}`",
        f"- **Total Audited Rows:** `{len(rows):,}`",
        f"- **Total CC-BY Rows Detected:** `{sum(cc_by_sources.values()):,}`",
        "",
    ]
    if cc_by_sources:
        md_lines.append("## Detected CC-BY Sources")
        md_lines.append("")
        md_lines.append("| Source / Corpus | Row Count | Attribution Notes |")
        md_lines.append("|---|---:|---|")
        for src, cnt in cc_by_sources.most_common():
            notes = "; ".join(sorted(cc_by_attributions.get(src, set()))) or "See `THIRD_PARTY_NOTICES.md`"
            md_lines.append(f"| `{src}` | {cnt:,} | {notes} |")
        md_lines.append("")
    else:
        md_lines.append("No `CC-BY` rows were detected in the audited manifest(s).")
        md_lines.append("")

    md_lines.append(
        "For full project-wide attributions (NIFC, BCFB v1.0/v2.0, PDMX, `digital_scores_intl` CC-BY-4.0 subset), "
        "see `THIRD_PARTY_NOTICES.md`."
    )
    cc_by_path = out_dir / "cc_by_attributions.md"
    cc_by_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_path, cc_by_path


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="VARIANCE.md v3 6-Axis CI Auditor for OMR manifests.")
    ap.add_argument("manifests", nargs="*", help="One or more .jsonl manifest paths (optional when --stream is given).")
    ap.add_argument("--out", type=str, default="", help="Write structured JSON report to this path.")
    ap.add_argument("--md-out", type=str, default="", help="Write markdown summary to this path.")
    ap.add_argument("--read-image-dims", action="store_true", help="Read image headers via PIL when width/height are missing.")
    ap.add_argument("--strict", action="store_true", help="Exit with code 2 if ANY [P0] blocker is detected.")
    ap.add_argument("--require-v3-schema", action="store_true", help="Enforce 14-field Canonical Row Schema (§6.2) as a [P0] blocker.")
    ap.add_argument(
        "--require-bekern-full",
        action="store_true",
        help="Opt-in [P0] blocker: reject ANY non-neg_control music row missing `<schema:full>` on `bekerns[0]`, `bekern_version != 'full'`, or `layer_mask != 15`.",
    )
    ap.add_argument(
        "--require-legal-chain",
        action="store_true",
        help="Opt-in [P0] blocker: require legal chain-of-custody fields (license_spdx, source_url, rights_statement_raw, fetched_at_utc, sha256, commercial_use_allowed==True).",
    )
    ap.add_argument(
        "--tier1-only",
        "--disallow-art4",
        dest="tier1_only",
        action="store_true",
        help="Clean-room [P0] gate: fail Exit 2 if ANY Tier-2 Art. 4 / § 107 private-training-only rows (art4_private_train_rows > 0) are present.",
    )
    ap.add_argument(
        "--emit-legal-ledger",
        type=str,
        default="",
        help="Write EU AI Act Art. 53(1)(d) `eu_ai_act_art53_summary.json` and `cc_by_attributions.md` into this directory.",
    )
    ap.add_argument("--p-on", type=float, default=0.0, help="Online phone-photo augmentation probability (default 0.0).")
    ap.add_argument("--min-distribution-rows", type=int, default=20, help="Minimum rows required to evaluate corpus-ratio P0 gates (default 20).")
    ap.add_argument(
        "--joint-coverage-mode",
        choices=("off", "warn", "strict"),
        default="warn",
        help="VARIANCE.md v4 Joint-Coverage & Zero-Blind-Spot mode (default: warn; strict fails Exit 2 on [P0] zero-cell blind spots or tab_empty_fret > 5%%).",
    )
    ap.add_argument(
        "--min-joint-rows",
        type=int,
        default=DEFAULT_MIN_JOINT_ROWS,
        help="Minimum rows required to trigger [P0] zero-cell blind spots in joint-coverage mode (default 10000; override lower for unit testing).",
    )
    ap.add_argument(
        "--v5-10d",
        action="store_true",
        help="Enable VARIANCE.md v5 10D Variance Hypercube audit (45 pairwise pairs + 12 t=3 risk slices + v5 Jazz/Non-Jazz primitives).",
    )
    ap.add_argument(
        "--emit-deficits",
        type=str,
        default="",
        help="Write prioritized VARIANCE.md v5 10D deficit auto-planner JSON to this path (implies --v5-10d).",
    )
    ap.add_argument(
        "--v6-micro",
        choices=("off", "warn", "strict"),
        default=None,
        help="VARIANCE.md v6.3 micro_v6 & G2/G3/G5/G7/G10 audit mode (default: warn, or strict when --strict is also passed; gracefully skips legacy rows lacking micro_v6).",
    )
    ap.add_argument(
        "--knob-entropy",
        action="store_true",
        help="Enforce G10 dead-knob Shannon entropy guard (H_norm >= 0.25) as a [P0] blocker.",
    )
    ap.add_argument(
        "--knob-entropy-min-rows",
        type=int,
        default=MICRO_V6_MIN_ENTROPY_ROWS,
        help="Minimum micro_v6 rows required to activate G10 dead-knob entropy guard (default 5000).",
    )
    ap.add_argument(
        "--stream",
        type=str,
        default="",
        help="Replay G10 live stream telemetry JSONL via stream_variance_telemetry.audit_stream_telemetry_jsonl (Exit 2 on [P0-Stream CI] failure).",
    )
    ap.add_argument(
        "--stream-min-samples",
        type=int,
        default=MICRO_V6_MIN_ENTROPY_ROWS,
        help="Minimum rows per knob to activate G10 dead-knob gate in --stream mode (default 5000).",
    )
    ap.add_argument(
        "--anti-fingerprint",
        action="store_true",
        help="Run G9 cross-renderer anti-fingerprinting (18-D linear probe AUC, Patch-16 crop probe AUC, NMI ceilings) + G6 FFT HF/MF IQR.",
    )
    ap.add_argument(
        "--anti-fingerprint-sample-n",
        type=int,
        default=400,
        help="Max stratified images/rows to evaluate in --anti-fingerprint mode (default 400).",
    )
    ap.add_argument(
        "--anti-fingerprint-min-group",
        type=int,
        default=10,
        help="Minimum samples per class for G9 probe/NMI evaluation (default 10).",
    )
    ap.add_argument(
        "--check-v65",
        action="store_true",
        help="Enforce VARIANCE.md v6.5 rare BigBand/piano token family presence & Sim2Real >=35%% raw hw_sim anchor + 18c-21c era floors (Exit 2 on failure).",
    )
    ap.add_argument("--no-check-pixels", action="store_true", help="Disable PIL pixel-hygiene spot check on local files.")
    ap.add_argument("--pixel-sample-n", type=int, default=200, help="Max local images to spot-check for pixel hygiene.")
    ap.add_argument("--canon-sample-n", type=int, default=500, help="Max rows to spot-check for bekern_canon idempotency.")
    ap.add_argument("--variance-stats", type=str, default="", help="Optional JSON file with variance_ratio / within_page_std_ratio.")
    ap.add_argument("--suite31-manifest", type=str, default="", help="Optional suite31_hw_manifest.json path for EvalBlocklist.")
    ap.add_argument("--northstar-manifest", type=str, default="", help="Optional NorthStar manifest JSON path for EvalBlocklist.")
    ap.add_argument("--gate20-manifest", type=str, default="", help="Optional gate20 exclusion JSON path for EvalBlocklist.")
    ap.add_argument("--vault60-blocklist", type=str, default="", help="Optional NorthStar-Vault-60 blocklist JSON path (defaults to tmp-train/mvd/vault60_blocklist.json).")
    args = ap.parse_args(argv)

    if not args.manifests and not args.stream:
        print("[ERROR] Provide at least one manifest path or --stream <stream_telemetry.jsonl>.", file=sys.stderr)
        return 1

    stream_audit: Optional[Dict[str, Any]] = None
    any_stream_p0_fail = False
    if args.stream:
        sp = Path(args.stream)
        if not sp.is_file():
            print(f"[ERROR] Stream telemetry file not found: {sp}", file=sys.stderr)
            return 1
        stream_audit = audit_stream_telemetry(
            sp,
            min_samples=int(args.stream_min_samples),
        )
        if not stream_audit.get("p0_pass", True):
            any_stream_p0_fail = True

    extra_eval_tokens = load_eval_blocklist_tokens(
        suite31_path=Path(args.suite31_manifest) if args.suite31_manifest else None,
        northstar_path=Path(args.northstar_manifest) if args.northstar_manifest else None,
        gate20_path=Path(args.gate20_manifest) if args.gate20_manifest else None,
    )
    bl_re = _compile_eval_blocklist_re(extra_eval_tokens) if extra_eval_tokens else _DEFAULT_EVAL_BLOCKLIST_RE
    v60_bl = load_vault60_blocklist(Path(args.vault60_blocklist)) if args.vault60_blocklist else _DEFAULT_VAULT60_BLOCKLIST

    var_stats: Optional[Dict[str, float]] = None
    if args.variance_stats:
        vp = Path(args.variance_stats)
        if vp.is_file():
            var_stats = json.loads(vp.read_text(encoding="utf-8"))

    manifest_reports: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []
    any_p0_fail = False
    any_joint_p0_fail = False
    any_v6_p0_fail = False
    any_af_p0_fail = False
    any_v65_p0_fail = False

    effective_v6_micro = args.v6_micro if args.v6_micro is not None else ("strict" if args.strict else "warn")

    audit_kwargs = dict(
        read_image_dims=args.read_image_dims,
        p_on=args.p_on,
        min_distribution_rows=args.min_distribution_rows,
        require_v3_schema=args.require_v3_schema,
        require_bekern_full=args.require_bekern_full,
        require_legal_chain=args.require_legal_chain,
        tier1_only=bool(args.tier1_only),
        joint_coverage_mode=args.joint_coverage_mode,
        min_joint_rows=args.min_joint_rows,
        v5_10d=bool(args.v5_10d or args.emit_deficits),
        v6_micro_mode=effective_v6_micro,
        knob_entropy=bool(args.knob_entropy),
        knob_entropy_min_rows=int(args.knob_entropy_min_rows),
        anti_fingerprint=bool(args.anti_fingerprint),
        anti_fingerprint_sample_n=int(args.anti_fingerprint_sample_n),
        anti_fingerprint_min_group=int(args.anti_fingerprint_min_group),
        check_v65=bool(args.check_v65),
        check_pixels=not args.no_check_pixels,
        pixel_sample_n=args.pixel_sample_n,
        canon_sample_n=args.canon_sample_n,
        eval_blocklist_re=bl_re,
        vault60_blocklist=v60_bl,
        variance_stats=var_stats,
    )

    is_multi = len(args.manifests) > 1
    for mpath_str in args.manifests:
        p = Path(mpath_str)
        if not p.exists():
            print(f"[ERROR] Manifest not found: {p}", file=sys.stderr)
            return 1
        rows = load_jsonl(p)
        label = f"{p.parent.name}/{p.name}"
        rep = audit_rows(rows, name=label, **audit_kwargs)
        manifest_reports[str(p)] = rep
        all_rows.extend(rows)
        if not is_multi:
            if not rep["p0_pass"]:
                any_p0_fail = True
            if not rep.get("joint_coverage_v4", {}).get("p0_pass", True):
                any_joint_p0_fail = True
            if not rep.get("micro_v6_audit", {}).get("p0_pass", True):
                any_v6_p0_fail = True
            if not rep.get("anti_fingerprint_audit", {}).get("p0_pass", True):
                any_af_p0_fail = True
            if not rep.get("variance_v65_audit", {}).get("p0_pass", True):
                any_v65_p0_fail = True
        else:
            # In multi-manifest mode, corpus-ratio & joint-coverage P0 gates are evaluated on COMBINED_ALL_MANIFESTS;
            # only non-ratio per-row P0 blockers on individual shards fail directly.
            for b in rep.get("p0_blockers", []):
                code = str(b.get("code", ""))
                if (
                    code not in CORPUS_RATIO_P0_CODES
                    and not code.startswith("domain_p_eff_band:")
                    and not code.startswith("joint_v4_")
                    and not code.startswith("v5_t2_")
                    and not code.startswith("v5_t3_")
                    and not code.startswith("v65_")
                    and not code.startswith("g9_")
                    and code != "micro_v6_dead_knob_entropy"
                ):
                    any_p0_fail = True
            for v6v in rep.get("micro_v6_audit", {}).get("p0_violations", []):
                if v6v.get("per_row", True):
                    any_v6_p0_fail = True

    combined = (
        audit_rows(all_rows, name="COMBINED_ALL_MANIFESTS", **audit_kwargs)
        if is_multi
        else None
    )
    if combined is not None:
        if not combined["p0_pass"]:
            any_p0_fail = True
        if not combined.get("joint_coverage_v4", {}).get("p0_pass", True):
            any_joint_p0_fail = True
        if not combined.get("micro_v6_audit", {}).get("p0_pass", True):
            any_v6_p0_fail = True
        if not combined.get("anti_fingerprint_audit", {}).get("p0_pass", True):
            any_af_p0_fail = True
        if not combined.get("variance_v65_audit", {}).get("p0_pass", True):
            any_v65_p0_fail = True

    full_report: Dict[str, Any] = {
        "manifests": manifest_reports,
        "combined": combined,
    }
    if stream_audit is not None:
        full_report["stream_telemetry_audit"] = stream_audit

    md = render_markdown(full_report)
    print(md)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.md_out:
        md_p = Path(args.md_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md, encoding="utf-8")

    if args.emit_legal_ledger:
        emit_legal_ledger(Path(args.emit_legal_ledger), all_rows, full_report)

    if args.emit_deficits:
        target_sec = combined if combined is not None else next(iter(manifest_reports.values()), None)
        v5_sec = target_sec.get("variance_v5_10d") if isinstance(target_sec, dict) else None
        if v5_sec is not None:
            def_p = Path(args.emit_deficits)
            def_p.parent.mkdir(parents=True, exist_ok=True)
            def_p.write_text(json.dumps(v5_sec, indent=2, ensure_ascii=False), encoding="utf-8")

    if any_stream_p0_fail:
        return 2
    if args.anti_fingerprint and any_af_p0_fail:
        return 2
    if args.check_v65 and any_v65_p0_fail:
        return 2
    if args.tier1_only:
        target_sec = combined if combined is not None else next(iter(manifest_reports.values()), None)
        if isinstance(target_sec, dict) and int(target_sec.get("art4_private_train_rows", 0) or 0) > 0:
            return 2
    if args.strict and any_p0_fail:
        return 2
    if args.joint_coverage_mode == "strict" and any_joint_p0_fail:
        return 2
    if effective_v6_micro == "strict" and any_v6_p0_fail:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

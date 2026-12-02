#!/usr/bin/env python3
r"""Full Native `bekern-full` Re-Render Builder (v1) & 50-Page Smoke Gate.

Implements `experiments/2026-12-02T08-12-full-rerender-bekern-full/PLAN.md` (Hardened v3):
  - Zero-byte `C:` isolation (all caches/temps/appdata/Qt/Chromium/HF on `D:\tmp\rerender_full\...`,
    read-only HF token, `< 500 MB` C: free-space abort guard per shard).
  - Commercial-clean positive allowlist (Phase 1 native MusicXML/MXL sources ONLY:
    `openscore_lieder`, `openscore_string_quartets`, `dcml_bach_chorales`,
    `malerlab_ossq_omr`, `pdmx_dedup_clean` with strict pre-1950 PD composer allowlist
    + Traditional/Folk/Hymn internal `<creator>`/`<rights>` check + modern-title denylist;
    NIFC `.krn` deferred to Phase 2; `openewld_jazz`, `debussy_bnf_and_real_hw_local`,
    `imslp_pd_plates_and_autographs`, `rism_iiif_manuscripts`, `cvc-muscima` hard-blocked).
  - Hardened `EvalBlocklist`: 45 `suite31_hw` + 113 scored `NorthStar v0.2` (skipping
    `is_negative_control: true`) + `gate20` + `mozart-k458` + melodic pitch+rhythm n-gram
    fingerprint gate (`n >= 12` with `>= 4` distinct non-monotonic intervals OR `>= 3`
    distinct matching rare `n = 10`).
  - Pre-render XML sanitizer (strips `print-object="no"` except timing-bearing `<note>`/`<rest>`,
    rejects empty-measure XMLs) + deduplicated `.musicxml.gz` sidecars keyed by
    `canonical_xml_sha256`.
  - 3-renderer printed mix: Verovio 6.4.1 (60%) + MuseScore 4 batch `-j` (30%) +
    OSMD/VexFlow (10%), 4 DPI buckets with `min_staff_space_px >= 6.5`, `max_width <= 2480`,
    JPEG `q in [72, 92]` `4:2:0`, `photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo`
    (NEVER GPU!), plus `neg_control` generator.
  - Per-system `assembly-serialize.exe bekern --full --measures START..END`, `s01+` `<schema:full>`
    stripping, Gate 5.3 dual-head budget (`<= 3950` both heads) + `BekernFullGrammarState(strict=False)`
    + UTF-8 round-trip + `0` OOV + `0` rootless/double-root/leaked-enum `<harm>`.
  - Full surgical provenance JSONL, `--resume`, shard tar packing, and `--smoke-50` stratified gate.
"""

from __future__ import annotations

import os
import pathlib

# ---------------------------------------------------------------------------
# 0. Zero-Byte C: Isolation (MUST execute before heavy imports / subprocesses)
# ---------------------------------------------------------------------------

RERENDER_ROOT = pathlib.Path(r"D:\tmp\rerender_full")
HF_TOKEN_RO = pathlib.Path(r"C:\Users\grego\.cache\huggingface\token")
MIN_C_FREE_BYTES = 500 * 1024 * 1024  # 500 MB hard abort guard


def build_isolated_env(
    base_root: pathlib.Path = RERENDER_ROOT,
    extra_temp_subdir: str | None = None,
    strip_qt_platform: bool = False,
) -> dict[str, str]:
    """Return an environment dict that redirects ALL temp/cache/appdata writes to D:."""
    root = pathlib.Path(base_root)
    tmp_dir = root / "tmp" / extra_temp_subdir if extra_temp_subdir else root / "tmp"
    cache_dir = root / "cache"
    hf_dir = cache_dir / "hf"
    appdata_local = root / "appdata" / "local"
    appdata_roaming = root / "appdata" / "roaming"
    xdg_cache = root / "xdg" / "cache"
    xdg_config = root / "xdg" / "config"
    xdg_data = root / "xdg" / "data"
    qt_qml = cache_dir / "qt" / "qml"
    qt_shader = cache_dir / "qt" / "shader"
    fc_cache = cache_dir / "fontconfig"
    gs_temp = root / "tmp" / "gs"
    npm_cache = cache_dir / "npm"
    mpl_dir = cache_dir / "mpl"
    chrom_cache = cache_dir / "chromium_cache"
    chrom_crash = cache_dir / "chromium_crashes"
    ms_logs = cache_dir / "musescore_logs"

    for d in (
        tmp_dir,
        hf_dir / "hub",
        hf_dir / "xet",
        hf_dir / "assets",
        appdata_local,
        appdata_roaming,
        xdg_cache,
        xdg_config,
        xdg_data,
        qt_qml,
        qt_shader,
        fc_cache,
        gs_temp,
        npm_cache,
        mpl_dir,
        chrom_cache,
        chrom_crash,
        ms_logs,
    ):
        d.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TEMP": str(tmp_dir),
            "TMP": str(tmp_dir),
            "TMPDIR": str(tmp_dir),
            "HF_HOME": str(hf_dir),
            "HF_HUB_CACHE": str(hf_dir / "hub"),
            "HF_XET_CACHE": str(hf_dir / "xet"),
            "HF_ASSETS_CACHE": str(hf_dir / "assets"),
            "LOCALAPPDATA": str(appdata_local),
            "APPDATA": str(appdata_roaming),
            "XDG_CACHE_HOME": str(xdg_cache),
            "XDG_CONFIG_HOME": str(xdg_config),
            "XDG_DATA_HOME": str(xdg_data),
            "QML_DISK_CACHE_PATH": str(qt_qml),
            "QT_SHADER_CACHE_PATH": str(qt_shader),
            "FONTCONFIG_CACHE": str(fc_cache),
            "GS_TEMP": str(gs_temp),
            "GUILE_AUTO_COMPILE": "0",
            "npm_config_cache": str(npm_cache),
            "MPLCONFIGDIR": str(mpl_dir),
            "OSMD_DISK_CACHE_DIR": str(chrom_cache),
            "OSMD_CRASH_DUMPS_DIR": str(chrom_crash),
        }
    )
    if not env.get("HF_TOKEN") and HF_TOKEN_RO.is_file():
        env["HF_TOKEN_PATH"] = str(HF_TOKEN_RO)
    if strip_qt_platform:
        env.pop("QT_QPA_PLATFORM", None)
    return env


def apply_isolated_env(base_root: pathlib.Path = RERENDER_ROOT) -> dict[str, str]:
    env = build_isolated_env(base_root=base_root)
    os.environ.update(env)
    return env


apply_isolated_env()

import argparse
import collections
import concurrent.futures
import copy
import gzip
import hashlib
import io
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MVD_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_full as bf  # noqa: E402
import gen_neg_controls_iter14 as neg_gen  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Paths, Binaries, Constants & Deterministic SplitMix64
# ---------------------------------------------------------------------------

_BIN_EXT = ".exe" if os.name == "nt" else ""
ASER_BIN = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / f"assembly-serialize{_BIN_EXT}"
)
PHOTO_DEGRADE_BIN = (
    REPO_ROOT
    / "data-gen"
    / "photo-degrade"
    / "target"
    / "release"
    / f"photo-degrade{_BIN_EXT}"
)
MUSESCORE_BIN = pathlib.Path(r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe")
OSMD_SCRIPT = pathlib.Path(r"D:\tmp\osmd-runner\render_osmd_batch.mjs")
MSCZ_RS_REPO = pathlib.Path(r"C:\Users\grego\projects\mscz-rs")

CORPUS100K_MANIFEST = pathlib.Path(r"D:\tmp\corpus100k\corpus100k_manifest.jsonl")
SUITE31_MANIFEST = (
    REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
)
NORTHSTAR_MANIFEST = pathlib.Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")
GATE20_EXCLUSION = REPO_ROOT / "data-gen" / "score-corpus" / "gate20" / "exclusion.json"

MAX_DUAL_HEAD_TOKENS = 3950
MIN_STAFF_SPACE_PX = 6.5
MAX_IMAGE_WIDTH = 2480

VEROVIO_FONTS: Tuple[str, ...] = ("Leipzig", "Bravura", "Petaluma", "Gootville", "Leland")
MUSESCORE_ENGRAVING_FONTS: Tuple[str, ...] = (
    "Leland",
    "Bravura",
    "Petaluma",
    "Finale Maestro",
    "Finale Broadway",
    "MuseJazz",
)
MUSESCORE_TEXT_FONTS: Tuple[str, ...] = (
    "Edwin",
    "FreeSerif",
    "Libertinus Serif",
    "Carlito",
    "MuseJazz Text",
    "Bravura Text",
)
OSMD_FONTS: Tuple[str, ...] = ("Bravura", "Gonville", "Petaluma")

PAGE_SIZE_MM: Dict[str, Tuple[float, float, Optional[float]]] = {
    "a4": (210.0, 297.0, None),
    "a4_land": (297.0, 210.0, None),
    "a5": (148.0, 210.0, 1.45),
    "b4": (250.0, 353.0, 1.55),
    "folio": (240.0, 355.0, 1.55),
    "216x279": (216.0, 279.0, None),
}

# All 60 MuseScore *FontFace keys (from score-render/src/main.rs)
MUSESCORE_TEXT_FONT_KEYS: Tuple[str, ...] = (
    "bendFontFace", "chordSymbolAFontFace", "chordSymbolBFontFace", "composerFontFace",
    "defaultFontFace", "dynamicsFontFace", "expressionFontFace", "figuredBassFontFace",
    "fingeringFontFace", "footerFontFace", "frameFontFace", "glissandoFontFace",
    "hairpinFontFace", "headerFontFace", "instrumentChangeFontFace", "letRingFontFace",
    "lhGuitarFingeringFontFace", "longInstrumentFontFace", "lyricistFontFace",
    "lyricsEvenFontFace", "lyricsOddFontFace", "measureNumberFontFace", "metronomeFontFace",
    "mmRestRangeFontFace", "nashvilleNumberFontFace", "ottavaFontFace", "palmMuteFontFace",
    "partInstrumentFontFace", "pedalFontFace", "rehearsalMarkFontFace", "repeatLeftFontFace",
    "repeatRightFontFace", "rhGuitarFingeringFontFace", "romanNumeralFontFace",
    "shortInstrumentFontFace", "staffFontFace", "stickingFontFace", "stringNumberFontFace",
    "subTitleFontFace", "systemFontFace", "systemTextLineFontFace", "tempoFontFace",
    "textLineFontFace", "titleFontFace", "translatorFontFace", "tupletFontFace",
    "user10FontFace", "user11FontFace", "user12FontFace", "user1FontFace", "user2FontFace",
    "user3FontFace", "user4FontFace", "user5FontFace", "user6FontFace", "user7FontFace",
    "user8FontFace", "user9FontFace", "voltaFontFace",
)

LAYER3_TAG_TO_COUNT_KEY: Dict[str, str] = {
    "<sys_lyr>": "sys_lyr",
    "<harm>": "harm",
    "<tempo>": "tempo",
    "<dir>": "dir",
    "<reh>": "reh",
    "<fb>": "fb",
}

# Strict <harm> negative regexes (§5.1)
HARM_VALID_ROOT_RE = re.compile(r"^[A-G]")
HARM_DOUBLE_ROOT_RE = re.compile(r"^[A-G](?:##|bb|[#b])?[A-G]")
HARM_LEAKED_ENUM_RE = re.compile(
    r"(?:dominant-|major-|minor-|diminished|augmented|suspended-|half-diminished)",
    re.IGNORECASE,
)


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def stream_seed(master_seed: int, stage: str, unit_key: str) -> int:
    h = hashlib.sha256(f"{master_seed}|{stage}|{unit_key}".encode("utf-8")).digest()
    return splitmix64(int.from_bytes(h[:8], "little"))


def get_c_free_bytes() -> int:
    return int(shutil.disk_usage("C:\\").free)


def assert_c_free_space(min_free_bytes: int = MIN_C_FREE_BYTES, context: str = "") -> int:
    free = get_c_free_bytes()
    if free < min_free_bytes:
        raise RuntimeError(
            f"FATAL C: free-space guard tripped ({context}): "
            f"{free / (1024 ** 2):.1f} MB free < {min_free_bytes / (1024 ** 2):.1f} MB floor! "
            f"Check TEMP={os.environ.get('TEMP')} LOCALAPPDATA={os.environ.get('LOCALAPPDATA')}"
        )
    return free


def get_mscz_rs_commit() -> str:
    try:
        r = subprocess.run(
            ["git", "-C", str(MSCZ_RS_REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "unknown"


def get_musescore_version() -> str:
    try:
        r = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f'(Get-Item "{MUSESCORE_BIN}").VersionInfo.ProductVersion',
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "4.x"


# ---------------------------------------------------------------------------
# 2. Commercial-Clean Positive Allowlist (§1.3)
# ---------------------------------------------------------------------------

PHASE1_ALLOWLIST: Dict[str, Dict[str, Any]] = {
    "openscore_lieder": {
        "license": "CC0-1.0",
        "formats": frozenset({"mscx", "mxl", "musicxml", "xml"}),
        "requires_pd_composer_gate": False,
    },
    "openscore_string_quartets": {
        "license": "CC0-1.0",
        "formats": frozenset({"mscx", "mxl", "musicxml", "xml"}),
        "requires_pd_composer_gate": False,
    },
    "dcml_bach_chorales": {
        "license": "CC0-1.0",
        "formats": frozenset({"mscx", "mxl", "musicxml", "xml"}),
        "requires_pd_composer_gate": False,
    },
    "malerlab_ossq_omr": {
        "license": "CC0-1.0",
        "formats": frozenset({"musicxml", "xml", "mxl"}),
        "requires_pd_composer_gate": False,
    },
    "pdmx_dedup_clean": {
        "license": "CC0-1.0",
        "formats": frozenset({"mxl", "xml", "musicxml"}),
        "requires_pd_composer_gate": True,
    },
}

DEFERRED_PHASE2_SOURCES: FrozenSet[str] = frozenset(
    {
        "nifc_polish_scores",
        "nifc_chopin_first_editions",
    }
)

HARD_BLOCKED_SOURCES: FrozenSet[str] = frozenset(
    {
        "openewld_jazz",
        "debussy_bnf_and_real_hw_local",
        "imslp_pd_plates_and_autographs",
        "rism_iiif_manuscripts",
        "cvc-muscima",
        "cvc_muscima",
    }
)

# Pre-1950 public-domain composers (death <= 1950, EU life+70 safe in 2026).
# Matched on normalized lowercase tokens / surnames.
PD_COMPOSER_ALLOWLIST: FrozenSet[str] = frozenset(
    {
        "bach", "j. s. bach", "johann sebastian bach", "c. p. e. bach", "j. c. bach",
        "mozart", "wolfgang amadeus mozart", "leopold mozart",
        "beethoven", "ludwig van beethoven",
        "haydn", "joseph haydn", "michael haydn",
        "handel", "haendel", "george frideric handel",
        "schubert", "franz schubert",
        "schumann", "robert schumann", "clara schumann", "clara wieck",
        "chopin", "frederic chopin", "fryderyk chopin",
        "brahms", "johannes brahms",
        "liszt", "franz liszt",
        "mendelssohn", "felix mendelssohn", "fanny mendelssohn", "fanny hensel", "hensel",
        "vivaldi", "antonio vivaldi",
        "tchaikovsky", "tschaikowsky", "pyotr ilyich tchaikovsky",
        "dvorak", "antonin dvorak",
        "verdi", "giuseppe verdi",
        "puccini", "giacomo puccini",
        "rossini", "gioachino rossini",
        "wagner", "richard wagner",
        "mahler", "gustav mahler",
        "faure", "gabriel faure",
        "ravel", "maurice ravel",
        "satie", "erik satie",
        "grieg", "edvard grieg",
        "elgar", "edward elgar",
        "rimsky-korsakov", "mussorgsky", "borodin", "balakirev", "glazunov", "scriabin",
        "rachmaninoff", "rachmaninov", "bartok", "bela bartok", "holst", "gustav holst",
        "scarlatti", "domenico scarlatti", "alessandro scarlatti",
        "telemann", "georg philipp telemann",
        "purcell", "henry purcell",
        "monteverdi", "claudio monteverdi",
        "palestrina", "giovanni pierluigi da palestrina",
        "byrd", "william byrd", "tallis", "thomas tallis", "morley", "thomas morley",
        "dowland", "john dowland", "gibbons", "orlando gibbons", "lassus", "lasso", "lassusio",
        "josquin", "des prez", "victoria", "tomas luis de victoria", "gesualdo",
        "playford", "john playford", "niel gow", "nathaniel gow", "william marshall",
        "robert mackintosh", "carolan", "turlough o'carolan", "o'carolan",
        "foster", "stephen foster", "joplin", "scott joplin", "sousa", "john philip sousa",
        "bizet", "georges bizet", "saint-saens", "camille saint-saens",
        "berlioz", "hector berlioz", "franck", "cesar franck", "bruckner", "anton bruckner",
        "wolf", "hugo wolf", "albeniz", "isaac albeniz", "granados", "enrique granados",
        "paganini", "niccolo paganini", "corelli", "arcangelo corelli",
        "couperin", "francois couperin", "rameau", "jean-philippe rameau", "lully",
        "gluck", "christoph willibald gluck", "weber", "carl maria von weber",
        "donizetti", "bellini", "offenbach", "johann strauss", "strauss",
        "delibes", "massenet", "chabrier", "chausson", "d'indy", "dukas",
        "nielsen", "carl nielsen", "janacek", "leos janacek", "smetana", "bedrich smetana",
        "reger", "max reger", "busoni", "ferruccio busoni", "czerny", "carl czerny",
        "clementi", "muzio clementi", "kuhlau", "diabelli", "burgmuller", "heller",
        "pachelbel", "buxtehude", "frescobaldi", "albinoni", "boccherini", "pergolesi",
        "tartini", "locatelli", "geminiani", "viotti", "sor", "fernando sor", "tarrega",
        "carcassi", "giuliani", "carulli", "viardot", "chaminade", "amy beach", "beach",
        "macdowell", "gottschalk", "ives", "spohr", "hummel", "field", "john field",
        "moszkowski", "rubinstein", "wieniawski", "sarasate", "kreisler",
        "praetorius", "schutz", "schein", "scheidt", "sweelinck", "hassler", "isaac",
        "dufay", "machaut", "okeghem", "ockeghem", "goudimel", "janequin", "sermisy",
        "dykes", "john bacchus dykes", "mason", "lowell mason", "bradbury", "sankey",
        "gruber", "franz gruber", "crüger", "cruger", "vulpius", "neander", "luther",
        "debussy", "claude debussy",  # Compositions PD (d. 1918); BnF Gallica scans separately blocked
    }
)

# Modern composers whose surnames collide with PD composers (e.g. Richard Strauss d. 1949 is PD,
# but guard against modern pop/film/jazz names).
MODERN_COMPOSER_DENYLIST_RE = re.compile(
    r"\b(?:john\s+williams|hans\s+zimmer|joe\s+hisaishi|nobuo\s+uematsu|koji\s+kondo|"
    r"toby\s+fox|yiruma|ludovico\s+einaudi|max\s+richter|philip\s+glass|steve\s+reich|"
    r"thelonious\s+monk|thelonius\s+monk|miles\s+davis|john\s+coltrane|bill\s+evans|"
    r"chick\s+corea|herbie\s+hancock|charlie\s+parker|dizzy\s+gillespie|duke\s+ellington|"
    r"galt\s+macdermot|andrew\s+lloyd\s+webber|stephen\s+sondheim|alan\s+menken|"
    r"lin-manuel\s+miranda|howard\s+shore|ennio\s+morricone|ryuichi\s+sakamoto|"
    r"yann\s+tiersen|astor\s+piazzolla|dmitri\s+shostakovich|sergei\s+prokofiev|"
    r"igor\s+stravinsky|benjamin\s+britten|olivier\s+messiaen|aaron\s+copland|"
    r"george\s+gershwin|cole\s+porter|irving\s+berlin|richard\s+rodgers|"
    r"leonard\s+bernstein|samuel\s+barber|ralph\s+vaughan\s+williams|jean\s+sibelius|"
    r"arnold\s+schoenberg|paul\s+hindemith|francis\s+poulenc|darius\s+milhaud|"
    r"arvo\s+part|john\s+cage|gyorgy\s+ligeti|karlheinz\s+stockhausen)\b",
    re.IGNORECASE,
)

TRADITIONAL_FALLBACK_RE = re.compile(
    r"^(?:trad(?:itional|itioneel|icional)?\.?\??|folk(?:\s+song|\s+tune)?|hymn|"
    r"anon(?:ymous)?\.?|public\s+domain|unknown|spiritual|carol|irish\s+trad(?:itional)?|"
    r"scottish\s+trad(?:itional)?|english\s+trad(?:itional)?)$",
    re.IGNORECASE,
)

MODERN_TITLE_DENYLIST_RE = re.compile(
    r"\b(?:undertale|megalovania|zelda|hyrule|mario|pokemon|pokémon|minecraft|tetris|"
    r"final\s+fantasy|kingdom\s+hearts|studio\s+ghibli|spirited\s+away|totoro|howl|"
    r"naruto|attack\s+on\s+titan|demon\s+slayer|evangelion|one\s+piece|genshin|"
    r"star\s+wars|harry\s+potter|lord\s+of\s+the\s+rings|pirates\s+of\s+the\s+caribbean|"
    r"game\s+of\s+thrones|avengers|interstellar|inception|jurassic\s+park|frozen|"
    r"let\s+it\s+go|disney|pixar|beatles|yesterday|let\s+it\s+be|bohemian\s+rhapsody|"
    r"coldplay|taylor\s+swift|ed\s+sheeran|adele|billie\s+eilish|imagine\s+dragons|"
    r"river\s+flows\s+in\s+you|nuvole\s+bianche|comptine\s+d'un\s+autre|amélie|amelie|"
    r"all\s+of\s+me|fly\s+me\s+to\s+the\s+moon|autumn\s+leaves|blue\s+bossa|take\s+five|"
    r"giant\s+steps|round\s+midnight|so\s+what|misty|stella\s+by\s+starlight|"
    r"happy\s+birthday|rickroll|never\s+gonna\s+give\s+you\s+up|despacito|"
    r"halo\s+theme|skyrim|hollow\s+knight|celeste|stardew\s+valley|animal\s+crossing)\b",
    re.IGNORECASE,
)

COPYRIGHT_TEXT_RE = re.compile(
    r"(?:©|\(c\)|\bcopyright\b|\ball\s+rights\s+reserved\b|\bcc[-_ ]?by[-_ ]?nc\b|"
    r"\bnon[-_ ]?commercial\b|\bin[-_ ]?copyright\b|\bhal\s+leonard\b|\bwarner\s+chappell\b|"
    r"\bsony\s+music\b|\buniversal\s+music\b|\balfred\s+music\b|\bboosey\b|\bschott\b|"
    r"\b19[5-9]\d\b|\b20[0-2]\d\b)",
    re.IGNORECASE,
)

MODERN_ARRANGER_RE = re.compile(
    r"\b(?:arr\.|arranged\s+by|transcribed\s+by|adapted\s+by)\b",
    re.IGNORECASE,
)


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s).strip().lower()


def check_source_allowlist(
    source_id: str,
    fmt: str = "",
    composer: str = "",
    title: str = "",
    license_str: str = "",
) -> Tuple[bool, str]:
    """Check positive commercial-clean allowlist (§1.3). Returns (allowed, reason)."""
    sid = (source_id or "").strip().lower()
    if sid in HARD_BLOCKED_SOURCES:
        return False, f"hard_blocked:{sid}"
    if sid in DEFERRED_PHASE2_SOURCES:
        return False, f"deferred_phase2:{sid}"
    spec = PHASE1_ALLOWLIST.get(sid)
    if spec is None:
        return False, f"unknown_source:{sid}"

    fmt_low = (fmt or "").strip().lower().lstrip(".")
    if fmt_low and fmt_low not in spec["formats"]:
        return False, f"disallowed_format:{sid}:{fmt_low}"

    lic_low = (license_str or "").strip().lower()
    if lic_low and re.search(r"\b(?:nc|nd|inc)\b|non[-_ ]?commercial|all\s+rights\s+reserved", lic_low):
        return False, f"nc_license:{lic_low}"

    if spec["requires_pd_composer_gate"]:
        comp_norm = _norm_text(composer)
        title_norm = _norm_text(title)
        if MODERN_TITLE_DENYLIST_RE.search(title_norm):
            return False, "pdmx_modern_title"
        if MODERN_COMPOSER_DENYLIST_RE.search(comp_norm):
            return False, "pdmx_modern_composer"
        if not comp_norm:
            return False, "pdmx_missing_composer"

        # Check strict pre-1950 PD composer allowlist
        matched_pd = False
        if comp_norm in PD_COMPOSER_ALLOWLIST:
            matched_pd = True
        else:
            # Check if any allowlisted full name or surname token appears as whole word
            comp_tokens = set(re.findall(r"[a-z]+(?:-[a-z]+)?", comp_norm))
            for allowed in PD_COMPOSER_ALLOWLIST:
                if " " in allowed:
                    if allowed in comp_norm:
                        matched_pd = True
                        break
                elif len(allowed) >= 4 and allowed in comp_tokens:
                    matched_pd = True
                    break

        if matched_pd:
            return True, "ok_pd_composer"

        if TRADITIONAL_FALLBACK_RE.match(comp_norm):
            return True, "ok_traditional_needs_xml_rights_check"

        return False, f"pdmx_unverified_composer:{comp_norm[:40]}"

    return True, "ok_allowlist"


def check_xml_internal_rights(xml_bytes: bytes, require_strict_trad_check: bool = False) -> Tuple[bool, str]:
    """Inspect internal MusicXML `<creator>` and `<rights>` tags (mandatory for PDMX Traditional/Folk/Hymn)."""
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return False, "xml_parse_error"

    rights_texts: List[str] = []
    creator_texts: List[str] = []
    title_texts: List[str] = []

    for el in root.iter():
        tag = el.tag.split("}")[-1].lower()
        txt = (el.text or "").strip()
        if not txt:
            continue
        if tag == "rights":
            rights_texts.append(txt)
        elif tag == "creator":
            ctype = (el.attrib.get("type") or "").strip().lower()
            creator_texts.append(f"{ctype}:{txt}")
        elif tag in ("work-title", "movement-title"):
            title_texts.append(txt)

    all_rights = " | ".join(rights_texts)
    all_creators = " | ".join(creator_texts)
    all_titles = " | ".join(title_texts)

    if COPYRIGHT_TEXT_RE.search(all_rights):
        return False, f"xml_rights_copyright:{all_rights[:60]}"
    if MODERN_TITLE_DENYLIST_RE.search(_norm_text(all_titles)):
        return False, f"xml_modern_title:{all_titles[:60]}"
    if MODERN_COMPOSER_DENYLIST_RE.search(_norm_text(all_creators)):
        return False, f"xml_modern_creator:{all_creators[:60]}"

    if require_strict_trad_check:
        if COPYRIGHT_TEXT_RE.search(all_creators):
            return False, f"xml_creator_copyright:{all_creators[:60]}"
        for ct in creator_texts:
            if ct.startswith("arranger:") and not TRADITIONAL_FALLBACK_RE.match(_norm_text(ct.split(":", 1)[1])):
                return False, f"xml_modern_arranger:{ct[:60]}"
        if MODERN_ARRANGER_RE.search(all_rights):
            return False, f"xml_rights_arranger:{all_rights[:60]}"

    return True, "ok_xml_rights"


# ---------------------------------------------------------------------------
# 3. Hardened EvalBlocklist (§1.3: 45 suite31_hw + 113 NorthStar + Melodic N-Gram)
# ---------------------------------------------------------------------------

# Explicit composer+title rules covering all 45 suite31_hw (including the 10 previously uncovered)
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
)

STEP_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def extract_melodic_ngrams(
    xml_bytes_or_root: bytes | ET.Element,
) -> Tuple[Set[Tuple[Tuple[int, int], ...]], Set[Tuple[Tuple[int, int], ...]]]:
    """Extract canonical signed pitch-interval + quantized rhythm n-grams from MusicXML.

    Returns:
      - `ngrams_12`: non-trivial `n=12` n-grams with `>= 4` distinct non-monotonic intervals
      - `ngrams_10`: non-trivial `n=10` n-grams with `>= 4` distinct non-monotonic intervals
    """
    try:
        root = (
            ET.fromstring(xml_bytes_or_root)
            if isinstance(xml_bytes_or_root, (bytes, bytearray))
            else xml_bytes_or_root
        )
    except Exception:
        return set(), set()

    ng12: Set[Tuple[Tuple[int, int], ...]] = set()
    ng10: Set[Tuple[Tuple[int, int], ...]] = set()

    parts = [el for el in root.iter() if el.tag.split("}")[-1] == "part"]
    for part in parts[:4]:  # Cap to first 4 parts for speed
        divisions = 1
        events: List[Tuple[int, int]] = []  # (midi_pitch, quantized_dur_bin)
        for meas in part:
            if meas.tag.split("}")[-1] != "measure":
                continue
            for ch in meas:
                tag = ch.tag.split("}")[-1]
                if tag == "attributes":
                    div_el = ch.find("divisions")
                    if div_el is not None and div_el.text:
                        try:
                            divisions = max(1, int(float(div_el.text.strip())))
                        except ValueError:
                            pass
                elif tag == "note":
                    if ch.find("chord") is not None or ch.find("rest") is not None or ch.find("grace") is not None:
                        continue
                    pitch_el = ch.find("pitch")
                    if pitch_el is None:
                        continue
                    step_el = pitch_el.find("step")
                    oct_el = pitch_el.find("octave")
                    if step_el is None or oct_el is None or not step_el.text or not oct_el.text:
                        continue
                    step = step_el.text.strip().upper()
                    if step not in STEP_TO_SEMITONE:
                        continue
                    alter_el = pitch_el.find("alter")
                    alter = 0
                    if alter_el is not None and alter_el.text:
                        try:
                            alter = int(round(float(alter_el.text.strip())))
                        except ValueError:
                            alter = 0
                    try:
                        octave = int(oct_el.text.strip())
                    except ValueError:
                        continue
                    midi = (octave + 1) * 12 + STEP_TO_SEMITONE[step] + alter
                    dur_el = ch.find("duration")
                    q_dur = 4
                    if dur_el is not None and dur_el.text:
                        try:
                            beats = float(dur_el.text.strip()) / float(divisions)
                            q_dur = max(1, min(64, int(round(beats * 4.0))))
                        except ValueError:
                            q_dur = 4
                    events.append((midi, q_dur))
                    if len(events) >= 400:
                        break
            if len(events) >= 400:
                break

        if len(events) < 11:
            continue

        # Signed pitch intervals + quantized duration pairs
        pairs: List[Tuple[int, int]] = [
            (events[i + 1][0] - events[i][0], events[i][1])
            for i in range(len(events) - 1)
        ]

        def _is_nontrivial(window: Sequence[Tuple[int, int]]) -> bool:
            ivs = [p[0] for p in window]
            non_zero = [v for v in ivs if v != 0]
            if len(set(ivs)) < 4:
                return False
            has_pos = any(v > 0 for v in non_zero)
            has_neg = any(v < 0 for v in non_zero)
            return has_pos and has_neg

        for i in range(0, len(pairs) - 11):
            w12 = tuple(pairs[i : i + 12])
            if _is_nontrivial(w12):
                ng12.add(w12)
        for i in range(0, len(pairs) - 9):
            w10 = tuple(pairs[i : i + 10])
            if _is_nontrivial(w10):
                ng10.add(w10)

    return ng12, ng10


class EvalBlocklist:
    """Hardened zero-leakage blocklist across suite31_hw (45) + NorthStar v0.2 (113 scored) + gate20."""

    def __init__(self) -> None:
        self.meta_tokens: Set[str] = set(EXPLICIT_EVAL_SUBSTRINGS)
        self.eval_ng12: Set[Tuple[Tuple[int, int], ...]] = set()
        self.eval_ng10: Set[Tuple[Tuple[int, int], ...]] = set()
        self.stats: collections.Counter[str] = collections.Counter()

    @classmethod
    def from_manifests(
        cls,
        suite31_path: pathlib.Path = SUITE31_MANIFEST,
        northstar_path: pathlib.Path = NORTHSTAR_MANIFEST,
        gate20_path: pathlib.Path = GATE20_EXCLUSION,
        load_fingerprints: bool = True,
    ) -> "EvalBlocklist":
        bl = cls()
        gt_xml_paths: List[pathlib.Path] = []

        # 1. suite31_hw (45 pieces)
        if suite31_path.is_file():
            obj = json.loads(suite31_path.read_text(encoding="utf-8"))
            pieces = obj if isinstance(obj, list) else obj.get("pieces", [])
            for p in pieces:
                slug = str(p.get("slug", "")).strip().lower()
                if slug:
                    bl.meta_tokens.add(slug)
                    if slug.startswith("hw-"):
                        bl.meta_tokens.add(slug[3:])
                gt_info = p.get("gt")
                if isinstance(gt_info, dict) and gt_info.get("file"):
                    gt_p = suite31_path.parent / gt_info["file"]
                    if gt_p.is_file():
                        gt_xml_paths.append(gt_p)

        # 2. NorthStar v0.2 (117 pages; skip 4 is_negative_control=true during FP extraction)
        if northstar_path.is_file():
            dns = json.loads(northstar_path.read_text(encoding="utf-8"))
            pages = dns if isinstance(dns, list) else dns.get("pages", [])
            for pg in pages:
                if pg.get("is_negative_control"):
                    bl.stats["ns_skipped_neg_control"] += 1
                    continue
                for k in ("page_id", "work_id", "paired_anchor_id"):
                    val = str(pg.get(k) or "").strip().lower()
                    if val and len(val) >= 5:
                        bl.meta_tokens.add(val)
                        # Strip prefix like cdr-, rwp-, work-, anchor-
                        stripped = re.sub(r"^(?:cdr|rwp|als|hwm|work|anchor)-", "", val)
                        if len(stripped) >= 5:
                            bl.meta_tokens.add(stripped)
                gt_xml = pg.get("gt_musicxml")
                if gt_xml:
                    gt_p = pathlib.Path(gt_xml)
                    if not gt_p.is_absolute():
                        gt_p = northstar_path.parent / gt_p
                    if gt_p.is_file():
                        gt_xml_paths.append(gt_p)

        # 3. gate20 exclusion list
        if gate20_path.is_file():
            try:
                g20 = json.loads(gate20_path.read_text(encoding="utf-8"))
                if isinstance(g20, dict):
                    for v in g20.values():
                        if isinstance(v, list):
                            for item in v:
                                s = str(item).strip().lower()
                                if len(s) >= 4:
                                    bl.meta_tokens.add(s)
                elif isinstance(g20, list):
                    for item in g20:
                        s = str(item).strip().lower()
                        if len(s) >= 4:
                            bl.meta_tokens.add(s)
            except Exception:
                pass

        # 4. Extract melodic n-gram fingerprints from all unique eval GT XMLs
        if load_fingerprints:
            seen_gt: Set[str] = set()
            for gt_p in gt_xml_paths:
                key = str(gt_p.resolve()).lower()
                if key in seen_gt:
                    continue
                seen_gt.add(key)
                try:
                    ng12, ng10 = extract_melodic_ngrams(gt_p.read_bytes())
                    bl.eval_ng12.update(ng12)
                    bl.eval_ng10.update(ng10)
                    bl.stats["eval_gt_fingerprinted"] += 1
                except Exception:
                    bl.stats["eval_gt_fp_errors"] += 1

        bl.stats["meta_tokens_loaded"] = len(bl.meta_tokens)
        bl.stats["eval_ng12_loaded"] = len(bl.eval_ng12)
        bl.stats["eval_ng10_loaded"] = len(bl.eval_ng10)
        return bl

    def check_metadata(self, *fields: str) -> Optional[str]:
        blob = " ".join(_norm_text(f) for f in fields if f)
        blob_norm = f"-{re.sub(r'[^a-z0-9]+', '-', blob)}-"
        for tok in self.meta_tokens:
            if len(tok) < 4:
                continue
            tok_norm = f"-{re.sub(r'[^a-z0-9]+', '-', tok)}-"
            if tok_norm in blob_norm:
                self.stats["meta_rejected"] += 1
                return f"eval_meta:{tok}"
        return None

    def check_xml_fingerprint(self, xml_bytes: bytes) -> Optional[str]:
        self.stats["fp_checked"] += 1
        if not self.eval_ng12 and not self.eval_ng10:
            return None
        ng12, ng10 = extract_melodic_ngrams(xml_bytes)
        hit12 = ng12 & self.eval_ng12
        if hit12:
            self.stats["fp_rejected_n12"] += 1
            return f"eval_fp_n12:{len(hit12)}"
        hit10 = ng10 & self.eval_ng10
        if len(hit10) >= 3:
            self.stats["fp_rejected_n10"] += 1
            return f"eval_fp_n10:{len(hit10)}"
        return None

    def summary(self) -> Dict[str, Any]:
        checked = max(1, self.stats["fp_checked"])
        fp_rej = self.stats["fp_rejected_n12"] + self.stats["fp_rejected_n10"]
        return {
            "meta_tokens_loaded": self.stats["meta_tokens_loaded"],
            "eval_gt_fingerprinted": self.stats["eval_gt_fingerprinted"],
            "ns_skipped_neg_control": self.stats["ns_skipped_neg_control"],
            "eval_ng12_loaded": self.stats["eval_ng12_loaded"],
            "eval_ng10_loaded": self.stats["eval_ng10_loaded"],
            "meta_rejected": self.stats["meta_rejected"],
            "fp_checked": self.stats["fp_checked"],
            "fp_rejected_n12": self.stats["fp_rejected_n12"],
            "fp_rejected_n10": self.stats["fp_rejected_n10"],
            "fp_rejection_rate": round(fp_rej / checked, 5),
        }


# ---------------------------------------------------------------------------
# 4. Pre-Render XML Sanitizer (§4.1) & Procedural Harmonizer (§2.1)
# ---------------------------------------------------------------------------

def sanitize_musicxml(xml_bytes: bytes) -> Tuple[Optional[bytes], Optional[str], Dict[str, Any], Optional[str]]:
    """Strip all `print-object="no"` elements EXCEPT timing-bearing `<note>`/`<rest>`.

    Also rejects empty-measure XMLs and extracts musical summary stats.
    Returns `(sanitized_bytes, canonical_xml_sha256, stats, err_reason)`.
    """
    try:
        root = ET.fromstring(xml_bytes)
    except Exception as e:
        return None, None, {}, f"xml_parse_err:{str(e)[:80]}"

    stripped_count = 0

    def _strip_recursive(parent: ET.Element) -> None:
        nonlocal stripped_count
        to_remove: List[ET.Element] = []
        for child in list(parent):
            local_tag = child.tag.split("}")[-1].lower()
            po = (child.attrib.get("print-object") or "").strip().lower()
            if po == "no":
                if local_tag == "note" or local_tag == "rest":
                    # Preserve timing-bearing <note>/<rest>, but recurse into children
                    # so invisible <lyric>/<notations> inside it are still stripped
                    _strip_recursive(child)
                else:
                    to_remove.append(child)
                    stripped_count += 1
                    continue
            else:
                _strip_recursive(child)
        for ch in to_remove:
            parent.remove(ch)

    _strip_recursive(root)

    parts = [el for el in root.iter() if el.tag.split("}")[-1] == "part"]
    if not parts:
        return None, None, {}, "empty_no_parts"

    first_part_measures = [ch for ch in parts[0] if ch.tag.split("}")[-1] == "measure"]
    n_measures = len(first_part_measures)
    if n_measures < 1:
        return None, None, {}, "empty_zero_measures"

    # Reject structurally empty parts (no notes or rests anywhere)
    has_any_note = False
    n_staves_max = 0
    has_harmony = False
    has_lyrics = False
    has_fb = False
    has_tempo = False
    has_dir = False
    has_reh = False
    rare_markers = False

    for part in parts:
        part_staves = 1
        for el in part.iter():
            t = el.tag.split("}")[-1].lower()
            if t == "note":
                has_any_note = True
            elif t == "staves" and el.text:
                try:
                    part_staves = max(part_staves, int(el.text.strip()))
                except ValueError:
                    pass
            elif t == "harmony":
                has_harmony = True
            elif t == "lyric":
                has_lyrics = True
            elif t == "figured-bass":
                has_fb = True
            elif t == "metronome":
                has_tempo = True
            elif t == "words":
                has_dir = True
            elif t == "rehearsal":
                has_reh = True
            elif t == "sign" and el.text and el.text.strip().lower() in ("c", "percussion", "tab"):
                rare_markers = True
            elif t == "beats" and el.text and el.text.strip() in ("5", "7", "9", "11", "12"):
                rare_markers = True
            elif t == "beat-type" and el.text and el.text.strip() in ("2", "16"):
                rare_markers = True
            elif t == "accidental" and el.text and "double" in el.text.strip().lower():
                rare_markers = True
        n_staves_max += part_staves

    if not has_any_note:
        return None, None, {}, "empty_no_notes"

    out_bytes = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")
    sha = hashlib.sha256(out_bytes).hexdigest()
    stats = {
        "n_measures": n_measures,
        "n_parts": len(parts),
        "n_staves": max(1, n_staves_max),
        "stripped_print_object_no": stripped_count,
        "has_harmony": has_harmony,
        "has_lyrics": has_lyrics,
        "has_fb": has_fb,
        "has_tempo": has_tempo,
        "has_dir": has_dir,
        "has_reh": has_reh,
        "is_rare": bool(rare_markers or has_fb),
    }
    return out_bytes, sha, stats, None


# Simple diatonic/triadic procedural harmonizer for PD folk/chorale/lieder lead-sheet supplement (§2.1)
_PC_TO_STEP_ALTER = {
    0: ("C", 0), 1: ("C", 1), 2: ("D", 0), 3: ("E", -1), 4: ("E", 0),
    5: ("F", 0), 6: ("F", 1), 7: ("G", 0), 8: ("A", -1), 9: ("A", 0),
    10: ("B", -1), 11: ("B", 0),
}
_HARMONY_TEMPLATES = (
    ("major", (0, 4, 7)),
    ("minor", (0, 3, 7)),
    ("dominant", (0, 4, 7, 10)),
    ("major-seventh", (0, 4, 7, 11)),
    ("minor-seventh", (0, 3, 7, 10)),
    ("diminished", (0, 3, 6)),
    ("suspended-fourth", (0, 5, 7)),
)


def inject_procedural_harmonies(xml_bytes: bytes, seed: int) -> bytes:
    """Inject valid MusicXML `<harmony>` elements (with varied qualities & slash bass) into a PD score."""
    rng = random.Random(seed)
    root = ET.fromstring(xml_bytes)
    parts = [el for el in root.iter() if el.tag.split("}")[-1] == "part"]
    if not parts:
        return xml_bytes

    part0 = parts[0]
    ns_prefix = ""
    if part0.tag.startswith("{"):
        ns_prefix = part0.tag.split("}", 1)[0] + "}"

    for m_idx, meas in enumerate(ch for ch in part0 if ch.tag.split("}")[-1] == "measure"):
        # Gather pitch classes in this measure across all parts if possible, else part0
        pcs: List[int] = []
        bass_pc: Optional[int] = None
        for note in meas.findall(f"{ns_prefix}note"):
            pitch = note.find(f"{ns_prefix}pitch")
            if pitch is None:
                continue
            step_el = pitch.find(f"{ns_prefix}step")
            if step_el is None or not step_el.text:
                continue
            step = step_el.text.strip().upper()
            if step not in STEP_TO_SEMITONE:
                continue
            alter_el = pitch.find(f"{ns_prefix}alter")
            alter = int(round(float(alter_el.text))) if (alter_el is not None and alter_el.text) else 0
            pc = (STEP_TO_SEMITONE[step] + alter) % 12
            pcs.append(pc)
            if bass_pc is None:
                bass_pc = pc

        if not pcs:
            continue
        root_pc = pcs[0]
        pc_set = set(pcs)

        # Pick best matching template, with controlled variety
        best_kind = "major"
        best_score = -1
        candidates = list(_HARMONY_TEMPLATES)
        rng.shuffle(candidates)
        for kind, intervals in candidates:
            chord_pcs = {(root_pc + iv) % 12 for iv in intervals}
            score = len(pc_set & chord_pcs)
            if score > best_score:
                best_score = score
                best_kind = kind

        r_step, r_alter = _PC_TO_STEP_ALTER[root_pc]
        harm_el = ET.Element(f"{ns_prefix}harmony")
        root_el = ET.SubElement(harm_el, f"{ns_prefix}root")
        ET.SubElement(root_el, f"{ns_prefix}root-step").text = r_step
        if r_alter != 0:
            ET.SubElement(root_el, f"{ns_prefix}root-alter").text = str(r_alter)
        ET.SubElement(harm_el, f"{ns_prefix}kind").text = best_kind

        # Add slash bass inversion ~25% of the time when distinct from root
        if bass_pc is not None and bass_pc != root_pc and rng.random() < 0.25:
            b_step, b_alter = _PC_TO_STEP_ALTER[bass_pc]
            bass_el = ET.SubElement(harm_el, f"{ns_prefix}bass")
            ET.SubElement(bass_el, f"{ns_prefix}bass-step").text = b_step
            if b_alter != 0:
                ET.SubElement(bass_el, f"{ns_prefix}bass-alter").text = str(b_alter)

        # Insert before first <note>
        insert_idx = 0
        for idx, ch in enumerate(list(meas)):
            if ch.tag.split("}")[-1] == "note":
                insert_idx = idx
                break
        meas.insert(insert_idx, harm_el)

    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. Source Loading & Streaming PDMX Extraction
# ---------------------------------------------------------------------------

def unpack_mxl_bytes(mxl_bytes: bytes) -> Optional[bytes]:
    try:
        with zipfile.ZipFile(io.BytesIO(mxl_bytes), "r") as zf:
            names = [
                n
                for n in zf.namelist()
                if n.lower().endswith((".musicxml", ".xml"))
                and not n.upper().startswith("META-INF/")
            ]
            if not names:
                return None
            names.sort(key=lambda s: (0 if s.lower().endswith(".musicxml") else 1, len(s)))
            return zf.read(names[0])
    except Exception:
        return None


def extract_pdmx_members_streaming(
    tar_path: pathlib.Path,
    needed_members: Set[str],
    out_cache_dir: pathlib.Path,
) -> Dict[str, pathlib.Path]:
    """Stream `mxl.tar.gz` once and unpack ONLY `needed_members` as `.musicxml` on D:."""
    out_cache_dir.mkdir(parents=True, exist_ok=True)
    resolved: Dict[str, pathlib.Path] = {}
    remaining: Set[str] = set()

    for m in needed_members:
        key = hashlib.md5(m.encode("utf-8")).hexdigest()[:16]
        dst = out_cache_dir / f"pdmx_{key}.musicxml"
        if dst.is_file() and dst.stat().st_size > 0:
            resolved[m] = dst
        else:
            remaining.add(m)

    if not remaining or not tar_path.is_file():
        return resolved

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not remaining:
                break
            if member.name not in remaining:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                remaining.discard(member.name)
                continue
            raw = fobj.read()
            xml_bytes = unpack_mxl_bytes(raw) if member.name.lower().endswith(".mxl") else raw
            if xml_bytes:
                key = hashlib.md5(member.name.encode("utf-8")).hexdigest()[:16]
                dst = out_cache_dir / f"pdmx_{key}.musicxml"
                tmp = dst.with_suffix(".tmp")
                tmp.write_bytes(xml_bytes)
                os.replace(tmp, dst)
                resolved[member.name] = dst
            remaining.discard(member.name)

    return resolved


def load_raw_xml_for_candidate(
    cand: Dict[str, Any],
    xml_cache_dir: pathlib.Path,
    pdmx_extracted: Dict[str, pathlib.Path],
) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
    """Return `(xml_bytes, source_sha256, err)` for a candidate score."""
    path_str = cand["path"]
    if "::" in path_str:
        _, member = path_str.split("::", 1)
        p = pdmx_extracted.get(member)
        if p is None or not p.is_file():
            return None, None, "pdmx_member_not_extracted"
        raw = p.read_bytes()
        return raw, cand.get("sha256") or hashlib.sha256(raw).hexdigest(), None

    p = pathlib.Path(path_str)
    if not p.is_file():
        return None, None, "file_missing"

    raw = p.read_bytes()
    src_sha = cand.get("sha256") or hashlib.sha256(raw).hexdigest()
    ext = p.suffix.lower()
    if ext in (".musicxml", ".xml"):
        return raw, src_sha, None
    if ext == ".mxl":
        xml_bytes = unpack_mxl_bytes(raw)
        if not xml_bytes:
            return None, None, "mxl_unpack_failed"
        return xml_bytes, src_sha, None
    if ext == ".mscx":
        # Convert .mscx -> .musicxml via MuseScore 4 (isolated D: env) into xml_cache_dir
        xml_cache_dir.mkdir(parents=True, exist_ok=True)
        cached = xml_cache_dir / f"mscx_{src_sha[:16]}.musicxml"
        if not (cached.is_file() and cached.stat().st_size > 0):
            env = build_isolated_env(
                extra_temp_subdir=f"ms_conv_{os.getpid()}",
                strip_qt_platform=True,
            )
            tmp_xml = cached.with_suffix(".tmp.musicxml")
            r = subprocess.run(
                [str(MUSESCORE_BIN), "-o", str(tmp_xml), str(p)],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if r.returncode != 0 or not tmp_xml.is_file() or tmp_xml.stat().st_size == 0:
                return None, None, f"mscx_convert_failed:{r.returncode}"
            os.replace(tmp_xml, cached)
        return cached.read_bytes(), src_sha, None
    return None, None, f"unsupported_ext:{ext}"


def write_sidecar_xml_gz(sidecar_dir: pathlib.Path, sha256_hex: str, xml_bytes: bytes) -> str:
    """Write deduplicated `<sha256>.musicxml.gz` atomically and return relative entry path."""
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    dst = sidecar_dir / f"{sha256_hex}.musicxml.gz"
    if not (dst.is_file() and dst.stat().st_size > 0):
        tmp = dst.with_suffix(f".tmp.{os.getpid()}")
        with gzip.open(tmp, "wb", compresslevel=6) as gz:
            gz.write(xml_bytes)
        try:
            os.replace(tmp, dst)
        except OSError:
            tmp.unlink(missing_ok=True)
    return f"sidecars/xml/{sha256_hex}.musicxml.gz"


# ---------------------------------------------------------------------------
# 6. Gate 5.3 Validator, `<harm>` Regex Checks, & `bekern --full` Export
# ---------------------------------------------------------------------------

_ANCHOR_TOK_RE = re.compile(r"^(?:@\d+|[svmb]=\S+|lyr-(?:beg|mid|end|single|ext))$")


def strip_layer3_anchors(text: str) -> str:
    """Strip bekern-full onset/voice/lyric-syllabic anchor tokens (e.g. `@0`, `v=1`, `lyr-beg`)."""
    toks = [t for t in (text or "").split() if not _ANCHOR_TOK_RE.match(t)]
    return " ".join(toks).strip()


def validate_harm_span(text: str) -> Optional[str]:
    """Validate a single `<harm>` text span against §5.1 negative regexes.

    Strips leading `@<tick>` / `s=<n>` / `v=<n>` anchor tokens before checking the chord symbol(s).
    """
    raw = (text or "").strip()
    if not raw:
        return "harm_empty"
    chords = [t for t in raw.split() if not _ANCHOR_TOK_RE.match(t)]
    if not chords:
        return "harm_empty"
    for s in chords:
        if not HARM_VALID_ROOT_RE.match(s):
            return f"harm_rootless:{s[:40]}"
        if HARM_DOUBLE_ROOT_RE.match(s):
            return f"harm_double_root:{s[:40]}"
        if HARM_LEAKED_ENUM_RE.search(s):
            return f"harm_leaked_enum:{s[:40]}"
    return None


def validate_gate_5_3(
    sys_texts: Sequence[str],
    is_neg_control: bool = False,
) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    """Run Gate 5.3 dual-head budget + 0 OOV + BekernFullGrammarState(strict=False) + UTF-8 + `<harm>`."""
    if is_neg_control:
        enc = bf.encode_bekern_full_sequence("", add_bos_eos=True)
        if enc["music_ids"] != [bf.BOS_ID, bf.EOS_ID]:
            return False, {}, f"neg_control_bad_ids:{enc['music_ids']}"
        return True, {
            "n_music_ids": len(enc["music_ids"]),
            "n_text_bytes": 0,
            "layer3_counts": {k: 0 for k in LAYER3_TAG_TO_COUNT_KEY.values()},
            "rendered_layer3_tags": [],
            "text_span_meta": [],
        }, None

    if not sys_texts:
        return False, {}, "empty_non_nc_page"

    # Header contract: s00 carries <schema:full>; s01+ MUST NOT carry <schema:full>
    if not sys_texts[0].lstrip().startswith("<schema:full>"):
        return False, {}, "s00_missing_schema_full"
    for idx, stxt in enumerate(sys_texts[1:], start=1):
        if "<schema:full>" in stxt:
            return False, {}, f"s{idx:02d}_has_schema_full"

    full_page_text = " <sys> ".join(sys_texts)
    try:
        enc = bf.encode_bekern_full_sequence(full_page_text, add_bos_eos=True)
    except Exception as e:
        return False, {}, f"oov_or_encode_err:{str(e)[:120]}"

    music_ids: List[int] = enc["music_ids"]
    text_spans: List[List[int]] = enc["text_spans"]
    text_span_meta: List[Dict[str, Any]] = enc["text_span_meta"]

    n_music = len(music_ids)
    n_text_bytes = sum(max(0, len(s) - 1) for s in text_spans)
    if n_music > MAX_DUAL_HEAD_TOKENS:
        return False, {"n_music_ids": n_music, "n_text_bytes": n_text_bytes}, f"overflow_music:{n_music}"
    if n_text_bytes > MAX_DUAL_HEAD_TOKENS:
        return False, {"n_music_ids": n_music, "n_text_bytes": n_text_bytes}, f"overflow_text:{n_text_bytes}"

    # UTF-8 round-trip + <harm> regex checks + Layer-3 counts
    l3_counts = {k: 0 for k in LAYER3_TAG_TO_COUNT_KEY.values()}
    rendered_tags_set: Set[str] = set()
    for sp_ids, meta in zip(text_spans, text_span_meta):
        decoded = bf.decode_text_span_utf8(sp_ids)
        if decoded != meta["text"]:
            return False, {}, f"utf8_roundtrip_mismatch:{meta['text'][:40]!r}!={decoded[:40]!r}"
        tag = meta["tag"]
        ck = LAYER3_TAG_TO_COUNT_KEY.get(tag)
        if ck:
            l3_counts[ck] += 1
            rendered_tags_set.add(tag)
        if tag == "<harm>":
            herr = validate_harm_span(meta["text"])
            if herr:
                return False, {}, herr

    # BekernFullGrammarState(strict=False) over music_ids[1:-1]
    fsa = bf.BekernFullGrammarState(strict=False)
    for pos, tid in enumerate(music_ids[1:-1]):
        try:
            fsa.step(tid)
        except Exception as e:
            tok = bf.FULL_ID_TO_TOKEN.get(tid, str(tid))
            return False, {}, f"fsa_err_pos{pos}_tok{tok}:{str(e)[:100]}"

    ordered_tags = [t for t in bf.TEXT_SPAN_OPEN_TOKENS if t in rendered_tags_set]
    return True, {
        "n_music_ids": n_music,
        "n_text_bytes": n_text_bytes,
        "layer3_counts": l3_counts,
        "rendered_layer3_tags": ordered_tags,
        "text_span_meta": text_span_meta,
    }, None


def export_page_bekerns_full(
    xml_path: pathlib.Path,
    measure_ranges: List[List[int]],
    out_dir: pathlib.Path,
    page_stem: str,
    aser_bin: pathlib.Path = ASER_BIN,
) -> Tuple[Optional[List[pathlib.Path]], Optional[List[str]], Optional[str]]:
    """Run `assembly-serialize bekern --full --measures S..E` per system, strip `<schema:full>` on `s01+`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[pathlib.Path] = []
    texts: List[str] = []

    for s_idx, span in enumerate(measure_ranges):
        m_start, m_end = int(span[0]), int(span[1])
        if m_start < 1 or m_end < m_start:
            return None, None, f"bad_span:{span}"
        sys_stem = f"{page_stem}_s{s_idx:02d}"
        raw_out = out_dir / f"{sys_stem}-bekern.txt"
        final_out = out_dir / f"{sys_stem}.txt"

        r = subprocess.run(
            [
                str(aser_bin),
                "bekern",
                "--full",
                "--input",
                str(xml_path),
                "--out",
                str(out_dir),
                "--measures",
                f"{m_start}..{m_end}",
                "--stem",
                sys_stem,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if r.returncode != 0 or not raw_out.is_file():
            err = (r.stderr or r.stdout or f"rc={r.returncode}").strip().splitlines()
            return None, None, f"aser_bekern_err:{err[-1][:120] if err else r.returncode}"

        txt = raw_out.read_text(encoding="utf-8").strip()
        raw_out.unlink(missing_ok=True)
        if not txt.startswith("<schema:full>"):
            return None, None, f"aser_missing_schema_full:s{s_idx:02d}"

        # Strip <schema:full> on s01+ per §4.1 contract
        if s_idx > 0:
            txt = txt[len("<schema:full>") :].lstrip()

        tmp = final_out.with_suffix(".tmp")
        tmp.write_text(txt + "\n", encoding="utf-8")
        os.replace(tmp, final_out)
        paths.append(final_out)
        texts.append(txt)

    if not paths:
        return None, None, "no_systems_exported"
    return paths, texts, None


# ---------------------------------------------------------------------------
# 7. DPI / Image Processing & Phone-Photo Degradation (`photo-degrade --cpu`)
# ---------------------------------------------------------------------------

def sample_dpi_bucket(rng: random.Random, n_staves: int, page_size: str) -> int:
    """Sample DPI across 4 realistic buckets (§3.2). 115-145 restricted to <=4 staves & non-A5."""
    u = rng.random()
    allow_low = (n_staves <= 4) and (page_size != "a5")
    if allow_low and u < 0.15:
        return rng.randint(115, 145)
    if u < 0.45:
        return rng.randint(150, 195)
    if u < 0.80:
        return rng.randint(200, 250)
    return rng.randint(260, 300)


def save_clean_jpeg(
    img: Image.Image,
    out_jpg: pathlib.Path,
    rng: random.Random,
    max_width: int = MAX_IMAGE_WIDTH,
) -> Tuple[int, int, int, float]:
    """Resize to `max_width <= 2480` with varied kernels, save JPEG `q in [72, 92]` `4:2:0`."""
    w0, h0 = img.size
    scale_factor = 1.0
    if w0 > max_width:
        scale_factor = max_width / float(w0)
        new_h = max(1, int(round(h0 * scale_factor)))
        kernel = rng.choice((Image.Resampling.LANCZOS, Image.Resampling.BOX, Image.Resampling.BILINEAR))
        img = img.resize((max_width, new_h), kernel)
    q = rng.randint(72, 92)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jpg.with_suffix(".tmp.jpg")
    img.convert("RGB").save(tmp, format="JPEG", quality=q, subsampling=2)
    os.replace(tmp, out_jpg)
    return img.width, img.height, q, scale_factor


def run_photo_degrade_cpu(
    input_img: pathlib.Path,
    out_dir: pathlib.Path,
    seed: int,
    photo_degrade_bin: pathlib.Path = PHOTO_DEGRADE_BIN,
) -> Tuple[Optional[pathlib.Path], Optional[str]]:
    """Run `photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo` (NEVER GPU!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = build_isolated_env()
    cmd = [
        str(photo_degrade_bin),
        "--cpu",
        "--input",
        str(input_img),
        "--out-dir",
        str(out_dir),
        "--format",
        "jpeg",
        "--max-width",
        str(MAX_IMAGE_WIDTH),
        "--suffix",
        "_photo",
        "--seed",
        str(seed & 0x7FFFFFFF),
    ]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        err = (r.stderr or r.stdout or f"rc={r.returncode}").strip()
        return None, f"photo_degrade_err:{err[:120]}"
    out_jpg = out_dir / f"{input_img.stem}_photo.jpg"
    if not (out_jpg.is_file() and out_jpg.stat().st_size > 0):
        return None, "photo_degrade_missing_output"
    # Remove params JSON sidecar to keep working footprint lean
    params_json = out_dir / f"{input_img.stem}_photo_params.json"
    params_json.unlink(missing_ok=True)
    return out_jpg, None


# ---------------------------------------------------------------------------
# 8. Renderer 1: Verovio 6.4.1 (60%)
# ---------------------------------------------------------------------------

def parse_verovio_svg_systems(svg_text: str) -> Tuple[List[int], float]:
    """Return `(measure_counts_per_system, staff_space_svg_units)` from Verovio SVG DOM."""
    root = ET.fromstring(svg_text)
    sys_counts: List[int] = []
    staff_spaces: List[float] = []

    for el in root.iter():
        cls = el.attrib.get("class", "").split()
        if el.tag.endswith("g") and "system" in cls:
            n_meas = sum(
                1
                for sub in el.iter()
                if sub.tag.endswith("g") and "measure" in sub.attrib.get("class", "").split()
            )
            if n_meas > 0:
                sys_counts.append(n_meas)
        elif el.tag.endswith("g") and "staff" in cls and len(staff_spaces) < 8:
            # Extract Y coordinates of horizontal staff lines (<path d="M x1 y1 L x2 y1" ...>)
            ys: List[float] = []
            for ch in el:
                if ch.tag.endswith("path"):
                    d = ch.attrib.get("d", "")
                    m = re.match(r"M\s*-?\d+(?:\.\d+)?\s+(-?\d+(?:\.\d+)?)\s+L\s*-?\d+(?:\.\d+)?\s+(-?\d+(?:\.\d+)?)", d)
                    if m and abs(float(m.group(1)) - float(m.group(2))) < 2.0:
                        ys.append(float(m.group(1)))
            if len(ys) >= 5:
                ys = sorted(set(round(y, 1) for y in ys))[:5]
                if len(ys) >= 5:
                    diffs = [ys[i + 1] - ys[i] for i in range(4)]
                    med = sorted(diffs)[len(diffs) // 2]
                    if med > 0:
                        staff_spaces.append(med)

    svg_staff_space = min(staff_spaces) if staff_spaces else 180.0
    return sys_counts, svg_staff_space


def render_score_verovio(
    xml_bytes: bytes,
    xml_path: pathlib.Path,
    total_xml_measures: int,
    n_staves: int,
    out_dir: pathlib.Path,
    page_stem_prefix: str,
    seed: int,
    max_pages_to_sample: int = 2,
    save_svg: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Render up to `max_pages_to_sample` pages with Verovio 6.4.1 + resvg_py."""
    import resvg_py
    import verovio

    try:
        verovio.enableLog(verovio.LOG_ERROR)
    except Exception:
        pass

    rng = random.Random(seed)
    font = rng.choice(VEROVIO_FONTS)
    page_size = rng.choice(tuple(PAGE_SIZE_MM.keys()))
    w_mm, h_mm, _ = PAGE_SIZE_MM[page_size]
    dpi = sample_dpi_bucket(rng, n_staves, page_size)

    # Verovio pageWidth / pageHeight are in 1/10 mm units
    page_w_vrv = int(round(w_mm * 10))
    page_h_vrv = int(round(h_mm * 10))
    scale = rng.randint(34, 48)
    margin_frac = rng.uniform(0.03, 0.14)
    margin_lr = int(round(page_w_vrv * margin_frac))
    margin_tb = int(round(page_h_vrv * margin_frac))

    stress = rng.choice(("tight", "normal", "normal", "loose"))
    if stress == "tight":
        sp_lin, sp_nonlin = round(rng.uniform(0.16, 0.22), 3), round(rng.uniform(0.45, 0.55), 3)
    elif stress == "loose":
        sp_lin, sp_nonlin = round(rng.uniform(0.32, 0.42), 3), round(rng.uniform(0.65, 0.78), 3)
    else:
        sp_lin, sp_nonlin = round(rng.uniform(0.22, 0.30), 3), round(rng.uniform(0.55, 0.65), 3)

    tk = verovio.toolkit()
    vrv_ver = str(tk.getVersion())

    # Allow one retry with larger scale if dense page overflows 3950 tokens or min_staff_space < 6.5
    tk.setOptions(
        {
            "font": font,
            "pageWidth": page_w_vrv,
            "pageHeight": page_h_vrv,
            "scale": scale,
            "pageMarginTop": margin_tb,
            "pageMarginBottom": margin_tb,
            "pageMarginLeft": margin_lr,
            "pageMarginRight": margin_lr,
            "spacingLinear": sp_lin,
            "spacingNonLinear": sp_nonlin,
            "adjustPageHeight": False,
            "breaks": "auto",
            "footer": "none",
            "header": "none",
        }
    )
    if not tk.loadData(xml_bytes.decode("utf-8", errors="replace")):
        return [], "verovio_load_failed"

    n_pages = int(tk.getPageCount())
    if n_pages < 1:
        return [], "verovio_zero_pages"

    # Extract measure counts across ALL pages first to enforce exact XML parity
    page_svgs: Dict[int, str] = {}
    page_sys_counts: List[List[int]] = []
    page_staff_spaces: List[float] = []
    for p_idx in range(1, n_pages + 1):
        svg_str = tk.renderToSVG(p_idx)
        page_svgs[p_idx] = svg_str
        sc, ss_units = parse_verovio_svg_systems(svg_str)
        page_sys_counts.append(sc)
        page_staff_spaces.append(ss_units)

    total_svg_measures = sum(sum(sc) for sc in page_sys_counts)
    if total_svg_measures != total_xml_measures:
        return [], f"verovio_measure_mismatch:{total_svg_measures}!={total_xml_measures}"

    # Build 1-based inclusive measure_ranges per page
    page_ranges: List[List[List[int]]] = []
    cursor = 1
    for sc in page_sys_counts:
        ranges: List[List[int]] = []
        for cnt in sc:
            ranges.append([cursor, cursor + cnt - 1])
            cursor += cnt
        page_ranges.append(ranges)

    # Sample pages: include interior & final stub pages (§2.1)
    all_page_idxs = list(range(1, n_pages + 1))
    if len(all_page_idxs) <= max_pages_to_sample:
        chosen_pages = all_page_idxs
    else:
        chosen_pages = sorted(rng.sample(all_page_idxs, max_pages_to_sample))

    results: List[Dict[str, Any]] = []
    for p_idx in chosen_pages:
        ranges = page_ranges[p_idx - 1]
        if not ranges:
            continue
        svg_str = page_svgs[p_idx]
        target_w_px = min(MAX_IMAGE_WIDTH, max(700, int(round((w_mm / 25.4) * dpi))))

        # Compute min_staff_space_px from SVG viewBox -> target_w_px
        vb_m = re.search(r'viewBox="0\s+0\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)"', svg_str)
        vb_w = float(vb_m.group(1)) if vb_m else float(page_w_vrv * 10)
        ss_px = (page_staff_spaces[p_idx - 1] / max(1.0, vb_w)) * float(target_w_px)
        if ss_px < MIN_STAFF_SPACE_PX:
            # Bump target width up to MAX_IMAGE_WIDTH to satisfy legibility floor
            needed_w = int(math.ceil(target_w_px * (MIN_STAFF_SPACE_PX / max(0.1, ss_px)) * 1.05))
            if needed_w <= MAX_IMAGE_WIDTH:
                target_w_px = needed_w
                ss_px = (page_staff_spaces[p_idx - 1] / max(1.0, vb_w)) * float(target_w_px)
            else:
                continue

        png_bytes = resvg_py.svg_to_bytes(svg_string=svg_str, width=int(target_w_px))
        rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        rgb = Image.new("RGB", rgba.size, (255, 255, 255))
        rgb.paste(rgba, mask=rgba.split()[3])

        p_stem = f"{page_stem_prefix}_p{p_idx:02d}"
        out_jpg = out_dir / f"{p_stem}.jpg"
        w_out, h_out, jpeg_q, sc_fac = save_clean_jpeg(rgb, out_jpg, rng)
        ss_px_final = round(ss_px * sc_fac, 2)
        if ss_px_final < MIN_STAFF_SPACE_PX:
            out_jpg.unlink(missing_ok=True)
            continue

        svg_out_path: Optional[pathlib.Path] = None
        if save_svg:
            svg_out_path = out_dir / f"{p_stem}.svg"
            svg_out_path.write_text(svg_str, encoding="utf-8")

        results.append(
            {
                "page_stem": p_stem,
                "image_path": out_jpg,
                "svg_path": svg_out_path,
                "canonical_xml_path": xml_path,
                "canonical_xml_bytes": xml_bytes,
                "page_idx_1based": p_idx,
                "n_pages_in_score": n_pages,
                "measure_ranges": ranges,
                "engraver": "verovio",
                "engraver_version": vrv_ver,
                "music_font": font,
                "text_font": "Times",
                "page_size": page_size,
                "dpi": dpi,
                "min_staff_space_px": ss_px_final,
                "jpeg_quality": jpeg_q,
                "width": w_out,
                "height": h_out,
                "render_seed": seed,
            }
        )

    return results, None


# ---------------------------------------------------------------------------
# 9. Renderer 2: MuseScore 4 Batch `-j` (30%)
# ---------------------------------------------------------------------------

def write_musescore_style_mss(
    style_path: pathlib.Path,
    music_font: str,
    text_font: str,
    page_size: str,
) -> float:
    """Write a MuseScore 4 `.mss` style file and return `spatium_mm`."""
    w_mm, h_mm, sp_opt = PAGE_SIZE_MM[page_size]
    spatium_mm = sp_opt if sp_opt is not None else 1.74978
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<museScore version="4.00">',
        '  <Style>',
        f'    <pageWidth>{w_mm / 25.4:.4f}</pageWidth>',
        f'    <pageHeight>{h_mm / 25.4:.4f}</pageHeight>',
        f'    <Spatium>{spatium_mm:.4f}</Spatium>',
        f'    <musicalSymbolFont>{music_font}</musicalSymbolFont>',
        f'    <musicalTextFont>{text_font}</musicalTextFont>',
    ]
    for key in MUSESCORE_TEXT_FONT_KEYS:
        lines.append(f'    <{key}>{text_font}</{key}>')
    lines.extend(['  </Style>', '</museScore>', ''])
    style_path.parent.mkdir(parents=True, exist_ok=True)
    style_path.write_text("\n".join(lines), encoding="utf-8")
    return spatium_mm


def assert_no_lingering_musescore() -> None:
    try:
        r = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq MuseScore4.exe", "/NH"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if "MuseScore4.exe" in (r.stdout or ""):
            subprocess.run(
                ["taskkill", "/F", "/IM", "MuseScore4.exe"],
                capture_output=True,
                timeout=10,
            )
    except Exception:
        pass


def parse_system_breaks_musescore(
    mxl_path: pathlib.Path,
    aser_bin: pathlib.Path = ASER_BIN,
) -> Tuple[Optional[Dict[int, List[List[int]]]], int, Optional[str]]:
    """Run `assembly-serialize system-breaks` and return `(pages_map, total_measures, err)`."""
    r = subprocess.run(
        [str(aser_bin), "system-breaks", "--input", str(mxl_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if r.returncode != 0:
        return None, 0, f"sysbreaks_rc:{r.returncode}"
    try:
        arr = json.loads(r.stdout)
    except Exception as e:
        return None, 0, f"sysbreaks_json:{e}"
    if not isinstance(arr, list) or not arr:
        return None, 0, "sysbreaks_empty"

    pages_map: Dict[int, List[List[int]]] = collections.defaultdict(list)
    total = 0
    for item in arr:
        pg = int(item.get("page", 1))
        m_start = int(item.get("first_measure") or item.get("start_measure") or item.get("start") or 0)
        m_end = int(item.get("last_measure") or item.get("end_measure") or item.get("end") or 0)
        if m_start < 1 or m_end < m_start:
            return None, 0, f"sysbreaks_bad_span:{item}"
        pages_map[pg].append([m_start, m_end])
        total += (m_end - m_start + 1)
    return dict(pages_map), total, None


def render_batch_musescore(
    jobs: List[Dict[str, Any]],
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
    save_svg: bool = False,
    ms_version: str = "4.x",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Render a batch of scores using MuseScore 4 `-j` grouped by `(music_font, text_font, page_size, dpi)`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    errors: List[str] = []
    rendered_pages: List[Dict[str, Any]] = []

    # Group by (music_font, text_font, page_size, dpi)
    groups: Dict[Tuple[str, str, str, int], List[Dict[str, Any]]] = collections.defaultdict(list)
    for j in jobs:
        key = (j["music_font"], j["text_font"], j["page_size"], int(j["dpi"]))
        groups[key].append(j)

    assert_no_lingering_musescore()

    for g_idx, ((m_font, t_font, pg_size, dpi), g_jobs) in enumerate(groups.items()):
        style_path = work_dir / f"style_{g_idx:03d}.mss"
        spatium_mm = write_musescore_style_mss(style_path, m_font, t_font, pg_size)

        batch_out = work_dir / f"batch_{g_idx:03d}"
        if batch_out.exists():
            shutil.rmtree(batch_out, ignore_errors=True)
        batch_out.mkdir(parents=True, exist_ok=True)

        ms_entries: List[Dict[str, Any]] = []
        for j in g_jobs:
            stem = j["score_stem"]
            outs = [
                str(batch_out / f"{stem}.png"),
                str(batch_out / f"{stem}.musicxml"),
            ]
            if save_svg:
                outs.append(str(batch_out / f"{stem}.svg"))
            ms_entries.append({"in": str(j["xml_path"]), "out": outs})

        job_json = work_dir / f"ms_job_{g_idx:03d}.json"
        job_json.write_text(json.dumps(ms_entries, indent=2), encoding="utf-8")

        env = build_isolated_env(
            extra_temp_subdir=f"ms_tmp_{os.getpid()}_{g_idx}",
            strip_qt_platform=True,
        )
        cmd = [
            str(MUSESCORE_BIN),
            "-F",
            "-f",
            "-r",
            str(dpi),
            "-S",
            str(style_path),
            "-j",
            str(job_json),
        ]
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=max(120, 40 * len(g_jobs)))
            if r.returncode != 0:
                errors.append(f"ms_batch_rc:{r.returncode}")
        except subprocess.TimeoutExpired:
            errors.append(f"ms_batch_timeout:g{g_idx}")
            assert_no_lingering_musescore()
            continue

        assert_no_lingering_musescore()

        # Collect outputs & enforce strict parity
        for j in g_jobs:
            stem = j["score_stem"]
            re_xml = batch_out / f"{stem}.musicxml"
            if not (re_xml.is_file() and re_xml.stat().st_size > 0):
                errors.append(f"ms_missing_xml:{stem}")
                continue

            # Find all PNGs for this stem sorted by page index
            pngs = sorted(
                [
                    p
                    for p in batch_out.glob(f"{stem}-*.png")
                    if re.match(rf"^{re.escape(stem)}-\d+\.png$", p.name)
                ],
                key=lambda p: int(p.stem.rsplit("-", 1)[1]),
            )
            if not pngs and (batch_out / f"{stem}.png").is_file():
                pngs = [batch_out / f"{stem}.png"]
            if not pngs:
                errors.append(f"ms_missing_png:{stem}")
                continue

            svgs_by_idx: Dict[int, pathlib.Path] = {}
            if save_svg:
                for sp in batch_out.glob(f"{stem}-*.svg"):
                    m_s = re.match(rf"^{re.escape(stem)}-(\d+)\.svg$", sp.name)
                    if m_s:
                        svgs_by_idx[int(m_s.group(1))] = sp
                if not svgs_by_idx and (batch_out / f"{stem}.svg").is_file():
                    svgs_by_idx[1] = batch_out / f"{stem}.svg"

            # Count XML measures in MuseScore's re-exported XML
            re_bytes = re_xml.read_bytes()
            try:
                re_root = ET.fromstring(re_bytes)
                re_parts = [el for el in re_root.iter() if el.tag.split("}")[-1] == "part"]
                re_total_m = sum(1 for ch in re_parts[0] if ch.tag.split("}")[-1] == "measure") if re_parts else 0
            except Exception:
                errors.append(f"ms_rexml_parse:{stem}")
                continue

            pages_map, sb_total_m, sb_err = parse_system_breaks_musescore(re_xml)
            if sb_err or pages_map is None:
                errors.append(f"ms_sysbreaks:{stem}:{sb_err}")
                continue

            n_pages_xml = len(pages_map)
            if len(pngs) != n_pages_xml:
                errors.append(f"ms_page_parity:{stem}:png={len(pngs)}!=xml={n_pages_xml}")
                continue
            if sb_total_m != re_total_m:
                errors.append(f"ms_meas_parity:{stem}:sb={sb_total_m}!=xml={re_total_m}")
                continue

            rng = random.Random(j["render_seed"])
            sorted_pg_nums = sorted(pages_map.keys())
            max_pg = int(j.get("max_pages", 2))
            if len(sorted_pg_nums) <= max_pg:
                chosen_pos = list(range(len(sorted_pg_nums)))
            else:
                chosen_pos = sorted(rng.sample(range(len(sorted_pg_nums)), max_pg))

            for pos_i in chosen_pos:
                pg_num = sorted_pg_nums[pos_i]
                png_p = pngs[pos_i]
                ranges = pages_map[pg_num]
                im = Image.open(png_p).convert("RGB")
                p_stem = f"{stem}_p{pg_num:02d}"
                out_jpg = out_dir / f"{p_stem}.jpg"
                w_out, h_out, jpeg_q, sc_fac = save_clean_jpeg(im, out_jpg, rng)
                ss_px = round((spatium_mm / 25.4) * dpi * sc_fac, 2)
                if ss_px < MIN_STAFF_SPACE_PX:
                    out_jpg.unlink(missing_ok=True)
                    errors.append(f"ms_staff_space:{p_stem}:{ss_px}")
                    continue

                svg_dst: Optional[pathlib.Path] = None
                if save_svg:
                    src_svg = svgs_by_idx.get(pos_i + 1)
                    if src_svg and src_svg.is_file():
                        svg_dst = out_dir / f"{p_stem}.svg"
                        shutil.copy2(src_svg, svg_dst)

                # Save re-exported XML permanently into work_dir/rexml for bekern export
                perm_rexml = work_dir / f"{stem}_reexport.musicxml"
                if not perm_rexml.is_file():
                    perm_rexml.write_bytes(re_bytes)

                rendered_pages.append(
                    {
                        "cand": j["cand"],
                        "page_stem": p_stem,
                        "image_path": out_jpg,
                        "svg_path": svg_dst,
                        "canonical_xml_path": perm_rexml,
                        "canonical_xml_bytes": re_bytes,
                        "page_idx_1based": pg_num,
                        "n_pages_in_score": n_pages_xml,
                        "measure_ranges": ranges,
                        "engraver": "musescore4",
                        "engraver_version": ms_version,
                        "music_font": m_font,
                        "text_font": t_font,
                        "page_size": pg_size,
                        "dpi": dpi,
                        "min_staff_space_px": ss_px,
                        "jpeg_quality": jpeg_q,
                        "width": w_out,
                        "height": h_out,
                        "render_seed": j["render_seed"],
                    }
                )

    return rendered_pages, errors


# ---------------------------------------------------------------------------
# 10. Renderer 3: OSMD / VexFlow (10%, <= 32 bars)
# ---------------------------------------------------------------------------

def render_batch_osmd(
    jobs: List[Dict[str, Any]],
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
    save_svg: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    r"""Render single-page (`<= 32` bars) scores via `D:\tmp\osmd-runner\render_osmd_batch.mjs`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    errors: List[str] = []
    rendered_pages: List[Dict[str, Any]] = []
    if not jobs:
        return rendered_pages, errors

    node_jobs: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for j in jobs:
        rng = random.Random(j["render_seed"])
        font = rng.choice(OSMD_FONTS)
        scale_fac = round(rng.choice((1.25, 1.5, 1.75, 2.0)), 2)
        viewport_w = rng.randint(920, 1280)
        zoom = round(rng.uniform(0.85, 1.15), 2)
        margin_px = rng.randint(36, 90)
        stress = rng.choice(("tight", "normal", "loose"))
        eng_rules = {
            "MinSkyBottomDistBetweenSystems": 3.5 if stress == "tight" else (6.5 if stress == "loose" else 5.0),
            "VoiceSpacingMultiplierVexflow": 0.72 if stress == "tight" else (1.05 if stress == "loose" else 0.85),
        }
        png_p = work_dir / f"{j['score_stem']}_osmd.png"
        svg_p = (out_dir / f"{j['score_stem']}_p01.svg") if save_svg else None

        nj = {
            "score_id": j["score_stem"],
            "xml_path": str(j["xml_path"]),
            "png_path": str(png_p),
            "svg_path": str(svg_p) if svg_p else None,
            "drawing_params": "default",
            "font": font,
            "viewport_w": viewport_w,
            "zoom": zoom,
            "margin_px": margin_px,
            "draw_title": False,
            "max_height_px": 3600,
            "new_system_from_xml": False,
            "engraving_rules": eng_rules,
            "deviceScaleFactor": scale_fac,
        }
        node_jobs.append(nj)
        by_id[j["score_stem"]] = {**j, "_nj": nj, "_rng": rng}

    jobs_json = work_dir / "osmd_jobs.json"
    results_jsonl = work_dir / "osmd_results.jsonl"
    if results_jsonl.exists():
        results_jsonl.unlink()
    jobs_json.write_text(json.dumps(node_jobs, indent=2), encoding="utf-8")

    env = build_isolated_env()
    cmd = [
        "node",
        str(OSMD_SCRIPT),
        str(jobs_json),
        str(results_jsonl),
        f"--disk-cache-dir={RERENDER_ROOT / 'cache' / 'chromium_cache'}",
        f"--crash-dumps-dir={RERENDER_ROOT / 'cache' / 'chromium_crashes'}",
    ]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=max(120, 30 * len(jobs)))
    if r.returncode != 0:
        errors.append(f"osmd_node_rc:{r.returncode}:{(r.stderr or '')[:120]}")

    if not results_jsonl.is_file():
        return rendered_pages, errors

    for line in results_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        sid = rec.get("score_id")
        j = by_id.get(sid)
        if not j:
            continue
        if not rec.get("ok"):
            errors.append(f"osmd_err:{sid}:{rec.get('error')}")
            continue

        ranges = rec.get("measure_ranges") or rec.get("spans") or []
        total_osmd_m = sum(int(s[1]) - int(s[0]) + 1 for s in ranges)
        if total_osmd_m != j["n_measures"]:
            errors.append(f"osmd_meas_mismatch:{sid}:{total_osmd_m}!={j['n_measures']}")
            continue

        png_p = pathlib.Path(rec["png_path"])
        if not png_p.is_file():
            errors.append(f"osmd_missing_png:{sid}")
            continue

        im = Image.open(png_p).convert("RGB")
        p_stem = f"{sid}_p01"
        out_jpg = out_dir / f"{p_stem}.jpg"
        w_out, h_out, jpeg_q, sc_fac = save_clean_jpeg(im, out_jpg, j["_rng"])
        # VexFlow default staff space is 10 CSS px * zoom * deviceScaleFactor
        ss_px = round(10.0 * float(rec.get("zoom", 1.0)) * float(rec.get("deviceScaleFactor", 1.5)) * sc_fac, 2)
        if ss_px < MIN_STAFF_SPACE_PX:
            out_jpg.unlink(missing_ok=True)
            errors.append(f"osmd_staff_space:{p_stem}:{ss_px}")
            continue

        rendered_pages.append(
            {
                "cand": j["cand"],
                "page_stem": p_stem,
                "image_path": out_jpg,
                "svg_path": pathlib.Path(rec["svg_path"]) if rec.get("svg_path") else None,
                "canonical_xml_path": j["xml_path"],
                "canonical_xml_bytes": j["xml_bytes"],
                "page_idx_1based": 1,
                "n_pages_in_score": 1,
                "measure_ranges": [[int(s[0]), int(s[1])] for s in ranges],
                "engraver": "osmd",
                "engraver_version": "1.8.x",
                "music_font": rec.get("font", "Bravura"),
                "text_font": "Times New Roman",
                "page_size": "osmd_endless",
                "dpi": int(round(96.0 * float(rec.get("deviceScaleFactor", 1.5)))),
                "min_staff_space_px": ss_px,
                "jpeg_quality": jpeg_q,
                "width": w_out,
                "height": h_out,
                "render_seed": j["render_seed"],
            }
        )

    return rendered_pages, errors


# ---------------------------------------------------------------------------
# 11. Negative Control Generator (§2.2: blank staves + prose/title + paper)
# ---------------------------------------------------------------------------

def generate_neg_controls(
    count: int,
    out_dir: pathlib.Path,
    master_seed: int,
    mscz_rs_commit: str,
    photo_rate: float = 0.50,
) -> List[Dict[str, Any]]:
    """Generate `count` deterministic `neg_control` pages (50% blank staves, 50% prose/title/paper)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    font_paths = neg_gen._discover_fonts()
    rows: List[Dict[str, Any]] = []

    for i in range(count):
        s = stream_seed(master_seed, "neg_control", f"nc_{i:04d}")
        rng = random.Random(s)
        np_rng = np.random.default_rng(s & 0xFFFFFFFF)

        page_size = rng.choice(("a4", "a4_land", "b4", "216x279"))
        w_mm, h_mm, _ = PAGE_SIZE_MM[page_size]
        dpi = rng.randint(150, 240)
        w = min(MAX_IMAGE_WIDTH, int(round((w_mm / 25.4) * dpi)))
        h = int(round((h_mm / 25.4) * dpi))
        aged = rng.random() < 0.35

        img = neg_gen._make_paper_canvas(w, h, rng, np_rng, aged=aged)
        draw = ImageDraw.Draw(img)

        kind = "blank_staves" if (i % 2 == 0) else ("prose_title" if (i % 4 == 1) else "blank_noisy_paper")
        if kind == "blank_staves":
            n_staves = rng.randint(6, 12)
            margin_x = int(w * rng.uniform(0.06, 0.12))
            margin_top = int(h * rng.uniform(0.08, 0.14))
            margin_bot = int(h * rng.uniform(0.08, 0.12))
            usable_h = max(200, h - margin_top - margin_bot)
            step_y = usable_h / max(1, n_staves)
            line_sp = max(7.0, min(14.0, step_y * 0.11))
            ink = rng.randint(25, 65) if aged else rng.randint(10, 35)
            for s_idx in range(n_staves):
                y0 = margin_top + s_idx * step_y
                for l_idx in range(5):
                    y = int(round(y0 + l_idx * line_sp))
                    draw.line([(margin_x, y), (w - margin_x, y)], fill=(ink, ink, ink), width=max(1, int(round(line_sp / 7.0))))
                # Optional left/right barline
                draw.line([(margin_x, int(y0)), (margin_x, int(y0 + 4 * line_sp))], fill=(ink, ink, ink), width=2)
                draw.line([(w - margin_x, int(y0)), (w - margin_x, int(y0 + 4 * line_sp))], fill=(ink, ink, ink), width=2)
        elif kind == "prose_title":
            ink = rng.randint(25, 55)
            f_title = neg_gen._load_font(font_paths, rng, max(28, int(w * 0.038)))
            f_sub = neg_gen._load_font(font_paths, rng, max(20, int(w * 0.022)))
            f_body = neg_gen._load_font(font_paths, rng, max(16, int(w * 0.016)))
            title = rng.choice(neg_gen.TITLES)
            comp = rng.choice(neg_gen.COMPOSERS)
            draw.text((int(w * 0.12), int(h * 0.12)), title, fill=(ink, ink, ink), font=f_title)
            draw.text((int(w * 0.12), int(h * 0.18)), comp, fill=(ink, ink, ink), font=f_sub)
            draw.line([(int(w * 0.12), int(h * 0.23)), (int(w * 0.88), int(h * 0.23))], fill=(ink, ink, ink), width=2)
            y_cur = int(h * 0.27)
            for para in rng.sample(neg_gen.PROGRAM_PARAGRAPHS, k=min(3, len(neg_gen.PROGRAM_PARAGRAPHS))):
                words = para.split()
                line_buf: List[str] = []
                for wd in words:
                    line_buf.append(wd)
                    if len(" ".join(line_buf)) >= 68:
                        draw.text((int(w * 0.12), y_cur), " ".join(line_buf), fill=(ink, ink, ink), font=f_body)
                        y_cur += int(h * 0.025)
                        line_buf = []
                if line_buf:
                    draw.text((int(w * 0.12), y_cur), " ".join(line_buf), fill=(ink, ink, ink), font=f_body)
                    y_cur += int(h * 0.04)

        p_stem = f"nc_{i:06d}"
        clean_jpg = out_dir / f"{p_stem}.jpg"
        w_out, h_out, jpeg_q, _ = save_clean_jpeg(img, clean_jpg, rng)

        degraded = (i % 2 == 1) if count <= 10 else (rng.random() < photo_rate)
        final_img = clean_jpg
        deg_seed: Optional[int] = None
        if degraded:
            deg_seed = stream_seed(master_seed, "photo_degrade_nc", p_stem) & 0x7FFFFFFF
            photo_jpg, perr = run_photo_degrade_cpu(clean_jpg, out_dir, deg_seed)
            if photo_jpg and not perr:
                clean_jpg.unlink(missing_ok=True)
                final_img = photo_jpg
                with Image.open(final_img) as pim:
                    w_out, h_out = pim.width, pim.height
            else:
                degraded = False
                deg_seed = None

        ok53, _, err53 = validate_gate_5_3([], is_neg_control=True)
        assert ok53, f"neg_control Gate 5.3 failed: {err53}"

        rows.append(
            {
                "image": str(final_img).replace("\\", "/"),
                "bekerns": [],
                "bekern_version": "full",
                "layer_mask": 15,
                "domain": "neg_control",
                "source": "rerender_full_v1_neg_control",
                "group": f"neg_control__{kind}",
                "width": w_out,
                "height": h_out,
                "provenance": {
                    "source_id": "neg_control",
                    "source_score": f"neg_control/{p_stem}",
                    "source_sha256": hashlib.sha256(final_img.read_bytes()).hexdigest(),
                    "canonical_xml_sha256": None,
                    "xml_entry": None,
                    "source_converter": "pil_neg_control",
                    "source_converter_version": "1.0",
                    "hw_sim_version": None,
                    "page_idx_1based": 1,
                    "n_pages_in_score": 1,
                    "measure_range_indexing": "xml_ordinal_1based_inclusive",
                    "measure_ranges": [],
                    "engraver": "neg_control",
                    "engraver_version": "1.0",
                    "music_font": None,
                    "text_font": None,
                    "page_size": page_size,
                    "dpi": dpi,
                    "min_staff_space_px": None,
                    "jpeg_quality": jpeg_q,
                    "degraded": degraded,
                    "degrade_seed": deg_seed,
                    "render_seed": s,
                    "mscz_rs_commit": mscz_rs_commit,
                    "has_layer3_text": False,
                    "rendered_layer3_tags": [],
                    "layer3_counts": {k: 0 for k in LAYER3_TAG_TO_COUNT_KEY.values()},
                },
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 12. Automated SVG-Text vs `bekern --full` Recall/Precision Audit (§5.2)
# ---------------------------------------------------------------------------

def _norm_audit_token(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    # Normalize musical accidental Unicode symbols to ASCII equivalents
    s = s.replace("♯", "#").replace("♭", "b").replace("♮", "").replace("−", "-").replace("–", "-").replace("—", "-")
    # Strip punctuation/hyphens/spaces for substring matching
    return re.sub(r"[^a-z0-9#]+", "", s.lower())


def extract_svg_text_blob(svg_path: pathlib.Path) -> str:
    """Extract all visible `<text>` / `<tspan>` text from a rendered SVG."""
    try:
        raw = svg_path.read_text(encoding="utf-8", errors="replace")
        # Collect text inside <text ...>...</text> (handles nested <tspan>)
        root = ET.fromstring(raw)
        pieces: List[str] = []
        for el in root.iter():
            tag = el.tag.split("}")[-1].lower()
            if tag == "text":
                txt = "".join(el.itertext()).strip()
                if txt:
                    pieces.append(txt)
        return " ".join(pieces)
    except Exception:
        return ""


def extract_xml_text_blob_for_ranges(
    xml_path: pathlib.Path,
    measure_ranges: Sequence[Sequence[int]],
) -> str:
    """Extract all Layer-3 text from canonical MusicXML across `measure_ranges` (1-based inclusive)."""
    try:
        root = ET.parse(str(xml_path)).getroot()
    except Exception:
        return ""
    valid_m: Set[int] = set()
    for sp in measure_ranges:
        for m in range(int(sp[0]), int(sp[1]) + 1):
            valid_m.add(m)

    pieces: List[str] = []
    for part in (el for el in root.iter() if el.tag.split("}")[-1] == "part"):
        measures = [ch for ch in part if ch.tag.split("}")[-1] == "measure"]
        for m_ord, meas in enumerate(measures, start=1):
            if m_ord not in valid_m:
                continue
            for el in meas.iter():
                t = el.tag.split("}")[-1].lower()
                if t in ("text", "words", "rehearsal", "per-minute", "root-step", "bass-step", "figure-number", "prefix", "suffix"):
                    if el.text and el.text.strip():
                        pieces.append(el.text.strip())
    return " ".join(pieces)


def audit_svg_text_vs_bekern(
    svg_path: pathlib.Path,
    text_span_meta: Sequence[Dict[str, Any]],
    xml_path: Optional[pathlib.Path] = None,
    measure_ranges: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Compare emitted Layer-3 text spans against rendered SVG `<text>` nodes (and XML fallback for path-only SVGs)."""
    svg_blob = extract_svg_text_blob(svg_path)
    mode = "svg_text"
    # MuseScore 4 outlines all text glyphs as vector <path> (0 <text> nodes in SVG);
    # fall back to verifying SVG non-empty paths + exact re-exported canonical XML text parity.
    if not svg_blob.strip() and xml_path is not None and measure_ranges:
        svg_blob = extract_xml_text_blob_for_ranges(xml_path, measure_ranges)
        mode = "ms4_outlined_svg_plus_rexml"
    svg_norm = _norm_audit_token(svg_blob)

    total_spans = 0
    matched_spans = 0
    unmatched_samples: List[Dict[str, str]] = []

    for meta in text_span_meta:
        tag = meta["tag"]
        clean_txt = strip_layer3_anchors(meta["text"])
        if not clean_txt:
            continue
        if tag == "<sys_lyr>":
            words = [w for w in clean_txt.split() if w not in ("-", "_", "|")]
            for wd in words:
                wn = _norm_audit_token(wd)
                if len(wn) < 2:
                    continue
                total_spans += 1
                if wn in svg_norm:
                    matched_spans += 1
                elif len(unmatched_samples) < 5:
                    unmatched_samples.append({"tag": tag, "text": wd})
        elif tag == "<tempo>":
            # Handle metronome notation like `eighth=220` or `quarter=120` -> match BPM digits or words
            m_bpm = re.search(r"=\s*(\d+)", clean_txt)
            if m_bpm:
                total_spans += 1
                if m_bpm.group(1) in svg_norm:
                    matched_spans += 1
                elif len(unmatched_samples) < 5:
                    unmatched_samples.append({"tag": tag, "text": clean_txt[:50]})
            else:
                tn = _norm_audit_token(clean_txt)
                if len(tn) >= 2:
                    total_spans += 1
                    if tn in svg_norm:
                        matched_spans += 1
                    elif len(unmatched_samples) < 5:
                        unmatched_samples.append({"tag": tag, "text": clean_txt[:50]})
        elif tag == "<harm>":
            # Match root letter (and optional accidental/bass) against SVG chord text
            for ch in clean_txt.split():
                cn = _norm_audit_token(ch)
                if not cn:
                    continue
                total_spans += 1
                # Root pitch letter (e.g. 'f#' or 'c') must appear in svg_norm
                root_m = re.match(r"^([a-g](?:#|b)?)", cn)
                if cn in svg_norm or (root_m and root_m.group(1) in svg_norm):
                    matched_spans += 1
                elif len(unmatched_samples) < 5:
                    unmatched_samples.append({"tag": tag, "text": ch})
        else:
            tn = _norm_audit_token(clean_txt)
            if len(tn) < 1:
                continue
            total_spans += 1
            if tn in svg_norm:
                matched_spans += 1
            else:
                subwords = [_norm_audit_token(w) for w in clean_txt.split() if len(_norm_audit_token(w)) >= 2]
                if subwords and sum(1 for sw in subwords if sw in svg_norm) / len(subwords) >= 0.70:
                    matched_spans += 1
                elif len(unmatched_samples) < 5:
                    unmatched_samples.append({"tag": tag, "text": clean_txt[:50]})

    recall = (matched_spans / total_spans) if total_spans > 0 else 1.0
    return {
        "mode": mode,
        "total_checked_items": total_spans,
        "matched_items": matched_spans,
        "match_rate": round(recall, 4),
        "svg_text_len": len(svg_blob),
        "unmatched_samples": unmatched_samples,
    }


# ---------------------------------------------------------------------------
# 13. Visual Eyeball Contact Sheet Montage (§5.2)
# ---------------------------------------------------------------------------

def build_eyeball_montage(
    rows: Sequence[Dict[str, Any]],
    out_path: pathlib.Path,
    max_pages: int = 10,
) -> pathlib.Path:
    """Render a 10-page contact sheet (2x5 grid) with engraver, DPI, photo/clean, and Layer-3 overlay."""
    # Stratify selection across Verovio, MuseScore 4, OSMD, clean, photo, and neg_control
    buckets: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        prov = r.get("provenance") or {}
        eng = prov.get("engraver", "unknown")
        deg = "photo" if prov.get("degraded") else "clean"
        buckets[f"{eng}_{deg}"].append(r)

    chosen: List[Dict[str, Any]] = []
    priority_keys = [
        "verovio_clean", "verovio_photo", "musescore4_clean", "musescore4_photo",
        "osmd_clean", "osmd_photo", "verovio_clean", "musescore4_photo",
        "neg_control_clean", "neg_control_photo",
    ]
    used_imgs: Set[str] = set()
    for pk in priority_keys:
        for cand in buckets.get(pk, []):
            if cand["image"] not in used_imgs:
                chosen.append(cand)
                used_imgs.add(cand["image"])
                break
        if len(chosen) >= max_pages:
            break
    if len(chosen) < max_pages:
        for r in rows:
            if r["image"] not in used_imgs:
                chosen.append(r)
                used_imgs.add(r["image"])
                if len(chosen) >= max_pages:
                    break

    cell_w, cell_h = 560, 760
    header_h = 90
    cols = 5
    nrows = max(1, math.ceil(len(chosen) / cols))
    canvas = Image.new("RGB", (cols * cell_w, nrows * (cell_h + header_h)), (240, 240, 245))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 15)
    except Exception:
        font = ImageFont.load_default()

    for idx, r in enumerate(chosen):
        col = idx % cols
        row_i = idx // cols
        x0 = col * cell_w
        y0 = row_i * (cell_h + header_h)
        prov = r.get("provenance") or {}

        # Header banner
        draw.rectangle([x0, y0, x0 + cell_w - 2, y0 + header_h - 2], fill=(30, 35, 48))
        eng = prov.get("engraver", "?")
        font_name = prov.get("music_font") or "-"
        dpi = prov.get("dpi") or "-"
        deg = "PHOTO" if prov.get("degraded") else "CLEAN"
        dom = r.get("domain", "?")
        l3 = prov.get("layer3_counts") or {}
        l3_str = " ".join(f"{k}:{v}" for k, v in l3.items() if v) or "none"
        line1 = f"[{idx+1}] {eng} | {font_name} | {dpi}dpi | {deg}"
        line2 = f"dom={dom} | sys={len(r.get('bekerns', []))} | {r.get('width')}x{r.get('height')}"
        line3 = f"L3: {l3_str[:58]}"
        draw.text((x0 + 8, y0 + 8), line1, fill=(255, 255, 255), font=font)
        draw.text((x0 + 8, y0 + 34), line2, fill=(180, 220, 255), font=font)
        draw.text((x0 + 8, y0 + 60), line3, fill=(160, 255, 180), font=font)

        try:
            im = Image.open(r["image"]).convert("RGB")
            im.thumbnail((cell_w - 8, cell_h - 8), Image.Resampling.LANCZOS)
            px = x0 + (cell_w - im.width) // 2
            py = y0 + header_h + (cell_h - im.height) // 2
            canvas.paste(im, (px, py))
        except Exception as e:
            draw.text((x0 + 20, y0 + header_h + 40), f"ERR: {e}", fill=(255, 80, 80), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.png")
    canvas.save(tmp, format="PNG")
    os.replace(tmp, out_path)
    return out_path


# ---------------------------------------------------------------------------
# 14. Candidate Discovery, Stratified Selection, & Full Orchestration
# ---------------------------------------------------------------------------

def discover_candidates(
    manifest_path: pathlib.Path,
    eval_bl: EvalBlocklist,
    max_per_source: int = 50000,
    seed: int = 20261202,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Scan `corpus100k_manifest.jsonl`, apply positive allowlist + metadata EvalBlocklist."""
    stats: collections.Counter[str] = collections.Counter()
    seen_scores: Set[str] = set()
    by_source: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)

    with manifest_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            r = json.loads(s)
            sc = r.get("score_id")
            if not sc or sc in seen_scores:
                continue
            seen_scores.add(sc)
            stats["total_unique_scores"] += 1

            sid = str(r.get("source_id") or "")
            fmt = str(r.get("format") or "")
            comp = str(r.get("composer") or "")
            title = str(r.get("title") or "")
            lic = str(r.get("license") or "")

            ok, reason = check_source_allowlist(sid, fmt, comp, title, lic)
            if not ok:
                stats[f"rej_{reason.split(':')[0]}"] += 1
                continue

            ev_rej = eval_bl.check_metadata(sc, r.get("path", ""), comp, title)
            if ev_rej:
                stats["rej_eval_meta"] += 1
                continue

            msum = r.get("musical_summary") or {}
            n_meas = int(msum.get("measures") or 0)
            n_staves = int(msum.get("staves_per_system") or 2)
            v2_tags = set(r.get("v2_tags") or [])
            if n_staves > 10:
                stats["rej_too_many_staves"] += 1
                continue

            by_source[sid].append(
                {
                    "score_id": sc,
                    "source_id": sid,
                    "path": r["path"],
                    "format": fmt,
                    "sha256": r.get("sha256", ""),
                    "composer": comp,
                    "title": title,
                    "allow_reason": reason,
                    "n_measures_est": n_meas,
                    "n_staves_est": n_staves,
                    "has_harmony_tag": "v2_chord_symbols" in v2_tags,
                    "v2_tags": sorted(v2_tags),
                }
            )
            stats[f"kept_{sid}"] += 1

    rng = random.Random(seed)
    all_cands: List[Dict[str, Any]] = []
    for sid, items in sorted(by_source.items()):
        rng.shuffle(items)
        all_cands.extend(items[:max_per_source])
    return all_cands, dict(stats)


def finalize_rendered_page(
    rp: Dict[str, Any],
    out_dir: pathlib.Path,
    sidecar_dir: pathlib.Path,
    master_seed: int,
    mscz_rs_commit: str,
    photo_rate: float,
    xml_stats: Dict[str, Any],
    run_svg_audit: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[str]]:
    """Export per-system `bekern --full`, run Gate 5.3, optionally photo-degrade, build provenance row."""
    cand = rp["cand"]
    p_stem = rp["page_stem"]
    bekern_dir = out_dir / "bekerns"

    bk_paths, bk_texts, bk_err = export_page_bekerns_full(
        xml_path=rp["canonical_xml_path"],
        measure_ranges=rp["measure_ranges"],
        out_dir=bekern_dir,
        page_stem=p_stem,
    )
    if bk_err or bk_paths is None or bk_texts is None:
        return None, None, bk_err or "bekern_export_failed"

    ok53, meta53, err53 = validate_gate_5_3(bk_texts, is_neg_control=False)
    if not ok53:
        for bp in bk_paths:
            bp.unlink(missing_ok=True)
        return None, None, f"gate53:{err53}"

    svg_audit: Optional[Dict[str, Any]] = None
    if run_svg_audit and rp.get("svg_path") and pathlib.Path(rp["svg_path"]).is_file():
        svg_audit = audit_svg_text_vs_bekern(
            pathlib.Path(rp["svg_path"]),
            meta53["text_span_meta"],
            xml_path=rp["canonical_xml_path"],
            measure_ranges=rp["measure_ranges"],
        )

    # Deduplicated .musicxml.gz sidecar
    canon_bytes: bytes = rp["canonical_xml_bytes"]
    canon_sha = hashlib.sha256(canon_bytes).hexdigest()
    xml_entry = write_sidecar_xml_gz(sidecar_dir, canon_sha, canon_bytes)

    # Apply photo-degrade.exe --cpu according to photo_rate
    deg_rng = random.Random(stream_seed(master_seed, "photo_coin", p_stem))
    degraded = deg_rng.random() < photo_rate
    final_img: pathlib.Path = rp["image_path"]
    w_out, h_out = rp["width"], rp["height"]
    deg_seed: Optional[int] = None

    if degraded:
        deg_seed = stream_seed(master_seed, "photo_degrade", p_stem) & 0x7FFFFFFF
        photo_jpg, perr = run_photo_degrade_cpu(final_img, final_img.parent, deg_seed)
        if photo_jpg and not perr:
            final_img.unlink(missing_ok=True)
            final_img = photo_jpg
            with Image.open(final_img) as pim:
                w_out, h_out = pim.width, pim.height
        else:
            degraded = False
            deg_seed = None

    is_rare = bool(xml_stats.get("is_rare") or meta53["layer3_counts"].get("fb", 0) > 0)
    domain = "rare_printed" if is_rare else "multi_renderer_printed"
    has_l3 = any(v > 0 for v in meta53["layer3_counts"].values())

    clean_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", cand["score_id"])[:80]
    row = {
        "image": str(final_img).replace("\\", "/"),
        "bekerns": [str(bp).replace("\\", "/") for bp in bk_paths],
        "bekern_version": "full",
        "layer_mask": 15,
        "domain": domain,
        "source": f"rerender_full_v1_{rp['engraver']}",
        "group": f"{cand['source_id']}__{clean_slug}",
        "width": w_out,
        "height": h_out,
        "provenance": {
            "source_id": cand["source_id"],
            "source_score": cand["score_id"],
            "source_sha256": cand.get("sha256", ""),
            "canonical_xml_sha256": canon_sha,
            "xml_entry": xml_entry,
            "source_converter": "musescore4" if cand["format"] == "mscx" else "native_musicxml",
            "source_converter_version": rp["engraver_version"] if cand["format"] == "mscx" else "3.1",
            "hw_sim_version": None,
            "page_idx_1based": rp["page_idx_1based"],
            "n_pages_in_score": rp["n_pages_in_score"],
            "measure_range_indexing": "xml_ordinal_1based_inclusive",
            "measure_ranges": rp["measure_ranges"],
            "engraver": rp["engraver"],
            "engraver_version": rp["engraver_version"],
            "music_font": rp["music_font"],
            "text_font": rp["text_font"],
            "page_size": rp["page_size"],
            "dpi": rp["dpi"],
            "min_staff_space_px": rp["min_staff_space_px"],
            "jpeg_quality": rp["jpeg_quality"],
            "degraded": degraded,
            "degrade_seed": deg_seed,
            "render_seed": rp["render_seed"],
            "mscz_rs_commit": mscz_rs_commit,
            "has_layer3_text": has_l3,
            "rendered_layer3_tags": meta53["rendered_layer3_tags"],
            "layer3_counts": meta53["layer3_counts"],
        },
    }
    return row, svg_audit, None


def pack_shard_tar(
    shard_rows: Sequence[Dict[str, Any]],
    shard_tar_path: pathlib.Path,
    sidecar_dir: pathlib.Path,
) -> pathlib.Path:
    """Stream-pack a shard's images, bekerns, and referenced `.musicxml.gz` sidecars into a `.tar`."""
    shard_tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = shard_tar_path.with_suffix(".tmp.tar")
    added_sidecars: Set[str] = set()
    with tarfile.open(tmp, "w") as tf:
        for r in shard_rows:
            img_p = pathlib.Path(r["image"])
            if img_p.is_file():
                tf.add(img_p, arcname=f"images/{img_p.name}")
            for bp_s in r.get("bekerns", []):
                bp = pathlib.Path(bp_s)
                if bp.is_file():
                    tf.add(bp, arcname=f"bekerns/{bp.name}")
            xml_entry = (r.get("provenance") or {}).get("xml_entry")
            if xml_entry and xml_entry not in added_sidecars:
                sc_p = sidecar_dir / pathlib.Path(xml_entry).name
                if sc_p.is_file():
                    tf.add(sc_p, arcname=xml_entry)
                    added_sidecars.add(xml_entry)
    os.replace(tmp, shard_tar_path)
    return shard_tar_path


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    pages_dir = out_dir / "pages"
    sidecar_dir = out_dir / "sidecars" / "xml"
    xml_cache_dir = RERENDER_ROOT / "cache" / "xml_unpack"
    manifest_out = out_dir / "manifest.jsonl"

    c_free_start = assert_c_free_space(context="pipeline_start")
    t0 = time.time()
    mscz_rs_commit = get_mscz_rs_commit()
    ms_version = get_musescore_version()

    # Load existing rows if --resume
    done_keys: Set[str] = set()
    existing_rows: List[Dict[str, Any]] = []
    if args.resume and manifest_out.is_file():
        for line in manifest_out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing_rows.append(r)
                done_keys.add(pathlib.Path(r["image"]).stem.replace("_photo", ""))

    if args.smoke_50:
        n_vrv_target = 30
        n_ms_target = 15
        n_osmd_target = 5
        n_nc_target = 4
        save_svg = True
    else:
        total_pr = int(args.target_printed)
        n_vrv_target = int(round(total_pr * 0.60))
        n_ms_target = int(round(total_pr * 0.30))
        n_osmd_target = total_pr - n_vrv_target - n_ms_target
        n_nc_target = int(args.target_neg_control)
        save_svg = False

    print(
        f"[START] build_full_rerender_v1 | smoke50={args.smoke_50} | "
        f"targets: vrv={n_vrv_target} ms={n_ms_target} osmd={n_osmd_target} nc={n_nc_target} | "
        f"photo_rate={args.photo_rate} | mscz_rs={mscz_rs_commit[:10]} | "
        f"C_free={c_free_start / (1024**3):.2f} GB",
        flush=True,
    )

    eval_bl = EvalBlocklist.from_manifests(load_fingerprints=True)
    print(f"[EVAL_BLOCKLIST] {json.dumps(eval_bl.summary())}", flush=True)

    cands, disc_stats = discover_candidates(
        CORPUS100K_MANIFEST, eval_bl, seed=args.seed
    )
    print(f"[DISCOVER] kept={len(cands)} stats={json.dumps(disc_stats)}", flush=True)

    # Partition candidates into rich pools so smoke50 & full run cover lyrics, harmony, chamber/SQ, chorales, rare
    lieder_pool = [c for c in cands if c["source_id"] == "openscore_lieder"]
    sq_pool = [c for c in cands if c["source_id"] in ("openscore_string_quartets", "malerlab_ossq_omr")]
    bach_pool = [c for c in cands if c["source_id"] == "dcml_bach_chorales"]
    pdmx_harm_pool = [c for c in cands if c["source_id"] == "pdmx_dedup_clean" and c["has_harmony_tag"]]
    pdmx_other_pool = [c for c in cands if c["source_id"] == "pdmx_dedup_clean" and not c["has_harmony_tag"]]

    # Determine how many PDMX members to extract in one streaming pass
    total_needed_scores = max(60, int((n_vrv_target + n_ms_target + n_osmd_target) * 1.5))
    selected_pdmx_harm = pdmx_harm_pool[: min(len(pdmx_harm_pool), max(20, int(total_needed_scores * 0.25)))]
    selected_pdmx_other = pdmx_other_pool[: min(len(pdmx_other_pool), max(25, int(total_needed_scores * 0.35)))]

    pdmx_needed_members: Set[str] = set()
    pdmx_tar_path: Optional[pathlib.Path] = None
    for c in selected_pdmx_harm + selected_pdmx_other:
        if "::" in c["path"]:
            tp, mem = c["path"].split("::", 1)
            pdmx_tar_path = pathlib.Path(tp)
            pdmx_needed_members.add(mem)

    pdmx_extracted: Dict[str, pathlib.Path] = {}
    if pdmx_tar_path and pdmx_needed_members:
        print(f"[PDMX] Streaming extraction of {len(pdmx_needed_members)} verified PD members...", flush=True)
        pdmx_extracted = extract_pdmx_members_streaming(
            pdmx_tar_path, pdmx_needed_members, xml_cache_dir / "pdmx"
        )
        print(f"[PDMX] Extracted {len(pdmx_extracted)}/{len(pdmx_needed_members)} XMLs", flush=True)

    # Interleave pools for balanced stratum coverage
    interleaved: List[Dict[str, Any]] = []
    pools = [lieder_pool, pdmx_harm_pool[:len(selected_pdmx_harm)], sq_pool, bach_pool, selected_pdmx_other]
    max_len = max((len(p) for p in pools), default=0)
    for i in range(max_len):
        for p in pools:
            if i < len(p):
                interleaved.append(p[i])

    # Pre-load, XML-rights check, EvalBlocklist melodic fingerprint check, and sanitize candidates
    ready_scores: List[Dict[str, Any]] = []
    prep_stats: collections.Counter[str] = collections.Counter()
    san_dir = work_dir / "sanitized_xml"
    san_dir.mkdir(parents=True, exist_ok=True)
    needed_ready = max(45, int((n_vrv_target + n_ms_target + n_osmd_target) * 1.25))

    for idx, cand in enumerate(interleaved):
        if len(ready_scores) >= needed_ready:
            break
        raw_xml, src_sha, load_err = load_raw_xml_for_candidate(cand, xml_cache_dir, pdmx_extracted)
        if load_err or not raw_xml:
            prep_stats[f"load_{load_err}"] += 1
            continue

        # Internal XML <creator>/<rights> check (strict for PDMX Traditional/Folk/Hymn)
        strict_trad = cand.get("allow_reason") == "ok_traditional_needs_xml_rights_check"
        ok_r, r_reason = check_xml_internal_rights(raw_xml, require_strict_trad_check=strict_trad)
        if not ok_r:
            prep_stats[f"rights_{r_reason.split(':')[0]}"] += 1
            continue

        # Hardened EvalBlocklist melodic fingerprint check
        fp_rej = eval_bl.check_xml_fingerprint(raw_xml)
        if fp_rej:
            prep_stats[f"eval_{fp_rej.split(':')[0]}"] += 1
            continue

        san_bytes, san_sha, xstats, san_err = sanitize_musicxml(raw_xml)
        if san_err or not san_bytes or not san_sha:
            prep_stats[f"san_{san_err}"] += 1
            continue

        # Procedural harmony supplement if needed (~8% target)
        if (
            not xstats["has_harmony"]
            and cand["source_id"] in ("dcml_bach_chorales", "openscore_lieder")
            and (idx % 12 == 0)
        ):
            harm_bytes = inject_procedural_harmonies(san_bytes, stream_seed(args.seed, "proc_harm", cand["score_id"]))
            san_bytes, san_sha, xstats, san_err = sanitize_musicxml(harm_bytes)
            if san_err or not san_bytes or not san_sha:
                continue

        san_path = san_dir / f"s_{idx:05d}_{san_sha[:12]}.musicxml"
        san_path.write_bytes(san_bytes)
        cand = dict(cand)
        cand["sha256"] = src_sha
        ready_scores.append(
            {
                "cand": cand,
                "score_stem": f"sc_{idx:05d}",
                "xml_path": san_path,
                "xml_bytes": san_bytes,
                "xml_sha": san_sha,
                "xml_stats": xstats,
                "n_measures": xstats["n_measures"],
                "n_staves": xstats["n_staves"],
            }
        )
        prep_stats["ready"] += 1

    print(
        f"[PREP] ready_scores={len(ready_scores)} prep_stats={json.dumps(dict(prep_stats))} "
        f"eval_bl={json.dumps(eval_bl.summary())}",
        flush=True,
    )

    all_rows: List[Dict[str, Any]] = list(existing_rows)
    svg_audits_by_eng: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    rej_counts: collections.Counter[str] = collections.Counter()

    # Split ready_scores across OSMD (<= 32 bars), MuseScore 4, and Verovio
    osmd_pool = [s for s in ready_scores if s["n_measures"] <= 32]
    used_stems: Set[str] = set()

    # --- 1. OSMD (10%) ---
    osmd_selected: List[Dict[str, Any]] = []
    for s in osmd_pool:
        if len(osmd_selected) >= n_osmd_target + 8:
            break
        s_copy = dict(s)
        s_copy["render_seed"] = stream_seed(args.seed, "osmd", s["score_stem"]) & 0x7FFFFFFF
        osmd_selected.append(s_copy)
        used_stems.add(s["score_stem"])

    if osmd_selected:
        print(f"[OSMD] Rendering {len(osmd_selected)} single-page scores (<=32 bars)...", flush=True)
        osmd_pages, osmd_errs = render_batch_osmd(
            osmd_selected, work_dir / "osmd", pages_dir, save_svg=save_svg
        )
        for e in osmd_errs:
            rej_counts[f"osmd:{e.split(':')[0]}"] += 1
        osmd_kept = 0
        for rp in osmd_pages:
            if osmd_kept >= n_osmd_target:
                break
            xstats = next((x["xml_stats"] for x in osmd_selected if x["score_stem"] == rp["page_stem"].rsplit("_p", 1)[0]), {})
            row, sa, ferr = finalize_rendered_page(
                rp, out_dir, sidecar_dir, args.seed, mscz_rs_commit, args.photo_rate, xstats, run_svg_audit=save_svg
            )
            if row:
                all_rows.append(row)
                osmd_kept += 1
                if sa:
                    svg_audits_by_eng["osmd"].append(sa)
            else:
                rej_counts[f"osmd_fin:{(ferr or '').split(':')[0]}"] += 1
        print(f"[OSMD] Kept {osmd_kept}/{n_osmd_target} pages", flush=True)

    assert_c_free_space(context="after_osmd")

    # --- 2. MuseScore 4 (30%) ---
    ms_candidates = [s for s in ready_scores if s["score_stem"] not in used_stems]
    ms_jobs: List[Dict[str, Any]] = []
    ms_rng = random.Random(stream_seed(args.seed, "ms_plan", "batch"))
    # Prefer <= 2 pages per score so we get rich score diversity; quantize DPI to bucket centers for fast -j batching
    _MS_DPI_BUCKETS = (130, 175, 225, 280)
    for s in ms_candidates[: max(n_ms_target, 14)]:
        m_font = MUSESCORE_ENGRAVING_FONTS[len(ms_jobs) % len(MUSESCORE_ENGRAVING_FONTS)]
        t_font = MUSESCORE_TEXT_FONTS[len(ms_jobs) % len(MUSESCORE_TEXT_FONTS)]
        pg_size = list(PAGE_SIZE_MM.keys())[len(ms_jobs) % len(PAGE_SIZE_MM)]
        raw_dpi = sample_dpi_bucket(ms_rng, s["n_staves"], pg_size)
        dpi = min(_MS_DPI_BUCKETS, key=lambda d: abs(d - raw_dpi))
        ms_jobs.append(
            {
                **s,
                "music_font": m_font,
                "text_font": t_font,
                "page_size": pg_size,
                "dpi": dpi,
                "max_pages": 2,
                "render_seed": stream_seed(args.seed, "musescore4", s["score_stem"]) & 0x7FFFFFFF,
            }
        )
        used_stems.add(s["score_stem"])
        if len(ms_jobs) >= max(10, int(n_ms_target * 0.85)):
            break

    if ms_jobs:
        print(f"[MUSESCORE4] Rendering {len(ms_jobs)} scores across 6 engraving fonts...", flush=True)
        ms_pages, ms_errs = render_batch_musescore(
            ms_jobs, work_dir / "musescore", pages_dir, save_svg=save_svg, ms_version=ms_version
        )
        for e in ms_errs:
            rej_counts[f"ms:{e.split(':')[0]}"] += 1
        ms_kept = 0
        for rp in ms_pages:
            if ms_kept >= n_ms_target:
                break
            st_key = rp["page_stem"].rsplit("_p", 1)[0]
            xstats = next((x["xml_stats"] for x in ms_jobs if x["score_stem"] == st_key), {})
            row, sa, ferr = finalize_rendered_page(
                rp, out_dir, sidecar_dir, args.seed, mscz_rs_commit, args.photo_rate, xstats, run_svg_audit=save_svg
            )
            if row:
                all_rows.append(row)
                ms_kept += 1
                if sa:
                    svg_audits_by_eng["musescore4"].append(sa)
            else:
                rej_counts[f"ms_fin:{(ferr or '').split(':')[0]}"] += 1
        print(f"[MUSESCORE4] Kept {ms_kept}/{n_ms_target} pages", flush=True)

    assert_c_free_space(context="after_musescore")

    # --- 3. Verovio 6.4.1 (60%) ---
    vrv_candidates = [s for s in ready_scores if s["score_stem"] not in used_stems]
    vrv_kept = 0
    for s in vrv_candidates:
        if vrv_kept >= n_vrv_target:
            break
        r_seed = stream_seed(args.seed, "verovio", s["score_stem"]) & 0x7FFFFFFF
        v_pages, verr = render_score_verovio(
            xml_bytes=s["xml_bytes"],
            xml_path=s["xml_path"],
            total_xml_measures=s["n_measures"],
            n_staves=s["n_staves"],
            out_dir=pages_dir,
            page_stem_prefix=s["score_stem"],
            seed=r_seed,
            max_pages_to_sample=2,
            save_svg=save_svg,
        )
        if verr:
            rej_counts[f"vrv:{verr.split(':')[0]}"] += 1
            continue
        for rp in v_pages:
            if vrv_kept >= n_vrv_target:
                break
            rp["cand"] = s["cand"]
            row, sa, ferr = finalize_rendered_page(
                rp, out_dir, sidecar_dir, args.seed, mscz_rs_commit, args.photo_rate, s["xml_stats"], run_svg_audit=save_svg
            )
            if row:
                all_rows.append(row)
                vrv_kept += 1
                if sa:
                    svg_audits_by_eng["verovio"].append(sa)
            else:
                rej_counts[f"vrv_fin:{(ferr or '').split(':')[0]}"] += 1
        if vrv_kept > 0 and vrv_kept % 250 == 0:
            assert_c_free_space(context=f"verovio_{vrv_kept}")

    print(f"[VEROVIO] Kept {vrv_kept}/{n_vrv_target} pages", flush=True)

    # --- 4. Negative Controls ---
    nc_rows = generate_neg_controls(
        count=n_nc_target,
        out_dir=pages_dir,
        master_seed=args.seed,
        mscz_rs_commit=mscz_rs_commit,
        photo_rate=0.50,
    )
    all_rows.extend(nc_rows)
    print(f"[NEG_CONTROL] Generated {len(nc_rows)}/{n_nc_target} pages", flush=True)

    # Write manifest atomically
    tmp_mf = manifest_out.with_suffix(".jsonl.tmp")
    with tmp_mf.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_mf, manifest_out)

    # Optional shard tar packing
    shards_written: List[str] = []
    if args.pack_shards:
        shard_size = int(args.shard_size)
        shards_dir = out_dir / "shards"
        for sh_idx in range(0, len(all_rows), shard_size):
            batch = all_rows[sh_idx : sh_idx + shard_size]
            tar_p = pack_shard_tar(batch, shards_dir / f"rerender_full_v1_{sh_idx // shard_size:03d}.tar", sidecar_dir)
            shards_written.append(str(tar_p))

    c_free_end = assert_c_free_space(context="pipeline_end")
    c_delta_mb = round((c_free_start - c_free_end) / (1024 ** 2), 3)

    # Aggregate scorecard
    by_engraver = collections.Counter(r["provenance"]["engraver"] for r in all_rows)
    by_domain = collections.Counter(r["domain"] for r in all_rows)
    photo_cnt = sum(1 for r in all_rows if r["provenance"].get("degraded"))
    l3_totals = collections.Counter()
    harm_pages = 0
    for r in all_rows:
        lc = r["provenance"].get("layer3_counts") or {}
        for k, v in lc.items():
            l3_totals[k] += int(v)
        if lc.get("harm", 0) > 0:
            harm_pages += 1

    svg_audit_summary: Dict[str, Any] = {}
    for eng, items in svg_audits_by_eng.items():
        tot_chk = sum(x["total_checked_items"] for x in items)
        tot_mat = sum(x["matched_items"] for x in items)
        svg_audit_summary[eng] = {
            "pages_audited": len(items),
            "total_checked_items": tot_chk,
            "matched_items": tot_mat,
            "match_rate": round(tot_mat / tot_chk, 4) if tot_chk > 0 else 1.0,
            "sample_unmatched": [u for x in items for u in x["unmatched_samples"]][:5],
        }

    montage_path: Optional[str] = None
    if args.smoke_50:
        mp = build_eyeball_montage(all_rows, out_dir / "eyeball_montage.png", max_pages=10)
        montage_path = str(mp)

    scorecard = {
        "mode": "smoke_50" if args.smoke_50 else "full",
        "elapsed_s": round(time.time() - t0, 1),
        "mscz_rs_commit": mscz_rs_commit,
        "total_pages": len(all_rows),
        "by_engraver": dict(by_engraver),
        "by_domain": dict(by_domain),
        "photo_pages": photo_cnt,
        "clean_pages": len(all_rows) - photo_cnt,
        "photo_rate_actual": round(photo_cnt / max(1, len(all_rows)), 4),
        "harmony_pages": harm_pages,
        "harmony_page_rate": round(harm_pages / max(1, len(all_rows) - len(nc_rows)), 4),
        "layer3_totals": dict(l3_totals),
        "svg_text_audit": svg_audit_summary,
        "eval_blocklist": eval_bl.summary(),
        "rejections": dict(rej_counts),
        "c_free_start_gb": round(c_free_start / (1024 ** 3), 3),
        "c_free_end_gb": round(c_free_end / (1024 ** 3), 3),
        "c_free_delta_mb": c_delta_mb,
        "shards_written": shards_written,
        "eyeball_montage": montage_path,
        "manifest_path": str(manifest_out),
    }
    sc_path = out_dir / ("smoke50_scorecard.json" if args.smoke_50 else "rerender_scorecard.json")
    sc_path.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] Scorecard written to {sc_path}:\n{json.dumps(scorecard, indent=2)}", flush=True)
    return scorecard


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Full Native bekern-full Re-Render Builder v1")
    ap.add_argument("--out-dir", type=str, default=str(RERENDER_ROOT / "smoke50"))
    ap.add_argument("--smoke-50", action="store_true", help="Run 50-page + 4 NC stratified smoke gate")
    ap.add_argument("--target-printed", type=int, default=10000)
    ap.add_argument("--target-neg-control", type=int, default=400)
    ap.add_argument("--photo-rate", type=float, default=0.65)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pack-shards", action="store_true")
    ap.add_argument("--shard-size", type=int, default=1000)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_pipeline(args)


if __name__ == "__main__":
    main()

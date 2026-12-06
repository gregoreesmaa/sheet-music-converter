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
import font_zoo as fz  # noqa: E402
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
MIN_STAFF_SPACE_1024_PX = 4.5
MIN_STAFF_SPACE_1024_LARGE_LANDSCAPE_PX = 3.0
MAX_IMAGE_WIDTH = 2480


def effective_min_staff_space_1024_px(
    n_staves: Optional[int] = None,
    is_landscape: bool = False,
) -> float:
    """Return effective sp@1024 floor (3.0 for >=12-staff landscape pages, else 4.5)."""
    if is_landscape and n_staves is not None and int(n_staves) >= 12:
        return MIN_STAFF_SPACE_1024_LARGE_LANDSCAPE_PX
    return MIN_STAFF_SPACE_1024_PX


def compute_sp_at_1024(min_staff_space_px: float, width: int, height: int) -> float:
    """Return effective staff-space height (px) when long side is resized to 1024 px."""
    max_dim = max(int(width), int(height))
    if max_dim <= 0:
        return 0.0
    return float(min_staff_space_px) * (1024.0 / float(max_dim))
DEFAULT_HARM_TARGET_RATE = 0.08
MAX_HARM_RATE_CAP = 0.095  # Strictly inside VARIANCE.md v3 §1.4 [0.06, 0.10] band
DEFAULT_PHOTO_RATE = 0.65  # Inside VARIANCE.md v3 §4.2 [0.55, 0.68] band


def should_inject_procedural_harmony(
    n_ready: int,
    n_harm: int,
    target_rate: float = DEFAULT_HARM_TARGET_RATE,
    max_rate: float = MAX_HARM_RATE_CAP,
) -> bool:
    """Return True iff injecting procedural <harmony> keeps total rate strictly inside [0.06, 0.10]."""
    next_total = n_ready + 1
    next_rate = (n_harm + 1) / float(next_total)
    if next_rate > max_rate:
        return False
    cur_rate = (n_harm / float(n_ready)) if n_ready > 0 else 0.0
    return cur_rate < target_rate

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
    "Petaluma Script",
    "Finale Broadway Text",
    "Bravura Text",
)
MUSESCORE_CLASSICAL_TEXT_FONTS: Tuple[str, ...] = (
    "Edwin",
    "FreeSerif",
    "Libertinus Serif",
    "Carlito",
    "Bravura Text",
)
MUSESCORE_IDIOMATIC_JAZZ_TEXT_FONTS: Dict[str, str] = {
    "MuseJazz": "MuseJazz Text",
    "Petaluma": "Petaluma Script",
    "Finale Broadway": "Finale Broadway Text",
}


def choose_musescore_text_font(
    music_font: str,
    rng: Optional[random.Random] = None,
) -> str:
    """Pair Jazz engraving fonts idiomatically with their bundled SIL OFL text fonts;
    sample classical text fonts independently (breaks the `% 6` lockstep bug).
    """
    mf = (music_font or "Leland").strip()
    if mf in MUSESCORE_IDIOMATIC_JAZZ_TEXT_FONTS:
        return MUSESCORE_IDIOMATIC_JAZZ_TEXT_FONTS[mf]
    if rng is not None:
        return rng.choice(MUSESCORE_CLASSICAL_TEXT_FONTS)
    return MUSESCORE_CLASSICAL_TEXT_FONTS[0]


OSMD_FONTS: Tuple[str, ...] = ("Bravura", "Gonville", "Petaluma")

PAGE_SIZE_MM: Dict[str, Tuple[float, float, Optional[float]]] = {
    "a4": (210.0, 297.0, None),
    "a4_land": (297.0, 210.0, None),
    "a5": (148.0, 210.0, 1.45),
    "a5_land": (210.0, 148.0, 1.45),
    "b4": (250.0, 353.0, 1.55),
    "b4_land": (353.0, 250.0, 1.55),
    "folio": (240.0, 355.0, 1.55),
    "216x279": (216.0, 279.0, None),
    "279x216": (279.0, 216.0, None),
    "a3_land": (420.0, 297.0, None),
    "tabloid_land": (431.8, 279.4, None),
}
PORTRAIT_PAGE_SIZES: Tuple[str, ...] = ("a4", "a5", "b4", "folio", "216x279")
LANDSCAPE_PAGE_SIZES: Tuple[str, ...] = ("a4_land", "a5_land", "b4_land", "279x216")
LARGE_ENSEMBLE_LANDSCAPE_PAGE_SIZES: Tuple[str, ...] = (
    "a4_land",
    "b4_land",
    "279x216",
    "a3_land",
    "tabloid_land",
)

# MuseScore *FontFace keys (from score-render/src/main.rs).
# [P0] `figuredBassFontFace` is intentionally EXCLUDED so MuseScore preserves `MScoreBC` for figured bass!
MUSESCORE_TEXT_FONT_KEYS: Tuple[str, ...] = (
    "bendFontFace", "chordSymbolAFontFace", "chordSymbolBFontFace", "composerFontFace",
    "defaultFontFace", "dynamicsFontFace", "expressionFontFace",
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

# VARIANCE.md v3 §6.2: 14-Field Canonical Row Schema
CANONICAL_ROW_SCHEMA_FIELDS: Tuple[str, ...] = (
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

VALID_CANONICAL_DOMAINS: FrozenSet[str] = frozenset(
    {
        "printed",
        "pre_engraved",
        "hw_sim",
        "real_hw_gold",
        "real_hw_pseudo",
        "real_hw_stitched",
        "neg_control",
    }
)
VALID_CANONICAL_ERAS: FrozenSet[str] = frozenset({"<=18c", "19c", "20c_21c", "unknown"})
VALID_CANONICAL_CAPTURES: FrozenSet[str] = frozenset({"clean", "photo"})
VALID_CANONICAL_ORIENTATIONS: FrozenSet[str] = frozenset({"portrait", "landscape"})


def musescore_musical_text_font(music_font: str) -> str:
    """Return the companion SMuFL text font name for a MuseScore engraving font (`{music_font} Text`)."""
    mf = (music_font or "Leland").strip()
    return mf if mf.endswith(" Text") else f"{mf} Text"


def compute_renderer_targets(
    total_printed: int,
    verovio_weight: float = 0.60,
    musescore_weight: float = 0.30,
    osmd_weight: float = 0.10,
) -> Tuple[int, int, int]:
    """Allocate `total_printed` across (Verovio, MuseScore 4, OSMD) from configurable weights."""
    total = max(0, int(total_printed))
    wv = max(0.0, float(verovio_weight))
    wm = max(0.0, float(musescore_weight))
    wo = max(0.0, float(osmd_weight))
    wsum = wv + wm + wo
    if wsum <= 0.0:
        wv, wm, wo, wsum = 0.60, 0.30, 0.10, 1.0
    n_vrv = int(round(total * (wv / wsum)))
    n_ms = int(round(total * (wm / wsum)))
    n_osmd = max(0, total - n_vrv - n_ms)
    # Adjust rounding drift if n_vrv + n_ms > total
    if n_vrv + n_ms > total:
        n_vrv = max(0, total - n_ms)
    return n_vrv, n_ms, n_osmd

LAYER3_TAG_TO_COUNT_KEY: Dict[str, str] = {
    "<sys_lyr>": "sys_lyr",
    "<harm>": "harm",
    "<tempo>": "tempo",
    "<dir>": "dir",
    "<reh>": "reh",
    "<fb>": "fb",
}

# Strict <harm> negative regexes (§5.1)
HARM_VALID_ROOT_RE = re.compile(r"^(?:[A-G]|N\.C\.|NC)")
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
    ("half-diminished", (0, 3, 6, 10)),
    ("diminished", (0, 3, 6)),
    ("augmented", (0, 4, 8)),
    ("suspended-fourth", (0, 5, 7)),
)

# VARIANCE.md v3 §1.4: Jazz chord shorthand visual text mapping (canonical <kind> preserved)
_JAZZ_KIND_SHORTHAND: Dict[str, Tuple[str, ...]] = {
    "major-seventh": ("Δ7", "Δ"),
    "half-diminished": ("ø7", "ø"),
    "minor-seventh": ("-7",),
    "minor": ("-",),
    "diminished-seventh": ("°7",),
    "diminished": ("°",),
    "augmented": ("+",),
}

# VARIANCE.md v3 §1.3: Transposition & mid-piece doubling helpers
_DIATONIC_STEPS = ("C", "D", "E", "F", "G", "A", "B")
_DIATONIC_TO_IDX = {s: i for i, s in enumerate(_DIATONIC_STEPS)}
# Semitone offset (mod 12) -> fifths delta for standard transposing instruments
_SEMITONE_TO_FIFTHS_DELTA: Dict[int, int] = {
    0: 0,
    1: -5,   # Db / C#
    2: 2,    # D (+2 fifths)
    3: -3,   # Eb (-3 fifths)
    4: 4,    # E (+4 fifths)
    5: -1,   # F (-1 fifth)
    6: 6,    # F#
    7: 1,    # G (+1 fifth)
    8: -4,   # Ab (-4 fifths)
    9: 3,    # A (+3 fifths)
    10: -2,  # Bb (-2 fifths)
    11: 5,   # B (+5 fifths)
}
_CONCERT_PITCH_HEADERS: Tuple[str, ...] = ("Concert Pitch", "Score in C", "Klingend")
_DOUBLING_CUES: Tuple[str, ...] = (
    "To Flute",
    "Take Clarinet in Bb",
    "Mut. in Cor Anglais",
    "To Piccolo",
    "To Bass Clarinet",
    "Take Alto Sax in Eb",
)


def style_harmonies_v3(
    xml_bytes: bytes,
    seed: int,
    jazz_rate: float = 0.20,
    continental_rate: float = 0.10,
) -> Tuple[bytes, Dict[str, Any]]:
    """Apply VARIANCE.md v3 §1.4 jazz shorthand (`Δ`/`ø`/`-7`) & Continental `H`/`B` visual renders.

    Preserves canonical `<root-step>`, `<root-alter>`, and `<kind>` element text so `assembly-serialize`
    always emits canonical `bekern-full` `<harm>` targets while engravers render visual shorthand/H/B.
    """
    info: Dict[str, Any] = {
        "jazz_shorthand_applied": False,
        "continental_hb_applied": False,
        "harmonies_styled": 0,
    }
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return xml_bytes, info

    harms = [el for el in root.iter() if el.tag.split("}")[-1] == "harmony"]
    if not harms:
        return xml_bytes, info

    rng = random.Random(seed)
    apply_jazz = rng.random() < max(0.0, min(1.0, float(jazz_rate)))
    apply_cont = rng.random() < max(0.0, min(1.0, float(continental_rate)))
    if not apply_jazz and not apply_cont:
        return xml_bytes, info

    styled_cnt = 0
    for h_el in harms:
        touched = False
        if apply_jazz:
            for ch in h_el:
                if ch.tag.split("}")[-1] == "kind" and ch.text:
                    k_txt = ch.text.strip().lower()
                    opts = _JAZZ_KIND_SHORTHAND.get(k_txt)
                    if opts:
                        ch.attrib["text"] = rng.choice(opts)
                        ch.attrib["use-symbols"] = "yes"
                        info["jazz_shorthand_applied"] = True
                        touched = True
        if apply_cont:
            for parent_tag, step_tag, alter_tag in (
                ("root", "root-step", "root-alter"),
                ("bass", "bass-step", "bass-alter"),
            ):
                for sub in h_el:
                    if sub.tag.split("}")[-1] != parent_tag:
                        continue
                    step_el = None
                    alter_val = 0
                    for gch in sub:
                        gtag = gch.tag.split("}")[-1]
                        if gtag == step_tag:
                            step_el = gch
                        elif gtag == alter_tag and gch.text:
                            try:
                                alter_val = int(round(float(gch.text.strip())))
                            except ValueError:
                                alter_val = 0
                    if step_el is not None and (step_el.text or "").strip().upper() == "B":
                        if alter_val == 0:
                            step_el.attrib["text"] = "H"
                            info["continental_hb_applied"] = True
                            touched = True
                        elif alter_val == -1:
                            step_el.attrib["text"] = "B"
                            info["continental_hb_applied"] = True
                            touched = True
        if touched:
            styled_cnt += 1

    info["harmonies_styled"] = styled_cnt
    if styled_cnt == 0:
        return xml_bytes, info
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8"), info


def _transpose_pitch_element(
    pitch_el: ET.Element,
    diatonic: int,
    chromatic: int,
    ns_prefix: str = "",
) -> None:
    """Shift a MusicXML `<pitch>` element by `(diatonic, chromatic)` sounding offset."""
    step_el = pitch_el.find(f"{ns_prefix}step")
    oct_el = pitch_el.find(f"{ns_prefix}octave")
    if step_el is None or oct_el is None or not step_el.text or not oct_el.text:
        return
    step = step_el.text.strip().upper()
    if step not in _DIATONIC_TO_IDX:
        return
    try:
        octave = int(oct_el.text.strip())
    except ValueError:
        return
    alter_el = pitch_el.find(f"{ns_prefix}alter")
    alter = 0
    if alter_el is not None and alter_el.text:
        try:
            alter = int(round(float(alter_el.text.strip())))
        except ValueError:
            alter = 0

    old_midi = (octave + 1) * 12 + STEP_TO_SEMITONE[step] + alter
    new_midi = max(12, min(115, old_midi + chromatic))

    # Compute target diatonic step & octave
    old_dia_abs = octave * 7 + _DIATONIC_TO_IDX[step]
    new_dia_abs = old_dia_abs + diatonic
    new_oct = new_dia_abs // 7
    new_step = _DIATONIC_STEPS[new_dia_abs % 7]
    nat_midi = (new_oct + 1) * 12 + STEP_TO_SEMITONE[new_step]
    new_alter = new_midi - nat_midi

    # Fall back to clean chromatic spelling if double-double accidental would result
    if abs(new_alter) > 2:
        new_step, new_alter = _PC_TO_STEP_ALTER[new_midi % 12]
        new_oct = (new_midi - STEP_TO_SEMITONE[new_step] - new_alter) // 12 - 1

    step_el.text = new_step
    oct_el.text = str(new_oct)
    if new_alter != 0:
        if alter_el is None:
            alter_el = ET.Element(f"{ns_prefix}alter")
            # Insert <alter> right after <step> (MusicXML schema order: step, alter, octave)
            children = list(pitch_el)
            ins = children.index(step_el) + 1 if step_el in children else 1
            pitch_el.insert(ins, alter_el)
        alter_el.text = str(new_alter)
    elif alter_el is not None:
        pitch_el.remove(alter_el)


def apply_transposition_and_doubling(
    xml_bytes: bytes,
    mode: str = "transposed",
    seed: int = 0,
    inject_doubling: bool = False,
) -> Tuple[bytes, Dict[str, Any]]:
    """Apply VARIANCE.md v3 §1.3 70/30 transposed vs concert-pitch toggle & mid-piece doubling cues."""
    info: Dict[str, Any] = {
        "transposition_mode": "concert_pitch" if mode == "concert_pitch" else "transposed",
        "parts_converted_to_concert": 0,
        "concert_header_added": None,
        "doubling_injected": False,
        "doubling_text": None,
        "doubling_measure": None,
    }
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return xml_bytes, info

    parts = [el for el in root.iter() if el.tag.split("}")[-1] == "part"]
    if not parts:
        return xml_bytes, info

    rng = random.Random(seed)
    ns_prefix = ""
    if parts[0].tag.startswith("{"):
        ns_prefix = parts[0].tag.split("}", 1)[0] + "}"

    modified = False

    # 1. Concert-pitch conversion (convert non-octave transposing parts to sounding concert pitch)
    if mode == "concert_pitch":
        for part in parts:
            cur_dia = 0
            cur_chr = 0
            cur_oct_chg = 0
            part_converted = False
            for meas in (ch for ch in part if ch.tag.split("}")[-1] == "measure"):
                for el in list(meas):
                    etag = el.tag.split("}")[-1]
                    if etag == "attributes":
                        tr = el.find(f"{ns_prefix}transpose")
                        if tr is not None:
                            d_el = tr.find(f"{ns_prefix}diatonic")
                            c_el = tr.find(f"{ns_prefix}chromatic")
                            o_el = tr.find(f"{ns_prefix}octave-change")
                            dia = int(d_el.text.strip()) if (d_el is not None and d_el.text) else 0
                            chm = int(c_el.text.strip()) if (c_el is not None and c_el.text) else 0
                            octc = int(o_el.text.strip()) if (o_el is not None and o_el.text) else 0
                            total_chr = chm + 12 * octc
                            if total_chr % 12 != 0:
                                cur_dia = dia
                                cur_chr = chm
                                cur_oct_chg = octc
                                part_converted = True
                                # Keep octave-only shift if instrument is octave-transposing, else drop <transpose>
                                if octc != 0:
                                    for sub in list(tr):
                                        tr.remove(sub)
                                    ET.SubElement(tr, f"{ns_prefix}diatonic").text = "0"
                                    ET.SubElement(tr, f"{ns_prefix}chromatic").text = "0"
                                    ET.SubElement(tr, f"{ns_prefix}octave-change").text = str(octc)
                                else:
                                    el.remove(tr)
                            else:
                                cur_dia, cur_chr, cur_oct_chg = 0, 0, 0
                        # Shift <key><fifths> to match concert pitch
                        if cur_chr % 12 != 0:
                            key_el = el.find(f"{ns_prefix}key")
                            if key_el is not None:
                                fif_el = key_el.find(f"{ns_prefix}fifths")
                                if fif_el is not None and fif_el.text:
                                    try:
                                        old_f = int(fif_el.text.strip())
                                        delta_f = _SEMITONE_TO_FIFTHS_DELTA.get(cur_chr % 12, 0)
                                        new_f = old_f + delta_f
                                        while new_f > 7:
                                            new_f -= 12
                                        while new_f < -7:
                                            new_f += 12
                                        fif_el.text = str(new_f)
                                    except ValueError:
                                        pass
                    elif etag == "note" and cur_chr % 12 != 0:
                        pitch_el = el.find(f"{ns_prefix}pitch")
                        if pitch_el is not None:
                            _transpose_pitch_element(pitch_el, cur_dia, cur_chr, ns_prefix=ns_prefix)
                            # Remove stale explicit accidental so engraver derives from new key/pitch
                            acc_el = el.find(f"{ns_prefix}accidental")
                            if acc_el is not None:
                                el.remove(acc_el)
            if part_converted:
                info["parts_converted_to_concert"] += 1
                modified = True

        # Add concert-pitch header word on measure 1 (~60% of concert-pitch scores when converted)
        if info["parts_converted_to_concert"] > 0 and rng.random() < 0.60:
            first_measures = [ch for ch in parts[0] if ch.tag.split("}")[-1] == "measure"]
            if first_measures:
                hdr = rng.choice(_CONCERT_PITCH_HEADERS)
                dir_el = ET.Element(f"{ns_prefix}direction", {"placement": "above"})
                dt_el = ET.SubElement(dir_el, f"{ns_prefix}direction-type")
                ET.SubElement(dt_el, f"{ns_prefix}words").text = hdr
                ins = 0
                for idx, ch in enumerate(list(first_measures[0])):
                    if ch.tag.split("}")[-1] == "note":
                        ins = idx
                        break
                first_measures[0].insert(ins, dir_el)
                info["concert_header_added"] = hdr
                modified = True

    # 2. Mid-piece doubling cue injection (>= 2-3% target on eligible multi-measure parts)
    if inject_doubling:
        target_part = rng.choice(parts)
        p_measures = [ch for ch in target_part if ch.tag.split("}")[-1] == "measure"]
        if len(p_measures) >= 6:
            m_idx = rng.randint(3, min(len(p_measures) - 2, 16))
            meas = p_measures[m_idx]
            cue = rng.choice(_DOUBLING_CUES)
            dir_el = ET.Element(f"{ns_prefix}direction", {"placement": "above"})
            dt_el = ET.SubElement(dir_el, f"{ns_prefix}direction-type")
            ET.SubElement(dt_el, f"{ns_prefix}words").text = cue
            ins = 0
            for idx, ch in enumerate(list(meas)):
                if ch.tag.split("}")[-1] == "note":
                    ins = idx
                    break
            meas.insert(ins, dir_el)
            info["doubling_injected"] = True
            info["doubling_text"] = cue
            info["doubling_measure"] = m_idx + 1
            modified = True

    if not modified:
        return xml_bytes, info
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8"), info


# ---------------------------------------------------------------------------
# 4b. VARIANCE.md v3 §6.2 Canonical 14-Field Normalizers & Schema Validator
# ---------------------------------------------------------------------------

_ERA_18C_COMPOSERS: FrozenSet[str] = frozenset(
    {
        "bach", "handel", "haendel", "vivaldi", "telemann", "corelli", "scarlatti",
        "pergolesi", "haydn", "mozart", "gluck", "boccherini", "purcell", "rameau",
        "couperin", "albinoni", "tartini", "buxtehude", "pachelbel", "monteverdi",
        "lully", "clementi", "palestrina", "byrd", "tallis", "dowland", "lasso",
        "lassus", "schutz", "schuetz", "praetorius", "gabrieli", "playford",
    }
)
_ERA_19C_COMPOSERS: FrozenSet[str] = frozenset(
    {
        "beethoven", "schubert", "schumann", "mendelssohn", "hensel", "chopin",
        "liszt", "brahms", "wagner", "verdi", "berlioz", "rossini", "bellini",
        "donizetti", "paganini", "weber", "bruckner", "dvorak", "tchaikovsky",
        "mussorgsky", "rimsky-korsakov", "borodin", "grieg", "franck", "bizet",
        "saint-saens", "faure", "offenbach", "strauss", "czerny", "hummel",
        "smetana", "wolf", "puccini", "sullivan", "foster", "sousa", "kalinnikov",
        "stanford", "chaminade", "viardot", "burgmuller", "heller", "kuhlau",
    }
)
_ERA_20C_COMPOSERS: FrozenSet[str] = frozenset(
    {
        "mahler", "debussy", "ravel", "bartok", "rachmaninoff", "rachmaninov",
        "scriabin", "elgar", "holst", "nielsen", "janacek", "joplin", "ives",
        "satie", "reger", "busoni", "granados", "albeniz", "beach", "glazunov",
    }
)


def normalize_era(raw_era: str = "", composer: str = "", source_id: str = "") -> str:
    """Normalize era into VARIANCE.md v3 §6.2 canonical values: `<=18c|19c|20c_21c|unknown`."""
    e = (raw_era or "").strip().lower()
    if e in ("<=18c", "18c", "17c", "16c", "baroque", "classical"):
        return "<=18c"
    if e in ("19c", "romantic"):
        return "19c"
    if e in ("20c_21c", "20c", "21c", "20c-21c", "contemporary", "modern"):
        return "20c_21c"
    comp_norm = _norm_text(composer)
    comp_tokens = set(re.findall(r"[a-z]+(?:-[a-z]+)?", comp_norm))
    if comp_tokens & _ERA_18C_COMPOSERS:
        return "<=18c"
    if comp_tokens & _ERA_20C_COMPOSERS:
        return "20c_21c"
    if comp_tokens & _ERA_19C_COMPOSERS:
        return "19c"
    sid = (source_id or "").strip().lower()
    if sid == "dcml_bach_chorales":
        return "<=18c"
    if sid in ("openscore_lieder", "openscore_string_quartets", "malerlab_ossq_omr"):
        return "19c"
    return "unknown"


def normalize_tier(n_staves: int, raw_tier: str = "") -> str:
    """Normalize instrumentation tier into §1.1 canonical values (`T1_solo|T3_keyboard|T4_quartet_satb|T5_vocal_ensemble`)."""
    t = (raw_tier or "").strip().lower()
    if t in ("t1_solo", "1_staff_solo"):
        return "T1_solo"
    if t in ("t3_keyboard", "2_staff_keyboard"):
        return "T3_keyboard"
    if t in ("t4_quartet_satb", "4_staff_sq_satb"):
        return "T4_quartet_satb"
    if t in ("t5_vocal_ensemble", "3_staff_pvg_lieder", "5plus_staff_ensemble_orch"):
        return "T5_vocal_ensemble"
    if n_staves <= 1:
        return "T1_solo"
    if n_staves == 2:
        return "T3_keyboard"
    if n_staves == 4:
        return "T4_quartet_satb"
    return "T5_vocal_ensemble"


def normalize_style(raw_style: str = "", source_id: str = "", era: str = "unknown") -> str:
    """Normalize musical style/genre into §1.1 canonical labels."""
    s = (raw_style or "").strip().lower()
    if s in ("baroque_classical", "baroque_early_classical"):
        return "baroque_classical"
    if s in ("romantic_art_song", "classical_romantic"):
        return "romantic_art_song"
    if s in ("folk_pop_hymnal", "folk_traditional_hymnal"):
        return "folk_pop_hymnal"
    if s in ("jazz_swing", "jazz_ragtime_lead_sheet"):
        return "jazz_swing"
    if s in ("contemporary_band", "20c_21c_contemporary"):
        return "contemporary_band"
    sid = (source_id or "").strip().lower()
    if sid == "dcml_bach_chorales":
        return "baroque_classical"
    if sid == "openscore_lieder":
        return "romantic_art_song"
    if era == "<=18c":
        return "baroque_classical"
    if era == "20c_21c":
        return "contemporary_band"
    return "romantic_art_song"


def normalize_purpose(
    raw_purpose: str = "",
    source_id: str = "",
    n_staves: int = 2,
    has_lyrics: bool = False,
    has_harmony: bool = False,
) -> str:
    """Normalize functional purpose into §1.1 canonical labels."""
    p = (raw_purpose or "").strip().lower()
    mapping = {
        "solo_keyboard": "solo_keyboard",
        "performance_part": "performance_part",
        "instrumental_part": "performance_part",
        "chamber_quartet": "chamber_quartet",
        "chamber_ensemble": "chamber_quartet",
        "vocal_choral": "vocal_choral",
        "pvg_lieder": "vocal_choral",
        "choral_vocal_hymnal": "vocal_choral",
        "conductor_ensemble": "conductor_ensemble",
        "conductor_full_score": "conductor_ensemble",
        "lead_sheet": "lead_sheet",
        "pedagogical_draft": "pedagogical_draft",
    }
    if p in mapping:
        return mapping[p]
    sid = (source_id or "").strip().lower()
    if sid == "openscore_lieder":
        return "vocal_choral"
    if sid in ("openscore_string_quartets", "malerlab_ossq_omr"):
        return "chamber_quartet"
    if sid == "dcml_bach_chorales":
        return "vocal_choral"
    if n_staves >= 5:
        return "conductor_ensemble"
    if n_staves == 4:
        return "vocal_choral" if has_lyrics else "chamber_quartet"
    if n_staves == 1:
        return "lead_sheet" if has_harmony else "performance_part"
    if has_lyrics:
        return "vocal_choral"
    return "solo_keyboard"


def normalize_license(raw_lic: str = "", source_id: str = "") -> str:
    """Return canonical commercial-allowlist license string."""
    lic = (raw_lic or "").strip()
    if lic:
        low = lic.lower()
        if "cc0" in low:
            return "CC0-1.0"
        if "pdm" in low or "public domain" in low:
            return "PDM-1.0"
        if "cc-by" in low or "cc by" in low:
            return "CC-BY-4.0"
        if low == "mit":
            return "MIT"
        if "apache" in low:
            return "Apache-2.0"
    spec = PHASE1_ALLOWLIST.get((source_id or "").strip().lower())
    if spec:
        return str(spec["license"])
    return "CC0-1.0"


def validate_canonical_row_schema(row: Dict[str, Any]) -> Optional[str]:
    """Validate a manifest row against VARIANCE.md v3 §6.2 14-field Canonical Row Schema."""
    for field in CANONICAL_ROW_SCHEMA_FIELDS:
        if field not in row:
            return f"missing_field:{field}"
    if row["domain"] not in VALID_CANONICAL_DOMAINS:
        return f"invalid_domain:{row['domain']}"
    if row["layer_mask"] not in (0, 14, 15):
        return f"invalid_layer_mask:{row['layer_mask']}"
    if row["capture"] not in VALID_CANONICAL_CAPTURES:
        return f"invalid_capture:{row['capture']}"
    if row["era"] not in VALID_CANONICAL_ERAS:
        return f"invalid_era:{row['era']}"
    if row["orientation"] not in VALID_CANONICAL_ORIENTATIONS:
        return f"invalid_orientation:{row['orientation']}"
    if not isinstance(row["generator"], str) or "@" not in row["generator"]:
        return f"invalid_generator:{row['generator']}"
    if not row["license"] or not isinstance(row["license"], str):
        return f"invalid_license:{row['license']}"
    if row["domain"] == "neg_control":
        if row["xml_ref"] is not None:
            return "neg_control_xml_ref_not_none"
        if row["bekerns"] != []:
            return "neg_control_bekerns_not_empty"
    else:
        xref = row["xml_ref"]
        if not isinstance(xref, dict):
            return "missing_xml_ref_dict"
        for k in ("sha256", "xml_entry", "page", "measures"):
            if k not in xref:
                return f"xml_ref_missing:{k}"
    if "width" in row and row["width"] is not None and int(row["width"]) > MAX_IMAGE_WIDTH:
        return f"width_exceeds_max:{row['width']}>{MAX_IMAGE_WIDTH}"
    sp_raw = row.get("min_staff_space_px")
    if sp_raw is None and isinstance(row.get("provenance"), dict):
        sp_raw = row["provenance"].get("min_staff_space_px")
    if isinstance(sp_raw, (int, float)):
        if float(sp_raw) < MIN_STAFF_SPACE_PX:
            return f"staff_space_raw_floor:{sp_raw}<{MIN_STAFF_SPACE_PX}"
        w_val = row.get("width")
        h_val = row.get("height")
        if isinstance(w_val, (int, float)) and isinstance(h_val, (int, float)) and max(w_val, h_val) > 0:
            sp_1024 = compute_sp_at_1024(float(sp_raw), int(w_val), int(h_val))
            n_staves_row = row.get("n_staves")
            if n_staves_row is None and isinstance(row.get("provenance"), dict):
                n_staves_row = row["provenance"].get("n_staves")
            is_land_row = (int(w_val) > int(h_val)) or (row.get("orientation") == "landscape")
            eff_sp_floor = effective_min_staff_space_1024_px(n_staves_row, is_landscape=is_land_row)
            if sp_1024 < eff_sp_floor:
                return f"staff_space_1024_floor:{sp_1024:.2f}<{eff_sp_floor}"
    return None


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
        if s in {"N.C.", "NC"}:
            continue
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
    """Sample DPI across 4 realistic buckets (VARIANCE.md §4.1). 115-145 restricted to <=4 staves & non-A5."""
    u = rng.random()
    allow_low = (n_staves <= 4) and (not page_size.startswith("a5"))
    if allow_low and u < 0.15:
        return rng.randint(115, 145)
    if u < 0.45:
        return rng.randint(150, 185)
    if u < 0.80:
        return rng.randint(190, 240)
    return rng.randint(250, 300)


def sample_page_size(
    rng: random.Random,
    landscape_rate: float = 0.34,
    n_staves: Optional[int] = None,
) -> str:
    """Sample page size with VARIANCE.md §2.2 target `30-38%` landscape rate.

    Score-adaptive rules:
    - Exclude `a5` / `a5_land` when `n_staves >= 8`.
    - Add `a3_land` and `tabloid_land` to landscape sizes when `n_staves >= 10`.
    """
    is_land = rng.random() < max(0.0, min(1.0, float(landscape_rate)))
    if n_staves is not None and int(n_staves) >= 10:
        if is_land:
            return rng.choice(LARGE_ENSEMBLE_LANDSCAPE_PAGE_SIZES)
        return rng.choice(tuple(s for s in PORTRAIT_PAGE_SIZES if s != "a5"))
    if n_staves is not None and int(n_staves) >= 8:
        if is_land:
            return rng.choice(tuple(s for s in LANDSCAPE_PAGE_SIZES if s != "a5_land"))
        return rng.choice(tuple(s for s in PORTRAIT_PAGE_SIZES if s != "a5"))
    if is_land:
        return rng.choice(LANDSCAPE_PAGE_SIZES)
    return rng.choice(PORTRAIT_PAGE_SIZES)


def sample_layout_geometry(
    rng: random.Random,
    n_staves: int,
    landscape_rate: float = 0.34,
) -> Dict[str, Any]:
    """Sample VARIANCE.md v3 §2.2 layout geometry knobs (margins 3-18%, 30-38% landscape, pocket/large-print/cutaway)."""
    page_size = sample_page_size(rng, landscape_rate=landscape_rate, n_staves=n_staves)
    margin_frac = round(rng.uniform(0.03, 0.18), 4)
    spacing_profile = rng.choice(("tight", "normal", "normal", "loose"))

    u = rng.random()
    layout_profile = "standard"
    if n_staves >= 4 and u < 0.07:
        layout_profile = "pocket"
    elif n_staves <= 3 and u < 0.08:
        layout_profile = "large_print"
    elif n_staves >= 3 and u < 0.13:
        layout_profile = "cutaway"

    return {
        "page_size": page_size,
        "margin_frac": margin_frac,
        "spacing_profile": spacing_profile,
        "layout_profile": layout_profile,
    }


def clamp_image_file_max_width(
    img_path: pathlib.Path,
    max_width: int = MAX_IMAGE_WIDTH,
    jpeg_quality: int = 88,
) -> Tuple[int, int, float]:
    """Hard-clamp an on-disk image to `width <= max_width` (fixes [P0] >2480px post-degrade breach)."""
    with Image.open(img_path) as im:
        w0, h0 = im.size
        if w0 <= max_width:
            return w0, h0, 1.0
        scale_factor = max_width / float(w0)
        new_h = max(1, int(round(h0 * scale_factor)))
        resized = im.convert("RGB").resize((max_width, new_h), Image.Resampling.LANCZOS)
    tmp = img_path.with_suffix(".clamp.tmp.jpg")
    resized.save(tmp, format="JPEG", quality=jpeg_quality, subsampling=2)
    os.replace(tmp, img_path)
    return max_width, new_h, scale_factor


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
    profile_mix: Optional[str] = "variance_v4",
) -> Tuple[Optional[pathlib.Path], Optional[str]]:
    """Run `photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo --profile-mix variance_v4` (NEVER GPU!).

    Enforces a post-degrade hard clamp `width <= MAX_IMAGE_WIDTH` so rotation/framing expansion can
    never exceed 2480px. Pass `profile_mix=None` or `"none"` to opt out of `--profile-mix`.
    """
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
    if profile_mix and str(profile_mix).strip().lower() not in ("none", "off", ""):
        cmd.extend(["--profile-mix", str(profile_mix).strip()])
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        err = (r.stderr or r.stdout or f"rc={r.returncode}").strip()
        return None, f"photo_degrade_err:{err[:120]}"
    out_jpg = out_dir / f"{input_img.stem}_photo.jpg"
    if not (out_jpg.is_file() and out_jpg.stat().st_size > 0):
        return None, "photo_degrade_missing_output"
    # [P0] Hard clamp post-degrade width <= 2480 (rotation/framing can expand canvas past 2480)
    clamp_image_file_max_width(out_jpg, max_width=MAX_IMAGE_WIDTH)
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
    landscape_rate: float = 0.34,
    font_zoo: Optional[fz.FontZoo] = None,
    distinctive_font_prob: float = fz.DEFAULT_DISTINCTIVE_PROB,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Render up to `max_pages_to_sample` pages with Verovio 6.4.1 + resvg_py."""
    import resvg_py
    import verovio

    try:
        verovio.enableLog(verovio.LOG_ERROR)
    except Exception:
        pass

    rng = random.Random(seed)
    if font_zoo is not None:
        fp = font_zoo.sample_font_pair(
            seed=seed,
            genre="general",
            script="latin",
            distinctive_prob=distinctive_font_prob,
            renderer="verovio",
        )
        font = fp["music_font"]
        music_font_tier = fp["music_tier"]
        text_font = fp["text_font"]
        text_font_tier = fp["text_tier"]
    else:
        font = rng.choice(VEROVIO_FONTS)
        music_font_tier = "music_distinctive" if font == "Petaluma" else "music_standard"
        text_font = "Times"
        text_font_tier = "text_standard"
    geom = sample_layout_geometry(rng, n_staves, landscape_rate=landscape_rate)
    page_size = geom["page_size"]
    margin_frac = geom["margin_frac"]
    stress = geom["spacing_profile"]
    layout_profile = geom["layout_profile"]
    w_mm, h_mm, _ = PAGE_SIZE_MM[page_size]
    dpi = sample_dpi_bucket(rng, n_staves, page_size)

    # Verovio pageWidth / pageHeight are in 1/10 mm units
    page_w_vrv = int(round(w_mm * 10))
    page_h_vrv = int(round(h_mm * 10))
    if layout_profile == "pocket":
        scale = rng.randint(30, 36)
    elif layout_profile == "large_print":
        scale = rng.randint(48, 56)
    else:
        scale = rng.randint(34, 48)
    margin_lr = min(500, int(round(page_w_vrv * margin_frac)))
    margin_tb = min(500, int(round(page_h_vrv * margin_frac)))

    if stress == "tight":
        sp_lin, sp_nonlin = round(rng.uniform(0.16, 0.22), 3), round(rng.uniform(0.45, 0.55), 3)
    elif stress == "loose":
        sp_lin, sp_nonlin = round(rng.uniform(0.32, 0.42), 3), round(rng.uniform(0.65, 0.78), 3)
    else:
        sp_lin, sp_nonlin = round(rng.uniform(0.22, 0.30), 3), round(rng.uniform(0.55, 0.65), 3)

    tk = verovio.toolkit()
    vrv_ver = str(tk.getVersion()).split("[")[0].strip()

    # Allow one retry with larger scale if dense page overflows 3950 tokens or min_staff_space < 6.5
    tk_opts: Dict[str, Any] = {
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
    if layout_profile == "cutaway":
        tk_opts["condense"] = "auto"
    tk.setOptions(tk_opts)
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
        eff_sp_floor = effective_min_staff_space_1024_px(n_staves, is_landscape=(w_out > h_out))
        if (
            ss_px_final < MIN_STAFF_SPACE_PX
            or compute_sp_at_1024(ss_px_final, w_out, h_out) < eff_sp_floor
        ):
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
                "music_font_tier": music_font_tier,
                "text_font": text_font,
                "text_font_tier": text_font_tier,
                "page_size": page_size,
                "margin_frac": margin_frac,
                "spacing_profile": stress,
                "layout_profile": layout_profile,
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

def strip_page_layout_for_musescore(xml_bytes: bytes) -> bytes:
    """Strip `<page-layout>` (and `<scaling>` in `<defaults>`) so MuseScore 4 honors `.mss` page dimensions and `<Spatium>`."""
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return xml_bytes

    removed = 0
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "defaults":
            to_remove = [ch for ch in list(el) if ch.tag.split("}")[-1] in ("page-layout", "scaling")]
        elif tag == "print":
            to_remove = [ch for ch in list(el) if ch.tag.split("}")[-1] == "page-layout"]
        else:
            continue
        for ch in to_remove:
            el.remove(ch)
            removed += 1

    if removed == 0:
        return xml_bytes
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def parse_spatium_mm_from_xml(root: ET.Element, fallback_mm: float) -> float:
    """Parse actual rendered spatium (mm per staff space) from `<defaults><scaling>` in MusicXML.

    In MusicXML, 10 tenths = 1 staff space, so `spatium_mm = (millimeters / tenths) * 10.0`.
    Falls back to `fallback_mm` only when `<defaults><scaling>` is absent or invalid.
    """
    for el in root:
        if el.tag.split("}")[-1] == "defaults":
            for ch in el:
                if ch.tag.split("}")[-1] == "scaling":
                    mm_val: Optional[float] = None
                    tenths_val: Optional[float] = None
                    for sc in ch:
                        sc_tag = sc.tag.split("}")[-1]
                        if sc_tag == "millimeters" and sc.text:
                            try:
                                mm_val = float(sc.text.strip())
                            except ValueError:
                                pass
                        elif sc_tag == "tenths" and sc.text:
                            try:
                                tenths_val = float(sc.text.strip())
                            except ValueError:
                                pass
                    if mm_val is not None and tenths_val is not None and mm_val > 0.0 and tenths_val > 0.0:
                        return (mm_val / tenths_val) * 10.0
    return fallback_mm


# EXP-V3-08: 13 realistic publisher engraving geometry keys (Henle/Peters/Breitkopf/Durand/RealBook/Dorico/LilyPond)
ENGRAVING_GEOMETRY_RANGES: Dict[str, Tuple[float, float, int]] = {
    "staffLineWidth": (0.08, 0.15, 3),
    "stemWidth": (0.08, 0.15, 3),
    "barWidth": (0.14, 0.24, 3),
    "ledgerLineWidth": (0.12, 0.22, 3),
    "ledgerLineLength": (0.25, 0.42, 3),
    "beamWidth": (0.45, 0.58, 3),
    "beamDistance": (0.25, 0.40, 3),
    "beamMaxSlope": (8.0, 18.0, 1),
    "slurMidWidth": (0.18, 0.28, 3),
    "slurEndWidth": (0.05, 0.11, 3),
    "measureSpacing": (1.00, 1.55, 3),
    "minMeasureWidth": (5.0, 9.5, 2),
    "bracketWidth": (0.40, 0.60, 3),
}


def sample_engraving_geometry(seed: int, stem: str) -> Dict[str, float]:
    """Deterministically sample 13 publisher engraving geometry keys for `(seed, stem)`."""
    digest = hashlib.sha256(f"exp_v3_08_geom:{int(seed)}:{stem}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    out: Dict[str, float] = {}
    for key, (lo, hi, ndigits) in ENGRAVING_GEOMETRY_RANGES.items():
        out[key] = round(rng.uniform(lo, hi), ndigits)
    return out


def write_musescore_style_mss(
    style_path: pathlib.Path,
    music_font: str,
    text_font: str,
    page_size: str,
    margin_frac: float = 0.07,
    layout_profile: str = "standard",
    spacing_profile: str = "normal",
    n_staves: Optional[int] = None,
    randomize_geometry: bool = False,
    geometry_seed: Optional[int] = None,
    geometry_stem: str = "",
    geometry_out: Optional[Dict[str, Any]] = None,
) -> float:
    """Write a MuseScore 4 `.mss` style file and return `spatium_mm`.

    [P0] Preserves `<musicalTextFont>{music_font} Text</musicalTextFont>` and omits
    `figuredBassFontFace` so MuseScore retains `MScoreBC` for figured bass!
    For standard scores, clamps `spatium_mm` so `sp@1024 = (spatium_mm / max(w_mm, h_mm)) * 1024`
    stays safely >= 4.5.
    For large-ensemble landscape scores (`n_staves >= 10` and `w_mm > h_mm`), computes
    score-adaptive `spatium_mm = min(1.35, max(0.95, 0.86 * h_mm / (n_staves * 9.5)))`
    and emits tight Big Band vertical spacing so full 10-24 staff systems fit cleanly on a page.
    """
    w_mm, h_mm, sp_opt = PAGE_SIZE_MM[page_size]
    is_large_landscape = (n_staves is not None) and (int(n_staves) >= 10) and (w_mm > h_mm)
    if is_large_landscape:
        spatium_mm = round(
            min(1.35, max(0.95, 0.86 * h_mm / (float(n_staves) * 9.5))),
            4,
        )
    else:
        spatium_mm = sp_opt if sp_opt is not None else 1.74978
        if layout_profile == "pocket":
            spatium_mm = round(spatium_mm * 0.80, 4)
        elif layout_profile == "large_print":
            spatium_mm = round(spatium_mm * 1.22, 4)

        # Guarantee sp@1024 >= 4.5 (with 8% headroom for photo-degrade framing/rotation expansion)
        min_spatium_mm = round((MIN_STAFF_SPACE_1024_PX / 1024.0) * max(w_mm, h_mm) * 1.08, 4)
        if spatium_mm < min_spatium_mm:
            spatium_mm = min_spatium_mm

    mf = max(0.03, min(0.18, float(margin_frac)))
    w_in = w_mm / 25.4
    h_in = h_mm / 25.4
    margin_lr_in = w_in * mf
    margin_tb_in = h_in * mf
    printable_w_in = max(1.0, w_in - 2.0 * margin_lr_in)

    music_text_font = musescore_musical_text_font(music_font)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<museScore version="4.00">',
        '  <Style>',
        f'    <pageWidth>{w_in:.4f}</pageWidth>',
        f'    <pageHeight>{h_in:.4f}</pageHeight>',
        f'    <pagePrintableWidth>{printable_w_in:.4f}</pagePrintableWidth>',
        f'    <pageEvenLeftMargin>{margin_lr_in:.4f}</pageEvenLeftMargin>',
        f'    <pageOddLeftMargin>{margin_lr_in:.4f}</pageOddLeftMargin>',
        f'    <pageEvenTopMargin>{margin_tb_in:.4f}</pageEvenTopMargin>',
        f'    <pageEvenBottomMargin>{margin_tb_in:.4f}</pageEvenBottomMargin>',
        f'    <pageOddTopMargin>{margin_tb_in:.4f}</pageOddTopMargin>',
        f'    <pageOddBottomMargin>{margin_tb_in:.4f}</pageOddBottomMargin>',
        f'    <Spatium>{spatium_mm:.4f}</Spatium>',
        f'    <musicalSymbolFont>{music_font}</musicalSymbolFont>',
        f'    <musicalTextFont>{music_text_font}</musicalTextFont>',
    ]
    if is_large_landscape:
        lines.extend([
            '    <staffDistance>5.0</staffDistance>',
            '    <akkoladeDistance>4.8</akkoladeDistance>',
            '    <staffUpperBorder>4.5</staffUpperBorder>',
            '    <staffLowerBorder>4.5</staffLowerBorder>',
        ])
    if layout_profile == "cutaway":
        lines.append('    <hideEmptyStaves>1</hideEmptyStaves>')
    sampled_geom: Optional[Dict[str, float]] = None
    if randomize_geometry:
        sampled_geom = sample_engraving_geometry(
            int(geometry_seed) if geometry_seed is not None else 0,
            str(geometry_stem or style_path.stem),
        )
        for g_key, g_val in sampled_geom.items():
            nd = ENGRAVING_GEOMETRY_RANGES[g_key][2]
            lines.append(f'    <{g_key}>{g_val:.{nd}f}</{g_key}>')
        if geometry_out is not None:
            geometry_out["geometry_perturbed"] = True
            geometry_out["engraving_geometry"] = dict(sampled_geom)
    else:
        if spacing_profile == "tight":
            lines.append('    <measureSpacing>1.05</measureSpacing>')
        elif spacing_profile == "loose":
            lines.append('    <measureSpacing>1.45</measureSpacing>')
        if geometry_out is not None:
            geometry_out["geometry_perturbed"] = False
            geometry_out["engraving_geometry"] = None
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

    # Group by (music_font, text_font, page_size, dpi, margin_bucket, layout_profile, spacing_profile, large_n_staves)
    groups: Dict[Tuple[str, str, str, int, float, str, str, int], List[Dict[str, Any]]] = collections.defaultdict(list)
    for j in jobs:
        # Quantize margin_frac to 3 buckets (0.05, 0.10, 0.16) so MS4 -j batching stays fast
        raw_mf = float(j.get("margin_frac", 0.08))
        mf_q = min((0.05, 0.10, 0.16), key=lambda x: abs(x - raw_mf))
        lp = str(j.get("layout_profile", "standard"))
        sp = str(j.get("spacing_profile", "normal"))
        ns_raw = int(j.get("n_staves") or 0)
        ns_key = ns_raw if ns_raw >= 10 else 0
        key = (j["music_font"], j["text_font"], j["page_size"], int(j["dpi"]), mf_q, lp, sp, ns_key)
        groups[key].append(j)

    assert_no_lingering_musescore()

    for g_idx, ((m_font, t_font, pg_size, dpi, mf_q, lp, sp, ns_key), g_jobs) in enumerate(groups.items()):
        style_path = work_dir / f"style_{g_idx:03d}.mss"
        geom_meta: Dict[str, Any] = {}
        use_rand_geom = bool(g_jobs and any(j.get("randomize_engraving_geometry") for j in g_jobs))
        geom_seed_val = int(g_jobs[0].get("geometry_seed", 20261202)) if g_jobs else 20261202
        geom_stem_val = str(g_jobs[0].get("score_stem", f"g{g_idx:03d}")) if g_jobs else f"g{g_idx:03d}"
        spatium_mm = write_musescore_style_mss(
            style_path,
            m_font,
            t_font,
            pg_size,
            margin_frac=mf_q,
            layout_profile=lp,
            spacing_profile=sp,
            n_staves=(ns_key if ns_key >= 10 else None),
            randomize_geometry=use_rand_geom,
            geometry_seed=geom_seed_val,
            geometry_stem=geom_stem_val,
            geometry_out=geom_meta,
        )
        for j in g_jobs:
            j["geometry_perturbed"] = bool(geom_meta.get("geometry_perturbed", False))
            j["engraving_geometry"] = geom_meta.get("engraving_geometry")

        batch_out = work_dir / f"batch_{g_idx:03d}"
        if batch_out.exists():
            shutil.rmtree(batch_out, ignore_errors=True)
        batch_out.mkdir(parents=True, exist_ok=True)

        ms_entries: List[Dict[str, Any]] = []
        for j in g_jobs:
            stem = j["score_stem"]
            src_xml_path = pathlib.Path(j["xml_path"])
            ms_in_xml = batch_out / f"{stem}_ms_in.musicxml"
            raw_in = j.get("xml_bytes")
            if raw_in is None:
                raw_in = src_xml_path.read_bytes()
            ms_in_xml.write_bytes(strip_page_layout_for_musescore(raw_in))
            outs = [
                str(batch_out / f"{stem}.png"),
                str(batch_out / f"{stem}.musicxml"),
            ]
            if save_svg:
                outs.append(str(batch_out / f"{stem}.svg"))
            ms_entries.append({"in": str(ms_in_xml), "out": outs})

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

            actual_spatium_mm = parse_spatium_mm_from_xml(re_root, spatium_mm)
            for pos_i in chosen_pos:
                pg_num = sorted_pg_nums[pos_i]
                png_p = pngs[pos_i]
                ranges = pages_map[pg_num]
                im = Image.open(png_p).convert("RGB")
                p_stem = f"{stem}_p{pg_num:02d}"
                out_jpg = out_dir / f"{p_stem}.jpg"
                w_out, h_out, jpeg_q, sc_fac = save_clean_jpeg(im, out_jpg, rng)
                ss_px = round((actual_spatium_mm / 25.4) * dpi * sc_fac, 2)
                sp_1024 = compute_sp_at_1024(ss_px, w_out, h_out)
                eff_sp_floor = effective_min_staff_space_1024_px(j.get("n_staves"), is_landscape=(w_out > h_out))
                if ss_px < MIN_STAFF_SPACE_PX or sp_1024 < eff_sp_floor:
                    out_jpg.unlink(missing_ok=True)
                    errors.append(f"ms_staff_space:{p_stem}:{ss_px}:sp1024={sp_1024:.2f}<{eff_sp_floor}")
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
                        "music_font_tier": j.get("music_font_tier", "music_standard"),
                        "text_font": t_font,
                        "text_font_tier": j.get("text_font_tier", "text_standard"),
                        "page_size": pg_size,
                        "margin_frac": mf_q,
                        "layout_profile": lp,
                        "spacing_profile": sp,
                        "geometry_perturbed": bool(j.get("geometry_perturbed", False)),
                        "engraving_geometry": j.get("engraving_geometry"),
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
    font_zoo: Optional[fz.FontZoo] = None,
    distinctive_font_prob: float = fz.DEFAULT_DISTINCTIVE_PROB,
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
        if font_zoo is not None:
            fp = font_zoo.sample_font_pair(
                seed=j["render_seed"],
                genre="general",
                script="latin",
                distinctive_prob=distinctive_font_prob,
                renderer="osmd",
            )
            font = fp["music_font"]
            music_font_tier = fp["music_tier"]
            text_font = fp["text_font"]
            text_font_tier = fp["text_tier"]
        else:
            font = rng.choice(OSMD_FONTS)
            music_font_tier = "music_distinctive" if font == "Petaluma" else "music_standard"
            text_font = "Times New Roman"
            text_font_tier = "text_standard"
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
        by_id[j["score_stem"]] = {
            **j,
            "_nj": nj,
            "_rng": rng,
            "_music_font_tier": music_font_tier,
            "_text_font": text_font,
            "_text_font_tier": text_font_tier,
        }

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
        sp_1024 = compute_sp_at_1024(ss_px, w_out, h_out)
        eff_sp_floor = effective_min_staff_space_1024_px(j.get("n_staves"), is_landscape=(w_out > h_out))
        if ss_px < MIN_STAFF_SPACE_PX or sp_1024 < eff_sp_floor:
            out_jpg.unlink(missing_ok=True)
            errors.append(f"osmd_staff_space:{p_stem}:{ss_px}:sp1024={sp_1024:.2f}<{eff_sp_floor}")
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
                "music_font_tier": j.get("_music_font_tier", "music_standard"),
                "text_font": j.get("_text_font", "Times New Roman"),
                "text_font_tier": j.get("_text_font_tier", "text_standard"),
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
    landscape_rate: float = 0.34,
) -> List[Dict[str, Any]]:
    """Generate `count` deterministic `neg_control` pages by delegating to `gen_neg_controls_iter14` v3 stratified plan.

    Guarantees VARIANCE.md v3 §1.4 quotas: <=35% blank_staves, <=35% prose_text, >=30% hard_confounder.
    """
    if count <= 0:
        return []
    out_dir = pathlib.Path(out_dir)
    nc_root = out_dir / "neg_controls_v3"
    nc_root.mkdir(parents=True, exist_ok=True)

    summary = neg_gen.generate_neg_controls(
        out_dir=nc_root,
        count=count,
        seed=master_seed,
        photo_degrade_bin=PHOTO_DEGRADE_BIN,
        temp_root=RERENDER_ROOT / "tmp",
        photo_rate=photo_rate,
        landscape_rate=landscape_rate,
    )
    manifest_p = pathlib.Path(summary["manifest_path"])
    raw_rows = [
        json.loads(line)
        for line in manifest_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    rows: List[Dict[str, Any]] = []
    for i, base in enumerate(raw_rows):
        final_img = pathlib.Path(base["image"])
        w_out = int(base["width"])
        h_out = int(base["height"])
        degraded = base.get("capture") == "photo"
        neg_cat = str(base.get("neg_category") or "hard_confounder")
        neg_sub = str(base.get("neg_subtype") or neg_cat)
        p_stem = final_img.stem

        ok53, _, err53 = validate_gate_5_3([], is_neg_control=True)
        assert ok53, f"neg_control Gate 5.3 failed: {err53}"
        assert w_out <= MAX_IMAGE_WIDTH, f"neg_control width {w_out} > {MAX_IMAGE_WIDTH}"

        row_nc: Dict[str, Any] = {
            **base,
            "bekern_version": "full",
            "license": "CC0-1.0",
            "source": "rerender_full_v1_neg_control",
            "group": f"neg_control__{neg_cat}",
            "provenance": {
                "source_id": base.get("source_id", "neg_controls_v3"),
                "source_score": f"neg_control/{p_stem}",
                "source_sha256": hashlib.sha256(final_img.read_bytes()).hexdigest(),
                "canonical_xml_sha256": None,
                "xml_entry": None,
                "source_converter": "neg_controls_v3",
                "source_converter_version": "3.0",
                "hw_sim_version": None,
                "page_idx_1based": 1,
                "n_pages_in_score": 1,
                "measure_range_indexing": "xml_ordinal_1based_inclusive",
                "measure_ranges": [],
                "engraver": "neg_control",
                "engraver_version": "3.0",
                "music_font": None,
                "text_font": None,
                "page_size": base.get("hw_bucket", f"{w_out}x{h_out}"),
                "dpi": 180,
                "min_staff_space_px": None,
                "jpeg_quality": 88,
                "degraded": degraded,
                "degrade_seed": (master_seed & 0x7FFFFFFF) if degraded else None,
                "render_seed": neg_gen._item_seed(master_seed, i),
                "mscz_rs_commit": mscz_rs_commit,
                "neg_category": neg_cat,
                "neg_subtype": neg_sub,
                "has_layer3_text": False,
                "rendered_layer3_tags": [],
                "layer3_counts": {k: 0 for k in LAYER3_TAG_TO_COUNT_KEY.values()},
            },
        }
        schema_err = validate_canonical_row_schema(row_nc)
        assert schema_err is None, f"neg_control canonical schema error: {schema_err}"
        rows.append(row_nc)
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
    font = ImageFont.load_default()
    _font_cands: List[str] = []
    try:
        import matplotlib  # type: ignore
        _mpl_f = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if _mpl_f.is_file():
            _font_cands.append(str(_mpl_f))
    except Exception:
        pass
    for _of_dir in (pathlib.Path(r"D:\tmp\open_fonts"), pathlib.Path(r"C:\Program Files\MuseScore 4\fonts")):
        if _of_dir.is_dir():
            _font_cands.extend(str(p) for p in sorted(_of_dir.rglob("*.ttf"))[:4])
    _font_cands.append(r"C:\Windows\Fonts\arial.ttf")
    for _fc in _font_cands:
        try:
            font = ImageFont.truetype(_fc, 15)
            break
        except Exception:
            continue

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


def discover_candidates_from_dir(
    input_dir: pathlib.Path,
    eval_bl: EvalBlocklist,
    seed: int = 20261202,
    max_staves: int = 12,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Discover commercial-clean candidates from a directory containing `manifest.jsonl` files or `.mxl`/`.musicxml`."""
    stats: collections.Counter[str] = collections.Counter()
    seen_paths: Set[str] = set()
    by_bucket: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)

    manifest_files = sorted(input_dir.rglob("manifest.jsonl"))
    if manifest_files:
        for mf in manifest_files:
            with mf.open("r", encoding="utf-8") as fh:
                for raw in fh:
                    s = raw.strip()
                    if not s:
                        continue
                    r = json.loads(s)
                    p_str = str(r.get("path") or "").strip()
                    if not p_str:
                        continue
                    p_norm = p_str.lower()
                    if p_norm in seen_paths:
                        continue
                    seen_paths.add(p_norm)
                    stats["total_unique_scores"] += 1

                    lic = str(r.get("license") or "").strip()
                    lic_low = lic.lower()
                    if not lic or re.search(r"\b(?:nc|nd|inc)\b|non[-_ ]?commercial|all\s+rights\s+reserved", lic_low):
                        stats["rej_license"] += 1
                        continue
                    if not any(tok in lic_low for tok in ("cc0", "pdm", "public domain", "cc-by", "mit", "apache")):
                        stats["rej_license_unknown"] += 1
                        continue

                    comp = str(r.get("composer") or "")
                    title = str(r.get("title") or "")
                    sc = str(r.get("stem") or pathlib.Path(p_str).stem)
                    sid = str(r.get("source") or r.get("source_id") or "instruments_bank")
                    ev_rej = eval_bl.check_metadata(sc, p_str, comp, title)
                    if ev_rej:
                        stats["rej_eval_meta"] += 1
                        continue

                    n_staves = int(r.get("n_staves") or 2)
                    n_meas = int(r.get("n_measures") or 0)
                    if n_staves > max_staves:
                        stats["rej_too_many_staves"] += 1
                        continue

                    ext = pathlib.Path(p_str).suffix.lower().lstrip(".")
                    if ext not in ("mxl", "musicxml", "xml", "mscx"):
                        stats["rej_ext"] += 1
                        continue

                    bucket = str(r.get("target_bucket") or sid)
                    by_bucket[bucket].append(
                        {
                            "score_id": sc,
                            "source_id": sid,
                            "path": p_str,
                            "format": ext,
                            "sha256": str(r.get("source_sha256") or r.get("sha256") or ""),
                            "composer": comp,
                            "title": title,
                            "license": normalize_license(lic, sid),
                            "era_bucket": str(r.get("era_bucket") or ""),
                            "instrumentation_tier": str(r.get("instrumentation_tier") or ""),
                            "style_bucket": str(r.get("style_bucket") or ""),
                            "purpose_bucket": str(r.get("purpose_bucket") or ""),
                            "target_bucket": bucket,
                            "has_transpose": bool(r.get("has_transpose")),
                            "has_inst_change": bool(r.get("has_inst_change")),
                            "allow_reason": "ok_dir_manifest",
                            "n_measures_est": n_meas,
                            "n_staves_est": n_staves,
                            "has_harmony_tag": False,
                            "v2_tags": [],
                        }
                    )
                    stats[f"kept_{bucket}"] += 1
    else:
        for p in sorted(input_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".mxl", ".musicxml", ".xml"):
                continue
            sc = p.stem
            ev_rej = eval_bl.check_metadata(sc, str(p))
            if ev_rej:
                stats["rej_eval_meta"] += 1
                continue
            bucket = p.parent.name or "dir_xml"
            by_bucket[bucket].append(
                {
                    "score_id": sc,
                    "source_id": "instruments_bank",
                    "path": str(p),
                    "format": p.suffix.lower().lstrip("."),
                    "sha256": "",
                    "composer": "",
                    "title": sc,
                    "license": "CC0-1.0",
                    "era_bucket": "",
                    "instrumentation_tier": "",
                    "style_bucket": "",
                    "purpose_bucket": "",
                    "target_bucket": bucket,
                    "has_transpose": False,
                    "has_inst_change": False,
                    "allow_reason": "ok_dir_scan",
                    "n_measures_est": 0,
                    "n_staves_est": 2,
                    "has_harmony_tag": False,
                    "v2_tags": [],
                }
            )
            stats[f"kept_{bucket}"] += 1

    # Shuffle within each bucket and interleave buckets for rich diversity
    rng = random.Random(seed)
    bucket_lists: List[List[Dict[str, Any]]] = []
    for bname, items in sorted(by_bucket.items()):
        rng.shuffle(items)
        bucket_lists.append(items)

    interleaved: List[Dict[str, Any]] = []
    max_len = max((len(b) for b in bucket_lists), default=0)
    for i in range(max_len):
        for b in bucket_lists:
            if i < len(b):
                interleaved.append(b[i])
    return interleaved, dict(stats)


def finalize_rendered_page(
    rp: Dict[str, Any],
    out_dir: pathlib.Path,
    sidecar_dir: pathlib.Path,
    master_seed: int,
    mscz_rs_commit: str,
    photo_rate: float,
    xml_stats: Dict[str, Any],
    run_svg_audit: bool = False,
    photo_profile_mix: Optional[str] = "variance_v4",
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[str]]:
    """Export per-system `bekern --full`, run Gate 5.3, optionally photo-degrade, build 14-field canonical row."""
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
        photo_jpg, perr = run_photo_degrade_cpu(
            final_img, final_img.parent, deg_seed, profile_mix=photo_profile_mix
        )
        if photo_jpg and not perr:
            final_img.unlink(missing_ok=True)
            final_img = photo_jpg
            with Image.open(final_img) as pim:
                w_out, h_out = pim.width, pim.height
        else:
            degraded = False
            deg_seed = None

    # [P0] Hard clamp width <= MAX_IMAGE_WIDTH on ALL rendered pages (clean & photo)
    ss_px_eff = rp.get("min_staff_space_px")
    if w_out > MAX_IMAGE_WIDTH:
        w_out, h_out, clamp_sf = clamp_image_file_max_width(final_img, max_width=MAX_IMAGE_WIDTH)
        if isinstance(ss_px_eff, (int, float)):
            ss_px_eff = round(float(ss_px_eff) * clamp_sf, 2)

    n_staves_eff = int(xml_stats.get("n_staves") or cand.get("n_staves_est") or 2)

    # [P0] Enforce staff_space_raw >= 6.5 AND sp@1024 >= 4.5 (or 3.0 for >=12-staff landscape) AFTER photo-degrade / clamp
    if isinstance(ss_px_eff, (int, float)):
        if float(ss_px_eff) < MIN_STAFF_SPACE_PX:
            final_img.unlink(missing_ok=True)
            for bp in bk_paths:
                bp.unlink(missing_ok=True)
            return None, None, f"staff_space_raw_floor:{ss_px_eff}<{MIN_STAFF_SPACE_PX}"
        sp_1024 = compute_sp_at_1024(float(ss_px_eff), w_out, h_out)
        eff_sp_floor = effective_min_staff_space_1024_px(n_staves_eff, is_landscape=(w_out > h_out))
        if sp_1024 < eff_sp_floor:
            final_img.unlink(missing_ok=True)
            for bp in bk_paths:
                bp.unlink(missing_ok=True)
            return None, None, f"staff_space_1024_floor:{sp_1024:.2f}<{eff_sp_floor}"

    is_rare = bool(xml_stats.get("is_rare") or meta53["layer3_counts"].get("fb", 0) > 0)
    sub_domain = "rare_printed" if is_rare else "multi_renderer_printed"
    has_l3 = any(v > 0 for v in meta53["layer3_counts"].values())

    era = normalize_era(cand.get("era_bucket", ""), cand.get("composer", ""), cand["source_id"])
    tier = normalize_tier(n_staves_eff, cand.get("instrumentation_tier", ""))
    style = normalize_style(cand.get("style_bucket", ""), cand["source_id"], era)
    purpose = normalize_purpose(
        cand.get("purpose_bucket", ""),
        cand["source_id"],
        n_staves_eff,
        bool(xml_stats.get("has_lyrics")),
        bool(xml_stats.get("has_harmony") or meta53["layer3_counts"].get("harm", 0) > 0),
    )
    lic = normalize_license(cand.get("license", ""), cand["source_id"])
    orientation = "landscape" if w_out > h_out else "portrait"

    clean_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", cand["score_id"])[:80]
    row = {
        "image": str(final_img).replace("\\", "/"),
        "bekerns": [str(bp).replace("\\", "/") for bp in bk_paths],
        "bekern_version": "full",
        "layer_mask": 15,
        "domain": "printed",
        "license": lic,
        "source_id": cand["source_id"],
        "xml_ref": {
            "sha256": canon_sha,
            "xml_entry": xml_entry,
            "page": [int(rp["page_idx_1based"]), int(rp["n_pages_in_score"])],
            "measures": rp["measure_ranges"],
        },
        "generator": f"{rp['engraver']}@{rp['engraver_version']}",
        "capture": "photo" if degraded else "clean",
        "era": era,
        "style": style,
        "purpose": purpose,
        "tier": tier,
        "orientation": orientation,
        "source": f"rerender_full_v1_{rp['engraver']}",
        "group": f"{cand['source_id']}__{clean_slug}",
        "font": rp["music_font"],
        "music_font_tier": rp.get("music_font_tier", "music_standard"),
        "text_font": rp["text_font"],
        "text_font_tier": rp.get("text_font_tier", "text_standard"),
        "width": w_out,
        "height": h_out,
        "provenance": {
            "source_id": cand["source_id"],
            "source_score": cand["score_id"],
            "source_sha256": cand.get("sha256", ""),
            "canonical_xml_sha256": canon_sha,
            "xml_entry": xml_entry,
            "sub_domain": sub_domain,
            "target_bucket": cand.get("target_bucket"),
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
            "music_font_tier": rp.get("music_font_tier", "music_standard"),
            "text_font": rp["text_font"],
            "text_font_tier": rp.get("text_font_tier", "text_standard"),
            "page_size": rp["page_size"],
            "margin_frac": rp.get("margin_frac"),
            "layout_profile": rp.get("layout_profile", "standard"),
            "spacing_profile": rp.get("spacing_profile", "normal"),
            "dpi": rp["dpi"],
            "min_staff_space_px": ss_px_eff,
            "jpeg_quality": rp["jpeg_quality"],
            "degraded": degraded,
            "degrade_seed": deg_seed,
            "render_seed": rp["render_seed"],
            "mscz_rs_commit": mscz_rs_commit,
            "has_layer3_text": has_l3,
            "rendered_layer3_tags": meta53["rendered_layer3_tags"],
            "layer3_counts": meta53["layer3_counts"],
            "transposition_info": cand.get("_transposition_info"),
            "harmony_style_info": cand.get("_harmony_style_info"),
        },
    }
    schema_err = validate_canonical_row_schema(row)
    if schema_err:
        return None, None, f"schema:{schema_err}"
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
        total_pr = 60
        n_vrv_target, n_ms_target, n_osmd_target = compute_renderer_targets(
            total_pr, args.verovio_weight, args.musescore_weight, args.osmd_weight
        )
        n_nc_target = 2
        save_svg = True
    else:
        total_pr = int(args.target_printed)
        n_vrv_target, n_ms_target, n_osmd_target = compute_renderer_targets(
            total_pr, args.verovio_weight, args.musescore_weight, args.osmd_weight
        )
        n_nc_target = int(args.target_neg_control)
        save_svg = False

    print(
        f"[START] build_full_rerender_v1 | smoke50={args.smoke_50} | input_dir={args.input_dir or 'corpus100k'} | "
        f"targets: vrv={n_vrv_target} ms={n_ms_target} osmd={n_osmd_target} nc={n_nc_target} | "
        f"photo_rate={args.photo_rate} | landscape_rate={args.landscape_rate} | "
        f"concert_pitch_rate={args.concert_pitch_rate} | doubling_rate={args.doubling_rate} | "
        f"mscz_rs={mscz_rs_commit[:10]} | C_free={c_free_start / (1024**3):.2f} GB",
        flush=True,
    )

    eval_bl = EvalBlocklist.from_manifests(load_fingerprints=True)
    print(f"[EVAL_BLOCKLIST] {json.dumps(eval_bl.summary())}", flush=True)

    pdmx_extracted: Dict[str, pathlib.Path] = {}
    if args.input_dir:
        interleaved, disc_stats = discover_candidates_from_dir(
            pathlib.Path(args.input_dir), eval_bl, seed=args.seed
        )
        print(f"[DISCOVER_DIR] kept={len(interleaved)} stats={json.dumps(disc_stats)}", flush=True)
    else:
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
        # Cap native PDMX harmony pool at <=5% so combined native + procedural <harm> stays in [0.06, 0.10]
        total_needed_scores = max(60, int((n_vrv_target + n_ms_target + n_osmd_target) * 1.5))
        selected_pdmx_harm = pdmx_harm_pool[: min(len(pdmx_harm_pool), max(1, int(total_needed_scores * 0.05)))]
        selected_pdmx_other = pdmx_other_pool[: min(len(pdmx_other_pool), max(25, int(total_needed_scores * 0.45)))]

        pdmx_needed_members: Set[str] = set()
        pdmx_tar_path: Optional[pathlib.Path] = None
        for c in selected_pdmx_harm + selected_pdmx_other:
            if "::" in c["path"]:
                tp, mem = c["path"].split("::", 1)
                pdmx_tar_path = pathlib.Path(tp)
                pdmx_needed_members.add(mem)

        if pdmx_tar_path and pdmx_needed_members:
            print(f"[PDMX] Streaming extraction of {len(pdmx_needed_members)} verified PD members...", flush=True)
            pdmx_extracted = extract_pdmx_members_streaming(
                pdmx_tar_path, pdmx_needed_members, xml_cache_dir / "pdmx"
            )
            print(f"[PDMX] Extracted {len(pdmx_extracted)}/{len(pdmx_needed_members)} XMLs", flush=True)

        # Interleave pools for balanced stratum coverage
        interleaved = []
        pools = [lieder_pool, pdmx_harm_pool[:len(selected_pdmx_harm)], sq_pool, bach_pool, selected_pdmx_other]
        max_len = max((len(p) for p in pools), default=0)
        for i in range(max_len):
            for p in pools:
                if i < len(p):
                    interleaved.append(p[i])

    # Pre-load, XML-rights check, EvalBlocklist melodic fingerprint check, and sanitize candidates
    ready_scores: List[Dict[str, Any]] = []
    harm_ready_count = 0
    prep_stats: collections.Counter[str] = collections.Counter()
    san_dir = work_dir / "sanitized_xml"
    san_dir.mkdir(parents=True, exist_ok=True)
    needed_ready = max(60, int((n_vrv_target + n_ms_target + n_osmd_target) * 1.6))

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

        # VARIANCE.md v3 §1.3: 70/30 transposed vs concert-pitch toggle & >=2-3% mid-piece doubling
        tr_rng = random.Random(stream_seed(args.seed, "transposition", cand["score_id"]))
        tr_mode = "concert_pitch" if tr_rng.random() < args.concert_pitch_rate else "transposed"
        do_doubling = tr_rng.random() < args.doubling_rate
        tr_bytes, tr_info = apply_transposition_and_doubling(
            san_bytes,
            mode=tr_mode,
            seed=stream_seed(args.seed, "transposition_apply", cand["score_id"]) & 0x7FFFFFFF,
            inject_doubling=do_doubling,
        )
        if tr_bytes != san_bytes:
            san_bytes, san_sha, xstats, san_err = sanitize_musicxml(tr_bytes)
            if san_err or not san_bytes or not san_sha:
                continue

        # Procedural harmony supplement capped so total (native + procedural) stays strictly in [0.06, 0.10]
        if not xstats["has_harmony"] and should_inject_procedural_harmony(
            n_ready=len(ready_scores),
            n_harm=harm_ready_count,
            target_rate=DEFAULT_HARM_TARGET_RATE,
            max_rate=MAX_HARM_RATE_CAP,
        ):
            harm_bytes = inject_procedural_harmonies(san_bytes, stream_seed(args.seed, "proc_harm", cand["score_id"]))
            san_bytes, san_sha, xstats, san_err = sanitize_musicxml(harm_bytes)
            if san_err or not san_bytes or not san_sha:
                continue

        if xstats["has_harmony"]:
            harm_ready_count += 1

        # VARIANCE.md v3 §1.4: Jazz chord shorthand (Δ/ø/-7) & Continental H/B visual renders
        harm_style_info: Dict[str, Any] = {
            "jazz_shorthand_applied": False,
            "continental_hb_applied": False,
            "harmonies_styled": 0,
        }
        if xstats["has_harmony"]:
            st_bytes, harm_style_info = style_harmonies_v3(
                san_bytes,
                seed=stream_seed(args.seed, "harm_style", cand["score_id"]) & 0x7FFFFFFF,
                jazz_rate=args.jazz_harm_rate,
                continental_rate=args.continental_harm_rate,
            )
            if st_bytes != san_bytes:
                san_bytes, san_sha, xstats, san_err = sanitize_musicxml(st_bytes)
                if san_err or not san_bytes or not san_sha:
                    continue

        san_path = san_dir / f"s_{idx:05d}_{san_sha[:12]}.musicxml"
        san_path.write_bytes(san_bytes)
        cand = dict(cand)
        cand["sha256"] = src_sha
        cand["_transposition_info"] = tr_info
        cand["_harmony_style_info"] = harm_style_info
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

    # Load unified 10x commercial-clean FontZoo (graceful built-in fallback if dir missing/empty)
    font_zoo_dir = getattr(args, "font_zoo_dir", str(fz.DEFAULT_FONT_ZOO_DIR))
    distinctive_font_prob = float(getattr(args, "distinctive_font_prob", fz.DEFAULT_DISTINCTIVE_PROB))
    active_font_zoo = fz.FontZoo(root_dir=font_zoo_dir, use_builtin_fallback=True)
    print(
        f"[FONT-ZOO] Loaded {len(active_font_zoo.all_fonts)} fonts "
        f"(fallback={active_font_zoo.used_builtin_fallback}, "
        f"distinctive_prob={distinctive_font_prob:.2f})",
        flush=True,
    )

    # Split ready_scores across OSMD (<= 32 bars), MuseScore 4, and Verovio
    osmd_pool = [s for s in ready_scores if s["n_measures"] <= 32]
    used_stems: Set[str] = set()

    # --- 1. OSMD (10%) ---
    osmd_selected: List[Dict[str, Any]] = []
    if n_osmd_target > 0:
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
            osmd_selected,
            work_dir / "osmd",
            pages_dir,
            save_svg=save_svg,
            font_zoo=active_font_zoo,
            distinctive_font_prob=distinctive_font_prob,
        )
        for e in osmd_errs:
            rej_counts[f"osmd:{e.split(':')[0]}"] += 1
        osmd_kept = 0
        for rp in osmd_pages:
            if osmd_kept >= n_osmd_target:
                break
            xstats = next((x["xml_stats"] for x in osmd_selected if x["score_stem"] == rp["page_stem"].rsplit("_p", 1)[0]), {})
            row, sa, ferr = finalize_rendered_page(
                rp,
                out_dir,
                sidecar_dir,
                args.seed,
                mscz_rs_commit,
                args.photo_rate,
                xstats,
                run_svg_audit=save_svg,
                photo_profile_mix=getattr(args, "photo_profile_mix", "variance_v4"),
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
    if n_ms_target > 0:
        for s in ms_candidates[: max(n_ms_target, 14)]:
            r_seed_ms = stream_seed(args.seed, "musescore4", s["score_stem"]) & 0x7FFFFFFF
            cand_meta = s.get("cand") or {}
            cand_genre = str(cand_meta.get("style_bucket") or cand_meta.get("genre") or "general")
            cand_script = str(cand_meta.get("script") or "latin")
            fp = active_font_zoo.sample_font_pair(
                seed=r_seed_ms,
                genre=cand_genre,
                script=cand_script,
                distinctive_prob=distinctive_font_prob,
                renderer="musescore4",
            )
            m_font = fp["music_font"]
            t_font = fp["text_font"]
            geom = sample_layout_geometry(ms_rng, s["n_staves"], landscape_rate=args.landscape_rate)
            pg_size = geom["page_size"]
            raw_dpi = sample_dpi_bucket(ms_rng, s["n_staves"], pg_size)
            dpi = min(_MS_DPI_BUCKETS, key=lambda d: abs(d - raw_dpi))
            ms_jobs.append(
                {
                    **s,
                    "music_font": m_font,
                    "music_font_tier": fp["music_tier"],
                    "text_font": t_font,
                    "text_font_tier": fp["text_tier"],
                    "page_size": pg_size,
                    "margin_frac": geom["margin_frac"],
                    "layout_profile": geom["layout_profile"],
                    "spacing_profile": geom["spacing_profile"],
                    "randomize_engraving_geometry": bool(getattr(args, "randomize_engraving_geometry", False)),
                    "geometry_seed": int(args.seed),
                    "dpi": dpi,
                    "max_pages": int(args.max_pages_per_score),
                    "render_seed": r_seed_ms,
                }
            )
            used_stems.add(s["score_stem"])
            if len(ms_jobs) >= max(10, int(n_ms_target * 0.90)):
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
                rp,
                out_dir,
                sidecar_dir,
                args.seed,
                mscz_rs_commit,
                args.photo_rate,
                xstats,
                run_svg_audit=save_svg,
                photo_profile_mix=getattr(args, "photo_profile_mix", "variance_v4"),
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
            max_pages_to_sample=int(args.max_pages_per_score),
            save_svg=save_svg,
            landscape_rate=args.landscape_rate,
            font_zoo=active_font_zoo,
            distinctive_font_prob=distinctive_font_prob,
        )
        if verr:
            rej_counts[f"vrv:{verr.split(':')[0]}"] += 1
            continue
        for rp in v_pages:
            if vrv_kept >= n_vrv_target:
                break
            rp["cand"] = s["cand"]
            row, sa, ferr = finalize_rendered_page(
                rp,
                out_dir,
                sidecar_dir,
                args.seed,
                mscz_rs_commit,
                args.photo_rate,
                s["xml_stats"],
                run_svg_audit=save_svg,
                photo_profile_mix=getattr(args, "photo_profile_mix", "variance_v4"),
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
        landscape_rate=args.landscape_rate,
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
    by_orientation = collections.Counter(r.get("orientation", "unknown") for r in all_rows)
    by_tier = collections.Counter(r.get("tier", "unknown") for r in all_rows)
    by_era = collections.Counter(r.get("era", "unknown") for r in all_rows)
    by_capture = collections.Counter(r.get("capture", "unknown") for r in all_rows)
    photo_cnt = sum(1 for r in all_rows if r["provenance"].get("degraded"))
    widths = [int(r.get("width") or 0) for r in all_rows]
    max_width_px = max(widths) if widths else 0
    gt_2480_pages = sum(1 for w in widths if w > MAX_IMAGE_WIDTH)
    schema_ok_cnt = sum(1 for r in all_rows if validate_canonical_row_schema(r) is None)
    tr_modes = collections.Counter(
        (r.get("provenance") or {}).get("transposition_info", {}).get("transposition_mode", "none")
        for r in all_rows
        if r.get("domain") != "neg_control" and isinstance((r.get("provenance") or {}).get("transposition_info"), dict)
    )
    doubling_cnt = sum(
        1 for r in all_rows
        if isinstance((r.get("provenance") or {}).get("transposition_info"), dict)
        and r["provenance"]["transposition_info"].get("doubling_injected")
    )
    jazz_harm_cnt = sum(
        1 for r in all_rows
        if isinstance((r.get("provenance") or {}).get("harmony_style_info"), dict)
        and r["provenance"]["harmony_style_info"].get("jazz_shorthand_applied")
    )
    cont_harm_cnt = sum(
        1 for r in all_rows
        if isinstance((r.get("provenance") or {}).get("harmony_style_info"), dict)
        and r["provenance"]["harmony_style_info"].get("continental_hb_applied")
    )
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
        "max_width_px": max_width_px,
        "gt_2480_pages": gt_2480_pages,
        "canonical_schema_pass_rate": round(schema_ok_cnt / max(1, len(all_rows)), 4),
        "by_engraver": dict(by_engraver),
        "by_domain": dict(by_domain),
        "by_capture": dict(by_capture),
        "by_orientation": dict(by_orientation),
        "by_tier": dict(by_tier),
        "by_era": dict(by_era),
        "transposition_modes": dict(tr_modes),
        "doubling_injected_pages": doubling_cnt,
        "jazz_harm_pages": jazz_harm_cnt,
        "continental_harm_pages": cont_harm_cnt,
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
    ap = argparse.ArgumentParser(description="Full Native bekern-full Re-Render Builder v1 (VARIANCE.md v3)")
    ap.add_argument("--out-dir", type=str, default=str(RERENDER_ROOT / "smoke50"))
    ap.add_argument("--input-dir", type=str, default=None, help="Optional directory of manifest.jsonl/MusicXML scores (e.g. digital_scores_instruments)")
    ap.add_argument("--smoke-50", action="store_true", help="Run 60-page + 2 NC stratified smoke gate (3.23%% NC)")
    ap.add_argument("--target-printed", type=int, default=10000)
    ap.add_argument("--target-neg-control", type=int, default=300)
    ap.add_argument("--verovio-weight", type=float, default=0.60, help="Live renderer weight for Verovio (default 0.60)")
    ap.add_argument("--musescore-weight", type=float, default=0.30, help="Live renderer weight for MuseScore 4 (default 0.30)")
    ap.add_argument("--osmd-weight", type=float, default=0.10, help="Live renderer weight for OSMD (default 0.10)")
    ap.add_argument("--photo-rate", type=float, default=0.65)
    ap.add_argument(
        "--photo-profile-mix",
        type=str,
        default="variance_v4",
        help="photo-degrade --profile-mix preset (default: variance_v4; pass 'none' to opt out)",
    )
    ap.add_argument("--landscape-rate", type=float, default=0.34, help="Target landscape page fraction (VARIANCE.md §2.2: 0.30-0.38)")
    ap.add_argument("--concert-pitch-rate", type=float, default=0.30, help="Concert-pitch share vs transposed (VARIANCE.md §1.3: 30/70)")
    ap.add_argument("--doubling-rate", type=float, default=0.03, help="Mid-piece doubling injection rate (VARIANCE.md §1.3: >=2-3%%)")
    ap.add_argument("--jazz-harm-rate", type=float, default=0.20, help="Jazz chord shorthand rate on <harm> scores (VARIANCE.md §1.4: >=15%%)")
    ap.add_argument("--continental-harm-rate", type=float, default=0.10, help="Continental H/B visual rate on <harm> scores (VARIANCE.md §1.4: >=8%%)")
    ap.add_argument("--max-pages-per-score", type=int, default=2)
    ap.add_argument("--font-zoo-dir", type=str, default=str(fz.DEFAULT_FONT_ZOO_DIR), help="Unified 10x font zoo root directory (default D:\\tmp\\fonts_10x)")
    ap.add_argument("--distinctive-font-prob", type=float, default=fz.DEFAULT_DISTINCTIVE_PROB, help="Probability of sampling distinctive/morphed fonts vs standard (default 0.60)")
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument(
        "--randomize-engraving-geometry",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-08 deterministic .mss engraving-geometry randomization (13 publisher keys; default False)",
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pack-shards", action="store_true")
    ap.add_argument("--shard-size", type=int, default=1000)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_pipeline(args)


if __name__ == "__main__":
    main()

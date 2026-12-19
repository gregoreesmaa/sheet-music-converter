#!/usr/bin/env python3
"""Infinite Non-Blocking Async JIT Render Engine for UniOMR iter33+.

Spawns low-priority background CPU worker processes (Windows-safe ``spawn``)
that continuously sample random commercial-clean works from a symbolic score
catalog and render fresh clean masters (PNG + exact per-page canonical bekern
+ metadata) across:
  - ``verovio`` (``jit_verovio.render_verovio_page_v2``: staged SMuFL & per-role
    OpenType text fonts, 60+ GT-safe Verovio 6.4.1 options, tuplet rewrite,
    semantic SVG perturbation, all 4 VARIANCE.md v5 DPI buckets; ~48% of printed)
  - ``lilypond`` (``jit_lilypond.render_musicxml_lilypond``: auto-detected via
    ``detect_lilypond_tools()``, commercial-clean Feta fonts, GT-safe tuplet/rest
    overrides, 1-page exact GT parity; ~26% of printed, graceful fallback to Verovio)
  - ``musescore`` (``jit_musescore.render_batch_musescore``: auto-detected via
    ``detect_musescore_bin()``, micro-batched ``-j`` publisher archetypes, 3-layer
    ``hideEmptyStaves=0`` defense, exact ``system-breaks`` GT parity; ~26% of
    printed, graceful fallback to Verovio)
  - ``hw_sim`` (``hw-score-sim`` ``substrate_mode="clean_for_degrade"`` across
    all 214 scribe hands & 20c-21c presets, varied orientation/DPI, preserving
    100% of pen/scribe-time ink defects)

Each popped clean master flows directly into ``RustPhotoDegradeWorkerPool``
(65% ``variance_v5`` / 35% clean) inside ``UniFullPageDataset.__getitem__``.
If the bounded async queue is momentarily empty, ``try_pop()`` returns ``None``
immediately (0ms wait / zero GPU stalls).

Strictly CPU-only (``CUDA_VISIBLE_DEVICES=""``).
"""
from __future__ import annotations

import atexit
import bisect
import collections
import ctypes
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import unicodedata
import uuid
import weakref
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
HWSIM_ROOT = Path(r"C:\Users\grego\projects\hw-score-sim")

for _p in (MVD_DIR, HWSIM_ROOT / "src", HWSIM_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_ASER_BIN: Path = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / ("assembly-serialize.exe" if os.name == "nt" else "assembly-serialize")
)

VEROVIO_SMUFL_FONTS: Tuple[str, ...] = (
    "Leipzig",
    "Bravura",
    "Petaluma",
    "Gootville",
    "Leland",
)

VEROVIO_TEXT_FONTS: Tuple[str, ...] = (
    "Georgia",
    "Times New Roman",
    "Garamond",
    "Helvetica",
    "Palatino",
)

# (name, pageWidth_vrv, pageHeight_vrv, width_mm, scale_min, scale_max, is_landscape)
VEROVIO_PAGE_PRESETS: Tuple[Tuple[str, int, int, float, int, int, bool], ...] = (
    ("A4", 2100, 2970, 210.0, 34, 48, False),
    ("Letter", 2159, 2794, 215.9, 34, 48, False),
    ("B4", 2500, 3530, 250.0, 38, 52, False),
    ("A5", 1480, 2100, 148.0, 30, 42, False),
    ("Landscape_A4", 2970, 2100, 297.0, 34, 46, True),
    ("Landscape_Letter", 2794, 2159, 279.4, 34, 46, True),
)

# VARIANCE.md v5 4 DPI buckets
VARIANCE_V5_DPI_BUCKETS: Tuple[int, ...] = (150, 200, 250, 300)

# hw-score-sim page base sizes (portrait & landscape) scaled across 4 DPI buckets
HWSIM_PORTRAIT_BASES: Tuple[Tuple[int, int], ...] = (
    (1240, 1754),  # ~150 DPI A4
    (1448, 2048),  # ~175-200 DPI
    (1600, 2260),  # ~200-250 DPI
    (1800, 2546),  # ~250-300 DPI
)
HWSIM_LANDSCAPE_BASES: Tuple[Tuple[int, int], ...] = (
    (1754, 1240),
    (1920, 1360),
    (2048, 1448),
    (2260, 1600),
)
# Larger A3 / B4 conductor-score bases for 17..24-staff orchestral hw_sim pages
# (keeps vertical staff_space_px legible >= 5.5-6.0 px while avoiding OOM)
HWSIM_ORCH_PORTRAIT_BASES: Tuple[Tuple[int, int], ...] = (
    (1800, 2546),  # B4 / tall A4 portrait (~175-200 DPI)
    (1960, 2772),  # B4 portrait (~200-225 DPI)
    (2100, 2970),  # A3 portrait (~180 DPI)
    (2240, 3168),  # A3 portrait (~200 DPI, bounded to avoid OOM)
)
HWSIM_ORCH_LANDSCAPE_BASES: Tuple[Tuple[int, int], ...] = (
    (2546, 1800),  # B4 / A3 landscape
    (2772, 1960),  # B4 / A3 landscape
    (2970, 2100),  # A3 landscape
    (3168, 2240),  # A3 landscape (bounded to avoid OOM)
)
DEFAULT_HWSIM_MAX_PARTS: int = 52
DEFAULT_ORCH_STACK_PROB: float = 0.05
DEFAULT_ORCH_STACK_PARTS_RANGE: Tuple[int, int] = (20, 52)
DEFAULT_SYMBOL_SOUP_PROB: float = 0.0
SYMBOL_SOUP_RENDERER_WEIGHTS: Dict[str, float] = {
    "hw_sim": 0.45,
    "verovio": 0.35,
    "musescore": 0.20,
}

# 40-slot era cycle: 23 x 20c_21c (57.5%), 10 x 19c (25.0%), 7 x 18c (17.5%)
_ERA_CYCLE_40: Tuple[str, ...] = (
    "20c_21c", "19c", "20c_21c", "18c", "20c_21c",
    "19c", "20c_21c", "20c_21c", "18c", "20c_21c",
    "19c", "20c_21c", "20c_21c", "19c", "18c",
    "20c_21c", "20c_21c", "19c", "20c_21c", "20c_21c",
    "18c", "20c_21c", "19c", "20c_21c", "20c_21c",
    "18c", "19c", "20c_21c", "20c_21c", "20c_21c",
    "19c", "18c", "20c_21c", "20c_21c", "19c",
    "20c_21c", "20c_21c", "18c", "19c", "20c_21c",
)

VEROVIO_COMPAT_FORMATS = frozenset(("musicxml", "mxl", "xml"))
HWSIM_COMPAT_FORMATS = frozenset(("musicxml", "mxl", "xml", "mscx"))
MUSESCORE_COMPAT_FORMATS = frozenset(("musicxml", "mxl", "xml", "mscx", "mscz"))
ELIGIBLE_JIT_BUCKETS = frozenset(("printed", "hw_sim"))
PRINTED_RENDERERS: Tuple[str, ...] = ("verovio", "lilypond", "musescore")
DEFAULT_PRINTED_RENDERER_WEIGHTS: Dict[str, float] = {
    "verovio": 0.48,
    "lilypond": 0.26,
    "musescore": 0.26,
}
DEFAULT_MUSESCORE_BATCH_SIZE: int = 4
G10_MAX_JIT_FALLBACK_RATE: float = 0.15
DEFAULT_JIT_TIMEOUT_SEC: float = 40.0
DEFAULT_VEROVIO_TIMEOUT_SEC: float = 25.0
DEFAULT_HWSIM_TIMEOUT_SEC: float = 30.0
DEFAULT_LILYPOND_TIMEOUT_SEC: float = 40.0
DEFAULT_MUSESCORE_PAGE_TIMEOUT_SEC: float = 45.0
DEFAULT_MUSESCORE_BATCH_TIMEOUT_SEC: float = 90.0


def normalize_jit_bucket(domain: str) -> Optional[str]:
    """Map dataset domain/bucket name to an eligible JIT queue key or None."""
    d = str(domain or "").strip().lower()
    if d == "printed":
        return "printed"
    if d == "hw_sim":
        return "hw_sim"
    if d in ("printed_orch_8plus", "orchestral_8plus"):
        return "printed_orch_8plus"
    if d in ("printed_perc_tab", "printed_tails_perc_tab", "printed_tails"):
        return "printed_perc_tab"
    if d in ("hw_sim_8plus", "synth_hw_8plus"):
        return "hw_sim_8plus"
    return None


def _normalize_var10_era_key(era: Any) -> str:
    e = str(era or "").strip().lower()
    if e in ("<=18c", "18c", "17c", "16c", "baroque", "classical"):
        return "18c"
    if e in ("19c", "romantic"):
        return "19c"
    if e in ("20c", "21c", "20c_21c", "modern"):
        return "20c_21c"
    return e


def _build_var10_catalog_cdf(
    pool: Sequence[Dict[str, Any]],
    var10_weights: Optional[Dict[str, float]],
) -> Optional[List[float]]:
    """Build cumulative sampling weights over ``pool`` biased by ``var10_weights`` (era/tier/style)."""
    if not pool or not var10_weights:
        return None
    w_map = {str(k).strip().lower(): max(0.0, float(v)) for k, v in var10_weights.items()}
    if not any(v > 0.0 for v in w_map.values()):
        return None

    # Normalize era signals (accepting both era:<=18c and era:18c)
    era_boost: Dict[str, float] = {}
    for k, v in w_map.items():
        if k.startswith("era:"):
            ek = _normalize_var10_era_key(k.split(":", 1)[1])
            era_boost[ek] = max(era_boost.get(ek, 0.0), v)
    tier_boost: Dict[str, float] = {
        k.split(":", 1)[1]: v for k, v in w_map.items() if k.startswith("tier:")
    }
    style_boost: Dict[str, float] = {
        k.split(":", 1)[1]: v for k, v in w_map.items() if k.startswith("style:")
    }
    if not (era_boost or tier_boost or style_boost):
        return None

    cdf: List[float] = []
    acc = 0.0
    for row in pool:
        w = 1.0
        row_era = _normalize_var10_era_key(row.get("era", ""))
        if row_era and row_era in era_boost:
            w *= 1.0 + 3.0 * era_boost[row_era]

        row_tier = str(row.get("tier", "")).strip().lower()
        if row_tier == "t7_orchestra":
            row_tier = "t6_large_band_orch"
        if not row_tier:
            n_p = int(row.get("n_parts") or row.get("n_staves") or 0)
            src_lo = str(row.get("source", "")).lower()
            if n_p >= 8 or "orch" in src_lo or "symph" in src_lo:
                row_tier = "t6_large_band_orch"
            elif "choir" in src_lo or "vocal" in src_lo or "lieder" in src_lo:
                row_tier = "t5_vocal_ensemble"
            elif 4 <= n_p <= 7 or "quartet" in src_lo or "chorale" in src_lo:
                row_tier = "t4_quartet_satb"
            elif n_p == 2 or "piano" in src_lo or "keyboard" in src_lo:
                row_tier = "t3_keyboard"
        if row_tier and row_tier in tier_boost:
            w *= 1.0 + 3.0 * tier_boost[row_tier]

        row_style = str(row.get("style", "") or row.get("source", "")).strip().lower()
        for sk, sv in style_boost.items():
            if sk and sk in row_style:
                w *= 1.0 + 2.5 * sv
                break

        acc += max(1e-6, w)
        cdf.append(acc)
    return cdf


def _sample_pool_entry(
    rng: random.Random,
    pool: Sequence[Dict[str, Any]],
    cdf: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Sample one entry from ``pool``, using weighted ``cdf`` when provided."""
    if cdf is None or len(cdf) != len(pool) or cdf[-1] <= 0.0:
        return pool[rng.randrange(len(pool))]
    u = rng.random() * cdf[-1]
    idx = bisect.bisect_right(cdf, u)
    if idx >= len(pool):
        idx = len(pool) - 1
    return pool[idx]


_MICRO_V6_SYM_KEYS = frozenset(
    ("m3_dyn_style", "m4_mmrest_style", "m5_accidental", "m5_dbl_sharp", "m6_barline", "m8_harm")
)
_MICRO_V6_VIS_KEYS = frozenset(
    ("m0_bracket", "m0_digit", "m1_beam_slope", "m1_french_beaming", "m2_slur_curve", "m10_page_size", "m10_mnum")
)


def _apply_micro_v6_weights(
    micro_v6_weights: Optional[Dict[str, float]],
    base_sym_perturb_prob: float,
    base_enable_v64_perturb: bool,
) -> Tuple[float, bool]:
    """Translate ``micro_v6_weights`` into effective symbolic/visual perturbation knobs."""
    eff_sym = float(max(0.0, min(1.0, base_sym_perturb_prob)))
    eff_v64 = bool(base_enable_v64_perturb)
    if not micro_v6_weights:
        return eff_sym, eff_v64
    sym_mass = sum(
        max(0.0, float(v))
        for k, v in micro_v6_weights.items()
        if str(k).strip().lower() in _MICRO_V6_SYM_KEYS
    )
    vis_mass = sum(
        max(0.0, float(v))
        for k, v in micro_v6_weights.items()
        if str(k).strip().lower() in _MICRO_V6_VIS_KEYS
    )
    if sym_mass > 0.0:
        eff_sym = min(0.65, eff_sym + 0.15 * min(1.0, sym_mass))
    if vis_mass > 0.0:
        eff_v64 = True
    return eff_sym, eff_v64


def _classify_rendered_tail_subqueue(item: Dict[str, Any]) -> Optional[str]:
    """Return specialized tail sub-queue name if ``item`` qualifies, else None."""
    dom = str(item.get("domain", "")).strip().lower()
    bek = str(item.get("bekern", "") or "")
    bek_lo = bek.lower()
    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}

    if dom != "hw_sim" and any(
        tok in bek_lo for tok in ("clef-p-", "clef-t-", "clef-perc", "clef-tab", "fret-")
    ):
        return "printed_perc_tab"

    n_staves = int(meta.get("n_staves") or meta.get("n_parts") or 0)
    if n_staves <= 0 and bek:
        n_sd = bek.count("<staff-def>")
        first_sys = bek.split("<sys>")[1] if "<sys>" in bek else bek
        n_staves = max(n_sd, first_sys.count("<staff>"))
    if n_staves >= 8:
        return "hw_sim_8plus" if dom == "hw_sim" else "printed_orch_8plus"
    return None


def _lower_process_priority() -> None:
    """Lower background worker process priority so it never starves GPU training."""
    try:
        if os.name == "nt":
            # BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)
        else:
            os.nice(10)
    except Exception:
        pass


def detect_lilypond_tools(probe_version: bool = False) -> Optional[Any]:
    """Return ``jit_lilypond.LilyPondTools`` if GNU LilyPond + musicxml2ly are available, else ``None``."""
    try:
        import jit_lilypond  # type: ignore

        return jit_lilypond.detect_lilypond_tools(probe_version=probe_version)
    except Exception:
        return None


def detect_musescore_bin(explicit: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Return ``Path`` to MuseScore 4 binary if available, else ``None``."""
    try:
        import jit_musescore  # type: ignore

        return jit_musescore.find_musescore_binary(explicit=explicit)
    except Exception:
        return None


def build_micro_v6_provenance(
    renderer: str,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build canonical VARIANCE.md v6.3 ``micro_v6`` provenance dict for any JIT item.

    Always enforces:
      - ``schema == "micro_v6"``
      - ``renderer`` in ``{"verovio", "lilypond", "musescore", "hw_sim", ...}``
      - ``hide_empty_staves == False``
      - ``gt_invariance_ok == True``
    while preserving any ``micro_v6`` keys emitted by the underlying engine in ``meta``.
    """
    m = meta if isinstance(meta, dict) else {}
    out: Dict[str, Any] = {}

    # 1. Derive canonical fields from engine-specific metadata
    svg_perturb = m.get("svg_perturb")
    if isinstance(svg_perturb, dict):
        pmode = str(svg_perturb.get("mode", "") or "").strip().lower()
        out["svg_perturbed"] = bool(pmode and pmode not in ("disabled", "none"))
    else:
        out["svg_perturbed"] = False

    if renderer == "verovio":
        trw = m.get("tuplet_rewrite")
        if isinstance(trw, dict) and trw.get("enabled"):
            b_val = trw.get("bracket_mode") or trw.get("bracket_style")
            if b_val:
                out["m0_bracket"] = str(b_val)
            d_val = trw.get("num_mode") or trw.get("number_style")
            if d_val:
                out["m0_digit"] = str(d_val)
            p_val = trw.get("placement_mode") or trw.get("placement")
            if p_val:
                out["m0_placement"] = str(p_val)
        if m.get("page_preset"):
            out["m10_page_size"] = str(m["page_preset"])
        if "mnum_interval" in m:
            out["m10_mnum"] = m["mnum_interval"]
    elif renderer == "lilypond":
        style = m.get("style") if isinstance(m.get("style"), dict) else {}
        ts = m.get("tuplet_style") if isinstance(m.get("tuplet_style"), dict) else (
            style.get("tuplet_style") if isinstance(style.get("tuplet_style"), dict) else {}
        )
        if ts:
            out["m0_bracket"] = (
                "slur_arc"
                if ts.get("tuplet_slur")
                else str(ts.get("bracket_visibility", "#'if-no-beam"))
            )
            out["m0_digit"] = str(ts.get("number_text_mode", "default"))
        if "church_rests" in m:
            out["m4_mmrest_style"] = "church" if m.get("church_rests") else "bar"
        if m.get("page_preset"):
            out["m10_page_size"] = str(m["page_preset"])
    elif renderer == "musescore":
        style = m.get("style") if isinstance(m.get("style"), dict) else {}
        if style:
            if style.get("archetype"):
                out["archetype_id"] = str(style["archetype"])
                out["manifold_mode"] = "archetype"
            tb = style.get("tupletBracketType")
            if tb is not None:
                out["m0_bracket"] = {0: "auto", 1: "forced_bracket", 2: "bare"}.get(int(tb), "auto")
            tn = style.get("tupletNumberType")
            if tn is not None:
                out["m0_digit"] = "ratio" if int(tn) == 1 else "default"
            if "tupletMaxSlope" in style:
                out["m0_slope"] = "flat" if float(style["tupletMaxSlope"]) == 0.0 else "sloped"
            if "oldStyleMultiMeasureRests" in style:
                out["m4_mmrest_style"] = "church" if int(style["oldStyleMultiMeasureRests"]) else "bar"
            if style.get("page_preset"):
                out["m10_page_size"] = str(style["page_preset"])
            if "measureNumberInterval" in style:
                out["m10_mnum"] = style["measureNumberInterval"]
    elif renderer == "hw_sim":
        hm = m.get("handoff_meta") if isinstance(m.get("handoff_meta"), dict) else {}
        if isinstance(hm.get("micro_v6"), dict):
            out.update(hm["micro_v6"])
        if m.get("style_name"):
            out.setdefault("archetype_id", str(m["style_name"]))
        if "is_landscape" in m:
            out.setdefault("m10_page_size", "landscape" if m.get("is_landscape") else "portrait")

    # 2. Merge any explicit engine-returned meta["micro_v6"] keys on top
    engine_v6 = m.get("micro_v6")
    if isinstance(engine_v6, dict):
        out.update(engine_v6)

    # 3. Enforce canonical non-negotiable VARIANCE.md v6.3 invariants
    out["schema"] = "micro_v6"
    out["renderer"] = str(renderer)
    out["hide_empty_staves"] = False
    out["gt_invariance_ok"] = True
    return out


CANONICAL_V64_META_KEYS: Tuple[str, ...] = (
    "spatial_v6",
    "intra_page_v6",
    "context_g5",
    "phys_v7",
    "sym_v7",
)


def _attach_micro_v6(item: Dict[str, Any]) -> Dict[str, Any]:
    """Attach canonical ``micro_v6`` and v6.4 provenance sub-dicts to both ``item`` and ``item['meta']``."""
    meta = item.setdefault("meta", {})
    if not isinstance(meta, dict):
        meta = {}
        item["meta"] = meta
    renderer = str(item.get("renderer", "unknown"))
    v6 = build_micro_v6_provenance(renderer=renderer, meta=meta)
    item["micro_v6"] = v6
    meta["micro_v6"] = v6

    # Propagate canonical v6.4 sub-dicts whenever emitted by SVG perturb, CutMix, SymPerturb, or hw_sim
    svg_p = meta.get("svg_perturb") if isinstance(meta.get("svg_perturb"), dict) else {}
    hm = meta.get("handoff_meta") if isinstance(meta.get("handoff_meta"), dict) else {}
    for key in CANONICAL_V64_META_KEYS:
        val = item.get(key)
        if not isinstance(val, dict):
            val = meta.get(key)
        if not isinstance(val, dict):
            val = svg_p.get(key)
        if not isinstance(val, dict):
            val = hm.get(key)
        if isinstance(val, dict):
            item[key] = val
            meta[key] = val
    return item


def resolve_printed_renderer_weights(
    renderers: Sequence[str],
    *,
    has_verovio: bool = True,
    has_lilypond: bool = False,
    has_musescore: bool = False,
    custom_weights: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, float], bool]:
    """Compute normalized printed-engine sampling weights over requested & available engines.

    Returns ``(weights_by_renderer, forced_verovio_fallback)`` where
    ``forced_verovio_fallback`` is True when the caller requested only unavailable
    printed engines (e.g. ``lilypond``/``musescore`` absent) and we fell back to ``verovio``.
    """
    req_set = {str(r).strip().lower() for r in renderers}
    req_printed = [r for r in PRINTED_RENDERERS if r in req_set]
    if not req_printed:
        return {}, False

    avail_map = {
        "verovio": bool(has_verovio),
        "lilypond": bool(has_lilypond),
        "musescore": bool(has_musescore),
    }
    base_w = dict(DEFAULT_PRINTED_RENDERER_WEIGHTS)
    if custom_weights:
        for k, v in custom_weights.items():
            kl = str(k).strip().lower()
            if kl in PRINTED_RENDERERS and float(v) > 0.0:
                base_w[kl] = float(v)

    active = [r for r in req_printed if avail_map.get(r, False)]
    if not active:
        # Graceful fallback to jit_verovio whenever lilypond/musescore binaries are absent
        if has_verovio:
            return {"verovio": 1.0}, True
        return {}, False

    if "verovio" in active:
        # Shift unavailable/unrequested secondary-engine share into verovio so slower
        # engines (lilypond / musescore) stay at their target ~26% share.
        raw = {r: float(base_w[r]) for r in active}
        missing_share = sum(float(base_w[r]) for r in PRINTED_RENDERERS if r not in active)
        raw["verovio"] += missing_share
        total = sum(raw.values())
        return ({k: v / total for k, v in raw.items()} if total > 0.0 else {"verovio": 1.0}), False

    # Caller explicitly excluded verovio and has >=1 of lilypond/musescore available
    raw = {r: float(base_w[r]) for r in active}
    total = sum(raw.values())
    if total <= 0.0:
        eq = 1.0 / len(active)
        return {r: eq for r in active}, False
    return {k: v / total for k, v in raw.items()}, False


def select_printed_renderer(rng: random.Random, weights: Dict[str, float]) -> str:
    """Deterministically sample a printed renderer name according to ``weights``."""
    items = list(weights.items())
    if len(items) == 1:
        return items[0][0]
    u = rng.random()
    acc = 0.0
    for name, w in items[:-1]:
        acc += float(w)
        if u < acc:
            return name
    return items[-1][0]


def _extract_mxl_to_xml(mxl_path: Path, tmp_dir: Path) -> Optional[Path]:
    """Unzip a compressed .mxl MusicXML archive to a temporary .musicxml file."""
    try:
        with zipfile.ZipFile(mxl_path, "r") as zf:
            names = zf.namelist()
            target_member: Optional[str] = None
            if "META-INF/container.xml" in names:
                try:
                    c_root = ET.fromstring(zf.read("META-INF/container.xml"))
                    for el in c_root.iter():
                        if el.tag.endswith("rootfile") and el.attrib.get("full-path"):
                            cand = el.attrib["full-path"]
                            if cand in names:
                                target_member = cand
                                break
                except Exception:
                    pass
            if target_member is None:
                for n in names:
                    nl = n.lower()
                    if nl.startswith("meta-inf/") or nl.endswith("/"):
                        continue
                    if nl.endswith(".xml") or nl.endswith(".musicxml"):
                        target_member = n
                        break
            if target_member is None:
                return None
            out_xml = tmp_dir / f"{mxl_path.stem}_{uuid.uuid4().hex[:8]}.musicxml"
            out_xml.write_bytes(zf.read(target_member))
            return out_xml
    except Exception:
        return None


def _count_xml_measures(xml_path: Path) -> int:
    try:
        root = ET.parse(str(xml_path)).getroot()
        part = root.find("part")
        if part is None:
            for el in root.iter():
                if el.tag.endswith("part") and not el.tag.endswith("score-part"):
                    part = el
                    break
        if part is None:
            return 0
        return sum(1 for ch in part if ch.tag.endswith("measure"))
    except Exception:
        return 0


def _parse_verovio_svg_measure_counts(svg_text: str) -> List[int]:
    root = ET.fromstring(svg_text)
    sys_counts: List[int] = []
    for el in root.iter():
        if el.tag.endswith("g") and "system" in el.attrib.get("class", "").split():
            n_meas = sum(
                1
                for sub in el.iter()
                if sub.tag.endswith("g") and "measure" in sub.attrib.get("class", "").split()
            )
            if n_meas > 0:
                sys_counts.append(n_meas)
    return sys_counts


def _svg_to_rgb_png(svg_text: str, width_px: int, out_png: Path) -> Tuple[int, int]:
    import resvg_py  # type: ignore

    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, width=int(width_px))
    rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.split()[3])
    tmp_p = out_png.with_suffix(".tmp.png")
    bg.save(tmp_p, format="PNG", compress_level=1)
    os.replace(tmp_p, out_png)
    return bg.size


def _emit_system_bekern_full(
    xml_path: Path,
    start_m: int,
    end_m: int,
    tmp_dir: Path,
    stem: str,
    aser_bin: Path,
    timeout_sec: float,
) -> Optional[str]:
    proc = subprocess.run(
        [
            str(aser_bin),
            "bekern",
            "--full",
            "--input",
            str(xml_path),
            "--measures",
            f"{int(start_m)}..{int(end_m)}",
            "--out",
            str(tmp_dir),
            "--stem",
            stem,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=max(2.0, float(timeout_sec)),
    )
    bp = tmp_dir / f"{stem}-bekern.txt"
    if proc.returncode != 0 or not bp.is_file():
        return None
    txt = bp.read_text(encoding="utf-8").strip()
    try:
        bp.unlink()
    except OSError:
        pass
    return txt or None


def _maybe_apply_sym_perturb(
    score_entry: Dict[str, Any],
    tmp_dir: Path,
    rng: random.Random,
    sym_perturb_prob: float = 0.0,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Optionally apply GT-coupled pre-render MusicXML symbolic perturbation (G8).

    Because downstream renderers both engrave and extract canonical ``bekern`` GT
    from ``eff_entry['path']``, image and GT stay 100% paired with zero mismatch.
    Returns ``(effective_score_entry, sym_v7_or_none)``.
    """
    if float(sym_perturb_prob) <= 0.0:
        return score_entry, None
    score_path = Path(score_entry["path"])
    if not score_path.is_file():
        return score_entry, None
    sfx = score_path.suffix.lower()
    if sfx not in (".musicxml", ".xml", ".mxl"):
        return score_entry, None

    try:
        import jit_sym_perturb  # type: ignore

        if sfx == ".mxl":
            xml_src = _extract_mxl_to_xml(score_path, tmp_dir)
            if xml_src is None:
                return score_entry, None
            raw_bytes = xml_src.read_bytes()
        else:
            raw_bytes = score_path.read_bytes()

        xml_out, sym_v7 = jit_sym_perturb.perturb_musicxml_symbolic(
            raw_bytes,
            rng=rng,
            p_apply=float(sym_perturb_prob),
        )
        if not sym_v7.get("active"):
            return score_entry, sym_v7

        pert_xml = tmp_dir / f"{score_path.stem}_sym_{uuid.uuid4().hex[:8]}.musicxml"
        pert_xml.write_text(xml_out, encoding="utf-8")
        eff_entry = dict(score_entry)
        eff_entry["path"] = str(pert_xml)
        eff_entry["format"] = "musicxml"
        return eff_entry, sym_v7
    except Exception:
        return score_entry, None


def maybe_apply_cutmix_to_pair(
    page_a: Dict[str, Any],
    page_b: Dict[str, Any],
    out_png: Path,
    rng: random.Random,
    max_tokens: int = 3950,
) -> Optional[Dict[str, Any]]:
    """Stitch two rendered pool items via ``jit_system_cutmix.apply_system_cutmix`` (G4).

    Preserves 0 duplicate ``<schema:full>`` tokens, exact ``prose_gt_boxes`` co-cropping,
    and canonical ``intra_page_v6`` provenance.
    """
    try:
        import jit_system_cutmix  # type: ignore

        res = jit_system_cutmix.apply_system_cutmix(
            page_a=page_a,
            page_b=page_b,
            rng=rng,
            max_tokens=int(max_tokens),
        )
    except Exception:
        return None
    if res is None:
        return None

    stitched_img = res.get("img")
    if stitched_img is None:
        return None
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_png.with_suffix(".tmp.png")
    stitched_img.save(tmp_p, format="PNG", compress_level=1)
    os.replace(tmp_p, out_png)

    w_out, h_out = stitched_img.size
    base_meta = dict(page_a.get("meta") or {})
    cutmix_meta = dict(res.get("meta") or {})
    base_meta.update(cutmix_meta)
    base_meta["width_px"] = int(w_out)
    base_meta["height_px"] = int(h_out)
    base_meta["intra_page_v6"] = dict(res["intra_page_v6"])

    wa = str(page_a.get("work_id", "a"))
    wb = str(page_b.get("work_id", "b"))
    combined_item: Dict[str, Any] = {
        "image_path": str(out_png),
        "bekern": str(res["bekern"]),
        "bekerns": list(res["bekerns"]),
        "bekern_version": str(page_a.get("bekern_version", "full")),
        "layer_mask": int(min(int(page_a.get("layer_mask", 15)), int(page_b.get("layer_mask", 15)))),
        "domain": str(page_a.get("domain", "printed")),
        "renderer": str(page_a.get("renderer", "verovio")),
        "work_id": f"cutmix_{wa}_{wb}",
        "source": str(page_a.get("source", "catalog")),
        "era": str(page_a.get("era", "unknown")),
        "render_ms": round(
            float(page_a.get("render_ms", 0.0)) + float(page_b.get("render_ms", 0.0)),
            2,
        ),
        "prose_gt_boxes": list(res.get("prose_gt_boxes") or []),
        "intra_page_v6": dict(res["intra_page_v6"]),
        "meta": base_meta,
    }
    return _attach_micro_v6(combined_item)


def render_verovio_page(
    score_entry: Dict[str, Any],
    out_png: Path,
    seed: int,
    aser_bin: Path = DEFAULT_ASER_BIN,
    timeout_sec: float = DEFAULT_VEROVIO_TIMEOUT_SEC,
    enable_svg_perturb: bool = True,
    enable_tuplet_rewrite: bool = True,
    sym_perturb_prob: float = 0.0,
    enable_v64_perturb: bool = False,
    raise_on_timeout: bool = False,
) -> Optional[Dict[str, Any]]:
    """Render one randomized Verovio v2 page via ``jit_verovio.render_verovio_page_v2`` + ``micro_v6``."""
    import jit_verovio  # type: ignore

    extra_v2_kwargs: Dict[str, Any] = {}
    if raise_on_timeout:
        extra_v2_kwargs["raise_on_timeout"] = True

    if float(sym_perturb_prob) > 0.0:
        with tempfile.TemporaryDirectory(prefix="vrv_sym_") as sym_td:
            eff_entry, sym_v7 = _maybe_apply_sym_perturb(
                score_entry=score_entry,
                tmp_dir=Path(sym_td),
                rng=random.Random(int(seed) ^ 0x5A17C3),
                sym_perturb_prob=float(sym_perturb_prob),
            )
            item = jit_verovio.render_verovio_page_v2(
                score_entry=eff_entry,
                out_png=out_png,
                seed=seed,
                aser_bin=aser_bin,
                timeout_sec=timeout_sec,
                enable_svg_perturb=enable_svg_perturb,
                enable_tuplet_rewrite=enable_tuplet_rewrite,
                enable_v64_perturb=bool(enable_v64_perturb),
                **extra_v2_kwargs,
            )
            if item is None:
                return None
            if isinstance(sym_v7, dict):
                item["sym_v7"] = sym_v7
            return _attach_micro_v6(item)

    item = jit_verovio.render_verovio_page_v2(
        score_entry=score_entry,
        out_png=out_png,
        seed=seed,
        aser_bin=aser_bin,
        timeout_sec=timeout_sec,
        enable_svg_perturb=enable_svg_perturb,
        enable_tuplet_rewrite=enable_tuplet_rewrite,
        enable_v64_perturb=bool(enable_v64_perturb),
        **extra_v2_kwargs,
    )
    if item is None:
        return None
    return _attach_micro_v6(item)


def _build_hwsim_style_pools() -> Tuple[Dict[str, List[str]], Tuple[str, ...]]:
    from hw_score_sim import modern_presets, renderer, styles  # type: ignore

    era_styles: Dict[str, List[str]] = {"18c": [], "19c": [], "20c_21c": []}
    for name in styles.list_styles():
        st = styles.get_style(name)
        e = renderer._resolve_handoff_era(st, False, False)
        if e in era_styles:
            era_styles[e].append(name)
    return era_styles, tuple(modern_presets.MODERN_PRESET_NAMES)


def _sample_hwsim_era_and_style(
    draw_idx: int,
    rng: random.Random,
    era_styles: Dict[str, List[str]],
    modern_preset_names: Tuple[str, ...],
    var10_weights: Optional[Dict[str, float]] = None,
    jazz_leadsheet_prob: float = 0.0,
) -> Tuple[str, str, bool]:
    """VARIANCE.md v5 era mix: 57.5% 20c_21c (tablet_dark <= 3%), 25% 19c, 17.5% 18c (optionally biased by var10_weights)."""
    target_era = _ERA_CYCLE_40[draw_idx % len(_ERA_CYCLE_40)]
    if var10_weights:
        era_prior = {"18c": 0.175, "19c": 0.250, "20c_21c": 0.575}
        era_boost = {"18c": 0.0, "19c": 0.0, "20c_21c": 0.0}
        has_era_sig = False
        for k, v in var10_weights.items():
            kl = str(k).strip().lower()
            if kl.startswith("era:") and float(v) > 0.0:
                ek = _normalize_var10_era_key(kl.split(":", 1)[1])
                if ek in era_boost:
                    era_boost[ek] = max(era_boost[ek], float(v))
                    has_era_sig = True
        if has_era_sig:
            weights_list = [
                (e, era_prior[e] * (1.0 + 3.0 * era_boost[e]))
                for e in ("18c", "19c", "20c_21c")
                if era_styles.get(e) or (e == "20c_21c" and modern_preset_names)
            ]
            tot = sum(w for _, w in weights_list)
            if tot > 0.0:
                u = rng.random() * tot
                acc = 0.0
                for e, w in weights_list:
                    acc += w
                    if u <= acc:
                        target_era = e
                        break
    if target_era == "20c_21c":
        j_prob = float(max(0.0, min(1.0, jazz_leadsheet_prob)))
        if rng.random() < 0.60 and modern_preset_names:
            non_tablet = [m for m in modern_preset_names if m != "modern_tablet_stylus"]
            if "modern_tablet_stylus" in modern_preset_names and rng.random() < 0.06:
                return target_era, "modern_tablet_stylus", True
            if j_prob > 0.0 and rng.random() < j_prob:
                return target_era, "jazz_leadsheet", True
            return target_era, rng.choice(non_tablet or list(modern_preset_names)), True
        if j_prob > 0.0 and rng.random() < j_prob:
            return target_era, "jazz_leadsheet", True
        return target_era, rng.choice(era_styles["20c_21c"]), False
    if target_era == "19c":
        return target_era, rng.choice(era_styles["19c"]), False
    return target_era, rng.choice(era_styles["18c"]), False


def _select_hwsim_page_geometry(
    n_parts: int,
    rng: random.Random,
) -> Tuple[int, int, bool, int]:
    """Select (page_w, page_h, is_landscape, dpi_bucket) for hw_sim rendering.

    For ``n_parts <= 16``, preserves the exact standard 4-bucket A4 portrait/landscape
    geometry (30% landscape). For ``n_parts > 16`` (17..52-staff orchestral scores),
    automatically prefers tall A3/B4 portrait (65%) or larger A3/B4 landscape (35%)
    canvases so vertical ``staff_space_px`` remains legible without OOM.
    """
    is_orch_large = int(n_parts) > 16
    is_land = rng.random() < (0.35 if is_orch_large else 0.30)
    dpi_idx = rng.randrange(len(VARIANCE_V5_DPI_BUCKETS))
    dpi_bucket = VARIANCE_V5_DPI_BUCKETS[dpi_idx]
    if is_orch_large:
        page_w, page_h = (HWSIM_ORCH_LANDSCAPE_BASES if is_land else HWSIM_ORCH_PORTRAIT_BASES)[dpi_idx]
    else:
        page_w, page_h = (HWSIM_LANDSCAPE_BASES if is_land else HWSIM_PORTRAIT_BASES)[dpi_idx]
    return page_w, page_h, is_land, dpi_bucket


def render_hw_sim_page(
    score_entry: Dict[str, Any],
    out_png: Path,
    seed: int,
    draw_idx: int = 0,
    era_styles: Optional[Dict[str, List[str]]] = None,
    modern_preset_names: Optional[Tuple[str, ...]] = None,
    aser_bin: Path = DEFAULT_ASER_BIN,
    timeout_sec: float = DEFAULT_HWSIM_TIMEOUT_SEC,
    raise_on_timeout: bool = False,
    var10_weights: Optional[Dict[str, float]] = None,
    scorestroke_prob: float = 0.0,
    scorestroke_blend: float = 0.35,
    jazz_leadsheet_prob: float = 0.0,
    hwsim_max_parts: int = DEFAULT_HWSIM_MAX_PARTS,
) -> Optional[Dict[str, Any]]:
    """Render one randomized hw-score-sim clean_for_degrade page + exact canonical bekern + handoff_meta."""
    import bekern_canon as bc  # type: ignore
    import bekern_full as bf  # type: ignore
    from hw_score_sim import renderer as hw_renderer  # type: ignore
    from hw_score_sim.modern_presets import get_modern_preset  # type: ignore
    from hw_score_sim.musescore_compat import parse_score  # type: ignore
    from hw_score_sim.renderer import render_score_handwritten  # type: ignore
    from hw_score_sim.styles import get_style  # type: ignore

    t0 = time.perf_counter()
    score_path = Path(score_entry["path"])
    if not score_path.is_file():
        return None

    # Prevent duplicate internal assembly-serialize call inside hw_renderer
    hw_renderer._find_assembly_serialize_bin = lambda: None  # type: ignore[assignment]

    if era_styles is None or modern_preset_names is None:
        era_styles, modern_preset_names = _build_hwsim_style_pools()

    rng = random.Random(int(seed))
    target_era, style_name, is_modern_preset = _sample_hwsim_era_and_style(
        draw_idx,
        rng,
        era_styles,
        modern_preset_names,
        var10_weights=var10_weights,
        jazz_leadsheet_prob=jazz_leadsheet_prob,
    )

    try:
        parsed = parse_score(score_path)
        n_parts = len(parsed.parts)
        n_measures = int(parsed.num_measures)
        del parsed
    except Exception:
        return None
    eff_max_parts = max(1, int(hwsim_max_parts))
    if n_parts == 0 or n_parts > eff_max_parts or n_measures < 2:
        return None

    page_w, page_h, is_land, dpi_bucket = _select_hwsim_page_geometry(n_parts, rng)

    eff_style_name = style_name
    if is_modern_preset:
        try:
            style_obj = get_modern_preset(style_name, seed=int(seed), jitter=True)
        except KeyError:
            if style_name == "jazz_leadsheet":
                eff_style_name = "modern_fineliner_jazz"
                style_obj = get_modern_preset(eff_style_name, seed=int(seed), jitter=True)
            else:
                raise
    else:
        style_obj = get_style(style_name)

    style_dict = style_obj if isinstance(style_obj, dict) else {}
    is_tablet_style = bool(style_dict.get("is_tablet_stylus", False)) or (
        eff_style_name == "modern_tablet_stylus"
    )
    is_jazz_leadsheet = (
        (eff_style_name == "jazz_leadsheet")
        or (style_dict.get("modern_preset") == "jazz_leadsheet")
        or (style_dict.get("name") == "jazz_leadsheet")
    )
    is_exact_archetype = bool(style_dict.get("exact_archetype", False))
    is_dense_archival = bool(style_dict.get("dense_archival", False))
    is_hairline_ink = bool(style_dict.get("hairline_ink_mode"))
    ss_prob = float(max(0.0, min(1.0, scorestroke_prob)))
    ss_blend_cfg = float(max(0.0, min(1.0, scorestroke_blend)))
    use_scorestroke = bool(style_dict.get("use_scorestroke_vectors", False))
    eff_scorestroke_blend = (
        float(style_dict.get("scorestroke_blend", 0.0) or 0.0) if use_scorestroke else 0.0
    )
    if (
        ss_prob > 0.0
        and isinstance(style_obj, dict)
        and not is_tablet_style
        and not is_jazz_leadsheet
        and not is_exact_archetype
        and not is_dense_archival
        and not is_hairline_ink
    ):
        if rng.random() < ss_prob:
            style_obj["use_scorestroke_vectors"] = True
            style_obj["scorestroke_blend"] = ss_blend_cfg
            use_scorestroke = True
            eff_scorestroke_blend = ss_blend_cfg

    with tempfile.TemporaryDirectory(prefix="hwsim_jit_") as td:
        td_p = Path(td)
        tmp_png = td_p / f"hw_{seed}.png"
        gt = render_score_handwritten(
            score_path=score_path,
            style_name=style_obj,
            out_png=tmp_png,
            seed=int(seed),
            page_w=page_w,
            page_h=page_h,
            export_train_dir=td_p / "strips",
            substrate_mode="clean_for_degrade",
            max_parts=min(eff_max_parts, n_parts),
            omit_continuation_clefs_keys=(rng.random() < 0.25),
            allow_decorative_overlays=False,
        )

        if not tmp_png.is_file() or tmp_png.stat().st_size < 2048:
            return None

        nonblank = [s for s in gt.get("systems", []) if not s.get("is_blank_prerule")]
        if not nonblank:
            return None

        sp_vals: List[float] = []
        for s in nonblank:
            staves = s.get("staves") or []
            sys_sp = [
                float(st.get("staff_space_px", 0.0) or 0.0)
                for st in staves
                if isinstance(st, dict) and st.get("staff_space_px")
            ]
            if sys_sp:
                sp_vals.extend(sys_sp)
            elif s.get("staff_space_px"):
                sp_vals.append(float(s.get("staff_space_px", 0.0) or 0.0))
        min_sp_floor = 5.5 if n_parts > 16 else 6.5
        if sp_vals and min(sp_vals) < min_sp_floor:
            return None

        exports = {int(e["system_index"]): e for e in gt.get("train_exports", [])}
        bek_tmp = td_p / "bek"
        bek_tmp.mkdir(parents=True, exist_ok=True)
        sys_texts: List[str] = []

        for s_idx, s in enumerate(nonblank):
            if (time.perf_counter() - t0) > timeout_sec:
                if raise_on_timeout:
                    raise TimeoutError(f"hw_sim render timed out after {timeout_sec:.1f}s")
                return None
            k = int(s["system_index"])
            m0, m1 = int(s["measure_start"]), int(s["measure_end"])
            n_meas = max(1, m1 - m0)
            e = exports.get(k)
            if not e or not e.get("musicxml") or not Path(e["musicxml"]).is_file():
                return None
            try:
                raw = _emit_system_bekern_full(
                    xml_path=Path(e["musicxml"]),
                    start_m=1,
                    end_m=n_meas,
                    tmp_dir=bek_tmp,
                    stem=f"hw_{seed}_s{s_idx:02d}",
                    aser_bin=aser_bin,
                    timeout_sec=max(5.0, timeout_sec - (time.perf_counter() - t0)),
                )
            except subprocess.TimeoutExpired:
                if raise_on_timeout:
                    raise
                return None
            if not raw or not raw.startswith("<schema:full>"):
                return None
            if s_idx > 0:
                raw = raw[len("<schema:full>") :].lstrip()
            raw = unicodedata.normalize("NFC", bc.canonicalize_bekern_text(raw))
            if not raw:
                return None
            sys_texts.append(raw)

        full_page_bekern = " <sys> ".join(sys_texts)
        n_tokens = len(full_page_bekern.split())
        if n_tokens < 20 or n_tokens > 3900:
            return None

        try:
            enc = bf.encode_bekern_full_sequence(full_page_bekern, add_bos_eos=True)
        except Exception:
            return None
        if len(enc["music_ids"]) > 3950 or len(enc.get("text_ids", [])) > 3950:
            return None

        with Image.open(tmp_png) as im:
            w_out, h_out = im.size
        if w_out < 256 or h_out < 256:
            return None

        tmp_dest = out_png.with_suffix(".tmp.png")
        shutil.copy2(tmp_png, tmp_dest)
        os.replace(tmp_dest, out_png)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    handoff_meta = dict(gt.get("handoff_meta") or {})
    prose_boxes = gt.get("prose_boxes")
    hw_sys_spans = [[int(s["measure_start"]) + 1, int(s["measure_end"])] for s in nonblank]
    hw_page_span = [hw_sys_spans[0][0], hw_sys_spans[-1][1]] if hw_sys_spans else [0, 0]
    hw_page_measures = int(sum(max(0, em - sm + 1) for sm, em in hw_sys_spans))
    return _attach_micro_v6({
        "image_path": str(out_png),
        "bekern": full_page_bekern,
        "bekern_version": "full",
        "layer_mask": 15,
        "domain": "hw_sim",
        "renderer": "hw_sim",
        "work_id": str(score_entry.get("work_id", score_path.stem)),
        "source": str(score_entry.get("source", "catalog")),
        "era": str(handoff_meta.get("era") or target_era),
        "render_ms": round(elapsed_ms, 2),
        "prose_gt_boxes": list(prose_boxes) if prose_boxes is not None else None,
        "meta": {
            "is_already_aged": False,
            "jit_eligible": True,
            "substrate_mode": "clean_for_degrade",
            "capture": "clean",
            "capture_mode": "clean",
            "style_name": eff_style_name,
            "is_modern_preset": is_modern_preset,
            "target_era": target_era,
            "is_landscape": is_land,
            "dpi_bucket": dpi_bucket,
            "width_px": w_out,
            "height_px": h_out,
            "n_systems": len(hw_sys_spans),
            "system_measure_spans": hw_sys_spans,
            "page_measure_span": hw_page_span,
            "n_page_measures": hw_page_measures,
            "total_xml_measures": int(n_measures),
            "handoff_meta": handoff_meta,
            "seed": int(seed),
            "use_scorestroke_vectors": bool(use_scorestroke),
            "scorestroke_blend": float(eff_scorestroke_blend),
            "jazz_leadsheet": bool(is_jazz_leadsheet),
            "n_parts": int(n_parts),
            "hwsim_max_parts": int(eff_max_parts),
            "orch_large_page": bool(n_parts > 16),
        },
    })


def render_lilypond_page(
    score_entry: Dict[str, Any],
    out_png: Path,
    seed: int,
    aser_bin: Path = DEFAULT_ASER_BIN,
    timeout_sec: float = DEFAULT_LILYPOND_TIMEOUT_SEC,
    tools: Optional[Any] = None,
    raise_on_timeout: bool = False,
    fonts: Optional[Sequence[Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Render one randomized LilyPond 1-page score via ``jit_lilypond.render_musicxml_lilypond``.

    Supports arbitrary-length multi-page scores (e.g. PDMX, OpenScore Lieder, SATB vocal,
    piano sonatas) by slicing a staff-aware 1-page measure window ``[start_m, end_m]`` into a
    self-contained MusicXML before invoking ``musicxml2ly`` and ``assembly-serialize``.
    Enforces strict GT-safe 1-page parity (``max_pages=1`` on the exact same XML fed to
    ``assembly-serialize``) with one fast half-window retry if a dense slice overflows 1 page,
    and attaches canonical ``micro_v6`` provenance.
    """
    import bekern_canon as bc  # type: ignore
    import bekern_full as bf  # type: ignore
    import jit_lilypond  # type: ignore

    t0 = time.perf_counter()
    resolved_tools = tools if tools is not None else detect_lilypond_tools(probe_version=False)
    if resolved_tools is None:
        return None

    score_path = Path(score_entry["path"])
    if not score_path.is_file():
        return None

    with tempfile.TemporaryDirectory(prefix="ly_jit_wrap_") as td:
        td_p = Path(td)
        if score_path.suffix.lower() == ".mxl":
            xml_path = _extract_mxl_to_xml(score_path, td_p)
            if xml_path is None:
                return None
        else:
            xml_path = score_path

        total_xml_measures, total_staves = jit_lilypond.inspect_musicxml_structure(xml_path)
        if total_xml_measures < 2 or total_staves > 52:
            return None

        style = jit_lilypond.sample_lilypond_style(seed=int(seed), fonts=fonts)
        if total_staves > 12:
            import dataclasses

            # Ensure tall portrait conductor sheet when >16 staves sample a compact/landscape preset
            if total_staves > 16 and (style.is_landscape or float(style.height_mm) < 275.0):
                style = dataclasses.replace(
                    style,
                    paper_preset="B4",
                    paper_size="b4",
                    width_mm=250.0,
                    height_mm=353.0,
                    is_landscape=False,
                )
            avail_mm = max(
                120.0,
                float(style.height_mm)
                - float(style.margin_top_mm)
                - float(style.margin_bottom_mm)
                - 18.0,
            )
            max_fit_pt = avail_mm / float(total_staves)
            stave_cap_pt = 20.0 * (12.0 / float(total_staves)) ** 0.55
            scaled_pt = round(max(6.0, min(float(style.staff_size), max_fit_pt, stave_cap_pt)), 2)
            if scaled_pt < float(style.staff_size):
                style = dataclasses.replace(style, staff_size=scaled_pt)
        start_m, end_m = jit_lilypond.choose_lilypond_measure_window(
            total_measures=total_xml_measures,
            total_staves=total_staves,
            seed=int(seed),
            staff_size=style.staff_size,
            height_mm=style.height_mm,
        )

        lp_extra_kwargs: Dict[str, Any] = {}
        if raise_on_timeout:
            lp_extra_kwargs["raise_on_timeout"] = True

        res: Optional[Dict[str, Any]] = None
        render_xml: Optional[Path] = None
        window_measures = end_m - start_m + 1

        for attempt in range(2):
            cur_end = end_m if attempt == 0 else min(end_m, start_m + max(4, window_measures // 2) - 1)
            cur_win = cur_end - start_m + 1
            if start_m > 1 or cur_end < total_xml_measures:
                sliced_p = td_p / f"slice_a{attempt}.musicxml"
                render_xml = jit_lilypond.slice_musicxml_measures(xml_path, start_m, cur_end, sliced_p)
                if render_xml is None:
                    return None
            else:
                render_xml = xml_path

            rem = float(timeout_sec) - (time.perf_counter() - t0)
            if rem < 4.0:
                break
            m2l_to = max(4.0, min(rem, max(20.0, rem * 0.50)))
            ly_to = rem
            ly_out_dir = td_p / f"pages_a{attempt}"
            res = jit_lilypond.render_musicxml_lilypond(
                render_xml,
                seed=int(seed),
                out_dir=ly_out_dir,
                max_pages=1,
                musicxml2ly_timeout_sec=m2l_to,
                lilypond_timeout_sec=ly_to,
                tools=resolved_tools,
                style_override=style,
                **lp_extra_kwargs,
            )
            if res and int(res.get("n_pages", 0)) == 1 and res.get("page_paths"):
                end_m = cur_end
                window_measures = cur_win
                break
            # Retry once with half the measures if dense notation overflowed 1 page
            if cur_win <= 4 or (float(timeout_sec) - (time.perf_counter() - t0)) < 8.0:
                res = None
                break
            res = None

        if not res or render_xml is None or int(res.get("n_pages", 0)) != 1 or not res.get("page_paths"):
            return None

        page_png = Path(res["page_paths"][0])
        if not page_png.is_file():
            return None

        raw_spans = res.get("system_measure_spans")
        if not raw_spans or not isinstance(raw_spans, list):
            return None
        spans: List[Tuple[int, int]] = []
        for sp in raw_spans:
            if not isinstance(sp, (list, tuple)) or len(sp) != 2:
                return None
            spans.append((int(sp[0]), int(sp[1])))
        if spans[0][0] == 0:
            spans = [(sm + 1, em + 1) for sm, em in spans]
        if spans[0][0] != 1 or spans[-1][1] != window_measures:
            return None
        for i_sp, (sm, em) in enumerate(spans):
            if sm > em:
                return None
            if i_sp > 0 and sm != spans[i_sp - 1][1] + 1:
                return None

        sys_texts: List[str] = []
        for s_idx, (sm, em) in enumerate(spans):
            try:
                raw = _emit_system_bekern_full(
                    xml_path=render_xml,
                    start_m=sm,
                    end_m=em,
                    tmp_dir=td_p,
                    stem=f"ly_{seed}_s{s_idx:02d}",
                    aser_bin=aser_bin,
                    timeout_sec=max(5.0, float(timeout_sec) - (time.perf_counter() - t0)),
                )
            except subprocess.TimeoutExpired:
                if raise_on_timeout:
                    raise
                return None
            if not raw or not raw.startswith("<schema:full>"):
                return None
            if s_idx > 0:
                raw = raw[len("<schema:full>") :].lstrip()
            raw = unicodedata.normalize("NFC", bc.canonicalize_bekern_text(raw))
            if not raw:
                return None
            sys_texts.append(raw)
        if not sys_texts:
            return None
        full_page_bekern = " <sys> ".join(sys_texts)
        n_tokens = len(full_page_bekern.split())
        if n_tokens < 20 or n_tokens > 3900:
            return None

        try:
            enc = bf.encode_bekern_full_sequence(full_page_bekern, add_bos_eos=True)
        except Exception:
            return None
        if len(enc["music_ids"]) > 3950 or len(enc.get("text_ids", [])) > 3950:
            return None

        out_png.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = out_png.with_suffix(".tmp.png")
        shutil.copy2(page_png, tmp_dest)
        os.replace(tmp_dest, out_png)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ly_meta = dict(res.get("meta") or {})
    ly_meta.update(
        {
            "is_already_aged": False,
            "jit_eligible": True,
            "capture": "clean",
            "capture_mode": "clean",
            "engraver": "lilypond",
            "page_index": 1,
            "n_pages": 1,
            "n_systems": len(spans),
            "system_measure_spans": [[int(sm), int(em)] for sm, em in spans],
            "slice_measures": [int(start_m), int(end_m)],
            "total_xml_measures": int(total_xml_measures),
            "seed": int(seed),
        }
    )
    return _attach_micro_v6(
        {
            "image_path": str(out_png),
            "bekern": full_page_bekern,
            "bekern_version": "full",
            "layer_mask": 15,
            "domain": "printed",
            "renderer": "lilypond",
            "work_id": str(score_entry.get("work_id", score_path.stem)),
            "source": str(score_entry.get("source", "catalog")),
            "era": str(score_entry.get("era", "unknown")),
            "render_ms": round(elapsed_ms, 2),
            "meta": ly_meta,
        }
    )


def _parse_musescore_system_breaks(
    mxl_path: Path,
    aser_bin: Path,
    timeout_sec: float = 20.0,
) -> Tuple[Optional[Dict[int, List[Tuple[int, int]]]], int]:
    """Run ``assembly-serialize system-breaks`` on MuseScore-exported MusicXML."""
    try:
        proc = subprocess.run(
            [str(aser_bin), "system-breaks", "--input", str(mxl_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=max(2.0, float(timeout_sec)),
        )
    except Exception:
        return None, 0
    if proc.returncode != 0:
        return None, 0
    try:
        arr = json.loads(proc.stdout)
    except Exception:
        return None, 0
    if not isinstance(arr, list) or not arr:
        return None, 0

    pages_map: Dict[int, List[Tuple[int, int]]] = collections.defaultdict(list)
    total = 0
    for item in arr:
        pg = int(item.get("page", 1))
        m_start = int(item.get("first_measure") or item.get("start_measure") or item.get("start") or 0)
        m_end = int(item.get("last_measure") or item.get("end_measure") or item.get("end") or 0)
        if m_start < 1 or m_end < m_start:
            return None, 0
        pages_map[pg].append((m_start, m_end))
        total += m_end - m_start + 1
    return dict(pages_map), total


def render_musescore_batch(
    score_entries: Sequence[Dict[str, Any]],
    temp_dir: Path,
    seed: int,
    aser_bin: Path = DEFAULT_ASER_BIN,
    timeout_sec: float = DEFAULT_MUSESCORE_BATCH_TIMEOUT_SEC,
    musescore_bin: Optional[Union[str, Path]] = None,
    raise_on_timeout: bool = False,
) -> List[Dict[str, Any]]:
    """Render a micro-batch of scores via ``jit_musescore.render_batch_musescore`` with exact GT parity."""
    import bekern_canon as bc  # type: ignore
    import bekern_full as bf  # type: ignore
    import jit_musescore  # type: ignore

    if not score_entries:
        return []
    ms_bin = detect_musescore_bin(musescore_bin)
    if ms_bin is None:
        return []

    t0 = time.perf_counter()
    rng = random.Random(int(seed))
    produced: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="ms_jit_wrap_") as td:
        td_p = Path(td)
        ms_out_dir = td_p / "ms_out"
        try:
            batch_results = jit_musescore.render_batch_musescore(
                items=list(score_entries),
                seed=int(seed),
                out_dir=ms_out_dir,
                batch_size=len(score_entries),
                musescore_bin=ms_bin,
                export_musicxml=True,
                timeout_sec=max(45.0, float(timeout_sec)),
            )
        except Exception:
            return []

        if raise_on_timeout and any(
            isinstance(r, dict) and bool(r.get("timed_out")) for r in batch_results
        ):
            raise TimeoutError(f"musescore batch timed out after {max(45.0, float(timeout_sec)):.1f}s")

        bek_tmp = td_p / "bek"
        bek_tmp.mkdir(parents=True, exist_ok=True)

        for idx, (entry, res) in enumerate(zip(score_entries, batch_results)):
            if not res or not res.get("ok"):
                continue
            pages = list(res.get("pages") or [])
            page_sizes = list(res.get("page_sizes") or [])
            mxl_str = res.get("musicxml_path")
            if not pages or not mxl_str:
                continue
            re_xml = Path(mxl_str)
            if not re_xml.is_file():
                continue

            total_xml_m = _count_xml_measures(re_xml)
            if total_xml_m < 2:
                continue

            pages_map, sb_total_m = _parse_musescore_system_breaks(
                re_xml, aser_bin=aser_bin, timeout_sec=20.0
            )
            if pages_map is None or len(pages) != len(pages_map) or sb_total_m != total_xml_m:
                continue

            sorted_pgs = sorted(pages_map.keys())
            pos_i = rng.randrange(len(sorted_pgs))
            chosen_pg_num = sorted_pgs[pos_i]
            chosen_png_src = Path(pages[pos_i])
            if not chosen_png_src.is_file():
                continue

            spans = pages_map[chosen_pg_num]
            sys_texts: List[str] = []
            ok_sys = True
            for s_idx, (sm, em) in enumerate(spans):
                raw = _emit_system_bekern_full(
                    xml_path=re_xml,
                    start_m=sm,
                    end_m=em,
                    tmp_dir=bek_tmp,
                    stem=f"ms_{seed}_{idx}_p{chosen_pg_num}_s{s_idx:02d}",
                    aser_bin=aser_bin,
                    timeout_sec=15.0,
                )
                if not raw or not raw.startswith("<schema:full>"):
                    ok_sys = False
                    break
                if s_idx > 0:
                    raw = raw[len("<schema:full>") :].lstrip()
                raw = unicodedata.normalize("NFC", bc.canonicalize_bekern_text(raw))
                if not raw:
                    ok_sys = False
                    break
                sys_texts.append(raw)
            if not ok_sys or not sys_texts:
                continue

            full_page_bekern = " <sys> ".join(sys_texts)
            n_tokens = len(full_page_bekern.split())
            if n_tokens < 20 or n_tokens > 3900:
                continue

            enc = bf.encode_bekern_full_sequence(full_page_bekern, add_bos_eos=True)
            if len(enc["music_ids"]) > 3950 or len(enc.get("text_ids", [])) > 3950:
                continue

            w_out, h_out = page_sizes[pos_i] if pos_i < len(page_sizes) else (0, 0)
            if w_out < 256 or h_out < 256:
                with Image.open(chosen_png_src) as im:
                    w_out, h_out = im.size
            if w_out < 256 or h_out < 256:
                continue

            temp_dir.mkdir(parents=True, exist_ok=True)
            out_png = temp_dir / f"jit_ms_{seed}_{idx}_{uuid.uuid4().hex[:8]}.png"
            tmp_dest = out_png.with_suffix(".tmp.png")
            shutil.copy2(chosen_png_src, tmp_dest)
            os.replace(tmp_dest, out_png)

            style_dict = dict(res.get("style") or {})
            ms_per_page = res.get("ms_per_page")
            item_ms = float(ms_per_page) if ms_per_page is not None else (time.perf_counter() - t0) * 1000.0
            score_path = Path(entry["path"])
            produced.append(
                _attach_micro_v6(
                    {
                        "image_path": str(out_png),
                        "bekern": full_page_bekern,
                        "bekern_version": "full",
                        "layer_mask": 15,
                        "domain": "printed",
                        "renderer": "musescore",
                        "work_id": str(entry.get("work_id", score_path.stem)),
                        "source": str(entry.get("source", "catalog")),
                        "era": str(entry.get("era", "unknown")),
                        "render_ms": round(item_ms, 2),
                        "meta": {
                            "is_already_aged": False,
                            "jit_eligible": True,
                            "capture": "clean",
                            "capture_mode": "clean",
                            "engraver": "musescore",
                            "font": str(style_dict.get("music_font", "")),
                            "text_font": str(style_dict.get("body_font", "")),
                            "archetype": str(style_dict.get("archetype", "")),
                            "page_preset": str(style_dict.get("page_preset", "")),
                            "dpi_bucket": int(res.get("dpi", 250)),
                            "page_index": int(pos_i + 1),
                            "n_pages": len(pages),
                            "n_systems": len(spans),
                            "system_measure_spans": [[int(sm), int(em)] for sm, em in spans],
                            "page_measure_span": [int(spans[0][0]), int(spans[-1][1])],
                            "n_page_measures": int(sum(int(em) - int(sm) + 1 for sm, em in spans)),
                            "total_xml_measures": int(total_xml_m),
                            "width_px": int(w_out),
                            "height_px": int(h_out),
                            "hide_empty_staves_sanitized": bool(res.get("hide_empty_staves_sanitized", False)),
                            "style": style_dict,
                            "seed": int(seed),
                        },
                    }
                )
            )

    return produced


def render_musescore_page(
    score_entry: Dict[str, Any],
    out_png: Path,
    seed: int,
    aser_bin: Path = DEFAULT_ASER_BIN,
    timeout_sec: float = DEFAULT_MUSESCORE_PAGE_TIMEOUT_SEC,
    musescore_bin: Optional[Union[str, Path]] = None,
) -> Optional[Dict[str, Any]]:
    """Single-score convenience wrapper around ``render_musescore_batch``."""
    with tempfile.TemporaryDirectory(prefix="ms_jit_one_") as td:
        items = render_musescore_batch(
            score_entries=[score_entry],
            temp_dir=Path(td),
            seed=seed,
            aser_bin=aser_bin,
            timeout_sec=timeout_sec,
            musescore_bin=musescore_bin,
        )
        if not items:
            return None
        item = items[0]
        src_png = Path(item["image_path"])
        if not src_png.is_file():
            return None
        out_png.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = out_png.with_suffix(".tmp.png")
        shutil.copy2(src_png, tmp_dest)
        os.replace(tmp_dest, out_png)
        item["image_path"] = str(out_png)
        return item


RENDERER_HOOKS: Dict[str, Callable[..., Optional[Dict[str, Any]]]] = {
    "verovio": render_verovio_page,
    "lilypond": render_lilypond_page,
    "musescore": render_musescore_page,
    "hw_sim": render_hw_sim_page,
}


def _load_stratified_catalog(
    catalog_path: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load catalog into (verovio_pool, hwsim_pool) with source-balanced sampling lists."""
    vrv_by_src: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    hw_by_src: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)

    with catalog_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            row = json.loads(ln)
            fmt = str(row.get("format", "")).lower()
            src = str(row.get("source", "unknown"))
            if fmt in VEROVIO_COMPAT_FORMATS:
                vrv_by_src[src].append(row)
            if fmt in HWSIM_COMPAT_FORMATS:
                hw_by_src[src].append(row)

    def _flatten_capped(by_src: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        # Cap monophonic folk tune domination (zenodo_thesession) so polyphonic scores stay well-represented
        out: List[Dict[str, Any]] = []
        non_folk = sum(len(v) for k, v in by_src.items() if "thesession" not in k)
        folk_cap = max(500, int(non_folk * 0.12))
        for k, rows in by_src.items():
            if "thesession" in k and len(rows) > folk_cap:
                out.extend(rows[:folk_cap])
            else:
                out.extend(rows)
        return out

    return _flatten_capped(vrv_by_src), _flatten_capped(hw_by_src)


ORCH_STACK_COMPAT_FORMATS = frozenset(("musicxml", "mxl", "xml"))


def _build_orch_stack_donor_pools(
    pool: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partition MusicXML/MXL pool rows into ``(orch_priority_donors, poly_donors)``."""
    xml_rows: List[Dict[str, Any]] = []
    orch_priority: List[Dict[str, Any]] = []
    poly_donors: List[Dict[str, Any]] = []
    for row in pool:
        fmt = str(row.get("format", "")).lower()
        if fmt not in ORCH_STACK_COMPAT_FORMATS:
            continue
        xml_rows.append(row)
        n_st = int(row.get("n_staves") or row.get("n_parts") or 0)
        src_lo = str(row.get("source", "")).lower()
        tier_lo = str(row.get("tier", "")).lower()
        is_orch = (
            n_st >= 6
            or any(k in src_lo for k in ("orch", "symph", "band", "choir"))
            or ("orch" in tier_lo or "band" in tier_lo)
        )
        if is_orch:
            orch_priority.append(row)
        if is_orch or n_st >= 4:
            poly_donors.append(row)
    if len(poly_donors) < 2 and len(xml_rows) >= 2:
        poly_donors = xml_rows
    return orch_priority, poly_donors


def _maybe_build_orch_stacked_entry(
    rng: random.Random,
    donor_pools: Tuple[Sequence[Dict[str, Any]], Sequence[Dict[str, Any]]],
    tmp_dir: Path,
    seed: int,
    target_parts_range: Tuple[int, int] = DEFAULT_ORCH_STACK_PARTS_RANGE,
    max_candidates: int = 8,
) -> Optional[Dict[str, Any]]:
    """Deterministically stack 2+ MusicXML donors into a 20-52-staff temporary MusicXML entry.

    Returns ``None`` on any missing/incompatible donor pool so callers fall back safely.
    """
    orch_priority, poly_donors = donor_pools
    if len(poly_donors) < 2 and len(orch_priority) < 2:
        return None

    cand_rows: List[Dict[str, Any]] = []
    seen_paths: set[str] = set()

    def _draw_from(src_pool: Sequence[Dict[str, Any]], k_goal: int) -> None:
        if not src_pool or k_goal <= 0:
            return
        max_tries = min(len(src_pool) * 2, k_goal * 4)
        for _ in range(max_tries):
            if len(cand_rows) >= max_candidates:
                break
            row = src_pool[rng.randrange(len(src_pool))]
            p_str = str(row.get("path", ""))
            if not p_str or p_str in seen_paths:
                continue
            p = Path(p_str)
            if not p.is_file():
                continue
            seen_paths.add(p_str)
            cand_rows.append(row)
            if len(cand_rows) >= k_goal:
                break

    if orch_priority:
        _draw_from(orch_priority, min(max_candidates, max(4, max_candidates - 2)))
    if len(cand_rows) < max_candidates and poly_donors:
        _draw_from(poly_donors, max_candidates)
    if len(cand_rows) < 2:
        return None

    min_p = max(1, int(target_parts_range[0]))
    max_p = max(min_p, int(target_parts_range[1]))
    try:
        import jit_orch_stacker  # type: ignore

        xml_str, meta = jit_orch_stacker.stack_orchestral_musicxml(
            [r["path"] for r in cand_rows],
            seed=int(seed),
            target_parts_range=(min_p, max_p),
        )
    except Exception:
        return None

    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_xml = tmp_dir / f"orch_stack_{int(seed)}_{uuid.uuid4().hex[:8]}.musicxml"
    out_xml.write_text(xml_str, encoding="utf-8")

    eras = [str(r.get("era", "")).strip() for r in cand_rows if str(r.get("era", "")).strip() not in ("", "unknown")]
    eff_era = eras[0] if eras else "unknown"
    return {
        "path": str(out_xml),
        "format": "musicxml",
        "work_id": f"orchstack_{int(seed)}",
        "source": "jit_orch_stacker",
        "era": eff_era,
        "n_staves": int(meta.get("n_staves", 0)),
        "n_parts": int(meta.get("n_parts", 0)),
        "tier": "T6_large_band_orch",
        "orch_stack_meta": meta,
    }


def _attach_orch_stack_meta(item: Dict[str, Any], stacked_entry: Dict[str, Any]) -> Dict[str, Any]:
    """Propagate ``jit_orch_stacker`` provenance and stave counts onto rendered item metadata."""
    stack_meta = stacked_entry.get("orch_stack_meta")
    if isinstance(stack_meta, dict):
        meta = item.setdefault("meta", {})
        if isinstance(meta, dict):
            meta["orch_stack"] = dict(stack_meta)
            meta["n_staves"] = int(stack_meta.get("n_staves") or stacked_entry.get("n_staves") or 0)
            meta["n_parts"] = int(stack_meta.get("n_parts") or stacked_entry.get("n_parts") or 0)
    return item


def _build_symbol_soup_entry(
    rng: random.Random,
    tmp_dir: Path,
    seed: int,
) -> Optional[Dict[str, Any]]:
    """Synthesize one grammar-valid ``symbol_soup`` MusicXML score into ``tmp_dir``."""
    try:
        import jit_symbol_soup  # type: ignore

        xml_str, meta = jit_symbol_soup.generate_symbol_soup_musicxml(
            random.Random(int(seed) ^ 0x500F1337),
            include_jazz_chords=True,
        )
    except Exception:
        return None
    if not xml_str:
        return None
    out_xml = tmp_dir / f"symbol_soup_{int(seed)}_{uuid.uuid4().hex[:8]}.musicxml"
    try:
        out_xml.write_text(xml_str, encoding="utf-8")
    except Exception:
        return None
    return {
        "path": str(out_xml),
        "format": "musicxml",
        "source": "jit_symbol_soup",
        "era": "20c_21c",
        "n_parts": int(meta.get("n_staves", 1)),
        "n_staves": int(meta.get("n_staves", 1)),
        "n_measures": int(meta.get("n_bars", 8)),
        "symbol_soup_meta": meta,
    }


def _attach_symbol_soup_meta(item: Dict[str, Any], soup_entry: Dict[str, Any]) -> Dict[str, Any]:
    """Propagate ``jit_symbol_soup`` provenance & sampled feature metadata onto rendered item."""
    soup_meta = soup_entry.get("symbol_soup_meta")
    if isinstance(soup_meta, dict):
        meta = item.setdefault("meta", {})
        if isinstance(meta, dict):
            meta["symbol_soup"] = dict(soup_meta)
            if soup_meta.get("n_staves"):
                meta["n_staves"] = int(soup_meta["n_staves"])
                meta["n_parts"] = int(soup_meta["n_staves"])
    return item


def select_symbol_soup_renderer(
    rng: random.Random,
    *,
    allow_hw: bool,
    allow_verovio: bool,
    allow_musescore: bool,
) -> Optional[str]:
    """Select renderer for a ``symbol_soup`` sample (~45% hw_sim, ~35% verovio, ~20% musescore)."""
    weights: Dict[str, float] = {}
    if allow_hw:
        weights["hw_sim"] = float(SYMBOL_SOUP_RENDERER_WEIGHTS["hw_sim"])
    if allow_verovio:
        weights["verovio"] = float(SYMBOL_SOUP_RENDERER_WEIGHTS["verovio"])
    if allow_musescore:
        weights["musescore"] = float(SYMBOL_SOUP_RENDERER_WEIGHTS["musescore"])
    elif allow_verovio:
        # Shift musescore share into verovio when musescore binary is unavailable
        weights["verovio"] += float(SYMBOL_SOUP_RENDERER_WEIGHTS["musescore"])
    if not weights:
        return None
    total = sum(weights.values())
    if total <= 0.0:
        return next(iter(weights.keys()))
    u = rng.random() * total
    acc = 0.0
    items = list(weights.items())
    for name, w in items[:-1]:
        acc += w
        if u < acc:
            return name
    return items[-1][0]


_RE_XML_TAB_CLEF = re.compile(r"<sign>\s*TAB\s*</sign>", flags=re.IGNORECASE)


def _entry_has_tab_clef(score_entry: Dict[str, Any]) -> bool:
    """Return True if ``score_entry`` contains a MusicXML Guitar TAB staff (``<sign>TAB</sign>``)."""
    soup_meta = score_entry.get("symbol_soup_meta")
    if isinstance(soup_meta, dict):
        clefs = soup_meta.get("clefs") or ()
        feats = soup_meta.get("features") or ()
        if any("tab" in str(c).lower() for c in clefs) or any("tab" in str(f).lower() for f in feats):
            return True
    p_str = score_entry.get("path")
    if p_str:
        p = Path(p_str)
        if p.is_file() and p.suffix.lower() in (".musicxml", ".xml"):
            try:
                if _RE_XML_TAB_CLEF.search(p.read_text(encoding="utf-8", errors="ignore")):
                    return True
            except Exception:
                pass
    return False


def _render_symbol_soup_item(
    *,
    rng: random.Random,
    out_png: Path,
    draw_seed: int,
    draw_idx: int,
    aser_bin: Path,
    timeout_sec: float,
    allow_hw: bool,
    allow_verovio: bool,
    allow_musescore: bool,
    era_styles: Optional[Dict[str, List[str]]],
    modern_preset_names: Optional[Tuple[str, ...]],
    ms_bin: Optional[Path],
    var10_weights: Optional[Dict[str, float]] = None,
    sym_perturb_prob: float = 0.0,
    enable_v64_perturb: bool = False,
    hwsim_scorestroke_prob: float = 0.0,
    hwsim_scorestroke_blend: float = 0.35,
    hwsim_jazz_leadsheet_prob: float = 0.0,
    hwsim_max_parts: int = DEFAULT_HWSIM_MAX_PARTS,
    timeout_events: Optional[List[str]] = None,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Generate and render one ``symbol_soup`` item across hw_sim (~45%), verovio (~35%), musescore (~20%)."""
    chosen = select_symbol_soup_renderer(
        rng,
        allow_hw=allow_hw,
        allow_verovio=allow_verovio,
        allow_musescore=bool(allow_musescore and ms_bin is not None),
    )
    if chosen is None:
        return None, False

    used_fallback = False
    track_timeouts = timeout_events is not None
    vrv_kwargs: Dict[str, Any] = {}
    if float(sym_perturb_prob) > 0.0:
        vrv_kwargs["sym_perturb_prob"] = float(sym_perturb_prob)
    if bool(enable_v64_perturb):
        vrv_kwargs["enable_v64_perturb"] = True
    if track_timeouts:
        vrv_kwargs["raise_on_timeout"] = True

    with tempfile.TemporaryDirectory(prefix="symbol_soup_") as soup_td:
        soup_entry = _build_symbol_soup_entry(rng=rng, tmp_dir=Path(soup_td), seed=draw_seed)
        if soup_entry is None:
            return None, False

        has_tab = _entry_has_tab_clef(soup_entry)
        # Verovio produces detached floating stems & [Error] Adding 'artic' to a 'tabGrp'
        # on MusicXML TAB staves; route TAB scores to MuseScore or hw_sim instead.
        if has_tab and chosen == "verovio":
            if allow_musescore and ms_bin is not None:
                chosen = "musescore"
            elif allow_hw:
                chosen = "hw_sim"
            else:
                return None, False

        def _try_hw_sim() -> Optional[Dict[str, Any]]:
            try:
                return render_hw_sim_page(
                    score_entry=soup_entry,
                    out_png=out_png,
                    seed=draw_seed,
                    draw_idx=draw_idx,
                    era_styles=era_styles,
                    modern_preset_names=modern_preset_names,
                    aser_bin=aser_bin,
                    timeout_sec=max(DEFAULT_HWSIM_TIMEOUT_SEC, float(timeout_sec)),
                    raise_on_timeout=track_timeouts,
                    var10_weights=var10_weights,
                    scorestroke_prob=hwsim_scorestroke_prob,
                    scorestroke_blend=hwsim_scorestroke_blend,
                    jazz_leadsheet_prob=max(0.25, float(hwsim_jazz_leadsheet_prob)),
                    hwsim_max_parts=hwsim_max_parts,
                )
            except (TimeoutError, subprocess.TimeoutExpired):
                if timeout_events is not None:
                    timeout_events.append("hw_sim")
                return None
            except Exception:
                return None

        item: Optional[Dict[str, Any]] = None
        if chosen == "hw_sim":
            item = _try_hw_sim()
        elif chosen == "musescore" and ms_bin is not None:
            try:
                item = render_musescore_page(
                    score_entry=soup_entry,
                    out_png=out_png,
                    seed=draw_seed,
                    aser_bin=aser_bin,
                    timeout_sec=max(DEFAULT_MUSESCORE_PAGE_TIMEOUT_SEC, float(timeout_sec)),
                    musescore_bin=ms_bin,
                )
            except (TimeoutError, subprocess.TimeoutExpired):
                if timeout_events is not None:
                    timeout_events.append("musescore")
                item = None
            except Exception:
                item = None
            if item is None and has_tab and allow_hw:
                used_fallback = True
                item = _try_hw_sim()
            elif item is None and (not has_tab) and allow_verovio:
                used_fallback = True
                try:
                    item = render_verovio_page(
                        score_entry=soup_entry,
                        out_png=out_png,
                        seed=draw_seed,
                        aser_bin=aser_bin,
                        timeout_sec=max(DEFAULT_VEROVIO_TIMEOUT_SEC, float(timeout_sec)),
                        **vrv_kwargs,
                    )
                except (TimeoutError, subprocess.TimeoutExpired):
                    if timeout_events is not None:
                        timeout_events.append("verovio")
                    item = None
                except Exception:
                    item = None
        else:
            try:
                item = render_verovio_page(
                    score_entry=soup_entry,
                    out_png=out_png,
                    seed=draw_seed,
                    aser_bin=aser_bin,
                    timeout_sec=max(DEFAULT_VEROVIO_TIMEOUT_SEC, float(timeout_sec)),
                    **vrv_kwargs,
                )
            except (TimeoutError, subprocess.TimeoutExpired):
                if timeout_events is not None:
                    timeout_events.append("verovio")
                item = None
            except Exception:
                item = None

        if item is not None:
            item = _attach_symbol_soup_meta(item, soup_entry)
        return item, used_fallback


def _dispatch_printed_item(
    rng: random.Random,
    printed_weights: Dict[str, float],
    vrv_pool: Sequence[Dict[str, Any]],
    ms_pool: Sequence[Dict[str, Any]],
    ms_buffer: List[Dict[str, Any]],
    temp_dir: Path,
    out_png: Path,
    draw_seed: int,
    aser_bin: Path,
    timeout_sec: float,
    *,
    lp_tools: Optional[Any] = None,
    lp_fonts: Optional[Sequence[Any]] = None,
    ms_bin: Optional[Path] = None,
    musescore_batch_size: int = DEFAULT_MUSESCORE_BATCH_SIZE,
    forced_verovio_fallback: bool = False,
    sym_perturb_prob: float = 0.0,
    enable_v64_perturb: bool = False,
    timeout_events: Optional[List[str]] = None,
    vrv_cdf: Optional[List[float]] = None,
    ms_cdf: Optional[List[float]] = None,
    orch_stack_prob: float = 0.0,
    orch_donor_pools: Optional[Tuple[Sequence[Dict[str, Any]], Sequence[Dict[str, Any]]]] = None,
    orch_stack_parts_range: Tuple[int, int] = DEFAULT_ORCH_STACK_PARTS_RANGE,
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """Dispatch one printed JIT render across verovio/lilypond/musescore with graceful fallback to verovio.

    Returns ``(item_or_none, used_fallback_to_verovio)``.
    If ``timeout_events`` is provided, appends the renderer name whenever a timeout occurs.
    """
    chosen = select_printed_renderer(rng, printed_weights)
    used_fallback = bool(forced_verovio_fallback)
    item: Optional[Dict[str, Any]] = None
    track_timeouts = timeout_events is not None
    vrv_kwargs: Dict[str, Any] = {}
    if float(sym_perturb_prob) > 0.0:
        vrv_kwargs["sym_perturb_prob"] = float(sym_perturb_prob)
    if bool(enable_v64_perturb):
        vrv_kwargs["enable_v64_perturb"] = True
    if track_timeouts:
        vrv_kwargs["raise_on_timeout"] = True

    vrv_timeout = max(DEFAULT_VEROVIO_TIMEOUT_SEC, float(timeout_sec))

    if (
        float(orch_stack_prob) > 0.0
        and orch_donor_pools is not None
        and rng.random() < float(max(0.0, min(1.0, orch_stack_prob)))
    ):
        with tempfile.TemporaryDirectory(prefix="orch_stack_pr_") as stack_td:
            stacked_entry = _maybe_build_orch_stacked_entry(
                rng=rng,
                donor_pools=orch_donor_pools,
                tmp_dir=Path(stack_td),
                seed=draw_seed,
                target_parts_range=orch_stack_parts_range,
            )
            if stacked_entry is not None:
                if chosen == "lilypond" and lp_tools is not None:
                    lp_kwargs_s: Dict[str, Any] = {}
                    if track_timeouts:
                        lp_kwargs_s["raise_on_timeout"] = True
                    if lp_fonts is not None:
                        lp_kwargs_s["fonts"] = lp_fonts
                    try:
                        item = render_lilypond_page(
                            score_entry=stacked_entry,
                            out_png=out_png,
                            seed=draw_seed,
                            aser_bin=aser_bin,
                            timeout_sec=max(35.0, float(timeout_sec)),
                            tools=lp_tools,
                            **lp_kwargs_s,
                        )
                    except (TimeoutError, subprocess.TimeoutExpired):
                        if timeout_events is not None:
                            timeout_events.append("lilypond")
                        item = None
                    except Exception:
                        item = None
                    if item is None:
                        used_fallback = True
                if item is None:
                    try:
                        item = render_verovio_page(
                            score_entry=stacked_entry,
                            out_png=out_png,
                            seed=draw_seed,
                            aser_bin=aser_bin,
                            timeout_sec=vrv_timeout,
                            **vrv_kwargs,
                        )
                    except (TimeoutError, subprocess.TimeoutExpired):
                        if timeout_events is not None:
                            timeout_events.append("verovio")
                        item = None
                    except Exception:
                        item = None
                if item is not None:
                    return _attach_orch_stack_meta(item, stacked_entry), used_fallback

    if chosen == "lilypond":
        entry = _sample_pool_entry(rng, vrv_pool, vrv_cdf)
        lp_kwargs: Dict[str, Any] = {}
        if track_timeouts:
            lp_kwargs["raise_on_timeout"] = True
        if lp_fonts is not None:
            lp_kwargs["fonts"] = lp_fonts
        lp_timed_out = False
        max_lp_tries = 2 if len(vrv_pool) > 1 else 1
        for lp_try in range(max_lp_tries):
            cur_entry = entry if lp_try == 0 else _sample_pool_entry(rng, vrv_pool, vrv_cdf)
            cur_seed = draw_seed if lp_try == 0 else (draw_seed ^ 0x4C5052)
            try:
                item = render_lilypond_page(
                    score_entry=cur_entry,
                    out_png=out_png,
                    seed=cur_seed,
                    aser_bin=aser_bin,
                    timeout_sec=max(35.0, float(timeout_sec)),
                    tools=lp_tools,
                    **lp_kwargs,
                )
            except (TimeoutError, subprocess.TimeoutExpired):
                if timeout_events is not None:
                    timeout_events.append("lilypond")
                lp_timed_out = True
                item = None
                break
            except Exception:
                item = None
            if item is not None:
                break
        if item is None and vrv_pool:
            used_fallback = True
            try:
                item = render_verovio_page(
                    score_entry=entry,
                    out_png=out_png,
                    seed=draw_seed,
                    aser_bin=aser_bin,
                    timeout_sec=vrv_timeout,
                    **vrv_kwargs,
                )
            except (TimeoutError, subprocess.TimeoutExpired):
                if timeout_events is not None:
                    timeout_events.append("verovio")
                item = None
            except Exception:
                item = None
        return item, used_fallback

    if chosen == "musescore":
        # Pop from buffered micro-batch first; refill via render_musescore_batch when empty
        while ms_buffer:
            cand = ms_buffer.pop(0)
            if cand and cand.get("image_path") and Path(cand["image_path"]).is_file():
                return cand, False
        if ms_pool and ms_bin is not None:
            b_sz = max(1, min(int(musescore_batch_size), len(ms_pool)))
            batch_entries = [_sample_pool_entry(rng, ms_pool, ms_cdf) for _ in range(b_sz)]
            ms_kwargs: Dict[str, Any] = {}
            if track_timeouts:
                ms_kwargs["raise_on_timeout"] = True
            try:
                refilled = render_musescore_batch(
                    score_entries=batch_entries,
                    temp_dir=temp_dir,
                    seed=draw_seed,
                    aser_bin=aser_bin,
                    timeout_sec=max(45.0, float(timeout_sec) * 2.25),
                    musescore_bin=ms_bin,
                    **ms_kwargs,
                )
            except (TimeoutError, subprocess.TimeoutExpired):
                if timeout_events is not None:
                    timeout_events.append("musescore")
                refilled = []
            except Exception:
                refilled = []
            if refilled:
                item = refilled.pop(0)
                ms_buffer.extend(refilled)
                return item, False
        # Graceful fallback to jit_verovio when MuseScore is absent or fails
        if vrv_pool:
            used_fallback = True
            entry = _sample_pool_entry(rng, vrv_pool, vrv_cdf)
            try:
                item = render_verovio_page(
                    score_entry=entry,
                    out_png=out_png,
                    seed=draw_seed,
                    aser_bin=aser_bin,
                    timeout_sec=vrv_timeout,
                    **vrv_kwargs,
                )
            except (TimeoutError, subprocess.TimeoutExpired):
                if timeout_events is not None:
                    timeout_events.append("verovio")
                item = None
            except Exception:
                item = None
        return item, used_fallback

    # Default: verovio (jit_verovio.render_verovio_page_v2)
    if vrv_pool:
        entry = _sample_pool_entry(rng, vrv_pool, vrv_cdf)
        try:
            item = render_verovio_page(
                score_entry=entry,
                out_png=out_png,
                seed=draw_seed,
                aser_bin=aser_bin,
                timeout_sec=vrv_timeout,
                **vrv_kwargs,
            )
        except (TimeoutError, subprocess.TimeoutExpired):
            if timeout_events is not None:
                timeout_events.append("verovio")
            item = None
        except Exception:
            item = None
    return item, used_fallback


def _worker_loop(
    worker_id: int,
    catalog_path_str: str,
    temp_dir_str: str,
    printed_q: Any,
    hw_sim_q: Any,
    stop_event: Any,
    renderers: Tuple[str, ...],
    hw_sim_prob: float,
    base_seed: int,
    timeout_sec: float,
    aser_bin_str: str,
    produced_cnt: Any,
    error_cnt: Any,
    render_ms_sum: Any,
    verovio_cnt: Any,
    hwsim_cnt: Any,
    lilypond_cnt: Any,
    musescore_cnt: Any,
    renderer_fallback_cnt: Any,
    verovio_timeout_cnt: Any = None,
    lilypond_timeout_cnt: Any = None,
    musescore_timeout_cnt: Any = None,
    hwsim_timeout_cnt: Any = None,
    printed_weights_arg: Optional[Dict[str, float]] = None,
    musescore_batch_size: int = DEFAULT_MUSESCORE_BATCH_SIZE,
    sym_perturb_prob: float = 0.0,
    cutmix_prob: float = 0.0,
    enable_v64_perturb: bool = False,
    var10_weights: Optional[Dict[str, float]] = None,
    micro_v6_weights: Optional[Dict[str, float]] = None,
    pin_lilypond: bool = False,
    printed_orch_8plus_q: Any = None,
    printed_perc_tab_q: Any = None,
    hw_sim_8plus_q: Any = None,
    hwsim_scorestroke_prob: float = 0.0,
    hwsim_scorestroke_blend: float = 0.35,
    hwsim_jazz_leadsheet_prob: float = 0.0,
    hwsim_max_parts: int = DEFAULT_HWSIM_MAX_PARTS,
    orch_stack_prob: float = DEFAULT_ORCH_STACK_PROB,
    orch_stacked_cnt: Any = None,
    symbol_soup_prob: float = DEFAULT_SYMBOL_SOUP_PROB,
    symbol_soup_rendered_cnt: Any = None,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _lower_process_priority()

    for _p in (MVD_DIR, HWSIM_ROOT / "src", HWSIM_ROOT):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    catalog_path = Path(catalog_path_str)
    temp_dir = Path(temp_dir_str)
    aser_bin = Path(aser_bin_str)

    vrv_pool, hw_pool = _load_stratified_catalog(catalog_path)
    ms_pool = hw_pool if hw_pool else vrv_pool
    vrv_orch_donors = _build_orch_stack_donor_pools(vrv_pool)
    hw_orch_donors = _build_orch_stack_donor_pools(hw_pool)
    eff_orch_stack_prob = float(max(0.0, min(1.0, orch_stack_prob)))
    eff_symbol_soup_prob = float(max(0.0, min(1.0, symbol_soup_prob)))
    vrv_cdf = _build_var10_catalog_cdf(vrv_pool, var10_weights)
    hw_cdf = _build_var10_catalog_cdf(hw_pool, var10_weights)
    ms_cdf = _build_var10_catalog_cdf(ms_pool, var10_weights)
    eff_sym_perturb_prob, eff_enable_v64_perturb = _apply_micro_v6_weights(
        micro_v6_weights,
        base_sym_perturb_prob=float(sym_perturb_prob),
        base_enable_v64_perturb=bool(enable_v64_perturb),
    )

    want_hw = ("hw_sim" in renderers) and bool(hw_pool)
    lp_tools = detect_lilypond_tools(probe_version=False) if ("lilypond" in renderers) else None
    lp_fonts: Optional[List[Any]] = None
    if lp_tools is not None:
        try:
            import jit_lilypond as _jl  # type: ignore

            lp_fonts = _jl.discover_lilypond_fonts()
        except Exception:
            lp_fonts = None
    ms_bin = detect_musescore_bin() if ("musescore" in renderers) else None

    printed_weights, forced_vrv_fb = resolve_printed_renderer_weights(
        renderers,
        has_verovio=bool(vrv_pool),
        has_lilypond=bool(lp_tools is not None and vrv_pool),
        has_musescore=bool(ms_bin is not None and ms_pool),
        custom_weights=printed_weights_arg,
    )
    is_pinned_lp = bool(pin_lilypond) and (lp_tools is not None) and bool(vrv_pool)
    if is_pinned_lp:
        if "verovio" in printed_weights:
            printed_weights = {"lilypond": 0.90, "verovio": 0.10}
        else:
            printed_weights = {"lilypond": 1.0}
    want_pr = bool(printed_weights)

    if not (want_hw or want_pr):
        return

    era_styles: Optional[Dict[str, List[str]]] = None
    modern_preset_names: Optional[Tuple[str, ...]] = None
    if want_hw:
        try:
            era_styles, modern_preset_names = _build_hwsim_style_pools()
        except Exception:
            want_hw = False

    if not (want_hw or want_pr):
        return

    rng = random.Random(int(base_seed) + 104729 * (int(worker_id) + 1))
    draw_idx = int(worker_id) * 7
    ms_buffer: List[Dict[str, Any]] = []
    cutmix_donor_by_bucket: Dict[str, Dict[str, Any]] = {}
    _hot_weights_path = temp_dir / "_hot_weights.json"
    _hot_weights_mtime: float = -1.0
    _hot_poll_counter = 0

    try:
        while not stop_event.is_set():
            _hot_poll_counter += 1
            if (_hot_poll_counter & 15) == 1 and _hot_weights_path.is_file():
                try:
                    _cur_mt = float(_hot_weights_path.stat().st_mtime)
                    if _cur_mt > _hot_weights_mtime + 1e-6:
                        _hw_payload = json.loads(_hot_weights_path.read_text(encoding="utf-8"))
                        if isinstance(_hw_payload, dict):
                            if "hw_sim_prob" in _hw_payload and _hw_payload["hw_sim_prob"] is not None:
                                hw_sim_prob = float(max(0.0, min(1.0, float(_hw_payload["hw_sim_prob"]))))
                            if isinstance(_hw_payload.get("printed_weights"), dict) and not is_pinned_lp:
                                printed_weights, _ = resolve_printed_renderer_weights(
                                    renderers,
                                    has_verovio=bool(vrv_pool),
                                    has_lilypond=bool(lp_tools is not None and vrv_pool),
                                    has_musescore=bool(ms_bin is not None and ms_pool),
                                    custom_weights=_hw_payload["printed_weights"],
                                )
                            if isinstance(_hw_payload.get("var10_weights"), dict):
                                var10_weights = dict(_hw_payload["var10_weights"])
                                vrv_cdf = _build_var10_catalog_cdf(vrv_pool, var10_weights)
                                hw_cdf = _build_var10_catalog_cdf(hw_pool, var10_weights)
                                ms_cdf = _build_var10_catalog_cdf(ms_pool, var10_weights)
                            if isinstance(_hw_payload.get("micro_v6_weights"), dict):
                                micro_v6_weights = dict(_hw_payload["micro_v6_weights"])
                                eff_sym_perturb_prob, eff_enable_v64_perturb = _apply_micro_v6_weights(
                                    micro_v6_weights,
                                    base_sym_perturb_prob=float(sym_perturb_prob),
                                    base_enable_v64_perturb=bool(enable_v64_perturb),
                                )
                            if "orch_stack_prob" in _hw_payload and _hw_payload["orch_stack_prob"] is not None:
                                eff_orch_stack_prob = float(max(0.0, min(1.0, float(_hw_payload["orch_stack_prob"]))))
                            if "symbol_soup_prob" in _hw_payload and _hw_payload["symbol_soup_prob"] is not None:
                                eff_symbol_soup_prob = float(max(0.0, min(1.0, float(_hw_payload["symbol_soup_prob"]))))
                        _hot_weights_mtime = _cur_mt
                except Exception:
                    pass
            # Decide target bucket based on hw_sim_prob and queue fullness
            if want_hw and want_pr:
                pr_full = printed_q.full()
                hw_full = hw_sim_q.full()
                if pr_full and hw_full:
                    time.sleep(0.08)
                    continue
                if pr_full:
                    use_hw = True
                elif hw_full or is_pinned_lp:
                    use_hw = False
                else:
                    use_hw = rng.random() < hw_sim_prob
            elif want_hw:
                if hw_sim_q.full():
                    time.sleep(0.08)
                    continue
                use_hw = True
            else:
                if printed_q.full():
                    time.sleep(0.08)
                    continue
                use_hw = False

            draw_idx += 1
            draw_seed = rng.randint(1, 2**31 - 1)
            out_png = temp_dir / f"jit_w{worker_id}_{draw_idx}_{uuid.uuid4().hex[:8]}.png"
            item: Optional[Dict[str, Any]] = None
            used_fallback = False

            timeout_events: List[str] = []
            try:
                if eff_symbol_soup_prob > 0.0 and rng.random() < eff_symbol_soup_prob:
                    _allow_hw_soup = bool(want_hw and (not hw_sim_q.full()) and (not is_pinned_lp))
                    _allow_pr_soup = bool(want_pr and (not printed_q.full()))
                    item, used_fallback = _render_symbol_soup_item(
                        rng=rng,
                        out_png=out_png,
                        draw_seed=draw_seed,
                        draw_idx=draw_idx,
                        aser_bin=aser_bin,
                        timeout_sec=timeout_sec,
                        allow_hw=_allow_hw_soup,
                        allow_verovio=_allow_pr_soup,
                        allow_musescore=bool(_allow_pr_soup and ("musescore" in renderers) and (ms_bin is not None)),
                        era_styles=era_styles,
                        modern_preset_names=modern_preset_names,
                        ms_bin=ms_bin,
                        var10_weights=var10_weights,
                        sym_perturb_prob=eff_sym_perturb_prob,
                        enable_v64_perturb=eff_enable_v64_perturb,
                        hwsim_scorestroke_prob=hwsim_scorestroke_prob,
                        hwsim_scorestroke_blend=hwsim_scorestroke_blend,
                        hwsim_jazz_leadsheet_prob=hwsim_jazz_leadsheet_prob,
                        hwsim_max_parts=hwsim_max_parts,
                        timeout_events=timeout_events,
                    )
                elif use_hw:
                    used_orch_stack_hw = False
                    if (
                        eff_orch_stack_prob > 0.0
                        and int(hwsim_max_parts) >= 20
                        and rng.random() < eff_orch_stack_prob
                    ):
                        hw_max_st = min(52, int(hwsim_max_parts))
                        with tempfile.TemporaryDirectory(prefix="orch_stack_hw_") as hw_stack_td:
                            stacked_hw_entry = _maybe_build_orch_stacked_entry(
                                rng=rng,
                                donor_pools=hw_orch_donors,
                                tmp_dir=Path(hw_stack_td),
                                seed=draw_seed,
                                target_parts_range=(20, hw_max_st),
                            )
                            if stacked_hw_entry is not None:
                                try:
                                    item = render_hw_sim_page(
                                        score_entry=stacked_hw_entry,
                                        out_png=out_png,
                                        seed=draw_seed,
                                        draw_idx=draw_idx,
                                        era_styles=era_styles,
                                        modern_preset_names=modern_preset_names,
                                        aser_bin=aser_bin,
                                        timeout_sec=max(DEFAULT_HWSIM_TIMEOUT_SEC, float(timeout_sec)),
                                        raise_on_timeout=True,
                                        var10_weights=var10_weights,
                                        scorestroke_prob=hwsim_scorestroke_prob,
                                        scorestroke_blend=hwsim_scorestroke_blend,
                                        jazz_leadsheet_prob=hwsim_jazz_leadsheet_prob,
                                        hwsim_max_parts=hwsim_max_parts,
                                    )
                                except (TimeoutError, subprocess.TimeoutExpired):
                                    timeout_events.append("hw_sim")
                                    item = None
                                if item is not None:
                                    item = _attach_orch_stack_meta(item, stacked_hw_entry)
                                    used_orch_stack_hw = True
                    if not used_orch_stack_hw:
                        entry = _sample_pool_entry(rng, hw_pool, hw_cdf)
                        try:
                            item = render_hw_sim_page(
                                score_entry=entry,
                                out_png=out_png,
                                seed=draw_seed,
                                draw_idx=draw_idx,
                                era_styles=era_styles,
                                modern_preset_names=modern_preset_names,
                                aser_bin=aser_bin,
                                timeout_sec=max(DEFAULT_HWSIM_TIMEOUT_SEC, float(timeout_sec)),
                                raise_on_timeout=True,
                                var10_weights=var10_weights,
                                scorestroke_prob=hwsim_scorestroke_prob,
                                scorestroke_blend=hwsim_scorestroke_blend,
                                jazz_leadsheet_prob=hwsim_jazz_leadsheet_prob,
                                hwsim_max_parts=hwsim_max_parts,
                            )
                        except (TimeoutError, subprocess.TimeoutExpired):
                            timeout_events.append("hw_sim")
                            item = None
                else:
                    item, used_fallback = _dispatch_printed_item(
                        rng=rng,
                        printed_weights=printed_weights,
                        vrv_pool=vrv_pool,
                        ms_pool=ms_pool,
                        ms_buffer=ms_buffer,
                        temp_dir=temp_dir,
                        out_png=out_png,
                        draw_seed=draw_seed,
                        aser_bin=aser_bin,
                        timeout_sec=timeout_sec,
                        lp_tools=lp_tools,
                        lp_fonts=lp_fonts,
                        ms_bin=ms_bin,
                        musescore_batch_size=musescore_batch_size,
                        forced_verovio_fallback=forced_vrv_fb,
                        sym_perturb_prob=eff_sym_perturb_prob,
                        enable_v64_perturb=eff_enable_v64_perturb,
                        timeout_events=timeout_events,
                        vrv_cdf=vrv_cdf,
                        ms_cdf=ms_cdf,
                        orch_stack_prob=eff_orch_stack_prob,
                        orch_donor_pools=vrv_orch_donors,
                    )
            except Exception:
                item = None

            for to_rend in timeout_events:
                if to_rend == "lilypond" and lilypond_timeout_cnt is not None:
                    with lilypond_timeout_cnt.get_lock():
                        lilypond_timeout_cnt.value += 1
                elif to_rend == "musescore" and musescore_timeout_cnt is not None:
                    with musescore_timeout_cnt.get_lock():
                        musescore_timeout_cnt.value += 1
                elif to_rend == "hw_sim" and hwsim_timeout_cnt is not None:
                    with hwsim_timeout_cnt.get_lock():
                        hwsim_timeout_cnt.value += 1
                elif to_rend == "verovio" and verovio_timeout_cnt is not None:
                    with verovio_timeout_cnt.get_lock():
                        verovio_timeout_cnt.value += 1

            if used_fallback:
                with renderer_fallback_cnt.get_lock():
                    renderer_fallback_cnt.value += 1

            if item is None:
                with error_cnt.get_lock():
                    error_cnt.value += 1
                if out_png.exists():
                    try:
                        out_png.unlink()
                    except OSError:
                        pass
                continue

            item = _attach_micro_v6(item)
            if var10_weights or micro_v6_weights:
                item.setdefault("meta", {})["deficit_weights_applied"] = {
                    "var10": bool(var10_weights),
                    "micro_v6": bool(micro_v6_weights),
                }

            # Optional G4 System-Level CutMix when enabled and a donor page is buffered for this bucket
            if float(cutmix_prob) > 0.0:
                bkt = "hw_sim" if item["domain"] == "hw_sim" else "printed"
                donor = cutmix_donor_by_bucket.get(bkt)
                if donor is None:
                    cutmix_donor_by_bucket[bkt] = item
                    continue
                if rng.random() < float(cutmix_prob):
                    cm_png = temp_dir / f"jit_cm_w{worker_id}_{draw_idx}_{uuid.uuid4().hex[:8]}.png"
                    stitched = maybe_apply_cutmix_to_pair(
                        page_a=donor,
                        page_b=item,
                        out_png=cm_png,
                        rng=rng,
                    )
                    if stitched is not None:
                        # Clean up consumed donor & item temp PNGs
                        for old_it in (donor, item):
                            old_p = old_it.get("image_path")
                            if old_p:
                                try:
                                    op = Path(old_p)
                                    if op.exists():
                                        op.unlink()
                                except OSError:
                                    pass
                        cutmix_donor_by_bucket.pop(bkt, None)
                        item = stitched
                    else:
                        if cm_png.exists():
                            try:
                                cm_png.unlink()
                            except OSError:
                                pass

            item_png = Path(item["image_path"]) if item.get("image_path") else out_png
            target_q = hw_sim_q if item["domain"] == "hw_sim" else printed_q
            pushed = False
            tail_subq_name = _classify_rendered_tail_subqueue(item)
            sub_q = None
            if tail_subq_name == "printed_orch_8plus":
                sub_q = printed_orch_8plus_q
            elif tail_subq_name == "printed_perc_tab":
                sub_q = printed_perc_tab_q
            elif tail_subq_name == "hw_sim_8plus":
                sub_q = hw_sim_8plus_q
            if sub_q is not None:
                try:
                    sub_q.put_nowait(item)
                    pushed = True
                except queue.Full:
                    pushed = False
                except Exception:
                    pushed = False
            while not pushed and not stop_event.is_set():
                try:
                    target_q.put(item, timeout=0.25)
                    pushed = True
                    break
                except queue.Full:
                    continue
                except Exception:
                    break

            if not pushed:
                if item_png.exists():
                    try:
                        item_png.unlink()
                    except OSError:
                        pass
                break

            with produced_cnt.get_lock():
                produced_cnt.value += 1
            if isinstance((item.get("meta") or {}).get("orch_stack"), dict) and orch_stacked_cnt is not None:
                with orch_stacked_cnt.get_lock():
                    orch_stacked_cnt.value += 1
            if isinstance((item.get("meta") or {}).get("symbol_soup"), dict) and symbol_soup_rendered_cnt is not None:
                with symbol_soup_rendered_cnt.get_lock():
                    symbol_soup_rendered_cnt.value += 1
            with render_ms_sum.get_lock():
                render_ms_sum.value += float(item.get("render_ms", 0.0))
            rend = str(item.get("renderer", "verovio"))
            if rend == "hw_sim":
                with hwsim_cnt.get_lock():
                    hwsim_cnt.value += 1
            elif rend == "lilypond":
                with lilypond_cnt.get_lock():
                    lilypond_cnt.value += 1
            elif rend == "musescore":
                with musescore_cnt.get_lock():
                    musescore_cnt.value += 1
            else:
                with verovio_cnt.get_lock():
                    verovio_cnt.value += 1
    finally:
        # Clean up any buffered MuseScore or CutMix donor temp PNGs on worker shutdown
        for rem_item in list(ms_buffer) + list(cutmix_donor_by_bucket.values()):
            p_str = rem_item.get("image_path") if isinstance(rem_item, dict) else None
            if p_str:
                try:
                    p = Path(p_str)
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
        ms_buffer.clear()
        cutmix_donor_by_bucket.clear()


def _weak_close_pool(pool_ref: "weakref.ref[AsyncJitRenderPool]") -> None:
    pool = pool_ref()
    if pool is not None:
        pool.close()


class AsyncJitRenderPool:
    """Non-blocking bounded async ring-buffer render pool for multi-renderer printed & hw_sim sheets."""

    def __init__(
        self,
        catalog_path: Union[str, Path],
        n_workers: int = 2,
        max_queue_size: int = 48,
        seed: int = 42,
        renderers: Sequence[str] = ("verovio", "lilypond", "musescore", "hw_sim"),
        hw_sim_prob: float = 0.45,
        timeout_sec: float = DEFAULT_JIT_TIMEOUT_SEC,
        aser_bin: Optional[Union[str, Path]] = None,
        temp_dir: Optional[Union[str, Path]] = None,
        printed_weights: Optional[Dict[str, float]] = None,
        musescore_batch_size: int = DEFAULT_MUSESCORE_BATCH_SIZE,
        sym_perturb_prob: float = 0.0,
        cutmix_prob: float = 0.0,
        enable_v64_perturb: bool = False,
        micro_v6_weights: Optional[Dict[str, float]] = None,
        var10_weights: Optional[Dict[str, float]] = None,
        renderer_weights: Optional[Dict[str, float]] = None,
        pinned_lilypond_workers: int = 1,
        hwsim_scorestroke_prob: float = 0.0,
        hwsim_scorestroke_blend: float = 0.35,
        hwsim_jazz_leadsheet_prob: float = 0.0,
        hwsim_max_parts: int = DEFAULT_HWSIM_MAX_PARTS,
        orch_stack_prob: float = DEFAULT_ORCH_STACK_PROB,
        symbol_soup_prob: float = DEFAULT_SYMBOL_SOUP_PROB,
    ) -> None:
        self.catalog_path = Path(catalog_path)
        self.n_workers = max(0, int(n_workers))
        self.max_queue_size = max(2, int(max_queue_size))
        self.seed = int(seed)
        self.renderers = tuple(str(r).strip().lower() for r in renderers)
        self.hw_sim_prob = float(max(0.0, min(1.0, hw_sim_prob)))
        self.timeout_sec = float(max(1.0, timeout_sec))
        self.aser_bin = Path(aser_bin) if aser_bin else DEFAULT_ASER_BIN
        self.printed_weights = dict(printed_weights) if printed_weights is not None else None
        self.musescore_batch_size = max(1, int(musescore_batch_size))
        self.sym_perturb_prob = float(max(0.0, min(1.0, sym_perturb_prob)))
        self.cutmix_prob = float(max(0.0, min(1.0, cutmix_prob)))
        self.enable_v64_perturb = bool(enable_v64_perturb)
        self.micro_v6_weights = dict(micro_v6_weights) if micro_v6_weights is not None else None
        self.var10_weights = dict(var10_weights) if var10_weights is not None else None
        self.renderer_weights = dict(renderer_weights) if renderer_weights is not None else None
        self.hwsim_scorestroke_prob = float(max(0.0, min(1.0, hwsim_scorestroke_prob)))
        self.hwsim_scorestroke_blend = float(max(0.0, min(1.0, hwsim_scorestroke_blend)))
        self.hwsim_jazz_leadsheet_prob = float(max(0.0, min(1.0, hwsim_jazz_leadsheet_prob)))
        self.hwsim_max_parts = max(1, int(hwsim_max_parts))
        self.orch_stack_prob = float(max(0.0, min(1.0, orch_stack_prob)))
        self.symbol_soup_prob = float(max(0.0, min(1.0, symbol_soup_prob)))
        self.pinned_lilypond_workers = (
            min(max(0, int(pinned_lilypond_workers)), max(0, self.n_workers - 1))
            if (self.n_workers >= 4 and "lilypond" in self.renderers)
            else 0
        )
        if self.printed_weights is None and self.renderer_weights is not None:
            pw = {k: float(v) for k, v in self.renderer_weights.items() if k in PRINTED_RENDERERS and float(v) > 0.0}
            if pw:
                tot = sum(pw.values())
                self.printed_weights = {k: v / tot for k, v in pw.items()}

        self._owns_temp_dir = temp_dir is None
        if temp_dir is not None:
            self._temp_dir = Path(temp_dir)
            self._temp_dir.mkdir(parents=True, exist_ok=True)
        else:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="async_jit_render_"))

        self._ctx = mp.get_context("spawn")
        want_hw = "hw_sim" in self.renderers
        want_pr = any(r in PRINTED_RENDERERS for r in self.renderers)
        if want_hw and want_pr:
            hw_cap = max(1, int(round(self.max_queue_size * self.hw_sim_prob)))
            pr_cap = max(1, self.max_queue_size - hw_cap)
        elif want_hw:
            hw_cap = self.max_queue_size
            pr_cap = 1
        else:
            pr_cap = self.max_queue_size
            hw_cap = 1

        self._printed_q: Any = self._ctx.Queue(maxsize=pr_cap)
        self._hw_sim_q: Any = self._ctx.Queue(maxsize=hw_cap)
        sub_cap = max(2, self.max_queue_size // 4)
        self._printed_orch_8plus_q: Any = self._ctx.Queue(maxsize=sub_cap)
        self._printed_perc_tab_q: Any = self._ctx.Queue(maxsize=sub_cap)
        self._hw_sim_8plus_q: Any = self._ctx.Queue(maxsize=sub_cap)
        self._q_caps: Dict[str, int] = {
            "printed": int(pr_cap),
            "hw_sim": int(hw_cap),
            "printed_orch_8plus": int(sub_cap),
            "printed_perc_tab": int(sub_cap),
            "hw_sim_8plus": int(sub_cap),
        }
        self._stop_event: Any = self._ctx.Event()
        self._workers: List[Any] = []
        self._started = False
        self._closed = False

        self._produced_cnt = self._ctx.Value("q", 0)
        self._error_cnt = self._ctx.Value("q", 0)
        self._render_ms_sum = self._ctx.Value("d", 0.0)
        self._verovio_cnt = self._ctx.Value("q", 0)
        self._hwsim_cnt = self._ctx.Value("q", 0)
        self._lilypond_cnt = self._ctx.Value("q", 0)
        self._musescore_cnt = self._ctx.Value("q", 0)
        self._renderer_fallback_cnt = self._ctx.Value("q", 0)
        self._verovio_timeout_cnt = self._ctx.Value("q", 0)
        self._lilypond_timeout_cnt = self._ctx.Value("q", 0)
        self._musescore_timeout_cnt = self._ctx.Value("q", 0)
        self._hwsim_timeout_cnt = self._ctx.Value("q", 0)
        self._orch_stacked_cnt = self._ctx.Value("q", 0)
        self._symbol_soup_rendered_cnt = self._ctx.Value("q", 0)

        self._pop_lock = threading.Lock()
        self._popped_cnt = 0
        self._fallback_cnt = 0

        atexit.register(_weak_close_pool, weakref.ref(self))

    def start(self) -> "AsyncJitRenderPool":
        if self._closed:
            raise RuntimeError("AsyncJitRenderPool is already closed")
        if self._started:
            return self
        self._started = True
        if self.n_workers <= 0:
            return self
        if not self.catalog_path.is_file():
            raise FileNotFoundError(f"Symbolic score catalog not found: {self.catalog_path}")

        for wid in range(self.n_workers):
            pin_lp = bool(
                self.pinned_lilypond_workers > 0
                and wid >= (self.n_workers - self.pinned_lilypond_workers)
            )
            p = self._ctx.Process(
                target=_worker_loop,
                args=(
                    wid,
                    str(self.catalog_path),
                    str(self._temp_dir),
                    self._printed_q,
                    self._hw_sim_q,
                    self._stop_event,
                    self.renderers,
                    self.hw_sim_prob,
                    self.seed,
                    self.timeout_sec,
                    str(self.aser_bin),
                    self._produced_cnt,
                    self._error_cnt,
                    self._render_ms_sum,
                    self._verovio_cnt,
                    self._hwsim_cnt,
                    self._lilypond_cnt,
                    self._musescore_cnt,
                    self._renderer_fallback_cnt,
                    self._verovio_timeout_cnt,
                    self._lilypond_timeout_cnt,
                    self._musescore_timeout_cnt,
                    self._hwsim_timeout_cnt,
                    self.printed_weights,
                    self.musescore_batch_size,
                    self.sym_perturb_prob,
                    self.cutmix_prob,
                    self.enable_v64_perturb,
                ),
                kwargs={
                    "var10_weights": self.var10_weights,
                    "micro_v6_weights": self.micro_v6_weights,
                    "pin_lilypond": pin_lp,
                    "printed_orch_8plus_q": self._printed_orch_8plus_q,
                    "printed_perc_tab_q": self._printed_perc_tab_q,
                    "hw_sim_8plus_q": self._hw_sim_8plus_q,
                    "hwsim_scorestroke_prob": self.hwsim_scorestroke_prob,
                    "hwsim_scorestroke_blend": self.hwsim_scorestroke_blend,
                    "hwsim_jazz_leadsheet_prob": self.hwsim_jazz_leadsheet_prob,
                    "hwsim_max_parts": self.hwsim_max_parts,
                    "orch_stack_prob": self.orch_stack_prob,
                    "orch_stacked_cnt": self._orch_stacked_cnt,
                    "symbol_soup_prob": self.symbol_soup_prob,
                    "symbol_soup_rendered_cnt": self._symbol_soup_rendered_cnt,
                },
                daemon=True,
                name=f"AsyncJitRenderWorker-{wid}",
            )
            p.start()
            self._workers.append(p)
        return self

    def try_pop(self, bucket: str) -> Optional[Dict[str, Any]]:
        """Non-blocking pop from ``bucket`` ('printed' | 'hw_sim' | tail sub-queues). Returns None immediately if empty."""
        if self._closed:
            return None
        b = normalize_jit_bucket(bucket)
        if b is None:
            return None
        q_map = {
            "hw_sim": self._hw_sim_q,
            "printed": self._printed_q,
            "printed_orch_8plus": self._printed_orch_8plus_q,
            "printed_perc_tab": self._printed_perc_tab_q,
            "hw_sim_8plus": self._hw_sim_8plus_q,
        }
        target_q = q_map.get(b, self._printed_q)
        try:
            item = target_q.get_nowait()
        except queue.Empty:
            with self._pop_lock:
                self._fallback_cnt += 1
            return None
        except Exception:
            with self._pop_lock:
                self._fallback_cnt += 1
            return None

        with self._pop_lock:
            self._popped_cnt += 1
        return item

    def queue_depth(self, bucket: Optional[str] = None) -> Tuple[int, int]:
        """Return ``(qsize, max_qsize)`` for ``bucket`` (or combined primary queues if ``bucket`` is None)."""
        if self._closed:
            return 0, max(1, int(self.max_queue_size))
        q_map = {
            "hw_sim": self._hw_sim_q,
            "printed": self._printed_q,
            "printed_orch_8plus": self._printed_orch_8plus_q,
            "printed_perc_tab": self._printed_perc_tab_q,
            "hw_sim_8plus": self._hw_sim_8plus_q,
        }
        if bucket is not None:
            b = normalize_jit_bucket(bucket)
            if b is not None and b in q_map:
                cap = max(1, int(self._q_caps.get(b, self.max_queue_size)))
                try:
                    return max(0, int(q_map[b].qsize())), cap
                except Exception:
                    return cap, cap
        try:
            total_q = max(0, int(self._printed_q.qsize())) + max(0, int(self._hw_sim_q.qsize()))
            return total_q, max(1, int(self.max_queue_size))
        except Exception:
            cap = max(1, int(self.max_queue_size))
            return cap, cap

    def update_weights(
        self,
        *,
        printed_weights: Optional[Dict[str, float]] = None,
        hw_sim_prob: Optional[float] = None,
        renderer_weights: Optional[Dict[str, float]] = None,
        var10_weights: Optional[Dict[str, float]] = None,
        micro_v6_weights: Optional[Dict[str, float]] = None,
        orch_stack_prob: Optional[float] = None,
        symbol_soup_prob: Optional[float] = None,
    ) -> None:
        """Hot-reload sampling weights on the pool and broadcast atomically to running workers."""
        if printed_weights is not None:
            self.printed_weights = dict(printed_weights)
        if hw_sim_prob is not None:
            self.hw_sim_prob = float(max(0.0, min(1.0, float(hw_sim_prob))))
        if renderer_weights is not None:
            self.renderer_weights = dict(renderer_weights)
        if var10_weights is not None:
            self.var10_weights = dict(var10_weights)
        if micro_v6_weights is not None:
            self.micro_v6_weights = dict(micro_v6_weights)
        if orch_stack_prob is not None:
            self.orch_stack_prob = float(max(0.0, min(1.0, float(orch_stack_prob))))
        if symbol_soup_prob is not None:
            self.symbol_soup_prob = float(max(0.0, min(1.0, float(symbol_soup_prob))))
        if self._closed:
            return
        payload = {
            "printed_weights": self.printed_weights,
            "hw_sim_prob": self.hw_sim_prob,
            "renderer_weights": self.renderer_weights,
            "var10_weights": self.var10_weights,
            "micro_v6_weights": self.micro_v6_weights,
            "orch_stack_prob": self.orch_stack_prob,
            "symbol_soup_prob": self.symbol_soup_prob,
        }
        try:
            self._temp_dir.mkdir(parents=True, exist_ok=True)
            tmp_p = self._temp_dir / f"_hot_weights_{os.getpid()}.tmp"
            dst_p = self._temp_dir / "_hot_weights.json"
            tmp_p.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp_p, dst_p)
        except Exception:
            pass

    def release_item(self, item: Optional[Dict[str, Any]]) -> None:
        """Delete the temporary clean PNG owned by this pool after the caller has consumed it."""
        if not item:
            return
        img_p = item.get("image_path")
        if not img_p:
            return
        try:
            p = Path(img_p)
            if p.exists() and (self._temp_dir in p.parents):
                p.unlink()
        except OSError:
            pass

    def stats(self) -> Dict[str, Any]:
        produced = int(self._produced_cnt.value)
        errors = int(self._error_cnt.value)
        ms_sum = float(self._render_ms_sum.value)
        renderer_fallbacks = int(self._renderer_fallback_cnt.value)
        with self._pop_lock:
            popped = int(self._popped_cnt)
            fallbacks = int(self._fallback_cnt)
        try:
            q_pr = int(self._printed_q.qsize())
        except Exception:
            q_pr = -1
        try:
            q_hw = int(self._hw_sim_q.qsize())
        except Exception:
            q_hw = -1
        pop_attempts = popped + fallbacks
        fallback_rate = round(fallbacks / pop_attempts, 4) if pop_attempts > 0 else 0.0
        return {
            "produced": produced,
            "popped": popped,
            "fallbacks": fallbacks,
            "renderer_fallbacks": renderer_fallbacks,
            "jit_fallback_rate": fallback_rate,
            "jit_fallback": {
                "queue_empty_count": fallbacks,
                "pop_attempts": pop_attempts,
                "rate": fallback_rate,
                "renderer_fallback_count": renderer_fallbacks,
                "g10_max_rate": G10_MAX_JIT_FALLBACK_RATE,
                "g10_ok": fallback_rate <= G10_MAX_JIT_FALLBACK_RATE,
            },
            "errors": errors,
            "avg_render_ms": round(ms_sum / max(1, produced), 2) if produced > 0 else 0.0,
            "queue_printed": q_pr,
            "queue_hw_sim": q_hw,
            "by_renderer": {
                "verovio": int(self._verovio_cnt.value),
                "lilypond": int(self._lilypond_cnt.value),
                "musescore": int(self._musescore_cnt.value),
                "hw_sim": int(self._hwsim_cnt.value),
            },
            "timeout_count_by_renderer": {
                "verovio": int(self._verovio_timeout_cnt.value),
                "lilypond": int(self._lilypond_timeout_cnt.value),
                "musescore": int(self._musescore_timeout_cnt.value),
                "hw_sim": int(self._hwsim_timeout_cnt.value),
            },
            "timeout_sec": float(self.timeout_sec),
            "hwsim_max_parts": int(self.hwsim_max_parts),
            "orch_stack_prob": float(self.orch_stack_prob),
            "orch_stacked": int(self._orch_stacked_cnt.value),
            "symbol_soup_prob": float(self.symbol_soup_prob),
            "symbol_soup_rendered": int(self._symbol_soup_rendered_cnt.value),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()

        # Drain queues so workers blocked on put() unblock immediately and temp PNGs are cleaned up
        all_queues = (
            self._printed_q,
            self._hw_sim_q,
            self._printed_orch_8plus_q,
            self._printed_perc_tab_q,
            self._hw_sim_8plus_q,
        )
        for q in all_queues:
            while True:
                try:
                    it = q.get_nowait()
                    self.release_item(it)
                except Exception:
                    break

        for p in self._workers:
            try:
                p.join(timeout=2.0)
            except Exception:
                pass
            if p.is_alive():
                try:
                    if os.name == "nt" and p.pid is not None:
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                            timeout=5.0,
                        )
                    else:
                        p.terminate()
                except Exception:
                    try:
                        p.terminate()
                    except Exception:
                        pass
                try:
                    p.join(timeout=1.5)
                except Exception:
                    pass
        self._workers.clear()

        for q in all_queues:
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass

        if self._owns_temp_dir and self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)

    def __enter__(self) -> "AsyncJitRenderPool":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


AsyncJitRenderer = AsyncJitRenderPool

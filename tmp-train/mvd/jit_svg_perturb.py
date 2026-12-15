#!/usr/bin/env python3
"""Fast Semantic SVG Visual-Variance Perturbation Module for Verovio v2 JIT (iter34+).

Pure-Python/XML (``xml.etree.ElementTree``) post-Verovio semantic SVG perturbation
that runs in ~5-20 ms per page and preserves 100% of ground-truth notation semantics:

1. **Cross-font SMuFL glyph ``<defs>`` mixing:**
   Optionally swaps a random subset of SMuFL symbol ``<path>`` definitions inside
   ``<defs>`` from donor SMuFL fonts (Verovio's 5 built-in SMuFL XML glyph libraries
   plus optional staged SMuFL ``.otf``/``.ttf`` fonts via ``fontTools``) and applies
   subtle per-class stroke/fill weight jitter across ``notehead``, ``stem``, ``beam``,
   ``barLine``, ``staff``, ``slur``, and ``tie`` within GT-safe bounds.

2. **8 Historical & Modern Print-Tech Vector Emulators** (deterministic via ``rng: random.Random``):
   - ``clean_vector``: Exact no-op (clean modern vector engraving).
   - ``intaglio_plate``: Engraved line-weight contrast (crisp staff lines, slightly bolder
     stems/barlines/slurs) + subtle hairline taper / ink spread.
   - ``offset_litho``: Slight uniform micro-dilation across strokes/glyphs/beams + soft ink edge.
   - ``letterpress_punch``: Slight horizontal (<= +-0.15 sp) and vertical (<= +-0.10 sp)
     micro-jitter on glyph ``<use>`` transforms (strictly within +-0.15 staff spaces so
     pitch and rhythm are never altered).
   - ``vintage_photocopy_stroke``: Heavier staff/stem/barline/ledger/slur/tie stroke weights
     and slight toner-bloom glyph dilation.
   - ``studio_copyist_heavy``: Bold studio copyist engraving with thick beams, heavy barlines,
     and sturdy stems/brackets.
   - ``photolitho_pocket_reduce``: Pocket-score photo-reduction with thin/broken hairlines
     paired with thicker ledgers and noteheads.
   - ``breitkopf_mosaic_type``: Breitkopf & Härtel movable mosaic type with micro-segmented
     staff lines and crisp letterpress punch micro-jitter.

3. **Fast ``<g class="tuplet">`` Visual Rewriter (``perturb_tuplet_svg``):**
   - Bracket shapes: ``keep_straight`` (45%, optional hook-length/flare jitter),
     ``curved_slur_arc`` (25%, quadratic Bezier arcs), ``unbroken_straight`` (15%,
     single 4-point polyline with outward-shifted numeral), ``headless_or_bare`` (15%).
   - Numeral typography (35%): plain-text SVG ``<text>`` digits (upright bold serif,
     italic serif, or sans-serif) with ``0.78x..1.28x`` scale jitter, plus 15%
     Sibelius-style white ``<rect fill="#ffffff">`` Erase-Background knockout.
"""
from __future__ import annotations

from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

PRINT_TECH_MODES: Tuple[str, ...] = (
    "clean_vector",
    "intaglio_plate",
    "offset_litho",
    "letterpress_punch",
    "vintage_photocopy_stroke",
    "studio_copyist_heavy",
    "photolitho_pocket_reduce",
    "breitkopf_mosaic_type",
)

DEFAULT_MODE_WEIGHTS: Dict[str, float] = {
    "clean_vector": 0.16,
    "intaglio_plate": 0.15,
    "offset_litho": 0.13,
    "letterpress_punch": 0.12,
    "vintage_photocopy_stroke": 0.11,
    "studio_copyist_heavy": 0.11,
    "photolitho_pocket_reduce": 0.11,
    "breitkopf_mosaic_type": 0.11,
}

TUPLET_BRACKET_SHAPES: Tuple[str, ...] = (
    "keep_straight",
    "curved_slur_arc",
    "unbroken_straight",
    "headless_or_bare",
)
TUPLET_BRACKET_SHAPE_WEIGHTS: Tuple[float, ...] = (0.45, 0.25, 0.15, 0.15)
TUPLET_TEXT_NUMERAL_PROB: float = 0.35
TUPLET_ERASE_BG_PROB: float = 0.15

_SMUFL_TUPLET_CHAR_MAP: Dict[str, str] = {
    "E880": "0",
    "E881": "1",
    "E882": "2",
    "E883": "3",
    "E884": "4",
    "E885": "5",
    "E886": "6",
    "E887": "7",
    "E888": "8",
    "E889": "9",
    "E88A": ":",
}

BUILTIN_VEROVIO_DONOR_FONTS: Tuple[str, ...] = (
    "Bravura",
    "Gootville",
    "Leipzig",
    "Leland",
    "Petaluma",
)

# SMuFL codepoint ranges safe to swap across fonts without breaking layout geometry.
_SAFE_SWAP_RANGES: Tuple[Tuple[int, int], ...] = (
    (0xE040, 0xE04F),  # Segno / Coda / repeats
    (0xE050, 0xE07F),  # Clefs
    (0xE080, 0xE09F),  # Time signatures
    (0xE0A0, 0xE0BF),  # Noteheads
    (0xE0C0, 0xE14F),  # Percussion / slash / extended noteheads
    (0xE220, 0xE23F),  # Tremolos / buzz-roll
    (0xE240, 0xE25F),  # Flags
    (0xE260, 0xE26F),  # Standard accidentals
    (0xE270, 0xE28F),  # Microtones
    (0xE4A0, 0xE4BF),  # Articulations (same-cp cross-font only; never morph stacc E4A2 -> E4A8)
    (0xE4C0, 0xE4DF),  # Holds / pauses (fermatas, breath marks, caesuras)
    (0xE4E0, 0xE4FF),  # Rests
    (0xE500, 0xE502),  # Measure repeats (mrep-1/2/4; strictly same-cp, never cross-swapped)
    (0xE520, 0xE53F),  # Dynamics
    (0xE560, 0xE59F),  # Ornaments
    (0xE5D0, 0xE5EF),  # Brass / jazz inflections
    (0xE610, 0xE63F),  # Bowings / harmonics
    (0xE650, 0xE67F),  # Pedals
    (0xE870, 0xE87F),  # Chord symbols
    (0xE880, 0xE88F),  # Tuplet digits
    (0xEA50, 0xEA6F),  # Figured bass
    (0xEAA0, 0xEABF),  # Arpeggios
)

# GT-invariant SMuFL allograph swaps (run independently of glyph_mix_prob):
# source_cp -> ((target_allograph_cps...), probability)
# NOTE: Never morph stacc (0xE4A2) into sharp wedge (0xE4A8) or cross-swap mrep 0xE500..0xE502.
_ALLOGRAPH_SWAPS: Dict[int, Tuple[Tuple[int, ...], float]] = {
    0xE052: ((0xE051,), 0.25),          # gClef8vb -> double-G tenor allograph
    0xE069: ((0xE06A,), 0.35),          # unpitchedPercussionClef1 -> hollow-box percussion allograph
    0xE06D: ((0xE06E,), 0.35),          # 6stringTabClef -> sans-serif TAB clef
    0xE4E5: ((0xE4E6,), 0.15),          # restQuarter -> reversed-hook quarter rest
    0xE047: ((0xE04A,), 0.25),          # segno -> serpent segno
    0xE048: ((0xE049,), 0.25),          # coda -> square coda
    0xE4C0: ((0xE4C4, 0xE4C6), 0.20),   # fermataAbove -> triangular (E4C4) or square (E4C6) fermata
}

# Backward-compatible alias for clef-only allographs
_CLEF_ALLOGRAPH_SWAPS: Dict[int, Tuple[int, float]] = {
    0xE052: (0xE051, 0.25),
    0xE069: (0xE06A, 0.35),
    0xE06D: (0xE06E, 0.35),
}

_SMUFL_DYNAM_CHAR_MAP: Dict[str, str] = {
    "E520": "p",
    "E521": "m",
    "E522": "f",
    "E523": "r",
    "E524": "s",
    "E525": "z",
    "E526": "n",
    "E527": "pppppp",
    "E528": "ppppp",
    "E529": "pppp",
    "E52A": "ppp",
    "E52B": "pp",
    "E52C": "mp",
    "E52D": "mf",
    "E52E": "pf",
    "E52F": "ff",
    "E530": "fff",
    "E531": "ffff",
    "E532": "fffff",
    "E533": "ffffff",
    "E534": "fp",
    "E535": "fz",
    "E536": "sf",
    "E537": "sfp",
    "E538": "sfpp",
    "E539": "sfz",
    "E53A": "sfzp",
    "E53B": "sffz",
    "E53C": "rf",
    "E53D": "rfz",
}

REH_ENCLOSURE_STYLES: Tuple[str, ...] = (
    "single_box",
    "double_box",
    "circle",
    "plain",
    "shaded",
)
OCTAVE_DASH_STYLES: Tuple[str, ...] = (
    "dotted",
    "short_dash",
    "long_dash",
    "solid",
)
SLUR_DASHED_PROB: float = 0.05
DYNAM_ITALIC_TEXT_PROB: float = 0.25

_RE_SLUR_FIRST_CUBIC = re.compile(
    r"^\s*M\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s*C\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s+([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
    r"\s+([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)"
)

_RE_DEF_CODEPOINT = re.compile(r"^([0-9A-Fa-f]{4,5})(?:-|$)")
_RE_HREF_CODEPOINT = re.compile(r"^#([0-9A-Fa-f]{4,5})(?:-|$)")
_RE_TRANSLATE = re.compile(
    r"translate\(\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)\s*\)"
)
_RE_SCALE = re.compile(
    r"scale\(\s*([+-]?\d+(?:\.\d+)?)(?:\s*[,\s]\s*([+-]?\d+(?:\.\d+)?))?\s*\)"
)
_RE_STAFF_Y = re.compile(r"M\s*[+-]?\d+(?:\.\d+)?\s+([+-]?\d+(?:\.\d+)?)")
_RE_HORIZ_LINE = re.compile(
    r"^\s*M\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+L\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s*$"
)

# Process-local caches to keep perturbation latency in the 5-20 ms band.
_VEROVIO_RESOURCE_DIR: Optional[Path] = None
_VEROVIO_XML_GLYPH_CACHE: Dict[Tuple[str, str], Optional[str]] = {}
_OTF_GLYPH_CACHE: Dict[Tuple[str, int], Optional[Tuple[str, float]]] = {}
_OTF_FONT_CACHE: Dict[str, Any] = {}
_MAX_CACHED_OTF_FONTS = 16


def _is_safe_swap_codepoint(cp: int) -> bool:
    for lo, hi in _SAFE_SWAP_RANGES:
        if lo <= cp <= hi:
            return True
    return False


def _get_verovio_resource_dir() -> Optional[Path]:
    global _VEROVIO_RESOURCE_DIR
    if _VEROVIO_RESOURCE_DIR is not None:
        return _VEROVIO_RESOURCE_DIR
    try:
        import verovio  # type: ignore

        rp = Path(verovio.toolkit().getResourcePath())
        if rp.is_dir():
            _VEROVIO_RESOURCE_DIR = rp
            return rp
    except Exception:
        pass
    return None


def _load_builtin_donor_glyph(font_name: str, hex_cp: str) -> Optional[str]:
    """Load SMuFL glyph path ``d`` from Verovio's built-in XML glyph library (cached)."""
    key = (font_name, hex_cp.upper())
    if key in _VEROVIO_XML_GLYPH_CACHE:
        return _VEROVIO_XML_GLYPH_CACHE[key]

    rp = _get_verovio_resource_dir()
    if rp is None:
        _VEROVIO_XML_GLYPH_CACHE[key] = None
        return None

    glyph_xml = rp / font_name / f"{hex_cp.upper()}.xml"
    if not glyph_xml.is_file():
        _VEROVIO_XML_GLYPH_CACHE[key] = None
        return None

    try:
        g_root = ET.parse(str(glyph_xml)).getroot()
        for el in g_root.iter():
            if el.tag.endswith("path") and el.attrib.get("d"):
                d_str = el.attrib["d"]
                _VEROVIO_XML_GLYPH_CACHE[key] = d_str
                return d_str
    except Exception:
        pass
    _VEROVIO_XML_GLYPH_CACHE[key] = None
    return None


def _load_otf_donor_glyph(font_path: Path, cp: int) -> Optional[Tuple[str, float]]:
    """Extract SMuFL glyph ``(path_d, units_per_em)`` from a staged OTF/TTF via fontTools (cached)."""
    fp_str = str(font_path)
    key = (fp_str, int(cp))
    if key in _OTF_GLYPH_CACHE:
        return _OTF_GLYPH_CACHE[key]

    try:
        from fontTools.pens.svgPathPen import SVGPathPen  # type: ignore
        from fontTools.ttLib import TTFont  # type: ignore
    except Exception:
        _OTF_GLYPH_CACHE[key] = None
        return None

    tt_info = _OTF_FONT_CACHE.get(fp_str)
    if tt_info is None:
        if len(_OTF_FONT_CACHE) >= _MAX_CACHED_OTF_FONTS:
            # Evict oldest cached font handle to bound memory
            oldest_k = next(iter(_OTF_FONT_CACHE))
            old_entry = _OTF_FONT_CACHE.pop(oldest_k, None)
            if old_entry is not None:
                try:
                    old_entry[0].close()
                except Exception:
                    pass
        try:
            tt = TTFont(fp_str, lazy=True)
            upm = float(tt["head"].unitsPerEm or 1000.0)
            cmap = tt.getBestCmap() or {}
            gs = tt.getGlyphSet()
            tt_info = (tt, upm, cmap, gs)
            _OTF_FONT_CACHE[fp_str] = tt_info
        except Exception:
            _OTF_GLYPH_CACHE[key] = None
            return None

    _, upm, cmap, gs = tt_info
    gname = cmap.get(int(cp))
    if not gname or gname not in gs:
        _OTF_GLYPH_CACHE[key] = None
        return None

    try:
        pen = SVGPathPen(gs)
        gs[gname].draw(pen)
        d_str = pen.getCommands().strip()
        if not d_str:
            _OTF_GLYPH_CACHE[key] = None
            return None
        res = (d_str, upm)
        _OTF_GLYPH_CACHE[key] = res
        return res
    except Exception:
        _OTF_GLYPH_CACHE[key] = None
        return None


def _estimate_staff_space_units(root: ET.Element) -> float:
    """Measure 1 staff space in Verovio SVG user units from the first ``.staff`` group."""
    for el in root.iter():
        if el.tag.endswith("g") and "staff" in el.attrib.get("class", "").split():
            ys: List[float] = []
            for ch in el:
                if ch.tag.endswith("path"):
                    d = ch.attrib.get("d", "")
                    m = _RE_STAFF_Y.match(d)
                    if m:
                        ys.append(float(m.group(1)))
                        if len(ys) >= 2:
                            diff = abs(ys[1] - ys[0])
                            if 40.0 <= diff <= 600.0:
                                return diff
                            break
    return 180.0


def _scale_stroke_width(el: ET.Element, factor: float, lo: float = 3.0, hi: float = 90.0) -> bool:
    sw_raw = el.attrib.get("stroke-width")
    if not sw_raw:
        return False
    try:
        val = float(sw_raw.replace("px", "").strip())
    except ValueError:
        return False
    new_val = max(lo, min(hi, val * factor))
    el.attrib["stroke-width"] = f"{new_val:.2f}".rstrip("0").rstrip(".")
    return True


def _load_donor_glyph(
    kind: str,
    src: Any,
    cp: int,
) -> Optional[Tuple[str, str, str]]:
    """Load `(path_d, transform_str, donor_label)` for `cp` from a builtin or OTF donor."""
    hex_cp = f"{cp:04X}"
    if kind == "builtin":
        d_str = _load_builtin_donor_glyph(str(src), hex_cp)
        if d_str:
            return d_str, "scale(1,-1)", str(src)
        return None
    fp = Path(src)
    res = _load_otf_donor_glyph(fp, cp)
    if res is None:
        return None
    d_str, upm = res
    scale_s = 1000.0 / max(100.0, upm)
    if abs(scale_s - 1.0) < 1e-4:
        tf = "scale(1,-1)"
    else:
        tf = f"scale({scale_s:.4f},{-scale_s:.4f})"
    return d_str, tf, fp.stem


def _build_donor_pool(
    rng: random.Random,
    donor_smufl_fonts: Optional[Sequence[Path]] = None,
) -> List[Tuple[str, Any]]:
    """Build donor SMuFL font pool: built-in Verovio XMLs + up to 3 sampled staged OTF/TTFs."""
    donors: List[Tuple[str, Any]] = [("builtin", name) for name in BUILTIN_VEROVIO_DONOR_FONTS]
    if donor_smufl_fonts:
        valid_paths = [Path(p) for p in donor_smufl_fonts if Path(p).is_file()]
        if valid_paths:
            k = min(3, len(valid_paths))
            for fp in rng.sample(valid_paths, k):
                donors.append(("otf", fp))
    return donors


def _apply_allograph_swaps(
    defs_el: ET.Element,
    rng: random.Random,
    donor_smufl_fonts: Optional[Sequence[Path]] = None,
    force_allographs: bool = False,
) -> Tuple[int, List[str], set[str], Dict[str, str]]:
    """Apply GT-invariant SMuFL allograph swaps inside ``<defs>`` independently of ``glyph_mix_prob``.

    Covers:
    - ``E052 -> E051`` (25%, double-G tenor clef)
    - ``E069 -> E06A`` (35%, hollow-box percussion clef)
    - ``E06D -> E06E`` (35%, sans-serif TAB clef)
    - ``E4E5 -> E4E6`` (15%, reversed-hook quarter rest)
    - ``E047 -> E04A`` (25%, serpent segno)
    - ``E048 -> E049`` (25%, square coda)
    - ``E4C0 -> (E4C4, E4C6)`` (20%, triangular / square fermata)
    """
    donors = _build_donor_pool(rng, donor_smufl_fonts)
    if not donors:
        return 0, [], set(), {}

    active_donors = rng.sample(donors, min(len(donors), rng.randint(1, 2)))
    swapped = 0
    used_donor_names: List[str] = []
    swapped_ids: set[str] = set()
    applied_map: Dict[str, str] = {}

    for child in defs_el:
        gid = child.attrib.get("id", "")
        m = _RE_DEF_CODEPOINT.match(gid)
        if not m:
            continue
        hex_cp = m.group(1).upper()
        try:
            cp = int(hex_cp, 16)
        except ValueError:
            continue

        allograph = _ALLOGRAPH_SWAPS.get(cp)
        if allograph is None:
            continue

        target_cps, prob = allograph
        if not force_allographs and (rng.random() >= prob):
            continue

        path_el = None
        for sub in child:
            if sub.tag.endswith("path"):
                path_el = sub
                break
        if path_el is None:
            continue

        target_cp = rng.choice(target_cps)
        loaded_allo = None
        for kind, src in active_donors:
            loaded_allo = _load_donor_glyph(kind, src, target_cp)
            if loaded_allo is not None:
                break
        if loaded_allo is None:
            for kind, src in donors:
                loaded_allo = _load_donor_glyph(kind, src, target_cp)
                if loaded_allo is not None:
                    break
        if loaded_allo is not None:
            d_str, tf_str, donor_lbl = loaded_allo
            path_el.attrib["d"] = d_str
            path_el.attrib["transform"] = tf_str
            swapped += 1
            swapped_ids.add(gid)
            applied_map[f"{cp:04X}"] = f"{target_cp:04X}"
            if donor_lbl not in used_donor_names:
                used_donor_names.append(donor_lbl)

    return swapped, used_donor_names, swapped_ids, applied_map


def _apply_glyph_defs_mixing(
    defs_el: ET.Element,
    rng: random.Random,
    donor_smufl_fonts: Optional[Sequence[Path]] = None,
    swap_fraction: float = 0.35,
    skip_ids: Optional[set[str]] = None,
) -> Tuple[int, List[str]]:
    """Swap a subset of SMuFL glyph ``<path>`` definitions inside ``<defs>`` (same codepoint across donor fonts)."""
    donors = _build_donor_pool(rng, donor_smufl_fonts)
    if not donors:
        return 0, []

    # Choose 1-2 active donors for this page so glyph styles stay semi-coherent
    active_donors = rng.sample(donors, min(len(donors), rng.randint(1, 2)))
    swapped = 0
    used_donor_names: List[str] = []

    for child in defs_el:
        gid = child.attrib.get("id", "")
        if skip_ids and gid in skip_ids:
            continue
        m = _RE_DEF_CODEPOINT.match(gid)
        if not m:
            continue
        hex_cp = m.group(1).upper()
        try:
            cp = int(hex_cp, 16)
        except ValueError:
            continue
        if not _is_safe_swap_codepoint(cp):
            continue

        path_el = None
        for sub in child:
            if sub.tag.endswith("path"):
                path_el = sub
                break
        if path_el is None:
            continue

        if rng.random() > swap_fraction:
            continue

        kind, src = rng.choice(active_donors)
        loaded = _load_donor_glyph(kind, src, cp)
        if loaded is not None:
            d_str, tf_str, donor_lbl = loaded
            path_el.attrib["d"] = d_str
            path_el.attrib["transform"] = tf_str
            swapped += 1
            if donor_lbl not in used_donor_names:
                used_donor_names.append(donor_lbl)

    return swapped, used_donor_names


def _apply_defs_stroke_dilation(
    defs_el: ET.Element,
    stroke_width_defs: float,
    linecap: str = "round",
    linejoin: str = "round",
) -> None:
    """Apply subtle uniform ink-spread dilation to glyph paths inside ``<defs>``."""
    sw_str = f"{stroke_width_defs:.2f}".rstrip("0").rstrip(".")
    for child in defs_el:
        for sub in child:
            if sub.tag.endswith("path"):
                sub.attrib["stroke"] = "currentColor"
                sub.attrib["stroke-width"] = sw_str
                sub.attrib["stroke-linecap"] = linecap
                sub.attrib["stroke-linejoin"] = linejoin


def _jitter_use_transforms(
    root: ET.Element,
    rng: random.Random,
    max_dx_units: float,
    max_dy_units: float,
    scale_jitter: float = 0.015,
) -> int:
    """Apply subtle letterpress-punch micro-jitter to ``<use>`` glyph transforms."""
    jittered = 0
    for el in root.iter():
        if not el.tag.endswith("use"):
            continue
        tf = el.attrib.get("transform", "")
        if not tf or "translate(" not in tf:
            continue

        def _repl_translate(match: re.Match[str]) -> str:
            x = float(match.group(1)) + rng.uniform(-max_dx_units, max_dx_units)
            y = float(match.group(2)) + rng.uniform(-max_dy_units, max_dy_units)
            return f"translate({x:.1f}, {y:.1f})"

        new_tf = _RE_TRANSLATE.sub(_repl_translate, tf, count=1)

        if scale_jitter > 0.0 and "scale(" in new_tf:
            def _repl_scale(match: re.Match[str]) -> str:
                sx = float(match.group(1))
                sy = float(match.group(2)) if match.group(2) is not None else sx
                f_x = 1.0 + rng.uniform(-scale_jitter, scale_jitter)
                f_y = 1.0 + rng.uniform(-scale_jitter, scale_jitter)
                return f"scale({sx * f_x:.4f}, {sy * f_y:.4f})"

            new_tf = _RE_SCALE.sub(_repl_scale, new_tf, count=1)

        if new_tf != tf:
            el.attrib["transform"] = new_tf
            jittered += 1
    return jittered


def _segment_staff_lines(
    root: ET.Element,
    rng: random.Random,
    staff_sp: float,
) -> int:
    """Micro-segment horizontal ``<g class="staff">`` lines (Breitkopf mosaic type)."""
    segmented = 0
    seg_lo = max(120.0, staff_sp * 1.1)
    seg_hi = max(seg_lo + 40.0, staff_sp * 2.6)
    max_y_jit = staff_sp * 0.025  # <= 2.5% of a staff space (pitch-safe)

    for el in root.iter():
        if not el.tag.endswith("g") or "staff" not in el.attrib.get("class", "").split():
            continue
        for ch in el:
            if not ch.tag.endswith("path"):
                continue
            d = ch.attrib.get("d", "")
            m = _RE_HORIZ_LINE.match(d)
            if not m:
                continue
            x1, y1, x2, y2 = (
                float(m.group(1)),
                float(m.group(2)),
                float(m.group(3)),
                float(m.group(4)),
            )
            if abs(y2 - y1) > 2.0 or abs(x2 - x1) < seg_lo * 1.5:
                continue
            if x2 < x1:
                x1, x2 = x2, x1
            parts: List[str] = []
            cur = x1
            while cur < x2:
                step = rng.uniform(seg_lo, seg_hi)
                gap = rng.uniform(1.5, 9.0) if (cur + step) < x2 else 0.0
                end_x = min(x2, cur + step)
                if end_x > cur + 10.0:
                    yj = y1 + rng.uniform(-max_y_jit, max_y_jit)
                    parts.append(f"M{cur:.1f} {yj:.1f} L{end_x:.1f} {yj:.1f}")
                cur = end_x + gap
            if parts:
                ch.attrib["d"] = " ".join(parts)
                segmented += 1
    return segmented


def _parse_polyline_points(pts_str: str) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for tok in pts_str.strip().split():
        if "," not in tok:
            continue
        xs, ys = tok.split(",", 1)
        try:
            pts.append((float(xs), float(ys)))
        except ValueError:
            continue
    return pts


def _format_polyline_points(pts: Sequence[Tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _shift_tuplet_num_y(tuplet_num_el: ET.Element, dy: float) -> None:
    if abs(dy) < 1e-3:
        return
    for ch in tuplet_num_el:
        if ch.tag.endswith("use"):
            tf = ch.attrib.get("transform", "")
            if "translate(" in tf:
                def _repl(match: re.Match[str]) -> str:
                    x = float(match.group(1))
                    y = float(match.group(2)) + dy
                    return f"translate({x:.1f}, {y:.1f})"

                ch.attrib["transform"] = _RE_TRANSLATE.sub(_repl, tf, count=1)
        elif ch.tag.endswith("text") and "y" in ch.attrib:
            try:
                ch.attrib["y"] = f"{float(ch.attrib['y']) + dy:.1f}"
            except ValueError:
                pass


def _perturb_tuplet_elements(
    root: ET.Element,
    rng: random.Random,
    staff_sp: float,
    bracket_shape: Optional[str] = None,
    use_text_numeral: Optional[bool] = None,
    erase_bg: Optional[bool] = None,
    text_font_family: Optional[str] = None,
) -> Dict[str, Any]:
    """In-place fast (~1-3 ms) visual rewriter for `<g class="tuplet">` elements."""
    chosen_shape = (
        bracket_shape
        if bracket_shape is not None
        else rng.choices(TUPLET_BRACKET_SHAPES, weights=TUPLET_BRACKET_SHAPE_WEIGHTS, k=1)[0]
    )
    if chosen_shape not in TUPLET_BRACKET_SHAPES:
        raise ValueError(
            f"Unknown tuplet bracket_shape={chosen_shape!r}; expected one of {TUPLET_BRACKET_SHAPES}"
        )

    chosen_text_num = (
        bool(use_text_numeral)
        if use_text_numeral is not None
        else (rng.random() < TUPLET_TEXT_NUMERAL_PROB)
    )
    chosen_erase_bg = (
        bool(erase_bg)
        if erase_bg is not None
        else (rng.random() < TUPLET_ERASE_BG_PROB)
    )

    # Consistent per-page numeral typography choice
    num_typo_style = rng.choice(("upright_bold_serif", "italic_serif", "sans_serif"))
    num_scale_jitter = round(rng.uniform(0.78, 1.28), 3)
    safe_staged = (
        text_font_family.replace("'", "").strip()
        if text_font_family and text_font_family.strip() not in ("serif", "sans-serif")
        else ""
    )

    if num_typo_style == "upright_bold_serif":
        font_family_css = (
            f"'{safe_staged}', Georgia, 'Times New Roman', serif"
            if safe_staged
            else "Georgia, 'Times New Roman', serif"
        )
        font_weight = "bold"
        font_style = "normal"
    elif num_typo_style == "italic_serif":
        font_family_css = (
            f"'{safe_staged}', Georgia, 'Times New Roman', serif"
            if safe_staged
            else "Georgia, 'Times New Roman', serif"
        )
        font_weight = rng.choice(("bold", "normal"))
        font_style = "italic"
    else:  # sans_serif
        font_family_css = (
            f"'{safe_staged}', Arial, 'Liberation Sans', sans-serif"
            if safe_staged
            else "Arial, 'Liberation Sans', sans-serif"
        )
        font_weight = "bold"
        font_style = rng.choice(("normal", "italic"))

    svg_path_tag = f"{{{SVG_NS}}}path"
    svg_poly_tag = f"{{{SVG_NS}}}polyline"
    svg_text_tag = f"{{{SVG_NS}}}text"
    svg_rect_tag = f"{{{SVG_NS}}}rect"
    xlink_href_key = f"{{{XLINK_NS}}}href"

    tuplets_seen = 0
    brackets_modified = 0
    numerals_to_text = 0
    erase_bg_added = 0

    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        classes = el.attrib.get("class", "").split()
        if "tuplet" not in classes:
            continue

        tuplets_seen += 1
        bracket_g: Optional[ET.Element] = None
        num_g: Optional[ET.Element] = None
        for ch in list(el):
            if ch.tag.endswith("g"):
                c_list = ch.attrib.get("class", "").split()
                if "tupletBracket" in c_list:
                    bracket_g = ch
                elif "tupletNum" in c_list:
                    num_g = ch

        # 1. Bracket geometry rewrite
        out_dy_sign = -1.0  # default above
        if bracket_g is not None:
            polylines = [c for c in list(bracket_g) if c.tag.endswith("polyline")]
            parsed_polys = [_parse_polyline_points(p.attrib.get("points", "")) for p in polylines]

            # Infer outward direction from first polyline hook vector
            if parsed_polys and len(parsed_polys[0]) >= 2:
                dy_hook = parsed_polys[0][1][1] - parsed_polys[0][0][1]
                out_dy_sign = 1.0 if dy_hook > 0.0 else -1.0

            if polylines and chosen_shape == "keep_straight":
                # Optional hook-length / flare jitter
                if rng.random() < 0.55:
                    hook_scale = rng.uniform(0.65, 1.45)
                    flare_dx = rng.uniform(-staff_sp * 0.12, staff_sp * 0.12)
                    for p_el, pts in zip(polylines, parsed_polys):
                        if len(pts) == 3:
                            hx, hy = pts[0]
                            cx, cy = pts[1]
                            new_hx = cx + (hx - cx) * hook_scale + flare_dx
                            new_hy = cy + (hy - cy) * hook_scale
                            p_el.attrib["points"] = _format_polyline_points(
                                [(new_hx, new_hy), pts[1], pts[2]]
                            )
                            brackets_modified += 1
                        elif len(pts) == 4:
                            h1x, h1y = pts[0]
                            c1x, c1y = pts[1]
                            c2x, c2y = pts[2]
                            h2x, h2y = pts[3]
                            nh1 = (c1x + (h1x - c1x) * hook_scale - flare_dx, c1y + (h1y - c1y) * hook_scale)
                            nh2 = (c2x + (h2x - c2x) * hook_scale + flare_dx, c2y + (h2y - c2y) * hook_scale)
                            p_el.attrib["points"] = _format_polyline_points([nh1, pts[1], pts[2], nh2])
                            brackets_modified += 1

            elif polylines and chosen_shape == "curved_slur_arc":
                sw = polylines[0].attrib.get("stroke-width", "18")
                use_continuous = (len(parsed_polys) == 1) or (rng.random() < 0.35)
                for p_el in polylines:
                    bracket_g.remove(p_el)

                if len(parsed_polys) == 2 and len(parsed_polys[0]) >= 3 and len(parsed_polys[1]) >= 3:
                    p1h, p1c, p1g = parsed_polys[0][0], parsed_polys[0][1], parsed_polys[0][2]
                    p2h, p2c, p2g = parsed_polys[1][0], parsed_polys[1][1], parsed_polys[1][2]
                    if use_continuous:
                        mx = 0.5 * (p1c[0] + p2c[0])
                        my = 0.5 * (p1c[1] + p2c[1]) + out_dy_sign * staff_sp * 0.42
                        d_arc = f"M{p1h[0]:.1f} {p1h[1]:.1f} Q{mx:.1f} {my:.1f} {p2h[0]:.1f} {p2h[1]:.1f}"
                        ET.SubElement(
                            bracket_g,
                            svg_path_tag,
                            {
                                "d": d_arc,
                                "fill": "none",
                                "stroke": "currentColor",
                                "stroke-width": sw,
                                "stroke-linecap": "round",
                            },
                        )
                        if num_g is not None and not chosen_erase_bg:
                            _shift_tuplet_num_y(num_g, out_dy_sign * staff_sp * 0.55)
                    else:
                        c1x = p1c[0] + 0.15 * (p1c[0] - p1h[0])
                        c1y = p1c[1] + 0.15 * (p1c[1] - p1h[1])
                        c2x = p2c[0] + 0.15 * (p2c[0] - p2h[0])
                        c2y = p2c[1] + 0.15 * (p2c[1] - p2h[1])
                        ET.SubElement(
                            bracket_g,
                            svg_path_tag,
                            {
                                "d": f"M{p1h[0]:.1f} {p1h[1]:.1f} Q{c1x:.1f} {c1y:.1f} {p1g[0]:.1f} {p1g[1]:.1f}",
                                "fill": "none",
                                "stroke": "currentColor",
                                "stroke-width": sw,
                                "stroke-linecap": "round",
                            },
                        )
                        ET.SubElement(
                            bracket_g,
                            svg_path_tag,
                            {
                                "d": f"M{p2g[0]:.1f} {p2g[1]:.1f} Q{c2x:.1f} {c2y:.1f} {p2h[0]:.1f} {p2h[1]:.1f}",
                                "fill": "none",
                                "stroke": "currentColor",
                                "stroke-width": sw,
                                "stroke-linecap": "round",
                            },
                        )
                    brackets_modified += 1
                elif len(parsed_polys) >= 1 and len(parsed_polys[0]) >= 4:
                    p1h, p1c, p2c, p2h = parsed_polys[0][0], parsed_polys[0][1], parsed_polys[0][2], parsed_polys[0][3]
                    mx = 0.5 * (p1c[0] + p2c[0])
                    my = 0.5 * (p1c[1] + p2c[1]) + out_dy_sign * staff_sp * 0.42
                    ET.SubElement(
                        bracket_g,
                        svg_path_tag,
                        {
                            "d": f"M{p1h[0]:.1f} {p1h[1]:.1f} Q{mx:.1f} {my:.1f} {p2h[0]:.1f} {p2h[1]:.1f}",
                            "fill": "none",
                            "stroke": "currentColor",
                            "stroke-width": sw,
                            "stroke-linecap": "round",
                        },
                    )
                    brackets_modified += 1

            elif polylines and chosen_shape == "unbroken_straight":
                if len(parsed_polys) == 2 and len(parsed_polys[0]) >= 2 and len(parsed_polys[1]) >= 2:
                    sw = polylines[0].attrib.get("stroke-width", "18")
                    p1h, p1c = parsed_polys[0][0], parsed_polys[0][1]
                    p2h, p2c = parsed_polys[1][0], parsed_polys[1][1]
                    for p_el in polylines:
                        bracket_g.remove(p_el)
                    ET.SubElement(
                        bracket_g,
                        svg_poly_tag,
                        {
                            "points": _format_polyline_points([p1h, p1c, p2c, p2h]),
                            "fill": "none",
                            "stroke": "currentColor",
                            "stroke-width": sw,
                            "stroke-linecap": "butt",
                            "stroke-linejoin": "miter",
                        },
                    )
                    if num_g is not None:
                        _shift_tuplet_num_y(num_g, out_dy_sign * staff_sp * rng.uniform(0.55, 0.90))
                    brackets_modified += 1

            elif polylines and chosen_shape == "headless_or_bare":
                if rng.random() < 0.50:
                    # Bare numeral: drop bracket lines completely
                    for p_el in polylines:
                        bracket_g.remove(p_el)
                else:
                    # Headless bracket: drop vertical hooks, keep horizontal/angled arms only
                    for p_el, pts in zip(polylines, parsed_polys):
                        if len(pts) == 3:
                            p_el.attrib["points"] = _format_polyline_points([pts[1], pts[2]])
                        elif len(pts) == 4:
                            p_el.attrib["points"] = _format_polyline_points([pts[1], pts[2]])
                brackets_modified += 1

        # 2. Numeral typography (<text> replacement) & Erase-Background knockout
        if num_g is not None:
            use_els = [c for c in list(num_g) if c.tag.endswith("use")]
            if use_els:
                xs: List[float] = []
                ys: List[float] = []
                chars: List[str] = []
                all_digits = True
                for u in use_els:
                    tf = u.attrib.get("transform", "")
                    mt = _RE_TRANSLATE.search(tf)
                    if mt:
                        xs.append(float(mt.group(1)))
                        ys.append(float(mt.group(2)))
                    href = u.attrib.get(xlink_href_key) or u.attrib.get("href", "")
                    mh = _RE_HREF_CODEPOINT.match(href)
                    if mh and mh.group(1).upper() in _SMUFL_TUPLET_CHAR_MAP:
                        chars.append(_SMUFL_TUPLET_CHAR_MAP[mh.group(1).upper()])
                    else:
                        all_digits = False

                if xs and ys:
                    # Approximate visual center of the glyph run
                    glyph_half_w = staff_sp * 0.34
                    cx = 0.5 * (min(xs) + max(xs)) + glyph_half_w
                    cy = sum(ys) / len(ys)
                    n_chars = max(1, len(chars) if chars else len(use_els))

                    if chosen_text_num and all_digits and chars:
                        digits_str = "".join(chars)
                        font_size = staff_sp * 1.45 * num_scale_jitter
                        for u in use_els:
                            num_g.remove(u)
                        txt_el = ET.SubElement(
                            num_g,
                            svg_text_tag,
                            {
                                "x": f"{cx:.1f}",
                                "y": f"{cy:.1f}",
                                "text-anchor": "middle",
                                "font-size": f"{font_size:.1f}",
                                "font-family": font_family_css,
                                "font-weight": font_weight,
                                "font-style": font_style,
                                "fill": "currentColor",
                            },
                        )
                        txt_el.text = digits_str
                        numerals_to_text += 1

                    if chosen_erase_bg:
                        box_w = (n_chars * 0.85 + 0.45) * staff_sp * (num_scale_jitter if chosen_text_num else 1.0)
                        box_h = 1.25 * staff_sp * (num_scale_jitter if chosen_text_num else 1.0)
                        rect_el = ET.Element(
                            svg_rect_tag,
                            {
                                "x": f"{cx - 0.5 * box_w:.1f}",
                                "y": f"{cy - 0.78 * box_h:.1f}",
                                "width": f"{box_w:.1f}",
                                "height": f"{box_h:.1f}",
                                "fill": "#ffffff",
                                "stroke": "none",
                                "class": "tupletEraseBg",
                            },
                        )
                        num_g.insert(0, rect_el)
                        erase_bg_added += 1

                        # Ensure tupletNum renders AFTER tupletBracket so white rect knocks out bracket
                        if bracket_g is not None:
                            children_list = list(el)
                            try:
                                idx_num = children_list.index(num_g)
                                idx_brk = children_list.index(bracket_g)
                                if idx_num < idx_brk:
                                    el.remove(num_g)
                                    el.insert(idx_brk, num_g)
                            except ValueError:
                                pass

    return {
        "bracket_shape": chosen_shape,
        "use_text_numeral": chosen_text_num,
        "numeral_typo_style": num_typo_style if chosen_text_num else "smufl",
        "numeral_scale_jitter": num_scale_jitter if chosen_text_num else 1.0,
        "erase_bg": chosen_erase_bg,
        "tuplets_seen": tuplets_seen,
        "brackets_modified": brackets_modified,
        "numerals_to_text": numerals_to_text,
        "erase_bg_added": erase_bg_added,
    }


def perturb_tuplet_svg(
    svg_text: str,
    rng: random.Random,
    bracket_shape: Optional[str] = None,
    use_text_numeral: Optional[bool] = None,
    erase_bg: Optional[bool] = None,
    text_font_family: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Standalone fast (~1-3 ms) ``<g class="tuplet">`` visual rewriter on an SVG string."""
    t0 = time.perf_counter()
    if "tuplet" not in svg_text:
        return svg_text, {
            "bracket_shape": bracket_shape or "keep_straight",
            "use_text_numeral": bool(use_text_numeral) if use_text_numeral is not None else False,
            "numeral_typo_style": "smufl",
            "numeral_scale_jitter": 1.0,
            "erase_bg": bool(erase_bg) if erase_bg is not None else False,
            "tuplets_seen": 0,
            "brackets_modified": 0,
            "numerals_to_text": 0,
            "erase_bg_added": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    root = ET.fromstring(svg_text)
    staff_sp = _estimate_staff_space_units(root)
    meta = _perturb_tuplet_elements(
        root=root,
        rng=rng,
        staff_sp=staff_sp,
        bracket_shape=bracket_shape,
        use_text_numeral=use_text_numeral,
        erase_bg=erase_bg,
        text_font_family=text_font_family,
    )
    out_svg = ET.tostring(root, encoding="unicode")
    meta["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return out_svg, meta


def _perturb_slur_tie_elements(
    root: ET.Element,
    rng: random.Random,
    staff_sp: float,
    force_dashed: Optional[bool] = None,
) -> Dict[str, Any]:
    """Editorial dashed-slur/tie perturbation (5% per page by default)."""
    is_dashed = bool(force_dashed) if force_dashed is not None else (rng.random() < SLUR_DASHED_PROB)
    modified = 0
    if is_dashed:
        sw_val = max(6.0, staff_sp * rng.uniform(0.14, 0.22))
        dash_on = max(16.0, staff_sp * rng.uniform(0.28, 0.45))
        dash_off = max(14.0, staff_sp * rng.uniform(0.22, 0.38))
        sw_str = f"{sw_val:.1f}"
        dash_str = f"{dash_on:.1f} {dash_off:.1f}"
        for el in root.iter():
            if not el.tag.endswith("g"):
                continue
            classes = el.attrib.get("class", "").split()
            if "slur" not in classes and "tie" not in classes:
                continue
            for ch in el:
                if not ch.tag.endswith("path"):
                    continue
                d_attr = ch.attrib.get("d", "")
                mc = _RE_SLUR_FIRST_CUBIC.match(d_attr)
                if mc:
                    ch.attrib["d"] = (
                        f"M{mc.group(1)},{mc.group(2)} "
                        f"C{mc.group(3)},{mc.group(4)} "
                        f"{mc.group(5)},{mc.group(6)} "
                        f"{mc.group(7)},{mc.group(8)}"
                    )
                ch.attrib["fill"] = "none"
                ch.attrib["stroke"] = "currentColor"
                ch.attrib["stroke-width"] = sw_str
                ch.attrib["stroke-dasharray"] = dash_str
                ch.attrib["stroke-linecap"] = "round"
                modified += 1
    return {
        "slur_line": "dashed" if is_dashed else "solid",
        "slurs_dashed": modified,
    }


def _perturb_hairpin_elements(
    root: ET.Element,
    rng: random.Random,
) -> Dict[str, Any]:
    """Jitter stroke-width and vertical aperture on ``<g class="hairpin">`` polylines."""
    modified = 0
    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        if "hairpin" not in el.attrib.get("class", "").split():
            continue
        for ch in el:
            if not ch.tag.endswith("polyline"):
                continue
            _scale_stroke_width(ch, rng.uniform(0.70, 1.45), lo=6.0, hi=55.0)
            pts = _parse_polyline_points(ch.attrib.get("points", ""))
            if len(pts) == 3:
                p0, p1, p2 = pts[0], pts[1], pts[2]
                y_mid = 0.5 * (p0[1] + p2[1])
                ap_scale = rng.uniform(0.75, 1.32)
                new_p0 = (p0[0], y_mid + (p0[1] - y_mid) * ap_scale)
                new_p2 = (p2[0], y_mid + (p2[1] - y_mid) * ap_scale)
                ch.attrib["points"] = _format_polyline_points([new_p0, p1, new_p2])
            modified += 1
    return {"hairpins_perturbed": modified}


def _perturb_dynam_elements(
    root: ET.Element,
    rng: random.Random,
    staff_sp: float,
    text_font_family: Optional[str] = None,
    force_italic_text: Optional[bool] = None,
) -> Dict[str, Any]:
    """Swap SMuFL ``<g class="dynam">`` ``<use>`` glyphs to plain-text italic ``<text>`` (25% per page)."""
    use_italic = (
        bool(force_italic_text)
        if force_italic_text is not None
        else (rng.random() < DYNAM_ITALIC_TEXT_PROB)
    )
    swapped = 0
    if not use_italic:
        return {"dyn_style": "smufl", "dynams_swapped": 0}

    safe_staged = (
        text_font_family.replace("'", "").strip()
        if text_font_family and text_font_family.strip() not in ("serif", "sans-serif")
        else ""
    )
    font_family_css = (
        f"'{safe_staged}', Georgia, 'Times New Roman', serif"
        if safe_staged
        else "Georgia, 'Times New Roman', serif"
    )
    font_weight = rng.choice(("bold", "normal"))
    svg_text_tag = f"{{{SVG_NS}}}text"
    xlink_href_key = f"{{{XLINK_NS}}}href"

    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        if "dynam" not in el.attrib.get("class", "").split():
            continue
        use_els = [c for c in list(el) if c.tag.endswith("use")]
        if not use_els:
            continue
        xs: List[float] = []
        ys: List[float] = []
        parts: List[str] = []
        all_mapped = True
        for u in use_els:
            tf = u.attrib.get("transform", "")
            mt = _RE_TRANSLATE.search(tf)
            if mt:
                xs.append(float(mt.group(1)))
                ys.append(float(mt.group(2)))
            href = u.attrib.get(xlink_href_key) or u.attrib.get("href", "")
            mh = _RE_HREF_CODEPOINT.match(href)
            if mh and mh.group(1).upper() in _SMUFL_DYNAM_CHAR_MAP:
                parts.append(_SMUFL_DYNAM_CHAR_MAP[mh.group(1).upper()])
            else:
                all_mapped = False
                break
        if all_mapped and parts and xs and ys:
            dyn_str = "".join(parts)
            font_size = staff_sp * rng.uniform(1.65, 2.05)
            for u in use_els:
                el.remove(u)
            txt_el = ET.SubElement(
                el,
                svg_text_tag,
                {
                    "x": f"{min(xs):.1f}",
                    "y": f"{sum(ys) / len(ys):.1f}",
                    "font-size": f"{font_size:.1f}",
                    "font-family": font_family_css,
                    "font-style": "italic",
                    "font-weight": font_weight,
                    "fill": "currentColor",
                },
            )
            txt_el.text = dyn_str
            swapped += 1

    return {"dyn_style": "italic_text", "dynams_swapped": swapped}


def _perturb_reh_elements(
    root: ET.Element,
    rng: random.Random,
    staff_sp: float,
    reh_style: Optional[str] = None,
) -> Dict[str, Any]:
    """Restyle ``<g class="reh">`` rehearsal mark enclosures (single_box/double_box/circle/plain/shaded)."""
    chosen_style = reh_style if reh_style is not None else rng.choice(REH_ENCLOSURE_STYLES)
    if chosen_style not in REH_ENCLOSURE_STYLES:
        raise ValueError(
            f"Unknown reh_style={chosen_style!r}; expected one of {REH_ENCLOSURE_STYLES}"
        )

    svg_rect_tag = f"{{{SVG_NS}}}rect"
    svg_ellipse_tag = f"{{{SVG_NS}}}ellipse"
    modified = 0

    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        if "reh" not in el.attrib.get("class", "").split():
            continue

        bx: Optional[float] = None
        by: Optional[float] = None
        bw: Optional[float] = None
        bh: Optional[float] = None
        enclosures: List[ET.Element] = []
        text_el: Optional[ET.Element] = None

        for ch in list(el):
            if ch.tag.endswith("rect"):
                enclosures.append(ch)
                if bx is None:
                    try:
                        bx = float(ch.attrib["x"])
                        by = float(ch.attrib["y"])
                        bw = float(ch.attrib["width"])
                        bh = float(ch.attrib["height"])
                    except (KeyError, ValueError):
                        pass
            elif ch.tag.endswith("circle") or ch.tag.endswith("ellipse"):
                enclosures.append(ch)
            elif ch.tag.endswith("text") and text_el is None:
                text_el = ch

        if bx is None or by is None or bw is None or bh is None:
            if text_el is None:
                continue
            try:
                tx = float(text_el.attrib.get("x", "0"))
                ty = float(text_el.attrib.get("y", "0"))
            except ValueError:
                continue
            txt_len = max(1, len("".join(text_el.itertext()).strip()))
            bw = max(staff_sp * 2.2, txt_len * staff_sp * 1.45 + staff_sp * 0.9)
            bh = staff_sp * 2.5
            bx = tx - 0.5 * bw
            by = ty - 0.78 * bh

        for enc in enclosures:
            el.remove(enc)

        sw = f"{max(8.0, staff_sp * rng.uniform(0.09, 0.16)):.1f}"
        if chosen_style == "single_box":
            el.insert(
                0,
                ET.Element(
                    svg_rect_tag,
                    {
                        "x": f"{bx:.1f}",
                        "y": f"{by:.1f}",
                        "width": f"{bw:.1f}",
                        "height": f"{bh:.1f}",
                        "fill": "none",
                        "stroke": "currentColor",
                        "stroke-width": sw,
                    },
                ),
            )
        elif chosen_style == "double_box":
            pad = max(18.0, staff_sp * 0.22)
            el.insert(
                0,
                ET.Element(
                    svg_rect_tag,
                    {
                        "x": f"{bx - pad:.1f}",
                        "y": f"{by - pad:.1f}",
                        "width": f"{bw + 2.0 * pad:.1f}",
                        "height": f"{bh + 2.0 * pad:.1f}",
                        "fill": "none",
                        "stroke": "currentColor",
                        "stroke-width": sw,
                    },
                ),
            )
            el.insert(
                1,
                ET.Element(
                    svg_rect_tag,
                    {
                        "x": f"{bx:.1f}",
                        "y": f"{by:.1f}",
                        "width": f"{bw:.1f}",
                        "height": f"{bh:.1f}",
                        "fill": "none",
                        "stroke": "currentColor",
                        "stroke-width": sw,
                    },
                ),
            )
        elif chosen_style == "circle":
            cx = bx + 0.5 * bw
            cy = by + 0.5 * bh
            rx = max(bw * 0.62, bh * 0.55)
            ry = max(bh * 0.62, staff_sp * 1.35)
            el.insert(
                0,
                ET.Element(
                    svg_ellipse_tag,
                    {
                        "cx": f"{cx:.1f}",
                        "cy": f"{cy:.1f}",
                        "rx": f"{rx:.1f}",
                        "ry": f"{ry:.1f}",
                        "fill": "none",
                        "stroke": "currentColor",
                        "stroke-width": sw,
                    },
                ),
            )
        elif chosen_style == "shaded":
            shade = rng.choice(("#e2e2e2", "#e8e8e8", "#efefef"))
            el.insert(
                0,
                ET.Element(
                    svg_rect_tag,
                    {
                        "x": f"{bx:.1f}",
                        "y": f"{by:.1f}",
                        "width": f"{bw:.1f}",
                        "height": f"{bh:.1f}",
                        "fill": shade,
                        "fill-opacity": "1",
                        "stroke": "currentColor",
                        "stroke-width": sw,
                    },
                ),
            )
        # "plain": all enclosures removed
        modified += 1

    return {"reh_style": chosen_style, "rehs_perturbed": modified}


def _perturb_octave_elements(
    root: ET.Element,
    rng: random.Random,
    staff_sp: float,
    dash_style: Optional[str] = None,
) -> Dict[str, Any]:
    """Jitter ``<g class="octave">`` (8 / 8va / 8vb) extension-line dash style & thickness."""
    chosen_dash = dash_style if dash_style is not None else rng.choice(OCTAVE_DASH_STYLES)
    if chosen_dash not in OCTAVE_DASH_STYLES:
        raise ValueError(
            f"Unknown octave dash_style={chosen_dash!r}; expected one of {OCTAVE_DASH_STYLES}"
        )

    modified = 0
    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        if "octave" not in el.attrib.get("class", "").split():
            continue
        for ch in el:
            if ch.tag.endswith("path"):
                _scale_stroke_width(ch, rng.uniform(0.75, 1.35), lo=6.0, hi=50.0)
                if chosen_dash == "solid":
                    ch.attrib.pop("stroke-dasharray", None)
                    ch.attrib["stroke-linecap"] = "square"
                elif chosen_dash == "dotted":
                    ch.attrib["stroke-dasharray"] = f"{staff_sp * 0.12:.1f} {staff_sp * 0.24:.1f}"
                    ch.attrib["stroke-linecap"] = "round"
                elif chosen_dash == "short_dash":
                    ch.attrib["stroke-dasharray"] = f"{staff_sp * 0.25:.1f} {staff_sp * 0.30:.1f}"
                    ch.attrib["stroke-linecap"] = "butt"
                else:  # long_dash
                    ch.attrib["stroke-dasharray"] = f"{staff_sp * 0.55:.1f} {staff_sp * 0.35:.1f}"
                    ch.attrib["stroke-linecap"] = "square"
                modified += 1
            elif ch.tag.endswith("polyline"):
                _scale_stroke_width(ch, rng.uniform(0.75, 1.35), lo=6.0, hi=50.0)

    return {"octave_dash_style": chosen_dash, "octaves_perturbed": modified}


def _derive_clef_allograph_label(applied_allographs: Dict[str, str]) -> str:
    if applied_allographs.get("E052") == "E051":
        return "double_g"
    if applied_allographs.get("E069") == "E06A":
        return "hollow_perc"
    if applied_allographs.get("E06D") == "E06E":
        return "sans_tab"
    return "standard"


def _derive_fermata_style_label(applied_allographs: Dict[str, str]) -> str:
    tgt = applied_allographs.get("E4C0")
    if tgt == "E4C4":
        return "triangular"
    if tgt == "E4C6":
        return "square"
    return "round"


def sample_print_tech_mode(
    rng: random.Random,
    weights: Optional[Dict[str, float]] = None,
) -> str:
    """Deterministically sample one of the 8 print-tech modes."""
    w_map = weights or DEFAULT_MODE_WEIGHTS
    modes = list(PRINT_TECH_MODES)
    w_vals = [max(0.0, float(w_map.get(m, 1.0))) for m in modes]
    if sum(w_vals) <= 0.0:
        return rng.choice(modes)
    return rng.choices(modes, weights=w_vals, k=1)[0]


def _extract_manifold_fields(
    manifold: Optional[Any],
    manifold_mode: Optional[str],
    archetype_id: Optional[str],
    crowded_touching: Optional[bool],
) -> Tuple[Optional[str], Optional[str], Optional[bool]]:
    """Extract (manifold_mode, archetype_id, crowded_touching) from explicit args or StyleManifoldSample/dict."""
    m_mode = manifold_mode
    arch_id = archetype_id
    crowded = crowded_touching
    if manifold is not None:
        if isinstance(manifold, dict):
            if m_mode is None and manifold.get("manifold_mode") is not None:
                m_mode = str(manifold["manifold_mode"])
            if arch_id is None and manifold.get("archetype_id") is not None:
                arch_id = str(manifold["archetype_id"])
            if crowded is None and manifold.get("crowded_touching") is not None:
                crowded = bool(manifold["crowded_touching"])
        else:
            if m_mode is None and getattr(manifold, "manifold_mode", None) is not None:
                m_mode = str(getattr(manifold, "manifold_mode"))
            if arch_id is None and getattr(manifold, "archetype_id", None) is not None:
                arch_id = str(getattr(manifold, "archetype_id"))
            if crowded is None and getattr(manifold, "crowded_touching", None) is not None:
                crowded = bool(getattr(manifold, "crowded_touching"))
    return m_mode, arch_id, crowded


def _apply_v64_svg_modules(
    svg_text: str,
    rng: random.Random,
    *,
    prose_gt_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    crowded_touching: Optional[bool] = None,
    enable_v64_perturb: bool = False,
    spatial_rhythm_prob: Optional[float] = None,
    collision_prob: Optional[float] = None,
    l3_notation_prob: Optional[float] = None,
    context_furniture_prob: Optional[float] = None,
    smufl_morph_prob: Optional[float] = None,
    staff_decoupling_prob: Optional[float] = None,
) -> Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]], bool]:
    """Run opt-in VARIANCE.md v6.4 SVG modules with deterministic child RNG seeding.

    Returns ``(svg_out, spatial_v6, context_g5, phys_v7, l3_meta_or_none, any_applied)``.
    When ``enable_v64_perturb=False`` and all individual ``*_prob`` are ``None``/``<=0``,
    this is a strict zero-overhead, zero-RNG-consumption no-op that still emits canonical
    default ``spatial_v6``, ``context_g5``, and ``phys_v7`` sub-dicts.
    """
    any_explicit = any(
        p is not None and float(p) > 0.0
        for p in (
            spatial_rhythm_prob,
            collision_prob,
            l3_notation_prob,
            context_furniture_prob,
            smufl_morph_prob,
            staff_decoupling_prob,
        )
    )

    cur_svg = svg_text
    cur_prose_boxes: Optional[List[Dict[str, Any]]] = (
        list(prose_gt_boxes) if prose_gt_boxes is not None else None
    )
    spatial_meta: Optional[Dict[str, Any]] = None
    collision_meta: Optional[Dict[str, Any]] = None
    l3_meta: Optional[Dict[str, Any]] = None
    ctx_meta: Optional[Dict[str, Any]] = None
    morph_meta: Optional[Dict[str, Any]] = None
    staff_meta: Optional[Dict[str, Any]] = None
    any_applied = False

    if enable_v64_perturb or any_explicit:
        p_morph = float(smufl_morph_prob) if smufl_morph_prob is not None else (0.45 if enable_v64_perturb else 0.0)
        p_l3 = float(l3_notation_prob) if l3_notation_prob is not None else (0.40 if enable_v64_perturb else 0.0)
        p_spatial = float(spatial_rhythm_prob) if spatial_rhythm_prob is not None else (0.35 if enable_v64_perturb else 0.0)
        if collision_prob is not None:
            p_collision = float(collision_prob)
        elif enable_v64_perturb:
            p_collision = 1.0 if crowded_touching is True else (0.0 if crowded_touching is False else 0.25)
        else:
            p_collision = 0.0
        p_staff = float(staff_decoupling_prob) if staff_decoupling_prob is not None else (0.40 if enable_v64_perturb else 0.0)
        p_context = float(context_furniture_prob) if context_furniture_prob is not None else (0.20 if enable_v64_perturb else 0.0)

        # Deterministic child RNGs per stage
        rng_morph = random.Random(rng.randint(0, 2**31 - 1))
        rng_l3 = random.Random(rng.randint(0, 2**31 - 1))
        rng_spatial = random.Random(rng.randint(0, 2**31 - 1))
        rng_collision = random.Random(rng.randint(0, 2**31 - 1))
        rng_staff = random.Random(rng.randint(0, 2**31 - 1))
        rng_context = random.Random(rng.randint(0, 2**31 - 1))

        # 1. E9/G7: 6D SMuFL outline morphing
        if p_morph > 0.0 and rng_morph.random() < p_morph:
            import jit_svg_morph  # type: ignore

            cur_svg, morph_meta = jit_svg_morph.morph_smufl_defs_svg(cur_svg, rng_morph)
            any_applied = True

        # 2. M2-M10: L3 & notation micro-perturbations
        if p_l3 > 0.0 and rng_l3.random() < p_l3:
            import jit_svg_layout_perturb  # type: ignore

            cur_svg, l3_meta = jit_svg_layout_perturb.perturb_l3_and_notation_svg(cur_svg, rng_l3)
            any_applied = True

        # 3. G2: Spatial rhythm warp (+ prose_gt_boxes co-transform)
        if p_spatial > 0.0 and rng_spatial.random() < p_spatial:
            import jit_svg_layout_perturb  # type: ignore

            cur_svg, spatial_meta = jit_svg_layout_perturb.perturb_spatial_rhythm_svg(
                cur_svg,
                rng_spatial,
                prose_gt_boxes=cur_prose_boxes,
            )
            if spatial_meta.get("prose_gt_boxes") is not None:
                cur_prose_boxes = list(spatial_meta["prose_gt_boxes"])
            any_applied = True

        # 4. G3: Multi-object collision & crowding topology
        if p_collision > 0.0 and rng_collision.random() < p_collision:
            import jit_svg_layout_perturb  # type: ignore

            cur_svg, collision_meta = jit_svg_layout_perturb.perturb_collision_topology_svg(
                cur_svg,
                rng_collision,
            )
            any_applied = True

        # 5. V2/G7: Staff-vs-symbol visual decoupling
        if p_staff > 0.0 and rng_staff.random() < p_staff:
            import jit_svg_morph  # type: ignore

            cur_svg, staff_meta = jit_svg_morph.perturb_staff_symbol_decoupling_svg(cur_svg, rng_staff)
            any_applied = True

        # 6. G5: Context furniture, rehearsal markup & multi-column prose
        if p_context > 0.0 and rng_context.random() < p_context:
            import jit_svg_layout_perturb  # type: ignore

            cur_svg, ctx_meta = jit_svg_layout_perturb.perturb_context_furniture_svg(
                cur_svg,
                rng_context,
                prose_gt_boxes=cur_prose_boxes,
            )
            if ctx_meta.get("prose_gt_boxes") is not None:
                cur_prose_boxes = list(ctx_meta["prose_gt_boxes"])
            any_applied = True

    # Assemble canonical spatial_v6 (G2+G3)
    spatial_v6: Dict[str, Any] = {
        "min_onset_gap_sp": float(spatial_meta.get("min_onset_gap_sp", 9.99)) if spatial_meta else 9.99,
        "onset_inversions": int(spatial_meta.get("onset_inversions", 0)) if spatial_meta else 0,
        "bar_w_cv": float(spatial_meta.get("bar_w_cv", 0.0)) if spatial_meta else 0.0,
        "max_core_occlusion_frac": float(collision_meta.get("max_core_occlusion_frac", 0.0)) if collision_meta else 0.0,
        "crowded_touching": bool(crowded_touching) if crowded_touching is not None else bool(collision_meta is not None),
        "spatial_rhythm_applied": bool(spatial_meta is not None),
        "collision_applied": bool(collision_meta is not None),
    }
    if spatial_meta:
        for k, v in spatial_meta.items():
            if k not in spatial_v6 and k != "prose_gt_boxes":
                spatial_v6[k] = v
    if collision_meta:
        for k, v in collision_meta.items():
            if k not in spatial_v6:
                spatial_v6[k] = v

    # Assemble canonical context_g5 (G5)
    furniture_tags: List[str] = []
    crossing_tags: List[str] = []
    if ctx_meta:
        if ctx_meta.get("has_border"):
            furniture_tags.append("border")
        if ctx_meta.get("has_footnote_rule"):
            furniture_tags.append("footnote_rule")
        if ctx_meta.get("has_logo"):
            furniture_tags.append("logo")
        if ctx_meta.get("has_non_guitar_diagram"):
            furniture_tags.append("non_guitar_diagram")
        if int(ctx_meta.get("n_rehearsal_marks", 0)) > 0:
            crossing_tags.append("rehearsal_mark")

    context_g5: Dict[str, Any] = {
        "non_gt_text_leak": bool(ctx_meta.get("non_gt_text_leak", False)) if ctx_meta else False,
        "erased_noteheads": bool(ctx_meta.get("erased_noteheads", False)) if ctx_meta else False,
        "furniture_tags": furniture_tags,
        "prose_gt_boxes": list(cur_prose_boxes) if cur_prose_boxes is not None else [],
        "crossing_markup_tags": crossing_tags,
        "residual_ink_contrast_min": float(ctx_meta.get("min_residual_contrast", 1.0)) if ctx_meta else 1.0,
        "context_furniture_applied": bool(ctx_meta is not None),
    }
    if ctx_meta:
        for k, v in ctx_meta.items():
            if k not in context_g5:
                context_g5[k] = v

    # Assemble canonical phys_v7 (G7: E9 outline morph + V2 staff decoupling)
    outline_morphed = bool(morph_meta is not None and int(morph_meta.get("morphed_glyphs", 0)) > 0)
    staff_mode = str(staff_meta.get("staff_mode", "clean")) if staff_meta else "clean"
    min_hollow_lum = (
        morph_meta.get("hollow_counter_luminance_min")
        if isinstance(morph_meta, dict)
        else None
    )
    phys_v7: Dict[str, Any] = {
        "outline_morphed": outline_morphed,
        "min_hollow_counter_frac": min_hollow_lum,
        "visible_staff_lines_ge10pct": int(staff_meta.get("visible_staff_lines_min", 5)) if staff_meta else 5,
        "staff_mode": staff_mode,
        "layer_dy_rel_sp": 0.0,
        "polarity": int(staff_meta.get("polarity", 1)) if staff_meta else 1,
        "phi_clean_anchor": (not outline_morphed) and (staff_mode == "clean"),
        "double_transfer": False,
        "smufl_morph_applied": bool(morph_meta is not None),
        "staff_decoupling_applied": bool(staff_meta is not None),
    }
    if staff_meta:
        for k, v in staff_meta.items():
            if k not in phys_v7:
                phys_v7[k] = v
    if morph_meta:
        phys_v7["smufl_morph"] = morph_meta

    return cur_svg, spatial_v6, context_g5, phys_v7, l3_meta, any_applied


def perturb_verovio_svg(
    svg_text: str,
    rng: random.Random,
    mode: Optional[str] = None,
    allow_glyph_mix: bool = True,
    donor_smufl_fonts: Optional[Sequence[Path]] = None,
    glyph_mix_prob: float = 0.45,
    enable_tuplet_perturb: bool = True,
    text_font_family: Optional[str] = None,
    *,
    manifold: Optional[Any] = None,
    manifold_mode: Optional[str] = None,
    archetype_id: Optional[str] = None,
    crowded_touching: Optional[bool] = None,
    prose_gt_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    enable_v64_perturb: bool = False,
    spatial_rhythm_prob: Optional[float] = None,
    collision_prob: Optional[float] = None,
    l3_notation_prob: Optional[float] = None,
    context_furniture_prob: Optional[float] = None,
    smufl_morph_prob: Optional[float] = None,
    staff_decoupling_prob: Optional[float] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Apply fast GT-preserving semantic SVG perturbation to a Verovio SVG string.

    Args:
        svg_text: Raw Verovio SVG XML string.
        rng: Deterministic ``random.Random`` instance.
        mode: Optional explicit mode from ``PRINT_TECH_MODES``; randomly sampled if ``None``.
        allow_glyph_mix: Whether to allow cross-font SMuFL ``<defs>`` glyph mixing.
        donor_smufl_fonts: Optional list of staged SMuFL ``.otf``/``.ttf`` paths for glyph mixing.
        glyph_mix_prob: Probability of applying cross-font glyph mixing on non-clean modes.
        enable_tuplet_perturb: Whether to run ``<g class="tuplet">`` visual perturbation.
        text_font_family: Optional staged text font family name for plain-text tuplet digits.
        manifold: Optional ``StyleManifoldSample`` or dict from ``jit_style_manifold``.
        manifold_mode: Optional G1 manifold mode override (``archetype``/``interp``/``uncoupled``).
        archetype_id: Optional G1 house-style archetype id override.
        crowded_touching: Optional G3 crowded/touching flag override.
        prose_gt_boxes: Optional prose bounding boxes co-transformed through G2/G5.
        enable_v64_perturb: Enable VARIANCE.md v6.4 SVG modules (G2/G3/M2-M10/G5/E9/V2) with
            default target probabilities (opt-in for full backwards compatibility).
        spatial_rhythm_prob: Explicit probability for ``perturb_spatial_rhythm_svg`` (G2).
        collision_prob: Explicit probability for ``perturb_collision_topology_svg`` (G3).
        l3_notation_prob: Explicit probability for ``perturb_l3_and_notation_svg`` (M2-M10).
        context_furniture_prob: Explicit probability for ``perturb_context_furniture_svg`` (G5).
        smufl_morph_prob: Explicit probability for ``morph_smufl_defs_svg`` (E9/G7).
        staff_decoupling_prob: Explicit probability for ``perturb_staff_symbol_decoupling_svg`` (V2/G7).

    Returns:
        ``(perturbed_svg_text, metadata_dict)``.
    """
    t0 = time.perf_counter()
    eff_manifold_mode, eff_archetype_id, eff_crowded = _extract_manifold_fields(
        manifold, manifold_mode, archetype_id, crowded_touching
    )
    chosen_mode = mode if mode is not None else sample_print_tech_mode(rng)
    if chosen_mode not in PRINT_TECH_MODES:
        raise ValueError(f"Unknown print_tech mode: {chosen_mode!r}; expected one of {PRINT_TECH_MODES}")

    if chosen_mode == "clean_vector":
        out_svg, spatial_v6, context_g5, phys_v7, l3_meta, v64_applied = _apply_v64_svg_modules(
            svg_text,
            rng,
            prose_gt_boxes=prose_gt_boxes,
            crowded_touching=eff_crowded,
            enable_v64_perturb=enable_v64_perturb,
            spatial_rhythm_prob=spatial_rhythm_prob,
            collision_prob=collision_prob,
            l3_notation_prob=l3_notation_prob,
            context_furniture_prob=context_furniture_prob,
            smufl_morph_prob=smufl_morph_prob,
            staff_decoupling_prob=staff_decoupling_prob,
        )
        clean_micro_v6: Dict[str, Any] = {
            "m0_bracket": "keep_straight",
            "m0_digit": "smufl",
            "m0_erase_bg": False,
            "m2_slur_line": str(l3_meta["m2_slur_line"]) if l3_meta and "m2_slur_line" in l3_meta else "solid",
            "m3_clef_allograph": "standard",
            "m4_qrest_style": "standard",
            "m6_dyn_style": "smufl",
            "m6_fermata_style": "round",
            "m10_reh_style": "default",
            "svg_perturbed": bool(v64_applied),
            "gt_invariance_ok": True,
        }
        if eff_manifold_mode is not None:
            clean_micro_v6["manifold_mode"] = eff_manifold_mode
        if eff_archetype_id is not None:
            clean_micro_v6["archetype_id"] = eff_archetype_id
        if eff_crowded is not None:
            clean_micro_v6["crowded_touching"] = bool(eff_crowded)
        if l3_meta:
            if "m4_volta_style" in l3_meta:
                clean_micro_v6["m4_volta_style"] = str(l3_meta["m4_volta_style"])
            if "m6_trill_style" in l3_meta:
                clean_micro_v6["m6_trill_style"] = str(l3_meta["m6_trill_style"])
            if "m7_ossia_inset" in l3_meta:
                clean_micro_v6["m7_has_ossia"] = bool(l3_meta["m7_ossia_inset"])
            if "m10_distractors" in l3_meta:
                clean_micro_v6["m10_distractors"] = list(l3_meta["m10_distractors"])
        return out_svg, {
            "mode": "clean_vector",
            "glyphs_swapped": 0,
            "allographs_swapped": 0,
            "allograph_map": {},
            "donor_fonts": [],
            "use_jittered": 0,
            "staff_lines_segmented": 0,
            "tuplet_perturb": {"skipped": True},
            "class_multipliers": {},
            "micro_v6": clean_micro_v6,
            "spatial_v6": spatial_v6,
            "context_g5": context_g5,
            "phys_v7": phys_v7,
            "l3_notation_perturb": l3_meta,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    root = ET.fromstring(svg_text)
    staff_sp = _estimate_staff_space_units(root)

    # Locate <defs>
    defs_el: Optional[ET.Element] = None
    for ch in root:
        if ch.tag.endswith("defs"):
            defs_el = ch
            break

    # Per-class stroke-width multipliers tuned per print-tech emulator
    # tupletBracket spans 0.45x..1.80x across modes (scaled on both <path> and <polyline>)
    if chosen_mode == "intaglio_plate":
        # Engraved copperplate: crisp staff lines, expressive stems/barlines/slurs
        class_mults: Dict[str, float] = {
            "staff": round(rng.uniform(0.84, 0.96), 3),
            "stem": round(rng.uniform(1.04, 1.18), 3),
            "barLine": round(rng.uniform(1.05, 1.20), 3),
            "ledgerLines": round(rng.uniform(0.92, 1.08), 3),
            "slur": round(rng.uniform(1.08, 1.24), 3),
            "tie": round(rng.uniform(1.06, 1.22), 3),
            "tupletBracket": round(rng.uniform(0.65, 1.15), 3),
        }
        beam_stroke_w = round(rng.uniform(2.0, 5.5), 2)
        defs_dilation = round(rng.uniform(2.5, 6.5), 2)
        ink_color = rng.choice(("#080808", "#100e0d", "#141210"))
    elif chosen_mode == "offset_litho":
        # Offset lithography: uniform gentle micro-dilation + soft edge ink tone
        base_m = rng.uniform(1.05, 1.15)
        class_mults = {
            "staff": round(base_m * rng.uniform(0.97, 1.04), 3),
            "stem": round(base_m * rng.uniform(0.97, 1.04), 3),
            "barLine": round(base_m * rng.uniform(0.97, 1.04), 3),
            "ledgerLines": round(base_m * rng.uniform(0.97, 1.04), 3),
            "slur": round(base_m * rng.uniform(0.98, 1.06), 3),
            "tie": round(base_m * rng.uniform(0.98, 1.06), 3),
            "tupletBracket": round(rng.uniform(0.85, 1.30), 3),
        }
        beam_stroke_w = round(rng.uniform(4.0, 8.5), 2)
        defs_dilation = round(rng.uniform(4.5, 10.0), 2)
        ink_color = rng.choice(("#161618", "#1c1b19", "#22201e"))
    elif chosen_mode == "letterpress_punch":
        # Movable-type music punch: subtle per-class weight jitter + <use> micro-jitter
        class_mults = {
            "staff": round(rng.uniform(0.95, 1.12), 3),
            "stem": round(rng.uniform(0.96, 1.14), 3),
            "barLine": round(rng.uniform(0.96, 1.15), 3),
            "ledgerLines": round(rng.uniform(0.95, 1.12), 3),
            "slur": round(rng.uniform(0.94, 1.14), 3),
            "tie": round(rng.uniform(0.94, 1.14), 3),
            "tupletBracket": round(rng.uniform(0.75, 1.35), 3),
        }
        beam_stroke_w = round(rng.uniform(2.0, 6.0), 2)
        defs_dilation = round(rng.uniform(2.0, 6.5), 2)
        ink_color = rng.choice(("#0c0b0a", "#141210", "#1a1714"))
    elif chosen_mode == "studio_copyist_heavy":
        # Bold commercial/studio copyist engraving: thick beams & barlines, sturdy brackets
        class_mults = {
            "staff": round(rng.uniform(1.12, 1.38), 3),
            "stem": round(rng.uniform(1.25, 1.55), 3),
            "barLine": round(rng.uniform(1.35, 1.75), 3),
            "ledgerLines": round(rng.uniform(1.22, 1.50), 3),
            "slur": round(rng.uniform(1.18, 1.48), 3),
            "tie": round(rng.uniform(1.18, 1.48), 3),
            "tupletBracket": round(rng.uniform(1.35, 1.80), 3),
        }
        beam_stroke_w = round(rng.uniform(10.0, 18.0), 2)
        defs_dilation = round(rng.uniform(8.5, 15.0), 2)
        ink_color = rng.choice(("#050505", "#0a0a0c", "#111010"))
    elif chosen_mode == "photolitho_pocket_reduce":
        # Pocket-score photo-reduction: thin/broken hairlines + thicker ledgers/noteheads
        class_mults = {
            "staff": round(rng.uniform(0.55, 0.78), 3),
            "stem": round(rng.uniform(0.62, 0.84), 3),
            "barLine": round(rng.uniform(0.65, 0.88), 3),
            "ledgerLines": round(rng.uniform(1.18, 1.46), 3),
            "slur": round(rng.uniform(0.62, 0.88), 3),
            "tie": round(rng.uniform(0.62, 0.88), 3),
            "tupletBracket": round(rng.uniform(0.45, 0.78), 3),
        }
        beam_stroke_w = round(rng.uniform(1.5, 4.0), 2)
        defs_dilation = round(rng.uniform(1.0, 3.5), 2)
        ink_color = rng.choice(("#18181a", "#222224", "#2a2826"))
    elif chosen_mode == "breitkopf_mosaic_type":
        # Breitkopf & Haertel movable mosaic type: micro-segmented staff lines + crisp punch
        class_mults = {
            "staff": round(rng.uniform(0.92, 1.12), 3),
            "stem": round(rng.uniform(0.96, 1.18), 3),
            "barLine": round(rng.uniform(0.98, 1.22), 3),
            "ledgerLines": round(rng.uniform(0.96, 1.18), 3),
            "slur": round(rng.uniform(0.92, 1.16), 3),
            "tie": round(rng.uniform(0.92, 1.16), 3),
            "tupletBracket": round(rng.uniform(0.70, 1.30), 3),
        }
        beam_stroke_w = round(rng.uniform(2.5, 6.5), 2)
        defs_dilation = round(rng.uniform(2.5, 7.0), 2)
        ink_color = rng.choice(("#0f0d0b", "#181512", "#201c18"))
    else:  # vintage_photocopy_stroke
        # Heavy toner/photocopy thickening across strokes, beams, and glyphs
        class_mults = {
            "staff": round(rng.uniform(1.24, 1.54), 3),
            "stem": round(rng.uniform(1.22, 1.52), 3),
            "barLine": round(rng.uniform(1.20, 1.48), 3),
            "ledgerLines": round(rng.uniform(1.20, 1.48), 3),
            "slur": round(rng.uniform(1.22, 1.50), 3),
            "tie": round(rng.uniform(1.22, 1.50), 3),
            "tupletBracket": round(rng.uniform(1.20, 1.68), 3),
        }
        beam_stroke_w = round(rng.uniform(6.5, 13.5), 2)
        defs_dilation = round(rng.uniform(8.0, 15.5), 2)
        ink_color = rng.choice(("#0a0a0c", "#141416", "#1d1d20"))

    # 1. GT-invariant SMuFL allograph swaps (independent of glyph_mix_prob) + cross-font <defs> mixing
    allographs_swapped = 0
    allograph_map: Dict[str, str] = {}
    glyphs_swapped = 0
    donor_fonts: List[str] = []
    if defs_el is not None:
        allo_n, allo_donors, allo_skip_ids, allograph_map = _apply_allograph_swaps(
            defs_el=defs_el,
            rng=rng,
            donor_smufl_fonts=donor_smufl_fonts,
        )
        allographs_swapped = allo_n
        glyphs_swapped += allo_n
        for dn in allo_donors:
            if dn not in donor_fonts:
                donor_fonts.append(dn)

        if allow_glyph_mix and (rng.random() < glyph_mix_prob):
            swap_frac = rng.uniform(0.22, 0.55)
            mix_n, mix_donors = _apply_glyph_defs_mixing(
                defs_el=defs_el,
                rng=rng,
                donor_smufl_fonts=donor_smufl_fonts,
                swap_fraction=swap_frac,
                skip_ids=allo_skip_ids,
            )
            glyphs_swapped += mix_n
            for dn in mix_donors:
                if dn not in donor_fonts:
                    donor_fonts.append(dn)
        if defs_dilation > 0.0:
            _apply_defs_stroke_dilation(defs_el, defs_dilation)

    # 2. Fast <g class="tuplet"> visual perturbation (brackets, plain-text digits, erase-bg)
    tuplet_meta: Dict[str, Any] = {"skipped": True}
    if enable_tuplet_perturb:
        tuplet_meta = _perturb_tuplet_elements(
            root=root,
            rng=rng,
            staff_sp=staff_sp,
            text_font_family=text_font_family,
        )

    # 2b. Engraving-layer micro-perturbations (slur/tie dashed, hairpin, dynam italic, reh, octave)
    slur_meta = _perturb_slur_tie_elements(root=root, rng=rng, staff_sp=staff_sp)
    hairpin_meta = _perturb_hairpin_elements(root=root, rng=rng)
    dynam_meta = _perturb_dynam_elements(
        root=root,
        rng=rng,
        staff_sp=staff_sp,
        text_font_family=text_font_family,
    )
    reh_meta = _perturb_reh_elements(root=root, rng=rng, staff_sp=staff_sp)
    octave_meta = _perturb_octave_elements(root=root, rng=rng, staff_sp=staff_sp)

    # 3. Per-class stroke/fill weight jitter across notation groups (<path> AND <polyline>)
    beam_sw_str = f"{beam_stroke_w:.2f}".rstrip("0").rstrip(".")
    for el in root.iter():
        if not el.tag.endswith("g"):
            continue
        cls_attr = el.attrib.get("class")
        if not cls_attr:
            continue
        classes = cls_attr.split()

        matched_class: Optional[str] = None
        matched_mult: Optional[float] = None
        is_beam = False
        is_notehead = False
        for c in classes:
            if c in class_mults:
                matched_class = c
                matched_mult = class_mults[c]
                break
            if c == "beam":
                is_beam = True
            elif c == "notehead":
                is_notehead = True

        if matched_mult is not None:
            for ch in el:
                if ch.tag.endswith("path") or ch.tag.endswith("polyline"):
                    # Subtle per-element jitter (+-3%) around class multiplier
                    local_m = matched_mult * rng.uniform(0.97, 1.03)
                    _scale_stroke_width(ch, local_m)
                    if chosen_mode in ("intaglio_plate", "offset_litho"):
                        ch.attrib.setdefault("stroke-linecap", "round")
                    if (
                        chosen_mode == "photolitho_pocket_reduce"
                        and matched_class == "staff"
                        and rng.random() < 0.30
                    ):
                        # Subtle hairline micro-dropout typical of pocket photo-reduction
                        dash_on = rng.uniform(staff_sp * 2.2, staff_sp * 6.5)
                        dash_off = rng.uniform(4.0, 14.0)
                        ch.attrib["stroke-dasharray"] = f"{dash_on:.1f} {dash_off:.1f}"
        elif is_beam and beam_stroke_w > 0.0:
            for ch in el:
                if ch.tag.endswith("polygon") or ch.tag.endswith("path"):
                    ch.attrib["stroke"] = "currentColor"
                    ch.attrib["stroke-width"] = beam_sw_str
                    ch.attrib["stroke-linejoin"] = "round"
        elif is_notehead and chosen_mode == "intaglio_plate":
            # Subtle per-notehead fill-weight accent via tiny stroke on <use>
            for ch in el:
                if ch.tag.endswith("use") and rng.random() < 0.35:
                    ch.attrib["stroke"] = "currentColor"
                    ch.attrib["stroke-width"] = f"{rng.uniform(2.0, 5.0):.1f}"
        elif is_notehead and chosen_mode == "photolitho_pocket_reduce":
            # Pocket-score reduction: thicker noteheads contrasting thin hairlines
            for ch in el:
                if ch.tag.endswith("use"):
                    ch.attrib["stroke"] = "currentColor"
                    ch.attrib["stroke-width"] = f"{rng.uniform(4.5, 8.5):.1f}"

    # 4. Breitkopf mosaic type micro-segmented staff lines
    staff_lines_segmented = 0
    if chosen_mode == "breitkopf_mosaic_type":
        staff_lines_segmented = _segment_staff_lines(root=root, rng=rng, staff_sp=staff_sp)

    # 5. Letterpress / mosaic punch micro-jitter on glyph <use> transforms (strictly <= +-0.15 sp)
    use_jittered = 0
    if chosen_mode == "letterpress_punch":
        max_dx = staff_sp * 0.145  # <= 0.15 staff spaces horizontally
        max_dy = staff_sp * 0.095  # <= 0.10 staff spaces vertically (pitch-safe)
        use_jittered = _jitter_use_transforms(
            root=root,
            rng=rng,
            max_dx_units=max_dx,
            max_dy_units=max_dy,
            scale_jitter=0.015,
        )
    elif chosen_mode == "breitkopf_mosaic_type":
        max_dx = staff_sp * 0.08
        max_dy = staff_sp * 0.05
        use_jittered = _jitter_use_transforms(
            root=root,
            rng=rng,
            max_dx_units=max_dx,
            max_dy_units=max_dy,
            scale_jitter=0.01,
        )

    # 6. Subtle ink tone tint on root (preserves crisp vector rendering)
    if ink_color:
        root.attrib["color"] = ink_color
        # Apply subtle stroke/fill color inheritance on page-margin wrapper if present
        for el in root.iter():
            if el.tag.endswith("g") and "page-margin" in el.attrib.get("class", "").split():
                el.attrib["fill"] = ink_color
                el.attrib["stroke"] = ink_color
                break

    out_svg = ET.tostring(root, encoding="unicode")
    out_svg, spatial_v6, context_g5, phys_v7, l3_meta, _v64_applied = _apply_v64_svg_modules(
        out_svg,
        rng,
        prose_gt_boxes=prose_gt_boxes,
        crowded_touching=eff_crowded,
        enable_v64_perturb=enable_v64_perturb,
        spatial_rhythm_prob=spatial_rhythm_prob,
        collision_prob=collision_prob,
        l3_notation_prob=l3_notation_prob,
        context_furniture_prob=context_furniture_prob,
        smufl_morph_prob=smufl_morph_prob,
        staff_decoupling_prob=staff_decoupling_prob,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    micro_v6: Dict[str, Any] = {
        "m0_bracket": str(tuplet_meta.get("bracket_shape", "keep_straight")),
        "m0_digit": str(tuplet_meta.get("numeral_typo_style", "smufl")),
        "m0_erase_bg": bool(tuplet_meta.get("erase_bg", False)),
        "m2_slur_line": str(l3_meta["m2_slur_line"]) if l3_meta and "m2_slur_line" in l3_meta else str(slur_meta["slur_line"]),
        "m3_clef_allograph": _derive_clef_allograph_label(allograph_map),
        "m4_qrest_style": "reversed_hook" if allograph_map.get("E4E5") == "E4E6" else "standard",
        "m6_dyn_style": str(dynam_meta["dyn_style"]),
        "m6_fermata_style": _derive_fermata_style_label(allograph_map),
        "m10_reh_style": str(reh_meta["reh_style"]),
        "svg_perturbed": True,
        "gt_invariance_ok": True,
    }
    if eff_manifold_mode is not None:
        micro_v6["manifold_mode"] = eff_manifold_mode
    if eff_archetype_id is not None:
        micro_v6["archetype_id"] = eff_archetype_id
    if eff_crowded is not None:
        micro_v6["crowded_touching"] = bool(eff_crowded)
    if l3_meta:
        if "m4_volta_style" in l3_meta:
            micro_v6["m4_volta_style"] = str(l3_meta["m4_volta_style"])
        if "m6_trill_style" in l3_meta:
            micro_v6["m6_trill_style"] = str(l3_meta["m6_trill_style"])
        if "m7_ossia_inset" in l3_meta:
            micro_v6["m7_has_ossia"] = bool(l3_meta["m7_ossia_inset"])
        if "m10_distractors" in l3_meta:
            micro_v6["m10_distractors"] = list(l3_meta["m10_distractors"])
    return out_svg, {
        "mode": chosen_mode,
        "glyphs_swapped": glyphs_swapped,
        "allographs_swapped": allographs_swapped,
        "allograph_map": allograph_map,
        "donor_fonts": donor_fonts,
        "use_jittered": use_jittered,
        "staff_lines_segmented": staff_lines_segmented,
        "tuplet_perturb": tuplet_meta,
        "slur_perturb": slur_meta,
        "hairpin_perturb": hairpin_meta,
        "dynam_perturb": dynam_meta,
        "reh_perturb": reh_meta,
        "octave_perturb": octave_meta,
        "l3_notation_perturb": l3_meta,
        "micro_v6": micro_v6,
        "spatial_v6": spatial_v6,
        "context_g5": context_g5,
        "phys_v7": phys_v7,
        "staff_space_units": round(staff_sp, 2),
        "class_multipliers": class_mults,
        "elapsed_ms": round(elapsed_ms, 2),
    }

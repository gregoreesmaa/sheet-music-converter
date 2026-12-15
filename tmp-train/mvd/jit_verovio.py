#!/usr/bin/env python3
"""Verovio v2 JIT Render Engine for UniOMR iter34+.

Upgrades the v1 Verovio renderer in ``async_jit_renderer.py`` while preserving
100% compatibility with its output dict contract, GT-safe invariants, and
``resvg_py`` RGB white-background rendering path:

1. **Staged Font Discovery (``D:\\tmp\\fonts_10x``):**
   - Discovers staged text font families (``text_standard``, ``text_distinctive``,
     ``text_multilingual``) and staged SMuFL donor fonts (``music_smufl_classic``,
     ``music_smufl_distinctive``, ``music_morph_variants``) with graceful fallback
     to Verovio's built-in fonts (5 SMuFL fonts + Liberation text) when absent.
2. **Fixes Windows Silent-Fallback CSS Bug:**
   - Zero hardcoded ``Helvetica`` or ``Palatino``.
   - Samples real staged ``.ttf``/``.otf`` files per typographic role
     (title, composer, lyrics, dynamics, tempo/directions), matches their true
     internal OpenType family names in per-role ``svgCss`` (without clobbering
     inline SMuFL ``<tspan font-family="...">`` glyphs), and passes those exact
     font files to ``resvg_py.svg_to_bytes(..., font_files=[...])``.
3. **Expanded GT-Safe Verovio Option Sampling (Verovio 6.4.1 verified):**
   - Samples 60+ verified layout, spacing, notation-style, and line-weight
     options with zero unknown-option warnings.
   - Strictly forbids ``hideEmptyStaves``, ``condense != "none"``, or any option
     that drops systems/staves/measures relative to canonical ``bekern`` GT.
4. **Optional Semantic SVG Perturbation Hook:**
   - Integrates ``jit_svg_perturb.perturb_verovio_svg(...)`` before ``resvg_py``
     rasterization (cross-font SMuFL ``<defs>`` mixing + 5 historical print-tech
     vector emulators).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import io
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple
import unicodedata
import uuid
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import jit_musicxml_tuplet  # noqa: E402
import jit_svg_perturb  # noqa: E402

DEFAULT_ASER_BIN: Path = (
    REPO_ROOT
    / "converter"
    / "assembly-serialize"
    / "target"
    / "release"
    / ("assembly-serialize.exe" if os.name == "nt" else "assembly-serialize")
)

DEFAULT_FONTS_10X_DIR: Path = Path(r"D:\tmp\fonts_10x")

VEROVIO_BUILTIN_SMUFL_FONTS: Tuple[str, ...] = (
    "Leipzig",
    "Bravura",
    "Petaluma",
    "Gootville",
    "Leland",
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

# Strictly forbidden Verovio options that could drop/alter staves, systems, or pitches vs GT.
FORBIDDEN_GT_OPTIONS: FrozenSet[str] = frozenset(
    (
        "hideEmptyStaves",
        "condenseFirstPage",
        "condenseNotLastSystem",
        "condenseTempoPages",
        "ossiaHidden",
        "transpose",
        "transposeMdiv",
        "transposeSelectedOnly",
        "transposeToSoundingPitch",
        "mdivXPathQuery",
        "appXPathQuery",
    )
)

# Complete list of GT-safe Verovio options verified against Verovio 6.4.1 getAvailableOptions().
VERIFIED_VEROVIO_OPTIONS: Tuple[str, ...] = (
    # Font & CSS
    "font",
    "fontFallback",
    "fontTextLiberation",
    "smuflTextFont",
    "svgCss",
    # Page geometry & layout invariants
    "pageWidth",
    "pageHeight",
    "scale",
    "pageMarginTop",
    "pageMarginBottom",
    "pageMarginLeft",
    "pageMarginRight",
    "adjustPageHeight",
    "breaks",
    "condense",
    # Headers / footers / measure numbers / system dividers
    "header",
    "footer",
    "mnumInterval",
    "systemDivider",
    "svgAdditionalAttribute",
    # Spacing & vertical justification
    "spacingStaff",
    "spacingSystem",
    "spacingBraceGroup",
    "spacingBracketGroup",
    "spacingOssia",
    "spacingLinear",
    "spacingNonLinear",
    "leftMarginAccid",
    "rightMarginAccid",
    "topMarginArtic",
    "bottomMarginArtic",
    "justifyVertically",
    "justificationMaxVertical",
    "justificationStaff",
    "justificationSystem",
    "justificationBraceGroup",
    "justificationBracketGroup",
    # Engraving line weights & geometry
    "staffLineWidth",
    "stemWidth",
    "barLineWidth",
    "barLineSeparation",
    "thickBarlineThickness",
    "repeatEndingLineThickness",
    "repeatBarLineDotSeparation",
    "ledgerLineExtension",
    "ledgerLineThickness",
    "slurMidpointThickness",
    "slurEndpointThickness",
    "slurEndpointFlexibility",
    "slurMargin",
    "slurCurveFactor",
    "slurMaxSlope",
    "slurSymmetry",
    "tieMidpointThickness",
    "tieEndpointThickness",
    "tieMinLength",
    "hairpinSize",
    "hairpinThickness",
    "bracketThickness",
    "subBracketThickness",
    "tupletBracketThickness",
    # GT-preserving notation style variants
    "beamFrenchStyle",
    "beamMaxSlope",
    "beamMixedPreserve",
    "beamMixedStemMin",
    "multiRestStyle",
    "multiRestThickness",
    "ossiaStaffSize",
    "pedalStyle",
    "pedalLineThickness",
    "octaveAlternativeSymbols",
    "octaveLineThickness",
    "octaveNoSpanningParentheses",
    "dynamSingleGlyphs",
    "dynamDist",
    "openControlEvents",
    "tupletAngledOnBeams",
    "tupletNumHead",
    "graceFactor",
    "graceRhythmAlign",
    "graceRightAlign",
    "fingeringScale",
    "lyricSize",
    "lyricWordSpace",
    "lyricElision",
    "lyricLineThickness",
    "staccatoCenter",
    "useBraceGlyph",
)


@dataclass(frozen=True)
class TextFontFamily:
    """One discovered staged text font family and all its face files (Regular/Italic/Bold)."""

    family: str
    category: str  # "text_standard" | "text_distinctive" | "text_multilingual"
    files: Tuple[Path, ...]


@dataclass(frozen=True)
class FontRegistry:
    """Discovered Verovio built-in SMuFL fonts + staged disk fonts (with graceful fallback)."""

    fonts_root: Optional[Path]
    verovio_smufl_fonts: Tuple[str, ...] = VEROVIO_BUILTIN_SMUFL_FONTS
    staged_smufl_files: Tuple[Path, ...] = ()
    text_standard: Tuple[TextFontFamily, ...] = ()
    text_distinctive: Tuple[TextFontFamily, ...] = ()
    text_multilingual: Tuple[TextFontFamily, ...] = ()

    @property
    def all_text_families(self) -> Tuple[TextFontFamily, ...]:
        return self.text_standard + self.text_distinctive + self.text_multilingual

    @property
    def has_staged_text_fonts(self) -> bool:
        return bool(self.all_text_families)

    @property
    def has_staged_smufl_fonts(self) -> bool:
        return bool(self.staged_smufl_files)


@dataclass
class RenderResult:
    """Structured Verovio v2 JIT render result matching ``async_jit_renderer.py``'s dict schema."""

    image_path: str
    bekern: str
    bekern_version: str = "full"
    layer_mask: int = 15
    domain: str = "printed"
    renderer: str = "verovio"
    work_id: str = ""
    source: str = "catalog"
    era: str = "unknown"
    render_ms: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_path": self.image_path,
            "bekern": self.bekern,
            "bekern_version": self.bekern_version,
            "layer_mask": self.layer_mask,
            "domain": self.domain,
            "renderer": self.renderer,
            "work_id": self.work_id,
            "source": self.source,
            "era": self.era,
            "render_ms": self.render_ms,
            "meta": self.meta,
        }


# Process-local cache for font discovery keyed by resolved directory string.
_FONT_REGISTRY_CACHE: Dict[str, FontRegistry] = {}


def _read_opentype_family_name(font_path: Path) -> Optional[str]:
    """Read the real OpenType family name from a ``.ttf``/``.otf`` file."""
    try:
        from fontTools.ttLib import TTFont  # type: ignore

        tt = TTFont(str(font_path), lazy=True)
        try:
            fam = tt["name"].getBestFamilyName()
        finally:
            tt.close()
        if fam and str(fam).strip():
            return str(fam).strip()
    except Exception:
        pass
    return None


def _scan_text_font_dir(base_dir: Path, category: str) -> Tuple[TextFontFamily, ...]:
    if not base_dir.is_dir():
        return ()
    by_family: Dict[str, List[Path]] = {}
    font_paths = sorted(
        p
        for p in base_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".ttf", ".otf")
    )
    for fp in font_paths:
        fam = _read_opentype_family_name(fp)
        if not fam:
            continue
        by_family.setdefault(fam, []).append(fp)

    out: List[TextFontFamily] = []
    for fam in sorted(by_family.keys()):
        out.append(TextFontFamily(family=fam, category=category, files=tuple(by_family[fam])))
    return tuple(out)


def _scan_smufl_font_dirs(fonts_root: Path) -> Tuple[Path, ...]:
    found: List[Path] = []
    for sub in ("music_smufl_classic", "music_smufl_distinctive", "music_morph_variants"):
        d = fonts_root / sub
        if not d.is_dir():
            continue
        for fp in sorted(d.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in (".otf", ".ttf"):
                found.append(fp)
    return tuple(found)


def discover_staged_fonts(
    fonts_root: Optional[Path] = DEFAULT_FONTS_10X_DIR,
    use_cache: bool = True,
) -> FontRegistry:
    """Discover staged SMuFL & text fonts under ``fonts_root`` with graceful fallback."""
    if fonts_root is None:
        return FontRegistry(fonts_root=None)

    root_p = Path(fonts_root)
    cache_key = str(root_p.resolve()) if root_p.exists() else str(root_p)
    if use_cache and cache_key in _FONT_REGISTRY_CACHE:
        return _FONT_REGISTRY_CACHE[cache_key]

    if not root_p.is_dir():
        reg = FontRegistry(fonts_root=None)
        if use_cache:
            _FONT_REGISTRY_CACHE[cache_key] = reg
        return reg

    text_std = _scan_text_font_dir(root_p / "text_standard", "text_standard")
    text_dist = _scan_text_font_dir(root_p / "text_distinctive", "text_distinctive")
    text_multi = _scan_text_font_dir(root_p / "text_multilingual", "text_multilingual")
    smufl_files = _scan_smufl_font_dirs(root_p)

    reg = FontRegistry(
        fonts_root=root_p,
        verovio_smufl_fonts=VEROVIO_BUILTIN_SMUFL_FONTS,
        staged_smufl_files=smufl_files,
        text_standard=text_std,
        text_distinctive=text_dist,
        text_multilingual=text_multi,
    )
    if use_cache:
        _FONT_REGISTRY_CACHE[cache_key] = reg
    return reg


def _escape_css_family(family: str) -> str:
    return family.replace("\\", "\\\\").replace("'", "\\'")


def _build_per_role_svg_css(
    rng: random.Random,
    registry: FontRegistry,
) -> Tuple[str, List[str], Dict[str, str], bool]:
    """Sample per-role staged text fonts and build Windows-safe ``svgCss`` + ``font_files``.

    Never emits hardcoded ``Helvetica`` or ``Palatino``.
    Never clobbers inline SMuFL ``<tspan font-family="...">`` glyphs (e.g., metronome notes).

    Returns:
        ``(svg_css, font_files, role_family_map, use_liberation_fallback)``
    """
    if not registry.has_staged_text_fonts:
        # Graceful fallback when D:\tmp\fonts_10x is absent: use Verovio's bundled Liberation text
        fallback_generic = rng.choice(("serif", "sans-serif"))
        css = (
            f"text {{ font-family: {fallback_generic}; }} "
            f".pgHead text {{ font-family: {fallback_generic}; }} "
            f".verse text, .syl text {{ font-family: {fallback_generic}; }} "
            f".tempo text, .dir text {{ font-family: {fallback_generic}; }}"
        )
        return (
            css,
            [],
            {
                "base": fallback_generic,
                "title": fallback_generic,
                "composer": fallback_generic,
                "lyrics": fallback_generic,
                "dynamics": fallback_generic,
                "tempo": fallback_generic,
            },
            True,
        )

    std_pool = registry.text_standard or registry.all_text_families
    dist_pool = registry.text_distinctive or std_pool
    lyric_pool = (registry.text_standard + registry.text_multilingual) or registry.all_text_families

    base_fam = rng.choice(std_pool)
    title_fam = rng.choice(dist_pool if rng.random() < 0.65 else std_pool)
    composer_fam = rng.choice(std_pool if rng.random() < 0.70 else dist_pool)
    lyrics_fam = rng.choice(lyric_pool)
    dynamics_fam = rng.choice(std_pool)
    tempo_fam = rng.choice(std_pool if rng.random() < 0.75 else dist_pool)

    # Deduplicate font files passed to resvg_py (cap to <= 12 files for fast loading)
    seen_paths: set[str] = set()
    font_files: List[str] = []
    for tf in (base_fam, title_fam, composer_fam, lyrics_fam, dynamics_fam, tempo_fam):
        for fp in tf.files:
            s = str(fp)
            if s not in seen_paths:
                seen_paths.add(s)
                font_files.append(s)

    # Style `text` elements (NOT `tspan !important`) so child `<tspan>` inherits the role font
    # while explicit `<tspan font-family="Bravura">` SMuFL metronome/dynamic glyphs stay intact.
    b_q = _escape_css_family(base_fam.family)
    t_q = _escape_css_family(title_fam.family)
    c_q = _escape_css_family(composer_fam.family)
    l_q = _escape_css_family(lyrics_fam.family)
    d_q = _escape_css_family(dynamics_fam.family)
    tp_q = _escape_css_family(tempo_fam.family)

    css = (
        f"text {{ font-family: '{b_q}', serif; }} "
        f".pgHead text, .pgFoot text {{ font-family: '{t_q}', '{b_q}', serif; }} "
        f".pgHead .rend:last-child {{ font-family: '{c_q}', '{b_q}', serif; }} "
        f".verse text, .syl text {{ font-family: '{l_q}', '{b_q}', serif; }} "
        f".dynam text {{ font-family: '{d_q}', '{b_q}', serif; }} "
        f".tempo text, .dir text, .label text, .mNum text {{ font-family: '{tp_q}', '{b_q}', serif; }}"
    )
    roles = {
        "base": base_fam.family,
        "title": title_fam.family,
        "composer": composer_fam.family,
        "lyrics": lyrics_fam.family,
        "dynamics": dynamics_fam.family,
        "tempo": tempo_fam.family,
    }
    return css, font_files, roles, False


def sample_verovio_options(
    rng: random.Random,
    font_registry: Optional[FontRegistry] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Sample a deterministic, GT-safe Verovio 6.4.1 option dict + auxiliary render metadata.

    Every option key is verified against Verovio 6.4.1 ``getAvailableOptions()`` and
    strictly excludes ``hideEmptyStaves`` or any option that drops systems/staves/measures.
    """
    reg = font_registry if font_registry is not None else discover_staged_fonts()

    font = rng.choice(reg.verovio_smufl_fonts)
    font_fallback = rng.choice(("Leipzig", "Bravura"))
    preset_name, page_w, page_h, width_mm, sc_lo, sc_hi, is_land = rng.choice(VEROVIO_PAGE_PRESETS)
    dpi = rng.choice(VARIANCE_V5_DPI_BUCKETS)
    width_px = max(1024, min(2480, int(round((width_mm / 25.4) * dpi))))
    scale = rng.randint(sc_lo, sc_hi)

    svg_css, font_files, text_roles, use_liberation = _build_per_role_svg_css(rng, reg)

    justify_vert = rng.random() < 0.50

    vrv_opts: Dict[str, Any] = {
        # Font & CSS
        "font": font,
        "fontFallback": font_fallback,
        "fontTextLiberation": bool(use_liberation),
        "smuflTextFont": "embedded" if rng.random() < (2.0 / 3.0) else "none",
        "svgCss": svg_css,
        # Page geometry & GT-preserving layout invariants
        "pageWidth": int(page_w),
        "pageHeight": int(page_h),
        "scale": int(scale),
        "pageMarginTop": rng.randint(35, 95),
        "pageMarginBottom": rng.randint(35, 95),
        "pageMarginLeft": rng.randint(35, 95),
        "pageMarginRight": rng.randint(35, 95),
        "adjustPageHeight": False,
        "breaks": "auto",
        "condense": "none",  # NEVER condense/hide empty staves vs bekern GT
        # Headers, footers, measure numbers, system dividers
        "header": rng.choice(("auto", "none")),
        "footer": rng.choice(("auto", "none")),
        "mnumInterval": rng.choice((0, 1, 5, 10)),
        "systemDivider": rng.choice(("auto", "none", "left", "left-right")),
        "svgAdditionalAttribute": ["measure@n"],
        # Spacing & justification
        "spacingStaff": rng.randint(6, 20),
        "spacingSystem": rng.randint(4, 22),
        "spacingBraceGroup": rng.randint(8, 20),
        "spacingBracketGroup": rng.randint(8, 20),
        "spacingOssia": round(rng.uniform(0.20, 0.65), 2),
        "spacingLinear": round(rng.uniform(0.18, 0.40), 3),
        "spacingNonLinear": round(rng.uniform(0.45, 0.72), 3),
        "leftMarginAccid": round(rng.uniform(0.55, 1.45), 2),
        "rightMarginAccid": round(rng.uniform(0.25, 0.90), 2),
        "topMarginArtic": round(rng.uniform(0.30, 1.30), 2),
        "bottomMarginArtic": round(rng.uniform(0.30, 1.30), 2),
        "justifyVertically": bool(justify_vert),
        "justificationMaxVertical": round(rng.uniform(0.15, 0.55), 3),
        "justificationStaff": round(rng.uniform(0.6, 1.8), 2),
        "justificationSystem": round(rng.uniform(0.6, 1.8), 2),
        "justificationBraceGroup": round(rng.uniform(0.6, 1.6), 2),
        "justificationBracketGroup": round(rng.uniform(0.6, 1.6), 2),
        # Engraving line weights & geometry (all strictly within Verovio 6.4.1 min..max)
        "staffLineWidth": round(rng.uniform(0.11, 0.24), 2),
        "stemWidth": round(rng.uniform(0.14, 0.30), 2),
        "barLineWidth": round(rng.uniform(0.20, 0.42), 2),
        "barLineSeparation": round(rng.uniform(0.65, 1.25), 2),
        "thickBarlineThickness": round(rng.uniform(0.75, 1.45), 2),
        "repeatEndingLineThickness": round(rng.uniform(0.12, 0.45), 2),
        "repeatBarLineDotSeparation": round(rng.uniform(0.22, 0.65), 2),
        "ledgerLineExtension": round(rng.uniform(0.40, 0.75), 2),
        "ledgerLineThickness": round(rng.uniform(0.18, 0.36), 2),
        "slurMidpointThickness": round(rng.uniform(0.40, 0.85), 2),
        "slurEndpointThickness": round(rng.uniform(0.08, 0.18), 2),
        "slurEndpointFlexibility": round(rng.uniform(0.0, 0.85), 2),
        "slurMargin": round(rng.uniform(0.40, 2.00), 2),
        "slurCurveFactor": round(rng.uniform(0.70, 1.80), 2),
        "slurMaxSlope": rng.randint(45, 75),
        "slurSymmetry": round(rng.uniform(0.0, 0.60), 2),
        "tieMidpointThickness": round(rng.uniform(0.35, 0.75), 2),
        "tieEndpointThickness": round(rng.uniform(0.08, 0.18), 2),
        "tieMinLength": round(rng.uniform(1.5, 3.2), 2),
        "hairpinSize": round(rng.uniform(2.2, 4.2), 2),
        "hairpinThickness": round(rng.uniform(0.15, 0.35), 2),
        "bracketThickness": round(rng.uniform(0.75, 1.35), 2),
        "subBracketThickness": round(rng.uniform(0.15, 0.35), 2),
        "tupletBracketThickness": round(rng.uniform(0.12, 0.42), 2),
        # GT-preserving notation style variants
        "beamFrenchStyle": rng.random() < 0.20,
        "beamMaxSlope": 0 if rng.random() < 0.10 else rng.randint(4, 20),
        "beamMixedPreserve": rng.random() < 0.30,
        "beamMixedStemMin": round(rng.uniform(2.0, 5.5), 2),
        "multiRestStyle": rng.choice(("auto", "default", "block", "symbols")),
        "multiRestThickness": round(rng.uniform(1.4, 2.8), 2),
        "ossiaStaffSize": round(rng.uniform(0.58, 0.78), 2),
        "pedalStyle": rng.choice(("auto", "line", "pedstar", "altpedstar")),
        "pedalLineThickness": round(rng.uniform(0.15, 0.32), 2),
        "octaveAlternativeSymbols": rng.random() < 0.35,
        "octaveLineThickness": round(rng.uniform(0.15, 0.32), 2),
        "octaveNoSpanningParentheses": rng.random() < 0.30,
        "dynamSingleGlyphs": rng.random() < 0.35,
        "dynamDist": round(rng.uniform(0.8, 2.2), 2),
        "openControlEvents": rng.random() < 0.35,
        "tupletAngledOnBeams": rng.random() < 0.45,
        "tupletNumHead": rng.random() < 0.30,
        "graceFactor": round(rng.uniform(0.55, 0.78), 2),
        "graceRhythmAlign": rng.random() < 0.35,
        "graceRightAlign": rng.random() < 0.35,
        "fingeringScale": round(rng.uniform(0.65, 0.88), 2),
        "lyricSize": round(rng.uniform(3.6, 5.4), 2),
        "lyricWordSpace": round(rng.uniform(0.9, 1.8), 2),
        "lyricElision": rng.choice(("unicode", "narrow", "regular", "wide")),
        "lyricLineThickness": round(rng.uniform(0.15, 0.45), 2),
        "staccatoCenter": rng.random() < 0.40,
        "useBraceGlyph": rng.random() < 0.45,
    }

    aux = {
        "page_preset": preset_name,
        "is_landscape": is_land,
        "dpi_bucket": dpi,
        "width_px": width_px,
        "font_files": font_files,
        "text_roles": text_roles,
        "text_font": text_roles["base"],
    }
    return vrv_opts, aux


def get_runtime_available_options() -> FrozenSet[str]:
    """Query the installed Verovio runtime for all supported option names."""
    import verovio  # type: ignore

    tk = verovio.toolkit()
    avail = tk.getAvailableOptions()
    names: set[str] = set()
    for grp in avail.get("groups", {}).values():
        names.update(grp.get("options", {}).keys())
    return frozenset(names)


def _extract_mxl_to_xml(mxl_path: Path, tmp_dir: Path) -> Optional[Path]:
    """Unzip a compressed ``.mxl`` MusicXML archive to a temporary ``.musicxml`` file."""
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


def render_svg_to_rgb_png(
    svg_text: str,
    width_px: int,
    out_png: Path,
    font_files: Optional[Sequence[str]] = None,
) -> Tuple[int, int]:
    """Rasterize SVG with ``resvg_py`` onto a crisp white RGB background and write atomically."""
    import resvg_py  # type: ignore

    kwargs: Dict[str, Any] = {
        "svg_string": svg_text,
        "width": int(width_px),
    }
    if font_files:
        kwargs["font_files"] = list(font_files)

    png_bytes = resvg_py.svg_to_bytes(**kwargs)
    rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.split()[3])
    out_png.parent.mkdir(parents=True, exist_ok=True)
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


def render_verovio_page_v2(
    score_entry: Dict[str, Any],
    out_png: Path,
    seed: int,
    aser_bin: Path = DEFAULT_ASER_BIN,
    timeout_sec: float = 12.0,
    font_registry: Optional[FontRegistry] = None,
    enable_svg_perturb: bool = True,
    perturb_mode: Optional[str] = None,
    fonts_root: Optional[Path] = DEFAULT_FONTS_10X_DIR,
    enable_tuplet_rewrite: bool = True,
) -> Optional[Dict[str, Any]]:
    """Render one randomized Verovio v2 page -> clean RGB PNG + exact canonical bekern + metadata.

    Drop-in compatible with ``async_jit_renderer.render_verovio_page(...)``.
    """
    import bekern_canon as bc  # type: ignore
    import bekern_full as bf  # type: ignore
    import verovio  # type: ignore

    t0 = time.perf_counter()
    try:
        verovio.enableLog(verovio.LOG_ERROR)
    except Exception:
        pass

    score_path = Path(score_entry["path"])
    if not score_path.is_file():
        return None

    reg = font_registry if font_registry is not None else discover_staged_fonts(fonts_root)
    rng = random.Random(int(seed))
    vrv_opts, aux = sample_verovio_options(rng, font_registry=reg)

    with tempfile.TemporaryDirectory(prefix="vrv2_jit_") as td:
        td_p = Path(td)
        if score_path.suffix.lower() == ".mxl":
            xml_path = _extract_mxl_to_xml(score_path, td_p)
            if xml_path is None:
                return None
        else:
            xml_path = score_path

        total_xml_measures = _count_xml_measures(xml_path)
        if total_xml_measures < 2:
            return None

        tk = verovio.toolkit()
        tk.setOptions(vrv_opts)
        tuplet_rewrite_meta: Dict[str, Any] = {"enabled": False}
        if enable_tuplet_rewrite:
            raw_xml_bytes = xml_path.read_bytes()
            rewritten_xml, tuplet_rewrite_meta = jit_musicxml_tuplet.rewrite_musicxml_tuplet_styles(
                raw_xml_bytes, rng
            )
            tuplet_rewrite_meta["enabled"] = True
            if not tk.loadData(rewritten_xml):
                return None
        else:
            if not tk.loadFile(str(xml_path)):
                return None

        n_pages = int(tk.getPageCount())
        if n_pages < 1 or n_pages > 24:
            return None

        # Verify exact measure count parity across all pages (GT-safe invariant)
        svgs: List[str] = []
        page_sys_counts: List[List[int]] = []
        total_svg_measures = 0
        for p_idx in range(1, n_pages + 1):
            if (time.perf_counter() - t0) > timeout_sec:
                return None
            svg = tk.renderToSVG(p_idx)
            sc = _parse_verovio_svg_measure_counts(svg)
            total_svg_measures += sum(sc)
            svgs.append(svg)
            page_sys_counts.append(sc)

        if total_svg_measures != total_xml_measures:
            return None

        valid_pages: List[Tuple[int, int, str, List[int]]] = []
        cur_m = 1
        for p_idx, (svg, sc) in enumerate(zip(svgs, page_sys_counts), start=1):
            if sc:
                valid_pages.append((p_idx, cur_m, svg, sc))
                cur_m += sum(sc)
        if not valid_pages:
            return None

        chosen_pi, start_m_page, chosen_svg, chosen_sc = rng.choice(valid_pages)
        spans: List[Tuple[int, int]] = []
        m_cursor = start_m_page
        for nm in chosen_sc:
            spans.append((m_cursor, m_cursor + nm - 1))
            m_cursor += nm

        sys_texts: List[str] = []
        for s_idx, (sm, em) in enumerate(spans):
            if (time.perf_counter() - t0) > timeout_sec:
                return None
            raw = _emit_system_bekern_full(
                xml_path=xml_path,
                start_m=sm,
                end_m=em,
                tmp_dir=td_p,
                stem=f"vrv2_{seed}_p{chosen_pi}_s{s_idx:02d}",
                aser_bin=aser_bin,
                timeout_sec=max(2.0, timeout_sec - (time.perf_counter() - t0)),
            )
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

        enc = bf.encode_bekern_full_sequence(full_page_bekern, add_bos_eos=True)
        if len(enc["music_ids"]) > 3950 or len(enc.get("text_ids", [])) > 3950:
            return None

        # Optional semantic SVG perturbation hook (before resvg_py rasterization)
        perturb_meta: Dict[str, Any] = {"mode": "disabled"}
        svg_to_raster = chosen_svg
        if enable_svg_perturb:
            svg_to_raster, perturb_meta = jit_svg_perturb.perturb_verovio_svg(
                svg_text=chosen_svg,
                rng=rng,
                mode=perturb_mode,
                allow_glyph_mix=True,
                donor_smufl_fonts=reg.staged_smufl_files,
                text_font_family=aux["text_font"],
            )

        w_out, h_out = render_svg_to_rgb_png(
            svg_text=svg_to_raster,
            width_px=int(aux["width_px"]),
            out_png=out_png,
            font_files=aux["font_files"],
        )
        if w_out < 256 or h_out < 256:
            try:
                out_png.unlink()
            except OSError:
                pass
            return None

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    svg_micro = perturb_meta.get("micro_v6")
    merged_micro_v6: Dict[str, Any] = {
        "m0_bracket": "keep_straight",
        "m0_digit": "smufl",
        "m0_erase_bg": False,
        "m2_slur_line": "solid",
        "m3_clef_allograph": "standard",
        "m4_qrest_style": "standard",
        "m6_dyn_style": "smufl",
        "m6_fermata_style": "round",
        "m10_reh_style": "default",
        "svg_perturbed": False,
        "gt_invariance_ok": True,
    }
    if isinstance(svg_micro, dict):
        merged_micro_v6.update(svg_micro)
    merged_micro_v6.update(
        {
            "beam_flat": vrv_opts["beamMaxSlope"] == 0,
            "smufl_text_font": vrv_opts["smuflTextFont"],
            "system_divider": vrv_opts["systemDivider"],
            "lyric_elision": vrv_opts["lyricElision"],
            "tuplet_musicxml_bracket": str(tuplet_rewrite_meta.get("bracket_mode", "default")),
            "tuplet_musicxml_num": str(tuplet_rewrite_meta.get("num_mode", "default")),
        }
    )

    result = RenderResult(
        image_path=str(out_png),
        bekern=full_page_bekern,
        bekern_version="full",
        layer_mask=15,
        domain="printed",
        renderer="verovio",
        work_id=str(score_entry.get("work_id", score_path.stem)),
        source=str(score_entry.get("source", "catalog")),
        era=str(score_entry.get("era", "unknown")),
        render_ms=round(elapsed_ms, 2),
        meta={
            "is_already_aged": False,
            "jit_eligible": True,
            "capture": "clean",
            "capture_mode": "clean",
            "engraver": "verovio_v2",
            "font": vrv_opts["font"],
            "text_font": aux["text_font"],
            "text_roles": aux["text_roles"],
            "staged_font_files_count": len(aux["font_files"]),
            "page_preset": aux["page_preset"],
            "is_landscape": aux["is_landscape"],
            "dpi_bucket": aux["dpi_bucket"],
            "page_index": chosen_pi,
            "n_pages": n_pages,
            "scale": vrv_opts["scale"],
            "width_px": w_out,
            "height_px": h_out,
            "mnum_interval": vrv_opts["mnumInterval"],
            "header": vrv_opts["header"],
            "footer": vrv_opts["footer"],
            "justify_vertically": vrv_opts["justifyVertically"],
            "tuplet_rewrite": tuplet_rewrite_meta,
            "svg_perturb": perturb_meta,
            "micro_v6": merged_micro_v6,
            "seed": int(seed),
        },
    )
    return result.to_dict()

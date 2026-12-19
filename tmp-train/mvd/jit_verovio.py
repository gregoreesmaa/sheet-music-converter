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
import re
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
import jit_style_manifold  # noqa: E402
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
# 15 standard engraving & publishing page sizes (VARIANCE.md v6.3 >= 12 sizes + A3 conductor presets)
VEROVIO_PAGE_PRESETS: Tuple[Tuple[str, int, int, float, int, int, bool], ...] = (
    ("A4", 2100, 2970, 210.0, 34, 48, False),
    ("Letter", 2159, 2794, 215.9, 34, 48, False),
    ("B4", 2500, 3530, 250.0, 38, 52, False),
    ("A5", 1480, 2100, 148.0, 30, 42, False),
    ("Octavo", 1710, 2670, 171.0, 32, 44, False),
    ("Folio", 2160, 3300, 216.0, 36, 50, False),
    ("march_card", 1710, 1330, 171.0, 28, 38, True),
    ("pew_6x9", 1520, 2290, 152.0, 30, 42, False),
    ("oblong_9x6", 2290, 1520, 229.0, 30, 42, True),
    ("concert_9x12", 2290, 3050, 229.0, 36, 50, False),
    ("concert_10x13", 2540, 3300, 254.0, 38, 52, False),
    ("Landscape_A4", 2970, 2100, 297.0, 34, 46, True),
    ("Landscape_Letter", 2794, 2159, 279.4, 34, 46, True),
    ("A3_Portrait", 2970, 4200, 297.0, 32, 44, False),
    ("A3_Landscape", 4200, 2970, 420.0, 26, 36, True),
)

VEROVIO_CONDUCTOR_A3_PRESETS: Tuple[str, ...] = ("A3_Portrait", "A3_Landscape")

# Canonical micro_v6 flat-prefixed schema keys (VARIANCE.md v6.3 §6.2)
CANONICAL_MICRO_V6_KEYS: Tuple[str, ...] = (
    "schema",
    "renderer",
    "svg_perturbed",
    "hide_empty_staves",
    "gt_invariance_ok",
    "manifold_mode",
    "archetype_id",
    "m0_bracket",
    "m0_slope",
    "m0_digit",
    "m0_placement",
    "m0_erase_bg",
    "m0_fingering_coloc",
    "m1_beam_slope",
    "m1_french_beaming",
    "m1_flag_style",
    "m1_tremolo_2n",
    "m1_tremolo_1n",
    "m2_slur_curve",
    "m2_slur_line",
    "m2_gliss_style",
    "m2_hairpin_aperture",
    "m3_clef_allograph",
    "m3_key_cancel",
    "m3_meter_style",
    "m3_barline_style",
    "m4_qrest_style",
    "m4_mmrest_style",
    "m4_volta_style",
    "m4_nav_style",
    "m5_caut_acc",
    "m5_dbl_sharp",
    "m5_acc_whiteout",
    "m6_dyn_style",
    "m6_staccato",
    "m6_trill_style",
    "m6_fermata_style",
    "m6_breath_style",
    "m7_grace_scale",
    "m7_cue_scale",
    "m7_has_ossia",
    "m7_arp_style",
    "m7_pedal_style",
    "m8_lyric_style",
    "m8_harm_style",
    "m8_frame_style",
    "m8_fb_style",
    "m9_notehead_var",
    "m9_unison_mode",
    "m9_tab_stem",
    "m9_tab_halo",
    "m10_staff_line_sp",
    "m10_divider",
    "m10_mnum",
    "m10_reh_style",
    "m10_distractors",
    "m10_page_size",
    "m10_screen_repro",
)

# VARIANCE.md v5 4 DPI buckets
VARIANCE_V5_DPI_BUCKETS: Tuple[int, ...] = (150, 200, 250, 300)

# VARIANCE.md v6.5 Verovio publisher engraving fingerprint overlays
VEROVIO_PUBLISHER_FINGERPRINTS: Tuple[str, ...] = (
    "muzgiz_slab",
    "peters_henle_urtext",
    "jazz_bigband_realbook",
    "baroque_orchestral",
)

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
    "scaleToPageSize",
    "pageMarginTop",
    "pageMarginBottom",
    "pageMarginLeft",
    "pageMarginRight",
    "adjustPageHeight",
    "breaks",
    "breaksNoWidow",
    "breaksSmartSb",
    "condense",
    "measureMinWidth",
    "minLastJustification",
    "evenNoteSpacing",
    # Headers / footers / measure numbers / system dividers
    "header",
    "footer",
    "mnumInterval",
    "systemDivider",
    "textEnclosureThickness",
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
    "leftMarginClef",
    "rightMarginClef",
    "leftMarginKeySig",
    "rightMarginKeySig",
    "leftMarginMeterSig",
    "rightMarginMeterSig",
    "topMarginArtic",
    "bottomMarginArtic",
    "topMarginHarm",
    "bottomMarginHarm",
    "bottomMarginOctave",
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
    "dashedBarLineDashLength",
    "dashedBarLineGapLength",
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
    "harmDist",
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
    "lyricHeightFactor",
    "lyricNoStartHyphen",
    "lyricTopMinMargin",
    "extenderLineMinSpace",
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
    text_style: str = "classic_serif",
) -> Tuple[str, List[str], Dict[str, str], bool]:
    """Sample per-role staged text fonts (2-6 distinct roles/page) and build Windows-safe ``svgCss``.

    Never emits hardcoded ``Helvetica`` or ``Palatino``.
    Never clobbers inline SMuFL ``<tspan font-family="...">`` glyphs (e.g., metronome notes).
    Includes explicit ``.harm text`` and ``.fb text`` selectors.

    Returns:
        ``(svg_css, font_files, role_family_map, use_liberation_fallback)``
    """
    harm_weight = rng.choice(("normal", "bold", "600"))
    harm_style = "italic" if (text_style == "jazz_copyist" and rng.random() < 0.35) else "normal"
    fb_style = "italic" if rng.random() < 0.20 else "normal"
    fb_letter_spacing = round(rng.uniform(-0.5, 1.5), 2)

    if not registry.has_staged_text_fonts:
        # Graceful fallback when D:\tmp\fonts_10x is absent: use Verovio's bundled Liberation text
        generics = ("serif", "sans-serif")
        base_g = "sans-serif" if text_style in ("modern_sans", "jazz_copyist") else rng.choice(generics)
        alt_g = "serif" if base_g == "sans-serif" else "sans-serif"
        title_g = alt_g if rng.random() < 0.50 else base_g
        composer_g = base_g
        lyrics_g = base_g
        dynam_g = "serif"
        tempo_g = alt_g if rng.random() < 0.40 else base_g
        harm_g = "sans-serif" if rng.random() < 0.65 else "serif"
        # NEVER override .fb / .fb text font-family with a non-SMuFL font:
        # Verovio places SMuFL accidental codepoints inside .fb <text>/<tspan>.
        css = (
            f"text {{ font-family: {base_g}; }} "
            f".pgHead text, .pgFoot text {{ font-family: {title_g}; }} "
            f".pgHead .rend:last-child {{ font-family: {composer_g}; }} "
            f".verse text, .syl text {{ font-family: {lyrics_g}; }} "
            f".dynam text {{ font-family: {dynam_g}; }} "
            f".tempo text, .dir text, .label text, .mNum text {{ font-family: {tempo_g}; }} "
            f".harm text {{ font-family: {harm_g}; font-weight: {harm_weight}; font-style: {harm_style}; }} "
            f".fb text {{ font-style: {fb_style}; letter-spacing: {fb_letter_spacing}px; }}"
        )
        return (
            css,
            [],
            {
                "base": base_g,
                "title": title_g,
                "composer": composer_g,
                "lyrics": lyrics_g,
                "dynamics": dynam_g,
                "tempo": tempo_g,
                "harm": harm_g,
            },
            True,
        )

    all_pool = registry.all_text_families
    std_pool = registry.text_standard or all_pool
    dist_pool = registry.text_distinctive or std_pool
    lyric_pool = (registry.text_standard + registry.text_multilingual) or all_pool

    # Multi-role text-font splitting: 2-6 distinct font families per page
    n_distinct_roles = min(rng.randint(2, 6), len(all_pool))
    preferred_pool = dist_pool if text_style in ("distinctive", "jazz_copyist") else std_pool

    chosen_fams: List[TextFontFamily] = []
    chosen_names: set[str] = set()

    def _pick_distinct(pool: Tuple[TextFontFamily, ...]) -> TextFontFamily:
        cands = [f for f in pool if f.family not in chosen_names]
        if not cands:
            cands = [f for f in all_pool if f.family not in chosen_names]
        if not cands:
            return rng.choice(pool)
        picked = rng.choice(cands)
        chosen_names.add(picked.family)
        return picked

    # Draw n_distinct_roles unique families across pools
    role_pools = (
        preferred_pool,
        dist_pool if rng.random() < 0.70 else std_pool,
        lyric_pool,
        std_pool,
        dist_pool if text_style == "jazz_copyist" else std_pool,
        std_pool,
    )
    for idx in range(n_distinct_roles):
        chosen_fams.append(_pick_distinct(role_pools[idx % len(role_pools)]))

    # Assign the 2-6 distinct families across all 6 text roles (guaranteeing all chosen_fams appear).
    # Note: .fb (figured bass) is intentionally excluded from non-SMuFL font overrides so SMuFL
    # accidentals inside .fb <text>/<tspan> always resolve to the embedded SMuFL music font.
    role_keys = ("title", "composer", "lyrics", "dynamics", "tempo", "harm")
    role_map_tf: Dict[str, TextFontFamily] = {}
    role_order = list(role_keys)
    rng.shuffle(role_order)
    for i, rk in enumerate(role_order):
        if i < len(chosen_fams):
            role_map_tf[rk] = chosen_fams[i]
        else:
            role_map_tf[rk] = rng.choice(chosen_fams)

    base_fam = chosen_fams[0]
    title_fam = role_map_tf["title"]
    composer_fam = role_map_tf["composer"]
    lyrics_fam = role_map_tf["lyrics"]
    dynamics_fam = role_map_tf["dynamics"]
    tempo_fam = role_map_tf["tempo"]
    harm_fam = role_map_tf["harm"]

    # Deduplicate font files passed to resvg_py (cap to <= 18 files for fast loading)
    seen_paths: set[str] = set()
    font_files: List[str] = []
    for tf in (base_fam, title_fam, composer_fam, lyrics_fam, dynamics_fam, tempo_fam, harm_fam):
        for fp in tf.files:
            s = str(fp)
            if s not in seen_paths:
                seen_paths.add(s)
                font_files.append(s)

    # Ensure chord symbols (.harm text) always have a Unicode musical-accidental / Delta fallback
    # (U+266D ♭, U+266F ♯, U+0394 Δ) when staged serif/display fonts omit them.
    harm_fallback_fam: Optional[TextFontFamily] = None
    for cand_tf in all_pool:
        if cand_tf.family == "Gentium Plus" and cand_tf.files:
            harm_fallback_fam = cand_tf
            break
    if harm_fallback_fam is not None:
        for fp in harm_fallback_fam.files:
            s = str(fp)
            if s not in seen_paths:
                seen_paths.add(s)
                font_files.append(s)
                break

    # Style `text` elements (NOT `tspan !important`) so child `<tspan>` inherits the role font
    # while explicit `<tspan font-family="Bravura">` SMuFL metronome/dynamic/figured-bass glyphs stay intact.
    b_q = _escape_css_family(base_fam.family)
    t_q = _escape_css_family(title_fam.family)
    c_q = _escape_css_family(composer_fam.family)
    l_q = _escape_css_family(lyrics_fam.family)
    d_q = _escape_css_family(dynamics_fam.family)
    tp_q = _escape_css_family(tempo_fam.family)
    h_q = _escape_css_family(harm_fam.family)
    harm_fb_css = (
        f"'{_escape_css_family(harm_fallback_fam.family)}', "
        if harm_fallback_fam is not None and harm_fallback_fam.family not in (harm_fam.family, base_fam.family)
        else ""
    )

    css = (
        f"text {{ font-family: '{b_q}', serif; }} "
        f".pgHead text, .pgFoot text {{ font-family: '{t_q}', '{b_q}', serif; }} "
        f".pgHead .rend:last-child {{ font-family: '{c_q}', '{b_q}', serif; }} "
        f".verse text, .syl text {{ font-family: '{l_q}', '{b_q}', serif; }} "
        f".dynam text {{ font-family: '{d_q}', '{b_q}', serif; }} "
        f".tempo text, .dir text, .label text, .mNum text {{ font-family: '{tp_q}', '{b_q}', serif; }} "
        f".harm text {{ font-family: '{h_q}', '{b_q}', {harm_fb_css}sans-serif; font-weight: {harm_weight}; font-style: {harm_style}; }} "
        f".fb text {{ font-style: {fb_style}; letter-spacing: {fb_letter_spacing}px; }}"
    )
    roles = {
        "base": base_fam.family,
        "title": title_fam.family,
        "composer": composer_fam.family,
        "lyrics": lyrics_fam.family,
        "dynamics": dynamics_fam.family,
        "tempo": tempo_fam.family,
        "harm": harm_fam.family,
    }
    return css, font_files, roles, False


def sample_verovio_options(
    rng: random.Random,
    font_registry: Optional[FontRegistry] = None,
    manifold: Optional[jit_style_manifold.StyleManifoldSample] = None,
    n_staves: Optional[int] = None,
    publisher_fingerprint: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Sample a deterministic, GT-safe Verovio 6.4.1 option dict + auxiliary render metadata.

    Driven by ``jit_style_manifold.sample_style_manifold(rng)`` (G1 70/20/10 correlated
    house styles, E1 stroke triad, G2 spacing regime, G3 crowded-skyline mode).
    Every option key is verified against Verovio 6.4.1 ``getAvailableOptions()`` and
    strictly excludes ``hideEmptyStaves`` or any option that drops systems/staves/measures.
    When ``n_staves >= 20``, restricts page presets to ``A3_Portrait`` (2970x4200) and
    ``A3_Landscape`` (4200x2970) with ``scaleToPageSize=True`` so 20-52st conductor
    scores are never squashed onto A4/A5 canvases.
    """
    reg = font_registry if font_registry is not None else discover_staged_fonts()
    mf = manifold if manifold is not None else jit_style_manifold.sample_style_manifold(rng)

    font = mf.smufl_font if mf.smufl_font in reg.verovio_smufl_fonts else rng.choice(reg.verovio_smufl_fonts)
    font_fallback = rng.choice(("Leipzig", "Bravura"))
    is_conductor_20plus = n_staves is not None and int(n_staves) >= 20
    if is_conductor_20plus:
        a3_presets = [p for p in VEROVIO_PAGE_PRESETS if p[0] in VEROVIO_CONDUCTOR_A3_PRESETS]
        a3_weights = [0.70 if not p[6] else 0.30 for p in a3_presets]
        preset_name, page_w, page_h, width_mm, sc_lo, sc_hi, is_land = rng.choices(
            a3_presets, weights=a3_weights, k=1
        )[0]
        if int(n_staves) >= 33:
            sc_lo = min(sc_lo, 28 if not is_land else 24)
            sc_hi = min(sc_hi, 40 if not is_land else 34)
    elif n_staves is not None and int(n_staves) < 12:
        # Exclude wide A3 conductor presets for small 1-11 staff scores so Verovio never
        # crams 20+ bars into a single ultra-narrow system on a 4200-wide A3_Landscape sheet.
        std_presets = [p for p in VEROVIO_PAGE_PRESETS if p[0] not in VEROVIO_CONDUCTOR_A3_PRESETS]
        preset_name, page_w, page_h, width_mm, sc_lo, sc_hi, is_land = rng.choice(std_presets)
    else:
        preset_name, page_w, page_h, width_mm, sc_lo, sc_hi, is_land = rng.choice(VEROVIO_PAGE_PRESETS)
    dpi = rng.choice(VARIANCE_V5_DPI_BUCKETS)
    width_px = max(1024, min(2480, int(round((width_mm / 25.4) * dpi))))
    scale = rng.randint(sc_lo, sc_hi)

    svg_css, font_files, text_roles, use_liberation = _build_per_role_svg_css(
        rng, reg, text_style=mf.text_style
    )

    # Also pass the matching staged SMuFL font file(s) to resvg_py so inline
    # `<tspan font-family="Bravura|Leipzig|...">` glyphs (chord-symbol accidentals
    # like U+EA64, figured-bass accidentals, metronome notes, etc.) resolve to the
    # true SMuFL font instead of a Windows fallback font (resvg ignores CSS
    # @font-face data: woff2 URLs). Always include Leipzig & Bravura because Verovio
    # falls back to <tspan font-family="Leipzig">\uea64</tspan> whenever Leland or
    # Gootville lacks U+EA64, even when fontFallback="Bravura".
    if reg.has_staged_smufl_fonts:
        want_smufl = {font.lower(), font_fallback.lower(), "leipzig", "bravura"}
        seen_ff = set(font_files)
        matched_stems: set[str] = set()
        for sp_path in reg.staged_smufl_files:
            stem_l = sp_path.stem.lower()
            if stem_l in want_smufl and stem_l not in matched_stems:
                s_path = str(sp_path)
                if s_path not in seen_ff:
                    font_files.append(s_path)
                    seen_ff.add(s_path)
                matched_stems.add(stem_l)

    # Margin sampling centered on manifold's page_margin_mean
    m_base = mf.page_margin_mean
    m_lo = max(35, m_base - 15)
    m_hi = min(95, m_base + 15)

    # G3 crowded-skyline mode tightens padding/margins around articulations, slurs, & accidentals
    if mf.crowded_touching:
        left_margin_accid = round(rng.uniform(0.40, 0.75), 2)
        right_margin_accid = round(rng.uniform(0.18, 0.45), 2)
        top_margin_artic = round(rng.uniform(0.15, 0.45), 2)
        bottom_margin_artic = round(rng.uniform(0.15, 0.45), 2)
        slur_margin = round(rng.uniform(0.20, 0.60), 2)
        hdr_lo, hdr_hi = 0.55, 1.05
    else:
        left_margin_accid = round(rng.uniform(0.55, 1.45), 2)
        right_margin_accid = round(rng.uniform(0.25, 0.90), 2)
        top_margin_artic = round(rng.uniform(0.30, 1.30), 2)
        bottom_margin_artic = round(rng.uniform(0.30, 1.30), 2)
        slur_margin = round(rng.uniform(0.40, 2.00), 2)
        hdr_lo, hdr_hi = 0.65, 1.55

    if mf.spacing_regime == "cramped":
        measure_min_width = rng.randint(10, 15)
    elif mf.spacing_regime == "stretched":
        measure_min_width = rng.randint(16, 22)
    else:
        measure_min_width = rng.randint(13, 18)

    # Keep breaks="auto" so scores without explicit <print new-system="yes"/> never emit
    # Verovio "[Warning] Requesting layout with smart breaks but nothing provided in the data".
    breaks_mode = "auto"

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
        "scaleToPageSize": bool(is_conductor_20plus or preset_name in VEROVIO_CONDUCTOR_A3_PRESETS),
        "pageMarginTop": rng.randint(m_lo, m_hi),
        "pageMarginBottom": rng.randint(m_lo, m_hi),
        "pageMarginLeft": rng.randint(m_lo, m_hi),
        "pageMarginRight": rng.randint(m_lo, m_hi),
        "adjustPageHeight": False,
        "breaks": breaks_mode,
        "breaksNoWidow": rng.random() < 0.35,
        "breaksSmartSb": round(rng.uniform(0.45, 0.85), 2),
        "condense": "none",  # NEVER condense/hide empty staves vs bekern GT
        "measureMinWidth": int(measure_min_width),
        "minLastJustification": round(rng.uniform(0.45, 0.95), 2),
        "evenNoteSpacing": (not mf.crowded_touching) and (rng.random() < 0.08),
        # Headers, footers, measure numbers, system dividers
        "header": rng.choice(("auto", "none")),
        "footer": "none",  # NEVER "auto"/"encoded" (eliminates "MEI engraved with Verovio" footer fingerprint, G9)
        "mnumInterval": rng.choice((0, 1, 5, 10)),
        "systemDivider": rng.choice(("auto", "none", "left", "left-right")),
        "textEnclosureThickness": round(rng.uniform(0.15, 0.45), 2),
        "svgAdditionalAttribute": ["measure@n"],
        # Spacing & justification (G2 regime + G3 crowded skyline + E5 header spacing)
        "spacingStaff": int(mf.spacing_staff),
        "spacingSystem": int(mf.spacing_system),
        "spacingBraceGroup": int(mf.spacing_brace_group),
        "spacingBracketGroup": int(mf.spacing_bracket_group),
        "spacingOssia": round(rng.uniform(0.20, 0.65), 2),
        "spacingLinear": float(mf.spacing_linear),
        "spacingNonLinear": float(mf.spacing_non_linear),
        "leftMarginAccid": left_margin_accid,
        "rightMarginAccid": right_margin_accid,
        "leftMarginClef": round(rng.uniform(hdr_lo, hdr_hi), 2),
        "rightMarginClef": round(rng.uniform(hdr_lo, hdr_hi), 2),
        "leftMarginKeySig": round(rng.uniform(hdr_lo, hdr_hi), 2),
        "rightMarginKeySig": round(rng.uniform(hdr_lo, hdr_hi), 2),
        "leftMarginMeterSig": round(rng.uniform(hdr_lo, hdr_hi), 2),
        "rightMarginMeterSig": round(rng.uniform(hdr_lo, hdr_hi), 2),
        "topMarginArtic": top_margin_artic,
        "bottomMarginArtic": bottom_margin_artic,
        "topMarginHarm": round(rng.uniform(0.50, 2.00), 2),
        "bottomMarginHarm": round(rng.uniform(0.50, 2.00), 2),
        "bottomMarginOctave": round(rng.uniform(0.50, 2.00), 2),
        "justifyVertically": bool(mf.justify_vertically),
        "justificationMaxVertical": round(rng.uniform(0.15, 0.55), 3),
        "justificationStaff": round(rng.uniform(0.6, 1.8), 2),
        "justificationSystem": round(rng.uniform(0.6, 1.8), 2),
        "justificationBraceGroup": round(rng.uniform(0.6, 1.6), 2),
        "justificationBracketGroup": round(rng.uniform(0.6, 1.6), 2),
        # Engraving line weights & geometry (E1 decoupled stroke triad, strictly within Verovio min..max)
        "staffLineWidth": float(mf.staff_line_width),
        "stemWidth": float(mf.stem_width),
        "barLineWidth": float(mf.bar_line_width),
        "barLineSeparation": round(rng.uniform(0.65, 1.25), 2),
        "dashedBarLineDashLength": round(rng.uniform(0.75, 1.85), 2),
        "dashedBarLineGapLength": round(rng.uniform(0.75, 1.85), 2),
        "thickBarlineThickness": round(rng.uniform(0.75, 1.45), 2),
        "repeatEndingLineThickness": round(rng.uniform(0.12, 0.45), 2),
        "repeatBarLineDotSeparation": round(rng.uniform(0.22, 0.65), 2),
        "ledgerLineExtension": float(mf.ledger_line_extension),
        "ledgerLineThickness": float(mf.ledger_line_thickness),
        "slurMidpointThickness": float(mf.slur_midpoint_thickness),
        "slurEndpointThickness": float(mf.slur_endpoint_thickness),
        "slurEndpointFlexibility": round(rng.uniform(0.0, 0.85), 2),
        "slurMargin": slur_margin,
        "slurCurveFactor": float(mf.slur_curve_factor),
        "slurMaxSlope": rng.randint(45, 75),
        "slurSymmetry": float(mf.slur_symmetry),
        "tieMidpointThickness": round(rng.uniform(0.35, 0.75), 2),
        "tieEndpointThickness": round(rng.uniform(0.08, 0.18), 2),
        "tieMinLength": round(rng.uniform(1.5, 3.2), 2),
        "hairpinSize": float(mf.hairpin_size),
        "hairpinThickness": float(mf.hairpin_thickness),
        "bracketThickness": round(rng.uniform(0.75, 1.35), 2),
        "subBracketThickness": round(rng.uniform(0.15, 0.35), 2),
        "tupletBracketThickness": float(mf.tuplet_bracket_thickness),
        # GT-preserving notation style variants
        "beamFrenchStyle": bool(mf.beam_french_style),
        "beamMaxSlope": int(mf.beam_max_slope),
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
        "dynamSingleGlyphs": bool(mf.dynam_single_glyphs),
        "dynamDist": float(mf.dynam_dist),
        "harmDist": float(mf.harm_dist),
        "openControlEvents": rng.random() < 0.35,
        "tupletAngledOnBeams": bool(mf.tuplet_angled_on_beams),
        "tupletNumHead": bool(mf.tuplet_num_head),
        "graceFactor": float(mf.grace_factor),
        "graceRhythmAlign": rng.random() < 0.35,
        "graceRightAlign": rng.random() < 0.35,
        "fingeringScale": round(rng.uniform(0.65, 0.88), 2),
        "lyricSize": float(mf.lyric_size),
        "lyricWordSpace": round(rng.uniform(0.9, 1.8), 2),
        "lyricElision": rng.choice(("unicode", "narrow", "regular", "wide")),
        "lyricLineThickness": round(rng.uniform(0.15, 0.45), 2),
        "lyricHeightFactor": round(rng.uniform(1.00, 1.45), 2),
        "lyricNoStartHyphen": rng.random() < 0.35,
        "lyricTopMinMargin": round(rng.uniform(1.20, 3.50), 2),
        "extenderLineMinSpace": round(rng.uniform(1.50, 3.00), 2),
        "staccatoCenter": bool(mf.staccato_center),
        "useBraceGlyph": bool(mf.use_brace_glyph),
    }

    # Optional VARIANCE.md v6.5 explicit publisher engraving fingerprint overlay
    active_fp = publisher_fingerprint if publisher_fingerprint in VEROVIO_PUBLISHER_FINGERPRINTS else None
    if active_fp == "muzgiz_slab":
        vrv_opts["font"] = rng.choice(("Gootville", "Leipzig", "Bravura"))
        vrv_opts["staffLineWidth"] = round(rng.uniform(0.20, 0.27), 3)
        vrv_opts["stemWidth"] = round(rng.uniform(0.24, 0.34), 3)
        vrv_opts["barLineWidth"] = round(rng.uniform(0.42, 0.62), 3)
        vrv_opts["thickBarlineThickness"] = round(rng.uniform(1.20, 1.55), 2)
        vrv_opts["ledgerLineThickness"] = round(rng.uniform(0.32, 0.44), 3)
        vrv_opts["textEnclosureThickness"] = round(rng.uniform(0.30, 0.48), 2)
        vrv_opts["beamMaxSlope"] = rng.randint(6, 12)
    elif active_fp == "peters_henle_urtext":
        vrv_opts["font"] = rng.choice(("Leipzig", "Leland", "Bravura"))
        vrv_opts["staffLineWidth"] = round(rng.uniform(0.135, 0.175), 3)
        vrv_opts["ledgerLineExtension"] = round(rng.uniform(0.35, 0.48), 3)
        vrv_opts["mnumInterval"] = rng.choice((1, 5))
        vrv_opts["systemDivider"] = rng.choice(("left", "left-right", "auto"))
        vrv_opts["pedalStyle"] = rng.choice(("line", "pedstar", "altpedstar"))
        vrv_opts["multiRestStyle"] = rng.choice(("symbols", "block", "default"))
        vrv_opts["textEnclosureThickness"] = round(rng.uniform(0.15, 0.24), 2)
    elif active_fp == "jazz_bigband_realbook":
        vrv_opts["font"] = rng.choice(("Petaluma", "Gootville"))
        vrv_opts["beamMaxSlope"] = 0 if rng.random() < 0.45 else rng.randint(4, 9)
        vrv_opts["tupletBracketThickness"] = round(rng.uniform(0.28, 0.42), 3)
        vrv_opts["textEnclosureThickness"] = round(rng.uniform(0.28, 0.45), 2)
        vrv_opts["mnumInterval"] = rng.choice((1, 4, 5))
    elif active_fp == "baroque_orchestral":
        vrv_opts["font"] = rng.choice(("Leipzig", "Bravura", "Leland"))
        vrv_opts["multiRestStyle"] = rng.choice(("symbols", "default"))
        vrv_opts["systemDivider"] = rng.choice(("left", "left-right"))
        vrv_opts["pedalStyle"] = rng.choice(("pedstar", "auto"))
        vrv_opts["beamFrenchStyle"] = rng.random() < 0.35

    aux = {
        "page_preset": preset_name,
        "is_landscape": is_land,
        "dpi_bucket": dpi,
        "width_px": width_px,
        "font_files": font_files,
        "text_roles": text_roles,
        "text_font": text_roles["base"],
        "distinct_text_role_count": len(set(text_roles.values())),
        "manifold": mf,
        "manifold_mode": mf.manifold_mode,
        "archetype_id": mf.archetype_id,
        "publisher_fingerprint": active_fp,
        "spacing_regime": mf.spacing_regime,
        "crowded_touching": mf.crowded_touching,
        "stem_to_staff_ratio": mf.stem_to_staff_ratio,
        "bar_to_stem_ratio": mf.bar_to_stem_ratio,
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


def _count_xml_staves(xml_path: Path) -> int:
    """Count total staves across all ``<part>`` elements (accounting for ``<staves>N</staves>``)."""
    try:
        root = ET.parse(str(xml_path)).getroot()
        parts = [
            el
            for el in root
            if (el.tag.rsplit("}", 1)[-1] if "}" in el.tag else el.tag) == "part"
        ]
        if not parts:
            return 0
        total = 0
        for part in parts:
            st_max = 1
            for el in part.iter():
                tag = el.tag.rsplit("}", 1)[-1] if "}" in el.tag else el.tag
                if tag == "staves" and el.text:
                    try:
                        st_max = max(st_max, int(el.text.strip()))
                    except ValueError:
                        pass
            total += st_max
        return total
    except Exception:
        return 0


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


_RE_XML_TAB_CLEF = re.compile(r"<sign>\s*TAB\s*</sign>", flags=re.IGNORECASE)


def xml_has_tab_clef(xml_path: Path) -> bool:
    """Return True if ``xml_path`` contains a MusicXML Guitar TAB clef (``<sign>TAB</sign>``)."""
    try:
        raw = xml_path.read_text(encoding="utf-8", errors="ignore")
        return bool(_RE_XML_TAB_CLEF.search(raw))
    except Exception:
        return False


def render_verovio_page_v2(
    score_entry: Dict[str, Any],
    out_png: Path,
    seed: int,
    aser_bin: Path = DEFAULT_ASER_BIN,
    timeout_sec: float = 25.0,
    font_registry: Optional[FontRegistry] = None,
    enable_svg_perturb: bool = True,
    perturb_mode: Optional[str] = None,
    fonts_root: Optional[Path] = DEFAULT_FONTS_10X_DIR,
    enable_tuplet_rewrite: bool = True,
    enable_v64_perturb: bool = False,
    raise_on_timeout: bool = False,
    allow_tab: bool = False,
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

    with tempfile.TemporaryDirectory(prefix="vrv2_jit_") as td:
        td_p = Path(td)
        if score_path.suffix.lower() == ".mxl":
            xml_path = _extract_mxl_to_xml(score_path, td_p)
            if xml_path is None:
                return None
        else:
            xml_path = score_path

        if not allow_tab and xml_has_tab_clef(xml_path):
            return None

        total_xml_measures = _count_xml_measures(xml_path)
        if total_xml_measures < 2:
            return None
        n_staves_xml = _count_xml_staves(xml_path)
        vrv_opts, aux = sample_verovio_options(rng, font_registry=reg, n_staves=n_staves_xml)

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
                if raise_on_timeout:
                    raise TimeoutError(f"verovio SVG render timed out after {timeout_sec:.1f}s")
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
                if raise_on_timeout:
                    raise TimeoutError(f"verovio bekern emit timed out after {timeout_sec:.1f}s")
                return None
            try:
                raw = _emit_system_bekern_full(
                    xml_path=xml_path,
                    start_m=sm,
                    end_m=em,
                    tmp_dir=td_p,
                    stem=f"vrv2_{seed}_p{chosen_pi}_s{s_idx:02d}",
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

        enc = bf.encode_bekern_full_sequence(full_page_bekern, add_bos_eos=True)
        if len(enc["music_ids"]) > 3950 or len(enc.get("text_ids", [])) > 3950:
            return None

        # Optional semantic SVG perturbation hook (before resvg_py rasterization)
        mf: jit_style_manifold.StyleManifoldSample = aux["manifold"]
        eff_perturb_mode = perturb_mode if perturb_mode is not None else mf.svg_perturb_mode
        perturb_meta: Dict[str, Any] = {"mode": "disabled"}
        svg_to_raster = chosen_svg
        if enable_svg_perturb:
            svg_to_raster, perturb_meta = jit_svg_perturb.perturb_verovio_svg(
                svg_text=chosen_svg,
                rng=rng,
                mode=eff_perturb_mode,
                allow_glyph_mix=True,
                donor_smufl_fonts=reg.staged_smufl_files,
                text_font_family=aux["text_font"],
                enable_v64_perturb=bool(enable_v64_perturb),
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
    merged_micro_v6 = build_canonical_micro_v6(
        vrv_opts=vrv_opts,
        aux=aux,
        tuplet_rewrite_meta=tuplet_rewrite_meta,
        perturb_meta=perturb_meta,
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
            "distinct_text_role_count": aux["distinct_text_role_count"],
            "staged_font_files_count": len(aux["font_files"]),
            "page_preset": aux["page_preset"],
            "is_landscape": aux["is_landscape"],
            "dpi_bucket": aux["dpi_bucket"],
            "page_index": chosen_pi,
            "n_pages": n_pages,
            "n_systems": len(spans),
            "system_measure_spans": [[int(sm), int(em)] for sm, em in spans],
            "page_measure_span": [int(spans[0][0]), int(spans[-1][1])],
            "n_page_measures": int(sum(em - sm + 1 for sm, em in spans)),
            "total_xml_measures": int(total_xml_measures),
            "scale": vrv_opts["scale"],
            "width_px": w_out,
            "height_px": h_out,
            "mnum_interval": vrv_opts["mnumInterval"],
            "header": vrv_opts["header"],
            "footer": vrv_opts["footer"],
            "justify_vertically": vrv_opts["justifyVertically"],
            "manifold_mode": mf.manifold_mode,
            "archetype_id": mf.archetype_id,
            "spacing_regime": mf.spacing_regime,
            "crowded_touching": mf.crowded_touching,
            "stem_to_staff_ratio": mf.stem_to_staff_ratio,
            "bar_to_stem_ratio": mf.bar_to_stem_ratio,
            "tuplet_rewrite": tuplet_rewrite_meta,
            "svg_perturb": perturb_meta,
            "micro_v6": merged_micro_v6,
            "seed": int(seed),
        },
    )
    return result.to_dict()


def build_canonical_micro_v6(
    vrv_opts: Dict[str, Any],
    aux: Dict[str, Any],
    tuplet_rewrite_meta: Optional[Dict[str, Any]] = None,
    perturb_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the full canonical VARIANCE.md v6.3 §6.2 ``micro_v6`` provenance dict."""
    mf: jit_style_manifold.StyleManifoldSample = aux["manifold"]
    tup_meta = tuplet_rewrite_meta if isinstance(tuplet_rewrite_meta, dict) else {}
    p_meta = perturb_meta if isinstance(perturb_meta, dict) else {}
    svg_micro = p_meta.get("micro_v6") if isinstance(p_meta.get("micro_v6"), dict) else {}

    hp_size = float(vrv_opts.get("hairpinSize", 3.0))
    if hp_size <= 1.9:
        hp_aperture = "narrow_slit"
    elif hp_size >= 4.2:
        hp_aperture = "wide_flare"
    else:
        hp_aperture = "standard"

    bm_slope = int(vrv_opts.get("beamMaxSlope", 10))
    if bm_slope == 0:
        beam_slope_cat = "flat"
    elif bm_slope <= 8:
        beam_slope_cat = "shallow"
    elif bm_slope >= 15:
        beam_slope_cat = "steep"
    else:
        beam_slope_cat = "standard"

    mnum_iv = int(vrv_opts.get("mnumInterval", 0))
    if mnum_iv == 0:
        mnum_cat = "sys_start_or_none"
    elif mnum_iv == 1:
        mnum_cat = "every_bar"
    else:
        mnum_cat = f"every_{mnum_iv}"

    merged: Dict[str, Any] = {
        # Top-level canonical provenance
        "schema": "micro_v6",
        "renderer": "verovio_v2",
        "svg_perturbed": bool(svg_micro.get("svg_perturbed", False)),
        "hide_empty_staves": False,
        "gt_invariance_ok": bool(svg_micro.get("gt_invariance_ok", True)),
        "manifold_mode": mf.manifold_mode,
        "archetype_id": mf.archetype_id,
        # M0: Tuplets & Triplets
        "m0_bracket": str(svg_micro.get("m0_bracket", "keep_straight")),
        "m0_slope": "angled" if bool(vrv_opts.get("tupletAngledOnBeams", False)) else "flat",
        "m0_digit": str(svg_micro.get("m0_digit", "smufl")),
        "m0_placement": "notehead" if bool(vrv_opts.get("tupletNumHead", False)) else str(
            tup_meta.get("placement_mode", "auto")
        ),
        "m0_erase_bg": bool(svg_micro.get("m0_erase_bg", False)),
        "m0_fingering_coloc": False,
        # M1: Beams, Stems, Flags & Tremolos
        "m1_beam_slope": beam_slope_cat,
        "m1_french_beaming": bool(vrv_opts.get("beamFrenchStyle", False)),
        "m1_flag_style": str(svg_micro.get("m1_flag_style", "curved")),
        "m1_tremolo_2n": str(svg_micro.get("m1_tremolo_2n", "detached")),
        "m1_tremolo_1n": str(svg_micro.get("m1_tremolo_1n", "slanted")),
        # M2: Slurs, Ties, Gliss & Hairpins
        "m2_slur_curve": str(svg_micro.get("m2_slur_curve", mf.slur_profile)),
        "m2_slur_line": str(svg_micro.get("m2_slur_line", "solid")),
        "m2_gliss_style": str(svg_micro.get("m2_gliss_style", "wavy")),
        "m2_hairpin_aperture": hp_aperture,
        # M3: Clefs, Keys, Meters, Headers & Barlines
        "m3_clef_allograph": str(svg_micro.get("m3_clef_allograph", "standard")),
        "m3_key_cancel": "on",
        "m3_meter_style": str(svg_micro.get("m3_meter_style", "standard")),
        "m3_barline_style": str(svg_micro.get("m3_barline_style", "standard")),
        # M4: Rests, MMRest & Repeats/Nav
        "m4_qrest_style": str(svg_micro.get("m4_qrest_style", "standard")),
        "m4_mmrest_style": str(vrv_opts.get("multiRestStyle", "auto")),
        "m4_volta_style": str(svg_micro.get("m4_volta_style", "open")),
        "m4_nav_style": str(svg_micro.get("m4_nav_style", "standard")),
        # M5: Accidentals, Microtones & Editorial
        "m5_caut_acc": str(svg_micro.get("m5_caut_acc", "standard")),
        "m5_dbl_sharp": str(svg_micro.get("m5_dbl_sharp", "standard")),
        "m5_acc_whiteout": bool(svg_micro.get("m5_acc_whiteout", False)),
        # M6: Dynamics, Articulations, Ornaments & Fermatas
        "m6_dyn_style": str(
            svg_micro.get(
                "m6_dyn_style",
                "single_glyphs" if bool(vrv_opts.get("dynamSingleGlyphs", False)) else "smufl",
            )
        ),
        "m6_staccato": "stem_center" if bool(vrv_opts.get("staccatoCenter", False)) else "notehead_center",
        "m6_trill_style": str(svg_micro.get("m6_trill_style", "standard")),
        "m6_fermata_style": str(svg_micro.get("m6_fermata_style", "round")),
        "m6_breath_style": str(svg_micro.get("m6_breath_style", "comma")),
        # M7: Graces, Cues, Ossias, Arps & Pedals
        "m7_grace_scale": float(vrv_opts.get("graceFactor", 0.65)),
        "m7_cue_scale": float(vrv_opts.get("ossiaStaffSize", 0.68)),
        "m7_has_ossia": False,
        "m7_arp_style": str(svg_micro.get("m7_arp_style", "wavy")),
        "m7_pedal_style": str(vrv_opts.get("pedalStyle", "auto")),
        # M8: Lyrics, Harm, Frame, FB & Tempo
        "m8_lyric_style": str(vrv_opts.get("lyricElision", "regular")),
        "m8_harm_style": f"css_dist_{vrv_opts.get('harmDist', 1.0)}",
        "m8_frame_style": str(svg_micro.get("m8_frame_style", "standard")),
        "m8_fb_style": str(svg_micro.get("m8_fb_style", "below")),
        # M9: Noteheads, Polyphony, Ledgers & TAB/Special
        "m9_notehead_var": str(svg_micro.get("m9_notehead_var", "standard")),
        "m9_unison_mode": str(svg_micro.get("m9_unison_mode", "standard")),
        "m9_tab_stem": str(svg_micro.get("m9_tab_stem", "none")),
        "m9_tab_halo": str(svg_micro.get("m9_tab_halo", "none")),
        # M10: Layout, Casting-Off, Reh & Distractors
        "m10_staff_line_sp": float(vrv_opts.get("staffLineWidth", 0.15)),
        "m10_divider": str(vrv_opts.get("systemDivider", "auto")),
        "m10_mnum": mnum_cat,
        "m10_reh_style": str(svg_micro.get("m10_reh_style", "default")),
        "m10_distractors": list(svg_micro.get("m10_distractors", [])),
        "m10_page_size": str(aux.get("page_preset", "A4")),
        "m10_screen_repro": str(p_meta.get("mode", "clean_vector")),
        # G1/G2/G3/E1 auxiliary provenance + backwards-compatible keys
        "spacing_regime": mf.spacing_regime,
        "crowded_touching": mf.crowded_touching,
        "stem_to_staff_ratio": mf.stem_to_staff_ratio,
        "bar_to_stem_ratio": mf.bar_to_stem_ratio,
        "beam_flat": bm_slope == 0,
        "smufl_text_font": vrv_opts.get("smuflTextFont", "embedded"),
        "system_divider": vrv_opts.get("systemDivider", "auto"),
        "lyric_elision": vrv_opts.get("lyricElision", "regular"),
        "tuplet_musicxml_bracket": str(tup_meta.get("bracket_mode", "default")),
        "tuplet_musicxml_num": str(tup_meta.get("num_mode", "default")),
    }
    # Preserve any additional svg_micro keys without clobbering canonical top-level guards
    for k, v in svg_micro.items():
        if k not in merged:
            merged[k] = v
    return merged

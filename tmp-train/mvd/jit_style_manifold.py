#!/usr/bin/env python3
"""Shared G1 Correlated Style Manifolds + E1 Stroke Triads + G2/G3 Geometry Regimes.

Implements VARIANCE.md v6.3 ``G1`` (70/20/10 correlated house-style archetypes,
Beta(2,2) cross-manifold interpolation, and adversarial uncoupled trait sampling),
``E1`` (decoupled stroke-hierarchy triad: ``stem/staff in [0.75, 1.85]`` and
``bar/stem in [1.10, 2.40]``), ``G2`` (``cramped`` / ``normal`` / ``stretched``
spacing regimes), and ``G3`` (``crowded_touching`` 20-30% skyline flag).

Shared across JIT renderers (``jit_verovio``, ``jit_lilypond``, ``jit_musescore``)
and SVG/post-render perturbation hooks.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import random
from typing import Any, Dict, Tuple

# ---------------------------------------------------------------------------
# G1 Constants: 70/20/10 Manifold Mode Mix & 9 Engraving House Archetypes
# ---------------------------------------------------------------------------

MANIFOLD_MODES: Tuple[str, ...] = ("archetype", "interp", "uncoupled")
MANIFOLD_MODE_WEIGHTS: Tuple[float, ...] = (0.70, 0.20, 0.10)

ARCHETYPE_IDS: Tuple[str, ...] = (
    "henle",
    "baerenreiter",
    "peters",
    "durand",
    "finale_legacy",
    "sibelius_helsinki",
    "dorico",
    "studio_copyist",
    "photolitho_pocket",
)

SPACING_REGIMES: Tuple[str, ...] = ("cramped", "normal", "stretched")

# E1 Stroke-hierarchy triad bounds (strictly enforced after rounding)
E1_STAFF_LINE_RANGE: Tuple[float, float] = (0.135, 0.240)
E1_STEM_TO_STAFF_RANGE: Tuple[float, float] = (0.75, 1.85)
E1_BAR_TO_STEM_RANGE: Tuple[float, float] = (1.10, 2.40)

# Verovio 6.4.1 hard runtime bounds for stroke widths
_VRV_STAFF_BOUNDS: Tuple[float, float] = (0.10, 0.30)
_VRV_STEM_BOUNDS: Tuple[float, float] = (0.10, 0.50)
_VRV_BAR_BOUNDS: Tuple[float, float] = (0.10, 0.80)

# Continuous trait domain clamps for jitter/interpolation/uncoupled sampling
TRAIT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "staff_line_width": E1_STAFF_LINE_RANGE,
    "stem_to_staff_ratio": E1_STEM_TO_STAFF_RANGE,
    "bar_to_stem_ratio": E1_BAR_TO_STEM_RANGE,
    "spacing_linear": (0.16, 0.44),
    "spacing_non_linear": (0.38, 0.82),
    "spacing_staff": (5.0, 22.0),
    "spacing_system": (3.0, 24.0),
    "spacing_brace_group": (6.0, 20.0),
    "spacing_bracket_group": (6.0, 20.0),
    "slur_curve_factor": (0.70, 1.80),
    "slur_midpoint_thickness": (0.38, 0.88),
    "slur_endpoint_thickness": (0.08, 0.18),
    "slur_symmetry": (0.00, 0.60),
    "hairpin_size": (1.60, 4.80),
    "hairpin_thickness": (0.14, 0.36),
    "tuplet_bracket_thickness": (0.12, 0.42),
    "ledger_line_extension": (0.35, 0.78),
    "ledger_line_thickness": (0.16, 0.38),
    "dynam_dist": (0.60, 2.20),
    "harm_dist": (0.60, 2.40),
    "lyric_size": (3.50, 5.50),
    "grace_factor": (0.55, 0.78),
    "beam_max_slope": (4.0, 20.0),
    "page_margin_mean": (40.0, 90.0),
}

_ALL_SMUFL_FONTS: Tuple[str, ...] = (
    "Leipzig",
    "Bravura",
    "Petaluma",
    "Gootville",
    "Leland",
)

_ALL_SVG_PERTURB_MODES: Tuple[str, ...] = (
    "clean_vector",
    "intaglio_plate",
    "offset_litho",
    "letterpress_punch",
    "vintage_photocopy_stroke",
    "studio_copyist_heavy",
    "photolitho_pocket_reduce",
    "breitkopf_mosaic_type",
)

_ALL_TEXT_STYLES: Tuple[str, ...] = (
    "classic_serif",
    "modern_sans",
    "distinctive",
    "jazz_copyist",
)

_ALL_SLUR_PROFILES: Tuple[str, ...] = (
    "breitkopf_dome",
    "durand_shoulder",
    "finale_flat",
    "standard",
)


@dataclass(frozen=True)
class HouseStyleProfile:
    """Correlated centroid for one engraving house-style archetype."""

    archetype_id: str
    # E1 stroke triad centroids
    staff_line_width: float
    stem_to_staff_ratio: float
    bar_to_stem_ratio: float
    # G2 spacing centroids & regime weights (cramped, normal, stretched)
    spacing_regime_weights: Tuple[float, float, float]
    spacing_linear: float
    spacing_non_linear: float
    spacing_staff: float
    spacing_system: float
    spacing_brace_group: float
    spacing_bracket_group: float
    # G3 crowded skyline probability (mean across all 9 archetypes = 0.25)
    crowded_prob: float
    # Correlated engraving geometry
    slur_curve_factor: float
    slur_midpoint_thickness: float
    slur_endpoint_thickness: float
    slur_symmetry: float
    slur_profile: str
    hairpin_size: float
    hairpin_thickness: float
    tuplet_bracket_thickness: float
    ledger_line_extension: float
    ledger_line_thickness: float
    dynam_dist: float
    harm_dist: float
    lyric_size: float
    grace_factor: float
    beam_max_slope: float
    page_margin_mean: float
    # Correlated categorical preferences & probabilities
    smufl_fonts: Tuple[str, ...]
    svg_perturb_modes: Tuple[str, ...]
    text_style: str
    beam_french_prob: float
    flat_beam_prob: float
    dynam_single_glyphs_prob: float
    tuplet_angled_prob: float
    tuplet_num_head_prob: float
    staccato_center_prob: float
    use_brace_glyph_prob: float
    justify_vertically_prob: float


# 9 Correlated Engraving House-Style Archetypes (VARIANCE.md v6.3 G1)
# Mean crowded_prob across the 9 archetypes = (0.16+0.18+0.32+0.22+0.24+0.22+0.15+0.34+0.42)/9 = 0.25
# Mean dynam_single_glyphs_prob across 9 archetypes = (0.30+0.35+0.40+0.45+0.35+0.30+0.25+0.40+0.35)/9 = 0.35
HOUSE_STYLE_ARCHETYPES: Dict[str, HouseStyleProfile] = {
    "henle": HouseStyleProfile(
        archetype_id="henle",
        staff_line_width=0.155,
        stem_to_staff_ratio=1.18,
        bar_to_stem_ratio=1.55,
        spacing_regime_weights=(0.12, 0.56, 0.32),
        spacing_linear=0.29,
        spacing_non_linear=0.64,
        spacing_staff=14.0,
        spacing_system=14.0,
        spacing_brace_group=14.0,
        spacing_bracket_group=14.0,
        crowded_prob=0.16,
        slur_curve_factor=1.15,
        slur_midpoint_thickness=0.58,
        slur_endpoint_thickness=0.11,
        slur_symmetry=0.20,
        slur_profile="breitkopf_dome",
        hairpin_size=3.10,
        hairpin_thickness=0.21,
        tuplet_bracket_thickness=0.22,
        ledger_line_extension=0.55,
        ledger_line_thickness=0.24,
        dynam_dist=1.35,
        harm_dist=1.40,
        lyric_size=4.40,
        grace_factor=0.66,
        beam_max_slope=10.0,
        page_margin_mean=72.0,
        smufl_fonts=("Leipzig", "Leland"),
        svg_perturb_modes=("intaglio_plate", "clean_vector", "offset_litho"),
        text_style="classic_serif",
        beam_french_prob=0.12,
        flat_beam_prob=0.06,
        dynam_single_glyphs_prob=0.30,
        tuplet_angled_prob=0.45,
        tuplet_num_head_prob=0.25,
        staccato_center_prob=0.50,
        use_brace_glyph_prob=0.70,
        justify_vertically_prob=0.65,
    ),
    "baerenreiter": HouseStyleProfile(
        archetype_id="baerenreiter",
        staff_line_width=0.150,
        stem_to_staff_ratio=1.22,
        bar_to_stem_ratio=1.60,
        spacing_regime_weights=(0.15, 0.58, 0.27),
        spacing_linear=0.28,
        spacing_non_linear=0.62,
        spacing_staff=13.5,
        spacing_system=13.0,
        spacing_brace_group=13.0,
        spacing_bracket_group=13.0,
        crowded_prob=0.18,
        slur_curve_factor=1.10,
        slur_midpoint_thickness=0.54,
        slur_endpoint_thickness=0.10,
        slur_symmetry=0.25,
        slur_profile="breitkopf_dome",
        hairpin_size=2.90,
        hairpin_thickness=0.20,
        tuplet_bracket_thickness=0.20,
        ledger_line_extension=0.52,
        ledger_line_thickness=0.23,
        dynam_dist=1.30,
        harm_dist=1.35,
        lyric_size=4.30,
        grace_factor=0.65,
        beam_max_slope=11.0,
        page_margin_mean=68.0,
        smufl_fonts=("Leipzig", "Bravura"),
        svg_perturb_modes=("intaglio_plate", "breitkopf_mosaic_type", "offset_litho"),
        text_style="classic_serif",
        beam_french_prob=0.15,
        flat_beam_prob=0.08,
        dynam_single_glyphs_prob=0.35,
        tuplet_angled_prob=0.40,
        tuplet_num_head_prob=0.30,
        staccato_center_prob=0.55,
        use_brace_glyph_prob=0.65,
        justify_vertically_prob=0.60,
    ),
    "peters": HouseStyleProfile(
        archetype_id="peters",
        staff_line_width=0.165,
        stem_to_staff_ratio=1.28,
        bar_to_stem_ratio=1.65,
        spacing_regime_weights=(0.35, 0.50, 0.15),
        spacing_linear=0.24,
        spacing_non_linear=0.54,
        spacing_staff=10.5,
        spacing_system=9.5,
        spacing_brace_group=11.0,
        spacing_bracket_group=11.0,
        crowded_prob=0.32,
        slur_curve_factor=1.35,
        slur_midpoint_thickness=0.68,
        slur_endpoint_thickness=0.11,
        slur_symmetry=0.18,
        slur_profile="breitkopf_dome",
        hairpin_size=3.40,
        hairpin_thickness=0.24,
        tuplet_bracket_thickness=0.25,
        ledger_line_extension=0.58,
        ledger_line_thickness=0.26,
        dynam_dist=1.10,
        harm_dist=1.20,
        lyric_size=4.50,
        grace_factor=0.62,
        beam_max_slope=14.0,
        page_margin_mean=58.0,
        smufl_fonts=("Leipzig", "Gootville"),
        svg_perturb_modes=("intaglio_plate", "letterpress_punch", "vintage_photocopy_stroke"),
        text_style="classic_serif",
        beam_french_prob=0.18,
        flat_beam_prob=0.05,
        dynam_single_glyphs_prob=0.40,
        tuplet_angled_prob=0.55,
        tuplet_num_head_prob=0.35,
        staccato_center_prob=0.40,
        use_brace_glyph_prob=0.60,
        justify_vertically_prob=0.55,
    ),
    "durand": HouseStyleProfile(
        archetype_id="durand",
        staff_line_width=0.145,
        stem_to_staff_ratio=1.08,
        bar_to_stem_ratio=1.70,
        spacing_regime_weights=(0.20, 0.50, 0.30),
        spacing_linear=0.27,
        spacing_non_linear=0.60,
        spacing_staff=13.0,
        spacing_system=12.5,
        spacing_brace_group=12.5,
        spacing_bracket_group=12.5,
        crowded_prob=0.22,
        slur_curve_factor=1.55,
        slur_midpoint_thickness=0.62,
        slur_endpoint_thickness=0.09,
        slur_symmetry=0.35,
        slur_profile="durand_shoulder",
        hairpin_size=3.60,
        hairpin_thickness=0.19,
        tuplet_bracket_thickness=0.19,
        ledger_line_extension=0.50,
        ledger_line_thickness=0.22,
        dynam_dist=1.25,
        harm_dist=1.35,
        lyric_size=4.60,
        grace_factor=0.60,
        beam_max_slope=15.0,
        page_margin_mean=66.0,
        smufl_fonts=("Leipzig", "Bravura", "Leland"),
        svg_perturb_modes=("intaglio_plate", "offset_litho", "letterpress_punch"),
        text_style="distinctive",
        beam_french_prob=0.55,
        flat_beam_prob=0.06,
        dynam_single_glyphs_prob=0.45,
        tuplet_angled_prob=0.55,
        tuplet_num_head_prob=0.40,
        staccato_center_prob=0.35,
        use_brace_glyph_prob=0.55,
        justify_vertically_prob=0.50,
    ),
    "finale_legacy": HouseStyleProfile(
        archetype_id="finale_legacy",
        staff_line_width=0.180,
        stem_to_staff_ratio=1.02,
        bar_to_stem_ratio=1.45,
        spacing_regime_weights=(0.25, 0.55, 0.20),
        spacing_linear=0.26,
        spacing_non_linear=0.58,
        spacing_staff=12.0,
        spacing_system=11.0,
        spacing_brace_group=12.0,
        spacing_bracket_group=12.0,
        crowded_prob=0.24,
        slur_curve_factor=0.92,
        slur_midpoint_thickness=0.50,
        slur_endpoint_thickness=0.14,
        slur_symmetry=0.42,
        slur_profile="finale_flat",
        hairpin_size=2.40,
        hairpin_thickness=0.23,
        tuplet_bracket_thickness=0.24,
        ledger_line_extension=0.60,
        ledger_line_thickness=0.27,
        dynam_dist=1.40,
        harm_dist=1.50,
        lyric_size=4.20,
        grace_factor=0.68,
        beam_max_slope=12.0,
        page_margin_mean=62.0,
        smufl_fonts=("Gootville", "Bravura"),
        svg_perturb_modes=("clean_vector", "offset_litho", "vintage_photocopy_stroke"),
        text_style="classic_serif",
        beam_french_prob=0.15,
        flat_beam_prob=0.16,
        dynam_single_glyphs_prob=0.35,
        tuplet_angled_prob=0.35,
        tuplet_num_head_prob=0.25,
        staccato_center_prob=0.30,
        use_brace_glyph_prob=0.35,
        justify_vertically_prob=0.45,
    ),
    "sibelius_helsinki": HouseStyleProfile(
        archetype_id="sibelius_helsinki",
        staff_line_width=0.165,
        stem_to_staff_ratio=1.35,
        bar_to_stem_ratio=1.50,
        spacing_regime_weights=(0.22, 0.56, 0.22),
        spacing_linear=0.27,
        spacing_non_linear=0.60,
        spacing_staff=12.5,
        spacing_system=12.0,
        spacing_brace_group=12.5,
        spacing_bracket_group=12.5,
        crowded_prob=0.22,
        slur_curve_factor=1.12,
        slur_midpoint_thickness=0.60,
        slur_endpoint_thickness=0.13,
        slur_symmetry=0.30,
        slur_profile="standard",
        hairpin_size=2.85,
        hairpin_thickness=0.22,
        tuplet_bracket_thickness=0.26,
        ledger_line_extension=0.56,
        ledger_line_thickness=0.25,
        dynam_dist=1.35,
        harm_dist=1.45,
        lyric_size=4.35,
        grace_factor=0.67,
        beam_max_slope=11.0,
        page_margin_mean=64.0,
        smufl_fonts=("Bravura", "Leland"),
        svg_perturb_modes=("clean_vector", "offset_litho"),
        text_style="modern_sans",
        beam_french_prob=0.14,
        flat_beam_prob=0.14,
        dynam_single_glyphs_prob=0.30,
        tuplet_angled_prob=0.45,
        tuplet_num_head_prob=0.28,
        staccato_center_prob=0.42,
        use_brace_glyph_prob=0.45,
        justify_vertically_prob=0.55,
    ),
    "dorico": HouseStyleProfile(
        archetype_id="dorico",
        staff_line_width=0.150,
        stem_to_staff_ratio=1.25,
        bar_to_stem_ratio=1.75,
        spacing_regime_weights=(0.14, 0.54, 0.32),
        spacing_linear=0.30,
        spacing_non_linear=0.65,
        spacing_staff=14.5,
        spacing_system=14.5,
        spacing_brace_group=14.0,
        spacing_bracket_group=14.0,
        crowded_prob=0.15,
        slur_curve_factor=1.22,
        slur_midpoint_thickness=0.60,
        slur_endpoint_thickness=0.11,
        slur_symmetry=0.22,
        slur_profile="standard",
        hairpin_size=3.20,
        hairpin_thickness=0.21,
        tuplet_bracket_thickness=0.22,
        ledger_line_extension=0.54,
        ledger_line_thickness=0.24,
        dynam_dist=1.45,
        harm_dist=1.55,
        lyric_size=4.45,
        grace_factor=0.66,
        beam_max_slope=10.0,
        page_margin_mean=70.0,
        smufl_fonts=("Bravura", "Leland"),
        svg_perturb_modes=("clean_vector", "offset_litho"),
        text_style="modern_sans",
        beam_french_prob=0.16,
        flat_beam_prob=0.10,
        dynam_single_glyphs_prob=0.25,
        tuplet_angled_prob=0.42,
        tuplet_num_head_prob=0.25,
        staccato_center_prob=0.48,
        use_brace_glyph_prob=0.55,
        justify_vertically_prob=0.60,
    ),
    "studio_copyist": HouseStyleProfile(
        archetype_id="studio_copyist",
        staff_line_width=0.205,
        stem_to_staff_ratio=1.45,
        bar_to_stem_ratio=1.95,
        spacing_regime_weights=(0.38, 0.44, 0.18),
        spacing_linear=0.25,
        spacing_non_linear=0.55,
        spacing_staff=10.0,
        spacing_system=9.0,
        spacing_brace_group=10.5,
        spacing_bracket_group=10.5,
        crowded_prob=0.34,
        slur_curve_factor=1.28,
        slur_midpoint_thickness=0.76,
        slur_endpoint_thickness=0.15,
        slur_symmetry=0.32,
        slur_profile="finale_flat",
        hairpin_size=3.95,
        hairpin_thickness=0.30,
        tuplet_bracket_thickness=0.36,
        ledger_line_extension=0.66,
        ledger_line_thickness=0.32,
        dynam_dist=1.15,
        harm_dist=1.15,
        lyric_size=4.85,
        grace_factor=0.70,
        beam_max_slope=9.0,
        page_margin_mean=52.0,
        smufl_fonts=("Petaluma", "Gootville"),
        svg_perturb_modes=("studio_copyist_heavy", "vintage_photocopy_stroke", "offset_litho"),
        text_style="jazz_copyist",
        beam_french_prob=0.10,
        flat_beam_prob=0.24,
        dynam_single_glyphs_prob=0.40,
        tuplet_angled_prob=0.50,
        tuplet_num_head_prob=0.35,
        staccato_center_prob=0.30,
        use_brace_glyph_prob=0.25,
        justify_vertically_prob=0.40,
    ),
    "photolitho_pocket": HouseStyleProfile(
        archetype_id="photolitho_pocket",
        staff_line_width=0.145,
        stem_to_staff_ratio=1.55,
        bar_to_stem_ratio=1.80,
        spacing_regime_weights=(0.55, 0.35, 0.10),
        spacing_linear=0.21,
        spacing_non_linear=0.48,
        spacing_staff=8.5,
        spacing_system=7.5,
        spacing_brace_group=9.0,
        spacing_bracket_group=9.0,
        crowded_prob=0.42,
        slur_curve_factor=1.18,
        slur_midpoint_thickness=0.52,
        slur_endpoint_thickness=0.10,
        slur_symmetry=0.24,
        slur_profile="breitkopf_dome",
        hairpin_size=2.15,
        hairpin_thickness=0.18,
        tuplet_bracket_thickness=0.18,
        ledger_line_extension=0.48,
        ledger_line_thickness=0.28,
        dynam_dist=0.95,
        harm_dist=1.00,
        lyric_size=3.95,
        grace_factor=0.60,
        beam_max_slope=13.0,
        page_margin_mean=46.0,
        smufl_fonts=("Leipzig", "Gootville", "Leland"),
        svg_perturb_modes=("photolitho_pocket_reduce", "breitkopf_mosaic_type", "letterpress_punch"),
        text_style="classic_serif",
        beam_french_prob=0.20,
        flat_beam_prob=0.08,
        dynam_single_glyphs_prob=0.35,
        tuplet_angled_prob=0.48,
        tuplet_num_head_prob=0.32,
        staccato_center_prob=0.38,
        use_brace_glyph_prob=0.50,
        justify_vertically_prob=0.55,
    ),
}


@dataclass(frozen=True)
class StyleManifoldSample:
    """One sampled page-level style manifold (G1 + E1 + G2 + G3)."""

    manifold_mode: str  # "archetype" | "interp" | "uncoupled"
    archetype_id: str  # e.g. "henle" | "henle_x_durand" | "uncoupled"
    interp_alpha: float  # 1.0 for archetype, Beta(2,2) for interp, 0.0 for uncoupled
    jitter_frac: float  # 0.15..0.25 for archetype, ~0.08 for interp, 0.0 for uncoupled
    # E1 decoupled stroke-hierarchy triad
    staff_line_width: float
    stem_width: float
    bar_line_width: float
    stem_to_staff_ratio: float
    bar_to_stem_ratio: float
    # G2 spatial rhythm / spacing regime
    spacing_regime: str  # "cramped" | "normal" | "stretched"
    spacing_linear: float
    spacing_non_linear: float
    spacing_staff: int
    spacing_system: int
    spacing_brace_group: int
    spacing_bracket_group: int
    # G3 crowded-skyline flag
    crowded_touching: bool
    # Correlated engraving traits
    smufl_font: str
    svg_perturb_mode: str
    text_style: str
    slur_profile: str
    slur_curve_factor: float
    slur_midpoint_thickness: float
    slur_endpoint_thickness: float
    slur_symmetry: float
    hairpin_size: float
    hairpin_thickness: float
    tuplet_bracket_thickness: float
    ledger_line_extension: float
    ledger_line_thickness: float
    dynam_dist: float
    harm_dist: float
    lyric_size: float
    grace_factor: float
    beam_max_slope: int
    page_margin_mean: int
    # Boolean style flags
    beam_french_style: bool
    flat_beam: bool
    dynam_single_glyphs: bool
    tuplet_angled_on_beams: bool
    tuplet_num_head: bool
    staccato_center: bool
    use_brace_glyph: bool
    justify_vertically: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _jitter(rng: random.Random, val: float, frac: float, key: str) -> float:
    lo, hi = TRAIT_BOUNDS[key]
    if frac <= 0.0:
        return _clamp(val, lo, hi)
    mult = rng.uniform(1.0 - frac, 1.0 + frac)
    return _clamp(val * mult, lo, hi)


def _resolve_e1_stroke_triad(
    staff_raw: float,
    stem_ratio_raw: float,
    bar_ratio_raw: float,
) -> Tuple[float, float, float, float, float]:
    """Enforce E1 stroke-hierarchy triad & Verovio runtime bounds simultaneously.

    Guarantees after rounding to 3 decimals:
      - ``staff_line_width in [0.10, 0.30]``
      - ``stem_width in [0.10, 0.50]``
      - ``bar_line_width in [0.10, 0.80]``
      - ``stem_width / staff_line_width in [0.75, 1.85]``
      - ``bar_line_width / stem_width in [1.10, 2.40]``
    """
    staff = round(_clamp(staff_raw, E1_STAFF_LINE_RANGE[0], E1_STAFF_LINE_RANGE[1]), 3)
    # Keep tiny 0.008 interior safety margin so 3-decimal rounding never crosses [0.75, 1.85]
    sr = _clamp(stem_ratio_raw, E1_STEM_TO_STAFF_RANGE[0] + 0.008, E1_STEM_TO_STAFF_RANGE[1] - 0.008)
    stem_lo = max(_VRV_STEM_BOUNDS[0], staff * (E1_STEM_TO_STAFF_RANGE[0] + 0.005))
    stem_hi = min(_VRV_STEM_BOUNDS[1], staff * (E1_STEM_TO_STAFF_RANGE[1] - 0.005))
    stem = round(_clamp(staff * sr, stem_lo, stem_hi), 3)

    # Cap bar_to_stem_ratio so bar_line_width stays <= 0.795 while remaining >= 1.10
    max_bar_ratio_allowed = min(E1_BAR_TO_STEM_RANGE[1] - 0.008, (_VRV_BAR_BOUNDS[1] - 0.005) / max(stem, 0.10))
    br = _clamp(bar_ratio_raw, E1_BAR_TO_STEM_RANGE[0] + 0.008, max(E1_BAR_TO_STEM_RANGE[0] + 0.01, max_bar_ratio_allowed))
    bar_lo = max(_VRV_BAR_BOUNDS[0], stem * (E1_BAR_TO_STEM_RANGE[0] + 0.005))
    bar_hi = min(_VRV_BAR_BOUNDS[1], stem * (E1_BAR_TO_STEM_RANGE[1] - 0.005))
    bar = round(_clamp(stem * br, bar_lo, bar_hi), 3)

    real_sr = round(stem / staff, 4)
    real_br = round(bar / stem, 4)
    return staff, stem, bar, real_sr, real_br


def _apply_spacing_regime(
    rng: random.Random,
    regime: str,
    s_lin: float,
    s_nonlin: float,
    s_staff: float,
    s_sys: float,
    s_brace: float,
    s_bracket: float,
    crowded: bool,
) -> Tuple[float, float, int, int, int, int]:
    """Shape spacing parameters to match the G2 spacing regime and G3 crowding flag."""
    if regime == "cramped":
        s_lin = _clamp(min(s_lin, rng.uniform(0.16, 0.24)), 0.16, 0.26)
        s_nonlin = _clamp(min(s_nonlin, rng.uniform(0.38, 0.52)), 0.38, 0.55)
        s_staff = _clamp(min(s_staff, rng.uniform(6.0, 11.0)), 5.0, 12.0)
        s_sys = _clamp(min(s_sys, rng.uniform(4.0, 10.0)), 3.0, 11.0)
    elif regime == "stretched":
        s_lin = _clamp(max(s_lin, rng.uniform(0.30, 0.42)), 0.28, 0.44)
        s_nonlin = _clamp(max(s_nonlin, rng.uniform(0.64, 0.80)), 0.62, 0.82)
        s_staff = _clamp(max(s_staff, rng.uniform(14.0, 21.0)), 13.0, 22.0)
        s_sys = _clamp(max(s_sys, rng.uniform(13.0, 22.0)), 12.0, 24.0)

    if crowded:
        s_staff = _clamp(min(s_staff, rng.uniform(5.0, 9.0)), 4.0, 9.0)
        s_sys = _clamp(min(s_sys, rng.uniform(3.0, 7.0)), 2.0, 8.0)
        s_brace = _clamp(min(s_brace, rng.uniform(6.0, 10.0)), 5.0, 10.0)
        s_bracket = _clamp(min(s_bracket, rng.uniform(6.0, 10.0)), 5.0, 10.0)

    return (
        round(s_lin, 3),
        round(s_nonlin, 3),
        int(round(s_staff)),
        int(round(s_sys)),
        int(round(s_brace)),
        int(round(s_bracket)),
    )


def sample_style_manifold(
    rng: random.Random,
    forced_mode: str | None = None,
    forced_archetype: str | None = None,
) -> StyleManifoldSample:
    """Sample a page-level G1 style manifold + E1 stroke triad + G2/G3 regimes.

    Args:
        rng: Deterministic ``random.Random`` instance.
        forced_mode: Optional override in ``("archetype", "interp", "uncoupled")``.
        forced_archetype: Optional override archetype ID (used when mode is ``"archetype"``).
    """
    if forced_mode is not None:
        if forced_mode not in MANIFOLD_MODES:
            raise ValueError(f"Unknown manifold_mode={forced_mode!r}; expected one of {MANIFOLD_MODES}")
        mode = forced_mode
    else:
        mode = rng.choices(MANIFOLD_MODES, weights=MANIFOLD_MODE_WEIGHTS, k=1)[0]

    if mode == "archetype":
        arch_id = forced_archetype if forced_archetype in HOUSE_STYLE_ARCHETYPES else rng.choice(ARCHETYPE_IDS)
        prof = HOUSE_STYLE_ARCHETYPES[arch_id]
        # Continuous +-15-25% jitter around archetype centroid
        jfrac = rng.uniform(0.15, 0.25)

        staff_raw = _jitter(rng, prof.staff_line_width, jfrac, "staff_line_width")
        stem_r_raw = _jitter(rng, prof.stem_to_staff_ratio, jfrac, "stem_to_staff_ratio")
        bar_r_raw = _jitter(rng, prof.bar_to_stem_ratio, jfrac, "bar_to_stem_ratio")

        spacing_regime = rng.choices(SPACING_REGIMES, weights=prof.spacing_regime_weights, k=1)[0]
        crowded = rng.random() < prof.crowded_prob

        s_lin = _jitter(rng, prof.spacing_linear, jfrac, "spacing_linear")
        s_nonlin = _jitter(rng, prof.spacing_non_linear, jfrac, "spacing_non_linear")
        s_staff = _jitter(rng, prof.spacing_staff, jfrac, "spacing_staff")
        s_sys = _jitter(rng, prof.spacing_system, jfrac, "spacing_system")
        s_brace = _jitter(rng, prof.spacing_brace_group, jfrac, "spacing_brace_group")
        s_bracket = _jitter(rng, prof.spacing_bracket_group, jfrac, "spacing_bracket_group")

        smufl_font = rng.choice(prof.smufl_fonts)
        svg_mode = rng.choice(prof.svg_perturb_modes)
        text_style = prof.text_style
        slur_profile = prof.slur_profile

        slur_curve = _jitter(rng, prof.slur_curve_factor, jfrac, "slur_curve_factor")
        slur_mid = _jitter(rng, prof.slur_midpoint_thickness, jfrac, "slur_midpoint_thickness")
        slur_end = _jitter(rng, prof.slur_endpoint_thickness, jfrac, "slur_endpoint_thickness")
        slur_sym = _jitter(rng, prof.slur_symmetry, jfrac, "slur_symmetry")
        hp_size = _jitter(rng, prof.hairpin_size, jfrac, "hairpin_size")
        hp_thick = _jitter(rng, prof.hairpin_thickness, jfrac, "hairpin_thickness")
        tup_thick = _jitter(rng, prof.tuplet_bracket_thickness, jfrac, "tuplet_bracket_thickness")
        ldg_ext = _jitter(rng, prof.ledger_line_extension, jfrac, "ledger_line_extension")
        ldg_thick = _jitter(rng, prof.ledger_line_thickness, jfrac, "ledger_line_thickness")
        dyn_dist = _jitter(rng, prof.dynam_dist, jfrac, "dynam_dist")
        hrm_dist = _jitter(rng, prof.harm_dist, jfrac, "harm_dist")
        lyr_sz = _jitter(rng, prof.lyric_size, jfrac, "lyric_size")
        grc_fac = _jitter(rng, prof.grace_factor, jfrac, "grace_factor")
        bm_slope = _jitter(rng, prof.beam_max_slope, jfrac, "beam_max_slope")
        pg_margin = _jitter(rng, prof.page_margin_mean, jfrac, "page_margin_mean")

        beam_french = rng.random() < prof.beam_french_prob
        flat_beam = rng.random() < prof.flat_beam_prob
        dyn_single = rng.random() < prof.dynam_single_glyphs_prob
        tup_angled = rng.random() < prof.tuplet_angled_prob
        tup_head = rng.random() < prof.tuplet_num_head_prob
        stacc_ctr = rng.random() < prof.staccato_center_prob
        brace_glyph = rng.random() < prof.use_brace_glyph_prob
        just_vert = rng.random() < prof.justify_vertically_prob

        interp_alpha = 1.0
        archetype_id_out = arch_id

    elif mode == "interp":
        h1_id, h2_id = rng.sample(ARCHETYPE_IDS, 2)
        p1 = HOUSE_STYLE_ARCHETYPES[h1_id]
        p2 = HOUSE_STYLE_ARCHETYPES[h2_id]
        alpha = rng.betavariate(2.0, 2.0)
        jfrac = rng.uniform(0.05, 0.12)

        def _mix(a: float, b: float, key: str) -> float:
            return _jitter(rng, alpha * a + (1.0 - alpha) * b, jfrac, key)

        def _mix_prob(a: float, b: float) -> bool:
            return rng.random() < (alpha * a + (1.0 - alpha) * b)

        staff_raw = _mix(p1.staff_line_width, p2.staff_line_width, "staff_line_width")
        stem_r_raw = _mix(p1.stem_to_staff_ratio, p2.stem_to_staff_ratio, "stem_to_staff_ratio")
        bar_r_raw = _mix(p1.bar_to_stem_ratio, p2.bar_to_stem_ratio, "bar_to_stem_ratio")

        sw = tuple(
            alpha * w1 + (1.0 - alpha) * w2
            for w1, w2 in zip(p1.spacing_regime_weights, p2.spacing_regime_weights)
        )
        spacing_regime = rng.choices(SPACING_REGIMES, weights=sw, k=1)[0]
        crowded = _mix_prob(p1.crowded_prob, p2.crowded_prob)

        s_lin = _mix(p1.spacing_linear, p2.spacing_linear, "spacing_linear")
        s_nonlin = _mix(p1.spacing_non_linear, p2.spacing_non_linear, "spacing_non_linear")
        s_staff = _mix(p1.spacing_staff, p2.spacing_staff, "spacing_staff")
        s_sys = _mix(p1.spacing_system, p2.spacing_system, "spacing_system")
        s_brace = _mix(p1.spacing_brace_group, p2.spacing_brace_group, "spacing_brace_group")
        s_bracket = _mix(p1.spacing_bracket_group, p2.spacing_bracket_group, "spacing_bracket_group")

        smufl_font = rng.choice(p1.smufl_fonts if rng.random() < alpha else p2.smufl_fonts)
        svg_mode = rng.choice(p1.svg_perturb_modes if rng.random() < alpha else p2.svg_perturb_modes)
        text_style = p1.text_style if rng.random() < alpha else p2.text_style
        slur_profile = p1.slur_profile if rng.random() < alpha else p2.slur_profile

        slur_curve = _mix(p1.slur_curve_factor, p2.slur_curve_factor, "slur_curve_factor")
        slur_mid = _mix(p1.slur_midpoint_thickness, p2.slur_midpoint_thickness, "slur_midpoint_thickness")
        slur_end = _mix(p1.slur_endpoint_thickness, p2.slur_endpoint_thickness, "slur_endpoint_thickness")
        slur_sym = _mix(p1.slur_symmetry, p2.slur_symmetry, "slur_symmetry")
        hp_size = _mix(p1.hairpin_size, p2.hairpin_size, "hairpin_size")
        hp_thick = _mix(p1.hairpin_thickness, p2.hairpin_thickness, "hairpin_thickness")
        tup_thick = _mix(p1.tuplet_bracket_thickness, p2.tuplet_bracket_thickness, "tuplet_bracket_thickness")
        ldg_ext = _mix(p1.ledger_line_extension, p2.ledger_line_extension, "ledger_line_extension")
        ldg_thick = _mix(p1.ledger_line_thickness, p2.ledger_line_thickness, "ledger_line_thickness")
        dyn_dist = _mix(p1.dynam_dist, p2.dynam_dist, "dynam_dist")
        hrm_dist = _mix(p1.harm_dist, p2.harm_dist, "harm_dist")
        lyr_sz = _mix(p1.lyric_size, p2.lyric_size, "lyric_size")
        grc_fac = _mix(p1.grace_factor, p2.grace_factor, "grace_factor")
        bm_slope = _mix(p1.beam_max_slope, p2.beam_max_slope, "beam_max_slope")
        pg_margin = _mix(p1.page_margin_mean, p2.page_margin_mean, "page_margin_mean")

        beam_french = _mix_prob(p1.beam_french_prob, p2.beam_french_prob)
        flat_beam = _mix_prob(p1.flat_beam_prob, p2.flat_beam_prob)
        dyn_single = _mix_prob(p1.dynam_single_glyphs_prob, p2.dynam_single_glyphs_prob)
        tup_angled = _mix_prob(p1.tuplet_angled_prob, p2.tuplet_angled_prob)
        tup_head = _mix_prob(p1.tuplet_num_head_prob, p2.tuplet_num_head_prob)
        stacc_ctr = _mix_prob(p1.staccato_center_prob, p2.staccato_center_prob)
        brace_glyph = _mix_prob(p1.use_brace_glyph_prob, p2.use_brace_glyph_prob)
        just_vert = _mix_prob(p1.justify_vertically_prob, p2.justify_vertically_prob)

        interp_alpha = round(alpha, 4)
        archetype_id_out = f"{h1_id}_x_{h2_id}"

    else:
        # Adversarial uncoupled trait sampling (10%): every axis sampled independently
        def _u(key: str) -> float:
            lo, hi = TRAIT_BOUNDS[key]
            return rng.uniform(lo, hi)

        staff_raw = _u("staff_line_width")
        stem_r_raw = _u("stem_to_staff_ratio")
        bar_r_raw = _u("bar_to_stem_ratio")

        spacing_regime = rng.choices(SPACING_REGIMES, weights=(0.30, 0.45, 0.25), k=1)[0]
        crowded = rng.random() < 0.25

        s_lin = _u("spacing_linear")
        s_nonlin = _u("spacing_non_linear")
        s_staff = _u("spacing_staff")
        s_sys = _u("spacing_system")
        s_brace = _u("spacing_brace_group")
        s_bracket = _u("spacing_bracket_group")

        smufl_font = rng.choice(_ALL_SMUFL_FONTS)
        svg_mode = rng.choice(_ALL_SVG_PERTURB_MODES)
        text_style = rng.choice(_ALL_TEXT_STYLES)
        slur_profile = rng.choice(_ALL_SLUR_PROFILES)

        slur_curve = _u("slur_curve_factor")
        slur_mid = _u("slur_midpoint_thickness")
        slur_end = _u("slur_endpoint_thickness")
        slur_sym = _u("slur_symmetry")
        hp_size = _u("hairpin_size")
        hp_thick = _u("hairpin_thickness")
        tup_thick = _u("tuplet_bracket_thickness")
        ldg_ext = _u("ledger_line_extension")
        ldg_thick = _u("ledger_line_thickness")
        dyn_dist = _u("dynam_dist")
        hrm_dist = _u("harm_dist")
        lyr_sz = _u("lyric_size")
        grc_fac = _u("grace_factor")
        bm_slope = _u("beam_max_slope")
        pg_margin = _u("page_margin_mean")

        beam_french = rng.random() < 0.20
        flat_beam = rng.random() < 0.12
        dyn_single = rng.random() < 0.35
        tup_angled = rng.random() < 0.45
        tup_head = rng.random() < 0.30
        stacc_ctr = rng.random() < 0.40
        brace_glyph = rng.random() < 0.45
        just_vert = rng.random() < 0.50

        jfrac = 0.0
        interp_alpha = 0.0
        archetype_id_out = "uncoupled"

    staff_w, stem_w, bar_w, real_sr, real_br = _resolve_e1_stroke_triad(
        staff_raw, stem_r_raw, bar_r_raw
    )
    s_lin_o, s_nonlin_o, s_staff_o, s_sys_o, s_brace_o, s_bracket_o = _apply_spacing_regime(
        rng,
        spacing_regime,
        s_lin,
        s_nonlin,
        s_staff,
        s_sys,
        s_brace,
        s_bracket,
        crowded,
    )

    if crowded:
        dyn_dist = _clamp(min(dyn_dist, rng.uniform(0.55, 0.95)), 0.50, 0.95)
        hrm_dist = _clamp(min(hrm_dist, rng.uniform(0.55, 0.95)), 0.50, 0.95)

    return StyleManifoldSample(
        manifold_mode=mode,
        archetype_id=archetype_id_out,
        interp_alpha=interp_alpha,
        jitter_frac=round(jfrac, 4),
        staff_line_width=staff_w,
        stem_width=stem_w,
        bar_line_width=bar_w,
        stem_to_staff_ratio=real_sr,
        bar_to_stem_ratio=real_br,
        spacing_regime=spacing_regime,
        spacing_linear=s_lin_o,
        spacing_non_linear=s_nonlin_o,
        spacing_staff=s_staff_o,
        spacing_system=s_sys_o,
        spacing_brace_group=s_brace_o,
        spacing_bracket_group=s_bracket_o,
        crowded_touching=crowded,
        smufl_font=smufl_font,
        svg_perturb_mode=svg_mode,
        text_style=text_style,
        slur_profile=slur_profile,
        slur_curve_factor=round(slur_curve, 2),
        slur_midpoint_thickness=round(slur_mid, 2),
        slur_endpoint_thickness=round(slur_end, 2),
        slur_symmetry=round(slur_sym, 2),
        hairpin_size=round(hp_size, 2),
        hairpin_thickness=round(hp_thick, 2),
        tuplet_bracket_thickness=round(tup_thick, 2),
        ledger_line_extension=round(ldg_ext, 2),
        ledger_line_thickness=round(ldg_thick, 2),
        dynam_dist=round(dyn_dist, 2),
        harm_dist=round(hrm_dist, 2),
        lyric_size=round(lyr_sz, 2),
        grace_factor=round(grc_fac, 2),
        beam_max_slope=0 if flat_beam else int(round(_clamp(bm_slope, 4.0, 20.0))),
        page_margin_mean=int(round(_clamp(pg_margin, 40.0, 90.0))),
        beam_french_style=beam_french,
        flat_beam=flat_beam,
        dynam_single_glyphs=dyn_single,
        tuplet_angled_on_beams=tup_angled,
        tuplet_num_head=tup_head,
        staccato_center=stacc_ctr,
        use_brace_glyph=brace_glyph,
        justify_vertically=just_vert,
    )

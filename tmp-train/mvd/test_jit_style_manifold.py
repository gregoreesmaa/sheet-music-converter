#!/usr/bin/env python3
"""Unit tests for jit_style_manifold.py (G1 70/20/10 manifolds + E1 stroke triads + G2/G3)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import sys

import pytest

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import jit_style_manifold as jsm  # noqa: E402

EXPECTED_ARCHETYPES = (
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


def test_nine_house_style_archetypes_registered() -> None:
    assert len(jsm.ARCHETYPE_IDS) == 9
    assert tuple(jsm.ARCHETYPE_IDS) == EXPECTED_ARCHETYPES
    assert set(jsm.HOUSE_STYLE_ARCHETYPES.keys()) == set(EXPECTED_ARCHETYPES)


def test_g1_70_20_10_proportions_max_single_and_e1_triad_over_500_seeds() -> None:
    n = 500
    mode_counts: Counter[str] = Counter()
    arch_counts: Counter[str] = Counter()
    spacing_counts: Counter[str] = Counter()
    crowded_hits = 0
    dyn_single_hits = 0
    hairpin_sizes: list[float] = []

    for seed in range(1, n + 1):
        s = jsm.sample_style_manifold(random.Random(seed))
        mode_counts[s.manifold_mode] += 1
        spacing_counts[s.spacing_regime] += 1
        if s.crowded_touching:
            crowded_hits += 1
        if s.dynam_single_glyphs:
            dyn_single_hits += 1
        hairpin_sizes.append(s.hairpin_size)

        # Mode-specific invariants
        if s.manifold_mode == "archetype":
            assert s.archetype_id in jsm.HOUSE_STYLE_ARCHETYPES
            assert 0.15 <= s.jitter_frac <= 0.25
            assert s.interp_alpha == 1.0
            arch_counts[s.archetype_id] += 1
        elif s.manifold_mode == "interp":
            assert "_x_" in s.archetype_id
            h1, h2 = s.archetype_id.split("_x_", 1)
            assert h1 in jsm.HOUSE_STYLE_ARCHETYPES
            assert h2 in jsm.HOUSE_STYLE_ARCHETYPES
            assert h1 != h2
            assert 0.0 < s.interp_alpha < 1.0
        else:
            assert s.manifold_mode == "uncoupled"
            assert s.archetype_id == "uncoupled"
            assert s.interp_alpha == 0.0

        # E1 decoupled stroke-hierarchy triad & Verovio hard bounds
        assert 0.10 <= s.staff_line_width <= 0.30
        assert 0.10 <= s.stem_width <= 0.50
        assert 0.10 <= s.bar_line_width <= 0.80
        real_sr = s.stem_width / s.staff_line_width
        real_br = s.bar_line_width / s.stem_width
        assert 0.75 <= real_sr <= 1.85, f"seed={seed}: stem/staff={real_sr:.4f} out of [0.75, 1.85]"
        assert 1.10 <= real_br <= 2.40, f"seed={seed}: bar/stem={real_br:.4f} out of [1.10, 2.40]"
        assert 0.75 <= s.stem_to_staff_ratio <= 1.85
        assert 1.10 <= s.bar_to_stem_ratio <= 2.40
        assert 1.60 <= s.hairpin_size <= 4.80

    # G1 70/20/10 proportion gates (VARIANCE.md v6.3: [60-80%], [12-28%], [5-15%])
    arch_frac = mode_counts["archetype"] / n
    interp_frac = mode_counts["interp"] / n
    uncoupled_frac = mode_counts["uncoupled"] / n
    assert 0.62 <= arch_frac <= 0.78, f"archetype_frac={arch_frac:.3f}"
    assert 0.13 <= interp_frac <= 0.27, f"interp_frac={interp_frac:.3f}"
    assert 0.05 <= uncoupled_frac <= 0.15, f"uncoupled_frac={uncoupled_frac:.3f}"

    # max_single <= 20% both within archetype samples and across all 500 samples
    assert len(arch_counts) == 9
    max_single_within_arch = max(arch_counts.values()) / sum(arch_counts.values())
    max_single_overall = max(arch_counts.values()) / n
    assert max_single_within_arch <= 0.20, f"max_single_within_arch={max_single_within_arch:.3f}"
    assert max_single_overall <= 0.20, f"max_single_overall={max_single_overall:.3f}"

    # G2 spacing regimes & G3 crowded_touching (20-30%) & dynamSingleGlyphs (~35%)
    assert spacing_counts["cramped"] / n >= 0.18
    assert spacing_counts["stretched"] / n >= 0.14
    crowded_frac = crowded_hits / n
    assert 0.19 <= crowded_frac <= 0.32, f"crowded_frac={crowded_frac:.3f}"
    dyn_frac = dyn_single_hits / n
    assert 0.28 <= dyn_frac <= 0.42, f"dynam_single_glyphs_frac={dyn_frac:.3f}"

    # Hairpin size spans widened 1.6-4.8 range
    assert min(hairpin_sizes) <= 1.90
    assert max(hairpin_sizes) >= 4.40


def test_style_manifold_determinism_and_forced_overrides() -> None:
    s1 = jsm.sample_style_manifold(random.Random(20261215))
    s2 = jsm.sample_style_manifold(random.Random(20261215))
    assert s1 == s2
    assert s1.to_dict() == s2.to_dict()

    for arch in EXPECTED_ARCHETYPES:
        sa = jsm.sample_style_manifold(random.Random(42), forced_mode="archetype", forced_archetype=arch)
        assert sa.manifold_mode == "archetype"
        assert sa.archetype_id == arch

    si = jsm.sample_style_manifold(random.Random(42), forced_mode="interp")
    assert si.manifold_mode == "interp"
    assert "_x_" in si.archetype_id

    su = jsm.sample_style_manifold(random.Random(42), forced_mode="uncoupled")
    assert su.manifold_mode == "uncoupled"
    assert su.archetype_id == "uncoupled"

    with pytest.raises(ValueError):
        jsm.sample_style_manifold(random.Random(42), forced_mode="invalid_mode")

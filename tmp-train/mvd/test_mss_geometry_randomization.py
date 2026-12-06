#!/usr/bin/env python3
"""CPU unit tests for EXP-V3-08 .mss engraving-geometry randomization in build_full_rerender_v1.py."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import build_full_rerender_v1 as bfr  # noqa: E402


EXPECTED_13_KEYS = (
    "staffLineWidth",
    "stemWidth",
    "barWidth",
    "ledgerLineWidth",
    "ledgerLineLength",
    "beamWidth",
    "beamDistance",
    "beamMaxSlope",
    "slurMidWidth",
    "slurEndWidth",
    "measureSpacing",
    "minMeasureWidth",
    "bracketWidth",
)


def test_sample_engraving_geometry_deterministic_distinct_and_bounded():
    g1 = bfr.sample_engraving_geometry(42, "chopin_op28_no4")
    g1_again = bfr.sample_engraving_geometry(42, "chopin_op28_no4")
    g2 = bfr.sample_engraving_geometry(43, "chopin_op28_no4")
    g3 = bfr.sample_engraving_geometry(42, "debussy_clair")

    assert g1 == g1_again, "same (seed, stem) must be bit-identical"
    assert g1 != g2, "different seed must yield distinct geometry"
    assert g1 != g3, "different stem must yield distinct geometry"
    assert tuple(g1.keys()) == EXPECTED_13_KEYS

    for g in (g1, g2, g3):
        for k, (lo, hi, _) in bfr.ENGRAVING_GEOMETRY_RANGES.items():
            assert lo <= g[k] <= hi, f"{k}={g[k]} outside [{lo}, {hi}]"


def test_write_musescore_style_mss_opt_in_backward_compat_and_valid_xml(tmp_path: Path):
    # 1. Default randomize_geometry=False -> no geometry tags emitted, geometry_perturbed=False
    p_base = tmp_path / "base.mss"
    meta_base: dict = {}
    bfr.write_musescore_style_mss(
        p_base,
        "Bravura",
        "Edwin",
        "a4",
        spacing_profile="tight",
        randomize_geometry=False,
        geometry_out=meta_base,
    )
    txt_base = p_base.read_text(encoding="utf-8")
    root_base = ET.fromstring(txt_base)
    style_base = root_base.find("Style")
    assert style_base is not None
    assert style_base.find("staffLineWidth") is None
    assert style_base.find("bracketWidth") is None
    assert style_base.findtext("measureSpacing") == "1.05"
    assert meta_base["geometry_perturbed"] is False
    assert meta_base["engraving_geometry"] is None

    # 2. randomize_geometry=True -> all 13 valid XML tags emitted, 0 duplicate tags, bit-identical on repeat
    p_pert1 = tmp_path / "pert1.mss"
    p_pert2 = tmp_path / "pert2.mss"
    meta1: dict = {}
    meta2: dict = {}
    bfr.write_musescore_style_mss(
        p_pert1,
        "Bravura",
        "Edwin",
        "a4",
        spacing_profile="tight",
        randomize_geometry=True,
        geometry_seed=99,
        geometry_stem="mozart_k545",
        geometry_out=meta1,
    )
    bfr.write_musescore_style_mss(
        p_pert2,
        "Bravura",
        "Edwin",
        "a4",
        spacing_profile="tight",
        randomize_geometry=True,
        geometry_seed=99,
        geometry_stem="mozart_k545",
        geometry_out=meta2,
    )
    txt1 = p_pert1.read_text(encoding="utf-8")
    txt2 = p_pert2.read_text(encoding="utf-8")
    assert txt1 == txt2
    assert meta1 == meta2
    assert meta1["geometry_perturbed"] is True
    assert set(meta1["engraving_geometry"].keys()) == set(EXPECTED_13_KEYS)

    root1 = ET.fromstring(txt1)
    style1 = root1.find("Style")
    assert style1 is not None
    for key in EXPECTED_13_KEYS:
        elems = style1.findall(key)
        assert len(elems) == 1, f"expected exactly 1 <{key}> tag, found {len(elems)}"
        lo, hi, _ = bfr.ENGRAVING_GEOMETRY_RANGES[key]
        val = float(elems[0].text or "nan")
        assert lo <= val <= hi

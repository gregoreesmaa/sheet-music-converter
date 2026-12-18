"""Unit tests for VARIANCE.md v6.3 upgrades in audit_hw_variance.py.

Covers:
  (a) Legacy v4/v5 rows lacking `micro_v6` pass with 0 false positives.
  (b) Immediate per-row [P0-Manifest CI] guards on `hide_empty_staves`,
      `gt_invariance_ok`, `spatial_v6`, `context_g5`, and `phys_v7` on `real_hw_*`.
  (c) G10 normalized Shannon entropy dead-knob detector & M0-M10 empirical distributions.
  (d) Degenerate `<multirest> 1` and `hw_sim_percussion_fallback` wired to [P0] + Exit 2.
  (e) v5 10D hygiene & coverage P0 wiring to Exit 2 under `--v5-10d --strict`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as ahv


def _make_clean_row(
    idx: int,
    *,
    domain: str = "printed",
    bekerns: List[str] | None = None,
    capture: str | None = None,
    micro_v6: Dict[str, Any] | None = None,
    spatial_v6: Dict[str, Any] | None = None,
    context_g5: Dict[str, Any] | None = None,
    phys_v7: Dict[str, Any] | None = None,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    cap = capture if capture is not None else ("photo" if (idx % 5) < 3 else "clean")
    ext = "_photo.jpg" if cap == "photo" else ".png"
    row: Dict[str, Any] = {
        "image": f"D:/tmp/v6_test/p_{idx:05d}{ext}",
        "bekerns": (
            bekerns
            if bekerns is not None
            else ["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 bar"]
        ),
        "layer_mask": 15,
        "domain": domain,
        "license": "CC0 1.0",
        "source_id": f"src_{idx:05d}",
        "work_id": f"work_{idx:05d}",
        "composer": f"Composer_{idx:05d}",
        "xml_ref": {"sha256": f"{idx:064x}", "xml_entry": f"w{idx}.xml", "page": [1, 1], "measures": [[1, 4]]},
        "generator": "jit_verovio@1.0" if domain == "printed" else "hw-score-sim@1.0",
        "capture": cap,
        "era": "19c",
        "style": "classical",
        "purpose": "solo_piano",
        "tier": "T1_solo",
        "orientation": "portrait",
        "width": 1600,
        "height": 2200,
    }
    if micro_v6 is not None:
        row["micro_v6"] = micro_v6
    if spatial_v6 is not None:
        row["spatial_v6"] = spatial_v6
    if context_g5 is not None:
        row["context_g5"] = context_g5
    if phys_v7 is not None:
        row["phys_v7"] = phys_v7
    if extra:
        row.update(extra)
    return row


def test_legacy_rows_without_micro_v6_pass_zero_false_positives(tmp_path: Path) -> None:
    """(a) Legacy v4/v5 rows lacking `micro_v6` must skip cleanly with 0 false positives."""
    rows = [_make_clean_row(i) for i in range(10)]

    v6_only = ahv.audit_micro_v6(rows, mode="strict", min_entropy_rows=5)
    assert v6_only["p0_pass"] is True
    assert v6_only["p0_violations"] == []
    assert v6_only["dead_knobs"] == []
    assert v6_only["n_micro_v6"] == 0
    assert v6_only["n_legacy_skipped"] == 10

    rep = ahv.audit_rows(
        rows,
        v6_micro_mode="strict",
        knob_entropy=True,
        knob_entropy_min_rows=5,
        check_pixels=False,
        min_distribution_rows=100,
    )
    assert rep["p0_pass"] is True
    assert rep["micro_v6_audit"]["p0_pass"] is True
    assert rep["micro_v6_audit"]["n_legacy_skipped"] == 10

    mpath = tmp_path / "legacy.jsonl"
    mpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rc = ahv.main([
        str(mpath),
        "--strict",
        "--v6-micro", "strict",
        "--knob-entropy",
        "--knob-entropy-min-rows", "5",
        "--min-distribution-rows", "100",
        "--no-check-pixels",
    ])
    assert rc == 0


def test_per_row_p0_fires_on_hide_empty_staves_gt_invariance_and_g2_g3_g5_g7(tmp_path: Path) -> None:
    """(b) Immediate per-row [P0-Manifest CI] triggers for all v6.3 invariant violations."""
    rows = [
        _make_clean_row(
            1,
            micro_v6={
                "schema": "micro_v6",
                "renderer": "jit_verovio",
                "hide_empty_staves": True,
                "gt_invariance_ok": True,
                "m0_bracket": "curved_arc",
            },
        ),
        _make_clean_row(
            2,
            micro_v6={
                "schema": "micro_v6",
                "renderer": "jit_lilypond",
                "hide_empty_staves": False,
                "gt_invariance_ok": False,
                "m0_bracket": "square",
            },
        ),
        _make_clean_row(
            3,
            micro_v6={"schema": "micro_v6", "renderer": "jit_verovio", "gt_invariance_ok": True},
            spatial_v6={"min_onset_gap_sp": 0.72, "onset_inversions": 2, "max_core_occlusion_frac": 0.42},
        ),
        _make_clean_row(
            4,
            micro_v6={"schema": "micro_v6", "renderer": "jit_musescore", "gt_invariance_ok": True},
            context_g5={"non_gt_text_leak": True, "erased_noteheads": True},
        ),
        _make_clean_row(
            5,
            domain="real_hw_gold",
            phys_v7={"double_transfer": True, "polarity": 1, "phi_clean_anchor": False},
        ),
        # Printed row with double_transfer=True must NOT trigger the real_hw_*-only guard
        _make_clean_row(
            6,
            domain="printed",
            phys_v7={"double_transfer": True, "polarity": 1, "phi_clean_anchor": False},
        ),
    ]

    rep = ahv.audit_rows(
        rows,
        v6_micro_mode="warn",
        check_pixels=False,
        min_distribution_rows=100,
    )
    p0_codes = {b["code"] for b in rep["p0_blockers"]}
    assert "micro_v6_hide_empty_staves" in p0_codes
    assert "micro_v6_gt_invariance_failed" in p0_codes
    assert "micro_v6_spatial_min_onset_gap" in p0_codes
    assert "micro_v6_spatial_onset_inversions" in p0_codes
    assert "micro_v6_spatial_core_occlusion" in p0_codes
    assert "micro_v6_context_non_gt_text_leak" in p0_codes
    assert "micro_v6_context_erased_noteheads" in p0_codes
    assert "micro_v6_phys_real_hw_double_transfer" in p0_codes

    # Verify real_hw_*-only double_transfer counted exactly 1 row (row 5, not row 6)
    v6_viol_map = {v["code"]: v for v in rep["micro_v6_audit"]["p0_violations"]}
    assert v6_viol_map["micro_v6_phys_real_hw_double_transfer"]["count"] == 1
    assert rep["p0_pass"] is False

    # CLI with --strict (default --v6-micro elevates to strict) exits 2
    mpath = tmp_path / "v6_bad.jsonl"
    mpath.write_text("\n".join(json.dumps(r) for r in rows[:2]) + "\n", encoding="utf-8")
    rc = ahv.main([str(mpath), "--strict", "--min-distribution-rows", "100", "--no-check-pixels"])
    assert rc == 2


def test_dead_knob_entropy_detector_and_m0_m10_distributions(tmp_path: Path) -> None:
    """(c) G10 entropy detector flags frozen/low-entropy knobs, passes diverse knobs, & reports M0-M10."""
    m0_brackets = ("bare", "square", "curved_arc", "unbroken")
    m1_slopes = ("gould", "steep", "shallow", "flat")
    m10_mnums = ("none", "sys_start", "every_5", "every_bar")
    rows = []
    for i in range(40):
        rows.append(
            _make_clean_row(
                i,
                micro_v6={
                    "schema": "micro_v6",
                    "renderer": "jit_verovio" if i % 2 == 0 else "jit_lilypond",
                    "manifold_mode": "archetype" if i % 3 else "interp",
                    "hide_empty_staves": False,
                    "gt_invariance_ok": True,
                    # Diverse knobs (H_norm == 1.0)
                    "m0_bracket": m0_brackets[i % len(m0_brackets)],
                    "m1_beam_slope": m1_slopes[i % len(m1_slopes)],
                    "m10_mnum": m10_mnums[i % len(m10_mnums)],
                    # Frozen 1-value dead knob (H_norm == 0.0)
                    "m2_slur_curve": "breitkopf_dome",
                    # Low-entropy collapsed knob (39/40 vs 1/40 -> H_norm ~ 0.168 < 0.25)
                    "m5_dbl_sharp": "smufl" if i > 0 else "plain_x",
                },
            )
        )

    # Below threshold (default 5000): entropy gate inactive, no dead-knob P0
    v6_below = ahv.audit_micro_v6(rows, mode="strict", min_entropy_rows=5000)
    assert v6_below["entropy_gate_active"] is False
    assert v6_below["dead_knobs"] == []
    assert v6_below["p0_pass"] is True
    assert v6_below["knob_entropy"]["m0_bracket"]["h_norm"] == 1.0
    assert v6_below["knob_entropy"]["m2_slur_curve"]["h_norm"] == 0.0

    # At/above threshold (min_entropy_rows=20): frozen + low-entropy knobs flagged; diverse knobs pass
    rep = ahv.audit_rows(
        rows,
        v6_micro_mode="strict",
        knob_entropy=True,
        knob_entropy_min_rows=20,
        check_pixels=False,
        min_distribution_rows=100,
    )
    mv6 = rep["micro_v6_audit"]
    assert mv6["entropy_gate_active"] is True
    assert mv6["p0_pass"] is False
    dead_map = {d["knob"]: d for d in mv6["dead_knobs"]}
    assert "m2_slur_curve" in dead_map
    assert dead_map["m2_slur_curve"]["reason"] == "frozen_single_value"
    assert dead_map["m2_slur_curve"]["h_norm"] == 0.0
    assert "m5_dbl_sharp" in dead_map
    assert dead_map["m5_dbl_sharp"]["reason"] == "low_entropy"
    assert dead_map["m5_dbl_sharp"]["h_norm"] < 0.25
    assert "m0_bracket" not in dead_map
    assert "m1_beam_slope" not in dead_map
    assert "m10_mnum" not in dead_map

    # Verify M0-M10 family distributions reported under micro_v6_audit
    assert "M0" in mv6["families"] and "m0_bracket" in mv6["families"]["M0"]
    assert "M1" in mv6["families"] and "m1_beam_slope" in mv6["families"]["M1"]
    assert "M10" in mv6["families"] and "m10_mnum" in mv6["families"]["M10"]
    assert mv6["families"]["M0"]["m0_bracket"]["distribution"]["curved_arc"]["count"] == 10

    p0_codes = {b["code"] for b in rep["p0_blockers"]}
    assert "micro_v6_dead_knob_entropy" in p0_codes

    # CLI returns Exit 2 when --v6-micro strict + --knob-entropy-min-rows 20
    mpath = tmp_path / "v6_dead_knob.jsonl"
    mpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rc = ahv.main([
        str(mpath),
        "--v6-micro", "strict",
        "--knob-entropy",
        "--knob-entropy-min-rows", "20",
        "--min-distribution-rows", "100",
        "--no-check-pixels",
    ])
    assert rc == 2


def test_degenerate_multirest_eq1_and_hw_sim_percussion_fallback_trigger_p0(tmp_path: Path) -> None:
    """(d) Degenerate `<multirest> 1` and `hw_sim_percussion_fallback` trigger [P0] and Exit 2."""
    r_mr1 = _make_clean_row(
        1,
        bekerns=["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 <multirest> 1 bar"],
    )
    rep_mr1 = ahv.audit_rows([r_mr1], check_pixels=False, min_distribution_rows=100)
    p0_mr1 = {b["code"] for b in rep_mr1["p0_blockers"]}
    assert "degenerate_multirest_eq1" in p0_mr1
    assert rep_mr1["p0_pass"] is False

    mpath_mr1 = tmp_path / "mr1.jsonl"
    mpath_mr1.write_text(json.dumps(r_mr1) + "\n", encoding="utf-8")
    rc_mr1 = ahv.main([str(mpath_mr1), "--strict", "--min-distribution-rows", "100", "--no-check-pixels"])
    assert rc_mr1 == 2

    r_perc_fb = _make_clean_row(
        2,
        domain="hw_sim",
        bekerns=["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 bar"],
        extra={"title": "Snare Drum Percussion Study"},
    )
    rep_perc = ahv.audit_rows([r_perc_fb], check_pixels=False, min_distribution_rows=100)
    p0_perc = {b["code"] for b in rep_perc["p0_blockers"]}
    assert "hw_sim_percussion_fallback" in p0_perc
    assert rep_perc["p0_pass"] is False

    mpath_perc = tmp_path / "perc_fb.jsonl"
    mpath_perc.write_text(json.dumps(r_perc_fb) + "\n", encoding="utf-8")
    rc_perc = ahv.main([str(mpath_perc), "--strict", "--min-distribution-rows", "100", "--no-check-pixels"])
    assert rc_perc == 2


def test_v5_10d_hygiene_wires_to_p0_and_strict_exit_2(tmp_path: Path) -> None:
    """(e) VARIANCE.md v5 hygiene P0 violations wire into `p0_blockers` and `--strict` Exit 2."""
    r_bad_slash = _make_clean_row(
        1,
        bekerns=["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 quarter G 4 nh-slash bar"],
    )
    rep = ahv.audit_rows([r_bad_slash], v5_10d=True, check_pixels=False, min_distribution_rows=100)
    p0_codes = {b["code"] for b in rep["p0_blockers"]}
    assert "v5_nh_slash_pitched_leak" in p0_codes
    assert rep["p0_pass"] is False

    mpath = tmp_path / "v5_leak.jsonl"
    mpath.write_text(json.dumps(r_bad_slash) + "\n", encoding="utf-8")
    rc = ahv.main([
        str(mpath),
        "--v5-10d",
        "--strict",
        "--min-distribution-rows", "100",
        "--no-check-pixels",
    ])
    assert rc == 2


def test_v65_rare_token_coverage_and_sim2real_anchor_and_era_gates(tmp_path: Path) -> None:
    """(f) VARIANCE.md v6.5 rare BigBand/piano token coverage & Sim2Real >=35% anchor + 18c-21c era gates."""
    rich_bekern = (
        "<schema:full> <staff-def> clef-G-2-15ma key+0 time-4-4 "
        "<slash-start> quarter <slash-stop> "
        "pedal-start quarter C 4 pedal-stop mrep-1 nav-segno nav-coda bar "
        "<harm> @0 Cmaj7"
    )

    # 1. Passing manifest: all 6 rare token families present + 40% raw hw_sim anchor + 60% 20c_21c era
    pass_rows: List[Dict[str, Any]] = []
    for i in range(10):
        is_refined = i < 6  # 6 refined + 4 raw = 40% raw hw_sim anchor (>= 35%)
        era = "20c_21c" if i < 6 else ("19c" if i < 8 else "<=18c")  # 60% 20c_21c (in [50%, 65%])
        pass_rows.append(
            _make_clean_row(
                i,
                domain="hw_sim",
                bekerns=[rich_bekern],
                extra={
                    "era": era,
                    "sim2real_refined": is_refined,
                    "generator": "epe_ink_refiner@1.0" if is_refined else "hw-score-sim@5e21161",
                },
            )
        )

    rep_pass = ahv.audit_rows(
        pass_rows,
        check_v65=True,
        check_pixels=False,
        min_distribution_rows=100,
    )
    v65_pass = rep_pass["variance_v65_audit"]
    assert v65_pass["p0_pass"] is True
    assert v65_pass["all_rare_families_present"] is True
    assert v65_pass["missing_rare_token_families"] == []
    assert v65_pass["sim2real"]["has_sim2real_refined"] is True
    assert v65_pass["sim2real"]["raw_anchor_ratio"] == 0.4
    assert v65_pass["sim2real"]["raw_anchor_pass"] is True
    assert v65_pass["sim2real"]["era_floors_pass"] is True
    assert rep_pass["p0_pass"] is True

    m_pass = tmp_path / "v65_pass.jsonl"
    m_pass.write_text("\n".join(json.dumps(r) for r in pass_rows) + "\n", encoding="utf-8")
    rc_pass = ahv.main([str(m_pass), "--check-v65", "--min-distribution-rows", "100", "--no-check-pixels"])
    assert rc_pass == 0

    # 2. Failing rare-token coverage: missing mrep / <harm> / <slash-start> / pedal- / 15ma / Coda-Segno
    bare_rows = [_make_clean_row(i, domain="printed") for i in range(4)]
    # Non-breaking default (check_v65=False): summary reports missing families, p0_pass stays True
    rep_nonbreaking = ahv.audit_rows(bare_rows, check_v65=False, check_pixels=False, min_distribution_rows=100)
    assert rep_nonbreaking["p0_pass"] is True
    assert rep_nonbreaking["variance_v65_audit"]["p0_pass"] is False
    assert set(rep_nonbreaking["variance_v65_audit"]["missing_rare_token_families"]) == {
        "mrep",
        "harm",
        "slash",
        "pedal",
        "ottava_15ma",
        "coda_segno",
    }

    # Enforced (check_v65=True): fails P0 and CLI returns Exit 2
    rep_missing_fail = ahv.audit_rows(bare_rows, check_v65=True, check_pixels=False, min_distribution_rows=100)
    assert rep_missing_fail["p0_pass"] is False
    assert "v65_missing_rare_token_families" in {b["code"] for b in rep_missing_fail["p0_blockers"]}
    m_miss = tmp_path / "v65_missing.jsonl"
    m_miss.write_text("\n".join(json.dumps(r) for r in bare_rows) + "\n", encoding="utf-8")
    assert ahv.main([str(m_miss), "--check-v65", "--min-distribution-rows", "100", "--no-check-pixels"]) == 2

    # 3. Failing Sim2Real raw hw_sim anchor ratio (< 35%) and era floor violation
    bad_s2r_rows: List[Dict[str, Any]] = []
    for i in range(10):
        is_refined = i < 8  # 8 refined + 2 raw = 20% raw anchor (< 35% -> FAIL)
        bad_s2r_rows.append(
            _make_clean_row(
                100 + i,
                domain="hw_sim",
                bekerns=[rich_bekern],
                extra={
                    "era": "<=18c",  # 0% 20c_21c (outside [50%, 65%] -> FAIL)
                    "sim2real_refined": is_refined,
                },
            )
        )
    rep_bad_s2r = ahv.audit_rows(bad_s2r_rows, check_v65=True, check_pixels=False, min_distribution_rows=100)
    p0_codes = {b["code"] for b in rep_bad_s2r["p0_blockers"]}
    assert "v65_sim2real_raw_anchor_floor" in p0_codes
    assert "v65_sim2real_era_20c_21c_band" in p0_codes
    assert rep_bad_s2r["variance_v65_audit"]["sim2real"]["raw_anchor_pass"] is False
    assert rep_bad_s2r["variance_v65_audit"]["sim2real"]["era_floors_pass"] is False

    m_s2r = tmp_path / "v65_bad_s2r.jsonl"
    m_s2r.write_text("\n".join(json.dumps(r) for r in bad_s2r_rows) + "\n", encoding="utf-8")
    assert ahv.main([str(m_s2r), "--check-v65", "--min-distribution-rows", "100", "--no-check-pixels"]) == 2

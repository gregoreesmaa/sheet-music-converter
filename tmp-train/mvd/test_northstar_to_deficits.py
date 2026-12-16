"""Unit tests for `northstar_to_deficits.py` (G10 NorthStar-to-Deficits Planner).

Regression coverage for:
  1. `_norm_01_error(..., is_pct=True)` preventing 100x inflation of sub-1%
     `*_pct` keys in `layer3_error_taxonomy` (e.g. `polyphony_routing_pct = 0.1683`
     must normalize to `0.001683`, not `0.1683`, and must not push
     `hallucination_truncation_pct = 4.3612` out of `top_k=16`).
  2. `AXIS_ROUTING` coverage for `s_expr_text_nonempty`, `s_expr_text`, and
     `s_expr_music` so expressive/text deficits actively route weight into
     `DeficitJitController`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import deficit_jit_controller as djc
import northstar_to_deficits as n2d


def test_norm_01_error_pct_never_inflates_sub_1_percent() -> None:
    # With is_pct=True, values on [0, 100] are ALWAYS divided by 100.0
    assert math.isclose(n2d._norm_01_error(0.1683, is_pct=True), 0.001683, rel_tol=1e-9)
    assert math.isclose(n2d._norm_01_error(1.0, is_pct=True), 0.01, rel_tol=1e-9)
    assert math.isclose(n2d._norm_01_error(4.3612, is_pct=True), 0.043612, rel_tol=1e-9)
    assert math.isclose(n2d._norm_01_error(52.4478, is_pct=True), 0.524478, rel_tol=1e-9)
    assert n2d._norm_01_error(0.0, is_pct=True) == 0.0
    assert n2d._norm_01_error(150.0, is_pct=True) == 1.0
    assert n2d._norm_01_error(-5.0, is_pct=True) == 0.0

    # Default (is_pct=False) preserves [0, 1] rates (e.g. stratum_cfr) and divides >1.0 by 100
    assert math.isclose(n2d._norm_01_error(0.2), 0.2, rel_tol=1e-9)
    assert math.isclose(n2d._norm_01_error(1.0), 1.0, rel_tol=1e-9)
    assert math.isclose(n2d._norm_01_error(12.5), 0.125, rel_tol=1e-9)


def test_layer3_taxonomy_pct_no_100x_inflation_and_ranking() -> None:
    eval_payload = {
        "system_name": "test-iter34",
        "benchmark_version": "0.3.0-local-pack",
        "split": "dev-v1",
        "layer1_headline": {
            "ns_score": 59.738,
            "worst_stratum_q": 47.8309,
            "stratum_scores": {
                "CDR": 81.0326,
                "ALS": 90.4626,
                "RWP": 79.0466,
                "HWM": 47.8309,
            },
            "stratum_cfr": {
                "CDR": 0.1263,
                "ALS": 0.0233,
                "RWP": 0.1013,
                "HWM": 0.2,
            },
            "axes_macro": {
                "s_note": 0.866,
                "s_struct": 0.9076,
                "s_expr": 0.6061,
                "s_play": 0.7889,
                "s_expr_music": 0.7988,
                "s_expr_text": 0.3467,
                "s_expr_text_nonempty": 0.0621,
            },
        },
        "layer3_error_taxonomy": {
            "layout_segmentation_pct": 7.7216,
            "global_context_drift_pct": 8.1635,
            "pitch_accidental_pct": 18.9512,
            "rhythm_meter_pct": 8.1864,
            "polyphony_routing_pct": 0.1683,
            "engraving_expressive_pct": 52.4478,
            "hallucination_truncation_pct": 4.3612,
            "annotation_contamination_pct": 0.0,
        },
    }

    # With top_k=16 (default), polyphony_routing_pct (0.17%) MUST NOT be inflated
    # to 16.83% and sneak into top_k=16 (it should be excluded; #16 is axis:s_struct
    # at 0.0445, #17 is hallucination_truncation_pct at 0.0436, #18 is polyphony at 0.0017).
    out16 = n2d.build_deficits_from_northstar(eval_payload, top_k=16)
    ids16 = [d["id"] for d in out16["prioritized_deficits"]]
    assert "error_taxonomy:polyphony_routing_pct" not in ids16
    assert "axis:s_struct" in ids16

    # With top_k=17, hallucination_truncation_pct (4.36%) enters while polyphony (0.17%) stays out.
    out17 = n2d.build_deficits_from_northstar(eval_payload, top_k=17)
    ids17 = [d["id"] for d in out17["prioritized_deficits"]]
    assert "error_taxonomy:hallucination_truncation_pct" in ids17
    assert "error_taxonomy:polyphony_routing_pct" not in ids17

    # Check full list (top_k=30) to verify exact magnitude & ordering
    out_all = n2d.build_deficits_from_northstar(eval_payload, top_k=30)
    by_id = {d["id"]: d for d in out_all["prioritized_deficits"]}
    poly = by_id["error_taxonomy:polyphony_routing_pct"]
    hall = by_id["error_taxonomy:hallucination_truncation_pct"]
    assert math.isclose(poly["deficit_magnitude"], 0.0017, abs_tol=1e-4)
    assert math.isclose(hall["deficit_magnitude"], 0.0436, abs_tol=1e-4)
    assert hall["priority_score"] > poly["priority_score"]

    ids_all = [d["id"] for d in out_all["prioritized_deficits"]]
    assert ids_all.index("error_taxonomy:hallucination_truncation_pct") < ids_all.index(
        "error_taxonomy:polyphony_routing_pct"
    )


@pytest.mark.parametrize(
    "axis_key",
    ["s_expr_text_nonempty", "s_expr_text", "s_expr_music"],
)
def test_axis_routing_contains_expressive_text_and_music_axes(axis_key: str) -> None:
    assert axis_key in n2d.AXIS_ROUTING
    route = n2d.AXIS_ROUTING[axis_key]
    assert route["renderers"], f"{axis_key} missing renderers routing"
    assert route["micro_v6"], f"{axis_key} missing micro_v6 routing"
    assert route["var10"], f"{axis_key} missing var10 routing"
    assert set(route["renderers"].keys()).issubset(set(n2d.RENDERER_KEYS))
    assert all(v > 0.0 for v in route["renderers"].values())
    assert all(v > 0.0 for v in route["micro_v6"].values())
    assert all(v > 0.0 for v in route["var10"].values())


def test_expressive_text_axes_contribute_weight_to_deficit_jit_controller() -> None:
    # Eval payload where ONLY s_expr_text_nonempty, s_expr_text, and s_expr_music have deficits
    eval_payload = {
        "system_name": "expr-only-test",
        "benchmark_version": "0.3.0-local-pack",
        "split": "dev-v1",
        "layer1_headline": {
            "ns_score": 70.0,
            "worst_stratum_q": 95.0,
            "axes_macro": {
                "s_note": 0.96,
                "s_struct": 0.96,
                "s_play": 0.96,
                "s_expr_text_nonempty": 0.0621,
                "s_expr_text": 0.3467,
                "s_expr_music": 0.7988,
            },
        },
    }

    deficits = n2d.build_deficits_from_northstar(eval_payload, target_score=95.0, top_k=16)
    ids = [d["id"] for d in deficits["prioritized_deficits"]]
    assert ids == [
        "axis:s_expr_text_nonempty",
        "axis:s_expr_text",
        "axis:s_expr_music",
    ]

    # Every emitted expressive/text deficit must have non-empty targets
    for d in deficits["prioritized_deficits"]:
        assert d["target_renderers"]
        assert d["target_micro_v6"]
        assert d["target_var10"]

    # Must produce non-zero signals for lyric/chord/expressive knobs & T5/jazz/romantic var10
    assert deficits["renderer_signals"]["musescore"] > 0.0
    assert deficits["renderer_signals"]["verovio"] > 0.0
    assert deficits["micro_v6_signals"]["m9_lyric_font"] > 0.0
    assert deficits["micro_v6_signals"]["m8_harm"] > 0.0
    assert deficits["micro_v6_signals"]["m2_slur_curve"] > 0.0
    assert deficits["var10_signals"]["tier:T5_vocal_ensemble"] > 0.0
    assert deficits["var10_signals"]["style:jazz"] > 0.0

    # End-to-end DeficitJitController integration
    jit_out = djc.deficits_to_jit_weights(deficits)
    assert math.isclose(sum(jit_out["renderer_weights"].values()), 1.0, abs_tol=1e-9)
    assert math.isclose(sum(jit_out["printed_weights"].values()), 1.0, abs_tol=1e-9)
    assert jit_out["micro_v6_weights"]["m9_lyric_font"] > 0.0
    assert jit_out["var10_weights"]["tier:T5_vocal_ensemble"] > 0.0


@pytest.mark.parametrize(
    "delta_key",
    ["delta_engraver", "delta_photo", "delta_hwm_photo", "delta_handwriting"],
)
def test_paired_delta_routing_table_is_valid(delta_key: str) -> None:
    assert delta_key in n2d.PAIRED_DELTA_ROUTING
    route = n2d.PAIRED_DELTA_ROUTING[delta_key]
    assert route["renderers"]
    assert route["micro_v6"]
    assert route["var10"]
    assert set(route["renderers"].keys()).issubset(set(n2d.RENDERER_KEYS))
    assert all(v > 0.0 for v in route["renderers"].values())
    assert all(v > 0.0 for v in route["micro_v6"].values())
    assert all(v > 0.0 for v in route["var10"].values())


def test_delta_engraver_positive_routes_to_lilypond_and_multi_engraver() -> None:
    eval_payload = {
        "system_name": "delta-engraver-test",
        "benchmark_version": "0.3.0-local-pack",
        "split": "dev-v1",
        "layer1_headline": {"ns_score": 58.51, "worst_stratum_q": 48.06},
        "layer2_matrix_and_deltas": {
            "paired_deltas": {
                "delta_engraver": 49.0906,
                "delta_photo": 0.43,
                "delta_handwriting": None,
                "delta_hwm_photo": 1.14,
            }
        },
    }
    deficits = n2d.build_deficits_from_northstar(eval_payload, top_k=16)
    ids = [d["id"] for d in deficits["prioritized_deficits"]]
    # Positive delta_photo and positive delta_hwm_photo must NOT emit deficits
    assert ids == ["paired_delta:delta_engraver"]
    entry = deficits["prioritized_deficits"][0]
    assert entry["kind"] == "paired_delta"
    assert math.isclose(entry["deficit_magnitude"], 0.4909, abs_tol=1e-4)
    assert math.isclose(entry["priority_score"], 0.490906 * 1.20, abs_tol=1e-4)

    # LilyPond dominates while keeping verovio & musescore multi-engraver variance
    assert deficits["renderer_signals"]["lilypond"] > deficits["renderer_signals"]["verovio"] > 0.0
    assert deficits["renderer_signals"]["lilypond"] > deficits["renderer_signals"]["musescore"] > 0.0
    assert deficits["printed_renderer_weights"]["lilypond"] > deficits["printed_renderer_weights"]["verovio"]
    assert deficits["printed_renderer_weights"]["lilypond"] > deficits["printed_renderer_weights"]["musescore"]
    assert deficits["var10_signals"]["era:20c_21c"] > 0.0

    # End-to-end DeficitJitController boosts lilypond above its base share (0.26)
    jit_out = djc.deficits_to_jit_weights(deficits)
    assert jit_out["printed_weights"]["lilypond"] > 0.26
    assert math.isclose(sum(jit_out["renderer_weights"].values()), 1.0, abs_tol=1e-9)


def test_delta_engraver_negative_routes_to_musescore_and_verovio() -> None:
    eval_payload = {
        "system_name": "delta-engraver-neg-test",
        "paired_deltas": {"delta_engraver": -25.0},
    }
    deficits = n2d.build_deficits_from_northstar(eval_payload, top_k=16)
    assert [d["id"] for d in deficits["prioritized_deficits"]] == ["paired_delta:delta_engraver"]
    assert deficits["renderer_signals"]["musescore"] > deficits["renderer_signals"]["lilypond"] > 0.0
    assert deficits["renderer_signals"]["verovio"] > deficits["renderer_signals"]["lilypond"]


def test_delta_hwm_photo_and_sub_1_point_delta_photo_routing() -> None:
    eval_payload = {
        "system_name": "delta-hwm-photo-test",
        "benchmark_version": "0.3.0-local-pack",
        "split": "dev-v1",
        "layer1_headline": {"ns_score": 58.51, "worst_stratum_q": 48.06},
        "layer2_matrix_and_deltas": {
            "paired_deltas": {
                "delta_engraver": 0.0,
                "delta_photo": -0.5,
                "delta_hwm_photo": -7.497,
            }
        },
    }
    deficits = n2d.build_deficits_from_northstar(eval_payload, top_k=16)
    by_id = {d["id"]: d for d in deficits["prioritized_deficits"]}
    assert list(by_id.keys()) == ["paired_delta:delta_hwm_photo", "paired_delta:delta_photo"]

    # Sub-1.0 point delta_photo (-0.5) must normalize to 0.005, NOT 0.5 (no 100x inflation)
    assert math.isclose(by_id["paired_delta:delta_photo"]["deficit_magnitude"], 0.005, abs_tol=1e-4)
    assert math.isclose(by_id["paired_delta:delta_hwm_photo"]["deficit_magnitude"], 0.0750, abs_tol=1e-4)

    # delta_hwm_photo routes cleanly to hw_sim + capture:photo + domain:hw_sim + era:20c_21c
    hwm_entry = by_id["paired_delta:delta_hwm_photo"]
    assert hwm_entry["target_renderers"]["hw_sim"] == 1.0
    assert hwm_entry["target_var10"]["capture:photo"] == 1.0
    assert hwm_entry["target_var10"]["domain:hw_sim"] == 1.0
    assert deficits["renderer_signals"]["hw_sim"] > deficits["renderer_signals"]["verovio"]
    assert deficits["var10_signals"]["capture:photo"] > 0.0
    assert deficits["var10_signals"]["domain:hw_sim"] > 0.0
    assert deficits["var10_signals"]["era:20c_21c"] > 0.0


def test_primitive_deficits_deduplicated_by_max_priority_score() -> None:
    """Overlapping sub_metrics/primitive_scores/expressive_axes/axes_detail must deduplicate by max priority_score."""
    eval_payload = {
        "system_name": "dup-primitive-test",
        "sub_metrics": {"slurs": 0.80, "dynamics": 0.70},
        "primitive_scores": {"slur": 0.55},  # aliases to slurs with larger deficit gap
        "expressive_axes": {"slurs": {"f1": 0.75}, "dynamics": 0.85},
        "axes_detail": {"dynamics": {"score": 0.60}},  # larger deficit gap for dynamics
    }
    deficits = n2d.build_deficits_from_northstar(eval_payload, top_k=16)
    prim_entries = [d for d in deficits["prioritized_deficits"] if d["kind"] == "primitive"]
    ids = [d["id"] for d in prim_entries]
    assert len(ids) == len(set(ids)), f"Duplicate primitive IDs found: {ids}"
    by_id = {d["id"]: d for d in prim_entries}
    # slurs keeps 0.55 (gap=0.40, priority=0.46), dynamics keeps 0.60 (gap=0.35, priority=0.4025)
    assert math.isclose(by_id["primitive:slurs"]["metric_value"], 0.55, abs_tol=1e-4)
    assert math.isclose(by_id["primitive:slurs"]["priority_score"], 0.40 * 1.15, abs_tol=1e-4)
    assert math.isclose(by_id["primitive:dynamics"]["metric_value"], 0.60, abs_tol=1e-4)
    assert math.isclose(by_id["primitive:dynamics"]["priority_score"], 0.35 * 1.15, abs_tol=1e-4)

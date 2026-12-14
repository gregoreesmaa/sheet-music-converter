"""CPU unit tests for HPO decode sweep (EXP-HPO-01/04) and DoReMi bucket updater (EXP-HPO-02)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import eval_uni_northstar_infer as ns_infer
import hpo_decode_sweep as hpo_sweep
import hpo_doremi_buckets as hpo_doremi


def _make_synthetic_northstar_manifest(path: Path) -> Path:
    """Create a realistic 285-page NorthStar manifest (261 music across 4 domains + 24 NC)."""
    domain_counts = {"CDR": 70, "ALS": 65, "RWP": 60, "HWM": 66}  # sum = 261
    pages = []
    gt_files = {}
    idx = 1
    for dom, count in domain_counts.items():
        for i in range(count):
            pid = f"ns-{dom.lower()}-{i + 1:03d}"
            pages.append(
                {
                    "page_id": pid,
                    "work_id": f"w-{dom.lower()}-{i + 1:03d}",
                    "domain": dom,
                    "complexity_tier": f"T{(i % 5)}",
                    "visual_tier": "M",
                    "is_negative_control": False,
                    "image_path": f"images/{pid}.png",
                }
            )
            gt_files[pid] = f"gt/{pid}.musicxml"
            idx += 1

    for i in range(24):
        pid = f"ns-nc-{i + 1:03d}"
        pages.append(
            {
                "page_id": pid,
                "work_id": f"w-nc-{i + 1:03d}",
                "domain": "CDR",
                "complexity_tier": "NC",
                "visual_tier": "E",
                "is_negative_control": True,
                "image_path": f"images/{pid}.png",
            }
        )
        gt_files[pid] = f"gt/{pid}.musicxml"

    manifest = {
        "schema_version": "1.0.0",
        "benchmark_version": "0.3.0",
        "split": "dev-v1",
        "canary": "OMR_NS_V1_CANARY_DO_NOT_TRAIN",
        "ground_truth_files": gt_files,
        "pages": pages,
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Anti-overfit split tests
# ---------------------------------------------------------------------------


def test_anti_overfit_split_stratification_zero_overlap_and_all_nc(tmp_path: Path) -> None:
    mpath = _make_synthetic_northstar_manifest(tmp_path / "manifest.json")
    out_dir = tmp_path / "splits"

    res = hpo_sweep.build_anti_overfit_splits(mpath, seed=42, out_dir=out_dir)

    assert res["n_total_pages"] == 285
    assert res["n_music_pages"] == 261
    assert res["n_nc_pages"] == 24
    assert res["n_tune_music"] == 80
    assert res["n_holdout_music"] == 181
    assert res["n_tune_total"] == 104  # 80 music + 24 NC

    tune_music_set = set(res["tune_music_ids"])
    holdout_set = set(res["holdout_music_ids"])
    nc_set = set(res["nc_ids"])

    # Strictly zero overlap between tune music and holdout music, and NC isolated from holdout.
    assert len(tune_music_set & holdout_set) == 0
    assert len(nc_set & holdout_set) == 0
    assert len(tune_music_set | holdout_set) == 261
    assert len(nc_set) == 24

    # All 24/24 NC pages included in tune_split manifest.
    tune_manifest = json.loads(Path(res["tune_manifest_path"]).read_text(encoding="utf-8"))
    holdout_manifest = json.loads(Path(res["holdout_manifest_path"]).read_text(encoding="utf-8"))
    assert len(tune_manifest["pages"]) == 104
    assert len(holdout_manifest["pages"]) == 181
    assert sum(1 for p in tune_manifest["pages"] if p["is_negative_control"]) == 24
    assert sum(1 for p in holdout_manifest["pages"] if p["is_negative_control"]) == 0
    assert set(tune_manifest["ground_truth_files"].keys()) == (tune_music_set | nc_set)
    assert set(holdout_manifest["ground_truth_files"].keys()) == holdout_set

    # Stratification across CDR/ALS/RWP/HWM matches exact proportional share within <= 1 page.
    for dom, counts in res["domain_counts"].items():
        expected = counts["total"] * (80.0 / 261.0)
        assert abs(counts["tune"] - expected) <= 1.0, f"Domain {dom} poorly stratified: {counts}"
        assert counts["tune"] + counts["holdout"] == counts["total"]

    # Deterministic repeatability vs seed sensitivity.
    res_repeat = hpo_sweep.build_anti_overfit_splits(mpath, seed=42)
    assert res_repeat["tune_music_ids"] == res["tune_music_ids"]
    assert res_repeat["holdout_music_ids"] == res["holdout_music_ids"]

    res_other = hpo_sweep.build_anti_overfit_splits(mpath, seed=20261214)
    assert res_other["tune_music_ids"] != res["tune_music_ids"]
    assert len(res_other["nc_ids"]) == 24


# ---------------------------------------------------------------------------
# 2. Stage-1 / Stage-2 trial generation & CLI parity with eval_uni_northstar_infer
# ---------------------------------------------------------------------------


def test_stage1_trial_generation_and_dry_run_cli_parity(tmp_path: Path) -> None:
    mpath = _make_synthetic_northstar_manifest(tmp_path / "manifest.json")
    out_dir = tmp_path / "sweep_out"

    required_knobs = [
        "eos_penalty",
        "eos_retry_penalty",
        "eos_retry_min_frac",
        "max_consec_rest_bars",
        "cross_sys_loop_min_sim",
        "header_staff_cap_margin",
        "mode_gate_conf_thresh",
        "max_dim",
        "router_eval_thr",
        "bar_kv_rewind",
        "all_rest_gate",
    ]
    for k in required_knobs:
        assert k in hpo_sweep.SWEEP_KNOBS, f"Missing required knob: {k}"

    rc = hpo_sweep.main(
        [
            "--ckpt",
            str(tmp_path / "dummy.pt"),
            "--manifest",
            str(mpath),
            "--out-dir",
            str(out_dir),
            "--suite",
            "all",
            "--seed",
            "42",
            "--shard-idx",
            "1",
            "--num-shards",
            "2",
            "--dry-run",
        ]
    )
    assert rc == 0

    plan = json.loads((out_dir / "dry_run_plan.json").read_text(encoding="utf-8"))
    trials = plan["trials"]
    assert trials[0]["trial_id"] == "s1_baseline"
    assert len(trials) > 30

    # Verify EVERY generated trial command parses cleanly via eval_uni_northstar_infer.build_args!
    seen_knobs = set()
    for entry in trials:
        cli_args = hpo_sweep.extract_infer_cli_args(entry["cmd"])
        parsed = ns_infer.build_args(cli_args)
        assert parsed.shard_idx == 1
        assert parsed.num_shards == 2
        assert parsed.gated_no_dewarp is True

        params = entry["params"]
        if entry["varied_knob"] is not None:
            seen_knobs.add(entry["varied_knob"])
        if "eos_penalty" in params:
            assert parsed.eos_penalty == pytest.approx(params["eos_penalty"])
        if "eos_retry_penalty" in params:
            assert parsed.eos_retry_penalty == pytest.approx(params["eos_retry_penalty"])
        if "eos_retry_min_frac" in params:
            assert parsed.eos_retry_min_frac == pytest.approx(params["eos_retry_min_frac"])
        if "max_consec_rest_bars" in params:
            assert parsed.max_consec_rest_bars == int(params["max_consec_rest_bars"])
        if "cross_sys_loop_min_sim" in params:
            assert parsed.cross_sys_loop_min_sim == pytest.approx(params["cross_sys_loop_min_sim"])
        if "header_staff_cap_margin" in params:
            assert parsed.header_staff_cap_margin == int(params["header_staff_cap_margin"])
        if "mode_gate_conf_thresh" in params:
            assert parsed.mode_gate_thresh == pytest.approx(params["mode_gate_conf_thresh"])
        if "max_dim" in params:
            assert parsed.max_dim == int(params["max_dim"])
        if "router_eval_thr" in params:
            assert parsed.router_eval_thr == pytest.approx(params["router_eval_thr"])
        if "bar_kv_rewind" in params:
            assert parsed.bar_kv_rewind is bool(params["bar_kv_rewind"])
        if "all_rest_gate" in params:
            assert parsed.all_rest_gate is bool(params["all_rest_gate"])

    for k in required_knobs:
        assert k in seen_knobs


def test_stage2_interaction_grid_filters_nc_failures_and_caps_arms() -> None:
    stage1_results = [
        {"trial_id": "s1_baseline", "varied_knob": None, "params": {}, "tune_ns": 56.90, "nc_passed": 24, "nc_total": 24},
        # NC-failing arm must be ignored even with huge tune_ns!
        {"trial_id": "s1_mode_gate_0p55", "varied_knob": "mode_gate_conf_thresh", "params": {"mode_gate_conf_thresh": 0.55}, "tune_ns": 62.00, "nc_passed": 22, "nc_total": 24},
        # Valid positive-gain arms on 3 knobs
        {"trial_id": "s1_eos_penalty_10", "varied_knob": "eos_penalty", "params": {"eos_penalty": 10.0}, "tune_ns": 57.60, "nc_passed": 24, "nc_total": 24},
        {"trial_id": "s1_eos_penalty_12", "varied_knob": "eos_penalty", "params": {"eos_penalty": 12.0}, "tune_ns": 57.30, "nc_passed": 24, "nc_total": 24},
        {"trial_id": "s1_router_0p03", "varied_knob": "router_eval_thr", "params": {"router_eval_thr": 0.03}, "tune_ns": 57.50, "nc_passed": 24, "nc_total": 24},
        {"trial_id": "s1_router_0p07", "varied_knob": "router_eval_thr", "params": {"router_eval_thr": 0.07}, "tune_ns": 57.10, "nc_passed": 24, "nc_total": 24},
        {"trial_id": "s1_bar_kv_rewind_1", "varied_knob": "bar_kv_rewind", "params": {"bar_kv_rewind": True}, "tune_ns": 57.20, "nc_passed": 24, "nc_total": 24},
    ]

    s2 = hpo_sweep.generate_stage2_trials(stage1_results, top_k_knobs=3, top_k_values=2, max_arms=4)
    assert len(s2) == 4
    # First combination must combine the top-1 value of each of the 3 winning knobs.
    assert s2[0]["params"] == {
        "eos_penalty": 10.0,
        "router_eval_thr": 0.03,
        "bar_kv_rewind": True,
    }
    # NC-failing knob must never appear in Stage-2 combinations.
    for t in s2:
        assert "mode_gate_conf_thresh" not in t["params"]
        assert t["stage"] == 2


# ---------------------------------------------------------------------------
# 3. Leaderboard ranking & disqualification tests
# ---------------------------------------------------------------------------


def test_leaderboard_enforces_nc_pass_holdout_non_regression_and_writes_json(tmp_path: Path) -> None:
    trials = [
        {
            "trial_id": "s1_baseline",
            "is_baseline": True,
            "params": {},
            "tune_ns": 56.90,
            "holdout_ns": 56.95,
            "nc_passed": 24,
            "nc_total": 24,
            "mean_page_sec": 2.0,
            "category_scores": {"CDR": 85.0, "ALS": 70.0, "RWP": 60.0, "HWM": 45.0},
        },
        {
            "trial_id": "bad_nc",
            "params": {"mode_gate_conf_thresh": 0.55},
            "tune_ns": 61.00,
            "holdout_ns": 60.50,
            "nc_passed": 23,
            "nc_total": 24,
            "mean_page_sec": 2.0,
            "category_scores": {"CDR": 86.0, "ALS": 71.0, "RWP": 61.0, "HWM": 46.0},
        },
        {
            "trial_id": "overfit_holdout_drop",
            "params": {"eos_penalty": 12.0},
            "tune_ns": 59.00,
            "holdout_ns": 56.40,
            "nc_passed": 24,
            "nc_total": 24,
            "mean_page_sec": 2.0,
            "category_scores": {"CDR": 85.0, "ALS": 70.0, "RWP": 60.0, "HWM": 45.0},
        },
        {
            "trial_id": "slow_arm",
            "params": {"bar_kv_rewind": True},
            "tune_ns": 58.20,
            "holdout_ns": 58.10,
            "nc_passed": 24,
            "nc_total": 24,
            "mean_page_sec": 2.6,  # +30% > +20% cap
            "category_scores": {"CDR": 85.5, "ALS": 70.5, "RWP": 60.5, "HWM": 45.5},
        },
        {
            "trial_id": "valid_winner",
            "params": {"eos_penalty": 10.0, "router_eval_thr": 0.03},
            "tune_ns": 57.80,
            "holdout_ns": 57.65,
            "nc_passed": 24,
            "nc_total": 24,
            "mean_page_sec": 2.1,  # +5% <= +20%
            "category_scores": {"CDR": 85.3, "ALS": 70.4, "RWP": 60.5, "HWM": 45.4},
        },
    ]

    out_json = tmp_path / "hpo_leaderboard.json"
    board = hpo_sweep.write_leaderboard(out_json, trials, min_holdout_gain=0.25)

    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["winner"]["trial_id"] == "valid_winner"
    assert loaded["winner"]["rank"] == 1
    assert loaded["n_eligible"] == 2  # valid_winner + baseline
    assert loaded["n_disqualified"] == 3

    disq_map = {r["trial_id"]: r["disqualification_reasons"] for r in loaded["disqualified_trials"]}
    assert "DISQUALIFIED_NC_FAIL" in disq_map["bad_nc"]
    assert "DISQUALIFIED_HOLDOUT_REGRESSION" in disq_map["overfit_holdout_drop"]
    assert "LATENCY_BUDGET_EXCEEDED" in disq_map["slow_arm"]


# ---------------------------------------------------------------------------
# 4. DoReMi / EXP3 bucket-weight updater & VARIANCE.md v5 simplex projection
# ---------------------------------------------------------------------------


def test_doremi_loads_v14_iter30_weights_from_train_script() -> None:
    weights = hpo_doremi.load_v14_weights_from_train_script()
    assert len(weights) == 11
    assert set(weights.keys()) == set(hpo_doremi.V14_ITER30_WEIGHTS.keys())
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert weights["real_hw_archival"] == pytest.approx(0.09)
    assert weights["neg_control"] == pytest.approx(0.03)


@pytest.mark.parametrize("projection", ["kl", "euclidean"])
def test_doremi_simplex_projection_and_variance_v5_invariants_under_extreme_losses(
    projection: str,
) -> None:
    base_w = dict(hpo_doremi.V14_ITER30_WEIGHTS)
    # Extreme adversarial validation losses trying to crush floors and blow past caps.
    val_cur = {
        "legacy_printed": 0.01,
        "non_musescore_engraved": 0.02,
        "orchestral_8plus": 4.50,
        "printed_tails_perc_tab": 0.01,
        "pre_engraved": 0.01,
        "real_hw_archival": 0.00,   # must NOT drop below 0.09
        "real_hw_pseudo": 25.00,    # must NOT exceed 0.15
        "synth_hw_8plus": 0.01,
        "synth_hw_3plus": 50.00,    # must NOT exceed 0.30
        "synth_hw_1_2": 0.01,
        "neg_control": 0.00,        # must NOT drop below 0.03
    }
    val_ref = {b: 0.50 for b in base_w}

    res = hpo_doremi.compute_doremi_update(
        base_w,
        val_cur,
        val_loss_ref=val_ref,
        eta=0.5,
        projection=projection,
    )
    w_next = res["weights"]
    proof = res["compliance_proof"]

    assert proof["variance_v5_compliant"] is True
    assert proof["simplex_ok"] is True
    assert proof["all_floors_satisfied"] is True
    assert proof["all_caps_satisfied"] is True
    assert abs(sum(w_next.values()) - 1.0) < 1e-10

    # Hard VARIANCE.md v5 invariants.
    assert w_next["real_hw_archival"] >= 0.09 - 1e-9
    assert w_next["real_hw_archival"] <= 0.14 + 1e-9
    assert w_next["neg_control"] >= 0.03 - 1e-9
    assert w_next["neg_control"] <= 0.04 + 1e-9
    assert w_next["real_hw_pseudo"] <= 0.15 + 1e-9
    for b, w in w_next.items():
        assert 0.02 - 1e-9 <= w <= 0.30 + 1e-9, f"Bucket {b}={w} violated [0.02, 0.30]"


def test_doremi_update_direction_and_cli_roundtrip(tmp_path: Path) -> None:
    val_cur = {
        "legacy_printed": 0.40,
        "non_musescore_engraved": 0.55,
        "orchestral_8plus": 1.20,  # high excess loss -> should increase
        "printed_tails_perc_tab": 1.10,  # high excess loss -> should increase
        "pre_engraved": 0.50,
        "real_hw_archival": 1.05,  # high excess loss -> should increase (up to 0.14)
        "real_hw_pseudo": 0.50,
        "synth_hw_8plus": 0.90,
        "synth_hw_3plus": 0.45,    # low loss -> should decrease
        "synth_hw_1_2": 0.35,      # low loss -> should decrease
        "neg_control": 0.20,
    }
    val_ref = {b: 0.50 for b in hpo_doremi.V14_ITER30_WEIGHTS}

    cur_p = tmp_path / "val_cur.json"
    ref_p = tmp_path / "val_ref.json"
    out_p = tmp_path / "bucket_weights_next.json"
    cur_p.write_text(json.dumps(val_cur), encoding="utf-8")
    ref_p.write_text(json.dumps(val_ref), encoding="utf-8")

    rc = hpo_doremi.main(
        [
            "--val-loss-current",
            str(cur_p),
            "--val-loss-ref",
            str(ref_p),
            "--eta",
            "0.5",
            "--fix-neg-control",
            "--out",
            str(out_p),
        ]
    )
    assert rc == 0
    payload = json.loads(out_p.read_text(encoding="utf-8"))
    w = payload["weights"]
    prev = payload["previous_weights"]

    assert payload["compliance_proof"]["variance_v5_compliant"] is True
    assert w["neg_control"] == pytest.approx(0.03, abs=1e-9)
    assert w["orchestral_8plus"] > prev["orchestral_8plus"]
    assert w["printed_tails_perc_tab"] > prev["printed_tails_perc_tab"]
    assert w["real_hw_archival"] > prev["real_hw_archival"]
    assert w["synth_hw_1_2"] < prev["synth_hw_1_2"]
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-10)
    assert set(payload["deltas"].keys()) == set(hpo_doremi.V14_ITER30_WEIGHTS.keys())


def test_doremi_infeasible_bounds_raise_value_error() -> None:
    with pytest.raises(ValueError, match="Infeasible"):
        hpo_doremi.project_bounded_simplex(
            {"a": 0.5, "b": 0.5},
            {"a": (0.6, 0.8), "b": (0.6, 0.8)},
        )
    with pytest.raises(ValueError, match="Infeasible"):
        hpo_doremi.project_bounded_simplex(
            {"a": 0.5, "b": 0.5},
            {"a": (0.1, 0.3), "b": (0.1, 0.3)},
        )

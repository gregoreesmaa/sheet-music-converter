"""CPU tests for decode honesty flags and the NC missing-prediction gate."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import decode_flags as DF


def test_clean_page_not_truncated():
    ref = ["a"] * 100
    f = DF.decode_flags(hit_eos=True, hyp_toks=["a"] * 95, ref_toks=ref)
    assert not f["truncated"] and not f["no_eos"] and f["token_ratio"] == 0.95


def test_no_eos_is_truncated():
    f = DF.decode_flags(hit_eos=False, hyp_toks=["a"] * 100, ref_toks=["a"] * 100)
    assert f["no_eos"] and f["truncated"]


def test_twenty_percent_output_with_eos_is_short_truncated():
    f = DF.decode_flags(hit_eos=True, hyp_toks=["a"] * 20, ref_toks=["a"] * 100)
    assert f["short_output"] and f["truncated"] and not f["no_eos"]


def test_no_ref_only_no_eos_matters():
    f = DF.decode_flags(hit_eos=True, hyp_toks=["a"], ref_toks=None)
    assert not f["truncated"] and f["token_ratio"] is None


def test_rest_bar_excess():
    f = DF.decode_flags(hit_eos=True, hyp_toks=["bar-rest"] * 5 + ["x"], ref_toks=["bar-rest"] * 2 + ["x"] * 4)
    assert f["rest_bar_hyp"] == 5 and f["rest_bar_excess"] == 3
    g = DF.decode_flags(hit_eos=True, hyp_toks=["bar-rest"], ref_toks=["bar-rest"] * 3)
    assert g["rest_bar_excess"] == 0


def test_summarize():
    rows = [
        {"clean_truncated": True, "clean_no_eos": True, "clean_rest_bar_excess": 2},
        {"clean_truncated": True, "clean_short_output": True},
        {"clean_truncated": False},
    ]
    s = DF.summarize_flags(rows, "clean_")
    assert s == {"truncated_count": 2, "no_eos_count": 1, "short_output_count": 1, "rest_bar_excess_total": 2}


def _nc_report(tmp_path, make_pred):
    import json
    import eval_northstar_runner as R

    gt = tmp_path / "gt.musicxml"
    gt.write_text(R.EMPTY_VALID_MUSICXML, encoding="utf-8")
    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    make_pred(pred_dir)
    page = {
        "page_id": "neg1", "work_id": "w", "domain": "CDR", "complexity_tier": "T1",
        "is_negative_control": True, "negative_control_type": "non_music",
        "gt_musicxml": str(gt), "image_path": str(tmp_path / "x.png"),
    }
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps({"benchmark_version": "1.0.0", "split": "dev-v1", "pages": [page]}), encoding="utf-8")
    report, rows, _ = R.evaluate_manifest(
        manifest_path=mp, pred_dir=pred_dir, oracle=False, system_name="t",
        strict_validate=False, n_boot=10,
    )
    return report["layer2_matrix_and_deltas"]["adversarial_scorecard"], rows


def test_nc_missing_prediction_is_inconclusive_not_pass(tmp_path):
    adv, rows = _nc_report(tmp_path, lambda d: None)
    nc = adv["negative_control"]
    assert nc["gate_status"] == "INCONCLUSIVE" and nc["gate_passed"] is False
    assert nc["n_inconclusive"] == 1 and nc["passed_count"] == 0 and nc["nmhr"] is None
    assert rows[0]["negative_control_passed"] is None
    assert adv["missing_prediction_files"] == 1


def test_nc_abstain_marker_still_passes(tmp_path):
    adv, _ = _nc_report(tmp_path, lambda d: (d / "neg1.abstain").write_text("x"))
    nc = adv["negative_control"]
    assert nc["gate_status"] == "PASS" and nc["gate_passed"] is True and nc["n_inconclusive"] == 0


def test_summarize_slice_surfaces_flags():
    import eval_uni_suite31 as E

    rows = [
        {"clean_decode_ok": False, "clean_truncated": True, "clean_no_eos": True, "clean_rest_bar_excess": 4},
        {"clean_decode_ok": True, "clean_truncated": False},
    ]
    s = E._summarize_slice(rows, "clean")
    assert s["decode_ok_rate"] == 0.5 and s["truncated_count"] == 1
    assert s["no_eos_count"] == 1 and s["rest_bar_excess_total"] == 4

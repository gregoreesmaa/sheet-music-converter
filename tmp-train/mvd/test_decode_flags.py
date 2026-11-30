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


def test_decode_guard_default_off_bit_identical():
    cfg = DF.DecodeGuardConfig()
    assert not cfg.active
    assert cfg.eos_min_tokens_per_sys == 180
    assert cfg.max_consec_rest_bars == 4
    st = DF.DecodeGuardState(cfg, expected_sys_count=3.0, expected_from_sys_count_pred=True, max_len=3584)
    st.update("C")
    for _ in range(6):
        st.update("bar-rest")
    assert not st.should_suppress_eos()
    assert not st.should_suppress_rest()
    assert st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10) == {}


def test_suppress_early_eos_catches_k421_and_k464():
    cfg = DF.DecodeGuardConfig(suppress_early_eos=True)
    # Simulate hw-mozart-k421: expected_sys=3 (from sys_count_pred), hyp_sys=2, 1613 toks
    st_k421 = DF.DecodeGuardState(
        cfg, expected_sys_count=3.0, expected_from_sys_count_pred=True, max_len=3584
    )
    st_k421.n_tokens = 1613
    st_k421.n_sys_sep = 1  # emitted_systems == 2, gap == 1
    assert st_k421.emitted_systems == 2
    assert st_k421.should_suppress_eos() is True
    pens = st_k421.logit_penalties(eos_id=2)
    assert pens == {2: cfg.eos_penalty}

    # Simulate hw-mozart-k464 photo: expected_sys=3, hyp_sys=1, 712 toks
    st_k464 = DF.DecodeGuardState(
        cfg, expected_sys_count=3.0, expected_from_sys_count_pred=True, max_len=3584
    )
    st_k464.n_tokens = 712
    st_k464.n_sys_sep = 0  # emitted_systems == 1, gap == 2
    assert st_k464.should_suppress_eos() is True

    # Safety token cap: max_len - 128 must stop suppressing EOS
    st_cap = st_k421.copy()
    st_cap.n_tokens = 3584 - 128
    assert st_cap.should_suppress_eos() is False

    # Never fire when hyp_sys >= expected
    st_done = st_k421.copy()
    st_done.n_sys_sep = 2  # emitted_systems == 3 == expected
    assert st_done.should_suppress_eos() is False

    # Never fire when expected <= 1
    st_one = DF.DecodeGuardState(
        cfg, expected_sys_count=1.0, expected_from_sys_count_pred=True, max_len=3584
    )
    st_one.n_tokens = 50
    assert st_one.should_suppress_eos() is False

    # Non-sys_count_pred path uses raised eos_min_tokens_per_sys=180 (3*180=540)
    st_vis = DF.DecodeGuardState(
        cfg, expected_sys_count=3.0, expected_from_sys_count_pred=False, max_len=3584
    )
    st_vis.n_tokens = 400
    st_vis.n_sys_sep = 1
    assert st_vis.should_suppress_eos() is True
    st_vis.n_tokens = 600
    assert st_vis.should_suppress_eos() is False

    # eos_min_tokens_per_sys <= 0 gates by sys_gap up to safety cap even without sys_count_pred
    cfg_no_floor = DF.DecodeGuardConfig(suppress_early_eos=True, eos_min_tokens_per_sys=0)
    st_nf = DF.DecodeGuardState(
        cfg_no_floor, expected_sys_count=3.0, expected_from_sys_count_pred=False, max_len=3584
    )
    st_nf.n_tokens = 1613
    st_nf.n_sys_sep = 1
    assert st_nf.should_suppress_eos() is True


def test_all_rest_gate_consecutive_rest_bars_vetement_du_blesse():
    cfg = DF.DecodeGuardConfig(all_rest_gate=True)
    st = DF.DecodeGuardState(cfg)
    # System starts with pitched notes (sys_has_note=True), then 4 consecutive bar-rests
    st.update("C")
    assert st.sys_has_note is True
    assert st.consecutive_rest_bars == 0
    for i in range(3):
        st.update("bar-rest")
        st.update("bar")
        assert st.consecutive_rest_bars == i + 1
        assert st.should_suppress_rest() is False
    st.update("bar-rest")
    assert st.consecutive_rest_bars == 4
    assert st.should_suppress_rest() is True
    # Only bar-rest (id=10) is penalized when sys_has_note=True, not intra-bar rest (id=11)
    pens = st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10)
    assert pens == {10: cfg.all_rest_penalty}

    # Pitched note resets consecutive_rest_bars to 0
    st.update("G")
    assert st.consecutive_rest_bars == 0
    assert st.should_suppress_rest() is False

    # <sys> also resets consecutive_rest_bars and sys_has_note
    for _ in range(4):
        st.update("bar-rest")
    assert st.should_suppress_rest() is True
    st.update("<sys>")
    assert st.consecutive_rest_bars == 0
    assert st.sys_has_note is False
    assert st.should_suppress_rest() is False

    # Existing all-rest system check still suppresses both bar-rest and rest when sys_has_note=False
    for _ in range(3):
        st.update("bar-rest")
    assert st.should_suppress_rest() is True
    assert st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10) == {
        10: cfg.all_rest_penalty,
        11: cfg.all_rest_penalty,
    }


def test_eval_suite31_decode_guard_cli_defaults_and_sys_count_pred():
    import eval_uni_suite31 as E
    import torch

    ap = E.build_arg_parser()
    args_default = ap.parse_args(["--ckpt", "dummy.pt"])
    assert args_default.eos_min_tokens_per_sys == 180
    assert args_default.max_consec_rest_bars == 4
    assert E._build_decode_guard_cfg(args_default) is None

    args_on = ap.parse_args(["--ckpt", "dummy.pt", "--suppress-early-eos", "--all-rest-gate"])
    cfg = E._build_decode_guard_cfg(args_on)
    assert cfg is not None
    assert cfg.eos_min_tokens_per_sys == 180
    assert cfg.max_consec_rest_bars == 4

    # _extract_sys_count_pred extracts per-batch floats from aux_enc
    preds = E._extract_sys_count_pred({"sys_count_pred": torch.tensor([3.25])}, batch_size=1)
    assert preds == [3.25]
    assert E._extract_sys_count_pred({"sys_count_pred": None}, batch_size=1) is None

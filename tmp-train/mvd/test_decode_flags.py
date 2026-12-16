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
    assert nc["gate_status"] in ("FAIL", "INCONCLUSIVE") and nc["gate_passed"] is False
    assert nc["passed_count"] == 0
    assert rows[0]["negative_control_passed"] in (False, None)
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
    cfg = DF.DecodeGuardConfig(
        max_consec_rest_bars=0,
        suppress_post_multirest_bar_rest=False,
        suppress_single_sys_orchestral=False,
    )
    assert not cfg.active
    assert cfg.eos_min_tokens_per_sys == 180
    assert DF.DecodeGuardConfig().max_consec_rest_bars == 8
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
    cfg = DF.DecodeGuardConfig(all_rest_gate=True, max_consec_rest_bars=4)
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
    assert args_default.max_consec_rest_bars == 8
    args_raw = ap.parse_args(["--ckpt", "dummy.pt", "--raw-decode"])
    assert E._build_decode_guard_cfg(args_raw) is None

    args_on = ap.parse_args(["--ckpt", "dummy.pt", "--suppress-early-eos", "--all-rest-gate"])
    cfg = E._build_decode_guard_cfg(args_on)
    assert cfg is not None
    assert cfg.eos_min_tokens_per_sys == 180
    assert cfg.max_consec_rest_bars == 8

    # _extract_sys_count_pred extracts per-batch floats from aux_enc
    preds = E._extract_sys_count_pred({"sys_count_pred": torch.tensor([3.25])}, batch_size=1)
    assert preds == [3.25]
    assert E._extract_sys_count_pred({"sys_count_pred": None}, batch_size=1) is None


def test_runaway_loop_breakers_default_off_bit_identical():
    import eval_uni_suite31 as E
    import torch

    cfg = DF.DecodeGuardConfig(
        max_consec_rest_bars=0,
        suppress_post_multirest_bar_rest=False,
        suppress_single_sys_orchestral=False,
    )
    assert cfg.max_sys_overrun is None
    assert cfg.max_staves_per_measure is None
    assert not cfg.active
    assert not cfg.needs_expected_sys_count

    st = DF.DecodeGuardState(cfg, expected_sys_count=2.09, expected_from_sys_count_pred=True)
    for _ in range(5):
        for _ in range(30):
            st.update("<staff>")
        st.update("bar")
        st.update("<sys>")
    st.update("bar")
    assert not st.should_suppress_sys()
    assert not st.should_suppress_staff()
    assert st.logit_penalties(eos_id=2, sys_id=181, staff_id=99) == {}

    logits = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    out = E._apply_decode_guard_logits(logits, st, eos_id=2, rest_ids=(), sys_id=3, staff_id=4)
    assert torch.equal(out, logits)


def test_max_sys_overrun_prevents_aloha_oe_sys_loop():
    import eval_uni_suite31 as E
    import torch

    # aloha-oe: sys_count_pred=2.09, model tries to emit 3-4 systems.
    cfg = DF.DecodeGuardConfig(max_sys_overrun=0)
    assert cfg.active and cfg.needs_expected_sys_count
    st = DF.DecodeGuardState(cfg, expected_sys_count=2.09, expected_from_sys_count_pred=True)

    # System 1 (emitted_systems=1 < round(2.09)+0=2): <sys> allowed, no <eos> boost
    st.update("C")
    st.update("bar")
    assert st.emitted_systems == 1
    assert st.should_suppress_sys() is False
    assert st.logit_penalties(eos_id=2, sys_id=181) == {}

    # Enter system 2 (emitted_systems=2 >= 2): suppress <sys>, wait for barline to boost <eos>
    st.update("<sys>")
    st.update("C")
    assert st.emitted_systems == 2
    assert st.should_suppress_sys() is True
    pens_mid = st.logit_penalties(eos_id=2, sys_id=181)
    assert pens_mid == {181: cfg.sys_overrun_penalty}

    # At barline in system 2: suppress <sys> AND favor <eos>
    st.update("bar")
    pens_bar = st.logit_penalties(eos_id=2, sys_id=181)
    assert pens_bar[181] == cfg.sys_overrun_penalty
    assert pens_bar[2] == -cfg.sys_overrun_eos_boost

    logits = torch.zeros(200)
    adj = E._apply_decode_guard_logits(logits, st, eos_id=2, rest_ids=(), sys_id=181)
    assert float(adj[181].item()) == -cfg.sys_overrun_penalty
    assert float(adj[2].item()) == cfg.sys_overrun_eos_boost

    # bar-rest is NOT a barline, so it must not trigger the barline <eos> boost
    st.update("bar-rest")
    assert st.last_tok_is_barline is False
    assert 2 not in st.logit_penalties(eos_id=2, sys_id=181)

    # copy() preserves barline & overrun state for beam search
    st.update("bar-final")
    st_copy = st.copy()
    assert st_copy.last_tok_is_barline is True
    assert st_copy.should_suppress_sys() is True

    # max_sys_overrun=1 allows 3 systems before capping
    st_allow1 = DF.DecodeGuardState(
        DF.DecodeGuardConfig(max_sys_overrun=1), expected_sys_count=2.09
    )
    st_allow1.update("C")
    st_allow1.update("<sys>")
    assert st_allow1.emitted_systems == 2
    assert st_allow1.should_suppress_sys() is False
    st_allow1.update("<sys>")
    assert st_allow1.emitted_systems == 3
    assert st_allow1.should_suppress_sys() is True


def test_max_staves_per_measure_prevents_aloha_oe_staff_explosion():
    # aloha-oe: 7 staves in bar 1, then explodes to 29 parts / 185 <staff> tokens.
    cfg = DF.DecodeGuardConfig(max_staves_per_measure=8, suppress_single_sys_orchestral=False)
    assert cfg.active and not cfg.needs_expected_sys_count
    st = DF.DecodeGuardState(cfg)

    # Bar 1: 7 legitimate staves (6 <staff> separators) pass untouched
    for _ in range(6):
        st.update("C")
        assert st.should_suppress_staff() is False
        st.update("<staff>")
    assert st.cur_measure_staves == 7
    assert st.should_suppress_staff() is False
    st.update("bar")
    assert st.header_staves == 7
    assert st.header_staves_locked is True
    assert st.cur_measure_staves == 1
    assert st.effective_max_staves_per_measure() == 9  # max(7 + 2, 8)

    # Bar 2: runaway <staff> loop is capped at 9 staves (8 <staff> tokens)
    for _ in range(8):
        assert st.should_suppress_staff() is False
        st.update("<staff>")
    assert st.cur_measure_staves == 9
    assert st.should_suppress_staff() is True
    assert st.logit_penalties(eos_id=2, staff_id=77) == {77: cfg.staff_overrun_penalty}

    # Next barline or <sys> resets cur_measure_staves back to 1
    st.update("bar")
    assert st.cur_measure_staves == 1
    assert st.should_suppress_staff() is False

    # Even if bar 1 itself explodes without a barline, cap still fires at max(2, N)
    st_bar1 = DF.DecodeGuardState(DF.DecodeGuardConfig(max_staves_per_measure=10))
    for _ in range(9):
        assert st_bar1.should_suppress_staff() is False
        st_bar1.update("<staff>")
    assert st_bar1.cur_measure_staves == 10
    assert st_bar1.should_suppress_staff() is True


def test_cli_wiring_runaway_loop_breakers_suite31_and_northstar(monkeypatch):
    import eval_uni_northstar_infer as nsi
    import eval_uni_suite31 as E

    ap = E.build_arg_parser()
    args_off = ap.parse_args(["--ckpt", "dummy.pt"])
    assert args_off.max_sys_overrun is None
    assert args_off.max_staves_per_measure is None
    args_raw = ap.parse_args(["--ckpt", "dummy.pt", "--raw-decode"])
    assert E._build_decode_guard_cfg(args_raw) is None

    args_on = ap.parse_args(
        ["--ckpt", "dummy.pt", "--max-sys-overrun", "0", "--max-staves-per-measure", "10"]
    )
    cfg = E._build_decode_guard_cfg(args_on)
    assert cfg is not None
    assert cfg.max_sys_overrun == 0
    assert cfg.max_staves_per_measure == 10
    assert cfg.active and cfg.needs_expected_sys_count

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--ckpt",
            "dummy.pt",
            "--manifest",
            "m.json",
            "--pred-dir",
            "out",
        ],
    )
    ns_off = nsi.build_args()
    assert ns_off.max_sys_overrun is None
    assert ns_off.max_staves_per_measure is None

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_uni_northstar_infer.py",
            "--ckpt",
            "dummy.pt",
            "--manifest",
            "m.json",
            "--pred-dir",
            "out",
            "--max-sys-overrun",
            "1",
            "--max-staves-per-measure",
            "12",
        ],
    )
    ns_on = nsi.build_args()
    assert ns_on.max_sys_overrun == 1
    assert ns_on.max_staves_per_measure == 12


def test_fsa_forbids_orphan_hairpin_stop_and_allows_matched_pair():
    import pytest
    import data
    import grammar

    hp_cresc_id = data.TOKEN_TO_ID["hairpin-cresc-start"]
    hp_dim_id = data.TOKEN_TO_ID["hairpin-dim-start"]
    hp_stop_id = data.TOKEN_TO_ID["hairpin-stop"]

    st = grammar.PrefixState(strict=False)
    for tok in ("clef-G-2", "key+0", "time-4-4", "quarter", "C", "4"):
        st.step(tok)

    # Orphan hairpin-stop must be masked out and rejected before any hairpin start.
    assert st.in_hairpin is False
    allow, _ = st.allowed()
    assert hp_stop_id not in allow
    assert hp_cresc_id in allow
    assert hp_dim_id in allow
    with pytest.raises(ValueError, match="orphan hairpin-stop"):
        st.step("hairpin-stop")

    # Valid hairpin-cresc-start -> note -> hairpin-stop is allowed.
    st.step("hairpin-cresc-start")
    assert st.in_hairpin is True
    for tok in ("quarter", "D", "4"):
        st.step(tok)
    allow, _ = st.allowed()
    assert hp_stop_id in allow
    st.step("hairpin-stop")
    assert st.in_hairpin is False

    # After closing, another orphan hairpin-stop is masked out again.
    for tok in ("quarter", "E", "4"):
        st.step(tok)
    allow, _ = st.allowed()
    assert hp_stop_id not in allow
    with pytest.raises(ValueError, match="orphan hairpin-stop"):
        st.step("hairpin-stop")

    # hairpin-dim-start also opens in_hairpin and allows hairpin-stop.
    st.step("hairpin-dim-start")
    assert st.in_hairpin is True
    for tok in ("quarter", "F", "4"):
        st.step(tok)
    assert hp_stop_id in st.allowed()[0]
    st.step("hairpin-stop")
    assert st.in_hairpin is False


def test_fsa_hairpin_state_resets_on_sys_and_preserves_on_copy():
    import data
    import grammar

    hp_stop_id = data.TOKEN_TO_ID["hairpin-stop"]

    st = grammar.PrefixState(strict=False)
    for tok in ("clef-G-2", "key+0", "time-4-4", "hairpin-cresc-start", "quarter", "C", "4"):
        st.step(tok)
    assert st.in_hairpin is True
    assert hp_stop_id in st.allowed()[0]

    # copy() preserves in_hairpin independently.
    cloned = st.copy()
    assert cloned.in_hairpin is True
    cloned.step("hairpin-stop")
    assert cloned.in_hairpin is False
    assert st.in_hairpin is True

    # <sys> (reset_system) deliberately preserves in_hairpin across system breaks.
    st.reset_system()
    assert st.in_hairpin is True
    for tok in ("clef-G-2", "key+0", "time-4-4", "quarter", "G", "4"):
        st.step(tok)
    assert hp_stop_id in st.allowed()[0]
    st.step("hairpin-stop")
    assert st.in_hairpin is False
    for tok in ("quarter", "A", "4"):
        st.step(tok)
    assert hp_stop_id not in st.allowed()[0]

    # Opt-out forbid_orphan_hairpin_stop=False permits GT-compatible multi-voice stops.
    st_gt = grammar.PrefixState(strict=False, forbid_orphan_hairpin_stop=False)
    for tok in ("clef-G-2", "key+0", "time-4-4", "quarter", "C", "4"):
        st_gt.step(tok)
    assert hp_stop_id in st_gt.allowed()[0]
    st_gt.step("hairpin-stop")
    assert st_gt.in_hairpin is False


def test_train_uni_v2_hairpin_tokens_receive_expr_token_loss_weight():
    import torch
    import data
    import train_uni_v2 as tv2

    assert "hairpin-" in tv2._EXPR_TOKEN_PREFIXES
    hp_toks = [t for t in data.VOCAB if t.startswith("hairpin-")]
    assert hp_toks == ["hairpin-cresc-start", "hairpin-dim-start", "hairpin-stop"]
    for tok in hp_toks:
        assert tv2._is_expr_token(tok), f"{tok} missing from _is_expr_token"

    weights = tv2.build_ce_token_weights(
        vocab_size=len(data.VOCAB),
        state_weight=1.0,
        expr_weight=1.75,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    for tok in hp_toks:
        tid = data.TOKEN_TO_ID[tok]
        assert float(weights[tid]) == 1.75
    # Non-expressive pitch/duration tokens remain unweighted (1.0).
    assert float(weights[data.TOKEN_TO_ID["quarter"]]) == 1.0
    assert float(weights[data.TOKEN_TO_ID["C"]]) == 1.0


def test_single_sys_orchestral_guard_suppresses_enigma_variations_sys():
    """Guard 1 positive: 23-part 1-system orchestral score (sys_count_pred=1.00) suppresses <sys> without boosting <eos>."""
    cfg = DF.DecodeGuardConfig()
    assert cfg.suppress_single_sys_orchestral is True
    assert cfg.needs_expected_sys_count is True

    st = DF.DecodeGuardState(cfg, expected_sys_count=1.00, expected_from_sys_count_pred=True)
    st.update("<schema:full>")
    for i in range(23):
        st.update("<part>")
        st.update("<staff-def>")
        st.update("clef-G-2")
        if i < 11:
            assert st.should_suppress_single_sys_orchestral() is False
        else:
            assert st.should_suppress_single_sys_orchestral() is True
    assert st.first_sys_header_staves == 23

    # Bar 1 completes with a barline: <sys> is strongly suppressed, <eos> is NOT boosted!
    st.update("quarter")
    st.update("C")
    st.update("4")
    st.update("bar")
    pens = st.logit_penalties(eos_id=2, sys_id=181)
    assert pens.get(181) == cfg.single_sys_orchestral_sys_penalty
    assert 2 not in pens
    assert st.single_sys_orchestral_suppressions == 1

    # copy() preserves orchestral header state for beam search
    st_clone = st.copy()
    assert st_clone.first_sys_header_staves == 23
    assert st_clone.should_suppress_single_sys_orchestral() is True

    # Also fires at the boundary sys_count_pred=1.15 with 12 staves via <staff> in bar 1
    st_edge = DF.DecodeGuardState(cfg, expected_sys_count=1.15, expected_from_sys_count_pred=True)
    for _ in range(11):
        st_edge.update("C")
        st_edge.update("<staff>")
    assert st_edge.cur_measure_staves == 12
    assert st_edge.should_suppress_single_sys_orchestral() is True


def test_single_sys_orchestral_guard_no_false_trigger_on_normal_or_multisys():
    """Guard 1 negative: normal 1-6 staff pages & multi-system orchestral scores are never affected."""
    cfg = DF.DecodeGuardConfig()

    # Normal 4-staff string quartet with sys_count_pred=1.00 -> NEVER fires
    st_quartet_1sys = DF.DecodeGuardState(cfg, expected_sys_count=1.00, expected_from_sys_count_pred=True)
    for _ in range(4):
        st_quartet_1sys.update("<part>")
        st_quartet_1sys.update("<staff-def>")
        st_quartet_1sys.update("clef-G-2")
    st_quartet_1sys.update("C")
    st_quartet_1sys.update("bar")
    assert st_quartet_1sys.should_suppress_single_sys_orchestral() is False
    assert 181 not in st_quartet_1sys.logit_penalties(eos_id=2, sys_id=181)

    # Normal 4-staff multi-system page with sys_count_pred=4.00 -> NEVER fires
    st_quartet_4sys = DF.DecodeGuardState(cfg, expected_sys_count=4.00, expected_from_sys_count_pred=True)
    for _ in range(4):
        st_quartet_4sys.update("<staff-def>")
        st_quartet_4sys.update("clef-G-2")
    assert st_quartet_4sys.should_suppress_single_sys_orchestral() is False

    # 23-part orchestral page with 2 systems (sys_count_pred=1.20 or 2.00 > 1.15) -> NEVER fires
    for pred_sys in (1.20, 2.00):
        st_orch_2sys = DF.DecodeGuardState(cfg, expected_sys_count=pred_sys, expected_from_sys_count_pred=True)
        for _ in range(23):
            st_orch_2sys.update("<part>")
            st_orch_2sys.update("<staff-def>")
        assert st_orch_2sys.should_suppress_single_sys_orchestral() is False
        assert 181 not in st_orch_2sys.logit_penalties(eos_id=2, sys_id=181)

    # Negative control (sys_count_pred < 0.5) or None -> NEVER fires
    for pred_sys in (None, 0.0, 0.2):
        st_nc = DF.DecodeGuardState(cfg, expected_sys_count=pred_sys, expected_from_sys_count_pred=True)
        for _ in range(16):
            st_nc.update("<staff-def>")
        assert st_nc.should_suppress_single_sys_orchestral() is False

    # Opt-out flag disables guard
    cfg_off = DF.DecodeGuardConfig(suppress_single_sys_orchestral=False)
    st_off = DF.DecodeGuardState(cfg_off, expected_sys_count=1.00, expected_from_sys_count_pred=True)
    for _ in range(23):
        st_off.update("<part>")
    assert st_off.should_suppress_single_sys_orchestral() is False


def _make_bar(label_pitch: str, idx: int, staves: int = 4) -> list[str]:
    """Build a genuinely distinct 4-part measure token list ending with 'bar'."""
    steps = ("C", "D", "E", "F", "G", "A", "B")
    durs = ("quarter", "eighth", "half", "16th")
    out: list[str] = []
    for s in range(staves):
        if s > 0:
            out.append("<staff>")
        out.extend(
            [
                durs[(idx // 7 + s) % len(durs)],
                label_pitch,
                str(2 + ((idx + s) % 5)),
                "eighth",
                steps[(idx * 3 + s) % 7],
                str(3 + ((idx // 3 + s) % 4)),
            ]
        )
    out.append("bar")
    return out


def test_trim_verbatim_tail_measure_loop_mozart_k421():
    """Guard 2 positive: trims verbatim m26-m31 == m19-m24 tail loop on truncated (no_eos) decode."""
    header = ["<schema:full>", "<staff-def>", "clef-G-2", "key-1", "time-4-4"]
    steps = ("C", "D", "E", "F", "G", "A", "B")
    # Build 25 distinct measures (m1..m25), then repeat m19..m24 (6 bars) as m26..m31 before max_len
    bars = [_make_bar(steps[i % 7], i, staves=4) for i in range(25)]
    dup_tail = [list(bars[18 + j]) for j in range(6)]  # m19..m24 copied verbatim as m26..m31
    toks = list(header)
    for b in bars + dup_tail:
        toks.extend(b)

    # Clean-EOS (truncated=False) MUST NOT trim when require_truncated=True (default)
    untouched, n_untouched = DF.trim_verbatim_tail_measure_loop(toks, truncated=False)
    assert n_untouched == 0
    assert untouched == toks

    # Truncated (no_eos=True) trims exactly the 6 verbatim duplicated tail measures (leaving m1..m25)
    trimmed, n_trimmed = DF.trim_verbatim_tail_measure_loop(toks, truncated=True)
    assert n_trimmed == 6
    expected = list(header)
    for b in bars:
        expected.extend(b)
    assert trimmed == expected
    assert trimmed[-1] == "bar"

    # Cross-system verbatim tail copy (<sys> + header + 5 repeated bars) also drops dangling <sys>
    sys1 = list(header)
    for b in bars[:6]:
        sys1.extend(b)
    sys2 = ["<sys>", "clef-G-2", "key-1", "time-4-4"]
    for b in bars[:5]:
        sys2.extend(b)
    cross_toks = sys1 + sys2 + ["quarter", "C"]  # plus dangling partial bar at max_len
    trimmed_cross, n_cross = DF.trim_verbatim_tail_measure_loop(cross_toks, truncated=True)
    assert n_cross == 5
    assert trimmed_cross == sys1
    assert trimmed_cross[-1] == "bar"


def test_trim_verbatim_tail_measure_loop_preserves_legitimate_repeats():
    """Guard 2 negative: legitimate 2-4 bar ostinatos and near-repeats (1-token diff) are NEVER pruned."""
    header = ["<schema:full>", "clef-G-2", "key+0", "time-4-4"]
    steps = ("C", "D", "E", "F", "G", "A", "B")

    # Legitimate 2-bar, 3-bar, and 4-bar repeats (even when truncated=True) -> NEVER pruned
    for ostinato_len in (2, 3, 4):
        prefix = [_make_bar(steps[i % 7], i, staves=2) for i in range(6)]
        ostinato = [_make_bar(steps[(i + 1) % 7], 50 + i, staves=2) for i in range(ostinato_len)]
        toks = list(header)
        for b in prefix + ostinato + ostinato:
            toks.extend(b)
        out, n_trim = DF.trim_verbatim_tail_measure_loop(toks, truncated=True)
        assert n_trim == 0, f"falsely trimmed {ostinato_len}-bar ostinato"
        assert out == toks

    # 6-bar tail that differs by 1 single pitch token -> NOT verbatim, NEVER pruned
    bars = [_make_bar(steps[i % 7], i, staves=2) for i in range(12)]
    almost_dup = [list(bars[6 + j]) for j in range(6)]
    almost_dup[3][1] = "B" if almost_dup[3][1] != "B" else "C"  # 1-token variation
    toks_diff = list(header)
    for b in bars + almost_dup:
        toks_diff.extend(b)
    out_diff, n_diff = DF.trim_verbatim_tail_measure_loop(toks_diff, truncated=True)
    assert n_diff == 0
    assert out_diff == toks_diff


# ---------------------------------------------------------------------------
# Surgical Bucket C Fix (single-multirest autopsy: iter32..iter34_4k)
# ---------------------------------------------------------------------------


def test_post_multirest_penalizes_empty_bar_and_does_not_disarm():
    """Empty `bar` (or `voice-1 bar`) right after `<multirest> multirest-4 bar`
    is penalized and must NOT disarm `just_closed_multirest`."""
    cfg = DF.DecodeGuardConfig(suppress_post_multirest_bar_rest=True)
    st = DF.DecodeGuardState(cfg)
    for tok in ("<schema:full>", "<staff-def>", "clef-G-2", "key+0", "time-4-4", "<multirest>", "multirest-4", "bar"):
        st.update(tok)

    assert st.just_closed_multirest is True
    assert st.should_suppress_post_multirest_bar_rest() is True
    pens = st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, barline_ids=(20, 21))
    assert pens[10] == 50.0
    assert pens[11] == 50.0
    assert pens[20] == 50.0
    assert pens[21] == 50.0

    # Even if an empty `bar` slips through, it MUST NOT disarm `just_closed_multirest`.
    st.update("bar")
    assert st.just_closed_multirest is True
    assert st.should_suppress_post_multirest_bar_rest() is True
    pens_after_empty = st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, barline_ids=(20,))
    assert pens_after_empty[10] == 50.0
    assert pens_after_empty[11] == 50.0
    assert pens_after_empty[20] == 50.0

    # `voice-1 bar` (no note/chord/clef/key/time) also does NOT disarm.
    st.update("voice-1")
    st.update("bar")
    assert st.just_closed_multirest is True
    assert st.should_suppress_post_multirest_bar_rest() is True


def test_post_multirest_penalizes_explicit_rest_and_does_not_disarm():
    """Explicit `rest` after `<multirest> multirest-4 bar` is penalized and must NOT disarm `just_closed_multirest`."""
    cfg = DF.DecodeGuardConfig(suppress_post_multirest_bar_rest=True)
    st = DF.DecodeGuardState(cfg)
    for tok in ("clef-G-2", "key+0", "time-4-4", "<multirest>", "multirest-4", "bar"):
        st.update(tok)

    assert st.just_closed_multirest is True
    pens = st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, barline_ids=(20,))
    assert pens[11] == 50.0

    # Even if explicit `rest` tokens slip through, they MUST NOT disarm `just_closed_multirest`.
    for tok in ("quarter", "rest", "quarter", "rest"):
        st.update(tok)
        assert st.just_closed_multirest is True
        assert st.should_suppress_post_multirest_bar_rest() is True
    st.update("bar")
    assert st.just_closed_multirest is True
    assert st.should_suppress_post_multirest_bar_rest() is True
    pens2 = st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, barline_ids=(20,))
    assert pens2[10] == 50.0
    assert pens2[11] == 50.0
    assert pens2[20] == 50.0


def test_post_multirest_disarms_on_pitched_note_chord_multirest_or_sys():
    """Pitched note, unpitched note, `<chord>`, new `<multirest>`, or `<sys>` DOES disarm `just_closed_multirest`."""
    cfg = DF.DecodeGuardConfig(suppress_post_multirest_bar_rest=True)
    base = DF.DecodeGuardState(cfg)
    for tok in ("clef-G-2", "key+0", "time-4-4", "<multirest>", "multirest-4", "bar"):
        base.update(tok)
    assert base.just_closed_multirest is True

    # 1. Pitched note disarms immediately; closing `bar` is no longer penalized.
    st_pitch = base.copy()
    st_pitch.update("quarter")
    assert st_pitch.just_closed_multirest is True
    st_pitch.update("C")
    assert st_pitch.just_closed_multirest is False
    assert st_pitch.should_suppress_post_multirest_bar_rest() is False
    assert st_pitch.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, barline_ids=(20,)) == {}

    # 2. Unpitched note disarms.
    st_unp = base.copy()
    st_unp.update("unpitched")
    assert st_unp.just_closed_multirest is False

    # 3. `<chord>` disarms.
    st_chord = base.copy()
    st_chord.update("<chord>")
    assert st_chord.just_closed_multirest is False

    # 4. New `<multirest>` disarms until it closes on `bar`.
    st_mr = base.copy()
    st_mr.update("<multirest>")
    assert st_mr.just_closed_multirest is False
    st_mr.update("multirest-2")
    st_mr.update("bar")
    assert st_mr.just_closed_multirest is True

    # 5. `<sys>` disarms cleanly.
    st_sys = base.copy()
    st_sys.update("<sys>")
    assert st_sys.just_closed_multirest is False
    assert st_sys.should_suppress_post_multirest_bar_rest() is False
    assert st_sys.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, barline_ids=(20,)) == {}


def test_final_system_consec_rest_bar_loop_suppresses_rests_without_forcing_eos():
    """On the final system (`emitted_systems >= round(expected_sys_count)`), hitting
    `max_consec_rest_bars` heavily suppresses rest/bar-rest/empty-bar continuation
    without hard-forcing `<eos>` over remaining pitched notes (e.g. m15..m16)."""
    cfg = DF.DecodeGuardConfig(max_consec_rest_bars=8, consec_rest_loop_break_boost=30.0)
    st = DF.DecodeGuardState(cfg, expected_sys_count=2.0, expected_from_sys_count_pred=True)
    # System 1 + <sys> -> now on System 2 (final system)
    for tok in ("clef-G-2", "quarter", "C", "4", "bar", "<sys>", "clef-G-2"):
        st.update(tok)
    assert st.emitted_systems == 2

    # 8 consecutive pure-rest bars on final system
    for _ in range(8):
        st.update("bar-rest")
        st.update("bar")
    assert st.consecutive_pure_rest_bars == 8
    assert st.should_break_consec_rest_bar_loop() is True

    # At cap (8): heavily suppress bar-rest, explicit rest, and empty bar; do NOT force <eos>!
    pens8 = st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, barline_ids=(20,), sys_id=3)
    assert 2 not in pens8
    assert 3 not in pens8
    assert pens8[10] >= 30.0
    assert pens8[11] >= 30.0
    assert pens8[20] >= 30.0

    # Resuming a pitched bar (`voice-1`, `quarter`) keeps suppressing rest/empty-bar mid-bar without forcing <eos>.
    st_resume = st.copy()
    st_resume.update("voice-1")
    pens_mid = st_resume.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, barline_ids=(20,), sys_id=3)
    assert 2 not in pens_mid
    assert pens_mid[10] >= 30.0
    assert pens_mid[11] >= 30.0
    assert pens_mid[20] >= 30.0
    # Once pitched note `C` is emitted, counter resets and all penalties clear.
    st_resume.update("quarter")
    st_resume.update("C")
    st_resume.update("4")
    assert st_resume.consecutive_pure_rest_bars == 0
    assert st_resume.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, barline_ids=(20,), sys_id=3) == {}

    # If pure-rest bars STILL exceed cap by >= 2 bars (10 >= 8 + 2), apply only a mild secondary <eos> nudge.
    for _ in range(2):
        st.update("bar-rest")
        st.update("bar")
    assert st.consecutive_pure_rest_bars == 10
    pens10 = st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, barline_ids=(20,), sys_id=3)
    assert pens10[10] >= 30.0
    assert pens10[11] >= 30.0
    assert pens10[20] >= 30.0
    assert pens10[2] == -6.0
    assert pens10[2] > -30.0

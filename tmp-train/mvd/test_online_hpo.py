"""CPU unit tests for OnlineHPOController and train_uni_v2 Online HPO integration."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import hpo_doremi_buckets as hpo_doremi
import online_hpo
import train_uni_v2 as tv2


def test_online_hpo_doremi_bucket_update_and_variance_v5_floors_caps(tmp_path: Path) -> None:
    log_path = tmp_path / "online_hpo_log.jsonl"
    ctrl = online_hpo.OnlineHPOController(
        bucket_weights=dict(hpo_doremi.V14_ITER30_WEIGHTS),
        arms="buckets",
        eta=0.5,
        log_path=log_path,
    )

    # Extreme adversarial per-bucket losses trying to crush floors and blow past caps.
    extreme_losses = {
        "legacy_printed": 0.01,
        "non_musescore_engraved": 0.02,
        "orchestral_8plus": 4.50,
        "printed_tails_perc_tab": 0.01,
        "pre_engraved": 0.01,
        "real_hw_archival": 0.00,   # must stay >= 0.09
        "real_hw_pseudo": 25.00,    # must stay <= 0.15
        "synth_hw_8plus": 0.01,
        "synth_hw_3plus": 50.00,    # must stay <= 0.30
        "synth_hw_1_2": 0.01,
        "neg_control": 0.00,        # must stay >= 0.03
    }

    res = ctrl.step(step=1000, val_loss=1.25, bucket_val_losses=extreme_losses)
    w = res["bucket_weights"]
    assert res["bucket_compliance"] is True
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w["real_hw_archival"] >= 0.09 - 1e-9
    assert w["real_hw_archival"] <= 0.14 + 1e-9
    assert w["neg_control"] >= 0.03 - 1e-9
    assert w["neg_control"] <= 0.04 + 1e-9
    assert w["real_hw_pseudo"] <= 0.15 + 1e-9
    for b, val in w.items():
        assert 0.02 - 1e-9 <= val <= 0.30 + 1e-9, f"Bucket {b}={val} out of bounds"

    # High-loss orchestral_8plus should move up relative to initial 0.060.
    assert w["orchestral_8plus"] > hpo_doremi.V14_ITER30_WEIGHTS["orchestral_8plus"]

    # Verify JSONL audit log written cleanly.
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["step"] == 1000
    assert rec["bucket_compliance"] is True

    # Verify apply_bucket_weights_to_sampler updates an ArchivalStratifiedFullPageSampler in-place.
    fake_pairs = [
        {"image": f"p_{i}.png", "domain": "printed", "bekerns": ["4c"]}
        for i in range(4)
    ] + [
        {"image": f"hw_{i}.png", "domain": "real_hw_archival", "bekerns": ["4c"]}
        for i in range(4)
    ] + [
        {"image": f"nc_{i}.png", "domain": "neg_control", "bekerns": []}
        for i in range(4)
    ]
    sampler = tv2.ArchivalStratifiedFullPageSampler(fake_pairs, preset="v14_iter30")
    active = online_hpo.apply_bucket_weights_to_sampler(sampler, w)
    assert abs(sum(active.values()) - 1.0) < 1e-9
    assert sampler.raw_weights["real_hw_archival"] == pytest.approx(w["real_hw_archival"])
    assert sampler.raw_weights["neg_control"] == pytest.approx(w["neg_control"])


def test_online_hpo_perturb_and_keep_accepts_improvement_and_rolls_back_regression(tmp_path: Path) -> None:
    log_path = tmp_path / "online_hpo_log.jsonl"
    ctrl = online_hpo.OnlineHPOController(
        initial_knobs={
            "kd_alpha": 0.20,
            "aug_prob": 0.65,
            "tok_dropout": 0.10,
            "lr_mult": 1.00,
        },
        arms="kd_alpha,aug_prob,tok_dropout,lr_mult",
        tol=0.005,
        log_path=log_path,
    )

    # Step 1000: baseline init -> proposes first arm (kd_alpha: 0.20 -> 0.25).
    r1 = ctrl.step(step=1000, val_loss=2.00)
    assert r1["prev_trial_verdict"] == "baseline_init"
    t1 = r1["next_trial"]
    assert t1 is not None
    assert t1["arm"] == "kd_alpha"
    assert t1["pre_value"] == pytest.approx(0.20)
    assert t1["trial_value"] == pytest.approx(0.25)
    assert ctrl.knobs["kd_alpha"] == pytest.approx(0.25)

    # Step 2000: val loss IMPROVES (2.00 -> 1.90, delta=-0.10 < -tol) -> KEEP kd_alpha=0.25!
    r2 = ctrl.step(step=2000, val_loss=1.90)
    assert r2["prev_trial_verdict"] == "keep"
    assert r2["prev_trial"]["arm"] == "kd_alpha"
    assert r2["prev_trial"]["final_value"] == pytest.approx(0.25)
    assert r2["prev_trial"]["reward"] > 0.0
    assert ctrl.knobs["kd_alpha"] == pytest.approx(0.25)
    assert ctrl.arm_stats["kd_alpha"]["keeps"] == 1
    assert ctrl.arm_stats["kd_alpha"]["total_reward"] > 0.0

    # Next trial proposed on second unpulled arm: aug_prob (0.65 -> 0.70).
    t2 = r2["next_trial"]
    assert t2 is not None
    assert t2["arm"] == "aug_prob"
    assert t2["pre_value"] == pytest.approx(0.65)
    assert t2["trial_value"] == pytest.approx(0.70)
    assert ctrl.knobs["aug_prob"] == pytest.approx(0.70)

    # Step 3000: val loss REGRESSES (1.90 -> 2.02, delta=+0.12 > +tol) -> ROLL BACK aug_prob to 0.65!
    r3 = ctrl.step(step=3000, val_loss=2.02)
    assert r3["prev_trial_verdict"] == "rollback"
    assert r3["prev_trial"]["arm"] == "aug_prob"
    assert r3["prev_trial"]["final_value"] == pytest.approx(0.65)
    assert r3["prev_trial"]["reward"] < 0.0
    assert ctrl.knobs["aug_prob"] == pytest.approx(0.65)
    assert ctrl.arm_stats["aug_prob"]["rollbacks"] == 1
    assert ctrl.arm_stats["aug_prob"]["total_reward"] < 0.0
    # Direction flipped and step scale damped after rollback.
    assert ctrl.arm_stats["aug_prob"]["last_direction"] == -1
    assert ctrl.arm_stats["aug_prob"]["step_scale"] < 1.0

    # All knobs must remain strictly inside their configured safe bounds.
    for k, (lo, hi) in online_hpo.DEFAULT_KNOB_BOUNDS.items():
        assert lo <= ctrl.knobs[k] <= hi

    # Audit log has 3 lines with full verdict + knob history.
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert [json.loads(ln)["prev_trial_verdict"] for ln in lines] == [
        "baseline_init",
        "keep",
        "rollback",
    ]


def test_online_hpo_freezes_lr_mult_during_wsd_cooldown() -> None:
    # Case 1: Only lr_mult enabled -> in_cooldown=True must propose NO trial and leave lr_mult frozen.
    ctrl_lr_only = online_hpo.OnlineHPOController(
        initial_knobs={"lr_mult": 1.05},
        arms="lr_mult",
    )
    r_cool = ctrl_lr_only.step(step=18000, val_loss=1.50, in_cooldown=True)
    assert r_cool["next_trial"] is None
    assert ctrl_lr_only.knobs["lr_mult"] == pytest.approx(1.05)

    # Case 2: All continuous arms enabled -> in_cooldown=True must NEVER select lr_mult across many steps.
    ctrl_all = online_hpo.OnlineHPOController(
        initial_knobs={
            "kd_alpha": 0.20,
            "aug_prob": 0.65,
            "tok_dropout": 0.10,
            "lr_mult": 1.00,
        },
        arms="kd_alpha,aug_prob,tok_dropout,lr_mult",
    )
    for i in range(1, 10):
        res = ctrl_all.step(step=15000 + i * 500, val_loss=1.50 - 0.02 * i, in_cooldown=True)
        nt = res["next_trial"]
        assert nt is not None
        assert nt["arm"] != "lr_mult"
        assert ctrl_all.knobs["lr_mult"] == pytest.approx(1.00)


def test_online_hpo_state_dict_resume_exactness() -> None:
    ctrl_a = online_hpo.OnlineHPOController(
        bucket_weights=dict(hpo_doremi.V14_ITER30_WEIGHTS),
        initial_knobs={"kd_alpha": 0.20, "aug_prob": 0.65, "tok_dropout": 0.10, "lr_mult": 1.00},
        arms="buckets,kd_alpha,aug_prob,tok_dropout,lr_mult",
        eta=0.35,
    )
    losses_1 = {"orchestral_8plus": 1.4, "synth_hw_3plus": 0.6, "real_hw_archival": 1.2}
    losses_2 = {"orchestral_8plus": 1.1, "synth_hw_3plus": 0.7, "real_hw_archival": 1.5}
    losses_3 = {"orchestral_8plus": 0.9, "synth_hw_3plus": 0.8, "real_hw_archival": 1.3}

    ctrl_a.step(step=1000, val_loss=2.00, bucket_val_losses=losses_1)
    ctrl_a.step(step=2000, val_loss=1.92, bucket_val_losses=losses_2)

    # Snapshot state and restore into a fresh controller.
    snap = ctrl_a.state_dict()
    ctrl_b = online_hpo.OnlineHPOController()
    ctrl_b.load_state_dict(snap)

    # Run identical subsequent steps on both controllers -> must be bit-identical!
    res_a = ctrl_a.step(step=3000, val_loss=1.97, bucket_val_losses=losses_3, in_cooldown=False)
    res_b = ctrl_b.step(step=3000, val_loss=1.97, bucket_val_losses=losses_3, in_cooldown=False)

    assert res_a["prev_trial_verdict"] == res_b["prev_trial_verdict"]
    assert res_a["prev_trial"] == res_b["prev_trial"]
    assert res_a["next_trial"] == res_b["next_trial"]
    assert res_a["knobs"] == res_b["knobs"]
    assert res_a["bucket_weights"] == res_b["bucket_weights"]
    assert ctrl_a.state_dict() == ctrl_b.state_dict()


def test_train_uni_v2_cli_online_hpo_args_and_dry_run_smoke(tmp_path: Path) -> None:
    parser = tv2.build_arg_parser()

    # Default: off (0) so existing runs remain bit-identical.
    defaults = parser.parse_args([])
    assert defaults.online_hpo_every == 0
    assert defaults.online_hpo_eta == pytest.approx(0.35)
    assert defaults.online_hpo_arms == "buckets,kd_alpha,aug_prob,tok_dropout,lr_mult"

    # Explicit overrides.
    custom = parser.parse_args([
        "--online-hpo-every", "1000",
        "--online-hpo-eta", "0.25",
        "--online-hpo-arms", "buckets,aug_prob,tok_dropout",
    ])
    assert custom.online_hpo_every == 1000
    assert custom.online_hpo_eta == pytest.approx(0.25)
    assert custom.online_hpo_arms == "buckets,aug_prob,tok_dropout"

    # End-to-end CPU dry-run smoke test through train_uni_v2.run_train_v2!
    # (--dry-run caps steps to 2; --online-hpo-every 1 exercises both baseline_init and trial eval.)
    smoke_args = parser.parse_args([
        "--preset", "tiny",
        "--dry-run",
        "--device", "cpu",
        "--steps", "2",
        "--batch-size", "1",
        "--grad-accum", "1",
        "--seq-len", "16",
        "--eval-every", "0",
        "--log-every", "1",
        "--online-hpo-every", "1",
        "--online-hpo-eta", "0.35",
        "--out-dir", str(tmp_path / "smoke_out"),
    ])
    out = tv2.run_train_v2(smoke_args)
    assert out["steps"] == 2
    assert len(out["history"]) == 2


def test_online_hpo_doremi_six_domain_boost_on_weak_domains(tmp_path: Path) -> None:
    ctrl = online_hpo.OnlineHPOController(
        domain_weights=dict(online_hpo.DEFAULT_DOMAIN_WEIGHTS),
        arms="buckets",
        eta=0.45,
        out_dir=tmp_path,
    )
    domain_losses = {
        "printed": 0.40,
        "non_musescore_engraved": 2.10,  # weak domain -> must boost
        "hw_sim": 0.90,
        "real_hw_gold": 2.40,            # weak domain -> must boost
        "real_hw_pseudo": 1.00,
        "pre_engraved": 0.75,
    }
    res = ctrl.step(step=1000, val_loss=1.25, domain_val_losses=domain_losses)
    w = res["domain_weights"]

    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w["non_musescore_engraved"] > online_hpo.DEFAULT_DOMAIN_WEIGHTS["non_musescore_engraved"]
    assert w["real_hw_gold"] > online_hpo.DEFAULT_DOMAIN_WEIGHTS["real_hw_gold"]
    assert w["printed"] < online_hpo.DEFAULT_DOMAIN_WEIGHTS["printed"]
    # Strong domain must not be starved below floor.
    for d, (lo, hi) in online_hpo.DEFAULT_DOMAIN_BOUNDS.items():
        assert lo - 1e-9 <= w[d] <= hi + 1e-9

    hist_file = tmp_path / online_hpo.DEFAULT_HISTORY_FILENAME
    assert hist_file.is_file()
    rec = json.loads(hist_file.read_text(encoding="utf-8").strip().splitlines()[0])
    assert "domain_updates" in rec
    assert rec["domain_updates"]["real_hw_gold"]["delta"] > 0.0


def test_online_hpo_lr_mult_adapts_to_slope_plateau_and_instability() -> None:
    ctrl = online_hpo.OnlineHPOController(
        initial_knobs={"lr_mult": 1.00},
        arms="lr_mult",
        enable_bandit=False,
        tol=0.005,
    )
    # Step 1000: baseline.
    ctrl.step(step=1000, val_loss=2.00)
    assert ctrl.knobs["lr_mult"] == pytest.approx(1.00)

    # Step 2000: val loss rises -> smooth backoff.
    r_rise = ctrl.step(step=2000, val_loss=2.12)
    assert r_rise["knob_updates"]["lr_mult"]["reason"] == "val_loss_rose_backoff"
    assert ctrl.knobs["lr_mult"] < 1.00
    assert abs(r_rise["knob_updates"]["lr_mult"]["delta"]) <= online_hpo.DEFAULT_KNOB_MAX_DELTAS["lr_mult"] + 1e-9

    # Step 3000: val loss plateaus -> gentle backoff.
    prev_lr = ctrl.knobs["lr_mult"]
    r_plat = ctrl.step(step=3000, val_loss=2.122)
    assert r_plat["knob_updates"]["lr_mult"]["reason"] == "val_loss_plateau_backoff"
    assert ctrl.knobs["lr_mult"] < prev_lr

    # Step 4000: strictly improving with low variance -> slight nudge up.
    prev_lr = ctrl.knobs["lr_mult"]
    r_imp = ctrl.step(step=4000, val_loss=1.95, loss_std=0.05, grad_norm=1.2)
    assert r_imp["knob_updates"]["lr_mult"]["reason"] == "val_loss_improving_nudge"
    assert ctrl.knobs["lr_mult"] > prev_lr

    # Step 5000: grad_norm spike -> instability backoff even if val_loss fell.
    prev_lr = ctrl.knobs["lr_mult"]
    r_instab = ctrl.step(step=5000, val_loss=1.90, grad_norm=12.5)
    assert r_instab["knob_updates"]["lr_mult"]["reason"] == "instability_backoff"
    assert ctrl.knobs["lr_mult"] < prev_lr


def test_online_hpo_anti_overfit_dropout_and_tok_dropout_closed_loop() -> None:
    ctrl = online_hpo.OnlineHPOController(
        initial_knobs={"dropout": 0.10, "tok_dropout": 0.06},
        arms="dropout,tok_dropout",
        enable_bandit=False,
    )
    # Widening train-val gap (val=1.60, train=1.10 -> gap=0.50 > 0.25) -> bump both UP.
    r_over = ctrl.step(step=1000, val_loss=1.60, train_loss=1.10)
    assert r_over["knob_updates"]["dropout"]["reason"] == "overfit_gap_widened"
    assert r_over["knob_updates"]["tok_dropout"]["reason"] == "overfit_gap_widened"
    assert ctrl.knobs["dropout"] > 0.10
    assert ctrl.knobs["tok_dropout"] > 0.06

    # Underfitting: val_loss decreasing with tiny train-val gap (gap=0.01 < 0.05) -> relax both DOWN.
    d_before = ctrl.knobs["dropout"]
    td_before = ctrl.knobs["tok_dropout"]
    r_under = ctrl.step(step=2000, val_loss=1.45, train_loss=1.44)
    assert r_under["knob_updates"]["dropout"]["reason"] == "underfit_low_gap_relax"
    assert r_under["knob_updates"]["tok_dropout"]["reason"] == "underfit_low_gap_relax"
    assert ctrl.knobs["dropout"] < d_before
    assert ctrl.knobs["tok_dropout"] < td_before


def test_online_hpo_kd_prob_label_smoothing_and_jit_degrade_prob() -> None:
    ctrl = online_hpo.OnlineHPOController(
        initial_knobs={
            "kd_prob": 0.45,
            "label_smoothing": 0.03,
            "online_rust_degrade_prob": 0.50,
        },
        arms="kd_prob,label_smoothing,online_rust_degrade_prob",
        enable_bandit=False,
    )

    # 1. Teacher leads student (val=1.80 > teacher=1.40), high overconfidence (val_nll=2.20 vs train=1.50),
    #    photo lags clean (photo=1.95 > clean=1.55) -> all 3 bump UP!
    r1 = ctrl.step(
        step=1000,
        val_loss=1.80,
        train_loss=1.50,
        teacher_loss=1.40,
        val_nll=2.20,
        clean_val_loss=1.55,
        photo_val_loss=1.95,
        kd_active=True,
    )
    assert r1["knob_updates"]["kd_prob"]["reason"] == "teacher_leads_boost_kd"
    assert ctrl.knobs["kd_prob"] > 0.45
    assert r1["knob_updates"]["label_smoothing"]["reason"] == "overconfidence_increase_ls"
    assert ctrl.knobs["label_smoothing"] > 0.03
    assert r1["knob_updates"]["online_rust_degrade_prob"]["reason"] == "photo_lags_clean_increase_degrade"
    assert ctrl.knobs["online_rust_degrade_prob"] > 0.50

    # 2. Student surpasses teacher (val=1.20 < teacher=1.50), low overconfidence gap (0.01),
    #    clean lags photo (clean=1.40 > photo=1.15) -> all 3 taper DOWN!
    kp_b, ls_b, dp_b = (
        ctrl.knobs["kd_prob"],
        ctrl.knobs["label_smoothing"],
        ctrl.knobs["online_rust_degrade_prob"],
    )
    r2 = ctrl.step(
        step=2000,
        val_loss=1.20,
        teacher_loss=1.50,
        overconfidence_gap=0.01,
        clean_val_loss=1.40,
        photo_val_loss=1.15,
        kd_active=True,
    )
    assert r2["knob_updates"]["kd_prob"]["reason"] == "student_surpasses_teacher_taper_kd"
    assert ctrl.knobs["kd_prob"] < kp_b
    assert r2["knob_updates"]["label_smoothing"]["reason"] == "well_calibrated_relax_ls"
    assert ctrl.knobs["label_smoothing"] < ls_b
    assert r2["knob_updates"]["online_rust_degrade_prob"]["reason"] == "clean_lags_photo_decrease_degrade"
    assert ctrl.knobs["online_rust_degrade_prob"] < dp_b

    # 3. When kd_active=False, kd_prob stays untouched.
    kp_frozen = ctrl.knobs["kd_prob"]
    ctrl.step(step=3000, val_loss=1.15, teacher_loss=0.50, kd_active=False)
    assert ctrl.knobs["kd_prob"] == pytest.approx(kp_frozen)


def test_online_hpo_strict_safety_clamps_and_max_step_deltas() -> None:
    ctrl = online_hpo.OnlineHPOController(
        arms="all",
        enable_bandit=False,
    )
    # Hammer upward for 25 steps.
    for i in range(1, 26):
        prev_knobs = dict(ctrl.knobs)
        ctrl.step(
            step=i * 1000,
            val_loss=2.50 - 0.05 * i,
            train_loss=0.20,
            teacher_loss=0.10,
            overconfidence_gap=1.50,
            clean_val_loss=0.50,
            photo_val_loss=3.00,
        )
        for k, (lo, hi) in online_hpo.DEFAULT_KNOB_BOUNDS.items():
            assert lo - 1e-9 <= ctrl.knobs[k] <= hi + 1e-9, f"{k}={ctrl.knobs[k]} violated [{lo}, {hi}]"
            max_d = online_hpo.DEFAULT_KNOB_MAX_DELTAS[k]
            assert abs(ctrl.knobs[k] - prev_knobs[k]) <= max_d + 1e-9, f"{k} step delta exceeded {max_d}"

    # Verify upper clamps reached cleanly.
    assert ctrl.knobs["lr_mult"] == pytest.approx(1.30)
    assert ctrl.knobs["dropout"] == pytest.approx(0.20)
    assert ctrl.knobs["tok_dropout"] == pytest.approx(0.12)
    assert ctrl.knobs["kd_prob"] == pytest.approx(0.65)
    assert ctrl.knobs["label_smoothing"] == pytest.approx(0.06)
    assert ctrl.knobs["online_rust_degrade_prob"] == pytest.approx(0.65)

    # Hammer downward for 30 steps.
    for i in range(1, 31):
        prev_knobs = dict(ctrl.knobs)
        ctrl.step(
            step=(25 + i) * 1000,
            val_loss=2.00 + 0.10 * i,
            teacher_loss=9.90,
            overconfidence_gap=0.00,
            clean_val_loss=3.00,
            photo_val_loss=0.50,
            grad_norm=20.0,
        )
        for k, (lo, hi) in online_hpo.DEFAULT_KNOB_BOUNDS.items():
            assert lo - 1e-9 <= ctrl.knobs[k] <= hi + 1e-9
            max_d = online_hpo.DEFAULT_KNOB_MAX_DELTAS[k]
            assert abs(ctrl.knobs[k] - prev_knobs[k]) <= max_d + 1e-9

    assert ctrl.knobs["lr_mult"] == pytest.approx(0.70)
    assert ctrl.knobs["kd_prob"] == pytest.approx(0.20)
    assert ctrl.knobs["online_rust_degrade_prob"] == pytest.approx(0.35)


def test_online_hpo_live_object_updates_jsonl_and_stdout_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import types
    import torch.nn as nn

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.drop_active = nn.Dropout(p=0.10)
            self.drop_zero = nn.Dropout(p=0.0)
            self.cfg = types.SimpleNamespace(
                dropout=0.10,
                tok_dropout=0.08,
                label_smoothing=0.03,
                kd_prob=0.45,
            )

    class _DummyOptimizer:
        def __init__(self, lr: float) -> None:
            self.param_groups = [{"lr": lr}]
            self.lr_mult = 1.0

    class _DummyDataset:
        def __init__(self) -> None:
            self.online_rust_degrade_prob = 0.50
            self.aug_prob = 0.65

    class _DummySampler:
        def __init__(self) -> None:
            self.raw_weights = dict(online_hpo.DEFAULT_DOMAIN_WEIGHTS)
            self.active_weights = dict(online_hpo.DEFAULT_DOMAIN_WEIGHTS)
            self.buckets = {k: [0, 1] for k in online_hpo.DEFAULT_DOMAIN_WEIGHTS}
            self.finalized = 0

        def _finalize_epoch_size(self) -> None:
            self.finalized += 1

    model = _DummyModel()
    opt = _DummyOptimizer(lr=1e-3)
    ds = _DummyDataset()
    sampler = _DummySampler()

    ctrl = online_hpo.OnlineHPOController(
        domain_weights=dict(online_hpo.DEFAULT_DOMAIN_WEIGHTS),
        arms="all",
        out_dir=tmp_path,
        enable_bandit=False,
        verbose=True,
    )

    ctrl.step(step=1000, val_loss=2.00, optimizer=opt, model=model, dataset=ds, sampler=sampler)
    res = ctrl.step(
        step=2000,
        val_loss=2.15,
        train_loss=1.50,
        teacher_loss=1.40,
        val_nll=2.30,
        clean_val_loss=1.50,
        photo_val_loss=1.95,
        domain_val_losses={
            "printed": 0.5,
            "non_musescore_engraved": 2.2,
            "hw_sim": 1.0,
            "real_hw_gold": 2.5,
            "real_hw_pseudo": 1.1,
            "pre_engraved": 0.9,
        },
        optimizer=opt,
        model=model,
        dataset=ds,
        sampler=sampler,
    )

    # Optimizer LR scaled accurately by lr_mult without double-compounding.
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3 * ctrl.knobs["lr_mult"])
    assert opt.lr_mult == pytest.approx(ctrl.knobs["lr_mult"])

    # Model active Dropout updated, Dropout(0.0) left untouched, cfg fields updated.
    assert model.drop_active.p == pytest.approx(ctrl.knobs["dropout"])
    assert model.drop_zero.p == pytest.approx(0.0)
    assert model.cfg.dropout == pytest.approx(ctrl.knobs["dropout"])
    assert model.cfg.tok_dropout == pytest.approx(ctrl.knobs["tok_dropout"])
    assert model.cfg.label_smoothing == pytest.approx(ctrl.knobs["label_smoothing"])
    assert model.cfg.kd_prob == pytest.approx(ctrl.knobs["kd_prob"])

    # Dataset & sampler updated live.
    assert ds.online_rust_degrade_prob == pytest.approx(ctrl.knobs["online_rust_degrade_prob"])
    assert sampler.finalized >= 1
    assert sampler.active_weights["real_hw_gold"] == pytest.approx(ctrl.domain_weights["real_hw_gold"])

    # JSONL history written to online_hpo_history.jsonl.
    hist_path = tmp_path / "online_hpo_history.jsonl"
    lines = hist_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec2 = json.loads(lines[1])
    assert "knob_updates" in rec2 and len(rec2["knob_updates"]) >= 5
    assert "summary" in rec2 and "->" in rec2["summary"]

    # Concise stdout summary emitted when verbose=True.
    captured = capsys.readouterr().out
    assert "[OnlineHPO @ step 2000]" in captured
    assert "->" in captured
    assert res["summary"] in captured


def test_online_hpo_loads_legacy_v1_state_dict() -> None:
    legacy_v1_state = {
        "version": 1,
        "arms": ["buckets", "kd_alpha", "aug_prob", "tok_dropout", "lr_mult"],
        "eta": 0.35,
        "damping": 0.0,
        "tol": 1e-3,
        "ucb_c": 0.25,
        "fix_neg_control": False,
        "projection": "kl",
        "knob_bounds": {
            "kd_alpha": [0.05, 0.35],
            "aug_prob": [0.50, 0.80],
            "tok_dropout": [0.06, 0.16],
            "lr_mult": [0.75, 1.25],
        },
        "knob_steps": {"kd_alpha": 0.05, "aug_prob": 0.05, "tok_dropout": 0.02, "lr_mult": 0.10},
        "bucket_weights": dict(hpo_doremi.V14_ITER30_WEIGHTS),
        "knobs": {"kd_alpha": 0.25, "aug_prob": 0.65, "tok_dropout": 0.10, "lr_mult": 1.00},
        "arm_stats": {
            arm: {
                "pulls": 1,
                "keeps": 1,
                "rollbacks": 0,
                "neutrals": 0,
                "total_reward": 0.1,
                "last_direction": 1,
                "step_scale": 1.0,
            }
            for arm in ("kd_alpha", "aug_prob", "tok_dropout", "lr_mult")
        },
        "total_pulls": 4,
        "step_count": 4,
        "last_step": 4000,
        "last_val_loss": 1.75,
        "active_trial": None,
    }
    ctrl = online_hpo.OnlineHPOController()
    ctrl.load_state_dict(legacy_v1_state)
    assert ctrl.step_count == 4
    assert ctrl.knobs["kd_alpha"] == pytest.approx(0.25)
    assert ctrl.last_val_loss == pytest.approx(1.75)
    # Can seamlessly step forward after loading v1 state.
    res = ctrl.step(step=5000, val_loss=1.70)
    assert res["step"] == 5000


def test_v15_iter38_bounds_and_partial_variance_v5_lookup() -> None:
    """v15_iter38 real_hw_3plus/real_hw_1_2 use VARIANCE_V5_BUCKET_BOUNDS & partial lookup keeps known caps/floors."""
    assert hpo_doremi.VARIANCE_V5_BUCKET_BOUNDS["real_hw_3plus"] == (0.06, 0.25)
    assert hpo_doremi.VARIANCE_V5_BUCKET_BOUNDS["real_hw_1_2"] == (0.03, 0.10)

    ctrl = online_hpo.OnlineHPOController(
        bucket_weights=dict(tv2.STRATIFIED_FULLPAGE_WEIGHTS_V15_ITER38),
        arms="buckets",
        eta=0.5,
    )
    adversarial_losses = {
        "legacy_printed": 0.01,
        "non_musescore_engraved": 0.01,
        "orchestral_8plus": 0.01,
        "printed_tails_perc_tab": 0.01,
        "pre_engraved": 0.01,
        "real_hw_3plus": 0.00,      # floor >= 0.06 (must NOT fall back to 0.04)
        "real_hw_1_2": 20.00,       # cap <= 0.10
        "real_hw_pseudo": 20.00,    # cap <= 0.15
        "synth_hw_8plus": 0.01,
        "synth_hw_3plus": 50.00,    # cap <= 0.30
        "synth_hw_1_2": 0.01,
        "neg_control": 50.00,       # cap <= 0.04 (must NOT fall back to 0.45!)
    }
    res = ctrl.step(step=1000, val_loss=1.00, bucket_val_losses=adversarial_losses)
    w = res["bucket_weights"]
    assert res["bucket_compliance"] is True
    assert w["real_hw_3plus"] >= 0.06 - 1e-9
    assert w["real_hw_3plus"] <= 0.25 + 1e-9
    assert 0.03 - 1e-9 <= w["real_hw_1_2"] <= 0.10 + 1e-9
    assert 0.03 - 1e-9 <= w["neg_control"] <= 0.04 + 1e-9
    assert w["real_hw_pseudo"] <= 0.15 + 1e-9

    # Even if one new unknown bucket appears, _resolve_doremi_bounds must preserve
    # per-key VARIANCE_V5_BUCKET_BOUNDS instead of falling back to [0.04, 0.45].
    w_mixed = dict(tv2.STRATIFIED_FULLPAGE_WEIGHTS_V15_ITER38)
    w_mixed["legacy_printed"] = 0.15
    w_mixed["brand_new_future_bucket"] = 0.03
    ctrl_mixed = online_hpo.OnlineHPOController(
        bucket_weights=w_mixed,
        arms="buckets",
        eta=0.5,
    )
    mixed_losses = dict(adversarial_losses)
    mixed_losses["brand_new_future_bucket"] = 0.01
    res_m = ctrl_mixed.step(step=1000, val_loss=1.00, bucket_val_losses=mixed_losses)
    wm = res_m["bucket_weights"]
    assert res_m["bucket_compliance"] is True
    assert wm["real_hw_3plus"] >= 0.06 - 1e-9
    assert wm["neg_control"] <= 0.04 + 1e-9
    assert wm["real_hw_1_2"] <= 0.10 + 1e-9


def test_online_hpo_holds_low_count_buckets_and_protects_tok_dropout_on_negative_gap() -> None:
    """Buckets with N < 4 val samples are held steady; negative val-train gap never strips tok_dropout < 0.08."""
    # 1. N < 4 bucket drift guard: N=1 on real_hw_3plus must hold weight strictly steady.
    init_w = dict(tv2.STRATIFIED_FULLPAGE_WEIGHTS_V15_ITER38)
    ctrl = online_hpo.OnlineHPOController(
        bucket_weights=init_w,
        arms="buckets",
        eta=0.5,
    )
    losses = {k: 1.0 for k in init_w}
    losses["real_hw_3plus"] = 0.00  # would otherwise be slashed
    losses["orchestral_8plus"] = 4.00
    counts = {k: 10 for k in init_w}
    counts["real_hw_3plus"] = 1
    counts["neg_control"] = 2

    res = ctrl.step(
        step=1000,
        val_loss=1.00,
        bucket_val_losses=losses,
        bucket_val_counts=counts,
    )
    w = res["bucket_weights"]
    assert res["bucket_compliance"] is True
    assert w["real_hw_3plus"] == pytest.approx(init_w["real_hw_3plus"], abs=1e-9)
    assert w["neg_control"] == pytest.approx(init_w["neg_control"], abs=1e-9)
    assert w["orchestral_8plus"] > init_w["orchestral_8plus"]
    assert "real_hw_3plus" in res["held_buckets"]
    assert "neg_control" in res["held_buckets"]

    # 2. Negative val-train gap (clean val < augmented train) must never strip tok_dropout below 0.08,
    #    and val_loss <= 0.20 must never trigger underfit_low_gap_relax.
    ctrl_td = online_hpo.OnlineHPOController(
        initial_knobs={"dropout": 0.10, "tok_dropout": 0.085},
        arms="dropout,tok_dropout",
        enable_bandit=False,
    )
    ctrl_td.step(step=1000, val_loss=0.80, train_loss=1.10)  # baseline
    r_neg1 = ctrl_td.step(step=2000, val_loss=0.60, train_loss=0.95)  # gap = -0.35 < 0
    assert ctrl_td.knobs["tok_dropout"] == pytest.approx(0.08, abs=1e-9)
    r_neg2 = ctrl_td.step(step=3000, val_loss=0.50, train_loss=0.90)  # already at 0.08 floor
    assert ctrl_td.knobs["tok_dropout"] == pytest.approx(0.08, abs=1e-9)
    assert "tok_dropout" not in r_neg2["knob_updates"]

    # Well-converged val_loss <= 0.20 must not trigger underfit_low_gap_relax even with positive small gap.
    ctrl_low_v = online_hpo.OnlineHPOController(
        initial_knobs={"dropout": 0.10, "tok_dropout": 0.10},
        arms="dropout,tok_dropout",
        enable_bandit=False,
    )
    ctrl_low_v.step(step=1000, val_loss=0.22, train_loss=0.20)
    r_low_v = ctrl_low_v.step(step=2000, val_loss=0.18, train_loss=0.17)  # val_loss <= 0.20
    assert r_low_v["knob_updates"] == {}
    assert ctrl_low_v.knobs["tok_dropout"] == pytest.approx(0.10)
    assert ctrl_low_v.knobs["dropout"] == pytest.approx(0.10)


def test_split_fullpage_train_val_with_hw_work_id_grouping_and_3plus_stratification(
    tmp_path: Path,
) -> None:
    """split_fullpage_train_val_with_hw groups strictly by work_id and stratifies >=50% full-page real_hw_3plus."""
    from PIL import Image

    bek_1s = tmp_path / "b1.bekern"
    bek_4s = tmp_path / "b4.bekern"
    bek_1s.write_text("<schema:full> <staff-def> clef-G-2 =1 4c\n", encoding="utf-8")
    bek_4s.write_text(
        "<schema:full> <staff-def> clef-G-2 <staff-def> clef-G-2 <staff-def> clef-C-3 <staff-def> clef-F-4 =1 4c\n",
        encoding="utf-8",
    )

    manifest_rows = []
    # Printed filler
    for i in range(10):
        img = tmp_path / f"printed_{i:02d}.png"
        Image.new("RGB", (600, 800), (255, 255, 255)).save(img)
        manifest_rows.append(
            {
                "image": str(img),
                "bekerns": [str(bek_1s)],
                "domain": "printed",
                "bekern_version": "full",
                "work_id": f"w_printed_{i:02d}",
                "n_staves": 1,
                "height": 800,
            }
        )

    # 12 works of real_hw_1_2 (2 pages each with completely different stems sharing work_id)
    for w in range(12):
        for p_idx, alias in enumerate(("alpha", "zeta")):
            img = tmp_path / f"archive_{alias}_{w:02d}_{p_idx}.png"
            Image.new("RGB", (600, 800), (255, 255, 255)).save(img)
            manifest_rows.append(
                {
                    "image": str(img),
                    "bekerns": [str(bek_1s)],
                    "domain": "real_hw",
                    "bekern_version": "full",
                    "work_id": f"shared_folk_work_{w:02d}",
                    "n_staves": 1,
                    "height": 800,
                }
            )

    # 6 works of real_hw_3plus full pages (height >= 400px, 2 pages each with different stems sharing work_id)
    for w in range(6):
        for p_idx, alias in enumerate(("folio_a", "folio_b")):
            img = tmp_path / f"ms_{alias}_{w:02d}_{p_idx}.png"
            Image.new("RGB", (800, 1100), (255, 255, 255)).save(img)
            manifest_rows.append(
                {
                    "image": str(img),
                    "bekerns": [str(bek_4s)],
                    "domain": "real_hw",
                    "bekern_version": "full",
                    "work_id": f"shared_quartet_work_{w:02d}",
                    "n_staves": 4,
                    "height": 1100,
                }
            )

    # 4 single-system strips claiming 4 staves but height < 400px (must be excluded from real_hw_3plus val!)
    for w in range(4):
        img = tmp_path / f"crop_{w:02d}.png"
        Image.new("RGB", (900, 220), (255, 255, 255)).save(img)
        manifest_rows.append(
            {
                "image": str(img),
                "bekerns": [str(bek_4s)],
                "domain": "real_hw",
                "bekern_version": "full",
                "work_id": f"strip_work_{w:02d}",
                "n_staves": 4,
                "height": 220,
            }
        )

    mf = tmp_path / "manifest.jsonl"
    mf.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")
    loaded_pairs = tv2.load_fullpage_manifest_rows(mf)

    fp_tr, fp_va, fp_hw_va = tv2.split_fullpage_train_val_with_hw(
        loaded_pairs,
        val_count=2,
        val_real_hw_count=8,
        seed=42,
    )
    assert len(fp_hw_va) == 8

    # Zero work_id leakage across train, printed val, and hw val even though sibling pages have different stems!
    tr_wids = {tv2._fullpage_work_group_key(p) for p in fp_tr}
    va_wids = {tv2._fullpage_work_group_key(p) for p in fp_va}
    hw_va_wids = {tv2._fullpage_work_group_key(p) for p in fp_hw_va}
    assert len(tr_wids & hw_va_wids) == 0
    assert len(tr_wids & va_wids) == 0
    assert len(va_wids & hw_va_wids) == 0

    # At least 50% of hw_va must be full-page real_hw_3plus (height >= 400px, no strips) and <= 50% real_hw_1_2.
    n_3plus = 0
    n_1_2 = 0
    for p in fp_hw_va:
        img_p, dom, beks, eng, tier, n_st, meta = tv2._fullpage_entry_fields(p)
        assert not tv2._is_fullpage_strip_entry(p), f"Strip leaked into hw_va: {img_p}"
        assert int((meta or {}).get("height", 0)) >= 400
        b = tv2.classify_fullpage_bucket_v2(
            img_p,
            dom,
            split_archival_hw=True,
            support_v3_buckets=True,
            split_real_hw_staves=True,
            beks=beks,
            engraver=eng,
            tier=tier,
            n_staves=n_st,
        )
        if b == "real_hw_3plus":
            n_3plus += 1
        else:
            n_1_2 += 1
    assert n_3plus >= 4  # >= 50% of 8
    assert n_1_2 <= 4    # <= 50% of 8
    assert n_3plus + n_1_2 == len(fp_hw_va)

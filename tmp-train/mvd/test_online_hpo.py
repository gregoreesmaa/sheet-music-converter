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

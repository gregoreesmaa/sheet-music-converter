#!/usr/bin/env python3
"""CPU-only unit tests for Rescued A2 (BarFailureCalibrator + plan_batched_foveated_crops)."""
from __future__ import annotations

import builtins
import json
import os
from pathlib import Path
import sys
from unittest import mock

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import foveated_calibrator as fc  # noqa: E402


def test_calibrator_architecture_param_count_and_torch_parity() -> None:
    import torch

    cal = fc.BarFailureCalibrator(hidden_dim=16)
    assert cal.num_params == 113  # 5*16 + 16 + 16*1 + 1

    net = cal.to_torch()
    assert sum(p.numel() for p in net.parameters()) == 113

    # Verify NumPy MLP forward matches PyTorch Sequential exactly when learned weights active
    cal.set_weights(cal.w1, cal.b1, cal.w2, cal.b2, has_learned_weights=True)
    x = np.array([[0.1, 0.05, 0.2, 0.0, 0.0], [0.8, 0.6, 0.5, 1.0, 1.0]], dtype=np.float32)
    np_logits = cal.predict_logits(x)
    with torch.no_grad():
        th_logits = net(torch.from_numpy(x)).squeeze(-1).numpy()
    np.testing.assert_allclose(np_logits, th_logits, atol=1e-5, rtol=1e-5)


def test_calibrator_zero_torch_inference_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cal = fc.BarFailureCalibrator(hidden_dim=16)
    # Fallback deterministic calibrated logistic behavior (weights_path=None)
    clean_x = fc.build_bar_feature_vector(min_prob=0.96, mean_prob=0.99, norm_meter_err=0.0, struct_reg_err=0.0, loop_or_low_vkl=0.0)
    bad_x = fc.build_bar_feature_vector(min_prob=0.25, mean_prob=0.60, norm_meter_err=0.5, struct_reg_err=1.0, loop_or_low_vkl=1.0)

    p_clean = cal.predict_proba(clean_x)
    p_bad = cal.predict_proba(bad_x)
    assert 0.0 < p_clean < 0.20
    assert 0.70 < p_bad <= 1.0

    # Save JSON with learned weights, then block `torch` imports completely to prove zero torch dependency
    cal.set_weights(cal.w1, cal.b1, cal.w2, cal.b2, has_learned_weights=True)
    json_path = tmp_path / "calibrator.json"
    cal.save_json(json_path)

    real_import = builtins.__import__

    def _no_torch_import(name, globals=None, locals=None, fromlist=(), level=0):  # type: ignore[no-untyped-def]
        if name == "torch" or name.startswith("torch."):
            raise ImportError("torch disabled for JS/CPU runtime check")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _no_torch_import)

    loaded = fc.BarFailureCalibrator.load_json(json_path)
    loaded_via_init = fc.BarFailureCalibrator(weights_path=json_path)
    assert loaded.has_learned_weights is True
    assert loaded.num_params == 113
    assert loaded.predict_proba(bad_x) == pytest.approx(cal.predict_proba(bad_x), abs=1e-6)
    assert loaded_via_init.predict_proba(bad_x) == pytest.approx(cal.predict_proba(bad_x), abs=1e-6)

    res = loaded.should_escalate_bar(
        clean_x,
        min_prob=0.96,
        mean_prob=0.99,
        meter_err=0.0,
        staff_err=0.0,
    )
    assert isinstance(res["escalate"], bool)
    assert isinstance(res["p_fail"], float)
    assert res["preserve_literal_erratum"] is False


def test_fit_bar_failure_calibrator_bce_and_json_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_pos = 80
    n_neg = 80
    x_neg = np.column_stack([
        rng.uniform(0.01, 0.12, size=n_neg),
        rng.uniform(0.01, 0.06, size=n_neg),
        rng.uniform(0.0, 0.02, size=n_neg),
        np.zeros(n_neg),
        np.zeros(n_neg),
    ]).astype(np.float32)
    x_pos = np.column_stack([
        rng.uniform(0.55, 0.95, size=n_pos),
        rng.uniform(0.30, 0.70, size=n_pos),
        rng.uniform(0.25, 1.00, size=n_pos),
        rng.choice([0.0, 1.0], size=n_pos),
        rng.choice([0.0, 1.0], size=n_pos),
    ]).astype(np.float32)
    X = np.vstack([x_neg, x_pos])
    y = np.concatenate([np.zeros(n_neg, dtype=np.float32), np.ones(n_pos, dtype=np.float32)])

    cal = fc.fit_bar_failure_calibrator(X, y, epochs=200, hidden_dim=16, seed=123)
    assert cal.has_learned_weights is True
    assert cal.num_params == 113

    probs = cal.predict_proba(X)
    assert probs.shape == (n_neg + n_pos,)
    acc = float(((probs >= 0.5).astype(np.float32) == y).mean())
    assert acc >= 0.98
    assert float(probs[:n_neg].mean()) < 0.10
    assert float(probs[n_neg:].mean()) > 0.90

    out_json = tmp_path / "fitted_cal.json"
    cal.save_json(out_json)
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["num_params"] == 113
    assert payload["hidden_dim"] == 16

    cal2 = fc.BarFailureCalibrator.load_json(out_json)
    np.testing.assert_allclose(cal2.predict_proba(X), probs, atol=1e-6)


def test_strict_literal_errata_preservation_guard() -> None:
    # Even if calibrator has high p_fail or very low thresh, high-confidence 4.5-beat
    # literal printed erratum (meter_err > 1e-3, staff_err == 0.0, min>=0.90, mean>=0.96)
    # MUST NEVER be escalated/overwritten!
    cal = fc.BarFailureCalibrator(hidden_dim=16)
    erratum_x = fc.build_bar_feature_vector(
        min_prob=0.92,
        mean_prob=0.97,
        norm_meter_err=0.5,
        struct_reg_err=0.0,
        loop_or_low_vkl=0.0,
    )
    out = cal.should_escalate_bar(
        erratum_x,
        min_prob=0.92,
        mean_prob=0.97,
        meter_err=0.5,
        staff_err=0.0,
        thresh=0.05,  # aggressively low threshold should still NOT trigger escalation
    )
    assert out["preserve_literal_erratum"] is True
    assert out["escalate"] is False

    # Module-level helper must obey exact same invariant
    out_fn = fc.should_escalate_bar(
        erratum_x,
        min_prob=0.90,
        mean_prob=0.96,
        meter_err=0.002,
        staff_err=0.0,
        thresh=0.01,
    )
    assert out_fn["preserve_literal_erratum"] is True
    assert out_fn["escalate"] is False

    # If staff_err > 0.0 -> NOT a clean literal erratum, allow escalation
    out_staff = cal.should_escalate_bar(
        fc.build_bar_feature_vector(0.92, 0.97, 0.5, 1.0, 0.0),
        min_prob=0.92,
        mean_prob=0.97,
        meter_err=0.5,
        staff_err=1.0,
        thresh=0.55,
    )
    assert out_staff["preserve_literal_erratum"] is False
    assert out_staff["escalate"] is True

    # If min_prob < 0.90 or mean_prob < 0.96 -> guard does NOT suppress escalation
    out_uncert = cal.should_escalate_bar(
        fc.build_bar_feature_vector(0.40, 0.70, 0.5, 0.0, 0.0),
        min_prob=0.40,
        mean_prob=0.70,
        meter_err=0.5,
        staff_err=0.0,
        thresh=0.55,
    )
    assert out_uncert["preserve_literal_erratum"] is False
    assert out_uncert["escalate"] is True


def test_plan_batched_foveated_crops_grouping_clamping_and_cap() -> None:
    assert fc.plan_batched_foveated_crops([], page_h=1600, page_w=1200) == []
    assert fc.plan_batched_foveated_crops([(100, 100, 150, 200)], page_h=1600, page_w=1200, max_crops=0) == []

    # 3 systems centered at y=220, 420, 1100 (first two close enough to test midpoint clamping!)
    sys_centers = [220.0, 420.0, 1100.0]
    # Midpoint between sys 0 and sys 1 is 320.0; midpoint between sys 1 and sys 2 is 760.0
    suspect_bars = [
        {"y0": 196, "x0": 150, "y1": 244, "x1": 340, "system_idx": 0, "p_fail": 0.85},
        {"y0": 198, "x0": 350, "y1": 246, "x1": 520, "system_idx": 0, "p_fail": 0.70},
        {"y0": 395, "x0": 200, "y1": 445, "x1": 450, "system_idx": 1, "p_fail": 0.90},
        {"y0": 1076, "x0": 300, "y1": 1124, "x1": 600, "system_idx": 2, "p_fail": 0.65},
    ]
    crops = fc.plan_batched_foveated_crops(
        suspect_bars,
        page_h=1600,
        page_w=1200,
        sys_y_centers=sys_centers,
        sp_px=12.0,
        max_crops=4,
    )
    # System 0's two bars merge into 1 crop -> total 3 crops (zero per-bar thrashing)
    assert len(crops) == 3
    c0, c1, c2 = crops
    # Sys 0 y1 clamped at midpoint 320; Sys 1 y0 clamped at midpoint 320 -> no overlap!
    assert c0[2] <= 320
    assert c1[0] >= 320
    assert c1[2] <= 760
    assert c2[0] >= 760
    # Sys 0 spans horizontally across both suspect bars
    assert c0[1] <= 150 and c0[3] >= 520
    # Every box is valid native pixel bounds
    for y0, x0, y1, x1 in crops:
        assert 0 <= y0 < y1 <= 1600
        assert 0 <= x0 < x1 <= 1200


def test_plan_batched_foveated_crops_std_y_expansion_and_max_crops_priority() -> None:
    # Wide vertical spread inside one system so 2.5 * std_y > 6.0 * sp_px
    sp_px = 10.0  # 6*sp = 60
    bars_tall = [
        {"y0": 200, "x0": 100, "y1": 360, "x1": 300, "p_fail": 0.95},  # std([200, 360]) = 80 -> 2.5*80 = 200
    ]
    crops_tall = fc.plan_batched_foveated_crops(bars_tall, page_h=2000, page_w=1000, sp_px=sp_px, max_crops=4)
    assert len(crops_tall) == 1
    assert crops_tall[0][0] == 0  # max(0, 200 - 200)
    assert crops_tall[0][2] == 560  # 360 + 200

    # Priority capping to max_crops=2 out of 4 well-separated systems
    sys_centers = [200.0, 600.0, 1000.0, 1400.0]
    bars_4 = [
        {"y0": 180, "x0": 100, "y1": 220, "x1": 300, "p_fail": 0.61},
        {"y0": 580, "x0": 100, "y1": 620, "x1": 300, "p_fail": 0.96},
        {"y0": 980, "x0": 100, "y1": 1020, "x1": 300, "p_fail": 0.58},
        {"y0": 1380, "x0": 100, "y1": 1420, "x1": 300, "p_fail": 0.91},
    ]
    top2 = fc.plan_batched_foveated_crops(
        bars_4,
        page_h=1800,
        page_w=1000,
        sys_y_centers=sys_centers,
        sp_px=12.0,
        max_crops=2,
    )
    assert len(top2) == 2
    # Should retain system 1 (y~600, p=0.96) and system 3 (y~1400, p=0.91) in reading order
    assert top2[0][0] < 600 < top2[0][2]
    assert top2[1][0] < 1400 < top2[1][2]

#!/usr/bin/env python3
"""Comprehensive CPU unit tests for Shift 3 (3A Clean RLVR, 3B Val-DoReMi, 3C Shifted M-PLM)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import List

import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import online_doremi_sampler as doremi  # noqa: E402
import rlvr_clean_verifier as clean_rv  # noqa: E402
import soft_mplm_weights as mplm  # noqa: E402
import train_grpo_rlvr  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for synthetic beKern pages
# ---------------------------------------------------------------------------

def _make_bar(step: str = "C", octv: str = "4", dur: str = "quarter", n_notes: int = 4) -> List[str]:
    toks: List[str] = []
    for _ in range(n_notes):
        toks.extend([dur, step, octv])
    toks.append("bar")
    return toks


def _make_page(n_bars: int = 20, *, with_expr_l3: bool = False) -> List[str]:
    steps = ["C", "D", "E", "F", "G", "A", "B"]
    toks: List[str] = ["<schema:full>", "<staff-def>", "clef-G2", "time-4/4"]
    if with_expr_l3:
        toks.extend(["<tempo>", "A", "l", "l", "e", "g", "r", "o", "</text_span>"])
    for b in range(n_bars):
        if b > 0 and b % 4 == 0:
            toks.append("<sys>")
        if with_expr_l3 and b % 5 == 0:
            toks.append("dyn-f")
        toks.extend(_make_bar(step=steps[b % len(steps)], octv="4", dur="quarter", n_notes=4))
    return toks


# ===========================================================================
# Sub-Shift 3A: Clean 3-Term Smooth Multiplicative RLVR Verifier
# ===========================================================================

class TestShift3ACleanRLVR:
    def test_neg_control_branch_exact_plus_minus_one(self) -> None:
        # Clean abstention (empty or schema-only) with EOS -> +1.0
        r_empty = clean_rv.compute_clean_rlvr_reward([], [], is_neg_control=True, terminated_eos=True)
        assert r_empty["reward"] == pytest.approx(1.0)

        r_schema = clean_rv.compute_clean_rlvr_reward(
            ["<schema:full>"], [], is_neg_control=True, terminated_eos=True
        )
        assert r_schema["reward"] == pytest.approx(1.0)

        # Missing EOS even with empty prediction -> -1.0
        r_no_eos = clean_rv.compute_clean_rlvr_reward(
            ["<schema:full>"], [], is_neg_control=True, terminated_eos=False
        )
        assert r_no_eos["reward"] == pytest.approx(-1.0)

        # Any non-schema hallucination -> -1.0
        r_fp = clean_rv.compute_clean_rlvr_reward(
            ["<schema:full>", "quarter", "C", "4"], [], is_neg_control=True, terminated_eos=True
        )
        assert r_fp["reward"] == pytest.approx(-1.0)

    def test_one_bar_shift_dp_invariance(self) -> None:
        ref = _make_page(n_bars=16, with_expr_l3=False)
        # Insert 1 extra bar right after header, shifting all 16 subsequent bars by +1
        extra_bar = _make_bar(step="B", octv="5", dur="quarter", n_notes=4)
        pred_shifted = ref[:4] + extra_bar + ref[4:]

        res = clean_rv.compute_clean_rlvr_reward(
            pred_shifted, ref, is_neg_control=False, terminated_eos=True, layer_mask=14
        )
        # Exact DP F1 for 16 matched bars out of (17 pred, 16 ref) = 2*16/(17+16) = 32/33
        assert res["dp_note_f1"] == pytest.approx(32.0 / 33.0, abs=1e-4)
        assert res["reward"] > 0.94

    def test_95pct_page_with_syntax_slip_beats_1bar_stub(self) -> None:
        ref = _make_page(n_bars=20, with_expr_l3=False)

        # 95% accurate page (19/20 bars identical, 1 bar altered) + 1 syntax slip (stray </text_span>)
        # keeping staff_consist_ok=1, eos_no_loop_ok=1, r_meter=1 -> G_struct = 0.25 + 0.75 * 3/4 = 0.8125
        pred_95_slip = list(ref[:-13]) + _make_bar(step="B", octv="5", dur="quarter", n_notes=4) + ["</text_span>"]
        res_95 = clean_rv.compute_clean_rlvr_reward(
            pred_95_slip, ref, is_neg_control=False, terminated_eos=True, layer_mask=14
        )
        assert res_95["strict_syntax_ok"] == 0.0
        assert res_95["staff_consist_ok"] == 1.0
        assert res_95["eos_no_loop_ok"] == 1.0
        assert res_95["r_meter"] == pytest.approx(1.0)
        assert res_95["g_struct"] == pytest.approx(0.8125)
        assert 0.72 <= res_95["reward"] <= 0.82  # ~0.77

        # 1-bar perfectly valid stub of the 20-bar page -> G_struct = 1.0, S_content ~ 0.08-0.11
        pred_1bar = ref[:4] + _make_bar(step="C", octv="4", dur="quarter", n_notes=4)
        res_1bar = clean_rv.compute_clean_rlvr_reward(
            pred_1bar, ref, is_neg_control=False, terminated_eos=True, layer_mask=14
        )
        assert res_1bar["g_struct"] == pytest.approx(1.0)
        assert res_1bar["reward"] < 0.15
        assert res_95["reward"] > res_1bar["reward"] * 5.0

    def test_expr_l3_preservation_for_layer_mask_15(self) -> None:
        ref = _make_page(n_bars=12, with_expr_l3=True)
        # Strip expressive/L3 tokens from prediction while keeping all notes intact
        pred_no_expr = [
            t for t in ref
            if t not in ("<tempo>", "A", "l", "e", "g", "r", "o", "</text_span>", "dyn-f")
        ]
        res_full = clean_rv.compute_clean_rlvr_reward(
            ref, ref, is_neg_control=False, terminated_eos=True, layer_mask=15
        )
        res_dropped = clean_rv.compute_clean_rlvr_reward(
            pred_no_expr, ref, is_neg_control=False, terminated_eos=True, layer_mask=15
        )
        assert res_full["expr_l3_f1"] == pytest.approx(1.0)
        assert res_full["reward"] == pytest.approx(1.0)
        assert res_dropped["expr_l3_f1"] == pytest.approx(0.0)
        # Dropping L2/L3 costs at least the 0.15 expr_l3_f1 weight
        assert (res_full["s_content"] - res_dropped["s_content"]) >= 0.15

        # Under layer_mask=14, expr_l3_f1 is inactive (0.70/0.30 weighting)
        res_lm14 = clean_rv.compute_clean_rlvr_reward(
            ref, ref, is_neg_control=False, terminated_eos=True, layer_mask=14
        )
        assert res_lm14["use_expr_weight"] is False
        assert res_lm14["reward"] == pytest.approx(1.0)

    def test_speed_under_3ms_per_sample(self) -> None:
        ref = _make_page(n_bars=40, with_expr_l3=True)
        pred = list(ref)
        # Warmup
        for _ in range(5):
            clean_rv.compute_clean_rlvr_reward(pred, ref, is_neg_control=False, terminated_eos=True, layer_mask=15)

        n_iters = 50
        t0 = time.perf_counter()
        for _ in range(n_iters):
            clean_rv.compute_clean_rlvr_reward(pred, ref, is_neg_control=False, terminated_eos=True, layer_mask=15)
        ms_per_sample = ((time.perf_counter() - t0) / n_iters) * 1000.0
        assert ms_per_sample < 3.0, f"Too slow: {ms_per_sample:.3f} ms/sample (limit 3.0 ms)"

    def test_train_grpo_rlvr_cli_verifier_version_hook(self) -> None:
        parser = train_grpo_rlvr.build_arg_parser()
        args_default = parser.parse_args([])
        assert args_default.verifier_version == "v23"
        args_v24 = parser.parse_args(["--verifier-version", "v24_clean"])
        assert args_v24.verifier_version == "v24_clean"


# ===========================================================================
# Sub-Shift 3B: Val-Slice Relative-Excess DoReMi Controller
# ===========================================================================

class TestShift3BValSliceDoReMi:
    def test_init_simplex_and_exogenous_partition(self) -> None:
        ctrl = doremi.ValSliceDoReMiController()
        learn_w = ctrl.get_learnable_weights()
        full_w = ctrl.get_full_weights()

        assert len(learn_w) == 6
        assert sum(learn_w.values()) == pytest.approx(0.865, abs=1e-9)
        assert full_w["neg_control"] == pytest.approx(0.070, abs=1e-12)
        assert full_w["real_hw_pseudo"] == pytest.approx(0.065, abs=1e-12)
        assert sum(full_w.values()) == pytest.approx(1.000, abs=1e-9)

        for k, (lo, hi) in doremi.LEARNABLE_BOUNDS.items():
            assert lo - 1e-12 <= learn_w[k] <= hi + 1e-12

    def test_box_constraints_under_extreme_excess_loss(self) -> None:
        ref_losses = {k: 1.0 for k in doremi.LEARNABLE_BOUNDS}
        ctrl = doremi.ValSliceDoReMiController(ref_losses=ref_losses)

        # Extreme positive excess on real_hw_archival & orchestral_8plus; extreme negative on legacy_printed
        extreme_val = {
            "real_hw_archival": 100.0,
            "orchestral_8plus": 100.0,
            "synth_hw_3plus": 1.0,
            "synth_hw_1_2": 1.0,
            "printed_tails": 0.01,
            "legacy_printed": 0.0,
            # Attempt to sneak exogenous buckets into val_losses: must be ignored!
            "neg_control": 999.0,
            "real_hw_pseudo": 999.0,
        }
        for _ in range(50):
            ctrl.update(extreme_val)

        learn_w = ctrl.get_learnable_weights()
        full_w = ctrl.get_full_weights()

        assert sum(learn_w.values()) == pytest.approx(0.865, abs=1e-9)
        assert sum(full_w.values()) == pytest.approx(1.000, abs=1e-9)
        # Exogenous fixed weights MUST be completely untouched
        assert full_w["neg_control"] == pytest.approx(0.070, abs=1e-12)
        assert full_w["real_hw_pseudo"] == pytest.approx(0.065, abs=1e-12)

        for k, (lo, hi) in doremi.LEARNABLE_BOUNDS.items():
            assert lo - 1e-9 <= learn_w[k] <= hi + 1e-9

        # High-excess buckets must hit/approach upper bounds, low-excess lower bounds
        assert learn_w["real_hw_archival"] == pytest.approx(0.100, abs=1e-4)
        assert learn_w["orchestral_8plus"] == pytest.approx(0.150, abs=1e-4)
        assert learn_w["legacy_printed"] == pytest.approx(0.180, abs=1e-4)

    def test_piece_disjoint_val_slice_excludes_pseudo_and_nc(self) -> None:
        rows_by_bucket = {}
        for b in doremi.LEARNABLE_BOUNDS:
            # 100 pieces x 4 pages = 400 rows -> floor(0.05 * 400) = 20 in [16, 32]
            rows_by_bucket[b] = [
                {"piece_id": f"{b}_p{p}", "image": f"{b}_p{p}_pg{pg}.png"}
                for p in range(100)
                for pg in range(4)
            ]
        rows_by_bucket["real_hw_pseudo"] = [
            {"piece_id": f"pseudo_{i}", "image": f"pseudo_{i}.png"} for i in range(200)
        ]
        rows_by_bucket["neg_control"] = [
            {"piece_id": f"nc_{i}", "image": f"nc_{i}.png"} for i in range(100)
        ]

        split = doremi.build_piece_disjoint_val_slice(rows_by_bucket, seed=123)
        val_by_b = split["val_by_bucket"]
        train_by_b = split["train_by_bucket"]

        # Zero real_hw_pseudo and zero neg_control in val slice
        assert "real_hw_pseudo" not in val_by_b
        assert "neg_control" not in val_by_b
        assert len(train_by_b["real_hw_pseudo"]) == 200
        assert len(train_by_b["neg_control"]) == 100

        for b in doremi.LEARNABLE_BOUNDS:
            train_pieces = {r["piece_id"] for r in train_by_b[b]}
            val_pieces = {r["piece_id"] for r in val_by_b[b]}
            assert train_pieces.isdisjoint(val_pieces), f"Piece leakage in {b}"
            assert 16 <= len(val_by_b[b]) <= 32

    def test_state_dict_json_round_trip(self) -> None:
        ref_losses = {k: 1.2 for k in doremi.LEARNABLE_BOUNDS}
        c1 = doremi.ValSliceDoReMiController(ref_losses=ref_losses)
        c1.update({"real_hw_archival": 1.8, "legacy_printed": 0.9, "synth_hw_3plus": 1.5,
                   "synth_hw_1_2": 1.1, "orchestral_8plus": 1.6, "printed_tails": 1.3})
        c1.update({"real_hw_archival": 1.7, "legacy_printed": 0.85, "synth_hw_3plus": 1.4,
                   "synth_hw_1_2": 1.05, "orchestral_8plus": 1.5, "printed_tails": 1.25})

        blob = json.dumps(c1.state_dict())
        c2 = doremi.ValSliceDoReMiController()
        c2.load_state_dict(json.loads(blob))

        assert c2.step == c1.step == 2
        assert c2.get_full_weights() == pytest.approx(c1.get_full_weights(), abs=1e-12)
        assert c2.ema_excess == pytest.approx(c1.ema_excess, abs=1e-12)

        # Next update must be bit-identical
        nxt = {"real_hw_archival": 1.6, "legacy_printed": 0.8, "synth_hw_3plus": 1.3,
               "synth_hw_1_2": 1.0, "orchestral_8plus": 1.4, "printed_tails": 1.2}
        r1 = c1.update(nxt)
        r2 = c2.update(nxt)
        assert r2["full_weights"] == pytest.approx(r1["full_weights"], abs=1e-12)


# ===========================================================================
# Sub-Shift 3C: Continuous [0, 1] Shifted M-PLM Soft Weighting
# ===========================================================================

class TestShift3CShiftedMPLM:
    def test_dead_zone_and_shifted_power_law(self) -> None:
        # 4 measures: p = 0.60 (<=0.68 -> 0), p = 0.68 (==0.68 -> 0), p = 0.84 (-> 0.25), p = 1.00 (-> 1.0)
        # Note: use min_active_measure_frac=0.50 here to inspect all 4 measures directly
        toks = [
            "<schema:full>",
            "quarter", "C", "4", "bar",
            "quarter", "D", "4", "bar",
            "quarter", "E", "4", "bar",
            "quarter", "F", "4", "bar",
        ]
        lps = [
            math.log(0.99),  # <schema:full> (boundary >= 0.85)
            math.log(0.60), math.log(0.60), math.log(0.60), math.log(0.99),
            math.log(0.68), math.log(0.68), math.log(0.68), math.log(0.99),
            math.log(0.84), math.log(0.84), math.log(0.84), math.log(0.99),
            math.log(1.00), math.log(1.00), math.log(1.00), math.log(0.99),
        ]
        res = mplm.compute_shifted_measure_weights(
            toks, lps, min_active_measure_frac=0.50
        )
        assert res.prefix_integrity_ok is True
        assert res.measure_weights[0] == pytest.approx(0.0, abs=1e-9)
        assert res.measure_weights[1] == pytest.approx(0.0, abs=1e-9)
        assert res.measure_weights[2] == pytest.approx(((0.84 - 0.68) / 0.32) ** 2, abs=1e-6)  # 0.25
        assert res.measure_weights[3] == pytest.approx(1.0, abs=1e-9)

    def test_min_token_veto_zeroes_measure(self) -> None:
        # 4 measures; measure 0 has high mean (~0.75) EXCEPT 1 token at logp=-3.5 (< -3.0 veto) -> 0.0
        # Measures 1, 2, 3 are high confidence (0.95) so active_measure_frac = 3/4 = 0.75 >= 0.70
        toks = [
            "quarter", "C", "4", "quarter", "D", "4", "bar",
            "quarter", "E", "4", "bar",
            "quarter", "F", "4", "bar",
            "quarter", "G", "4", "bar",
        ]
        lps = [
            math.log(0.99), math.log(0.99), -3.5, math.log(0.99), math.log(0.99), math.log(0.99), math.log(0.99),
            math.log(0.95), math.log(0.95), math.log(0.95), math.log(0.99),
            math.log(0.95), math.log(0.95), math.log(0.95), math.log(0.99),
            math.log(0.95), math.log(0.95), math.log(0.95), math.log(0.99),
        ]
        res = mplm.compute_shifted_measure_weights(toks, lps)
        assert res.prefix_integrity_ok is True
        assert res.measure_probs[0] > 0.80  # mean is high, yet veto catches the -3.5 token!
        assert res.measure_weights[0] == pytest.approx(0.0)
        assert all(w > 0.70 for w in res.measure_weights[1:])
        assert res.token_weights[0] == pytest.approx(0.0)
        assert res.token_weights[-1] > 0.70

    def test_prefix_integrity_gate_blocks_low_boundary_or_low_active_frac(self) -> None:
        toks = [
            "quarter", "C", "4", "bar",
            "quarter", "D", "4", "bar",
            "quarter", "E", "4", "bar",
            "quarter", "F", "4", "bar",
        ]
        # Low structural boundary prob (0.70 < 0.85 on bar 0) -> entire page zeroed
        lps_bad_boundary = [
            math.log(0.98), math.log(0.98), math.log(0.98), math.log(0.70),
            math.log(0.98), math.log(0.98), math.log(0.98), math.log(0.99),
            math.log(0.98), math.log(0.98), math.log(0.98), math.log(0.99),
            math.log(0.98), math.log(0.98), math.log(0.98), math.log(0.99),
        ]
        res_b = mplm.compute_shifted_measure_weights(toks, lps_bad_boundary)
        assert res_b.prefix_integrity_ok is False
        assert all(w == 0.0 for w in res_b.token_weights)

        # Low active fraction (2/4 = 0.50 < 0.70) -> entire page zeroed
        lps_low_frac = [
            math.log(0.50), math.log(0.50), math.log(0.50), math.log(0.99),
            math.log(0.50), math.log(0.50), math.log(0.50), math.log(0.99),
            math.log(0.98), math.log(0.98), math.log(0.98), math.log(0.99),
            math.log(0.98), math.log(0.98), math.log(0.98), math.log(0.99),
        ]
        res_f = mplm.compute_shifted_measure_weights(toks, lps_low_frac)
        assert res_f.prefix_integrity_ok is False
        assert all(w == 0.0 for w in res_f.token_weights)

    def test_unweighted_denom_prevents_normalization_cancellation(self) -> None:
        torch.manual_seed(0)
        per_tok_ce = torch.tensor([[1.2, 0.8, 2.0, 1.6, 0.0]], dtype=torch.float32)
        valid_mask = torch.tensor([[True, True, True, True, False]])

        w_one = torch.ones_like(per_tok_ce)
        w_tenth = torch.full_like(per_tok_ce, 0.1)

        loss_one = mplm.weighted_ce_unweighted_denom(per_tok_ce, w_one, valid_mask)
        loss_tenth = mplm.weighted_ce_unweighted_denom(per_tok_ce, w_tenth, valid_mask)

        # Exact 0.1x loss ratio (proves NO normalization cancellation!)
        assert loss_tenth.item() == pytest.approx(0.1 * loss_one.item(), rel=1e-6)

        # Verify exact 0.1x loss & logit-gradient scaling through active_class_soft_weighted_ce
        logits1 = torch.randn(1, 5, 12, requires_grad=True)
        logits2 = logits1.detach().clone().requires_grad_(True)
        targets = torch.tensor([[2, 4, 6, 8, 0]])  # pad_id=0 at last pos
        masked_cols = torch.zeros(1, 1, 12, dtype=torch.bool)
        masked_cols[..., 10:] = True

        l1 = mplm.active_class_soft_weighted_ce(
            logits1, targets, masked_cols, w_one, label_smoothing=0.05, pad_id=0
        )
        l2 = mplm.active_class_soft_weighted_ce(
            logits2, targets, masked_cols, w_tenth, label_smoothing=0.05, pad_id=0
        )
        l1.backward()
        l2.backward()

        assert l2.item() == pytest.approx(0.1 * l1.item(), rel=1e-6)
        assert torch.allclose(logits2.grad, 0.1 * logits1.grad, atol=1e-6)

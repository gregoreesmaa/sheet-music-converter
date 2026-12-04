"""CPU-only unit tests for EXP-L1 Sequence-Level GRPO/RLVR Trainer (train_grpo_rlvr.py)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest
import torch

torch.set_num_threads(2)

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import rlvr_grpo  # noqa: E402
import train_grpo_rlvr as tgr  # noqa: E402
import train_uni_v2  # noqa: E402
from uni_omr_v2 import UniOMRv2Net  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Composite Sequence Reward Tests (compute_omr_sequence_reward)
# ---------------------------------------------------------------------------

_TWO_SYS_REF = (
    "clef-G2 k0 t4/4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
    "half G 4 half A 4 bar "
    "<sys> "
    "clef-G2 k0 quarter B 4 quarter C 5 quarter D 5 quarter E 5 bar "
    "whole C 5 bar"
)

_GRAND_STAFF_REF = (
    "clef-G2 k0 t4/4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 "
    "<staff> "
    "clef-F4 k0 t4/4 half C 3 half G 2 bar "
    "half E 4 half G 4 <staff> whole C 3 bar"
)


def test_reward_perfect_match():
    res = tgr.compute_omr_sequence_reward(_TWO_SYS_REF, _TWO_SYS_REF)
    assert math.isclose(res["reward"], 1.0, abs_tol=1e-6)
    assert math.isclose(res["tok_lcs"], 1.0, abs_tol=1e-6)
    assert math.isclose(res["bar_note_f1"], 1.0, abs_tol=1e-6)
    assert math.isclose(res["sys_completeness"], 1.0, abs_tol=1e-6)
    assert res["rest_bar_excess"] == 0
    assert res["rbe_penalty"] == 0.0
    assert res["staff_drop_penalty"] == 0.0
    assert res["nc_fp_penalty"] == 0.0
    assert res["is_neg_control"] is False


def test_reward_dropped_system_penalized():
    # Drop the entire second system (<sys> ...)
    dropped = _TWO_SYS_REF.split("<sys>")[0].strip()
    res_full = tgr.compute_omr_sequence_reward(_TWO_SYS_REF, _TWO_SYS_REF)
    res_drop = tgr.compute_omr_sequence_reward(dropped, _TWO_SYS_REF)

    assert res_drop["n_sys_ref"] == 2
    assert res_drop["n_sys_pred"] == 1
    assert res_drop["sys_completeness"] < 0.5
    assert res_drop["reward"] < res_full["reward"] - 0.25


def test_reward_rest_bar_runaway_penalized():
    # Steepened Verifier v2: -0.30 * min(1.0, rbe / 5.0)
    # Append 12 hallucinated rest bars (exceeds saturation threshold of 5)
    runaway = _TWO_SYS_REF + " " + " ".join(["bar-rest bar"] * 12)
    res_runaway = tgr.compute_omr_sequence_reward(runaway, _TWO_SYS_REF)

    assert res_runaway["rest_bar_excess"] == 12
    assert math.isclose(res_runaway["rbe_penalty"], 1.0, abs_tol=1e-6)

    # Saturated at 5 rests -> 1.0 penalty
    sat5 = _TWO_SYS_REF + " " + " ".join(["bar-rest bar"] * 5)
    res_sat5 = tgr.compute_omr_sequence_reward(sat5, _TWO_SYS_REF)
    assert res_sat5["rest_bar_excess"] == 5
    assert math.isclose(res_sat5["rbe_penalty"], 1.0, abs_tol=1e-6)

    # Partial excess (2 rests -> 2/5 = 0.4 penalty)
    partial = _TWO_SYS_REF + " " + " ".join(["bar-rest bar"] * 2)
    res_partial = tgr.compute_omr_sequence_reward(partial, _TWO_SYS_REF)
    assert res_partial["rest_bar_excess"] == 2
    assert math.isclose(res_partial["rbe_penalty"], 0.4, abs_tol=1e-6)
    assert res_runaway["reward"] < res_sat5["reward"] < res_partial["reward"] < 1.0


def test_reward_staff_drop_penalized():
    # Remove bass staff (<staff> ...) from grand-staff prediction
    treble_only = (
        "clef-G2 k0 t4/4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        "half E 4 half G 4 bar"
    )
    res = tgr.compute_omr_sequence_reward(treble_only, _GRAND_STAFF_REF)
    assert res["n_staff_ref"] == 2
    assert res["n_staff_pred"] == 0
    assert math.isclose(res["staff_drop_penalty"], 1.0, abs_tol=1e-6)
    assert res["reward"] < 0.65


def test_reward_neg_control_clean_abstention_vs_hallucination():
    # Clean abstention: ref == [] and pred == [] -> +1.0
    res_clean = tgr.compute_omr_sequence_reward([], [])
    assert res_clean["is_neg_control"] is True
    assert math.isclose(res_clean["reward"], 1.0, abs_tol=1e-6)
    assert res_clean["nc_fp_penalty"] == 0.0

    # Also works with special tokens only (<bos> <eos>)
    res_eos_only = tgr.compute_omr_sequence_reward(["<bos>", "<eos>"], ["<bos>", "<eos>"])
    assert math.isclose(res_eos_only["reward"], 1.0, abs_tol=1e-6)

    # Step-floor penalty (Plan-11): 1 token -> -0.50 - 0.50 * (1/10) = -0.55
    res_1 = tgr.compute_omr_sequence_reward(["clef-G2"], [])
    assert res_1["is_neg_control"] is True
    assert math.isclose(res_1["nc_fp_penalty"], 0.55, abs_tol=1e-6)
    assert math.isclose(res_1["reward"], -0.55, abs_tol=1e-6)

    # Partial hallucination (5 tokens -> -0.50 - 0.50 * 0.5 = -0.75)
    halluc_5 = ["clef-G2", "k0", "t4/4", "quarter", "C"]
    res_5 = tgr.compute_omr_sequence_reward(halluc_5, [])
    assert res_5["is_neg_control"] is True
    assert math.isclose(res_5["nc_fp_penalty"], 0.75, abs_tol=1e-6)
    assert math.isclose(res_5["reward"], -0.75, abs_tol=1e-6)

    # Saturated hallucination (10 tokens -> -1.0)
    halluc_10 = ["clef-G2", "k0", "t4/4", "quarter", "C", "4", "quarter", "D", "4", "bar"]
    res_10 = tgr.compute_omr_sequence_reward(halluc_10, [])
    assert res_10["is_neg_control"] is True
    assert math.isclose(res_10["nc_fp_penalty"], 1.0, abs_tol=1e-6)
    assert math.isclose(res_10["reward"], -1.0, abs_tol=1e-6)

    # Heavy hallucination (>= 10 tokens -> clamped at -1.0)
    halluc_25 = halluc_10 * 2 + ["half", "E", "4", "half", "F"]
    res_25 = tgr.compute_omr_sequence_reward(halluc_25, [])
    assert math.isclose(res_25["nc_fp_penalty"], 1.0, abs_tol=1e-6)
    assert math.isclose(res_25["reward"], -1.0, abs_tol=1e-6)


def test_reward_preparsed_ref_exact_parity():
    pr = tgr._prepare_ref(_TWO_SYS_REF)
    dropped = _TWO_SYS_REF.split("<sys>")[0].strip()
    r_direct = tgr.compute_omr_sequence_reward(dropped, _TWO_SYS_REF)
    r_cached = tgr.compute_omr_sequence_reward(dropped, _TWO_SYS_REF, _parsed_ref=pr)
    assert r_direct == r_cached


def test_reward_bekern_full_with_layer3_spans():
    # Free-text tokens inside Layer-3 spans include musical-looking words ("A", "bar", "rest")
    # that MUST NOT corrupt musical bar_note_f1 or rest_bar_excess!
    ref_full = (
        "<schema:full> "
        "<tempo> Allegro A bar rest </text_span> "
        "clef-G2 k0 t4/4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        "<sys_lyr> rest bar A 4 </text_span> "
        "half G 4 half A 4 bar"
    )
    res_exact = tgr.compute_omr_sequence_reward(ref_full, ref_full)
    assert math.isclose(res_exact["reward"], 1.0, abs_tol=1e-6)
    assert res_exact["rest_bar_excess"] == 0
    assert res_exact["n_bars_ref"] == 2

    # Different text payload inside <tempo> ... </text_span> should NOT affect bar_note_f1 or rest_bar_excess
    pred_diff_text = (
        "<schema:full> "
        "<tempo> Adagio rest rest rest bar bar </text_span> "
        "clef-G2 k0 t4/4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        "<sys_lyr> la la </text_span> "
        "half G 4 half A 4 bar"
    )
    res_diff = tgr.compute_omr_sequence_reward(pred_diff_text, ref_full)
    assert math.isclose(res_diff["bar_note_f1"], 1.0, abs_tol=1e-6)
    assert res_diff["rest_bar_excess"] == 0
    assert 0.85 < res_diff["reward"] < 1.0


def test_reward_latency_under_5ms_cpu():
    # 400+ token realistic page sequence should run well under 5 ms on CPU
    long_seq = " <sys> ".join([_TWO_SYS_REF] * 6)
    # Warm up once
    tgr.compute_omr_sequence_reward(long_seq, long_seq)
    t0 = time.perf_counter()
    n_runs = 20
    for _ in range(n_runs):
        tgr.compute_omr_sequence_reward(long_seq, long_seq)
    avg_ms = ((time.perf_counter() - t0) / n_runs) * 1000.0
    assert avg_ms < 5.0, f"Expected < 5 ms/sample on CPU, got {avg_ms:.2f} ms"


# ---------------------------------------------------------------------------
# 2. GRPO Advantage Normalization & KL-Anchored Loss Tests
# ---------------------------------------------------------------------------

def test_grpo_advantage_normalization_and_kl_anchor():
    rewards = torch.tensor([[0.2, 0.5, 0.8, 0.9]], dtype=torch.float32)
    adv = rlvr_grpo.compute_group_advantages(rewards, eps=1e-6)
    assert adv.shape == (1, 4)
    assert abs(float(adv.mean().item())) < 1e-5
    assert abs(float(adv.std(unbiased=False).item()) - 1.0) < 1e-4

    # KL penalty is 0 when new_lp == ref_lp, strictly positive when diverged
    old_lp = torch.full((1, 4, 6), -1.0, dtype=torch.float32)
    ref_lp = old_lp.clone()
    mask = torch.ones((1, 4, 6), dtype=torch.float32)

    new_lp_same = old_lp.clone().requires_grad_(True)
    out_same = rlvr_grpo.grpo_loss(
        new_lp_same, old_lp, ref_lp, adv, mask, clip_eps=0.2, kl_beta=0.04
    )
    assert abs(float(out_same["kl_loss"].item())) < 1e-6
    out_same["loss"].backward()
    assert new_lp_same.grad is not None
    assert torch.isfinite(new_lp_same.grad).all()
    assert float(new_lp_same.grad.abs().sum().item()) > 0.0

    new_lp_div = (old_lp - 0.35).detach().requires_grad_(True)
    out_div = rlvr_grpo.grpo_loss(
        new_lp_div, old_lp, ref_lp, adv, mask, clip_eps=0.2, kl_beta=0.04
    )
    assert float(out_div["kl_loss"].item()) > 0.01
    out_div["loss"].backward()
    assert new_lp_div.grad is not None
    assert torch.isfinite(new_lp_div.grad).all()
    assert float(new_lp_div.grad.abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# 3. End-to-End GRPO Backward Pass on Tiny 265-vocab & 746-vocab UniOMRv2Net
# ---------------------------------------------------------------------------

def _make_tiny_v2_model(bekern_full_mode: bool, aniso: bool = False) -> UniOMRv2Net:
    overrides = dict(
        max_mem_tokens=256,
        aniso_patch_merger=aniso,
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    if bekern_full_mode:
        overrides.update(
            bekern_full=True,
            vocab_size=bekern_full.FULL_VOCAB_SIZE,
            pad_id=bekern_full.PAD_ID,
            bos_id=bekern_full.BOS_ID,
            eos_id=bekern_full.EOS_ID,
            sys_id=bekern_full.SYS_ID,
            music_vocab_end=bekern_full.MUSIC_VOCAB_END,
            use_text_aux_head=True,
            text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
            text_aux_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        )
    cfg = train_uni_v2.uni_omr_v2_tiny(**overrides)
    return UniOMRv2Net(cfg)


@pytest.mark.parametrize(
    "bekern_full_mode,aniso,expected_vocab",
    [
        (False, False, 265),
        (False, True, 265),
        (True, False, bekern_full.FULL_VOCAB_SIZE),
        (True, True, bekern_full.FULL_VOCAB_SIZE),
    ],
)
def test_grpo_step_backward_finite_nonzero_grads(
    bekern_full_mode: bool,
    aniso: bool,
    expected_vocab: int,
):
    torch.manual_seed(1234)
    model = _make_tiny_v2_model(bekern_full_mode=bekern_full_mode, aniso=aniso)
    assert model.cfg.vocab_size == expected_vocab
    ref_model = tgr.make_frozen_reference(model)

    # Perturb model slightly relative to frozen ref_model so KL anchor is active
    with torch.no_grad():
        model.lm_head.weight.add_(0.05 * torch.randn_like(model.lm_head.weight))

    ref_weights_before = {k: v.clone() for k, v in ref_model.state_dict().items()}

    images = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    sample_ref = (
        "<schema:full> clef-G2 k0 t4/4 quarter C 4 quarter D 4 bar"
        if bekern_full_mode
        else "clef-G2 k0 t4/4 quarter C 4 quarter D 4 bar"
    )
    ref_batch = [sample_ref, []]  # 1 music row + 1 neg_control row

    cfg = tgr.GRPOTrainerConfig(
        group_size=4,
        max_len=10,
        temperature=0.9,
        top_p=0.95,
        clip_eps=0.2,
        kl_beta=0.04,
        use_grammar=True,
    )

    model.train()
    loss, stats = tgr.grpo_rlvr_step(model, ref_model, images, ref_batch, cfg=cfg)
    assert torch.isfinite(loss)
    assert stats["n_neg_ctrl"] == 1
    assert stats["kl_loss"] >= 0.0
    assert 0.0 <= stats["zero_var_frac"] <= 1.0

    loss.backward()

    # Verify finite non-zero gradients on policy model
    nonzero_grad_params = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
            if float(p.grad.abs().sum().item()) > 0.0:
                nonzero_grad_params += 1
    assert nonzero_grad_params > 0, "Expected non-zero gradients across policy parameters"
    assert model.lm_head.weight.grad is not None
    assert float(model.lm_head.weight.grad.abs().sum().item()) > 0.0

    # Verify frozen reference model has no gradients and unchanged weights
    for name, p in ref_model.named_parameters():
        assert p.grad is None, f"Frozen ref param {name} should not receive gradients"
        assert torch.equal(p, ref_weights_before[name])


def test_grpo_neg_control_adaptive_max_len_cap_and_zero_var_tracking():
    torch.manual_seed(99)
    model = _make_tiny_v2_model(bekern_full_mode=False, aniso=False)
    ref_model = tgr.make_frozen_reference(model)
    images = torch.rand((1, 3, 64, 64), dtype=torch.float32)

    cfg = tgr.GRPOTrainerConfig(
        group_size=2,
        max_len=128,
        temperature=0.8,
        top_p=0.95,
        clip_eps=0.2,
        kl_beta=0.04,
        use_grammar=True,
    )
    loss, stats = tgr.grpo_rlvr_step(model, ref_model, images, [[]], cfg=cfg)
    assert torch.isfinite(loss)
    assert stats["n_neg_ctrl"] == 1
    # BOS + at most 64 generated tokens when all rows in batch are neg_control
    assert stats["seq_len"] <= 65
    assert "zero_var_frac" in stats
    assert stats["zero_var_frac"] in (0.0, 1.0)


# ---------------------------------------------------------------------------
# 4. CLI Flags & --cpu-smoke End-to-End Tests
# ---------------------------------------------------------------------------

def test_cli_flags_and_cpu_smoke():
    parser = tgr.build_arg_parser()
    args = parser.parse_args(
        [
            "--bekern-full",
            "--aniso-patch-merger",
            "--max-mem-tokens",
            "6144",
            "--no-cudnn",
            "--bf16",
            "--kl-beta",
            "0.04",
            "--group-size",
            "4",
            "--max-steps",
            "2",
            "--save-every",
            "1",
            "--cpu-smoke",
        ]
    )
    assert args.bekern_full is True
    assert args.aniso_patch_merger is True
    assert args.max_mem_tokens == 6144
    assert args.no_cudnn is True
    assert args.bf16 is True
    assert math.isclose(args.kl_beta, 0.04, abs_tol=1e-9)
    assert args.group_size == 4
    assert args.max_steps == 2
    assert args.save_every == 1
    assert args.cpu_smoke is True

    # Run 2-step CPU smoke on 746-vocab bekern-full + aniso
    res_full = tgr.run_cpu_smoke(args)
    assert res_full["vocab_size"] == bekern_full.FULL_VOCAB_SIZE
    assert res_full["steps"] == 2
    assert len(res_full["history"]) == 2
    for row in res_full["history"]:
        assert math.isfinite(row["loss"])

    # Run 2-step CPU smoke on 265-vocab v2a
    args_v2a = parser.parse_args(["--max-steps", "2", "--group-size", "4", "--cpu-smoke"])
    res_v2a = tgr.run_cpu_smoke(args_v2a)
    assert res_v2a["vocab_size"] == 265
    assert res_v2a["steps"] == 2
    assert len(res_v2a["history"]) == 2


# ---------------------------------------------------------------------------
# 5. NorthStar Verifier v2 Tests (EOS, Dropped-Sys Cliff, Meter, Loop, Expr/L3)
# ---------------------------------------------------------------------------

_VALID_BEKERN_TWO_SYS = (
    "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
    "half G 4 half A 4 bar "
    "<sys> "
    "clef-G-2 key+0 quarter B 4 quarter C 5 quarter D 5 quarter E 5 bar "
    "whole C 5 bar"
)

_VALID_BEKERN_FOUR_SYS = " <sys> ".join(
    [
        "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar",
        "clef-G-2 key+0 half G 4 half A 4 bar",
        "clef-G-2 key+0 quarter B 4 quarter C 5 quarter D 5 quarter E 5 bar",
        "clef-G-2 key+0 whole C 5 bar",
    ]
)


def test_reward_no_eos_truncation_penalty():
    res_eos = tgr.compute_omr_sequence_reward(
        _VALID_BEKERN_TWO_SYS, _VALID_BEKERN_TWO_SYS, terminated_eos=True
    )
    res_trunc = tgr.compute_omr_sequence_reward(
        _VALID_BEKERN_TWO_SYS, _VALID_BEKERN_TWO_SYS, terminated_eos=False
    )
    assert math.isclose(res_eos["reward"], 1.0, abs_tol=1e-6)
    assert res_eos["no_eos_penalty"] == 0.0
    assert res_trunc["no_eos_penalty"] == 1.0
    assert math.isclose(res_eos["reward"] - res_trunc["reward"], 0.30, abs_tol=1e-6)


def test_reward_dropped_system_cliff_penalty():
    systems = _VALID_BEKERN_FOUR_SYS.split(" <sys> ")
    # 3/4 systems: ratio == 0.75 and pred_sys == ref_sys - 1 -> NO cliff penalty
    pred_3of4 = " <sys> ".join(systems[:3])
    res_3of4 = tgr.compute_omr_sequence_reward(pred_3of4, _VALID_BEKERN_FOUR_SYS)
    assert res_3of4["n_sys_ref"] == 4
    assert res_3of4["n_sys_pred"] == 3
    assert res_3of4["dropped_system_penalty"] == 0.0

    # 2/4 systems: pred_sys < ref_sys - 1 AND 2/4 = 0.50 < 0.75 -> -0.35 cliff penalty
    pred_2of4 = " <sys> ".join(systems[:2])
    res_2of4 = tgr.compute_omr_sequence_reward(pred_2of4, _VALID_BEKERN_FOUR_SYS)
    assert res_2of4["n_sys_pred"] == 2
    assert res_2of4["dropped_system_penalty"] == 1.0
    assert res_2of4["reward"] < res_3of4["reward"] - 0.35

    # 1/2 systems: ratio = 0.50 < 0.75 -> -0.35 cliff penalty even though diff == 1
    pred_1of2 = _VALID_BEKERN_TWO_SYS.split(" <sys> ")[0]
    res_1of2 = tgr.compute_omr_sequence_reward(pred_1of2, _VALID_BEKERN_TWO_SYS)
    assert res_1of2["dropped_system_penalty"] == 1.0


def test_reward_meter_conservation_and_violation():
    res_ok = tgr.compute_omr_sequence_reward(_VALID_BEKERN_TWO_SYS, _VALID_BEKERN_TWO_SYS)
    assert math.isclose(res_ok["r_meter"], 1.0, abs_tol=1e-6)
    assert math.isclose(res_ok["reward"], 1.0, abs_tol=1e-6)

    # Break interior bar beat count (3 quarters in 4/4 instead of 4 quarters / 2 halves)
    broken_meter = (
        "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        "quarter G 4 quarter A 4 quarter B 4 bar "
        "<sys> "
        "clef-G-2 key+0 quarter B 4 quarter C 5 quarter D 5 bar "
        "whole C 5 bar"
    )
    res_bad = tgr.compute_omr_sequence_reward(broken_meter, _VALID_BEKERN_TWO_SYS)
    assert res_bad["r_meter"] < 0.5
    assert res_bad["reward"] < res_ok["reward"]


def test_reward_repetition_loop_penalty():
    # 8-token pattern repeated 5 times -> triggers rlvr_grpo.has_repetition_loop
    unit = "quarter C 4 quarter D 4 bar"  # 7 tokens -> use 8 tokens
    unit8 = "quarter C 4 quarter D 4 half E 4"  # 9 tokens
    looped = _VALID_BEKERN_TWO_SYS + " " + " ".join([unit8] * 5)
    res_loop = tgr.compute_omr_sequence_reward(looped, _VALID_BEKERN_TWO_SYS)
    assert res_loop["has_loop"] is True
    assert res_loop["loop_penalty"] == 1.0

    # Non-looping baseline has loop_penalty == 0.0
    res_clean = tgr.compute_omr_sequence_reward(_VALID_BEKERN_TWO_SYS, _VALID_BEKERN_TWO_SYS)
    assert res_clean["has_loop"] is False
    assert res_clean["loop_penalty"] == 0.0
    assert res_loop["reward"] < res_clean["reward"] - 0.35


def test_reward_expr_layer3_f1_weight():
    ref_full = (
        "<schema:full> "
        "<tempo> Allegro </text_span> "
        "clef-G-2 key+0 time-4-4 dyn-f quarter C 4 stacc quarter D 4 quarter E 4 quarter F 4 bar "
        "half G 4 half A 4 bar"
    )
    # Exact match with layer_mask == 15 -> reward == 1.0, expr_l3_f1 == 1.0
    res_exact = tgr.compute_omr_sequence_reward(ref_full, ref_full, layer_mask=15)
    assert res_exact["use_expr_weight"] is True
    assert math.isclose(res_exact["expr_l3_f1"], 1.0, abs_tol=1e-6)
    assert math.isclose(res_exact["reward"], 1.0, abs_tol=1e-6)

    # Prediction drops all expressive & Layer-3 tokens -> expr_l3_f1 == 0.0
    pred_no_expr = (
        "<schema:full> "
        "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        "half G 4 half A 4 bar"
    )
    res_no_expr_full = tgr.compute_omr_sequence_reward(pred_no_expr, ref_full, layer_mask=15)
    assert res_no_expr_full["use_expr_weight"] is True
    assert math.isclose(res_no_expr_full["expr_l3_f1"], 0.0, abs_tol=1e-6)

    # Same prediction on legacy v2a row (layer_mask=6) -> expr weight disabled
    res_no_expr_v2a = tgr.compute_omr_sequence_reward(pred_no_expr, ref_full, layer_mask=6)
    assert res_no_expr_v2a["use_expr_weight"] is False
    assert res_no_expr_full["reward"] < res_no_expr_v2a["reward"]


# ---------------------------------------------------------------------------
# 6. Dr. GRPO Loss Parity, Fixed-Length Normalization & Zero-Var Skip Tests
# ---------------------------------------------------------------------------

def test_dr_grpo_loss_fixed_length_and_legacy_parity():
    rewards = torch.tensor([[0.2, 0.5, 0.8, 0.9]], dtype=torch.float32)

    # Legacy mode (dr_grpo=False) matches rlvr_grpo.grpo_loss bit-for-bit
    adv_legacy = tgr.compute_advantages(rewards, dr_grpo=False, eps=1e-6)
    adv_ref = rlvr_grpo.compute_group_advantages(rewards, eps=1e-6)
    assert torch.allclose(adv_legacy, adv_ref, atol=1e-7)

    old_lp = torch.full((1, 4, 8), -1.2, dtype=torch.float32)
    ref_lp = old_lp - 0.1
    new_lp = (old_lp + 0.05).detach().requires_grad_(True)
    mask = torch.ones((1, 4, 8), dtype=torch.float32)
    mask[:, :, 4:] = 0.0  # 4 active tokens per rollout

    out_legacy = tgr.compute_grpo_loss(
        new_lp, old_lp, ref_lp, adv_legacy, mask, clip_eps=0.2, kl_beta=0.04, dr_grpo=False
    )
    out_rlvr = rlvr_grpo.grpo_loss(
        new_lp, old_lp, ref_lp, adv_ref, mask, clip_eps=0.2, kl_beta=0.04
    )
    for k in ("loss", "pg_loss", "kl_loss", "mean_ratio", "clip_frac"):
        assert torch.allclose(out_legacy[k], out_rlvr[k], atol=1e-7), f"Mismatch on {k}"

    # Dr. GRPO advantages are mean-centered without std division
    adv_dr = tgr.compute_advantages(rewards, dr_grpo=True)
    assert torch.allclose(adv_dr, rewards - rewards.mean(dim=-1, keepdim=True), atol=1e-7)

    # Dr. GRPO divides pg_loss by constant (B*G*max_gen_len) instead of variable mask.sum():
    # doubling active tokens with identical per-token pg values doubles pg_loss linearly,
    # while kl_loss is always token-averaged (tok_denom) so short pages keep equal KL strength!
    mask_short = torch.zeros((1, 4, 8), dtype=torch.float32)
    mask_short[:, :, :4] = 1.0
    mask_long = torch.ones((1, 4, 8), dtype=torch.float32)

    # Give each rollout a distinct constant ratio so pg_loss != 0 under mean-centered adv_dr
    per_rollout_delta = torch.tensor([[[0.02], [0.06], [0.10], [0.14]]], dtype=torch.float32)
    new_lp_var = (old_lp + per_rollout_delta).detach().requires_grad_(True)

    out_short = tgr.compute_grpo_loss(
        new_lp_var, old_lp, ref_lp, adv_dr, mask_short, clip_eps=0.2, kl_beta=0.04, dr_grpo=True, max_gen_len=1536
    )
    out_long = tgr.compute_grpo_loss(
        new_lp_var, old_lp, ref_lp, adv_dr, mask_long, clip_eps=0.2, kl_beta=0.04, dr_grpo=True, max_gen_len=1536
    )
    assert math.isclose(
        float(out_long["pg_loss"].item()), 2.0 * float(out_short["pg_loss"].item()), rel_tol=1e-5
    )
    assert math.isclose(
        float(out_long["kl_loss"].item()), float(out_short["kl_loss"].item()), rel_tol=1e-5
    )


def test_zero_var_skip_skips_cleanly():
    torch.manual_seed(7)
    model = _make_tiny_v2_model(bekern_full_mode=False, aniso=False)
    ref_model = tgr.make_frozen_reference(model)
    images = torch.rand((1, 3, 64, 64), dtype=torch.float32)

    # Temperature=0.0 (greedy) guarantees all G=4 rollouts are identical -> zero variance!
    cfg = tgr.GRPOTrainerConfig(
        group_size=4,
        max_len=8,
        temperature=0.0,
        top_p=1.0,
        dr_grpo=True,
        zero_var_skip=True,
        use_grammar=True,
    )
    loss, stats = tgr.grpo_rlvr_step(model, ref_model, images, [_VALID_BEKERN_TWO_SYS], cfg=cfg)
    assert stats["skipped_zero_var"] is True
    assert math.isclose(stats["zero_var_frac"], 1.0, abs_tol=1e-6)
    assert math.isclose(float(loss.detach().item()), 0.0, abs_tol=1e-7)
    assert math.isclose(stats["loss"], 0.0, abs_tol=1e-7)


# ---------------------------------------------------------------------------
# 7. Hard-HW Photo & T4 Curriculum Sampler Tests
# ---------------------------------------------------------------------------

def test_hw_curriculum_sampler_stratification_and_t4_boost():
    import random as _random

    rows = [
        (Path("data/hw/solo_page1.png"), [Path("s1.bekern")], "real_hw", "full", 15),
        (Path("data/hw/t4_quartet_page2.png"), [Path("s2.bekern")], "real_hw", "full", 15),
        (Path("data/hw/photo_degraded_page3.png"), [Path("s3.bekern")], "synth_hw", "full", 15),
        (Path("data/printed/clean_p1.png"), [Path("p1.bekern")], "printed", "full", 15),
        (Path("data/printed/photo_t4_p2.png"), [Path("p2.bekern")], "printed", "full", 15),
        (Path("data/nc/blank_p1.png"), [], "neg_control", "full", 15),
    ]
    weights, summary = tgr.compute_hw_curriculum_weights(rows)
    assert len(weights) == len(rows)
    assert math.isclose(sum(weights), 1.0, abs_tol=1e-7)
    assert summary["hw"] == 3
    assert summary["printed"] == 2
    assert summary["nc"] == 1
    assert summary["t4_hw"] == 1

    # Exact 70% HW / 20% hard printed / 10% NC bucket probability masses
    assert math.isclose(sum(weights[:3]), 0.70, abs_tol=1e-6)
    assert math.isclose(sum(weights[3:5]), 0.20, abs_tol=1e-6)
    assert math.isclose(weights[5], 0.10, abs_tol=1e-6)

    # T4 HW row gets 2.0x weight over plain HW row
    assert math.isclose(weights[1] / weights[0], 2.0, rel_tol=1e-6)
    # Photo HW row gets 1.25x weight over plain HW row
    assert math.isclose(weights[2] / weights[0], 1.25, rel_tol=1e-6)
    # Hard/photo printed row gets 2.0x weight over plain printed row
    assert math.isclose(weights[4] / weights[3], 2.0, rel_tol=1e-6)

    # Empirical sampling sanity check
    sampler = tgr.CurriculumSampler(rows)
    rng = _random.Random(123)
    counts = {"hw": 0, "printed": 0, "nc": 0}
    for _ in range(2000):
        _, bkt = sampler.sample(rng)
        counts[bkt] += 1
    assert 0.65 < counts["hw"] / 2000.0 < 0.75
    assert 0.16 < counts["printed"] / 2000.0 < 0.24
    assert 0.07 < counts["nc"] / 2000.0 < 0.13

    # Graceful renormalization when NC bucket is empty
    w_no_nc, _ = tgr.compute_hw_curriculum_weights(rows[:5])
    assert math.isclose(sum(w_no_nc[:3]), 0.70 / 0.90, abs_tol=1e-6)
    assert math.isclose(sum(w_no_nc[3:5]), 0.20 / 0.90, abs_tol=1e-6)

    # Online photo aug preserves shape, [0, 1] range, and determinism
    img = torch.full((3, 32, 32), 0.75, dtype=torch.float32)
    aug1 = tgr.apply_online_photo_aug(img, _random.Random(77))
    aug2 = tgr.apply_online_photo_aug(img, _random.Random(77))
    assert aug1.shape == img.shape
    assert torch.equal(aug1, aug2)
    assert float(aug1.min().item()) >= 0.0
    assert float(aug1.max().item()) <= 1.0
    assert not torch.equal(aug1, img)


# ---------------------------------------------------------------------------
# 8. CLI Defaults & --cpu-smoke --bekern-full --max-steps 1 End-to-End Test
# ---------------------------------------------------------------------------

def test_cli_defaults_and_cpu_smoke_bekern_full_1step():
    parser = tgr.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.max_len == 1536
    assert defaults.dr_grpo is True
    assert defaults.zero_var_skip is True
    assert defaults.hw_curriculum is True

    # --max-gen-len alias and --no-* toggles
    custom = parser.parse_args(
        ["--max-gen-len", "1024", "--no-dr-grpo", "--no-zero-var-skip", "--no-hw-curriculum"]
    )
    assert custom.max_len == 1024
    assert custom.dr_grpo is False
    assert custom.zero_var_skip is False
    assert custom.hw_curriculum is False

    # End-to-end main() smoke with --cpu-smoke --bekern-full --max-steps 1
    rc = tgr.main(["--cpu-smoke", "--bekern-full", "--max-steps", "1"])
    assert rc == 0


# ---------------------------------------------------------------------------
# 9. Unlabeled Real-HW Structural GRPO Tests (--unlabeled-hw-manifest / 70/30)
# ---------------------------------------------------------------------------

def test_unlabeled_structural_reward_valid_vs_broken_loop_trunc_and_sys_consistency():
    # 1. Valid 2-system bekern with matching expected_sys_count=2.0 -> high reward
    res_ok = tgr.compute_unlabeled_omr_sequence_reward(
        _VALID_BEKERN_TWO_SYS, terminated_eos=True, expected_sys_count=2.0
    )
    assert res_ok["is_unlabeled"] is True
    assert res_ok["parse_ok"] is True
    assert math.isclose(res_ok["r_meter"], 1.0, abs_tol=1e-6)
    assert math.isclose(res_ok["r_sys_consist"], 1.0, abs_tol=1e-6)
    assert math.isclose(res_ok["r_density"], 1.0, abs_tol=1e-6)
    assert res_ok["reward"] > 0.90

    # 2. Valid bekern-full with Layer-3 text spans & dynamics -> also high reward
    valid_full = (
        "<schema:full> <tempo> Allegro </text_span> "
        "clef-G-2 key+0 time-4-4 dyn-f quarter C 4 stacc quarter D 4 quarter E 4 quarter F 4 bar "
        "half G 4 half A 4 bar <sys> "
        "clef-G-2 key+0 quarter B 4 quarter C 5 quarter D 5 quarter E 5 bar whole C 5 bar"
    )
    res_full = tgr.compute_unlabeled_omr_sequence_reward(
        valid_full, terminated_eos=True, expected_sys_count=2.0
    )
    assert res_full["parse_ok"] is True
    assert res_full["reward"] > 0.90

    # 3. Empty or syntax-invalid sequence -> 0.0
    assert tgr.compute_unlabeled_omr_sequence_reward([], terminated_eos=True)["reward"] == 0.0
    assert tgr.compute_unlabeled_omr_sequence_reward("bar bar bar", terminated_eos=True)["reward"] == 0.0

    # 4. Broken meter -> strictly lower reward
    broken_meter = (
        "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        "quarter G 4 quarter A 4 quarter B 4 bar <sys> "
        "clef-G-2 key+0 quarter B 4 quarter C 5 quarter D 5 bar whole C 5 bar"
    )
    res_bad_meter = tgr.compute_unlabeled_omr_sequence_reward(
        broken_meter, terminated_eos=True, expected_sys_count=2.0
    )
    assert res_bad_meter["r_meter"] < 0.5
    assert res_bad_meter["reward"] < res_ok["reward"] - 0.25

    # 5. Truncation (terminated_eos=False) -> strictly lower than clean <eos>
    res_trunc = tgr.compute_unlabeled_omr_sequence_reward(
        _VALID_BEKERN_TWO_SYS, terminated_eos=False, expected_sys_count=2.0
    )
    assert res_trunc["no_eos_penalty"] == 1.0
    assert res_trunc["reward"] < res_ok["reward"] - 0.25

    # 6. Repetition loop -> heavily penalized
    unit9 = "quarter C 4 quarter D 4 half E 4"
    looped = _VALID_BEKERN_TWO_SYS + " " + " ".join([unit9] * 5)
    res_loop = tgr.compute_unlabeled_omr_sequence_reward(
        looped, terminated_eos=True, expected_sys_count=2.0
    )
    assert res_loop["has_loop"] is True
    assert res_loop["loop_penalty"] == 1.0
    assert res_loop["reward"] < 0.25

    # 7. SysCountHead / visual staff-count mismatch (1 system emitted when 4 expected)
    one_sys = _VALID_BEKERN_FOUR_SYS.split(" <sys> ")[0]
    res_match4 = tgr.compute_unlabeled_omr_sequence_reward(
        _VALID_BEKERN_FOUR_SYS, terminated_eos=True, expected_sys_count=4.0
    )
    res_drop1of4 = tgr.compute_unlabeled_omr_sequence_reward(
        one_sys, terminated_eos=True, expected_sys_count=4.0
    )
    assert res_drop1of4["n_sys_pred"] == 1
    assert math.isclose(res_drop1of4["r_sys_consist"], 0.25, abs_tol=1e-6)
    assert res_drop1of4["dropped_system_penalty"] == 1.0
    assert res_drop1of4["reward"] < res_match4["reward"] - 0.12

    # 8. Rest-bar collapse (mostly bar-rest) -> penalized via r_density
    rest_collapse = (
        "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        + " ".join(["bar-rest bar"] * 6)
    )
    res_rest = tgr.compute_unlabeled_omr_sequence_reward(
        rest_collapse, terminated_eos=True, expected_sys_count=1.0
    )
    assert res_rest["r_density"] < 0.5
    assert res_rest["reward"] < res_ok["reward"]


def test_visual_sys_count_and_mixed_grpo_step_with_syscount_head():
    # White page with 3 distinct dark horizontal staff bands -> visual estimate == 3.0
    img_bands = torch.ones((3, 96, 64), dtype=torch.float32)
    for y0 in (12, 42, 72):
        img_bands[:, y0 : y0 + 8, 6:58] = 0.1
    est = tgr.estimate_visual_system_count(img_bands)
    assert est == 3.0

    # Blank uniform page -> None
    assert tgr.estimate_visual_system_count(torch.ones((3, 64, 64), dtype=torch.float32)) is None

    # End-to-end mixed [labeled, neg_control, unlabeled] GRPO step with SysCountHead enabled
    torch.manual_seed(2026)
    cfg_v2 = train_uni_v2.uni_omr_v2_tiny(
        max_mem_tokens=256,
        use_sys_y_aux=False,
        use_sys_count_aux=True,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    model = UniOMRv2Net(cfg_v2)
    ref_model = tgr.make_frozen_reference(model)
    assert ref_model.sys_count_head is not None

    with torch.no_grad():
        model.lm_head.weight.add_(0.05 * torch.randn_like(model.lm_head.weight))

    images = torch.rand((3, 3, 64, 64), dtype=torch.float32)
    ref_batch = [_VALID_BEKERN_TWO_SYS, [], None]
    grpo_cfg = tgr.GRPOTrainerConfig(
        group_size=4,
        max_len=10,
        temperature=0.9,
        top_p=0.95,
        dr_grpo=True,
        zero_var_skip=False,
        use_grammar=True,
    )

    model.train()
    loss, stats = tgr.grpo_rlvr_step(
        model,
        ref_model,
        images,
        ref_batch,
        cfg=grpo_cfg,
        is_unlabeled_batch=[False, False, True],
    )
    assert torch.isfinite(loss)
    assert stats["n_unlabeled"] == 1
    assert stats["n_neg_ctrl"] == 1
    assert "mean_unlabeled_reward" in stats
    assert "mean_labeled_reward" in stats

    loss.backward()
    assert model.lm_head.weight.grad is not None
    assert torch.isfinite(model.lm_head.weight.grad).all()
    assert float(model.lm_head.weight.grad.abs().sum().item()) > 0.0
    for p in ref_model.parameters():
        assert p.grad is None


def test_unlabeled_manifest_loader_and_mixed_70_30_batch_sampling(tmp_path: Path):
    import random as _random

    # Write a tiny 3-row unlabeled real-HW JSONL manifest covering diverse schema keys
    manifest_p = tmp_path / "unlabeled_hw.jsonl"
    manifest_p.write_text(
        "\n".join(
            [
                '{"image": "rism_0001.png", "n_sys": 4, "domain": "rism_hw"}',
                '{"image_path": "modern20c_0002.jpg", "expected_sys_count": 3}',
                '{"path": "archival_0003.png"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    urows = tgr.load_unlabeled_hw_manifest_rows(manifest_p, check_exists=False)
    assert len(urows) == 3
    assert urows[0].expected_sys_count == 4.0
    assert urows[0].domain == "rism_hw"
    assert urows[1].expected_sys_count == 3.0
    assert urows[2].expected_sys_count is None

    labeled_rows = [
        (Path("data/hw/solo_p1.png"), [Path("s1.bekern")], "real_hw", "full", 15),
        (Path("data/printed/p1.png"), [Path("p1.bekern")], "printed", "full", 15),
        (Path("data/nc/blank.png"), [], "neg_control", "full", 15),
    ]
    sampler = tgr.CurriculumSampler(labeled_rows)

    # Backward-compat: unlabeled_frac=0.0 -> 0% unlabeled
    rng0 = _random.Random(42)
    items0 = tgr.sample_mixed_batch_items(
        200, labeled_rows, rng0, sampler=sampler, unlabeled_rows=urows, unlabeled_frac=0.0
    )
    assert sum(1 for it in items0 if it["is_unlabeled"]) == 0

    # Mixed 70/30 sampling -> ~30% unlabeled real-HW, ~70% labeled anchor
    rng30 = _random.Random(42)
    items30 = tgr.sample_mixed_batch_items(
        2000, labeled_rows, rng30, sampler=sampler, unlabeled_rows=urows, unlabeled_frac=0.30
    )
    n_unlab = sum(1 for it in items30 if it["is_unlabeled"])
    unlab_rate = n_unlab / 2000.0
    assert 0.26 < unlab_rate < 0.34, f"Expected ~0.30 unlabeled rate, got {unlab_rate:.4f}"
    for it in items30:
        if it["is_unlabeled"]:
            assert it["bekern_paths"] is None
            assert it["bucket"] == "hw"
        else:
            assert it["bekern_paths"] is not None


def test_cli_unlabeled_flags_and_cpu_smoke_unlabeled():
    parser = tgr.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.unlabeled_hw_manifest is None
    assert defaults.unlabeled_frac == 0.0

    parsed = parser.parse_args(
        ["--unlabeled-hw-manifest", "rism_unlabeled.jsonl", "--unlabeled-frac", "0.30"]
    )
    assert parsed.unlabeled_hw_manifest == "rism_unlabeled.jsonl"
    assert math.isclose(parsed.unlabeled_frac, 0.30, abs_tol=1e-9)

    smoke_args = parser.parse_args(
        ["--cpu-smoke", "--bekern-full", "--unlabeled-frac", "0.30", "--max-steps", "1"]
    )
    res = tgr.run_cpu_smoke(smoke_args)
    assert res["use_unlabeled_smoke"] is True
    assert res["steps"] == 1
    assert res["history"][0]["n_unlabeled"] == 1.0
    assert math.isfinite(res["history"][0]["loss"])

    rc = tgr.main(["--cpu-smoke", "--bekern-full", "--unlabeled-frac", "0.30", "--max-steps", "1"])
    assert rc == 0


# ---------------------------------------------------------------------------
# 10. Silent Bug B3 Regression Tests (KL Parity, DP bar_note_f1, Clip, GradAccum, Unlabeled)
# ---------------------------------------------------------------------------

def test_b3_kl_loss_short_nc_vs_long_music_equal_per_token_strength():
    """Prove 20-token NC and 1500-token music rollouts get identical KL strength under Dr. GRPO."""
    delta = 0.25  # ref_lp - new_lp
    expected_kl = math.exp(delta) - delta - 1.0

    # Short 20-token NC rollout (zero advantages so total_loss == kl_beta * kl_loss)
    new_short = torch.full((1, 4, 20), -1.25, dtype=torch.float32, requires_grad=True)
    old_short = new_short.detach().clone()
    ref_short = old_short + delta
    mask_short = torch.ones((1, 4, 20), dtype=torch.float32)
    adv_zero = torch.zeros((1, 4), dtype=torch.float32)

    out_short = tgr.compute_grpo_loss(
        new_short, old_short, ref_short, adv_zero, mask_short,
        kl_beta=0.04, dr_grpo=True, max_gen_len=1536,
    )
    out_short["loss"].backward()

    # Long 1500-token music rollout with identical per-token KL divergence
    new_long = torch.full((1, 4, 1500), -1.25, dtype=torch.float32, requires_grad=True)
    old_long = new_long.detach().clone()
    ref_long = old_long + delta
    mask_long = torch.ones((1, 4, 1500), dtype=torch.float32)

    out_long = tgr.compute_grpo_loss(
        new_long, old_long, ref_long, adv_zero, mask_long,
        kl_beta=0.04, dr_grpo=True, max_gen_len=1536,
    )
    out_long["loss"].backward()

    # Equal per-token average KL loss (1.0x parity, NOT 75x weaker on short pages!)
    assert math.isclose(float(out_short["kl_loss"].item()), expected_kl, rel_tol=1e-5)
    assert math.isclose(float(out_long["kl_loss"].item()), expected_kl, rel_tol=1e-5)
    assert math.isclose(
        float(out_short["kl_loss"].item()), float(out_long["kl_loss"].item()), rel_tol=1e-6
    )

    # Total KL gradient sum across sequence is identical (1.0x parity)
    assert new_short.grad is not None and new_long.grad is not None
    assert math.isclose(
        float(new_short.grad.sum().item()), float(new_long.grad.sum().item()), rel_tol=1e-4
    )
    # Dead W_NC_FP constant is removed
    assert not hasattr(tgr, "W_NC_FP")


def test_b3_dp_bar_note_f1_one_bar_shift_staff_dot_chord_and_speed():
    """Prove Needleman-Wunsch DP bar_note_f1 survives 1-bar shift (>=0.85), respects staff/dot/chord, and runs <2ms/page."""
    import rlvr_verifier

    steps = ["C", "D", "E", "F", "G", "A", "B"]
    # Build a 16-bar score where every bar has unique pitch/octave pairs
    bars_toks = []
    for m in range(16):
        octv = str(3 + (m // 7))
        s0 = steps[m % 7]
        s1 = steps[(m + 1) % 7]
        s2 = steps[(m + 2) % 7]
        s3 = steps[(m + 3) % 7]
        bars_toks.append(f"quarter {s0} {octv} quarter {s1} {octv} quarter {s2} {octv} quarter {s3} {octv}")

    ref_str = "clef-G-2 key+0 time-4-4 " + " bar ".join(bars_toks) + " bar"
    # Drop the very first barline (merging bar 0 and bar 1, shifting bars 2..15 by 1 index!)
    hyp_shifted_str = (
        "clef-G-2 key+0 time-4-4 "
        + bars_toks[0] + " " + bars_toks[1] + " bar "
        + " bar ".join(bars_toks[2:]) + " bar"
    )
    _, ref_bars, _, _ = rlvr_verifier._parse_bekern_structure(ref_str.split())
    _, hyp_bars, _, _ = rlvr_verifier._parse_bekern_structure(hyp_shifted_str.split())
    assert len(ref_bars) == 16 and len(hyp_bars) == 15

    f1_shifted = rlvr_verifier._compute_bar_note_f1(hyp_bars, ref_bars)
    # 15 of 16 bars (60/64 notes = 0.9375) align cleanly instead of crashing to ~0.05!
    assert f1_shifted >= 0.85, f"Expected DP bar_note_f1 >= 0.85 on 1-bar drop, got {f1_shifted:.4f}"

    # Respects <staff>: moving a note across <staff> changes its staff index
    ref_staff = "clef-G-2 quarter C 4 quarter D 4 <staff> clef-F-4 quarter C 4 quarter D 4 bar".split()
    hyp_no_staff = "clef-G-2 quarter C 4 quarter D 4 quarter C 4 quarter D 4 bar".split()
    _, rb_s, _, _ = rlvr_verifier._parse_bekern_structure(ref_staff)
    _, hb_s, _, _ = rlvr_verifier._parse_bekern_structure(hyp_no_staff)
    assert math.isclose(rlvr_verifier._compute_bar_note_f1(hb_s, rb_s), 0.5, abs_tol=1e-6)

    # Respects dot: omitting dot on dotted notes lowers F1
    ref_dot = "clef-G-2 quarter C 4 dot eighth D 4 quarter E 4 dot eighth F 4 bar".split()
    hyp_nodot = "clef-G-2 quarter C 4 eighth D 4 quarter E 4 eighth F 4 bar".split()
    _, rb_d, _, _ = rlvr_verifier._parse_bekern_structure(ref_dot)
    _, hb_d, _, _ = rlvr_verifier._parse_bekern_structure(hyp_nodot)
    assert math.isclose(rlvr_verifier._compute_bar_note_f1(hb_d, rb_d), 0.5, abs_tol=1e-6)

    # Respects chord: omitting chord marker lowers F1
    ref_chord = "clef-G-2 quarter C 4 chord quarter E 4 chord quarter G 4 bar".split()
    hyp_nochord = "clef-G-2 quarter C 4 quarter E 4 quarter G 4 bar".split()
    _, rb_c, _, _ = rlvr_verifier._parse_bekern_structure(ref_chord)
    _, hb_c, _, _ = rlvr_verifier._parse_bekern_structure(hyp_nochord)
    assert math.isclose(rlvr_verifier._compute_bar_note_f1(hb_c, rb_c), 1.0 / 3.0, abs_tol=1e-6)

    # Speed test: 40-bar full page must run in < 2.0 ms/page in pure Python
    page40_bars = [bars_toks[i % 16] for i in range(40)]
    page40_ref = ("clef-G-2 key+0 time-4-4 " + " bar ".join(page40_bars) + " bar").split()
    page40_hyp = (
        "clef-G-2 key+0 time-4-4 "
        + page40_bars[0] + " " + page40_bars[1] + " bar "
        + " bar ".join(page40_bars[2:]) + " bar"
    ).split()
    _, r40, _, _ = rlvr_verifier._parse_bekern_structure(page40_ref)
    _, h40, _, _ = rlvr_verifier._parse_bekern_structure(page40_hyp)
    # Warm up
    rlvr_verifier._compute_bar_note_f1(h40, r40)
    t0 = time.perf_counter()
    n_iter = 50
    for _ in range(n_iter):
        f1_40 = rlvr_verifier._compute_bar_note_f1(h40, r40)
    avg_ms = ((time.perf_counter() - t0) / n_iter) * 1000.0
    assert f1_40 >= 0.95
    assert avg_ms < 2.0, f"Expected DP bar_note_f1 < 2.0 ms/page, got {avg_ms:.3f} ms"


def test_b3_clip_eps_noop_on_1_epoch_and_active_on_multi_epoch():
    """Prove clip_eps is disabled on 1-epoch on-policy updates and active when ppo_epochs > 1."""
    old_lp = torch.full((1, 4, 6), -1.0, dtype=torch.float32)
    ref_lp = old_lp.clone()
    # Large off-policy shift: ratio = exp(0.8) ~= 2.225 > 1 + 0.2
    new_lp = (old_lp + 0.8).detach().requires_grad_(True)
    adv = torch.tensor([[1.0, 1.0, -1.0, -1.0]], dtype=torch.float32)
    mask = torch.ones((1, 4, 6), dtype=torch.float32)

    out_noclip = tgr.compute_grpo_loss(
        new_lp, old_lp, ref_lp, adv, mask, clip_eps=0.2, apply_clip=False, kl_beta=0.04, dr_grpo=True
    )
    out_clip = tgr.compute_grpo_loss(
        new_lp, old_lp, ref_lp, adv, mask, clip_eps=0.2, apply_clip=True, kl_beta=0.04, dr_grpo=True
    )
    assert float(out_noclip["clip_frac"].item()) == 0.0
    assert float(out_clip["clip_frac"].item()) == 1.0
    assert not math.isclose(float(out_noclip["pg_loss"].item()), float(out_clip["pg_loss"].item()), rel_tol=1e-3)

    # Check grpo_rlvr_step stats["clip_active"] for ppo_epochs=1 vs ppo_epochs=2
    torch.manual_seed(42)
    model = _make_tiny_v2_model(bekern_full_mode=False, aniso=False)
    ref_model = tgr.make_frozen_reference(model)
    images = torch.rand((1, 3, 64, 64), dtype=torch.float32)

    _, stats_e1 = tgr.grpo_rlvr_step(
        model, ref_model, images, [_VALID_BEKERN_TWO_SYS],
        cfg=tgr.GRPOTrainerConfig(group_size=2, max_len=6, ppo_epochs=1, clip_eps=0.2, zero_var_skip=False),
    )
    assert stats_e1["clip_active"] is False
    assert stats_e1["clip_frac"] == 0.0

    _, stats_e2 = tgr.grpo_rlvr_step(
        model, ref_model, images, [_VALID_BEKERN_TWO_SYS],
        cfg=tgr.GRPOTrainerConfig(group_size=2, max_len=6, ppo_epochs=2, clip_eps=0.2, zero_var_skip=False),
    )
    assert stats_e2["clip_active"] is True


def test_b3_grad_accum_8_kl_and_pg_gradient_parity_and_zero_var_rescale():
    """Prove grad_accum=8 preserves exact pg+kl gradient scale (including with zero-var skips)."""
    torch.manual_seed(321)
    model = _make_tiny_v2_model(bekern_full_mode=False, aniso=False)
    ref_model = tgr.make_frozen_reference(model)
    with torch.no_grad():
        model.lm_head.weight.add_(0.05 * torch.randn_like(model.lm_head.weight))

    images = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    seq_ids = torch.tensor([[[1, 5, 6, 7, 8, 2], [1, 5, 9, 10, 11, 2]]], dtype=torch.long)
    action_mask = torch.ones((1, 2, 5), dtype=torch.float32)
    adv = torch.tensor([[0.4, -0.4]], dtype=torch.float32)

    with torch.inference_mode():
        ref_lp = tgr.compute_v2_sequence_logprobs(ref_model, images, seq_ids).clone()
    with torch.no_grad():
        old_lp = tgr.compute_v2_sequence_logprobs(model, images, seq_ids).clone()

    # 1. Baseline: grad_accum = 1
    model.zero_grad(set_to_none=True)
    new_lp_1 = tgr.compute_v2_sequence_logprobs(model, images, seq_ids)
    loss_1 = tgr.compute_grpo_loss(
        new_lp_1, old_lp, ref_lp, adv, action_mask,
        apply_clip=False, kl_beta=0.04, dr_grpo=True, max_gen_len=1536,
    )["loss"]
    loss_1.backward()
    grad_ga1 = model.lm_head.weight.grad.detach().clone()

    # 2. grad_accum = 8 (all 8 active micro-steps)
    grad_accum = 8
    model.zero_grad(set_to_none=True)
    for _ in range(grad_accum):
        new_lp_k = tgr.compute_v2_sequence_logprobs(model, images, seq_ids)
        loss_k = tgr.compute_grpo_loss(
            new_lp_k, old_lp, ref_lp, adv, action_mask,
            apply_clip=False, kl_beta=0.04, dr_grpo=True, max_gen_len=1536,
        )["loss"]
        (loss_k / float(grad_accum)).backward()
    grad_ga8 = model.lm_head.weight.grad.detach().clone()
    assert torch.allclose(grad_ga8, grad_ga1, rtol=1e-4, atol=1e-5)

    # 3. grad_accum = 8 with 5 zero-var skipped micro-steps (only 3 active) + rescale_accumulated_grads
    n_active = 3
    model.zero_grad(set_to_none=True)
    for _ in range(n_active):
        new_lp_k = tgr.compute_v2_sequence_logprobs(model, images, seq_ids)
        loss_k = tgr.compute_grpo_loss(
            new_lp_k, old_lp, ref_lp, adv, action_mask,
            apply_clip=False, kl_beta=0.04, dr_grpo=True, max_gen_len=1536,
        )["loss"]
        (loss_k / float(grad_accum)).backward()
    tgr.rescale_accumulated_grads(model, float(grad_accum) / float(n_active))
    grad_ga8_partial = model.lm_head.weight.grad.detach().clone()
    assert torch.allclose(grad_ga8_partial, grad_ga1, rtol=1e-4, atol=1e-5)


def test_b3_unlabeled_voice_overflow_collapse_and_unlabeled_frac_zero(tmp_path: Path):
    """Prove unlabeled voice-3/4 single-staff collapse is penalized and --unlabeled-frac 0.0 works cleanly."""
    # Single-staff header with voice-3/voice-4 overflow on an unlabeled page (expected_staves=None)
    collapsed_unlab = (
        "<schema:full> <staff-def> clef-G-2 key+0 time-4-4 "
        "voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 "
        "voice-3 whole G 3 bar"
    )
    clean_unlab = (
        "<schema:full> <staff-def> clef-G-2 key+0 time-4-4 "
        "voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"
    )
    res_collapsed = tgr.compute_unlabeled_omr_sequence_reward(
        collapsed_unlab, terminated_eos=True, expected_sys_count=1.0,
        enable_v23_struct_rewards=True, expected_staves=None,
    )
    res_clean = tgr.compute_unlabeled_omr_sequence_reward(
        clean_unlab, terminated_eos=True, expected_sys_count=1.0,
        enable_v23_struct_rewards=True, expected_staves=None,
    )
    assert res_collapsed["voice_overflow_collapse_penalty"] == 1.0
    assert res_clean["voice_overflow_collapse_penalty"] == 0.0
    assert res_collapsed["reward"] <= res_clean["reward"] - tgr.W_VOICE_OVERFLOW_COLLAPSE + 1e-6

    # Explicit expected_staves metadata in unlabeled JSONL manifest is parsed & respected
    manifest_p = tmp_path / "unlab_staves.jsonl"
    manifest_p.write_text('{"image": "sq_01.png", "n_sys": 2, "n_staves": 4}\n', encoding="utf-8")
    urows = tgr.load_unlabeled_hw_manifest_rows(manifest_p, check_exists=False)
    assert len(urows) == 1 and urows[0].expected_staves == 4

    # --unlabeled-frac 0.0 runs cleanly with zero crashes even if --unlabeled-hw-manifest is provided
    parser = tgr.build_arg_parser()
    args_zero = parser.parse_args(
        ["--cpu-smoke", "--bekern-full", "--unlabeled-hw-manifest", str(manifest_p), "--unlabeled-frac", "0.0", "--max-steps", "1"]
    )
    res_zero = tgr.run_cpu_smoke(args_zero)
    assert res_zero["use_unlabeled_smoke"] is False
    assert res_zero["history"][0]["n_unlabeled"] == 0.0
    assert math.isfinite(res_zero["history"][0]["loss"])

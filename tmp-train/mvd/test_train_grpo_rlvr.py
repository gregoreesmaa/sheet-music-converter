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
    # Append 12 hallucinated rest bars (exceeds saturation threshold of 10)
    runaway = _TWO_SYS_REF + " " + " ".join(["bar-rest bar"] * 12)
    res_runaway = tgr.compute_omr_sequence_reward(runaway, _TWO_SYS_REF)

    assert res_runaway["rest_bar_excess"] == 12
    assert math.isclose(res_runaway["rbe_penalty"], 1.0, abs_tol=1e-6)

    # Partial excess (5 rests -> 0.5 penalty)
    partial = _TWO_SYS_REF + " " + " ".join(["bar-rest bar"] * 5)
    res_partial = tgr.compute_omr_sequence_reward(partial, _TWO_SYS_REF)
    assert res_partial["rest_bar_excess"] == 5
    assert math.isclose(res_partial["rbe_penalty"], 0.5, abs_tol=1e-6)
    assert res_runaway["reward"] < res_partial["reward"] < 1.0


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

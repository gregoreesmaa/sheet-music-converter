"""CPU unit tests for EXP-L1 Verifiable-Reward GRPO (rlvr_verifier + train_uni_v2)."""

from __future__ import annotations

import copy
import math
import random
import sys
from pathlib import Path
from typing import List, Sequence

import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from rlvr_verifier import (
    _bit_parallel_lcs_len,
    compute_grpo_advantages,
    score_bekern_rollout,
)
from train_uni_v2 import (
    build_arg_parser,
    build_v2_config,
    rlvr_grpo_step,
    run_train_v2,
)
from uni_omr import BOS_ID, EOS_ID, PAD_ID, SYS_ID, UNI_ID_TO_TOKEN, UNI_TOKEN_TO_ID
from uni_omr_v2 import UniOMRv2Net


def _dp_lcs_len(a: Sequence[int], b: Sequence[int]) -> int:
    """Reference O(N*M) DP LCS for verifying bit-parallel LCS exactness."""
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        ai = a[i - 1]
        cur = [0] * (n + 1)
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    return prev[n]


def _encode_toks(toks: Sequence[str], wrap_bos_eos: bool = True) -> List[int]:
    ids = [UNI_TOKEN_TO_ID[t] for t in toks]
    if wrap_bos_eos:
        return [BOS_ID] + ids + [EOS_ID]
    return ids


def _make_reference_score() -> List[str]:
    """Multi-system (3 sys), multi-staff (voice-1..voice-4), 6-measure reference score."""
    sys1 = [
        "clef-G-2", "key+0", "time-4-4",
        "voice-1", "quarter", "C", "5", "quarter", "D", "5",
        "voice-2", "quarter", "G", "4", "quarter", "A", "4",
        "voice-3", "quarter", "E", "4", "quarter", "F", "4",
        "voice-4", "quarter", "C", "3", "quarter", "G", "2",
        "bar",
        "voice-1", "quarter", "E", "5", "quarter", "F", "5",
        "voice-2", "quarter", "B", "4", "quarter", "C", "5",
        "voice-3", "quarter", "G", "4", "quarter", "A", "4",
        "voice-4", "quarter", "A", "2", "quarter", "F", "2",
        "bar",
    ]
    sys2 = [
        "voice-1", "quarter", "G", "5", "quarter", "A", "5",
        "voice-2", "quarter", "D", "5", "quarter", "E", "5",
        "voice-3", "quarter", "B", "4", "quarter", "C", "5",
        "voice-4", "quarter", "D", "3", "quarter", "G", "2",
        "bar",
        "voice-1", "quarter", "B", "5", "quarter", "C", "6",
        "voice-2", "quarter", "F", "5", "quarter", "G", "5",
        "voice-3", "quarter", "D", "5", "quarter", "E", "5",
        "voice-4", "quarter", "E", "3", "quarter", "A", "2",
        "bar",
    ]
    sys3 = [
        "voice-1", "quarter", "A", "5", "quarter", "G", "5",
        "voice-2", "quarter", "E", "5", "quarter", "D", "5",
        "voice-3", "quarter", "C", "5", "quarter", "B", "4",
        "voice-4", "quarter", "F", "2", "quarter", "G", "2",
        "bar",
        "voice-1", "half", "C", "5",
        "voice-2", "half", "G", "4",
        "voice-3", "half", "E", "4",
        "voice-4", "half", "C", "3",
        "bar-light-heavy",
    ]
    return sys1 + ["<sys>"] + sys2 + ["<sys>"] + sys3


def test_bit_parallel_lcs_matches_reference_dp() -> None:
    rng = random.Random(12345)
    assert _bit_parallel_lcs_len([], []) == 0
    assert _bit_parallel_lcs_len([1, 2, 3], []) == 0
    assert _bit_parallel_lcs_len([1, 2, 3], [1, 2, 3]) == 3
    for _ in range(25):
        n1 = rng.randint(0, 80)
        n2 = rng.randint(0, 80)
        a = [rng.randint(0, 12) for _ in range(n1)]
        b = [rng.randint(0, 12) for _ in range(n2)]
        assert _bit_parallel_lcs_len(a, b) == _dp_lcs_len(a, b)


def test_reward_ordering_and_penalties() -> None:
    ref_toks = _make_reference_score()
    ref_ids = _encode_toks(ref_toks) + [PAD_ID, PAD_ID]

    # 1. Exact match (with extra trailing PAD after EOS)
    r_exact, m_exact = score_bekern_rollout(_encode_toks(ref_toks) + [PAD_ID], ref_ids, UNI_ID_TO_TOKEN)
    assert math.isclose(r_exact, 0.90, abs_tol=1e-6)
    assert m_exact["tok_lcs"] == 1.0
    assert m_exact["bar_note_f1"] == 1.0
    assert m_exact["sys_completeness"] == 1.0
    assert m_exact["rbe_penalty"] == 0.0
    assert m_exact["staff_drop_penalty"] == 0.0

    # 2. Bar-drift: insert an extra 'bar' right at the start of measure 1, shifting every downstream measure
    bar_drift_toks = ["clef-G-2", "key+0", "time-4-4", "bar"] + ref_toks[3:]
    r_bar_drift, m_bar_drift = score_bekern_rollout(_encode_toks(bar_drift_toks), ref_ids, UNI_ID_TO_TOKEN)
    assert r_bar_drift < 0.65, f"Expected bar-drift R < 0.65, got {r_bar_drift:.4f} ({m_bar_drift})"
    assert m_bar_drift["bar_note_f1"] < 0.25

    # 3. Rest-flood: replace most measures with excess bar-rest tokens
    rest_flood_toks = (
        ref_toks[:3]
        + ["voice-1", "bar-rest", "voice-2", "bar-rest", "voice-3", "bar-rest", "voice-4", "bar-rest", "bar"] * 2
        + ["<sys>"]
        + ["voice-1", "bar-rest", "voice-2", "bar-rest", "voice-3", "bar-rest", "voice-4", "bar-rest", "bar"] * 2
        + ["<sys>"]
        + ["voice-1", "bar-rest", "voice-2", "bar-rest", "voice-3", "bar-rest", "voice-4", "bar-rest", "bar-light-heavy"] * 2
    )
    r_rest_flood, m_rest_flood = score_bekern_rollout(_encode_toks(rest_flood_toks), ref_ids, UNI_ID_TO_TOKEN)
    assert m_rest_flood["rbe_penalty"] == 1.0
    assert r_rest_flood < r_bar_drift

    # 4. Staff-drop: drop voice-4 across the entire 4-staff score
    staff_drop_toks: List[str] = []
    skip_v4 = False
    for t in ref_toks:
        if t == "voice-4":
            skip_v4 = True
            continue
        if t.startswith("voice-") or t in ("bar", "bar-light-heavy", "<sys>"):
            skip_v4 = False
        if not skip_v4:
            staff_drop_toks.append(t)
    r_staff_drop, m_staff_drop = score_bekern_rollout(_encode_toks(staff_drop_toks), ref_ids, UNI_ID_TO_TOKEN)
    assert m_staff_drop["staff_drop_penalty"] == 1.0
    assert r_staff_drop < r_exact - 0.20

    # 5. Early-EOS truncation: stop right after system 1 of 3
    first_sys_idx = ref_toks.index("<sys>")
    early_eos_toks = ref_toks[:first_sys_idx]
    r_early_eos, m_early_eos = score_bekern_rollout(_encode_toks(early_eos_toks), ref_ids, UNI_ID_TO_TOKEN)
    assert m_early_eos["sys_completeness"] == 0.0
    assert m_early_eos["n_sys_hyp"] == 1.0
    assert m_early_eos["n_sys_ref"] == 3.0
    assert r_early_eos < r_bar_drift

    # Verify overall ordering
    assert r_exact > r_bar_drift
    assert r_exact > r_rest_flood
    assert r_exact > r_staff_drop
    assert r_exact > r_early_eos


def test_compute_grpo_advantages_degenerate_and_normal() -> None:
    # Empty
    assert compute_grpo_advantages([]) == []

    # Identical rewards -> all zeros, zero NaNs
    adv_same = compute_grpo_advantages([0.42, 0.42, 0.42, 0.42])
    assert adv_same == [0.0, 0.0, 0.0, 0.0]
    assert all(math.isfinite(x) for x in adv_same)

    # Near-identical rewards (std < 1e-6) -> all zeros, zero NaNs
    adv_tiny = compute_grpo_advantages([0.5, 0.5 + 1e-8, 0.5 - 1e-8, 0.5])
    assert adv_tiny == [0.0, 0.0, 0.0, 0.0]

    # Normal rewards -> zero mean, unit std, strictly ordered
    adv_norm = compute_grpo_advantages([0.1, 0.3, 0.7, 0.9])
    assert all(math.isfinite(x) for x in adv_norm)
    mean_a = sum(adv_norm) / len(adv_norm)
    std_a = math.sqrt(sum((x - mean_a) ** 2 for x in adv_norm) / len(adv_norm))
    assert math.isclose(mean_a, 0.0, abs_tol=1e-6)
    assert math.isclose(std_a, 1.0, abs_tol=1e-6)
    assert adv_norm[0] < adv_norm[1] < adv_norm[2] < adv_norm[3]


def test_rlvr_cli_flags_default_off() -> None:
    args = build_arg_parser().parse_args([])
    assert args.rlvr_grpo is False
    assert args.rlvr_group_size == 4
    assert math.isclose(args.rlvr_temp, 0.70, abs_tol=1e-6)
    assert math.isclose(args.rlvr_top_p, 0.92, abs_tol=1e-6)
    assert math.isclose(args.rlvr_kl_beta, 0.04, abs_tol=1e-6)
    assert math.isclose(args.rlvr_clip_eps, 0.20, abs_tol=1e-6)
    assert args.rlvr_every == 2


@pytest.mark.parametrize("use_yoco_cla", [False, True])
def test_rlvr_grpo_step_cpu_forward_backward(use_yoco_cla: bool) -> None:
    torch.manual_seed(7)
    cfg = build_v2_config("tiny", use_yoco_cla=use_yoco_cla, n_dec_layers=2)
    model = UniOMRv2Net(cfg)
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Slightly perturb model vs ref_model so both KL and policy advantages produce non-zero gradients
    with torch.no_grad():
        model.lm_head.weight.add_(0.05 * torch.randn_like(model.lm_head.weight))

    model.train()
    images = torch.rand(1, 3, 64, 64)
    ref_toks = ["clef-G-2", "key+0", "time-4-4", "quarter", "C", "4", "quarter", "D", "4", "bar"]
    seq = torch.tensor([_encode_toks(ref_toks)], dtype=torch.long)

    losses, stats = rlvr_grpo_step(
        model,
        ref_model,
        images,
        seq,
        group_size=4,
        temperature=0.90,
        top_p=0.95,
        kl_beta=0.04,
        clip_eps=0.20,
        max_len=12,
        use_bf16=False,
        device=torch.device("cpu"),
    )

    assert torch.isfinite(losses["loss"]), f"Non-finite loss: {losses['loss']}"
    assert torch.isfinite(losses["pg_loss"]), f"Non-finite pg_loss: {losses['pg_loss']}"
    assert torch.isfinite(losses["kl_loss"]), f"Non-finite kl_loss: {losses['kl_loss']}"
    assert float(losses["kl_loss"].item()) >= -1e-6
    assert math.isfinite(stats["reward_mean"])
    assert math.isfinite(stats["reward_std"])
    assert stats["gen_len_mean"] >= 1.0

    model.zero_grad(set_to_none=True)
    losses["loss"].backward()

    # Frozen ref_model must receive zero gradients
    assert all(p.grad is None for p in ref_model.parameters())

    # Policy model must receive finite, non-zero gradients
    grad_norms = []
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
            grad_norms.append(float(p.grad.abs().sum().item()))
    assert len(grad_norms) > 0
    assert sum(grad_norms) > 0.0, "Expected non-zero gradients from rlvr_grpo_step"


def test_run_train_v2_dry_run_with_rlvr_grpo_cpu() -> None:
    args = build_arg_parser().parse_args(
        [
            "--preset", "tiny",
            "--dry-run",
            "--steps", "2",
            "--batch-size", "1",
            "--grad-accum", "1",
            "--seq-len", "12",
            "--rlvr-grpo",
            "--rlvr-group-size", "2",
            "--rlvr-every", "2",
            "--gpu-ema-decay", "0.0",
        ]
    )
    res = run_train_v2(args)
    assert isinstance(res, dict)
    assert len(res.get("history", [])) == 2
    assert all(math.isfinite(float(r["loss"])) for r in res["history"])
    assert res["history"][1]["kind"].endswith("+rlvr")

#!/usr/bin/env python3
"""CPU-only unit tests for RLVR (GRPO Verifiable-Reward Post-Training)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import unittest

# Enforce strictly CPU-only execution.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import rlvr_grpo  # noqa: E402
from uni_omr import UNI_TOKEN_TO_ID, UniOMRConfig, UniOMRNet  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


# A clean 2-system, 4-bar-per-system (8 bars total, 6 interior bars) 4/4 piece.
REF_BEKERN = " ".join([
    "clef-G-2", "key+0", "time-4-4",
    "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
    "quarter", "G", "4", "quarter", "A", "4", "quarter", "B", "4", "quarter", "C", "5", "bar",
    "half", "B", "4", "half", "A", "4", "bar",
    "whole", "G", "4", "bar",
    "<sys>",
    "clef-G-2", "key+0", "time-4-4",
    "quarter", "F", "4", "quarter", "E", "4", "quarter", "D", "4", "quarter", "C", "4", "bar",
    "half", "D", "4", "half", "E", "4", "bar",
    "quarter", "F", "4", "quarter", "G", "4", "half", "A", "4", "bar",
    "whole", "C", "4", "bar-light-heavy",
])


def _tiny_v1() -> UniOMRNet:
    cfg = UniOMRConfig(
        d_model=32,
        n_enc_layers=1,
        n_dec_layers=1,
        n_heads=4,
        ffn_mult=2.0,
        dropout=0.0,
        keep_ratio=0.5,
        use_uv_aux=False,
        mtp_k=1,
        backbone_stride=16,
    )
    return UniOMRNet(cfg)


def _tiny_v2() -> UniOMRv2Net:
    cfg = UniOMRv2Config(
        d_model=64,
        n_heads=8,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=1,
        ffn_mult=2.0,
        dropout=0.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=16,
        max_mem_tokens=256,
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        mtp_k=1,
    )
    return UniOMRv2Net(cfg)


class TestOMRRLVRReward(unittest.TestCase):
    def test_reward_ordering(self) -> None:
        """Verify exact > minor_typo > bar_drift > loop_garbage > unparseable."""
        # 1. Exact match -> 1.0
        exact = REF_BEKERN

        # 2. Minor typo: single pitch error (E 4 -> F 4), valid parse & meter
        minor_typo = REF_BEKERN.replace("quarter E 4", "quarter F 4", 1)

        # 3. Bar drift: valid parse, same <sys>, no loop, but interior bars have wrong beat sums
        bar_drift = " ".join([
            "clef-G-2", "key+0", "time-4-4",
            "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
            "quarter", "G", "4", "quarter", "A", "4", "bar",  # 2 beats != 4
            "half", "B", "4", "quarter", "A", "4", "bar",     # 3 beats != 4
            "whole", "G", "4", "bar",
            "<sys>",
            "clef-G-2", "key+0", "time-4-4",
            "quarter", "F", "4", "bar",                       # 1 beat != 4
            "half", "D", "4", "bar",                          # 2 beats != 4
            "quarter", "F", "4", "quarter", "G", "4", "bar",  # 2 beats != 4
            "whole", "C", "4", "bar-light-heavy",
        ])

        # 4. Loop garbage: valid parseable 13-token bar repeated 5x (period=13 in 8..16, >=4x)
        loop_unit = [
            "quarter", "C", "4", "quarter", "D", "4",
            "quarter", "E", "4", "quarter", "F", "4", "bar",
        ]
        loop_garbage = " ".join(["clef-G-2", "key+0", "time-4-4"] + loop_unit * 5)

        # 5. Unparseable garbage
        unparseable = "quarter quarter C C ??? invalid-tok bar-light-heavy"

        r_exact = rlvr_grpo.compute_omr_rlvr_reward(exact, REF_BEKERN)
        r_typo = rlvr_grpo.compute_omr_rlvr_reward(minor_typo, REF_BEKERN)
        r_drift = rlvr_grpo.compute_omr_rlvr_reward(bar_drift, REF_BEKERN)
        r_loop = rlvr_grpo.compute_omr_rlvr_reward(loop_garbage, REF_BEKERN)
        r_bad = rlvr_grpo.compute_omr_rlvr_reward(unparseable, REF_BEKERN)

        self.assertAlmostEqual(r_exact["reward"], 1.0, places=6)
        self.assertEqual(r_exact["r_parse"], 1.0)
        self.assertEqual(r_exact["r_sys"], 1.0)
        self.assertEqual(r_exact["r_meter"], 1.0)
        self.assertEqual(r_exact["r_noloop"], 1.0)
        self.assertAlmostEqual(r_exact["r_note"], 1.0, places=6)

        self.assertLess(r_drift["r_meter"], 0.5)
        self.assertEqual(r_loop["r_noloop"], 0.0)
        self.assertTrue(r_loop["has_loop"])
        self.assertEqual(r_bad["r_parse"], 0.0)
        self.assertEqual(r_bad["r_meter"], 0.0)
        self.assertEqual(r_bad["note_f1"], 0.0)
        self.assertLess(r_bad["r_note"], 0.1)

        self.assertGreater(r_exact["reward"], r_typo["reward"])
        self.assertGreater(r_typo["reward"], r_drift["reward"])
        self.assertGreater(r_drift["reward"], r_loop["reward"])
        self.assertGreater(r_loop["reward"], r_bad["reward"])

    def test_sys_count_off_by_one_and_check_decode_fn(self) -> None:
        # Remove <sys> -> off-by-1 gives r_sys == 0.5
        no_sys = REF_BEKERN.replace(" <sys>", "")
        res = rlvr_grpo.compute_omr_rlvr_reward(no_sys, REF_BEKERN)
        self.assertAlmostEqual(res["r_sys"], 0.5, places=6)

        # Custom check_decode_fn returning False forces r_parse == 0.0 and r_meter == 0.0
        res_fail = rlvr_grpo.compute_omr_rlvr_reward(
            REF_BEKERN, REF_BEKERN, check_decode_fn=lambda _toks: False
        )
        self.assertEqual(res_fail["r_parse"], 0.0)
        self.assertEqual(res_fail["r_meter"], 0.0)
        self.assertAlmostEqual(res_fail["reward"], 0.65, places=6)

        # Empty prediction yields 0.0 across all components
        res_empty = rlvr_grpo.compute_omr_rlvr_reward("", REF_BEKERN)
        self.assertEqual(res_empty["reward"], 0.0)


class TestGRPOAdvantageAndLoss(unittest.TestCase):
    def test_group_advantage_normalization(self) -> None:
        rewards = torch.tensor([[0.2, 0.4, 0.8, 1.0], [0.5, 0.5, 0.5, 0.5]])
        adv = rlvr_grpo.compute_group_advantages(rewards, eps=1e-6)
        self.assertEqual(adv.shape, (2, 4))
        # Group 0: zero mean, unit std
        self.assertAlmostEqual(float(adv[0].mean().item()), 0.0, places=5)
        self.assertAlmostEqual(float(adv[0].std(unbiased=False).item()), 1.0, places=4)
        # Monotonic with rewards
        self.assertTrue(bool((adv[0, 1:] > adv[0, :-1]).all()))
        # Group 1 (constant rewards): all zero advantages, no NaNs
        self.assertTrue(torch.allclose(adv[1], torch.zeros(4)))

    def test_grpo_loss_clipping_and_kl(self) -> None:
        torch.manual_seed(0)
        B, G, T = 2, 4, 8
        old_lp = torch.full((B, G, T), -1.0)
        ref_lp = torch.full((B, G, T), -1.0)
        # Shift new_lp so ratio != 1 and KL > 0
        new_lp = (old_lp + 0.5).requires_grad_(True)
        adv = rlvr_grpo.compute_group_advantages(
            torch.tensor([[0.1, 0.3, 0.7, 0.9], [0.2, 0.4, 0.6, 0.8]])
        )
        mask = torch.ones((B, G, T))
        mask[:, :, -2:] = 0.0

        out = rlvr_grpo.grpo_loss(
            new_lp, old_lp, ref_lp, adv, mask, clip_eps=0.2, kl_beta=0.02
        )
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertGreater(float(out["kl_loss"].item()), 0.0)
        self.assertGreater(float(out["clip_frac"].item()), 0.0)
        out["loss"].backward()
        self.assertIsNotNone(new_lp.grad)
        self.assertTrue(torch.isfinite(new_lp.grad).all())
        # Masked-out PAD positions must have zero gradient
        self.assertTrue(torch.allclose(new_lp.grad[:, :, -2:], torch.zeros(B, G, 2)))


class TestGRPOEndToEndCPU(unittest.TestCase):
    def test_one_grpo_gradient_step_uni_omr_v1(self) -> None:
        """Run 1 full GRPO gradient step on a tiny UniOMRNet on CPU and verify finite grads."""
        torch.manual_seed(42)
        model = _tiny_v1()
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        images = torch.rand(1, 3, 64, 128)
        cfg = rlvr_grpo.GRPOConfig(
            group_size=4,
            max_len=12,
            temperature=1.0,
            top_p=0.95,
            clip_eps=0.2,
            kl_beta=0.02,
            use_grammar=True,
            strict_grammar=False,
        )

        # Use deterministic reward wrapper that adds exact rlvr reward + tiny rollout-index
        # tie-break only if a random tiny init produces identical 0.0 rewards, ensuring
        # non-trivial policy gradient flow through the whole model.
        call_idx = [0]

        def _reward_with_tiebreak(pred_toks, ref_b):
            res = rlvr_grpo.compute_omr_rlvr_reward(pred_toks, ref_b)
            # Keep exact verifiable reward while guaranteeing non-zero variance for grad check.
            res["reward"] = float(res["reward"]) + 1e-2 * float(call_idx[0] % 4)
            call_idx[0] += 1
            return res

        opt.zero_grad(set_to_none=True)
        loss, stats = rlvr_grpo.grpo_step(
            model,
            ref_model,
            images,
            [REF_BEKERN],
            cfg=cfg,
            reward_fn=_reward_with_tiebreak,
        )

        self.assertTrue(torch.isfinite(loss), f"Non-finite GRPO loss: {loss}")
        self.assertTrue(loss.requires_grad)
        self.assertEqual(stats["rewards"].shape, (1, 4))
        self.assertEqual(stats["advantages"].shape, (1, 4))
        self.assertAlmostEqual(float(stats["kl_loss"]), 0.0, places=4)

        loss.backward()

        grad_norms = []
        for name, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(
                    torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"
                )
                grad_norms.append(float(p.grad.norm().item()))
        self.assertGreater(len(grad_norms), 0)
        self.assertGreater(max(grad_norms), 0.0)

        # Verify optimizer step executes cleanly and keeps weights finite.
        opt.step()
        for name, p in model.named_parameters():
            self.assertTrue(torch.isfinite(p).all(), f"Non-finite param after step: {name}")

    def test_one_grpo_gradient_step_uni_omr_v2(self) -> None:
        """Verify GRPO rollout + loss + backward compatibility with UniOMRv2Net (v2)."""
        torch.manual_seed(7)
        model = _tiny_v2()
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        images = torch.rand(1, 3, 64, 128)
        cfg = rlvr_grpo.GRPOConfig(
            group_size=4,
            max_len=10,
            temperature=1.0,
            top_p=0.95,
            clip_eps=0.2,
            kl_beta=0.02,
            use_grammar=True,
        )
        call_idx = [0]

        def _reward_fn(pred_toks, ref_b):
            res = rlvr_grpo.compute_omr_rlvr_reward(pred_toks, ref_b)
            res["reward"] = float(res["reward"]) + 1e-2 * float(call_idx[0] % 4)
            call_idx[0] += 1
            return res

        loss, stats = rlvr_grpo.grpo_step(
            model,
            ref_model,
            images,
            [REF_BEKERN],
            cfg=cfg,
            reward_fn=_reward_fn,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(stats["rewards"].shape, (1, 4))
        loss.backward()

        finite_nonzero = [
            float(p.grad.norm().item())
            for p in model.parameters()
            if p.grad is not None and torch.isfinite(p.grad).all()
        ]
        self.assertGreater(len(finite_nonzero), 0)
        self.assertGreater(max(finite_nonzero), 0.0)

    def test_cli_defaults(self) -> None:
        args = rlvr_grpo.build_arg_parser().parse_args([])
        self.assertEqual(args.group_size, 4)
        self.assertAlmostEqual(args.kl_beta, 0.02, places=6)
        self.assertIsNone(args.unlabeled_dir)
        self.assertAlmostEqual(args.unlabeled_frac, 0.30, places=6)


class TestUnlabeledStructuralRLVR(unittest.TestCase):
    def test_unlabeled_structural_reward_good_vs_bad(self) -> None:
        """Verify high reward (> 0.75) for valid multi-measure bekern and low (< 0.35) for bad ones."""
        # 1. Valid multi-measure, multi-system bekern -> > 0.75 (should be ~1.0)
        res_valid = rlvr_grpo.compute_unlabeled_structural_reward(
            REF_BEKERN, UNI_TOKEN_TO_ID
        )
        self.assertGreater(res_valid["reward"], 0.75)
        self.assertEqual(res_valid["r_parse"], 1.0)
        self.assertEqual(res_valid["r_rhythm"], 1.0)
        self.assertEqual(res_valid["r_completeness"], 1.0)

        # 2. Valid multi-measure bekern with explicit <eos>
        res_valid_eos = rlvr_grpo.compute_unlabeled_structural_reward(
            REF_BEKERN.split() + ["<eos>"], UNI_TOKEN_TO_ID
        )
        self.assertGreater(res_valid_eos["reward"], 0.95)
        self.assertTrue(res_valid_eos["has_eos"])

        # 3. Empty sequence -> < 0.35 (0.0)
        res_empty = rlvr_grpo.compute_unlabeled_structural_reward("", UNI_TOKEN_TO_ID)
        self.assertLess(res_empty["reward"], 0.35)
        self.assertEqual(res_empty["reward"], 0.0)

        # 4. Malformed / unparseable sequence -> < 0.35 (0.0)
        malformed = "quarter quarter C C ??? invalid-tok bar-light-heavy"
        res_malformed = rlvr_grpo.compute_unlabeled_structural_reward(
            malformed, UNI_TOKEN_TO_ID
        )
        self.assertLess(res_malformed["reward"], 0.35)
        self.assertEqual(res_malformed["r_parse"], 0.0)

        # 5. Runaway repetition loop (valid bars repeated 5x) -> < 0.35
        loop_unit = [
            "quarter", "C", "4", "quarter", "D", "4",
            "quarter", "E", "4", "quarter", "F", "4", "bar",
        ]
        loop_seq = ["clef-G-2", "key+0", "time-4-4"] + loop_unit * 5
        res_loop = rlvr_grpo.compute_unlabeled_structural_reward(
            loop_seq, UNI_TOKEN_TO_ID
        )
        self.assertTrue(res_loop["has_loop"])
        self.assertLess(res_loop["reward"], 0.35)

        # 6. Rhythm-broken sequence (all interior bars violate 4/4 meter) -> < 0.35
        rhythm_broken = " ".join([
            "clef-G-2", "key+0", "time-4-4",
            "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
            "quarter", "G", "4", "bar",                     # 1 != 4
            "quarter", "A", "4", "quarter", "B", "4", "bar",  # 2 != 4
            "<sys>",
            "clef-G-2", "key+0", "time-4-4",
            "half", "C", "4", "bar",                        # 2 != 4
            "quarter", "D", "4", "quarter", "E", "4", "bar",  # 2 != 4
            "whole", "C", "4", "bar-light-heavy",
        ])
        res_rhythm = rlvr_grpo.compute_unlabeled_structural_reward(
            rhythm_broken, UNI_TOKEN_TO_ID
        )
        self.assertEqual(res_rhythm["r_parse"], 1.0)
        self.assertEqual(res_rhythm["r_rhythm"], 0.0)
        self.assertLess(res_rhythm["reward"], 0.35)

    def test_mixed_labeled_and_unlabeled_grpo_step_cpu(self) -> None:
        """Verify mixed labeled + unlabeled GRPO step runs cleanly on CPU with finite grads."""
        torch.manual_seed(123)
        model = _tiny_v2()
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        # Batch of 2 pages: index 0 is labeled (REF_BEKERN), index 1 is unlabeled (None)
        images = torch.rand(2, 3, 64, 128)
        ref_bekerns = [REF_BEKERN, None]
        cfg = rlvr_grpo.GRPOConfig(
            group_size=4,
            max_len=10,
            temperature=1.0,
            top_p=0.95,
            clip_eps=0.2,
            kl_beta=0.02,
            use_grammar=True,
            unlabeled_frac=0.30,
        )

        # Deterministic tie-break wrappers ensuring non-zero group variance on random init
        lab_idx = [0]
        unlab_idx = [0]

        def _labeled_reward(pred_toks, ref_b):
            res = rlvr_grpo.compute_omr_rlvr_reward(pred_toks, ref_b)
            res["reward"] = float(res["reward"]) + 1e-2 * float(lab_idx[0] % 4)
            lab_idx[0] += 1
            return res

        def _unlabeled_reward(pred_toks):
            res = rlvr_grpo.compute_unlabeled_structural_reward(pred_toks, UNI_TOKEN_TO_ID)
            res["reward"] = float(res["reward"]) + 1e-2 * float(unlab_idx[0] % 4)
            unlab_idx[0] += 1
            return res

        opt.zero_grad(set_to_none=True)
        loss, stats = rlvr_grpo.grpo_step(
            model,
            ref_model,
            images,
            ref_bekerns,
            cfg=cfg,
            reward_fn=_labeled_reward,
            unlabeled_reward_fn=_unlabeled_reward,
        )

        self.assertTrue(torch.isfinite(loss), f"Non-finite mixed GRPO loss: {loss}")
        self.assertEqual(stats["n_labeled"], 1)
        self.assertEqual(stats["n_unlabeled"], 1)
        self.assertEqual(stats["rewards"].shape, (2, 4))
        self.assertEqual(lab_idx[0], 4)
        self.assertEqual(unlab_idx[0], 4)

        loss.backward()
        grad_norms = []
        for name, p in model.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in {name}")
                grad_norms.append(float(p.grad.norm().item()))
        self.assertGreater(len(grad_norms), 0)
        self.assertGreater(max(grad_norms), 0.0)

        opt.step()
        for name, p in model.named_parameters():
            self.assertTrue(torch.isfinite(p).all(), f"Non-finite param after mixed step: {name}")


# ---------------------------------------------------------------------------
# EXP-L1: rlvr_verifier.py + train_uni_v2.py --rlvr-grpo tests
# ---------------------------------------------------------------------------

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

    # 2. Bar-drift: insert an extra 'bar' right at the start of measure 1, shifting every downstream measure.
    #    With Needleman-Wunsch DP measure alignment, downstream bars still align cleanly (bar_note_f1 >= 0.85)
    #    while sys_completeness & tok_lcs still penalize the extra barline so r_bar_drift < r_exact.
    bar_drift_toks = ["clef-G-2", "key+0", "time-4-4", "bar"] + ref_toks[3:]
    r_bar_drift, m_bar_drift = score_bekern_rollout(_encode_toks(bar_drift_toks), ref_ids, UNI_ID_TO_TOKEN)
    assert m_bar_drift["bar_note_f1"] >= 0.85, f"Expected DP-aligned bar_note_f1 >= 0.85, got {m_bar_drift}"
    assert r_bar_drift < r_exact, f"Expected bar-drift R < r_exact ({r_exact:.4f}), got {r_bar_drift:.4f}"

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


if __name__ == "__main__":
    unittest.main()

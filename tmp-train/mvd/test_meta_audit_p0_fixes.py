#!/usr/bin/env python3
"""CPU unit tests for the 5 P0 Meta-Audit Bugfixes:
1. EXP-U05 KL-Lock loud RuntimeError when pseudo_struct_rkl_weight > 0 and ref_m is None.
2. Decoupled Muon + AdamW gradient clipping on HybridOptimizerV2.
3. RLVR Dr. GRPO kl_loss token-averaged denominator (tok_denom, not max_gen_len) + no dead W_NC_FP on music rows.
4. Non-periodic noise tiling in _apply_tiled_u8_noise_cv2 + aspect-preserving cover-crop in blend_ink_on_real_substrate.
5. Zero-heuristic --raw-decode flag in eval_uni_suite31.py & eval_uni_northstar_infer.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bekern_full  # noqa: E402
import build_real_substrate_bank as brsb  # noqa: E402
import eval_uni_northstar_infer as NS  # noqa: E402
import eval_uni_suite31 as E  # noqa: E402
import train_grpo_rlvr as rlvr  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
import uni_omr  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


# ---------------------------------------------------------------------------
# 1. EXP-U05 KL-Lock loud RuntimeError when ref_m is None
# ---------------------------------------------------------------------------

def test_p0_1_kl_lock_raises_runtime_error_if_no_ref_model():
    cfg = UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        mtp_k=1,
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
    )
    model = UniOMRv2Net(cfg).eval()
    images = torch.rand((1, 3, 64, 96))
    enc = bekern_full.encode_bekern_full_sequence("<schema:full> clef-G-2 quarter C 4 bar", add_bos_eos=True)
    seq = torch.tensor(enc["music_ids"], dtype=torch.long).unsqueeze(0)

    with pytest.raises(RuntimeError, match="pseudo-struct-rkl-weight"):
        tv2.forward_and_loss_v2(
            model,
            images,
            seq,
            domains=["real_hw_pseudo"],
            pseudo_struct_rkl_weight=0.25,
            pseudo_ref_model=None,
            teacher_v1=None,
        )


# ---------------------------------------------------------------------------
# 2. Decoupled Muon + AdamW gradient clipping
# ---------------------------------------------------------------------------

def test_p0_2_decoupled_muon_adamw_grad_clipping():
    p_muon = torch.nn.Parameter(torch.randn(16, 16))
    p_adam = torch.nn.Parameter(torch.randn(16))
    opt_muon = torch.optim.SGD([p_muon], lr=1e-2)
    opt_adam = torch.optim.AdamW([p_adam], lr=1e-3)
    hybrid = tv2.HybridOptimizerV2([(opt_muon, 1e-2), (opt_adam, 1e-3)], mode="muon+adamw")

    # Massive 1000x gradient spike on Muon param, tiny 0.2 norm gradient on AdamW param
    p_muon.grad = torch.full_like(p_muon, 100.0)
    p_adam.grad = torch.full_like(p_adam, 0.05)  # norm = 0.05 * 4 = 0.20 < max_norm=1.0
    adam_grad_before = p_adam.grad.clone()

    norms = hybrid.clip_grad_norm_(max_norm=1.0)
    assert len(norms) == 2
    # Muon grad was clipped to norm 1.0, while AdamW grad was 100% UNTOUCHED!
    assert float(p_muon.grad.norm().item()) == pytest.approx(1.0, rel=1e-4)
    assert torch.allclose(p_adam.grad, adam_grad_before, atol=0.0)


# ---------------------------------------------------------------------------
# 3. RLVR Dr. GRPO kl_loss token-averaged denominator
# ---------------------------------------------------------------------------

def test_p0_3_dr_grpo_kl_loss_uses_tok_denom_not_max_gen_len():
    # 1 rollout of length 10 tokens inside a max_gen_len=1000 budget
    new_lp = torch.full((1, 10), -1.0, requires_grad=True)
    old_lp = torch.full((1, 10), -1.0)
    ref_lp = torch.full((1, 10), -0.5)  # ref_log_diff = +0.5 -> k3 = exp(0.5) - 0.5 - 1 = 0.148721
    mask = torch.ones((1, 10), dtype=torch.bool)
    adv = torch.tensor([1.0])

    out_dr = rlvr.compute_grpo_loss(
        new_lp, old_lp, ref_lp, advantages=adv, action_mask=mask,
        kl_beta=0.1, dr_grpo=True, max_gen_len=1000,
    )
    expected_kl = float(torch.exp(torch.tensor(0.5)) - 0.5 - 1.0)
    # kl_loss MUST equal token-averaged KL (~0.1487), NOT 100x smaller (~0.001487)!
    assert float(out_dr["kl_loss"].item()) == pytest.approx(expected_kl, rel=1e-4)
    # pg_loss still uses Dr. GRPO fixed denominator (10 / 1000 = 0.01)
    assert float(out_dr["pg_loss"].item()) == pytest.approx(-0.01, rel=1e-4)


# ---------------------------------------------------------------------------
# 4. Non-periodic noise tiling & aspect-preserving substrate cover-crop
# ---------------------------------------------------------------------------

def test_p0_4_non_periodic_noise_and_aspect_preserving_substrate():
    # 4a. 512x512 flat gray image -> adjacent 256x256 tiles must NOT be identical
    base = np.full((512, 512, 3), 128, dtype=np.uint8)
    rng = np.random.default_rng(42)
    noisy = uni_omr._apply_tiled_u8_noise_cv2(base, rng, sigma=12.0)
    t00 = noisy[:256, :256]
    t01 = noisy[:256, 256:512]
    t10 = noisy[256:512, :256]
    assert not np.array_equal(t00, t01), "Horizontal 256x256 noise tiles should not be identical"
    assert not np.array_equal(t00, t10), "Vertical 256x256 noise tiles should not be identical"

    # 4b. Aspect-preserving cover-crop: portrait clean (200x100) onto landscape substrate (100x300)
    # Draw a vertical circle/stripe pattern on substrate; cover-crop preserves 1:1 pixel aspect!
    clean = np.full((200, 100, 3), 252, dtype=np.uint8)
    clean[50:60, 20:80, :] = 15
    sub = np.full((100, 300, 3), 220, dtype=np.uint8)
    sub[:, 140:160, :] = 180  # 20px-wide vertical band in center -> after 2x cover-scale, width=40px (not 6.7px squashed!)
    blended, info = brsb.blend_ink_on_real_substrate(clean, sub, alpha=0.9, gamma=1.0)
    assert blended.shape == (200, 100, 3)
    # Center 40px band should be darker than outer columns (left/right edges untouched by the band)
    assert float(blended[10, 40:60, 0].mean()) < float(blended[10, :15, 0].mean()) - 15.0


# ---------------------------------------------------------------------------
# 5. --raw-decode zero-heuristic eval flag
# ---------------------------------------------------------------------------

def test_p0_5_raw_decode_disables_all_heuristics():
    # suite31_hw
    args_s31 = E.build_arg_parser().parse_args([
        "--ckpt", "dummy.pt",
        "--suppress-early-eos",
        "--all-rest-gate",
        "--max-consec-rest-bars", "8",
        "--max-sys-overrun", "1",
        "--soft-sys-overrun-penalty", "6.0",
        "--max-in-sys-measure-repeat", "3",
        "--oemer-dewarp",
        "--min-max-dim", "1280",
        "--raw-decode",
    ])
    assert E.apply_raw_decode_overrides(args_s31) is True
    assert args_s31.suppress_early_eos is False
    assert args_s31.all_rest_gate is False
    assert args_s31.max_consec_rest_bars == 0
    assert args_s31.max_sys_overrun is None
    assert args_s31.soft_sys_overrun_penalty == 0.0
    assert args_s31.max_in_sys_measure_repeat == 0
    assert args_s31.oemer_dewarp is False
    assert args_s31.min_max_dim == 0
    assert args_s31.mode_gate_thresh == 0.0
    assert args_s31.skip_dup_sys_trunc is True
    assert E._build_decode_guard_cfg(args_s31) is None

    # stitch_uni_tokens with skip_dup_sys_trunc=True preserves duplicate trailing systems verbatim
    dup_toks = ["clef-G-2", "quarter", "C", "4", "bar", "<sys>", "clef-G-2", "quarter", "C", "4", "bar"]
    stitched_raw, n_raw = E.stitch_uni_tokens(dup_toks, skip_dup_sys_trunc=True)
    assert n_raw == 2

    # NorthStar infer
    args_ns = NS.build_args(["--ckpt", "dummy.pt", "--manifest", "m.json", "--pred-dir", "out", "--raw-decode"])
    assert args_ns.raw_decode is True
    assert E.apply_raw_decode_overrides(args_ns) is True
    assert args_ns.suppress_early_eos is False
    assert args_ns.min_max_dim == 0
    assert args_ns.mode_gate_thresh == 0.0

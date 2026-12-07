#!/usr/bin/env python3
"""CPU unit tests for BugFix-B1: EXP-U05 KL-Lock hardening in train_uni_v2.py & iter_recipe.py.

Covers:
1. Loud RuntimeError when pseudo_struct_rkl_weight > 0 and no reference (ref_m / ema / teacher_v1) is given.
2. Real forward+backward step with KD off proving non-zero RKL loss, non-zero RKL-induced student gradients,
   zero gradients on frozen pseudo_ref_model, and zero RKL on non-pseudo (`printed`) rows.
3. build_pseudo_ref_model precedence: init_from, pseudo_rkl_ref_ckpt, resume+EMA fallback,
   rlvr_ref_model reuse, stripped aux/MTP heads, .eval(), requires_grad_(False), and 0 optimizer params.
4. Zero-VRAM --pseudo-rkl-use-ema via torch.func.functional_call: real forward+backward step,
   non-zero RKL loss & gradients, model.training restored, and loud RuntimeError if gpu_ema is None.
5. BF16 frozen pseudo_ref_model with FP32 CPU input (no dtype crash when autocast is off).
6. MetaAudit-03 gradient tug-of-war fix: struct_token_loss_weight=3.0 is damped to 1.0 on batches
   containing real_hw_pseudo rows when KL-Lock is active (both pure-pseudo and mixed batches),
   while remaining 3.0 on non-pseudo batches and opt-outable via pseudo_rkl_damp_struct_ce=False.
7. iter_recipe.build_train_cmd preserves original init_from as --pseudo-rkl-ref-ckpt across --resume.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bekern_full  # noqa: E402
import iter_recipe  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
import uni_omr  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


def _tiny_cfg() -> UniOMRv2Config:
    return UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        mtp_k=2,
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
    )


def _sample_batch(bsz: int = 1, seed: int = 123) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    images = torch.rand((bsz, 3, 64, 96), generator=g)
    enc = bekern_full.encode_bekern_full_sequence(
        "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar half D 4 <sys> clef-G-2 quarter E 4 bar",
        add_bos_eos=True,
    )
    seq_1 = torch.tensor(enc["music_ids"], dtype=torch.long).unsqueeze(0)
    return images, seq_1.repeat(bsz, 1)


def test_b1_loud_runtime_error_when_ref_is_none():
    cfg = _tiny_cfg()
    model = UniOMRv2Net(cfg).eval()
    images, seq = _sample_batch(bsz=1)
    with pytest.raises(RuntimeError, match="pseudo-struct-rkl-weight"):
        tv2.forward_and_loss_v2(
            model,
            images,
            seq,
            domains=["real_hw_pseudo"],
            pseudo_struct_rkl_weight=0.25,
            pseudo_ref_model=None,
            pseudo_ref_ema=None,
            teacher_v1=None,
        )


def test_b1_real_forward_backward_nonzero_rkl_and_grads_with_kd_off():
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    model = UniOMRv2Net(cfg).train()
    ref, ref_ema, src = tv2.build_pseudo_ref_model(
        cfg=cfg,
        model=model,
        device=torch.device("cpu"),
        use_bf16=False,
        pseudo_rkl_w=0.25,
    )
    assert ref is not None and ref_ema is None and src == "model_clone"
    assert not ref.training
    assert all(not p.requires_grad for p in ref.parameters())
    assert len(ref.mtp_heads) == 0  # aux/MTP heads stripped to save VRAM

    # Perturb student weights so P_S != P_ref
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.08 * torch.randn_like(p))

    images, seq = _sample_batch(bsz=1)

    # 1. Baseline backward without RKL (kd_alpha=0.0, teacher_v1=None)
    torch.manual_seed(999)
    model.zero_grad(set_to_none=True)
    losses_no_rkl, _ = tv2.forward_and_loss_v2(
        model,
        images,
        seq,
        domains=["real_hw_pseudo"],
        kd_alpha=0.0,
        teacher_v1=None,
        pseudo_struct_rkl_weight=0.0,
        pseudo_ref_model=ref,
        struct_token_loss_weight=1.0,
    )
    assert float(losses_no_rkl["pseudo_struct_rkl_loss"].item()) == 0.0
    losses_no_rkl["loss"].backward()
    grad_head_no_rkl = model.lm_head.weight.grad.detach().clone()

    # 2. Forward+backward WITH RKL (kd_alpha=0.0, teacher_v1=None), same dropout seed
    torch.manual_seed(999)
    model.zero_grad(set_to_none=True)
    losses_rkl, _ = tv2.forward_and_loss_v2(
        model,
        images,
        seq,
        domains=["real_hw_pseudo"],
        kd_alpha=0.0,
        teacher_v1=None,
        pseudo_struct_rkl_weight=0.25,
        pseudo_struct_rkl_temp=1.0,
        pseudo_ref_model=ref,
        struct_token_loss_weight=1.0,
    )
    rkl_val = float(losses_rkl["pseudo_struct_rkl_loss"].item())
    assert rkl_val > 1e-4, f"Expected non-zero RKL loss, got {rkl_val}"
    assert float(losses_rkl["loss"].item()) == pytest.approx(
        float(losses_no_rkl["loss"].item()) + 0.25 * rkl_val, rel=1e-5
    )
    losses_rkl["loss"].backward()
    grad_head_rkl = model.lm_head.weight.grad.detach().clone()

    # Student gradient changed due to RKL term
    grad_delta = float((grad_head_rkl - grad_head_no_rkl).abs().sum().item())
    assert grad_delta > 1e-4, f"Expected non-zero RKL gradient contribution, got delta={grad_delta}"
    # Frozen ref has zero gradients
    assert all(p.grad is None for p in ref.parameters())

    # 3. Non-pseudo domain (`printed`) produces exact 0.0 RKL
    model.zero_grad(set_to_none=True)
    losses_pr, _ = tv2.forward_and_loss_v2(
        model,
        images,
        seq,
        domains=["printed"],
        kd_alpha=0.0,
        teacher_v1=None,
        pseudo_struct_rkl_weight=0.25,
        pseudo_ref_model=ref,
    )
    assert float(losses_pr["pseudo_struct_rkl_loss"].item()) == 0.0


def test_b1_build_pseudo_ref_precedence_resume_and_zero_opt_params(tmp_path: Path):
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    init_model = UniOMRv2Net(cfg)
    init_ckpt = tmp_path / "init_anchor.pt"
    torch.save({"model": init_model.state_dict(), "config": cfg.__dict__}, init_ckpt)

    # Student drifted away from init_anchor
    student = UniOMRv2Net(cfg)
    with torch.no_grad():
        for p in student.parameters():
            p.fill_(0.25)

    # Optimizer on student contains zero ref params
    opt = tv2.build_optimizer_v2(student, optimizer_name="adamw", lr=1e-4)
    opt_param_ids = {id(p) for o in opt.optimizers for pg in o.param_groups for p in pg["params"]}

    # Case A: explicit --pseudo-rkl-ref-ckpt survives --resume and loads init_anchor
    ref_a, ema_a, src_a = tv2.build_pseudo_ref_model(
        cfg=cfg,
        model=student,
        device=torch.device("cpu"),
        use_bf16=False,
        pseudo_rkl_w=0.25,
        ref_ckpt=str(init_ckpt),
        is_resume=True,
    )
    assert ref_a is not None and ema_a is None and src_a == "pseudo_rkl_ref_ckpt"
    assert torch.allclose(ref_a.tok_emb.weight, init_model.tok_emb.weight)
    assert not torch.allclose(ref_a.tok_emb.weight, student.tok_emb.weight)
    assert all(id(p) not in opt_param_ids for p in ref_a.parameters())

    # Case B: --resume without ref_ckpt or init_from anchors to restored GPUEmaShadow (not raw student)
    ema = uni_omr.GPUEmaShadow(init_model, decay=0.997, update_every=1)
    ref_b, ema_b, src_b = tv2.build_pseudo_ref_model(
        cfg=cfg,
        model=student,
        device=torch.device("cpu"),
        use_bf16=False,
        pseudo_rkl_w=0.25,
        gpu_ema=ema,
        is_resume=True,
    )
    assert ref_b is not None and ema_b is None and src_b == "resume_ema"
    assert torch.allclose(ref_b.tok_emb.weight, init_model.tok_emb.weight)

    # Case C: rlvr_ref_model reuse (0 extra VRAM)
    ref_c, ema_c, src_c = tv2.build_pseudo_ref_model(
        cfg=cfg,
        model=student,
        device=torch.device("cpu"),
        use_bf16=False,
        pseudo_rkl_w=0.25,
        rlvr_ref_model=ref_a,
    )
    assert ref_c is ref_a and ema_c is None and src_c == "rlvr_ref_model"

    # Case D: --pseudo-rkl-use-ema requires gpu_ema != None
    with pytest.raises(RuntimeError, match="pseudo-rkl-use-ema"):
        tv2.build_pseudo_ref_model(
            cfg=cfg,
            model=student,
            device=torch.device("cpu"),
            use_bf16=False,
            pseudo_rkl_w=0.25,
            use_ema=True,
            gpu_ema=None,
        )


def test_b1_zero_vram_ema_self_distillation_forward_backward():
    torch.manual_seed(19)
    cfg = _tiny_cfg()
    model = UniOMRv2Net(cfg).train()
    gpu_ema = uni_omr.GPUEmaShadow(model, decay=0.997, update_every=1)
    ema_snap = gpu_ema.shadow["tok_emb.weight"].clone()

    ref_m, ref_ema, src = tv2.build_pseudo_ref_model(
        cfg=cfg,
        model=model,
        device=torch.device("cpu"),
        use_bf16=False,
        pseudo_rkl_w=0.25,
        use_ema=True,
        gpu_ema=gpu_ema,
    )
    assert ref_m is None and ref_ema is gpu_ema and src == "ema_shadow"

    # Perturb student weights so student != EMA shadow
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.08 * torch.randn_like(p))

    images, seq = _sample_batch(bsz=1)
    model.zero_grad(set_to_none=True)
    losses, _ = tv2.forward_and_loss_v2(
        model,
        images,
        seq,
        domains=["real_hw_pseudo"],
        kd_alpha=0.0,
        teacher_v1=None,
        pseudo_struct_rkl_weight=0.25,
        pseudo_ref_model=None,
        pseudo_ref_ema=ref_ema,
        struct_token_loss_weight=1.0,
    )
    rkl_val = float(losses["pseudo_struct_rkl_loss"].item())
    assert rkl_val > 1e-4, f"Expected non-zero EMA RKL loss, got {rkl_val}"
    assert model.training is True
    losses["loss"].backward()
    assert model.lm_head.weight.grad is not None
    assert float(model.lm_head.weight.grad.abs().sum().item()) > 0.0
    assert torch.allclose(gpu_ema.shadow["tok_emb.weight"], ema_snap)


def test_b1_bf16_frozen_ref_with_fp32_cpu_input():
    torch.manual_seed(23)
    cfg = _tiny_cfg()
    model = UniOMRv2Net(cfg).eval()
    ref = UniOMRv2Net(cfg)
    ref.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(0.05 * torch.randn_like(p))
            p.requires_grad_(False)
    ref.strip_aux_heads(strip_mtp=True)
    ref = ref.to(dtype=torch.bfloat16).eval()

    images, seq = _sample_batch(bsz=1)
    assert images.dtype == torch.float32
    losses, _ = tv2.forward_and_loss_v2(
        model,
        images,
        seq,
        domains=["real_hw_pseudo"],
        pseudo_struct_rkl_weight=0.25,
        pseudo_ref_model=ref,
        use_bf16=False,
    )
    rkl_val = float(losses["pseudo_struct_rkl_loss"].item())
    assert torch.isfinite(losses["pseudo_struct_rkl_loss"]) and rkl_val > 1e-4


def test_b1_meta_audit_03_struct_ce_tug_of_war_damped_on_pseudo_batches():
    torch.manual_seed(31)
    cfg = _tiny_cfg()
    model = UniOMRv2Net(cfg).eval()
    ref = UniOMRv2Net(cfg).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    images_1, seq_1 = _sample_batch(bsz=1)
    images_2, seq_2 = _sample_batch(bsz=2)

    # Pure real_hw_pseudo batch: default damp=True neutralizes struct_token_loss_weight=3.0 -> 1.0
    l_sw1, _ = tv2.forward_and_loss_v2(
        model, images_1, seq_1, domains=["real_hw_pseudo"],
        struct_token_loss_weight=1.0, pseudo_struct_rkl_weight=0.25, pseudo_ref_model=ref,
    )
    l_sw3_damped, _ = tv2.forward_and_loss_v2(
        model, images_1, seq_1, domains=["real_hw_pseudo"],
        struct_token_loss_weight=3.0, pseudo_struct_rkl_weight=0.25, pseudo_ref_model=ref,
        pseudo_rkl_damp_struct_ce=True,
    )
    l_sw3_undamped, _ = tv2.forward_and_loss_v2(
        model, images_1, seq_1, domains=["real_hw_pseudo"],
        struct_token_loss_weight=3.0, pseudo_struct_rkl_weight=0.25, pseudo_ref_model=ref,
        pseudo_rkl_damp_struct_ce=False,
    )
    assert float(l_sw3_damped["ce_loss"].item()) == pytest.approx(float(l_sw1["ce_loss"].item()), rel=1e-5)
    assert abs(float(l_sw3_undamped["ce_loss"].item()) - float(l_sw1["ce_loss"].item())) > 1e-4

    # Mixed [printed, real_hw_pseudo] batch: keep sr_w intact so clean/GOLD rows are NOT damped!
    l_mix_sw1, _ = tv2.forward_and_loss_v2(
        model, images_2, seq_2, domains=["printed", "real_hw_pseudo"],
        struct_token_loss_weight=1.0, pseudo_struct_rkl_weight=0.25, pseudo_ref_model=ref,
    )
    l_mix_sw3_damped, _ = tv2.forward_and_loss_v2(
        model, images_2, seq_2, domains=["printed", "real_hw_pseudo"],
        struct_token_loss_weight=3.0, pseudo_struct_rkl_weight=0.25, pseudo_ref_model=ref,
        pseudo_rkl_damp_struct_ce=True,
    )
    assert abs(float(l_mix_sw3_damped["ce_loss"].item()) - float(l_mix_sw1["ce_loss"].item())) > 1e-4

    # Pure printed batch: struct_token_loss_weight=3.0 is NOT damped!
    l_pr_sw1, _ = tv2.forward_and_loss_v2(
        model, images_1, seq_1, domains=["printed"],
        struct_token_loss_weight=1.0, pseudo_struct_rkl_weight=0.25, pseudo_ref_model=ref,
    )
    l_pr_sw3, _ = tv2.forward_and_loss_v2(
        model, images_1, seq_1, domains=["printed"],
        struct_token_loss_weight=3.0, pseudo_struct_rkl_weight=0.25, pseudo_ref_model=ref,
        pseudo_rkl_damp_struct_ce=True,
    )
    assert abs(float(l_pr_sw3["ce_loss"].item()) - float(l_pr_sw1["ce_loss"].item())) > 1e-4


def test_b1_iter_recipe_preserves_rkl_ref_ckpt_on_resume():
    rec = iter_recipe.get_recipe("iter20")
    overrides = ["pseudo-struct-rkl-weight=0.25", "pseudo-struct-rkl-temp=1.0"]

    # Fresh start -> --init-from, no --pseudo-rkl-ref-ckpt needed
    cmd_fresh, _ = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="stage2",
        platform="colab_a100",
        python_exe="python",
        train_script="tmp-train/mvd/train_uni_v2.py",
        out_dir="/content/runs/iter24_s2",
        init_from="/content/init_iter24.pt",
        overrides=overrides,
    )
    assert "--init-from" in cmd_fresh
    assert "--pseudo-rkl-ref-ckpt" not in cmd_fresh

    # Resumed start -> --resume + --pseudo-rkl-ref-ckpt pinned to original init_from
    cmd_res, _ = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="stage2",
        platform="colab_a100",
        python_exe="python",
        train_script="tmp-train/mvd/train_uni_v2.py",
        out_dir="/content/runs/iter24_s2",
        resume="/content/runs/iter24_s2/uni_omr_v2_latest.pt",
        init_from="/content/init_iter24.pt",
        overrides=overrides,
    )
    assert "--resume" in cmd_res
    assert "--init-from" not in cmd_res
    assert "--pseudo-rkl-ref-ckpt" in cmd_res
    idx = cmd_res.index("--pseudo-rkl-ref-ckpt")
    assert cmd_res[idx + 1] == "/content/init_iter24.pt"

    # Resumed start with --pseudo-rkl-use-ema=true -> does NOT inject --pseudo-rkl-ref-ckpt
    cmd_ema, _ = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="stage2",
        platform="colab_a100",
        python_exe="python",
        train_script="tmp-train/mvd/train_uni_v2.py",
        out_dir="/content/runs/iter24_s2",
        resume="/content/runs/iter24_s2/uni_omr_v2_latest.pt",
        init_from="/content/init_iter24.pt",
        overrides=[*overrides, "pseudo-rkl-use-ema=true"],
    )
    assert "--pseudo-rkl-use-ema" in cmd_ema
    assert "--pseudo-rkl-ref-ckpt" not in cmd_ema

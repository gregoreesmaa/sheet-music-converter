"""CPU-only unit tests for EXP-Z0 Arm C (Option C2: SigLIP2-NaFlex + UniOMRv2Net decoder)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import eval_uni_suite31 as E  # noqa: E402
import siglip2_naflex_omr as S2  # noqa: E402
import train_uni_v2 as T2  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


def _tiny_siglip2_vision_cfg(patch_size: int = 16, num_patches: int = 64) -> dict:
    return {
        "hidden_size": 48,
        "intermediate_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_channels": 3,
        "patch_size": patch_size,
        "num_patches": num_patches,
    }


def _tiny_v2_cfg(
    *,
    vision_backbone: str = "siglip2_naflex",
    grad_checkpoint: bool = False,
    max_patches: int = 64,
    max_dec_len: int = 128,
) -> UniOMRv2Config:
    return UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        dropout=0.0,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        pad_id=bekern_full.PAD_ID,
        bos_id=bekern_full.BOS_ID,
        eos_id=bekern_full.EOS_ID,
        sys_id=bekern_full.SYS_ID,
        music_vocab_end=bekern_full.MUSIC_VOCAB_END,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        max_mem_tokens=256,
        n_bg_summary=2,
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
        mtp_k=1,
        max_dec_len=max_dec_len,
        grad_checkpoint=grad_checkpoint,
        use_yoco_cla=True,
        yoco_cross_banks=(0,),
        use_coordkey_ca=True,
        coord_dim=8,
        coord_mlp_hidden=32,
        coord_n_freqs=4,
        bekern_full=True,
        use_text_aux_head=True,
        text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        text_aux_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        vision_backbone=vision_backbone,
        siglip2_max_patches=max_patches,
        siglip2_pretrained=False,
        siglip2_vision_config=_tiny_siglip2_vision_cfg(num_patches=64),
    )


def test_compute_naflex_patch_grid_aspect_ratios() -> None:
    # Portrait A4-ish page capped at 1536 patches
    hp, wp = S2.compute_naflex_patch_grid(1536, 1088, patch_size=16, max_num_patches=1536)
    assert hp * wp <= 1536
    assert hp > wp
    assert abs((hp / wp) - (1536 / 1088)) < 0.08

    # Landscape page capped at 1536 patches
    hp_l, wp_l = S2.compute_naflex_patch_grid(1088, 1536, patch_size=16, max_num_patches=1536)
    assert hp_l * wp_l <= 1536
    assert wp_l > hp_l
    assert (hp_l, wp_l) == (wp, hp)

    # Wide strip & tall strip
    hp_w, wp_w = S2.compute_naflex_patch_grid(128, 1600, patch_size=16, max_num_patches=512)
    assert hp_w * wp_w <= 512 and wp_w > hp_w

    # Small image does not upscale beyond native patch grid
    hp_s, wp_s = S2.compute_naflex_patch_grid(96, 64, patch_size=16, max_num_patches=1536)
    assert (hp_s, wp_s) == (6, 4)


def test_patchify_matches_hf_siglip2_image_processor() -> None:
    from transformers import Siglip2ImageProcessor

    rng = np.random.default_rng(42)
    img_u8 = rng.integers(0, 256, size=(96, 64, 3), dtype=np.uint8)
    proc = Siglip2ImageProcessor(patch_size=16, max_num_patches=24)
    hf_batch = proc(images=[img_u8], return_tensors="pt")

    img_t = torch.from_numpy(img_u8).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    patches, mask, shapes, grid_hw = S2.patchify_for_siglip2(img_t, patch_size=16, max_num_patches=24)

    assert grid_hw == (6, 4)
    assert tuple(shapes[0].tolist()) == tuple(hf_batch["spatial_shapes"][0].tolist())
    assert torch.equal(mask, hf_batch["pixel_attention_mask"].long())
    assert torch.allclose(patches, hf_batch["pixel_values"], atol=1e-5, rtol=1e-5)


def test_siglip2_naflex_forward_backward_zero_router_and_grad_ckpt() -> None:
    torch.manual_seed(0)
    cfg = _tiny_v2_cfg(vision_backbone="siglip2_naflex", grad_checkpoint=True, max_patches=64)
    model = UniOMRv2Net(cfg)
    model.train()

    # Zero InkTokenRouter & zero custom conv stem
    assert model.backbone is None
    assert isinstance(model.encoder, S2.Siglip2NaFlexOmrEncoder)
    assert not hasattr(model.encoder, "router")

    # Test both portrait and landscape variable-aspect inputs
    for hw in ((128, 96), (96, 128)):
        model.zero_grad(set_to_none=True)
        images = torch.rand(2, 3, hw[0], hw[1])
        seq = torch.tensor(
            [
                [bekern_full.BOS_ID, 5, 10, 15, bekern_full.EOS_ID, bekern_full.PAD_ID],
                [bekern_full.BOS_ID, 7, 12, 18, 22, bekern_full.EOS_ID],
            ],
            dtype=torch.long,
        )
        tgt_in = seq[:, :-1]
        targets = seq[:, 1:]

        out = model(images, tgt_in, return_aux=False, return_mtp=False, targets=targets)
        logits = out["logits"]
        assert logits.shape == (2, 5, bekern_full.FULL_VOCAB_SIZE)
        assert torch.isfinite(logits).all()

        rinfo = out["router_info"]
        assert rinfo["is_full_grid"] is True
        assert rinfo["n_in"] == rinfo["n_out"] == (hw[0] // 16) * (hw[1] // 16)
        assert rinfo["saliency_logits"] is None
        assert rinfo["vision_backbone"] == "siglip2_naflex"

        losses = model.compute_loss(
            out,
            targets,
            mtp_loss_weight=0.0,
            saliency_loss_weight=0.0,
            sys_y_loss_weight=0.0,
            sys_count_loss_weight=0.0,
            staff_seg_loss_weight=0.0,
            stroke_hog_loss_weight=0.0,
            label_smoothing=0.0,
            bd3_repair_weight=0.0,
        )
        loss = losses["loss"]
        assert torch.isfinite(loss)
        loss.backward()

        # Verify gradients flow through SigLIP2 vision blocks, projection, and decoder with zero NaNs
        vis_grads = [p.grad for n, p in model.named_parameters() if n.startswith("encoder.vision_model.") and p.grad is not None]
        proj_grads = [p.grad for n, p in model.named_parameters() if n.startswith("encoder.proj") and p.grad is not None]
        dec_grads = [p.grad for n, p in model.named_parameters() if n.startswith("dec_layers.") and p.grad is not None]
        assert len(vis_grads) > 0 and all(torch.isfinite(g).all() for g in vis_grads)
        assert len(proj_grads) == 2 and all(torch.isfinite(g).all() for g in proj_grads)
        assert len(dec_grads) > 0 and all(torch.isfinite(g).all() for g in dec_grads)


def test_warm_start_decoder_from_legacy_pro200m_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(123)
    legacy_cfg = _tiny_v2_cfg(vision_backbone="aniso_hybrid")
    legacy_model = UniOMRv2Net(legacy_cfg)
    ckpt_path = tmp_path / "iter23_s2_legacy.pt"
    torch.save(
        {
            "arch": "uni_omr_v2",
            "cfg": asdict(legacy_cfg),
            "model": legacy_model.state_dict(),
        },
        ckpt_path,
    )

    torch.manual_seed(999)
    s2_cfg = _tiny_v2_cfg(vision_backbone="siglip2_naflex")
    s2_model = UniOMRv2Net(s2_cfg)
    siglip_before = {
        k: v.detach().clone()
        for k, v in s2_model.state_dict().items()
        if k.startswith("encoder.vision_model.")
    }

    info = T2.load_v2_checkpoint(s2_model, ckpt_path, encoder_only=False)
    ws = info["siglip2_warm_start"]
    assert ws["decoder_loaded_count"] > 0
    assert ws["siglip2_preserved_count"] == len(siglip_before)
    assert set(ws["fresh_proj_keys"]) == {"encoder.proj_norm.weight", "encoder.proj.weight"}
    assert ws["other_missing_keys"] == []
    assert ws["skipped_legacy_encoder_count"] > 0

    # Verify exact decoder weight transfer & exact SigLIP2 preservation
    legacy_sd = legacy_model.state_dict()
    s2_sd = s2_model.state_dict()
    for k in ("tok_emb.weight", "dec_norm.weight", "lm_head.weight", "lm_head_text.weight", "coord_mlp.fc1.weight"):
        assert torch.equal(s2_sd[k], legacy_sd[k]), f"Decoder key {k} did not match warm-start checkpoint!"
    for k, v0 in siglip_before.items():
        assert torch.equal(s2_sd[k], v0), f"SigLIP2 key {k} was unexpectedly overwritten!"


def test_offline_checkpoint_reload_and_raw_decode_eval_path(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = _tiny_v2_cfg(vision_backbone="siglip2_naflex", max_patches=32)
    model = UniOMRv2Net(cfg)
    assert cfg.siglip2_pretrained is False
    assert isinstance(cfg.siglip2_vision_config, dict)

    ckpt_path = tmp_path / "exp_z0_arm_c_siglip2.pt"
    torch.save(
        {
            "arch": "uni_omr_v2",
            "cfg": asdict(cfg),
            "config": asdict(cfg),
            "vocab": list(bekern_full.FULL_VOCAB),
            "model": model.state_dict(),
        },
        ckpt_path,
    )

    loaded_model, loaded_cfg, meta = E.load_uni_checkpoint(ckpt_path, device=torch.device("cpu"))
    assert meta.get("arch") == "uni_omr_v2"
    assert loaded_cfg.vision_backbone == "siglip2_naflex"
    assert loaded_model.backbone is None
    assert isinstance(loaded_model.encoder, S2.Siglip2NaFlexOmrEncoder)

    # Apply --raw-decode overrides and verify greedy generate works end-to-end
    ns = argparse.Namespace(raw_decode=True)
    assert E.apply_raw_decode_overrides(ns, model=loaded_model) is True
    assert loaded_model._raw_decode_bypass_text_cycle_guard is True

    images = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        gen = loaded_model.generate(images, max_len=8)
    assert gen.ndim == 2 and gen.shape[0] == 1 and gen.shape[1] >= 1
    assert int(gen[0, 0].item()) == bekern_full.BOS_ID


def test_p99_3300_token_sequence_stress_cpu() -> None:
    torch.manual_seed(11)
    cfg = _tiny_v2_cfg(vision_backbone="siglip2_naflex", max_patches=32, max_dec_len=4096)
    model = UniOMRv2Net(cfg)
    model.eval()

    images = torch.rand(1, 3, 64, 64)
    tgt_ids = torch.randint(4, bekern_full.MUSIC_VOCAB_END, size=(1, 3300), dtype=torch.long)
    tgt_ids[0, 0] = bekern_full.BOS_ID

    with torch.no_grad():
        out = model(images, tgt_ids, return_aux=False, return_mtp=False)
    assert out["logits"].shape == (1, 3300, bekern_full.FULL_VOCAB_SIZE)
    assert torch.isfinite(out["logits"]).all()


def test_cli_build_cfg_from_args_siglip2() -> None:
    parser = T2.build_arg_parser()
    args = parser.parse_args(
        [
            "--preset",
            "tiny",
            "--bekern-full",
            "--vision-backbone",
            "siglip2_naflex",
            "--siglip2-max-patches",
            "1536",
            "--no-siglip2-pretrained",
        ]
    )
    cfg = T2._build_cfg_from_args(args)
    assert cfg.vision_backbone == "siglip2_naflex"
    assert cfg.siglip2_max_patches == 1536
    assert cfg.siglip2_pretrained is False
    assert cfg.bekern_full is True

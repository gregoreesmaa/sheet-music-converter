#!/usr/bin/env python3
"""CPU unit tests for EXP-V3-01 (v3_rebalanced_140m + p2_subpatch_pack).

Covers:
  1. Exact param count of UniOMRv2Config.v3_rebalanced_140m() after strip_aux_heads()
     is <= 145,000,000 infer params, with all PLAN.md architectural specs verified.
  2. p2_subpatch_pack=True produces 0 extra memory tokens vs p2_subpatch_pack=False
     on both aligned and odd-sized images, and flows finite gradients to P2 packing layers.
  3. Tiny v3_rebalanced model forward + backward finite grads + generate() smoke test
     + 6 YOCO cross-KV banks verified during autoregressive decoding.
  4. train_uni_v2.py --preset v3_rebalanced_140m CLI & build_v2_config wiring +
     100% backward compatibility on iter16_pro200m (p2_subpatch_pack=False).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_full  # noqa: E402
import train_uni_v2  # noqa: E402
import uni_omr_v2  # noqa: E402


def test_v3_rebalanced_140m_preset_spec_and_infer_param_budget():
    cfg = uni_omr_v2.UniOMRv2Config.v3_rebalanced_140m()
    assert cfg.backbone_channels == (96, 192, 320, 512)
    assert cfg.n_dec_layers == 8
    assert cfg.dec_ffn_mult == 2.0
    assert cfg.yoco_cross_banks == (0, 1, 2, 4, 6, 7)
    assert cfg.yoco_cross_kv_heads == 6
    assert cfg.aniso_patch_merger is True
    assert cfg.p2_subpatch_pack is True
    assert cfg.max_mem_tokens == 6144

    # Backward compatibility: iter16_pro200m leaves p2_subpatch_pack=False
    ctrl_cfg = uni_omr_v2.UniOMRv2Config.iter16_pro200m()
    assert ctrl_cfg.p2_subpatch_pack is False
    assert ctrl_cfg.backbone_channels == (64, 128, 240, 448)
    assert ctrl_cfg.n_dec_layers == 12

    # Instantiate on meta device for instant exact param count without 600MB RAM alloc
    with torch.device("meta"):
        model = uni_omr_v2.UniOMRv2Net(cfg)
        total_params = sum(p.numel() for p in model.parameters())
        model.strip_aux_heads()
        infer_params = sum(p.numel() for p in model.parameters())

    assert infer_params <= 145_000_000, (
        f"EXP-V3-01 infer_params={infer_params:,} exceeds 145M budget (total={total_params:,})"
    )
    assert infer_params >= 120_000_000, f"Unexpectedly small infer_params={infer_params:,}"


def test_p2_subpatch_pack_zero_extra_tokens_and_grad_flow():
    torch.manual_seed(42)
    base_kw = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=2,
        n_dec_layers=8,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        backbone_channels=(32, 64, 96, 128),
        backbone_blocks=(1, 1, 1, 1),
        max_mem_tokens=256,
        aniso_patch_merger=True,
        use_yoco_cla=True,
        yoco_cross_banks=(0, 1, 2, 4, 6, 7),
        yoco_cross_kv_heads=2,
        yoco_self_kv_heads=2,
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        mtp_k=0,
    )
    cfg_no_p2 = uni_omr_v2.UniOMRv2Config(**base_kw, p2_subpatch_pack=False)
    cfg_p2 = uni_omr_v2.UniOMRv2Config(**base_kw, p2_subpatch_pack=True)

    m_no = uni_omr_v2.UniOMRv2Net(cfg_no_p2).eval()
    m_p2 = uni_omr_v2.UniOMRv2Net(cfg_p2).eval()
    # Copy shared weights so dynamic_routing saliency_net is identical (proves 0 extra tokens + zero-init parity)
    m_p2.load_state_dict(m_no.state_dict(), strict=False)
    assert isinstance(m_p2.encoder.patch_merger, uni_omr_v2.PatchMerger1x2)
    assert m_p2.encoder.patch_merger.p2_channels == 64

    # Check both aligned (64x96) and non-multiple-of-16 (72x84) images: EXACT same memory token count!
    for h, w in ((64, 96), (72, 84)):
        img = torch.rand((1, 3, h, w), dtype=torch.float32)
        with torch.no_grad():
            mem_no, _, r_no = m_no.encode_image(img, return_aux=False)
            mem_p2, _, r_p2 = m_p2.encode_image(img, return_aux=False)
        assert r_no["grid_hw"] == r_p2["grid_hw"], f"grid_hw mismatch for {(h, w)}"
        assert mem_no[0].shape == mem_p2[0].shape, f"mem token count changed for {(h, w)}"
        assert torch.allclose(mem_no[0], mem_p2[0], atol=1e-5)

    # Forward + backward finite grads (including p2_proj / p2_norm!)
    m_p2.train()
    img_b = torch.rand((2, 3, 64, 96), dtype=torch.float32)
    tgt_ids = torch.tensor(
        [
            [cfg_p2.resolved_bos_id(), bekern_full.FULL_TOKEN_TO_ID["<schema:full>"], bekern_full.FULL_TOKEN_TO_ID["clef-G-2"], cfg_p2.resolved_eos_id()],
            [cfg_p2.resolved_bos_id(), bekern_full.FULL_TOKEN_TO_ID["<schema:full>"], bekern_full.FULL_TOKEN_TO_ID["clef-F-4"], cfg_p2.resolved_eos_id()],
        ],
        dtype=torch.long,
    )
    out = m_p2(img_b, tgt_ids)
    logits = out["logits"]
    assert logits.shape == (2, 4, bekern_full.FULL_VOCAB_SIZE)
    assert torch.isfinite(logits).all()

    loss = logits.pow(2).mean()
    loss.backward()
    assert m_p2.encoder.patch_merger.p2_proj.weight.grad is not None
    assert torch.isfinite(m_p2.encoder.patch_merger.p2_proj.weight.grad).all()
    assert float(m_p2.encoder.patch_merger.p2_proj.weight.grad.abs().max().item()) > 0.0
    for name, p in m_p2.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"

    # Autoregressive generate() smoke test + 6 YOCO cross-KV banks check
    m_p2.eval()
    with torch.no_grad():
        mem_lv, _, rinfo = m_p2.encode_image(img_b[:1], return_aux=False)
        past_kvs = m_p2.precompute_cross_kv(mem_lv, coord_feat=rinfo.get("coord_feat"))
        assert isinstance(past_kvs, dict)
        assert len(past_kvs["cross_banks"]) == 6
        seq = m_p2.generate(img_b[:1], max_len=8)
        assert seq.shape[0] == 1 and seq.shape[1] >= 2


def test_train_uni_v2_cli_exposes_v3_rebalanced_140m_preset():
    ap = train_uni_v2.build_arg_parser()
    args = ap.parse_args(["--preset", "v3_rebalanced_140m", "--aniso-patch-merger"])
    assert args.preset == "v3_rebalanced_140m"

    cfg = train_uni_v2.build_v2_config("v3_rebalanced_140m")
    assert cfg.backbone_channels == (96, 192, 320, 512)
    assert cfg.n_dec_layers == 8
    assert cfg.dec_ffn_mult == 2.0
    assert cfg.yoco_cross_banks == (0, 1, 2, 4, 6, 7)
    assert cfg.yoco_cross_kv_heads == 6
    assert cfg.aniso_patch_merger is True
    assert cfg.p2_subpatch_pack is True

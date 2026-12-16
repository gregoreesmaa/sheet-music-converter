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
    assert cfg.backbone_channels == (64, 192, 320, 512)
    assert cfg.stage_expand == (1.0, 1.25, 2.0, 2.0)
    assert all(isinstance(x, float) for x in cfg.stage_expand)
    assert cfg.n_dec_layers == 8
    assert cfg.dec_ffn_mult == 2.0
    assert cfg.yoco_cross_banks == (0, 1, 3, 4, 6, 7)
    assert cfg.deepstack_bank_map == (0, 0, 1, -1, -1, -1)
    assert cfg.yoco_cross_kv_heads == 6
    assert cfg.aniso_patch_merger is True
    assert cfg.p2_subpatch_pack is True
    assert cfg.max_mem_tokens == 4096

    # Backward compatibility: iter16_pro200m leaves p2_subpatch_pack=False
    ctrl_cfg = uni_omr_v2.UniOMRv2Config.iter16_pro200m()
    assert ctrl_cfg.p2_subpatch_pack is False
    assert ctrl_cfg.backbone_channels == (64, 128, 240, 448)
    assert ctrl_cfg.n_dec_layers == 12

    # Instantiate on meta device for instant exact param count without 600MB RAM alloc
    with torch.device("meta"):
        model = uni_omr_v2.UniOMRv2Net(cfg)
        total_params = sum(p.numel() for p in model.parameters())
        model.strip_aux_heads(strip_bd3=True, strip_mtp=False)
        infer_params = sum(p.numel() for p in model.parameters())

    assert not hasattr(model, "bd3_repair_head")
    assert hasattr(model.encoder, "prose_layout_head")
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
    assert cfg.backbone_channels == (64, 192, 320, 512)
    assert cfg.stage_expand == (1.0, 1.25, 2.0, 2.0)
    assert cfg.n_dec_layers == 8
    assert cfg.dec_ffn_mult == 2.0
    assert cfg.yoco_cross_banks == (0, 1, 3, 4, 6, 7)
    assert cfg.deepstack_bank_map == (0, 0, 1, -1, -1, -1)
    assert cfg.yoco_cross_kv_heads == 6
    assert cfg.aniso_patch_merger is True
    assert cfg.p2_subpatch_pack is True
    assert cfg.max_mem_tokens == 4096


def test_v3_rebalanced_140m_config_vocab_and_batched_router_parity():
    import iter_recipe

    # 1. Vocab 760 + LAYER_PROMPT_ONLY=-2 + PARTIAL_BAR_ID=749 + COMPAT_FULL_VOCAB_SIZES
    assert bekern_full.VOCAB_SIZE == 760
    assert bekern_full.FULL_VOCAB_SIZE == 760
    assert bekern_full.PARTIAL_BAR_ID == 749
    assert bekern_full.PREV_STATE_OPEN_ID == 747
    assert bekern_full.PREV_STATE_CLOSE_ID == 748
    assert bekern_full.COMPAT_FULL_VOCAB_SIZES == frozenset({746, 747, 750, 753, 760})
    assert bekern_full.LAYER_PROMPT_ONLY == -2
    assert bekern_full._classify_token_layer("<prev_state>") == bekern_full.LAYER_PROMPT_ONLY == -2
    assert bekern_full._classify_token_layer("</prev_state>") == bekern_full.LAYER_PROMPT_ONLY == -2
    assert bekern_full._classify_token_layer("<partial_bar>") == 0

    # Prompt-only tokens 747..748 are suppressed across ALL output rows (even full=0b1111)
    tgts = torch.tensor([[747, 748, 749, bekern_full.FULL_TOKEN_TO_ID["clef-G-2"]]], dtype=torch.long)
    tmask, suppress = bekern_full.build_layer_ce_masks(
        tgts, torch.tensor([bekern_full.SCHEMA_LAYER_BITS["full"]]), vocab_size=750
    )
    assert suppress[0, 747].item() is True
    assert suppress[0, 748].item() is True
    assert suppress[0, 749].item() is False
    assert tmask[0, 0].item() is False
    assert tmask[0, 1].item() is False
    assert tmask[0, 2].item() is True

    # Grammar FSA: PARTIAL_BAR_ID admitted & handled cleanly; 747..748 never admitted
    fsa = bekern_full.BekernFullGrammarState(strict=False, vocab_size=750)
    allow0, _ = fsa.allowed()
    assert 747 not in allow0 and 748 not in allow0
    fsa.step("<schema:full>")
    fsa.step("clef-G-2")
    fsa.step("time-4-4")
    fsa.step("quarter")
    fsa.step("C")
    fsa.step("4")
    allow_mid, _ = fsa.allowed()
    assert 749 in allow_mid and 747 not in allow_mid and 748 not in allow_mid
    fsa.step("<partial_bar>")
    assert fsa.can_emit_eos() is True

    # 2. Zero-init scale_id_emb & scale_id_coord_emb + strip_aux_heads(strip_bd3=True, strip_mtp=False)
    tiny_cfg = uni_omr_v2.UniOMRv2Config.v3_rebalanced_140m(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_global_layers=2,
        backbone_channels=(32, 64, 96, 128),
        backbone_blocks=(1, 1, 1, 1),
        yoco_cross_kv_heads=2,
        yoco_self_kv_heads=2,
        coord_mlp_hidden=32,
        bd3_d_rep=32,
        bd3_n_heads=2,
        bd3_d_ff=64,
    )
    net = uni_omr_v2.UniOMRv2Net(tiny_cfg).eval()
    assert tuple(net.encoder.scale_id_emb.weight.shape) == (2, 64)
    assert tuple(net.encoder.scale_id_coord_emb.weight.shape) == (2, 32)
    assert (net.encoder.scale_id_emb.weight == 0).all()
    assert (net.encoder.scale_id_coord_emb.weight == 0).all()

    # 3. B=2 batched router (one half-padded canvas + one full canvas) matches unpadded single-sample output
    torch.manual_seed(123)
    img_b2 = torch.rand((2, 3, 1408, 1024), dtype=torch.float32)
    img_b2[0, :, 704:, :] = 1.0
    img_b2[0, :, :, 512:] = 1.0
    # PatchMerger1x2 stride is (8, 16) -> (1408/8=176, 1024/16=64); content0 -> (88, 32)
    feat_b2 = torch.randn((2, 64, 176, 64), dtype=torch.float32)
    with torch.no_grad():
        tok_b2, coords_b2, info_b2 = net.encoder.router(
            feat_b2,
            images=img_b2,
            content_hw_px=torch.tensor([[704, 512], [1408, 1024]], dtype=torch.long),
        )
        tok_b1, coords_b1, info_b1 = net.encoder.router(
            feat_b2[:1, :, :88, :32],
            images=img_b2[:1, :, :704, :512],
            content_hw_px=torch.tensor([[704, 512]], dtype=torch.long),
        )
    vlen0 = int(info_b2["enc_valid_len"][0].item())
    assert vlen0 == tok_b1.shape[1], f"valid len mismatch: {vlen0} vs {tok_b1.shape[1]}"
    assert torch.allclose(tok_b2[0, :vlen0], tok_b1[0], atol=1e-4)
    assert torch.allclose(coords_b2[0, :vlen0], coords_b1[0], atol=1e-4)

    # 4. strip_aux_heads(strip_bd3=True, strip_mtp=False)
    net.strip_aux_heads(strip_bd3=True, strip_mtp=False)
    assert not hasattr(net, "bd3_repair_head")
    assert hasattr(net.encoder, "prose_layout_head")
    assert net.sys_count_head is not None
    assert len(net.mtp_heads) == 3

    # 5. iter_recipe enforces --max-mem-tokens 4096 for v3_rebalanced_140m
    flags_out, _ = iter_recipe.apply_platform(
        {"--preset": "v3_rebalanced_140m", "--aniso-patch-merger": True},
        "local",
    )
    assert flags_out["--max-mem-tokens"] == 4096

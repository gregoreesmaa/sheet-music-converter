"""CPU forward + backward parity tests for Round-1 uni_omr_v2.py optimizations."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bekern_full  # noqa: E402
import uni_omr_v2 as v2  # noqa: E402
from uni_omr import apply_rope  # noqa: E402


def _grad_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = af.norm() * bf.norm()
    if float(denom) < 1e-12:
        return 1.0 if float((af - bf).abs().max()) < 1e-6 else 0.0
    return float(torch.dot(af, bf) / denom)


def test_groupnorm_bf16_and_state_dict_parity() -> None:
    torch.manual_seed(0)
    ref = nn.GroupNorm(4, 16)
    opt = v2.GroupNorm(4, 16)
    opt.load_state_dict(ref.state_dict())
    assert list(ref.state_dict().keys()) == list(opt.state_dict().keys())

    # FP32 exact parity (forward + backward)
    x_ref = torch.randn(2, 16, 8, 8, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    y_ref = ref(x_ref)
    y_opt = opt(x_opt)
    assert float((y_ref - y_opt).detach().abs().max()) <= 1e-6
    (y_ref.pow(2).mean()).backward()
    (y_opt.pow(2).mean()).backward()
    assert float((x_ref.grad - x_opt.grad).abs().max()) <= 1e-6
    assert _grad_cos(ref.weight.grad, opt.weight.grad) >= 0.99999

    # Under CPU bf16 autocast, GroupNorm preserves bfloat16 output
    x_bf = torch.randn(2, 16, 8, 8, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_bf = opt(x_bf)
    assert y_bf.dtype == torch.bfloat16
    y_bf.float().pow(2).mean().backward()
    assert x_bf.grad is not None and torch.isfinite(x_bf.grad).all()


def test_stroke_hog_direct_div4_parity() -> None:
    torch.manual_seed(1)
    B, H, W, n_bins = 2, 64, 80, 8
    h_t, w_t = H // 4, W // 4
    img = torch.rand(B, 3, H, W)

    out_opt = v2.compute_stroke_hog_target(img, target_hw=(h_t, w_t), n_bins=n_bins)

    # Reference: full-res scatter_ + F.avg_pool2d(4, 4)
    luma_f = img[:, 0:1] * 0.299 + img[:, 1:2] * 0.587 + img[:, 2:3] * 0.114
    gxy = F.conv2d(luma_f, v2._get_sobel_kxy(img.device), padding=1)
    gx, gy = gxy[:, 0:1], gxy[:, 1:2]
    mag = (gx * gx + gy * gy + 1e-8).sqrt()
    bin_f = torch.atan2(gy, gx).remainder(math.pi) * (float(n_bins) / math.pi)
    bin_floor = torch.floor(bin_f)
    bin_lo = bin_floor.to(torch.long) % n_bins
    bin_hi = (bin_lo + 1) % n_bins
    w_hi = bin_f - bin_floor
    w_lo = 1.0 - w_hi
    hog_full = torch.zeros((B, n_bins, H, W), dtype=torch.float32)
    hog_full.scatter_(1, bin_lo, mag * w_lo)
    hog_full.scatter_(1, bin_hi, mag * w_hi)
    hog_pooled = F.avg_pool2d(hog_full, kernel_size=4, stride=4)
    out_ref = hog_pooled / (hog_pooled.pow(2).sum(dim=1, keepdim=True) + 1e-4).sqrt()

    assert out_opt.shape == out_ref.shape == (B, n_bins, h_t, w_t)
    assert float((out_opt - out_ref).abs().max()) <= 1e-5


def test_unique_index_select_forward_backward_parity() -> None:
    torch.manual_seed(2)
    N, D = 128, 32
    idx = torch.randperm(N)[:48]
    x_ref = torch.randn(N, D, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    w = torch.randn(48, D)

    y_ref = x_ref.index_select(0, idx)
    y_opt = v2._UniqueIndexSelect.apply(x_opt, idx)
    assert torch.equal(y_ref, y_opt)

    (y_ref * w).sum().backward()
    (y_opt * w).sum().backward()
    assert float((x_ref.grad - x_opt.grad).abs().max()) == 0.0
    assert _grad_cos(x_ref.grad, x_opt.grad) == pytest.approx(1.0, abs=1e-6)


def test_router_kept_idx_ext_and_coordmlp_embedding_parity() -> None:
    torch.manual_seed(3)
    B, D, H_p, W_p = 2, 32, 6, 8
    N = H_p * W_p
    n_bg = 4
    router = v2.InkTokenRouterV2(
        d_model=D, keep_ratio=0.5, n_bg_summary=n_bg, dynamic_routing=False, adaptive_ink_target=True
    )
    feat = torch.randn(B, D, H_p, W_p, requires_grad=True)
    img = torch.rand(B, 3, H_p * 16, W_p * 16)
    tokens, coords, info = router(feat, images=img)

    assert "kept_idx_ext" in info
    kept_idx = info["kept_idx"]
    kept_idx_ext = info["kept_idx_ext"]
    assert kept_idx_ext.shape == (B, info["k_kept"] + n_bg)
    assert torch.equal(kept_idx_ext[:, : info["k_kept"]], kept_idx)
    assert (kept_idx_ext[:, info["k_kept"] :] == N).all()

    # Check coords parity against explicit grid + center
    ys = torch.arange(H_p, dtype=torch.float32)
    xs = torch.arange(W_p, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
    ref_coords = torch.cat(
        [base[kept_idx], torch.tensor([[[(H_p - 1) * 0.5, (W_p - 1) * 0.5]]]).expand(B, n_bg, 2)],
        dim=1,
    )
    assert float((coords - ref_coords).abs().max()) <= 1e-6

    # Check AspectNormalizedRoPE2D forward_indexed vs forward(coords)
    rope2d = v2.AspectNormalizedRoPE2D(head_dim=16)
    rope2d.eval()
    cos_idx, sin_idx = rope2d.forward_indexed(
        kept_idx, grid_hw=(H_p, W_p), n_bg_summary=n_bg, dtype=torch.float32, kept_idx_ext=kept_idx_ext
    )
    cos_ref, sin_ref = rope2d.forward(coords, grid_hw=(H_p, W_p), dtype=torch.float32)
    assert float((cos_idx - cos_ref).abs().max()) <= 1e-6
    assert float((sin_idx - sin_ref).abs().max()) <= 1e-6

    # Check FourierCoordMLP cached F.embedding vs explicit coordinate computation
    cmlp = v2.FourierCoordMLP(n_freqs=8, hidden_dim=32, out_dim=24)
    out_opt = cmlp(kept_idx, grid_hw=(H_p, W_p), n_bg_summary=n_bg, dtype=torch.float32, kept_idx_ext=kept_idx_ext)
    y_norm = torch.cat(
        [
            torch.div(kept_idx, W_p, rounding_mode="floor").float() / max(1, H_p - 1),
            torch.full((B, n_bg), 0.5),
        ],
        dim=1,
    )
    x_norm = torch.cat(
        [
            (kept_idx % W_p).float() / max(1, W_p - 1),
            torch.full((B, n_bg), 0.5),
        ],
        dim=1,
    )
    fy = y_norm.unsqueeze(-1) * cmlp.freqs
    fx = x_norm.unsqueeze(-1) * cmlp.freqs
    feats_ref = torch.cat([y_norm.unsqueeze(-1), x_norm.unsqueeze(-1), fy.sin(), fy.cos(), fx.sin(), fx.cos()], dim=-1)
    out_ref = cmlp.fc2(F.silu(cmlp.fc1(feats_ref)))
    assert float((out_opt - out_ref).detach().abs().max()) <= 1e-6

    # Check backward through router (_UniqueIndexSelect)
    tokens.pow(2).mean().backward()
    assert feat.grad is not None and torch.isfinite(feat.grad).all()


def test_contiguous_2d_rope_self_attention_parity() -> None:
    torch.manual_seed(4)
    B, L, D, H = 2, 24, 64, 4
    hd = D // H
    sa = v2._SelfAttention(D, H)
    x_opt = torch.randn(B, L, D, requires_grad=True)
    x_ref = x_opt.detach().clone().requires_grad_(True)
    cos = torch.randn(B, 1, L, hd)
    sin = torch.randn(B, 1, L, hd)

    y_opt = sa(x_opt, cos, sin)

    # Reference: transpose first, then apply_rope
    q, k, v = sa.qkv_proj(x_ref).chunk(3, dim=-1)
    q = sa.q_norm(q.view(B, L, H, hd)).transpose(1, 2)
    k = sa.k_norm(k.view(B, L, H, hd)).transpose(1, 2)
    v = v.view(B, L, H, hd).transpose(1, 2)
    q, k = apply_rope(q, k, cos, sin)
    out_ref = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).reshape(B, L, D)
    y_ref = sa.o_proj(out_ref)

    assert float((y_opt - y_ref).detach().abs().max()) <= 1e-5
    g = torch.randn_like(y_opt)
    (y_opt * g).sum().backward()
    (y_ref * g).sum().backward()
    assert float((x_opt.grad - x_ref.grad).abs().max()) <= 1e-5
    assert _grad_cos(x_opt.grad, x_ref.grad) >= 0.99999


def test_hopper_sdpa_backends_and_vram_thresholds() -> None:
    v2._CUDA_SDPA_BACKENDS_CACHE.clear()
    v2._DEVICE_VRAM_GB_CACHE.clear()
    dev = torch.device("cuda", 0)
    with mock.patch.object(v2.sys, "platform", "linux"), mock.patch.object(
        torch.cuda, "get_device_capability", return_value=(9, 0)
    ):
        b9 = v2._get_cuda_sdpa_backends(dev)
        assert b9[0] == v2._SDPBackend.FLASH_ATTENTION
        if hasattr(v2._SDPBackend, "CUDNN_ATTENTION"):
            assert b9[1] == v2._SDPBackend.CUDNN_ATTENTION

    v2._CUDA_SDPA_BACKENDS_CACHE.clear()
    with mock.patch.object(v2.sys, "platform", "linux"), mock.patch.object(
        torch.cuda, "get_device_capability", return_value=(8, 0)
    ):
        b8 = v2._get_cuda_sdpa_backends(dev)
        assert b8[0] == v2._SDPBackend.FLASH_ATTENTION

    v2._CUDA_SDPA_BACKENDS_CACHE.clear()
    # VRAM tier thresholds
    with mock.patch.object(v2, "_get_device_vram_gb", return_value=80.0):
        assert v2._get_grad_ckpt_thresholds(dev) == (24576, 16384, 8192)
    with mock.patch.object(v2, "_get_device_vram_gb", return_value=40.0):
        assert v2._get_grad_ckpt_thresholds(dev) == (12288, 8192, 4096)
    with mock.patch.object(v2, "_get_device_vram_gb", return_value=24.0):
        assert v2._get_grad_ckpt_thresholds(dev) == (6400, 4096, 2048)
    with mock.patch.object(v2, "_get_device_vram_gb", return_value=16.0):
        assert v2._get_grad_ckpt_thresholds(dev) == (2048, 1024, 512)


def test_diff_coordkey_fused_rms_padding_and_head_temp_parity() -> None:
    torch.manual_seed(5)
    B, Lq, Lk, D, H, n_kv, coord_in, coord_dim = 2, 12, 20, 128, 4, 2, 32, 16
    # head_dim=32, half_dim=16, half_coord_dim=8 => d_qk=24 < d_v=32!
    gqa = v2.GroupedQueryAttention(
        d_model=D,
        n_heads=H,
        n_kv_heads=n_kv,
        use_rope=False,
        owns_kv=True,
        use_diff_attn=True,
        layer_idx=1,
        use_coordkey=True,
        coord_in_dim=coord_in,
        coord_dim=coord_dim,
        use_head_temp=True,
    )
    q_in = torch.randn(B, Lq, D, requires_grad=True)
    kv_in = torch.randn(B, Lk, D, requires_grad=True)
    cf = torch.randn(B, Lk, coord_in, requires_grad=True)

    # 1. Fused RMSNorm + fused k_proj/v_proj vs unfused (mocking _HAS_F_RMS_NORM=False)
    y_fused, bank_fused, _ = gqa(q_in, kv_in, is_cross=True, coord_feat=cf, return_v_cur=True)
    g = torch.randn_like(y_fused)
    (y_fused * g).sum().backward()
    gq_fused = q_in.grad.clone()
    gkv_fused = kv_in.grad.clone()
    gcf_fused = cf.grad.clone()

    q_in.grad = None
    kv_in.grad = None
    cf.grad = None
    gqa.zero_grad()
    with mock.patch.object(v2, "_HAS_F_RMS_NORM", False):
        y_unfused, _, _ = gqa(q_in, kv_in, is_cross=True, coord_feat=cf, return_v_cur=True)
        (y_unfused * g).sum().backward()
        gq_unfused = q_in.grad.clone()
        gkv_unfused = kv_in.grad.clone()
        gcf_unfused = cf.grad.clone()

    assert float((y_fused - y_unfused).detach().abs().max()) <= 1e-5
    assert _grad_cos(gq_fused, gq_unfused) >= 0.99999
    assert _grad_cos(gkv_fused, gkv_unfused) >= 0.99999
    assert _grad_cos(gcf_fused, gcf_unfused) >= 0.99999

    # 2. Padded FlashAttention-2 path (d_qk=24 -> d_v=32, scale=1/sqrt(24)) vs unpadded
    q_in.grad = None
    kv_in.grad = None
    cf.grad = None
    gqa.zero_grad()
    with mock.patch.object(v2, "_should_pad_diff_qk", return_value=True):
        y_pad, bank_pad, _ = gqa(q_in, kv_in, is_cross=True, coord_feat=cf, return_v_cur=True)
        assert len(bank_pad) == 4 and bank_pad[3].shape[-1] == 32
        (y_pad * g).sum().backward()
        gq_pad = q_in.grad.clone()

    assert float((y_pad - y_fused).detach().abs().max()) <= 1e-5
    assert _grad_cos(gq_pad, gq_fused) >= 0.99999

    # 3. head_temp fast-path caching: unit -> non-unit -> unit
    assert gqa._head_temp_is_unit() is True
    gqa.head_temp.fill_(1.5)
    assert gqa._head_temp_is_unit() is False
    y_ht = gqa(q_in.detach(), kv_in.detach(), is_cross=True, coord_feat=cf.detach())
    assert float((y_ht - y_fused.detach()).detach().abs().max()) > 1e-3
    gqa.head_temp.fill_(1.0)
    assert gqa._head_temp_is_unit() is True


@pytest.mark.parametrize("use_yoco_cla", [True, False])
def test_l3_batched_span_packing_exact_parity(use_yoco_cla: bool) -> None:
    torch.manual_seed(6)
    cfg = v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=4,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        dropout=0.0,
        bekern_full=True,
        use_text_aux_head=True,
        text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        use_yoco_cla=use_yoco_cla,
        use_resformer_v_res=use_yoco_cla,
        use_diff_cross_attn=use_yoco_cla,
        use_coordkey_ca=use_yoco_cla,
        mode_gate_layers=2 if use_yoco_cla else 0,
        use_chained_mtp=False,
        mtp_k=0,
        grad_checkpoint=False,
    )
    model = v2.UniOMRv2Net(cfg)
    model.eval()  # dropout=0 for bit-exact comparison

    B = 2
    img = torch.rand(B, 3, 64, 64)
    open_ids = sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS)
    open_a, open_b = open_ids[0], open_ids[min(1, len(open_ids) - 1)]
    close_id = bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID
    schema_full = bekern_full.FULL_TOKEN_TO_ID["<schema:full>"]
    body_id = bekern_full.VALID_MUSIC_BODY_TOKEN_IDS[0]

    # Row 0: 3 text spans at positions 3, 8, 13; Row 1: 2 text spans at positions 4, 10
    tgt_ids = torch.tensor(
        [
            [bekern_full.BOS_ID, schema_full, body_id, open_a, close_id, body_id, body_id, body_id, open_b, close_id, body_id, body_id, body_id, open_a, close_id, body_id],
            [bekern_full.BOS_ID, schema_full, body_id, body_id, open_a, close_id, body_id, body_id, body_id, body_id, open_b, close_id, body_id, body_id, body_id, bekern_full.PAD_ID],
        ],
        dtype=torch.long,
    )
    targets = torch.roll(tgt_ids, shifts=-1, dims=1)
    targets[:, -1] = bekern_full.EOS_ID
    layer_masks = torch.tensor(
        [bekern_full.SCHEMA_LAYER_BITS["full"], bekern_full.SCHEMA_LAYER_BITS["full"]], dtype=torch.long
    )

    TBOS, TEOS, TPAD = bekern_full.TEXT_BOS_ID, bekern_full.TEXT_EOS_ID, bekern_full.TEXT_PAD_ID
    # Row 0 has 3 spans (lengths 4, 3, 5); Row 1 has 2 spans (lengths 3, 4)
    r0_in = [TBOS, 65, 66, 67, TBOS, 70, 71, TBOS, 80, 81, 82, 83]
    r0_tg = [65, 66, 67, TEOS, 70, 71, TEOS, 80, 81, 82, 83, TEOS]
    r1_in = [TBOS, 97, 98, TBOS, 100, 101, 102] + [TPAD] * 5
    r1_tg = [97, 98, TEOS, 100, 101, 102, TEOS] + [TPAD] * 5
    tbi = torch.tensor([r0_in, r1_in], dtype=torch.long)
    tbt = torch.tensor([r0_tg, r1_tg], dtype=torch.long)

    # Run forward once to get shared music_past_kvs
    out = model(img, tgt_ids, targets=targets)
    saved_kvs = out["music_past_kvs"]
    coord_feat_out = out["router_info"].get("coord_feat")

    # 1. Batched packed path via compute_loss
    losses = model.compute_loss(
        out,
        targets,
        layer_masks=layer_masks,
        text_byte_inputs=tbi,
        text_byte_targets=tbt,
        text_aux_loss_weight=1.0,
        mtp_loss_weight=0.0,
        saliency_loss_weight=0.0,
        sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0,
        staff_seg_loss_weight=0.0,
        stroke_hog_loss_weight=0.0,
        text_gate_loss_weight=0.0,
    )
    loss_batched = losses["text_aux_loss"]
    model.zero_grad()
    loss_batched.backward(retain_graph=True)
    grad_batched = model.lm_head_text.weight.grad.clone()

    # 2. Serial reference loop (exact old code using _slice_music_prefix_kvs + use_cache=True)
    ce_sum_ref = torch.zeros(())
    w_sum_ref = 0.0
    for b in range(B):
        spans_b = model._split_text_byte_spans(tbi[b], tbt[b])
        open_positions = [
            pos for pos, tid in enumerate(tgt_ids[b].tolist()) if int(tid) in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS
        ]
        coord_b = coord_feat_out[b : b + 1] if coord_feat_out is not None else None
        for k in range(min(len(open_positions), len(spans_b))):
            span_in, span_tgt = spans_b[k]
            prefix_kvs = model._slice_music_prefix_kvs(saved_kvs, b, end_pos=open_positions[k] + 1)
            _, _, _, span_logits, _ = model._decode_tokens_impl(
                span_in.unsqueeze(0),
                memory=None,
                return_mtp=False,
                return_aux=False,
                past_kvs=prefix_kvs,
                use_cache=True,
                apply_tok_dropout=False,
                coord_feat=coord_b,
                use_text_emb=True,
            )
            per_tb = F.cross_entropy(
                span_logits[0], span_tgt, ignore_index=TPAD, reduction="none"
            ).float()
            span_w = v2.compute_text_byte_payload_weights(span_tgt, payload_weight=3.0)
            ce_sum_ref = ce_sum_ref + (per_tb * span_w).sum()
            w_sum_ref += float(span_w.sum().item())
    loss_serial = ce_sum_ref / float(w_sum_ref)
    model.zero_grad()
    loss_serial.backward()
    grad_serial = model.lm_head_text.weight.grad.clone()

    assert float((loss_batched - loss_serial).detach().abs()) <= 1e-5
    assert _grad_cos(grad_batched, grad_serial) >= 0.99999
    assert float((grad_batched - grad_serial).abs().max()) <= 1e-5


def test_vectorized_bd3_forward_backward_parity() -> None:
    torch.manual_seed(7)
    cfg = v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=2,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        dropout=0.0,
        bekern_full=True,
        use_text_aux_head=True,
        text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        use_bd3_repair_head=True,
        bd3_d_rep=32,
        bd3_n_heads=4,
        bd3_n_layers=2,
        bd3_block_size=8,
        grad_checkpoint=False,
    )
    model = v2.UniOMRv2Net(cfg)
    model.eval()
    B, T, Lk = 2, 16, 24
    mem_final = torch.randn(B, Lk, cfg.d_model, requires_grad=True)
    body_ids = bekern_full.VALID_MUSIC_BODY_TOKEN_IDS[:10]
    tgt_y = torch.tensor(
        [
            [bekern_full.BOS_ID] + [body_ids[i % len(body_ids)] for i in range(T - 2)] + [bekern_full.EOS_ID],
            [bekern_full.BOS_ID] + [body_ids[(i + 3) % len(body_ids)] for i in range(T - 3)] + [bekern_full.EOS_ID, bekern_full.PAD_ID],
        ],
        dtype=torch.long,
    )
    layer_masks = torch.tensor([bekern_full.SCHEMA_LAYER_BITS["full"], bekern_full.SCHEMA_LAYER_BITS["v2a"]])
    ltm, lsm = bekern_full.build_layer_ce_masks(tgt_y, layer_masks, vocab_size=cfg.vocab_size)

    # Fix RNG seed so views are identical between vectorized and serial reference
    torch.manual_seed(42)
    loss_vec = v2.compute_bd3_repair_loss(
        model, mem_final, tgt_y, n_views=2, layer_masks=layer_masks, layer_target_mask=ltm, layer_suppress_mask=lsm
    )
    model.zero_grad()
    loss_vec.backward()
    g_mem_vec = mem_final.grad.clone()
    g_proj_vec = model.bd3_repair_head.mem_proj.weight.grad.clone()

    # Serial per-view reference
    mem_ref = mem_final.detach().clone().requires_grad_(True)
    torch.manual_seed(42)
    views = v2.sample_bd3_complementary_views(
        tgt_y, vocab_size=cfg.vocab_size, n_views=2, bekern_full_mode=True
    )
    total_ref = torch.zeros(())
    key_valid = tgt_y != bekern_full.PAD_ID
    safe_t = tgt_y.clamp(0, cfg.vocab_size - 1).reshape(-1)
    for c_ids, m_flags, sup in views:
        logits = model.bd3_repair_head(
            model.tok_emb(c_ids), m_flags, mem_ref, model.lm_head, key_valid_mask=key_valid, n_views=1
        )
        eff_sup = sup & ltm
        logits = logits.masked_fill(lsm.unsqueeze(1), float("-inf"))
        eff_flat = eff_sup.reshape(-1)
        mt = torch.where(eff_flat, safe_t, torch.full_like(safe_t, -100))
        pt = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), mt, ignore_index=-100, reduction="none")
        pt_safe = torch.where(eff_flat, pt.float(), torch.zeros_like(pt, dtype=torch.float32))
        total_ref = total_ref + pt_safe.sum() / eff_flat.float().sum().clamp(min=1.0)
    loss_ref = total_ref / 2.0
    model.zero_grad()
    loss_ref.backward()
    g_mem_ref = mem_ref.grad.clone()
    g_proj_ref = model.bd3_repair_head.mem_proj.weight.grad.clone()

    assert float((loss_vec - loss_ref).detach().abs()) <= 1e-5
    assert _grad_cos(g_mem_vec, g_mem_ref) >= 0.99999
    assert _grad_cos(g_proj_vec, g_proj_ref) >= 0.99999


def test_zerocopy_mtp4_and_inplace_active_ce_parity() -> None:
    torch.manual_seed(8)
    cfg = v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=2,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        dropout=0.0,
        bekern_full=True,
        use_text_aux_head=True,
        text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        use_chained_mtp=True,
        mtp_k=4,
        grad_checkpoint=False,
    )
    model = v2.UniOMRv2Net(cfg)
    model.train()
    img = torch.rand(2, 3, 64, 64)
    body_ids = bekern_full.VALID_MUSIC_BODY_TOKEN_IDS[:8]
    tgt_ids = torch.tensor(
        [
            [bekern_full.BOS_ID] + [body_ids[i % len(body_ids)] for i in range(11)],
            [bekern_full.BOS_ID] + [body_ids[(i + 2) % len(body_ids)] for i in range(10)] + [bekern_full.PAD_ID],
        ],
        dtype=torch.long,
    )
    targets = torch.roll(tgt_ids, shifts=-1, dims=1)
    targets[:, -1] = bekern_full.EOS_ID
    layer_masks = torch.tensor([bekern_full.SCHEMA_LAYER_BITS["full"], bekern_full.SCHEMA_LAYER_BITS["v2a"]])

    out = model(img, tgt_ids, targets=targets, return_mtp=True)
    assert "mtp_logits_stacked" in out
    stacked = out["mtp_logits_stacked"]
    assert stacked.shape[0] == 3
    # Verify zero-copy: unbind views share storage with mtp_logits_stacked
    assert out["mtp_logits"][0].data_ptr() == stacked[0].data_ptr()

    # Compare compute_loss with mtp_logits_stacked vs without (fallback torch.stack)
    losses_opt = model.compute_loss(out, targets, layer_masks=layer_masks, label_smoothing=0.05)
    out_no_stack = dict(out)
    out_no_stack.pop("mtp_logits_stacked")
    losses_ref = model.compute_loss(out_no_stack, targets, layer_masks=layer_masks, label_smoothing=0.05)
    assert float((losses_opt["mtp_loss"] - losses_ref["mtp_loss"]).detach().abs()) <= 1e-6
    assert float((losses_opt["loss"] - losses_ref["loss"]).detach().abs()) <= 1e-6

    # Verify in-place backward of _ActiveClassLabelSmoothedCE matches out-of-place grad
    logits_a = torch.randn(2, 8, 32, requires_grad=True)
    logits_b = logits_a.detach().clone().requires_grad_(True)
    tgts = torch.randint(1, 20, (2, 8))
    mc = torch.zeros((2, 1, 32), dtype=torch.bool)
    mc[:, :, 24:] = True
    la = v2._active_class_label_smoothed_ce(logits_a, tgts, mc, label_smoothing=0.1, pad_id=0)
    (la * 2.5).backward()
    lb = v2._active_class_label_smoothed_ce(logits_b, tgts, mc, label_smoothing=0.1, pad_id=0)
    gb = torch.autograd.grad(lb * 2.5, logits_b, create_graph=False)[0]
    assert float((logits_a.grad - gb).abs().max()) <= 1e-6


@pytest.mark.parametrize("use_yoco_cla", [True, False])
def test_l3_cross_batch_mixed_rows_parity(use_yoco_cla: bool) -> None:
    """Multi-row (B=3: 2 mixed-length L3 rows + 1 non-L3 row) forward + backward parity vs serial decode."""
    torch.manual_seed(9)
    cfg = v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=4,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        dropout=0.0,
        bekern_full=True,
        use_text_aux_head=True,
        text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        use_yoco_cla=use_yoco_cla,
        use_resformer_v_res=use_yoco_cla,
        use_diff_cross_attn=use_yoco_cla,
        use_coordkey_ca=use_yoco_cla,
        mode_gate_layers=2 if use_yoco_cla else 0,
        use_chained_mtp=False,
        mtp_k=0,
        grad_checkpoint=False,
    )
    model = v2.UniOMRv2Net(cfg)
    model.eval()

    B = 3
    img = torch.rand(B, 3, 64, 64)
    open_ids = sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS)
    open_a, open_b = open_ids[0], open_ids[min(1, len(open_ids) - 1)]
    close_id = bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID
    schema_full = bekern_full.FULL_TOKEN_TO_ID["<schema:full>"]
    schema_v2a = bekern_full.FULL_TOKEN_TO_ID["<schema:v2a>"]
    body_id = bekern_full.VALID_MUSIC_BODY_TOKEN_IDS[0]

    # Row 0: full schema, 3 text spans (total 13 bytes -> pads to 16 with B_l3=2)
    # Row 1: v2a schema (non-L3! must be skipped via index_select path)
    # Row 2: full schema, 1 short text span (total 3 bytes -> heavily padded to 16)
    tgt_ids = torch.tensor(
        [
            [bekern_full.BOS_ID, schema_full, body_id, open_a, close_id, body_id, body_id, open_b, close_id, body_id, body_id, body_id, open_a, close_id, body_id, body_id],
            [bekern_full.BOS_ID, schema_v2a, body_id, body_id, body_id, body_id, body_id, body_id, body_id, body_id, body_id, body_id, body_id, body_id, bekern_full.PAD_ID, bekern_full.PAD_ID],
            [bekern_full.BOS_ID, schema_full, body_id, body_id, body_id, open_b, close_id, body_id, body_id, body_id, body_id, body_id, bekern_full.PAD_ID, bekern_full.PAD_ID, bekern_full.PAD_ID, bekern_full.PAD_ID],
        ],
        dtype=torch.long,
    )
    targets = torch.roll(tgt_ids, shifts=-1, dims=1)
    targets[:, -1] = bekern_full.EOS_ID
    layer_masks = torch.tensor(
        [
            bekern_full.SCHEMA_LAYER_BITS["full"],
            bekern_full.SCHEMA_LAYER_BITS["v2a"],
            bekern_full.SCHEMA_LAYER_BITS["full"],
        ],
        dtype=torch.long,
    )

    TBOS, TEOS, TPAD = bekern_full.TEXT_BOS_ID, bekern_full.TEXT_EOS_ID, bekern_full.TEXT_PAD_ID
    r0_in = [TBOS, 65, 66, 67, 68, TBOS, 70, 71, TBOS, 80, 81, 82, 83]
    r0_tg = [65, 66, 67, 68, TEOS, 70, 71, TEOS, 80, 81, 82, 83, TEOS]
    r1_in = [TPAD] * 13
    r1_tg = [TPAD] * 13
    r2_in = [TBOS, 97, 98] + [TPAD] * 10
    r2_tg = [97, 98, TEOS] + [TPAD] * 10
    tbi = torch.tensor([r0_in, r1_in, r2_in], dtype=torch.long)
    tbt = torch.tensor([r0_tg, r1_tg, r2_tg], dtype=torch.long)

    out = model(img, tgt_ids, targets=targets)
    saved_kvs = out["music_past_kvs"]
    coord_feat_out = out["router_info"].get("coord_feat")

    # 1. Cross-batch packed path via compute_loss (verify single _decode_tokens_impl call)
    orig_decode = model._decode_tokens_impl
    decode_calls: list[tuple[int, int]] = []

    def _counting_decode(inp_ids: torch.Tensor, *args: object, **kwargs: object) -> object:
        decode_calls.append((int(inp_ids.shape[0]), int(inp_ids.shape[1])))
        return orig_decode(inp_ids, *args, **kwargs)

    with mock.patch.object(model, "_decode_tokens_impl", side_effect=_counting_decode):
        losses = model.compute_loss(
            out,
            targets,
            layer_masks=layer_masks,
            text_byte_inputs=tbi,
            text_byte_targets=tbt,
            text_aux_loss_weight=1.0,
            mtp_loss_weight=0.0,
            saliency_loss_weight=0.0,
            sys_y_loss_weight=0.0,
            sys_count_loss_weight=0.0,
            staff_seg_loss_weight=0.0,
            stroke_hog_loss_weight=0.0,
            text_gate_loss_weight=0.0,
        )
    assert decode_calls == [(2, 16)]  # B_l3=2 (rows 0 & 2), L_pad=16 (aligned multiple of 8)
    loss_batched = losses["text_aux_loss"]
    model.zero_grad()
    loss_batched.backward(retain_graph=True)
    grads_batched = {
        name: p.grad.clone()
        for name, p in model.named_parameters()
        if p.grad is not None and p.grad.abs().max() > 0
    }
    assert "lm_head_text.weight" in grads_batched
    assert "tok_emb_text.weight" in grads_batched
    for g in grads_batched.values():
        assert torch.isfinite(g).all()

    # 2. Serial per-row, per-span reference
    ce_sum_ref = torch.zeros(())
    w_sum_ref = 0.0
    for b in (0, 2):
        spans_b = model._split_text_byte_spans(tbi[b], tbt[b])
        open_positions = [
            pos for pos, tid in enumerate(tgt_ids[b].tolist()) if int(tid) in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS
        ]
        coord_b = coord_feat_out[b : b + 1] if coord_feat_out is not None else None
        for k in range(min(len(open_positions), len(spans_b))):
            span_in, span_tgt = spans_b[k]
            prefix_kvs = model._slice_music_prefix_kvs(saved_kvs, b, end_pos=open_positions[k] + 1)
            _, _, _, span_logits, _ = model._decode_tokens_impl(
                span_in.unsqueeze(0),
                memory=None,
                return_mtp=False,
                return_aux=False,
                past_kvs=prefix_kvs,
                use_cache=True,
                apply_tok_dropout=False,
                coord_feat=coord_b,
                use_text_emb=True,
            )
            per_tb = F.cross_entropy(
                span_logits[0], span_tgt, ignore_index=TPAD, reduction="none"
            ).float()
            span_w = v2.compute_text_byte_payload_weights(span_tgt, payload_weight=3.0)
            ce_sum_ref = ce_sum_ref + (per_tb * span_w).sum()
            w_sum_ref += float(span_w.sum().item())
    loss_serial = ce_sum_ref / float(w_sum_ref)
    model.zero_grad()
    loss_serial.backward()

    assert float((loss_batched - loss_serial).detach().abs()) <= 1e-5
    for name, gb in grads_batched.items():
        gs = dict(model.named_parameters())[name].grad
        assert gs is not None
        assert float((gb - gs).abs().max()) <= 1e-5, f"grad max diff mismatch for {name}"
        assert _grad_cos(gb, gs) >= 0.99999, f"grad cos mismatch for {name}"


def test_causal_offset_mask_bypasses_cache_when_compiling() -> None:
    v2._CAUSAL_MASK_CACHE.clear()
    dev = torch.device("cpu")
    m_eager = v2._get_causal_offset_mask(4, 6, dev)
    assert len(v2._CAUSAL_MASK_CACHE) == 1

    v2._CAUSAL_MASK_CACHE.clear()
    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        m_comp = v2._get_causal_offset_mask(4, 6, dev)
    assert len(v2._CAUSAL_MASK_CACHE) == 0
    assert torch.equal(m_eager, m_comp)


def test_l3_prepacked_collate_bit_exact_and_zero_sync() -> None:
    """Perf-R3-02: collate_uni_batch L3 pre-packing is bit-exact and zero-sync in compute_loss."""
    from uni_omr import collate_uni_batch

    torch.manual_seed(42)
    cfg = v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=4,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        dropout=0.0,
        bekern_full=True,
        use_text_aux_head=True,
        text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        use_yoco_cla=True,
        use_resformer_v_res=True,
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        mode_gate_layers=2,
        use_chained_mtp=False,
        mtp_k=0,
        grad_checkpoint=False,
    )
    model = v2.UniOMRv2Net(cfg)
    model.eval()

    open_ids = sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS)
    open_a, open_b = open_ids[0], open_ids[min(1, len(open_ids) - 1)]
    close_id = bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID
    schema_full = bekern_full.FULL_TOKEN_TO_ID["<schema:full>"]
    schema_v2a = bekern_full.FULL_TOKEN_TO_ID["<schema:v2a>"]
    body_id = bekern_full.VALID_MUSIC_BODY_TOKEN_IDS[0]
    TBOS, TEOS = bekern_full.TEXT_BOS_ID, bekern_full.TEXT_EOS_ID

    # --- Case 1: Mixed L3 + non-L3 batch (rows 0 and 2 have L3, row 1 is v2a without L3) ---
    samples_mixed = [
        {
            "image": torch.rand(3, 64, 64),
            "seq": torch.tensor(
                [
                    bekern_full.BOS_ID, schema_full, body_id, open_a, close_id,
                    body_id, body_id, open_b, close_id, body_id, bekern_full.EOS_ID,
                ],
                dtype=torch.long,
            ),
            "sample_id": "s0",
            "bekern_version": "full",
            "layer_mask": bekern_full.SCHEMA_LAYER_BITS["full"],
            "text_byte_in": [TBOS, 65, 66, 67, TBOS, 70, 71],
            "text_byte_tgt": [65, 66, 67, TEOS, 70, 71, TEOS],
        },
        {
            "image": torch.rand(3, 64, 64),
            "seq": torch.tensor(
                [bekern_full.BOS_ID, schema_v2a, body_id, body_id, body_id, bekern_full.EOS_ID],
                dtype=torch.long,
            ),
            "sample_id": "s1",
            "bekern_version": "v2a",
            "layer_mask": bekern_full.SCHEMA_LAYER_BITS["v2a"],
            "text_byte_in": None,
            "text_byte_tgt": None,
        },
        {
            "image": torch.rand(3, 64, 64),
            "seq": torch.tensor(
                [
                    bekern_full.BOS_ID, schema_full, body_id, body_id, open_a, close_id,
                    body_id, open_b, close_id, body_id, open_a, close_id, body_id, bekern_full.EOS_ID,
                ],
                dtype=torch.long,
            ),
            "sample_id": "s2",
            "bekern_version": "full",
            "layer_mask": bekern_full.SCHEMA_LAYER_BITS["full"],
            "text_byte_in": [TBOS, 97, 98, TBOS, 100, 101, 102, TBOS, 110, 111],
            "text_byte_tgt": [97, 98, TEOS, 100, 101, 102, TEOS, 110, 111, TEOS],
        },
    ]
    batch = collate_uni_batch(samples_mixed)
    assert batch["l3_packed_indices_list"] == [0, 2]
    assert isinstance(batch["l3_packed_meta"], torch.Tensor)
    assert batch["l3_packed_meta"].shape[0] == 6
    assert batch["l3_packed_meta"].shape[1] == 2
    assert batch["l3_packed_meta"].shape[2] % 8 == 0
    assert isinstance(batch["l3_packed_indices"], torch.Tensor)
    assert batch["l3_packed_indices"].tolist() == [0, 2]
    assert batch["l3_max_rope_pos"] > 0

    l3_packed = {
        "meta": batch["l3_packed_meta"],
        "indices": batch["l3_packed_indices"],
        "indices_list": batch["l3_packed_indices_list"],
        "max_rope_pos": batch["l3_max_rope_pos"],
    }

    images = batch["images"]
    seq = batch["seq"]
    tgt_in = seq[:, :-1]
    tgt_out = seq[:, 1:]

    # Pre-packed path: assert ZERO .cpu() and ZERO .tolist() calls inside compute_loss
    out_a = model(images, tgt_in, targets=tgt_out)
    sync_calls: list[str] = []
    orig_cpu = torch.Tensor.cpu
    orig_tolist = torch.Tensor.tolist

    def _spy_cpu(self: torch.Tensor, *args, **kwargs):
        sync_calls.append("cpu")
        return orig_cpu(self, *args, **kwargs)

    def _spy_tolist(self: torch.Tensor, *args, **kwargs):
        sync_calls.append("tolist")
        return orig_tolist(self, *args, **kwargs)

    with (
        mock.patch.object(torch.Tensor, "cpu", _spy_cpu),
        mock.patch.object(torch.Tensor, "tolist", _spy_tolist),
    ):
        losses_packed = model.compute_loss(
            out_a,
            tgt_out,
            layer_masks=batch["layer_masks"],
            text_byte_inputs=batch["text_byte_inputs"],
            text_byte_targets=batch["text_byte_targets"],
            l3_packed=l3_packed,
            text_aux_loss_weight=1.0,
            mtp_loss_weight=0.0,
            saliency_loss_weight=0.0,
            sys_y_loss_weight=0.0,
            sys_count_loss_weight=0.0,
            staff_seg_loss_weight=0.0,
            stroke_hog_loss_weight=0.0,
            text_gate_loss_weight=0.1,
        )
    assert sync_calls == [], f"Unexpected CPU sync calls in pre-packed compute_loss: {sync_calls}"
    model.zero_grad()
    losses_packed["loss"].backward()
    grads_packed = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }

    # Fallback path (l3_packed=None)
    out_b = model(images, tgt_in, targets=tgt_out)
    losses_fb = model.compute_loss(
        out_b,
        tgt_out,
        layer_masks=batch["layer_masks"],
        text_byte_inputs=batch["text_byte_inputs"],
        text_byte_targets=batch["text_byte_targets"],
        l3_packed=None,
        text_aux_loss_weight=1.0,
        mtp_loss_weight=0.0,
        saliency_loss_weight=0.0,
        sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0,
        staff_seg_loss_weight=0.0,
        stroke_hog_loss_weight=0.0,
        text_gate_loss_weight=0.1,
    )
    model.zero_grad()
    losses_fb["loss"].backward()

    assert float((losses_packed["loss"] - losses_fb["loss"]).detach().abs()) == 0.0
    assert float((losses_packed["text_aux_loss"] - losses_fb["text_aux_loss"]).detach().abs()) == 0.0
    assert float(losses_packed["text_aux_loss"].detach()) > 0.0
    assert set(grads_packed.keys()) == {
        n for n, p in model.named_parameters() if p.grad is not None
    }
    for name, gp in grads_packed.items():
        gf = dict(model.named_parameters())[name].grad
        assert gf is not None
        assert float((gp - gf).abs().max()) == 0.0, f"Non-zero grad diff on {name}"

    # --- Case 2: Empty-L3 batches (both no-text AND masked-out L3=0 with text bytes present) ---
    for masked_with_bytes in (False, True):
        samples_empty = [
            {
                "image": torch.rand(3, 64, 64),
                "seq": torch.tensor(
                    [bekern_full.BOS_ID, schema_v2a, body_id, open_a, close_id, bekern_full.EOS_ID],
                    dtype=torch.long,
                ),
                "sample_id": "e0",
                "bekern_version": "v2a",
                "layer_mask": bekern_full.SCHEMA_LAYER_BITS["v2a"],
                "text_byte_in": [TBOS, 65, 66] if masked_with_bytes else None,
                "text_byte_tgt": [65, 66, TEOS] if masked_with_bytes else None,
            },
            {
                "image": torch.rand(3, 64, 64),
                "seq": torch.tensor(
                    [bekern_full.BOS_ID, schema_v2a, body_id, body_id, bekern_full.EOS_ID],
                    dtype=torch.long,
                ),
                "sample_id": "e1",
                "bekern_version": "v2a",
                "layer_mask": bekern_full.SCHEMA_LAYER_BITS["v2a"],
                "text_byte_in": None,
                "text_byte_tgt": None,
            },
        ]
        b_empty = collate_uni_batch(samples_empty)
        assert b_empty["l3_packed_meta"] is None
        assert b_empty["l3_packed_indices"] is None
        assert b_empty["l3_packed_indices_list"] == []
        assert b_empty["l3_max_rope_pos"] == 0

        l3_empty = {
            "meta": b_empty["l3_packed_meta"],
            "indices": b_empty["l3_packed_indices"],
            "indices_list": b_empty["l3_packed_indices_list"],
            "max_rope_pos": b_empty["l3_max_rope_pos"],
        }
        e_in = b_empty["seq"][:, :-1]
        e_out = b_empty["seq"][:, 1:]
        out_ea = model(b_empty["images"], e_in, targets=e_out)
        sync_calls.clear()
        with (
            mock.patch.object(torch.Tensor, "cpu", _spy_cpu),
            mock.patch.object(torch.Tensor, "tolist", _spy_tolist),
        ):
            le_packed = model.compute_loss(
                out_ea,
                e_out,
                layer_masks=b_empty["layer_masks"],
                text_byte_inputs=b_empty["text_byte_inputs"],
                text_byte_targets=b_empty["text_byte_targets"],
                l3_packed=l3_empty,
                text_aux_loss_weight=1.0,
                mtp_loss_weight=0.0,
                saliency_loss_weight=0.0,
                sys_y_loss_weight=0.0,
                sys_count_loss_weight=0.0,
                staff_seg_loss_weight=0.0,
                stroke_hog_loss_weight=0.0,
                text_gate_loss_weight=0.1,
            )
        assert sync_calls == [], f"Unexpected CPU sync in empty-L3 compute_loss: {sync_calls}"
        out_eb = model(b_empty["images"], e_in, targets=e_out)
        le_fb = model.compute_loss(
            out_eb,
            e_out,
            layer_masks=b_empty["layer_masks"],
            text_byte_inputs=b_empty["text_byte_inputs"],
            text_byte_targets=b_empty["text_byte_targets"],
            l3_packed=None,
            text_aux_loss_weight=1.0,
            mtp_loss_weight=0.0,
            saliency_loss_weight=0.0,
            sys_y_loss_weight=0.0,
            sys_count_loss_weight=0.0,
            staff_seg_loss_weight=0.0,
            stroke_hog_loss_weight=0.0,
            text_gate_loss_weight=0.1,
        )
        assert float(le_packed["text_aux_loss"].detach()) == 0.0
        assert float((le_packed["loss"] - le_fb["loss"]).detach().abs()) == 0.0

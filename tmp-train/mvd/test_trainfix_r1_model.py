#!/usr/bin/env python3
"""Unit tests for Training Logic Round-1 Model Fixes (TrainFix-R1-Model)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bekern_full  # noqa: E402
import uni_omr_v2  # noqa: E402


def _tiny_cfg(**overrides) -> uni_omr_v2.UniOMRv2Config:
    kw = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=16,
        max_mem_tokens=48,
        mtp_k=1,
        use_yoco_cla=True,
        yoco_cross_banks=(0,),
        yoco_cross_kv_heads=2,
        yoco_self_kv_heads=2,
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        coord_dim=8,
        coord_mlp_hidden=16,
        coord_n_freqs=4,
        use_staff_seg_aux=True,
        use_sys_count_aux=True,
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
    kw.update(overrides)
    return uni_omr_v2.UniOMRv2Config(**kw)


# ---------------------------------------------------------------------------
# 1. soft_band_cross_attn: causal non-leakage, softplus grad, ckpt & generate
# ---------------------------------------------------------------------------

def test_soft_band_cross_attn_strictly_causal_no_future_leakage():
    torch.manual_seed(42)
    cfg = _tiny_cfg(soft_band_cross_attn=True, enable_vprofile_struct_head=True)
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    # Set strong alpha so any leakage in band_d2 would cause a large logit shift
    with torch.no_grad():
        model.band_bias_alpha.fill_(2.0)

    t2i = bekern_full.FULL_TOKEN_TO_ID
    img = torch.rand((1, 3, 64, 96), dtype=torch.float32)
    prefix = [cfg.resolved_bos_id(), t2i["<schema:full>"], t2i["whole"], t2i["C"], t2i["4"], t2i["bar"]]
    seq_a = torch.tensor([prefix + [t2i["whole"], t2i["D"], t2i["4"], t2i["bar"]]], dtype=torch.long)
    seq_b = torch.tensor(
        [prefix + [cfg.resolved_sys_id(), cfg.resolved_sys_id(), cfg.resolved_sys_id(), cfg.resolved_sys_id()]],
        dtype=torch.long,
    )
    with torch.no_grad():
        logits_a = model(img, seq_a)["logits"]
        logits_b = model(img, seq_b)["logits"]

    diff = float((logits_a[:, : len(prefix), :] - logits_b[:, : len(prefix), :]).abs().max().item())
    assert diff < 1e-5, f"Future <sys> tokens leaked into prefix logits! max_diff={diff}"


@pytest.mark.parametrize("use_yoco", [True, False])
def test_soft_band_cross_attn_grad_under_full_ckpt_and_generate_parity(monkeypatch, use_yoco: bool):
    torch.manual_seed(43)
    cfg = _tiny_cfg(
        soft_band_cross_attn=True,
        enable_vprofile_struct_head=True,
        use_yoco_cla=use_yoco,
        grad_checkpoint=True,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).train()
    # Force use_dec_full_ckpt=True
    monkeypatch.setattr(uni_omr_v2, "_get_grad_ckpt_thresholds", lambda _dev: (1, 1, 0))

    t2i = bekern_full.FULL_TOKEN_TO_ID
    img = torch.rand((1, 3, 64, 96), dtype=torch.float32)
    seq = torch.tensor(
        [[cfg.resolved_bos_id(), t2i["<schema:full>"], t2i["whole"], t2i["C"], t2i["4"], t2i["<sys>"], t2i["whole"], t2i["D"], t2i["4"]]],
        dtype=torch.long,
    )
    out = model(img, seq)
    out["logits"].pow(2).mean().backward()
    assert model.band_bias_alpha.grad is not None
    assert torch.isfinite(model.band_bias_alpha.grad).all()
    assert float(model.band_bias_alpha.grad.abs().max().item()) > 0.0

    # Verify generate() runs cleanly with soft_band_cross_attn + EosProgressGate
    model.eval()
    with torch.no_grad():
        model.band_bias_alpha.fill_(1.5)
        gen_seq = model.generate(img, max_len=6)
    assert gen_seq.shape[0] == 1 and gen_seq.shape[1] >= 2


# ---------------------------------------------------------------------------
# 2. EosProgressGate: strip_aux_heads, staves_emitted_offset, generate parity
# ---------------------------------------------------------------------------

def test_eos_progress_gate_strip_aux_preserves_staff_seg_and_step_parity():
    torch.manual_seed(44)
    cfg = _tiny_cfg(enable_vprofile_struct_head=True, soft_band_cross_attn=True)
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    # Non-zero fc2 weights so EosProgressGate actively shifts <eos> logit
    with torch.no_grad():
        model.eos_progress_gate.fc2.weight.fill_(0.25)
        model.eos_progress_gate.fc2.bias.fill_(0.10)
        model.band_bias_alpha.fill_(1.0)

    model.strip_aux_heads()
    assert model.staff_seg_head is not None, "staff_seg_head must be preserved when enable_vprofile_struct_head=True"

    t2i = bekern_full.FULL_TOKEN_TO_ID
    img = torch.rand((1, 3, 64, 96), dtype=torch.float32)
    seq = torch.tensor(
        [[
            cfg.resolved_bos_id(),
            t2i["<schema:full>"],
            t2i["<staff-def>"],
            t2i["whole"],
            t2i["C"],
            t2i["4"],
            cfg.resolved_sys_id(),
            t2i["<staff-def>"],
            t2i["whole"],
        ]],
        dtype=torch.long,
    )
    with torch.no_grad():
        full_logits = model(img, seq, return_aux=False, return_mtp=False)["logits"]

        mem, _, rinfo = model.encode_image(img, return_aux=False)
        past_kvs = model.precompute_cross_kv(mem, coord_feat=rinfo.get("coord_feat"))
        sys_off = torch.zeros(1, dtype=torch.float32)
        staves_off = torch.zeros(1, dtype=torch.float32)
        sys_id = cfg.resolved_sys_id()
        staff_def_id = t2i["<staff-def>"]
        step_logits_list = []
        for t in range(seq.shape[1]):
            cur = seq[:, t : t + 1]
            gen_extra = {
                "vprofile_struct": (rinfo["vprofile_sys_pred"], rinfo["vprofile_staves_pred"]),
                "band_n_sys_est": rinfo["vprofile_sys_pred"].detach(),
                "mem_y_norm": rinfo["mem_y_norm"],
                "sys_emitted_offset": sys_off,
                "staves_emitted_offset": staves_off,
            }
            lg, _, _, _, past_kvs = model._decode_tokens_impl(
                cur,
                memory=None,
                return_mtp=False,
                return_aux=False,
                past_kvs=past_kvs,
                use_cache=True,
                apply_tok_dropout=False,
                out_extra=gen_extra,
            )
            step_logits_list.append(lg)
            sys_off = sys_off + (cur.squeeze(1) == sys_id).to(torch.float32)
            staves_off = staves_off + (cur.squeeze(1) == staff_def_id).to(torch.float32)
        cached_logits = torch.cat(step_logits_list, dim=1)

    max_diff = float((full_logits - cached_logits).abs().max().item())
    assert max_diff < 1e-4, f"Step-by-step cached decode diverged from forward(): max_diff={max_diff}"


# ---------------------------------------------------------------------------
# 3. _ActiveClassLabelSmoothedCE masked-target analytic gradient (gradcheck)
# ---------------------------------------------------------------------------

def test_active_class_label_smoothed_ce_masked_target_gradcheck():
    torch.manual_seed(45)
    B, T, V = 2, 3, 12
    logits = torch.randn((B, T, V), dtype=torch.float32, requires_grad=True)
    logits_ref = logits.detach().clone().requires_grad_(True)
    masked_cols = torch.zeros((B, 1, V), dtype=torch.bool)
    masked_cols[0, 0, 8:] = True   # classes 8..11 masked for row 0
    masked_cols[1, 0, 6:] = True   # classes 6..11 masked for row 1

    # Mix of active targets, MASKED targets (e.g. 9 on row 0, 7 & 10 on row 1), and pad (0)
    targets = torch.tensor([[2, 9, 0], [3, 7, 10]], dtype=torch.long)
    ls = 0.1

    def fn(z: torch.Tensor) -> torch.Tensor:
        return uni_omr_v2._active_class_label_smoothed_ce(
            z, targets, masked_cols, label_smoothing=ls, pad_id=0
        )

    # 1. Exact PyTorch autograd reference parity (active + masked targets)
    loss_custom = fn(logits)
    loss_custom.backward()

    active = (~masked_cols).expand_as(logits_ref)
    z_masked = logits_ref.masked_fill(masked_cols, -1e30)
    lp_ref = F.log_softmax(z_masked, dim=-1).masked_fill(masked_cols, 0.0)
    n_act = active.sum(dim=-1).clamp(min=1).to(torch.float32)
    nll_ref = -lp_ref.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    smooth_ref = -lp_ref.sum(dim=-1) / n_act
    valid = (targets != 0).to(torch.float32)
    loss_ref = (((1.0 - ls) * nll_ref + ls * smooth_ref) * valid).sum() / valid.sum().clamp(min=1e-8)
    loss_ref.backward()

    assert abs(float(loss_custom.item()) - float(loss_ref.item())) < 1e-6
    grad_diff = float((logits.grad - logits_ref.grad).abs().max().item())
    assert grad_diff < 1e-6, f"Analytic grad diverged from autograd reference: max_diff={grad_diff}"

    # 2. Finite-difference gradcheck (FP32 internal accumulation -> eps=1e-3)
    assert torch.autograd.gradcheck(fn, (logits.detach().clone().requires_grad_(True),), eps=1e-3, atol=1e-3, rtol=1e-2)

    # 3. Verify exact zero-sum gradient on masked-target rows
    g = logits.grad
    assert g is not None
    for b_idx, t_idx in [(0, 1), (1, 1), (1, 2)]:
        row_sum = float(g[b_idx, t_idx].sum().item())
        assert abs(row_sum) < 1e-6, f"Masked-target row ({b_idx},{t_idx}) grad sum != 0: {row_sum}"
        masked_grad = float(g[b_idx, t_idx, masked_cols[b_idx, 0]].abs().max().item())
        assert masked_grad == 0.0, f"Masked column received non-zero grad: {masked_grad}"


@pytest.mark.skipif(not (torch.cuda.is_available() and uni_omr_v2._HAS_TRITON), reason="CUDA+Triton required")
def test_active_class_label_smoothed_ce_triton_masked_target_parity():
    torch.manual_seed(46)
    B, T, V = 2, 4, 32
    logits_gpu = torch.randn((B, T, V), device="cuda", dtype=torch.float32, requires_grad=True)
    logits_cpu = logits_gpu.detach().cpu().clone().requires_grad_(True)
    masked_gpu = torch.zeros((B, 1, V), device="cuda", dtype=torch.bool)
    masked_gpu[0, 0, 20:] = True
    masked_gpu[1, 0, 16:] = True
    masked_cpu = masked_gpu.cpu()
    targets_gpu = torch.tensor([[3, 25, 0, 5], [2, 18, 29, 1]], device="cuda", dtype=torch.long)
    targets_cpu = targets_gpu.cpu()

    loss_gpu = uni_omr_v2._active_class_label_smoothed_ce(
        logits_gpu, targets_gpu, masked_gpu, label_smoothing=0.1, pad_id=0
    )
    loss_gpu.backward()
    loss_cpu = uni_omr_v2._active_class_label_smoothed_ce(
        logits_cpu, targets_cpu, masked_cpu, label_smoothing=0.1, pad_id=0
    )
    loss_cpu.backward()

    assert abs(float(loss_gpu.item()) - float(loss_cpu.item())) < 1e-5
    grad_diff = float((logits_gpu.grad.cpu() - logits_cpu.grad).abs().max().item())
    assert grad_diff < 1e-5, f"Triton vs CPU grad mismatch on masked target: {grad_diff}"


# ---------------------------------------------------------------------------
# 4. Non-YOCO bekern_full + use_dec_full_ckpt=True preserves music_past_kvs
# ---------------------------------------------------------------------------

def test_non_yoco_bekern_full_full_ckpt_preserves_music_past_kvs(monkeypatch):
    torch.manual_seed(47)
    cfg = _tiny_cfg(use_yoco_cla=False, grad_checkpoint=True, bekern_full=True)
    model = uni_omr_v2.UniOMRv2Net(cfg).train()
    monkeypatch.setattr(uni_omr_v2, "_get_grad_ckpt_thresholds", lambda _dev: (1, 1, 0))

    t2i = bekern_full.FULL_TOKEN_TO_ID
    img = torch.rand((1, 3, 64, 96), dtype=torch.float32)
    seq = torch.tensor(
        [[
            cfg.resolved_bos_id(),
            t2i["<schema:full>"],
            t2i["<tempo>"],
            t2i["</text_span>"],
            t2i["whole"],
            t2i["C"],
            t2i["4"],
            cfg.resolved_eos_id(),
        ]],
        dtype=torch.long,
    )
    tb_in = torch.tensor([[bekern_full.TEXT_BOS_ID, ord("A"), ord("l"), ord("l")]], dtype=torch.long)
    tb_tgt = torch.tensor([[ord("A"), ord("l"), ord("l"), bekern_full.TEXT_EOS_ID]], dtype=torch.long)
    lm = torch.tensor([bekern_full.SCHEMA_LAYER_BITS["full"]], dtype=torch.long)

    out = model(img, seq[:, :-1])
    assert "music_past_kvs" in out, "Non-YOCO bekern_full with use_dec_full_ckpt=True must populate music_past_kvs!"
    mkvs = out["music_past_kvs"]
    assert len(mkvs) == cfg.n_dec_layers
    for skv, ckv in mkvs:
        assert not skv[0].requires_grad and not skv[1].requires_grad, "self_kv must be detached"
        assert ckv[0].requires_grad and ckv[1].requires_grad, "cross_kv must stay attached"

    losses = model.compute_loss(
        out,
        seq[:, 1:],
        layer_masks=lm,
        text_byte_inputs=tb_in,
        text_byte_targets=tb_tgt,
        text_aux_loss_weight=1.0,
    )
    losses["text_aux_loss"].backward()
    enc_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.encoder.parameters()
        if p.grad is not None
    )
    assert enc_grad > 0.0, "Layer-3 text loss must backprop through attached cross_kv into encoder!"


# ---------------------------------------------------------------------------
# 5. OPT: DiffCrossAttn native GQA parity & AnisotropicMusicBackbone ckpt parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_coordkey", [False, True])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_diff_cross_attn_native_gqa_parity(use_coordkey: bool, device: str):
    torch.manual_seed(48)
    d_model, n_heads, n_kv_heads = 64, 8, 2
    attn_ref = uni_omr_v2.GroupedQueryAttention(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        use_diff_attn=True,
        use_coordkey=use_coordkey,
        coord_in_dim=16,
        coord_dim=8,
        use_native_gqa=False,
    ).to(device)
    attn_gqa = uni_omr_v2.GroupedQueryAttention(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        use_diff_attn=True,
        use_coordkey=use_coordkey,
        coord_in_dim=16,
        coord_dim=8,
        use_native_gqa=True,
    ).to(device)
    attn_gqa.load_state_dict(attn_ref.state_dict())

    q_ref = torch.randn((2, 7, d_model), device=device, requires_grad=True)
    kv_ref = torch.randn((2, 11, d_model), device=device, requires_grad=True)
    cf = torch.randn((2, 11, 16), device=device) if use_coordkey else None
    mask = torch.randn((2, n_heads, 7, 11), device=device) * 0.1

    q_gqa = q_ref.detach().clone().requires_grad_(True)
    kv_gqa = kv_ref.detach().clone().requires_grad_(True)

    out_ref = attn_ref(q_ref, kv_ref, is_cross=True, coord_feat=cf, attn_mask=mask)
    out_gqa = attn_gqa(q_gqa, kv_gqa, is_cross=True, coord_feat=cf, attn_mask=mask)

    assert float((out_ref - out_gqa).abs().max().item()) < 1e-5
    out_ref.pow(2).mean().backward()
    out_gqa.pow(2).mean().backward()
    assert float((q_ref.grad - q_gqa.grad).abs().max().item()) < 1e-5
    assert float((kv_ref.grad - kv_gqa.grad).abs().max().item()) < 1e-5


def test_anisotropic_backbone_grad_checkpoint_parity():
    torch.manual_seed(49)
    b_ref = uni_omr_v2.AnisotropicMusicBackbone(
        d_model=64, channels=(16, 32, 48, 64), blocks=(1, 1, 1, 1), grad_checkpoint=False
    ).train()
    b_ckpt = uni_omr_v2.AnisotropicMusicBackbone(
        d_model=64, channels=(16, 32, 48, 64), blocks=(1, 1, 1, 1), grad_checkpoint=True
    ).train()
    b_ckpt.load_state_dict(b_ref.state_dict())

    x_ref = torch.randn((1, 3, 64, 96))
    x_ckpt = x_ref.clone()
    out_ref, p2_ref, p3_ref = b_ref(x_ref, return_pyramid=True)
    out_ckpt, p2_ckpt, p3_ckpt = b_ckpt(x_ckpt, return_pyramid=True)

    assert float((out_ref - out_ckpt).abs().max().item()) < 1e-5
    assert float((p2_ref - p2_ckpt).abs().max().item()) < 1e-5
    assert float((p3_ref - p3_ckpt).abs().max().item()) < 1e-5
    (out_ref.pow(2).mean() + p2_ref.pow(2).mean() + p3_ref.pow(2).mean()).backward()
    (out_ckpt.pow(2).mean() + p2_ckpt.pow(2).mean() + p3_ckpt.pow(2).mean()).backward()
    for (n, p1), (_, p2) in zip(b_ref.named_parameters(), b_ckpt.named_parameters()):
        assert p1.grad is not None and p2.grad is not None
        assert float((p1.grad - p2.grad).abs().max().item()) < 1e-5, f"Grad mismatch in {n}"


def test_compute_text_byte_payload_weights_boundaries():
    # "v=1 lyr-beg Allegro tmp" wrapped with BOS/EOS/PAD
    s = b"v=1 lyr-beg Allegro tmp"
    row = [bekern_full.TEXT_BOS_ID] + list(s) + [bekern_full.TEXT_EOS_ID, bekern_full.TEXT_PAD_ID]
    tgt = torch.tensor([row], dtype=torch.long)
    w = uni_omr_v2.compute_text_byte_payload_weights(tgt, payload_weight=3.0)[0]
    # "v=", "lyr-beg", and "tmp" scaffold bytes should be weight 1.0; "Allegro" payload bytes should be 3.0; PAD 0.0
    for marker in (b"v=", b"lyr-beg", b"tmp"):
        pos_m = 1 + s.index(marker)
        for i in range(pos_m, pos_m + len(marker)):
            assert float(w[i].item()) == pytest.approx(1.0), f"Marker {marker!r} byte {i} got {w[i].item()}"
    pos_a = 1 + s.index(b"Allegro")
    for i in range(pos_a, pos_a + len(b"Allegro")):
        assert float(w[i].item()) == pytest.approx(3.0)
    assert float(w[-1].item()) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 6. BekernFullGrammarState allow_percussion_tab=False blocks perc/TAB tokens
# ---------------------------------------------------------------------------

def test_bekern_full_grammar_blocks_perc_tab_when_disabled():
    st = bekern_full.BekernFullGrammarState(strict=False, allow_percussion_tab=False)
    for tok in ("<schema:full>", "clef-G-2", "whole", "C", "4", "bar"):
        st.step(tok)
    allow, _ = st.allowed()
    perc_tab_toks = [t for t in sorted(bekern_full._PERC_TAB_DELEGATE_SET) if t in bekern_full.FULL_TOKEN_TO_ID]
    assert len(perc_tab_toks) > 0
    perc_tab_ids = {bekern_full.FULL_TOKEN_TO_ID[t] for t in perc_tab_toks}
    leaked = allow & perc_tab_ids
    assert not leaked, f"Perc/TAB tokens leaked into allowed() when allow_percussion_tab=False: {[bekern_full.FULL_ID_TO_TOKEN[i] for i in leaked]}"

    for tok in perc_tab_toks:
        with pytest.raises(ValueError):
            st.copy().step(tok)

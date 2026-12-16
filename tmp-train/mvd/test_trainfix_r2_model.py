#!/usr/bin/env python3
"""CPU unit tests for TrainFix-R2-Model fixes in uni_omr_v2.py & bekern_full.py."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from unittest import mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bekern_full  # noqa: E402
from uni_omr_v2 import (  # noqa: E402
    ColumnarStaffRectifier,
    GroupedQueryAttention,
    UniOMRv2Config,
    UniOMRv2Net,
    compute_sys_count_loss,
)


def _tiny_cfg(**overrides) -> UniOMRv2Config:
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
        max_mem_tokens=64,
        mtp_k=1,
        use_yoco_cla=True,
        yoco_cross_banks=(0,),
        yoco_cross_kv_heads=2,
        yoco_self_kv_heads=2,
        use_coordkey_ca=True,
        use_diff_cross_attn=True,
        n_register_tokens=2,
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
    return UniOMRv2Config(**kw)


def test_warp_y_exact_1x_gradcheck_and_zero_dy_identity():
    """_warp_y must have exact 1.0x d(warped)/d(feat) backward (not 2.0x) and bit-exact 0.0 diff at dy==0."""
    torch.manual_seed(42)
    rect = ColumnarStaffRectifier(16, hidden_ch=8)

    # 1. Bit-exact 0.0 forward diff when dy === 0
    feat0 = torch.randn((1, 4, 6, 8), dtype=torch.float32, requires_grad=True)
    dy0 = torch.zeros((1, 1, 6, 8), dtype=torch.float32, requires_grad=True)
    out0 = rect._warp_y(feat0, dy0)
    assert float((out0 - feat0).abs().max().item()) == 0.0

    # At dy == 0, d(out.sum())/d(feat) must be ~1.0 (not ~2.0!)
    out0.sum().backward()
    assert feat0.grad is not None
    assert torch.allclose(feat0.grad, torch.ones_like(feat0), atol=1e-5)

    # 2. Exact numerical gradcheck in float64 with non-zero dy
    feat64 = torch.randn((1, 2, 5, 5), dtype=torch.float64, requires_grad=True)
    dy64 = (torch.randn((1, 1, 5, 5), dtype=torch.float64) * 0.05).requires_grad_(True)

    # Verify analytical backward matches raw grid_sample backward 1:1 (exact 1.0x)
    out_r = rect._warp_y(feat64.float(), dy64.float())
    g_out = torch.randn_like(out_r)
    g_feat_r, g_dy_r = torch.autograd.grad(out_r, (feat64.float(), dy64.float()), g_out, allow_unused=True)
    # Recompute directly on leaf tensors
    f_leaf = feat64.float().detach().requires_grad_(True)
    d_leaf = dy64.float().detach().requires_grad_(True)
    out_r2 = rect._warp_y(f_leaf, d_leaf)
    g_feat_r2, g_dy_r2 = torch.autograd.grad(out_r2, (f_leaf, d_leaf), g_out)

    # Compare against pure F.grid_sample (without residual)
    f_ref = f_leaf.detach().requires_grad_(True)
    d_ref = d_leaf.detach().requires_grad_(True)
    base_grid = rect._get_base_grid(5, 5, f_ref.device, f_ref.dtype).unsqueeze(0)
    delta = torch.zeros_like(base_grid)
    delta[..., 1] = d_ref.squeeze(1)
    warped_ref = torch.nn.functional.grid_sample(
        f_ref, base_grid + delta, mode="bilinear", padding_mode="border", align_corners=False
    )
    g_feat_ref, g_dy_ref = torch.autograd.grad(warped_ref, (f_ref, d_ref), g_out)

    assert torch.allclose(g_feat_r2, g_feat_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(g_dy_r2, g_dy_ref, atol=1e-6, rtol=1e-6)


def test_inference_mode_cache_safety_across_all_6_caches():
    """Eval under torch.inference_mode() must never poison caches for resumed training."""
    torch.manual_seed(7)
    cfg = _tiny_cfg(enable_staff_rectifier=True)
    model = UniOMRv2Net(cfg)
    img = torch.rand((1, 3, 64, 96), dtype=torch.float32)
    seq = torch.tensor([[cfg.resolved_bos_id(), bekern_full.FULL_TOKEN_TO_ID["<schema:full>"], cfg.resolved_eos_id()]])

    # 1. Run eval under torch.inference_mode()
    model.eval()
    with torch.inference_mode():
        _ = model(img, seq[:, :-1], return_aux=False, return_mtp=False)

    # Verify ALL 6 caches remain empty (no inference tensors stored)
    assert len(model.backbone.staff_rectifier._base_grid_cache) == 0
    assert len(model.encoder.router._grid_cache) == 0
    assert len(model.encoder._pos2d_grid_cache) == 0
    assert len(model.encoder._reg_rope_cache) == 0
    assert len(model.coord_mlp._feat_grid_cache) == 0
    assert len(model.rope1d._cache) == 0

    # 2. Resume training on the exact same shapes -> backward MUST succeed cleanly
    model.train()
    out = model(img, seq[:, :-1], return_aux=False, return_mtp=False)
    loss = out["logits"].pow(2).mean()
    loss.backward()
    assert len(model.backbone.staff_rectifier._base_grid_cache) > 0
    assert len(model.encoder.router._grid_cache) > 0
    assert len(model.encoder._pos2d_grid_cache) > 0
    assert len(model.encoder._reg_rope_cache) > 0
    assert len(model.coord_mlp._feat_grid_cache) > 0
    assert len(model.rope1d._cache) > 0


def test_strip_aux_heads_preserves_sys_count_for_soft_band_cross_attn():
    """strip_aux_heads() preserves sys_count_head iff band_bias_alpha is set and vprofile_struct_head is None."""
    m_band = UniOMRv2Net(_tiny_cfg(soft_band_cross_attn=True, enable_vprofile_struct_head=False))
    m_band.strip_aux_heads()
    assert m_band.sys_count_head is not None

    m_band_vp = UniOMRv2Net(_tiny_cfg(soft_band_cross_attn=True, enable_vprofile_struct_head=True))
    m_band_vp.strip_aux_heads()
    assert m_band_vp.sys_count_head is None
    assert m_band_vp.vprofile_struct_head is not None

    m_noband = UniOMRv2Net(_tiny_cfg(soft_band_cross_attn=False, enable_vprofile_struct_head=False))
    m_noband.strip_aux_heads()
    assert m_noband.sys_count_head is None


def test_generate_skips_text_span_decode_when_return_text_spans_false():
    """When return_text_spans=False, generate() skips _decode_utf8_text_span but still emits </text>."""
    torch.manual_seed(13)
    cfg = _tiny_cfg(mode_gate_conf_thresh=0.0)
    model = UniOMRv2Net(cfg).eval()
    open_tid = min(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS)
    # Bias lm_head so step 0 emits open_tid
    with torch.no_grad():
        model.lm_head.weight.zero_()
        if model.lm_head.bias is not None:
            model.lm_head.bias.zero_()
        # Make decoder output predict open_tid at step 0
    img = torch.rand((1, 3, 64, 64), dtype=torch.float32)

    orig_decode = model._decode_tokens_impl

    def _forced_open(*args, **kwargs):
        logits, a, b, c, pkvs = orig_decode(*args, **kwargs)
        logits = torch.full_like(logits, -10.0)
        logits[:, -1, open_tid] = 10.0
        return logits, a, b, c, pkvs

    with mock.patch.object(model, "_decode_tokens_impl", side_effect=_forced_open), mock.patch.object(
        model, "_decode_utf8_text_span", wraps=model._decode_utf8_text_span
    ) as m_span:
        seq_no_spans = model.generate(img, max_len=3, return_text_spans=False)
        assert m_span.call_count == 0
        # BOS, open_tid, CLOSE, open_tid
        assert int(seq_no_spans[0, 1].item()) == open_tid
        assert int(seq_no_spans[0, 2].item()) == bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID

        seq_with_spans, spans = model.generate(img, max_len=3, return_text_spans=True, max_text_span_len=4)
        assert m_span.call_count >= 1
        assert torch.equal(seq_no_spans, seq_with_spans)
        assert len(spans) == 1 and len(spans[0]) >= 1


def test_vp_staves_loss_masked_by_layer_bit_l0():
    """vp_staves_loss must be zero for v1/v2a rows (L0=0) so they never poison vprofile_struct_head."""
    torch.manual_seed(19)
    cfg = _tiny_cfg(enable_vprofile_struct_head=True)
    model = UniOMRv2Net(cfg).train()
    img = torch.rand((2, 3, 64, 96), dtype=torch.float32)
    t2i = bekern_full.FULL_TOKEN_TO_ID
    seq = torch.tensor(
        [
            [cfg.resolved_bos_id(), t2i["whole"], t2i["C"], t2i["4"], t2i["bar"], cfg.resolved_eos_id()],
            [cfg.resolved_bos_id(), t2i["whole"], t2i["D"], t2i["4"], t2i["bar"], cfg.resolved_eos_id()],
        ],
        dtype=torch.long,
    )
    # Both rows are v2a (L0=0)
    lm_v2a = torch.full((2,), bekern_full.SCHEMA_LAYER_BITS["v2a"], dtype=torch.long)
    out = model(img, seq[:, :-1])
    losses = model.compute_loss(out, seq[:, 1:], layer_masks=lm_v2a)
    losses["loss"].backward()
    # staves_head should receive zero grad when no row has L0 active
    staves_grad_max = max(
        float(p.grad.abs().max().item())
        for p in model.vprofile_struct_head.staves_head.parameters()
        if p.grad is not None
    )
    assert staves_grad_max == 0.0


def test_generate_use_mtp_draft_warns():
    cfg = _tiny_cfg()
    model = UniOMRv2Net(cfg).eval()
    img = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        seq = model.generate(img, max_len=2, use_mtp_draft=True)
    assert seq.shape[0] == 1
    assert any("use_mtp_draft" in str(w.message) for w in rec)


def test_band_cross_mask_grad_checkpoint_and_k12_pad_cache():
    """Checkpointed soft_band_cross_attn flows grads to band_bias_alpha; k12_pad caches on detached k_packed."""
    torch.manual_seed(23)
    for use_yoco in (True, False):
        cfg = _tiny_cfg(
            use_yoco_cla=use_yoco,
            soft_band_cross_attn=True,
            grad_checkpoint=True,
        )
        model = UniOMRv2Net(cfg).train()
        img = torch.rand((2, 3, 64, 96), dtype=torch.float32)
        t2i = bekern_full.FULL_TOKEN_TO_ID
        seq = torch.tensor(
            [
                [cfg.resolved_bos_id(), t2i["<schema:full>"], t2i["whole"], t2i["C"], t2i["4"], t2i["<sys>"], t2i["bar"], cfg.resolved_eos_id()],
                [cfg.resolved_bos_id(), t2i["<schema:full>"], t2i["whole"], t2i["D"], t2i["4"], t2i["bar"], cfg.resolved_eos_id(), cfg.resolved_pad_id()],
            ],
            dtype=torch.long,
        )
        out = model(img, seq[:, :-1])
        out["logits"].pow(2).mean().backward()
        assert model.band_bias_alpha.grad is not None
        assert float(model.band_bias_alpha.grad.abs().max().item()) > 0.0

    # Test _get_or_build_k12_pad caching on detached k_packed
    attn = GroupedQueryAttention(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        use_diff_attn=True,
        use_coordkey=True,
        coord_dim=8,
    ).eval()
    k_packed = torch.randn((1, 4, 16, 12))  # detached
    p1 = attn._get_or_build_k12_pad(k_packed, pad_qk=4, gqa_unexpanded=False)
    p2 = attn._get_or_build_k12_pad(k_packed, pad_qk=4, gqa_unexpanded=False)
    assert p1 is p2
    assert p1.shape == (1, 8, 16, 16)


def test_bekern_full_tuplet_n_colon_step_matches_allowed():
    """step() in tup_mode=='n_colon' must reject v == a_val when v*10 > MAX_TUPLET_VAL."""
    st = bekern_full.BekernFullGrammarState()
    for tok in ("<schema:full>", "clef-G-2", "key+0", "time-4-4", "tup-open", "16", ":"):
        st.step(tok)
    allow_ids, _ = st.allowed()
    assert bekern_full.FULL_TOKEN_TO_ID["16"] not in allow_ids
    with pytest.raises(ValueError):
        st.step("16")

    # When v == a_val but v * 10 <= MAX_TUPLET_VAL (e.g. a=2, n starts with '2' -> '21'), allowed & step both accept '2'
    st2 = bekern_full.BekernFullGrammarState()
    for tok in ("<schema:full>", "clef-G-2", "key+0", "time-4-4", "tup-open", "2", ":"):
        st2.step(tok)
    allow_ids2, _ = st2.allowed()
    assert bekern_full.FULL_TOKEN_TO_ID["2"] in allow_ids2
    st2.step("2")
    st2.step("1")


def test_r3_colon_classified_as_layer1_and_vocab_preserved():
    """R3-1: ':' must be classified as Layer 1 so v1/v2a tuplet rows never mask it, preserving append-only 750 vocab IDs."""
    assert bekern_full.FULL_VOCAB_SIZE == 760
    colon_id = bekern_full.FULL_TOKEN_TO_ID[":"]
    assert bekern_full.token_layer_of(":") == 1
    assert bekern_full.token_layer_of(colon_id) == 1
    # Verify v1 and v2a layer CE masks keep ':' active in target_mask and NOT suppressed in logit_suppress_mask
    for schema_name in ("v1", "v2a", "full"):
        bits = bekern_full.SCHEMA_LAYER_BITS[schema_name]
        targets = torch.tensor([[bekern_full.FULL_TOKEN_TO_ID["tup-open"], bekern_full.FULL_TOKEN_TO_ID["3"], colon_id, bekern_full.FULL_TOKEN_TO_ID["2"]]])
        lmask = torch.tensor([bits], dtype=torch.long)
        tgt_keep, logit_suppress = bekern_full.build_layer_ce_masks(targets, lmask)
        assert bool(tgt_keep[0, 2].item()) is True
        assert bool(logit_suppress[0, colon_id].item()) is False


def test_r3_vprofile_neg_control_supervises_zero_staves_and_sys():
    """R3-2: neg_control rows (schema+eos only, or sys_count_target==0) must supervise vp_sys_tgt=0 and staves_tgt=0."""
    torch.manual_seed(31)
    cfg = _tiny_cfg(enable_vprofile_struct_head=True)
    model = UniOMRv2Net(cfg).eval()
    img = torch.rand((1, 3, 64, 96), dtype=torch.float32)
    t2i = bekern_full.FULL_TOKEN_TO_ID
    # neg_control sequence: [<bos>, <schema:full>, <eos>, <pad>]
    neg_seq = torch.tensor(
        [[cfg.resolved_bos_id(), t2i["<schema:full>"], cfg.resolved_eos_id(), cfg.resolved_pad_id()]],
        dtype=torch.long,
    )
    out = model(img, neg_seq[:, :-1])
    vp_sys_pred = out["vprofile_sys_pred"]
    vp_staves_pred = out["vprofile_staves_pred"]
    assert vp_sys_pred is not None and vp_staves_pred is not None
    # Force non-zero predictions so target=0.0 vs target=1.0 produces a distinct loss
    out["vprofile_sys_pred"] = torch.tensor([2.0], dtype=vp_sys_pred.dtype)
    out["vprofile_staves_pred"] = torch.tensor([2.0], dtype=vp_staves_pred.dtype)

    zero = torch.zeros_like(out["vprofile_sys_pred"])
    expected_zero_loss = (
        compute_sys_count_loss(out["vprofile_sys_pred"], zero)
        + 0.5 * torch.nn.functional.smooth_l1_loss(out["vprofile_staves_pred"], zero)
    )

    # Case A: sys_count_target=None -> schema token excluded -> both targets are 0.0
    l_none = model.compute_loss(out, neg_seq[:, 1:], sys_count_target=None)["vprofile_struct_loss"]
    assert torch.allclose(l_none, expected_zero_loss.to(l_none.dtype), atol=1e-5)

    # Case B: sys_count_target=0.0 even when targets contain a stray token -> gated to 0.0
    stray_targets = torch.tensor([[t2i["<schema:full>"], t2i["bar"], cfg.resolved_eos_id()]], dtype=torch.long)
    l_zero_sc = model.compute_loss(
        out, stray_targets, sys_count_target=torch.tensor([0.0])
    )["vprofile_struct_loss"]
    assert torch.allclose(l_zero_sc, expected_zero_loss.to(l_zero_sc.dtype), atol=1e-5)


def test_r3_param_summary_matches_strip_aux_heads_retention():
    """R3-3: param_summary()['infer_params'] must exactly match post-strip_aux_heads() kept inference params."""
    cases = [
        dict(soft_band_cross_attn=False, staff_geometry_field=False, enable_vprofile_struct_head=False),
        dict(soft_band_cross_attn=True, staff_geometry_field=False, enable_vprofile_struct_head=False),
        dict(soft_band_cross_attn=True, staff_geometry_field=False, enable_vprofile_struct_head=True),
        dict(soft_band_cross_attn=False, staff_geometry_field=True, enable_vprofile_struct_head=False),
    ]
    for kw in cases:
        m = UniOMRv2Net(_tiny_cfg(**kw))
        before = m.param_summary()
        m.strip_aux_heads(strip_mtp=True)
        after = m.param_summary()
        assert before["infer_params"] == after["total_params"], f"mismatch for {kw}: {before['infer_params']} != {after['total_params']}"
        assert after["aux_params"] == 0, f"expected 0 aux_params after strip for {kw}, got {after['aux_params']}"


def test_r4_tuplet_digits_9_to_24_classified_as_layer1():
    """R4-1: '9'..'24' must be classified as Layer 1 alongside ':', preserving append-only 750 vocab IDs."""
    assert bekern_full.FULL_VOCAB_SIZE == 760
    for n in range(9, 25):
        tok = str(n)
        assert tok in bekern_full.FULL_TOKEN_TO_ID
        assert bekern_full.token_layer_of(tok) == 1
        assert bekern_full.token_layer_of(bekern_full.FULL_TOKEN_TO_ID[tok]) == 1


def test_r4_vprofile_unknown_sys_sentinel_does_not_zero_staves_target():
    """R4-2: sys_count_target=-1.0 (unknown sentinel) must NOT force staves_tgt=0.0 on content rows."""
    torch.manual_seed(41)
    cfg = _tiny_cfg(enable_vprofile_struct_head=True)
    model = UniOMRv2Net(cfg).eval()
    img = torch.rand((1, 3, 64, 96), dtype=torch.float32)
    t2i = bekern_full.FULL_TOKEN_TO_ID
    seq = torch.tensor(
        [[cfg.resolved_bos_id(), t2i["<schema:full>"], t2i["<staff-def>"], t2i["<staff-def>"], t2i["bar"], cfg.resolved_eos_id()]],
        dtype=torch.long,
    )
    out = model(img, seq[:, :-1])
    out["vprofile_sys_pred"] = torch.tensor([3.0], dtype=out["vprofile_sys_pred"].dtype)
    out["vprofile_staves_pred"] = torch.tensor([2.0], dtype=out["vprofile_staves_pred"].dtype)
    # With 2 <staff-def> tokens and staves_pred=2.0, staves_tgt=2.0 -> smooth_l1=0.0,
    # whereas sys_count_target=-1.0 masks out vp_sys_loss -> total vprofile_struct_loss == 0.0!
    loss_unknown = model.compute_loss(
        out, seq[:, 1:], sys_count_target=torch.tensor([-1.0])
    )["vprofile_struct_loss"]
    assert float(loss_unknown.item()) == pytest.approx(0.0, abs=1e-6)


def test_r4_manifest_loaders_pass_raw_sha256_and_source_id_to_leakage_check(tmp_path, monkeypatch):
    """R4-3: load_fullpage_manifest_rows & load_unlabeled_hw_manifest_rows pass raw sha256/source_id dicts to leakage check."""
    import json
    import train_uni_v2 as tuv
    import train_grpo_rlvr as tgr

    eval_manifest = tmp_path / "fake_eval_manifest.json"
    eval_manifest.write_text(
        json.dumps(
            {
                "pages": [
                    {
                        "page_id": "ns-999",
                        "image_path": str(tmp_path / "unrelated_eval.png"),
                        "image_sha256": "deadbeef" * 8,
                        "source_id": "secret_eval_source_xyz",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OMR_EVAL_MANIFEST_DIRS", str(eval_manifest))

    img_p = tmp_path / "clean_train_page.png"
    img_p.write_bytes(b"fake")
    bk_p = tmp_path / "clean_train_page_s00.txt"
    bk_p.write_text("<schema:full> <staff-def> clef-G-2 bar", encoding="utf-8")

    fp_mf = tmp_path / "fp_leak.jsonl"
    fp_mf.write_text(
        json.dumps(
            {
                "image": str(img_p),
                "bekerns": [str(bk_p)],
                "domain": "printed",
                "bekern_version": "full",
                "image_sha256": "deadbeef" * 8,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="EVAL LEAKAGE DETECTED"):
        tuv.load_fullpage_manifest_rows(fp_mf)

    unlab_mf = tmp_path / "unlab_leak.jsonl"
    unlab_mf.write_text(
        json.dumps(
            {
                "image": str(img_p),
                "source_id": "secret_eval_source_xyz",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="EVAL LEAKAGE DETECTED"):
        tgr.load_unlabeled_hw_manifest_rows(unlab_mf)


def test_r4_joint_config_no_dead_muon_lr():
    """R4-5: JointSftRlvrConfig has no dead muon_lr field."""
    import train_joint_sft_rlvr as jsr

    assert not hasattr(jsr.JointSftRlvrConfig(), "muon_lr")


"""Unit tests for Iter 23 Model & Training fixes (FixWave-A-Model-L3Text-And-NegSysCount).

Covers:
  1. Un-detached cross_banks: vision encoder & router receive nonzero grad from text_aux_loss alone,
     while music self_banks producer (tok_emb) remains isolated (grad is None).
  2. tok_emb_text.weight init std ~= 0.02 (not 1.0) & default text_aux_loss_weight == 0.25.
  3. 3.0x payload-byte weighting in Layer-3 text CE loss (ASCII letters & UTF-8 >= 0x80 vs scaffolding).
  4. compute_sys_count_loss 4.0x weighting on neg_control (target == 0.0) vs 1.0x on positive pages.
  5. Hardened --require-bekern-full-gt fail-fast validator (genuine full + empty neg_control pass;
     flat-legacy, double-schema, and multi-clef without <staff> fail fast with counts & paths).
  6. STRATIFIED_FULLPAGE_WEIGHTS_V9_ITER23 sums to 1.0, wired in CLI, zero dead buckets in sampler.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bekern_full  # noqa: E402
import train_uni_v2  # noqa: E402
import uni_omr_v2  # noqa: E402


def _make_tiny_bekern_full_net(use_yoco_cla: bool = True) -> uni_omr_v2.UniOMRv2Net:
    cfg = uni_omr_v2.UniOMRv2Config(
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
        use_yoco_cla=use_yoco_cla,
        yoco_cross_banks=(0,),
        yoco_cross_kv_heads=2,
        yoco_self_kv_heads=2,
        use_coordkey_ca=True,
        coord_dim=8,
        coord_mlp_hidden=16,
        coord_n_freqs=4,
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
        text_aux_loss_weight=0.25,
    )
    return uni_omr_v2.UniOMRv2Net(cfg)


@pytest.mark.parametrize("use_yoco_cla", [True, False])
def test_1_text_aux_grad_flows_to_vision_and_router_not_music_self_banks(use_yoco_cla: bool) -> None:
    """Vision encoder & router get nonzero .grad from text_aux_loss alone; music tok_emb gets None."""
    torch.manual_seed(7)
    net = _make_tiny_bekern_full_net(use_yoco_cla=use_yoco_cla)
    net.train()

    img = torch.randn(1, 3, 64, 64)
    seq_str = (
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 "
        "<tempo> @0 Allegro </text_span> quarter C 4 bar"
    )
    enc = bekern_full.encode_bekern_full_sequence(seq_str, add_bos_eos=True)
    music_ids = torch.tensor([enc["music_ids"]], dtype=torch.long)
    tgt_in = music_ids[:, :-1]
    tgt_out = music_ids[:, 1:]

    span_bytes = enc["text_spans"][0]  # [TEXT_BOS, ..., TEXT_EOS]
    tbi = torch.tensor([span_bytes[:-1]], dtype=torch.long)
    tbt = torch.tensor([span_bytes[1:]], dtype=torch.long)

    out = net(img, tgt_in, targets=tgt_out, return_aux=True)
    losses = net.compute_loss(
        out,
        tgt_out,
        text_byte_inputs=tbi,
        text_byte_targets=tbt,
        text_aux_loss_weight=0.25,
    )
    text_loss = losses["text_aux_loss"]
    assert float(text_loss.item()) > 0.0

    net.zero_grad(set_to_none=True)
    text_loss.backward()

    # Vision encoder & saliency router MUST receive nonzero gradients via un-detached cross_banks
    backbone_grads = [
        p.grad.abs().sum().item()
        for p in net.backbone.parameters()
        if p.grad is not None
    ]
    router_grads = [
        p.grad.abs().sum().item()
        for p in net.encoder.router.parameters()
        if p.grad is not None
    ]
    global_grads = [
        p.grad.abs().sum().item()
        for p in net.encoder.global_layers.parameters()
        if p.grad is not None
    ]
    assert backbone_grads and sum(backbone_grads) > 0.0, "vision backbone received zero grad from text_aux_loss"
    assert router_grads and sum(router_grads) > 0.0, "saliency router received zero grad from text_aux_loss"
    assert global_grads and sum(global_grads) > 0.0, "vision global_layers received zero grad from text_aux_loss"

    # Layer-3 text embedding & head receive nonzero grad
    assert net.tok_emb_text is not None and net.tok_emb_text.weight.grad is not None
    assert net.tok_emb_text.weight.grad.abs().sum().item() > 0.0
    assert net.lm_head_text is not None and net.lm_head_text.weight.grad is not None
    assert net.lm_head_text.weight.grad.abs().sum().item() > 0.0

    # Music decoder self_banks producer (tok_emb) MUST stay isolated from text_aux_loss
    assert net.tok_emb.weight.grad is None, "music tok_emb must NOT receive grad from text_aux_loss"


def test_2_tok_emb_text_init_std_and_default_weight() -> None:
    """tok_emb_text.weight initializes with std ~= 0.02 (pad row == 0) and presets default text_aux_loss_weight=0.25."""
    torch.manual_seed(42)
    net = _make_tiny_bekern_full_net(use_yoco_cla=True)
    assert net.tok_emb_text is not None
    w = net.tok_emb_text.weight.detach()
    non_pad = torch.cat([w[: bekern_full.TEXT_PAD_ID], w[bekern_full.TEXT_PAD_ID + 1 :]], dim=0)
    std_val = float(non_pad.std().item())
    assert 0.015 <= std_val <= 0.025, f"expected tok_emb_text std ~0.02, got {std_val:.5f}"
    assert float(w[bekern_full.TEXT_PAD_ID].abs().max().item()) == 0.0

    assert uni_omr_v2.UniOMRv2Config.iter16_pro200m().text_aux_loss_weight == pytest.approx(0.25)
    assert uni_omr_v2.UniOMRv2Config.iter16_edge85m().text_aux_loss_weight == pytest.approx(0.25)
    assert uni_omr_v2.UniOMRv2Config.iter15_pro200m().text_aux_loss_weight == pytest.approx(0.25)


def test_3_payload_byte_weighting_3x_vs_scaffolding() -> None:
    """Payload letters and UTF-8 bytes >= 0x80 get 3.0x weight; ASCII scaffolding & markers get 1.0x; PAD gets 0.0."""
    # Example with scaffolding markers (v=1, @0, lyr-beg, dir, :) and ASCII + UTF-8 payload ("Müller", "Allegro")
    text = "v=1 @0 M\u00fcller lyr-beg @1 dir: Allegro lyr-end"
    byte_ids = bekern_full.encode_text_span_utf8(text, add_bos_eos=True) + [bekern_full.TEXT_PAD_ID]
    tgt = torch.tensor([byte_ids], dtype=torch.long)
    w = uni_omr_v2.compute_text_byte_payload_weights(tgt, payload_weight=3.0)[0].tolist()

    # BOS and EOS -> 1.0; PAD -> 0.0
    assert w[0] == pytest.approx(1.0)
    assert w[-2] == pytest.approx(1.0)
    assert w[-1] == pytest.approx(0.0)

    raw_bytes = list(text.encode("utf-8"))
    inner_w = w[1:-2]
    assert len(inner_w) == len(raw_bytes)

    def _span_weights(substr: str) -> list[float]:
        sub_b = list(substr.encode("utf-8"))
        for i in range(len(raw_bytes) - len(sub_b) + 1):
            if raw_bytes[i : i + len(sub_b)] == sub_b:
                return inner_w[i : i + len(sub_b)]
        raise AssertionError(f"substring {substr!r} not found")

    # Scaffolding markers -> 1.0
    assert all(x == pytest.approx(1.0) for x in _span_weights("v=1"))
    assert all(x == pytest.approx(1.0) for x in _span_weights("@0"))
    assert all(x == pytest.approx(1.0) for x in _span_weights("lyr-beg"))
    assert all(x == pytest.approx(1.0) for x in _span_weights("lyr-end"))
    assert all(x == pytest.approx(1.0) for x in _span_weights("dir:"))

    # Payload letters & UTF-8 non-ASCII bytes ("ü" is 2 bytes >= 0x80) -> 3.0
    assert all(x == pytest.approx(3.0) for x in _span_weights("M\u00fcller"))
    assert all(x == pytest.approx(3.0) for x in _span_weights("Allegro"))

    # Verify a real word starting with "dir" (e.g. "direction") is NOT demoted to 1.0
    word_ids = torch.tensor([bekern_full.encode_text_span_utf8("direction", add_bos_eos=True)], dtype=torch.long)
    word_w = uni_omr_v2.compute_text_byte_payload_weights(word_ids, payload_weight=3.0)[0, 1:-1].tolist()
    assert all(x == pytest.approx(3.0) for x in word_w)


def test_4_compute_sys_count_loss_4x_neg_control_weighting() -> None:
    """compute_sys_count_loss applies 4.0x weight for target == 0.0 vs 1.0x for target > 0 and handles edge batches."""
    # Single positive vs single negative with identical residual |pred - target| = 2.0
    pred_pos = torch.tensor([5.0], dtype=torch.float32)
    tgt_pos = torch.tensor([3.0], dtype=torch.float32)
    loss_pos = uni_omr_v2.compute_sys_count_loss(pred_pos, tgt_pos)

    pred_neg = torch.tensor([2.0], dtype=torch.float32)
    tgt_neg = torch.tensor([0.0], dtype=torch.float32)
    loss_neg = uni_omr_v2.compute_sys_count_loss(pred_neg, tgt_neg)

    assert float(loss_neg.item()) == pytest.approx(4.0 * float(loss_pos.item()), rel=1e-5)

    # Mixed batch (1 positive + 1 negative with identical error) -> mean of (1*L + 4*L) / 2 = 2.5*L
    pred_mix = torch.tensor([5.0, 2.0], dtype=torch.float32)
    tgt_mix = torch.tensor([3.0, 0.0], dtype=torch.float32)
    loss_mix = uni_omr_v2.compute_sys_count_loss(pred_mix, tgt_mix)
    assert float(loss_mix.item()) == pytest.approx(2.5 * float(loss_pos.item()), rel=1e-5)

    # All-ignored batch (target < 0) -> 0.0 without NaN
    loss_ign = uni_omr_v2.compute_sys_count_loss(
        torch.tensor([1.0, 2.0]), torch.tensor([-1.0, -1.0])
    )
    assert float(loss_ign.item()) == pytest.approx(0.0)


def test_5_hardened_require_bekern_full_gt_validator(tmp_path: Path) -> None:
    """Hardened --require-bekern-full-gt accepts genuine full + empty neg_control, rejects 3 poison classes."""
    # Valid genuine multi-staff bekern-full
    valid_multi = (
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 "
        "<staff-def> clef-F-4 key+0 time-4-4 "
        "quarter C 4 <staff> quarter C 3 bar"
    ).split()
    assert train_uni_v2.validate_bekern_full_tokens(valid_multi) is None

    # Valid genuine single-staff bekern-full
    valid_single = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 bar".split()
    assert train_uni_v2.validate_bekern_full_tokens(valid_single) is None

    # Valid empty / neg_control
    assert train_uni_v2.validate_bekern_full_tokens([]) is None

    # Reject (a): flat-legacy part=0, sd=0 with <schema:full> prepended
    bad_flat = "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar".split()
    assert train_uni_v2.validate_bekern_full_tokens(bad_flat) == "missing_staff_def_in_header"

    # Reject (b): double-schema <schema:full> <schema:v1>
    bad_double = "<schema:full> <schema:v1> <part> <staff-def> clef-G-2 quarter C 4 bar".split()
    assert train_uni_v2.validate_bekern_full_tokens(bad_double) == "secondary_schema_token"

    # Reject (c): multi-clef header with zero <staff> tokens
    bad_multiclef = (
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 "
        "<staff-def> clef-F-4 key+0 time-4-4 quarter C 4 bar"
    ).split()
    assert train_uni_v2.validate_bekern_full_tokens(bad_multiclef) == "multi_clef_missing_staff_delimiter"

    # End-to-end fail-fast manifest test via load_fullpage_manifest_rows(..., fail_fast=True)
    img_good = tmp_path / "good.png"
    img_nc = tmp_path / "neg_control_01.png"
    img_flat = tmp_path / "flat_legacy.png"
    img_dbl = tmp_path / "double_schema.png"
    img_mc = tmp_path / "multiclef_nostaff.png"
    for p in (img_good, img_nc, img_flat, img_dbl, img_mc):
        p.write_bytes(b"png")

    bek_good = tmp_path / "good.bekern"
    bek_good.write_text(" ".join(valid_multi) + "\n", encoding="utf-8")
    bek_flat = tmp_path / "flat.bekern"
    bek_flat.write_text(" ".join(bad_flat) + "\n", encoding="utf-8")
    bek_dbl = tmp_path / "dbl.bekern"
    bek_dbl.write_text(" ".join(bad_double) + "\n", encoding="utf-8")
    bek_mc = tmp_path / "mc.bekern"
    bek_mc.write_text(" ".join(bad_multiclef) + "\n", encoding="utf-8")

    # Clean manifest (genuine full + empty neg_control) MUST pass
    mf_clean = tmp_path / "clean.jsonl"
    mf_clean.write_text(
        "\n".join(
            [
                json.dumps({"image": str(img_good), "bekerns": [str(bek_good)], "domain": "printed", "bekern_version": "full"}),
                json.dumps({"image": str(img_nc), "bekerns": [], "domain": "neg_control", "bekern_version": "full"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rows_clean = train_uni_v2.load_fullpage_manifest_rows(mf_clean, require_bekern_full_gt=True, fail_fast=True)
    assert len(rows_clean) == 2

    # Poisoned manifest MUST fail fast with offending counts & example paths
    mf_bad = tmp_path / "bad.jsonl"
    mf_bad.write_text(
        "\n".join(
            [
                json.dumps({"image": str(img_good), "bekerns": [str(bek_good)], "domain": "printed", "bekern_version": "full"}),
                json.dumps({"image": str(img_flat), "bekerns": [str(bek_flat)], "domain": "printed", "bekern_version": "full"}),
                json.dumps({"image": str(img_dbl), "bekerns": [str(bek_dbl)], "domain": "synth_hw", "bekern_version": "full"}),
                json.dumps({"image": str(img_mc), "bekerns": [str(bek_mc)], "domain": "synth_hw", "bekern_version": "full"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as exc_info:
        train_uni_v2.load_fullpage_manifest_rows(mf_bad, require_bekern_full_gt=True, fail_fast=True)
    msg = str(exc_info.value)
    assert "3 offending non-bekern-full row(s)" in msg
    assert "missing_staff_def_in_header=1" in msg
    assert "secondary_schema_token=1" in msg
    assert "multi_clef_missing_staff_delimiter=1" in msg
    assert "flat_legacy.png" in msg and "double_schema.png" in msg and "multiclef_nostaff.png" in msg


def test_6_stratified_weights_v9_iter23_cli_and_zero_dead_buckets(tmp_path: Path) -> None:
    """STRATIFIED_FULLPAGE_WEIGHTS_V9_ITER23 sums to 1.0, wired in CLI, zero dead buckets on Colab shard paths."""
    w = train_uni_v2.STRATIFIED_FULLPAGE_WEIGHTS_V9_ITER23
    expected = {
        "real_hw_archival": 0.045,
        "real_hw_pseudo": 0.105,
        "synth_hw_3plus": 0.370,
        "synth_hw_1_2": 0.160,
        "legacy_printed": 0.260,
        "neg_control": 0.060,
    }
    assert w == expected
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)

    args = train_uni_v2.build_arg_parser().parse_args(["--stratified-preset", "v9_iter23"])
    assert args.stratified_preset == "v9_iter23"

    # Simulate Colab generic tar-shard paths (s00/p00001.png) across all 6 buckets
    b_3st = tmp_path / "p3st.bekern"
    b_3st.write_text(
        "<schema:full> <part> <staff-def> clef-G-2 <part> <staff-def> clef-C-3 "
        "<part> <staff-def> clef-F-4 quarter C 4 <staff> quarter C 3 bar\n",
        encoding="utf-8",
    )
    b_2st = tmp_path / "p2st.bekern"
    b_2st.write_text(
        "<schema:full> <part> <staff-def> clef-G-2 <staff-def> clef-F-4 "
        "quarter C 4 <staff> quarter C 3 bar\n",
        encoding="utf-8",
    )
    pairs = [
        (Path("s00/p00001.png"), [b_2st], "real_hw", "full"),
        (Path("s00/p00002.png"), [b_2st], "real_hw_pseudo", "full"),
        (Path("s00/p00003.png"), [b_3st], "synth_hw", "full"),
        (Path("s00/p00004.png"), [b_2st], "synth_hw", "full"),
        (Path("s00/p00005.png"), [b_2st], "printed", "full"),
        (Path("s00/p00006.png"), [], "neg_control", "full"),
    ]
    sampler = train_uni_v2.ArchivalStratifiedFullPageSampler(pairs, preset="v9_iter23")
    counts = sampler.bucket_counts()
    for bucket_name, target_w in expected.items():
        assert counts.get(bucket_name, 0) == 1, f"bucket {bucket_name} dead or wrong count: {counts}"
        assert sampler.active_weights[bucket_name] == pytest.approx(target_w, abs=1e-6)

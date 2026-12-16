"""CPU-only unit tests for Iter 19 bekern-full (746-vocab + Layer 3) plumbing.

Covers:
  (a) 265 -> 746 zero-shock warm-start transfer parity (exact 0.0 bit-match on old 265 logits & MTP heads).
  (b) Stage-1 frozen slice guard (bit-exact [:265] invariance under AdamW weight decay) & Stage-2 unfreeze.
  (c) HARD P0 Layer-3 Non-Poisoning Invariant: legacy v2/v1/strip batches produce EXACT 0.0 gradient
      on all Layer-3 LM-head/MTP-head logits, text_mode_gate, lm_head_text, and tok_emb_text.
  (d) grammar.py + BekernFullGrammarState 746-vocab FSA + n=2..4 bar per-staff loop breaker
      across <sys> and Layer-3 text spans (lyrics/harmony/tempo/dir) + trim_truncated_tokens.
  (e) eval_uni_suite31.py & eval_uni_northstar_infer.py vocab auto-detection, constrained/MTP decode,
      and MusicXML export emitting <lyric>, <words>, <harmony> via assembly-serialize --lenient.
  (f) recipe_iter19() stage1/stage2 dry-parse on colab_a100, colab_h100, colab_l4, and local.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pytest  # noqa: E402
import torch  # noqa: E402

import bekern_full  # noqa: E402
import dual_verifier as dv  # noqa: E402
import eval_uni_northstar_infer as ns_infer  # noqa: E402
import eval_uni_suite31 as E  # noqa: E402
import iter_recipe as rec  # noqa: E402
import train_uni_v2 as t  # noqa: E402
import uni_omr_v2 as v2  # noqa: E402


def _tiny_iter18_kwargs() -> dict:
    return dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=2,
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        axial_ffn_mult=2.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=32,
        max_mem_tokens=256,
        mtp_k=4,
        aniso_patch_merger=True,
        use_yoco_cla=True,
        yoco_cross_banks=(0, 1),
        yoco_cross_kv_heads=4,
        yoco_self_kv_heads=2,
        use_resformer_v_res=True,
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        mode_gate_layers=1,
        mode_gate_rank=8,
        use_chained_mtp=True,
        use_quantvla_head_temp=True,
        use_bd3_repair_head=True,
        bd3_d_rep=32,
        bd3_n_heads=2,
        bd3_d_ff=64,
        bd3_n_layers=1,
        dropout=0.0,
        tok_dropout=0.0,
        mixstyle_prob=0.0,
    )


def _make_tiny_746_cfg(**extra) -> v2.UniOMRv2Config:
    kw = _tiny_iter18_kwargs()
    kw.update(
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
    kw.update(extra)
    return v2.UniOMRv2Config(**kw)


# ---------------------------------------------------------------------------
# (a) 265 -> 746 warm-start transfer parity
# ---------------------------------------------------------------------------

def test_warm_start_265_to_746_exact_music_logit_parity(tmp_path: Path):
    torch.manual_seed(19)
    cfg265 = v2.UniOMRv2Config(**_tiny_iter18_kwargs(), vocab_size=265, bekern_full=False)
    m265 = v2.UniOMRv2Net(cfg265).eval()

    ckpt_path = tmp_path / "iter18_s2_v265.pt"
    torch.save({"arch": "uni_omr_v2", "step": 16000, "cfg": {"vocab_size": 265}, "model": m265.state_dict()}, ckpt_path)

    m746 = v2.UniOMRv2Net(_make_tiny_746_cfg()).eval()
    info = t.load_v2_checkpoint(m746, ckpt_path, encoder_only=False)
    assert info["old_vocab_size"] == 265
    assert info["new_vocab_size"] == bekern_full.FULL_VOCAB_SIZE == 760
    assert "tok_emb.weight" in info["vocab_expanded"]
    assert "lm_head.weight" in info["vocab_expanded"]
    assert info["shape_skipped"] == []

    img = torch.randn(1, 3, 64, 64)
    toks = torch.tensor([[bekern_full.BOS_ID, 5, 12, 34, 88, bekern_full.SYS_ID, 15]], dtype=torch.long)
    with torch.no_grad():
        mem265, _, r265 = m265.encode_image(img)
        l265, mtp265, _ = m265.decode_tokens(toks, memory=mem265, return_mtp=True, coord_feat=r265.get("coord_feat"))
        mem746, _, r746 = m746.encode_image(img)
        l746, mtp746, _ = m746.decode_tokens(toks, memory=mem746, return_mtp=True, coord_feat=r746.get("coord_feat"))

    assert (l265 - l746[:, :, :265]).abs().max().item() == 0.0
    assert len(mtp265) == len(mtp746) == 3
    for a, b in zip(mtp265, mtp746):
        assert (a - b[:, :, :265]).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# (b) Stage-1 frozen slice guard & Stage-2 unfreeze
# ---------------------------------------------------------------------------

def test_bekern_full_stage1_frozen_slices_and_stage2_unfreeze():
    torch.manual_seed(7)
    model = v2.UniOMRv2Net(_make_tiny_746_cfg()).train()

    st1 = v2.set_bekern_full_stage(model, 1)
    assert st1["stage"] == 1
    assert st1["frozen_params"] > 0
    assert st1["trainable_params"] > 0
    assert st1["n_hooks"] >= 2

    # Backbone & decoder blocks must be frozen; new vocab / text_mode_gate / text head trainable.
    for name, p in model.named_parameters():
        if name.startswith("backbone.") or name.startswith("encoder.global_layers."):
            assert not p.requires_grad, f"{name} should be frozen in stage 1"
        if name.startswith(("text_mode_gate.", "lm_head_text.", "tok_emb_text.")):
            assert p.requires_grad, f"{name} should be trainable in stage 1"

    tok_old_snap = model.tok_emb.weight[:265].detach().clone()
    lm_old_snap = model.lm_head.weight[:265].detach().clone()
    tok_new_snap = model.tok_emb.weight[265:].detach().clone()
    lm_new_snap = model.lm_head.weight[265:].detach().clone()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    img = torch.randn(1, 3, 64, 64)
    # Include a <schema:full> sequence with a Layer-3 open/close span so new slices get gradients.
    seq_ids = [
        bekern_full.BOS_ID,
        bekern_full.FULL_TOKEN_TO_ID["<schema:full>"],
        bekern_full.FULL_TOKEN_TO_ID["clef-G-2"],
        bekern_full.FULL_TOKEN_TO_ID["quarter"],
        bekern_full.FULL_TOKEN_TO_ID["C"],
        bekern_full.FULL_TOKEN_TO_ID["4"],
        bekern_full.FULL_TOKEN_TO_ID["bar"],
        bekern_full.FULL_TOKEN_TO_ID["<harm>"],
        bekern_full.FULL_TOKEN_TO_ID["</text_span>"],
        bekern_full.EOS_ID,
    ]
    seq = torch.tensor([seq_ids], dtype=torch.long)
    out = model(img, seq[:, :-1], return_mtp=True, return_aux=True, targets=seq[:, 1:])
    losses = model.compute_loss(
        out,
        seq[:, 1:],
        layer_masks=torch.tensor([bekern_full.SCHEMA_LAYER_BITS["full"]], dtype=torch.long),
        label_smoothing=0.05,
        bd3_repair_weight=0.25,
    )
    opt.zero_grad()
    losses["loss"].backward()
    assert model.tok_emb.weight.grad[:265].abs().max().item() == 0.0
    assert model.lm_head.weight.grad[:265].abs().max().item() == 0.0
    assert model.lm_head.weight.grad[265:].abs().max().item() > 0.0
    assert model.text_mode_gate.weight.grad.abs().max().item() > 0.0

    opt.step()
    restored = v2.restore_bekern_full_stage1_frozen_slices(model)
    assert restored >= 2
    # Legacy [:265] slices must be bit-exact invariant even under AdamW weight decay.
    assert (model.tok_emb.weight[:265] - tok_old_snap).abs().max().item() == 0.0
    assert (model.lm_head.weight[:265] - lm_old_snap).abs().max().item() == 0.0
    # New [265:] slices must have updated.
    assert (model.lm_head.weight[265:] - lm_new_snap).abs().max().item() > 0.0
    assert (model.tok_emb.weight[265:] - tok_new_snap).abs().max().item() > 0.0

    # Stage 2: full unfreeze, all hooks cleared.
    st2 = v2.set_bekern_full_stage(model, 2)
    assert st2["stage"] == 2
    assert st2["frozen_params"] == 0
    assert st2["n_hooks"] == 0
    assert all(p.requires_grad for p in model.parameters())


# ---------------------------------------------------------------------------
# (c) HARD P0 Layer-3 Non-Poisoning Invariant
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pass_explicit_mask", [True, False])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.05])
def test_legacy_v2_rows_produce_zero_layer3_suppression_grad(
    pass_explicit_mask: bool,
    label_smoothing: float,
):
    """Legacy v2/v1/strip batches MUST produce EXACT 0.0 gradient on all Layer-3 params/logits."""
    torch.manual_seed(42)
    model = v2.UniOMRv2Net(_make_tiny_746_cfg()).train()
    img = torch.randn(2, 3, 64, 64)
    # Pure legacy v2 tokens (0..264) — simulating iter16b / EXP-D2..D5 / real_hw / hw_strips.
    seq_ids = [
        bekern_full.BOS_ID,
        bekern_full.FULL_TOKEN_TO_ID["clef-G-2"],
        bekern_full.FULL_TOKEN_TO_ID["key+0"],
        bekern_full.FULL_TOKEN_TO_ID["time-4-4"],
        bekern_full.FULL_TOKEN_TO_ID["quarter"],
        bekern_full.FULL_TOKEN_TO_ID["C"],
        bekern_full.FULL_TOKEN_TO_ID["4"],
        bekern_full.FULL_TOKEN_TO_ID["bar"],
        bekern_full.EOS_ID,
    ]
    seq = torch.tensor([seq_ids, seq_ids], dtype=torch.long)

    out = model(img, seq[:, :-1], return_mtp=True, return_aux=True, targets=seq[:, 1:])
    # Retain gradients on main & MTP logits to verify per-logit Layer-3 gradient directly.
    out["logits"].retain_grad()
    for ml in out["mtp_logits"]:
        ml.retain_grad()

    lm_arg = (
        torch.tensor(
            [bekern_full.SCHEMA_LAYER_BITS["v2a"], bekern_full.SCHEMA_LAYER_BITS["v1"]],
            dtype=torch.long,
        )
        if pass_explicit_mask
        else None
    )
    losses = model.compute_loss(
        out,
        seq[:, 1:],
        layer_masks=lm_arg,
        label_smoothing=label_smoothing,
        mtp_loss_weight=0.30,
        bd3_repair_weight=0.25,
        bd3_n_views=1,
    )
    model.zero_grad(set_to_none=True)
    losses["loss"].backward()

    l3_start = bekern_full.MUSIC_VOCAB_END  # 471 (Layer 3 tokens: TOKEN_LAYER_ID == 3, 471..746)
    assert l3_start == 471
    l3_ids = [i for i, lid in enumerate(bekern_full.TOKEN_LAYER_ID) if lid == 3]
    assert l3_ids and l3_ids[0] == l3_start
    # 1. Exact 0.0 gradient on all Layer-3 LM-head rows & main logits.
    assert out["logits"].grad[:, :, l3_ids].abs().max().item() == 0.0
    assert model.lm_head.weight.grad[l3_ids].abs().max().item() == 0.0
    # 2. Exact 0.0 gradient on all Layer-3 MTP-head logits.
    for idx, ml in enumerate(out["mtp_logits"]):
        assert ml.grad[:, :, l3_ids].abs().max().item() == 0.0, f"MTP head {idx} leaked L3 grad!"
    # 3. Exact 0.0 gradient on text_mode_gate (weight & bias).
    assert model.text_mode_gate is not None
    if model.text_mode_gate.weight.grad is not None:
        assert model.text_mode_gate.weight.grad.abs().max().item() == 0.0
    if model.text_mode_gate.bias.grad is not None:
        assert model.text_mode_gate.bias.grad.abs().max().item() == 0.0
    # 4. Exact 0.0 gradient on Layer-3 UTF-8 text head & text embeddings.
    if model.lm_head_text is not None and model.lm_head_text.weight.grad is not None:
        assert model.lm_head_text.weight.grad.abs().max().item() == 0.0
    if model.tok_emb_text is not None and model.tok_emb_text.weight.grad is not None:
        assert model.tok_emb_text.weight.grad.abs().max().item() == 0.0
    # 5. Sanity: active Layer-1 music rows DO receive non-zero gradient!
    assert model.lm_head.weight.grad[:261].abs().max().item() > 0.0


@pytest.mark.parametrize("label_smoothing", [0.0, 0.05])
def test_layer_mask_14_hwsim_rows_produce_zero_layer3_grad(label_smoothing: float):
    """hwsim bekern-full rows (layer_mask=14 = 0b1110: L0+L1+L2 active, L3 masked) MUST have EXACT 0.0 L3 grad."""
    torch.manual_seed(1914)
    model = v2.UniOMRv2Net(_make_tiny_746_cfg()).train()
    img = torch.randn(1, 3, 64, 64)
    # bekern-full sequence with L0 (<part>), L1 (tup-open/close), L2 (marcato), and NO Layer-3 text spans.
    seq_ids = [
        bekern_full.BOS_ID,
        bekern_full.FULL_TOKEN_TO_ID["<schema:full>"],
        bekern_full.FULL_TOKEN_TO_ID["<part>"],
        bekern_full.FULL_TOKEN_TO_ID["clef-G-2"],
        bekern_full.FULL_TOKEN_TO_ID["key+0"],
        bekern_full.FULL_TOKEN_TO_ID["time-4-4"],
        bekern_full.FULL_TOKEN_TO_ID["marcato"],
        bekern_full.FULL_TOKEN_TO_ID["quarter"],
        bekern_full.FULL_TOKEN_TO_ID["C"],
        bekern_full.FULL_TOKEN_TO_ID["4"],
        bekern_full.FULL_TOKEN_TO_ID["bar"],
        bekern_full.EOS_ID,
    ]
    seq = torch.tensor([seq_ids], dtype=torch.long)
    out = model(img, seq[:, :-1], return_mtp=True, return_aux=True, targets=seq[:, 1:])
    out["logits"].retain_grad()
    for ml in out["mtp_logits"]:
        ml.retain_grad()

    losses = model.compute_loss(
        out,
        seq[:, 1:],
        layer_masks=torch.tensor([14], dtype=torch.long),  # 0b1110 = L0|L1|L2, L3 OFF
        label_smoothing=label_smoothing,
        mtp_loss_weight=0.30,
        bd3_repair_weight=0.25,
        bd3_n_views=1,
    )
    model.zero_grad(set_to_none=True)
    losses["loss"].backward()

    l3_start = bekern_full.MUSIC_VOCAB_END  # 471
    # 471..746 are Layer 3; 747..748 are LAYER_PROMPT_ONLY (-2); 749 (PARTIAL_BAR_ID) is Layer 0 (active under mask=14)
    l3_and_prompt_end = bekern_full.PARTIAL_BAR_ID  # 749
    assert l3_and_prompt_end == 749
    assert bekern_full.token_layer_of(bekern_full.PARTIAL_BAR_ID) == 0
    assert bekern_full.token_layer_of(bekern_full.PREV_STATE_OPEN_ID) == bekern_full.LAYER_PROMPT_ONLY
    assert bekern_full.token_layer_of(bekern_full.PREV_STATE_CLOSE_ID) == bekern_full.LAYER_PROMPT_ONLY
    assert out["logits"].grad[:, :, l3_start:l3_and_prompt_end].abs().max().item() == 0.0
    assert model.lm_head.weight.grad[l3_start:l3_and_prompt_end].abs().max().item() == 0.0
    for idx, ml in enumerate(out["mtp_logits"]):
        assert ml.grad[:, :, l3_start:l3_and_prompt_end].abs().max().item() == 0.0, (
            f"MTP head {idx} leaked L3/prompt-only grad on layer_mask=14!"
        )
    if model.text_mode_gate is not None:
        if model.text_mode_gate.weight.grad is not None:
            assert model.text_mode_gate.weight.grad.abs().max().item() == 0.0
        if model.text_mode_gate.bias.grad is not None:
            assert model.text_mode_gate.bias.grad.abs().max().item() == 0.0
    if model.lm_head_text is not None and model.lm_head_text.weight.grad is not None:
        assert model.lm_head_text.weight.grad.abs().max().item() == 0.0
    if model.tok_emb_text is not None and model.tok_emb_text.weight.grad is not None:
        assert model.tok_emb_text.weight.grad.abs().max().item() == 0.0
    # Active L0/L1/L2 tokens (265..470) MUST receive non-zero gradient!
    assert model.lm_head.weight.grad[265:l3_start].abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# (d) grammar.py + BekernFullGrammarState 746-vocab FSA + n=2..4 bar loop breaker
# ---------------------------------------------------------------------------

def test_bekern_full_grammar_fsa_text_spans_and_multibar_loop_breaker():
    st = E._make_grammar_state(bekern_full.FULL_VOCAB_SIZE, strict=False)
    assert isinstance(st, bekern_full.BekernFullGrammarState)

    # 1. Walk a bekern-full sequence with <schema:full>, lyrics, harmony, tempo, and <sys>.
    seq = [
        "<schema:full>",
        "clef-G-2", "key+0", "time-4-4",
        "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
        "<sys_lyr>", "v=1", "@0", "lyr-beg", "@1", "lyr-end", "</text_span>",
        "<harm>", "@0", "</text_span>",
        "<tempo>", "@0", "</text_span>",
    ]
    for tok in seq:
        allowed = E._allowed_ids_for_state(st, bekern_full.FULL_VOCAB_SIZE)
        tid = bekern_full.FULL_TOKEN_TO_ID[tok]
        assert tid in allowed, f"token {tok!r} (id={tid}) wrongly blocked by 746-vocab FSA"
        st = E._advance_grammar_state(st, tid, strict=False, vocab_size=bekern_full.FULL_VOCAB_SIZE)
        assert not st.broken

    # Inside a text span, <eos> and <sys> must be blocked; after </text_span>, both are legal.
    st_open = st.copy()
    st_open = E._advance_grammar_state(
        st_open, bekern_full.FULL_TOKEN_TO_ID["<dir>"], strict=False, vocab_size=bekern_full.FULL_VOCAB_SIZE
    )
    allowed_in_span = E._allowed_ids_for_state(st_open, bekern_full.FULL_VOCAB_SIZE)
    assert bekern_full.EOS_ID not in allowed_in_span
    assert bekern_full.SYS_ID not in allowed_in_span
    assert bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID in allowed_in_span

    # 2. Verify n=2 bar per-staff loop breaker across <sys> + Layer-3 text spans!
    st2 = E._make_grammar_state(bekern_full.FULL_VOCAB_SIZE, strict=False)
    bar_a = ["quarter", "C", "4", "quarter", "D", "4", "bar"]
    bar_b = ["quarter", "E", "4", "quarter", "F", "4", "bar"]
    prefix = (
        ["<schema:full>", "clef-G-2", "key+0", "time-4-4"]
        + bar_a + bar_b
        + ["<harm>", "@0", "</text_span>", "<sys>", "clef-G-2", "key+0", "time-4-4"]
        + bar_a + bar_b
        + ["quarter", "C"]  # 3rd repeat of pat[0] = bar_a -> next token '4' must be forbidden!
    )
    for tok in prefix:
        tid = bekern_full.FULL_TOKEN_TO_ID[tok]
        st2 = E._advance_grammar_state(st2, tid, strict=False, vocab_size=bekern_full.FULL_VOCAB_SIZE)
        assert not st2.broken
    assert st2.cycle_forbidden() == "4"
    allowed_after_loop = E._allowed_ids_for_state(st2, bekern_full.FULL_VOCAB_SIZE)
    assert bekern_full.FULL_TOKEN_TO_ID["4"] not in allowed_after_loop

    # 3. Verify trim_truncated_tokens preserves <schema:full> + complete bars + text spans.
    trunc = seq + ["quarter", "G"]  # incomplete trailing note
    trimmed = E.trim_truncated_tokens(trunc, vocab_size=bekern_full.FULL_VOCAB_SIZE)
    assert trimmed == seq


# ---------------------------------------------------------------------------
# (e) eval_uni_suite31 & eval_uni_northstar_infer auto-detection & MusicXML
# ---------------------------------------------------------------------------

def test_eval_auto_detects_746_vocab_and_exports_layer3_musicxml(tmp_path: Path):
    torch.manual_seed(11)
    cfg = _make_tiny_746_cfg()
    model = v2.UniOMRv2Net(cfg).eval()

    # Save checkpoint WITHOUT explicit bekern_full flag in cfg to prove auto-detection from vocab_size/tok_emb.
    ckpt_path = tmp_path / "tiny_746.pt"
    raw_cfg = {k: getattr(cfg, k) for k in ("d_model", "n_heads", "n_kv_heads", "n_axial_layers",
                                            "n_global_layers", "n_dec_layers", "ffn_mult", "dec_ffn_mult",
                                            "axial_ffn_mult", "backbone_channels", "backbone_blocks",
                                            "backbone_expand", "router_hidden", "max_mem_tokens", "mtp_k",
                                            "aniso_patch_merger", "use_yoco_cla", "yoco_cross_banks",
                                            "yoco_cross_kv_heads", "yoco_self_kv_heads", "use_resformer_v_res",
                                            "use_diff_cross_attn", "use_coordkey_ca", "mode_gate_layers",
                                            "mode_gate_rank", "use_chained_mtp", "use_quantvla_head_temp",
                                            "use_bd3_repair_head", "bd3_d_rep", "bd3_n_heads", "bd3_d_ff",
                                            "bd3_n_layers", "vocab_size")}
    torch.save({"arch": "uni_omr_v2", "step": 2000, "cfg": raw_cfg, "model": model.state_dict()}, ckpt_path)

    loaded_model, loaded_cfg, meta = E.load_uni_checkpoint(ckpt_path, torch.device("cpu"))
    assert meta["arch"] == "uni_omr_v2"
    assert loaded_cfg.bekern_full is True
    assert int(loaded_cfg.vocab_size) == bekern_full.FULL_VOCAB_SIZE == 760
    pad_id, bos_id, eos_id, sys_id, tok_to_id, _ = E._vocab_spec(int(loaded_cfg.vocab_size))
    assert (pad_id, bos_id, eos_id, sys_id) == (261, 262, 263, 264)
    assert "<schema:full>" in tok_to_id and "<sys_lyr>" in tok_to_id

    # Smoke-run generate_constrained + generate_mtp_spec on CPU with 746-vocab FSA.
    img = torch.randn(1, 3, 64, 64)
    seq_c, _ = E.generate_constrained(loaded_model, img, max_len=12, strict=False, return_info=True)
    seq_m, st_m = E.generate_mtp_spec(loaded_model, img, max_len=12, use_grammar=True, return_stats=True)
    assert seq_c.shape[0] == 1 and seq_m.shape[0] == 1
    assert isinstance(st_m, dict)

    # Verify MusicXML export via eval_uni_northstar_infer.export_page_musicxml emits Layer-3 XML tags!
    rust_bin = dv.find_assembly_serialize_bin()
    if rust_bin is not None and rust_bin.exists():
        hyp_toks = (
            "<schema:full> clef-G-2 key-0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
            "<sys_lyr> v=1 @0 Hel lyr-beg @1 lo lyr-end </text_span> "
            "<harm> @0 Cmaj7 </text_span> "
            "<tempo> @0 Allegro </text_span> "
            "<dir> @0 espressivo </text_span>"
        ).split()
        out_xml = tmp_path / "ns_page.musicxml"
        tag = ns_infer.export_page_musicxml(hyp_toks, out_xml, rust_avail=True)
        assert tag == "ok-rust"
        xml_text = out_xml.read_text(encoding="utf-8")
        assert "<lyric" in xml_text
        assert "<harmony" in xml_text
        assert "<words" in xml_text
        assert "Allegro" in xml_text and "espressivo" in xml_text


# ---------------------------------------------------------------------------
# (f) recipe_iter19() dry-parse on colab_a100 / colab_h100 / colab_l4 / local
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("platform", ["colab_a100", "colab_h100", "colab_l4", "local"])
@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_recipe_iter19_dry_parse_all_platforms(platform: str, stage: str):
    r = rec.get_recipe("iter19")
    assert r.tag == "iter19"
    cmd, _ = rec.build_train_cmd(
        recipe=r,
        stage=stage,
        platform=platform,
        python_exe="python",
        train_script="tmp-train/mvd/train_uni_v2.py",
        out_dir="OUT_ITER19",
        inputs={
            "--fullpage-manifest": "D:/tmp/uni_fullpage_iter19.jsonl",
            "--hw-strip-dirs": "D:/tmp/real-hw-strips-iter7",
        },
        init_from="D:/tmp/iter18_s2/step_016000_ema.pt",
    )
    ns = t.build_arg_parser().parse_args(cmd[3:])
    assert ns.bekern_full is True
    assert ns.bekern_full_stage == (1 if stage == "stage1" else 2)
    assert ns.aniso_patch_merger is True
    assert ns.max_mem_tokens == 6144
    assert ns.use_sys_y_aux is True
    assert ns.sys_y_loss_weight == pytest.approx(0.25)
    assert ns.stratified_preset == "v7_hw85_full"
    assert ns.steps == (2000 if stage == "stage1" else 16000)
    # EXP-HW-01 proven winning settings: no-KD, tok-dropout 0.12, struct-loss 3.0, 4096 style pool.
    assert ns.tok_dropout == pytest.approx(0.12)
    assert ns.teacher_ckpt is None
    assert not any(a.startswith("--kd-") or a.startswith("--teacher-") for a in cmd)
    assert ns.struct_token_loss_weight == pytest.approx(3.0)
    assert ns.rism_fda_prob == pytest.approx(0.35)
    assert ns.rism_adain_prob == pytest.approx(0.30)
    assert ns.rism_style_max_cached == 4096
    assert ns.max_seq_len == 4096
    assert ns.use_sys_count_aux is True
    assert ns.canonicalize_strips is True
    assert ns.cass_start_frac == pytest.approx(0.05)
    # Raw recipe flags must not carry stale KD defaults.
    st_flags = r.stage(stage).flags
    assert st_flags["--tok-dropout"] == pytest.approx(0.12)
    assert st_flags["--kd-prob"] == 0.0
    assert st_flags["--kd-hw-scale"] == 0.0
    assert "--teacher-max-dim" not in st_flags
    # Build real UniOMRv2Config from parsed CLI args and verify 746-vocab + aniso1x2.
    cfg = t._build_cfg_from_args(ns)
    assert cfg.bekern_full is True
    assert cfg.vocab_size == bekern_full.FULL_VOCAB_SIZE == 760
    assert cfg.aniso_patch_merger is True
    assert cfg.max_mem_tokens == 6144
    assert cfg.use_sys_y_aux is True
    assert cfg.tok_dropout == pytest.approx(0.12)


# ---------------------------------------------------------------------------
# (g) Multi-system <schema:*> dedup in FullPageDataset & relative manifest paths
# ---------------------------------------------------------------------------

def test_fullpage_dataset_multisystem_strips_duplicate_schema_tokens(tmp_path: Path):
    """Per-system s00..s02 files each starting with <schema:full> must join with ONE <schema:full> at pos 0."""
    from PIL import Image
    import uni_omr

    img_path = tmp_path / "page_00.png"
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(img_path)

    s00 = tmp_path / "page_00_s00.txt"
    s01 = tmp_path / "page_00_s01.txt"
    s02 = tmp_path / "page_00_s02.txt"
    s00.write_text(
        "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        "<harm> @0 Cmaj7 </text_span>\n",
        encoding="utf-8",
    )
    s01.write_text(
        "<schema:full> clef-G-2 key+0 time-4-4 quarter G 4 quarter A 4 quarter B 4 quarter C 5 bar\n",
        encoding="utf-8",
    )
    s02.write_text(
        "<schema:full> clef-G-2 key+0 time-4-4 half C 5 half G 4 bar "
        "<tempo> @0 Allegro </text_span>\n",
        encoding="utf-8",
    )

    ds = uni_omr.UniFullPageDataset(
        pairs=[(img_path, [s00, s01, s02], "printed", "full")],
        fullpage_max_dim=64,
        max_seq_len=512,
        augment=False,
        bekern_full=True,
    )
    item = ds[0]
    assert item["layer_mask"] == bekern_full.SCHEMA_LAYER_BITS["full"]

    seq_ids = item["seq"].tolist()
    assert seq_ids[0] == bekern_full.BOS_ID
    assert seq_ids[-1] == bekern_full.EOS_ID
    body_ids = seq_ids[1:-1]
    body_toks = [bekern_full.FULL_ID_TO_TOKEN[tid] for tid in body_ids]

    assert body_toks[0] == "<schema:full>"
    schema_occurrences = [tok for tok in body_toks if tok.startswith("<schema:")]
    assert schema_occurrences == ["<schema:full>"], f"Duplicate schema tokens leaked: {schema_occurrences}"
    assert body_toks.count("<sys>") == 2

    # Must pass BekernFullGrammarState(strict=False) with 0 errors.
    st = bekern_full.BekernFullGrammarState(strict=False)
    for tid in body_ids:
        allowed = E._allowed_ids_for_state(st, bekern_full.FULL_VOCAB_SIZE)
        assert tid in allowed, (
            f"Token {bekern_full.FULL_ID_TO_TOKEN[tid]!r} (id={tid}) rejected by BekernFullGrammarState"
        )
        st = E._advance_grammar_state(st, tid, strict=False, vocab_size=bekern_full.FULL_VOCAB_SIZE)
        assert not st.broken

    # Backward compatibility: legacy v2a (no prefix), v1 (no prefix), and <schema:v2> alias.
    v2_s00 = tmp_path / "v2_s00.txt"
    v2_s01 = tmp_path / "v2_s01.txt"
    v2_s00.write_text("<schema:v2> clef-G-2 quarter C 4 bar\n", encoding="utf-8")
    v2_s01.write_text("<schema:v2> clef-G-2 quarter D 4 bar\n", encoding="utf-8")
    v1_s00 = tmp_path / "v1_s00.txt"
    v1_s00.write_text("clef-G-2 quarter E 4 bar\n", encoding="utf-8")
    ds_compat = uni_omr.UniFullPageDataset(
        pairs=[
            (img_path, [v2_s00, v2_s01], "printed", "v2a"),
            (img_path, [v1_s00], "real_hw", "v1"),
        ],
        fullpage_max_dim=64,
        max_seq_len=512,
        augment=False,
        bekern_full=True,
    )
    item_v2 = ds_compat[0]
    toks_v2 = [bekern_full.FULL_ID_TO_TOKEN[tid] for tid in item_v2["seq"].tolist()[1:-1]]
    assert toks_v2[0] == "<schema:v2a>"
    assert [tok for tok in toks_v2 if tok.startswith("<schema:")] == ["<schema:v2a>"]
    assert item_v2["layer_mask"] == bekern_full.SCHEMA_LAYER_BITS["v2a"]

    item_v1 = ds_compat[1]
    toks_v1 = [bekern_full.FULL_ID_TO_TOKEN[tid] for tid in item_v1["seq"].tolist()[1:-1]]
    assert toks_v1[0] == "<schema:v1>"
    assert item_v1["layer_mask"] == bekern_full.SCHEMA_LAYER_BITS["v1"]


def test_load_fullpage_manifest_rows_resolves_relative_paths_from_any_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Relative image/bekerns paths in manifest JSONL must resolve against manifest_path.parent from any CWD."""
    import json
    from PIL import Image

    bundle = tmp_path / "bundle"
    (bundle / "imgs").mkdir(parents=True)
    (bundle / "beks").mkdir(parents=True)
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()

    img_file = bundle / "imgs" / "p0.png"
    Image.new("RGB", (32, 32), color=(255, 255, 255)).save(img_file)
    b0 = bundle / "beks" / "p0_s00.txt"
    b1 = bundle / "beks" / "p0_s01.txt"
    b0.write_text("<schema:full> clef-G-2 quarter C 4 bar\n", encoding="utf-8")
    b1.write_text("<schema:full> clef-G-2 quarter D 4 bar\n", encoding="utf-8")

    manifest_path = bundle / "manifest.jsonl"
    manifest_rows = [
        {
            "image": "imgs/p0.png",
            "bekerns": ["beks/p0_s00.txt", "beks/p0_s01.txt"],
            "domain": "printed",
            "bekern_version": "full",
            "layer_mask": 15,
        },
        {
            # Missing second bekern file -> must be dropped cleanly.
            "image": "imgs/p0.png",
            "bekerns": ["beks/p0_s00.txt", "beks/missing_s01.txt"],
            "domain": "printed",
            "bekern_version": "full",
        },
        {
            # Absolute paths must still work unchanged.
            "image": str(img_file.resolve()),
            "bekerns": [str(b0.resolve())],
            "domain": "printed",
            "bekern_version": "v2a",
        },
    ]
    manifest_path.write_text(
        "\n".join(json.dumps(r) for r in manifest_rows) + "\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(other_cwd)
    loaded = t.load_fullpage_manifest_rows(manifest_path)
    assert len(loaded) == 2

    img0, beks0, dom0, ver0, mask0 = loaded[0]
    assert img0 == img_file.resolve() and img0.is_file()
    assert beks0 == [b0.resolve(), b1.resolve()]
    assert all(p.is_file() for p in beks0)
    assert (dom0, ver0, mask0) == ("printed", "full", 15)

    img2, beks2, dom2, ver2 = loaded[1]
    assert img2 == img_file.resolve()
    assert beks2 == [b0.resolve()]
    assert (dom2, ver2) == ("printed", "v2a")


# ---------------------------------------------------------------------------
# (h) neg_control empty target under bekern_full=True & v7_hw85_full preset
# ---------------------------------------------------------------------------

def test_neg_control_bekern_full_empty_seq_and_zero_sys_targets(tmp_path: Path):
    """neg_control (bekerns: []) under bekern_full=True must emit [BOS, EOS], text_spans=[], sys_count=0, sys_y=-1."""
    import json
    from PIL import Image
    import uni_omr

    img_file = tmp_path / "neg_control_blank.png"
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(img_file)

    manifest_path = tmp_path / "neg_manifest.jsonl"
    row = {
        "image": img_file.name,
        "bekerns": [],
        "domain": "neg_control",
        "bekern_version": "full",
        "layer_mask": 15,
    }
    manifest_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    loaded = t.load_fullpage_manifest_rows(manifest_path)
    assert len(loaded) == 1
    assert loaded[0] == (img_file.resolve(), [], "neg_control", "full", 15)

    # Direct encoder check on empty string.
    enc_empty = bekern_full.encode_bekern_full_sequence("", add_bos_eos=True)
    assert enc_empty["music_ids"] == [bekern_full.BOS_ID, bekern_full.EOS_ID]
    assert enc_empty["text_spans"] == []

    # End-to-end UniFullPageDataset(bekern_full=True) check.
    ds = uni_omr.UniFullPageDataset(
        pairs=loaded,
        fullpage_max_dim=64,
        max_seq_len=512,
        augment=False,
        bekern_full=True,
    )
    item = ds[0]
    assert item["seq"].tolist() == [bekern_full.BOS_ID, bekern_full.EOS_ID]
    assert item["text_byte_in"].tolist() == []
    assert item["text_byte_tgt"].tolist() == []
    assert item["domain"] == "neg_control"
    assert item["layer_mask"] == 15

    # Verify train_uni_v2 sys_count_target == 0.0 and build_sys_y_targets == -1.0.
    seq = item["seq"].unsqueeze(0)  # (1, 2): [[BOS_ID, EOS_ID]]
    tgt_out = seq[:, 1:]  # (1, 1): [[EOS_ID]]
    has_content = ((tgt_out != bekern_full.PAD_ID) & (tgt_out != bekern_full.EOS_ID)).any(dim=1).to(torch.float32)
    sys_count_target = has_content * ((seq == bekern_full.SYS_ID).sum(dim=1).to(torch.float32) + 1.0)
    assert sys_count_target.item() == 0.0

    sys_y_target = t.build_sys_y_targets(
        tgt_out,
        sys_token_id=bekern_full.SYS_ID,
        pad_token_id=bekern_full.PAD_ID,
        eos_token_id=bekern_full.EOS_ID,
    )
    assert sys_y_target.shape == (1, 1)
    assert sys_y_target.item() == -1.0


def test_v7_hw85_full_preset_weights_and_zero_legacy_printed_stability():
    """v7_hw85_full folds legacy_printed into multi_renderer_printed, activates 6% real_hw_pseudo, and anchors 2% neg_control."""
    w = t.STRATIFIED_FULLPAGE_WEIGHTS_V7_HW85_FULL
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    assert w["legacy_printed"] == pytest.approx(0.0, abs=1e-9)
    assert w["real_hw_archival"] == pytest.approx(0.140, abs=1e-9)
    assert w["real_hw_stitched"] == pytest.approx(0.160, abs=1e-9)
    assert w["real_hw_pseudo"] == pytest.approx(0.060, abs=1e-9)
    assert w["synth_hw"] == pytest.approx(0.475, abs=1e-9)
    assert (w["multi_renderer_printed"] + w["rare_printed"]) == pytest.approx(0.145, abs=1e-9)
    assert w["multi_renderer_printed"] == pytest.approx(0.120, abs=1e-9)
    assert w["rare_printed"] == pytest.approx(0.025, abs=1e-9)
    assert (
        w["real_hw_archival"] + w["real_hw_stitched"] + w["real_hw_pseudo"] + w["synth_hw"]
    ) == pytest.approx(0.835, abs=1e-9)
    assert w["neg_control"] == pytest.approx(0.020, abs=1e-9)

    # With 0 legacy_printed rows, ArchivalStratifiedFullPageSampler must keep exact 14.5% PR / 83.5% HW / 2.0% NC.
    dummy_pairs = [
        ("D:/tmp/real_hw_archival/p0.jpg", [], "real_hw"),
        ("D:/tmp/real_hw_stitched_1s2s/p1.jpg", [], "real_hw"),
        ("D:/tmp/real_hw_pseudo/p2.jpg", [], "real_hw_pseudo"),
        ("D:/tmp/hwsim_v098/p3.jpg", [], "synth_hw"),
        ("D:/tmp/verovio/p4.jpg", [], "verovio"),
        ("D:/tmp/rare/p5.jpg", [], "lilypond"),
        ("D:/tmp/neg_control/p6.jpg", [], "neg_control"),
    ]
    sampler = t.ArchivalStratifiedFullPageSampler(dummy_pairs, preset="v7_hw85_full")
    b_counts = sampler.bucket_counts()
    assert b_counts.get("legacy_printed", 0) == 0
    assert b_counts.get("real_hw_pseudo", 0) == 1

    aw = sampler.active_weights
    assert sum(aw.values()) == pytest.approx(1.0, abs=1e-9)
    pr_w = aw["multi_renderer_printed"] + aw["rare_printed"]
    hw_w = aw["real_hw_archival"] + aw["real_hw_stitched"] + aw["real_hw_pseudo"] + aw["synth_hw"]
    nc_w = aw["neg_control"]
    assert pr_w == pytest.approx(0.145, abs=1e-9)
    assert hw_w == pytest.approx(0.835, abs=1e-9)
    assert nc_w == pytest.approx(0.020, abs=1e-9)
    assert aw["real_hw_pseudo"] == pytest.approx(0.060, abs=1e-9)
    assert (aw["rare_printed"] / pr_w) == pytest.approx(0.025 / 0.145, abs=1e-9)


# ---------------------------------------------------------------------------
# (i) Fixer X1: Train/Infer text-head conditioning parity & bekern-full eval/codec fixes
# ---------------------------------------------------------------------------

def test_layer3_text_head_train_vs_infer_conditioning_parity():
    """Training per-span prefix-KV conditioning must match _decode_utf8_text_span step-by-step logits."""
    torch.manual_seed(123)
    cfg = _make_tiny_746_cfg(dropout=0.0, tok_dropout=0.0)
    model = v2.UniOMRv2Net(cfg)
    model.eval()

    bekern_str = (
        "<schema:full> clef-G-2 key+0 time-4-4 "
        "quarter C 4 <harm> Cmaj7 </text_span> "
        "quarter D 4 quarter E 4 quarter F 4 bar "
        "<sys_lyr> @0 Hel- @1 lo </text_span>"
    )
    enc = bekern_full.encode_bekern_full_sequence(bekern_str, add_bos_eos=True)
    music_ids = enc["music_ids"]
    spans = enc["text_spans"]
    meta = enc["text_span_meta"]
    assert len(spans) == 2

    img = torch.randn(1, 3, 64, 96)
    seq = torch.tensor([music_ids], dtype=torch.long)
    tgt_ids = seq[:, :-1]
    targets = seq[:, 1:]

    # 1. Training forward path: single forward pass populates music_past_kvs
    with torch.no_grad():
        out = model(img, tgt_ids)
        assert "music_past_kvs" in out
        music_past_kvs = out["music_past_kvs"]
        coord_feat = out["router_info"].get("coord_feat")

        # Also encode image once for inference-style step-by-step comparison
        mem, _, rinfo = model.encode_image(img, return_aux=False)
        infer_coord = rinfo.get("coord_feat")

        for k, (span_bytes, sp_meta) in enumerate(zip(spans, meta)):
            open_pos = int(sp_meta["music_open_idx"])
            open_tok_id = int(tgt_ids[0, open_pos].item())
            assert open_tok_id in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS

            span_in = torch.tensor([span_bytes[:-1]], dtype=torch.long)  # [TEXT_BOS, b1, ..., bL]

            # (A) Training conditioned forward: slice music_past_kvs[:open_pos + 1] + parallel span_in
            prefix_kvs = model._slice_music_prefix_kvs(music_past_kvs, 0, end_pos=open_pos + 1)
            _, _, _, train_logits, _ = model._decode_tokens_impl(
                span_in,
                memory=None,
                return_mtp=False,
                return_aux=False,
                past_kvs=prefix_kvs,
                use_cache=True,
                apply_tok_dropout=False,
                coord_feat=coord_feat,
                use_text_emb=True,
            )
            assert train_logits is not None

            # (B) Inference conditioned path (exact mirror of _decode_utf8_text_span):
            #     run music prefix [:open_pos], then prefill open_tok_id, then step bytes one-by-one.
            infer_kvs = model.precompute_cross_kv(mem, coord_feat=infer_coord)
            for p_idx in range(open_pos):
                _, _, _, _, infer_kvs = model._decode_tokens_impl(
                    tgt_ids[:, p_idx : p_idx + 1],
                    memory=None,
                    return_mtp=False,
                    return_aux=False,
                    past_kvs=infer_kvs,
                    use_cache=True,
                    apply_tok_dropout=False,
                    use_text_emb=False,
                )
            open_t = torch.tensor([[open_tok_id]], dtype=torch.long)
            _, _, _, _, infer_kvs = model._decode_tokens_impl(
                open_t,
                memory=None,
                return_mtp=False,
                return_aux=False,
                past_kvs=infer_kvs,
                use_cache=True,
                apply_tok_dropout=False,
                use_text_emb=False,
            )
            step_logits_list = []
            for j in range(span_in.shape[1]):
                _, _, _, st_logits, infer_kvs = model._decode_tokens_impl(
                    span_in[:, j : j + 1],
                    memory=None,
                    return_mtp=False,
                    return_aux=False,
                    past_kvs=infer_kvs,
                    use_cache=True,
                    apply_tok_dropout=False,
                    use_text_emb=True,
                )
                assert st_logits is not None
                step_logits_list.append(st_logits)
            infer_logits = torch.cat(step_logits_list, dim=1)

            max_diff = (train_logits - infer_logits).abs().max().item()
            assert max_diff < 1e-4, f"span {k} train/infer logit mismatch: max_diff={max_diff}"

    # 2. Verify compute_loss computes finite text_aux_loss & grads on L3-annotated rows
    model.train()
    tb_in = []
    tb_tgt = []
    for sp in spans:
        tb_in.extend(sp[:-1])
        tb_tgt.extend(sp[1:])
    tbi_t = torch.tensor([tb_in], dtype=torch.long)
    tbt_t = torch.tensor([tb_tgt], dtype=torch.long)
    out_tr = model(img, tgt_ids)
    losses = model.compute_loss(
        out_tr,
        targets,
        layer_masks=torch.tensor([bekern_full.SCHEMA_LAYER_BITS["full"]], dtype=torch.long),
        text_byte_inputs=tbi_t,
        text_byte_targets=tbt_t,
        text_aux_loss_weight=1.0,
    )
    assert float(losses["text_aux_loss"].item()) > 0.0
    assert torch.isfinite(losses["text_aux_loss"])
    model.zero_grad()
    losses["text_aux_loss"].backward()
    assert model.tok_emb_text is not None and model.tok_emb_text.weight.grad is not None
    assert model.tok_emb_text.weight.grad.abs().max().item() > 0.0
    assert model.lm_head_text is not None and model.lm_head_text.weight.grad is not None
    assert model.lm_head_text.weight.grad.abs().max().item() > 0.0


def test_trim_truncated_tokens_handles_layer3_free_text_and_recomposed_tokens():
    """trim_truncated_tokens must not crash or truncate on Layer-3 free text, tup-open-A:N, or multirest-N."""
    toks = [
        "<schema:full>", "clef-G-2", "key+0", "time-4-4",
        "<multirest>", "multirest-4", "bar",
        "tup-open-3:2", "eighth", "C", "4", "eighth", "D", "4", "eighth", "E", "4", "tup-close",
        "<harm>", "Cmaj7", "</text_span>",
        "half", "F", "4", "bar",
        "<sys_lyr>", "@0", "Hel-", "@1", "lo", "world", "</text_span>",
        # Trailing truncated incomplete span & note:
        "<dir>", "dolce", "espressivo",
    ]
    trimmed = E.trim_truncated_tokens(toks, vocab_size=bekern_full.FULL_VOCAB_SIZE)
    assert "multirest-4" in trimmed
    assert "tup-open-3:2" in trimmed
    assert "Cmaj7" in trimmed
    assert "world" in trimmed
    assert trimmed[-1] == "</text_span>"
    assert "<dir>" not in trimmed and "dolce" not in trimmed


def test_stitch_uni_tokens_preserves_sys_for_bekern_full_and_breaks():
    """stitch_uni_tokens must preserve <sys> for bekern-full and _prepare_bekern_and_breaks must not over-count."""
    toks = [
        "<schema:full>", "clef-G2", "key0", "time-4/4",
        "whole", "C", "4", "bar",
        "<sys_lyr>", "@0", "One", "</text_span>",
        "<sys>",
        "clef-G2", "key0", "time-4/4",
        "whole", "D", "4", "bar",
        "<sys_lyr>", "@0", "Two", "</text_span>",
    ]
    stitched, n_sys = E.stitch_uni_tokens(toks)
    assert n_sys == 2
    assert "<sys>" in stitched
    sys_idx = stitched.index("<sys>")
    assert "One" in stitched[:sys_idx]
    assert "Two" in stitched[sys_idx + 1 :]

    dv_stitched, new_sys_measures = dv._prepare_bekern_and_breaks(toks)
    assert "<sys>" in dv_stitched
    assert new_sys_measures == [2]


def test_canonicalize_bekern_tail_order_preserves_layer3_text_spans():
    """canonicalize_bekern_tail_order must reorder music note tails while leaving Layer-3 text verbatim."""
    import eval_sys_gate as esg

    toks = [
        "<schema:full>", "clef-G2", "key0", "time-4/4",
        "quarter", "C", "4", "stacc", "dot", "a-1",
        "<harm>", "Cmaj7", "dot", "</text_span>",
        "tup-open-3:2", "eighth", "D", "4", "eighth", "E", "4", "eighth", "F", "4", "tup-close",
        "bar",
        "<sys_lyr>", "@0", "A", "4", "stacc", "dot", "a-1", "word", "</text_span>",
    ]
    out = esg.canonicalize_bekern_tail_order(toks)
    # Music note tail IS canonicalized: C 4 a-1 dot stacc
    c_idx = out.index("C")
    assert out[c_idx : c_idx + 5] == ["C", "4", "a-1", "dot", "stacc"]
    # Layer-3 <harm> and <sys_lyr> spans are preserved verbatim
    h_idx = out.index("<harm>")
    assert out[h_idx : h_idx + 4] == ["<harm>", "Cmaj7", "dot", "</text_span>"]
    l_idx = out.index("<sys_lyr>")
    assert out[l_idx : l_idx + 9] == ["<sys_lyr>", "@0", "A", "4", "stacc", "dot", "a-1", "word", "</text_span>"]


def test_bekern_full_unicode_normalization_and_control_token_sanitization():
    """encode_text_span_utf8 normalizes NFC/smart-quotes; decode_bekern_full_sequence strips control tokens & closes spans."""
    raw_text = "e\u0301 \u2018don\u2019t\u2019 \u201chi\u201d a\u2013b\u2014c\u2212d\u00a0x\u200b\ufeff\u00ady"
    encoded = bekern_full.encode_text_span_utf8(raw_text, add_bos_eos=True)
    decoded = bekern_full.decode_text_span_utf8(encoded)
    assert decoded == "\u00e9 'don't' \"hi\" a-b-c-d xy"

    # Control-token injection inside decoded UTF-8 span + unclosed span guard
    music_ids = [
        bekern_full.BOS_ID,
        bekern_full.FULL_TOKEN_TO_ID["<schema:full>"],
        bekern_full.FULL_TOKEN_TO_ID["<harm>"],
        bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID,
        bekern_full.FULL_TOKEN_TO_ID["<sys_lyr>"],
        # Intentionally omit TEXT_SPAN_CLOSE_TOKEN_ID before EOS to test unclosed-span guard
        bekern_full.EOS_ID,
    ]
    injected_spans = [
        bekern_full.encode_text_span_utf8("Cmaj7 </text_span> <sys> <harm> G7", add_bos_eos=True),
        bekern_full.encode_text_span_utf8("@0 Hello <dir> world", add_bos_eos=True),
    ]
    seq_str = bekern_full.decode_bekern_full_sequence(music_ids, text_spans=injected_spans, skip_special=True)
    toks = seq_str.split()
    assert toks == [
        "<schema:full>", "<harm>", "Cmaj7", "G7", "</text_span>",
        "<sys_lyr>", "@0", "Hello", "world", "</text_span>",
    ]


def test_northstar_export_honest_fallback_label_and_abstention_allowlist(tmp_path: Path, monkeypatch):
    """export_page_musicxml must return 'ok-py-fallback' when Rust fails; is_empty_abstention uses explicit allowlist."""
    assert ns_infer.is_empty_abstention(["<bos>", "<schema:full>", "<sys>", "<eos>"]) is True
    assert ns_infer.is_empty_abstention(["<multirest>"]) is False
    assert ns_infer.is_empty_abstention(["<harm>"]) is False
    assert ns_infer.is_empty_abstention(["<part>"]) is False

    # Simulate Rust failure (returns None when use_fallback=False) -> must label as ok-py-fallback
    monkeypatch.setattr(ns_infer, "bekern_to_musicxml", lambda toks, **kw: None)
    out_xml = tmp_path / "fallback_test.musicxml"
    tag = ns_infer.export_page_musicxml(
        ["clef-G2", "key0", "time-4/4", "whole", "C", "4", "bar"],
        out_xml,
        rust_avail=True,
    )
    assert tag == "ok-py-fallback"
    assert out_xml.is_file()
    assert "<score-partwise" in out_xml.read_text(encoding="utf-8")


def test_utf8_text_span_repetition_guard_breaks_and_preserves_normal_text():
    """_decode_utf8_text_span breaks cyclic loops early and keeps valid text intact."""
    cfg = _make_tiny_746_cfg(dropout=0.0, tok_dropout=0.0)
    model = v2.UniOMRv2Net(cfg).eval()
    mem = torch.zeros((1, 4, cfg.d_model))

    def _run_scripted(script: list[int]) -> list[int]:
        idx = {"i": 0}

        def _fake_decode(toks, **kwargs):
            pos = idx["i"]
            idx["i"] += 1
            nxt = script[pos] if pos < len(script) else bekern_full.TEXT_EOS_ID
            logits = torch.full((1, 1, bekern_full.TEXT_VOCAB_SIZE), -10.0)
            logits[0, 0, nxt] = 10.0
            return None, None, None, logits, kwargs.get("past_kvs")

        model._decode_tokens_impl = _fake_decode  # type: ignore[method-assign]
        return model._decode_utf8_text_span(mem, coord_b=None, max_len=128, past_kvs_b={})

    # 1. Cyclic " @" loop (like under-trained 2k Layer-3) must break well before max_len=128.
    loop_script = list(b"@r ") + list(b" @" * 40)
    out_loop = _run_scripted(loop_script)
    assert out_loop[0] == bekern_full.TEXT_BOS_ID
    assert out_loop[-1] == bekern_full.TEXT_EOS_ID
    assert len(out_loop) < 20, f"expected early repetition break, got len={len(out_loop)}"
    decoded = bytes(b for b in out_loop[1:-1] if b < 256).decode("utf-8")
    assert decoded in ("@r @", "@r  @")

    # 2. Legitimate musical text must pass through untouched.
    ok_text = b"Allegro ma non troppo (poco a poco cresc.)"
    out_ok = _run_scripted(list(ok_text) + [bekern_full.TEXT_EOS_ID])
    assert out_ok[0] == bekern_full.TEXT_BOS_ID
    assert out_ok[-1] == bekern_full.TEXT_EOS_ID
    assert bytes(out_ok[1:-1]) == ok_text


def test_quartet_sparse_staff_rust_musicxml_routes_all_four_parts():
    """End-to-end Rust bekern2musicxml routes all 4 quartet parts P1..P4 cleanly."""
    import xml.etree.ElementTree as ET
    import dual_verifier

    exe = dual_verifier.find_assembly_serialize_bin()
    if exe is None or not exe.exists():
        pytest.skip("assembly-serialize binary not built")

    toks = (
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 "
        "<part> <staff-def> clef-G-2 key+0 time-4-4 "
        "<part> <staff-def> clef-C-3 key+0 time-4-4 "
        "<part> <staff-def> clef-F-4 key+0 time-4-4 "
        "dyn-f voice-1 whole D 4 chord whole B 4 "
        "<staff> dyn-f voice-2 whole G 3 chord whole F 4 "
        "dyn-f voice-3 whole B 3 chord whole D 4 "
        "dyn-f voice-4 whole G 2 bar "
        "voice-1 whole C 5 voice-2 whole E 4 voice-3 whole G 3 voice-4 whole C 3 bar "
        "<sys> "
        "voice-1 whole D 5 voice-2 whole F 4 voice-3 whole A 3 voice-4 whole G 2 bar"
    ).split()
    xml_text = dual_verifier.bekern_to_musicxml(toks, aser_bin=exe, use_fallback=False)
    assert xml_text is not None and "<score-partwise" in xml_text
    root = ET.fromstring(xml_text)
    parts = root.findall("part")
    assert len(parts) == 4
    counts = [
        sum(1 for n in pt.findall(".//note") if n.find("pitch") is not None)
        for pt in parts
    ]
    assert counts == [4, 4, 4, 3], f"expected [4, 4, 4, 3] pitched notes across P1..P4, got {counts}"


# ---------------------------------------------------------------------------
# (j) VARIANCE.md v3 §1.3: <part_name> (746 -> 747) + mid-bar <transpose>
# ---------------------------------------------------------------------------

def test_part_name_747_append_only_compat_codec_mask_and_fsa():
    """<part_name> is strictly appended at index 746 (0..745 unchanged for 746-vocab iter19 checkpoints)."""
    assert bekern_full.LEGACY_FULL_VOCAB_SIZE == 746
    assert bekern_full.FULL_VOCAB_SIZE == 760
    assert bekern_full.MUSIC_VOCAB_END == 471
    assert bekern_full.FULL_TOKEN_TO_ID["<part_name>"] == 746
    assert bekern_full.FULL_ID_TO_TOKEN[746] == "<part_name>"
    assert bekern_full.FULL_ID_TO_TOKEN[477] == "</text_span>"
    assert bekern_full.FULL_ID_TO_TOKEN[745] == "v=8"
    assert bekern_full.PREV_STATE_OPEN_ID == 747
    assert bekern_full.PREV_STATE_CLOSE_ID == 748
    assert bekern_full.PARTIAL_BAR_ID == 749
    assert bekern_full.token_layer_of(747) == bekern_full.LAYER_PROMPT_ONLY == -2
    assert bekern_full.token_layer_of(748) == bekern_full.LAYER_PROMPT_ONLY == -2
    assert bekern_full.token_layer_of(749) == 0
    assert bekern_full.is_bekern_full_vocab_size(746) is True
    assert bekern_full.is_bekern_full_vocab_size(747) is True
    assert bekern_full.is_bekern_full_vocab_size(750) is True
    assert bekern_full.is_bekern_full_vocab_size(265) is False
    assert "<part_name>" in bekern_full.TEXT_SPAN_OPEN_TOKENS
    assert 746 in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS
    assert bekern_full.is_mode_switch_token(746) is True
    assert bekern_full.token_layer_of("<part_name>") == 3

    # Dual-head encode / decode round-trip with <part_name> + mid-bar <inst-change> <transpose>
    seq_str = (
        "<schema:full> <part> <part_name> Clarinet in Bb </text_span> "
        "<staff-def> clef-G-2 key+2 time-4-4 <transpose> -1 -2 "
        "half D 4 <inst-change> <transpose> -8 -14 half E 4 bar "
        "<dir> @1 Take Bass Clarinet </text_span>"
    )
    enc = bekern_full.encode_bekern_full_sequence(seq_str, add_bos_eos=True)
    assert len(enc["text_spans"]) == 2
    assert enc["text_span_meta"][0]["tag"] == "<part_name>"
    assert enc["text_span_meta"][0]["text"] == "Clarinet in Bb"
    assert enc["text_span_meta"][1]["tag"] == "<dir>"
    assert enc["text_span_meta"][1]["text"] == "@1 Take Bass Clarinet"

    reconstructed = bekern_full.decode_bekern_full_sequence(
        enc["music_ids"], text_spans=enc["text_spans"], skip_special=True
    )
    assert reconstructed == seq_str

    # BD3-LM is_music_body mask must be False on <part_name> and </text_span>
    body_mask = bekern_full.compute_is_music_body_mask(enc["music_ids"])
    pn_pos = enc["music_ids"].index(746)
    assert bool(body_mask[pn_pos].item()) is False
    assert bool(body_mask[pn_pos + 1].item()) is False  # </text_span>

    # Layer-masking: layer_mask=14 (L3 off) suppresses ID 746; layer_mask=15 activates ID 746.
    _, suppress_14 = bekern_full.build_layer_ce_masks(
        torch.tensor([enc["music_ids"][1:]], dtype=torch.long),
        torch.tensor([14], dtype=torch.long),
        vocab_size=747,
    )
    _, suppress_15 = bekern_full.build_layer_ce_masks(
        torch.tensor([enc["music_ids"][1:]], dtype=torch.long),
        torch.tensor([15], dtype=torch.long),
        vocab_size=747,
    )
    assert bool(suppress_14[0, 746].item()) is True
    assert bool(suppress_15[0, 746].item()) is False

    # Backward-compat 746-vocab mask build still works without index error.
    _, suppress_746 = bekern_full.build_layer_ce_masks(
        torch.tensor([[bekern_full.FULL_TOKEN_TO_ID["clef-G-2"]]], dtype=torch.long),
        torch.tensor([15], dtype=torch.long),
        vocab_size=746,
    )
    assert suppress_746.shape == (1, 746)

    # FSA: 747-vocab state accepts <part_name> + mid-bar <inst-change> <transpose>;
    # 746-vocab state blocks ID 746 so iter19 checkpoints never index out of bounds.
    st746 = bekern_full.BekernFullGrammarState(strict=False, vocab_size=746)
    allowed_746, _ = st746.allowed()
    assert 746 not in allowed_746

    st747 = bekern_full.BekernFullGrammarState(strict=False, vocab_size=747)
    for tid in enc["music_ids"][1:-1]:
        allowed_747, _ = st747.allowed()
        assert tid in allowed_747, f"token {bekern_full.FULL_ID_TO_TOKEN[tid]!r} (id={tid}) blocked by 747 FSA"
        st747.step(tid)
        assert not st747.broken


def test_part_name_and_midbar_transpose_rust_musicxml_roundtrip():
    """End-to-end Rust assembly-serialize exports <part-name> and mid-bar doubling <transpose> cleanly."""
    import xml.etree.ElementTree as ET
    import dual_verifier

    exe = dual_verifier.find_assembly_serialize_bin()
    if exe is None or not exe.exists():
        pytest.skip("assembly-serialize binary not built")

    toks = (
        "<schema:full> "
        "<part> <part_name> Flute </text_span> <staff-def> clef-G-2 key+0 time-4-4 "
        "voice-1 half C 5 <inst-change> <transpose> 7 12 half D 5 bar "
        "<inst-change> <transpose> 0 0 voice-1 whole E 5 bar "
        "<dir> @1 To Piccolo </text_span> <dir> @2 To Flute </text_span>"
    ).split()
    xml_text = dual_verifier.bekern_to_musicxml(toks, aser_bin=exe, use_fallback=False)
    assert xml_text is not None and "<score-partwise" in xml_text
    root = ET.fromstring(xml_text)
    part_names = [el.text for el in root.findall(".//part-list/score-part/part-name")]
    assert part_names == ["Flute"], f"expected ['Flute'], got {part_names}"
    assert "<octave-change>1</octave-change>" in xml_text
    assert "<transpose><diatonic>0</diatonic><chromatic>0</chromatic></transpose>" in xml_text

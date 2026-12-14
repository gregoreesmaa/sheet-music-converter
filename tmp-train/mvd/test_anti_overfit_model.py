"""CPU unit tests for verified anti-overfitting fixes in ``uni_omr_v2.py``.

Verifies:
  1. 100% checkpoint ``state_dict`` backward-compatibility on ``v3_rebalanced_140m``
     (0 new keys, ``strict=True`` load with ``missing=0, unexpected=0``).
  2. Dead prompt-only token masking (``pad_id``, ``747=<prev_state>``, ``748=</prev_state>``)
     in ``UniOMRv2Net.generate()`` even when ``lm_head.weight[747:749]`` is zeroed
     and all other logits are negative.
  3. Zero gradient leakage from ``text_mode_gate`` into ``h`` and from ``text_aux_loss``
     into ``music_past_kvs`` (``self_banks`` & ``cross_banks``), plus default
     ``text_mode_gate_pos_weight == 8.0`` and soft BCE saliency targets (``0.90 * y + 0.05``).
  4. Shared per-sample V2PE ``coord_jitter`` + ``coord_dropout``, backbone linear ``DropPath``
     (``stage1=0.0``, ``stage2..4`` linear ``0.02 -> backbone_drop_path``), ``p2_pack_drop`` /
     ``p2_lateral_drop``, decoder ``sa_attn_dropout`` (``0.0`` on ``cross_attn``), capped
     ``self_attn`` ResFormer ``v_res_scale=0.25`` (uncapped ``cross_attn``), and
     class-preserving plausible ``tok_dropout``.
  5. Bit-exact eval-mode parity (0% inference/ONNX overhead when ``model.eval()``).
"""

from __future__ import annotations

import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bekern_full  # noqa: E402
from uni_omr_v2 import (  # noqa: E402
    UniOMRv2Config,
    UniOMRv2Net,
    _get_plausible_tok_luts,
)


def _tiny_v3_cfg(**overrides) -> UniOMRv2Config:
    """Fast CPU-only miniature config exercising every v3_rebalanced_140m subsystem."""
    params = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=2,
        n_dec_layers=4,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 2, 3, 3),
        backbone_expand=1.5,
        router_hidden=16,
        max_mem_tokens=128,
        aniso_patch_merger=True,
        p2_subpatch_pack=True,
        mtp_k=2,
        n_register_tokens=2,
        use_yoco_cla=True,
        yoco_cross_banks=(0, 2),
        deepstack_bank_map=(0, 1),
        yoco_cross_kv_heads=2,
        yoco_self_kv_heads=2,
        use_resformer_v_res=True,
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        coord_dim=8,
        coord_mlp_hidden=32,
        coord_n_freqs=8,
        mode_gate_layers=2,
        mode_gate_rank=8,
        use_chained_mtp=True,
        use_quantvla_head_temp=True,
        use_bd3_repair_head=False,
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
        mode_gate_conf_thresh=0.75,
        use_prose_layout_head=False,
        use_scale_id_emb=True,
        dropout=0.0,
    )
    params.update(overrides)
    return UniOMRv2Config(**params)


def test_state_dict_100pct_compatible_with_v3_rebalanced_140m():
    """Zero new/renamed state_dict keys vs baseline v3_rebalanced_140m; strict=True loads cleanly."""
    cfg_reg_on = UniOMRv2Config.v3_rebalanced_140m()
    cfg_reg_off = UniOMRv2Config.v3_rebalanced_140m(
        coord_dropout=0.0,
        backbone_drop_path=0.0,
        p2_pack_drop_prob=0.0,
        p2_lateral_drop_prob=0.0,
        sa_attn_dropout=0.0,
        detach_text_aux_kvs=False,
        rope_jitter=0.0,
    )
    assert cfg_reg_on.coord_dropout == pytest.approx(0.10)
    assert cfg_reg_on.backbone_drop_path == pytest.approx(0.10)
    assert cfg_reg_on.p2_pack_drop_prob == pytest.approx(0.20)
    assert cfg_reg_on.p2_lateral_drop_prob == pytest.approx(0.10)
    assert cfg_reg_on.sa_attn_dropout == pytest.approx(0.10)
    assert cfg_reg_on.text_mode_gate_pos_weight == pytest.approx(8.0)
    assert cfg_reg_on.detach_text_aux_kvs is True

    with torch.device("meta"):
        m_on = UniOMRv2Net(cfg_reg_on)
        m_off = UniOMRv2Net(cfg_reg_off)

    keys_on = set(m_on.state_dict().keys())
    keys_off = set(m_off.state_dict().keys())
    assert keys_on == keys_off, f"state_dict key mismatch: {keys_on ^ keys_off}"
    for k in keys_on:
        assert "drop_path" not in k
        assert "coord_dropout" not in k
        assert "v_res_scale" not in k
        assert "sa_attn_dropout" not in k

    # Also test real tensor strict=True reload on miniature v3 model
    m1 = UniOMRv2Net(_tiny_v3_cfg(coord_dropout=0.0, backbone_drop_path=0.0, sa_attn_dropout=0.0))
    m2 = UniOMRv2Net(_tiny_v3_cfg(coord_dropout=0.10, backbone_drop_path=0.10, sa_attn_dropout=0.10))
    res = m2.load_state_dict(m1.state_dict(), strict=True)
    assert len(res.missing_keys) == 0
    assert len(res.unexpected_keys) == 0


def test_generate_masks_dead_prompt_only_tokens_and_pad():
    """generate() never emits 747 (<prev_state>) or 748 (</prev_state>) even with zeroed weights & negative logits."""
    torch.manual_seed(0)
    cfg = _tiny_v3_cfg()
    model = UniOMRv2Net(cfg).eval()

    # Force all real token logits to be strongly negative while 747/748/pad have zeroed lm_head rows (logit == 0.0).
    with torch.no_grad():
        # Set dec_norm weight to positive constant so h has positive mean, and make all lm_head weights negative
        # except 747, 748, and pad_id which are strictly 0.0 (so raw logit 0.0 > negative logits).
        model.lm_head.weight.fill_(-5.0)
        model.lm_head.weight[bekern_full.PREV_STATE_OPEN_ID].zero_()
        model.lm_head.weight[bekern_full.PREV_STATE_CLOSE_ID].zero_()
        model.lm_head.weight[bekern_full.PAD_ID].zero_()
        # Make dec_norm output strictly positive so dot(h, -5.0) < 0.0
        model.dec_norm.weight.fill_(1.0)

    # Monkeypatch dec_norm to return strictly positive tensor so every non-zeroed logit is < 0
    orig_dec_norm = model.dec_norm.forward
    model.dec_norm.forward = lambda x: torch.ones_like(orig_dec_norm(x))

    images = torch.rand(2, 3, 64, 64)
    seq = model.generate(images, max_len=12)
    emitted = seq[:, 1:]  # skip BOS
    assert not (emitted == bekern_full.PREV_STATE_OPEN_ID).any(), "Emitted dead token 747 (<prev_state>)!"
    assert not (emitted == bekern_full.PREV_STATE_CLOSE_ID).any(), "Emitted dead token 748 (</prev_state>)!"
    # Also ensure pad_id is never emitted before EOS
    for b in range(emitted.shape[0]):
        row = emitted[b].tolist()
        for tok in row:
            if tok == bekern_full.EOS_ID:
                break
            assert tok != bekern_full.PAD_ID, "Emitted PAD_ID before EOS!"


def test_text_mode_gate_and_text_aux_loss_zero_grad_leakage():
    """text_mode_gate detaches h and text_aux_loss detaches music_past_kvs (self_banks & cross_banks)."""
    torch.manual_seed(1)
    cfg = _tiny_v3_cfg(
        tok_dropout=0.0,
        coord_dropout=0.0,
        backbone_drop_path=0.0,
        p2_pack_drop_prob=0.0,
        p2_lateral_drop_prob=0.0,
        sa_attn_dropout=0.0,
        rope_jitter=0.0,
        detach_text_aux_kvs=True,
    )
    model = UniOMRv2Net(cfg).train()
    images = torch.rand(2, 3, 64, 64)
    open_id = sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS)[0]
    close_id = bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID
    schema_full = bekern_full.FULL_TOKEN_TO_ID["<schema:full>"]
    # Sequence with a text open token so both text_mode_gate and text_aux_loss are active
    tgt_in = torch.tensor(
        [
            [bekern_full.BOS_ID, schema_full, 18, 2, 11, open_id, close_id, 18],
            [bekern_full.BOS_ID, schema_full, 19, 3, 11, open_id, close_id, 19],
        ],
        dtype=torch.long,
    )
    tgt_out = torch.tensor(
        [
            [schema_full, 18, 2, 11, open_id, close_id, 18, bekern_full.EOS_ID],
            [schema_full, 19, 3, 11, open_id, close_id, 19, bekern_full.EOS_ID],
        ],
        dtype=torch.long,
    )
    # 1. Verify text_mode_gate loss alone produces ZERO grad on decoder/encoder, non-zero grad on text_mode_gate
    out = model(images, tgt_in, return_aux=True, return_mtp=False)
    gate_logits = out["text_gate_logits"]
    model.zero_grad(set_to_none=True)
    gate_logits.pow(2).mean().backward()
    assert model.text_mode_gate is not None
    assert model.text_mode_gate.weight.grad is not None and model.text_mode_gate.weight.grad.abs().sum() > 0
    for name, p in model.named_parameters():
        if name.startswith("text_mode_gate."):
            continue
        assert p.grad is None or p.grad.abs().sum().item() == 0.0, f"text_mode_gate leaked grad to {name}"

    # 2. Verify text_aux_loss alone produces ZERO grad on music_past_kvs (encoder/backbone/tok_emb)
    out2 = model(images, tgt_in, return_aux=True, return_mtp=False)
    music_kvs = out2["music_past_kvs"]
    # Retain grads on all self_banks and cross_banks tensors in music_past_kvs
    tracked_kvs = []
    assert isinstance(music_kvs, dict)
    for bank_name in ("self_banks", "cross_banks"):
        for kv in music_kvs[bank_name]:
            if kv is not None:
                for t in kv:
                    if isinstance(t, torch.Tensor) and t.requires_grad:
                        t.retain_grad()
                        tracked_kvs.append((bank_name, t))
    assert len(tracked_kvs) > 0, "Expected grad-tracking tensors in music_past_kvs"

    tb_in = torch.tensor(
        [
            [bekern_full.TEXT_BOS_ID, ord("A"), ord("l"), bekern_full.TEXT_PAD_ID],
            [bekern_full.TEXT_BOS_ID, ord("p"), bekern_full.TEXT_PAD_ID, bekern_full.TEXT_PAD_ID],
        ],
        dtype=torch.long,
    )
    tb_tgt = torch.tensor(
        [
            [ord("A"), ord("l"), bekern_full.TEXT_EOS_ID, bekern_full.TEXT_PAD_ID],
            [ord("p"), bekern_full.TEXT_EOS_ID, bekern_full.TEXT_PAD_ID, bekern_full.TEXT_PAD_ID],
        ],
        dtype=torch.long,
    )
    layer_masks = torch.tensor([bekern_full.SCHEMA_LAYER_BITS["full"]] * 2, dtype=torch.long)
    losses = model.compute_loss(
        out2,
        tgt_out,
        saliency_loss_weight=0.0,
        sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0,
        staff_seg_loss_weight=0.0,
        stroke_hog_loss_weight=0.0,
        mtp_loss_weight=0.0,
        text_aux_loss_weight=1.0,
        text_gate_loss_weight=0.0,
        text_byte_inputs=tb_in,
        text_byte_targets=tb_tgt,
        layer_masks=layer_masks,
    )
    assert float(losses["text_aux_loss"].item()) > 0.0
    model.zero_grad(set_to_none=True)
    losses["text_aux_loss"].backward()

    # music_past_kvs must receive ZERO gradient
    for bank_name, t in tracked_kvs:
        assert t.grad is None or t.grad.abs().sum().item() == 0.0, (
            f"text_aux_loss leaked gradient into music_past_kvs[{bank_name}]!"
        )
    # Backbone, encoder, and music tok_emb must receive ZERO gradient
    for name, p in model.named_parameters():
        if name.startswith(("backbone.", "encoder.", "tok_emb.")):
            assert p.grad is None or p.grad.abs().sum().item() == 0.0, (
                f"text_aux_loss leaked gradient into {name}!"
            )
    # Text embedding and text LM head MUST receive non-zero gradient
    assert model.tok_emb_text is not None and model.tok_emb_text.weight.grad is not None
    assert model.tok_emb_text.weight.grad.abs().sum().item() > 0.0
    assert model.lm_head_text is not None and model.lm_head_text.weight.grad is not None
    assert model.lm_head_text.weight.grad.abs().sum().item() > 0.0


def test_soft_bce_saliency_targets_calibration():
    """compute_loss uses soft BCE targets (ink_target * 0.90 + 0.05) keeping optimal logits inside [-4, +4]."""
    cfg = _tiny_v3_cfg()
    model = UniOMRv2Net(cfg).eval()
    sal_logits = torch.tensor([[[[-3.0, 0.0, 2.944439, 5.0]]]], dtype=torch.float32)
    ink_target = torch.tensor([[[[0.0, 0.0, 1.0, 1.0]]]], dtype=torch.float32)
    dummy_logits = torch.zeros(1, 2, cfg.vocab_size)
    dummy_targets = torch.tensor([[bekern_full.PAD_ID, bekern_full.PAD_ID]], dtype=torch.long)

    losses = model.compute_loss(
        {
            "logits": dummy_logits,
            "mtp_logits": [],
            "router_info": {"saliency_logits": sal_logits, "ink_target": ink_target},
        },
        dummy_targets,
        saliency_loss_weight=1.0,
        mtp_loss_weight=0.0,
        sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0,
        staff_seg_loss_weight=0.0,
        stroke_hog_loss_weight=0.0,
        text_aux_loss_weight=0.0,
        text_gate_loss_weight=0.0,
    )
    expected = F.binary_cross_entropy_with_logits(sal_logits, ink_target * 0.90 + 0.05)
    assert torch.allclose(losses["saliency_loss"], expected, atol=1e-6)
    # Optimal logit for target 0.95 is ln(19) ~ 2.944; logit=10.0 must have strictly higher loss than logit=2.944
    opt_logit = math.log(0.95 / 0.05)
    assert 2.5 < opt_logit < 3.5
    loss_opt = F.binary_cross_entropy_with_logits(torch.tensor([opt_logit]), torch.tensor([0.95]))
    loss_overconf = F.binary_cross_entropy_with_logits(torch.tensor([10.0]), torch.tensor([0.95]))
    assert loss_overconf > loss_opt


def test_backbone_drop_path_schedule_and_v_res_cap_and_sa_dropout():
    """Verify linear DropPath schedule, self_attn v_res_scale=0.25 cap, and sa_attn_dropout isolation."""
    cfg = _tiny_v3_cfg(backbone_drop_path=0.10, sa_attn_dropout=0.15)
    model = UniOMRv2Net(cfg)

    # Backbone DropPath: stage1 = 0.0, stage2..4 linearly 0.02 -> 0.10
    s1_rates = [blk.drop_path for blk in model.backbone.stage1.blocks]
    assert all(r == 0.0 for r in s1_rates)
    deep_rates = (
        [blk.drop_path for blk in model.backbone.stage2.blocks]
        + [blk.drop_path for blk in model.backbone.stage3.blocks]
        + [blk.drop_path for blk in model.backbone.stage4.blocks]
    )
    assert deep_rates[0] == pytest.approx(0.02)
    assert deep_rates[-1] == pytest.approx(0.10)
    assert all(deep_rates[i] <= deep_rates[i + 1] + 1e-12 for i in range(len(deep_rates) - 1))

    # Decoder self_attn vs cross_attn: sa_attn_dropout & v_res_scale
    for layer in model.dec_layers:
        assert layer.self_attn.attn_dropout == pytest.approx(0.15)
        assert layer.cross_attn.attn_dropout == pytest.approx(0.0)
        assert layer.self_attn.v_res_scale == pytest.approx(0.25)
        assert layer.cross_attn.v_res_scale == pytest.approx(1.0)


def test_plausible_tok_dropout_luts_and_non_body_invariance():
    """Verify class-preserving neighbor pitch/duration LUTs and zero corruption of special tokens."""
    is_pitch, p_prev, p_next, is_dur, d_prev, d_next = _get_plausible_tok_luts(
        bekern_full.FULL_VOCAB_SIZE, torch.device("cpu")
    )
    t2i = bekern_full.FULL_TOKEN_TO_ID
    # Pitch steps wrap cyclically A <-> G, C <-> B/D
    assert is_pitch[t2i["A"]] and p_prev[t2i["A"]] == t2i["G"] and p_next[t2i["A"]] == t2i["B"]
    assert is_pitch[t2i["C"]] and p_prev[t2i["C"]] == t2i["B"] and p_next[t2i["C"]] == t2i["D"]
    # Octaves stay in 0..8
    assert is_pitch[t2i["4"]] and p_prev[t2i["4"]] == t2i["3"] and p_next[t2i["4"]] == t2i["5"]
    assert is_pitch[t2i["0"]] and p_prev[t2i["0"]] == t2i["1"] and p_next[t2i["0"]] == t2i["1"]
    # Durations stay in duration class
    assert is_dur[t2i["quarter"]] and d_prev[t2i["quarter"]] == t2i["half"] and d_next[t2i["quarter"]] == t2i["eighth"]
    # Specials are neither pitch nor duration
    for sid in (bekern_full.PAD_ID, bekern_full.BOS_ID, bekern_full.EOS_ID, bekern_full.SYS_ID):
        assert not is_pitch[sid] and not is_dur[sid]


def test_train_mode_active_and_eval_mode_bit_exact_noop():
    """All regularizers run cleanly with backward in train mode and are bit-exact no-ops in eval mode."""
    torch.manual_seed(7)
    cfg_reg_on = _tiny_v3_cfg(
        rope_jitter=0.08,
        coord_dropout=0.25,
        backbone_drop_path=0.20,
        p2_pack_drop_prob=0.30,
        p2_lateral_drop_prob=0.25,
        sa_attn_dropout=0.20,
        tok_dropout=0.25,
    )
    cfg_reg_off = _tiny_v3_cfg(
        rope_jitter=0.0,
        coord_dropout=0.0,
        backbone_drop_path=0.0,
        p2_pack_drop_prob=0.0,
        p2_lateral_drop_prob=0.0,
        sa_attn_dropout=0.0,
        tok_dropout=0.0,
    )
    m_on = UniOMRv2Net(cfg_reg_on)
    m_off = UniOMRv2Net(cfg_reg_off)
    m_off.load_state_dict(m_on.state_dict(), strict=True)

    images = torch.rand(2, 3, 64, 64)
    schema_full = bekern_full.FULL_TOKEN_TO_ID["<schema:full>"]
    # Sequence with pitches (0..6, 7..15), durations (16..22), and length >= 16 so span copy also triggers
    tgt_in = torch.tensor(
        [
            [bekern_full.BOS_ID, schema_full, 18, 2, 11, 19, 3, 11, 18, 4, 11, 17, 5, 11, 18, 6, 11, 18],
            [bekern_full.BOS_ID, schema_full, 17, 0, 10, 18, 1, 10, 19, 2, 10, 20, 3, 10, 18, 4, 10, 17],
        ],
        dtype=torch.long,
    )

    # 1. Eval mode MUST be 100% bit-exact identical between reg_on and reg_off
    m_on.eval()
    m_off.eval()
    with torch.no_grad():
        out_on_eval = m_on(images, tgt_in, return_aux=False, return_mtp=True)
        out_off_eval = m_off(images, tgt_in, return_aux=False, return_mtp=True)
    assert "coord_jitter" not in out_on_eval["router_info"]
    assert torch.equal(out_on_eval["logits"], out_off_eval["logits"]), "Eval logits not bit-exact!"
    assert torch.equal(
        out_on_eval["router_info"]["coord_feat"], out_off_eval["router_info"]["coord_feat"]
    ), "Eval coord_feat not bit-exact!"

    # 2. Train mode runs cleanly (forward + backward) with shared coord_jitter active and finite grads
    m_on.train()
    out_train = m_on(images, tgt_in, return_aux=True, return_mtp=True)
    assert "coord_jitter" in out_train["router_info"]
    sy, sx, dy, dx = out_train["router_info"]["coord_jitter"]
    assert sy.shape == (2, 1) and sx.shape == (2, 1) and dy.shape == (2, 1) and dx.shape == (2, 1)
    loss = out_train["logits"].float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    grad_norms = [p.grad.norm().item() for p in m_on.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(math.isfinite(g) for g in grad_norms)

"""CPU-only unit tests for Iter 39 training loss, chunked CE, and RLVR verifier fixes.

Covers:
  1. ``--chunked-ce-tokens`` without silent bypass when ``unlikelihood_weight > 0``,
     ``g11_dual_view_prob > 0``, or ``g11_visual_group_dro`` (including ``B > 1``) are active:
     verifies ``out["logits"] is None``, numerical parity with unchunked execution, and
     clean finite backward gradients.
  2. ``VerticalSpatialLayoutHead`` supervised loss wiring (``sys_count``,
     ``staves_per_sys`` derived from GT beKern token IDs, and 3-class ``sys_y_bands``
     from batch ``sys_y`` GT when present; zero-cost no-op when disabled).
  3. HWM ``<dir>`` / accidental (``a-1``, ``a-2``, ``a1``, ``a2``) / ``art-*`` / ``dyn-*``
     recall fixes: ``build_ce_token_weights`` 2.5x weighting, ``tok_dropout`` &
     ``span_mask`` protection in ``UniOMRv2Net._decode_tokens_impl``, and constant
     ``text_gate_loss_weight`` across WSD cooldown.
  4. Split ``expr_l3_f1`` in ``rlvr_verifier.py`` separating closed-set musical expression
     (``expr_music_f1``: ``dyn-*``, ``art-*``, ``hairpin-*``, ``slur-*``, ``<dir>``)
     from lyrics/prose (``l3_text_f1``).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest
import torch
import torch.nn as nn

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bekern_full  # noqa: E402
import data  # noqa: E402
import rlvr_verifier as rv  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


def _tiny_v2_cfg(*, bekern_full_mode: bool = True, **overrides: Any) -> UniOMRv2Config:
    if bekern_full_mode:
        base = dict(
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_axial_layers=0,
            n_global_layers=2,
            n_dec_layers=2,
            ffn_mult=2.0,
            dec_ffn_mult=2.0,
            backbone_channels=(16, 24, 32, 48),
            backbone_blocks=(1, 1, 1, 1),
            backbone_expand=1.5,
            router_hidden=16,
            max_mem_tokens=64,
            n_register_tokens=2,
            mtp_k=2,
            vocab_size=bekern_full.FULL_VOCAB_SIZE,
            pad_id=bekern_full.PAD_ID,
            bos_id=bekern_full.BOS_ID,
            eos_id=bekern_full.EOS_ID,
            sys_id=bekern_full.SYS_ID,
            music_vocab_end=bekern_full.MUSIC_VOCAB_END,
            bekern_full=True,
            use_text_aux_head=False,
            text_vocab_size=0,
            text_aux_vocab_size=0,
        )
    else:
        base = dict(
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_axial_layers=0,
            n_global_layers=2,
            n_dec_layers=2,
            ffn_mult=2.0,
            dec_ffn_mult=2.0,
            backbone_channels=(16, 24, 32, 48),
            backbone_blocks=(1, 1, 1, 1),
            backbone_expand=1.5,
            router_hidden=16,
            max_mem_tokens=64,
            n_register_tokens=2,
            mtp_k=2,
            vocab_size=tv2.VOCAB_SIZE,
            pad_id=tv2.PAD_ID,
            bos_id=tv2.BOS_ID,
            eos_id=tv2.EOS_ID,
            sys_id=tv2.SYS_ID,
            music_vocab_end=data.VOCAB_SIZE,
            bekern_full=False,
            use_text_aux_head=False,
            text_vocab_size=0,
            text_aux_vocab_size=0,
        )
    base.update(overrides)
    return UniOMRv2Config(**base)


# ---------------------------------------------------------------------------
# 1. --chunked-ce-tokens without silent bypass
# ---------------------------------------------------------------------------


def test_chunked_ce_unlikelihood_parity_and_no_full_logits() -> None:
    torch.manual_seed(11)
    cfg = _tiny_v2_cfg(bekern_full_mode=True, dropout=0.0, tok_dropout=0.0, rope_jitter=0.0)
    m_unchunked = UniOMRv2Net(cfg)
    m_chunked = UniOMRv2Net(cfg)
    m_chunked.load_state_dict(m_unchunked.state_dict(), strict=True)
    m_unchunked.train()
    m_chunked.train()

    t2i = bekern_full.FULL_TOKEN_TO_ID
    s_full = t2i["<schema:full>"]
    # Repeated 4-gram ("quarter", "C", "4") followed by different continuation + multi-staff pitched target
    row0 = [
        bekern_full.BOS_ID, s_full,
        t2i["clef-G-2"], t2i["<staff>"], t2i["quarter"], t2i["C"], t2i["4"], t2i["D"],
        t2i["quarter"], t2i["C"], t2i["4"], t2i["E"],
        t2i["quarter"], t2i["C"], t2i["4"], t2i["F"],
        bekern_full.EOS_ID,
    ]
    row1 = [
        bekern_full.BOS_ID, s_full,
        t2i["clef-F-4"], t2i["<staff>"], t2i["eighth"], t2i["G"], t2i["3"], t2i["A"],
        t2i["eighth"], t2i["G"], t2i["3"], t2i["B"],
        t2i["quarter"], t2i["C"], t2i["4"], bekern_full.EOS_ID, bekern_full.PAD_ID,
    ]
    seq = torch.tensor([row0, row1], dtype=torch.long)
    imgs = torch.rand(2, 3, 64, 64)

    torch.manual_seed(101)
    losses_u, out_u = tv2.forward_and_loss_v2(
        m_unchunked,
        imgs,
        seq,
        unlikelihood_weight=0.5,
        logit_z_loss_weight=0.0,
        chunked_ce_tokens=0,
    )
    assert out_u.get("logits") is not None
    assert float(losses_u["unlikelihood_loss"].item()) > 0.0

    torch.manual_seed(101)
    losses_c, out_c = tv2.forward_and_loss_v2(
        m_chunked,
        imgs,
        seq,
        unlikelihood_weight=0.5,
        logit_z_loss_weight=0.0,
        chunked_ce_tokens=4,
    )
    assert out_c.get("logits") is None, "chunked_ce_tokens must NOT materialize full [B, T, V] logits"
    assert torch.allclose(losses_c["ce_loss"], losses_u["ce_loss"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(losses_c["unlikelihood_loss"], losses_u["unlikelihood_loss"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(losses_c["loss"], losses_u["loss"], atol=1e-5, rtol=1e-5)

    losses_u["loss"].backward()
    losses_c["loss"].backward()
    assert m_chunked.lm_head.weight.grad is not None
    assert torch.allclose(
        m_chunked.lm_head.weight.grad, m_unchunked.lm_head.weight.grad, atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("bekern_full_mode", [True, False])
def test_chunked_ce_group_dro_multi_sample_parity_and_no_full_logits(
    bekern_full_mode: bool,
) -> None:
    torch.manual_seed(23)
    cfg = _tiny_v2_cfg(
        bekern_full_mode=bekern_full_mode, dropout=0.0, tok_dropout=0.0, rope_jitter=0.0
    )
    m_u = UniOMRv2Net(cfg)
    m_c = UniOMRv2Net(cfg)
    m_c.load_state_dict(m_u.state_dict(), strict=True)
    m_u.train()
    m_c.train()

    if bekern_full_mode:
        t2i = bekern_full.FULL_TOKEN_TO_ID
        s_tok = t2i["<schema:v2a>"]
        seq = torch.tensor(
            [
                [bekern_full.BOS_ID, s_tok, t2i["clef-G-2"], t2i["quarter"], t2i["C"], t2i["4"], bekern_full.EOS_ID, bekern_full.PAD_ID],
                [bekern_full.BOS_ID, s_tok, t2i["clef-F-4"], t2i["half"], t2i["D"], t2i["3"], t2i["bar"], bekern_full.EOS_ID],
            ],
            dtype=torch.long,
        )
    else:
        t2i = data.TOKEN_TO_ID
        seq = torch.tensor(
            [
                [tv2.BOS_ID, t2i["clef-G-2"], t2i["quarter"], t2i["C"], t2i["4"], tv2.EOS_ID, tv2.PAD_ID],
                [tv2.BOS_ID, t2i["clef-F-4"], t2i["half"], t2i["D"], t2i["3"], t2i["bar"], tv2.EOS_ID],
            ],
            dtype=torch.long,
        )
    imgs = torch.rand(2, 3, 64, 64)
    domains = ["printed", "real_hw"]

    dro_u = tv2.VisualGroupDRO()
    dro_c = tv2.VisualGroupDRO()
    # Pre-seed distinct group weights (>1.0 vs <1.0) to exercise non-trivial DRO re-weighting
    dro_u.update(["printed|unknown|unknown|unk", "real_hw|unknown|unknown|unk"], [0.5, 2.0])
    dro_c.update(["printed|unknown|unknown|unk", "real_hw|unknown|unknown|unk"], [0.5, 2.0])

    torch.manual_seed(202)
    losses_u, out_u = tv2.forward_and_loss_v2(
        m_u,
        imgs,
        seq,
        domains=domains,
        g11_visual_group_dro=dro_u,
        g11_visual_group_dro_defer_update=False,
        label_smoothing=0.05,
        logit_z_loss_weight=1e-4,
        chunked_ce_tokens=0,
    )
    assert out_u.get("logits") is not None

    torch.manual_seed(202)
    losses_c, out_c = tv2.forward_and_loss_v2(
        m_c,
        imgs,
        seq,
        domains=domains,
        g11_visual_group_dro=dro_c,
        g11_visual_group_dro_defer_update=False,
        label_smoothing=0.05,
        logit_z_loss_weight=1e-4,
        chunked_ce_tokens=3,
    )
    assert out_c.get("logits") is None, "Group-DRO B>1 must not bypass chunked_ce_tokens"
    assert torch.allclose(losses_c["ce_loss"], losses_u["ce_loss"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(losses_c["logit_z_loss"], losses_u["logit_z_loss"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(losses_c["loss"], losses_u["loss"], atol=1e-5, rtol=1e-5)
    for gkey in dro_u.group_loss_ema:
        assert math.isclose(
            dro_c.group_loss_ema[gkey], dro_u.group_loss_ema[gkey], abs_tol=1e-5
        )

    losses_u["loss"].backward()
    losses_c["loss"].backward()
    assert m_c.lm_head.weight.grad is not None
    assert torch.allclose(
        m_c.lm_head.weight.grad, m_u.lm_head.weight.grad, atol=1e-4, rtol=1e-4
    )


def test_chunked_ce_dual_view_and_combined_no_full_logits() -> None:
    torch.manual_seed(31)
    cfg = _tiny_v2_cfg(bekern_full_mode=True, dropout=0.0, tok_dropout=0.0, rope_jitter=0.0)
    m = UniOMRv2Net(cfg)
    m.train()

    # 1. Exact numeric parity of _chunked_cross_style_logit_kl_from_h vs compute_cross_style_logit_kl
    lm_head = nn.Linear(16, 40)
    ha = torch.randn(1, 13, 16, requires_grad=True)
    hb = torch.randn(1, 13, 16, requires_grad=True)
    mask = torch.tensor([[True] * 10 + [False] * 3])
    kl_full = tv2.compute_cross_style_logit_kl(
        lm_head(ha), lm_head(hb), mask=mask, temp=1.5, stop_grad=True
    )
    kl_chunk = tv2._chunked_cross_style_logit_kl_from_h(
        ha, hb, lm_head, mask=mask, temp=1.5, stop_grad=True, chunk_tokens=4
    )
    assert torch.allclose(kl_chunk, kl_full, atol=1e-5, rtol=1e-5)

    # 2. Combined unlikelihood + g11_dual_view_prob + g11_visual_group_dro B=2 under chunked_ce_tokens=4
    t2i = bekern_full.FULL_TOKEN_TO_ID
    s_full = t2i["<schema:full>"]
    seq = torch.tensor(
        [
            [bekern_full.BOS_ID, s_full, t2i["<staff>"], t2i["quarter"], t2i["C"], t2i["4"], t2i["quarter"], t2i["C"], t2i["4"], t2i["E"], bekern_full.EOS_ID],
            [bekern_full.BOS_ID, s_full, t2i["<staff>"], t2i["quarter"], t2i["D"], t2i["4"], t2i["quarter"], t2i["D"], t2i["4"], t2i["F"], bekern_full.EOS_ID],
        ],
        dtype=torch.long,
    )
    imgs = torch.rand(2, 3, 64, 64)
    dro = tv2.VisualGroupDRO()
    losses, out = tv2.forward_and_loss_v2(
        m,
        imgs,
        seq,
        domains=["printed", "real_hw"],
        unlikelihood_weight=0.5,
        g11_dual_view_prob=1.0,
        g11_dual_view_weight=0.2,
        g11_visual_group_dro=dro,
        chunked_ce_tokens=4,
    )
    assert out.get("logits") is None, "Combined features must not materialize full [B, T, V] logits"
    assert "g11_dual_view_loss" in losses and torch.isfinite(losses["g11_dual_view_loss"])
    assert "unlikelihood_loss" in losses and torch.isfinite(losses["unlikelihood_loss"])
    losses["loss"].backward()
    assert m.lm_head.weight.grad is not None
    assert torch.isfinite(m.lm_head.weight.grad).all()


# ---------------------------------------------------------------------------
# 2. VerticalSpatialLayoutHead training loss wiring
# ---------------------------------------------------------------------------


def test_vertical_spatial_layout_loss_wiring_and_disabled_noop() -> None:
    torch.manual_seed(41)
    parser = tv2.build_arg_parser()
    args_def = parser.parse_args([])
    assert args_def.vertical_spatial_loss_weight == pytest.approx(0.25)
    assert parser.parse_args(["--vertical-spatial-loss-weight", "0.4"]).vertical_spatial_loss_weight == pytest.approx(0.4)

    # Disabled head: zero-cost no-op
    cfg_off = _tiny_v2_cfg(bekern_full_mode=True, use_vertical_spatial_layout_head=False)
    m_off = UniOMRv2Net(cfg_off)
    m_off.train()
    t2i = bekern_full.FULL_TOKEN_TO_ID
    s_full = t2i["<schema:full>"]
    seq = torch.tensor(
        [
            [
                bekern_full.BOS_ID, s_full,
                t2i["<staff-def>"], t2i["<staff-def>"], t2i["<staff-def>"],
                t2i["clef-G-2"], t2i["quarter"], t2i["C"], t2i["4"],
                t2i["<staff>"], t2i["quarter"], t2i["E"], t2i["4"],
                t2i["<staff>"], t2i["quarter"], t2i["G"], t2i["3"], t2i["bar"],
                bekern_full.SYS_ID,
                t2i["quarter"], t2i["D"], t2i["4"],
                t2i["<staff>"], t2i["quarter"], t2i["F"], t2i["4"],
                t2i["<staff>"], t2i["quarter"], t2i["A"], t2i["3"], t2i["bar"],
                bekern_full.EOS_ID,
            ],
            [
                bekern_full.BOS_ID, s_full, bekern_full.EOS_ID,
                *([bekern_full.PAD_ID] * 29),
            ],
        ],
        dtype=torch.long,
    )
    imgs = torch.rand(2, 3, 64, 64)
    losses_off, _ = tv2.forward_and_loss_v2(m_off, imgs, seq, vertical_spatial_loss_weight=0.25)
    assert "vertical_spatial_loss" not in losses_off

    # Enabled head: derives sys_count (2 vs 0), staves_per_sys (3 vs 0), and sys_y_bands from sys_y GT
    cfg_on = _tiny_v2_cfg(bekern_full_mode=True, use_vertical_spatial_layout_head=True)
    m_on = UniOMRv2Net(cfg_on)
    m_on.train()

    # Without any sys_y GT: sys_loss + staves_loss active, bands_loss == 0.0
    losses_no_sy, _ = tv2.forward_and_loss_v2(
        m_on, imgs, seq, use_sys_y_aux=False, vertical_spatial_loss_weight=0.25
    )
    assert "vertical_spatial_loss" in losses_no_sy
    assert float(losses_no_sy["vertical_spatial_sys_loss"].item()) > 0.0
    assert float(losses_no_sy["vertical_spatial_staves_loss"].item()) > 0.0
    assert float(losses_no_sy["vertical_spatial_bands_loss"].item()) == pytest.approx(0.0)

    # With batch sys_y GT (sys_y_norms pairs or sys_y_target): bands_loss > 0 and trains head
    m_on.zero_grad(set_to_none=True)
    losses_sy, _ = tv2.forward_and_loss_v2(
        m_on,
        imgs,
        seq,
        l3_packed={"sys_y_norms": [[(0.15, 0.40), (0.60, 0.85)], []]},
        vertical_spatial_loss_weight=0.5,
    )
    assert float(losses_sy["vertical_spatial_bands_loss"].item()) > 0.0
    losses_sy["loss"].backward()
    assert any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in m_on.vertical_spatial_layout_head.parameters()
    )

    # Direct verification of build_sys_y_bands_targets: class 2 (system), class 1 (gutter), class 0 (margin/NC)
    bands_t, has_b = tv2.build_sys_y_bands_targets(
        n_bins=128,
        sys_count_target=torch.tensor([2.0, 0.0]),
        sys_y_norms=[[(0.20, 0.35), (0.65, 0.80)], None],
    )
    assert has_b is True and bands_t is not None and bands_t.shape == (2, 128)
    assert int(bands_t[0, 5].item()) == 0      # top margin
    assert int(bands_t[0, 35].item()) == 2     # system 0
    assert int(bands_t[0, 64].item()) == 1     # inter-system gutter
    assert int(bands_t[0, 92].item()) == 2     # system 1
    assert int(bands_t[0, 120].item()) == 0    # bottom margin
    assert bool((bands_t[1] == 0).all().item())  # negative control page is all background 0


# ---------------------------------------------------------------------------
# 3. HWM <dir> / accidental / art / dyn recall fixes
# ---------------------------------------------------------------------------


def test_ce_token_weights_alters_and_dir_25x_and_default_unity() -> None:
    tv2._CE_TOKEN_WEIGHT_CACHE.clear()
    # Default 1.0 weights remain strictly all-ones for backward parity
    w_def = tv2.build_ce_token_weights(265)
    assert torch.equal(w_def, torch.ones(265))

    t2i = bekern_full.FULL_TOKEN_TO_ID
    w = tv2.build_ce_token_weights(
        bekern_full.FULL_VOCAB_SIZE,
        state_weight=2.5,
        expr_weight=1.5,
        struct_weight=3.0,
        eos_weight=5.0,
    )
    for tok in ("a-2", "a-1", "a1", "a2", "a0", "<dir>"):
        assert float(w[t2i[tok]].item()) == pytest.approx(2.5), tok
    for tok in ("dyn-f", "dyn-pp", "art-staccatissimo", "art-trill"):
        assert float(w[t2i[tok]].item()) == pytest.approx(1.5), tok


@pytest.mark.parametrize("bekern_full_mode", [True, False])
def test_tok_dropout_and_span_overwrite_protect_alters_dyn_art(
    bekern_full_mode: bool,
) -> None:
    torch.manual_seed(53)
    cfg = _tiny_v2_cfg(
        bekern_full_mode=bekern_full_mode,
        dropout=0.0,
        tok_dropout=1.0,  # maximum rate to guarantee both token & span perturbations fire
        rope_jitter=0.0,
    )
    m = UniOMRv2Net(cfg)
    m.train()

    captured_ids: List[torch.Tensor] = []
    orig_emb = m.tok_emb

    def _capture_hook(_mod: nn.Module, inputs: Tuple[Any, ...], _out: Any) -> None:
        captured_ids.append(inputs[0].detach().clone())

    h = orig_emb.register_forward_hook(_capture_hook)
    try:
        t2i = bekern_full.FULL_TOKEN_TO_ID if bekern_full_mode else data.TOKEN_TO_ID
        bos = bekern_full.BOS_ID if bekern_full_mode else tv2.BOS_ID
        eos = bekern_full.EOS_ID if bekern_full_mode else tv2.EOS_ID
        prot_toks = ["a-2", "a-1", "a1", "a2", "dyn-f", "dyn-p", "art-staccatissimo", "art-trill"]
        body = [
            t2i["quarter"], t2i["C"], t2i["4"], t2i["a-1"],
            t2i["eighth"], t2i["D"], t2i["4"], t2i["a1"],
            t2i["dyn-f"], t2i["half"], t2i["E"], t2i["4"], t2i["a-2"],
            t2i["art-staccatissimo"], t2i["quarter"], t2i["F"], t2i["4"], t2i["a2"],
            t2i["dyn-p"], t2i["art-trill"], t2i["quarter"], t2i["G"], t2i["4"],
        ]
        prefix = [bos, t2i["<schema:full>"]] if bekern_full_mode else [bos]
        seq_row = prefix + body + [eos]
        tgt_in = torch.tensor([seq_row, seq_row], dtype=torch.long)
        imgs = torch.rand(2, 3, 64, 64)
        for _ in range(5):
            captured_ids.clear()
            m(imgs, tgt_in)
            assert len(captured_ids) == 1
            seen = captured_ids[0]
            prot_id_set = {t2i[tk] for tk in prot_toks}
            # Every protected position in tgt_in MUST remain identical in seen
            for pos_idx, orig_tid in enumerate(seq_row):
                if orig_tid in prot_id_set:
                    assert int(seen[0, pos_idx].item()) == orig_tid
                    assert int(seen[1, pos_idx].item()) == orig_tid
    finally:
        h.remove()


def test_text_gate_loss_weight_constant_across_wsd_cooldown() -> None:
    parser = tv2.build_arg_parser()
    args_def = parser.parse_args([])
    assert args_def.text_gate_loss_weight == pytest.approx(0.10)
    assert parser.parse_args(["--text-gate-loss-weight", "0.25"]).text_gate_loss_weight == pytest.approx(0.25)

    for step in (100, 750, 900, 1000):
        sys_s, txt_s = tv2.compute_aux_cooldown_scales(
            step=step,
            total_steps=1000,
            warmup_steps=50,
            schedule="wsd",
            wsd_decay_frac=0.25,
            enabled=True,
        )
        assert txt_s == pytest.approx(1.0)
        if step == 1000:
            assert sys_s == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# 4. Split expr_l3_f1 reward in rlvr_verifier.py
# ---------------------------------------------------------------------------


def test_rlvr_split_expr_music_f1_vs_l3_text_f1() -> None:
    hdr = ["clef-G-2", "key+0", "time-4-4"]
    lyrics = ["<sys_lyr>", "v=1"]
    for k in range(20):
        lyrics.extend([f"@{k}", "lyr-beg" if k % 2 == 0 else "lyr-mid"])
    lyrics.append("</text_span>")

    notes = [
        "voice-1", "dyn-f", "quarter", "C", "4", "art-staccatissimo",
        "hairpin-cresc-start", "quarter", "D", "4", "hairpin-stop",
        "quarter", "E", "4", "quarter", "F", "4", "bar",
        "<dir>", "@0", "dolce", "</text_span>",
    ]
    ref_toks = hdr + notes + lyrics
    # Hypothesis gets ALL 40+ lyric tokens right, but drops ALL closed-set musical expressions
    hyp_drop_music_expr = hdr + [
        "voice-1", "quarter", "C", "4", "quarter", "D", "4",
        "quarter", "E", "4", "quarter", "F", "4", "bar",
    ] + lyrics

    m_f1_exact, has_m = rv.compute_expr_music_f1(ref_toks, ref_toks)
    t_f1_exact, has_t = rv.compute_l3_text_f1(ref_toks, ref_toks)
    assert has_m is True and has_t is True
    assert m_f1_exact == pytest.approx(1.0)
    assert t_f1_exact == pytest.approx(1.0)

    m_f1_drop, has_m2 = rv.compute_expr_music_f1(hyp_drop_music_expr, ref_toks)
    t_f1_drop, has_t2 = rv.compute_l3_text_f1(hyp_drop_music_expr, ref_toks)
    assert has_m2 is True and has_t2 is True
    assert m_f1_drop == pytest.approx(0.0), "Lyric tokens must NOT inflate musical expression F1"
    assert t_f1_drop > 0.90

    # End-to-end score_bekern_rollout exposes split metrics and penalizes dropped expression by >= 0.08
    vocab = sorted(set(ref_toks) | {"<pad>", "<bos>", "<eos>", "<sys>"})
    t2i = {t: i for i, t in enumerate(vocab)}
    id2tok = {i: t for t, i in t2i.items()}
    ref_ids = [t2i[t] for t in ref_toks] + [t2i["<eos>"]]
    hyp_ids = [t2i[t] for t in hyp_drop_music_expr] + [t2i["<eos>"]]

    r_exact, m_exact = rv.score_bekern_rollout(ref_ids, ref_ids, id2tok)
    r_drop, m_drop = rv.score_bekern_rollout(hyp_ids, ref_ids, id2tok)
    assert r_exact == pytest.approx(1.12)
    assert m_exact["expr_music_f1"] == pytest.approx(1.0)
    assert m_exact["l3_text_f1"] == pytest.approx(1.0)
    assert m_drop["expr_music_f1"] == pytest.approx(0.0)
    assert m_drop["l3_text_f1"] > 0.90
    assert (r_exact - r_drop) >= 0.08

    # Negative control metrics include split keys at 0.0
    _, m_nc = rv.score_bekern_rollout([t2i["<eos>"]], [t2i["<eos>"]], id2tok)
    assert m_nc["expr_music_f1"] == 0.0
    assert m_nc["l3_text_f1"] == 0.0
    assert m_nc["has_ref_expr_music"] == 0.0
    assert m_nc["has_ref_l3_text"] == 0.0

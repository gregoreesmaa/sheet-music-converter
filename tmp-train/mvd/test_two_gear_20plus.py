#!/usr/bin/env python3
"""CPU-only unit tests for Phase 1 of the Two-Gear 20+ Staff Resolution Fix:

1. ``decode_two_gear_page`` band scaling under encoder pixel area budget
   (``W_band * H_band <= 1536 * 1536``, ``W_band <= 4096``, ``H_band <= 1280``,
   and ``W_band <= 2496`` whenever ``s_target * W <= 2496``) preserving
   ``effective_sp >= 12.0 px`` per band on a synthetic 52-staff ``2339x3307``
   (``sp_px=7.0``) orchestral page (vs ``3.25 px`` under single-pass ``1536px``).
2. On-demand PyTorch ``ca_xy_stats`` emission (``want_ca_xy_stats=True``, default
   ``False`` for zero overhead) in ``UniOMRv2Net``, ``bar_kv_rewind``, and
   ``eval_uni_suite31`` matching ``band_tiler.py``'s expected shape, dtype,
   page-global coordinate mapping, and token alignment.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import band_tiler
import bar_kv_rewind
import bekern_full
import eval_uni_suite31 as E
import staff_space_norm
import uni_omr_v2


def _make_synthetic_orchestral_page(
    *,
    width: int = 2339,
    height: int = 3307,
    n_staves: int = 52,
    sp_px: float = 7.0,
) -> Image.Image:
    """Render a crisp 52-staff orchestral page with known ``sp_px=7.0`` and notation ink."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    top_margin = 48.0
    bot_margin = 48.0
    pitch = (float(height) - top_margin - bot_margin) / float(max(1, n_staves - 1))
    x_left = int(round(width * 0.08))
    x_right = int(round(width * 0.92))

    # Left system barline spanning all 52 staves
    draw.line(
        [(x_left, int(round(top_margin - 2.0 * sp_px))), (x_left, int(round(top_margin + (n_staves - 1) * pitch + 2.0 * sp_px)))],
        fill=(0, 0, 0),
        width=3,
    )
    for s in range(n_staves):
        cy = top_margin + s * pitch
        for k in (-2, -1, 0, 1, 2):
            y_line = int(round(cy + k * sp_px))
            draw.line([(x_left, y_line), (x_right, y_line)], fill=(0, 0, 0), width=1)
        # Non-horizontal notation ink (noteheads + stems + barlines) so blank-staff gate accepts
        for bx in range(x_left + 120, x_right - 40, 220):
            draw.ellipse(
                [bx - 4, int(round(cy - 3)), bx + 4, int(round(cy + 3))],
                fill=(0, 0, 0),
            )
            draw.line([(bx + 4, int(round(cy))), (bx + 4, int(round(cy - 2.5 * sp_px)))], fill=(0, 0, 0), width=2)
            draw.line(
                [(bx + 80, int(round(cy - 2.0 * sp_px))), (bx + 80, int(round(cy + 2.0 * sp_px)))],
                fill=(0, 0, 0),
                width=2,
            )
    return img


def _make_decode_args(max_dim: int = 1536, *, bar_kv_rewind_flag: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        max_dim=max_dim,
        min_max_dim=0,
        area_budget=False,
        area_budget_max_edge=2048,
        max_len=64,
        use_grammar=False,
        strict_grammar=False,
        use_mtp_spec=False,
        bar_kv_rewind=bar_kv_rewind_flag,
        bar_kv_rewind_beam=2,
        bar_kv_rewind_max_per_page=1,
        bar_kv_rewind_max_bar_toks=32,
        bar_kv_rewind_visual_kl=False,
        rewind_visual_kl_thr=None,
        disable_text_cycle_guard=False,
        enforce_declared_staff_cap=False,
        decode_guard_profile="off",
    )


def _make_tiny_v2(
    *,
    use_diff_cross_attn: bool = True,
    use_yoco_cla: bool = True,
    mtp_k: int = 0,
) -> uni_omr_v2.UniOMRv2Net:
    cfg = uni_omr_v2.UniOMRv2Config(
        backbone_channels=(16, 32, 48, 64),
        d_model=64,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        bekern_full=True,
        max_mem_tokens=64,
        mtp_k=mtp_k,
        use_diff_cross_attn=use_diff_cross_attn,
        use_coordkey_ca=True,
        use_yoco_cla=use_yoco_cla,
        yoco_cross_banks=(0,) if use_yoco_cla else (),
        deepstack_bank_map=(0,) if use_yoco_cla else (),
        use_scale_id_emb=True,
    )
    return uni_omr_v2.UniOMRv2Net(cfg).eval()


def test_52_staff_2339x3307_band_scaler_preserves_high_res(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a 52-staff 2339x3307 (sp=7.0) page, Gear-2 keeps effective_sp >= 12.0 px per band."""
    page_w, page_h = 2339, 3307
    sp_true = 7.0
    img = _make_synthetic_orchestral_page(width=page_w, height=page_h, n_staves=52, sp_px=sp_true)

    sp_est, sp_conf = staff_space_norm.estimate_staff_space_px(img)
    assert sp_conf >= 0.25
    assert abs(sp_est - sp_true) <= 0.6
    single_pass_sp = sp_est * (1536.0 / float(max(page_w, page_h)))
    assert 2.9 <= single_pass_sp <= 3.6, f"Expected ~3.25 px single-pass sp, got {single_pass_sp:.2f}"

    calls: List[Dict[str, Any]] = []
    schema_id = bekern_full.FULL_TOKEN_TO_ID["<schema:full>"]
    part_id = bekern_full.FULL_TOKEN_TO_ID["<part>"]
    sd_id = bekern_full.FULL_TOKEN_TO_ID["<staff-def>"]
    lines_id = bekern_full.FULL_TOKEN_TO_ID["lines-5"]
    clef_id = bekern_full.FULL_TOKEN_TO_ID["clef-G-2"]
    key_id = bekern_full.FULL_TOKEN_TO_ID["key+0"]
    time_id = bekern_full.FULL_TOKEN_TO_ID["time-4-4"]
    br_id = bekern_full.FULL_TOKEN_TO_ID["bar-rest"]
    bar_id = bekern_full.FULL_TOKEN_TO_ID["bar"]
    eos_id = bekern_full.EOS_ID
    bos_id = bekern_full.BOS_ID

    def _fake_decode_single_view(
        *,
        img_t: torch.Tensor,
        aux_out: Optional[Dict[str, Any]] = None,
        scale_id: Optional[Any] = None,
        y_range_norm: Optional[Any] = None,
        want_ca_xy_stats: bool = False,
        **kwargs: Any,
    ):
        _, _, h_b, w_b = img_t.shape
        calls.append(
            {
                "h_band": int(h_b),
                "w_band": int(w_b),
                "scale_id": scale_id,
                "y_range_norm": list(y_range_norm) if y_range_norm is not None else None,
                "want_ca_xy_stats": bool(want_ca_xy_stats),
            }
        )
        seq_ids = [bos_id, schema_id, part_id, sd_id, lines_id, clef_id, key_id, time_id, br_id, bar_id, eos_id]
        seq = torch.tensor([seq_ids], dtype=torch.long)
        if aux_out is not None:
            y_mid = 0.5 * (float(y_range_norm[0]) + float(y_range_norm[1])) if y_range_norm is not None else 0.5
            aux_out["ca_xy_stats"] = torch.tensor(
                [[[0.5, y_mid, 0.02, 0.02]] * (len(seq_ids) - 1)],
                dtype=torch.float32,
            )
        return seq, None, 0.01, -0.1

    monkeypatch.setattr(E, "_decode_single_view", _fake_decode_single_view)

    dummy_cfg = SimpleNamespace(vocab_size=bekern_full.FULL_VOCAB_SIZE)
    res = E.decode_two_gear_page(
        work_rgb=img,
        model=SimpleNamespace(cfg=dummy_cfg),
        cfg=dummy_cfg,
        args=_make_decode_args(1536),
        device=torch.device("cpu"),
        use_bf16=False,
        eos_id=eos_id,
    )

    meta = res["two_gear_meta"]
    assert meta["gear"] == 2
    assert meta["n_bands"] >= 2
    assert len(calls) == meta["n_bands"]

    for c in calls:
        w_b, h_b = c["w_band"], c["h_band"]
        assert w_b <= 4096
        assert h_b <= 1280
        assert w_b * h_b <= 1536 * 1536
        eff_sp = sp_est * (float(w_b) / float(page_w))
        assert eff_sp >= 12.0, f"Band {w_b}x{h_b} crushed sp to {eff_sp:.2f} < 12.0 px"
        assert c["scale_id"] == 1
        assert c["y_range_norm"] is not None and len(c["y_range_norm"]) == 2
        assert 0.0 <= c["y_range_norm"][0] < c["y_range_norm"][1] <= 1.0
        assert c["want_ca_xy_stats"] is True

    assert meta["min_effective_sp"] is not None and meta["min_effective_sp"] >= 12.0


def test_gear2_band_dims_respects_2496_when_feasible() -> None:
    """When s_target * W <= 2496 (e.g. 1654x2339 at sp=10.0), width stays <= 2496."""
    tw, th, eff_s = E.compute_gear2_band_resize_dims(
        1654,
        420,
        sp_px=10.0,
        sp_conf=0.9,
        max_dim=1536,
        max_band_w=4096,
        max_band_h=1280,
    )
    assert tw <= 2496
    assert th <= 1280
    assert tw * th <= 1536 * 1536
    assert 10.0 * eff_s >= 14.0


@pytest.mark.parametrize(
    "use_diff_cross_attn,use_yoco_cla",
    [(True, True), (False, False)],
)
def test_ca_xy_stats_tiny_uni_omr_v2_and_band_tiler_integration(
    use_diff_cross_attn: bool,
    use_yoco_cla: bool,
) -> None:
    """Tiny UniOMRv2Net emits FP32 [1, T, 4] ca_xy_stats only when want_ca_xy_stats=True."""
    torch.manual_seed(7)
    model = _make_tiny_v2(
        use_diff_cross_attn=use_diff_cross_attn,
        use_yoco_cla=use_yoco_cla,
        mtp_k=2,
    )
    img = torch.rand((1, 3, 64, 128), dtype=torch.float32)

    with torch.no_grad():
        y_rng = torch.tensor([0.60, 0.85], dtype=torch.float32)
        sid = torch.tensor([1], dtype=torch.long)
        # Default want_ca_xy_stats=False -> zero ca_xy_stats overhead
        _, _, rinfo_off = model.encode_image(img, return_aux=False, scale_id=sid, y_range_norm=y_rng)
        assert "coord_moments_fg" not in rinfo_off
        seq_off, info_off = model.generate(
            img,
            max_len=6,
            return_info=True,
            scale_id=sid,
            y_range_norm=y_rng,
        )
        assert "ca_xy_stats" not in info_off

        # Enabled want_ca_xy_stats=True with Gear-2 y_range_norm=[0.60, 0.85]
        seq_on, info_on = model.generate(
            img,
            max_len=6,
            return_info=True,
            scale_id=sid,
            y_range_norm=y_rng,
            want_ca_xy_stats=True,
        )

    assert torch.equal(seq_off, seq_on)
    ca = info_on.get("ca_xy_stats")
    assert isinstance(ca, torch.Tensor)
    assert ca.dtype == torch.float32
    assert ca.shape == (1, int(seq_on.shape[1]) - 1, 4)
    assert torch.isfinite(ca).all()
    # E_x in [0, 1], E_y strictly inside band y_range_norm [0.60, 0.85] (fg-masked, zero bg pull!)
    assert bool((ca[..., 0] >= -1e-5).all() and (ca[..., 0] <= 1.0 + 1e-5).all())
    assert bool((ca[..., 1] >= 0.60 - 1e-5).all() and (ca[..., 1] <= 0.85 + 1e-5).all())
    assert bool((ca[..., 2:] >= 0.0).all())

    # Verify generate_mtp_spec and bar_kv_rewind forward ca_xy_stats cleanly
    with torch.no_grad():
        seq_mtp, mtp_stats = E.generate_mtp_spec(
            model,
            img,
            max_len=6,
            use_grammar=False,
            return_stats=True,
            scale_id=1,
            y_range_norm=[0.60, 0.85],
            want_ca_xy_stats=True,
        )
        rw_cfg = bar_kv_rewind.BarRewindConfig(enabled=False)
        seq_rw, rw_stats = bar_kv_rewind.generate_with_bar_kv_rewind(
            model,
            img,
            max_len=6,
            cfg=rw_cfg,
            use_grammar=False,
            scale_id=1,
            y_range_norm=[0.60, 0.85],
            want_ca_xy_stats=True,
        )
    assert torch.equal(seq_mtp, seq_on)
    assert torch.equal(seq_rw, seq_on)
    ca_mtp = mtp_stats["router_info"]["ca_xy_stats"]
    ca_rw = rw_stats["router_info"]["ca_xy_stats"]
    assert ca_mtp.shape == (1, int(seq_mtp.shape[1]) - 1, 4)
    assert ca_rw.shape == (1, int(seq_rw.shape[1]) - 1, 4)
    assert torch.allclose(ca_mtp, ca, atol=1e-4)
    assert torch.allclose(ca_rw, ca, atol=1e-4)

    # Verify _align_ca_xy_stats_to_decoded_tokens & band_tiler.stitch_mode_b_bands consumption
    sys_tok = "<part> <staff-def> lines-5 clef-G-2 key+0 time-4-4 whole C 4 bar"
    t2i = bekern_full.FULL_TOKEN_TO_ID
    seq_ids_b0 = [bekern_full.BOS_ID, t2i["<schema:full>"]] + [t2i[t] for t in sys_tok.split()] + [bekern_full.EOS_ID]
    raw_ca_b0 = torch.tensor([[[0.5, 0.25, 0.01, 0.02]] * (len(seq_ids_b0) - 1)], dtype=torch.float32)
    b0_toks = E.decode_uni_compat(seq_ids_b0, vocab_size=bekern_full.FULL_VOCAB_SIZE, skip_special=True)
    aligned_b0 = E._align_ca_xy_stats_to_decoded_tokens(
        seq_ids_b0, raw_ca_b0, b0_toks, vocab_size=bekern_full.FULL_VOCAB_SIZE
    )
    assert aligned_b0 is not None and len(aligned_b0) == len(b0_toks)

    raw_ca_b1 = torch.tensor([[[0.5, 0.75, 0.01, 0.02]] * (len(seq_ids_b0) - 1)], dtype=torch.float32)
    aligned_b1 = E._align_ca_xy_stats_to_decoded_tokens(
        seq_ids_b0, raw_ca_b1, b0_toks, vocab_size=bekern_full.FULL_VOCAB_SIZE
    )
    stitched = band_tiler.stitch_mode_b_bands(
        [
            {"tokens": b0_toks, "y0": 0, "y1": 1220, "page_h": 2400, "ca_xy_stats": aligned_b0},
            {"tokens": b0_toks, "y0": 1150, "y1": 2400, "page_h": 2400, "ca_xy_stats": aligned_b1},
        ]
    )
    assert stitched.count("<sys>") == 1  # 2 distinct systems preserved (0 strophic deletions)


def test_align_ca_xy_stats_handles_bekern_full_text_span_expansion() -> None:
    """_align_ca_xy_stats_to_decoded_tokens preserves 1-to-1 length when <part_name> / <tempo> expand."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    seq_ids = [
        bekern_full.BOS_ID,
        t2i["<schema:full>"],
        t2i["<part>"],
        t2i["<part_name>"],
        t2i["</text_span>"],
        t2i["<staff-def>"],
        t2i["lines-5"],
        t2i["clef-G-2"],
        t2i["key+0"],
        t2i["time-4-4"],
        t2i["whole"],
        t2i["C"],
        t2i["4"],
        t2i["bar"],
        t2i["<tempo>"],
        t2i["</text_span>"],
        bekern_full.EOS_ID,
    ]
    text_spans = [list(b"Solo Violin"), list(b"Allegro ma non troppo")]
    decoded = E.decode_uni_compat(
        seq_ids,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        skip_special=True,
        text_spans=text_spans,
    )
    raw_ca = torch.tensor(
        [[[float(k) / 20.0, 0.4, 0.01, 0.01] for k in range(len(seq_ids) - 1)]],
        dtype=torch.float32,
    )
    aligned = E._align_ca_xy_stats_to_decoded_tokens(
        seq_ids,
        raw_ca,
        decoded,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        text_spans=text_spans,
    )
    assert aligned is not None
    assert len(aligned) == len(decoded)
    bar_idx = decoded.index("bar")
    assert abs(aligned[bar_idx][0] - (12.0 / 20.0)) < 1e-6

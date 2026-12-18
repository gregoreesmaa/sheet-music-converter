#!/usr/bin/env python3
"""CPU-only unit tests for Wave-2 Item 3:

1. ``decode_two_gear_page(..., use_thumb_kv=True)`` encodes ``Thumb`` (``<= 512x512``,
   ``scale_id=0``, ``k_cap <= 512``) ONCE per page and prepends ``Thumb`` memory tokens
   onto each Gear-2 band (``scale_id=1``) keeping total ``<= max_mem_tokens``, with
   ``m=0.0`` on Thumb tokens in ``coord_moments_fg`` so ``ca_xy_stats`` stays
   foreground-band-only, plus clean fallback on mock/legacy models.
2. Dynamic WebGPU ``UniOMRv2EncoderONNX.forward`` accepts optional ``content_hw_px``
   and ``y_range_norm`` (with PyTorch & ORT opset-19 parity), and
   ``export_v2_bundle`` defaults ``use_chunked_sdpa=True`` (``chunked_sdpa_q=256``).
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from PIL import Image, ImageDraw

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bekern_full
import eval_uni_suite31 as E
import export_uni_v2_onnx as exp
from prose_layout_head import PROSE_CLASSES
import uni_omr_v2


def _make_synthetic_multi_band_page(
    *,
    width: int = 1200,
    height: int = 2000,
    n_staves: int = 28,
    sp_px: float = 7.0,
) -> Image.Image:
    """Render a crisp 28-staff orchestral page that plans >= 2 Gear-2 bands."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    top_margin = 48.0
    bot_margin = 48.0
    pitch = (float(height) - top_margin - bot_margin) / float(max(1, n_staves - 1))
    x_left = int(round(width * 0.08))
    x_right = int(round(width * 0.92))
    draw.line(
        [
            (x_left, int(round(top_margin - 2.0 * sp_px))),
            (x_left, int(round(top_margin + (n_staves - 1) * pitch + 2.0 * sp_px))),
        ],
        fill=(0, 0, 0),
        width=3,
    )
    for s in range(n_staves):
        cy = top_margin + s * pitch
        for k in (-2, -1, 0, 1, 2):
            y_line = int(round(cy + k * sp_px))
            draw.line([(x_left, y_line), (x_right, y_line)], fill=(0, 0, 0), width=1)
        for bx in range(x_left + 100, x_right - 40, 200):
            draw.ellipse([bx - 4, int(round(cy - 3)), bx + 4, int(round(cy + 3))], fill=(0, 0, 0))
            draw.line([(bx + 4, int(round(cy))), (bx + 4, int(round(cy - 2.5 * sp_px)))], fill=(0, 0, 0), width=2)
    return img


def _make_decode_args(max_dim: int = 1536, max_len: int = 4) -> argparse.Namespace:
    return argparse.Namespace(
        max_dim=max_dim,
        min_max_dim=0,
        area_budget=False,
        area_budget_max_edge=2048,
        max_len=max_len,
        use_grammar=False,
        strict_grammar=False,
        use_mtp_spec=False,
        bar_kv_rewind=False,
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
    max_mem_tokens: int = 64,
    use_query_spatial_bias: bool = False,
    use_prose_layout_head: bool = False,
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
        max_mem_tokens=max_mem_tokens,
        mtp_k=2,
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        coord_dim=16,
        use_yoco_cla=True,
        yoco_cross_banks=(0,),
        deepstack_bank_map=(0,),
        use_scale_id_emb=True,
        use_query_spatial_bias=use_query_spatial_bias,
        use_prose_layout_head=use_prose_layout_head,
    )
    return uni_omr_v2.UniOMRv2Net(cfg).eval()


def test_decode_two_gear_page_thumb_kv_once_per_page_and_fg_only_ca_xy_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Thumb (scale_id=0) is encoded once and prepended to each Gear-2 band (scale_id=1) with fg-only ca_xy_stats."""
    torch.manual_seed(11)
    model = _make_tiny_v2(max_mem_tokens=64)
    img = _make_synthetic_multi_band_page(width=1200, height=2000, n_staves=28, sp_px=7.0)

    encode_calls: List[Dict[str, Any]] = []
    orig_encode = model.encode_image

    def _spy_encode(images: torch.Tensor, **kwargs: Any):
        sid = kwargs.get("scale_id")
        sid_val = int(sid.reshape(-1)[0].item()) if isinstance(sid, torch.Tensor) else sid
        yr = kwargs.get("y_range_norm")
        yr_val = yr.detach().cpu().tolist() if isinstance(yr, torch.Tensor) else yr
        out = orig_encode(images, **kwargs)
        mem_levels, _, rinfo = out
        k_len = int(mem_levels[-1].shape[1])
        encode_calls.append(
            {
                "hw": (int(images.shape[2]), int(images.shape[3])),
                "scale_id": sid_val,
                "y_range_norm": yr_val,
                "want_ca_xy_stats": bool(kwargs.get("want_ca_xy_stats", False)),
                "k_len": k_len,
                "router_max_mem": int(model.encoder.router.max_mem_tokens),
                "has_coord_moments_fg": "coord_moments_fg" in rinfo,
            }
        )
        return out

    monkeypatch.setattr(model, "encode_image", _spy_encode)

    fused_records: List[Dict[str, Any]] = []
    orig_compat = E._encode_image_compat

    def _spy_compat(m: Any, images: torch.Tensor, **kwargs: Any):
        mem, aux, rinfo = orig_compat(m, images, **kwargs)
        if rinfo.get("used_thumb_kv"):
            fused_records.append(
                {
                    "mem_len": int(mem[-1].shape[1]) if isinstance(mem, tuple) else int(mem.shape[1]),
                    "coord_feat_len": int(rinfo["coord_feat"].shape[1]) if "coord_feat" in rinfo else None,
                    "coords_page_shape": tuple(rinfo["routed_coords_page"].shape),
                    "valid_mask": rinfo["enc_valid_mask"].detach().clone(),
                    "coord_moments_fg": rinfo["coord_moments_fg"].detach().clone(),
                    "k_thumb": int(rinfo["k_thumb"]),
                    "k_band": int(rinfo["k_band"]),
                    "y_range_norm": list(kwargs["y_range_norm"]),
                }
            )
        return mem, aux, rinfo

    monkeypatch.setattr(E, "_encode_image_compat", _spy_compat)

    precompute_lens: List[int] = []
    orig_precompute = model.precompute_cross_kv

    def _spy_precompute(mem_levels: Any, coord_feat: Optional[torch.Tensor] = None, **kwargs: Any):
        k_m = int(mem_levels[-1].shape[1]) if isinstance(mem_levels, (tuple, list)) else int(mem_levels.shape[1])
        assert coord_feat is not None and int(coord_feat.shape[1]) == k_m
        precompute_lens.append(k_m)
        return orig_precompute(mem_levels, coord_feat=coord_feat, **kwargs)

    monkeypatch.setattr(model, "precompute_cross_kv", _spy_precompute)

    band_ca_stats: List[Dict[str, Any]] = []
    orig_align = E._align_ca_xy_stats_to_decoded_tokens

    def _spy_align(seq_ids: Any, ca_xy_stats: Any, decoded_toks: Any, **kwargs: Any):
        if isinstance(ca_xy_stats, torch.Tensor):
            band_ca_stats.append({"ca": ca_xy_stats.detach().clone()})
        return orig_align(seq_ids, ca_xy_stats, decoded_toks, **kwargs)

    monkeypatch.setattr(E, "_align_ca_xy_stats_to_decoded_tokens", _spy_align)

    res = E.decode_two_gear_page(
        work_rgb=img,
        model=model,
        cfg=model.cfg,
        args=_make_decode_args(max_dim=1536, max_len=4),
        device=torch.device("cpu"),
        use_bf16=False,
        eos_id=bekern_full.EOS_ID,
        use_thumb_kv=True,
    )

    meta = res["two_gear_meta"]
    n_bands = int(meta["n_bands"])
    assert meta["gear"] == 2
    assert n_bands >= 2
    assert meta["used_thumb_kv"] is True
    assert meta["thumb_k_tokens"] > 0

    # Thumb encoded ONCE with <= 512x512, scale_id=0, k <= 512; each band encoded once with scale_id=1.
    thumb_calls = [c for c in encode_calls if c["scale_id"] == 0]
    band_calls = [c for c in encode_calls if c["scale_id"] == 1]
    assert len(thumb_calls) == 1
    assert len(band_calls) == n_bands
    assert max(thumb_calls[0]["hw"]) <= 512
    assert thumb_calls[0]["k_len"] <= 512
    assert thumb_calls[0]["k_len"] == meta["thumb_k_tokens"]
    # Router max_mem_tokens must be restored cleanly after decode_two_gear_page.
    assert int(model.encoder.router.max_mem_tokens) == 64

    assert len(fused_records) == n_bands
    assert len(precompute_lens) == n_bands
    for rec, pre_len, ca_rec in zip(fused_records, precompute_lens, band_ca_stats):
        k_t = rec["k_thumb"]
        k_b = rec["k_band"]
        assert k_t == thumb_calls[0]["k_len"]
        assert rec["mem_len"] == k_t + k_b <= 64
        assert pre_len == k_t + k_b
        assert rec["coord_feat_len"] == k_t + k_b
        assert rec["coords_page_shape"] == (1, k_t + k_b, 2)
        assert rec["valid_mask"].shape == (1, k_t + k_b)
        assert bool(rec["valid_mask"].all().item())

        cm = rec["coord_moments_fg"]
        assert cm.shape == (1, k_t + k_b, 5)
        # Thumb slots MUST have m=0.0 (and zeroed moments) so ca_xy_stats ignores Thumb tokens.
        assert torch.equal(cm[:, :k_t, :], torch.zeros((1, k_t, 5), dtype=cm.dtype))
        assert float(cm[:, k_t:, 4].sum().item()) > 0.0

        # Verify ca_xy_stats E_y stays strictly inside this band's y_range_norm [y0, y1]!
        y0, y1 = rec["y_range_norm"]
        ca_t = ca_rec["ca"]
        assert torch.isfinite(ca_t).all()
        assert bool((ca_t[..., 1] >= y0 - 1e-5).all() and (ca_t[..., 1] <= y1 + 1e-5).all())


def test_decode_two_gear_page_thumb_kv_disabled_and_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """use_thumb_kv=False skips Thumb encoding, and legacy models without scale_id fall back cleanly."""
    img = _make_synthetic_multi_band_page(width=1200, height=2000, n_staves=28, sp_px=7.0)

    # 1. Explicit opt-out: use_thumb_kv=False
    torch.manual_seed(17)
    model = _make_tiny_v2(max_mem_tokens=64)
    seen_scale_ids: List[Any] = []
    orig_encode = model.encode_image

    def _spy_encode(images: torch.Tensor, **kwargs: Any):
        sid = kwargs.get("scale_id")
        seen_scale_ids.append(int(sid.reshape(-1)[0].item()) if isinstance(sid, torch.Tensor) else sid)
        return orig_encode(images, **kwargs)

    monkeypatch.setattr(model, "encode_image", _spy_encode)
    res_off = E.decode_two_gear_page(
        work_rgb=img,
        model=model,
        cfg=model.cfg,
        args=_make_decode_args(max_dim=1536, max_len=3),
        device=torch.device("cpu"),
        use_bf16=False,
        eos_id=bekern_full.EOS_ID,
        use_thumb_kv=False,
    )
    assert res_off["two_gear_meta"]["gear"] == 2
    assert res_off["two_gear_meta"]["used_thumb_kv"] is False
    assert res_off["two_gear_meta"]["thumb_k_tokens"] == 0
    assert 0 not in seen_scale_ids
    assert all(s == 1 for s in seen_scale_ids)

    # 2. Legacy model whose encode_image rejects scale_id -> clean fallback to band-only memory
    class _LegacyModel:
        def __init__(self) -> None:
            self.cfg = SimpleNamespace(vocab_size=bekern_full.FULL_VOCAB_SIZE, max_mem_tokens=64)
            self.encode_calls = 0

        def encode_image(self, images: torch.Tensor, keep_ratio_override: Optional[float] = None, return_aux: bool = False):
            self.encode_calls += 1
            mem = torch.zeros((1, 8, 16), dtype=torch.float32)
            return mem, {}, {"n_out": 8}

        def precompute_cross_kv(self, mem: Any, coord_feat: Optional[torch.Tensor] = None, static_self_kv_capacity: Optional[int] = None):
            return [(None, (mem, mem))]

        def decode_tokens(self, tgt_ids: torch.Tensor, **kwargs: Any):
            b, t = tgt_ids.shape
            logits = torch.full((b, t, bekern_full.FULL_VOCAB_SIZE), -10.0, dtype=torch.float32)
            logits[:, :, bekern_full.EOS_ID] = 10.0
            return logits, [], kwargs.get("past_kvs")

    legacy = _LegacyModel()
    res_leg = E.decode_two_gear_page(
        work_rgb=img,
        model=legacy,
        cfg=legacy.cfg,
        args=_make_decode_args(max_dim=1536, max_len=3),
        device=torch.device("cpu"),
        use_bf16=False,
        eos_id=bekern_full.EOS_ID,
        use_thumb_kv=True,
    )
    assert res_leg["two_gear_meta"]["gear"] == 2
    assert res_leg["two_gear_meta"]["used_thumb_kv"] is False
    assert res_leg["two_gear_meta"]["thumb_k_tokens"] == 0
    assert legacy.encode_calls == res_leg["two_gear_meta"]["n_bands"]


def test_uni_omr_v2_encoder_onnx_accepts_content_hw_px_and_y_range_norm(tmp_path: Path) -> None:
    """Dynamic UniOMRv2EncoderONNX accepts optional content_hw_px and y_range_norm with ORT opset-19 parity."""
    torch.manual_seed(29)
    model = _make_tiny_v2(
        max_mem_tokens=64,
        use_query_spatial_bias=True,
        use_prose_layout_head=True,
    )
    enc_wrap = exp.UniOMRv2EncoderONNX(model, use_chunked_sdpa=True, attn_chunk_q=16).eval()

    img_unpadded = torch.rand(1, 3, 96, 128, dtype=torch.float32)
    img_padded = torch.ones(1, 3, 128, 192, dtype=torch.float32)
    img_padded[:, :, :96, :128] = img_unpadded

    sid = torch.tensor([1], dtype=torch.long)
    chw = torch.tensor([[96, 128]], dtype=torch.int32)
    yr_a = torch.tensor([0.10, 0.35], dtype=torch.float32)
    yr_b = torch.tensor([0.60, 0.85], dtype=torch.float32)

    with torch.no_grad():
        outs_a = enc_wrap(img_padded, scale_id=sid, content_hw_px=chw, y_range_norm=yr_a)
        outs_b = enc_wrap(img_padded, scale_id=sid, content_hw_px=chw, y_range_norm=yr_b)

    # Verify prose_layout_head outputs respect content_hw_px (masked beyond 96x128 -> /8 grid 12x16)
    # Output layout: cross_k_0..L-1, cross_v_0..L-1, [sys_count_pred], prose_heatmap, prose_boxes_norm, prose_orient_logits, mem_y_norm
    n_dec = int(model.cfg.n_dec_layers)
    has_sc = enc_wrap.sys_count_head is not None
    extra_base = 2 * n_dec + (1 if has_sc else 0)
    prose_hm_idx = extra_base
    prose_box_idx = extra_base + 1
    mem_y_idx = extra_base + 3
    hm = outs_b[prose_hm_idx]
    boxes = outs_b[prose_box_idx]
    mem_y_a = outs_a[mem_y_idx]
    mem_y_b = outs_b[mem_y_idx]

    assert hm.shape == (1, len(PROSE_CLASSES), 16, 24)
    assert torch.allclose(hm[:, :, 12:, :], torch.full_like(hm[:, :, 12:, :], -1e4), atol=1e-1)
    assert torch.allclose(hm[:, :, :, 16:], torch.full_like(hm[:, :, :, 16:], -1e4), atol=1e-1)
    assert torch.allclose(boxes[:, 12:, :, :], torch.zeros_like(boxes[:, 12:, :, :]), atol=1e-5)
    assert torch.allclose(boxes[:, :, 16:, :], torch.zeros_like(boxes[:, :, 16:, :]), atol=1e-5)

    # Verify y_range_norm maps mem_y_norm strictly into [y0, y1] and changes cross-KV
    assert bool((mem_y_a >= 0.10 - 1e-5).all() and (mem_y_a <= 0.35 + 1e-5).all())
    assert bool((mem_y_b >= 0.60 - 1e-5).all() and (mem_y_b <= 0.85 + 1e-5).all())
    assert float((outs_a[0] - outs_b[0]).abs().max().item()) > 1e-3

    # Verify unpadded PyTorch encode_image parity with y_range_norm
    with torch.no_grad():
        outs_unpad = enc_wrap(
            img_unpadded,
            scale_id=sid,
            content_hw_px=torch.tensor([[96, 128]], dtype=torch.int32),
            y_range_norm=yr_b,
        )
        pt_mem, _, pt_rinfo = model.encode_image(img_unpadded, scale_id=sid, y_range_norm=yr_b)
        pt_kvs = model.precompute_cross_kv(pt_mem, coord_feat=pt_rinfo.get("coord_feat"))
        # YOCO dict cache stores cross_banks; check bank 0 matches cross_k_0 / cross_v_0
        pt_ck0, pt_cv0 = pt_kvs["cross_banks"][0]
    assert torch.allclose(outs_unpad[0], pt_ck0, atol=1e-4, rtol=1e-4)
    assert torch.allclose(outs_unpad[n_dec], pt_cv0, atol=1e-4, rtol=1e-4)

    # Export to opset-19 ONNX with optional content_hw_px & y_range_norm and run ORT parity
    onnx_path = tmp_path / "wg_gear2_enc.onnx"
    in_names = ["image", "scale_id", "content_hw_px", "y_range_norm"]
    out_names = (
        [f"cross_k_{i}" for i in range(n_dec)]
        + [f"cross_v_{i}" for i in range(n_dec)]
        + (["sys_count_pred"] if has_sc else [])
        + list(exp.PROSE_LAYOUT_OUTPUT_NAMES)
        + ["mem_y_norm"]
    )
    dyn_axes = {
        "image": {2: "height", 3: "width"},
        **{f"cross_k_{i}": {2: "n_mem"} for i in range(n_dec)},
        **{f"cross_v_{i}": {2: "n_mem"} for i in range(n_dec)},
        "prose_heatmap": {2: "h8", 3: "w8"},
        "prose_boxes_norm": {1: "h8", 2: "w8"},
        "prose_orient_logits": {1: "h8", 2: "w8"},
        "mem_y_norm": {1: "n_mem"},
    }
    with torch.no_grad():
        torch.onnx.export(
            enc_wrap,
            (img_padded, sid, chw, yr_b),
            str(onnx_path),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes=dyn_axes,
            opset_version=19,
            do_constant_folding=True,
            dynamo=False,
        )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(
        None,
        {
            "image": img_padded.numpy(),
            "scale_id": sid.numpy().astype(np.int64),
            "content_hw_px": chw.numpy().astype(np.int32),
            "y_range_norm": yr_b.numpy().astype(np.float32),
        },
    )
    for pt_t, ort_arr in zip(outs_b, ort_outs):
        np.testing.assert_allclose(pt_t.numpy(), ort_arr, atol=1e-4, rtol=1e-4)


def test_export_v2_bundle_defaults_use_chunked_sdpa_true(tmp_path: Path) -> None:
    """export_v2_bundle defaults use_chunked_sdpa=True (chunked_sdpa_q=256 + Loop op in WebGPU encoder)."""
    sig = inspect.signature(exp.export_v2_bundle)
    assert sig.parameters["use_chunked_sdpa"].default is True

    _, cfg = exp.build_tiny_test_model(seed=91)
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    ckpt_path = tmp_path / "tiny_bundle.pt"
    torch.save({"model": model.state_dict(), "config": cfg}, ckpt_path)

    out_dir = tmp_path / "bundle_default_chunked"
    manifest = exp.export_v2_bundle(
        ckpt_path=ckpt_path,
        out_dir=out_dir,
        targets=("webgpu",),
        opset_webgpu=19,
        dummy_hw=(64, 64),
    )
    assert manifest["targets"]["webgpu"]["chunked_sdpa_q"] == 256
    wg_enc = onnx.load(str(out_dir / manifest["targets"]["webgpu"]["encoder_file"]), load_external_data=False)
    op_types = {n.op_type for n in wg_enc.graph.node}
    assert "Loop" in op_types

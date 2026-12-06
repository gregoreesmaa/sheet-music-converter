"""Standalone ONNX exporter for the UniOMR v2 Layer-3 UTF-8 text decoder (`text_decoder_step.onnx`).

Exports the byte-level Layer-3 text decoder path of ``UniOMRv2Net`` (using
``tok_emb_text``, shared ``dec_layers`` + ``dec_norm``, and ``lm_head_text``)
with exact KV-cache tensor naming matching ``export_uni_v2_onnx.py`` so the
browser WebUI runtime (``web/text_decoder_runtime.js`` / ``web/worker.js``)
can seamlessly branch from the live music-stream KV cache into UTF-8 byte
decoding inside ``<part_name>``, ``<harm>``, ``<dir>``, ``<tempo>``, ``<reh>``,
``<fb>``, and ``<sys_lyr>`` spans.

Inputs (matching ``UniOMRv2DecoderDynamicONNX``):
  - ``text_tok_id``: int64 ``(1, T)`` (typically ``T=1``; starts with ``TEXT_BOS_ID=256``)
  - ``step_pos``: int64 ``(1,)`` (slices ``past_k/v[:, :, :step_pos, :]`` on-device)
  - ``past_k_0..L-1``, ``past_v_0..L-1``: float32 ``(1, self_kv_heads, past_len, head_dim)``
  - ``cross_k_0..L-1``, ``cross_v_0..L-1``: float32 ``(1, cross_kv_heads, n_mem, head_dim)``

Outputs:
  - ``text_logits``: float32 ``(1, T, text_vocab_size)`` (``text_vocab_size = 259``)
  - ``next_text_emb``: float32 ``(1, T, d_model)`` (post-``dec_norm`` hidden state)
  - ``present_k_0..L-1``, ``present_v_0..L-1``: float32 ``(1, self_kv_heads, step_pos + T, head_dim)``

Supports FP32, mixed FP16 (WebGPU/CPU), dynamic INT8 (CPU), and opset-17
DequantizeLinear INT8 (WebGPU/NPU), plus exact step-by-step parity checks
against PyTorch ``UniOMRv2Net._decode_tokens_impl(..., use_text_emb=True)``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full
import export_uni_v2_onnx as v2_export
import uni_omr_v2


class UniOMRv2TextDecoderDynamicONNX(nn.Module):
    """Variable-T GQA/YOCO-CLA KV-cached Layer-3 UTF-8 text decoder step.

    Mirrors ``UniOMRv2Net._decode_tokens_impl(..., use_text_emb=True)`` and
    ``UniOMRv2DecoderDynamicONNX`` tensor conventions 1:1.
    """

    def __init__(self, model: uni_omr_v2.UniOMRv2Net) -> None:
        super().__init__()
        v2_export._assert_no_unsupported_iter15_flags(model.cfg)
        if model.tok_emb_text is None or model.lm_head_text is None:
            raise ValueError(
                "UniOMRv2Net does not have Layer-3 text head "
                "(requires bekern_full=True with tok_emb_text & lm_head_text)."
            )

        self.d_model = int(model.cfg.d_model)
        self.n_heads = int(model.cfg.n_heads)
        self.n_kv_heads = int(model.cfg.n_kv_heads)
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = self.d_model // self.n_heads
        self.n_dec_layers = int(model.cfg.n_dec_layers)
        self.irope_nope_every = int(model.cfg.irope_nope_every)
        self.text_vocab_size = int(model.lm_head_text.out_features)

        # YOCO-CLA bank routing (heterogeneous self/cross head counts).
        self.use_yoco = bool(model.cfg.use_yoco_cla)
        self.self_kv_heads = v2_export._yoco_self_kv_heads(model.cfg)
        self.cross_kv_heads = v2_export._yoco_cross_kv_heads(model.cfg)
        self.n_rep_self = self.n_heads // self.self_kv_heads
        self.n_rep_cross = self.n_heads // self.cross_kv_heads
        if self.use_yoco:
            self.cross_bank_of_layer = tuple(model._cross_bank_of_layer)
            self.yoco_cross_banks = tuple(model.yoco_cross_banks)
            self.n_self_banks = int(model._n_self_banks)
        else:
            self.cross_bank_of_layer = ()
            self.yoco_cross_banks = ()
            self.n_self_banks = int(model.cfg.n_dec_layers)

        self.tok_emb_text = model.tok_emb_text
        self.dec_layers = model.dec_layers
        self.dec_norm = model.dec_norm
        self.lm_head_text = model.lm_head_text

        self.use_diff_attn = bool(model.cfg.use_diff_cross_attn)
        self.use_coordkey = bool(model.cfg.use_coordkey_ca)
        self.use_xattn_branch = (
            self.use_diff_attn
            or self.use_coordkey
            or int(model.cfg.mode_gate_layers) > 0
            or bool(model.cfg.use_quantvla_head_temp)
        )
        self.register_buffer(
            "rope1d_inv_freq",
            model.rope1d.inv_freq.detach().clone().to(torch.float32),
            persistent=False,
        )

    def _forward_yoco(
        self,
        x: torch.Tensor,
        t_len: int,
        pos0: torch.Tensor,
        cos1d: torch.Tensor,
        sin1d: torch.Tensor,
        causal_bias: torch.Tensor,
        past_ks: Sequence[torch.Tensor],
        past_vs: Sequence[torch.Tensor],
        cross_ks: Sequence[torch.Tensor],
        cross_vs: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:
        L = self.n_dec_layers
        bank_past_k = [past_ks[2 * bi] for bi in range(self.n_self_banks)]
        bank_past_v = [past_vs[2 * bi] for bi in range(self.n_self_banks)]
        bank_cons_k = [past_ks[2 * bi + 1] if 2 * bi + 1 < L else None for bi in range(self.n_self_banks)]
        bank_cons_v = [past_vs[2 * bi + 1] if 2 * bi + 1 < L else None for bi in range(self.n_self_banks)]
        bank_cur_k: List[Optional[torch.Tensor]] = [None] * self.n_self_banks
        bank_cur_v: List[Optional[torch.Tensor]] = [None] * self.n_self_banks
        keep_prod = (pos0 >= 0).view(1, 1, 1, 1)
        self_v0: Optional[torch.Tensor] = None

        present_ks: List[torch.Tensor] = [past_ks[0]] * L
        present_vs: List[torch.Tensor] = [past_vs[0]] * L

        for idx, layer in enumerate(self.dec_layers):
            bi = idx // 2
            h = v2_export._rms_norm_onnx(x, layer.norm1.weight, layer.norm1.eps)
            sa = layer.self_attn
            q = v2_export._rms_norm_onnx(
                sa.q_proj(h).reshape(1, t_len, self.n_heads, self.head_dim),
                sa.q_norm.weight,
                sa.q_norm.eps,
            ).transpose(1, 2)
            if layer.owns_self_kv:
                k = v2_export._rms_norm_onnx(
                    sa.k_proj(h).reshape(1, t_len, self.self_kv_heads, self.head_dim),
                    sa.k_norm.weight,
                    sa.k_norm.eps,
                ).transpose(1, 2)
                v = sa.v_proj(h).reshape(1, t_len, self.self_kv_heads, self.head_dim).transpose(1, 2)
                if bool(getattr(sa, "use_v_res", False)) and self_v0 is not None:
                    g = torch.sigmoid(sa.v_res_alpha).to(v.dtype)
                    v = (1.0 - g) * v + g * self_v0
                if bool(getattr(layer, "use_rope", True)):
                    q, k = v2_export._apply_rope(q, k, cos1d, sin1d)
                sa_ht = getattr(sa, "head_temp", None)
                if sa_ht is not None:
                    q = q * sa_ht.to(q.dtype)
                prod_k = bank_past_k[bi][:, :, :pos0, :]
                prod_v = bank_past_v[bi][:, :, :pos0, :]
                k_cat = torch.cat([prod_k, k], dim=2)
                v_cat = torch.cat([prod_v, v], dim=2)
                if bank_cons_k[bi] is not None and bank_cons_v[bi] is not None:
                    k_cat_cons = torch.cat([bank_cons_k[bi][:, :, :pos0, :], k], dim=2)
                    v_cat_cons = torch.cat([bank_cons_v[bi][:, :, :pos0, :], v], dim=2)
                    k_cat = torch.where(keep_prod, k_cat, k_cat_cons)
                    v_cat = torch.where(keep_prod, v_cat, v_cat_cons)
                bank_cur_k[bi] = k_cat
                bank_cur_v[bi] = v_cat
                if idx == 0:
                    self_v0 = v
            else:
                if bool(getattr(layer, "use_rope", True)):
                    q = v2_export._apply_rope_single_onnx(q, cos1d, sin1d)
                sa_ht = getattr(sa, "head_temp", None)
                if sa_ht is not None:
                    q = q * sa_ht.to(q.dtype)
                assert bank_cur_k[bi] is not None and bank_cur_v[bi] is not None
                k_cat = bank_cur_k[bi]
                v_cat = bank_cur_v[bi]

            sa_out = (
                v2_export._gqa_sdpa_qfold(
                    q, k_cat, v_cat, self.self_kv_heads, self.n_rep_self, causal_bias=causal_bias
                )
                .transpose(1, 2)
                .contiguous()
                .reshape(1, t_len, self.d_model)
            )
            x = x + sa.o_proj(sa_out)
            present_ks[idx] = k_cat
            present_vs[idx] = v_cat

            h2 = v2_export._rms_norm_onnx(x, layer.norm2.weight, layer.norm2.eps)
            ca = layer.cross_attn
            if self.use_xattn_branch:
                x = x + v2_export._cross_attn_layer_onnx(
                    ca, h2, cross_ks[idx], cross_vs[idx], self.n_heads, self.head_dim
                )
            else:
                cq = v2_export._rms_norm_onnx(
                    ca.q_proj(h2).reshape(1, t_len, self.n_heads, self.head_dim),
                    ca.q_norm.weight,
                    ca.q_norm.eps,
                ).transpose(1, 2)
                ca_out = (
                    v2_export._gqa_sdpa_qfold(
                        cq, cross_ks[idx], cross_vs[idx], self.cross_kv_heads, self.n_rep_cross, causal_bias=None
                    )
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(1, t_len, self.d_model)
                )
                x = x + ca.o_proj(ca_out)

            h3 = v2_export._rms_norm_onnx(x, layer.norm3.weight, layer.norm3.eps)
            gate, up = layer.ffn.w_gate_up(h3).chunk(2, dim=-1)
            x = x + layer.ffn.w_down(F.silu(gate) * up)

        h_out = v2_export._rms_norm_onnx(x, self.dec_norm.weight, self.dec_norm.eps)  # (1, T, D)
        text_logits = self.lm_head_text(h_out)  # (1, T, text_vocab_size)
        return (text_logits, h_out, *present_ks, *present_vs)

    def forward(
        self,
        text_tok_id: torch.Tensor,
        step_pos: torch.Tensor,
        *kv_tensors: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        L = self.n_dec_layers
        past_ks = kv_tensors[0:L]
        past_vs = kv_tensors[L : 2 * L]
        cross_ks = kv_tensors[2 * L : 3 * L]
        cross_vs = kv_tensors[3 * L : 4 * L]

        x = self.tok_emb_text(text_tok_id)  # (1, T, D)
        t_len = text_tok_id.shape[1]
        pos0 = step_pos[0]

        # 1D RoPE for positions [step_pos, ..., step_pos + T - 1].
        t_arange = torch.arange(t_len, dtype=torch.float32)
        pos = step_pos.to(torch.float32).view(1, 1) + t_arange.view(1, -1)
        freqs = pos.unsqueeze(-1) * self.rope1d_inv_freq.view(1, 1, -1)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos1d = emb.cos().unsqueeze(1)
        sin1d = emb.sin().unsqueeze(1)

        pos0_f = pos0.to(torch.float32)
        row_pos = (pos0_f + t_arange).view(1, 1, -1, 1)
        total_len = pos0 + t_len
        col_pos = torch.arange(total_len, dtype=torch.float32).view(1, 1, 1, -1)
        causal_bias = torch.clamp(col_pos - row_pos, min=0.0, max=1.0) * (-1e9)

        if self.use_yoco:
            return self._forward_yoco(
                x, t_len, pos0, cos1d, sin1d, causal_bias,
                past_ks, past_vs, cross_ks, cross_vs,
            )

        present_ks: List[torch.Tensor] = []
        present_vs: List[torch.Tensor] = []

        for idx, layer in enumerate(self.dec_layers):
            h = v2_export._rms_norm_onnx(x, layer.norm1.weight, layer.norm1.eps)
            sa = layer.self_attn
            q = v2_export._rms_norm_onnx(
                sa.q_proj(h).reshape(1, t_len, self.n_heads, self.head_dim),
                sa.q_norm.weight,
                sa.q_norm.eps,
            ).transpose(1, 2)
            k = v2_export._rms_norm_onnx(
                sa.k_proj(h).reshape(1, t_len, self.n_kv_heads, self.head_dim),
                sa.k_norm.weight,
                sa.k_norm.eps,
            ).transpose(1, 2)
            v = sa.v_proj(h).reshape(1, t_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            use_rope = getattr(
                layer,
                "use_rope",
                (self.irope_nope_every <= 0) or (((idx + 1) % self.irope_nope_every) != 0),
            )
            if use_rope:
                q, k = v2_export._apply_rope(q, k, cos1d, sin1d)
            sa_ht = getattr(sa, "head_temp", None)
            if sa_ht is not None:
                q = q * sa_ht.to(q.dtype)

            pk = past_ks[idx][:, :, :pos0, :]
            pv = past_vs[idx][:, :, :pos0, :]
            k_cat = torch.cat([pk, k], dim=2)
            v_cat = torch.cat([pv, v], dim=2)
            present_ks.append(k_cat)
            present_vs.append(v_cat)

            sa_out = (
                v2_export._gqa_sdpa_qfold(q, k_cat, v_cat, self.n_kv_heads, self.n_rep, causal_bias=causal_bias)
                .transpose(1, 2)
                .contiguous()
                .reshape(1, t_len, self.d_model)
            )
            x = x + sa.o_proj(sa_out)

            h2 = v2_export._rms_norm_onnx(x, layer.norm2.weight, layer.norm2.eps)
            ca = layer.cross_attn
            if self.use_xattn_branch:
                x = x + v2_export._cross_attn_layer_onnx(
                    ca, h2, cross_ks[idx], cross_vs[idx], self.n_heads, self.head_dim
                )
            else:
                cq = v2_export._rms_norm_onnx(
                    ca.q_proj(h2).reshape(1, t_len, self.n_heads, self.head_dim),
                    ca.q_norm.weight,
                    ca.q_norm.eps,
                ).transpose(1, 2)
                ca_out = (
                    v2_export._gqa_sdpa_qfold(
                        cq, cross_ks[idx], cross_vs[idx], self.n_kv_heads, self.n_rep, causal_bias=None
                    )
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(1, t_len, self.d_model)
                )
                x = x + ca.o_proj(ca_out)

            h3 = v2_export._rms_norm_onnx(x, layer.norm3.weight, layer.norm3.eps)
            gate, up = layer.ffn.w_gate_up(h3).chunk(2, dim=-1)
            x = x + layer.ffn.w_down(F.silu(gate) * up)

        h_out = v2_export._rms_norm_onnx(x, self.dec_norm.weight, self.dec_norm.eps)  # (1, T, D)
        text_logits = self.lm_head_text(h_out)  # (1, T, text_vocab_size)
        return (text_logits, h_out, *present_ks, *present_vs)


def build_tiny_text_test_model(
    seed: int = 42,
    *,
    use_yoco_cla: bool = False,
) -> Tuple[uni_omr_v2.UniOMRv2Net, uni_omr_v2.UniOMRv2Config]:
    """Build a deterministic tiny ``bekern_full=True`` ``UniOMRv2Net`` for fast CPU export/parity tests."""
    torch.manual_seed(seed)
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        dropout=0.0,
        backbone_channels=(16, 24, 32, 48),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=32,
        max_mem_tokens=64,
        n_bg_summary=4,
        mtp_k=2,
        irope_nope_every=2,
        n_register_tokens=2,
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        use_yoco_cla=use_yoco_cla,
        yoco_self_kv_heads=2 if use_yoco_cla else None,
        yoco_cross_kv_heads=2 if use_yoco_cla else None,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    return model, cfg


def export_text_decoder_onnx(
    model: uni_omr_v2.UniOMRv2Net,
    out_dir: Path | str,
    *,
    filename: str = "text_decoder_step.onnx",
    quant_mode: str = "fp32",
    opset: int = 17,
    dummy_n_mem: int = 16,
    dummy_past_len: int = 4,
) -> Dict[str, Any]:
    """Export ``text_decoder_step.onnx`` in ``fp32``, ``fp16``, ``int8``, or ``int8_dequant`` mode."""
    import onnx

    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    wrapper = UniOMRv2TextDecoderDynamicONNX(model_cpu).eval()

    n_dec = wrapper.n_dec_layers
    self_kv_heads = wrapper.self_kv_heads
    cross_kv_heads = wrapper.cross_kv_heads
    head_dim = wrapper.head_dim

    dummy_tok = torch.tensor([[bekern_full.TEXT_BOS_ID]], dtype=torch.long)
    dummy_pos = torch.tensor([dummy_past_len], dtype=torch.long)
    dummy_past_ks = [
        torch.zeros((1, self_kv_heads, dummy_past_len, head_dim), dtype=torch.float32)
        for _ in range(n_dec)
    ]
    dummy_past_vs = [
        torch.zeros((1, self_kv_heads, dummy_past_len, head_dim), dtype=torch.float32)
        for _ in range(n_dec)
    ]
    cross_k_dim = head_dim * 2 if wrapper.use_diff_attn else head_dim
    dummy_cross_ks = [
        torch.zeros((1, cross_kv_heads, dummy_n_mem, cross_k_dim), dtype=torch.float32)
        for _ in range(n_dec)
    ]
    dummy_cross_vs = [
        torch.zeros((1, cross_kv_heads, dummy_n_mem, head_dim), dtype=torch.float32)
        for _ in range(n_dec)
    ]

    in_names = (
        ["text_tok_id", "step_pos"]
        + [f"past_k_{i}" for i in range(n_dec)]
        + [f"past_v_{i}" for i in range(n_dec)]
        + [f"cross_k_{i}" for i in range(n_dec)]
        + [f"cross_v_{i}" for i in range(n_dec)]
    )
    out_names = (
        ["text_logits", "next_text_emb"]
        + [f"present_k_{i}" for i in range(n_dec)]
        + [f"present_v_{i}" for i in range(n_dec)]
    )
    dyn_axes: Dict[str, Dict[int, str]] = {
        "text_tok_id": {1: "seq_len"},
        "text_logits": {1: "seq_len"},
        "next_text_emb": {1: "seq_len"},
    }
    for i in range(n_dec):
        dyn_axes[f"past_k_{i}"] = {2: "past_len"}
        dyn_axes[f"past_v_{i}"] = {2: "past_len"}
        dyn_axes[f"cross_k_{i}"] = {2: "n_mem"}
        dyn_axes[f"cross_v_{i}"] = {2: "n_mem"}
        dyn_axes[f"present_k_{i}"] = {2: "total_len"}
        dyn_axes[f"present_v_{i}"] = {2: "total_len"}

    final_path = out_path_dir / filename
    fp32_path = out_path_dir / (f"{final_path.stem}_fp32.onnx" if quant_mode != "fp32" else filename)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_tok, dummy_pos, *dummy_past_ks, *dummy_past_vs, *dummy_cross_ks, *dummy_cross_vs),
            str(fp32_path),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes=dyn_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    qmode = str(quant_mode).lower().strip()
    quant_format = "fp32"
    if qmode == "fp32":
        pass
    elif qmode == "fp16":
        ok = v2_export._convert_fp16_mixed(fp32_path, final_path)
        if ok:
            quant_format = "fp16_mixed"
            fp32_path.unlink(missing_ok=True)
        else:
            fp32_path.replace(final_path)
            quant_format = "fp32_fallback"
    elif qmode in ("int8", "int8_dynamic"):
        v2_export._quantize_cpu_dynamic_int8(fp32_path, final_path, op_types=("MatMul", "Gemm"))
        quant_format = "int8_dynamic"
        fp32_path.unlink(missing_ok=True)
    elif qmode in ("int8_dequant", "npu_int8"):
        v2_export._quantize_npu_int8_dequant(fp32_path, final_path)
        quant_format = "int8_dequant"
        fp32_path.unlink(missing_ok=True)
    else:
        raise ValueError(f"Unsupported quant_mode={quant_mode!r}; expected fp32|fp16|int8|int8_dequant")

    onnx.checker.check_model(str(final_path))
    return {
        "path": str(final_path),
        "filename": final_path.name,
        "quant_format": quant_format,
        "opset": int(opset),
        "text_vocab_size": int(wrapper.text_vocab_size),
        "d_model": int(wrapper.d_model),
        "n_dec_layers": int(n_dec),
        "self_kv_heads": int(self_kv_heads),
        "cross_kv_heads": int(cross_kv_heads),
        "head_dim": int(head_dim),
        "use_yoco_cla": bool(wrapper.use_yoco),
        "input_names": in_names,
        "output_names": out_names,
        "size_bytes": int(final_path.stat().st_size),
    }


def _extract_past_kvs_lists(
    past_kvs: Any,
    n_dec: int,
    use_yoco: bool,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Convert PyTorch ``past_kvs`` (standard tuple list or YOCO dict) to per-layer numpy arrays."""
    if use_yoco and isinstance(past_kvs, dict):
        self_banks = past_kvs["self_banks"]
        cross_banks = past_kvs["cross_banks"]
        cross_bank_of_layer = past_kvs.get("cross_bank_of_layer")
        past_ks: List[np.ndarray] = []
        past_vs: List[np.ndarray] = []
        cross_ks: List[np.ndarray] = []
        cross_vs: List[np.ndarray] = []
        for idx in range(n_dec):
            bi = idx // 2
            sk, sv = self_banks[bi]
            past_ks.append(sk.detach().cpu().float().numpy())
            past_vs.append(sv.detach().cpu().float().numpy())
            cb = cross_bank_of_layer[idx] if cross_bank_of_layer is not None else min(idx, len(cross_banks) - 1)
            ck, cv = cross_banks[cb]
            cross_ks.append(ck.detach().cpu().float().numpy())
            cross_vs.append(cv.detach().cpu().float().numpy())
        return past_ks, past_vs, cross_ks, cross_vs

    past_ks = []
    past_vs = []
    cross_ks = []
    cross_vs = []
    for idx in range(n_dec):
        (sk, sv), (ck, cv) = past_kvs[idx]
        past_ks.append(sk.detach().cpu().float().numpy())
        past_vs.append(sv.detach().cpu().float().numpy())
        cross_ks.append(ck.detach().cpu().float().numpy())
        cross_vs.append(cv.detach().cpu().float().numpy())
    return past_ks, past_vs, cross_ks, cross_vs


@torch.no_grad()
def verify_text_decoder_parity(
    model: uni_omr_v2.UniOMRv2Net,
    onnx_path: Path | str,
    *,
    seed: int = 123,
    n_steps: int = 6,
    atol: float = 1e-4,
    open_tok_name: str = "<dir>",
) -> Dict[str, Any]:
    """Verify multi-step autoregressive parity between PyTorch ``UniOMRv2Net`` and ``text_decoder_step.onnx``."""
    import onnxruntime as ort

    model_cpu = model.to("cpu").eval()
    n_dec = int(model_cpu.cfg.n_dec_layers)
    use_yoco = bool(model_cpu.cfg.use_yoco_cla)

    gen = torch.Generator().manual_seed(seed)
    img = torch.randn((1, 3, 64, 64), generator=gen, dtype=torch.float32)

    # 1. Run encoder + precompute cross-KV + 2 music prefix tokens (<bos>, open_tok).
    mem, _, router_info = model_cpu.encode_image(img, return_aux=False)
    coord_feat = router_info.get("coord_feat")
    pt_kvs = model_cpu.precompute_cross_kv(mem, coord_feat=coord_feat)

    bos_id = model_cpu.cfg.resolved_bos_id()
    open_tok_id = bekern_full.FULL_TOKEN_TO_ID[open_tok_name]
    prefix_ids = torch.tensor([[bos_id, open_tok_id]], dtype=torch.long)
    _, _, _, _, pt_kvs = model_cpu._decode_tokens_impl(
        prefix_ids,
        memory=None,
        return_mtp=False,
        return_aux=False,
        past_kvs=pt_kvs,
        use_cache=True,
        apply_tok_dropout=False,
        use_text_emb=False,
    )

    # Extract exact per-layer cross-KV and initial music-stream self-KV for ORT.
    if use_yoco and isinstance(pt_kvs, dict) and "cross_bank_of_layer" not in pt_kvs:
        pt_kvs_view = dict(pt_kvs)
        pt_kvs_view["cross_bank_of_layer"] = tuple(model_cpu._cross_bank_of_layer)
    else:
        pt_kvs_view = pt_kvs
    ort_past_ks, ort_past_vs, ort_cross_ks, ort_cross_vs = _extract_past_kvs_lists(
        pt_kvs_view, n_dec, use_yoco
    )

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    cur_tok = bekern_full.TEXT_BOS_ID
    step_pos = int(prefix_ids.shape[1])

    max_logit_diff = 0.0
    max_emb_diff = 0.0
    max_kv_diff = 0.0
    argmax_matches = 0
    pt_seq: List[int] = []
    ort_seq: List[int] = []

    for _ in range(int(n_steps)):
        cur_t = torch.tensor([[cur_tok]], dtype=torch.long)
        out_extra: Dict[str, Any] = {}
        _, _, _, pt_text_logits, pt_kvs = model_cpu._decode_tokens_impl(
            cur_t,
            memory=None,
            return_mtp=False,
            return_aux=False,
            past_kvs=pt_kvs,
            use_cache=True,
            apply_tok_dropout=False,
            use_text_emb=True,
            out_extra=out_extra,
        )
        assert pt_text_logits is not None
        pt_logits_np = pt_text_logits.detach().cpu().float().numpy()
        pt_emb_np = out_extra["h_last"].detach().cpu().float().numpy()

        feeds: Dict[str, np.ndarray] = {
            "text_tok_id": np.array([[cur_tok]], dtype=np.int64),
            "step_pos": np.array([step_pos], dtype=np.int64),
        }
        for i in range(n_dec):
            feeds[f"past_k_{i}"] = ort_past_ks[i]
            feeds[f"past_v_{i}"] = ort_past_vs[i]
            feeds[f"cross_k_{i}"] = ort_cross_ks[i]
            feeds[f"cross_v_{i}"] = ort_cross_vs[i]

        ort_outs = sess.run(None, feeds)
        ort_logits_np = ort_outs[0]
        ort_emb_np = ort_outs[1]
        ort_past_ks = list(ort_outs[2 : 2 + n_dec])
        ort_past_vs = list(ort_outs[2 + n_dec : 2 + 2 * n_dec])

        logit_diff = float(np.max(np.abs(pt_logits_np - ort_logits_np)))
        emb_diff = float(np.max(np.abs(pt_emb_np - ort_emb_np)))
        max_logit_diff = max(max_logit_diff, logit_diff)
        max_emb_diff = max(max_emb_diff, emb_diff)

        if use_yoco and isinstance(pt_kvs, dict) and "cross_bank_of_layer" not in pt_kvs:
            pt_kvs_chk = dict(pt_kvs)
            pt_kvs_chk["cross_bank_of_layer"] = tuple(model_cpu._cross_bank_of_layer)
        else:
            pt_kvs_chk = pt_kvs
        pt_pk, pt_pv, _, _ = _extract_past_kvs_lists(pt_kvs_chk, n_dec, use_yoco)
        for i in range(n_dec):
            max_kv_diff = max(
                max_kv_diff,
                float(np.max(np.abs(pt_pk[i] - ort_past_ks[i]))),
                float(np.max(np.abs(pt_pv[i] - ort_past_vs[i]))),
            )

        pt_next = int(np.argmax(pt_logits_np[0, -1]))
        ort_next = int(np.argmax(ort_logits_np[0, -1]))
        pt_seq.append(pt_next)
        ort_seq.append(ort_next)
        if pt_next == ort_next:
            argmax_matches += 1

        # Advance both with the same token (PyTorch greedy choice) to test full trajectory parity.
        cur_tok = pt_next
        step_pos += 1

    passed = (max_logit_diff <= atol) and (max_emb_diff <= atol) and (max_kv_diff <= atol)
    return {
        "passed": bool(passed),
        "max_logit_diff": max_logit_diff,
        "max_emb_diff": max_emb_diff,
        "max_kv_diff": max_kv_diff,
        "atol": float(atol),
        "n_steps": int(n_steps),
        "argmax_matches": int(argmax_matches),
        "argmax_match": bool(argmax_matches == int(n_steps)),
        "pt_seq": pt_seq,
        "ort_seq": ort_seq,
    }


def _load_model_from_checkpoint(ckpt_path: Path) -> uni_omr_v2.UniOMRv2Net:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("cfg") or ckpt.get("config")
    if isinstance(cfg_dict, uni_omr_v2.UniOMRv2Config):
        cfg = cfg_dict
    elif isinstance(cfg_dict, dict):
        cfg = uni_omr_v2.UniOMRv2Config(**cfg_dict)
    else:
        raise ValueError(f"Checkpoint {ckpt_path} missing 'cfg'/'config' dict")
    model = uni_omr_v2.UniOMRv2Net(cfg)
    state = ckpt.get("ema_model") or ckpt.get("model") or ckpt.get("state_dict")
    if state is None:
        raise ValueError(f"Checkpoint {ckpt_path} missing model weights")
    model.load_state_dict(state, strict=False)
    return model.eval()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export UniOMR v2 Layer-3 UTF-8 text decoder (text_decoder_step.onnx)."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path, help="Path to UniOMRv2Net .pt checkpoint")
    src.add_argument("--tiny", action="store_true", help="Export a deterministic tiny test model")
    parser.add_argument("--yoco", action="store_true", help="Use YOCO-CLA when --tiny is set")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--filename", type=str, default="text_decoder_step.onnx")
    parser.add_argument(
        "--quant-mode",
        type=str,
        default="fp32",
        choices=("fp32", "fp16", "int8", "int8_dequant"),
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify", action="store_true", help="Run PyTorch vs ORT parity check")
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args(argv)

    if args.tiny:
        model, _ = build_tiny_text_test_model(seed=42, use_yoco_cla=args.yoco)
    else:
        model = _load_model_from_checkpoint(args.checkpoint)

    meta = export_text_decoder_onnx(
        model,
        args.out_dir,
        filename=args.filename,
        quant_mode=args.quant_mode,
        opset=args.opset,
    )
    if args.verify:
        eff_atol = args.atol if args.quant_mode == "fp32" else max(args.atol, 1e-1)
        meta["parity"] = verify_text_decoder_parity(
            model,
            meta["path"],
            atol=eff_atol,
        )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

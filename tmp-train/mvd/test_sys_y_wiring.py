#!/usr/bin/env python3
"""CPU unit tests for SysYHead inference wiring & _estimate_sys_y_norms_from_image border hardening."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import numpy as np
from PIL import Image, ImageDraw
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bar_kv_rewind  # noqa: E402
import bekern_full  # noqa: E402
import decode_flags as DF  # noqa: E402
import eval_uni_northstar_infer as nsi  # noqa: E402
import eval_uni_suite31 as E  # noqa: E402
from train_uni_v2 import build_sys_y_targets  # noqa: E402
from uni_omr import BOS_ID, EOS_ID, PAD_ID, SYS_ID, VOCAB_SIZE  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


def _tiny_v2_model(use_sys_y_aux: bool = True, *, bekern_full_mode: bool = False) -> UniOMRv2Net:
    vsz = bekern_full.FULL_VOCAB_SIZE if bekern_full_mode else VOCAB_SIZE
    cfg = UniOMRv2Config(
        vocab_size=vsz,
        bekern_full=bekern_full_mode,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        dropout=0.0,
        tok_dropout=0.0,
        mixstyle_prob=0.0,
        max_mem_tokens=256,
        keep_ratio=0.5,
        mtp_k=2,
        use_sys_y_aux=use_sys_y_aux,
        use_sys_count_aux=True,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    return UniOMRv2Net(cfg).eval()


def test_extract_sys_y_matches_train_supervision_indexing() -> None:
    """Trace extraction matches train_uni_v2.build_sys_y_targets system positions exactly."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    id2tok = bekern_full.FULL_ID_TO_TOKEN
    seq = [
        bekern_full.BOS_ID,
        t2i["<schema:v2a>"],
        t2i["clef-G-2"],
        t2i["quarter"],
        t2i["C"],
        t2i["4"],
        t2i["bar"],
        bekern_full.SYS_ID,
        t2i["clef-G-2"],
        t2i["quarter"],
        t2i["D"],
        t2i["4"],
        t2i["bar"],
        bekern_full.SYS_ID,
        t2i["clef-G-2"],
        t2i["quarter"],
        t2i["E"],
        t2i["4"],
        t2i["bar"],
        bekern_full.EOS_ID,
    ]
    tgt_out = torch.tensor(seq[1:], dtype=torch.long)
    sup_targets = build_sys_y_targets(
        tgt_out,
        sys_token_id=bekern_full.SYS_ID,
        pad_token_id=bekern_full.PAD_ID,
        eos_token_id=bekern_full.EOS_ID,
    ).tolist()

    extracted = DF.extract_sys_y_norms_from_trace(
        seq,
        sup_targets,
        id_to_tok=id2tok,
        bos_id=bekern_full.BOS_ID,
        eos_id=bekern_full.EOS_ID,
        pad_id=bekern_full.PAD_ID,
        sys_id=bekern_full.SYS_ID,
        close_prev_state_id=bekern_full.PREV_STATE_CLOSE_ID,
    )
    assert extracted is not None
    assert len(extracted) == 3
    assert extracted == [sup_targets[0], sup_targets[7], sup_targets[13]]
    assert all(abs(a - b) < 1e-6 for a, b in zip(extracted, [0.5 / 3.0, 1.5 / 3.0, 2.5 / 3.0]))

    # Leading <sys> before any musical token must not emit a phantom system 0
    seq_lead = [
        bekern_full.BOS_ID,
        t2i["<schema:v2a>"],
        bekern_full.SYS_ID,
        t2i["clef-G-2"],
        t2i["quarter"],
        t2i["C"],
        t2i["4"],
        t2i["bar"],
        bekern_full.SYS_ID,
        t2i["clef-G-2"],
        t2i["quarter"],
        t2i["D"],
        t2i["4"],
        t2i["bar"],
        bekern_full.EOS_ID,
    ]
    trace_lead = [0.05, 0.05, 0.28, 0.28, 0.28, 0.28, 0.28, 0.28, 0.74, 0.74, 0.74, 0.74, 0.74, 0.74]
    ext_lead = DF.extract_sys_y_norms_from_trace(
        seq_lead,
        trace_lead,
        id_to_tok=id2tok,
        bos_id=bekern_full.BOS_ID,
        eos_id=bekern_full.EOS_ID,
        pad_id=bekern_full.PAD_ID,
        sys_id=bekern_full.SYS_ID,
    )
    assert ext_lead == [0.28, 0.74]

    # Empty / negative-control sequence returns None
    seq_empty = [bekern_full.BOS_ID, t2i["<schema:v2a>"], bekern_full.EOS_ID]
    assert (
        DF.extract_sys_y_norms_from_trace(
            seq_empty,
            [0.5, 0.5],
            id_to_tok=id2tok,
            bos_id=bekern_full.BOS_ID,
            eos_id=bekern_full.EOS_ID,
            pad_id=bekern_full.PAD_ID,
            sys_id=bekern_full.SYS_ID,
        )
        is None
    )


def test_validate_sys_y_norms_rejects_degenerate_and_mismatched() -> None:
    assert DF.validate_sys_y_norms([0.2, 0.5, 0.8], expected_n_systems=3) == [0.2, 0.5, 0.8]
    assert DF.validate_sys_y_norms([(0.10, 0.22), (0.45, 0.58)], expected_n_systems=2) == [
        (0.10, 0.22),
        (0.45, 0.58),
    ]
    # Degenerate: constant / collapsed / non-monotonic / out-of-range / thin band / wrong count
    assert DF.validate_sys_y_norms([0.5, 0.5], expected_n_systems=2) is None
    assert DF.validate_sys_y_norms([0.8, 0.2], expected_n_systems=2) is None
    assert DF.validate_sys_y_norms([0.2, 0.5], expected_n_systems=3) is None
    assert DF.validate_sys_y_norms([-0.05, 0.5], expected_n_systems=2) is None
    assert DF.validate_sys_y_norms([0.2, 1.05], expected_n_systems=2) is None
    assert DF.validate_sys_y_norms([(0.10, 0.115), (0.45, 0.58)], expected_n_systems=2) is None
    assert DF.validate_sys_y_norms([(0.50, 0.60), (0.20, 0.30)], expected_n_systems=2) is None
    assert DF.validate_sys_y_norms(None, expected_n_systems=1) is None


def test_decode_tokens_impl_cached_returns_sys_y_parity() -> None:
    """UniOMRv2Net._decode_tokens_impl(..., use_cache=True, return_aux=True) matches uncached sys_y."""
    torch.manual_seed(0)
    model = _tiny_v2_model(use_sys_y_aux=True)
    img = torch.rand(1, 3, 128, 128)
    tgt = torch.tensor([[BOS_ID, 10, SYS_ID, 20, EOS_ID]], dtype=torch.long)
    with torch.no_grad():
        mem, _, rinfo = model.encode_image(img, return_aux=False)
        coord = rinfo.get("coord_feat")
        _, _, sy_full, _, _ = model._decode_tokens_impl(
            tgt, mem, return_mtp=False, return_aux=True, use_cache=False, apply_tok_dropout=False, coord_feat=coord
        )
        assert sy_full is not None
        assert sy_full.shape == (1, tgt.shape[1])

        kv = model.precompute_cross_kv(mem, coord_feat=coord)
        sy_steps: List[torch.Tensor] = []
        for t in range(tgt.shape[1]):
            _, _, sy_t, _, kv = model._decode_tokens_impl(
                tgt[:, t : t + 1],
                memory=None,
                return_mtp=False,
                return_aux=True,
                past_kvs=kv,
                use_cache=True,
                apply_tok_dropout=False,
            )
            assert sy_t is not None
            sy_steps.append(sy_t)
        sy_cached = torch.cat(sy_steps, dim=1)
        assert torch.allclose(sy_full, sy_cached, atol=1e-5)


def test_decoders_wire_sys_y_norms_into_aux_out_and_rewind() -> None:
    """Constrained, MTP, Beam, and bar_kv_rewind (with rewind rollback) all emit exact sys_y_norms."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    vsz = bekern_full.FULL_VOCAB_SIZE

    class _ScriptedSysYModel:
        def __init__(self, *, trigger_rewind: bool = False) -> None:
            self.cfg = SimpleNamespace(
                vocab_size=vsz,
                bekern_full=True,
                mode_gate_conf_thresh=0.75,
                resolved_pad_id=lambda: bekern_full.PAD_ID,
                resolved_bos_id=lambda: bekern_full.BOS_ID,
                resolved_eos_id=lambda: bekern_full.EOS_ID,
                resolved_sys_id=lambda: bekern_full.SYS_ID,
            )
            self.sys_y_head = object()
            self.sys_count_head = None
            self.band_bias_alpha = None
            self.eos_progress_gate = None
            self.tok_emb_text = None
            self.lm_head_text = None
            self.text_mode_gate = None
            self.mtp_heads: List[Any] = []
            self.trigger_rewind = trigger_rewind
            # 2 systems: sys0 (y=0.24), sys1 (y=0.76)
            self.script = [
                t2i["<schema:v2a>"],
                t2i["clef-G-2"],
                t2i["time-4-4"],
                t2i["quarter"],
                t2i["C"],
                t2i["4"],
                t2i["half"],
                t2i["D"],
                t2i["4"],
                t2i["quarter"],
                t2i["E"],
                t2i["4"],
                t2i["bar"],
                bekern_full.SYS_ID,
                t2i["clef-G-2"],
                t2i["whole"],
                t2i["F"],
                t2i["4"],
                t2i["bar"],
                bekern_full.EOS_ID,
            ]
            # Bad overfull bar at pos 3..12 before sys1 if trigger_rewind=True
            self.bad_bar = [
                t2i["whole"],
                t2i["C"],
                t2i["4"],
                t2i["whole"],
                t2i["D"],
                t2i["4"],
                t2i["bar"],
            ]

        def encode_image(self, images: torch.Tensor, **_kw: Any):
            b = int(images.shape[0])
            return torch.zeros((b, 4, 8)), {}, {"coord_feat": None}

        def precompute_cross_kv(self, mem: torch.Tensor, coord_feat: Any = None, **_kw: Any):
            b = int(mem.shape[0])
            empty = torch.zeros((b, 1, 0, 1), dtype=torch.long, device=mem.device)
            return {
                "self_banks": [(empty, empty)],
                "cross_banks": [(mem, mem)],
            }

        def _slice_music_prefix_kvs(self, past_kvs: Any, b: int, end_pos: int):
            sk, sv = past_kvs["self_banks"][0]
            return {
                "self_banks": [(sk[b : b + 1, :, :end_pos, :], sv[b : b + 1, :, :end_pos, :])],
                "cross_banks": past_kvs["cross_banks"],
            }

        def _decode_tokens_impl(
            self,
            tgt_ids: torch.Tensor,
            memory: Any = None,
            return_mtp: bool = False,
            return_aux: bool = False,
            past_kvs: Any = None,
            use_cache: bool = True,
            apply_tok_dropout: bool = False,
            out_extra: Any = None,
            **_kw: Any,
        ):
            bsz, tlen = tgt_ids.shape
            sk, sv = past_kvs["self_banks"][0]
            new_toks = tgt_ids.to(sk.dtype).unsqueeze(1).unsqueeze(-1)  # (B, 1, T, 1)
            sk_new = torch.cat([sk, new_toks], dim=2)
            sv_new = torch.cat([sv, new_toks], dim=2)
            new_kvs = {"self_banks": [(sk_new, sv_new)], "cross_banks": past_kvs["cross_banks"]}

            logits = torch.full((bsz, tlen, vsz), -20.0)
            sys_y = torch.zeros((bsz, tlen), dtype=torch.float32) if return_aux else None
            past_len = int(sk.shape[2])
            for b in range(bsz):
                hist_b = sk[b, 0, :, 0].tolist()
                for j in range(tlen):
                    tid = int(tgt_ids[b, j].item())
                    pos = past_len + j
                    hist_b.append(tid)
                    # Determine next token from script; only emit bad_bar on the initial un-rewound pass
                    on_bad_pass = self.trigger_rewind and (pos == 3 or (pos > 3 and len(hist_b) > 4 and hist_b[4] == self.bad_bar[0]))
                    if on_bad_pass and 3 <= pos < 3 + len(self.bad_bar):
                        nxt = self.bad_bar[pos - 3]
                        alt = self.script[pos] if pos < len(self.script) else bekern_full.EOS_ID
                        logits[b, j, nxt] = 10.0
                        logits[b, j, alt] = 8.0
                    else:
                        nxt = self.script[pos] if pos < len(self.script) else bekern_full.EOS_ID
                        logits[b, j, nxt] = 10.0
                    if sys_y is not None:
                        if pos == 0:
                            sys_y[b, j] = 0.24
                        elif tid == bekern_full.SYS_ID:
                            sys_y[b, j] = 0.76
                        elif on_bad_pass and 3 <= pos < 3 + len(self.bad_bar):
                            sys_y[b, j] = 0.99  # stale bad-bar prediction must not leak
                        else:
                            sys_y[b, j] = 0.50
            return logits, ([] if return_mtp else []), sys_y, None, new_kvs

    img = torch.zeros((1, 3, 64, 64), dtype=torch.float32)

    # 1. generate_constrained
    m1 = _ScriptedSysYModel()
    seq_c, rinfo_c = E.generate_constrained(m1, img, max_len=32, strict=False, return_info=True)
    assert rinfo_c.get("sys_y_norms") is not None
    assert [round(v, 3) for v in rinfo_c["sys_y_norms"]] == [0.24, 0.76]

    # 2. generate_mtp_spec
    seq_m, st_m = E.generate_mtp_spec(m1, img, max_len=32, use_grammar=False, use_mtp=False, return_stats=True)
    assert [round(v, 3) for v in st_m["router_info"]["sys_y_norms"]] == [0.24, 0.76]

    # 3. generate_beam
    seq_b, rinfo_b = E.generate_beam(m1, img, max_len=32, beam_size=2, use_grammar=False, return_info=True)
    assert [round(v, 3) for v in rinfo_b["sys_y_norms"]] == [0.24, 0.76]

    # 4. bar_kv_rewind (no rewind)
    rw_cfg = bar_kv_rewind.BarRewindConfig(enabled=True, visual_kl_enabled=False, beam_k=2, max_rewinds_per_page=2)
    seq_rw, st_rw = bar_kv_rewind.generate_with_bar_kv_rewind(
        m1, img, max_len=32, cfg=rw_cfg, use_grammar=False, use_mtp_spec=False
    )
    assert [round(v, 3) for v in st_rw["sys_y_norms"]] == [0.24, 0.76]
    assert [round(v, 3) for v in st_rw["router_info"]["sys_y_norms"]] == [0.24, 0.76]

    # 4b. bar_kv_rewind with an actual triggered rewind & rollback
    m_rw = _ScriptedSysYModel(trigger_rewind=True)
    seq_rw2, st_rw2 = bar_kv_rewind.generate_with_bar_kv_rewind(
        m_rw, img, max_len=32, cfg=rw_cfg, use_grammar=False, use_mtp_spec=False
    )
    assert st_rw2["rewind_telemetry"]["n_triggered"] >= 1
    assert st_rw2["rewind_telemetry"]["n_accepted"] >= 1
    assert [round(v, 3) for v in st_rw2["sys_y_norms"]] == [0.24, 0.76]

    # 5. _decode_single_view + _decode_view_candidate end-to-end propagation
    args = SimpleNamespace(
        max_len=32,
        use_grammar=False,
        strict_grammar=False,
        use_mtp_spec=False,
        bar_kv_rewind=True,
        bar_kv_rewind_beam=2,
        bar_kv_rewind_max_per_page=2,
        bar_kv_rewind_max_bar_toks=32,
        bar_kv_rewind_visual_kl=False,
        rewind_visual_kl_thr=None,
        disable_text_cycle_guard=False,
        enforce_declared_staff_cap=False,
    )
    aux_out: dict = {}
    seq_sv, _, _, _ = E._decode_single_view(
        model=m1,
        cfg=m1.cfg,
        img_t=img,
        args=args,
        device=torch.device("cpu"),
        use_bf16=False,
        beam_size=1,
        beam_length_penalty=0.6,
        measure_beam_size=1,
        aux_out=aux_out,
    )
    assert int(seq_sv.shape[1]) == len(m1.script) + 1
    assert [round(v, 3) for v in aux_out["sys_y_norms"]] == [0.24, 0.76]

    # 6. Degenerate sys_y_norms rejected by _decode_view_candidate -> triggers image fallback
    pil_page = Image.new("RGB", (200, 300), (255, 255, 255))

    class _DegenerateSysYModel(_ScriptedSysYModel):
        def _decode_tokens_impl(self, tgt_ids, **kwargs):
            logits, mtp, sys_y, txt, kvs = super()._decode_tokens_impl(tgt_ids, **kwargs)
            if sys_y is not None:
                sys_y.fill_(0.50)  # collapsed constant -> must be rejected
            return logits, mtp, sys_y, txt, kvs

    m_deg = _DegenerateSysYModel()
    cand_deg = nsi._decode_view_candidate(
        view_name="orig",
        pil_im=pil_page,
        model=m_deg,
        cfg=m_deg.cfg,
        dec_args=args,
        device=torch.device("cpu"),
        eos_id=bekern_full.EOS_ID,
        all_rest_gate=False,
    )
    assert cand_deg["emitted_sys"] == 2
    assert cand_deg["sys_y_norms"] is None

    cand_ok = nsi._decode_view_candidate(
        view_name="orig",
        pil_im=pil_page,
        model=m1,
        cfg=m1.cfg,
        dec_args=args,
        device=torch.device("cpu"),
        eos_id=bekern_full.EOS_ID,
        all_rest_gate=False,
    )
    assert cand_ok["emitted_sys"] == 2
    assert [round(v, 3) for v in cand_ok["sys_y_norms"]] == [0.24, 0.76]


def test_estimate_sys_y_norms_from_image_ignores_dark_desk_border() -> None:
    """_estimate_sys_y_norms_from_image ignores a 2% dark desk border on all 4 edges."""
    w, h = 256, 360
    img = Image.new("RGB", (w, h), (250, 248, 242))
    draw = ImageDraw.Draw(img)

    # Solid black 2% desk border around top, bottom, left, right
    border_y = max(1, int(round(h * 0.02)))
    border_x = max(1, int(round(w * 0.02)))
    draw.rectangle([0, 0, w - 1, border_y - 1], fill=(0, 0, 0))
    draw.rectangle([0, h - border_y, w - 1, h - 1], fill=(0, 0, 0))
    draw.rectangle([0, 0, border_x - 1, h - 1], fill=(0, 0, 0))
    draw.rectangle([w - border_x, 0, w - 1, h - 1], fill=(0, 0, 0))

    # Draw 3 distinct 5-line staves at normalized centers 0.25, 0.50, 0.75
    true_centers = [0.25, 0.50, 0.75]
    for yc in true_centers:
        cy = int(round(yc * h))
        for off in (-10, -5, 0, 5, 10):
            draw.line([(int(w * 0.10), cy + off), (int(w * 0.90), cy + off)], fill=(20, 20, 20), width=2)

    bands = nsi._estimate_sys_y_norms_from_image(img, n_systems=3)
    assert bands is not None
    assert len(bands) == 3
    # Must NEVER collapse to y0 = 0.0 from top desk border
    assert bands[0][0] > 0.03
    assert bands[-1][1] < 0.97
    for (y0, y1), yc in zip(bands, true_centers):
        assert y1 > y0 + 0.02
        mid = 0.5 * (y0 + y1)
        assert abs(mid - yc) < 0.05, f"Expected band near {yc}, got {(y0, y1)}"


def test_real_tiny_v2_model_constrained_and_rewind_emit_sys_y() -> None:
    """Smoke test real UniOMRv2Net (use_sys_y_aux=True) through generate_constrained & bar_kv_rewind."""
    torch.manual_seed(11)
    model = _tiny_v2_model(use_sys_y_aux=True, bekern_full_mode=True)
    img = torch.rand(1, 3, 128, 128)
    seq, rinfo = E.generate_constrained(model, img, max_len=8, strict=False, return_info=True)
    # Even if random weights emit >= 1 musical token before EOS, sys_y_norms is finite or None (if empty abstention)
    toks = E.decode_uni_compat(seq[0].tolist(), vocab_size=bekern_full.FULL_VOCAB_SIZE, skip_special=True)
    n_sys = nsi.struct_mbr.count_emitted_systems(toks)
    if n_sys > 0:
        assert rinfo.get("sys_y_norms") is not None
        assert len(rinfo["sys_y_norms"]) == n_sys
        assert all(0.0 <= float(v) <= 1.0 for v in rinfo["sys_y_norms"])
    else:
        assert rinfo.get("sys_y_norms") is None

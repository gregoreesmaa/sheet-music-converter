"""CPU-only unit tests for Wave-2 Item 1: Unified Spatial Layout Spine.

Covers:
  1. ``VerticalSpatialLayoutHead`` (shapes, softplus positivity, p3.detach() zero-grad
     JEPA isolation, default False backward parity on UniOMRv2Config/UniOMRv2Net).
  2. Native SFT co-training for ``ProseLayoutHead`` (``--cotrain-prose-head``,
     ``encode_image(..., return_prose=True)`` during training with p3.detach(),
     ``forward_and_loss_v2`` computing ``compute_prose_layout_loss`` without
     backbone gradient drift, and ``prose_layout_trained`` checkpoint metadata).
  3. ``promote_unanchored_prose_boxes`` in ``ocr_bridge.py`` (clean promotion,
     system/onset anchoring, IoU/conf/class filtering, closed-set dynamic rejection,
     and rejecting noisy >15-box spam / ``prose_layout_trained=False``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bekern_full
import ocr_bridge as ob
import prelaunch_gates as pg
import train_uni_v2 as tv2
from prose_layout_gt import extract_prose_gt_boxes
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net, VerticalSpatialLayoutHead


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tiny_v2_cfg(**overrides: Any) -> UniOMRv2Config:
    base = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=2,
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        backbone_channels=(32, 48, 64, 96),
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
        use_prose_layout_head=True,
    )
    base.update(overrides)
    return UniOMRv2Config(**base)


class _MockOCRBackend:
    def __init__(self, responses: Sequence[Tuple[str, float]]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def recognize_crop(self, crop_rgb: np.ndarray) -> Tuple[str, float]:
        _ = crop_rgb
        if self.calls < len(self._responses):
            res = self._responses[self.calls]
        else:
            res = ("", 0.0)
        self.calls += 1
        return res

    def recognize_batch(self, crops_rgb: Sequence[np.ndarray]) -> List[Tuple[str, float]]:
        return [self.recognize_crop(c) for c in crops_rgb]


# ---------------------------------------------------------------------------
# 1. VerticalSpatialLayoutHead
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h3,w3", [(16, 16), (128, 96), (160, 112)])
def test_vertical_spatial_layout_head_shapes_and_jepa_detach(h3: int, w3: int) -> None:
    torch.manual_seed(0)
    head = VerticalSpatialLayoutHead(p3_ch=64, hidden_ch=32, n_bins=128)
    p3 = torch.randn(2, 64, h3, w3, requires_grad=True)
    out = head(p3)

    assert set(out.keys()) == {"sys_count_pred", "staves_per_sys_pred", "sys_y_bands_logits"}
    assert out["sys_count_pred"].shape == (2,)
    assert out["staves_per_sys_pred"].shape == (2,)
    assert out["sys_y_bands_logits"].shape == (2, 128, 3)
    assert torch.all(out["sys_count_pred"] > 0.0)
    assert torch.all(out["staves_per_sys_pred"] > 0.0)

    loss = (
        out["sys_count_pred"].sum()
        + out["staves_per_sys_pred"].sum()
        + out["sys_y_bands_logits"].pow(2).mean()
    )
    loss.backward()

    # JEPA-shielding: p3 must receive strictly zero / None gradient.
    assert p3.grad is None
    for name, param in head.named_parameters():
        assert param.grad is not None, f"Missing grad on {name}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero grad on {name}"


def test_uni_omr_v2_vertical_spatial_layout_default_false_and_opt_in() -> None:
    cfg_default = _tiny_v2_cfg()
    assert cfg_default.use_vertical_spatial_layout_head is False

    m_off = UniOMRv2Net(cfg_default)
    assert m_off.vertical_spatial_layout_head is None
    sd_off = m_off.state_dict()
    assert not any(k.startswith("vertical_spatial_layout_head.") for k in sd_off)
    # strict=True reload parity with iter38-like checkpoints
    m_off.load_state_dict(sd_off, strict=True)

    cfg_on = _tiny_v2_cfg(use_vertical_spatial_layout_head=True)
    m_on = UniOMRv2Net(cfg_on)
    assert isinstance(m_on.vertical_spatial_layout_head, VerticalSpatialLayoutHead)

    imgs = torch.rand(2, 3, 128, 128)
    tgt_ids = torch.tensor(
        [
            [bekern_full.BOS_ID, bekern_full.SYS_ID, bekern_full.EOS_ID, bekern_full.PAD_ID],
            [bekern_full.BOS_ID, bekern_full.SYS_ID, bekern_full.EOS_ID, bekern_full.PAD_ID],
        ],
        dtype=torch.long,
    )
    enc_out = m_on(imgs, encode_only=True)
    assert "vertical_spatial_layout" in enc_out
    vsl = enc_out["vertical_spatial_layout"]
    assert vsl["sys_count_pred"].shape == (2,)
    assert vsl["staves_per_sys_pred"].shape == (2,)
    assert vsl["sys_y_bands_logits"].shape == (2, 128, 3)

    m_on.train()
    out = m_on(imgs, tgt_ids)
    assert "vertical_spatial_layout" in out
    vsl_tr = out["vertical_spatial_layout"]
    (
        vsl_tr["sys_count_pred"].sum()
        + vsl_tr["staves_per_sys_pred"].sum()
        + vsl_tr["sys_y_bands_logits"].sum()
    ).backward()

    # Backbone must remain completely unperturbed (zero grad) by VerticalSpatialLayoutHead
    for name, p in m_on.backbone.named_parameters():
        assert p.grad is None or float(p.grad.abs().sum().item()) == 0.0, f"Backbone leaked grad: {name}"
    assert any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in m_on.vertical_spatial_layout_head.parameters()
    )

    # Gate 1.5 warm-start integrity allows vertical_spatial_layout_head. as new head
    missing = [k for k in m_on.state_dict().keys() if k not in sd_off]
    assert missing and all(k.startswith("vertical_spatial_layout_head.") for k in missing)
    rep = pg.check_ckpt_load_integrity(
        None,
        None,
        missing_keys=missing,
        unexpected_keys=(),
        shape_skipped=(),
        is_resume=False,
    )
    assert rep["n_missing"] == len(missing)
    assert rep["n_unexpected"] == 0


# ---------------------------------------------------------------------------
# 2. Native SFT Co-Training for ProseLayoutHead
# ---------------------------------------------------------------------------


def test_cotrain_prose_head_cli_and_encode_image_detached_backward() -> None:
    parser = tv2.build_arg_parser()
    args_def = parser.parse_args([])
    assert args_def.cotrain_prose_head is False
    assert args_def.use_vertical_spatial_layout_head is False

    args_on = parser.parse_args(["--cotrain-prose-head", "--use-vertical-spatial-layout-head"])
    assert args_on.cotrain_prose_head is True
    assert args_on.use_vertical_spatial_layout_head is True

    cfg = _tiny_v2_cfg(use_prose_layout_head=True)
    model = UniOMRv2Net(cfg)
    model.train()
    imgs = torch.rand(1, 3, 128, 128)

    # Default during training skips prose_layout_head; return_prose=True runs it cleanly.
    _, _, rinfo_skip = model.encode_image(imgs)
    assert "prose_layout_out" not in rinfo_skip

    _, _, rinfo = model.encode_image(imgs, return_prose=True)
    assert "prose_layout_out" in rinfo
    pl_out = rinfo["prose_layout_out"]
    (pl_out["heatmap"].sum() + pl_out["boxes_norm"].sum() + pl_out["orient_logits"].sum()).backward()

    for name, p in model.backbone.named_parameters():
        assert p.grad is None or float(p.grad.abs().sum().item()) == 0.0, f"Backbone leaked grad: {name}"
    assert any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in model.encoder.prose_layout_head.parameters()
    )


def test_forward_and_loss_v2_cotrain_prose_head_backward_and_isolation() -> None:
    torch.manual_seed(7)
    cfg = _tiny_v2_cfg(use_prose_layout_head=True)
    imgs = torch.rand(2, 3, 128, 128)
    s_full = bekern_full.FULL_TOKEN_TO_ID["<schema:full>"]
    seq = torch.tensor(
        [
            [bekern_full.BOS_ID, s_full, bekern_full.SYS_ID, bekern_full.EOS_ID, bekern_full.PAD_ID],
            [bekern_full.BOS_ID, s_full, bekern_full.SYS_ID, bekern_full.EOS_ID, bekern_full.PAD_ID],
        ],
        dtype=torch.long,
    )
    gt_boxes = [
        extract_prose_gt_boxes(
            [{"tag": "Title", "bbox_px": [16, 12, 96, 36], "orientation_deg": 0}],
            content_hw_px=(128.0, 128.0),
        ),
        extract_prose_gt_boxes(
            [{"tag": "Tempo", "bbox_px": [20, 48, 80, 68], "orientation_deg": 0}],
            content_hw_px=(128.0, 128.0),
        ),
    ]

    # Compare backbone grads with prose_layout_loss_weight=1.0 vs 0.0 to prove zero backbone drift
    model_a = UniOMRv2Net(cfg)
    sd_init = {k: v.detach().clone() for k, v in model_a.state_dict().items()}
    model_b = UniOMRv2Net(cfg)
    model_b.load_state_dict(sd_init, strict=True)

    model_a.train()
    model_b.train()

    torch.manual_seed(99)
    losses_a, _ = tv2.forward_and_loss_v2(
        model_a,
        imgs,
        seq,
        prose_gt_boxes=gt_boxes,
        prose_layout_loss_weight=1.0,
        cotrain_prose_head=True,
        device=torch.device("cpu"),
    )
    assert "prose_layout_loss" in losses_a
    assert "prose_heatmap_loss" in losses_a
    assert "prose_box_loss" in losses_a
    assert "prose_giou_loss" in losses_a
    assert "prose_orient_loss" in losses_a
    assert torch.isfinite(losses_a["prose_layout_loss"])
    losses_a["loss"].backward()

    torch.manual_seed(99)
    losses_b, _ = tv2.forward_and_loss_v2(
        model_b,
        imgs,
        seq,
        prose_gt_boxes=gt_boxes,
        prose_layout_loss_weight=0.0,
        cotrain_prose_head=True,
        device=torch.device("cpu"),
    )
    losses_b["loss"].backward()

    assert any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in model_a.encoder.prose_layout_head.parameters()
    )
    assert all(
        p.grad is None or float(p.grad.abs().sum().item()) == 0.0
        for p in model_b.encoder.prose_layout_head.parameters()
    )
    for (na, pa), (_, pb) in zip(model_a.backbone.named_parameters(), model_b.backbone.named_parameters()):
        if pa.grad is None and pb.grad is None:
            continue
        assert pa.grad is not None and pb.grad is not None, f"Grad presence mismatch on {na}"
        assert torch.allclose(pa.grad, pb.grad, atol=1e-6, rtol=1e-5), f"Backbone grad drifted on {na}"

    # When prose_gt_boxes is absent, cotrain_prose_head=True cleanly skips prose loss
    model_a.zero_grad(set_to_none=True)
    losses_no_boxes, _ = tv2.forward_and_loss_v2(
        model_a,
        imgs,
        seq,
        prose_gt_boxes=None,
        cotrain_prose_head=True,
        device=torch.device("cpu"),
    )
    assert "prose_layout_loss" not in losses_no_boxes


def test_checkpoint_payload_stamps_prose_layout_trained_flag(tmp_path: Path) -> None:
    cfg = _tiny_v2_cfg(use_prose_layout_head=True)
    model = UniOMRv2Net(cfg)

    for flag_kwargs, expected in (
        ({"cotrain_prose_head": False, "train_prose_head_only": False}, False),
        ({"cotrain_prose_head": True, "train_prose_head_only": False}, True),
        ({"cotrain_prose_head": False, "train_prose_head_only": True}, True),
    ):
        args_ns = SimpleNamespace(
            unsafe_skip_prelaunch_gate=False,
            unsafe_skip_canary=False,
            allow_multi_head_bundle=False,
            **flag_kwargs,
        )
        gmeta = tv2._extract_guardrail_metadata(args=args_ns)
        assert gmeta["prose_layout_trained"] is expected

        _, lp_payload, _, ep_payload = tv2.prepare_v2_latest_payloads(
            out_dir=tmp_path,
            model=model,
            cfg=cfg,
            step=10,
            guardrail_meta=gmeta,
        )
        assert lp_payload["prose_layout_trained"] is expected
        assert ep_payload is None

        ema_payload = tv2.build_ema_checkpoint_payload(
            model=model,
            cfg=cfg,
            step=10,
            guardrail_meta=gmeta,
        )
        assert ema_payload["prose_layout_trained"] is expected


# ---------------------------------------------------------------------------
# 3. Unanchored ProseLayoutHead Box Promotion (ocr_bridge.py)
# ---------------------------------------------------------------------------


def _sample_two_system_tokens() -> List[str]:
    return [
        "<schema:full>",
        "<sys>",
        "clef-G2",
        "time-4-4",
        "quarter",
        "C",
        "oct4",
        "quarter",
        "D",
        "oct4",
        "quarter",
        "E",
        "oct4",
        "quarter",
        "F",
        "oct4",
        "bar",
        "<sys>",
        "clef-G2",
        "quarter",
        "G",
        "oct4",
        "quarter",
        "A",
        "oct4",
        "quarter",
        "B",
        "oct4",
        "quarter",
        "C",
        "oct5",
        "bar",
    ]


def test_promote_unanchored_prose_boxes_clean_and_filtered() -> None:
    img = np.full((240, 400, 3), 255, dtype=np.uint8)
    tokens = _sample_two_system_tokens()
    sys_y_norms = [(0.18, 0.34), (0.58, 0.74)]
    existing_l3 = [
        {"cls": "verbal_directive_comment", "bbox": [0.40, 0.35, 0.55, 0.41], "musical_anchor": {"tag": "<dir>"}},
    ]

    prose_regions = [
        # 1. Clean high-conf tempo above system 0 -> should promote to <tempo> on sys 0
        {"cls": "tempo_prose", "conf": 0.91, "bbox": [0.12, 0.11, 0.35, 0.17], "orientation_deg": 0},
        # 2. Clean high-conf section_header above system 1 -> should promote to <reh> on sys 1
        {"cls": "section_header", "conf": 0.86, "bbox": [0.48, 0.50, 0.56, 0.56], "orientation_deg": 0},
        # 3. Clean high-conf verbal_directive_comment that OCR reads as closed-set dynamic "mf" -> rejected!
        {"cls": "verbal_directive_comment", "conf": 0.88, "bbox": [0.65, 0.35, 0.75, 0.41], "orientation_deg": 0},
        # 4. High-IoU (>= 0.35) overlap with existing L3 span -> skipped before OCR
        {"cls": "verbal_directive_comment", "conf": 0.95, "bbox": [0.40, 0.35, 0.55, 0.41], "orientation_deg": 0},
        # 5. Low-conf (< 0.75) -> skipped before OCR
        {"cls": "tempo_prose", "conf": 0.60, "bbox": [0.12, 0.50, 0.35, 0.56], "orientation_deg": 0},
        # 6. Non-promotable class (title / copyright_footer) -> skipped before OCR
        {"cls": "title", "conf": 0.99, "bbox": [0.25, 0.02, 0.75, 0.08], "orientation_deg": 0},
    ]

    # Ordered by conf desc: tempo_prose (0.91), verbal_directive_comment (0.88), section_header (0.86)
    backend = _MockOCRBackend([
        ("Allegro moderato", 0.95),
        ("mf", 0.97),  # closed-set dynamic must be rejected by validate_ocr_text_for_tag
        ("B", 0.93),
    ])

    promoted = ob.promote_unanchored_prose_boxes(
        prose_regions,
        tokens,
        img,
        backend,
        existing_l3_regions=existing_l3,
        prose_layout_trained=True,
        sys_y_norms=sys_y_norms,
    )

    assert backend.calls == 3
    assert len(promoted) == 2

    p_tempo = promoted[0]
    assert p_tempo["tag"] == "<tempo>"
    assert p_tempo["text"] == "Allegro moderato"
    assert p_tempo["musical_anchor"]["system_index"] == 0
    assert p_tempo["musical_anchor"]["note_index"] is not None
    assert p_tempo["bekern_tokens"][0] == "<tempo>"
    assert p_tempo["bekern_tokens"][-1] == "</text_span>"

    p_reh = promoted[1]
    assert p_reh["tag"] == "<reh>"
    assert p_reh["text"] == "B"
    assert p_reh["musical_anchor"]["system_index"] == 1
    assert p_reh["musical_anchor"]["note_index"] is not None


def test_promote_unanchored_prose_boxes_rejects_noisy_spam_and_untrained_head() -> None:
    img = np.full((240, 400, 3), 255, dtype=np.uint8)
    tokens = _sample_two_system_tokens()

    # 18 noisy unanchored boxes (>= 15) with prose_layout_trained=None -> rejected with 0 OCR calls
    noisy_boxes = [
        {
            "cls": "verbal_directive_comment",
            "conf": 0.90,
            "bbox": [0.05 + (i % 6) * 0.14, 0.10 + (i // 6) * 0.25, 0.16 + (i % 6) * 0.14, 0.18 + (i // 6) * 0.25],
            "orientation_deg": 0,
        }
        for i in range(18)
    ]
    backend_spam = _MockOCRBackend([("dolce", 0.95)] * 20)
    res_spam = ob.promote_unanchored_prose_boxes(
        noisy_boxes,
        tokens,
        img,
        backend_spam,
        prose_layout_trained=None,
    )
    assert res_spam == []
    assert backend_spam.calls == 0

    # Explicitly untrained head (prose_layout_trained=False) rejects even 1 clean box
    clean_one = [{"cls": "tempo_prose", "conf": 0.95, "bbox": [0.12, 0.10, 0.35, 0.18], "orientation_deg": 0}]
    backend_untrained = _MockOCRBackend([("Andante", 0.95)])
    res_untrained = ob.promote_unanchored_prose_boxes(
        clean_one,
        tokens,
        img,
        backend_untrained,
        prose_layout_trained=False,
    )
    assert res_untrained == []
    assert backend_untrained.calls == 0

    # Non-degenerate < 15 count with prose_layout_trained=None still promotes cleanly
    backend_ok = _MockOCRBackend([("Andante", 0.95)])
    res_ok = ob.promote_unanchored_prose_boxes(
        clean_one,
        tokens,
        img,
        backend_ok,
        prose_layout_trained=None,
        sys_y_norms=[(0.22, 0.42), (0.60, 0.80)],
    )
    assert len(res_ok) == 1
    assert res_ok[0]["tag"] == "<tempo>"
    assert res_ok[0]["text"] == "Andante"
    assert backend_ok.calls == 1


def test_refine_bekern_with_ocr_prose_promotion_end_to_end() -> None:
    img = np.full((240, 400, 3), 255, dtype=np.uint8)
    tokens = _sample_two_system_tokens()
    sys_y_norms = [(0.18, 0.34), (0.58, 0.74)]

    prose_regions = [
        {"cls": "tempo_prose", "conf": 0.91, "bbox": [0.12, 0.11, 0.35, 0.17], "orientation_deg": 0},
        {"cls": "section_header", "conf": 0.86, "bbox": [0.48, 0.50, 0.56, 0.56], "orientation_deg": 0},
    ]
    backend = _MockOCRBackend([("Allegro", 0.95), ("B", 0.93)])
    refined, stats = ob.refine_bekern_with_ocr(
        tokens,
        img,
        [],
        backend,
        prose_regions=prose_regions,
        prose_layout_trained=True,
        sys_y_norms=sys_y_norms,
    )
    assert stats["ocr_prose_boxes_promoted"] == 2
    assert backend.calls == 2
    assert "<tempo>" in refined and "Allegro" in refined
    assert "<reh>" in refined and "B" in refined

"""Unit tests for detached 11-class oriented ProseLayoutHead (<0.4M params) and GT schema."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prose_layout_head import (  # noqa: E402
    BOILERPLATE_CLASSES,
    ORIENTATION_CLASSES,
    PROSE_CLASS_TO_IDX,
    PROSE_CLASSES,
    ProseLayoutHead,
    compute_prose_layout_loss,
    compute_prose_recall_metrics,
    decode_prose_boxes,
)
from prose_layout_gt import (  # noqa: E402
    build_centernet_targets,
    extract_prose_gt_boxes,
    map_raw_tag_to_prose_class,
    snap_orientation_deg,
)


def test_prose_layout_head_contract_and_content_mask():
    head = ProseLayoutHead(in_channels=320)
    param_count = sum(p.numel() for p in head.parameters())
    assert param_count < 400_000, f"ProseLayoutHead has {param_count} params (>= 400,000)"
    assert PROSE_CLASSES == (
        "title",
        "subtitle",
        "composer",
        "lyricist_arranger",
        "part_label",
        "section_header",
        "tempo_prose",
        "verbal_directive_comment",
        "copyright_footer",
        "lyric_block",
        "page_number",
    )
    assert len(PROSE_CLASSES) == 11
    assert ORIENTATION_CLASSES == (0, 90, 270)
    assert BOILERPLATE_CLASSES == frozenset({"page_number"})

    p3 = torch.randn(1, 320, 176, 128)  # padded 1408x1024 / 8
    out = head(p3, content_hw_px=torch.tensor([[800, 640]]))  # /8 -> (100, 80)
    assert out["heatmap"].shape == (1, 11, 176, 128)
    assert (out["heatmap"][:, :, 100:, :] == -1e4).all()
    assert (out["heatmap"][:, :, :, 80:] == -1e4).all()
    assert (out["heatmap"][:, :, :100, :80] > -1e4).all()
    assert out["boxes_norm"].shape == (1, 176, 128, 4)
    assert out["orient_logits"].shape == (1, 176, 128, 3)
    # Invalid padded cells must have zeroed boxes
    assert (out["boxes_norm"][:, 100:, :, :] == 0.0).all()
    assert (out["boxes_norm"][:, :, 80:, :] == 0.0).all()


def test_prose_layout_head_detaches_p3_gradients():
    head = ProseLayoutHead(in_channels=240)
    assert sum(p.numel() for p in head.parameters()) < 400_000
    p3 = torch.randn(2, 240, 64, 48, requires_grad=True)
    content_hw = torch.tensor([[480, 320], [512, 384]])
    out = head(p3, content_hw_px=content_hw)
    loss = out["heatmap"].sum() + out["boxes_norm"].sum() + out["orient_logits"].sum()
    loss.backward()
    # p3.detach() guarantees zero gradient flow into the OMR vision backbone
    assert p3.grad is None
    # Head parameters themselves must receive gradients
    has_head_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())
    assert has_head_grad


def test_prose_layout_head_normalizes_by_content_hw_not_padded_hw():
    torch.manual_seed(42)
    head = ProseLayoutHead(in_channels=320)
    head.eval()
    content_hw = torch.tensor([[640, 480]])  # /8 -> (80, 60)
    p3_small = torch.randn(1, 320, 96, 80)
    p3_large = torch.zeros(1, 320, 176, 128)
    p3_large[:, :, :96, :80] = p3_small

    with torch.no_grad():
        out_small = head(p3_small, content_hw_px=content_hw)
        out_large = head(p3_large, content_hw_px=content_hw)

    # Interior valid cells (away from the 96x80 conv padding boundary) must match exactly
    interior_small = out_small["boxes_norm"][:, 8:72, 8:52, :]
    interior_large = out_large["boxes_norm"][:, 8:72, 8:52, :]
    assert torch.allclose(interior_small, interior_large, atol=1e-5)
    # All valid boxes must satisfy 0 <= x0 <= x1 <= 1 and 0 <= y0 <= y1 <= 1
    valid_boxes = out_small["boxes_norm"][:, :80, :60, :]
    assert (valid_boxes >= 0.0).all() and (valid_boxes <= 1.0).all()
    assert (valid_boxes[..., 0] <= valid_boxes[..., 2] + 1e-6).all()
    assert (valid_boxes[..., 1] <= valid_boxes[..., 3] + 1e-6).all()


def test_prose_layout_head_ceil_div8_bounds_and_decode():
    head = ProseLayoutHead(in_channels=320)
    p3 = torch.randn(1, 320, 40, 30)
    # 201 / 8 = 25.125 -> ceil = 26; 153 / 8 = 19.125 -> ceil = 20
    out = head(p3, content_hw_px=torch.tensor([[201, 153]]))
    assert (out["heatmap"][:, :, 26:, :] == -1e4).all()
    assert (out["heatmap"][:, :, :, 20:] == -1e4).all()
    assert (out["heatmap"][:, :, :26, :20] > -1e4).all()

    # Inject a synthetic peak at (y=5, x=6) for class "part_label" with 90 deg orientation
    hm = torch.full((1, 11, 40, 30), -10.0)
    hm[:, :, 26:, :] = -1e4
    hm[:, :, :, 20:] = -1e4
    part_idx = PROSE_CLASS_TO_IDX["part_label"]
    hm[0, part_idx, 5, 6] = 4.0  # sigmoid(4.0) ~ 0.982
    boxes = torch.zeros(1, 40, 30, 4)
    boxes[0, 5, 6] = torch.tensor([0.02, 0.10, 0.08, 0.40])
    orient = torch.zeros(1, 40, 30, 3)
    orient[0, 5, 6] = torch.tensor([-1.0, 5.0, -1.0])  # index 1 -> 90 deg

    decoded = decode_prose_boxes(hm, boxes, orient, score_thresh=0.5, topk=16)
    assert len(decoded) == 1 and len(decoded[0]) == 1
    det = decoded[0][0]
    assert det["cls"] == "part_label"
    assert det["orientation_deg"] == 90
    assert det["is_boilerplate"] is False
    assert det["conf"] > 0.95
    assert det["bbox"] == pytest.approx([0.02, 0.10, 0.08, 0.40], abs=1e-5)


def test_prose_layout_gt_schema_and_targets():
    assert snap_orientation_deg(0) == 0
    assert snap_orientation_deg(3.5) == 0
    assert snap_orientation_deg(90) == 90
    assert snap_orientation_deg(88) == 90
    assert snap_orientation_deg(-90) == 270
    assert snap_orientation_deg(270) == 270
    assert snap_orientation_deg(265) == 270

    assert map_raw_tag_to_prose_class("Title") == "title"
    assert map_raw_tag_to_prose_class("PartName") == "part_label"
    assert map_raw_tag_to_prose_class("PageNumber") == "page_number"
    assert map_raw_tag_to_prose_class("StaffText") == "verbal_directive_comment"
    assert map_raw_tag_to_prose_class("Lyrics") == "lyric_block"

    raw_items = [
        {"tag": "Title", "bbox_px": [100, 40, 540, 120], "orientation_deg": 0},
        {"tag": "PartName", "bbox_px": [10, 200, 50, 500], "orientation_deg": -90},
        {"tag": "PageNumber", "bbox_px": [580, 20, 620, 48], "orientation_deg": 0},
        # Degenerate zero-width box should be filtered out
        {"tag": "Composer", "bbox_px": [300, 100, 300, 130], "orientation_deg": 0},
    ]
    gt = extract_prose_gt_boxes(raw_items, content_hw_px=(800, 640))
    assert len(gt) == 3
    assert gt[0]["cls"] == "title"
    assert gt[0]["bbox"] == pytest.approx([100 / 640, 40 / 800, 540 / 640, 120 / 800], abs=1e-6)
    assert gt[0]["orientation_deg"] == 0
    assert gt[1]["cls"] == "part_label"
    assert gt[1]["orientation_deg"] == 270
    assert gt[2]["cls"] == "page_number"
    assert gt[2]["is_boilerplate"] is True

    targets = build_centernet_targets([gt], h3=128, w3=96, content_hw_px=torch.tensor([[800, 640]]))
    assert targets["heatmap"].shape == (1, 11, 128, 96)
    assert targets["boxes_norm"].shape == (1, 128, 96, 4)
    assert targets["orient_idx"].shape == (1, 128, 96)
    assert targets["pos_mask"].sum().item() == 3

    # Loss should compute cleanly and backprop
    head = ProseLayoutHead(in_channels=320)
    p3 = torch.randn(1, 320, 128, 96)
    out = head(p3, content_hw_px=torch.tensor([[800, 640]]))
    losses = compute_prose_layout_loss(out, targets)
    assert torch.isfinite(losses["total_loss"])
    assert torch.isfinite(losses["giou_loss"])
    assert targets["reg_mask"].sum().item() >= targets["pos_mask"].sum().item()
    losses["total_loss"].backward()


def test_prose_layout_head_onnx_tuple_and_param_budget():
    head = ProseLayoutHead(in_channels=320)
    param_count = sum(p.numel() for p in head.parameters())
    assert 100_000 < param_count < 400_000, f"Unexpected param_count={param_count}"
    p3 = torch.randn(2, 320, 48, 36)
    chw = torch.tensor([[360.0, 280.0], [384.0, 288.0]])
    out_dict = head(p3, content_hw_px=chw)
    assert set(out_dict.keys()) == {"heatmap", "boxes_norm", "orient_logits", "valid_mask"}
    hm, boxes, orient = head.forward_onnx_tuple(p3, content_hw_px=chw)
    assert hm.shape == (2, 11, 48, 36)
    assert boxes.shape == (2, 48, 36, 4)
    assert orient.shape == (2, 48, 36, 3)
    assert torch.equal(hm, out_dict["heatmap"])
    assert torch.equal(boxes, out_dict["boxes_norm"])
    assert torch.equal(orient, out_dict["orient_logits"])


def test_prose_layout_head_tiny_synthetic_batch_converges_to_recall_1():
    """Verify forward/backward convergence on a synthetic batch with wide title, tiny page_number, and 90-deg part_label."""
    torch.manual_seed(7)
    head = ProseLayoutHead(in_channels=64, hidden_channels=64)
    assert sum(p.numel() for p in head.parameters()) < 400_000

    # Fixed synthetic /8 feature map (256x256 px -> 32x32 grid) with distinct localized signals
    h_px, w_px = 256.0, 256.0
    content_hw = torch.tensor([[h_px, w_px]], dtype=torch.float32)
    raw_items = [
        {"tag": "Title", "bbox_px": [32, 16, 224, 48], "orientation_deg": 0},         # wide 192x32 banner
        {"tag": "PartName", "bbox_px": [8, 96, 32, 200], "orientation_deg": 90},      # tall rotated 24x104
        {"tag": "PageNumber", "bbox_px": [224, 16, 244, 34], "orientation_deg": 0},   # tiny 20x18 box
    ]
    gt_boxes = extract_prose_gt_boxes(raw_items, content_hw_px=(h_px, w_px))
    targets = build_centernet_targets([gt_boxes], h3=32, w3=32, content_hw_px=content_hw)

    p3 = torch.randn(1, 64, 32, 32) * 0.1
    # Inject weak spatial cues at box regions so a conv head can distinguish them cleanly
    p3[0, 0:8, 2:6, 4:28] += 1.5     # title region
    p3[0, 8:16, 12:25, 1:4] += 1.5   # part_label region
    p3[0, 16:24, 2:5, 28:31] += 1.5  # page_number region

    opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=0.0)
    init_loss = None
    final_loss = None
    for _ in range(120):
        opt.zero_grad()
        out = head(p3, content_hw_px=content_hw)
        losses = compute_prose_layout_loss(out, targets)
        if init_loss is None:
            init_loss = float(losses["total_loss"].item())
        losses["total_loss"].backward()
        opt.step()
        final_loss = float(losses["total_loss"].item())

    assert init_loss is not None and final_loss is not None
    assert final_loss < init_loss * 0.1, f"Loss did not converge: init={init_loss:.4f}, final={final_loss:.4f}"

    head.eval()
    with torch.no_grad():
        out = head(p3, content_hw_px=content_hw)
    dets = decode_prose_boxes(out["heatmap"], out["boxes_norm"], out["orient_logits"], score_thresh=0.35, topk=16)
    metrics = compute_prose_recall_metrics(dets, [gt_boxes], iou_thresh=0.5)
    assert metrics["class_aware_recall"] == 1.0, f"Expected Recall@0.5=1.0, got {metrics}"
    assert metrics["class_agnostic_recall"] == 1.0
    assert metrics["orient_acc"] == 1.0
    assert metrics["pn_to_comp"] == 0
    assert metrics["per_class_recall"] == {"title": 1.0, "part_label": 1.0, "page_number": 1.0}

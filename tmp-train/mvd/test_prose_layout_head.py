"""Unit tests for detached 11-class oriented ProseLayoutHead (<0.4M params) and GT schema."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prose_layout_head import (  # noqa: E402
    BOILERPLATE_CLASSES,
    DEFAULT_PROSE_CLASS_WEIGHTS,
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
    assert metrics["nc_pages"] == 0
    assert metrics["nc_fp_pages"] == 0
    assert metrics["nc_fp_boxes"] == 0
    assert metrics["per_class_recall"] == {"title": 1.0, "part_label": 1.0, "page_number": 1.0}


def test_prose_layout_loss_class_weights():
    assert len(DEFAULT_PROSE_CLASS_WEIGHTS) == len(PROSE_CLASSES) == 11
    assert DEFAULT_PROSE_CLASS_WEIGHTS == pytest.approx(
        (1.0, 1.62, 1.30, 1.54, 1.20, 1.89, 2.26, 1.69, 1.16, 2.42, 1.31)
    )

    torch.manual_seed(0)
    head = ProseLayoutHead(in_channels=32, hidden_channels=32)
    p3 = torch.randn(1, 32, 32, 32)
    chw = torch.tensor([[256.0, 256.0]])
    gt = extract_prose_gt_boxes(
        [{"tag": "Lyrics", "bbox_px": [32, 120, 224, 180], "orientation_deg": 0}],
        content_hw_px=(256.0, 256.0),
    )
    targets = build_centernet_targets([gt], h3=32, w3=32, content_hw_px=chw)
    out = head(p3, content_hw_px=chw)

    loss_none = compute_prose_layout_loss(out, targets, class_weights=None)
    loss_ones = compute_prose_layout_loss(out, targets, class_weights=torch.ones(11))
    assert torch.allclose(loss_none["heatmap_loss"], loss_ones["heatmap_loss"], atol=1e-6)

    cw_1d = torch.tensor(DEFAULT_PROSE_CLASS_WEIGHTS, dtype=torch.float32)
    cw_4d = cw_1d.view(1, 11, 1, 1)
    loss_1d = compute_prose_layout_loss(out, targets, class_weights=cw_1d)
    loss_4d = compute_prose_layout_loss(out, targets, class_weights=cw_4d)
    assert torch.allclose(loss_1d["heatmap_loss"], loss_4d["heatmap_loss"], atol=1e-6)
    # lyric_block weight is 2.42 > 1.0, so weighted positive focal loss must strictly exceed uniform loss
    assert loss_1d["heatmap_loss"].item() > loss_none["heatmap_loss"].item()

    with pytest.raises(ValueError):
        compute_prose_layout_loss(out, targets, class_weights=torch.ones(5))


def test_decode_prose_boxes_classwise_nms_and_per_class_thresh():
    hm = torch.full((1, 11, 20, 20), -10.0)
    boxes = torch.zeros(1, 20, 20, 4)
    orient = torch.zeros(1, 20, 20, 3)

    title_idx = PROSE_CLASS_TO_IDX["title"]
    sub_idx = PROSE_CLASS_TO_IDX["subtitle"]

    # Two separate 3x3 peaks for the SAME class ("title") with high-IoU overlapping boxes
    hm[0, title_idx, 4, 4] = 3.0  # sigmoid ~ 0.953
    boxes[0, 4, 4] = torch.tensor([0.10, 0.10, 0.60, 0.20])
    hm[0, title_idx, 4, 8] = 1.5  # sigmoid ~ 0.818
    boxes[0, 4, 8] = torch.tensor([0.12, 0.10, 0.62, 0.20])  # IoU ~ 0.92 >= 0.45

    # Overlapping DIFFERENT class ("subtitle") at another peak with identical box -> must NOT be suppressed
    hm[0, sub_idx, 8, 4] = 0.5  # sigmoid ~ 0.622
    boxes[0, 8, 4] = torch.tensor([0.10, 0.10, 0.60, 0.20])

    # With class-wise NMS enabled (default 0.45): duplicate title suppressed, subtitle kept
    dets_nms = decode_prose_boxes(hm, boxes, orient, score_thresh=0.35, topk=16, nms_iou=0.45)[0]
    assert len(dets_nms) == 2
    assert [d["cls"] for d in dets_nms] == ["title", "subtitle"]
    assert dets_nms[0]["conf"] > 0.95

    # With NMS disabled (0.0): all 3 peaks kept
    dets_no_nms = decode_prose_boxes(hm, boxes, orient, score_thresh=0.35, topk=16, nms_iou=0.0)[0]
    assert len(dets_no_nms) == 3

    # Per-class threshold: raise subtitle threshold above 0.622 so only title survives
    per_cls = [0.35] * 11
    per_cls[sub_idx] = 0.75
    dets_per_cls = decode_prose_boxes(hm, boxes, orient, score_thresh=per_cls, topk=16, nms_iou=0.45)[0]
    assert len(dets_per_cls) == 1
    assert dets_per_cls[0]["cls"] == "title"

    with pytest.raises(ValueError):
        decode_prose_boxes(hm, boxes, orient, score_thresh=[0.35, 0.5], topk=16)


def test_compute_prose_recall_metrics_nc_fp_tracking():
    pos_gt = [{"cls": "title", "bbox": [0.1, 0.1, 0.9, 0.2], "orientation_deg": 0}]
    pos_pred = [{"cls": "title", "bbox": [0.1, 0.1, 0.9, 0.2], "orientation_deg": 0, "conf": 0.9}]
    fp_preds = [
        {"cls": "composer", "bbox": [0.6, 0.1, 0.9, 0.15], "orientation_deg": 0, "conf": 0.5},
        {"cls": "page_number", "bbox": [0.9, 0.02, 0.95, 0.06], "orientation_deg": 0, "conf": 0.4},
    ]
    # Page 0: positive hit; Page 1: clean NC (0 FP); Page 2: NC with 2 FP boxes
    metrics = compute_prose_recall_metrics(
        preds_batch=[pos_pred, [], fp_preds],
        gt_batch=[pos_gt, [], []],
        iou_thresh=0.5,
    )
    assert metrics["nc_pages"] == 2
    assert metrics["nc_fp_pages"] == 1
    assert metrics["nc_fp_boxes"] == 2
    assert metrics["class_aware_recall"] == 1.0
    assert metrics["class_agnostic_recall"] == 1.0


def test_prose_head_only_keeps_backbone_eval_and_recipe_flags():
    import iter_recipe as rec
    import train_uni_v2 as tv2

    # 1) CLI parser default & choices for --prose-class-weights
    parser = tv2.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.prose_class_weights == "none"
    parsed_sw = parser.parse_args(["--prose-class-weights", "sqrt_inv"])
    assert parsed_sw.prose_class_weights == "sqrt_inv"

    # 2) prose_refresh recipe emits --augment, --val-count 439, --prose-class-weights sqrt_inv
    r = rec.recipe_iter31_prose_refresh()
    st = r.stage("prose_refresh")
    assert st.flags["--augment"] is True
    assert st.flags["--val-count"] == 439
    assert st.flags["--prose-class-weights"] == "sqrt_inv"
    cmd, _ = rec.build_train_cmd(
        recipe=r,
        stage="prose_refresh",
        platform="local",
        python_exe=sys.executable,
        train_script="tmp-train/mvd/train_uni_v2.py",
        out_dir="D:/tmp/prose_refresh_test",
    )
    ns = parser.parse_args(cmd[3:])
    assert ns.augment is True
    assert ns.val_count == 439
    assert ns.prose_class_weights == "sqrt_inv"

    # 3) forward_and_loss_v2(..., train_prose_head_only=True) forces backbone into eval() while keeping prose_head in train()
    class _DummyBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 32, kernel_size=1)
            self.saw_training = None

        def forward(self, x: torch.Tensor, return_pyramid: bool = False):
            self.saw_training = self.training
            p3 = torch.nn.functional.avg_pool2d(self.conv(x), kernel_size=8, stride=8)
            return p3, p3, p3

    class _DummyEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.prose_layout_head = ProseLayoutHead(in_channels=32, hidden_channels=32)

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = _DummyBackbone()
            self.encoder = _DummyEncoder()

    m = _DummyModel()
    m.train()  # simulate caller leaving full model in train()
    imgs = torch.rand(1, 1, 64, 64)
    seq = torch.zeros(1, 4, dtype=torch.long)
    cw = torch.tensor(DEFAULT_PROSE_CLASS_WEIGHTS, dtype=torch.float32)
    gt_boxes = extract_prose_gt_boxes(
        [{"tag": "Title", "bbox_px": [8, 8, 56, 24], "orientation_deg": 0}],
        content_hw_px=(64.0, 64.0),
    )
    losses, _ = tv2.forward_and_loss_v2(
        m,
        imgs,
        seq,
        prose_gt_boxes=[gt_boxes],
        prose_class_weights=cw,
        train_prose_head_only=True,
        prose_photometric_aug=True,
        device=torch.device("cpu"),
    )
    assert m.backbone.saw_training is False
    assert m.backbone.training is False
    assert m.encoder.prose_layout_head.training is True
    assert torch.isfinite(losses["loss"])


def test_prose_recall_metrics_strict_one_to_one_matching():
    """A1 #3 regression: 1 pred cannot match 2 overlapping GTs; preds sorted by conf desc."""
    gts = [
        {"cls": "title", "bbox": [0.10, 0.10, 0.50, 0.20], "orientation_deg": 0},
        {"cls": "title", "bbox": [0.11, 0.10, 0.51, 0.20], "orientation_deg": 0},
    ]
    single_pred = [
        {"cls": "title", "bbox": [0.105, 0.10, 0.505, 0.20], "orientation_deg": 0, "conf": 0.9},
    ]
    m = compute_prose_recall_metrics([single_pred], [gts], iou_thresh=0.5)
    assert m["n_gt"] == 2
    assert m["n_pred"] == 1
    assert m["class_aware_recall"] == 0.5
    assert m["class_agnostic_recall"] == 0.5
    assert m["precision"] == 1.0
    assert m["orient_acc"] == 1.0

    # Unsorted predictions with identical bbox: higher-conf pred must claim the GT first.
    unsorted_preds = [
        {"cls": "title", "bbox": [0.10, 0.10, 0.50, 0.20], "orientation_deg": 0, "conf": 0.4},
        {"cls": "title", "bbox": [0.10, 0.10, 0.50, 0.20], "orientation_deg": 90, "conf": 0.95},
    ]
    m_sort = compute_prose_recall_metrics([unsorted_preds], [[gts[0]]], iou_thresh=0.5)
    assert m_sort["class_aware_recall"] == 1.0
    assert m_sort["class_agnostic_recall"] == 1.0
    assert m_sort["orient_acc"] == 0.0



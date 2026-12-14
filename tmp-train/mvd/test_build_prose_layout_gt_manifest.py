"""CPU unit tests for build_prose_layout_gt_manifest.py and train_uni_v2 ProseLayoutHead loader."""

from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from build_prose_layout_gt_manifest import (  # noqa: E402
    _discover_fonts,
    composite_prose_on_score_page,
    extract_musicxml_credit_boxes,
    ingest_hwsim_prose_boxes,
    load_hwsim_gt_dir_rows,
    map_hwsim_prose_class,
    transform_boxes_rotate_cw,
)
from prose_layout_gt import build_centernet_targets, extract_prose_gt_boxes  # noqa: E402
from prose_layout_head import (  # noqa: E402
    ORIENTATION_CLASSES,
    PROSE_CLASSES,
    ProseLayoutHead,
    compute_prose_layout_loss,
)


def test_transform_boxes_rotate_cw_pixel_exact() -> None:
    """90 deg CW and 270 deg CW box transforms must match PIL ROTATE_270 / ROTATE_90 pixels exactly."""
    W, H = 400, 600
    im = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(im)
    # Draw a dark rectangle at [40, 60, 140, 120]
    draw.rectangle([40, 60, 140, 120], fill=0)
    boxes = extract_prose_gt_boxes(
        [{"cls": "title", "bbox_px": [40, 60, 140, 120], "orientation_deg": 0}],
        content_hw_px=(H, W),
    )

    for rot_deg, pil_op in ((90, Image.Transpose.ROTATE_270), (270, Image.Transpose.ROTATE_90)):
        im_r = im.transpose(pil_op)
        arr = np.asarray(im_r)
        rH, rW = arr.shape
        ys, xs = np.where(arr < 128)
        exp = [xs.min() / rW, ys.min() / rH, (xs.max() + 1) / rW, (ys.max() + 1) / rH]
        tboxes = transform_boxes_rotate_cw(boxes, rot_deg)
        assert len(tboxes) == 1
        assert tboxes[0]["orientation_deg"] == rot_deg
        got = tboxes[0]["bbox"]
        for g, e in zip(got, exp):
            assert abs(float(g) - float(e)) < 0.005, f"rot={rot_deg} got={got} exp={exp}"

    # Round-trip 90 + 270 -> identity
    rt = transform_boxes_rotate_cw(transform_boxes_rotate_cw(boxes, 90), 270)
    assert rt[0]["orientation_deg"] == 0
    for g, e in zip(rt[0]["bbox"], boxes[0]["bbox"]):
        assert abs(float(g) - float(e)) < 1e-6


def test_extract_musicxml_credit_boxes_ink_verified(tmp_path: Path) -> None:
    """Only credits with actual ink at the projected position should be extracted."""
    W, H = 800, 1130
    im = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(im)
    # Draw ink at title location (center top: x=400, y~45)
    draw.rectangle([280, 35, 520, 65], fill=20)
    img_p = tmp_path / "score_p01.png"
    im.save(img_p)

    xml_str = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <defaults>
    <page-layout>
      <page-height>1683.36</page-height>
      <page-width>1190.88</page-width>
    </page-layout>
  </defaults>
  <credit page="1">
    <credit-type>title</credit-type>
    <credit-words default-x="595.44" default-y="1620.0" justify="center" valign="top" font-size="24">Test Sonata</credit-words>
  </credit>
  <credit page="1">
    <credit-type>composer</credit-type>
    <credit-words default-x="1130.0" default-y="1500.0" justify="right" valign="bottom" font-size="12">Ghost Composer</credit-words>
  </credit>
</score-partwise>
"""
    xml_p = tmp_path / "score.musicxml.gz"
    xml_p.write_bytes(gzip.compress(xml_str.encode("utf-8")))

    boxes, hw = extract_musicxml_credit_boxes(xml_p, img_p, page_num=1)
    assert hw == (H, W)
    # Title has ink -> kept; composer has no ink -> rejected!
    assert len(boxes) == 1
    assert boxes[0]["cls"] == "title"
    assert boxes[0]["orientation_deg"] == 0
    x0, y0, x1, y1 = boxes[0]["bbox"]
    assert 0.30 <= x0 <= 0.38 and 0.62 <= x1 <= 0.70
    assert 0.02 <= y0 <= 0.04 and 0.05 <= y1 <= 0.07


def test_composite_prose_on_score_page_and_loader_e2e(tmp_path: Path) -> None:
    """Verify compositing + train_uni_v2 loader + UniFullPageDataset + collate + ProseLayoutHead loss on CPU."""
    # Create a clean synthetic score page with staff lines in the middle (quiet top/bottom margins)
    W, H = 800, 1100
    im = Image.new("RGB", (W, H), (248, 246, 240))
    draw = ImageDraw.Draw(im)
    for sy in (260, 480, 700):
        for ln in range(5):
            draw.line([(80, sy + ln * 12), (720, sy + ln * 12)], fill=(30, 30, 30), width=2)
    src_img = tmp_path / "base_score.jpg"
    im.save(src_img, format="JPEG", quality=92)

    out_img = tmp_path / "comp_000000.jpg"
    boxes, (oh, ow) = composite_prose_on_score_page(
        src_img,
        out_img,
        existing_boxes=[],
        domain="printed",
        capture="clean",
        fonts=_discover_fonts(),
        rng=random.Random(123),
        include_vertical_margin=True,
    )
    assert out_img.is_file()
    assert len(boxes) >= 3
    assert any(b["orientation_deg"] in (90, 270) for b in boxes)
    for b in boxes:
        assert b["cls"] in PROSE_CLASSES
        assert b["orientation_deg"] in ORIENTATION_CLASSES
        x0, y0, x1, y1 = b["bbox"]
        assert 0.0 <= x0 < x1 <= 1.0
        assert 0.0 <= y0 < y1 <= 1.0

    # Create a minimal bekern-full file and manifest row, then test train_uni_v2 loader + UniFullPageDataset + collate
    bek_p = tmp_path / "s00.txt"
    bek_p.write_text("<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 bar\n", encoding="utf-8")
    manifest_p = tmp_path / "prose_test.jsonl"
    rec = {
        "image": str(out_img),
        "bekerns": [str(bek_p)],
        "domain": "printed",
        "bekern_version": "full",
        "layer_mask": 15,
        "prose_gt_boxes": boxes,
    }
    manifest_p.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    import train_uni_v2 as tv2
    import uni_omr as uo

    loaded_rows = tv2.load_fullpage_manifest_rows(manifest_p, require_bekern_full_gt=True, fail_fast=True)
    assert len(loaded_rows) == 1
    assert len(loaded_rows[0]) == 6
    assert loaded_rows[0][5]["prose_gt_boxes"] == boxes

    ds = uo.UniFullPageDataset(
        loaded_rows,
        fullpage_max_dim=512,
        max_seq_len=512,
        augment=False,
        return_uint8=True,
        bekern_full=True,
    )
    sample = ds[0]
    assert "prose_gt_boxes" in sample
    assert len(sample["prose_gt_boxes"]) == len(boxes)

    batch = uo.collate_uni_batch([sample])
    assert "prose_gt_boxes" in batch
    assert "content_hw_px" in batch
    assert batch["content_hw_px"].shape == (1, 2)
    assert len(batch["prose_gt_boxes"][0]) == len(boxes)

    # Feed into ProseLayoutHead + build_centernet_targets + compute_prose_layout_loss on CPU
    H_pad, W_pad = int(batch["images"].shape[-2]), int(batch["images"].shape[-1])
    h3, w3 = max(1, H_pad // 8), max(1, W_pad // 8)
    p3 = torch.randn(1, 320, h3, w3)
    head = ProseLayoutHead(in_channels=320)
    out = head(p3, content_hw_px=batch["content_hw_px"])
    targets = build_centernet_targets(
        batch["prose_gt_boxes"],
        h3=h3,
        w3=w3,
        content_hw_px=batch["content_hw_px"],
    )
    losses = compute_prose_layout_loss(out, targets)
    assert torch.isfinite(losses["total_loss"])
    assert float(losses["total_loss"].item()) > 0.0


def test_ingest_hwsim_prose_boxes_mapping_normalization_and_orientation() -> None:
    """Verify exact hw-score-sim@ccdec64 class mapping, (W, H) normalization, orientation, and skips."""
    W, H = 1600.0, 2000.0
    raw_prose_boxes = [
        {"x0": 400.0, "y0": 100.0, "x1": 1200.0, "y1": 180.0, "class_name": "title_header", "orientation_deg": -1.35, "text": "AUTUMN LEAVES"},
        {"x0": 1120.0, "y0": 200.0, "x1": 1440.0, "y1": 250.0, "class_name": "tempo_marking", "orientation_deg": 0.4, "text": "MEDIUM SWING"},
        {"x0": 160.0, "y0": 800.0, "x1": 640.0, "y1": 860.0, "class_name": "lyric_line", "orientation_deg": 0.0, "text": "The falling leaves"},
        {"x0": 1440.0, "y0": 80.0, "x1": 1520.0, "y1": 140.0, "class_name": "page_number", "orientation_deg": 0.0, "text": "- 4 -"},
        {"x0": 80.0, "y0": 400.0, "x1": 140.0, "y1": 700.0, "class_name": "part_label", "orientation_deg": 90.0, "text": "Violin I"},
        {"x0": 200.0, "y0": 320.0, "x1": 280.0, "y1": 380.0, "class_name": "rehearsal_mark", "orientation_deg": 0.0, "text": "A"},
        {"x0": 1200.0, "y0": 160.0, "x1": 1520.0, "y1": 210.0, "class_name": "composer_credit", "orientation_deg": 0.0, "text": "Op. 14"},
        {"x0": 320.0, "y0": 1000.0, "x1": 400.0, "y1": 1400.0, "class_name": "expression_text", "orientation_deg": -90.0, "text": "espressivo"},
        # Must be skipped: non-prose chord_symbol, unknown class, empty text, degenerate box
        {"x0": 300.0, "y0": 500.0, "x1": 360.0, "y1": 540.0, "class_name": "chord_symbol", "orientation_deg": 0.0, "text": "Cm7"},
        {"x0": 300.0, "y0": 500.0, "x1": 360.0, "y1": 540.0, "class_name": "unknown_widget", "orientation_deg": 0.0, "text": "???"},
        {"x0": 300.0, "y0": 500.0, "x1": 360.0, "y1": 540.0, "class_name": "title_header", "orientation_deg": 0.0, "text": "   "},
        {"x0": 500.0, "y0": 500.0, "x1": 500.0, "y1": 540.0, "class_name": "title_header", "orientation_deg": 0.0, "text": "ZeroW"},
    ]

    assert map_hwsim_prose_class("chord_symbol") is None
    boxes = ingest_hwsim_prose_boxes(raw_prose_boxes, image_wh=(W, H))
    assert len(boxes) == 8

    expected = [
        ("title", [0.25, 0.05, 0.75, 0.09], 0),
        ("tempo_prose", [0.70, 0.10, 0.90, 0.125], 0),
        ("lyric_block", [0.10, 0.40, 0.40, 0.43], 0),
        ("page_number", [0.90, 0.04, 0.95, 0.07], 0),
        ("part_label", [0.05, 0.20, 0.0875, 0.35], 90),
        ("section_header", [0.125, 0.16, 0.175, 0.19], 0),
        ("composer", [0.75, 0.08, 0.95, 0.105], 0),
        ("verbal_directive_comment", [0.20, 0.50, 0.25, 0.70], 270),
    ]
    for got, (exp_cls, exp_bbox, exp_orient) in zip(boxes, expected):
        assert got["cls"] == exp_cls
        assert got["cls"] in PROSE_CLASSES
        assert got["orientation_deg"] == exp_orient
        assert got["orientation_deg"] in ORIENTATION_CLASSES
        for gv, ev in zip(got["bbox"], exp_bbox):
            assert abs(float(gv) - float(ev)) < 1e-6


def test_load_hwsim_gt_dir_rows_and_centernet_targets(tmp_path: Path) -> None:
    """Verify --hwsim-gt-dir ingestion produces valid ProseLayoutHead CenterNet targets on CPU."""
    W, H = 800, 1024
    img_p = tmp_path / "hwsim_page_001.png"
    Image.new("RGB", (W, H), (245, 240, 230)).save(img_p)

    gt_payload = {
        "score_title": "Test HW Score",
        "source_path": "synthetic/test_hw.musicxml",
        "page_w": W,
        "page_h": H,
        "clean_paper": True,
        "prose_boxes": [
            {"x0": 200.0, "y0": 40.0, "x1": 600.0, "y1": 96.0, "class_name": "title_header", "orientation_deg": 0.5, "text": "Nocturne"},
            {"x0": 640.0, "y0": 40.0, "x1": 740.0, "y1": 80.0, "class_name": "page_number", "orientation_deg": 0.0, "text": "fol. 3r"},
            {"x0": 100.0, "y0": 200.0, "x1": 240.0, "y1": 240.0, "class_name": "chord_symbol", "orientation_deg": 0.0, "text": "G7"},
        ],
    }
    (tmp_path / "hwsim_page_001.json").write_text(json.dumps(gt_payload), encoding="utf-8")

    rows = load_hwsim_gt_dir_rows(tmp_path, max_hwsim=10)
    assert len(rows) == 1
    row = rows[0]
    assert row["domain"] == "hw_sim"
    assert row["capture"] == "clean"
    assert row["prose_stratum"] == "hwsim_pixel_exact"
    assert len(row["prose_gt_boxes"]) == 2
    assert {b["cls"] for b in row["prose_gt_boxes"]} == {"title", "page_number"}

    h3, w3 = H // 8, W // 8
    content_hw = torch.tensor([[float(H), float(W)]], dtype=torch.float32)
    targets = build_centernet_targets([row["prose_gt_boxes"]], h3=h3, w3=w3, content_hw_px=content_hw)
    assert int(targets["pos_mask"].sum().item()) == 2
    head = ProseLayoutHead(in_channels=320)
    out = head(torch.randn(1, 320, h3, w3), content_hw_px=content_hw)
    losses = compute_prose_layout_loss(out, targets)
    assert torch.isfinite(losses["total_loss"])
    assert float(losses["total_loss"].item()) > 0.0

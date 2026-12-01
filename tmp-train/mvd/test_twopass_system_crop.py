#!/usr/bin/env python3
"""CPU unit tests for EXP-INF-02A / EXP-ARCH-01A 2-pass system-crop decoder."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_uni_suite31  # noqa: E402
import twopass_system_crop as tp  # noqa: E402


SUITE31_DIR = REPO_ROOT / "data-gen" / "score-corpus" / "suite31"


def _make_synthetic_page(
    width: int,
    height: int,
    system_bands: List[Tuple[int, int]],
    *,
    bg_rgb: Tuple[int, int, int] = (255, 255, 255),
    ink_rgb: Tuple[int, int, int] = (20, 20, 20),
    dark_border_px: int = 0,
    noise_std: float = 0.0,
    seed: int = 42,
) -> Image.Image:
    """Create a deterministic synthetic multi-system score page with 5-line staves."""
    rng = np.random.default_rng(seed)
    arr = np.empty((height, width, 3), dtype=np.float32)
    arr[:, :, 0] = bg_rgb[0]
    arr[:, :, 1] = bg_rgb[1]
    arr[:, :, 2] = bg_rgb[2]

    if noise_std > 0.0:
        arr += rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32)

    x0 = max(dark_border_px + 20, int(width * 0.08))
    x1 = min(width - dark_border_px - 20, int(width * 0.92))
    for y_start, y_end in system_bands:
        band_h = y_end - y_start
        # Draw 2 staves (each 5 horizontal stafflines + vertical note stems/blobs)
        for staff_i in range(2):
            s_top = y_start + int(round(band_h * (0.12 + 0.48 * staff_i)))
            sp = max(2, int(round(band_h * 0.06)))
            for line_i in range(5):
                ly = min(height - 1, s_top + line_i * sp)
                arr[ly : min(height, ly + 2), x0:x1] = ink_rgb
            # Add notehead blobs along the staff
            for nx in range(x0 + 15, x1 - 15, 28):
                ny = min(height - 4, s_top + (nx % 4) * sp)
                arr[ny : ny + 4, nx : nx + 5] = ink_rgb

    if dark_border_px > 0:
        arr[:dark_border_px, :] = (18, 16, 15)
        arr[height - dark_border_px :, :] = (18, 16, 15)
        arr[:, :dark_border_px] = (18, 16, 15)
        arr[:, width - dark_border_px :] = (18, 16, 15)

    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr_u8, mode="RGB")


def _assert_valid_non_overlapping_boxes(
    boxes: List[Tuple[int, int]],
    expected_k: int,
    img_h: int,
) -> None:
    assert len(boxes) == expected_k
    for idx, (y0, y1) in enumerate(boxes):
        assert isinstance(y0, int) and isinstance(y1, int)
        assert 0 <= y0 < y1 <= img_h, f"Invalid box {idx}: {(y0, y1)} for H={img_h}"
        if idx > 0:
            prev_y0, prev_y1 = boxes[idx - 1]
            assert prev_y1 <= y0, f"Overlap between box {idx-1} {(prev_y0, prev_y1)} and {idx} {(y0, y1)}"
            assert prev_y0 < y0, f"Inversion between box {idx-1} and {idx}"


@pytest.mark.parametrize("k_systems", [3, 4, 5])
def test_segment_system_boxes_synthetic_clean(k_systems: int) -> None:
    """Recovers all K systems on a clean synthetic page with exact band coverage."""
    W, H = 900, 1200
    margin_top = 80
    margin_bot = 80
    usable = H - margin_top - margin_bot
    stride = usable // k_systems
    band_h = int(stride * 0.62)
    gt_bands = [
        (margin_top + i * stride, margin_top + i * stride + band_h)
        for i in range(k_systems)
    ]
    img = _make_synthetic_page(W, H, gt_bands)

    boxes = tp.segment_system_boxes(img, expected_sys_count=k_systems, pad_frac=0.12)
    _assert_valid_non_overlapping_boxes(boxes, k_systems, H)

    # Every predicted box must cover the vertical center of its corresponding GT band
    for (gy0, gy1), (py0, py1) in zip(gt_bands, boxes):
        gt_center = 0.5 * (gy0 + gy1)
        assert py0 <= gt_center <= py1, (
            f"GT center {gt_center} ({gy0}..{gy1}) not inside pred box ({py0}..{py1})"
        )


def test_segment_system_boxes_warm_parchment_and_dark_borders() -> None:
    """Adaptive high-pass projection ignores warm parchment tint and dark archival borders."""
    W, H = 1000, 1300
    gt_bands = [(130, 310), (410, 590), (690, 870), (970, 1150)]
    img = _make_synthetic_page(
        W,
        H,
        gt_bands,
        bg_rgb=(228, 210, 172),  # warm archival parchment
        ink_rgb=(128, 102, 74),  # faint iron-gall / sepia ink
        dark_border_px=42,       # black archival scan frame
        noise_std=4.0,
        seed=7,
    )

    boxes = tp.segment_system_boxes(img, expected_sys_count=4, pad_frac=0.12)
    _assert_valid_non_overlapping_boxes(boxes, 4, H)

    for (gy0, gy1), (py0, py1) in zip(gt_bands, boxes):
        gt_center = 0.5 * (gy0 + gy1)
        assert py0 <= gt_center <= py1
        # Dark top/bottom borders should not dominate the first/last system crop
        assert py1 - py0 < 400


def test_segment_system_boxes_with_saliency_map_fusion() -> None:
    """Encoder saliency_logits (B=1, C=1, H_p, W_p) fuses cleanly and deterministically."""
    W, H = 800, 1000
    gt_bands = [(100, 260), (420, 580), (740, 900)]
    img = _make_synthetic_page(W, H, gt_bands, bg_rgb=(235, 222, 195), ink_rgb=(140, 118, 90))

    # Build a synthetic (1, 1, 64, 48) saliency_logits tensor peaking on gt_bands
    h_p, w_p = 64, 48
    sal = torch.full((1, 1, h_p, w_p), -3.0, dtype=torch.float32)
    for gy0, gy1 in gt_bands:
        r0 = int(round(gy0 / H * h_p))
        r1 = int(round(gy1 / H * h_p))
        sal[:, :, r0:r1, 4 : w_p - 4] = 3.0

    boxes_1 = tp.segment_system_boxes(img, expected_sys_count=3.1, saliency_map=sal, pad_frac=0.12)
    boxes_2 = tp.segment_system_boxes(img, expected_sys_count=3.1, saliency_map=sal, pad_frac=0.12)
    assert boxes_1 == boxes_2
    _assert_valid_non_overlapping_boxes(boxes_1, 3, H)
    for (gy0, gy1), (py0, py1) in zip(gt_bands, boxes_1):
        assert py0 <= 0.5 * (gy0 + gy1) <= py1


def test_segment_system_boxes_sanity_fallbacks() -> None:
    """Returns full page untouched for K<=1, tiny images, or blank pages."""
    W, H = 600, 800
    blank = Image.new("RGB", (W, H), (255, 255, 255))
    assert tp.segment_system_boxes(blank, expected_sys_count=4) == [(0, H)]
    assert tp.segment_system_boxes(blank, expected_sys_count=1) == [(0, H)]
    assert tp.segment_system_boxes(blank, expected_sys_count=0) == [(0, H)]

    tiny = Image.new("RGB", (20, 20), (200, 200, 200))
    assert tp.segment_system_boxes(tiny, expected_sys_count=3) == [(0, 20)]

    non_blank = _make_synthetic_page(W, H, [(100, 300), (450, 650)])
    assert tp.segment_system_boxes(non_blank, expected_sys_count=1) == [(0, H)]


@pytest.mark.parametrize(
    ("rel_path", "expected_k"),
    [
        ("hw/clean/hw-mozart-k421.png", 3),
        ("hw/clean/hw-schubert-d810.png", 4),
        ("hw/clean/hw-debussy-la-plus-que-lente.png", 6),
    ],
)
def test_segment_system_boxes_real_suite31_hw_pngs(rel_path: str, expected_k: int) -> None:
    """Runs cleanly on actual suite31_hw archival HW PNGs with zero overlap/inversion."""
    img_path = SUITE31_DIR / rel_path
    if not img_path.exists():
        pytest.skip(f"Missing suite31_hw fixture: {img_path}")

    with Image.open(img_path) as raw_im:
        rgb = raw_im.convert("RGB")
    _, H = rgb.size

    boxes = tp.segment_system_boxes(rgb, expected_sys_count=expected_k, pad_frac=0.12)
    _assert_valid_non_overlapping_boxes(boxes, expected_k, H)
    # Every system box should have meaningful vertical height (not a 1-px sliver)
    for y0, y1 in boxes:
        assert (y1 - y0) >= max(16, int(H / (expected_k * 5))), (
            f"Suspiciously thin box {(y0, y1)} on {rel_path} (H={H}, K={expected_k})"
        )
    # Deterministic across repeated calls
    assert tp.segment_system_boxes(rgb, expected_sys_count=expected_k, pad_frac=0.12) == boxes


def test_stitch_system_token_streams_drops_specials_and_preserves_sys() -> None:
    """Strips <bos>/<eos>/<pad> and outer <sys> while preserving inter-system <sys> boundaries."""
    streams = [
        ["<bos>", "<sys>", "clef-G2", "quarter", "C4", "bar", "<eos>", "trailing_junk"],
        ["<pad>", "<bos>", "clef-G2", "half", "D4", "bar", "<sys>", "<eos>"],
        ["<bos>", "<eos>"],  # empty system stream should be skipped cleanly
        ["<sys>", "<sys>", "clef-G2", "whole", "E4", "bar", "<eos>"],
    ]
    stitched = tp.stitch_system_token_streams(streams)
    assert "<bos>" not in stitched
    assert "<eos>" not in stitched
    assert "<pad>" not in stitched
    assert "trailing_junk" not in stitched
    assert stitched == [
        "clef-G2", "quarter", "C4", "bar",
        "<sys>",
        "clef-G2", "half", "D4", "bar",
        "<sys>",
        "clef-G2", "whole", "E4", "bar",
    ]


def test_decode_twopass_crops_end_to_end_stub() -> None:
    """Verifies full-res cropping, per-system decode dispatch, MTP aggregation, and stitching."""
    W, H = 960, 1200
    gt_bands = [(80, 280), (480, 680), (880, 1080)]
    img = _make_synthetic_page(W, H, gt_bands)

    seen_sizes: List[Tuple[int, int]] = []
    call_idx = 0

    def _stub_decode_crop(crop_pil: Image.Image):
        nonlocal call_idx
        seen_sizes.append(crop_pil.size)
        call_idx += 1
        toks = ["<bos>", "<sys>", f"clef-G2", "quarter", f"C{call_idx + 2}", "bar", "<eos>"]
        mtp = {"draft_proposed": 10, "draft_accepted": 8}
        return toks, True, mtp

    res = tp.decode_twopass_crops(
        model=None,
        cfg=None,
        full_img_pil=img,
        expected_sys_count=3,
        pad_frac=0.12,
        decode_crop_fn=_stub_decode_crop,
    )

    assert len(res["boxes"]) == 3
    _assert_valid_non_overlapping_boxes(res["boxes"], 3, H)
    # Every crop must preserve full original width W and match box height
    assert len(seen_sizes) == 3
    for (cw, ch), (y0, y1) in zip(seen_sizes, res["boxes"]):
        assert cw == W
        assert ch == (y1 - y0)

    assert res["hit_eos"] is True
    assert res["pred_raw_toks"] == [
        "clef-G2", "quarter", "C3", "bar",
        "<sys>",
        "clef-G2", "quarter", "C4", "bar",
        "<sys>",
        "clef-G2", "quarter", "C5", "bar",
    ]
    assert res["mtp_stats"] is not None
    assert res["mtp_stats"]["draft_proposed"] == 30
    assert res["mtp_stats"]["draft_accepted"] == 24
    assert res["mtp_stats"]["acceptance_rate"] == pytest.approx(0.8)


def test_eval_uni_suite31_cli_two_pass_crop_flags() -> None:
    """CLI defaults to OFF (bit-identical) and accepts opt-in --two-pass-crop flags."""
    ap = eval_uni_suite31.build_arg_parser()
    args_default = ap.parse_args(["--ckpt", "dummy.pt"])
    assert args_default.two_pass_crop is False
    assert args_default.two_pass_crop_max_dim == 1280

    args_on = ap.parse_args(["--ckpt", "dummy.pt", "--two-pass-crop", "--two-pass-crop-max-dim", "1536"])
    assert args_on.two_pass_crop is True
    assert args_on.two_pass_crop_max_dim == 1536

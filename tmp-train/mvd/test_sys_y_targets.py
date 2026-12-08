#!/usr/bin/env python3
"""CPU unit tests for real visual staff-system y-centroid targets in `build_sys_y_targets()`."""
from __future__ import annotations

from pathlib import Path
import sys
import time
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

from train_uni_v2 import build_sys_y_targets  # noqa: E402
from uni_omr import EOS_ID, PAD_ID, SYS_ID  # noqa: E402


def _make_page_with_staves(
    height: int,
    width: int,
    y_centers_frac: list[float],
    *,
    staff_half_h_frac: float = 0.035,
    paper_val: float = 0.95,
    ink_val: float = 0.08,
    dark_border_frac: float = 0.0,
    border_val: float = 0.04,
) -> torch.Tensor:
    """Synthesize a (3, H, W) float32 sheet music page with 5-line staves + note blobs."""
    img = torch.full((3, height, width), paper_val, dtype=torch.float32)

    x_left = int(width * max(0.10, dark_border_frac + 0.04))
    x_right = int(width * min(0.90, 1.0 - dark_border_frac - 0.04))

    for yc in y_centers_frac:
        y0 = int((yc - staff_half_h_frac) * height)
        y1 = int((yc + staff_half_h_frac) * height)
        # 5 horizontal staff lines
        for line_i in range(5):
            ly = y0 + int(round(line_i * (y1 - y0) / 4.0))
            ly0 = max(0, ly - 1)
            ly1 = min(height, ly + 2)
            img[:, ly0:ly1, x_left:x_right] = ink_val
        # Noteheads / stems inside the staff band
        for nx in range(x_left + 12, x_right - 12, 24):
            img[:, max(0, y0):min(height, y1), nx : nx + 5] = ink_val

    if dark_border_frac > 0.0:
        bx = int(width * dark_border_frac)
        by = int(height * dark_border_frac)
        img[:, :by, :] = border_val
        img[:, height - by :, :] = border_val
        img[:, :, :bx] = border_val
        img[:, :, width - bx :] = border_val

    return img


def test_half_page_top_two_systems():
    """Half-page score (2 systems in top half y in [0.10, 0.45]) returns ~0.18 and ~0.38, NOT 0.25/0.75."""
    img = _make_page_with_staves(512, 384, [0.18, 0.38]).unsqueeze(0)
    tgt = torch.tensor([[10, 11, 12, SYS_ID, 20, 21, EOS_ID, PAD_ID]], dtype=torch.long)

    y = build_sys_y_targets(tgt, sys_token_id=SYS_ID, pad_token_id=PAD_ID, eos_token_id=EOS_ID, images=img)
    y_s0 = float(y[0, 0].item())
    y_s1 = float(y[0, 4].item())
    assert abs(y_s0 - 0.18) < 0.03, f"Expected sys 0 near 0.18, got {y_s0:.4f}"
    assert abs(y_s1 - 0.38) < 0.03, f"Expected sys 1 near 0.38, got {y_s1:.4f}"
    assert y[0, 7].item() == -1.0


def test_title_header_bottom_two_systems():
    """Title-header page (2 systems in bottom half y in [0.50, 0.90]) returns ~0.60 and ~0.80."""
    img = _make_page_with_staves(512, 384, [0.60, 0.80]).unsqueeze(0)
    tgt = torch.tensor([[10, 11, SYS_ID, 20, 21, EOS_ID]], dtype=torch.long)

    y = build_sys_y_targets(tgt, sys_token_id=SYS_ID, pad_token_id=PAD_ID, eos_token_id=EOS_ID, images=img)
    y_s0 = float(y[0, 0].item())
    y_s1 = float(y[0, 3].item())
    assert abs(y_s0 - 0.60) < 0.03, f"Expected sys 0 near 0.60, got {y_s0:.4f}"
    assert abs(y_s1 - 0.80) < 0.03, f"Expected sys 1 near 0.80, got {y_s1:.4f}"


def test_dark_phone_photo_border_does_not_fool_centroids():
    """Dark phone-photo desk borders on all 4 edges must NOT pull system centroids toward 0.0 or 1.0."""
    img = _make_page_with_staves(
        512, 384, [0.22, 0.44], dark_border_frac=0.06, border_val=0.03
    ).unsqueeze(0)
    tgt = torch.tensor([[10, 11, SYS_ID, 20, 21, EOS_ID]], dtype=torch.long)

    y = build_sys_y_targets(tgt, sys_token_id=SYS_ID, pad_token_id=PAD_ID, eos_token_id=EOS_ID, images=img)
    y_s0 = float(y[0, 0].item())
    y_s1 = float(y[0, 3].item())
    assert abs(y_s0 - 0.22) < 0.035, f"Dark border fooled sys 0 centroid: {y_s0:.4f} vs 0.22"
    assert abs(y_s1 - 0.44) < 0.035, f"Dark border fooled sys 1 centroid: {y_s1:.4f} vs 0.44"


def test_blank_and_degenerate_images_fallback_to_uniform():
    """Blank/flat/degenerate images cleanly fall back to uniform (sys_idx + 0.5) / n_systems."""
    img_white = torch.ones((1, 3, 256, 256), dtype=torch.float32)
    img_black = torch.zeros((1, 3, 256, 256), dtype=torch.float32)
    tgt = torch.tensor([[10, 11, SYS_ID, 20, 21, EOS_ID, PAD_ID]], dtype=torch.long)

    for img in (img_white, img_black):
        y = build_sys_y_targets(tgt, sys_token_id=SYS_ID, pad_token_id=PAD_ID, eos_token_id=EOS_ID, images=img)
        assert abs(float(y[0, 0].item()) - 0.25) < 1e-5
        assert abs(float(y[0, 3].item()) - 0.75) < 1e-5
        assert float(y[0, 6].item()) == -1.0

    # Negative-control empty sequence (<eos> only) remains strictly masked (-1.0)
    tgt_nc = torch.tensor([[EOS_ID, PAD_ID]], dtype=torch.long)
    y_nc = build_sys_y_targets(tgt_nc, sys_token_id=SYS_ID, pad_token_id=PAD_ID, eos_token_id=EOS_ID, images=img_white)
    assert torch.all(y_nc == -1.0)


def test_batched_mixed_system_counts_and_latency():
    """Batched mixed system counts (2-sys half-page + 3-sys bottom-weighted) stay accurate & fast."""
    im0 = _make_page_with_staves(512, 384, [0.18, 0.38])
    im1 = _make_page_with_staves(512, 384, [0.40, 0.62, 0.84])
    imgs = torch.stack([im0, im1], dim=0)
    tgt = torch.tensor(
        [
            [10, 11, SYS_ID, 20, 21, EOS_ID, PAD_ID, PAD_ID],
            [10, SYS_ID, 20, SYS_ID, 30, 31, EOS_ID, PAD_ID],
        ],
        dtype=torch.long,
    )

    # Warmup + timing check
    y = build_sys_y_targets(tgt, sys_token_id=SYS_ID, pad_token_id=PAD_ID, eos_token_id=EOS_ID, images=imgs)
    t0 = time.perf_counter()
    for _ in range(10):
        y = build_sys_y_targets(tgt, sys_token_id=SYS_ID, pad_token_id=PAD_ID, eos_token_id=EOS_ID, images=imgs)
    ms_per_batch = (time.perf_counter() - t0) * 100.0

    assert abs(float(y[0, 0].item()) - 0.18) < 0.03
    assert abs(float(y[0, 3].item()) - 0.38) < 0.03
    assert abs(float(y[1, 0].item()) - 0.40) < 0.03
    assert abs(float(y[1, 2].item()) - 0.62) < 0.03
    assert abs(float(y[1, 4].item()) - 0.84) < 0.03
    assert ms_per_batch < 20.0, f"Too slow on CPU: {ms_per_batch:.2f} ms/batch"


def test_min_gap_collapse_guard_falls_back_to_uniform():
    """Collapsed k-means centroids (min_gap < 0.30 / n_systems) must trigger valid_visual=False
    and cleanly fall back to uniform (sys_idx + 0.5) / n_systems, while single-system pages
    and well-separated pages in the same batch remain visual.
    """
    from train_uni_v2 import _estimate_visual_sys_y_centroids

    # 1. Collapsed page: ink only in a single narrow band around y=0.30, but target has 4 systems
    # -> k-means splits the single band into 4 centroids with min_gap << 0.30 / 4 = 0.075.
    im_collapsed = _make_page_with_staves(512, 384, [0.30], staff_half_h_frac=0.025)
    # 2. Well-separated 2-system half-page (gap ~0.20 >= 0.30 / 2 = 0.15) -> stays visual
    im_good = _make_page_with_staves(512, 384, [0.18, 0.38])
    # 3. Single-system page (n_systems == 1 <= 1.5) -> never rejected by min_gap
    im_single = _make_page_with_staves(512, 384, [0.28])

    imgs = torch.stack([im_collapsed, im_good, im_single], dim=0)
    n_sys = torch.tensor([4.0, 2.0, 1.0], dtype=torch.float32)
    _, valid_vis = _estimate_visual_sys_y_centroids(imgs, n_sys)
    assert valid_vis.tolist() == [False, True, True], f"Unexpected valid_visual: {valid_vis.tolist()}"

    tgt = torch.tensor(
        [
            [10, SYS_ID, 20, SYS_ID, 30, SYS_ID, 40, EOS_ID],  # 4 systems -> uniform fallback
            [10, 11, SYS_ID, 20, 21, EOS_ID, PAD_ID, PAD_ID],  # 2 systems -> visual [0.18, 0.38]
            [10, 11, 12, EOS_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID],  # 1 system -> visual [0.28]
        ],
        dtype=torch.long,
    )
    y = build_sys_y_targets(tgt, sys_token_id=SYS_ID, pad_token_id=PAD_ID, eos_token_id=EOS_ID, images=imgs)

    # Row 0: exact uniform fallback [0.125, 0.375, 0.625, 0.875]
    assert abs(float(y[0, 0].item()) - 0.125) < 1e-5
    assert abs(float(y[0, 2].item()) - 0.375) < 1e-5
    assert abs(float(y[0, 4].item()) - 0.625) < 1e-5
    assert abs(float(y[0, 6].item()) - 0.875) < 1e-5

    # Row 1: visual centroids preserved
    assert abs(float(y[1, 0].item()) - 0.18) < 0.03
    assert abs(float(y[1, 3].item()) - 0.38) < 0.03

    # Row 2: single-system visual centroid preserved
    assert abs(float(y[2, 0].item()) - 0.28) < 0.03

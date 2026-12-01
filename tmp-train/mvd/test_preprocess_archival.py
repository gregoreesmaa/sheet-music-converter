#!/usr/bin/env python3
"""CPU-only unit tests & Suite31+HW dry-run audit for preprocess_archival.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

_THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = _THIS_DIR.parent.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import preprocess_archival  # noqa: E402


def _make_clean_printed_page(w: int = 400, h: int = 500) -> Image.Image:
    """Synthetic clean B&W printed score page with 5-line staves."""
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    for sys_y in (80, 220, 360):
        for k in range(5):
            y = sys_y + k * 8
            arr[y : y + 2, 40 : w - 40, :] = 10
        # Noteheads
        for x in range(70, w - 70, 35):
            arr[sys_y + 6 : sys_y + 16, x : x + 10, :] = 10
    return Image.fromarray(arr, mode="RGB")


def _make_faint_sepia_page(w: int = 400, h: int = 500) -> Image.Image:
    """Synthetic faint warm-sepia manuscript with hairline stafflines & noteheads."""
    rng = np.random.default_rng(42)
    # Warm aged parchment (R=222, G=204, B=168 -> warmth ~ 54)
    arr = np.empty((h, w, 3), dtype=np.float32)
    arr[:, :, 0] = 222.0 + rng.normal(0.0, 2.5, size=(h, w))
    arr[:, :, 1] = 204.0 + rng.normal(0.0, 2.5, size=(h, w))
    arr[:, :, 2] = 168.0 + rng.normal(0.0, 2.5, size=(h, w))
    # Faint brown iron-gall ink (R=176, G=154, B=124 -> low luma delta ~ 48)
    for sys_y in (70, 190, 310, 410):
        for k in range(5):
            y = sys_y + k * 9
            arr[y : y + 2, 35 : w - 35, 0] = 176.0
            arr[y : y + 2, 35 : w - 35, 1] = 154.0
            arr[y : y + 2, 35 : w - 35, 2] = 124.0
        for x in range(55, w - 55, 22):
            arr[sys_y + 4 : sys_y + 18, x : x + 10, 0] = 168.0
            arr[sys_y + 4 : sys_y + 18, x : x + 10, 1] = 146.0
            arr[sys_y + 4 : sys_y + 18, x : x + 10, 2] = 114.0
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _make_bold_warm_page(w: int = 400, h: int = 500) -> Image.Image:
    """Synthetic warm parchment page with bold dark ink (high p50 - p5 > 120)."""
    arr = np.empty((h, w, 3), dtype=np.uint8)
    arr[:, :, 0] = 224
    arr[:, :, 1] = 208
    arr[:, :, 2] = 176
    for sys_y in (60, 160, 260, 360):
        for k in range(5):
            y = sys_y + k * 9
            arr[y : y + 3, 30 : w - 30, :] = 25
        for x in range(50, w - 50, 20):
            arr[sys_y + 2 : sys_y + 24, x : x + 12, :] = 20
    return Image.fromarray(arr, mode="RGB")


def test_archival_autocrop_clean_white_untouched() -> None:
    im = _make_clean_printed_page()
    out, meta = preprocess_archival.archival_autocrop(im)
    assert out is im
    assert meta["applied"] is False
    assert meta["trimmed_px"] == (0, 0, 0, 0)
    assert meta["orig_size"] == im.size
    assert meta["new_size"] == im.size


def test_archival_autocrop_dark_border_and_colorbar_preserves_notation() -> None:
    w, h = 500, 600
    arr = np.full((h, w, 3), 235, dtype=np.uint8)

    # Dark scanner margins on all 4 sides
    arr[:28, :, :] = 15          # top 28 px dark
    arr[-24:, :, :] = 18         # bottom 24 px dark
    arr[:, :22, :] = 12          # left 22 px dark
    arr[:, -20:, :] = 20         # right 20 px dark

    # Vivid color calibration bar right below top dark margin (rows 28..45)
    arr[28:46, 80:140, :] = [230, 25, 25]    # red patch
    arr[28:46, 140:200, :] = [25, 210, 35]   # green patch
    arr[28:46, 200:260, :] = [30, 50, 235]   # blue patch
    arr[28:46, 260:320, :] = [240, 220, 20]  # yellow patch

    # Notation starts at y=80 (34 px below color bar), x=60..440, ends at y=530
    ink_top, ink_bot = 80, 530
    ink_left, ink_right = 60, 440
    for sys_y in (ink_top, 230, 380, ink_bot - 34):
        for k in range(5):
            y = sys_y + k * 8
            arr[y : y + 2, ink_left:ink_right, :] = 20

    im = Image.fromarray(arr, mode="RGB")
    out, meta = preprocess_archival.archival_autocrop(im, max_trim_frac=0.14)
    l, t, r, b = meta["trimmed_px"]

    assert meta["applied"] is True
    # Top must strip both dark border (28) and color bar (46), while keeping >=12px before ink_top=80
    assert 44 <= t <= ink_top - 12
    assert 20 <= b <= (h - ink_bot) - 12
    assert 18 <= l <= ink_left - 12
    assert 16 <= r <= (w - ink_right) - 12
    assert out.size == (w - l - r, h - t - b)

    # Verify all notation ink pixels survive inside the cropped region
    orig_ink = int(np.sum(arr[ink_top : ink_bot + 1, ink_left:ink_right, 0] == 20))
    crop_arr = np.asarray(out)
    crop_ink = int(np.sum(crop_arr[:, :, 0] == 20))
    assert crop_ink == orig_ink


def test_archival_autocrop_respects_12px_safety_margin_when_ink_near_border() -> None:
    w, h = 400, 500
    arr = np.full((h, w, 3), 240, dtype=np.uint8)
    # Dark top border 0..39, ink immediately at y=44 (only 4px below border!)
    arr[:40, :, :] = 10
    ink_y = 44
    for k in range(5):
        y = ink_y + k * 8
        arr[y : y + 2, 40 : w - 40, :] = 15

    im = Image.fromarray(arr, mode="RGB")
    out, meta = preprocess_archival.archival_autocrop(im, max_trim_frac=0.14)
    l, t, r, b = meta["trimmed_px"]
    assert meta["applied"] is True
    assert t <= ink_y - 12
    assert out.size == (w - l - r, h - t - b)


def test_archival_autocrop_max_trim_frac_and_determinism() -> None:
    w, h = 400, 400
    arr = np.full((h, w, 3), 240, dtype=np.uint8)
    # Huge 100px (25%) dark border on top
    arr[:100, :, :] = 5
    arr[180:182, 40:360, :] = 10
    im = Image.fromarray(arr, mode="RGB")

    out1, meta1 = preprocess_archival.archival_autocrop(im, max_trim_frac=0.14)
    out2, meta2 = preprocess_archival.archival_autocrop(im, max_trim_frac=0.14)
    assert meta1["applied"] is True
    assert meta1["trimmed_px"][1] <= int(round(h * 0.14))
    assert meta1["trimmed_px"] == meta2["trimmed_px"]
    assert np.array_equal(np.asarray(out1), np.asarray(out2))


def test_sepia_contrast_boost_skips_printed_bw_and_bold_dark_ink() -> None:
    # 1. Clean B&W printed page -> untouched
    printed = _make_clean_printed_page()
    out_p, meta_p = preprocess_archival.sepia_contrast_boost(printed)
    assert out_p is printed
    assert meta_p["applied"] is False
    assert meta_p["warmth"] == 0.0

    # 2. Bold dark-ink warm page -> untouched (contrast >= 95)
    bold_warm = _make_bold_warm_page()
    out_b, meta_b = preprocess_archival.sepia_contrast_boost(bold_warm)
    assert out_b is bold_warm
    assert meta_b["applied"] is False
    assert meta_b["contrast_before"] >= 95.0
    assert meta_b["warmth"] >= 8.0

    # 3. Faint neutral grayscale page -> untouched (warmth < 8)
    gray_arr = np.full((300, 300, 3), 205, dtype=np.uint8)
    gray_arr[100:130, 50:250, :] = 160
    faint_gray = Image.fromarray(gray_arr, mode="RGB")
    out_g, meta_g = preprocess_archival.sepia_contrast_boost(faint_gray)
    assert out_g is faint_gray
    assert meta_g["applied"] is False
    assert meta_g["warmth"] < 8.0


def test_sepia_contrast_boost_activates_on_faint_sepia_and_boosts_contrast() -> None:
    sepia = _make_faint_sepia_page()
    out1, meta1 = preprocess_archival.sepia_contrast_boost(sepia)
    out2, meta2 = preprocess_archival.sepia_contrast_boost(sepia)

    assert meta1["applied"] is True
    assert out1.mode == "RGB"
    assert out1.size == sepia.size
    assert meta1["contrast_before"] < 95.0
    assert meta1["warmth"] >= 8.0
    assert meta1["contrast_after"] > meta1["contrast_before"] + 15.0
    assert meta1["contrast_after"] == meta2["contrast_after"]
    assert np.array_equal(np.asarray(out1), np.asarray(out2))


def test_eval_uni_suite31_cli_flags_default_off() -> None:
    import eval_uni_suite31

    ap = eval_uni_suite31.build_arg_parser()
    args_default = ap.parse_args(["--ckpt", "dummy.pt"])
    assert args_default.archival_autocrop is False
    assert args_default.sepia_contrast_boost is False

    args_on = ap.parse_args(
        ["--ckpt", "dummy.pt", "--archival-autocrop", "--sepia-contrast-boost"]
    )
    assert args_on.archival_autocrop is True
    assert args_on.sepia_contrast_boost is True


def test_suite31_hw_dry_run_audit() -> None:
    manifest_path = (
        REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
    )
    if not manifest_path.is_file():
        pytest.skip(f"Manifest not present: {manifest_path}")

    base = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pieces = manifest["pieces"]
    assert len(pieces) == 45

    pr_clean_sepia = []
    pr_photo_sepia = []
    pr_clean_crop = []
    hw_clean_crop = {}
    hw_clean_sepia = {}

    for p in pieces:
        slug = p["slug"]
        is_hw = slug.startswith("hw-")
        for split in ("clean", "photo"):
            img_path = base / p[split]["file"]
            with Image.open(img_path) as raw_im:
                rgb = raw_im.convert("RGB")
            cropped, ac_meta = preprocess_archival.archival_autocrop(rgb)
            _, sc_meta = preprocess_archival.sepia_contrast_boost(cropped)

            if not is_hw:
                if split == "clean":
                    if ac_meta["applied"]:
                        pr_clean_crop.append((slug, ac_meta["trimmed_px"]))
                    if sc_meta["applied"]:
                        pr_clean_sepia.append(slug)
                else:
                    if sc_meta["applied"]:
                        pr_photo_sepia.append(slug)
            elif split == "clean":
                if ac_meta["applied"]:
                    hw_clean_crop[slug] = ac_meta["trimmed_px"]
                if sc_meta["applied"]:
                    hw_clean_sepia[slug] = (
                        sc_meta["contrast_before"],
                        sc_meta["contrast_after"],
                        sc_meta["warmth"],
                    )

    # Strict zero-regression gates on printed pages
    assert len(pr_clean_sepia) == 0, f"Printed clean triggered sepia: {pr_clean_sepia}"
    assert len(pr_photo_sepia) == 0, f"Printed photo triggered sepia: {pr_photo_sepia}"
    assert len(pr_clean_crop) == 0, f"Printed clean triggered autocrop: {pr_clean_crop}"

    # Bold dark-ink HW clean pages must NOT trigger sepia boost
    assert "hw-beethoven-das-blumchen-wunderhold-d-b" not in hw_clean_sepia
    assert "hw-schubert-d810" not in hw_clean_sepia

    # Faint sepia manuscripts MUST trigger sepia boost with improved contrast
    for target in (
        "hw-hensel-im-herbste-d-b",
        "hw-hensel-morgengruss-d-b",
        "hw-beethoven-op135",
    ):
        assert target in hw_clean_sepia, f"Expected {target} to trigger sepia boost"
        c_bef, c_aft, _ = hw_clean_sepia[target]
        assert c_aft > c_bef, f"Expected contrast gain on {target}: {c_bef} -> {c_aft}"

    # Dark-bordered archival SQs MUST trigger autocrop
    for target in (
        "hw-schubert-d810",
        "hw-mozart-k421",
        "hw-mozart-k464",
        "hw-mozart-k387",
        "hw-beethoven-op135",
    ):
        assert target in hw_clean_crop, f"Expected {target} to trigger archival_autocrop"

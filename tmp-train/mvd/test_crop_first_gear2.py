"""Focused CPU-only unit tests for Crop-First Mode-A/Mode-B Gear-2 co-training & colab_h100_highres."""

from __future__ import annotations

import os
from pathlib import Path
import random
import subprocess
import sys
from typing import List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from PIL import Image
import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full
import iter_recipe
import staff_space_norm
import train_uni_v2
import uni_omr


def _make_synthetic_score_page(
    *,
    width: int = 2400,
    height: int = 3200,
    staff_centers: List[float],
    sp_px: float = 15.0,
) -> np.ndarray:
    """Render a crisp synthetic RGB score page with 5-line staves, barlines, and noteheads."""
    arr = np.full((height, width, 3), 255, dtype=np.uint8)
    x0 = int(round(0.06 * width))
    x1 = int(round(0.94 * width))
    # Draw 5 horizontal lines per staff + barlines + dark noteheads so staff-space estimator fires cleanly
    for yc in staff_centers:
        for line_k in (-2, -1, 0, 1, 2):
            y = int(round(yc + line_k * sp_px))
            if 1 <= y < height - 1:
                arr[y : y + 2, x0:x1] = 20
        y_top = max(0, int(round(yc - 2.0 * sp_px)))
        y_bot = min(height, int(round(yc + 2.0 * sp_px)) + 2)
        for bx in (x0, (x0 + x1) // 2, x1 - 3):
            arr[y_top:y_bot, bx : bx + 3] = 20
        for nx in range(x0 + 90, x1 - 90, 180):
            ny = int(round(yc))
            arr[max(0, ny - 6) : min(height, ny + 6), nx - 8 : nx + 8] = 15
    return arr


def _build_24staff_single_sys_bekern() -> str:
    """Build a valid 1-system, 24-staff <schema:full> bekern stream with Piano brace + lyrics."""
    parts: List[str] = ["<schema:full>"]
    # Staves 0..1: Piano brace (tests bisected-brace <part> & time-* injection if sliced at staff 1)
    parts.extend(["<group>", "brace", "<part>", "<part_name>", "Piano", "</text_span>"])
    parts.extend(["<staff-def>", "lines-5", "clef-G-2", "key+0", "time-4-4"])
    parts.extend(["<staff-def>", "lines-5", "clef-F-4", "key+0"])
    for idx in range(2, 24):
        parts.extend(["<part>", "<staff-def>", "lines-5", "clef-G-2", "key+0", "time-4-4"])
    # 2 measures across all 24 staves
    for _m in range(2):
        for s_i in range(24):
            if s_i > 0:
                parts.append("<staff>")
            parts.extend(["whole", "C" if (s_i % 2 == 0) else "E", "4"])
        parts.append("bar")
    # Layer-3 lyric anchors on staves 0, 8, 16 (first measure notes 0, 8, 16)
    parts.extend(["<sys_lyr>", "v=1", "Top", "@0", "Mid", "@8", "Low", "@16", "</text_span>"])
    return " ".join(parts)


def _decode_music_tokens(seq_tensor) -> List[str]:
    return [
        bekern_full.FULL_ID_TO_TOKEN[int(t)]
        for t in seq_tensor.tolist()
        if int(t) not in (bekern_full.PAD_ID, bekern_full.BOS_ID, bekern_full.EOS_ID)
    ]


def test_crop_first_mode_a_24staff_2400x3200_preserves_highres_and_slices_6_to_10_staves(
    tmp_path: Path,
) -> None:
    W, H = 2400, 3200
    sp_px = 15.0
    centers = [180.0 + i * 122.0 for i in range(24)]
    arr = _make_synthetic_score_page(width=W, height=H, staff_centers=centers, sp_px=sp_px)
    img_path = tmp_path / "orch_24st_1sys.png"
    Image.fromarray(arr, mode="RGB").save(img_path)

    bek_path = tmp_path / "orch_24st_1sys.bekern"
    bek_path.write_text(_build_24staff_single_sys_bekern(), encoding="utf-8")

    pair = {
        "image": str(img_path),
        "bekerns": [str(bek_path)],
        "domain": "orchestral_8plus",
        "bekern_version": "full",
        "layer_mask": 15,
    }

    ds = uni_omr.UniFullPageDataset(
        [pair],
        fullpage_max_dim=1280,
        max_seq_len=4096,
        bekern_full=True,
        gear2_cotrain_prob=1.0,
    )
    random.seed(1234)
    sample = ds[0]

    assert sample["scale_id"] == 1
    y0, y1 = sample["y_range_norm"]
    assert 0.0 <= y0 < y1 <= 1.0
    assert (y1 - y0) < 0.75

    _, crop_h, crop_w = sample["image"].shape
    # Crop-first preserves native width > fullpage_max_dim (1280) while obeying area budget
    assert crop_w > 1280
    assert crop_w * crop_h <= 1280 * 1280
    assert crop_h % 16 == 0 and crop_w % 16 == 0

    crop_u8 = (sample["image"].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    est_sp, est_conf = staff_space_norm.estimate_staff_space_px(crop_u8, min_notation_ink=0.0)
    assert est_conf >= 0.25
    assert est_sp >= 12.0

    toks = _decode_music_tokens(sample["seq"])
    assert "<sys>" not in toks
    n_staves_sliced = toks.count("<staff-def>")
    assert 6 <= n_staves_sliced <= 10
    assert "time-4-4" in toks
    # First measure segment count must match sliced staff-def count
    first_bar_idx = toks.index("bar")
    assert toks[:first_bar_idx].count("<staff>") + 1 == n_staves_sliced


def test_crop_first_mode_b_highres_4sys_preserves_native_width_in_area_budget(
    tmp_path: Path,
) -> None:
    W, H = 2400, 3200
    sp_px = 15.0
    centers = [
        220.0, 360.0,
        960.0, 1100.0,
        1720.0, 1860.0,
        2480.0, 2620.0,
    ]
    arr = _make_synthetic_score_page(width=W, height=H, staff_centers=centers, sp_px=sp_px)
    img_path = tmp_path / "piano_4sys.png"
    Image.fromarray(arr, mode="RGB").save(img_path)

    bek_paths: List[str] = []
    for i in range(4):
        bp = tmp_path / f"s{i}.bekern"
        prefix = "<schema:full> " if i == 0 else ""
        bp.write_text(
            f"{prefix}<part> <staff-def> lines-5 clef-G-2 key+0 time-4-4 "
            "<staff-def> lines-5 clef-F-4 key+0 whole C 5 <staff> whole C 3 bar",
            encoding="utf-8",
        )
        bek_paths.append(str(bp))

    pair = {
        "image": str(img_path),
        "bekerns": bek_paths,
        "domain": "printed",
        "bekern_version": "full",
        "layer_mask": 15,
        "sys_y_norms": [290.0 / H, 1030.0 / H, 1790.0 / H, 2550.0 / H],
    }

    ds = uni_omr.UniFullPageDataset(
        [pair],
        fullpage_max_dim=1280,
        max_seq_len=4096,
        bekern_full=True,
        gear2_cotrain_prob=1.0,
    )
    random.seed(7)
    sample = ds[0]

    assert sample["scale_id"] == 1
    y0, y1 = sample["y_range_norm"]
    assert 0.0 <= y0 < y1 <= 1.0
    _, crop_h, crop_w = sample["image"].shape
    assert crop_w > 1280
    assert crop_w * crop_h <= 1280 * 1280
    toks = _decode_music_tokens(sample["seq"])
    n_sys_cropped = toks.count("<sys>") + 1
    assert 1 <= n_sys_cropped <= 2


def test_crop_first_safe_fallback_for_small_staff_count_or_incompatible_gt(
    tmp_path: Path,
) -> None:
    W, H = 1600, 2200
    centers = [300.0 + i * 140.0 for i in range(4)]
    arr = _make_synthetic_score_page(width=W, height=H, staff_centers=centers, sp_px=15.0)
    img_path = tmp_path / "quartet_1sys_4st.png"
    Image.fromarray(arr, mode="RGB").save(img_path)

    # Case 1: 1 system, only 4 staves (< 8) -> safe fallback to normal fullpage
    bp_small = tmp_path / "q4.bekern"
    bp_small.write_text(
        "<schema:full> "
        + " ".join(["<part> <staff-def> lines-5 clef-G-2 key+0 time-4-4"] * 4)
        + " "
        + " <staff> ".join(["whole C 4"] * 4)
        + " bar",
        encoding="utf-8",
    )

    # Case 2: 1 system, 10 staves in header, but mismatched measure <staff> count -> safe fallback
    bp_incompat = tmp_path / "incompat.bekern"
    bp_incompat.write_text(
        "<schema:full> "
        + " ".join(["<part> <staff-def> lines-5 clef-G-2 key+0 time-4-4"] * 10)
        + " whole C 4 <staff> whole C 4 <staff> whole C 4 bar",
        encoding="utf-8",
    )

    for bp in (bp_small, bp_incompat):
        ds = uni_omr.UniFullPageDataset(
            [{"image": str(img_path), "bekerns": [str(bp)], "domain": "printed", "bekern_version": "full", "layer_mask": 15}],
            fullpage_max_dim=1280,
            max_seq_len=2048,
            bekern_full=True,
            gear2_cotrain_prob=1.0,
        )
        sample = ds[0]
        assert sample["scale_id"] == 0
        assert sample["y_range_norm"] == [0.0, 1.0]
        assert max(int(sample["image"].shape[1]), int(sample["image"].shape[2])) <= 1280


def test_colab_h100_highres_profile_and_cli_print_cmd() -> None:
    prof = iter_recipe.PLATFORMS["colab_h100_highres"]
    assert prof.fullpage_max_dim == 2048
    assert prof.max_mem_tokens == 8192
    assert prof.max_seq_len == 8192
    assert prof.batch_size == 2
    assert prof.grad_accum == 8
    assert prof.grad_checkpoint is True
    assert prof.gear2_cotrain_prob == pytest.approx(0.25)

    proc = subprocess.run(
        [
            sys.executable,
            str(_THIS_DIR / "iter_recipe.py"),
            "--platform",
            "colab_h100_highres",
            "--print-cmd",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cmd_str = proc.stdout.strip()
    assert "--fullpage-max-dim 2048" in cmd_str
    assert "--max-mem-tokens 8192" in cmd_str
    assert "--max-seq-len 8192" in cmd_str
    assert "--batch-size 2" in cmd_str
    assert "--grad-accum 8" in cmd_str
    assert "--grad-checkpoint" in cmd_str
    assert "--gear2-cotrain-prob 0.25" in cmd_str

    # Also verify CLI builds cleanly for iter38 and parses with train_uni_v2.build_arg_parser
    argv = cmd_str.split()[3:]
    parsed_default = train_uni_v2.build_arg_parser().parse_args(argv)
    assert parsed_default.fullpage_max_dim == 2048
    assert parsed_default.max_mem_tokens == 8192
    assert parsed_default.max_seq_len == 8192
    assert parsed_default.batch_size == 2
    assert parsed_default.grad_accum == 8
    assert parsed_default.grad_checkpoint is True
    assert parsed_default.gear2_cotrain_prob == pytest.approx(0.25)

    cmd_38, _ = iter_recipe.build_train_cmd(
        recipe=iter_recipe.get_recipe("iter38"),
        stage="s2_full",
        platform="colab_h100_highres",
        python_exe=sys.executable,
        train_script=str(_THIS_DIR / "train_uni_v2.py"),
        out_dir="OUT_HIGHRES",
    )
    parsed_38 = train_uni_v2.build_arg_parser().parse_args(cmd_38[3:])
    assert parsed_38.fullpage_max_dim == 2048
    assert parsed_38.max_mem_tokens == 8192
    assert parsed_38.max_seq_len == 8192
    assert parsed_38.batch_size == 2
    assert parsed_38.grad_accum == 8
    assert parsed_38.grad_checkpoint is True
    assert parsed_38.gear2_cotrain_prob == pytest.approx(0.25)

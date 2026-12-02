"""CPU-only unit tests for online real-HW phone-photo & blank-staff neg_control augmentation parity."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
import pytest
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import uni_omr  # noqa: E402


def _make_staff_page(width: int = 256, height: int = 320, parchment: bool = False) -> Image.Image:
    """Create a synthetic archival or blank-staff page with crisp horizontal staff lines."""
    bg = (232, 218, 192) if parchment else (248, 246, 242)
    ink = (92, 74, 58) if parchment else (30, 30, 30)
    arr = np.full((height, width, 3), bg, dtype=np.uint8)
    for sys_y in (60, 140, 220):
        for line_i in range(5):
            y = sys_y + line_i * 6
            arr[y : y + 2, 24 : width - 24] = ink
    return Image.fromarray(arr, mode="RGB")


def _write_dummy_bekern(path: Path) -> Path:
    path.write_text(
        "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar\n",
        encoding="utf-8",
    )
    return path


def test_real_hw_phone_photo_augment_determinism_types_and_staff_preservation():
    pil_img = _make_staff_page(256, 320, parchment=True)
    arr_img = np.asarray(pil_img, dtype=np.uint8)

    out_pil_1 = uni_omr.apply_real_hw_phone_photo_augment(pil_img, rng=random.Random(1234))
    out_pil_2 = uni_omr.apply_real_hw_phone_photo_augment(pil_img, rng=random.Random(1234))
    assert isinstance(out_pil_1, Image.Image)
    assert out_pil_1.size == pil_img.size
    np.testing.assert_array_equal(np.asarray(out_pil_1), np.asarray(out_pil_2))

    out_arr = uni_omr.apply_real_hw_phone_photo_augment(arr_img, rng=random.Random(1234))
    assert isinstance(out_arr, np.ndarray)
    assert out_arr.dtype == np.uint8
    assert out_arr.shape == arr_img.shape
    np.testing.assert_array_equal(out_arr, np.asarray(out_pil_1))

    # Must actually transform pixels while preserving non-degenerate dynamic range
    diff = np.abs(out_arr.astype(np.int16) - arr_img.astype(np.int16)).mean()
    assert diff > 1.0, f"Expected noticeable phone-photo transform, got mean diff={diff:.3f}"
    assert float(out_arr.std()) > 5.0
    assert int(out_arr.max()) > 120 and int(out_arr.min()) < 160


def test_neg_control_photo_augment_determinism_and_shape():
    pil_img = _make_staff_page(256, 320, parchment=False)
    out_a = uni_omr.apply_neg_control_photo_augment(pil_img, rng=random.Random(2026))
    out_b = uni_omr.apply_neg_control_photo_augment(pil_img, rng=random.Random(2026))
    assert isinstance(out_a, Image.Image)
    assert out_a.size == pil_img.size
    np.testing.assert_array_equal(np.asarray(out_a), np.asarray(out_b))

    arr_a = np.asarray(out_a, dtype=np.uint8)
    arr_src = np.asarray(pil_img, dtype=np.uint8)
    assert np.abs(arr_a.astype(np.int16) - arr_src.astype(np.int16)).mean() > 1.0


@pytest.mark.parametrize("domain", ["real_hw_archival", "real_hw_stitched", "real_hw_pseudo"])
def test_clean_real_hw_domains_trigger_phone_photo_aug_and_valid_tensors(tmp_path: Path, domain: str):
    img_path = tmp_path / f"{domain}_page_001.png"
    _make_staff_page(256, 320, parchment=True).save(img_path)
    bek_path = _write_dummy_bekern(tmp_path / f"{domain}_s00.txt")

    # Even if global aug_prob=0.50, clean real-HW domains must get p >= 0.55 (default max(0.60, aug_prob))
    ds_f32 = uni_omr.UniFullPageDataset(
        [(img_path, [bek_path], domain)],
        fullpage_max_dim=256,
        augment=True,
        aug_prob=0.50,
        return_uint8=False,
    )
    ds_u8 = uni_omr.UniFullPageDataset(
        [(img_path, [bek_path], domain)],
        fullpage_max_dim=256,
        augment=True,
        aug_prob=0.50,
        return_uint8=True,
    )

    with mock.patch.object(
        uni_omr,
        "apply_real_hw_phone_photo_augment",
        wraps=uni_omr.apply_real_hw_phone_photo_augment,
    ) as m_hw, mock.patch.object(
        uni_omr,
        "apply_online_augment",
        wraps=uni_omr.apply_online_augment,
    ) as m_std:
        random.seed(42)
        n_trials = 40
        for _ in range(n_trials):
            item = ds_f32[0]
            img_t = item["image"]
            assert img_t.dtype == torch.float32
            assert img_t.ndim == 3 and img_t.shape[0] == 3
            assert float(img_t.min()) >= 0.0 and float(img_t.max()) <= 1.0
            assert torch.isfinite(img_t).all()
            assert item["domain"] == domain

        # Should trigger phone-photo aug at >= 55% rate and NEVER call legacy archival apply_online_augment
        assert m_hw.call_count >= int(0.45 * n_trials), f"Too few real-HW phone aug calls: {m_hw.call_count}/{n_trials}"
        assert m_std.call_count == 0

    item_u8 = ds_u8[0]
    assert item_u8["image"].dtype == torch.uint8
    assert item_u8["image"].ndim == 3 and item_u8["image"].shape[0] == 3


@pytest.mark.parametrize(
    "rel_path,domain",
    [
        ("debussy_p01_photo.jpg", "real_hw_archival"),
        ("hw_stitched_degraded.jpg", "real_hw_stitched"),
        ("photo_degrade_iter15/rism_p09.jpg", "real_hw_pseudo"),
        ("neg_blank_01_photo.jpg", "neg_control"),
    ],
)
def test_pre_degraded_paths_skip_double_degradation(tmp_path: Path, rel_path: str, domain: str):
    img_path = tmp_path / rel_path
    img_path.parent.mkdir(parents=True, exist_ok=True)
    _make_staff_page(256, 320, parchment=True).save(img_path)
    bek_paths = [] if domain == "neg_control" else [_write_dummy_bekern(tmp_path / "s00.txt")]

    assert uni_omr._is_pre_degraded_path(img_path) is True

    ds = uni_omr.UniFullPageDataset(
        [(img_path, bek_paths, domain)],
        fullpage_max_dim=256,
        augment=True,
        aug_prob=1.0,
        real_hw_photo_aug_prob=1.0,
        neg_control_aug_prob=1.0,
    )
    with mock.patch.object(uni_omr, "apply_real_hw_phone_photo_augment") as m_hw, mock.patch.object(
        uni_omr, "apply_neg_control_photo_augment"
    ) as m_nc, mock.patch.object(uni_omr, "apply_online_augment") as m_std:
        for _ in range(10):
            item = ds[0]
            assert item["image"].shape[0] == 3
        assert m_hw.call_count == 0
        assert m_nc.call_count == 0
        assert m_std.call_count == 0


@pytest.mark.parametrize("bekern_full", [False, True])
def test_neg_control_triggers_photo_aug_and_preserves_empty_bos_eos_target(tmp_path: Path, bekern_full: bool):
    img_path = tmp_path / "neg_blank_staff_01.png"
    _make_staff_page(256, 320, parchment=False).save(img_path)

    ds = uni_omr.UniFullPageDataset(
        [(img_path, [], "neg_control")],
        fullpage_max_dim=256,
        augment=True,
        aug_prob=0.75,
        bekern_full=bekern_full,
    )
    assert ds.neg_control_aug_prob == pytest.approx(0.50)

    with mock.patch.object(
        uni_omr,
        "apply_neg_control_photo_augment",
        wraps=uni_omr.apply_neg_control_photo_augment,
    ) as m_nc, mock.patch.object(
        uni_omr, "apply_online_augment", wraps=uni_omr.apply_online_augment
    ) as m_std:
        random.seed(7)
        n_trials = 40
        for _ in range(n_trials):
            item = ds[0]
            assert item["domain"] == "neg_control"
            assert item["seq"].tolist() == [uni_omr.BOS_ID, uni_omr.EOS_ID]
            if bekern_full:
                assert item["text_byte_in"].numel() == 0
                assert item["text_byte_tgt"].numel() == 0
            img_t = item["image"]
            assert img_t.dtype == torch.float32
            assert float(img_t.min()) >= 0.0 and float(img_t.max()) <= 1.0

        # p = 0.50 over 40 draws: expect ~20 calls (generous bounds [10, 32])
        assert 10 <= m_nc.call_count <= 32, f"Unexpected neg_control aug count: {m_nc.call_count}/{n_trials}"
        assert m_std.call_count == 0


def test_real_hw_phone_photo_augment_speed_budget():
    arr = np.asarray(_make_staff_page(768, 1024, parchment=True), dtype=np.uint8)
    _ = uni_omr.apply_real_hw_phone_photo_augment(arr, rng=random.Random(0))
    times_ms = []
    for i in range(10):
        t0 = time.perf_counter()
        _ = uni_omr.apply_real_hw_phone_photo_augment(arr, rng=random.Random(100 + i))
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med_ms = sorted(times_ms)[len(times_ms) // 2]
    assert med_ms < 60.0, f"apply_real_hw_phone_photo_augment median too slow: {med_ms:.2f} ms"

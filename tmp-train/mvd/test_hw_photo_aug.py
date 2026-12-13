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

    # Clean real-HW domains respect aug_prob directly (no hard 0.60 floor); explicit
    # real_hw_photo_aug_prob still overrides when provided.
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

        # With aug_prob=0.50 over 40 draws (expected ~20), trigger phone-photo aug and NEVER call legacy apply_online_augment
        assert 10 <= m_hw.call_count <= 32, f"Unexpected real-HW phone aug calls: {m_hw.call_count}/{n_trials}"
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


def _naive_lcs_f1(seq_a, seq_b) -> float:
    na, nb = len(seq_a), len(seq_b)
    if na == 0 or nb == 0:
        return 0.0
    prev = [0] * (nb + 1)
    for x in seq_a:
        cur = [0] * (nb + 1)
        for j, y in enumerate(seq_b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                a, b = prev[j], cur[j - 1]
                cur[j] = a if a >= b else b
        prev = cur
    return (2.0 * prev[nb]) / float(na + nb)


def test_lcs_f1_bitparallel_matches_naive_dp():
    import align_gold_via_bekern as agb

    rng = random.Random(20261202)
    # Edge cases: empty, single, identical, disjoint
    edge_pairs = [
        ([], []),
        ([], [1, 2, 3]),
        ([5], [5]),
        ([1, 2, 3], [4, 5, 6]),
        ([-2, 0, 2, 4, -1], [-2, 0, 2, 4, -1]),
    ]
    for a, b in edge_pairs:
        assert agb.lcs_f1(a, b) == _naive_lcs_f1(a, b)

    # 50 random pairs (including negative pitch intervals and lengths up to 180)
    for i in range(50):
        na = rng.randint(1, 180)
        nb = rng.randint(1, 180)
        vocab_hi = rng.choice((4, 12, 24))
        seq_a = [rng.randint(-vocab_hi, vocab_hi) for _ in range(na)]
        seq_b = [rng.randint(-vocab_hi, vocab_hi) for _ in range(nb)]
        got = agb.lcs_f1(seq_a, seq_b)
        ref = _naive_lcs_f1(seq_a, seq_b)
        assert abs(got - ref) == 0.0, f"Mismatch on pair {i}: got={got} ref={ref}"


def _reference_tilt_shift_defocus(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = arr.shape[:2]
    sigma = rng.uniform(1.2, 2.6)
    blurred = uni_omr._fast_gaussian_blur(arr, sigma)
    assert isinstance(blurred, np.ndarray)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    mode = rng.choice(("top", "bottom", "band"))
    ramp = max(0.08, rng.uniform(0.10, 0.22))
    if mode == "top":
        cut = rng.uniform(0.22, 0.46)
        alpha = np.clip((cut + ramp * 0.5 - ys) / ramp, 0.0, 1.0)
    elif mode == "bottom":
        cut = rng.uniform(0.54, 0.78)
        alpha = np.clip((ys - (cut - ramp * 0.5)) / ramp, 0.0, 1.0)
    else:
        center = rng.uniform(0.28, 0.72)
        half_band = rng.uniform(0.15, 0.28)
        dist = np.abs(ys - center)
        alpha = np.clip((dist - half_band) / ramp, 0.0, 1.0)
    a_u16 = np.clip(np.round(alpha * 256.0), 0.0, 256.0).astype(np.uint16).reshape(h, 1, 1)
    if arr.ndim == 2:
        a_u16 = a_u16.reshape(h, 1)
    return ((arr.astype(np.uint16) * (256 - a_u16) + blurred.astype(np.uint16) * a_u16 + 128) >> 8).astype(np.uint8)


def test_tilt_shift_defocus_roi_bitexact_matches_reference():
    arr_rgb = np.asarray(_make_staff_page(192, 256, parchment=True), dtype=np.uint8)
    arr_gray = arr_rgb[:, :, 0].copy()

    for seed in range(24):
        rng_fast = random.Random(seed)
        rng_ref = random.Random(seed)
        out_fast = uni_omr._apply_tilt_shift_defocus(arr_rgb, rng_fast)
        out_ref = _reference_tilt_shift_defocus(arr_rgb, rng_ref)
        max_diff = int(np.max(np.abs(out_fast.astype(np.int16) - out_ref.astype(np.int16))))
        assert max_diff == 0, f"RGB tilt-shift ROI mismatch on seed={seed}: max_abs_diff={max_diff}"
        assert rng_fast.random() == rng_ref.random(), f"RNG state diverged on seed={seed}"

    # Verify 2D grayscale array bit-exactness as well
    for seed in range(6):
        rng_fast = random.Random(100 + seed)
        rng_ref = random.Random(100 + seed)
        out_fast = uni_omr._apply_tilt_shift_defocus(arr_gray, rng_fast)
        out_ref = _reference_tilt_shift_defocus(arr_gray, rng_ref)
        assert int(np.max(np.abs(out_fast.astype(np.int16) - out_ref.astype(np.int16)))) == 0


def test_collate_uni_batch_single_fast_path():
    # Exact multiple-of-16 dimensions -> B==1 fast path avoids full+copy
    img_u8 = torch.randint(0, 255, (3, 64, 80), dtype=torch.uint8)
    seq = torch.tensor([uni_omr.BOS_ID, uni_omr.EOS_ID], dtype=torch.long)
    batch_u8 = uni_omr.collate_uni_batch([{"image": img_u8, "seq": seq, "sample_id": "s0"}])
    assert batch_u8["images"].shape == (1, 3, 64, 80)
    assert batch_u8["images"].dtype == torch.uint8
    assert batch_u8["images"].data_ptr() == img_u8.data_ptr()
    assert torch.equal(batch_u8["images"][0], img_u8)

    img_f32 = torch.rand((3, 64, 80), dtype=torch.float32)
    batch_f32 = uni_omr.collate_uni_batch([{"image": img_f32, "seq": seq, "sample_id": "s1"}])
    assert batch_f32["images"].shape == (1, 3, 64, 80)
    assert batch_f32["images"].dtype == torch.float32
    assert batch_f32["images"].data_ptr() == img_f32.data_ptr()

    # fixed_hw_buckets=True snaps upward -> pads with white (255) instead of fast path
    img_small = torch.zeros((3, 64, 80), dtype=torch.uint8)
    batch_pad = uni_omr.collate_uni_batch(
        [{"image": img_small, "seq": seq, "sample_id": "s2"}],
        fixed_hw_buckets=True,
    )
    assert batch_pad["images"].shape[2] >= 64 and batch_pad["images"].shape[3] > 80
    assert batch_pad["images"].data_ptr() != img_small.data_ptr()
    assert int(batch_pad["images"][0, :, :, 80:].min()) == 255


def test_archival_border_and_colorbar_fast_path():
    pil_img = _make_staff_page(256, 320, parchment=True)
    for seed in range(9):
        out = uni_omr._apply_archival_border_and_colorbar(pil_img, random.Random(seed), (18, 16, 15))
        assert isinstance(out, Image.Image)
        assert out.mode == "RGB"
        assert out.size == pil_img.size
        # Outer border corner should be dark fill
        assert max(out.getpixel((0, 0))) < 40


def test_offline_photo_compensation_and_no_060_floor(tmp_path: Path):
    clean_pr = tmp_path / "printed_clean.png"
    photo_pr = tmp_path / "printed_01_photo.jpg"
    clean_hw = tmp_path / "real_hw_gold_01.png"
    _make_staff_page(128, 160, parchment=False).save(clean_pr)
    _make_staff_page(128, 160, parchment=False).save(photo_pr)
    _make_staff_page(128, 160, parchment=True).save(clean_hw)
    bek = _write_dummy_bekern(tmp_path / "s00.txt")

    # 64 offline *_photo.jpg + 36 clean printed (offline_photo_frac=0.64) + 10 clean real_hw_gold (0.0)
    pairs = (
        [(photo_pr, [bek], "printed")] * 64
        + [(clean_pr, [bek], "printed")] * 36
        + [(clean_hw, [bek], "real_hw_gold")] * 10
    )
    ds = uni_omr.UniFullPageDataset(
        pairs,
        fullpage_max_dim=128,
        augment=True,
        aug_prob=0.65,
        auto_photo_balance=True,
    )
    assert ds.domain_offline_photo_frac["printed"] == pytest.approx(0.64)
    assert ds.domain_offline_photo_frac["real_hw_gold"] == pytest.approx(0.0)

    # Curriculum state with offline_photo_frac=0.638 hits exact 65/35 parity
    st = uni_omr.compute_aug_curriculum_state(0.85, base_aug_prob=0.75, offline_photo_frac=0.638)
    assert st["aug_prob"] == pytest.approx((0.65 - 0.638) / 0.362, abs=1e-6)
    assert st["clean_frac"] == pytest.approx(0.35, abs=1e-6)

    # Low aug_prob=0.10 on clean real_hw_archival respects 0.10 (no 0.60 floor)
    ds_low = uni_omr.UniFullPageDataset(
        [(clean_hw, [bek], "real_hw_archival")],
        fullpage_max_dim=128,
        augment=True,
        aug_prob=0.10,
        real_hw_photo_aug_prob=None,
    )
    with mock.patch.object(uni_omr, "apply_real_hw_phone_photo_augment", side_effect=lambda x, **kw: x) as m_hw:
        random.seed(123)
        for _ in range(200):
            _ = ds_low[0]
        assert m_hw.call_count < 40, f"Expected ~20/200 calls at aug_prob=0.10, got {m_hw.call_count}"

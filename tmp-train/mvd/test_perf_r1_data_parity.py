"""CPU parity and regression tests for Round-1 `uni_omr.py` data/pipeline speed optimizations."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import uni_omr  # noqa: E402


# ---------------------------------------------------------------------------
# 1. High-Res Image Decode & Downscale (L-mode bit-exact + iterative 2x)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src_hw,dst_wh",
    [
        ((256, 200), (200, 256)),  # 1x identity
        ((300, 240), (208, 256)),  # >=0.75x INTER_LINEAR
        ((400, 300), (208, 272)),  # <0.75x INTER_AREA
        ((1024, 768), (384, 512)),  # exact 2x INTER_AREA
        ((2400, 1800), (768, 1024)),  # >2x iterative 2x INTER_AREA + finish
    ],
)
def test_load_and_resize_l_mode_bit_exact(src_hw, dst_wh, tmp_path: Path):
    """Grayscale ('L') decode+resize-1ch+GRAY2RGB must be bit-exact vs RGB-first."""
    if uni_omr._cv2 is None:
        pytest.skip("cv2 not available")
    rng = np.random.default_rng(1234)
    h, w = src_hw
    gray = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    pil_l = Image.fromarray(gray, mode="L")
    pil_rgb = pil_l.convert("RGB")
    tw, th = dst_wh

    out_l = uni_omr._load_and_resize_rgb_array(tmp_path / "l.png", tw, th, pil_l)
    out_rgb = uni_omr._load_and_resize_rgb_array(tmp_path / "rgb.png", tw, th, pil_rgb)

    assert out_l.shape == (th, tw, 3)
    assert out_l.dtype == np.uint8
    assert out_l.flags.writeable
    assert np.array_equal(out_l, out_rgb)


def test_load_and_resize_highres_iterative_2x_preserves_staff_lines(tmp_path: Path):
    """High-res >=2x downscale uses iterative 2x INTER_AREA without losing thin dark staff lines."""
    if uni_omr._cv2 is None:
        pytest.skip("cv2 not available")
    # 2480x3508 page with 2px dark staff lines
    arr = np.full((3508, 2480, 3), 255, dtype=np.uint8)
    for y in range(400, 500, 20):
        arr[y : y + 2, 200:2280] = 0
    pil_img = Image.fromarray(arr, mode="RGB")
    out = uni_omr._load_and_resize_rgb_array(tmp_path / "hi.png", 1024, 1440, pil_img)
    assert out.shape == (1440, 1024, 3)
    assert out.dtype == np.uint8
    # Staff lines must remain visible (clearly darker than white paper)
    assert int(out.min()) < 200


# ---------------------------------------------------------------------------
# 2. Parallel RismStylePool.__init__ & build_aspect_len_buckets
# ---------------------------------------------------------------------------


def test_rism_style_pool_parallel_deterministic(tmp_path: Path):
    """Parallel RismStylePool.__init__ preserves exact sorted paths order & caches."""
    rng = np.random.default_rng(7)
    for i in range(6):
        arr = rng.integers(30, 230, size=(128, 128, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(tmp_path / f"ref_{i:02d}.png")

    p1 = uni_omr.RismStylePool(tmp_path, ref_size=64, max_cached=6, seed=42)
    p2 = uni_omr.RismStylePool(tmp_path, ref_size=64, max_cached=6, seed=42)
    assert len(p1) == 6
    assert len(p2) == 6
    for i in range(6):
        assert np.array_equal(p1._refs[i], p2._refs[i])
        assert np.array_equal(p1._stats[i][0], p2._stats[i][0])
        assert np.array_equal(p1._stats[i][1], p2._stats[i][1])
        assert torch.equal(p1._rfft_amps[i][0], p2._rfft_amps[i][0])
        assert torch.equal(p1._rfft_amps[i][1], p2._rfft_amps[i][1])


def test_build_aspect_len_buckets_parallel_and_canonical(tmp_path: Path):
    """build_aspect_len_buckets runs deterministically in parallel (>=32 items) with canonical bins."""
    # Create 40 images spanning narrow portrait, A4 portrait, US-Letter portrait, wide portrait, and landscape
    specs = [
        (600, 1000, 100),  # narrow portrait (0.60 <= 0.65)
        (700, 1000, 200),  # A4 portrait (0.70 in (0.65, 0.74])
        (760, 1000, 300),  # US-Letter portrait (0.76 in (0.74, 0.79])
        (850, 1000, 400),  # wide portrait (0.85 > 0.79)
        (1000, 700, 500),  # A4 landscape (1.43)
    ]
    pairs = []
    for k in range(40):
        w, h, n_bytes = specs[k % len(specs)]
        img_p = tmp_path / f"img_{k:02d}.png"
        bek_p = tmp_path / f"bek_{k:02d}.txt"
        Image.new("RGB", (w, h), (255, 255, 255)).save(img_p)
        bek_p.write_bytes(b"a" * n_bytes)
        pairs.append((img_p, [bek_p]))

    b1, s1, n1 = uni_omr.build_aspect_len_buckets(pairs, batch_size=4)
    b2, s2, n2 = uni_omr.build_aspect_len_buckets(pairs, batch_size=4)
    assert b1 == b2
    assert s1 == s2
    assert n1 == n2 == 5
    # Items with the same aspect ratio must map to the exact same canonical bucket
    for k in range(5):
        bucket_k = b1[k]
        for j in range(k, 40, 5):
            assert b1[j] == bucket_k
            assert s1[j] == specs[k][2]
    # All 5 canonical aspect classes must have distinct buckets
    assert len(set(b1[:5])) == 5


# ---------------------------------------------------------------------------
# 3. ROI-only Augments & Zero-Copy Helpers
# ---------------------------------------------------------------------------


def test_corner_sticky_note_pil_vs_ndarray_bit_exact():
    """_apply_corner_sticky_note produces bit-exact output for PIL vs ndarray across 40 seeds."""
    base = np.full((320, 240, 3), 252, dtype=np.uint8)
    # Put some ink in center so quiet-zone corners pass
    base[80:240, 40:200] = 30
    pil_in = Image.fromarray(base, mode="RGB")

    for seed in range(40):
        arr_copy = base.copy()
        out_pil = uni_omr._apply_corner_sticky_note(pil_in, random.Random(seed))
        out_arr = uni_omr._apply_corner_sticky_note(arr_copy, random.Random(seed), in_place=False)
        assert isinstance(out_arr, np.ndarray)
        assert np.array_equal(arr_copy, base), "in_place=False must not mutate caller array"
        assert np.array_equal(np.asarray(out_pil, dtype=np.uint8), out_arr)

        arr_ip = base.copy()
        out_ip = uni_omr._apply_corner_sticky_note(arr_ip, random.Random(seed), in_place=True)
        assert out_ip is arr_ip
        assert np.array_equal(out_ip, out_arr)


def test_composer_scratchouts_pil_vs_ndarray_bit_exact():
    """_apply_composer_scratchouts tiny-ROI ndarray path is bit-exact with full-frame PIL draw."""
    base = np.full((320, 256, 3), 253, dtype=np.uint8)
    pil_in = Image.fromarray(base, mode="RGB")

    for seed in range(40):
        for is_hw in (True, False):
            arr_copy = base.copy()
            out_pil = uni_omr._apply_composer_scratchouts(pil_in, random.Random(seed), is_hw=is_hw)
            out_arr = uni_omr._apply_composer_scratchouts(
                arr_copy, random.Random(seed), is_hw=is_hw, in_place=False
            )
            assert isinstance(out_arr, np.ndarray)
            assert np.array_equal(arr_copy, base), "in_place=False must not mutate caller array"
            assert np.array_equal(np.asarray(out_pil, dtype=np.uint8), out_arr), (
                f"mismatch at seed={seed}, is_hw={is_hw}"
            )


def test_system1_left_indent_ndarray_and_pil():
    """_apply_system1_left_indent works on both PIL and ndarray and indents System 1."""
    base = np.full((320, 240, 3), 250, dtype=np.uint8)
    # System 1 ink band at y=30..70, System 2 at y=150..200
    base[30:70, 10:230] = 20
    base[150:200, 10:230] = 20
    pil_in = Image.fromarray(base, mode="RGB")

    arr_copy = base.copy()
    out_arr = uni_omr._apply_system1_left_indent(arr_copy, random.Random(11), in_place=False)
    out_pil = uni_omr._apply_system1_left_indent(pil_in, random.Random(11), in_place=False)
    assert isinstance(out_arr, np.ndarray)
    assert isinstance(out_pil, Image.Image)
    assert np.array_equal(arr_copy, base)
    assert out_arr.shape == base.shape
    assert np.array_equal(out_arr, np.asarray(out_pil, dtype=np.uint8))
    # Left margin of System 1 should now be light paper (indented), while System 2 stays dark
    assert float(out_arr[40:60, 10:25].mean()) > 230.0
    assert float(out_arr[160:190, 10:25].mean()) < 40.0


def test_inplace_flag_on_pil_markup_helpers():
    """in_place=True on pencil/verse/watermark helpers matches in_place=False bit-exactly."""
    base = np.full((256, 256, 3), 252, dtype=np.uint8)
    pil_src = Image.fromarray(base, mode="RGB")

    for fn, extra in (
        (uni_omr._apply_performer_pencil_markup, ()),
        (uni_omr._apply_archival_verse_block, ((80, 65, 50),)),
        (uni_omr._apply_archival_watermark_stain, ((80, 65, 50),)),
    ):
        a = fn(pil_src, random.Random(99), *extra, in_place=False)
        pil_mut = pil_src.copy()
        b = fn(pil_mut, random.Random(99), *extra, in_place=True)
        assert b is pil_mut
        assert np.array_equal(np.asarray(a, dtype=np.uint8), np.asarray(b, dtype=np.uint8))
        assert np.array_equal(np.asarray(pil_src, dtype=np.uint8), base)


def test_apply_online_augment_does_not_mutate_caller_ndarray():
    """apply_online_augment must never mutate the caller's input ndarray."""
    base = np.full((256, 256, 3), 250, dtype=np.uint8)
    base[40:80, 20:230] = 25
    for seed in range(15):
        inp = base.copy()
        out = uni_omr.apply_online_augment(inp, rng=random.Random(seed), is_hw=(seed % 2 == 0))
        assert isinstance(out, np.ndarray)
        assert out.shape == base.shape
        assert np.array_equal(inp, base), f"caller array mutated at seed={seed}"


# ---------------------------------------------------------------------------
# 4. Tile-in-Place F3 Noise & Fused E1 Photometric LUT
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(128, 300, 3), (700, 600, 3), (256, 256, 3)])
def test_f3_tiled_noise_bit_exact(shape):
    """_apply_tiled_u8_noise_cv2 is 100% bit-exact vs cv2.repeat + add/subtract."""
    cv2 = uni_omr._cv2
    if cv2 is None:
        pytest.skip("cv2 not available")
    rng = np.random.default_rng(42)
    src = rng.integers(0, 256, size=shape, dtype=np.uint8)
    sigma = 6.25

    # Reference implementation
    h, w = shape[:2]
    th, tw = min(256, h), min(256, w)
    ref_rng = np.random.default_rng(98765)
    tile = ref_rng.standard_normal((th, tw), dtype=np.float32) * np.float32(sigma)
    pos = np.clip(tile, 0.0, 255.0).astype(np.uint8)
    neg = np.clip(-tile, 0.0, 255.0).astype(np.uint8)
    ny = (h + th - 1) // th
    nx = (w + tw - 1) // tw
    pos_f = cv2.cvtColor(cv2.repeat(pos, ny, nx)[:h, :w], cv2.COLOR_GRAY2RGB)
    neg_f = cv2.cvtColor(cv2.repeat(neg, ny, nx)[:h, :w], cv2.COLOR_GRAY2RGB)
    ref = cv2.subtract(cv2.add(src, pos_f), neg_f)

    # New tile-in-place implementation
    src_copy = src.copy()
    got = uni_omr._apply_tiled_u8_noise_cv2(src_copy, np.random.default_rng(98765), sigma, in_place=False)
    assert np.array_equal(src_copy, src)
    assert np.array_equal(got, ref)

    src_ip = src.copy()
    got_ip = uni_omr._apply_tiled_u8_noise_cv2(src_ip, np.random.default_rng(98765), sigma, in_place=True)
    assert got_ip is src_ip
    assert np.array_equal(got_ip, ref)


@pytest.mark.parametrize(
    "bright_fac,c_fac",
    [(0.82, 0.78), (1.14, 1.22), (0.95, 1.0), (1.0, 1.18), (1.07, 0.85)],
)
def test_e1_fused_bright_contrast_lut_bit_exact(bright_fac: float, c_fac: float):
    """Fused 256-entry bright+contrast LUT is 100% bit-exact vs cv2.multiply + cv2.LUT."""
    cv2 = uni_omr._cv2
    if cv2 is None:
        pytest.skip("cv2 not available")
    # Cover every single u8 value 0..255 across all 3 channels
    src = np.broadcast_to(np.arange(256, dtype=np.uint8).reshape(16, 16, 1), (16, 16, 3)).copy()

    # Reference: uniform mult_full -> cv2.multiply -> cv2.LUT
    illum_small = np.full((64, 64, 3), bright_fac, dtype=np.float32)
    mult_small = np.clip(np.round(illum_small * 128.0), 0.0, 255.0).astype(np.uint8)
    mult_full = cv2.resize(mult_small, (16, 16), interpolation=cv2.INTER_LINEAR)
    ref = cv2.multiply(src, mult_full, scale=1.0 / 128.0)
    vals = np.arange(256, dtype=np.float32)
    c_lut = np.clip(vals * np.float32(c_fac) + np.float32(127.5 * (1.0 - c_fac)), 0.0, 255.0).astype(np.uint8)
    ref = cv2.LUT(ref, c_lut)

    # Fused 256-entry LUT
    m_u8 = int(np.clip(np.round(bright_fac * 128.0), 0.0, 255.0))
    b_lut = cv2.multiply(
        np.arange(256, dtype=np.uint8).reshape(1, 256),
        np.full((1, 256), m_u8, dtype=np.uint8),
        scale=1.0 / 128.0,
    ).reshape(256)
    fused_lut = c_lut[b_lut]
    got = src.copy()
    cv2.LUT(got, fused_lut, dst=got)

    assert np.array_equal(got, ref)


# ---------------------------------------------------------------------------
# 5. collate_uni_batch + SIMD cv2.split + Bucketing/Seq-64 + neg_slots
# ---------------------------------------------------------------------------


def test_hwc_u8_to_chw_tensor_bit_exact():
    """_hwc_u8_to_chw_tensor cv2.split path is bit-exact vs permute().contiguous()."""
    rng = np.random.default_rng(55)
    arr = rng.integers(0, 256, size=(137, 211, 3), dtype=np.uint8)
    got_u8 = uni_omr._hwc_u8_to_chw_tensor(arr, return_uint8=True)
    ref_u8 = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    assert got_u8.dtype == torch.uint8
    assert got_u8.is_contiguous()
    assert torch.equal(got_u8, ref_u8)

    # Non-contiguous slice
    sub = arr[::2, ::3, :]
    assert not sub.flags.c_contiguous
    got_sub = uni_omr._hwc_u8_to_chw_tensor(sub, return_uint8=True)
    ref_sub = torch.from_numpy(np.ascontiguousarray(sub)).permute(2, 0, 1).contiguous()
    assert torch.equal(got_sub, ref_sub)

    # float32 path
    got_f32 = uni_omr._hwc_u8_to_chw_tensor(arr, return_uint8=False)
    assert got_f32.dtype == torch.float32
    assert torch.allclose(got_f32, ref_u8.to(torch.float32) / 255.0)


def test_collate_uni_batch_margin_fill_seq64_and_strip_buckets():
    """collate_uni_batch fills margins cleanly, pads decoder T to mult-64, and snaps strip widths."""
    # 1. Multi-sample uint8 with different H, W, and seq lengths
    im0 = torch.randint(0, 200, (3, 900, 650), dtype=torch.uint8)
    im1 = torch.randint(0, 200, (3, 1024, 800), dtype=torch.uint8)
    sq0 = torch.tensor([uni_omr.BOS_ID, 5, 6, uni_omr.EOS_ID], dtype=torch.long)
    sq1 = torch.arange(70, dtype=torch.long)  # len=70 -> T_dec=69 -> pad to 128 -> max_t=129

    samples = [
        {"image": im0, "seq": sq0, "sample_id": "a", "kind": "fullpage"},
        {"image": im1, "seq": sq1, "sample_id": "b", "kind": "fullpage"},
    ]
    batch = uni_omr.collate_uni_batch(samples, fixed_hw_buckets=True, max_seq_len=2048)
    # (1024, 800) snaps to new US-Letter/wide portrait bucket (1024, 832)!
    assert tuple(batch["images"].shape) == (2, 3, 1024, 832)
    assert batch["images"].dtype == torch.uint8
    assert torch.equal(batch["images"][0, :, :900, :650], im0)
    assert bool((batch["images"][0, :, :900, 650:] == 255).all())
    assert bool((batch["images"][0, :, 900:, :] == 255).all())
    assert torch.equal(batch["images"][1, :, :1024, :800], im1)
    assert bool((batch["images"][1, :, :1024, 800:] == 255).all())

    # Decoder length T = max_t - 1 = 128 (multiple of 64)
    assert tuple(batch["seq"].shape) == (2, 129)
    assert (batch["seq"].shape[1] - 1) % 64 == 0
    assert torch.equal(batch["seq"][0, :4], sq0)
    assert bool((batch["seq"][0, 4:] == uni_omr.PAD_ID).all())
    assert torch.equal(batch["seq"][1, :70], sq1)
    assert bool((batch["seq"][1, 70:] == uni_omr.PAD_ID).all())

    # 2. Cap at max_seq_len - 1
    sq_cap = torch.arange(256, dtype=torch.long)
    b_cap = uni_omr.collate_uni_batch(
        [{"image": im0, "seq": sq_cap, "sample_id": "c", "kind": "fullpage"}],
        fixed_hw_buckets=True,
        max_seq_len=256,
    )
    assert b_cap["seq"].shape[1] == 256  # T_pad = min(256, 255) = 255 -> max_t = 256

    # 3. Strip batch (raw_max_h <= 256) uses FIXED_STRIP_W_BUCKETS without vertical blowup
    st0 = torch.full((3, 192, 700), 0.25, dtype=torch.float32)
    st1 = torch.full((3, 192, 820), 0.50, dtype=torch.float32)
    b_strip = uni_omr.collate_uni_batch(
        [
            {"image": st0, "seq": sq0, "sample_id": "s0", "kind": "strip"},
            {"image": st1, "seq": sq0, "sample_id": "s1", "kind": "strip"},
        ],
        fixed_hw_buckets=True,
    )
    assert tuple(b_strip["images"].shape) == (2, 3, 192, 1024)
    assert bool((b_strip["images"][0, :, :, 700:] == 1.0).all())
    assert bool((b_strip["images"][1, :, :, 820:] == 1.0).all())
    assert b_strip["seq"].shape[1] == 65  # T_dec = 3 -> 64 -> max_t = 65


def test_fixed_hw_buckets_and_weighted_dim_alignment():
    """FIXED_HW_BUCKETS includes new mult-64 buckets and _sample_weighted_fullpage_dim drops 1088/1344."""
    expected_new = {
        (1024, 832),
        (1152, 896),
        (1280, 1024),
        (1536, 1088),
        (832, 1024),
        (896, 1152),
        (1024, 1280),
        (1088, 1536),
    }
    assert expected_new.issubset(set(uni_omr.FIXED_HW_BUCKETS))
    for bh, bw in uni_omr.FIXED_HW_BUCKETS:
        assert bh % 64 == 0 and bw % 64 == 0
    assert uni_omr.FIXED_STRIP_W_BUCKETS == (512, 768, 1024, 1280, 1536, 2048)

    rng = random.Random(123)
    dims_fixed = {uni_omr._sample_weighted_fullpage_dim(1536, rng=rng, fixed_hw_buckets=True) for _ in range(500)}
    assert 1088 not in dims_fixed
    assert 1344 not in dims_fixed
    assert dims_fixed.issubset({1024, 1152, 1280, 1408, 1536})


def test_build_2d_batches_neg_slots_on_lowest_bytes():
    """neg_slots are placed on the lowest-sample_bytes positive slots, preserving <=1 neg/batch."""
    # 12 positive samples with ascending bytes 100..1200 + 2 neg_control (0 bytes), 1 bucket, bs=4
    n_pos = 12
    n_neg = 2
    sample_bucket_id = [0] * (n_pos + n_neg)
    sample_bytes = [100 * (i + 1) for i in range(n_pos)] + [0, 0]
    epoch_indices = list(range(n_pos + n_neg))

    batches = uni_omr.build_2d_batches_with_neg_guard(
        epoch_indices,
        sample_bucket_id,
        sample_bytes,
        n_buckets=1,
        batch_size=4,
        length_window=64,
        shuffle=False,
        rng=random.Random(0),
    )
    # Exact permutation of all indices
    flat = [idx for b in batches for idx in b]
    assert sorted(flat) == epoch_indices

    neg_batch_max_bytes = []
    pos_only_min_bytes = []
    for b in batches:
        negs = [i for i in b if sample_bytes[i] == 0]
        poss = [i for i in b if sample_bytes[i] > 0]
        assert len(negs) <= 1
        if negs:
            neg_batch_max_bytes.append(max(sample_bytes[i] for i in poss))
        else:
            pos_only_min_bytes.append(min(sample_bytes[i] for i in poss))

    assert len(neg_batch_max_bytes) == n_neg
    # Every neg_control batch must have strictly smaller max bytes than every pos-only batch
    assert max(neg_batch_max_bytes) < min(pos_only_min_bytes)


# ---------------------------------------------------------------------------
# 6. Cleanups: SwiGLU inplace dropout, _dl_worker_init_fn, Hopper SDPA
# ---------------------------------------------------------------------------


def test_swiglu_inplace_dropout_autograd():
    """SwiGLU uses inplace=True Dropout and supports backward pass on CPU."""
    mod = uni_omr.SwiGLU(32, 64, dropout=0.1)
    assert mod.drop.inplace is True
    mod.train()
    x = torch.randn(2, 8, 32, requires_grad=True)
    y = mod(x)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_dl_worker_init_fn_sets_cv2_zero_threads():
    """_dl_worker_init_fn disables OpenCV thread pool (setNumThreads(0))."""
    if uni_omr._cv2 is None:
        pytest.skip("cv2 not available")
    with mock.patch.object(uni_omr._cv2, "setNumThreads") as mock_set:
        uni_omr._dl_worker_init_fn(0, base_seed=42)
        mock_set.assert_called_once_with(0)


def test_hopper_cudnn_attention_linux_only():
    """_get_cuda_sdpa_backends enables CUDNN_ATTENTION strictly on Linux with cc_maj >= 9."""
    if uni_omr._SDPBackend is None or not hasattr(uni_omr._SDPBackend, "CUDNN_ATTENTION"):
        pytest.skip("SDPBackend.CUDNN_ATTENTION unavailable")
    dev = torch.device("cuda:0")
    uni_omr._CUDA_SDPA_BACKENDS_CACHE.clear()
    try:
        with mock.patch.object(sys, "platform", "linux"), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(9, 0)
        ):
            b_h100 = uni_omr._get_cuda_sdpa_backends(dev)
            assert b_h100[0] == uni_omr._SDPBackend.CUDNN_ATTENTION
            assert uni_omr._SDPBackend.FLASH_ATTENTION in b_h100

        uni_omr._CUDA_SDPA_BACKENDS_CACHE.clear()
        with mock.patch.object(sys, "platform", "linux"), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(8, 9)
        ):
            b_ada = uni_omr._get_cuda_sdpa_backends(dev)
            assert uni_omr._SDPBackend.CUDNN_ATTENTION not in b_ada
            assert b_ada[0] == uni_omr._SDPBackend.FLASH_ATTENTION

        uni_omr._CUDA_SDPA_BACKENDS_CACHE.clear()
        with mock.patch.object(sys, "platform", "win32"), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(9, 0)
        ):
            b_win = uni_omr._get_cuda_sdpa_backends(dev)
            assert uni_omr._SDPBackend.CUDNN_ATTENTION not in b_win
    finally:
        uni_omr._CUDA_SDPA_BACKENDS_CACHE.clear()

#!/usr/bin/env python3
"""CPU-only unit tests for anti-overfitting data, preprocessing, and canonicalization fixes.

Covers:
  1. ``uni_omr.py``:
     - ``apply_offline_photo_rejit`` & ``UniFullPageDataset`` ``auto_photo_balance`` fixes
       (decoupled ``apply_clean_scale_jitter``, ``eff_aug_prob >= 0.20`` clean floor,
       and ``offline_photo_rejit_prob=0.50`` on ``*_photo.jpg`` rows).
     - ``StratifiedFullPageSampler(work_freq_alpha=0.5)`` inverse-sqrt work weighting
       (lifts Kish ESS without discarding multi-style renders, respects ``max_image_repeats``).
     - ``_load_and_resize_rgb_array`` & ``_load_and_resize_fullpage_array`` single-shot
       ``INTER_AREA`` downscale + ``min_max_dim=1280`` upscale parity.
  2. ``preprocess_dewarp.py``:
     - Raised effective auto-skip threshold ``max(auto_skip_px, 2*y_scale_back, 0.0025*h)``
       skipping flat high-res CDR digital renders bit-identically.
     - Single-pass fused ``cv2.remap`` combining rigid deskew + vertical ``col_dy`` shift
       with paper-median ``cv2.BORDER_CONSTANT`` fill (no ``BORDER_REPLICATE``, no 2x full-res warp).
  3. ``bekern_canon.py``:
     - ``strip_redundant_octave_clef_transpose`` wired into canonicalization: strips
       double-transposing ``<transpose> 0 0 -1`` under ``clef-G-2-8vb`` while preserving
       genuine transposing instruments (e.g. Bb Clarinet ``<transpose> -1 -2``).
"""

from __future__ import annotations

from collections import Counter
import os
import random
import sys
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bekern_canon  # noqa: E402
import preprocess_dewarp as pdw  # noqa: E402
import uni_omr  # noqa: E402


def _make_staff_page(
    width: int = 192,
    height: int = 256,
    bg: tuple[int, int, int] = (248, 246, 242),
    ink: tuple[int, int, int] = (25, 25, 25),
    desk_border_px: int = 0,
) -> Image.Image:
    arr = np.full((height, width, 3), bg, dtype=np.uint8)
    for sys_y in (int(height * 0.18), int(height * 0.48), int(height * 0.76)):
        for line_i in range(5):
            y = sys_y + line_i * max(3, height // 48)
            if 0 <= y < height - 1:
                arr[y : y + 2, max(8, width // 12) : width - max(8, width // 12)] = ink
    if desk_border_px > 0:
        b = desk_border_px
        arr[:b, :, :] = (25, 25, 30)
        arr[-b:, :, :] = (25, 25, 30)
        arr[:, :b, :] = (25, 25, 30)
        arr[:, -b:, :] = (25, 25, 30)
    return Image.fromarray(arr, mode="RGB")


def _write_dummy_bekern(path: Path) -> Path:
    path.write_text(
        "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar\n",
        encoding="utf-8",
    )
    return path


def _kish_ess(counts: Counter) -> float:
    vals = np.array(list(counts.values()), dtype=np.float64)
    if vals.size == 0 or vals.sum() <= 0:
        return 0.0
    return float((vals.sum() ** 2) / np.sum(vals ** 2))


# ---------------------------------------------------------------------------
# 1. uni_omr.py: offline photo re-jitter, clean floor, decoupled scale jitter
# ---------------------------------------------------------------------------


def test_apply_offline_photo_rejit_distinct_pixels_preserves_mode_and_shape():
    pil_in = _make_staff_page(256, 320, desk_border_px=8)
    arr_in = np.asarray(pil_in, dtype=np.uint8)

    out_pil_1 = uni_omr.apply_offline_photo_rejit(pil_in, rng=random.Random(101))
    out_pil_2 = uni_omr.apply_offline_photo_rejit(pil_in, rng=random.Random(202))
    assert isinstance(out_pil_1, Image.Image)
    assert out_pil_1.mode == "RGB"
    assert out_pil_1.size == pil_in.size
    assert not np.array_equal(np.asarray(out_pil_1), arr_in)
    assert not np.array_equal(np.asarray(out_pil_1), np.asarray(out_pil_2))

    out_arr = uni_omr.apply_offline_photo_rejit(arr_in, rng=random.Random(303))
    assert isinstance(out_arr, np.ndarray)
    assert out_arr.dtype == np.uint8
    assert out_arr.shape == arr_in.shape
    assert not np.array_equal(out_arr, arr_in)


def test_dataset_decoupled_scale_jitter_clean_floor_and_offline_photo_rejit(tmp_path: Path):
    clean_p = tmp_path / "score_01.png"
    photo_p = tmp_path / "score_01_photo.jpg"
    _make_staff_page(192, 256).save(clean_p)
    _make_staff_page(192, 256, desk_border_px=8).save(photo_p, format="JPEG", quality=88)
    bek = _write_dummy_bekern(tmp_path / "s00.txt")

    # (a) Decoupled apply_clean_scale_jitter: runs at p=0.25 even when aug_prob == 0.0
    ds_zero = uni_omr.UniFullPageDataset(
        [(clean_p, [bek], "printed")],
        fullpage_max_dim=192,
        augment=True,
        aug_prob=0.0,
    )
    with mock.patch.object(
        uni_omr, "apply_clean_scale_jitter", wraps=uni_omr.apply_clean_scale_jitter
    ) as m_sj:
        random.seed(42)
        for _ in range(100):
            _ = ds_zero[0]
        assert 10 <= m_sj.call_count <= 45, f"Expected ~25 scale-jitter calls at aug_prob=0, got {m_sj.call_count}"

    # (b) High offline_photo_frac (90% *_photo.jpg) with aug_prob=0.65:
    #     - clean row enforces eff_aug_prob >= 0.20 floor (never collapses to 0!)
    #     - offline photo row invokes apply_offline_photo_rejit (~50%) -> distinct pixels across epochs
    pairs = [(photo_p, [bek], "printed")] * 9 + [(clean_p, [bek], "printed")]
    ds_bal = uni_omr.UniFullPageDataset(
        pairs,
        fullpage_max_dim=192,
        augment=True,
        aug_prob=0.65,
        auto_photo_balance=True,
        offline_photo_rejit_prob=0.50,
    )
    assert ds_bal.domain_offline_photo_frac["printed"] == pytest.approx(0.90)

    with mock.patch.object(
        uni_omr, "apply_online_augment", side_effect=lambda x, **kw: x
    ) as m_online:
        random.seed(7)
        for _ in range(200):
            _ = ds_bal[9]  # clean row
        assert 22 <= m_online.call_count <= 65, (
            f"Expected >=0.20 floor (~40/200 calls) on clean row, got {m_online.call_count}"
        )

    with mock.patch.object(
        uni_omr, "apply_offline_photo_rejit", wraps=uni_omr.apply_offline_photo_rejit
    ) as m_rejit:
        random.seed(99)
        seen_hashes = set()
        for _ in range(40):
            item = ds_bal[0]  # offline *_photo.jpg row
            seen_hashes.add(item["image"].numpy().tobytes())
        assert m_rejit.call_count >= 10, f"Expected ~20 rejit calls, got {m_rejit.call_count}"
        assert len(seen_hashes) >= 10, "Offline *_photo.jpg rows must not be frozen identical pixels"


# ---------------------------------------------------------------------------
# 1B. uni_omr.py: StratifiedFullPageSampler work_freq_alpha=0.5
# ---------------------------------------------------------------------------


def test_stratified_sampler_work_freq_alpha_lifts_kish_ess_and_keeps_all_renders():
    # Skewed corpus in one bucket:
    #   - 1 dominant work ("work_heavy") with 80 multi-style renders (xml_ref.sha256)
    #   - 20 rare works with 1 render each (piece_key / source_sha256 / stem)
    pairs = []
    for i in range(80):
        pairs.append(
            {
                "image": Path(f"D:/tmp/printed/heavy_style_{i:02d}.png"),
                "bekerns": [],
                "domain": "printed",
                "xml_ref": {"sha256": "sha_heavy_work"},
            }
        )
    for i in range(10):
        pairs.append(
            {
                "image": Path(f"D:/tmp/printed/single_src_{i:02d}.png"),
                "bekerns": [],
                "domain": "printed",
                "source_sha256": f"src_sha_{i:02d}",
            }
        )
    for i in range(10):
        pairs.append(
            {
                "image": Path(f"D:/tmp/printed/single_pk_{i:02d}.png"),
                "bekerns": [],
                "domain": "printed",
                "piece_key": f"pk_{i:02d}",
            }
        )

    s_unif = uni_omr.StratifiedFullPageSampler(pairs, epoch_size=200, work_freq_alpha=0.0)
    s_inv = uni_omr.StratifiedFullPageSampler(pairs, epoch_size=200, work_freq_alpha=0.5)

    ep_unif = s_unif.sample_epoch(random.Random(42))
    ep_inv = s_inv.sample_epoch(random.Random(42))
    assert len(ep_unif) == 200
    assert len(ep_inv) == 200

    ess_unif = _kish_ess(Counter(s_unif._row_work_keys[i] for i in ep_unif))
    ess_inv = _kish_ess(Counter(s_inv._row_work_keys[i] for i in ep_inv))
    assert ess_inv > ess_unif * 2.5, f"Expected >2.5x Kish ESS lift: unif={ess_unif:.2f}, inv={ess_inv:.2f}"

    # Multi-style renders of heavy work are NOT discarded (many distinct styles sampled across epochs)
    seen_heavy_styles = set()
    rng_multi = random.Random(123)
    for _ in range(10):
        for idx in s_inv.sample_epoch(rng_multi):
            if idx < 80:
                seen_heavy_styles.add(idx)
    assert len(seen_heavy_styles) >= 70, f"Multi-style renders were starved: only {len(seen_heavy_styles)}/80 seen"

    # Repeat cap is strictly respected even with work_freq_alpha=0.5
    s_cap = uni_omr.StratifiedFullPageSampler(
        pairs, epoch_size=200, max_image_repeats=3, work_freq_alpha=0.5
    )
    ep_cap = s_cap.sample_epoch(random.Random(7))
    assert max(Counter(ep_cap).values()) <= 3


# ---------------------------------------------------------------------------
# 1C. uni_omr.py: Train-vs-eval resize parity
# ---------------------------------------------------------------------------


def test_load_and_resize_fullpage_single_shot_inter_area_and_upscale_parity(tmp_path: Path):
    # 1. Downscale parity: single-shot cv2.INTER_AREA matches direct cv2.resize(..., INTER_AREA)
    hi_img = _make_staff_page(2000, 2600)
    hi_path = tmp_path / "hi.png"
    hi_img.save(hi_path)
    got_down = uni_omr._load_and_resize_fullpage_array(hi_path, fullpage_max_dim=1280)
    assert max(got_down.shape[0], got_down.shape[1]) == 1280
    expected_down = cv2.resize(
        np.asarray(hi_img, dtype=np.uint8),
        (got_down.shape[1], got_down.shape[0]),
        interpolation=cv2.INTER_AREA,
    )
    assert np.array_equal(got_down, expected_down)

    # 2. Upscale parity: when fullpage_max_dim >= 1280 and max_side < 1280, upscale to 1280
    lo_img = _make_staff_page(600, 800)
    lo_path = tmp_path / "lo.png"
    lo_img.save(lo_path)
    got_up = uni_omr._load_and_resize_fullpage_array(lo_path, fullpage_max_dim=1408, min_max_dim=1280)
    assert max(got_up.shape[0], got_up.shape[1]) == 1280
    expected_up = cv2.resize(
        np.asarray(lo_img, dtype=np.uint8),
        (got_up.shape[1], got_up.shape[0]),
        interpolation=cv2.INTER_CUBIC,
    )
    assert np.array_equal(got_up, expected_up)

    # 3. When fullpage_max_dim < min_max_dim (e.g. 768), do NOT upscale past fullpage_max_dim
    got_small = uni_omr._load_and_resize_fullpage_array(lo_path, fullpage_max_dim=768, min_max_dim=1280)
    assert max(got_small.shape[0], got_small.shape[1]) == 768


# ---------------------------------------------------------------------------
# 2. preprocess_dewarp.py: raised auto-skip, fused single-pass remap, BORDER_CONSTANT
# ---------------------------------------------------------------------------


def _make_curved_tilted_staves(
    w: int = 1200,
    h: int = 1600,
    angle_deg: float = 0.0,
    bow_px: float = 0.0,
    paper_rgb: tuple[int, int, int] = (238, 226, 204),
) -> Image.Image:
    arr = np.full((h, w, 3), paper_rgb, dtype=np.uint8)
    xs = np.arange(w, dtype=np.float32)
    curve = float(bow_px) * np.sin(np.pi * xs / max(1.0, float(w - 1)))
    for sys_y in np.linspace(int(h * 0.14), int(h * 0.86), 5):
        for k in range(5):
            ys = np.rint(sys_y + k * 8 + curve).astype(np.int32)
            for x in range(int(w * 0.06), int(w * 0.94)):
                y = int(ys[x])
                if 0 <= y < h - 1:
                    arr[y : y + 2, x, :] = (25, 22, 20)
    if angle_deg != 0.0:
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(-angle_deg), 1.0)
        arr = cv2.warpAffine(
            arr,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=paper_rgb,
        )
    return Image.fromarray(arr, mode="RGB")


def test_dewarp_raised_auto_skip_skips_flat_highres_digital_page():
    # High-res CDR-like digital render (2480x3508) with flat staves -> auto-skipped bit-identically
    flat_cdr = _make_curved_tilted_staves(w=1800, h=2560, angle_deg=0.0, bow_px=0.0, paper_rgb=(255, 255, 255))
    out, meta = pdw.oemer_staffline_vertical_dewarp(flat_cdr)
    assert meta["skipped"] is True
    assert meta["vertical_dewarp_skipped"] is True
    assert meta["eff_auto_skip_px"] >= max(pdw.DEFAULT_DEWARP_AUTO_SKIP_PX, 0.0025 * 2560)
    assert out is flat_cdr


def test_dewarp_fused_single_pass_remap_and_paper_median_border_constant():
    paper_rgb = (236, 222, 198)
    combo = _make_curved_tilted_staves(w=1200, h=1600, angle_deg=3.5, bow_px=16.0, paper_rgb=paper_rgb)

    remap_calls = []
    fullres_warp_calls = []
    orig_remap = cv2.remap
    orig_warp = cv2.warpAffine

    def _spy_remap(src, map1, map2, *args, **kwargs):
        remap_calls.append({"shape": src.shape, "borderMode": kwargs.get("borderMode"), "borderValue": kwargs.get("borderValue")})
        return orig_remap(src, map1, map2, *args, **kwargs)

    def _spy_warp(src, M, dsize, *args, **kwargs):
        if src.ndim == 3 and src.shape[:2] == (1600, 1200):
            fullres_warp_calls.append(src.shape)
        return orig_warp(src, M, dsize, *args, **kwargs)

    with mock.patch.object(cv2, "remap", side_effect=_spy_remap), mock.patch.object(
        cv2, "warpAffine", side_effect=_spy_warp
    ):
        out, meta = pdw.oemer_staffline_vertical_dewarp(combo)

    assert meta["deskew_applied"] is True
    assert meta["vertical_dewarp_skipped"] is False
    assert meta["fused_single_remap"] is True
    assert out.size == combo.size
    # Zero full-res warpAffine calls; exactly ONE fused cv2.remap with BORDER_CONSTANT + paper median!
    assert len(fullres_warp_calls) == 0, f"Expected 0 full-res warpAffine calls, got {len(fullres_warp_calls)}"
    assert len(remap_calls) == 1, f"Expected 1 fused cv2.remap call, got {len(remap_calls)}"
    assert remap_calls[0]["borderMode"] == cv2.BORDER_CONSTANT
    bv = remap_calls[0]["borderValue"]
    assert all(abs(int(bv[c]) - paper_rgb[c]) <= 4 for c in range(3)), f"Expected paper median {paper_rgb}, got {bv}"


# ---------------------------------------------------------------------------
# 3. bekern_canon.py: strip_redundant_octave_clef_transpose
# ---------------------------------------------------------------------------


def test_strip_redundant_octave_clef_transpose_strips_8vb_preserves_transposing_instruments():
    # 1. Immediate `clef-G-2-8vb <transpose> 0 0 -1` -> stripped
    toks_imm = [
        "<schema:full>",
        "<part>",
        "<part_name>",
        "Tenor",
        "</text_span>",
        "<staff-def>",
        "lines-5",
        "clef-G-2-8vb",
        "<transpose>",
        "0",
        "0",
        "-1",
        "key-1",
        "time-4-4",
        "voice-1",
        "half",
        "C",
        "4",
        "bar",
    ]
    stripped = bekern_canon.strip_redundant_octave_clef_transpose(toks_imm)
    assert "<transpose>" not in stripped
    assert "clef-G-2-8vb" in stripped
    canon = bekern_canon.canonicalize_bekern_full(toks_imm)
    assert "<transpose>" not in canon
    assert "clef-G-2-8vb key-1 time-4-4" in canon
    assert bekern_canon.canonicalize_bekern_full(canon) == canon

    # 2. `clef-G-2-8vb key-1 time-4-4 <transpose> 0 0 -1` (separated by key/time) -> stripped
    src_sep = (
        "<schema:full> <part> <staff-def> lines-5 clef-G-2-8vb key-1 time-4-4 <transpose> 0 0 -1 "
        "voice-1 whole G 3 bar"
    )
    canon_sep = bekern_canon.canonicalize_bekern_full(src_sep)
    assert "<transpose>" not in canon_sep
    assert "clef-G-2-8vb key-1 time-4-4 voice-1 whole G 3 bar" in canon_sep

    # 3. Genuine transposing instrument: Bb Clarinet (`clef-G-2 ... <transpose> -1 -2`) MUST be preserved!
    src_cl = (
        "<schema:full> <part> <part_name> Clarinet in Bb </text_span> "
        "<staff-def> lines-5 clef-G-2 key+2 time-4-4 <transpose> -1 -2 "
        "voice-1 quarter D 4 bar"
    )
    canon_cl = bekern_canon.canonicalize_bekern_full(src_cl)
    assert "<transpose> -1 -2" in canon_cl

    # 4. Non-octave clef with `<transpose> 0 0 -1` (e.g. Contrabass / Guitar without 8vb clef) MUST be preserved!
    src_cb = (
        "<schema:full> <part> <part_name> Contrabass </text_span> "
        "<staff-def> lines-5 clef-F-4 key+0 time-4-4 <transpose> 0 0 -1 "
        "voice-1 whole E 2 bar"
    )
    canon_cb = bekern_canon.canonicalize_bekern_full(src_cb)
    assert "<transpose> 0 0 -1" in canon_cb

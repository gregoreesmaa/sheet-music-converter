"""CPU-only unit tests for EXP-SSL-02 Phase-0 SSL Shard Packer, Gate 0b Probes, and Asymmetric I-JEPA."""

from __future__ import annotations

import os

# Strictly CPU-only — never touch the GPU while training runs are active.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import io
import json
from pathlib import Path
import random
import sys
import tarfile
from typing import List

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import eval_ssl_probes as probes
import pack_ssl_phase0_shards as packer
import pretrain_ijepa_rism_v2 as ssl_v2
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net


# ---------------------------------------------------------------------------
# Helpers for synthetic score images
# ---------------------------------------------------------------------------

def _make_synthetic_score_image(
    width: int = 1600,
    height: int = 2000,
    seed: int = 0,
    n_systems: int = 4,
) -> Image.Image:
    """Create a distinct synthetic score page with staff lines and pseudo-notes."""
    rng = random.Random(seed)
    bg = (rng.randint(230, 248), rng.randint(220, 242), rng.randint(200, 232))
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    ink = (rng.randint(15, 45), rng.randint(15, 40), rng.randint(10, 35))

    # Draw distinct staff systems and notehead-like blobs so each seed has a unique dHash
    margin_x = width // 10
    for s in range(n_systems):
        y0 = int(height * (0.12 + 0.76 * s / max(1, n_systems)))
        for line in range(5):
            y = y0 + line * max(4, height // 160)
            draw.line([(margin_x, y), (width - margin_x, y)], fill=ink, width=2)
        # Seed-dependent notehead clusters & barlines
        for _ in range(18):
            nx = rng.randint(margin_x + 10, width - margin_x - 20)
            ny = y0 + rng.randint(-10, 40)
            r = rng.randint(6, 14)
            draw.ellipse([(nx - r, ny - r), (nx + r, ny + r)], fill=ink)
        # Seed-dependent large header/block variation so dHashes are well separated
        bx0 = rng.randint(margin_x, width // 2)
        by0 = rng.randint(20, height - 120)
        bw = rng.randint(width // 8, width // 3)
        bh = rng.randint(30, 90)
        draw.rectangle([(bx0, by0), (bx0 + bw, by0 + bh)], fill=ink)
    return img


def _make_blank_image(width: int = 800, height: int = 1000) -> Image.Image:
    return Image.new("RGB", (width, height), (242, 238, 228))


def _make_dark_cover_image(width: int = 800, height: int = 1000) -> Image.Image:
    return Image.new("RGB", (width, height), (28, 22, 18))


# ---------------------------------------------------------------------------
# 1. Phase-0 SSL Shard Packer Tests
# ---------------------------------------------------------------------------

def test_packer_resize_dedup_blocklist_era_and_tar(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    eval_dir = tmp_path / "eval_blocklist"
    eval_dir.mkdir()

    # Create 1 eval image (will be placed in both eval_dir and hw_manifest -> MUST be rejected!)
    eval_img = _make_synthetic_score_image(1500, 1900, seed=9999)
    eval_img_path = eval_dir / "eval_hwm_01.jpg"
    eval_img.save(eval_img_path, format="JPEG", quality=92)
    eval_dup_in_train = img_dir / "leaked_eval.jpg"
    eval_img.save(eval_dup_in_train, format="JPEG", quality=85)  # slightly recompressed near-dup

    # Create 20 distinct real-HW images with known eras (8 <=18c, 5 19c, 8 20c_21c, 2 unknown)
    # Plus 1 near-duplicate, 1 blank, 1 dark cover, 1 NC-licensed
    hw_rows = []
    era_specs = (
        ["<=18c"] * 8
        + ["19c"] * 5
        + ["20c_21c"] * 8
        + ["unknown"] * 2
    )
    first_valid_path: Path | None = None
    for i, era in enumerate(era_specs):
        p = img_dir / f"hw_{i:03d}.jpg"
        im = _make_synthetic_score_image(1600, 2048, seed=100 + i * 37)
        im.save(p, format="JPEG", quality=90)
        if first_valid_path is None:
            first_valid_path = p
        hw_rows.append({
            "image": str(p),
            "era": era,
            "license_spdx": "PDM-1.0",
            "commercial_use_allowed": True,
            "n_staves": 8,
            "source": "rism_bsb",
            "work_id": f"w_{i:03d}",
        })

    # Add near-duplicate of hw_000 (should be caught by dHash dedup)
    assert first_valid_path is not None
    dup_path = img_dir / "hw_dup_000.jpg"
    with Image.open(first_valid_path) as im0:
        im0.save(dup_path, format="JPEG", quality=78)
    hw_rows.append({
        "image": str(dup_path),
        "era": "19c",
        "license_spdx": "PDM-1.0",
        "commercial_use_allowed": True,
        "n_staves": 8,
        "source": "rism_bsb",
        "work_id": "w_dup",
    })

    # Add leaked eval image (should be caught by eval blocklist Hamming <= 6)
    hw_rows.append({
        "image": str(eval_dup_in_train),
        "era": "19c",
        "license_spdx": "PDM-1.0",
        "commercial_use_allowed": True,
        "n_staves": 8,
        "source": "rism_bsb",
        "work_id": "w_leaked",
    })

    # Add blank page, dark cover, and NC-licensed page
    blank_p = img_dir / "hw_blank.jpg"
    _make_blank_image().save(blank_p, format="JPEG")
    hw_rows.append({"image": str(blank_p), "era": "19c", "license_spdx": "PDM-1.0", "commercial_use_allowed": True, "n_staves": 4})

    cover_p = img_dir / "hw_cover_dark.jpg"
    _make_dark_cover_image().save(cover_p, format="JPEG")
    hw_rows.append({"image": str(cover_p), "era": "19c", "license_spdx": "PDM-1.0", "commercial_use_allowed": True, "n_staves": 4})

    nc_p = img_dir / "hw_nc.jpg"
    _make_synthetic_score_image(1200, 1600, seed=777).save(nc_p, format="JPEG")
    hw_rows.append({"image": str(nc_p), "era": "19c", "license_spdx": "CC-BY-NC-4.0", "commercial_use_allowed": False, "n_staves": 6})

    # Digital pages (4 clean printed pages)
    dig_rows = []
    for j in range(4):
        p = img_dir / f"dig_{j:03d}.jpg"
        _make_synthetic_score_image(2000, 1400, seed=5000 + j * 53).save(p, format="JPEG", quality=92)
        dig_rows.append({
            "image": str(p),
            "era": "20c_21c",
            "domain": "printed",
            "license": "CC0-1.0",
            "commercial_use_allowed": True,
            "source": "pdmx_curated",
            "group": f"dig_g_{j}",
        })

    hw_manifest = tmp_path / "hw_manifest.jsonl"
    hw_manifest.write_text("\n".join(json.dumps(r) for r in hw_rows), encoding="utf-8")
    dig_manifest = tmp_path / "dig_manifest.jsonl"
    dig_manifest.write_text("\n".join(json.dumps(r) for r in dig_rows), encoding="utf-8")

    # First verify --dry-run writes zero .tar files
    dry_out = tmp_path / "dry_out"
    dry_summary = packer.pack_ssl_shards(
        hw_manifests=[hw_manifest],
        digital_manifests=[dig_manifest],
        out_dir=dry_out,
        target_hw=20,
        target_digital=4,
        long_edge=1024,
        jpeg_quality=82,
        eval_blocklist_dirs=[eval_dir],
        strict_era=True,
        dry_run=True,
        seed=42,
    )
    assert dry_summary["dry_run"] is True
    assert not dry_out.exists()
    assert dry_summary["eval_blocklist_size"] == 1
    assert dry_summary["filter_stats"].get("hw_reject_license", 0) == 1
    assert dry_summary["filter_stats"].get("real_hw_reject_eval_blocklist", 0) >= 1

    # Now run actual packing into uncompressed WebDataset .tar shards
    out_dir = tmp_path / "packed_out"
    summary = packer.pack_ssl_shards(
        hw_manifests=[hw_manifest],
        digital_manifests=[dig_manifest],
        out_dir=out_dir,
        target_hw=20,
        target_digital=4,
        long_edge=1024,
        jpeg_quality=82,
        shard_max_bytes=500_000,  # force multiple shards in tiny test
        max_total_bytes=50_000_000,
        eval_blocklist_dirs=[eval_dir],
        strict_era=True,
        dry_run=False,
        seed=42,
    )

    assert summary["packed_hw"] >= 10
    assert summary["packed_digital"] == 4
    assert summary["final_hw_era_report"]["era_gates_pass"] is True
    assert summary["final_hw_era_report"]["pct_known"]["<=18c"] <= 45.0
    assert summary["final_hw_era_report"]["pct_known"]["19c"] >= 20.0
    assert summary["final_hw_era_report"]["pct_known"]["20c_21c"] >= 35.0
    assert summary["final_hw_era_report"]["unknown_pct_total"] <= 5.0
    assert (out_dir / "pack_summary.json").is_file()
    assert len(summary["shards"]) >= 1

    # Verify .tar readability, paired .jpg + .json, 1024px long-edge, and zero leaked eval hash
    eval_h = packer.compute_dhash64(eval_img)
    total_tar_samples = 0
    for sh in summary["shards"]:
        sh_path = Path(sh["path"])
        assert sh_path.is_file()
        with tarfile.open(sh_path, mode="r") as tf:
            names = tf.getnames()
            jpgs = sorted(n for n in names if n.endswith(".jpg"))
            jsons = sorted(n for n in names if n.endswith(".json"))
            assert len(jpgs) == len(jsons)
            for jn, mn in zip(jpgs, jsons):
                assert Path(jn).stem == Path(mn).stem
                jpg_data = tf.extractfile(jn).read()  # type: ignore[union-attr]
                meta = json.loads(tf.extractfile(mn).read().decode("utf-8"))  # type: ignore[union-attr]
                with Image.open(io.BytesIO(jpg_data)) as decoded:
                    assert decoded.format == "JPEG"
                    assert max(decoded.size) == 1024
                    assert decoded.size == (meta["width"], meta["height"])
                    h_dec = packer.compute_dhash64(decoded)
                    assert packer.hamming_distance64(h_dec, eval_h) > 6
                total_tar_samples += 1

    assert total_tar_samples == summary["packed_total"]


# ---------------------------------------------------------------------------
# 2. Gate 0b Frozen Representation Probe Tests
# ---------------------------------------------------------------------------

def test_gate0b_probes_pass_and_fail_thresholds(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    d = 32

    # --- Probe 1: Layout Geometry Linear Probe ---
    n_layout = 60
    x_good = rng.normal(size=(n_layout, d))
    w_true = rng.normal(size=(d,))
    y_good = 5.0 + x_good @ w_true * 0.8 + rng.normal(scale=0.1, size=n_layout)
    res1_pass = probes.eval_layout_geometry_probe(x_good, y_good, n_folds=5, seed=42)
    assert res1_pass.passed is True
    assert res1_pass.r2 >= probes.PROBE1_MIN_R2

    y_noise = rng.uniform(1.0, 12.0, size=n_layout)
    res1_fail = probes.eval_layout_geometry_probe(x_good, y_noise, n_folds=5, seed=42)
    assert res1_fail.passed is False
    assert res1_fail.r2 < probes.PROBE1_MIN_R2
    assert res1_fail.mae > probes.PROBE1_MAX_MAE

    # --- Probe 2: Content vs Archive-Style Disentanglement ---
    # 4 works across 2 archives, 3 pages per work
    work_protos = rng.normal(size=(4, d))
    arch_protos = rng.normal(size=(2, d))
    e_dis_pass: List[np.ndarray] = []
    e_dis_fail: List[np.ndarray] = []
    work_ids: List[str] = []
    archive_ids: List[str] = []
    for w_i in range(4):
        a_i = w_i // 2
        for _p in range(3):
            # Good encoder: strong work signal, weak archive signal
            e_dis_pass.append(work_protos[w_i] + 0.1 * arch_protos[a_i] + 0.1 * rng.normal(size=d))
            # Bad shortcut encoder: strong archive signal, weak work signal
            e_dis_fail.append(0.05 * work_protos[w_i] + 1.5 * arch_protos[a_i] + 0.1 * rng.normal(size=d))
            work_ids.append(f"work_{w_i}")
            archive_ids.append(f"arch_{a_i}")

    res2_pass = probes.eval_disentanglement_probe(np.stack(e_dis_pass), work_ids, archive_ids)
    assert res2_pass.passed is True
    assert res2_pass.margin >= probes.PROBE2_MIN_MARGIN

    res2_fail = probes.eval_disentanglement_probe(np.stack(e_dis_fail), work_ids, archive_ids)
    assert res2_fail.passed is False
    assert res2_fail.margin < probes.PROBE2_MIN_MARGIN

    # --- Probe 3: Photo / Bleed-Through Invariance ---
    m = 20
    e_clean = rng.normal(size=(m, d))
    e_photo_good = e_clean + 0.15 * rng.normal(size=(m, d))
    res3_pass = probes.eval_photo_invariance_probe(e_clean, e_photo_good)
    assert res3_pass.passed is True
    assert res3_pass.cos_clean_photo >= probes.PROBE3_MIN_CLEAN_PHOTO_COS
    assert res3_pass.cos_random <= probes.PROBE3_MAX_RANDOM_COS

    # Fail A: low clean-photo similarity
    e_photo_noisy = rng.normal(size=(m, d))
    res3_fail_low = probes.eval_photo_invariance_probe(e_clean, e_photo_noisy)
    assert res3_fail_low.passed is False
    assert res3_fail_low.cos_clean_photo < probes.PROBE3_MIN_CLEAN_PHOTO_COS

    # Fail B: collapsed representation (high clean-photo AND high random cosine > 0.35)
    common_vec = np.ones((1, d), dtype=np.float64)
    e_collapsed_c = common_vec + 0.05 * rng.normal(size=(m, d))
    e_collapsed_p = common_vec + 0.05 * rng.normal(size=(m, d))
    res3_fail_collapsed = probes.eval_photo_invariance_probe(e_collapsed_c, e_collapsed_p)
    assert res3_fail_collapsed.passed is False
    assert res3_fail_collapsed.cos_random > probes.PROBE3_MAX_RANDOM_COS

    # --- Gate 0b Aggregator + CLI round-trip ---
    npz_path = tmp_path / "gate0b_pass.npz"
    np.savez(
        npz_path,
        layout_embeddings=x_good,
        layout_targets=y_good,
        disentangle_embeddings=np.stack(e_dis_pass),
        work_ids=np.array(work_ids),
        archive_ids=np.array(archive_ids),
        clean_embeddings=e_clean,
        photo_embeddings=e_photo_good,
    )
    out_json = tmp_path / "gate0b_report.json"
    rc = probes.main(["--embeddings-npz", str(npz_path), "--out-json", str(out_json)])
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["gate_0b_pass"] is True
    assert rep["verdict"] == "PASS_TO_GATE_0C"

    # Fail aggregator when any single probe fails
    fail_rep = probes.evaluate_gate_0b(
        layout_embeddings=x_good,
        layout_targets=y_good,
        disentangle_embeddings=np.stack(e_dis_fail),
        work_ids=work_ids,
        archive_ids=archive_ids,
        clean_embeddings=e_clean,
        photo_embeddings=e_photo_good,
    )
    assert fail_rep["gate_0b_pass"] is False
    assert fail_rep["verdict"] == "FAIL_HOLD_OR_KILL"


# ---------------------------------------------------------------------------
# 3. Pretrainer Asymmetric Photo View + Aspect-Locked Crop (ZERO H/V Flips)
# ---------------------------------------------------------------------------

def test_zero_hv_flips_aspect_crop_and_asymmetric_photo_view() -> None:
    assert ssl_v2.ZERO_HV_FLIP_POLICY is True

    # Build a strongly directional gradient image (left=0 -> right=1, top=0 -> bottom=1)
    # Any H-flip or V-flip would flip the sign of horizontal or vertical correlation!
    H, W = 128, 128
    yy = torch.linspace(0.0, 1.0, H).view(1, 1, H, 1).expand(2, 3, H, W)
    xx = torch.linspace(0.0, 1.0, W).view(1, 1, 1, W).expand(2, 3, H, W)
    grad_img = (0.5 * xx + 0.5 * yy).clamp(0.0, 1.0)

    rng = random.Random(7)
    cropped = ssl_v2.apply_aspect_locked_crop(grad_img, aspect_range=(0.85, 1.15), scale_range=(0.85, 1.0), rng=rng)
    assert cropped.shape == grad_img.shape
    # Verify monotonic left->right and top->bottom preserved (proves ZERO H/V flip)
    assert float(cropped[:, :, :, -1].mean()) > float(cropped[:, :, :, 0].mean()) + 0.25
    assert float(cropped[:, :, -1, :].mean()) > float(cropped[:, :, 0, :].mean()) + 0.25

    photo = ssl_v2.apply_asymmetric_photo_view(grad_img, rng=random.Random(11))
    assert photo.shape == grad_img.shape
    assert float(photo.min()) >= 0.0 and float(photo.max()) <= 1.0
    assert not torch.allclose(photo, grad_img)
    # Still strictly non-flipped
    assert float(photo[:, :, :, -1].mean()) > float(photo[:, :, :, 0].mean()) + 0.15
    assert float(photo[:, :, -1, :].mean()) > float(photo[:, :, 0, :].mean()) + 0.15


def test_vjepa21_phase0_forward_backward_cpu() -> None:
    torch.manual_seed(0)
    cfg = UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=2,
        n_dec_layers=1,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        dropout=0.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=1.5,
        router_hidden=32,
        max_mem_tokens=256,
        n_bg_summary=4,
        mtp_k=2,
        grad_checkpoint=False,
    )
    student = UniOMRv2Net(cfg)
    ssl_v2.freeze_non_encoder_params_v2(student)
    teacher = ssl_v2.EMAEncoderTeacherV2(student)
    gram_teacher = ssl_v2.EMAEncoderTeacherV2(student)
    predictors = ssl_v2.DeepStackPredictors(cfg.d_model)
    hog_head = ssl_v2.StrokeHOGHead(in_ch=student.backbone.p2_ch, n_bins=8)

    images = torch.rand(2, 3, 128, 128)
    losses = ssl_v2.vjepa21_forward_loss(
        student=student,
        teacher=teacher,
        gram_teacher=gram_teacher,
        predictors=predictors,
        stroke_hog_head=hog_head,
        images=images,
        rng=random.Random(42),
        use_bf16=False,
        device_type="cpu",
        gram_weight=0.0,
        stroke_hog_weight=0.25,
        router_cons_weight=0.2,
        vicreg_var_weight=1.0,
        vicreg_cov_weight=0.04,
        router_loss_mode="kl",
        compute_rank_stats=True,
        asymmetric_photo_view=True,
        aspect_locked_crop=True,
        mask_ratio_range=(0.40, 0.50),
    )
    assert torch.isfinite(losses["loss"])
    assert float(losses["gram"].item()) == 0.0
    assert float(losses["vicreg_loss"].item()) >= 0.0
    assert "mem_erank" in losses
    losses["loss"].backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in student.backbone.parameters())
    assert has_grad

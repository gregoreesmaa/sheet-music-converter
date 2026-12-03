"""CPU-only verification suite for ``pretrain_ijepa_rism_v2.py`` (V-JEPA 2.1 + Gram + Stroke-HOG)."""

from __future__ import annotations

import os

# Strictly CPU-only — never touch the GPU while training runs are active.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
import tempfile
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402
from pretrain_ijepa_rism_v2 import (  # noqa: E402
    DeepStackPredictors,
    EMAEncoderTeacherV2,
    StrokeHOGHead,
    UnlabeledPageBatchPrefetcher,
    apply_mild_photometric_aug,
    build_argparser,
    build_optimizer_v2,
    compute_gram_anchoring_loss,
    cosine_ema_decay,
    discover_unlabeled_images,
    encode_student_aligned_v2,
    freeze_non_encoder_params_v2,
    load_supervised_warmstart,
    run_pretrain,
    save_ijepa_v2_checkpoint,
    vjepa21_forward_loss,
)


def _make_tiny_cfg() -> UniOMRv2Config:
    return UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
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
    )


def _create_synthetic_archival_pngs(out_dir: Path, count: int = 4) -> List[Path]:
    """Generate synthetic sepia archival manuscript PNGs with staff lines, stems, and noteheads."""
    rng = random.Random(1234)
    paths: List[Path] = []
    for idx in range(count):
        w, h = (192, 256) if idx % 2 == 0 else (256, 192)
        # Warm sepia parchment paper background with subtle grain
        base = np.zeros((h, w, 3), dtype=np.uint8)
        base[:, :, 0] = 228 + rng.randint(-6, 6)
        base[:, :, 1] = 214 + rng.randint(-6, 6)
        base[:, :, 2] = 186 + rng.randint(-6, 6)
        noise = np.random.default_rng(100 + idx).integers(-5, 6, size=(h, w, 3))
        arr = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(img)

        ink = (42 + rng.randint(-8, 8), 32 + rng.randint(-6, 6), 24 + rng.randint(-6, 6))
        # Draw 3 systems of 5 staff lines + stems + noteheads + barlines
        n_sys = 3
        top_margin = 24
        sys_gap = (h - 2 * top_margin) // n_sys
        for s in range(n_sys):
            y0 = top_margin + s * sys_gap
            for line_i in range(5):
                y = y0 + line_i * 6
                draw.line([(16, y), (w - 16, y)], fill=ink, width=1)
            # Barlines & notes
            for x in range(28, w - 24, 22):
                ny = y0 + rng.randint(0, 24)
                draw.ellipse([(x - 3, ny - 2), (x + 3, ny + 2)], fill=ink)
                draw.line([(x + 3, ny), (x + 3, ny - 14)], fill=ink, width=1)
                if (x // 22) % 3 == 0:
                    draw.line([(x + 11, y0), (x + 11, y0 + 24)], fill=ink, width=1)

        p = out_dir / f"rism_synth_{idx:02d}.png"
        img.save(p)
        paths.append(p)
    return paths


def test_two_training_steps_end_to_end() -> None:
    torch.manual_seed(7)
    rng = random.Random(7)

    with tempfile.TemporaryDirectory() as tmp:
        img_dir = Path(tmp) / "rism"
        img_dir.mkdir(parents=True, exist_ok=True)
        _create_synthetic_archival_pngs(img_dir, count=4)
        paths = discover_unlabeled_images(img_dir)
        assert len(paths) == 4

        loader = UnlabeledPageBatchPrefetcher(
            paths=paths, batch_size=2, max_dim=160, multi_scale=False, seed=7, num_threads=0
        )

        cfg = _make_tiny_cfg()
        student = UniOMRv2Net(cfg)
        freeze_non_encoder_params_v2(student)
        teacher = EMAEncoderTeacherV2(student)
        gram_teacher = EMAEncoderTeacherV2(student)
        predictors = DeepStackPredictors(cfg.d_model)
        stroke_hog_head = StrokeHOGHead(in_ch=student.backbone.p2_ch, n_bins=8)

        opt, all_trainable = build_optimizer_v2(
            student=student,
            predictors=predictors,
            stroke_hog_head=stroke_hog_head,
            optimizer_name="muon",  # Must cleanly fall back to AdamW on CPU
            lr=1e-3,
            device_type="cpu",
        )
        assert opt.mode == "adamw", f"Expected CPU fallback to adamw, got {opt.mode}"

        gram_snapshot_before = [p.detach().clone() for p in gram_teacher.parameters()]
        teacher_snapshot_before = [p.detach().clone() for p in teacher.parameters()]

        student.train()
        predictors.train()
        stroke_hog_head.train()
        teacher.eval()
        gram_teacher.eval()

        required_keys = ("loss", "jepa_masked", "jepa_visible", "deep_sup", "gram", "stroke_hog")
        for step in range(1, 3):
            batch = next(loader)
            opt.zero_grad(set_to_none=True)
            losses = vjepa21_forward_loss(
                student=student,
                teacher=teacher,
                gram_teacher=gram_teacher,
                predictors=predictors,
                stroke_hog_head=stroke_hog_head,
                images=batch,
                rng=rng,
                use_bf16=False,
                device_type="cpu",
                gram_weight=1.0,
                gram_max_tokens=512,
                stroke_hog_weight=0.25,
            )
            for k in required_keys:
                val = float(losses[k].detach().item())
                assert np.isfinite(val), f"Step {step}: loss '{k}' is not finite ({val})"
                assert val >= 0.0, f"Step {step}: loss '{k}' is negative ({val})"

            losses["loss"].backward()

            # Verify nonzero gradients across backbone, axial, merger, global, predictors, and Stroke-HOG
            def _grad_norm(mod: torch.nn.Module) -> float:
                return sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)

            assert _grad_norm(student.backbone) > 0.0, "Backbone received zero gradient"
            assert _grad_norm(student.encoder.axial_layers) > 0.0, "Axial layers received zero gradient"
            assert _grad_norm(student.encoder.patch_merger) > 0.0, "PatchMerger received zero gradient"
            assert _grad_norm(student.encoder.global_layers) > 0.0, "Global layers received zero gradient"
            assert _grad_norm(predictors) > 0.0, "DeepStack predictors received zero gradient"
            assert _grad_norm(stroke_hog_head) > 0.0, "Stroke-HOG head received zero gradient"

            # Verify frozen decoder params have NO gradients
            assert _grad_norm(student.dec_layers) == 0.0, "Decoder should be frozen"
            assert _grad_norm(student.lm_head) == 0.0, "lm_head should be frozen"

            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
            opt.step()
            teacher.update_from(student, decay=cosine_ema_decay(step, 2))

        # Verify EMA teacher updated while frozen gram_teacher remained bit-identical
        teacher_moved = any(
            not torch.equal(p0, p1) for p0, p1 in zip(teacher_snapshot_before, teacher.parameters())
        )
        gram_unchanged = all(
            torch.equal(p0, p1) for p0, p1 in zip(gram_snapshot_before, gram_teacher.parameters())
        )
        assert teacher_moved, "EMA teacher weights did not update"
        assert gram_unchanged, "Frozen gram_teacher weights changed unexpectedly"
        loader.close()
    print("[PASS] test_two_training_steps_end_to_end")


def test_gram_anchoring_zero_then_nonzero() -> None:
    torch.manual_seed(19)
    with tempfile.TemporaryDirectory() as tmp:
        img_dir = Path(tmp) / "rism"
        img_dir.mkdir(parents=True, exist_ok=True)
        _create_synthetic_archival_pngs(img_dir, count=2)
        loader = UnlabeledPageBatchPrefetcher(
            paths=discover_unlabeled_images(img_dir),
            batch_size=2,
            max_dim=160,
            multi_scale=False,
            seed=19,
            num_threads=0,
        )
        images = next(loader)
        loader.close()

    cfg = _make_tiny_cfg()
    student = UniOMRv2Net(cfg).eval()
    gram_teacher = EMAEncoderTeacherV2(student).eval()

    with torch.no_grad():
        t_levels, routed_coords, t_info = gram_teacher.encode(images)
        kept_idx = t_info["kept_idx"]
        k_kept = int(t_info["k_kept"])
        ink_kept = torch.gather(t_info["local_ink_grid"].flatten(1), 1, kept_idx)
        is_ink = ink_kept > 0.04

        s_levels, _, _ = encode_student_aligned_v2(
            student=student,
            student_images=images,
            teacher_kept_idx=kept_idx,
            teacher_routed_coords=routed_coords,
            teacher_info=t_info,
        )
        gram_step0 = compute_gram_anchoring_loss(
            s_levels[2][:, :k_kept, :],
            t_levels[2][:, :k_kept, :],
            ink_mask=is_ink,
            max_tokens=512,
        )
        assert float(gram_step0.item()) == 0.0, f"Expected gram_loss == 0.0 at step 0, got {gram_step0.item()}"

        # Perturb student encoder weights and verify gram_loss > 0
        for p in student.encoder.global_layers.parameters():
            p.add_(torch.randn_like(p) * 0.05)

        s_levels_pert, _, _ = encode_student_aligned_v2(
            student=student,
            student_images=images,
            teacher_kept_idx=kept_idx,
            teacher_routed_coords=routed_coords,
            teacher_info=t_info,
        )
        gram_after = compute_gram_anchoring_loss(
            s_levels_pert[2][:, :k_kept, :],
            t_levels[2][:, :k_kept, :],
            ink_mask=is_ink,
            max_tokens=512,
        )
        assert float(gram_after.item()) > 0.0, f"Expected gram_loss > 0 after perturbation, got {gram_after.item()}"
    print(f"[PASS] test_gram_anchoring_zero_then_nonzero (step0={gram_step0.item():.6f}, perturbed={gram_after.item():.6f})")


def test_atomic_checkpoint_save_and_load() -> None:
    torch.manual_seed(31)
    cfg = _make_tiny_cfg()
    student = UniOMRv2Net(cfg)
    teacher = EMAEncoderTeacherV2(student)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "uni_omr_v2_ssl.pt"
        save_ijepa_v2_checkpoint(
            ckpt_path,
            student=student,
            teacher=teacher,
            cfg=cfg,
            step=2,
            loss_val=0.42,
        )
        assert ckpt_path.is_file(), "Checkpoint file was not created"
        assert not ckpt_path.with_suffix(".pt.tmp").exists(), "Leftover .tmp file after atomic save"

        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        assert "cfg" in ck and "model" in ck and ck["step"] == 2

        fresh = UniOMRv2Net(cfg)
        inc = fresh.load_state_dict(ck["model"], strict=False)
        missing_encoder = [
            k for k in inc.missing_keys if k.startswith("backbone.") or k.startswith("encoder.")
        ]
        assert len(missing_encoder) == 0, f"Missing encoder keys: {missing_encoder}"
        assert len(inc.missing_keys) == 0, f"Unexpected missing keys: {inc.missing_keys}"
        assert len(inc.unexpected_keys) == 0, f"Unexpected extra keys (predictor/HOG leak?): {inc.unexpected_keys}"
    print("[PASS] test_atomic_checkpoint_save_and_load (0 missing encoder keys, 0 unexpected keys)")


def test_cli_run_pretrain_smoke() -> None:
    torch.manual_seed(42)
    cfg = _make_tiny_cfg()
    init_model = UniOMRv2Net(cfg)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        img_dir = root / "rism_hw"
        out_dir = root / "out"
        img_dir.mkdir(parents=True, exist_ok=True)
        _create_synthetic_archival_pngs(img_dir, count=4)

        init_ckpt = root / "init_tiny.pt"
        torch.save({"cfg": asdict(cfg), "model": init_model.state_dict(), "step": 0}, str(init_ckpt))

        args = build_argparser().parse_args([
            "--init-from", str(init_ckpt),
            "--image-dir", str(img_dir),
            "--out-dir", str(out_dir),
            "--steps", "2",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--max-dim", "160",
            "--no-multi-scale",
            "--optimizer", "muon",
            "--device", "cpu",
            "--log-every", "1",
            "--save-every", "0",
            "--save-every-minutes", "0.0001",
            "--seed", "42",
        ])
        summary = run_pretrain(args)
        assert summary["steps"] == 2
        assert summary["num_images"] == 4
        assert summary["optimizer"] == "adamw"
        assert (out_dir / "uni_omr_v2_ijepa_last.pt").is_file()
        assert (out_dir / "uni_omr_v2_ijepa_autosave.pt").is_file()
        assert (out_dir / "vjepa21_train_log.json").is_file()
    print("[PASS] test_cli_run_pretrain_smoke")


def _make_tiny_aniso_cfg(vocab_size: int = 746) -> UniOMRv2Config:
    return UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=2,
        n_dec_layers=1,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        dropout=0.0,
        vocab_size=vocab_size,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=1.5,
        keep_ratio=0.5,
        dynamic_routing=True,
        min_keep_ratio=0.25,
        max_keep_ratio=0.75,
        max_mem_tokens=256,
        n_bg_summary=2,
        use_ink_prior=True,
        router_hidden=32,
        n_register_tokens=4,
        aniso_patch_merger=True,
        grad_checkpoint=False,
        mtp_k=1,
    )


def _make_staff_image_tensor(batch: int = 1, h: int = 128, w: int = 128) -> torch.Tensor:
    img = torch.full((batch, 3, h, w), 0.90, dtype=torch.float32)
    for y in (24, 30, 36, 42, 48, 76, 82, 88, 94, 100):
        img[:, :, y : y + 2, 12 : w - 12] = 0.15
    for x in range(20, w - 20, 14):
        img[:, :, 26:34, x : x + 4] = 0.10
        img[:, :, 78:86, x : x + 4] = 0.10
    return img


def _save_tiny_supervised_ckpt(path: Path, vocab_size: int) -> Tuple[UniOMRv2Net, UniOMRv2Config]:
    torch.manual_seed(123 + vocab_size)
    cfg = _make_tiny_aniso_cfg(vocab_size=vocab_size)
    net = UniOMRv2Net(cfg)
    payload = {
        "cfg": asdict(cfg),
        "step": 4000,
        "model": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
    }
    torch.save(payload, str(path))
    return net, cfg


@pytest.mark.parametrize("vocab_size", [746, 747])
def test_supervised_warmstart_746_and_747_vocab(tmp_path: Path, vocab_size: int) -> None:
    ckpt_path = tmp_path / f"iter19_v{vocab_size}.pt"
    ref_net, _ = _save_tiny_supervised_ckpt(ckpt_path, vocab_size=vocab_size)

    model, cfg, vocab, report = load_supervised_warmstart(ckpt_path)

    assert cfg.vocab_size == vocab_size
    assert len(vocab) == vocab_size
    assert report["vocab_size"] == vocab_size
    assert report["backbone_tensors"] > 0
    assert report["patch_merger_tensors"] > 0
    assert report["router_tensors"] > 0
    assert report["decoder_frozen_tensors"] > 0
    assert report["shape_mismatches"] == []

    ref_sd = ref_net.state_dict()
    loaded_sd = model.state_dict()
    for prefix in ("backbone.", "encoder.patch_merger.", "encoder.router."):
        keys = [k for k in ref_sd if k.startswith(prefix)]
        assert len(keys) > 0
        for k in keys:
            assert torch.equal(ref_sd[k], loaded_sd[k]), f"Mismatch on {k}"


def test_frozen_gram_teacher_and_decoder_and_trainable_encoder_1step(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "iter19_v746.pt"
    _save_tiny_supervised_ckpt(ckpt_path, vocab_size=746)

    student, cfg, _, _ = load_supervised_warmstart(ckpt_path)
    freeze_non_encoder_params_v2(student)

    teacher = EMAEncoderTeacherV2(student)
    gram_teacher = EMAEncoderTeacherV2(student)
    predictors = DeepStackPredictors(cfg.d_model)
    stroke_hog_head = StrokeHOGHead(in_ch=student.backbone.p2_ch, n_bins=8)

    gram_before = {k: v.detach().clone() for k, v in gram_teacher.state_dict().items()}
    decoder_before = {
        k: v.detach().clone()
        for k, v in student.state_dict().items()
        if not k.startswith("backbone.") and not k.startswith("encoder.")
    }
    assert len(decoder_before) > 0

    for p in gram_teacher.parameters():
        assert p.requires_grad is False
    for name, p in student.named_parameters():
        if name.startswith("backbone.") or name.startswith("encoder."):
            assert p.requires_grad is True, f"Expected trainable encoder param: {name}"
        else:
            assert p.requires_grad is False, f"Expected frozen non-encoder param: {name}"

    opt, all_trainable = build_optimizer_v2(
        student=student,
        predictors=predictors,
        stroke_hog_head=stroke_hog_head,
        optimizer_name="adamw",
        lr=1e-3,
        device_type="cpu",
    )

    student.train()
    predictors.train()
    stroke_hog_head.train()
    teacher.eval()
    gram_teacher.eval()

    images = _make_staff_image_tensor(batch=1, h=128, w=128)
    rng = random.Random(42)

    opt.zero_grad(set_to_none=True)
    losses = vjepa21_forward_loss(
        student=student,
        teacher=teacher,
        gram_teacher=gram_teacher,
        predictors=predictors,
        stroke_hog_head=stroke_hog_head,
        images=images,
        rng=rng,
        use_bf16=False,
        device_type="cpu",
        gram_weight=0.5,
        stroke_hog_weight=0.25,
        router_cons_weight=0.2,
        vicreg_var_weight=1.0,
        vicreg_cov_weight=0.04,
        compute_rank_stats=True,
    )

    for key in (
        "loss",
        "jepa_masked",
        "jepa_visible",
        "deep_sup",
        "gram",
        "stroke_hog",
        "router_loss",
        "vicreg_loss",
    ):
        assert torch.isfinite(losses[key]), f"Non-finite loss {key}: {losses[key]}"
    assert "mem_erank" in losses and losses["mem_erank"] > 0.0

    losses["loss"].backward()

    for name, p in gram_teacher.named_parameters():
        assert p.grad is None, f"gram_teacher param received grad: {name}"
    for name, p in student.named_parameters():
        if not name.startswith("backbone.") and not name.startswith("encoder."):
            assert p.grad is None, f"Frozen non-encoder param received grad: {name}"

    backbone_grad = sum(
        float(p.grad.abs().sum().item())
        for n, p in student.named_parameters()
        if n.startswith("backbone.") and p.grad is not None
    )
    merger_grad = sum(
        float(p.grad.abs().sum().item())
        for n, p in student.named_parameters()
        if n.startswith("encoder.patch_merger.") and p.grad is not None
    )
    router_grad = sum(
        float(p.grad.abs().sum().item())
        for n, p in student.named_parameters()
        if n.startswith("encoder.router.") and p.grad is not None
    )
    assert backbone_grad > 0.0, "backbone received zero gradient"
    assert merger_grad > 0.0, "encoder.patch_merger received zero gradient"
    assert router_grad > 0.0, "encoder.router received zero gradient"

    torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
    opt.step()

    for k, v0 in gram_before.items():
        assert torch.equal(v0, gram_teacher.state_dict()[k]), f"gram_teacher mutated on {k}"
    for k, v0 in decoder_before.items():
        assert torch.equal(v0, student.state_dict()[k]), f"frozen decoder mutated on {k}"


def test_no_archival_double_aging_guard() -> None:
    images = _make_staff_image_tensor(batch=2, h=64, w=64)
    aug = apply_mild_photometric_aug(images, rng=random.Random(7), do_archival=False)
    assert aug.shape == images.shape
    assert float(aug.min()) >= 0.0 and float(aug.max()) <= 1.0

    with pytest.raises(ValueError, match="do_archival=True is forbidden"):
        apply_mild_photometric_aug(images, rng=random.Random(7), do_archival=True)


def test_mem_erank_collapse_guardrail_stops_cleanly(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "iter19_v747.pt"
    _save_tiny_supervised_ckpt(ckpt_path, vocab_size=747)

    img_dir = tmp_path / "unlabeled_hw"
    img_dir.mkdir(parents=True, exist_ok=True)
    arr = (_make_staff_image_tensor(batch=1, h=128, w=128)[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).save(img_dir / "page_001.png")

    out_dir = tmp_path / "out_ssl"
    args = build_argparser().parse_args(
        [
            "--init-from",
            str(ckpt_path),
            "--image-dir",
            str(img_dir),
            "--out-dir",
            str(out_dir),
            "--steps",
            "3",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--max-dim",
            "128",
            "--no-multi-scale",
            "--optimizer",
            "adamw",
            "--device",
            "cpu",
            "--log-every",
            "1",
            "--erank-every",
            "1",
            "--min-mem-erank",
            "999.0",
            "--erank-collapse-patience",
            "1",
            "--erank-collapse-action",
            "stop",
            "--save-every",
            "0",
            "--save-every-minutes",
            "0",
        ]
    )

    summary = run_pretrain(args)
    assert summary["collapse_guard_triggered"] is True
    assert summary["stopped_early"] is True
    assert summary["last_step"] == 1
    assert summary["do_archival"] is False
    assert summary["vocab_size"] == 747
    assert (out_dir / "uni_omr_v2_ijepa_last.pt").is_file()
    log_data = json.loads((out_dir / "vjepa21_train_log.json").read_text(encoding="utf-8"))
    assert log_data["collapse_guard_triggered"] is True
    assert log_data["do_archival"] is False


def test_discover_unlabeled_images_multi_dir(tmp_path: Path) -> None:
    d1 = tmp_path / "rism_a"
    d2 = tmp_path / "rism_b"
    d1.mkdir()
    d2.mkdir()
    img = Image.fromarray(np.full((32, 32, 3), 220, dtype=np.uint8))
    img.save(d1 / "a.png")
    img.save(d2 / "b.jpg")

    found_csv = discover_unlabeled_images(f"{d1},{d2},{d1}")
    assert len(found_csv) == 2
    assert {p.name for p in found_csv} == {"a.png", "b.jpg"}


def main() -> int:
    test_two_training_steps_end_to_end()
    test_gram_anchoring_zero_then_nonzero()
    test_atomic_checkpoint_save_and_load()
    test_cli_run_pretrain_smoke()
    test_no_archival_double_aging_guard()
    print("ALL STANDALONE TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

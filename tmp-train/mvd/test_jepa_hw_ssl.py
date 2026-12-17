"""CPU-only unit tests for ``jepa_hw_ssl.py``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from jepa_hw_ssl import (  # noqa: E402
    IJEPAPredictor,
    JointSFTJEPAHead,
    PATH_DENYLIST,
    UnlabeledRealHWManifestLoader,
    anisotropic_staff_measure_mask,
    build_jepa_optimizer,
    compute_jepa_hw_ssl_loss,
    compute_jepa_vicreg_loss,
    load_jepa_checkpoint,
    save_jepa_checkpoint,
)
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


def test_jepa_head_exact_param_count_and_never_in_uniomr_net() -> None:
    head = JointSFTJEPAHead(d_model=768)
    total_params = sum(p.numel() for p in head.parameters())
    assert total_params == 1_183_488
    assert isinstance(head.predictor, IJEPAPredictor)
    assert isinstance(head.predictor, nn.Sequential)
    assert head.mask_token.shape == (1, 1, 768)

    # Confirm UniOMRv2Net itself never owns JointSFTJEPAHead / IJEPAPredictor / mask_token
    tiny_cfg = UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=1,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        vocab_size=32,
        n_register_tokens=2,
        n_bg_summary=2,
    )
    net = UniOMRv2Net(tiny_cfg)
    assert not any(
        "jepa" in name.lower() or "mask_token" in name.lower()
        for name, _ in net.named_parameters()
    )


def test_jepa_checkpoint_save_load_and_optimizer_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    head = JointSFTJEPAHead(d_model=64)
    opt = build_jepa_optimizer(head, lr=2e-4, weight_decay=0.05, beta2=0.95, fused=False)
    assert isinstance(opt, torch.optim.AdamW)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["betas"] == (0.9, 0.95)
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.05)
    assert opt.param_groups[1]["weight_decay"] == pytest.approx(0.0)

    x = torch.randn(2, 5, 64)
    loss = head(x).pow(2).mean() + head.mask_token.pow(2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    ckpt_path = tmp_path / "jepa_head.pt"
    saved = save_jepa_checkpoint(ckpt_path, head, optimizer=opt, step=17, extra={"iter": 36})
    assert saved.is_file()

    head_restored = JointSFTJEPAHead(d_model=64)
    opt_restored = build_jepa_optimizer(head_restored, lr=2e-4, weight_decay=0.05, beta2=0.95, fused=False)
    payload = load_jepa_checkpoint(ckpt_path, head_restored, optimizer=opt_restored)
    assert payload["step"] == 17
    assert payload["extra"]["iter"] == 36
    for p_orig, p_new in zip(head.parameters(), head_restored.parameters()):
        assert torch.equal(p_orig, p_new)

    head_from_ckpt, _ = JointSFTJEPAHead.from_checkpoint(ckpt_path)
    for p_orig, p_new in zip(head.parameters(), head_from_ckpt.parameters()):
        assert torch.equal(p_orig, p_new)


def test_anisotropic_staff_measure_mask_bounds_and_token_isolation() -> None:
    grid_hw = (32, 24)
    B, k_kept = 4, 97
    kept_idx = torch.stack(
        [torch.randperm(grid_hw[0] * grid_hw[1])[:k_kept] for _ in range(B)],
        dim=0,
    )
    mask1 = anisotropic_staff_measure_mask(grid_hw, kept_idx, mask_min=0.30, mask_max=0.50, rng=123)
    mask2 = anisotropic_staff_measure_mask(grid_hw, kept_idx, mask_min=0.30, mask_max=0.50, rng=123)
    assert mask1.dtype == torch.bool
    assert mask1.shape == (B, k_kept)
    assert torch.equal(mask1, mask2)

    for b in range(B):
        n_masked = int(mask1[b].sum().item())
        n_vis = int((~mask1[b]).sum().item())
        frac = n_masked / float(k_kept)
        assert n_masked >= 1
        assert n_vis >= 1
        assert 0.30 <= frac <= 0.50

    # Also test tiny edge case k_kept=2 and token isolation leaving register + bg_summary untouched
    tiny_idx = torch.tensor([[0, 5], [2, 9]], dtype=torch.long)
    tiny_mask = anisotropic_staff_measure_mask((4, 4), tiny_idx, mask_min=0.30, mask_max=0.50, rng=7)
    assert tiny_mask.shape == (2, 2)
    assert torch.all(tiny_mask.sum(dim=1) == 1)

    head = JointSFTJEPAHead(d_model=16)
    n_reg, n_bg = 4, 3
    tokens = torch.randn(2, n_reg + 2 + n_bg, 16)
    masked_tokens = head.apply_mask_token(tokens, tiny_mask, fg_offset=n_reg)
    assert torch.equal(masked_tokens[:, :n_reg, :], tokens[:, :n_reg, :])
    assert torch.equal(masked_tokens[:, n_reg + 2 :, :], tokens[:, n_reg + 2 :, :])


def test_vis_anchor_breaks_orthogonal_rotation_drift() -> None:
    torch.manual_seed(11)
    B, K, D = 2, 24, 32
    head = JointSFTJEPAHead(d_model=D)
    kept_idx = torch.stack([torch.arange(K), torch.arange(K)], dim=0)
    fg_mask = anisotropic_staff_measure_mask((6, 8), kept_idx, rng=5)

    mem_ema = torch.randn(B, K, D)
    # Random orthogonal matrix Q in O(D): Q^T Q = I
    q_mat, _ = torch.linalg.qr(torch.randn(D, D))
    mem_rotated = mem_ema @ q_mat

    out_same = compute_jepa_hw_ssl_loss(head, mem_ema.clone(), mem_ema, fg_mask)
    assert out_same["jepa_vis_l2_loss"].item() == pytest.approx(0.0, abs=1e-7)

    out_rot = compute_jepa_hw_ssl_loss(head, mem_rotated, mem_ema, fg_mask)
    assert out_rot["jepa_vis_l2_loss"].item() > 0.05


def test_vicreg_nonzero_gradient_on_collapsed_std() -> None:
    torch.manual_seed(3)
    # Collapse channel std well below gamma=1.0
    z_collapsed = (torch.randn(2, 32, 48) * 0.05).requires_grad_(True)
    loss = compute_jepa_vicreg_loss(z_collapsed, var_weight=0.10, cov_weight=0.004, gamma=1.0)
    assert loss.item() > 0.0
    loss.backward()
    assert z_collapsed.grad is not None
    assert z_collapsed.grad.abs().sum().item() > 0.0


def test_full_forward_backward_grad_flow_student_head_vs_zero_ema() -> None:
    torch.manual_seed(9)
    B, K, D = 2, 30, 48
    n_bg = 4
    head = JointSFTJEPAHead(d_model=D)
    kept_idx = torch.stack([torch.arange(K), torch.arange(K)], dim=0)
    fg_mask = anisotropic_staff_measure_mask((8, 8), kept_idx, rng=19)

    mem_student = torch.randn(B, K + n_bg, D, requires_grad=True)
    mem_ema = torch.randn(B, K + n_bg, D, requires_grad=True)

    # Also test optional Stroke-HOG branch
    images = torch.rand(B, 3, 32, 32)
    stroke_hog_pred = torch.randn(B, 8, 8, 8, requires_grad=True)

    out = compute_jepa_hw_ssl_loss(
        head,
        mem_student,
        mem_ema,
        fg_mask,
        vis_anchor_weight=0.15,
        vicreg_var_weight=0.10,
        vicreg_cov_weight=0.004,
        stroke_hog_pred=stroke_hog_pred,
        images=images,
        stroke_hog_weight=0.05,
    )
    assert set(out.keys()) == {
        "loss",
        "jepa_masked_loss",
        "jepa_vis_l2_loss",
        "jepa_vicreg_loss",
        "stroke_hog_loss",
    }
    assert out["stroke_hog_loss"].item() > 0.0
    out["loss"].backward()

    # Gradients flow into jepa_head.predictor, mem_student foreground, and stroke_hog_pred
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in head.predictor.parameters())
    assert mem_student.grad is not None
    assert mem_student.grad[:, :K, :].abs().sum().item() > 0.0
    # Trailing n_bg_summary tokens are untouched by JEPA loss
    assert mem_student.grad[:, K:, :].abs().sum().item() == pytest.approx(0.0, abs=1e-7)
    assert stroke_hog_pred.grad is not None and stroke_hog_pred.grad.abs().sum().item() > 0.0
    # Zero gradient into mem_ema
    assert mem_ema.grad is None


def test_unlabeled_real_hw_manifest_loader_paths_denylist_and_sampling(tmp_path: Path) -> None:
    sub_dir = tmp_path / "rism_hw"
    img_dir = sub_dir / "images"
    img_dir.mkdir(parents=True)

    p1 = img_dir / "page_01.png"
    p2 = img_dir / "page_02.jpg"
    Image.new("RGB", (310, 215), color=(240, 235, 220)).save(p1)
    Image.new("RGB", (190, 260), color=(230, 225, 210)).save(p2)

    # Create mock files inside denylisted paths too, to ensure rejection isn't just missing-file
    for bad_sub in ("northstar", "suite31", "gate20", "cvc-muscima", "muscima++", "openewld", "jazzmus", "freischutz", "dme-mozart"):
        bad_dir = tmp_path / bad_sub
        bad_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64)).save(bad_dir / "bad.png")

    m1 = sub_dir / "manifest_a.jsonl"
    m2 = tmp_path / "manifest_b.jsonl"

    rows_m1 = [
        {"image_path": "images/page_01.png", "license": "PDM 1.0", "source": "rism-de"},
        {"image_path": str((tmp_path / "northstar" / "bad.png")), "license": "CC0-1.0"},
        {"image_path": str((tmp_path / "suite31" / "bad.png")), "license": "CC0-1.0"},
        {"image_path": str((tmp_path / "gate20" / "bad.png")), "license": "CC0-1.0"},
        {"image_path": str((tmp_path / "cvc-muscima" / "bad.png")), "license": "CC-BY-4.0"},
        {"image_path": str((tmp_path / "muscima++" / "bad.png")), "license": "CC-BY-4.0"},
        {"image_path": str((tmp_path / "openewld" / "bad.png")), "license": "CC0-1.0"},
        {"image_path": str((tmp_path / "jazzmus" / "bad.png")), "license": "CC0-1.0"},
        {"image_path": str((tmp_path / "freischutz" / "bad.png")), "license": "CC0-1.0"},
        {"image_path": str((tmp_path / "dme-mozart" / "bad.png")), "license": "CC0-1.0"},
        {"image": "images/page_01.png", "license": "CC-BY-NC-4.0"},  # NC license rejected
    ]
    rows_m2 = [
        {"image": str(p2), "license_spdx": "CC0-1.0", "commercial_use_allowed": True},
        {"image": str(p2), "license_spdx": "MIT", "commercial_use_allowed": False},
    ]
    m1.write_text("\n".join(json.dumps(r) for r in rows_m1) + "\n", encoding="utf-8")
    m2.write_text("\n".join(json.dumps(r) for r in rows_m2) + "\n", encoding="utf-8")

    # Comma-separated manifest loading
    loader_a = UnlabeledRealHWManifestLoader(f"{m1}, {m2}", max_dim=192, seed=42)
    loader_b = UnlabeledRealHWManifestLoader(f"{m1}, {m2}", max_dim=192, seed=42)

    assert len(loader_a) == 2
    assert loader_a.rejected_counts["denylist"] == 9
    assert loader_a.rejected_counts["license"] == 2
    loaded_paths = {rec["image_path"] for rec in loader_a.records}
    assert loaded_paths == {p1.resolve(), p2.resolve()}

    batch_a, paths_a = loader_a.sample_batch(2, return_paths=True)
    batch_b, paths_b = loader_b.sample_batch(2, return_paths=True)
    assert paths_a == paths_b
    assert torch.equal(batch_a, batch_b)
    assert batch_a.shape[0] == 2 and batch_a.shape[1] == 3
    assert batch_a.shape[2] <= 192 and batch_a.shape[3] <= 192
    assert batch_a.shape[2] % 16 == 0 and batch_a.shape[3] % 16 == 0

    # Denylisted manifest filename itself must raise ValueError
    bad_manifest = tmp_path / "northstar_eval.jsonl"
    bad_manifest.write_text(json.dumps({"image": str(p1), "license": "CC0-1.0"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="PATH_DENYLIST"):
        UnlabeledRealHWManifestLoader(bad_manifest)

    # Verify all required denylist keywords are present
    for kw in ("northstar", "suite31", "gate20", "openewld", "jazzmus", "freischutz", "dme-mozart", "cvc-muscima", "muscima++"):
        assert kw in PATH_DENYLIST

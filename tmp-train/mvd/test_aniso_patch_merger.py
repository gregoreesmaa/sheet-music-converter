"""CPU unit tests for EXP-ARCH-02: Opt-In Anisotropic PatchMerger1x2 (/8 x /16)
with Zero-Shock Warm-Start from PatchMerger2x2 checkpoints.
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import eval_uni_suite31  # noqa: E402
import train_uni_v2  # noqa: E402
import uni_omr_v2  # noqa: E402
from uni_omr_v2 import (  # noqa: E402
    InkTokenRouterV2,
    PatchMerger1x2,
    PatchMerger2x2,
    UniOMRv2Config,
    UniOMRv2Net,
    warm_start_from_v265_checkpoint,
    warm_start_patch_merger_2x2_to_1x2,
)


def _tiny_cfg(**overrides) -> UniOMRv2Config:
    params = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=32,
        max_mem_tokens=256,
        mtp_k=2,
        use_yoco_cla=True,
        yoco_cross_banks=(0,),
        yoco_cross_kv_heads=4,
        yoco_self_kv_heads=2,
        use_resformer_v_res=True,
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        coord_dim=16,
        coord_mlp_hidden=32,
        coord_n_freqs=8,
        use_sys_y_aux=True,
        use_sys_count_aux=True,
        use_staff_seg_aux=True,
        use_stroke_hog_head=False,
        n_register_tokens=4,
        rope_jitter=0.0,
        dropout=0.0,
    )
    params.update(overrides)
    return UniOMRv2Config(**params)


def test_default_2x2_mode_unchanged() -> None:
    """Default aniso_patch_merger=False keeps PatchMerger2x2 and (16, 16) router stride."""
    cfg = _tiny_cfg()
    assert cfg.aniso_patch_merger is False

    torch.manual_seed(42)
    model = UniOMRv2Net(cfg).eval()
    assert isinstance(model.encoder.patch_merger, PatchMerger2x2)
    assert model.encoder.router.patch_stride_hw == (16, 16)
    assert tuple(model.encoder.patch_merger.fc1.weight.shape) == (cfg.d_model, 4 * cfg.d_model)

    img = torch.rand(1, 3, 128, 192)
    with torch.no_grad():
        mem_levels, _, rinfo = model.encode_image(img, return_aux=False)
    assert rinfo["grid_hw"] == (8, 12)  # 128/16 x 192/16
    assert len(mem_levels) == 3
    assert mem_levels[-1].shape[-1] == cfg.d_model


@pytest.mark.parametrize("h,w", [(16, 24), (15, 23), (8, 16)])
def test_patch_merger_1x2_zero_shock_parity_on_vertically_constant_input(h: int, w: int) -> None:
    """Summing top+bottom halves of PatchMerger2x2.fc1.weight gives exact parity (<1e-5)
    on vertically constant features for both even and odd spatial dimensions."""
    torch.manual_seed(123)
    d_model = 64
    pm2 = PatchMerger2x2(d_model).eval()
    pm1 = PatchMerger1x2(d_model).eval()

    with torch.no_grad():
        pm1.norm.weight.copy_(pm2.norm.weight)
        pm1.fc1.weight.copy_(warm_start_patch_merger_2x2_to_1x2(pm2.fc1.weight))
        pm1.fc2.weight.copy_(pm2.fc2.weight)

    # Construct vertically constant input across each 2-row block: row 2*r == row 2*r+1
    n_pairs = (h + 1) // 2
    base_rows = torch.randn(2, n_pairs, w, d_model)
    x = base_rows.repeat_interleave(2, dim=1)[:, :h, :, :].contiguous()

    with torch.no_grad():
        out2 = pm2(x)  # (B, ceil(h/2), ceil(w/2), D)
        out1 = pm1(x)  # (B, h, ceil(w/2), D)

    assert out1.shape == (2, h, (w + 1) // 2, d_model)
    assert out2.shape == (2, (h + 1) // 2, (w + 1) // 2, d_model)

    # Every row r in out1 must match row r//2 in out2
    expected = out2.repeat_interleave(2, dim=1)[:, :h, :, :]
    max_diff = (out1 - expected).abs().max().item()
    assert max_diff < 1e-5, f"Expected < 1e-5 parity on vertically constant input, got {max_diff:.3e}"


def test_aniso_1x2_full_page_grid_and_forward_backward() -> None:
    """1x2 mode doubles vertical token grid H_tok on [1, 3, 1024, 1536] and passes forward+backward."""
    cfg_2x2 = _tiny_cfg(aniso_patch_merger=False, max_mem_tokens=256)
    cfg_1x2 = _tiny_cfg(aniso_patch_merger=True, max_mem_tokens=256)

    m2 = UniOMRv2Net(cfg_2x2).eval()
    m1 = UniOMRv2Net(cfg_1x2).train()
    assert isinstance(m1.encoder.patch_merger, PatchMerger1x2)
    assert m1.encoder.router.patch_stride_hw == (8, 16)

    # Full-page tensor [1, 3, 1024, 1536]:
    # 2x2 -> (1024/16, 1536/16) = (64, 96)
    # 1x2 -> (1024/8, 1536/16)  = (128, 96)  (exact 2x vertical tokens/staff)
    img = torch.rand(1, 3, 1024, 1536)
    with torch.no_grad():
        _, _, rinfo_2x2 = m2.encode_image(img, return_aux=False)
        _, _, rinfo_1x2 = m1.encode_image(img, return_aux=False)

    assert rinfo_2x2["grid_hw"] == (64, 96)
    assert rinfo_1x2["grid_hw"] == (128, 96)
    assert rinfo_1x2["grid_hw"][0] == 2 * rinfo_2x2["grid_hw"][0]
    assert rinfo_1x2["grid_hw"][1] == rinfo_2x2["grid_hw"][1]
    assert rinfo_1x2["n_out"] <= cfg_1x2.max_mem_tokens

    # Full forward + backward pass (including CoordKey, YOCO-CLA, SysYHead, SysCountHead, StaffSegHead)
    # Use a compact image for fast CPU backward while exercising every module cleanly.
    img_tr = torch.rand(1, 3, 128, 192)
    bos = cfg_1x2.resolved_bos_id()
    eos = cfg_1x2.resolved_eos_id()
    sys_id = cfg_1x2.resolved_sys_id()
    dec_in = torch.tensor([[bos, sys_id, 5, 10, 15, sys_id, 20, 25]], dtype=torch.long)
    targets = torch.tensor([[sys_id, 5, 10, 15, sys_id, 20, 25, eos]], dtype=torch.long)

    out = m1(img_tr, dec_in, return_aux=True)
    assert out["router_info"]["grid_hw"] == (16, 12)  # 128/8 x 192/16
    assert out["logits"].shape == (1, dec_in.shape[1], cfg_1x2.vocab_size)
    assert out["sys_y_pred"].shape == (1, dec_in.shape[1])
    assert out["sys_count_pred"].shape == (1,)
    assert out["staff_seg_logits"] is not None

    loss = (
        torch.nn.functional.cross_entropy(out["logits"].reshape(-1, cfg_1x2.vocab_size), targets.reshape(-1))
        + 0.1 * out["sys_y_pred"].mean()
        + 0.1 * out["sys_count_pred"].mean()
        + 0.1 * out["staff_seg_logits"].mean()
    )
    loss.backward()

    grad_count = 0
    for name, p in m1.named_parameters():
        if p.grad is not None:
            grad_count += 1
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"
    assert grad_count > 0
    assert m1.encoder.patch_merger.fc1.weight.grad is not None
    assert m1.encoder.patch_merger.fc1.weight.grad.abs().sum().item() > 0.0


def test_router_ink_gate_aligns_bottom_half_at_8x16_stride() -> None:
    """Regression test: InkTokenRouterV2 with patch_stride_hw=(8, 16) must NOT zero-pad
    the bottom half of the image when h_p = H/8 (unlike hardcoded 16*h_p)."""
    img = torch.ones(1, 3, 128, 192)
    # Place dark ink strictly in bottom half: y in [104, 112) -> row 13 at /8 stride, x in [128, 144) -> col 8 at /16
    img[:, :, 105:111, 130:142] = 0.0

    ink_grid, paper_gate, eff_paper = InkTokenRouterV2._compute_ink_and_paper_gate(
        img, h_p=16, w_p=12, patch_stride_hw=(8, 16)
    )
    assert ink_grid.shape == (1, 1, 16, 12)
    assert bool(eff_paper[0, 0, 13, 8].item()) is True
    assert ink_grid[0, 0, 13, 8].item() > 0.25, f"Expected ink at /8x/16 cell (13, 8), got {ink_grid[0, 0, 13, 8].item()}"
    assert ink_grid[0, 0, 2, 2].item() < 0.05, "Expected blank paper at (2, 2)"


def test_zero_shock_warm_start_2x2_ckpt_into_1x2_model(tmp_path: Path) -> None:
    """Loading a 2x2 checkpoint into a 1x2 model via load_v2_checkpoint succeeds with
    0 missing/unexpected/shape_skipped keys and exact (<1e-5) parity on vertically constant inputs."""
    torch.manual_seed(777)
    cfg_2x2 = _tiny_cfg(aniso_patch_merger=False)
    cfg_1x2 = _tiny_cfg(aniso_patch_merger=True)

    m_2x2 = UniOMRv2Net(cfg_2x2).eval()
    ckpt_path = tmp_path / "ckpt_2x2.pt"
    torch.save(
        {
            "arch": "uni_omr_v2",
            "cfg": asdict(cfg_2x2),
            "model": m_2x2.state_dict(),
            "step": 100,
        },
        ckpt_path,
    )

    m_1x2 = UniOMRv2Net(cfg_1x2).eval()
    meta = train_uni_v2.load_v2_checkpoint(m_1x2, ckpt_path, encoder_only=False)
    assert meta["missing_keys"] == []
    assert meta["unexpected_keys"] == []
    assert meta["shape_skipped"] == []
    assert len(meta["patch_merger_projected"]) == 1
    assert "encoder.patch_merger.fc1.weight" in meta["patch_merger_projected"][0]

    # Verify exact parity on vertically constant input through encoder.patch_merger
    base = torch.randn(1, 8, 24, cfg_2x2.d_model)
    x_const = base.repeat_interleave(2, dim=1)  # (1, 16, 24, D)
    with torch.no_grad():
        y2 = m_2x2.encoder.patch_merger(x_const)  # (1, 8, 12, D)
        y1 = m_1x2.encoder.patch_merger(x_const)  # (1, 16, 12, D)
    max_diff = (y1 - y2.repeat_interleave(2, dim=1)).abs().max().item()
    assert max_diff < 1e-5, f"Warm-started PatchMerger1x2 parity diff={max_diff:.3e} >= 1e-5"

    # Also verify eval_uni_suite31.load_uni_checkpoint(..., aniso_patch_merger=True)
    m_eval, cfg_eval, eval_meta = eval_uni_suite31.load_uni_checkpoint(
        ckpt_path, device=torch.device("cpu"), aniso_patch_merger=True
    )
    assert cfg_eval.aniso_patch_merger is True
    assert isinstance(m_eval.encoder.patch_merger, PatchMerger1x2)
    assert eval_meta["missing_keys"] == []
    assert eval_meta["unexpected_keys"] == []
    with torch.no_grad():
        y_eval = m_eval.encoder.patch_merger(x_const)
    assert (y_eval - y1).abs().max().item() < 1e-6


def test_warm_start_from_v265_checkpoint_projects_patch_merger(tmp_path: Path) -> None:
    """Cross-vocab warm_start_from_v265_checkpoint also projects 2x2 -> 1x2 cleanly."""
    import bekern_full

    torch.manual_seed(99)
    cfg_old = _tiny_cfg(aniso_patch_merger=False, vocab_size=bekern_full.LEGACY_VOCAB_SIZE)
    cfg_new = _tiny_cfg(
        aniso_patch_merger=True,
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        pad_id=bekern_full.PAD_ID,
        bos_id=bekern_full.BOS_ID,
        eos_id=bekern_full.EOS_ID,
        sys_id=bekern_full.SYS_ID,
        music_vocab_end=bekern_full.MUSIC_VOCAB_END,
    )
    m_old = UniOMRv2Net(cfg_old).eval()
    m_new = UniOMRv2Net(cfg_new).eval()
    info = warm_start_from_v265_checkpoint(m_new, {"model": m_old.state_dict()})
    assert len(info["patch_merger_projected"]) == 1
    assert info["shape_skipped"] == []

    base = torch.randn(1, 6, 16, cfg_old.d_model)
    x_const = base.repeat_interleave(2, dim=1)
    with torch.no_grad():
        y_old = m_old.encoder.patch_merger(x_const)
        y_new = m_new.encoder.patch_merger(x_const)
    assert (y_new - y_old.repeat_interleave(2, dim=1)).abs().max().item() < 1e-5


def test_cli_flags_aniso_patch_merger() -> None:
    """--aniso-patch-merger defaults to False and sets True in train_uni_v2 and eval_uni_suite31."""
    tr_parser = train_uni_v2.build_arg_parser()
    assert tr_parser.parse_args([]).aniso_patch_merger is False
    assert tr_parser.parse_args(["--aniso-patch-merger"]).aniso_patch_merger is True

    ev_parser = eval_uni_suite31.build_arg_parser()
    assert ev_parser.parse_args(["--ckpt", "dummy.pt"]).aniso_patch_merger is False
    assert ev_parser.parse_args(["--ckpt", "dummy.pt", "--aniso-patch-merger"]).aniso_patch_merger is True

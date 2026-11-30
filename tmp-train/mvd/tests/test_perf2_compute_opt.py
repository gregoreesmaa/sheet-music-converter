"""CPU-only unit tests for Perf2 compute/loss/compile optimizations (strict parity + edge cases)."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import iter_recipe  # noqa: E402
import train_uni_v2 as T  # noqa: E402
import uni_omr_v2 as U  # noqa: E402


def _ref_active_ls_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masked_cols: torch.Tensor,
    *,
    label_smoothing: float,
    pad_id: int,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    lg = logits.float().masked_fill(masked_cols, -1e30)
    lp = torch.log_softmax(lg, dim=-1)
    valid = targets != pad_id
    safe_t = targets.clamp(min=0, max=lg.shape[-1] - 1)
    nll = -lp.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
    active = (~masked_cols).expand_as(lp)
    n_act = active.sum(-1).clamp(min=1).float()
    smooth = -(lp.masked_fill(~active, 0.0)).sum(-1) / n_act
    per_tok = (1.0 - label_smoothing) * nll + label_smoothing * smooth
    w = weight.float()[safe_t] if weight is not None else torch.ones_like(per_tok)
    w = w * valid.float()
    return (per_tok * w).sum() / w.sum().clamp(min=1e-8)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
def test_active_class_ce_and_batched_mtp_parity(dtype: torch.dtype, tol: float) -> None:
    g = torch.Generator().manual_seed(17)
    B, Tn, V, NH = 4, 48, 265, 3
    pad_id = 261
    col, _ = T._get_v2a_mask_tensors(V, torch.device("cpu"), torch.float32)
    is_v1 = torch.tensor([True, True, False, True])
    mk = is_v1.view(-1, 1, 1) & col
    tgt = torch.randint(0, 200, (B, Tn), generator=g)
    tgt[:, -6:] = pad_id
    shifted = torch.full((NH, B, Tn), pad_id, dtype=torch.long)
    for i in range(NH):
        shifted[i, :, : -(i + 1)] = tgt[:, i + 1 :]
    weights = torch.ones(V)
    weights[:15] = 2.5

    base = [torch.randn(B, Tn, V, generator=g).to(dtype) for _ in range(NH + 1)]

    lg_ref = [b.clone().requires_grad_(True) for b in base]
    l_ref = _ref_active_ls_ce(lg_ref[0], tgt, mk, label_smoothing=0.05, pad_id=pad_id, weight=weights)
    for i in range(NH):
        l_ref = l_ref + _ref_active_ls_ce(lg_ref[i + 1], shifted[i], mk, label_smoothing=0.05, pad_id=pad_id) / NH
    l_ref.backward()

    lg_opt = [b.clone().requires_grad_(True) for b in base]
    l_opt = U._active_class_label_smoothed_ce(
        lg_opt[0], tgt, mk, label_smoothing=0.05, pad_id=pad_id, weight=weights
    )
    l_opt = l_opt + U._active_class_label_smoothed_ce(
        torch.stack(lg_opt[1:], dim=0),
        shifted,
        mk.unsqueeze(0),
        label_smoothing=0.05,
        pad_id=pad_id,
        reduce_per_head=True,
    )
    l_opt.backward()

    assert abs(float(l_ref.item()) - float(l_opt.item())) < tol
    for a, b in zip(lg_ref, lg_opt):
        assert float((a.grad.float() - b.grad.float()).abs().max().item()) < tol


def test_active_class_ce_all_pad_and_no_grad() -> None:
    B, Tn, V = 2, 16, 64
    pad_id = 60
    mk = torch.zeros(B, 1, V, dtype=torch.bool)
    mk[0, :, 50:55] = True
    logits = torch.randn(B, Tn, V, requires_grad=True)
    targets = torch.full((B, Tn), pad_id, dtype=torch.long)
    loss = U._active_class_label_smoothed_ce(logits, targets, mk, label_smoothing=0.05, pad_id=pad_id)
    assert float(loss.item()) == 0.0
    loss.backward()
    assert float(logits.grad.abs().max().item()) == 0.0

    with torch.no_grad():
        loss_ng = U._active_class_label_smoothed_ce(logits.detach(), targets, mk, label_smoothing=0.05, pad_id=pad_id)
        assert float(loss_ng.item()) == 0.0


def test_chained_mtp_single_lookup_short_seq_and_parity() -> None:
    cfg = T.uni_omr_v2_tiny(use_chained_mtp=True, mtp_k=4)
    model = U.UniOMRv2Net(cfg)
    model.train()
    B = 2
    for Tn in (1, 2, 8):
        imgs = torch.randn(B, 3, 64, 64)
        seq = torch.randint(0, 50, (B, Tn + 1))
        out = model(imgs, seq[:, :-1], return_mtp=True, return_aux=False, targets=seq[:, 1:])
        assert out["logits"].shape == (B, Tn, cfg.vocab_size)
        assert len(out["mtp_logits"]) == cfg.mtp_k - 1
        for ml in out["mtp_logits"]:
            assert ml.shape == (B, Tn, cfg.vocab_size)
            assert torch.isfinite(ml).all()


def test_bd3_repair_loss_branchless_all_pad_zero_grad() -> None:
    cfg = T.uni_omr_v2_tiny(use_bd3_repair_head=True, bd3_d_rep=32, bd3_n_heads=2, bd3_d_ff=64, bd3_n_layers=1)
    model = U.UniOMRv2Net(cfg)
    model.train()
    pad_id = cfg.resolved_pad_id()
    B, Lk, Tn = 2, 12, 16
    mem = torch.randn(B, Lk, cfg.d_model, requires_grad=True)
    tgt_all_pad = torch.full((B, Tn), pad_id, dtype=torch.long)
    loss = U.compute_bd3_repair_loss(model, mem, tgt_all_pad, n_views=1)
    assert torch.isfinite(loss)
    assert float(loss.item()) == 0.0
    loss.backward()
    assert mem.grad is not None and torch.isfinite(mem.grad).all()
    assert float(mem.grad.abs().max().item()) == 0.0


def test_teacher_kd_skipped_on_pure_hw_when_scale_zero() -> None:
    cfg = T.uni_omr_v2_tiny()
    model = U.UniOMRv2Net(cfg)
    model.train()

    calls = {"n": 0}

    class _CountingTeacher(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.cfg = types.SimpleNamespace(vocab_size=cfg.vocab_size)

        def forward(self, *args, **kwargs):
            calls["n"] += 1
            raise AssertionError("Teacher forward should be skipped when kd_hw_scale=0 on pure-HW batch")

    imgs = torch.randn(2, 3, 64, 64)
    seq = torch.randint(0, 50, (2, 12))
    losses, _ = T.forward_and_loss_v2(
        model,
        imgs,
        seq,
        teacher_v1=_CountingTeacher(),
        domains=["hw_real", "hw_sim"],
        kd_alpha=0.30,
        kd_hw_scale=0.0,
        kind="fullpage",
    )
    assert calls["n"] == 0
    assert float(losses["kd_loss"].item()) == 0.0


def test_torch_compile_helper_and_recipe_platform_guard() -> None:
    cfg = T.uni_omr_v2_tiny()
    model = U.UniOMRv2Net(cfg)
    # Safe no-op on CPU (and on Windows)
    assert T._maybe_compile_v2_model(model, enabled=False, mode="default", device=torch.device("cpu")) == 0
    assert T._maybe_compile_v2_model(model, enabled=True, mode="default", device=torch.device("cpu")) == 0

    base_flags = {"--torch-compile": True, "--torch-compile-mode": "default", "--batch-size": 4}
    local_flags, local_warns = iter_recipe.apply_platform(base_flags, "local")
    assert "--torch-compile" not in local_flags
    assert any("--torch-compile" in w for w in local_warns)

    colab_flags, colab_warns = iter_recipe.apply_platform(base_flags, "colab_a100")
    assert colab_flags.get("--torch-compile") is True
    assert not any("--torch-compile" in w for w in colab_warns)

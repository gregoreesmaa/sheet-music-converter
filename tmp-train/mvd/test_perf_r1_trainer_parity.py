"""CPU-only parity and unit tests for PerfImpl-R1-C trainer optimizations in train_uni_v2.py.

Covers:
  1. BatchedMuon.step() exact numerical parity vs pre-optimization reference (max_abs_diff <= 1e-6).
  2. Async checkpoint save/reload parity & snapshot isolation (latest, EMA latest, EMA milestones).
  3. Windows vs Linux gating for periodic torch.cuda.empty_cache() threshold.
  4. Full-page eval batch cap scaling by GPU VRAM.
  5. Expanded _maybe_compile_v2_model submodule targets and backbone dynamic flag.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import pytest
import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import train_uni_v2 as tv2  # noqa: E402
from uni_omr import GPUEmaShadow  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


# ---------------------------------------------------------------------------
# 1. BatchedMuon.step() exact numerical parity vs pre-R1 reference
# ---------------------------------------------------------------------------


def _reference_batched_muon_step(
    params: List[torch.nn.Parameter],
    state: Dict[int, torch.Tensor],
    *,
    lr: float,
    wd: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
    eps: float = 1e-7,
    ns_steps: int = 5,
    adjust_lr_fn: str = "match_rms_adamw",
) -> None:
    """Pre-optimization reference BatchedMuon.step() (per-bucket foreach + contiguous + FP32 cast)."""
    a, b, c = ns_coefficients
    buckets: Dict[
        Tuple[Tuple[int, int], torch.dtype, torch.device],
        Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]],
    ] = {}
    with torch.no_grad():
        for idx, p in enumerate(params):
            g = p.grad
            if g is None:
                continue
            buf = state.get(idx)
            if buf is None:
                buf = torch.zeros_like(p)
                state[idx] = buf
            key = ((int(p.shape[0]), int(p.shape[1])), p.dtype, p.device)
            if key not in buckets:
                buckets[key] = ([p], [g], [buf])
            else:
                buckets[key][0].append(p)
                buckets[key][1].append(g)
                buckets[key][2].append(buf)

        for (shape_hw, p_dtype, _), (ps, gs, bufs) in buckets.items():
            torch._foreach_lerp_(bufs, gs, 1.0 - momentum)
            if nesterov:
                updates = torch._foreach_lerp(gs, bufs, momentum)
            else:
                updates = bufs

            x = torch.stack(updates, dim=0).to(torch.bfloat16)
            transposed = shape_hw[0] > shape_hw[1]
            if transposed:
                x = x.transpose(1, 2).contiguous()
            norms = x.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            x.div_(norms)
            for _ in range(ns_steps):
                gram = torch.bmm(x, x.transpose(1, 2))
                gram_upd = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                x = torch.baddbmm(x, gram_upd, x, beta=a, alpha=1.0)
            if transposed:
                x = x.transpose(1, 2)

            ortho_list = list(x.to(p_dtype).unbind(0))
            adj_lr = tv2._muon_adjust_lr(lr, adjust_lr_fn, ps[0].shape)
            if wd != 0.0:
                torch._foreach_mul_(ps, 1.0 - lr * wd)
            torch._foreach_add_(ps, ortho_list, alpha=-adj_lr)


@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("weight_decay", [0.0, 0.01])
def test_batched_muon_step_parity_vs_reference(nesterov: bool, weight_decay: float) -> None:
    torch.manual_seed(1234)
    # Mix tall (transposed), wide, and square 2D shapes across multiple buckets
    shapes = [(16, 8), (16, 8), (8, 16), (8, 16), (12, 12), (12, 12), (24, 6)]
    p_opt = [nn.Parameter(torch.randn(r, c, dtype=torch.float32)) for r, c in shapes]
    p_ref = [nn.Parameter(p.detach().clone()) for p in p_opt]

    opt = tv2.BatchedMuon(
        p_opt,
        lr=2e-3,
        weight_decay=weight_decay,
        momentum=0.95,
        nesterov=nesterov,
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
        compile_ns=False,
    )
    ref_state: Dict[int, torch.Tensor] = {}

    for step_idx in range(4):
        torch.manual_seed(9000 + step_idx)
        for po, pr in zip(p_opt, p_ref):
            g = torch.randn_like(po)
            po.grad = g.clone()
            pr.grad = g.clone()

        opt.step()
        _reference_batched_muon_step(
            p_ref,
            ref_state,
            lr=2e-3,
            wd=weight_decay,
            momentum=0.95,
            nesterov=nesterov,
            ns_steps=5,
            adjust_lr_fn="match_rms_adamw",
        )

    max_diff = max((po.detach() - pr.detach()).abs().max().item() for po, pr in zip(p_opt, p_ref))
    assert max_diff <= 1e-6, f"BatchedMuon parity drifted: max_abs_diff={max_diff}"

    # Verify momentum buffers match too
    for idx, po in enumerate(p_opt):
        buf_diff = (opt.state[po]["momentum_buffer"] - ref_state[idx]).abs().max().item()
        assert buf_diff <= 1e-6, f"Momentum buffer parity drifted at param {idx}: {buf_diff}"


def test_batched_muon_compile_ns_flag_safe_on_cpu() -> None:
    p = [nn.Parameter(torch.randn(8, 8))]
    p[0].grad = torch.randn_like(p[0])
    opt = tv2.BatchedMuon(p, lr=1e-3, compile_ns=True)
    opt.step()
    assert torch.isfinite(p[0]).all()


# ---------------------------------------------------------------------------
# 2. Async checkpoint save/reload parity & snapshot isolation
# ---------------------------------------------------------------------------


def _tiny_v2_cfg() -> UniOMRv2Config:
    return UniOMRv2Config(
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=1,
        ffn_mult=2.0,
        vocab_size=64,
        backbone_channels=(16, 24, 32, 32),
        backbone_blocks=(1, 1, 1, 1),
        mtp_k=2,
    )


def test_async_latest_and_milestone_checkpoint_reload_parity(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = _tiny_v2_cfg()
    model = UniOMRv2Net(cfg)
    gpu_ema = GPUEmaShadow(model, decay=0.99, update_every=1)
    opt = tv2.build_optimizer_v2(model, optimizer_name="adamw", lr=1e-3, device_type="cpu")

    # Capture ground-truth pre-mutation weights
    expected_model = {k: v.detach().clone() for k, v in model.state_dict().items()}
    expected_ema = {k: v.detach().clone() for k, v in gpu_ema.shadow.items()}

    with ThreadPoolExecutor(max_workers=1) as ex:
        lp, lp_payload, ep, ep_payload = tv2.prepare_v2_latest_payloads(
            out_dir=tmp_path,
            model=model,
            cfg=cfg,
            step=100,
            best_val_ser=0.12,
            gpu_ema=gpu_ema,
            best_ema_ser=0.10,
            opt=opt,
            copy_cpu_tensors=True,
            preset="tiny",
        )
        mp, mp_payload = tv2.prepare_v2_ema_milestone_payload(
            out_dir=tmp_path,
            model=model,
            cfg=cfg,
            step=100,
            gpu_ema=gpu_ema,
            best_ema_ser=0.10,
            zero_pad_step=True,
            copy_cpu_tensors=True,
            preset="tiny",
        )
        assert mp is not None and mp_payload is not None

        # Mutate live model & EMA tensors BEFORE background serialization finishes
        # to guarantee CPU snapshots are completely isolated.
        with torch.no_grad():
            for p in model.parameters():
                p.add_(100.0)
            for v in gpu_ema.shadow.values():
                if v.is_floating_point():
                    v.add_(-50.0)

        f1 = ex.submit(tv2._write_v2_latest_payloads, lp, lp_payload, ep, ep_payload)
        f2 = ex.submit(tv2._write_v2_ema_milestone_payload, tmp_path, mp, mp_payload, 0, None)
        f1.result()
        f2.result()

    assert lp.is_file()
    assert ep is not None and ep.is_file()
    assert mp.is_file() and mp.name == "uni_omr_v2_ema_step000100.pt"

    loaded_latest = torch.load(str(lp), map_location="cpu", weights_only=False)
    loaded_ema = torch.load(str(ep), map_location="cpu", weights_only=False)
    loaded_mile = torch.load(str(mp), map_location="cpu", weights_only=False)

    assert loaded_latest["step"] == 100
    for k, exp_v in expected_model.items():
        assert torch.equal(loaded_latest["model"][k], exp_v), f"latest mismatch on {k}"
    for k, exp_v in expected_ema.items():
        assert torch.equal(loaded_ema["model"][k], exp_v), f"ema_latest mismatch on {k}"
        assert torch.equal(loaded_mile["model"][k], exp_v), f"milestone mismatch on {k}"


def test_async_milestone_pruning_respects_protected_steps(tmp_path: Path) -> None:
    cfg = _tiny_v2_cfg()
    model = UniOMRv2Net(cfg)
    gpu_ema = GPUEmaShadow(model, decay=0.99, update_every=1)

    for s in (1000, 2000, 3000, 4000):
        mp, mp_payload = tv2.prepare_v2_ema_milestone_payload(
            tmp_path,
            model,
            cfg,
            step=s,
            gpu_ema=gpu_ema,
            zero_pad_step=False,
            copy_cpu_tensors=True,
        )
        assert mp is not None and mp_payload is not None
        tv2._write_v2_ema_milestone_payload(
            tmp_path,
            mp,
            mp_payload,
            keep_last=2,
            protected_steps={1000},
        )

    names = sorted(p.name for p in tmp_path.glob("uni_omr_v2_ema_step*.pt"))
    assert names == [
        "uni_omr_v2_ema_step1000.pt",
        "uni_omr_v2_ema_step3000.pt",
        "uni_omr_v2_ema_step4000.pt",
    ]


# ---------------------------------------------------------------------------
# 3. empty_cache Windows vs Linux gating
# ---------------------------------------------------------------------------


def test_empty_cache_threshold_windows_vs_linux() -> None:
    gib = 1024 ** 3
    cuda_dev = torch.device("cuda", 0)
    cpu_dev = torch.device("cpu")

    # Windows RTX 4080 SUPER (16 GiB): MUST remain active (86% of total VRAM)
    win_thresh = tv2._compute_empty_cache_threshold_bytes(
        cuda_dev, platform="win32", total_memory_bytes=16 * gib
    )
    assert win_thresh == int(0.86 * 16 * gib)
    assert win_thresh > 0

    # Linux (Colab A100/H100/L4): periodic empty_cache MUST be disabled (0)
    linux_thresh = tv2._compute_empty_cache_threshold_bytes(
        cuda_dev, platform="linux", total_memory_bytes=80 * gib
    )
    assert linux_thresh == 0

    # CPU: always 0 regardless of platform
    assert tv2._compute_empty_cache_threshold_bytes(cpu_dev, platform="win32") == 0
    assert tv2._compute_empty_cache_threshold_bytes(cpu_dev, platform="linux") == 0


# ---------------------------------------------------------------------------
# 4. Full-page eval batch cap scaling by GPU VRAM
# ---------------------------------------------------------------------------


def test_fullpage_eval_batch_cap_vram_scaling() -> None:
    gib = 1024 ** 3
    cuda_dev = torch.device("cuda", 0)
    cpu_dev = torch.device("cpu")

    assert tv2._fullpage_eval_batch_cap(cuda_dev, 8, total_memory_bytes=80 * gib) == 8
    assert tv2._fullpage_eval_batch_cap(cuda_dev, 6, total_memory_bytes=80 * gib) == 6
    assert tv2._fullpage_eval_batch_cap(cuda_dev, 8, total_memory_bytes=40 * gib) == 4
    assert tv2._fullpage_eval_batch_cap(cuda_dev, 8, total_memory_bytes=16 * gib) == 2
    assert tv2._fullpage_eval_batch_cap(cpu_dev, 8) == 2


# ---------------------------------------------------------------------------
# 5. Expanded _maybe_compile_v2_model targets & backbone dynamic flag
# ---------------------------------------------------------------------------


def test_maybe_compile_v2_model_targets_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _tiny_v2_cfg()
    model = UniOMRv2Net(cfg)

    compile_calls: List[Tuple[int, bool, str]] = []

    def _fake_compile(self: nn.Module, *args: Any, **kwargs: Any) -> None:
        compile_calls.append((id(self), bool(kwargs.get("dynamic", False)), str(kwargs.get("mode", ""))))

    monkeypatch.setattr(nn.Module, "compile", _fake_compile)

    # Guard 1: Windows MUST no-op
    monkeypatch.setattr(tv2.sys, "platform", "win32")
    assert tv2._maybe_compile_v2_model(model, enabled=True, mode="default", device=torch.device("cuda", 0)) == 0
    assert compile_calls == []

    # Guard 2: CPU MUST no-op
    monkeypatch.setattr(tv2.sys, "platform", "linux")
    assert tv2._maybe_compile_v2_model(model, enabled=True, mode="default", device=torch.device("cpu")) == 0
    assert compile_calls == []

    # Linux CUDA with fixed_hw_buckets=True -> backbone dynamic=False, all others dynamic=True
    n = tv2._maybe_compile_v2_model(
        model,
        enabled=True,
        mode="default",
        device=torch.device("cuda", 0),
        fixed_hw_buckets=True,
    )
    expected_other_ids = {
        *(id(x) for x in model.encoder.axial_layers),
        *(id(x) for x in model.encoder.global_layers),
        *(id(x) for x in model.dec_layers),
        id(model.encoder.patch_merger),
        id(model.stroke_hog_head),
        id(model.staff_seg_head),
        *(id(x) for x in model.deepstack_fusions),
        *(id(x) for x in model.mtp_heads),
    }
    assert n == 1 + len(expected_other_ids)
    by_id = {mid: dyn for mid, dyn, _ in compile_calls}
    assert by_id[id(model.backbone)] is False
    for mid in expected_other_ids:
        assert by_id[mid] is True

    # Linux CUDA with fixed_hw_buckets=False -> backbone dynamic=True
    compile_calls.clear()
    tv2._maybe_compile_v2_model(
        model,
        enabled=True,
        mode="reduce-overhead",
        device=torch.device("cuda", 0),
        fixed_hw_buckets=False,
    )
    by_id2 = {mid: dyn for mid, dyn, _ in compile_calls}
    assert by_id2[id(model.backbone)] is True

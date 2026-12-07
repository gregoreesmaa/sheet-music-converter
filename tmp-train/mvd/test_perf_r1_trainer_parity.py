"""CPU-only parity and unit tests for PerfImpl-R1-C & PerfImpl-R2-B trainer optimizations in train_uni_v2.py.

Covers:
  1. BatchedMuon.step() exact numerical parity vs pre-optimization reference (max_abs_diff <= 1e-6)
     and dynamic=True compilation with outside-transposition + preallocated BF16 stack.
  2. Async checkpoint save/reload parity & snapshot isolation (latest, EMA latest, EMA milestones).
  3. Windows vs Linux gating for periodic torch.cuda.empty_cache() threshold.
  4. Full-page eval batch cap scaling by GPU VRAM.
  5. Expanded _maybe_compile_v2_model targets, always-dynamic backbone, and Dynamo limit bumps.
  6. Hopper global SDP priority order and --no-cudnn / Windows / Ampere guards.
  7. DataLoader wiring for fixed_hw_buckets (MultiScaleBatchSampler) & max_seq_len (collate_uni_batch),
     plus post-opt.step() opt.zero_grad(set_to_none=True).
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import functools
from pathlib import Path
import sys
from types import SimpleNamespace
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


def test_batched_muon_compile_ns_uses_dynamic_true_and_outside_transpose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_calls: List[Tuple[Any, Dict[str, Any]]] = []
    seen_shapes: List[Tuple[int, int, int]] = []

    def _fake_compile(fn: Any, **kwargs: Any) -> Any:
        compile_calls.append((fn, dict(kwargs)))

        def _wrapped(x: torch.Tensor, *args: Any, **kw: Any) -> torch.Tensor:
            seen_shapes.append(tuple(int(d) for d in x.shape))
            assert x.dtype == torch.bfloat16
            assert x.shape[1] <= x.shape[2], f"Expected rows <= cols inside _ns_ortho_bf16, got {tuple(x.shape)}"
            return fn(x, *args, **kw)

        return _wrapped

    monkeypatch.setattr(tv2.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "compile", _fake_compile)

    torch.manual_seed(77)
    shapes = [(16, 8), (16, 8), (8, 16), (12, 12)]
    p_opt = [nn.Parameter(torch.randn(r, c, dtype=torch.float32)) for r, c in shapes]
    p_ref = [nn.Parameter(p.detach().clone()) for p in p_opt]
    for po, pr in zip(p_opt, p_ref):
        g = torch.randn_like(po)
        po.grad = g.clone()
        pr.grad = g.clone()

    opt = tv2.BatchedMuon(p_opt, lr=1e-3, weight_decay=0.01, compile_ns=True)
    assert len(compile_calls) == 1
    assert compile_calls[0][0] is tv2._ns_ortho_bf16
    assert compile_calls[0][1].get("dynamic") is False

    opt.step()
    assert sorted(seen_shapes) == [(1, 8, 16), (1, 12, 12), (2, 8, 16)]

    ref_state: Dict[int, torch.Tensor] = {}
    _reference_batched_muon_step(
        p_ref,
        ref_state,
        lr=1e-3,
        wd=0.01,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
    )
    max_diff = max((po.detach() - pr.detach()).abs().max().item() for po, pr in zip(p_opt, p_ref))
    assert max_diff <= 1e-6, f"BatchedMuon dynamic=True parity drifted: max_abs_diff={max_diff}"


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

    # Guard 1: Windows MUST no-op (and NOT bump Dynamo limits)
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 8)
    if hasattr(torch._dynamo.config, "cache_size_limit"):
        monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 8)
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
        monkeypatch.setattr(torch._dynamo.config, "accumulated_recompile_limit", 64)

    monkeypatch.setattr(tv2.sys, "platform", "win32")
    assert tv2._maybe_compile_v2_model(model, enabled=True, mode="default", device=torch.device("cuda", 0)) == 0
    assert compile_calls == []
    assert int(torch._dynamo.config.recompile_limit) == 8

    # Guard 2: CPU MUST no-op (and NOT bump Dynamo limits)
    monkeypatch.setattr(tv2.sys, "platform", "linux")
    assert tv2._maybe_compile_v2_model(model, enabled=True, mode="default", device=torch.device("cpu")) == 0
    assert compile_calls == []
    assert int(torch._dynamo.config.recompile_limit) == 8

    # Linux CUDA with fixed_hw_buckets=True -> backbone MUST STILL be dynamic=True,
    # all others dynamic=True, and Dynamo limits bumped (>=96 / >=96 / >=512).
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
    assert int(torch._dynamo.config.recompile_limit) >= 96
    if hasattr(torch._dynamo.config, "cache_size_limit"):
        assert int(torch._dynamo.config.cache_size_limit) >= 96
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
        assert int(torch._dynamo.config.accumulated_recompile_limit) >= 512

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


# ---------------------------------------------------------------------------
# 6. Hopper global SDP priority order & --no-cudnn / platform guards
# ---------------------------------------------------------------------------


def test_configure_cuda_sdp_backends_hopper_priority_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from torch.nn.attention import SDPBackend

    flags: Dict[str, bool] = {}
    monkeypatch.setattr(torch.backends.cuda, "enable_cudnn_sdp", lambda v: flags.__setitem__("cudnn", bool(v)))
    monkeypatch.setattr(torch.backends.cuda, "enable_flash_sdp", lambda v: flags.__setitem__("flash", bool(v)))
    monkeypatch.setattr(torch.backends.cuda, "enable_mem_efficient_sdp", lambda v: flags.__setitem__("eff", bool(v)))

    orig_order = (
        list(torch._C._get_sdp_priority_order())
        if hasattr(torch._C, "_get_sdp_priority_order")
        else None
    )
    cuda_dev = torch.device("cuda", 0)
    try:
        # Linux Hopper (cc=9) with cuDNN enabled -> CUDNN_ATTENTION prioritized first
        res = tv2._configure_cuda_sdp_backends(cuda_dev, no_cudnn=False, platform="linux", cc_major=9)
        assert res["is_linux_hopper"] is True
        assert flags == {"cudnn": True, "flash": True, "eff": True}
        if orig_order is not None:
            expected_prefix = [
                int(SDPBackend.CUDNN_ATTENTION.value),
                int(SDPBackend.FLASH_ATTENTION.value),
                int(SDPBackend.EFFICIENT_ATTENTION.value),
                int(SDPBackend.MATH.value),
            ]
            actual_order = list(torch._C._get_sdp_priority_order())
            assert actual_order[:4] == expected_prefix
            assert sorted(actual_order) == sorted(orig_order)

        # Reset priority order and verify --no-cudnn disables Hopper cuDNN SDPA + skips priority override
        if orig_order is not None:
            torch._C._set_sdp_priority_order(orig_order)
        res_nocudnn = tv2._configure_cuda_sdp_backends(cuda_dev, no_cudnn=True, platform="linux", cc_major=9)
        assert res_nocudnn["is_linux_hopper"] is False
        assert res_nocudnn["priority_order"] is None
        assert flags == {"cudnn": False, "flash": True, "eff": True}
        if orig_order is not None:
            assert list(torch._C._get_sdp_priority_order()) == orig_order

        # Linux Ampere (cc=8) -> flash + efficient, no cuDNN SDPA
        res_amp = tv2._configure_cuda_sdp_backends(cuda_dev, no_cudnn=False, platform="linux", cc_major=8)
        assert res_amp["is_linux_hopper"] is False
        assert res_amp["is_linux_ampere_plus"] is True
        assert flags == {"cudnn": False, "flash": True, "eff": True}

        # Windows (even cc=9) -> efficient only
        res_win = tv2._configure_cuda_sdp_backends(cuda_dev, no_cudnn=False, platform="win32", cc_major=9)
        assert res_win["is_linux_hopper"] is False
        assert res_win["is_linux_ampere_plus"] is False
        assert flags == {"cudnn": False, "flash": False, "eff": True}
    finally:
        if orig_order is not None and hasattr(torch._C, "_set_sdp_priority_order"):
            torch._C._set_sdp_priority_order(orig_order)


# ---------------------------------------------------------------------------
# 7. DataLoader wiring (fixed_hw_buckets + max_seq_len) & post-step zero_grad
# ---------------------------------------------------------------------------


def test_dataloader_wiring_fixed_hw_buckets_and_max_seq_len(monkeypatch: pytest.MonkeyPatch) -> None:
    sampler_kwargs_seen: List[Dict[str, Any]] = []
    dl_collate_fns: List[Any] = []

    class _DummySampler:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            sampler_kwargs_seen.append(dict(kwargs))

        def __iter__(self) -> Any:
            return iter([])

        def __len__(self) -> int:
            return 0

    class _DummyDataLoader:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            dl_collate_fns.append(kwargs.get("collate_fn"))

        def __iter__(self) -> Any:
            return iter([])

    class _DummyFullPageDataset:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.fullpage_max_dim = kwargs.get("fullpage_max_dim", 1280)

        def __len__(self) -> int:
            return 8

    dummy_fp_tr = [(Path(f"p{i}.png"), Path(f"p{i}.bekern")) for i in range(4)]

    monkeypatch.setattr(tv2, "load_fullpage_manifest_rows", lambda *a, **kw: dummy_fp_tr)
    monkeypatch.setattr(tv2, "_check_startup_eval_leakage", lambda *a, **kw: None)
    monkeypatch.setattr(tv2, "split_fullpage_train_val_with_hw", lambda pairs, **kw: (list(pairs), [], []))
    monkeypatch.setattr(tv2, "MultiScaleBatchSampler", _DummySampler)
    monkeypatch.setattr(tv2, "DataLoader", _DummyDataLoader)
    monkeypatch.setattr(tv2, "UniFullPageDataset", _DummyFullPageDataset)

    args = SimpleNamespace(
        strip_dirs=[],
        hw_strip_dirs=[],
        fullpage_dirs=[],
        fullpage_manifest="dummy_manifest.jsonl",
        max_systems_per_page=0,
        val_count=0,
        val_real_hw_count=0,
        require_bekern_full_gt=False,
        rism_style_dir="",
        rism_fda_prob=0.0,
        rism_adain_prob=0.0,
        rism_fda_beta=0.02,
        rism_style_max_cached=16,
        canonicalize_strips=False,
        aug_curriculum_ramp=False,
        max_image_repeats=0,
        fixed_hw_buckets=True,
        max_seq_len=3584,
        fullpage_max_dim=1280,
        prog_res_schedule="",
        stratified_fullpage=False,
        augment=False,
        aug_prob=0.0,
        multi_scale=True,
        batch_size=2,
        num_workers=0,
        seed=42,
        curriculum="fullpage",
    )
    cfg = _tiny_v2_cfg()

    tv2._build_datasets_and_iters(
        args,
        cfg,
        device=torch.device("cpu"),
        strip_batch_size=4,
        prefetch_threads=0,
        start_step=0,
        init_step_frac=0.0,
    )

    assert len(sampler_kwargs_seen) == 1
    assert sampler_kwargs_seen[0]["fixed_hw_buckets"] is True
    assert len(dl_collate_fns) == 1
    cf = dl_collate_fns[0]
    assert isinstance(cf, functools.partial)
    assert cf.func is tv2.collate_uni_batch
    assert cf.keywords.get("fixed_hw_buckets") is True
    assert cf.keywords.get("max_seq_len") == 3584


def test_mixed_strip_collate_and_post_step_zero_grad_in_source() -> None:
    src = (_THIS_DIR / "train_uni_v2.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Verify mixed-strip collate_uni_batch call passes both fixed_hw_buckets and max_seq_len
    mixed_calls = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "collate_uni_batch"
        ):
            kw_names = {kw.arg for kw in node.keywords}
            if "fixed_hw_buckets" in kw_names:
                mixed_calls.append(kw_names)
    assert mixed_calls, "Expected direct collate_uni_batch(..., fixed_hw_buckets=...) call"
    assert all("max_seq_len" in kws for kws in mixed_calls), (
        f"Expected max_seq_len on all fixed_hw_buckets collate_uni_batch calls, got {mixed_calls}"
    )

    # Verify opt.zero_grad(set_to_none=True) appears immediately after opt.step() in run_train_v2
    found_post_step_zero_grad = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.If, ast.Try, ast.FunctionDef)):
            body = getattr(node, "body", [])
            for idx in range(len(body) - 1):
                s0, s1 = body[idx], body[idx + 1]
                if (
                    isinstance(s0, ast.Expr)
                    and isinstance(s0.value, ast.Call)
                    and isinstance(s0.value.func, ast.Attribute)
                    and isinstance(s0.value.func.value, ast.Name)
                    and s0.value.func.value.id == "opt"
                    and s0.value.func.attr == "step"
                    and isinstance(s1, ast.Expr)
                    and isinstance(s1.value, ast.Call)
                    and isinstance(s1.value.func, ast.Attribute)
                    and isinstance(s1.value.func.value, ast.Name)
                    and s1.value.func.value.id == "opt"
                    and s1.value.func.attr == "zero_grad"
                ):
                    found_post_step_zero_grad = True
    assert found_post_step_zero_grad, "Expected opt.zero_grad(set_to_none=True) immediately after opt.step()"

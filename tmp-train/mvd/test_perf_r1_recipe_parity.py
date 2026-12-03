#!/usr/bin/env python3
"""Parity & safety tests for Round-1 training-perf recipe and Colab iter21 runner."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import pytest

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import iter_recipe  # noqa: E402


def _load_colab_remote():
    p = REPO_ROOT / "experiments" / "2026-12-03T20-40-iter21-pure-bekern-full-rlvr-init-6k" / "colab_remote_iter21.py"
    spec = importlib.util.spec_from_file_location("colab_remote_iter21", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_argv_flags(argv: List[str]) -> Dict[str, Optional[str]]:
    """Parse CLI argv after `[python, -u, script]` into flag -> value (None for bare flags)."""
    out: Dict[str, Optional[str]] = {}
    i = 3
    while i < len(argv):
        tok = argv[i]
        assert tok.startswith("--"), f"unexpected positional arg {tok!r} in {argv}"
        if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            out[tok] = argv[i + 1]
            i += 2
        else:
            out[tok] = None
            i += 1
    return out


def test_platform_profiles_round1() -> None:
    a80 = iter_recipe.PLATFORMS["colab_a100_80"]
    assert a80.name == "colab"
    assert a80.batch_size == 8
    assert a80.grad_accum == 2
    assert a80.grad_checkpoint is False
    assert a80.num_workers == 8
    assert a80.prefetch_threads == 0
    assert a80.pin_memory is True
    assert a80.persistent_workers is True
    assert a80.prefetch_factor == 4

    h100 = iter_recipe.PLATFORMS["colab_h100"]
    assert h100.batch_size == 8
    assert h100.grad_accum == 2
    assert h100.grad_checkpoint is False
    assert h100.num_workers == 8
    assert h100.fullpage_num_workers == 12
    assert h100.prefetch_threads == 0


@pytest.mark.parametrize(
    "platform,vram_gb,exp_bs,exp_ga,exp_nw,exp_gc,exp_compile",
    [
        ("colab_h100", 80.0, 8, 2, 12, False, True),
        ("colab_a100_80", 80.0, 8, 2, 8, False, True),
        ("colab_a100", 40.0, 2, 8, 8, True, True),
        ("colab_h100", None, 4, 4, 12, False, True),
        ("local", 16.0, 1, 8, 0, True, False),
    ],
)
def test_iter20_command_generation_across_platforms(
    platform: str,
    vram_gb: Optional[float],
    exp_bs: int,
    exp_ga: int,
    exp_nw: int,
    exp_gc: bool,
    exp_compile: bool,
) -> None:
    rec = iter_recipe.get_recipe("iter20")
    cmd, _warns = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="stage2",
        platform=platform,
        python_exe="python",
        train_script="tmp-train/mvd/train_uni_v2.py",
        out_dir="/tmp/out",
        vram_gb=vram_gb,
    )
    flags = _parse_argv_flags(cmd)

    # Critical safety invariant: --channels-last MUST NEVER be present
    assert "--channels-last" not in flags

    # Batch size & grad accum & effective batch size
    bs = int(flags["--batch-size"])  # type: ignore[arg-type]
    ga = int(flags["--grad-accum"])  # type: ignore[arg-type]
    assert bs == exp_bs
    assert ga == exp_ga
    if platform != "local":
        assert bs * ga == 16
    else:
        assert bs * ga == 8
        assert "--no-cudnn" in flags
        assert int(flags["--fullpage-max-dim"]) <= 1280  # type: ignore[arg-type]

    assert int(flags["--num-workers"]) == exp_nw  # type: ignore[arg-type]
    assert ("--grad-checkpoint" in flags) is exp_gc
    assert ("--torch-compile" in flags) is exp_compile


def test_mixed_vs_fullpage_num_workers_scaling() -> None:
    rec_mixed = iter_recipe.get_recipe("iter19")
    rec_fp = iter_recipe.get_recipe("iter20")

    for platform, vram, exp_mixed_nw, exp_fp_nw in [
        ("colab_h100", 80.0, 8, 12),
        ("colab_a100_80", 80.0, 8, 8),
        ("colab_a100", 40.0, 6, 8),
    ]:
        cmd_m, _ = iter_recipe.build_train_cmd(
            recipe=rec_mixed, stage="stage2", platform=platform,
            python_exe="python", train_script="train.py", out_dir="/tmp/o", vram_gb=vram,
        )
        cmd_f, _ = iter_recipe.build_train_cmd(
            recipe=rec_fp, stage="stage2", platform=platform,
            python_exe="python", train_script="train.py", out_dir="/tmp/o", vram_gb=vram,
        )
        assert int(_parse_argv_flags(cmd_m)["--num-workers"]) == exp_mixed_nw  # type: ignore[arg-type]
        assert int(_parse_argv_flags(cmd_f)["--num-workers"]) == exp_fp_nw  # type: ignore[arg-type]


def test_explicit_overrides_survive_on_colab_and_safety_enforced() -> None:
    rec = iter_recipe.get_recipe("iter20")
    cmd, warns = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="stage2",
        platform="colab_h100",
        python_exe="python",
        train_script="train.py",
        out_dir="/tmp/o",
        vram_gb=80.0,
        overrides=[
            "--batch-size=4",
            "--grad-accum=4",
            "--num-workers=6",
            "--grad-checkpoint=true",
            "--torch-compile=false",
            "--channels-last=true",
        ],
    )
    flags = _parse_argv_flags(cmd)
    assert int(flags["--batch-size"]) == 4  # type: ignore[arg-type]
    assert int(flags["--grad-accum"]) == 4  # type: ignore[arg-type]
    assert int(flags["--num-workers"]) == 6  # type: ignore[arg-type]
    assert "--grad-checkpoint" in flags
    assert "--torch-compile" not in flags
    assert "--channels-last" not in flags
    assert any("channels-last" in w for w in warns)


def test_local_windows_safety_invariants_override_user_set() -> None:
    rec = iter_recipe.get_recipe("iter20")
    cmd, warns = iter_recipe.build_train_cmd(
        recipe=rec,
        stage="stage2",
        platform="local",
        python_exe="python",
        train_script="train.py",
        out_dir="D:/tmp/o",
        vram_gb=12.0,
        overrides=[
            "--channels-last=true",
            "--torch-compile=true",
            "--fullpage-max-dim=1536",
            "--batch-size=4",
        ],
    )
    flags = _parse_argv_flags(cmd)
    assert "--channels-last" not in flags
    assert "--torch-compile" not in flags
    assert int(flags["--fullpage-max-dim"]) == 1280  # type: ignore[arg-type]
    assert int(flags["--batch-size"]) == 1  # type: ignore[arg-type]
    assert "--no-cudnn" in flags
    assert any("channels-last" in w for w in warns)
    assert any("torch-compile" in w for w in warns)


def test_colab_remote_iter21_dispatch_env_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cr = _load_colab_remote()

    # (vram_gb, cc_major) dispatch
    assert cr.platform_for_gpu(80.0, 9) == "colab_h100"
    assert cr.platform_for_gpu(80.0, 8) == "colab_a100_80"
    assert cr.platform_for_gpu(40.0, 8) == "colab_a100"
    assert cr.platform_for_gpu(24.0, 8) == "colab_l4"

    # VRAM caps
    assert cr.vram_cap_gb(80.0) == 72.0
    assert cr.vram_cap_gb(40.0) == 36.0
    assert cr.vram_cap_gb(16.0) == 13.8

    # Env vars
    env: Dict[str, str] = {}
    monkeypatch.setitem(cr.SUBPROCESS_ENV_VARS, "TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor_cache"))
    cr.configure_runtime_env(env)
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["NUMEXPR_NUM_THREADS"] == "1"
    assert env["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "1"
    assert (tmp_path / "inductor_cache").is_dir()

    # Perf-gate fallback ladder for H100 fast config (grad_checkpoint=False, bs=8, ga=2)
    rec = iter_recipe.get_recipe("iter20")
    h100_cmd, _ = iter_recipe.build_train_cmd(
        recipe=rec, stage="stage2", platform="colab_h100",
        python_exe="python", train_script="train.py", out_dir="/tmp/p", vram_gb=80.0,
    )
    attempts = cr._build_perf_gate_attempts(h100_cmd)
    assert [a[0] for a in attempts] == ["fast", "fallback_grad_checkpoint", "fallback_gc_bs4_ga4"]
    assert attempts[1][1] == ["--grad-checkpoint=true"]
    assert attempts[2][1] == ["--grad-checkpoint=true", "--batch-size=4", "--grad-accum=4"]

    # Perf-gate fallback ladder for A100-40GB (already has grad_checkpoint=True, bs=2, ga=8)
    a40_cmd, _ = iter_recipe.build_train_cmd(
        recipe=rec, stage="stage2", platform="colab_a100",
        python_exe="python", train_script="train.py", out_dir="/tmp/p", vram_gb=40.0,
    )
    a40_attempts = cr._build_perf_gate_attempts(a40_cmd)
    assert [a[0] for a in a40_attempts] == ["fast", "fallback_gc_bs1_ga16"]
    assert a40_attempts[1][1] == ["--grad-checkpoint=true", "--batch-size=1", "--grad-accum=16"]

    # setup_data_root fallback when /dev/shm free < 20 GiB
    fake_shm = tmp_path / "shm"
    fake_shm.mkdir()
    data_disk = tmp_path / "data_disk"
    monkeypatch.setattr(cr.shutil, "disk_usage", lambda _p: SimpleNamespace(free=10 * 1024**3))
    res_disk = cr.setup_data_root(data_root=data_disk, shm_root=fake_shm)
    assert res_disk == data_disk
    assert data_disk.is_dir() and not data_disk.is_symlink()

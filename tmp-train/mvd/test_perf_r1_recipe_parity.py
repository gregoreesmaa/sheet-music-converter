#!/usr/bin/env python3
"""Parity & safety tests for Round-1 training-perf recipe and Colab iter21 runner."""
from __future__ import annotations

import errno
import importlib.util
import json
import os
import sys
import tarfile
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Dict, List, Optional, Set

import pytest

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import hf_ckpt_sync as hs  # noqa: E402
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


def test_dl_exdev_cross_device_atomic_fallback_and_non_exdev_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cr = _load_colab_remote()

    src = tmp_path / "cache" / "downloaded.bin"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"cross-device-payload-12345")
    dst = tmp_path / "shm_data" / "manifest.jsonl"

    fake_hf = ModuleType("huggingface_hub")
    fake_hf.hf_hub_download = lambda **kwargs: str(src)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    real_replace = os.replace
    calls: List[tuple[str, str]] = []

    def fake_replace(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> None:
        calls.append((str(a), str(b)))
        if Path(a) == src and Path(b) == dst:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_replace(a, b)

    monkeypatch.setattr(cr.os, "replace", fake_replace)

    out = cr._dl("tok", "repo/id", "path/manifest.jsonl", dst, cache_dir=tmp_path / "cache")
    assert out == dst
    assert dst.read_bytes() == b"cross-device-payload-12345"
    assert not src.exists()
    assert not dst.with_name(f".{dst.name}.tmp").exists()
    # First attempt was src -> dst (EXDEV), second was atomic .tmp -> dst
    assert len(calls) == 2
    assert Path(calls[1][0]) == dst.with_name(f".{dst.name}.tmp")
    assert Path(calls[1][1]) == dst

    # Non-EXDEV OSError must propagate rather than silently falling back
    src2 = tmp_path / "cache" / "downloaded2.bin"
    src2.write_bytes(b"denied")
    fake_hf.hf_hub_download = lambda **kwargs: str(src2)  # type: ignore[attr-defined]

    def fail_eacces(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> None:
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(cr.os, "replace", fail_eacces)
    with pytest.raises(OSError) as exc_info:
        cr._dl("tok", "repo/id", "path/f2", tmp_path / "dst2", cache_dir=tmp_path / "cache")
    assert exc_info.value.errno == errno.EACCES


def test_perf_gate_overrides_in_hf_rolling_filenames(tmp_path: Path) -> None:
    assert "perf_gate_overrides.json" in hs.ROLLING_FILENAMES

    remote_files = [
        "checkpoints/iter21/latest/uni_omr_v2_latest.pt",
        "checkpoints/iter21/latest/perf_gate_overrides.json",
    ]
    plan = hs.plan_restore(remote_files, "iter21")
    assert plan["has_ckpt"] is True
    assert "checkpoints/iter21/latest/perf_gate_overrides.json" in plan["restore"]

    (tmp_path / "perf_gate_overrides.json").write_text(
        json.dumps({"platform": "colab_h100", "overrides": []}) + "\n", encoding="utf-8"
    )
    uploaded: List[str] = []
    syncer = hs.Syncer(
        out_dir=tmp_path,
        tag="iter21",
        repo_id="r",
        token="t",
        uploaded=set(),
        upload_fn=lambda _p, rp: uploaded.append(rp),
        log=lambda _m: None,
    )
    assert syncer.sync_once(final=True) == 1
    assert uploaded == ["checkpoints/iter21/latest/perf_gate_overrides.json"]


def test_perf_gate_overrides_resume_platform_match_vs_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cr = _load_colab_remote()
    out_dir = tmp_path / "runs" / "iter21"
    out_dir.mkdir(parents=True, exist_ok=True)
    perf_dir = tmp_path / "perf_gate_tmp"
    resume_ckpt = out_dir / "uni_omr_v2_latest.pt"
    resume_ckpt.write_bytes(b"ckpt-state")

    spec = {
        "recipe": "iter20",
        "stage": "stage2",
        "input_flags": {"--fullpage-manifest": "/content/data/m.jsonl"},
        "overrides": [],
    }

    gate_calls: List[List[str]] = []

    def fake_gate_once(cmd: List[str], _cwd: Path, _cap_gb: float):
        gate_calls.append(list(cmd))
        return 0, 22.5, 1.2, False

    monkeypatch.setattr(cr, "_run_perf_gate_once", fake_gate_once)

    # 1. Fresh start persists {"platform": ..., "overrides": ...}
    rc, ov = cr._resolve_perf_gate_overrides(
        spec=spec,
        iter_recipe_mod=iter_recipe,
        platform="colab_a100",
        vram=40.0,
        cap_gb=36.0,
        out_dir=out_dir,
        resume=None,
        init_from=tmp_path / "init.pt",
        base_overrides=[],
        perf_dir=perf_dir,
        python_exe="python",
        train_script=Path("train_uni_v2.py"),
        repo_dir=tmp_path,
    )
    assert rc == 0 and ov == []
    assert len(gate_calls) == 1
    saved = json.loads((out_dir / "perf_gate_overrides.json").read_text(encoding="utf-8"))
    assert saved == {"platform": "colab_a100", "overrides": []}

    # 2. Resume on SAME platform reuses cached overrides without running perf gate
    (out_dir / "perf_gate_overrides.json").write_text(
        json.dumps({"platform": "colab_a100", "overrides": ["--grad-checkpoint=true"]}) + "\n",
        encoding="utf-8",
    )
    gate_calls.clear()
    rc_match, ov_match = cr._resolve_perf_gate_overrides(
        spec=spec,
        iter_recipe_mod=iter_recipe,
        platform="colab_a100",
        vram=40.0,
        cap_gb=36.0,
        out_dir=out_dir,
        resume=resume_ckpt,
        init_from=None,
        base_overrides=[],
        perf_dir=perf_dir,
        python_exe="python",
        train_script=Path("train_uni_v2.py"),
        repo_dir=tmp_path,
    )
    assert rc_match == 0
    assert ov_match == ["--grad-checkpoint=true"]
    assert gate_calls == []

    # 3. Resume on DIFFERENT platform (A100-40GB -> H100-80GB) re-runs perf gate into perf_dir
    #    using init_from=str(resume), never mutating out_dir, and updates perf_gate_overrides.json
    gate_calls.clear()
    rc_mis, ov_mis = cr._resolve_perf_gate_overrides(
        spec=spec,
        iter_recipe_mod=iter_recipe,
        platform="colab_h100",
        vram=80.0,
        cap_gb=72.0,
        out_dir=out_dir,
        resume=resume_ckpt,
        init_from=None,
        base_overrides=[],
        perf_dir=perf_dir,
        python_exe="python",
        train_script=Path("train_uni_v2.py"),
        repo_dir=tmp_path,
    )
    assert rc_mis == 0 and ov_mis == []
    assert len(gate_calls) == 1
    gate_flags = _parse_argv_flags(gate_calls[0])
    assert gate_flags["--out-dir"] == str(perf_dir)
    assert gate_flags["--init-from"] == str(resume_ckpt)
    assert "--resume" not in gate_flags
    assert resume_ckpt.read_bytes() == b"ckpt-state"
    updated = json.loads((out_dir / "perf_gate_overrides.json").read_text(encoding="utf-8"))
    assert updated == {"platform": "colab_h100", "overrides": []}

    # 4. Resume with missing perf_gate_overrides.json also re-runs perf gate safely
    (out_dir / "perf_gate_overrides.json").unlink()
    gate_calls.clear()
    rc_missing, _ = cr._resolve_perf_gate_overrides(
        spec=spec,
        iter_recipe_mod=iter_recipe,
        platform="colab_h100",
        vram=80.0,
        cap_gb=72.0,
        out_dir=out_dir,
        resume=resume_ckpt,
        init_from=None,
        base_overrides=[],
        perf_dir=perf_dir,
        python_exe="python",
        train_script=Path("train_uni_v2.py"),
        repo_dir=tmp_path,
    )
    assert rc_missing == 0 and len(gate_calls) == 1
    assert (out_dir / "perf_gate_overrides.json").is_file()


def test_stage_all_inputs_overlaps_downloads_with_isolated_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cr = _load_colab_remote()

    # Create a tiny valid tar archive payload in memory to write when shards are "downloaded"
    sample_tar = tmp_path / "sample.tar"
    sample_file = tmp_path / "hello.txt"
    sample_file.write_text("hi\n", encoding="utf-8")
    with tarfile.open(sample_tar, "w") as tf:
        tf.add(sample_file, arcname="hello.txt")
    tar_bytes = sample_tar.read_bytes()

    work_root = tmp_path / "work"
    data_root = tmp_path / "data"
    out_dir = tmp_path / "runs" / "iter21"
    out_dir.mkdir(parents=True, exist_ok=True)
    init_dst = tmp_path / "init_iter21.pt"

    lock = threading.Lock()
    active = 0
    max_active = 0
    seen_caches: List[Path] = []
    seen_paths: Set[str] = set()
    barrier = threading.Barrier(4, timeout=5.0)

    def fake_dl(
        _token: str,
        _repo_id: str,
        hf_path: str,
        dst: Path,
        cache_dir: Optional[Path] = None,
    ) -> Path:
        nonlocal active, max_active
        assert cache_dir is not None
        with lock:
            active += 1
            max_active = max(max_active, active)
            seen_caches.append(cache_dir)
            seen_paths.add(hf_path)
        try:
            # All 4 tasks (init + manifest + 2 shards) MUST reach the barrier concurrently
            barrier.wait()
            time.sleep(0.02)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if hf_path.endswith(".tar"):
                dst.write_bytes(tar_bytes)
            else:
                dst.write_bytes(b"payload:" + hf_path.encode("utf-8"))
            return dst
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(cr, "_dl", fake_dl)

    spec = {
        "init_hf_path": "checkpoints/exp_l2/step_000800_ema.pt",
        "manifest_hf_path": "datasets/iter21/uni_fullpage_iter21_colab.jsonl",
        "data_shards": [
            ["datasets/iter21/shard_00.tar", "s0"],
            ["datasets/iter21/shard_01.tar", "s1"],
        ],
    }
    plan = {"has_ckpt": False, "has_ema_ckpt": False, "restore": [], "uploaded_milestones": []}

    resume, init_from, manifest_dst = cr._stage_all_inputs(
        token="tok",
        repo_id="repo/id",
        plan=plan,
        spec=spec,
        out_dir=out_dir,
        data_root=data_root,
        init_dst=init_dst,
        work_root=work_root,
        max_workers=8,
    )

    assert resume is None
    assert init_from == init_dst and init_dst.is_file()
    assert manifest_dst == data_root / "iter21" / "uni_fullpage_iter21_colab.jsonl"
    assert manifest_dst.is_file()
    assert (data_root / "s0" / "hello.txt").is_file()
    assert (data_root / "s1" / "hello.txt").is_file()
    # Concurrency & isolated per-task cache_dir under work_root / hf_work_*
    assert max_active == 4
    assert len(seen_caches) == 4
    assert len(set(seen_caches)) == 4
    for c in seen_caches:
        assert c.parent.parent == work_root
        assert c.parent.name.startswith("hf_work_")
    # All temporary work dirs cleaned up
    assert not list(work_root.glob("hf_work_*")) if work_root.exists() else True

    # Also verify restore branch overlaps rolling files + manifest in the same pool
    out_dir_r = tmp_path / "runs" / "iter21_resume"
    out_dir_r.mkdir(parents=True, exist_ok=True)
    barrier_r = threading.Barrier(3, timeout=5.0)
    seen_caches_r: List[Path] = []

    def fake_dl_resume(
        _token: str,
        _repo_id: str,
        hf_path: str,
        dst: Path,
        cache_dir: Optional[Path] = None,
    ) -> Path:
        assert cache_dir is not None
        with lock:
            seen_caches_r.append(cache_dir)
        barrier_r.wait()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"restored:" + hf_path.encode("utf-8"))
        return dst

    monkeypatch.setattr(cr, "_dl", fake_dl_resume)
    plan_r = {
        "has_ckpt": True,
        "has_ema_ckpt": False,
        "restore": [
            "checkpoints/iter21/latest/uni_omr_v2_latest.pt",
            "checkpoints/iter21/latest/perf_gate_overrides.json",
        ],
        "uploaded_milestones": [],
    }
    # Shards already have .done markers from the previous run, so only 2 restore + 1 manifest = 3 concurrent tasks
    resume_r, init_r, manifest_r = cr._stage_all_inputs(
        token="tok",
        repo_id="repo/id",
        plan=plan_r,
        spec=spec,
        out_dir=out_dir_r,
        data_root=data_root,
        init_dst=init_dst,
        work_root=work_root,
        max_workers=8,
    )
    assert resume_r == out_dir_r / "uni_omr_v2_latest.pt"
    assert init_r is None
    assert (out_dir_r / "perf_gate_overrides.json").is_file()
    assert manifest_r.is_file()
    assert len(set(seen_caches_r)) == 3

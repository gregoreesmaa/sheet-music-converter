#!/usr/bin/env python3
"""Colab VM-side runner for Iter 21 (RLVR->SFT 6k pure bekern-full + mandatory 20-step perf gate)."""
from __future__ import annotations

import errno
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO = Path("/content/repo")
MVD = REPO / "tmp-train" / "mvd"
SPEC_PATH = Path("/content/run_spec_iter21.json")
TOKEN_PATH = Path("/tmp/.hf_token")
DATA_ROOT = Path("/content/data")
RUN_ROOT = Path("/content/runs")
INDUCTOR_CACHE_DIR = Path("/content/inductor_cache")

SUBPROCESS_ENV_VARS: Dict[str, str] = {
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    "TORCHINDUCTOR_CACHE_DIR": str(INDUCTOR_CACHE_DIR),
}


def log(msg: str) -> None:
    print(f"[colab-iter21] {msg}", flush=True)


def configure_runtime_env(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    target = os.environ if env is None else env
    for k, v in SUBPROCESS_ENV_VARS.items():
        target[k] = v
    cache_dir = Path(target["TORCHINDUCTOR_CACHE_DIR"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    return target


def platform_for_gpu(vram_gb: float, cc_major: int) -> str:
    if vram_gb >= 70.0 and cc_major >= 9:
        return "colab_h100"
    if vram_gb >= 70.0 and cc_major == 8:
        return "colab_a100_80"
    if vram_gb >= 32.0:
        return "colab_a100"
    return "colab_l4"


def vram_cap_gb(vram_gb: float) -> float:
    if vram_gb >= 70.0:
        return 72.0
    if vram_gb >= 32.0:
        return 36.0
    if vram_gb >= 20.0:
        return 21.0
    return 13.8


def setup_data_root(
    data_root: Path = DATA_ROOT,
    shm_root: Path = Path("/dev/shm"),
    min_free_bytes: int = 20 * 1024**3,
) -> Path:
    """Symlink /content/data -> /dev/shm/data when /dev/shm has >= 20 GiB free, else fall back."""
    try:
        if shm_root.exists() and shutil.disk_usage(shm_root).free >= min_free_bytes:
            free_gib = shutil.disk_usage(shm_root).free / (1024**3)
            shm_data = shm_root / "data"
            shm_data.mkdir(parents=True, exist_ok=True)
            if data_root.is_symlink():
                if data_root.resolve() != shm_data.resolve():
                    data_root.unlink()
                    data_root.symlink_to(shm_data, target_is_directory=True)
            elif data_root.exists():
                if data_root.is_dir() and not any(data_root.iterdir()):
                    data_root.rmdir()
                    data_root.symlink_to(shm_data, target_is_directory=True)
                else:
                    log(f"{data_root} already populated; keeping on disk instead of symlinking to {shm_data}")
                    return data_root
            else:
                data_root.parent.mkdir(parents=True, exist_ok=True)
                data_root.symlink_to(shm_data, target_is_directory=True)
            log(f"symlinked {data_root} -> {shm_data} (/dev/shm free={free_gib:.1f} GiB)")
            return data_root
    except OSError as exc:
        log(f"/dev/shm symlink skipped ({exc}); falling back to {data_root}")
    data_root.mkdir(parents=True, exist_ok=True)
    log(f"using on-disk data root {data_root}")
    return data_root


def ensure_repo_master(repo_url: str, branch: str = "master") -> str:
    if (REPO / ".git").is_dir():
        log(f"Updating existing repo {REPO} -> origin/{branch}")
        subprocess.run(["git", "-C", str(REPO), "fetch", "--depth", "1", "origin", branch], check=True)
        subprocess.run(["git", "-C", str(REPO), "reset", "--hard", f"origin/{branch}"], check=True)
    else:
        if REPO.exists():
            shutil.rmtree(REPO)
        log(f"Cloning {repo_url} (branch={branch}) -> {REPO}")
        subprocess.run(["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(REPO)], check=True)
    sha = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    log(f"Repo ready at {REPO} @ {sha}")
    return sha


def _dl(token: str, repo_id: str, hf_path: str, dst: Path, cache_dir: Optional[Path] = None) -> Path:
    from huggingface_hub import hf_hub_download

    dst.parent.mkdir(parents=True, exist_ok=True)
    cache = cache_dir if cache_dir is not None else Path("/tmp/hf_dl_cache")
    p = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=hf_path,
        token=token,
        local_dir=str(cache),
    )
    try:
        os.replace(p, dst)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        tmp = dst.with_name(f".{dst.name}.tmp")
        try:
            shutil.copy2(p, tmp)
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
        Path(p).unlink(missing_ok=True)
    return dst


def _extract_archive(archive_path: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    tar_bin = shutil.which("tar")
    if tar_bin:
        is_gz = archive_path.name.lower().endswith((".tar.gz", ".tgz"))
        cmd = [tar_bin, "-xzf" if is_gz else "-xf", str(archive_path), "-C", str(dst)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return
        log(f"native tar rc={res.returncode}, falling back to tarfile: {res.stderr.strip()}")
    with tarfile.open(archive_path) as tf:
        tf.extractall(dst)


def _stage_all_inputs(
    *,
    token: str,
    repo_id: str,
    plan: Dict[str, Any],
    spec: Dict[str, Any],
    out_dir: Path,
    data_root: Path,
    init_dst: Path = Path("/content/init_iter21.pt"),
    work_root: Path = Path("/tmp"),
    max_workers: Optional[int] = None,
) -> Tuple[Optional[Path], Optional[Path], Path]:
    """Download restore/init checkpoint(s), manifest, and data shards concurrently in one pool.

    Each task uses an isolated per-task ``cache_dir`` under ``work_root / "hf_work_*"``
    to avoid ``huggingface_hub`` ``local_dir`` lock contention across threads.
    Returns ``(resume, init_from, manifest_dst)``.
    """
    if max_workers is None:
        max_workers = min(8, os.cpu_count() or 8)

    tasks: List[Tuple[str, Callable[[], Any]]] = []

    if plan.get("has_ckpt") or plan.get("has_ema_ckpt"):
        for idx, rf in enumerate(plan.get("restore", [])):
            dst = out_dir / Path(rf).name
            work_dir = work_root / f"hf_work_restore_{idx:03d}"

            def _restore_one(hf_path: str = rf, target: Path = dst, wd: Path = work_dir) -> Path:
                try:
                    return _dl(token, repo_id, hf_path, target, cache_dir=wd / "cache")
                finally:
                    shutil.rmtree(wd, ignore_errors=True)

            tasks.append((f"restore:{rf}", _restore_one))
    elif spec.get("init_hf_path"):
        init_hf = str(spec["init_hf_path"])
        work_dir = work_root / "hf_work_init"

        def _init_one(hf_path: str = init_hf, target: Path = init_dst, wd: Path = work_dir) -> Path:
            try:
                return _dl(token, repo_id, hf_path, target, cache_dir=wd / "cache")
            finally:
                shutil.rmtree(wd, ignore_errors=True)

        tasks.append((f"init:{init_hf}", _init_one))

    manifest_dst = data_root / "iter21" / "uni_fullpage_iter21_colab.jsonl"
    manifest_hf = str(spec["manifest_hf_path"])
    manifest_work = work_root / "hf_work_manifest"

    def _manifest_one(hf_path: str = manifest_hf, target: Path = manifest_dst, wd: Path = manifest_work) -> Path:
        try:
            return _dl(token, repo_id, hf_path, target, cache_dir=wd / "cache")
        finally:
            shutil.rmtree(wd, ignore_errors=True)

    tasks.append((f"manifest:{manifest_hf}", _manifest_one))

    for idx, (hf_path, subdir) in enumerate(spec.get("data_shards", [])):
        safe = hf_path.replace("\\", "/").strip("/").replace("/", "__")
        marker = data_root / ".extracted" / f"{safe}.done"
        if marker.is_file():
            continue
        suffix = ".tar.gz" if hf_path.lower().endswith((".tar.gz", ".tgz")) else ".tar"
        shard_work = work_root / f"hf_work_shard_{idx:03d}"
        tp = shard_work / f"shard_{idx:03d}{suffix}"
        dst = data_root / subdir

        def _shard_one(
            hp: str = hf_path,
            tar_path: Path = tp,
            extract_dst: Path = dst,
            done_marker: Path = marker,
            wd: Path = shard_work,
        ) -> str:
            try:
                _dl(token, repo_id, hp, tar_path, cache_dir=wd / "cache")
                _extract_archive(tar_path, extract_dst)
                done_marker.parent.mkdir(parents=True, exist_ok=True)
                done_marker.write_text("ok\n", encoding="utf-8")
                log(f"extracted {hp} -> {extract_dst}")
                return hp
            finally:
                shutil.rmtree(wd, ignore_errors=True)

        tasks.append((f"shard:{hf_path}", _shard_one))

    workers = max(1, min(max_workers, len(tasks)))
    log(f"staging {len(tasks)} input task(s) concurrently with {workers} worker(s)")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fn) for _, fn in tasks]
        for fut in as_completed(futs):
            fut.result()

    resume: Optional[Path] = None
    init_from: Optional[Path] = None
    if plan.get("has_ckpt"):
        cand = out_dir / "uni_omr_v2_latest.pt"
        if cand.is_file():
            resume = cand
        log(f"restored {len(plan.get('restore', []))} file(s) from HF latest/ -> resume={resume}")
    elif plan.get("has_ema_ckpt"):
        ema_latest = out_dir / "uni_omr_v2_ema_latest.pt"
        if ema_latest.is_file():
            init_from = ema_latest
            log(f"HF latest/ missing uni_omr_v2_latest.pt; falling back to --init-from {ema_latest}")
    if resume is None and init_from is None and spec.get("init_hf_path"):
        if not init_dst.is_file():
            wd = work_root / "hf_work_init"
            try:
                _dl(token, repo_id, str(spec["init_hf_path"]), init_dst, cache_dir=wd / "cache")
            finally:
                shutil.rmtree(wd, ignore_errors=True)
        init_from = init_dst
        log(f"warm-start --init-from {spec['init_hf_path']}")

    log(f"manifest ready: {manifest_dst} ({manifest_dst.stat().st_size / 1e6:.1f} MB)")
    return resume, init_from, manifest_dst


def _download_and_extract_shards(
    token: str,
    repo_id: str,
    data_shards: Sequence[Sequence[str]],
    data_root: Path,
    max_workers: Optional[int] = None,
) -> None:
    if max_workers is None:
        max_workers = min(8, os.cpu_count() or 8)
    pending: List[Tuple[int, str, str, Path]] = []
    for idx, (hf_path, subdir) in enumerate(data_shards):
        safe = hf_path.replace("\\", "/").strip("/").replace("/", "__")
        marker = data_root / ".extracted" / f"{safe}.done"
        if marker.is_file():
            continue
        pending.append((idx, hf_path, subdir, marker))
    if not pending:
        return

    workers = max(1, min(max_workers, len(pending)))
    log(f"downloading + extracting {len(pending)} shard(s) with {workers} worker(s)")

    def _process_one(item: Tuple[int, str, str, Path]) -> str:
        idx, hf_path, subdir, marker = item
        suffix = ".tar.gz" if hf_path.lower().endswith((".tar.gz", ".tgz")) else ".tar"
        shard_tmp = Path(f"/tmp/hf_work_shard_{idx:03d}")
        tp = shard_tmp / f"shard_{idx:03d}{suffix}"
        dst = data_root / subdir
        try:
            _dl(token, repo_id, hf_path, tp, cache_dir=shard_tmp / "cache")
            _extract_archive(tp, dst)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("ok\n", encoding="utf-8")
            log(f"extracted {hf_path} -> {dst}")
            return hf_path
        finally:
            shutil.rmtree(shard_tmp, ignore_errors=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_process_one, item) for item in pending]
        for fut in as_completed(futs):
            fut.result()


def _query_gpu_used_gb() -> Optional[float]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        out = subprocess.check_output(
            [nvidia_smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        vals = [float(line.strip()) for line in out.splitlines() if line.strip()]
        if vals:
            return vals[0] / 1024.0
    except Exception:
        return None
    return None


def _poll_peak_vram_gb(stop_event: threading.Event, result: Dict[str, float], interval_s: float = 0.25) -> None:
    peak = 0.0
    while not stop_event.is_set():
        used = _query_gpu_used_gb()
        if used is not None and used > peak:
            peak = used
        stop_event.wait(interval_s)
    used = _query_gpu_used_gb()
    if used is not None and used > peak:
        peak = used
    result["peak_vram_gb"] = peak


def _extract_cmd_int(cmd: Sequence[str], flag: str, default: int) -> int:
    for i, tok in enumerate(cmd):
        if tok == flag and i + 1 < len(cmd):
            try:
                return int(cmd[i + 1])
            except ValueError:
                return default
    return default


def _build_perf_gate_attempts(base_cmd: Sequence[str]) -> List[Tuple[str, List[str]]]:
    """Return ordered (label, extra_overrides) attempts for the 20-step VRAM/perf gate."""
    attempts: List[Tuple[str, List[str]]] = [("fast", [])]
    has_gc = "--grad-checkpoint" in base_cmd
    bs = _extract_cmd_int(base_cmd, "--batch-size", 1)
    ga = _extract_cmd_int(base_cmd, "--grad-accum", 1)
    if not has_gc:
        attempts.append(("fallback_grad_checkpoint", ["--grad-checkpoint=true"]))
    if bs > 1:
        half_bs = max(1, bs // 2)
        double_ga = ga * (bs // half_bs)
        attempts.append(
            (
                f"fallback_gc_bs{half_bs}_ga{double_ga}",
                ["--grad-checkpoint=true", f"--batch-size={half_bs}", f"--grad-accum={double_ga}"],
            )
        )
    return attempts


def _run_perf_gate_once(
    cmd: Sequence[str],
    cwd: Path,
    cap_gb: float,
) -> Tuple[int, float, float, bool]:
    """Run one 20-step perf gate attempt; returns (rc, peak_vram_gb, elapsed_s, saw_oom)."""
    t0 = time.perf_counter()
    stop_evt = threading.Event()
    vram_box: Dict[str, float] = {"peak_vram_gb": 0.0}
    poller = threading.Thread(target=_poll_peak_vram_gb, args=(stop_evt, vram_box), daemon=True)
    poller.start()
    saw_oom = False
    try:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            low = line.lower()
            if "out of memory" in low or "outofmemoryerror" in low:
                saw_oom = True
            print(f"[perf-gate] {line}", end="", flush=True)
        rc = proc.wait()
    finally:
        stop_evt.set()
        poller.join(timeout=2.0)
    elapsed = time.perf_counter() - t0
    peak_gb = float(vram_box.get("peak_vram_gb", 0.0))
    log(
        f"[perf-gate] rc={rc} | peak_vram={peak_gb:.2f} GB (cap={cap_gb:.1f} GB) "
        f"| elapsed={elapsed:.1f}s | oom={saw_oom}"
    )
    return rc, peak_gb, elapsed, saw_oom


def _load_cached_perf_gate_overrides(overrides_cache: Path, platform: str) -> Optional[List[str]]:
    """Load cached perf-gate overrides iff the file is a valid dict matching ``platform``."""
    if not overrides_cache.is_file():
        return None
    try:
        cached = json.loads(overrides_cache.read_text(encoding="utf-8"))
    except Exception as exc:
        log(f"Could not read {overrides_cache}: {exc}")
        return None
    if isinstance(cached, dict) and cached.get("platform") == platform and isinstance(cached.get("overrides"), list):
        return [str(x) for x in cached["overrides"]]
    cached_plat = cached.get("platform") if isinstance(cached, dict) else type(cached).__name__
    log(
        f"Ignoring {overrides_cache} (cached platform={cached_plat!r} != current {platform!r}); "
        "re-running 20-step perf gate"
    )
    return None


def _save_perf_gate_overrides(overrides_cache: Path, platform: str, overrides: Sequence[str]) -> None:
    overrides_cache.parent.mkdir(parents=True, exist_ok=True)
    payload = {"platform": platform, "overrides": [str(x) for x in overrides]}
    tmp = overrides_cache.with_name(f".{overrides_cache.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, overrides_cache)


def _resolve_perf_gate_overrides(
    *,
    spec: Dict[str, Any],
    iter_recipe_mod: Any,
    platform: str,
    vram: float,
    cap_gb: float,
    out_dir: Path,
    resume: Optional[Path],
    init_from: Optional[Path],
    base_overrides: Sequence[str],
    perf_dir: Path = Path("/tmp/perf_gate_iter21"),
    python_exe: str = sys.executable,
    train_script: Optional[Path] = None,
    repo_dir: Path = REPO,
) -> Tuple[int, List[str]]:
    """Resolve perf-gate overrides; runs 20-step perf gate on fresh start or resume platform mismatch."""
    overrides_cache = out_dir / "perf_gate_overrides.json"
    base_ov = list(base_overrides)

    if resume is not None:
        cached = _load_cached_perf_gate_overrides(overrides_cache, platform)
        if cached is not None:
            log(f"Loaded verified perf-gate overrides for resume (platform={platform}): {cached}")
            return 0, cached

    # On resume with missing/mismatched cache, run perf gate into /tmp/perf_gate_iter21 using
    # init_from=str(resume) so out_dir is never mutated while verifying VRAM safety on the new VM.
    gate_init_from = str(resume) if resume is not None else (str(init_from) if init_from is not None else None)
    script_path = str(train_script if train_script is not None else (MVD / "train_uni_v2.py"))
    initial_cmd, _ = iter_recipe_mod.build_train_cmd(
        recipe=iter_recipe_mod.get_recipe(spec["recipe"]),
        stage=spec["stage"],
        platform=platform,
        python_exe=python_exe,
        train_script=script_path,
        out_dir=str(perf_dir),
        inputs=spec.get("input_flags", {}),
        init_from=gate_init_from,
        overrides=[*base_ov, "log-every=5", "eval-every=999999", "save-every-minutes=999"],
        steps=20,
        vram_gb=vram,
    )
    attempts = _build_perf_gate_attempts(initial_cmd)
    last_rc = 1
    for attempt_idx, (label, extra_ov) in enumerate(attempts):
        shutil.rmtree(perf_dir, ignore_errors=True)
        perf_dir.mkdir(parents=True, exist_ok=True)
        attempt_ov = [*base_ov, *extra_ov]
        perf_cmd, perf_warns = iter_recipe_mod.build_train_cmd(
            recipe=iter_recipe_mod.get_recipe(spec["recipe"]),
            stage=spec["stage"],
            platform=platform,
            python_exe=python_exe,
            train_script=script_path,
            out_dir=str(perf_dir),
            inputs=spec.get("input_flags", {}),
            init_from=gate_init_from,
            overrides=[*attempt_ov, "log-every=5", "eval-every=999999", "save-every-minutes=999"],
            steps=20,
            vram_gb=vram,
        )
        for w in perf_warns:
            log(f"[perf-gate WARN] {w}")
        log(f"=== MANDATORY 20-STEP PERF GATE attempt {attempt_idx + 1}/{len(attempts)} ({label}) ===")
        log("[perf-gate] CMD: " + " ".join(perf_cmd))
        perf_rc, peak_gb, dt_perf, saw_oom = _run_perf_gate_once(perf_cmd, repo_dir, cap_gb)
        shutil.rmtree(perf_dir, ignore_errors=True)
        last_rc = perf_rc
        vram_ok = peak_gb <= cap_gb
        if perf_rc == 0 and vram_ok:
            _save_perf_gate_overrides(overrides_cache, platform, attempt_ov)
            log(
                f"=== 20-STEP PERF GATE PASSED ({label}, peak VRAM {peak_gb:.2f}/{cap_gb:.1f} GB) "
                f"in {dt_perf:.1f}s -> launching full 6,000-step iter21 ==="
            )
            return 0, attempt_ov
        reason = (
            f"peak VRAM {peak_gb:.2f} GB > cap {cap_gb:.1f} GB"
            if not vram_ok
            else ("OOM" if saw_oom else f"rc={perf_rc}")
        )
        log(f"20-step perf gate attempt '{label}' failed ({reason})")
        if attempt_idx + 1 < len(attempts):
            log(f"Falling back to next safer config: {attempts[attempt_idx + 1][0]}")
    log(f"HARD FAIL: all 20-step perf gate attempts failed (last rc={last_rc})")
    return (last_rc or 1), base_ov


def main() -> int:
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    configure_runtime_env()
    spec: Dict[str, Any] = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    os.environ["HF_TOKEN"] = token

    if importlib.util.find_spec("huggingface_hub") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    ensure_repo_master(spec["git_repo_url"], spec.get("git_branch", "master"))

    importlib.invalidate_caches()
    if str(MVD) not in sys.path:
        sys.path.insert(0, str(MVD))
    import hf_ckpt_sync as hs
    import iter_recipe
    import torch
    from huggingface_hub import HfApi

    tag, repo_id = spec["tag"], spec["repo_id"]
    out_dir = RUN_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_data_root(DATA_ROOT)

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / 1024**3
        cc_major = int(props.major)
    else:
        vram = 0.0
        cc_major = 0
    platform = platform_for_gpu(vram, cc_major)
    cap_gb = vram_cap_gb(vram)
    log(f"GPU vram={vram:.1f} GB, cc_major={cc_major} -> platform {platform} (VRAM cap <= {cap_gb:.1f} GB)")

    files = HfApi(token=token).list_repo_files(repo_id=repo_id, repo_type="dataset")
    plan = hs.plan_restore(files, tag)
    resume, init_from, _manifest_dst = _stage_all_inputs(
        token=token,
        repo_id=repo_id,
        plan=plan,
        spec=spec,
        out_dir=out_dir,
        data_root=DATA_ROOT,
        max_workers=min(8, os.cpu_count() or 8),
    )

    base_overrides: List[str] = list(spec.get("overrides", []))
    gate_rc, chosen_overrides = _resolve_perf_gate_overrides(
        spec=spec,
        iter_recipe_mod=iter_recipe,
        platform=platform,
        vram=vram,
        cap_gb=cap_gb,
        out_dir=out_dir,
        resume=resume,
        init_from=init_from,
        base_overrides=base_overrides,
    )
    if gate_rc != 0:
        return gate_rc

    cmd, warns = iter_recipe.build_train_cmd(
        recipe=iter_recipe.get_recipe(spec["recipe"]),
        stage=spec["stage"],
        platform=platform,
        python_exe=sys.executable,
        train_script=str(MVD / "train_uni_v2.py"),
        out_dir=str(out_dir),
        inputs=spec.get("input_flags", {}),
        resume=str(resume) if resume else None,
        init_from=str(init_from) if init_from else None,
        milestones=spec.get("milestones") or None,
        overrides=chosen_overrides,
        steps=spec.get("steps"),
        vram_gb=vram,
    )
    for w in warns:
        log(f"WARN {w}")
    log("CMD: " + " ".join(cmd))

    syncer = hs.Syncer(
        out_dir=out_dir,
        tag=tag,
        repo_id=repo_id,
        token=token,
        uploaded=set(plan["uploaded_milestones"]),
        log=log,
    )
    syncer.start()
    rc = 1
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
    finally:
        syncer.stop(final=True)
        TOKEN_PATH.unlink(missing_ok=True)
    log(f"train rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

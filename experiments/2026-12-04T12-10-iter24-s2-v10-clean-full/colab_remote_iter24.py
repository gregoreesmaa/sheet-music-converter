#!/usr/bin/env python3
"""Colab VM-side runner for Iter 24 (v10_iter24 + EXP-U02 substrates + EXP-U05 KL-Lock, 6k SFT + 20-step perf gate)."""
from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path("/content/repo")
MVD = REPO / "tmp-train" / "mvd"
SPEC_PATH = Path("/content/run_spec_iter24.json")
TOKEN_PATH = Path("/tmp/.hf_token")
DATA_ROOT = Path("/content/data")
RUN_ROOT = Path("/content/runs")


def log(msg: str) -> None:
    print(f"[colab-iter24] {msg}", flush=True)


def platform_for_vram(vram_gb: float) -> str:
    if vram_gb >= 70.0:
        return "colab_h100"
    if vram_gb >= 32.0:
        return "colab_a100"
    return "colab_l4"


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
    os.replace(p, dst)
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


def _download_and_extract_shards(
    token: str,
    repo_id: str,
    data_shards: Sequence[Sequence[str]],
    data_root: Path,
    max_workers: int = 4,
) -> None:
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
        shard_tmp = Path(f"/tmp/hf_shard_work_{idx:03d}")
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


def main() -> int:
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    spec: Dict[str, Any] = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    os.environ["HF_TOKEN"] = token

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

    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0.0
    platform = platform_for_vram(vram)
    log(f"GPU vram={vram:.1f} GB -> platform {platform}")

    files = HfApi(token=token).list_repo_files(repo_id=repo_id, repo_type="dataset")
    plan = hs.plan_restore(files, tag)
    resume: Optional[Path] = None
    init_from: Optional[Path] = None
    if plan["has_ckpt"]:
        for rf in plan["restore"]:
            _dl(token, repo_id, rf, out_dir / Path(rf).name)
        resume = out_dir / "uni_omr_v2_latest.pt"
        if not resume.is_file():
            resume = None
        log(f"restored {len(plan['restore'])} file(s) from HF latest/ -> resume={resume}")
    elif plan.get("has_ema_ckpt"):
        for rf in plan["restore"]:
            _dl(token, repo_id, rf, out_dir / Path(rf).name)
        ema_latest = out_dir / "uni_omr_v2_ema_latest.pt"
        if ema_latest.is_file():
            init_from = ema_latest
            log(f"HF latest/ missing uni_omr_v2_latest.pt; falling back to --init-from {ema_latest}")
    if resume is None and init_from is None and spec.get("init_hf_path"):
        init_from = _dl(token, repo_id, spec["init_hf_path"], Path("/content/init_iter24.pt"))
        log(f"warm-start --init-from {spec['init_hf_path']}")
    elif resume is not None and init_from is None and spec.get("init_hf_path"):
        # Keep the original warm-start checkpoint available on resume so iter_recipe can pin
        # --pseudo-rkl-ref-ckpt to the un-drifted pre-training anchor when EXP-U05 KL-Lock is on.
        _ov_map = {
            kv.split("=", 1)[0].lstrip("-").strip().lower(): kv.split("=", 1)[1].strip().lower()
            for kv in spec.get("overrides", [])
            if "=" in kv
        }
        _rkl_on = float(_ov_map.get("pseudo-struct-rkl-weight", "0") or 0.0) > 0.0
        _ema_on = _ov_map.get("pseudo-rkl-use-ema", "false") == "true"
        if _rkl_on and not _ema_on and "pseudo-rkl-ref-ckpt" not in _ov_map:
            init_from = _dl(token, repo_id, spec["init_hf_path"], Path("/content/init_iter24.pt"))
            log(f"resume KL-Lock anchor --pseudo-rkl-ref-ckpt {spec['init_hf_path']}")

    manifest_dst = DATA_ROOT / "iter24" / "uni_fullpage_iter24_colab.jsonl"
    _dl(token, repo_id, spec["manifest_hf_path"], manifest_dst)
    log(f"manifest ready: {manifest_dst} ({manifest_dst.stat().st_size / 1e6:.1f} MB)")

    _download_and_extract_shards(token, repo_id, spec.get("data_shards", []), DATA_ROOT, max_workers=4)

    sub_dir = Path("/content/data/exp_u02/substrates")
    if sub_dir.is_dir():
        n_sub = sum(1 for p in sub_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
        log(f"EXP-U02 substrates verified at {sub_dir}: {n_sub} image file(s)")

    # Mandatory 20-step perf gate on fresh start
    if resume is None:
        perf_dir = Path("/tmp/perf_gate_iter24")
        shutil.rmtree(perf_dir, ignore_errors=True)
        perf_dir.mkdir(parents=True, exist_ok=True)
        perf_cmd, _ = iter_recipe.build_train_cmd(
            recipe=iter_recipe.get_recipe(spec["recipe"]),
            stage=spec["stage"],
            platform=platform,
            python_exe=sys.executable,
            train_script=str(MVD / "train_uni_v2.py"),
            out_dir=str(perf_dir),
            inputs=spec.get("input_flags", {}),
            init_from=str(init_from) if init_from else None,
            overrides=[*spec.get("overrides", []), "log-every=1", "eval-every=999999", "save-every-minutes=999"],
            steps=20,
            vram_gb=None,
        )
        log("=== MANDATORY 20-STEP PERF GATE (Iter 24) ===")
        t_step5 = None
        t_perf = time.perf_counter()
        p_perf = subprocess.Popen(perf_cmd, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert p_perf.stdout is not None
        for line in p_perf.stdout:
            print(f"[perf-gate] {line}", end="", flush=True)
            if "step 5/20" in line and t_step5 is None:
                t_step5 = time.perf_counter()
        perf_rc = p_perf.wait()
        t_end = time.perf_counter()
        dt_perf = t_end - t_perf
        shutil.rmtree(perf_dir, ignore_errors=True)
        if perf_rc != 0:
            log(f"HARD FAIL: 20-step perf gate exited with rc={perf_rc} after {dt_perf:.1f}s")
            return perf_rc
        if t_step5 is not None and (t_end - t_step5) > 0:
            sps_6_20 = 15.0 / (t_end - t_step5)
            log(f"=== 20-STEP PERF GATE PASSED in {dt_perf:.1f}s (steps 6-20 steady-state: {sps_6_20:.3f} steps/s) -> launching full 6,000-step iter24 ===")
        else:
            log(f"=== 20-STEP PERF GATE PASSED in {dt_perf:.1f}s -> launching full 6,000-step iter24 ===")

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
        overrides=spec.get("overrides", []),
        steps=spec.get("steps"),
        vram_gb=None,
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
    log(f"Iter 24 finished with rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

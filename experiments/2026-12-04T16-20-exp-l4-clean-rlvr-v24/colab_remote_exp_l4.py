#!/usr/bin/env python3
"""Colab VM-side runner for EXP-L4 (Clean 3-Term Smooth Multiplicative RLVR v24_clean, 0% unlabeled, grad_accum=8)."""
from __future__ import annotations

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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO = Path("/content/repo")
MVD = REPO / "tmp-train" / "mvd"
SPEC_PATH = Path("/content/run_spec_exp_l4.json")
TOKEN_PATH = Path("/tmp/.hf_token")
DATA_ROOT = Path("/content/data")
RUN_ROOT = Path("/content/runs")


def log(msg: str) -> None:
    print(f"[colab-exp-l4] {msg}", flush=True)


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
    log(f"Downloading + extracting {len(pending)} shard(s) with {workers} worker(s)")

    def _process_one(item: Tuple[int, str, str, Path]) -> str:
        idx, hf_path, subdir, marker = item
        suffix = ".tar.gz" if hf_path.lower().endswith((".tar.gz", ".tgz")) else ".tar"
        shard_tmp = Path(f"/tmp/hf_shard_l4_work_{idx:03d}")
        tp = shard_tmp / f"shard_{idx:03d}{suffix}"
        dst = data_root / subdir
        try:
            _dl(token, repo_id, hf_path, tp, cache_dir=shard_tmp / "cache")
            _extract_archive(tp, dst)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("ok\n", encoding="utf-8")
            log(f"Extracted {hf_path} -> {dst}")
            return hf_path
        finally:
            shutil.rmtree(shard_tmp, ignore_errors=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_process_one, item) for item in pending]
        for fut in as_completed(futs):
            fut.result()


class GrpoHfSyncer:
    def __init__(self, out_dir: Path, hf_prefix: str, repo_id: str, token: str, uploaded: Set[str]) -> None:
        self.out_dir = out_dir
        self.hf_prefix = hf_prefix.rstrip("/")
        self.repo_id = repo_id
        self.token = token
        self.uploaded = set(uploaded)
        self._last_latest_mtime = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, final: bool = True) -> None:
        self._stop.set()
        self._thread.join(timeout=300)
        if final:
            self.sync_once()

    def sync_once(self) -> None:
        from huggingface_hub import HfApi

        api = HfApi(token=self.token)
        if not self.out_dir.is_dir():
            return
        for p in sorted(self.out_dir.glob("step_*.pt")):
            if p.name in self.uploaded:
                continue
            dst = f"{self.hf_prefix}/{p.name}"
            try:
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=dst,
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    commit_message=f"exp_l4: upload {p.name}",
                )
                self.uploaded.add(p.name)
                log(f"HF uploaded {p.name} -> {dst}")
            except Exception as e:
                log(f"HF upload warn ({p.name}): {e}")
        latest = self.out_dir / "latest.pt"
        if latest.is_file():
            mt = latest.stat().st_mtime
            if mt > self._last_latest_mtime:
                dst = f"{self.hf_prefix}/latest.pt"
                try:
                    api.upload_file(
                        path_or_fileobj=str(latest),
                        path_in_repo=dst,
                        repo_id=self.repo_id,
                        repo_type="dataset",
                        commit_message="exp_l4: update latest.pt",
                    )
                    self._last_latest_mtime = mt
                    log(f"HF uploaded latest.pt -> {dst}")
                except Exception as e:
                    log(f"HF upload warn (latest.pt): {e}")

    def _loop(self) -> None:
        while not self._stop.wait(timeout=120.0):
            self.sync_once()


def main() -> int:
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    spec: Dict[str, Any] = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    os.environ["HF_TOKEN"] = token

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    ensure_repo_master(spec["git_repo_url"], spec.get("git_branch", "master"))

    from huggingface_hub import HfApi

    tag = spec["tag"]
    repo_id = spec["repo_id"]
    hf_prefix = spec["hf_ckpt_prefix"].rstrip("/")
    out_dir = RUN_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=token)
    all_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    uploaded = {Path(f).name for f in all_files if f.startswith(f"{hf_prefix}/step_") and f.endswith(".pt")}

    resume_path: Optional[Path] = None
    init_path: Optional[Path] = None
    latest_hf = f"{hf_prefix}/latest.pt"
    if latest_hf in all_files:
        resume_path = _dl(token, repo_id, latest_hf, out_dir / "latest.pt")
        log(f"Restored HF {latest_hf} -> resume={resume_path}")
    else:
        init_path = _dl(token, repo_id, spec["init_hf_path"], Path("/content/init_exp_l4.pt"))
        log(f"Warm-start --init-from {spec['init_hf_path']} -> {init_path}")

    manifest_dst = DATA_ROOT / "iter24" / "uni_fullpage_iter24_colab.jsonl"
    _dl(token, repo_id, spec["manifest_hf_path"], manifest_dst)
    log(f"Manifest ready: {manifest_dst} ({manifest_dst.stat().st_size / 1e6:.1f} MB)")

    _download_and_extract_shards(token, repo_id, spec.get("data_shards", []), DATA_ROOT, max_workers=4)

    base_args = [
        sys.executable, "-u", str(MVD / "train_grpo_rlvr.py"),
        "--preset", "iter16_pro200m",
        "--bekern-full",
        "--aniso-patch-merger",
        "--max-mem-tokens", "6144",
        "--manifest", str(manifest_dst),
        "--verifier-version", "v24_clean",
        "--unlabeled-frac", "0.0",
        "--group-size", "4",
        "--batch-size", "1",
        "--grad-accum", "8",
        "--max-len", "1536",
        "--temperature", "0.7",
        "--top-p", "0.95",
        "--kl-beta", "0.04",
        "--lr", "1e-5",
        "--dr-grpo",
        "--zero-var-skip",
        "--bf16",
        "--grad-checkpoint",
    ]

    # Mandatory perf gate on fresh start (5 steps @ ga=8 = 160 full-page rollouts)
    perf_steps = int(spec.get("perf_gate_steps", 5))
    if resume_path is None and perf_steps > 0:
        perf_dir = Path("/tmp/perf_gate_exp_l4")
        shutil.rmtree(perf_dir, ignore_errors=True)
        perf_dir.mkdir(parents=True, exist_ok=True)
        perf_cmd = [
            *base_args,
            "--init-from", str(init_path),
            "--max-steps", str(perf_steps),
            "--save-every", "999999",
            "--log-every", "1",
            "--out-dir", str(perf_dir),
        ]
        log(f"=== MANDATORY {perf_steps}-STEP PERF GATE (EXP-L4 v24_clean, ga=8) ===")
        t0 = time.perf_counter()
        p_perf = subprocess.Popen(perf_cmd, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert p_perf.stdout is not None
        for line in p_perf.stdout:
            print(f"[perf-gate] {line}", end="", flush=True)
        perf_rc = p_perf.wait()
        shutil.rmtree(perf_dir, ignore_errors=True)
        if perf_rc != 0:
            log(f"HARD FAIL: {perf_steps}-step perf gate exited with rc={perf_rc} after {time.perf_counter()-t0:.1f}s")
            return perf_rc
        log(f"=== {perf_steps}-STEP PERF GATE PASSED in {time.perf_counter()-t0:.1f}s -> launching {spec.get('max_steps', 250)}-step EXP-L4 ===")

    cmd = [
        *base_args,
        "--max-steps", str(spec.get("max_steps", 250)),
        "--save-every", str(spec.get("save_every", 50)),
        "--log-every", "5",
        "--out-dir", str(out_dir),
    ]
    if resume_path is not None:
        cmd.extend(["--resume-from", str(resume_path)])
    else:
        cmd.extend(["--init-from", str(init_path)])
    log("CMD: " + " ".join(cmd))

    syncer = GrpoHfSyncer(out_dir=out_dir, hf_prefix=hf_prefix, repo_id=repo_id, token=token, uploaded=uploaded)
    syncer.start()
    rc = 1
    try:
        proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
    finally:
        syncer.stop(final=True)

    log(f"EXP-L4 finished with rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

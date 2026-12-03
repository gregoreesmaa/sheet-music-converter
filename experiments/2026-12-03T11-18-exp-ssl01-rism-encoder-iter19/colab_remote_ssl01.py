#!/usr/bin/env python3
"""Colab VM-side runner for EXP-SSL-01 (Supervised-Init RISM Real-HW Encoder SSL).

Reads ``/content/run_spec_ssl01.json`` and runs ``tmp-train/mvd/pretrain_ijepa_rism_v2.py``
warm-started from ``checkpoints/iter19_s2/milestones/step_002000_ema.pt`` on
``datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar`` while syncing milestone
checkpoints and logs to Hugging Face Private Dataset Hub.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Set

REPO = Path("/content/repo")
MVD = REPO / "tmp-train" / "mvd"
SPEC_PATH = Path("/content/run_spec_ssl01.json")
TOKEN_PATH = Path("/tmp/.hf_token")
DATA_ROOT = Path("/content/data")
RUN_ROOT = Path("/content/runs")


def log(msg: str) -> None:
    print(f"[colab-ssl01] {msg}", flush=True)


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


def _dl(token: str, repo_id: str, hf_path: str, dst: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dst.parent.mkdir(parents=True, exist_ok=True)
    cache = Path("/tmp/hf_dl_cache")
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
        res = subprocess.run([tar_bin, "-xf", str(archive_path), "-C", str(dst)], capture_output=True, text=True)
        if res.returncode == 0:
            return
        log(f"native tar rc={res.returncode}, falling back to tarfile: {res.stderr.strip()}")
    with tarfile.open(archive_path) as tf:
        tf.extractall(dst)


def _upload_file(api: Any, repo_id: str, local_path: Path, hf_path: str) -> bool:
    if not local_path.is_file():
        return False
    try:
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=hf_path,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"EXP-SSL-01 sync {local_path.name}",
        )
        log(f"Uploaded {local_path.name} ({local_path.stat().st_size / 1e6:.1f} MB) -> {hf_path}")
        return True
    except Exception as exc:
        log(f"WARN upload failed for {local_path.name}: {exc}")
        return False


def main() -> int:
    if not SPEC_PATH.is_file():
        log(f"ERROR: Missing {SPEC_PATH}")
        return 2
    if not TOKEN_PATH.is_file():
        log(f"ERROR: Missing {TOKEN_PATH}")
        return 2

    spec: Dict[str, Any] = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    os.environ["HF_TOKEN"] = token
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    repo_id = spec["repo_id"]
    tag = spec["tag"]
    hf_prefix = spec["hf_ckpt_prefix"].rstrip("/")

    ensure_repo_master(spec["git_repo_url"], spec.get("git_branch", "master"))

    # Download warm-start checkpoint
    init_dst = Path("/content/init/step_002000_ema.pt")
    if not init_dst.is_file():
        log(f"Downloading warm-start {spec['init_hf_path']}...")
        _dl(token, repo_id, spec["init_hf_path"], init_dst)
    log(f"Warm-start ready: {init_dst} ({init_dst.stat().st_size / 1e6:.1f} MB)")

    # Download & extract unlabeled real-HW RISM tar
    shard_hf = spec["unlabeled_tar_hf"]
    data_dst = DATA_ROOT / "exp_l2b_unlabeled"
    marker = data_dst / ".extracted.done"
    if not marker.is_file():
        tar_local = Path("/tmp/unlabeled_rism.tar")
        log(f"Downloading unlabeled RISM tar {shard_hf}...")
        _dl(token, repo_id, shard_hf, tar_local)
        _extract_archive(tar_local, data_dst)
        tar_local.unlink(missing_ok=True)
        marker.write_text("ok\n", encoding="utf-8")
    n_imgs = sum(1 for p in data_dst.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    log(f"Unlabeled RISM data ready: {n_imgs} images in {data_dst}")

    out_dir = RUN_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    stop_sync = threading.Event()
    uploaded_milestones: Set[str] = set()

    def _sync_loop() -> None:
        while not stop_sync.is_set():
            for pt in sorted(out_dir.glob("uni_omr_v2_ijepa_step*.pt")):
                if pt.name not in uploaded_milestones and not pt.name.endswith(".tmp"):
                    if _upload_file(api, repo_id, pt, f"{hf_prefix}/milestones/{pt.name}"):
                        uploaded_milestones.add(pt.name)
            stop_sync.wait(30.0)

    sync_thread = threading.Thread(target=_sync_loop, daemon=True)
    sync_thread.start()

    cmd = [
        sys.executable,
        "-u",
        str(MVD / "pretrain_ijepa_rism_v2.py"),
        "--init-from",
        str(init_dst),
        "--image-dir",
        str(data_dst),
        "--out-dir",
        str(out_dir),
        *spec["train_args"],
    ]
    log("Running: " + " ".join(cmd))
    rc = 1
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
    finally:
        stop_sync.set()
        sync_thread.join(timeout=60.0)
        # Final sync of all milestones + best + last + train log
        for pt in sorted(out_dir.glob("uni_omr_v2_ijepa_step*.pt")):
            if pt.name not in uploaded_milestones:
                _upload_file(api, repo_id, pt, f"{hf_prefix}/milestones/{pt.name}")
        for fn in ("uni_omr_v2_ijepa_best.pt", "uni_omr_v2_ijepa_last.pt", "vjepa21_train_log.json"):
            p = out_dir / fn
            if p.is_file():
                _upload_file(api, repo_id, p, f"{hf_prefix}/latest/{fn}")
        TOKEN_PATH.unlink(missing_ok=True)

    log(f"Finished rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

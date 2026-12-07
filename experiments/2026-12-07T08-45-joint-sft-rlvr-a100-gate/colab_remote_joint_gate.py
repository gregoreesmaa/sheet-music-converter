#!/usr/bin/env python3
"""Colab A100 VM-side runner for the 20-step Unified Joint SFT + RLVR perf & stability gate."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List

REPO = Path("/content/repo")
MVD = REPO / "tmp-train" / "mvd"
SPEC_PATH = Path("/content/run_spec_joint_gate.json")
TOKEN_PATH = Path("/tmp/.hf_token")
DATA_ROOT = Path("/content/data")
RUN_ROOT = Path("/content/runs")


def log(msg: str) -> None:
    print(f"[colab-joint-gate] {msg}", flush=True)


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
    cache = Path("/tmp/hf_dl_joint_gate")
    p = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=hf_path,
        token=token,
        local_dir=str(cache),
    )
    os.replace(p, dst)
    return dst


def _extract_tar(archive_path: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    tar_bin = shutil.which("tar")
    if tar_bin:
        res = subprocess.run([tar_bin, "-xf", str(archive_path), "-C", str(dst)], capture_output=True, text=True)
        if res.returncode == 0:
            return
    with tarfile.open(archive_path) as tf:
        tf.extractall(dst)


def build_unlabeled_manifest(unlab_dir: Path, raw_jsonl: Path, out_manifest: Path) -> Path:
    rows: List[Dict[str, Any]] = []
    if raw_jsonl.is_file():
        for line in raw_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rel = str(rec.get("tar_member") or rec.get("image_rel") or rec.get("image") or "").replace("\\", "/").lstrip("/")
            cand = unlab_dir / rel
            if not cand.is_file():
                cand = unlab_dir / Path(rel).name
            if cand.is_file():
                rows.append({"image": str(cand.resolve()), "domain": "unlabeled_real_hw"})
    if not rows:
        for p in sorted(unlab_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                rows.append({"image": str(p.resolve()), "domain": "unlabeled_real_hw"})
    if not rows:
        raise RuntimeError(f"No unlabeled images found in {unlab_dir}")
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    log(f"Built unlabeled manifest: {len(rows)} rows -> {out_manifest}")
    return out_manifest


def gpu_mem_snapshot(label: str) -> None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
        log(f"[nvidia-smi | {label}] {out}")
    except Exception as exc:
        log(f"[nvidia-smi | {label}] unavailable: {exc}")


def main() -> int:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    os.environ["HF_TOKEN"] = token

    ensure_repo_master(spec["git_repo_url"], spec.get("git_branch", "master"))
    gpu_mem_snapshot("pre-launch")

    # 1. Init checkpoint
    init_dst = Path("/content/init_joint_gate.pt")
    log(f"Downloading init ckpt: {spec['init_hf_path']}")
    _dl(token, spec["repo_id"], spec["init_hf_path"], init_dst)

    # 2. Verify SFT manifest (reusing pre-hydrated /content/data/iter25 + iter26_delta!)
    sft_manifest = Path(spec["sft_manifest_path"])
    if not sft_manifest.is_file():
        raise FileNotFoundError(f"Pre-hydrated SFT manifest missing: {sft_manifest}")
    log(f"Verified pre-hydrated SFT manifest: {sft_manifest} ({sft_manifest.stat().st_size / 1e6:.1f} MB)")

    # 3. Download & extract rlvr_megacorp_unlabeled_10k.tar if not already extracted
    unlab_dir = DATA_ROOT / "rlvr_10k"
    unlab_marker = DATA_ROOT / ".extracted" / "rlvr_10k.done"
    if not unlab_marker.is_file():
        tar_tmp = Path("/tmp/rlvr_10k.tar")
        log(f"Downloading {spec['unlabeled_tar_hf']}...")
        _dl(token, spec["repo_id"], spec["unlabeled_tar_hf"], tar_tmp)
        _extract_tar(tar_tmp, unlab_dir)
        tar_tmp.unlink(missing_ok=True)
        unlab_marker.parent.mkdir(parents=True, exist_ok=True)
        unlab_marker.write_text("ok\n", encoding="utf-8")
        log(f"Extracted unlabeled 10k tar -> {unlab_dir}")

    raw_unlab_jsonl = DATA_ROOT / "rlvr_10k_raw.jsonl"
    _dl(token, spec["repo_id"], spec["unlabeled_manifest_hf"], raw_unlab_jsonl)
    unlab_manifest = build_unlabeled_manifest(unlab_dir, raw_unlab_jsonl, DATA_ROOT / "rlvr_10k_resolved.jsonl")

    out_dir = RUN_ROOT / spec["tag"]
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-u",
        str(MVD / "train_joint_sft_rlvr.py"),
        "--init-from", str(init_dst),
        "--sft-manifest", str(sft_manifest),
        "--unlabeled-manifest", str(unlab_manifest),
        "--out-dir", str(out_dir),
        *spec["train_args"],
        "--execute",
    ]
    log(f"Launching 20-step Joint SFT+RLVR A100 gate: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    elapsed = time.time() - t0
    gpu_mem_snapshot("post-gate")

    ckpt_20 = out_dir / "step_000020_ema.pt"
    ckpt_latest = out_dir / "uni_omr_v2_joint_latest.pt"
    log(
        f"=== JOINT_A100_PERF_GATE rc={rc} elapsed={elapsed:.1f}s "
        f"ckpt_20={ckpt_20.is_file()} ckpt_latest={ckpt_latest.is_file()} ==="
    )
    if rc == 0 and ckpt_20.is_file():
        log("JOINT_A100_PERF_GATE: PASS")
    else:
        log("JOINT_A100_PERF_GATE: FAIL")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

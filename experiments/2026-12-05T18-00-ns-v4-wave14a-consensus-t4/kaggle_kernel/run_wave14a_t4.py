#!/usr/bin/env python3
"""Wave 14a: Dual-Teacher Consensus real_hw_pseudo Harvester on Kaggle 2x Tesla T4 (FP16 ONLY).

GPU 0 = Teacher A (`checkpoints/iter25_s2/milestones/step_004000_ema.pt`, SFT EMA)
GPU 1 = Teacher B (`checkpoints/exp_l5b_grpo_v23_iter25_6k/step_000200.pt`, RLVR 24/24 NC PASS)
Dataset = `gregoreesmaa/omr-ns-v4-wave14a-consensus-input` (1,500 unseen 20c_21c real-HW pages, 0.89 GB)
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

EXP_ID = "2026-12-05T18-00-ns-v4-wave14a-consensus-t4"
HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_OUT_PREFIX = "datasets/iter20/real_hw_pseudo_v4_wave14a_consensus_t4"
HF_LEDGER = f"runs/{EXP_ID}.json"
CKPT_A_HF = "checkpoints/iter25_s2/milestones/step_004000_ema.pt"
CKPT_B_HF = "checkpoints/exp_l5b_grpo_v23_iter25_6k/step_000200.pt"
WORK_ROOT = Path("/tmp/work_wave14a")


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}][wave14a] {msg}", flush=True)


def _load_hf_token() -> str:
    for cand in glob.glob("/kaggle/input/**/hf_token*", recursive=True) + glob.glob("/kaggle/input/**/token*", recursive=True):
        p = Path(cand)
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore").strip()
            if txt.startswith("hf_"):
                return txt
    tok = os.environ.get("HF_TOKEN", "").strip()
    assert tok.startswith("hf_"), "Missing HF_TOKEN in /kaggle/input/omr-hf-auth or env!"
    return tok


def _update_ledger(api, token: str, payload: dict) -> None:
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    lp = WORK_ROOT / "ledger.json"
    lp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    try:
        api.upload_file(
            path_or_fileobj=str(lp),
            path_in_repo=HF_LEDGER,
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            token=token,
        )
    except Exception as exc:
        _log(f"Warning: ledger upload failed: {exc}")


def main() -> int:
    t0 = time.time()
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    hf_token = _load_hf_token()
    os.environ["HF_TOKEN"] = hf_token

    import torch
    from huggingface_hub import HfApi, hf_hub_download

    n_gpus = torch.cuda.device_count()
    _log(f"Detected {n_gpus} CUDA GPU(s)")
    for i in range(n_gpus):
        props = torch.cuda.get_device_properties(i)
        _log(f"  GPU {i}: {props.name} | cc={props.major}.{props.minor} | VRAM={props.total_memory / (1024**3):.2f} GiB")

    api = HfApi()
    _update_ledger(api, hf_token, {
        "exp_id": EXP_ID,
        "provider": "kaggle_2xt4_fp16",
        "kernel": "gregoreesmaa/omr-ns-v4-wave14a-consensus-t4",
        "status": "running",
        "teacher_a": CKPT_A_HF,
        "teacher_b": CKPT_B_HF,
        "dataset": "kaggle:gregoreesmaa/omr-ns-v4-wave14a-consensus-input",
        "out_prefix": HF_OUT_PREFIX,
        "elapsed_minutes": 0.0,
    })

    # Locate input manifest & pages dir
    idx_hits = sorted(glob.glob("/kaggle/input/**/wave14a_input_1500.jsonl", recursive=True))
    assert idx_hits, "Missing wave14a_input_1500.jsonl in /kaggle/input!"
    input_manifest = Path(idx_hits[0])
    image_root = input_manifest.parent / "pages"
    assert image_root.is_dir(), f"Missing pages dir at {image_root}"
    _log(f"Input manifest: {input_manifest} | image_root: {image_root}")

    # Clone sheet-music-converter
    repo_dir = WORK_ROOT / "repo"
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    _log("Cloning sheet-music-converter master...")
    subprocess.run(
        ["git", "clone", "--depth", "1", "-b", "master", "https://github.com/gregoreesmaa/sheet-music-converter.git", str(repo_dir)],
        check=True,
    )

    # Download both teacher checkpoints
    ckpt_dir = WORK_ROOT / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Downloading Teacher A: {CKPT_A_HF}")
    ckpt_a = Path(hf_hub_download(HF_REPO_ID, CKPT_A_HF, repo_type="dataset", token=hf_token, local_dir=str(ckpt_dir)))
    _log(f"Downloading Teacher B: {CKPT_B_HF}")
    ckpt_b = Path(hf_hub_download(HF_REPO_ID, CKPT_B_HF, repo_type="dataset", token=hf_token, local_dir=str(ckpt_dir)))

    out_dir = WORK_ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-u",
        str(repo_dir / "scripts" / "kaggle_wave14_consensus_pseudo.py"),
        "--input-manifest", str(input_manifest),
        "--image-root", str(image_root),
        "--ckpt-a", str(ckpt_a),
        "--ckpt-b", str(ckpt_b),
        "--out-dir", str(out_dir),
        "--resume",
    ]
    if n_gpus >= 2:
        cmd.append("--dual-gpu")

    _log("Launching dual-teacher consensus runner: " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(repo_dir), check=False)
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    _log(f"Runner exited with code={proc.returncode} in {elapsed_min} min")

    # Package and upload all generated artifacts to HF
    uploaded = []
    for p in sorted(out_dir.glob("*")):
        if p.is_file() and p.stat().st_size > 0:
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=f"{HF_OUT_PREFIX}/{p.name}",
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                token=hf_token,
            )
            uploaded.append(p.name)
            _log(f"Uploaded {p.name} ({p.stat().st_size / 1e6:.2f} MB)")

    # Tar any bekern / subdirs if created
    for d in sorted(out_dir.iterdir()):
        if d.is_dir():
            tgz = WORK_ROOT / f"{d.name}.tar.gz"
            with tarfile.open(tgz, "w:gz") as tf:
                tf.add(d, arcname=d.name)
            api.upload_file(
                path_or_fileobj=str(tgz),
                path_in_repo=f"{HF_OUT_PREFIX}/{tgz.name}",
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                token=hf_token,
            )
            uploaded.append(tgz.name)
            _log(f"Uploaded dir tarball {tgz.name} ({tgz.stat().st_size / 1e6:.2f} MB)")

    _update_ledger(api, hf_token, {
        "exp_id": EXP_ID,
        "provider": "kaggle_2xt4_fp16",
        "kernel": "gregoreesmaa/omr-ns-v4-wave14a-consensus-t4",
        "status": "completed" if proc.returncode == 0 else f"error_rc_{proc.returncode}",
        "teacher_a": CKPT_A_HF,
        "teacher_b": CKPT_B_HF,
        "dataset": "kaggle:gregoreesmaa/omr-ns-v4-wave14a-consensus-input",
        "out_prefix": HF_OUT_PREFIX,
        "uploaded_files": uploaded,
        "elapsed_minutes": elapsed_min,
    })
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

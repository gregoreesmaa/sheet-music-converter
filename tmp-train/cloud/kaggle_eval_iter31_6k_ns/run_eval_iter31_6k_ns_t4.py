#!/usr/bin/env python3
"""Parallel 2x Tesla T4 (FP16) OMR-NorthStar v0.3 (261p, 24/24 NC) Eval Kernel.

Evaluates `checkpoints/iter31/uni_omr_v2_ema_step6k.pt` across 2 interleaved
shards in parallel:
  - cuda:0 -> `eval_uni_northstar_infer.py --shard-idx 0 --num-shards 2 --emit-ocr-regions --gated-no-dewarp`
  - cuda:1 -> `eval_uni_northstar_infer.py --shard-idx 1 --num-shards 2 --emit-ocr-regions --gated-no-dewarp`

Guardrails (`.agents/skills/cloud-kaggle/SKILL.md`):
  - FP16 ONLY on Turing T4 (SM 7.5) via `amp_utils.resolve_cuda_amp_dtype`.
  - Real Rust `assembly-serialize` built from `sheet-music-converter` + sibling `mscz-rs`
    (zero Python fallback compromise; bit-identical MusicXML 3.1 export).
  - Stages repo, checkpoint, eval tar, and preds in `/tmp` (NOT `/kaggle/working`),
    deleting `.tar` immediately after extraction.
  - Uploads both shard prediction folders + `ocr_regions_summary` JSONs in a single
    HF Private Hub commit to `evals/northstar_v0.3/iter31_6k_ema/`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Dict, List

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

KERNEL_SLUG = "gregoreesmaa/omr-eval-iter31-6k-ns-t4"
HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_CKPT_PATH = "checkpoints/iter31/uni_omr_v2_ema_step6k.pt"
HF_NS_TAR_PATH = "datasets/northstar_v0.3/northstar_eval_pack_v0.3_images.tar"
HF_OUT_DIR = "evals/northstar_v0.3/iter31_6k_ema"
HF_RUN_LEDGER = "runs/omr-eval-iter31-6k-ns-t4.json"

REPO_GIT_URL = "https://github.com/gregoreesmaa/sheet-music-converter.git"
MSCZ_RS_GIT_URL = "https://github.com/gregoreesmaa/mscz-rs.git"

WORK_ROOT = Path("/tmp/eval_iter31_6k_ns")


def _log(msg: str, tag: str = "NS-EVAL") -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}][{tag}] {msg}", flush=True)


def _read_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    for p in sorted(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True)):
        try:
            cand = Path(p).read_text(encoding="utf-8").strip()
            if cand:
                return cand
        except OSError:
            continue
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        cand = (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        if cand:
            return cand
    except Exception:
        pass
    raise RuntimeError(
        "HF_TOKEN not found in env, /kaggle/input/**/hf_token.txt (gregoreesmaa/omr-hf-auth), "
        "or kaggle_secrets."
    )


def _ensure_python_deps() -> None:
    needed: List[str] = []
    for mod, pkg in [
        ("huggingface_hub", "huggingface_hub"),
        ("PIL", "pillow"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("cv2", "opencv-python-headless"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        _log(f"Installing missing Python deps: {needed}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], check=True)


def _setup_repos_and_rust(work_root: Path) -> tuple[Path, str]:
    repo_root = work_root / "sheet-music-converter"
    mscz_root = work_root / "mscz-rs"

    if not (repo_root / ".git").exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                "master",
                "--single-branch",
                REPO_GIT_URL,
                str(repo_root),
            ],
            check=True,
        )
    if not (mscz_root / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", MSCZ_RS_GIT_URL, str(mscz_root)],
            check=True,
        )

    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=str(repo_root), text=True
    ).strip()
    mscz_commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=str(mscz_root), text=True
    ).strip()
    _log(f"sheet-music-converter @ {commit}, mscz-rs @ {mscz_commit}")

    # Ensure cargo / rustc available for building native Linux assembly-serialize
    cargo_bin_dir = Path.home() / ".cargo" / "bin"
    if cargo_bin_dir.is_dir():
        os.environ["PATH"] = f"{cargo_bin_dir}:{os.environ.get('PATH', '')}"

    if shutil.which("cargo") is None:
        _log("cargo not found; installing minimal rustup toolchain...")
        subprocess.run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
            shell=True,
            check=True,
        )
        os.environ["PATH"] = f"{cargo_bin_dir}:{os.environ.get('PATH', '')}"

    asm_bin = repo_root / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize"
    if not asm_bin.is_file():
        t_build = time.perf_counter()
        _log("Building Rust assembly-serialize (release)...")
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--manifest-path",
                str(repo_root / "converter" / "assembly-serialize" / "Cargo.toml"),
            ],
            check=True,
        )
        _log(f"Built {asm_bin} in {time.perf_counter() - t_build:.1f}s")
    assert asm_bin.is_file(), f"Missing built Rust binary: {asm_bin}"
    return repo_root, commit


def _stage_ckpt_and_pack(work_root: Path, hf_token: str) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    ckpt_dir = work_root / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Downloading checkpoint {HF_CKPT_PATH}...")
    ckpt_path = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            filename=HF_CKPT_PATH,
            local_dir=str(ckpt_dir),
            token=hf_token,
        )
    )
    _log(f"Checkpoint ready: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")

    pack_dir = work_root / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Downloading NorthStar v0.3 pack {HF_NS_TAR_PATH}...")
    tar_dl = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            filename=HF_NS_TAR_PATH,
            local_dir=str(work_root / "tar_dl"),
            token=hf_token,
        )
    )
    with tarfile.open(tar_dl, "r") as tf:
        tf.extractall(pack_dir)
    # Delete tar immediately to conserve disk
    try:
        tar_dl.unlink()
    except OSError:
        pass

    manifest_path = pack_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rec in manifest["pages"]:
        rel = str(rec["image_path"]).replace("\\", "/")
        abs_img = (pack_dir / rel).resolve()
        if not abs_img.is_file():
            raise FileNotFoundError(f"Missing extracted image: {abs_img}")
        rec["image_path"] = str(abs_img)
    abs_manifest_path = pack_dir / "manifest_abs.json"
    abs_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _log(f"Extracted {len(manifest['pages'])} NorthStar v0.3 pages -> {pack_dir}")
    return ckpt_path, abs_manifest_path


def _stream_pipe(proc: subprocess.Popen[str], tag: str) -> None:
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"[{tag}] {line}", end="", flush=True)


def _upload_ledger(api: Any, payload: Dict[str, Any]) -> None:
    tmp = WORK_ROOT / "run_ledger.json"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(tmp),
        path_in_repo=HF_RUN_LEDGER,
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        commit_message=f"ledger: {KERNEL_SLUG} status={payload.get('status')}",
    )


def main() -> int:
    t0 = time.perf_counter()
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    _ensure_python_deps()

    import torch
    from huggingface_hub import HfApi

    hf_token = _read_hf_token()
    api = HfApi(token=hf_token)

    n_gpus = torch.cuda.device_count()
    gpu_info = [
        {
            "idx": i,
            "name": torch.cuda.get_device_name(i),
            "cc": list(torch.cuda.get_device_capability(i)),
        }
        for i in range(n_gpus)
    ]
    _log(f"Detected {n_gpus} CUDA device(s): {gpu_info}")
    if n_gpus < 2:
        _log(f"WARNING: Expected 2x T4, found {n_gpus} GPU(s); falling back to single-GPU sharding.")

    _upload_ledger(
        api,
        {
            "kernel": KERNEL_SLUG,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "ckpt": HF_CKPT_PATH,
            "gpus": gpu_info,
        },
    )

    repo_root, commit = _setup_repos_and_rust(WORK_ROOT)
    ckpt_path, abs_manifest_path = _stage_ckpt_and_pack(WORK_ROOT, hf_token)

    preds_root = WORK_ROOT / "preds"
    shard0_dir = preds_root / "shard0"
    shard1_dir = preds_root / "shard1"
    shard0_dir.mkdir(parents=True, exist_ok=True)
    shard1_dir.mkdir(parents=True, exist_ok=True)

    infer_script = repo_root / "tmp-train" / "mvd" / "eval_uni_northstar_infer.py"

    def _spawn_shard(shard_idx: int, num_shards: int, gpu_idx: int, out_dir: Path) -> subprocess.Popen[str]:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        env["UNIOMR_TMPDIR"] = str(WORK_ROOT / f"tmp_s{shard_idx}")
        cmd = [
            sys.executable,
            str(infer_script),
            "--ckpt",
            str(ckpt_path),
            "--manifest",
            str(abs_manifest_path),
            "--pred-dir",
            str(out_dir),
            "--shard-idx",
            str(shard_idx),
            "--num-shards",
            str(num_shards),
            "--emit-ocr-regions",
            "--gated-no-dewarp",
            "--device",
            "cuda",
        ]
        _log(f"Launching shard {shard_idx}/{num_shards} on GPU {gpu_idx}: {' '.join(cmd)}")
        return subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

    t_eval = time.perf_counter()
    if n_gpus >= 2:
        p0 = _spawn_shard(0, 2, 0, shard0_dir)
        p1 = _spawn_shard(1, 2, 1, shard1_dir)
        th0 = threading.Thread(target=_stream_pipe, args=(p0, "GPU0-S0"), daemon=True)
        th1 = threading.Thread(target=_stream_pipe, args=(p1, "GPU1-S1"), daemon=True)
        th0.start()
        th1.start()
        rc0 = p0.wait()
        rc1 = p1.wait()
        th0.join()
        th1.join()
    else:
        p0 = _spawn_shard(0, 2, 0, shard0_dir)
        _stream_pipe(p0, "GPU0-S0")
        rc0 = p0.wait()
        p1 = _spawn_shard(1, 2, 0, shard1_dir)
        _stream_pipe(p1, "GPU0-S1")
        rc1 = p1.wait()

    eval_sec = round(time.perf_counter() - t_eval, 1)
    _log(f"Both shards finished in {eval_sec}s: rc0={rc0}, rc1={rc1}")

    # Copy top-level ocr_regions_summary & ns_infer_flags summaries for convenience
    for s_idx, s_dir in ((0, shard0_dir), (1, shard1_dir)):
        for fname in (
            f"ns_infer_flags.shard{s_idx}_of_2.json",
            f"ocr_regions_summary.shard{s_idx}_of_2.json",
        ):
            src = s_dir / fname
            if src.is_file():
                shutil.copy2(src, preds_root / fname)

    n_xml_s0 = len(list(shard0_dir.glob("*.musicxml")))
    n_xml_s1 = len(list(shard1_dir.glob("*.musicxml")))
    eval_meta = {
        "kernel": KERNEL_SLUG,
        "git_commit": commit,
        "ckpt": HF_CKPT_PATH,
        "gpus": gpu_info,
        "rc0": rc0,
        "rc1": rc1,
        "n_musicxml_shard0": n_xml_s0,
        "n_musicxml_shard1": n_xml_s1,
        "n_musicxml_total": n_xml_s0 + n_xml_s1,
        "eval_seconds": eval_sec,
        "total_seconds": round(time.perf_counter() - t0, 1),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    (preds_root / "eval_meta.json").write_text(json.dumps(eval_meta, indent=2), encoding="utf-8")
    _log(f"Eval summary: {json.dumps(eval_meta)}")

    # Upload both shard folders + ocr_regions_summary in ONE commit to HF Private Hub
    _log(f"Uploading predictions & OCR summaries to HF {HF_OUT_DIR}...")
    for attempt in range(3):
        try:
            api.upload_folder(
                folder_path=str(preds_root),
                path_in_repo=HF_OUT_DIR,
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                commit_message=f"eval: iter31_6k_ema NorthStar v0.3 2xT4 ({n_xml_s0}+{n_xml_s1} pages, rc={rc0}/{rc1})",
            )
            break
        except Exception as exc:  # noqa: BLE001
            _log(f"HF upload_folder retry {attempt + 1}/3: {exc}")
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError("Failed to upload predictions folder to HF after 3 attempts.")

    status = "complete" if (rc0 == 0 and rc1 == 0 and (n_xml_s0 + n_xml_s1) == 261) else "failed"
    eval_meta["status"] = status
    _upload_ledger(api, eval_meta)
    _log(f"ALL DONE: status={status} -> {HF_OUT_DIR}")
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())

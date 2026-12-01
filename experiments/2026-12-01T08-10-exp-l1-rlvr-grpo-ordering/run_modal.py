"""EXP-L1 (Modal A100-80GB): Sequence-Level Verifiable-Reward GRPO (1,500 steps).

Directly optimizes ``TokLCS + BarNoteF1 + sys_completeness - RBE - staff_drop`` via
group-normalized clipped GRPO with reverse KL against frozen ``pi_ref`` interleaved
with printed/HW SFT anchor steps (``--rlvr-every 2``).

Warm-starts from HF ``checkpoints/iter16b_s2/milestones/step_012000_ema.pt``
(all-time record S_note 0.8071, All-45 0.7426/0.7357) with frozen Iter 14 v2a teacher
(``--kd-hw-scale 0.0``), ``--struct-token-loss-weight 3.0``, ``v5_iter16b_24k``
stratified sampling on the Iter 16b manifest, and syncs rolling ``latest/`` + exact
milestones (500, 1000, 1500) to HF ``checkpoints/exp_l1_rlvr_grpo/``.

Launch detached from repo root:
    .\\.venv\\Scripts\\modal.exe run --detach experiments/2026-12-01T08-10-exp-l1-rlvr-grpo-ordering/run_modal.py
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

EXP_ID = "2026-12-01T08-10-exp-l1-rlvr-grpo-ordering"
APP_NAME = "omr-exp-l1-rlvr-grpo"
HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_CKPT_PREFIX = "checkpoints/exp_l1_rlvr_grpo"
INIT_HF_PATH = "checkpoints/iter16b_s2/milestones/step_012000_ema.pt"
TEACHER_HF_PATH = "checkpoints/iter14_v2a_stage2_16k/uni_omr_v2_ema_latest.pt"

_THIS = Path(__file__).resolve()
REPO_ROOT = _THIS.parents[2] if len(_THIS.parents) > 2 else _THIS.parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("omr-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("hf-secret")

# Match cached exp-arch02 / modal_runner.py base layers for fast (~2s) code-only rebuilds.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "tar", "libglib2.0-0", "libgl1")
    .pip_install(
        "torch==2.14.1",
        "torchvision",
        "huggingface_hub>=0.26",
        "pillow",
        "numpy",
        "opencv-python-headless",
        "scipy",
        "tqdm",
        "music21",
        "verovio",
        "timm",
        "einops",
        "pyyaml",
        "safetensors",
    )
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "HUGGINGFACE_HUB_CACHE": "/vol/hf_cache/hub",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(
        "tmp-train/mvd",
        remote_path="/workspace/mvd",
        ignore=[
            "__pycache__",
            "**/__pycache__",
            "*.pyc",
            "*.pyo",
            "*.pt",
            "*.onnx",
            "*.png",
            "*.jpg",
            "*.npz",
            "*.npy",
            "*.tar",
        ],
    )
)


DATA_SHARDS: List[Tuple[str, str]] = [
    *[
        (f"datasets/iter15_v2a/shards/iter15_shard_{i:02d}.tar", "iter15_local_data")
        for i in range(14)
    ],
    ("datasets/rism_hw_5707.tar", "unlabeled-10k-real/rism_hw"),
    ("datasets/iter16a/iter16_manifest_and_bekerns.tar.gz", "iter16_data"),
    ("datasets/iter16a/hwsim_v08_train.tar", "hwsim-v08-train"),
    ("datasets/iter16a/real_hw_strips_iter7.tar", "real-hw-strips-iter7"),
    ("datasets/iter16b/hwsim_v09_train_00.tar", "hwsim-v09-train"),
    ("datasets/iter16b/hwsim_v09_train_01.tar", "hwsim-v09-train"),
    ("datasets/iter16b/hwsim_v09_train_02.tar", "hwsim-v09-train"),
    ("datasets/iter16b/hwsim_v091_sq_train_00.tar", "hwsim-v091-sq-train"),
    ("datasets/iter16b/hwsim_v091_sq_train_01.tar", "hwsim-v091-sq-train"),
    ("datasets/iter16b/hwsim_v091_archival_train.tar", "hwsim-v091-archival-train"),
    ("datasets/iter16b/iter16b_real_hw_and_manifest.tar.gz", "."),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(path=dest_dir)


def _unpack_one_shard(
    hf_path: str,
    rel_dest: str,
    data_root: Path,
    dl_root: Path,
    token: str | None,
) -> Tuple[str, float]:
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    dest_dir = data_root if rel_dest == "." else (data_root / rel_dest)

    # Reuse cached rism_hw_5707 on Modal Volume if already unpacked there.
    if hf_path == "datasets/rism_hw_5707.tar":
        vol_rism = Path("/vol/datasets/rism_hw_5707")
        if vol_rism.is_dir() and any(vol_rism.iterdir()):
            dest_dir.parent.mkdir(parents=True, exist_ok=True)
            if not dest_dir.exists():
                os.symlink(str(vol_rism), str(dest_dir))
            return f"{hf_path} (symlinked /vol/datasets/rism_hw_5707)", time.perf_counter() - t0

    local_tar = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=hf_path,
            repo_type="dataset",
            token=token,
            local_dir=str(dl_root),
            cache_dir="/tmp/hf_cache_shards",
        )
    )
    _extract_tar(local_tar, dest_dir)
    try:
        local_tar.unlink(missing_ok=True)
    except OSError:
        pass
    return hf_path, time.perf_counter() - t0


def _prepare_data(data_root: Path, token: str | None) -> Path:
    """Download and extract all Iter 16b shards onto fast local NVMe SSD."""
    manifest_path = data_root / "iter16b_data" / "uni_fullpage_iter16b_colab.jsonl"
    sentinel = data_root / ".iter16b_unpacked_ok"
    if sentinel.is_file() and manifest_path.is_file():
        print(f"[data] Reusing already-unpacked dataset at {data_root}", flush=True)
        return manifest_path

    data_root.mkdir(parents=True, exist_ok=True)
    dl_root = Path("/tmp/hf_dl_shards")
    dl_root.mkdir(parents=True, exist_ok=True)

    print(
        f"[data] Downloading & extracting {len(DATA_SHARDS)} HF shards -> {data_root} (6 threads)...",
        flush=True,
    )
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {
            pool.submit(_unpack_one_shard, hf_p, rel_d, data_root, dl_root, token): hf_p
            for hf_p, rel_d in DATA_SHARDS
        }
        done = 0
        for fut in as_completed(futs):
            label, dt = fut.result()
            done += 1
            print(f"  [data {done:2d}/{len(DATA_SHARDS)}] {label} ({dt:.1f}s)", flush=True)

    shutil.rmtree(dl_root, ignore_errors=True)
    shutil.rmtree("/tmp/hf_cache_shards", ignore_errors=True)

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Expected manifest at {manifest_path} after extraction")

    # Quick integrity check on manifest paths.
    lines = [ln for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sample_idx = sorted({0, len(lines) // 4, len(lines) // 2, (3 * len(lines)) // 4, len(lines) - 1})
    missing = 0
    for idx in sample_idx:
        rec = json.loads(lines[idx])
        if not Path(rec["image"]).is_file():
            missing += 1
            print(f"  [WARN] Missing sample image: {rec['image']}", flush=True)
    print(
        f"[data] Ready in {time.perf_counter() - t0:.1f}s | manifest={manifest_path} "
        f"({len(lines)} rows, spot-check missing={missing}/{len(sample_idx)})",
        flush=True,
    )
    if missing > 0:
        raise RuntimeError(f"Manifest path spot-check failed ({missing} missing)")

    sentinel.write_text(_utc_now() + "\n", encoding="utf-8")
    return manifest_path


def _download_ckpt(hf_path: str, local_dst: Path, token: str | None) -> Path:
    from huggingface_hub import hf_hub_download

    if local_dst.is_file() and local_dst.stat().st_size > 1_000_000:
        print(f"[ckpt] Reusing {local_dst}", flush=True)
        return local_dst
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[ckpt] Downloading {hf_path} from {HF_REPO_ID}...", flush=True)
    dl_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=hf_path,
        repo_type="dataset",
        token=token,
    )
    shutil.copy2(dl_path, local_dst)
    size_mb = local_dst.stat().st_size / (1024 * 1024)
    print(f"[ckpt] Ready: {local_dst} ({size_mb:.1f} MB in {time.perf_counter() - t0:.1f}s)", flush=True)
    return local_dst


class _HFSyncWatcher:
    """Background daemon that commits Modal Volume and syncs milestones + rolling latest/ to HF."""

    def __init__(self, out_dir: Path, token: str | None, latest_interval_s: float = 900.0) -> None:
        self.out_dir = out_dir
        self.token = token
        self.latest_interval_s = latest_interval_s
        self._stop = threading.Event()
        self._uploaded_milestones: Dict[str, float] = {}
        self._last_latest_sync = 0.0
        self._last_vol_commit = 0.0
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop_and_final_sync(self) -> None:
        self._stop.set()
        self._thread.join(timeout=120.0)
        self.sync_once(force_latest=True)

    def _upload(self, api: Any, local_path: Path, hf_rel: str) -> None:
        if not local_path.is_file():
            return
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=hf_rel,
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                commit_message=f"exp_l1_rlvr_grpo: sync {hf_rel}",
            )
            mb = local_path.stat().st_size / (1024 * 1024)
            print(f"[hf-sync] Uploaded {hf_rel} ({mb:.1f} MB)", flush=True)
        except Exception as exc:
            print(f"[hf-sync] WARN failed to upload {hf_rel}: {exc}", flush=True)

    def sync_once(self, *, force_latest: bool = False) -> None:
        from huggingface_hub import HfApi

        api = HfApi(token=self.token)
        now = time.time()
        committed = False

        # 1. Immediately upload any new/updated milestone files (step_000500_ema.pt, etc.)
        for mp in sorted(self.out_dir.glob("step_*_ema.pt")):
            mtime = mp.stat().st_mtime
            if self._uploaded_milestones.get(mp.name, 0.0) < mtime:
                if not committed:
                    vol.commit()
                    committed = True
                    self._last_vol_commit = now
                self._upload(api, mp, f"{HF_CKPT_PREFIX}/milestones/{mp.name}")
                self._uploaded_milestones[mp.name] = mtime

        # 2. Periodic Modal Volume commit (every 5 min) + HF rolling latest/ sync (every 15 min)
        if not committed and (now - self._last_vol_commit) >= 300.0:
            try:
                vol.commit()
                self._last_vol_commit = now
            except Exception as exc:
                print(f"[vol-sync] WARN vol.commit() failed: {exc}", flush=True)

        if force_latest or (now - self._last_latest_sync) >= self.latest_interval_s:
            if not committed:
                try:
                    vol.commit()
                    self._last_vol_commit = now
                except Exception:
                    pass
            for fname in ("uni_omr_v2_ema_latest.pt", "uni_omr_v2_latest.pt", "train_log.json"):
                fp = self.out_dir / fname
                if fp.is_file():
                    self._upload(api, fp, f"{HF_CKPT_PREFIX}/latest/{fname}")
            self._last_latest_sync = now

    def _loop(self) -> None:
        while not self._stop.wait(60.0):
            try:
                self.sync_once(force_latest=False)
            except Exception as exc:
                print(f"[hf-sync] WARN loop error: {exc}", flush=True)


def _build_train_cmd(
    *,
    manifest_path: Path,
    strip_dir: Path,
    rism_dir: Path,
    init_ckpt: Path,
    teacher_ckpt: Path,
    out_dir: Path,
    batch_size: int,
    grad_accum: int,
    steps: int,
    resume_from: Path | None,
) -> List[str]:
    cmd = [
        sys.executable,
        "-u",
        "/workspace/mvd/train_uni_v2.py",
        "--preset", "iter15_pro200m",
        "--rlvr-grpo",
        "--rlvr-group-size", "4",
        "--rlvr-temp", "0.70",
        "--rlvr-top-p", "0.92",
        "--rlvr-kl-beta", "0.04",
        "--rlvr-clip-eps", "0.20",
        "--rlvr-every", "2",
        "--adaptive-ink-target",
        "--curriculum", "mixed",
        "--fullpage-frac", "0.85",
        "--hw-frac", "0.30",
        "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum),
        "--strip-batch-size", "8",
        "--fullpage-manifest", str(manifest_path),
        "--hw-strip-dirs", str(strip_dir),
        "--rism-style-dir", str(rism_dir),
        "--fullpage-max-dim", "1536",
        "--multi-scale",
        "--fixed-hw-buckets",
        "--max-seq-len", "3584",
        "--max-systems-per-page", "16",
        "--struct-token-loss-weight", "3.0",
        "--canonicalize-strips",
        "--use-sys-count-aux",
        "--cass-batch-prob", "0.5",
        "--cass-prob", "0.30",
        "--cass-start-frac", "0.05",
        "--stratified-fullpage",
        "--stratified-preset", "v5_iter16b_24k",
        "--optimizer", "muon",
        "--muon-lr", "0.00005",
        "--lr", "0.00003",
        "--weight-decay", "0.01",
        "--no-decay-1d",
        "--grad-clip", "1.0",
        "--lr-schedule", "wsd",
        "--warmup-steps", "100",
        "--wsd-decay-frac", "0.20",
        "--min-lr-ratio", "0.05",
        "--schema-mask-v1",
        "--bd3-repair-weight", "0.25",
        "--bd3-n-views", "1",
        "--stroke-hog-weight", "0.15",
        "--state-token-loss-weight", "2.5",
        "--expr-token-loss-weight", "2.5",
        "--label-smoothing", "0.05",
        "--mixstyle-prob", "0.0",
        "--tok-dropout", "0.12",
        "--augment",
        "--aug-prob", "0.75",
        "--rism-fda-prob", "0.25",
        "--rism-adain-prob", "0.20",
        "--rism-fda-beta", "0.02",
        "--teacher-ckpt", str(teacher_ckpt),
        "--teacher-max-dim", "1024",
        "--kd-beta", "0.5",
        "--kd-alpha", "0.30",
        "--kd-temp", "1.5",
        "--kd-teacher-ce-cap", "1.5",
        "--kd-hw-scale", "0.0",
        "--kd-prob", "0.5",
        "--kd-stop-frac", "0.65",
        "--steps", str(steps),
        "--ema-milestone-steps", "500,1000,1500",
        "--save-ema-milestones", "0",
        "--keep-ema-milestones", "0",
        "--gpu-ema-decay", "0.9985",
        "--gpu-ema-every", "5",
        "--save-every-minutes", "5.0",
        "--val-count", "16",
        "--val-real-hw-count", "16",
        "--eval-every", "500",
        "--eval-ema-only",
        "--eval-max-len", "1024",
        "--best-min-step", "500",
        "--num-workers", "6",
        "--prefetch-threads", "0",
        "--log-every", "10",
        "--seed", "42",
        "--bf16",
        "--grad-checkpoint",
        "--device", "cuda",
        "--out-dir", str(out_dir),
    ]
    if resume_from is not None and resume_from.is_file():
        cmd.extend(["--resume", str(resume_from)])
    else:
        cmd.extend(["--init-from", str(init_ckpt)])
    return cmd


@app.function(
    gpu="A100-80GB",
    timeout=6 * 3600,
    volumes={"/vol": vol},
    secrets=[hf_secret],
    image=image,
)
def run_train(steps: int = 1500, batch_size: int = 2, grad_accum: int = 4) -> Dict[str, Any]:
    import torch
    from huggingface_hub import HfApi

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    token = os.environ.get("HF_TOKEN")

    assert torch.cuda.is_available(), "CUDA GPU required"
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    assert cc[0] >= 8, f"Native BF16 requires Ampere+ (cc>=8), got {gpu_name} cc={cc}"

    started_at = _utc_now()
    t_all = time.perf_counter()
    print(
        f"[exp-l1] Starting {EXP_ID} | GPU={gpu_name} ({vram_gb:.1f} GB, cc={cc[0]}.{cc[1]}) "
        f"| torch={torch.__version__} | steps={steps} | bs={batch_size} ga={grad_accum}",
        flush=True,
    )

    data_root = Path("/content/data")
    manifest_path = _prepare_data(data_root, token)
    strip_dir = data_root / "real-hw-strips-iter7"
    rism_dir = data_root / "unlabeled-10k-real" / "rism_hw"

    ckpt_cache = Path("/tmp/init_ckpts")
    init_ckpt = _download_ckpt(INIT_HF_PATH, ckpt_cache / "iter16b_s2_step_012000_ema.pt", token)
    teacher_ckpt = _download_ckpt(TEACHER_HF_PATH, ckpt_cache / "iter14_v2a_teacher_ema.pt", token)

    out_dir = Path("/vol/ckpts/exp_l1_rlvr_grpo")
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = out_dir / "uni_omr_v2_latest.pt"
    if not resume_ckpt.is_file():
        resume_ckpt = None
    else:
        print(f"[exp-l1] Resuming from existing Volume checkpoint: {resume_ckpt}", flush=True)

    watcher = _HFSyncWatcher(out_dir=out_dir, token=token, latest_interval_s=900.0)
    watcher.start()

    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/mvd:" + env.get("PYTHONPATH", "")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Try requested (batch_size, grad_accum); auto-fallback to (1, 8) on CUDA OOM.
    attempts = [(batch_size, grad_accum)]
    if batch_size > 1:
        attempts.append((1, max(1, batch_size * grad_accum)))

    rc = -1
    used_bs, used_ga = batch_size, grad_accum
    try:
        for attempt_idx, (bs, ga) in enumerate(attempts):
            used_bs, used_ga = bs, ga
            cmd = _build_train_cmd(
                manifest_path=manifest_path,
                strip_dir=strip_dir,
                rism_dir=rism_dir,
                init_ckpt=init_ckpt,
                teacher_ckpt=teacher_ckpt,
                out_dir=out_dir,
                batch_size=bs,
                grad_accum=ga,
                steps=steps,
                resume_from=resume_ckpt,
            )
            print(
                f"\n[exp-l1] Launch attempt {attempt_idx + 1}/{len(attempts)} "
                f"(bs={bs}, ga={ga}, eff_bs={bs * ga}):\n  {' '.join(cmd)}\n",
                flush=True,
            )
            oom_seen = False
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                if "OutOfMemoryError" in line or "CUDA out of memory" in line:
                    oom_seen = True
            rc = proc.wait()
            if rc == 0:
                break
            if oom_seen and attempt_idx + 1 < len(attempts):
                print(
                    f"[exp-l1] Detected CUDA OOM at bs={bs}, ga={ga}; "
                    f"retrying with bs={attempts[attempt_idx + 1][0]}, ga={attempts[attempt_idx + 1][1]}...",
                    flush=True,
                )
                resume_ckpt = out_dir / "uni_omr_v2_latest.pt"
                if not resume_ckpt.is_file():
                    resume_ckpt = None
                continue
            raise RuntimeError(f"train_uni_v2.py exited with rc={rc}")
    finally:
        watcher.stop_and_final_sync()

    elapsed_s = time.perf_counter() - t_all
    finished_at = _utc_now()
    milestones_found = sorted(p.name for p in out_dir.glob("step_*_ema.pt"))
    ledger = {
        "exp_id": EXP_ID,
        "status": "COMPLETED" if rc == 0 else "FAILED",
        "platform": "modal_a100_80gb",
        "gpu": gpu_name,
        "steps": steps,
        "batch_size": used_bs,
        "grad_accum": used_ga,
        "init_hf_path": INIT_HF_PATH,
        "teacher_hf_path": TEACHER_HF_PATH,
        "hf_ckpt_prefix": HF_CKPT_PREFIX,
        "milestones": milestones_found,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "elapsed_s": round(elapsed_s, 1),
    }
    ledger_local = out_dir / f"{EXP_ID}_run.json"
    ledger_local.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    vol.commit()

    api = HfApi(token=token)
    api.upload_file(
        path_or_fileobj=str(ledger_local),
        path_in_repo=f"runs/{EXP_ID}.json",
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        commit_message=f"exp_l1_rlvr_grpo: upload run ledger ({EXP_ID})",
    )
    print(f"\n[exp-l1] DONE in {elapsed_s / 3600:.2f}h | milestones={milestones_found}", flush=True)
    return ledger


@app.local_entrypoint()
def main(steps: int = 1500, batch_size: int = 2, grad_accum: int = 4) -> None:
    fc = run_train.spawn(steps=steps, batch_size=batch_size, grad_accum=grad_accum)
    print(f"[spawned] app={APP_NAME} function_call_id={fc.object_id}", flush=True)

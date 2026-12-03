#!/usr/bin/env python3
"""Colab VM-side runner for EXP-L2b (Verifier v2 + Dr. GRPO + 70% HW/T4 + 30% Unlabeled Real-HW).

Reads ``/content/run_spec_grpo_l2b.json`` and runs ``tmp-train/mvd/train_grpo_rlvr.py``
warm-started from ``checkpoints/iter19_s2/milestones/step_002000_ema.pt`` while syncing
milestone checkpoints and ``latest.pt`` to Hugging Face Private Dataset Hub.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO = Path("/content/repo")
MVD = REPO / "tmp-train" / "mvd"
SPEC_PATH = Path("/content/run_spec_grpo_l2b.json")
TOKEN_PATH = Path("/tmp/.hf_token")
DATA_ROOT = Path("/content/data")
RUN_ROOT = Path("/content/runs")


def log(msg: str) -> None:
    print(f"[colab-grpo-l2b] {msg}", flush=True)


def ensure_repo_master(repo_url: str, branch: str = "master") -> str:
    """Clone or fast-reset ``sheet-music-converter @ master`` into ``/content/repo``."""
    if (REPO / ".git").is_dir():
        log(f"Updating existing repo {REPO} -> origin/{branch}")
        subprocess.run(
            ["git", "-C", str(REPO), "fetch", "--depth", "1", "origin", branch],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(REPO), "reset", "--hard", f"origin/{branch}"],
            check=True,
        )
    else:
        if REPO.exists():
            shutil.rmtree(REPO)
        log(f"Cloning {repo_url} (branch={branch}) -> {REPO}")
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(REPO)],
            check=True,
        )
    sha = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    log(f"Repo ready at {REPO} @ {sha}")
    return sha


def shard_marker_path(data_root: Path, hf_path: str) -> Path:
    safe = hf_path.replace("\\", "/").strip("/").replace("/", "__")
    return data_root / ".extracted" / f"{safe}.done"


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
    name_lower = archive_path.name.lower()
    is_gz = name_lower.endswith(".tar.gz") or name_lower.endswith(".tgz")
    tar_bin = shutil.which("tar")
    if tar_bin:
        if is_gz:
            pigz_bin = shutil.which("pigz")
            if pigz_bin:
                cmd = [tar_bin, "--use-compress-program", pigz_bin, "-xf", str(archive_path), "-C", str(dst)]
            else:
                cmd = [tar_bin, "-xzf", str(archive_path), "-C", str(dst)]
        else:
            cmd = [tar_bin, "-xf", str(archive_path), "-C", str(dst)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return
        log(f"native tar rc={res.returncode} for {archive_path.name}, falling back to tarfile: {res.stderr.strip()}")
    with tarfile.open(archive_path) as tf:
        try:
            tf.extractall(dst, filter="data")
        except TypeError:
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
        marker = shard_marker_path(data_root, hf_path)
        if marker.is_file():
            continue
        pending.append((idx, hf_path, subdir, marker))
    if not pending:
        return

    workers = max(1, min(max_workers, len(pending)))
    log(f"Downloading + extracting {len(pending)} shard(s) with {workers} parallel worker(s)")

    def _process_one(item: Tuple[int, str, str, Path]) -> str:
        idx, hf_path, subdir, marker = item
        suffix = ".tar.gz" if hf_path.lower().endswith((".tar.gz", ".tgz")) else ".tar"
        shard_tmp = Path(f"/tmp/hf_shard_grpo_l2b_work_{idx:03d}")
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


def build_merged_labeled_manifest(
    labeled_dir: Path,
    exp_d8_dir: Path,
    exp_d8_manifest: Optional[Path],
    out_manifest: Path,
) -> Path:
    """Merge compact labeled curriculum + EXP-D8 T4/20c-21c bekern-full shard into one JSONL."""
    merged: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}

    # 1. Compact labeled curriculum (real_hw_archival, real_hw_stitched, synth_hw, printed, neg_control)
    base_mp = labeled_dir / "manifest_labeled.jsonl"
    if not base_mp.is_file():
        raise FileNotFoundError(f"Expected labeled manifest missing: {base_mp}")
    for line in base_mp.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        img_p = (labeled_dir / rec["image"]).resolve()
        if not img_p.is_file():
            continue
        beks_abs = [(labeled_dir / b).resolve() for b in rec.get("bekerns", [])]
        if beks_abs and not all(b.is_file() for b in beks_abs):
            continue
        dom = str(rec.get("domain", "unknown")).strip().lower()
        out_rec: Dict[str, Any] = {
            "image": str(img_p),
            "bekerns": [str(b) for b in beks_abs],
            "domain": dom,
        }
        if rec.get("layer_mask") is not None:
            out_rec["layer_mask"] = int(rec["layer_mask"])
        merged.append(out_rec)
        counts[dom] = counts.get(dom, 0) + 1

    # 2. EXP-D8 v0.10.14 native bekern-full HW shard (750 pages: 20c-21c modern + T4 quartet + dense polyphony)
    if exp_d8_manifest is not None and exp_d8_manifest.is_file():
        d8_added = 0
        d8_t4 = 0
        for line in exp_d8_manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not rec.get("ok", True):
                continue
            img_rel = rec.get("image_rel") or rec.get("image")
            beks_rel = rec.get("bekerns_rel") or rec.get("bekerns") or []
            if not img_rel or not beks_rel:
                continue
            img_p = (exp_d8_dir / img_rel).resolve()
            if not img_p.is_file():
                continue
            beks_abs = [(exp_d8_dir / b).resolve() for b in beks_rel]
            if not all(b.is_file() for b in beks_abs):
                continue
            pool = str(rec.get("pool", "")).lower()
            cluster = str(rec.get("cluster", "")).lower()
            is_t4 = ("openscore_sq" in pool) or ("dense_polyphony" in cluster) or ("quartet" in str(rec.get("slug", "")).lower())
            dom = "synth_hw_t4_quartet" if is_t4 else "synth_hw_exp_d8"
            merged.append(
                {
                    "image": str(img_p),
                    "bekerns": [str(b) for b in beks_abs],
                    "domain": dom,
                    "layer_mask": 15,
                }
            )
            d8_added += 1
            if is_t4:
                d8_t4 += 1
            counts[dom] = counts.get(dom, 0) + 1
        log(f"Merged EXP-D8 shard_04: {d8_added} pages ({d8_t4} T4/4-staff tagged)")

    if not merged:
        raise RuntimeError("Merged labeled manifest is empty!")

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8") as fh:
        for rec in merged:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log(f"Built merged labeled manifest ({len(merged)} rows): {counts} -> {out_manifest}")
    return out_manifest


class GrpoHfSyncer:
    """Background uploader for ``step_*.pt`` milestones and ``latest.pt``."""

    def __init__(
        self,
        out_dir: Path,
        repo_id: str,
        hf_prefix: str,
        token: str,
        poll_secs: float = 30.0,
    ) -> None:
        self.out_dir = out_dir
        self.repo_id = repo_id
        self.hf_prefix = hf_prefix.strip("/")
        self.token = token
        self.poll_secs = poll_secs
        self._stop = threading.Event()
        self._uploaded_steps: Set[str] = set()
        self._last_latest_mtime: float = 0.0
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _upload_file(self, local_path: Path, remote_name: str) -> bool:
        from huggingface_hub import HfApi

        api = HfApi(token=self.token)
        remote_path = f"{self.hf_prefix}/{remote_name}"
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_path,
                repo_id=self.repo_id,
                repo_type="dataset",
                commit_message=f"EXP-L2b GRPO sync {remote_name}",
            )
            log(f"HF uploaded {local_path.name} -> {remote_path}")
            return True
        except Exception as exc:
            log(f"HF upload WARN ({local_path.name}): {exc}")
            return False

    def sync_once(self) -> None:
        if not self.out_dir.is_dir():
            return
        for p in sorted(self.out_dir.glob("step_*.pt")):
            if p.name.endswith(".tmp") or p.name in self._uploaded_steps:
                continue
            if self._upload_file(p, p.name):
                self._uploaded_steps.add(p.name)

        latest = self.out_dir / "latest.pt"
        if latest.is_file():
            mtime = latest.stat().st_mtime
            if mtime > self._last_latest_mtime:
                if self._upload_file(latest, "latest.pt"):
                    self._last_latest_mtime = mtime

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_secs):
            self.sync_once()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=60.0)
        self.sync_once()


def main() -> int:
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    spec: Dict[str, Any] = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    tag = spec["tag"]
    repo_id = spec["repo_id"]
    hf_prefix = spec["hf_ckpt_prefix"]
    out_dir = RUN_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    ensure_repo_master(
        repo_url=spec.get("git_repo_url", "https://github.com/gregoreesmaa/sheet-music-converter.git"),
        branch=spec.get("git_branch", "master"),
    )

    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / 1024**3
        if torch.cuda.is_available()
        else 0.0
    )
    log(f"Device: {gpu_name} ({vram_gb:.1f} GB VRAM)")

    init_ckpt = _dl(token, repo_id, spec["init_hf_path"], Path("/content/init_grpo_l2b.pt"))
    log(f"Downloaded warm-start & frozen KL ref: {spec['init_hf_path']} -> {init_ckpt}")

    from huggingface_hub import HfApi

    hf_prefix_clean = hf_prefix.strip("/")
    remote_files: Set[str] = set()
    try:
        remote_files = set(HfApi(token=token).list_repo_files(repo_id=repo_id, repo_type="dataset"))
    except Exception as exc:
        log(f"HF list_repo_files WARN (proceeding with fresh init): {exc}")

    train_script = MVD / "train_grpo_rlvr.py"
    ckpt_args: List[str] = ["--init-from", str(init_ckpt)]
    extra_ref_args: List[str] = []
    remote_latest = f"{hf_prefix_clean}/latest.pt"
    if remote_latest in remote_files:
        resume_ckpt = _dl(token, repo_id, remote_latest, Path("/content/resume_grpo_l2b_latest.pt"))
        ckpt_args = ["--resume-from", str(resume_ckpt)]
        extra_ref_args = ["--ref-ckpt", str(init_ckpt)]
        log(f"Resuming EXP-L2b from HF {remote_latest} -> {resume_ckpt} (frozen KL ref={init_ckpt})")
    else:
        log(f"No prior HF {remote_latest} found; starting fresh EXP-L2b from {init_ckpt}")

    _download_and_extract_shards(token, repo_id, spec.get("data_shards", []), DATA_ROOT, max_workers=4)

    exp_d8_man_hf = spec.get("exp_d8_manifest_hf")
    exp_d8_man_local: Optional[Path] = None
    if exp_d8_man_hf:
        exp_d8_man_local = _dl(token, repo_id, exp_d8_man_hf, DATA_ROOT / "exp_d8_shard04" / "manifest_shard_04.jsonl")

    merged_labeled = build_merged_labeled_manifest(
        labeled_dir=DATA_ROOT / "exp_l2b_labeled",
        exp_d8_dir=DATA_ROOT / "exp_d8_shard04",
        exp_d8_manifest=exp_d8_man_local,
        out_manifest=DATA_ROOT / "exp_l2b_merged_labeled.jsonl",
    )

    unlabeled_manifest = DATA_ROOT / "exp_l2b_unlabeled" / "manifest_unlabeled_real_hw.jsonl"
    if not unlabeled_manifest.is_file():
        raise FileNotFoundError(f"Unlabeled real-HW manifest missing: {unlabeled_manifest}")
    n_unlab = sum(1 for l in unlabeled_manifest.read_text(encoding="utf-8").splitlines() if l.strip())
    log(f"Unlabeled real-HW manifest ready: {n_unlab} rows -> {unlabeled_manifest}")

    cmd = [
        sys.executable,
        "-u",
        str(train_script),
        *ckpt_args,
        *extra_ref_args,
        "--manifest",
        str(merged_labeled),
        "--unlabeled-hw-manifest",
        str(unlabeled_manifest),
        "--out-dir",
        str(out_dir),
        *list(spec.get("train_args", [])),
    ]
    log("CMD: " + " ".join(cmd))

    syncer = GrpoHfSyncer(
        out_dir=out_dir,
        repo_id=repo_id,
        hf_prefix=hf_prefix,
        token=token,
        poll_secs=30.0,
    )
    prefix_slash = f"{hf_prefix_clean}/"
    for rf in remote_files:
        if rf.startswith(prefix_slash):
            name = rf[len(prefix_slash):]
            if name.startswith("step_") and name.endswith(".pt"):
                syncer._uploaded_steps.add(name)
    syncer.start()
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
        syncer.stop()

    log(f"EXP-L2b GRPO finished with rc={rc}")
    try:
        TOKEN_PATH.unlink()
    except OSError:
        pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

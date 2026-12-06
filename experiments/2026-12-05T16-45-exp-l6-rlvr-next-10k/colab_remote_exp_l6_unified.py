#!/usr/bin/env python3
"""Colab VM-side runner for EXP-L6-Unified (DAPO + DensePRM + MVSC + expr-preserve on 10k pure-HW, 400-step cap + 20-step perf gate)."""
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
SPEC_PATH = Path("/content/run_spec_exp_l6_unified.json")
TOKEN_PATH = Path("/tmp/.hf_token")
DATA_ROOT = Path("/content/data")
RUN_ROOT = Path("/content/runs")


def log(msg: str) -> None:
    print(f"[colab-exp-l6-unified] {msg}", flush=True)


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


def _dl(
    token: str,
    repo_id: str,
    hf_path: str,
    dst: Path,
    cache_dir: Optional[Path] = None,
    revision: Optional[str] = None,
) -> Path:
    from huggingface_hub import hf_hub_download

    dst.parent.mkdir(parents=True, exist_ok=True)
    cache = cache_dir if cache_dir is not None else Path("/tmp/hf_dl_cache")
    kwargs: Dict[str, Any] = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "filename": hf_path,
        "token": token,
        "local_dir": str(cache),
    }
    if revision:
        kwargs["revision"] = revision
    p = hf_hub_download(**kwargs)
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
        shard_tmp = Path(f"/tmp/hf_shard_l6_work_{idx:03d}")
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
    merged: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}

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

    if exp_d8_manifest is not None and exp_d8_manifest.is_file():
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
            merged.append({"image": str(img_p), "bekerns": [str(b) for b in beks_abs], "domain": dom, "layer_mask": 15})
            counts[dom] = counts.get(dom, 0) + 1

    nc_n = counts.get("neg_control", 0)
    nc_frac = nc_n / max(1, len(merged))
    log(f"Built merged labeled manifest ({len(merged)} rows, neg_control={nc_n} [{nc_frac*100:.1f}%]): {counts}")
    if nc_frac < 0.05:
        raise RuntimeError(f"neg_control share {nc_frac:.3f} < 0.05 minimum lock!")

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n", encoding="utf-8")
    return out_manifest


def build_unlabeled_10k_manifest(unlab_dir: Path, raw_jsonl: Path, out_manifest: Path) -> Path:
    """Resolve rlvr_megacorp_unlabeled_10k.jsonl entries to extracted paths under /content/data/rlvr_10k/."""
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
        # Fallback: scan extracted images directly
        for p in sorted(unlab_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                rows.append({"image": str(p.resolve()), "domain": "unlabeled_real_hw"})
    if not rows:
        raise RuntimeError(f"No unlabeled 10k images found under {unlab_dir}!")
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    log(f"Built unlabeled 10k HW manifest: {len(rows)} pages -> {out_manifest}")
    return out_manifest


class GrpoHfSyncer:
    def __init__(self, out_dir: Path, repo_id: str, hf_prefix: str, token: str, poll_secs: float = 30.0) -> None:
        self.out_dir = out_dir
        self.repo_id = repo_id
        self.hf_prefix = hf_prefix.strip("/")
        self.token = token
        self.poll_secs = poll_secs
        self._stop = threading.Event()
        self._uploaded: Set[str] = set()
        self._latest_mtimes: Dict[str, float] = {}
        self._thread: Optional[threading.Thread] = None

    def _sync_once(self) -> None:
        from huggingface_hub import HfApi

        api = HfApi(token=self.token)
        for p in sorted(self.out_dir.glob("step_*.pt")):
            if p.name in self._uploaded:
                continue
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=f"{self.hf_prefix}/milestones/{p.name}",
                repo_id=self.repo_id,
                repo_type="dataset",
                commit_message=f"EXP-L6-Unified milestone {p.name}",
            )
            self._uploaded.add(p.name)
            log(f"Uploaded milestone {p.name} -> {self.hf_prefix}/milestones/{p.name}")
        for name in ("latest.pt", "latest_ema.pt", "train_grpo_metrics.jsonl"):
            p = self.out_dir / name
            if not p.is_file():
                continue
            mt = p.stat().st_mtime
            if mt <= self._latest_mtimes.get(name, 0.0):
                continue
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=f"{self.hf_prefix}/latest/{name}",
                repo_id=self.repo_id,
                repo_type="dataset",
                commit_message=f"EXP-L6-Unified sync {name}",
            )
            self._latest_mtimes[name] = mt

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._sync_once()
            except Exception as e:
                log(f"WARN HF sync error: {e}")
            self._stop.wait(self.poll_secs)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self, final: bool = True) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=60)
        if final:
            try:
                self._sync_once()
            except Exception as e:
                log(f"WARN final HF sync error: {e}")


def main() -> int:
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    spec: Dict[str, Any] = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    os.environ["HF_TOKEN"] = token

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    ensure_repo_master(spec["git_repo_url"], spec.get("git_branch", "master"))

    tag, repo_id = spec["tag"], spec["repo_id"]
    out_dir = RUN_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    init_ckpt = _dl(token, repo_id, spec["init_hf_path"], Path("/content/init_exp_l6.pt"))
    log(f"Warm-start checkpoint ready: {init_ckpt}")

    _download_and_extract_shards(token, repo_id, spec.get("data_shards", []), DATA_ROOT, max_workers=4)
    exp_d8_mf = _dl(token, repo_id, spec["exp_d8_manifest_hf"], DATA_ROOT / "exp_d8_shard04" / "manifest_shard_04.jsonl")
    unlab_raw_jsonl = _dl(token, repo_id, spec["unlabeled_manifest_hf"], DATA_ROOT / "rlvr_10k" / "rlvr_megacorp_unlabeled_10k.jsonl")

    labeled_mf = build_merged_labeled_manifest(
        DATA_ROOT / "exp_l2b_labeled",
        DATA_ROOT / "exp_d8_shard04",
        exp_d8_mf,
        DATA_ROOT / "exp_l6_labeled_merged.jsonl",
    )
    unlabeled_mf = build_unlabeled_10k_manifest(
        DATA_ROOT / "rlvr_10k",
        unlab_raw_jsonl,
        DATA_ROOT / "exp_l6_unlabeled_10k.jsonl",
    )

    base_cmd = [
        sys.executable,
        "-u",
        str(MVD / "train_grpo_rlvr.py"),
        "--init-from", str(init_ckpt),
        "--manifest", str(labeled_mf),
        "--unlabeled-hw-manifest", str(unlabeled_mf),
        *spec["train_args"],
    ]

    # Auto-restore rolling latest.pt (+ latest_ema.pt) from HF if present (saves GPU hours on preemption/drop)
    latest_pt = out_dir / "latest.pt"
    hf_prefix = spec["hf_ckpt_prefix"].strip("/")
    resume_rev = spec.get("resume_hf_revision") or None
    existing_milestones: Set[str] = set()
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        hf_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=resume_rev))
        ms_prefix = f"{hf_prefix}/milestones/"
        existing_milestones = {Path(f).name for f in hf_files if f.startswith(ms_prefix)}
        hf_latest = f"{hf_prefix}/latest/latest.pt"
        hf_latest_ema = f"{hf_prefix}/latest/latest_ema.pt"
        if not latest_pt.is_file() and hf_latest in hf_files:
            log(f"Restoring HF resume checkpoint {hf_latest} (rev={resume_rev or 'main'}) -> {latest_pt}")
            _dl(token, repo_id, hf_latest, latest_pt, cache_dir=Path("/tmp/hf_resume_cache"), revision=resume_rev)
            if hf_latest_ema in hf_files:
                _dl(token, repo_id, hf_latest_ema, out_dir / "latest_ema.pt", cache_dir=Path("/tmp/hf_resume_cache"), revision=resume_rev)
            log(f"HF resume restored: latest.pt ({latest_pt.stat().st_size / 1e6:.1f} MB), ema_exists={(out_dir / 'latest_ema.pt').is_file()}")
    except Exception as e:
        log(f"WARN HF resume check failed (proceeding with local state): {e}")

    # Mandatory 20-step perf gate on fresh start
    if not latest_pt.is_file():
        perf_dir = Path("/tmp/perf_gate_exp_l6")
        shutil.rmtree(perf_dir, ignore_errors=True)
        perf_dir.mkdir(parents=True, exist_ok=True)
        perf_cmd = [
            *base_cmd,
            "--out-dir", str(perf_dir),
            "--max-steps", "20",
            "--save-every", "999999",
            "--save-every-minutes", "999",
            "--log-every", "1",
        ]
        log("=== MANDATORY 20-STEP PERF GATE (EXP-L6-Unified) ===")
        t_perf = time.perf_counter()
        p_perf = subprocess.Popen(perf_cmd, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert p_perf.stdout is not None
        for line in p_perf.stdout:
            print(f"[perf-gate] {line}", end="", flush=True)
        perf_rc = p_perf.wait()
        dt_perf = time.perf_counter() - t_perf
        shutil.rmtree(perf_dir, ignore_errors=True)
        if perf_rc != 0:
            log(f"HARD FAIL: 20-step perf gate exited with rc={perf_rc} after {dt_perf:.1f}s")
            return perf_rc
        log(f"=== 20-STEP PERF GATE PASSED in {dt_perf:.1f}s -> launching full 400-step EXP-L6-Unified ===")

    cmd = [*base_cmd, "--out-dir", str(out_dir)]
    if latest_pt.is_file():
        cmd.extend(["--resume-from", str(latest_pt), "--ref-ckpt", str(init_ckpt)])
    log("CMD: " + " ".join(cmd))

    syncer = GrpoHfSyncer(out_dir=out_dir, repo_id=repo_id, hf_prefix=spec["hf_ckpt_prefix"], token=token)
    syncer._uploaded.update(existing_milestones)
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
    log(f"EXP-L6-Unified finished with rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Colab VM-side runner (generic; runs ON the Colab VM from the small bundle).

Reads ``/content/run_spec.json`` (written by ``run_colab_iter.py``):
  {tag, recipe, stage, steps, repo_id, init_hf_path, teacher_hf_path, data_shards:[[hf_path, subdir]],
   input_flags:{--flag: "/content/data/..."}, overrides:[...], milestones:[...]}

Flow: HF latest-prefix restore (resume) | else warm-start from ``init_hf_path`` -> download data shards
-> build cmd with ``iter_recipe`` (platform auto-picked by VRAM; never --channels-last) -> train with a
background HF syncer (rolling latest + permanent EMA milestones).  No large ``colab upload`` is ever needed.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path("/content/repo")
MVD = REPO / "tmp-train" / "mvd"
sys.path.insert(0, str(MVD))

import hf_ckpt_sync as hs  # noqa: E402
import iter_recipe  # noqa: E402

SPEC_PATH = Path("/content/run_spec.json")
TOKEN_PATH = Path("/tmp/.hf_token")
DATA_ROOT = Path("/content/data")
RUN_ROOT = Path("/content/runs")


def log(msg: str) -> None:
    print(f"[colab-remote] {msg}", flush=True)


def platform_for_vram(vram_gb: float) -> str:
    if vram_gb >= 70:
        return "colab_h100"
    if vram_gb >= 36:
        return "colab_a100"
    return "colab_l4"


def shard_marker_path(data_root: Path, hf_path: str) -> Path:
    safe = hf_path.replace("\\", "/").strip("/").replace("/", "__")
    return data_root / ".extracted" / f"{safe}.done"


def _dl(token: str, repo_id: str, hf_path: str, dst: Path, cache_dir: Optional[Path] = None) -> Path:
    from huggingface_hub import hf_hub_download

    dst.parent.mkdir(parents=True, exist_ok=True)
    cache = cache_dir if cache_dir is not None else Path("/tmp/hf_dl_cache")
    p = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=hf_path, token=token, local_dir=str(cache))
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
    log(f"downloading + extracting {len(pending)} shard(s) with {workers} parallel worker(s)")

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
    tag, repo_id = spec["tag"], spec["repo_id"]
    out_dir = RUN_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from huggingface_hub import HfApi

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
        init_from = _dl(token, repo_id, spec["init_hf_path"], Path("/content/init.pt"))
        log(f"warm-start --init-from {spec['init_hf_path']}")
    teacher: Optional[Path] = None
    if spec.get("teacher_hf_path"):
        teacher = _dl(token, repo_id, spec["teacher_hf_path"], Path("/content/teacher.pt"))

    _download_and_extract_shards(token, repo_id, spec.get("data_shards", []), DATA_ROOT, max_workers=4)

    cmd, warns = iter_recipe.build_train_cmd(
        recipe=iter_recipe.get_recipe(spec["recipe"]), stage=spec["stage"], platform=platform,
        python_exe=sys.executable, train_script=str(MVD / "train_uni_v2.py"), out_dir=str(out_dir),
        inputs=spec.get("input_flags", {}), resume=str(resume) if resume else None,
        init_from=str(init_from) if init_from else None, teacher_ckpt=str(teacher) if teacher else None,
        milestones=spec.get("milestones") or None, overrides=spec.get("overrides", []), steps=spec.get("steps"),
        vram_gb=None,
    )
    for w in warns:
        log(f"WARN {w}")
    log("CMD: " + " ".join(cmd))

    syncer = hs.Syncer(out_dir=out_dir, tag=tag, repo_id=repo_id, token=token,
                       uploaded=set(plan["uploaded_milestones"]), log=log)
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
        syncer.stop(final=True)
    log(f"train rc={rc}")
    try:
        TOKEN_PATH.unlink()
    except OSError:
        pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Colab L4 (BF16) VM-side runner for the 3,776-page 19c-20c real-HW Symbolic GOLD alignment burst."""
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
MSCZ_REPO = Path("/content/mscz-rs")
SPEC_PATH = Path("/content/run_spec_hw_gold_l4.json")
TOKEN_PATH = Path("/tmp/.hf_token")
WORK_ROOT = Path("/content/hw_gold_work")
OUT_ROOT = Path("/content/hw_gold_out")


def log(msg: str) -> None:
    print(f"[colab-hw-gold-l4] {msg}", flush=True)


def ensure_repo(repo_url: str, dst: Path, branch: str = "master") -> str:
    if (dst / ".git").is_dir():
        subprocess.run(["git", "-C", str(dst), "fetch", "--depth", "1", "origin", branch], check=True)
        subprocess.run(["git", "-C", str(dst), "reset", "--hard", f"origin/{branch}"], check=True)
    else:
        if dst.exists():
            shutil.rmtree(dst)
        subprocess.run(["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(dst)], check=True)
    sha = subprocess.check_output(["git", "-C", str(dst), "rev-parse", "HEAD"], text=True).strip()
    log(f"Repo ready: {dst} @ {sha}")
    return sha


def ensure_assembly_serialize() -> Path:
    aser_bin = REPO / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize"
    if aser_bin.is_file():
        log(f"assembly-serialize already built: {aser_bin}")
        return aser_bin
    cargo_bin = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    if not Path(cargo_bin).is_file():
        log("Installing minimal Rust toolchain via rustup...")
        subprocess.run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
            shell=True,
            check=True,
        )
        cargo_bin = str(Path.home() / ".cargo" / "bin" / "cargo")
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    log("Building assembly-serialize (--release)...")
    subprocess.run(
        [cargo_bin, "build", "--release", "--manifest-path", str(REPO / "converter" / "assembly-serialize" / "Cargo.toml")],
        env=env,
        check=True,
    )
    if not aser_bin.is_file():
        raise RuntimeError(f"assembly-serialize build succeeded but binary missing: {aser_bin}")
    log(f"Built assembly-serialize cleanly: {aser_bin}")
    return aser_bin


def _dl(token: str, repo_id: str, hf_path: str, dst: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dst.parent.mkdir(parents=True, exist_ok=True)
    cache = Path("/tmp/hf_dl_hw_gold")
    p = hf_hub_download(
        repo_id=repo_id,
        repo_type="dataset",
        filename=hf_path,
        token=token,
        local_dir=str(cache),
    )
    os.replace(p, dst)
    return dst


def _extract_tar(tar_path: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    tar_bin = shutil.which("tar")
    if tar_bin:
        res = subprocess.run([tar_bin, "-xf", str(tar_path), "-C", str(dst)], capture_output=True, text=True)
        if res.returncode == 0:
            return
    with tarfile.open(tar_path) as tf:
        tf.extractall(dst)


def _resolve_path_under(base: Path, raw: str) -> str:
    if not raw:
        return raw
    norm = raw.replace("\\", "/")
    p = Path(norm)
    if p.is_file():
        return str(p.resolve())
    cand = (base / norm.lstrip("/")).resolve()
    if cand.is_file():
        return str(cand)
    # Try stripping leading shard directory prefix if nested
    parts = norm.lstrip("/").split("/")
    for i in range(1, len(parts)):
        c2 = (base / "/".join(parts[i:])).resolve()
        if c2.is_file():
            return str(c2)
    return str(cand)


def prepare_resolved_jobs_jsonl(shard_dir: Path) -> Path:
    cands = sorted(shard_dir.rglob("*jobs*.jsonl")) or sorted(shard_dir.rglob("*.jsonl"))
    if not cands:
        raise FileNotFoundError(f"No .jsonl jobs file found inside {shard_dir}")
    src_jsonl = cands[0]
    base = src_jsonl.parent
    out_rows: List[Dict[str, Any]] = []
    for ln in src_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("image"):
            r["image"] = _resolve_path_under(base, str(r["image"]))
        if isinstance(r.get("pages"), list):
            new_pages = []
            for pg in r["pages"]:
                if isinstance(pg, dict) and pg.get("file"):
                    pg = dict(pg)
                    pg["file"] = _resolve_path_under(base, str(pg["file"]))
                elif isinstance(pg, str):
                    pg = _resolve_path_under(base, pg)
                new_pages.append(pg)
            r["pages"] = new_pages
        for k in ("digital_path", "xml_path", "orig_digital_path"):
            if r.get(k):
                r[k] = _resolve_path_under(base, str(r[k]))
        for list_k in ("candidates", "digital_candidates"):
            if isinstance(r.get(list_k), list):
                new_c = []
                for c in r[list_k]:
                    if isinstance(c, dict):
                        c = dict(c)
                        for ck in ("digital_path", "xml_path", "orig_digital_path", "path"):
                            if c.get(ck):
                                c[ck] = _resolve_path_under(base, str(c[ck]))
                    new_c.append(c)
                r[list_k] = new_c
        out_rows.append(r)
    resolved_path = shard_dir / "_resolved_jobs.jsonl"
    resolved_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out_rows) + "\n", encoding="utf-8")
    log(f"Resolved {len(out_rows)} job rows from {src_jsonl} -> {resolved_path}")
    return resolved_path


def upload_shard_outputs(token: str, repo_id: str, hf_prefix: str, shard_name: str, out_dir: Path) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    stage_dir = out_dir / "_hf_upload_stage"
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    pages_jsonl = out_dir / "pages.jsonl"
    qa_sheet = out_dir / "qa_sheet.png"
    bekern_dir = out_dir / "bekern"
    if pages_jsonl.is_file():
        shutil.copy2(pages_jsonl, stage_dir / "pages.jsonl")
    if qa_sheet.is_file():
        shutil.copy2(qa_sheet, stage_dir / "qa_sheet.png")
    if bekern_dir.is_dir():
        shutil.copytree(bekern_dir, stage_dir / "bekern")

    n_promoted = sum(1 for ln in pages_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()) if pages_jsonl.is_file() else 0
    dest_prefix = f"{hf_prefix.strip('/')}/{shard_name}"
    log(f"Uploading {shard_name} ({n_promoted} promoted pages) -> HF {dest_prefix}/")
    api.upload_folder(
        folder_path=str(stage_dir),
        path_in_repo=dest_prefix,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"HW GOLD Colab L4 burst: {shard_name} ({n_promoted} promoted pages)",
    )
    shutil.rmtree(stage_dir, ignore_errors=True)
    log(f"Uploaded {shard_name} cleanly -> HF {dest_prefix}/")


def main() -> int:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    os.environ["HF_TOKEN"] = token

    ensure_repo(spec["git_repo_url"], REPO, spec.get("git_branch", "master"))
    ensure_repo(spec["mscz_repo_url"], MSCZ_REPO, spec.get("mscz_branch", "main"))
    ensure_assembly_serialize()

    ckpt_dst = Path("/content/iter27_s2_6k_ema.pt")
    log(f"Downloading checkpoint {spec['ckpt_hf_path']}...")
    _dl(token, spec["repo_id"], spec["ckpt_hf_path"], ckpt_dst)

    # Verify GPU
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=False)

    summary: List[Dict[str, Any]] = []
    for shard_hf in spec["shards"]:
        shard_name = Path(shard_hf).stem
        t0 = time.time()
        shard_work = WORK_ROOT / shard_name
        shard_out = OUT_ROOT / shard_name
        shutil.rmtree(shard_work, ignore_errors=True)
        shutil.rmtree(shard_out, ignore_errors=True)
        shard_out.mkdir(parents=True, exist_ok=True)

        tar_tmp = Path(f"/tmp/{shard_name}.tar")
        log(f"=== [{shard_name}] Downloading {shard_hf} ===")
        _dl(token, spec["repo_id"], shard_hf, tar_tmp)
        _extract_tar(tar_tmp, shard_work)
        tar_tmp.unlink(missing_ok=True)

        resolved_jsonl = prepare_resolved_jobs_jsonl(shard_work)
        out_jsonl = shard_out / "pages.jsonl"
        cmd = [
            sys.executable,
            "-u",
            str(REPO / "scripts" / "align_cached_hw_symbolic.py"),
            "--checkpoint", str(ckpt_dst),
            "--jobs-jsonl", str(resolved_jsonl),
            "--out-jsonl", str(out_jsonl),
            "--tf-refine",
            "--use-mtp-spec",
            "--dtype", "bf16",
        ]
        log(f"=== [{shard_name}] Running: {' '.join(cmd)} ===")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(f"[{shard_name}] {line}", end="", flush=True)
        rc = proc.wait()
        elapsed = time.time() - t0
        n_prom = sum(1 for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()) if out_jsonl.is_file() else 0
        log(f"=== [{shard_name}] DONE rc={rc} promoted={n_prom} elapsed={elapsed/60:.1f}m ===")
        if rc == 0:
            upload_shard_outputs(token, spec["repo_id"], spec["hf_out_prefix"], shard_name, shard_out)
        summary.append({"shard": shard_name, "rc": rc, "promoted": n_prom, "elapsed_min": round(elapsed / 60.0, 2)})
        # Free disk before next shard
        shutil.rmtree(shard_work, ignore_errors=True)

    log(f"=== ALL SHARDS COMPLETE: {json.dumps(summary)} ===")
    return 0 if all(s["rc"] == 0 for s in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())

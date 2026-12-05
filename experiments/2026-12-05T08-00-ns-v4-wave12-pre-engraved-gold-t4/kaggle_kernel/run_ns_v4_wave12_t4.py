#!/usr/bin/env python3
"""Noisy-Student v4 Wave-10 `bekern-full` 20c-21c PDM 1.0 Pure-HW Harvester on Kaggle 2x Tesla T4 (FP16 ONLY).

Runs our best `bekern-full` (746-vocab) HW teacher (`checkpoints/exp_l2_grpo_iter19_full/step_000400.pt`,
NS 53.36, HWM 34.92, CFR_HWM 25.0%, 4/4 NC PASS) over private Kaggle dataset
`gregoreesmaa/omr-ns-v4-wave12-pre-engraved-gold-input` (2,162 brand-new 20c-21c PDM 1.0 real-HW pages;
0 eval overlap, 0 duplicates).

Strict Kaggle T4 guardrails:
  - `--fp16 --no-bf16` ONLY (never BF16 on Turing SM 7.5).
  - Unpack/work in `/tmp` (< 15 GB disk).
  - `SOFT_BUDGET_MINUTES = 600` (10h soft cutoff inside Kaggle's 12h hard limit).
  - Preserves all 14 `VARIANCE.md §6.2` canonical fields in every accepted row.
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
import time
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

EXP_ID = "2026-12-05T08-00-ns-v4-wave12-pre-engraved-gold-t4"
HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
HF_CKPT_PATH = "checkpoints/iter25_s2/milestones/step_004000_ema.pt"
HF_OUT_PREFIX = "datasets/iter20/pre_engraved_pseudo_v4_wave12_gold_t4"
HF_RUN_LEDGER = f"runs/{EXP_ID}.json"

REPO_GIT_URL = "https://github.com/gregoreesmaa/sheet-music-converter.git"
MSCZ_GIT_URL = "https://github.com/gregoreesmaa/mscz-rs.git"

WORK_ROOT = Path("/tmp/work_ns_v4_wave12")
CHUNK_SIZE = 340  # 2,162 pages -> 6 balanced chunks across 2x T4 (~1.5-2.0h wall clock)
SOFT_BUDGET_MINUTES = 600
SOURCE_TAG = "noisy_student_iter25_s2_4k_bekern_full_v4_wave12_pre_engraved_gold_t4"

# Strict pure-HW harvest filters
MIN_MTP_ACC = 0.93
MIN_MEAN_LOGPROB = -0.09
MAX_STAVES = 12
MAX_DIM = 1536
MAX_LEN = 3584


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}][NS-v4-Wave10-T4] {msg}", flush=True)


def _run_cmd(
    cmd: Any,
    *,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    shell: bool = False,
) -> None:
    _log(f"RUN: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}")
    subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        shell=shell,
        check=True,
    )


def _read_hf_token() -> str:
    """Read HF_TOKEN cleanly from env, private Kaggle dataset, or Kaggle secrets (never print)."""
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
        "HF_TOKEN not found in env, /kaggle/input/**/hf_token.txt, or kaggle_secrets."
    )


def _ensure_python_deps() -> None:
    needed: List[str] = []
    for mod, pkg in [
        ("huggingface_hub", "huggingface_hub"),
        ("PIL", "pillow"),
        ("numpy", "numpy"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        _run_cmd([sys.executable, "-m", "pip", "install", "-q", *needed])


def _check_gpus() -> int:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected! Ensure enable_gpu=true in kernel-metadata.json.")
    n_gpus = torch.cuda.device_count()
    for i in range(n_gpus):
        name = torch.cuda.get_device_name(i)
        cc = torch.cuda.get_device_capability(i)
        mem_gb = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        _log(f"GPU {i}: {name} | cc={cc[0]}.{cc[1]} | VRAM={mem_gb:.2f} GiB | forcing FP16 (--fp16 --no-bf16)")
    return n_gpus


def _setup_repo_and_rust(work_root: Path) -> Tuple[Path, Path]:
    work_root.mkdir(parents=True, exist_ok=True)
    repo_root = work_root / "sheet-music-converter"
    if not (repo_root / ".git").exists():
        _run_cmd([
            "git", "clone", "--depth", "1", "--branch", "master", "--single-branch",
            REPO_GIT_URL, str(repo_root),
        ])
    else:
        _run_cmd(["git", "fetch", "--depth", "1", "origin", "master"], cwd=repo_root)
        _run_cmd(["git", "checkout", "-B", "master", "FETCH_HEAD"], cwd=repo_root)

    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=str(repo_root), text=True
    ).strip()
    _log(f"sheet-music-converter @ {commit}")

    aser_bin: Optional[Path] = None
    for rel in ("release/assembly-serialize", "debug/assembly-serialize"):
        cand = repo_root / "converter" / "assembly-serialize" / "target" / rel
        if cand.exists():
            aser_bin = cand
            break

    if aser_bin is None:
        mscz_root = repo_root.parent / "mscz-rs"
        if not (mscz_root / ".git").exists():
            _run_cmd(["git", "clone", "--depth", "1", MSCZ_GIT_URL, str(mscz_root)])
        cargo_bin_dir = Path.home() / ".cargo" / "bin"
        env = os.environ.copy()
        env["PATH"] = f"{cargo_bin_dir}:{env.get('PATH', '')}"
        if shutil.which("cargo", path=env["PATH"]) is None:
            _log("Installing minimal Rust toolchain via rustup...")
            _run_cmd(
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs "
                "| sh -s -- -y --default-toolchain stable --profile minimal",
                shell=True,
                env=env,
            )
        aser_manifest = repo_root / "converter" / "assembly-serialize" / "Cargo.toml"
        _run_cmd(["cargo", "build", "--release", "--manifest-path", str(aser_manifest)], env=env)
        aser_bin = aser_manifest.parent / "target" / "release" / "assembly-serialize"

    assert aser_bin is not None and aser_bin.exists(), f"Missing assembly-serialize binary: {aser_bin}"
    _run_cmd([str(aser_bin), "bekern-decode", "--help"])
    return repo_root, aser_bin


def _download_inputs(work_root: Path, hf_token: str) -> Tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    _log(f"Downloading bekern-full teacher checkpoint: {HF_CKPT_PATH}")
    ckpt_dl = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        filename=HF_CKPT_PATH,
        local_dir=str(work_root / "ckpt_dl"),
        token=hf_token,
    )
    ckpt_path = Path(ckpt_dl)
    assert ckpt_path.is_file(), f"Checkpoint missing: {ckpt_path}"
    _log(f"Checkpoint ready: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")

    idx_hits = sorted(glob.glob("/kaggle/input/**/wave12_gold_index.jsonl", recursive=True))
    if idx_hits:
        kaggle_ds_dir = Path(idx_hits[0]).parent.resolve()
        _log(f"Using pre-extracted Kaggle dataset directly: {kaggle_ds_dir}")
        return ckpt_path, kaggle_ds_dir

    data_dir = work_root / "wave12_hw"
    if not data_dir.exists() or not any(data_dir.rglob("*.jpg")):
        tar_hits = sorted(glob.glob("/kaggle/input/**/ns_v4_wave12_input.tar", recursive=True))
        assert tar_hits, f"ns_v4_wave12_input.tar not found under /kaggle/input (top={sorted(glob.glob('/kaggle/input/*'))})"
        local_tar = Path(tar_hits[0])
        _log(f"Extracting mounted Kaggle dataset tar: {local_tar} ({local_tar.stat().st_size / 1e6:.1f} MB) -> {data_dir}")
        data_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(local_tar, "r:*") as tf:
            tf.extractall(path=data_dir)

    return ckpt_path, data_dir.resolve()


def _build_wave12_index(data_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load wave12_gold_index.jsonl and return (rows, rel->canonical metadata map)."""
    idx_file = data_dir / "wave12_gold_index.jsonl"
    assert idx_file.is_file(), f"Missing wave12_gold_index.jsonl in {data_dir}"
    rows: List[Dict[str, Any]] = []
    meta_by_rel: Dict[str, Dict[str, Any]] = {}

    for line in idx_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        rel = str(r.get("image_rel") or "")
        img_p = data_dir / rel
        if not img_p.is_file():
            continue
        row = {
            "image_path": str(img_p.resolve()),
            "image_rel": rel,
            "archive": str(r.get("archive") or img_p.parent.name),
            "license": str(r.get("license") or "PDM 1.0"),
            "composer": str(r.get("composer") or ""),
            "title": str(r.get("title") or img_p.stem),
            "era": str(r.get("era") or "20c_21c"),
            "style_bucket": str(r.get("style") or r.get("archive") or "modern_20c21c"),
            "passed": True,
            "is_music": True,
            "synthetic": False,
            "is_double_spread": False,
        }
        rows.append(row)
        meta_by_rel[rel] = {
            "source_id": r.get("source_id", ""),
            "xml_ref": r.get("xml_ref"),
            "generator": SOURCE_TAG,
            "capture": r.get("capture", "clean"),
            "era": r.get("era", "20c_21c"),
            "style": r.get("style", "classical_modern"),
            "purpose": r.get("purpose", "concert_score"),
            "tier": r.get("tier", "T2"),
            "orientation": r.get("orientation", "portrait"),
            "orig_path": r.get("orig_path", ""),
            "composer": r.get("composer", ""),
            "archive_work_id": r.get("archive_work_id", ""),
            "year": r.get("year"),
        }

    _log(f"Indexed {len(rows)} fresh Wave-10 20c-21c PDM 1.0 pure-HW images")
    return rows, meta_by_rel


def _list_completed_hf_chunks(hf_token: str) -> Set[int]:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    done: Set[int] = set()
    try:
        files = api.list_repo_files(HF_REPO_ID, repo_type="dataset")
        prefix = f"{HF_OUT_PREFIX}/summary_chunk_"
        for f in files:
            if f.startswith(prefix) and f.endswith(".json"):
                stem = f[len(prefix) : -len(".json")]
                if stem.isdigit():
                    done.add(int(stem))
    except Exception as exc:  # noqa: BLE001
        _log(f"Warning: could not list existing HF chunks: {exc}")
    return done


def _download_prior_manifests(done_chunks: Set[int], work_root: Path, hf_token: str) -> List[Path]:
    from huggingface_hub import hf_hub_download

    out: List[Path] = []
    prior_dir = work_root / "prior_manifests"
    prior_dir.mkdir(parents=True, exist_ok=True)
    for cid in sorted(done_chunks):
        try:
            p = hf_hub_download(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                filename=f"{HF_OUT_PREFIX}/manifest_chunk_{cid:02d}.jsonl",
                local_dir=str(prior_dir),
                token=hf_token,
            )
            out.append(Path(p))
        except Exception as exc:  # noqa: BLE001
            _log(f"Warning: could not download prior manifest_chunk_{cid:02d}: {exc}")
    return out


def _upload_file(api: Any, local_path: Path, repo_path: str) -> None:
    for attempt in range(3):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=repo_path,
                repo_id=HF_REPO_ID,
                repo_type="dataset",
            )
            return
        except Exception as exc:  # noqa: BLE001
            _log(f"HF upload retry {attempt + 1}/3 for {repo_path}: {exc}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to upload {repo_path} to HF after 3 attempts.")


def _update_run_ledger(
    api: Any,
    work_root: Path,
    *,
    status: str,
    completed_chunks: List[int],
    total_chunks: int,
    total_decoded: int,
    total_accepted: int,
    elapsed_min: float,
) -> None:
    ledger = {
        "exp_id": EXP_ID,
        "provider": "kaggle_t4_fp16",
        "kernel": "gregoreesmaa/omr-ns-v4-wave12-pre-engraved-gold-t4",
        "status": status,
        "teacher_ckpt": HF_CKPT_PATH,
        "bekern_version": "full",
        "dataset": "kaggle:gregoreesmaa/omr-ns-v4-wave12-pre-engraved-gold-input",
        "out_prefix": HF_OUT_PREFIX,
        "completed_chunks": sorted(completed_chunks),
        "total_chunks": total_chunks,
        "total_decoded": total_decoded,
        "total_accepted": total_accepted,
        "accept_rate": round(total_accepted / max(1, total_decoded), 4),
        "elapsed_minutes": round(elapsed_min, 2),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    p = work_root / "run_ledger.json"
    p.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    try:
        _upload_file(api, p, HF_RUN_LEDGER)
    except Exception as exc:  # noqa: BLE001
        _log(f"Warning: ledger upload failed: {exc}")



def _passes_strict_bekern_full_multistaff_gate(bekern_paths: List[Path]) -> Tuple[bool, str]:
    """Enforce strict true-bekern-full header & multi-staff body parity (iter23 anti-poisoning gate).

    Requires:
      1. toks[0] == "<schema:full>" on s00, ZERO secondary "<schema:*>" anywhere.
      2. "<staff-def>" present in s00 header.
      3. If >= 2 header clefs or >= 2 header <staff-def>, "<staff>" delimiters MUST be present
         in body AND header_staff_def_count == modal_body_staves.
    """
    from collections import Counter

    if not bekern_paths:
        return False, "no_bekern_files"
    sys_toks_list: List[List[str]] = []
    for bp in bekern_paths:
        if not bp.is_file():
            return False, f"missing_bekern:{bp.name}"
        toks = bp.read_text(encoding="utf-8").split()
        if not toks:
            return False, f"empty_bekern:{bp.name}"
        sys_toks_list.append(toks)

    s00 = sys_toks_list[0]
    if s00[0] != "<schema:full>":
        return False, f"bad_schema_head:{s00[0]}"

    for s_idx, toks in enumerate(sys_toks_list):
        start_i = 1 if s_idx == 0 else 0
        for tok in toks[start_i:]:
            if tok.startswith("<schema:"):
                return False, f"secondary_schema_tok:{tok}_sys{s_idx}"

    # Parse s00 header (before first voice- / bar / rest / pitch+octave)
    closing_bars = {"bar", "bar-double", "bar-final", "bar-repeat-end", "bar-repeat-both"}
    header_staff_defs = 0
    header_clefs = 0
    for i, tok in enumerate(s00):
        if tok == "<staff-def>":
            header_staff_defs += 1
        elif tok.startswith("clef-"):
            header_clefs += 1
        elif tok.startswith("voice-") or tok in closing_bars or tok == "rest":
            break

    if header_staff_defs < 1:
        return False, "missing_staff_def_in_header"

    # Count body staves per measure across all systems
    bar_staves: List[int] = []
    total_staff_delims = 0
    for toks in sys_toks_list:
        cur_staves = 1
        has_content = False
        for tok in toks:
            if tok == "<staff>":
                cur_staves += 1
                total_staff_delims += 1
                has_content = True
            elif tok in closing_bars:
                if has_content:
                    bar_staves.append(cur_staves)
                cur_staves = 1
                has_content = False
            elif tok.startswith("voice-") or tok == "rest":
                has_content = True
        if has_content:
            bar_staves.append(cur_staves)

    modal_body_staves = Counter(bar_staves).most_common(1)[0][0] if bar_staves else 1
    if header_clefs >= 2 or header_staff_defs >= 2:
        if total_staff_delims == 0:
            return False, f"missing_body_staff_delims(hdr_sd={header_staff_defs},hdr_clefs={header_clefs})"
        if header_staff_defs != modal_body_staves:
            return False, f"staff_count_mismatch(hdr_sd={header_staff_defs},modal_body={modal_body_staves})"

    return True, f"ok(hdr_sd={header_staff_defs},modal_body={modal_body_staves})"


def _package_and_upload_chunk(
    api: Any,
    chunk_id: int,
    chunk_out: Path,
    data_dir: Path,
    meta_by_rel: Dict[str, Dict[str, Any]],
    all_manifests: List[Path],
    work_root: Path,
    *,
    upload_summary_sentinel: bool = True,
) -> Tuple[int, int]:
    raw_manifest = chunk_out / "manifest_real_hw_pseudo.jsonl"
    summary_path = chunk_out / "summary.json"
    bekerns_dir = chunk_out / "bekerns"

    norm_manifest = chunk_out / f"manifest_chunk_{chunk_id:02d}.jsonl"
    kept_rows: List[str] = []
    strict_rejected = 0
    if raw_manifest.is_file():
        with raw_manifest.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                img_abs = Path(row["image"])
                try:
                    rel = img_abs.relative_to(data_dir).as_posix()
                except ValueError:
                    rel = img_abs.name
                bek_paths_local = [Path(b) for b in row.get("bekerns", [])]
                ok_full, full_reason = _passes_strict_bekern_full_multistaff_gate(bek_paths_local)
                if not ok_full:
                    strict_rejected += 1
                    _log(f"Chunk {chunk_id:02d} STRICT_FULL_REJECT {rel}: {full_reason}")
                    continue
                row["image_rel"] = rel
                row["bekern_rels"] = [p.name for p in bek_paths_local]
                row["chunk_id"] = chunk_id
                row["strict_full_check"] = full_reason
                extra = meta_by_rel.get(rel)
                if extra:
                    row.update(extra)
                kept_rows.append(json.dumps(row, ensure_ascii=False))
    norm_manifest.write_text(
        ("\n".join(kept_rows) + "\n") if kept_rows else "", encoding="utf-8"
    )
    all_manifests.append(norm_manifest)

    bek_tar = chunk_out / f"bekerns_chunk_{chunk_id:02d}.tar.gz"
    with tarfile.open(bek_tar, "w:gz") as tf:
        if bekerns_dir.is_dir():
            for txt in sorted(bekerns_dir.glob("*.txt")):
                tf.add(txt, arcname=txt.name)

    decoded = 0
    accepted = len(kept_rows)
    if summary_path.is_file():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        decoded = int(s.get("counts", {}).get("decoded", 0))
    _log(f"Chunk {chunk_id:02d}: strict_bekern_full kept={accepted}, strict_rejected={strict_rejected}")

    _upload_file(api, norm_manifest, f"{HF_OUT_PREFIX}/manifest_chunk_{chunk_id:02d}.jsonl")
    _upload_file(api, bek_tar, f"{HF_OUT_PREFIX}/bekerns_chunk_{chunk_id:02d}.tar.gz")
    if upload_summary_sentinel and summary_path.is_file():
        _upload_file(api, summary_path, f"{HF_OUT_PREFIX}/summary_chunk_{chunk_id:02d}.json")

    merged_path = work_root / "manifest_pre_engraved_pseudo_v4_wave12_gold_t4.jsonl"
    with merged_path.open("w", encoding="utf-8") as out_f:
        for mp in sorted(all_manifests, key=lambda x: x.name):
            if mp.is_file():
                txt = mp.read_text(encoding="utf-8")
                if txt:
                    out_f.write(txt)
    _upload_file(api, merged_path, f"{HF_OUT_PREFIX}/manifest_pre_engraved_pseudo_v4_wave12_gold_t4.jsonl")

    _log(
        f"Uploaded chunk {chunk_id:02d}: decoded={decoded}, accepted={accepted} "
        f"({100.0 * accepted / max(1, decoded):.1f}%) -> HF {HF_OUT_PREFIX}/"
    )
    return decoded, accepted


def _launch_chunk_proc(
    repo_root: Path,
    ckpt_path: Path,
    aser_bin: Path,
    chunk_idx_path: Path,
    chunk_out: Path,
    gpu_id: int,
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-u",
        str(repo_root / "tmp-train" / "mvd" / "harvest_real_hw_pseudolabels.py"),
        "--ckpt", str(ckpt_path),
        "--index", str(chunk_idx_path),
        "--out-dir", str(chunk_out),
        "--fp16",
        "--no-bf16",
        "--include-noisy-archives",
        "--no-exclude-printed-suspects",
        "--no-printed-visual-gate",
        "--max-pure-white-frac", "0.99",
        "--use-grammar",
        "--use-mtp-spec",
        "--min-mtp-acc", str(MIN_MTP_ACC),
        "--min-mean-logprob", str(MIN_MEAN_LOGPROB),
        "--max-staves", str(MAX_STAVES),
        "--max-dim", str(MAX_DIM),
        "--max-len", str(MAX_LEN),
        "--source-tag", SOURCE_TAG,
        "--aser-bin", str(aser_bin),
        "--log-every", "25",
        "--resume",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"
    _log(f"Launching chunk on GPU {gpu_id}: {chunk_idx_path.name} -> {chunk_out.name}")
    return subprocess.Popen(cmd, env=env)


def main() -> int:
    t0 = time.monotonic()
    _ensure_python_deps()
    hf_token = _read_hf_token()
    n_gpus = _check_gpus()

    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    repo_root, aser_bin = _setup_repo_and_rust(WORK_ROOT)
    ckpt_path, data_dir = _download_inputs(WORK_ROOT, hf_token)

    all_rows, meta_by_rel = _build_wave12_index(data_dir)
    assert len(all_rows) > 0, "No Wave-10 images found in archive!"

    chunks_dir = WORK_ROOT / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_specs: List[Tuple[int, Path, Path]] = []
    for cid, start in enumerate(range(0, len(all_rows), CHUNK_SIZE)):
        batch = all_rows[start : start + CHUNK_SIZE]
        idx_p = chunks_dir / f"index_chunk_{cid:02d}.jsonl"
        with idx_p.open("w", encoding="utf-8") as fh:
            for r in batch:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        out_p = chunks_dir / f"out_chunk_{cid:02d}"
        chunk_specs.append((cid, idx_p, out_p))

    done_on_hf = _list_completed_hf_chunks(hf_token)
    if done_on_hf:
        _log(f"Skipping chunks already uploaded to HF: {sorted(done_on_hf)}")

    pending = [spec for spec in chunk_specs if spec[0] not in done_on_hf]
    completed_chunks: List[int] = sorted(done_on_hf)
    all_manifests: List[Path] = _download_prior_manifests(done_on_hf, WORK_ROOT, hf_token)
    total_decoded = 0
    total_accepted = 0

    _update_run_ledger(
        api, WORK_ROOT,
        status="running",
        completed_chunks=completed_chunks,
        total_chunks=len(chunk_specs),
        total_decoded=total_decoded,
        total_accepted=total_accepted,
        elapsed_min=(time.monotonic() - t0) / 60.0,
    )

    active: Dict[int, Tuple[int, Path, Path, subprocess.Popen, int]] = {}
    next_ptr = 0

    while next_ptr < len(pending) or active:
        elapsed_min = (time.monotonic() - t0) / 60.0
        if elapsed_min < SOFT_BUDGET_MINUTES:
            for gpu_id in range(n_gpus):
                if gpu_id not in active and next_ptr < len(pending):
                    cid, idx_p, out_p = pending[next_ptr]
                    next_ptr += 1
                    proc = _launch_chunk_proc(repo_root, ckpt_path, aser_bin, idx_p, out_p, gpu_id)
                    active[gpu_id] = (cid, idx_p, out_p, proc, 0)
        elif not active:
            _log(f"Soft time budget ({SOFT_BUDGET_MINUTES} min) reached; stopping cleanly.")
            break

        time.sleep(10)
        finished_gpus: List[int] = []
        for gpu_id, (cid, idx_p, out_p, proc, retries) in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            finished_gpus.append(gpu_id)
            if rc == 42 and retries < 5:
                _log(f"Chunk {cid:02d} on GPU {gpu_id} exited rc=42 (CUDA OOM); resuming (retry {retries + 1}/5)...")
                new_proc = _launch_chunk_proc(repo_root, ckpt_path, aser_bin, idx_p, out_p, gpu_id)
                active[gpu_id] = (cid, idx_p, out_p, new_proc, retries + 1)
                finished_gpus.remove(gpu_id)
                continue
            if rc != 0:
                _log(f"ERROR: Chunk {cid:02d} on GPU {gpu_id} failed with rc={rc}! Uploading partial outputs WITHOUT summary sentinel.")
                dec, acc = _package_and_upload_chunk(
                    api,
                    cid,
                    out_p,
                    data_dir,
                    meta_by_rel,
                    all_manifests,
                    WORK_ROOT,
                    upload_summary_sentinel=False,
                )
                total_decoded += dec
                total_accepted += acc
                continue

            dec, acc = _package_and_upload_chunk(api, cid, out_p, data_dir, meta_by_rel, all_manifests, WORK_ROOT)
            total_decoded += dec
            total_accepted += acc
            completed_chunks.append(cid)
            _update_run_ledger(
                api, WORK_ROOT,
                status="running",
                completed_chunks=completed_chunks,
                total_chunks=len(chunk_specs),
                total_decoded=total_decoded,
                total_accepted=total_accepted,
                elapsed_min=(time.monotonic() - t0) / 60.0,
            )

        for g in finished_gpus:
            active.pop(g, None)

    final_status = "completed" if len(completed_chunks) == len(chunk_specs) else "preempted"
    elapsed_min = (time.monotonic() - t0) / 60.0
    summary = {
        "exp_id": EXP_ID,
        "status": final_status,
        "teacher_ckpt": HF_CKPT_PATH,
        "bekern_version": "full",
        "dataset": "kaggle:gregoreesmaa/omr-ns-v4-wave12-pre-engraved-gold-input",
        "total_images": len(all_rows),
        "completed_chunks": sorted(completed_chunks),
        "total_chunks": len(chunk_specs),
        "total_decoded": total_decoded,
        "total_accepted": total_accepted,
        "accept_rate": round(total_accepted / max(1, total_decoded), 4),
        "elapsed_minutes": round(elapsed_min, 2),
    }
    sum_path = WORK_ROOT / "summary_v4_wave12_pre_engraved_gold_t4.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _upload_file(api, sum_path, f"{HF_OUT_PREFIX}/summary_v4_wave12_pre_engraved_gold_t4.json")
    _update_run_ledger(
        api, WORK_ROOT,
        status=final_status,
        completed_chunks=completed_chunks,
        total_chunks=len(chunk_specs),
        total_decoded=total_decoded,
        total_accepted=total_accepted,
        elapsed_min=elapsed_min,
    )
    _log(f"DONE ({final_status}) in {elapsed_min:.1f} min | decoded={total_decoded} | accepted={total_accepted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

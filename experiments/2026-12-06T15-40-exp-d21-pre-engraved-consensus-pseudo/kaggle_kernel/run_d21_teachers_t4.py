#!/usr/bin/env python3
"""EXP-D21 Dual-Teacher Consensus Inference on Kaggle 2x Tesla T4 (FP16 ONLY).

Pins Teacher A (iter29_s2 4k EMA) to cuda:0 and Teacher B (iter27_s2 6k EMA) to cuda:1,
decoding house-balanced pre_engraved archival shards from HF Private Hub into
resumable per-shard JSONL prediction files compatible with
`tmp-train/mvd/pseudo_consensus_filter.py`.

Strict Kaggle 2x T4 guardrails (`.agents/skills/cloud-kaggle/SKILL.md`):
  - Turing SM 7.5 has NO native BF16 tensor cores; NEVER pass `--bf16` and NEVER
    rely on `torch.cuda.is_bf16_supported()` (which returns True via slow emulation
    on PyTorch 2.11+cu130). Always gate on `cc[0] >= 8` and force `torch.float16`.
  - Stage all checkpoints, tars, and extracted pages in `/tmp` (NOT `/kaggle/working`,
    which has a 20 GB limit), deleting each `.tar` immediately after extraction.
  - Soft budget 660 min (11h inside Kaggle's 12h hard kill) + SIGTERM flush + 5-min
    incremental HF Private Hub sync & auto-resume.
  - Mandatory `missing_keys == 0` checkpoint assertion + 2-page fail-fast sanity gate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import glob
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

EXP_ID = "2026-12-06T15-40-exp-d21-pre-engraved-consensus-pseudo"
KERNEL_SLUG = os.environ.get("D21_KERNEL_SLUG", "gregoreesmaa/omr-exp-d21-preeng-s0")
HF_REPO_ID = os.environ.get("D21_HF_REPO_ID", "gregoreesmaa/sheet-music-converter-omr")
HF_INPUT_PREFIX = os.environ.get("D21_HF_INPUT_PREFIX", "datasets/rlvr")
HF_OUT_PREFIX = os.environ.get(
    "D21_HF_OUT_PREFIX", "datasets/exp_d21_pre_engraved_consensus/preds"
)
HF_RUN_LEDGER = f"runs/{EXP_ID}.json"

TEACHER_A_ID = os.environ.get("D21_TEACHER_A_ID", "iter29_s2_4k_ema")
TEACHER_A_HF_CKPT = os.environ.get(
    "D21_TEACHER_A_CKPT", "checkpoints/iter29_s2/milestones/step_004000_ema.pt"
)
TEACHER_B_ID = os.environ.get("D21_TEACHER_B_ID", "iter27_s2_6k_ema")
TEACHER_B_HF_CKPT = os.environ.get(
    "D21_TEACHER_B_CKPT",
    "checkpoints/iter27_s2/milestones/step_006000_ema.pt",
)

# Shard range assigned to this kernel invocation (override via env for s0, s1, ...)
SHARD_START = int(os.environ.get("D21_SHARD_START", "0"))
SHARD_END = int(os.environ.get("D21_SHARD_END", "10"))  # exclusive

REPO_GIT_URL = "https://github.com/gregoreesmaa/sheet-music-converter.git"
WORK_ROOT = Path("/tmp/exp_d21_work")

MAX_DIM = int(os.environ.get("D21_MAX_DIM", "1536"))
MAX_LEN = int(os.environ.get("D21_MAX_LEN", "4096"))
SOFT_BUDGET_MINUTES = float(os.environ.get("D21_MAX_MINUTES", "660"))
SYNC_EVERY_MINUTES = float(os.environ.get("D21_SYNC_EVERY_MINUTES", "5.0"))
SYNC_EVERY_PAGES = int(os.environ.get("D21_SYNC_EVERY_PAGES", "250"))
USE_OEMER_DEWARP = os.environ.get("D21_OEMER_DEWARP", "1").strip() not in ("0", "false", "False")
USE_SUPPRESS_EARLY_EOS = os.environ.get("D21_SUPPRESS_EARLY_EOS", "1").strip() not in (
    "0",
    "false",
    "False",
)


def _log(msg: str, tag: str = "EXP-D21") -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}][{tag}] {msg}", flush=True)


def _read_hf_token() -> str:
    """Read HF_TOKEN privately from env, /kaggle/input/**/hf_token.txt, or kaggle_secrets."""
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


def _ensure_deps() -> None:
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
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], check=True)


def _select_cuda_amp_dtype(device_index: int = 0) -> Tuple[Any, str]:
    """Strictly select FP16 on Turing (SM 7.5 T4) and BF16 only on Ampere+ (cc >= 8.0)."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (set enable_gpu=true in kernel-metadata.json).")
    cc = torch.cuda.get_device_capability(device_index)
    if cc[0] >= 8:
        return torch.bfloat16, "bf16"
    # Turing T4 (cc=7.5): NEVER use BF16 emulation and NEVER fall back silently to FP32.
    return torch.float16, "fp16"


def _upload_file_retry(api: Any, local_path: Path, repo_path: str) -> None:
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


def _atomic_write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _load_existing_preds(path: Path) -> Tuple[List[Dict[str, Any]], Set[str]]:
    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    if not path.is_file():
        return rows, seen
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = str(rec.get("page_id") or rec.get("image") or "")
            if k and k not in seen:
                seen.add(k)
                rows.append(rec)
    return rows, seen


def _download_existing_hf_pred(
    hf_token: str, hf_sync_path: str, local_out: Path
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    from huggingface_hub import hf_hub_download

    if not local_out.is_file():
        try:
            dl = hf_hub_download(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                filename=hf_sync_path,
                local_dir=str(local_out.parent / "_hf_resume"),
                token=hf_token,
            )
            shutil.copy2(dl, local_out)
            _log(f"Auto-resumed existing HF predictions from {hf_sync_path}")
        except Exception:
            pass
    return _load_existing_preds(local_out)


def _setup_repo(work_root: Path) -> Path:
    repo_root = work_root / "sheet-music-converter"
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
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=str(repo_root), text=True
    ).strip()
    _log(f"sheet-music-converter @ {commit}")
    return repo_root


def _discover_shard_tars(api: Any) -> List[str]:
    files = api.list_repo_files(HF_REPO_ID, repo_type="dataset")
    prefix = HF_INPUT_PREFIX.rstrip("/") + "/"
    tars = sorted(
        f for f in files if f.startswith(prefix) and (f.endswith(".tar") or f.endswith(".tar.gz"))
    )
    return tars


def _extract_shard_manifest(shard_dir: Path) -> List[Dict[str, Any]]:
    """Load shard manifest JSONL if present, otherwise index extracted page images."""
    manifests = sorted(shard_dir.rglob("*.jsonl"))
    rows: List[Dict[str, Any]] = []
    if manifests:
        for mp in manifests:
            with mp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    img_rel = str(r.get("image_rel") or r.get("image") or "")
                    cand = shard_dir / img_rel
                    if not cand.is_file():
                        cand = Path(img_rel)
                    if not cand.is_file():
                        hits = list(shard_dir.rglob(Path(img_rel).name))
                        if hits:
                            cand = hits[0]
                    if not cand.is_file():
                        continue
                    r_norm = dict(r)
                    r_norm["local_image"] = str(cand.resolve())
                    r_norm["page_id"] = str(
                        r.get("page_id") or r.get("image_rel") or r.get("image") or cand.name
                    )
                    rows.append(r_norm)
    else:
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for img_p in sorted(shard_dir.rglob(ext)):
                rel = img_p.relative_to(shard_dir).as_posix()
                rows.append(
                    {
                        "page_id": rel,
                        "image": rel,
                        "local_image": str(img_p.resolve()),
                        "domain": "pre_engraved",
                        "license": "PDM-1.0",
                        "era": "19c",
                    }
                )
    return rows


def _run_teacher_worker(args: argparse.Namespace) -> int:
    """Single-GPU worker pinned via CUDA_VISIBLE_DEVICES."""
    import torch
    from PIL import Image
    from huggingface_hub import HfApi

    tag = f"D21-{args.teacher_id}"
    repo_root = Path(args.repo_root).resolve()
    mvd_dir = repo_root / "tmp-train" / "mvd"
    if str(mvd_dir) not in sys.path:
        sys.path.insert(0, str(mvd_dir))

    import decode_flags as dflags  # noqa: E402
    import eval_uni_suite31 as ev  # noqa: E402
    import preprocess_dewarp as pdewarp  # noqa: E402
    import uni_omr  # noqa: E402

    hf_token = _read_hf_token()
    api = HfApi(token=hf_token)

    device = torch.device("cuda:0")
    amp_dtype, dtype_label = _select_cuda_amp_dtype(0)
    cc = torch.cuda.get_device_capability(0)
    _log(
        f"GPU: {torch.cuda.get_device_name(0)} | cc={cc[0]}.{cc[1]} | "
        f"amp_dtype={dtype_label} (T4 FP16-safe)",
        tag=tag,
    )

    # Mandatory Checkpoint Integrity Gate (cloud-kaggle/SKILL.md)
    model, model_cfg, ckpt_meta = ev.load_uni_checkpoint(args.ckpt, device=device)
    missing = ckpt_meta.get("missing_keys") or []
    assert len(missing) == 0, f"FATAL: missing_keys={len(missing)} in {args.ckpt}: {missing[:8]}"
    model.eval()
    _log(
        f"Loaded {Path(args.ckpt).name} | vocab={model_cfg.vocab_size} | missing_keys=0",
        tag=tag,
    )

    input_rows: List[Dict[str, Any]] = []
    with Path(args.input_manifest).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                input_rows.append(json.loads(line))

    out_path = Path(args.out_jsonl)
    pred_rows, done_ids = _download_existing_hf_pred(hf_token, args.hf_sync_path, out_path)
    pending = [r for r in input_rows if str(r.get("page_id") or r.get("image")) not in done_ids]
    _log(
        f"Shard pages: total={len(input_rows)}, resumed={len(done_ids)}, pending={len(pending)}",
        tag=tag,
    )
    if not pending:
        return 0

    stop_requested = False

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        _log("SIGTERM received — flushing predictions and syncing to HF.", tag=tag)

    signal.signal(signal.SIGTERM, _on_sigterm)

    pad_id, _, eos_id, _, _, _ = ev._vocab_spec(int(model_cfg.vocab_size))
    guard_cfg = (
        dflags.DecodeGuardConfig(suppress_early_eos=True) if args.suppress_early_eos else None
    )

    t_start = time.monotonic()
    t_last_sync = t_start
    new_since_sync = 0
    sanity_checked = 0
    sanity_ok = 0

    def _flush_and_sync(reason: str) -> None:
        nonlocal t_last_sync, new_since_sync
        _atomic_write_jsonl(out_path, pred_rows)
        try:
            _upload_file_retry(api, out_path, args.hf_sync_path)
            _log(
                f"Synced {len(pred_rows)} preds -> HF {args.hf_sync_path} ({reason})",
                tag=tag,
            )
        except Exception as exc:  # noqa: BLE001
            _log(f"Warning: HF sync failed ({reason}): {exc}", tag=tag)
        t_last_sync = time.monotonic()
        new_since_sync = 0

    for idx, row in enumerate(pending):
        elapsed_min = (time.monotonic() - t_start) / 60.0
        if stop_requested or elapsed_min >= float(args.max_minutes):
            _log(
                f"Stopping gracefully at idx={idx}/{len(pending)} "
                f"(elapsed={elapsed_min:.1f}m, stop_requested={stop_requested})",
                tag=tag,
            )
            break

        img_path = Path(str(row.get("local_image") or row.get("image")))
        page_id = str(row.get("page_id") or row.get("image") or img_path.name)
        img_t: Optional[torch.Tensor] = None
        seq: Optional[torch.Tensor] = None
        try:
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
            if args.oemer_dewarp:
                try:
                    rgb, _ = pdewarp.oemer_staffline_vertical_dewarp(rgb)
                except Exception:
                    pass
            resized = uni_omr._resize_fullpage_pil(rgb, int(args.max_dim))
            img_t = uni_omr._pil_to_chw_tensor(resized).unsqueeze(0).to(device)

            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=amp_dtype):
                if args.use_mtp_spec:
                    seq, _ = ev.generate_mtp_spec(
                        model,
                        img_t,
                        max_len=int(args.max_len),
                        use_grammar=bool(args.use_grammar),
                        strict_grammar=False,
                        decode_guard_cfg=guard_cfg,
                        return_stats=True,
                    )
                else:
                    seq, _ = ev.generate_constrained(
                        model,
                        img_t,
                        max_len=int(args.max_len),
                        strict=False,
                        return_info=True,
                    )
                seq_ids = seq[0].detach().cpu().tolist()
                hit_eos = eos_id in seq_ids[1:]
                tok_count = max(0, len(seq_ids) - 1)
                truncated = (not hit_eos) and (tok_count >= int(args.max_len) - 1)
                mean_lp: Optional[float] = None
                if hit_eos:
                    mean_lp = float(
                        ev.compute_sequence_mean_logprob(model, img_t, seq, pad_id=pad_id)
                    )

            bekern_raw = ev.decode_uni_compat(
                seq_ids, vocab_size=int(model_cfg.vocab_size), skip_special=True
            )
            bekern_text = (
                " ".join(str(t) for t in bekern_raw)
                if isinstance(bekern_raw, (list, tuple))
                else str(bekern_raw)
            )
            rec: Dict[str, Any] = {
                "page_id": page_id,
                "image": str(row.get("image") or page_id),
                "orig_image": str(row.get("orig_image") or row.get("image") or page_id),
                "teacher_id": args.teacher_id,
                "bekern_text": bekern_text,
                "hit_eos": bool(hit_eos),
                "truncated": bool(truncated),
                "token_count": int(tok_count),
                "mean_logprob": round(mean_lp, 5) if mean_lp is not None else None,
                "domain": str(row.get("domain") or "pre_engraved"),
                "license": str(row.get("license") or row.get("license_spdx") or "PDM-1.0"),
                "era": str(row.get("era") or "19c"),
                "archive": str(row.get("archive") or row.get("source_repo") or row.get("source") or ""),
                "composer": str(row.get("composer") or ""),
                "title": str(row.get("title") or ""),
            }
            pred_rows.append(rec)
            new_since_sync += 1

            # 2-page fail-fast sanity gate on fresh start
            if sanity_checked < 2:
                sanity_checked += 1
                if bekern_text.strip() and "<schema:full>" in bekern_text:
                    sanity_ok += 1
                if sanity_checked == 2 and sanity_ok < 2:
                    raise RuntimeError(
                        f"FAIL-FAST 2-page sanity gate failed ({sanity_ok}/2 valid bekern-full) "
                        f"for {args.teacher_id}"
                    )
                elif sanity_checked == 2:
                    _log("2-page fail-fast sanity gate PASSED (2/2 valid bekern-full)", tag=tag)

        except torch.cuda.OutOfMemoryError:
            _log(f"CUDA OOM on {page_id} — skipping and clearing cache", tag=tag)
            torch.cuda.empty_cache()
            gc.collect()
        finally:
            del img_t, seq

        if (
            new_since_sync >= int(args.sync_every_pages)
            or (time.monotonic() - t_last_sync) / 60.0 >= float(args.sync_every_minutes)
        ):
            _flush_and_sync(f"periodic idx={idx + 1}/{len(pending)}")

    if new_since_sync > 0 or not out_path.is_file():
        _flush_and_sync("final")
    return 0


def _update_ledger(
    api: Any,
    work_root: Path,
    *,
    status: str,
    completed_shards: List[str],
    total_shards: int,
    elapsed_min: float,
) -> None:
    payload = {
        "exp_id": EXP_ID,
        "provider": "kaggle_2xt4_fp16",
        "kernel": KERNEL_SLUG,
        "status": status,
        "teacher_a": {"id": TEACHER_A_ID, "ckpt": TEACHER_A_HF_CKPT},
        "teacher_b": {"id": TEACHER_B_ID, "ckpt": TEACHER_B_HF_CKPT},
        "shard_range": [SHARD_START, SHARD_END],
        "completed_shards": completed_shards,
        "total_shards": total_shards,
        "elapsed_minutes": round(elapsed_min, 2),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    p = work_root / "run_ledger.json"
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        _upload_file_retry(api, p, HF_RUN_LEDGER)
    except Exception as exc:  # noqa: BLE001
        _log(f"Warning: failed to update HF ledger: {exc}")


def _run_coordinator() -> int:
    t0 = time.monotonic()
    _ensure_deps()
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    hf_token = _read_hf_token()
    api = HfApi(token=hf_token)

    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 1, "No CUDA GPU detected!"
    for i in range(n_gpus):
        cc = torch.cuda.get_device_capability(i)
        mem = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        _log(
            f"GPU {i}: {torch.cuda.get_device_name(i)} | cc={cc[0]}.{cc[1]} | "
            f"VRAM={mem:.2f} GiB | forcing FP16 on Turing SM 7.5"
        )

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    repo_root = _setup_repo(WORK_ROOT)

    # Download both teacher checkpoints into /tmp (NOT /kaggle/working)
    ckpts_dir = WORK_ROOT / "ckpts"
    ckpts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_a = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            filename=TEACHER_A_HF_CKPT,
            local_dir=str(ckpts_dir),
            token=hf_token,
        )
    )
    ckpt_b = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            filename=TEACHER_B_HF_CKPT,
            local_dir=str(ckpts_dir),
            token=hf_token,
        )
    )
    _log(f"Teacher A ready: {ckpt_a.name} | Teacher B ready: {ckpt_b.name}")

    all_tars = _discover_shard_tars(api)
    my_tars = all_tars[SHARD_START:SHARD_END]
    _log(
        f"Discovered {len(all_tars)} shards under {HF_INPUT_PREFIX}; "
        f"assigned [{SHARD_START}:{SHARD_END}] = {len(my_tars)} shards"
    )
    assert my_tars, f"No input shard tars found under {HF_INPUT_PREFIX} for slice [{SHARD_START}:{SHARD_END}]"

    completed_shards: List[str] = []
    _update_ledger(
        api,
        WORK_ROOT,
        status="running",
        completed_shards=completed_shards,
        total_shards=len(my_tars),
        elapsed_min=0.0,
    )

    for shard_repo_path in my_tars:
        elapsed_min = (time.monotonic() - t0) / 60.0
        remaining_min = SOFT_BUDGET_MINUTES - elapsed_min
        if remaining_min < 15.0:
            _log(f"Soft budget reached ({elapsed_min:.1f}m / {SOFT_BUDGET_MINUTES:.0f}m); stopping.")
            break

        shard_stem = Path(shard_repo_path).name.split(".")[0]
        shard_in_dir = WORK_ROOT / "shard_in"
        pages_dir = WORK_ROOT / "pages" / shard_stem
        preds_dir = WORK_ROOT / "preds"
        preds_dir.mkdir(parents=True, exist_ok=True)

        # Clean previous extracted shard to stay well within /tmp disk budget
        if pages_dir.exists():
            shutil.rmtree(pages_dir, ignore_errors=True)
        pages_dir.mkdir(parents=True, exist_ok=True)

        _log(f"Downloading shard {shard_repo_path} -> {shard_in_dir}")
        tar_local = Path(
            hf_hub_download(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                filename=shard_repo_path,
                local_dir=str(shard_in_dir),
                token=hf_token,
            )
        )
        with tarfile.open(tar_local, "r:*") as tf:
            tf.extractall(path=pages_dir)
        # Immediately delete downloaded .tar archive to protect disk budget
        try:
            tar_local.unlink()
        except OSError:
            pass

        shard_rows = _extract_shard_manifest(pages_dir)
        manifest_path = pages_dir / "_d21_shard_manifest.jsonl"
        _atomic_write_jsonl(manifest_path, shard_rows)
        _log(f"Extracted {shard_stem}: {len(shard_rows)} pages")

        base_worker_cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker",
            "--repo-root",
            str(repo_root),
            "--input-manifest",
            str(manifest_path),
            "--max-dim",
            str(MAX_DIM),
            "--max-len",
            str(MAX_LEN),
            "--use-grammar",
            "--use-mtp-spec",
            "--sync-every-minutes",
            str(SYNC_EVERY_MINUTES),
            "--sync-every-pages",
            str(SYNC_EVERY_PAGES),
            "--max-minutes",
            f"{remaining_min:.1f}",
        ]
        if USE_OEMER_DEWARP:
            base_worker_cmd.append("--oemer-dewarp")
        if USE_SUPPRESS_EARLY_EOS:
            base_worker_cmd.append("--suppress-early-eos")

        cmd_a = base_worker_cmd + [
            "--ckpt",
            str(ckpt_a),
            "--teacher-id",
            TEACHER_A_ID,
            "--out-jsonl",
            str(preds_dir / f"{shard_stem}_teacher_a.jsonl"),
            "--hf-sync-path",
            f"{HF_OUT_PREFIX}/{shard_stem}_teacher_a.jsonl",
        ]
        cmd_b = base_worker_cmd + [
            "--ckpt",
            str(ckpt_b),
            "--teacher-id",
            TEACHER_B_ID,
            "--out-jsonl",
            str(preds_dir / f"{shard_stem}_teacher_b.jsonl"),
            "--hf-sync-path",
            f"{HF_OUT_PREFIX}/{shard_stem}_teacher_b.jsonl",
        ]

        env_a = os.environ.copy()
        env_a["CUDA_VISIBLE_DEVICES"] = "0"
        env_b = os.environ.copy()
        env_b["CUDA_VISIBLE_DEVICES"] = "1" if n_gpus >= 2 else "0"

        if n_gpus >= 2:
            _log(f"Launching parallel Dual-Teacher workers on GPU 0 (A) & GPU 1 (B) for {shard_stem}")
            p_a = subprocess.Popen(cmd_a, env=env_a)
            p_b = subprocess.Popen(cmd_b, env=env_b)
            rc_a = p_a.wait()
            rc_b = p_b.wait()
            if rc_a != 0 or rc_b != 0:
                raise RuntimeError(f"Worker failure on {shard_stem}: rc_a={rc_a}, rc_b={rc_b}")
        else:
            _log(f"Single GPU detected; running Teacher A then Teacher B sequentially for {shard_stem}")
            subprocess.run(cmd_a, env=env_a, check=True)
            subprocess.run(cmd_b, env=env_b, check=True)

        completed_shards.append(shard_stem)
        shutil.rmtree(pages_dir, ignore_errors=True)
        _update_ledger(
            api,
            WORK_ROOT,
            status="running",
            completed_shards=completed_shards,
            total_shards=len(my_tars),
            elapsed_min=(time.monotonic() - t0) / 60.0,
        )

    final_status = "completed" if len(completed_shards) == len(my_tars) else "preempted"
    _update_ledger(
        api,
        WORK_ROOT,
        status=final_status,
        completed_shards=completed_shards,
        total_shards=len(my_tars),
        elapsed_min=(time.monotonic() - t0) / 60.0,
    )
    _log(f"Finished ({final_status}): {len(completed_shards)}/{len(my_tars)} shards.")
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="EXP-D21 Dual-Teacher Kaggle 2x T4 FP16 Runner")
    ap.add_argument("--worker", action="store_true", help="Run as single-GPU teacher worker")
    ap.add_argument("--repo-root", type=str, default="")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--teacher-id", type=str, default="")
    ap.add_argument("--input-manifest", type=str, default="")
    ap.add_argument("--out-jsonl", type=str, default="")
    ap.add_argument("--hf-sync-path", type=str, default="")
    ap.add_argument("--max-dim", type=int, default=MAX_DIM)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--use-grammar", action="store_true")
    ap.add_argument("--use-mtp-spec", action="store_true")
    ap.add_argument("--oemer-dewarp", action="store_true")
    ap.add_argument("--suppress-early-eos", action="store_true")
    ap.add_argument("--sync-every-minutes", type=float, default=SYNC_EVERY_MINUTES)
    ap.add_argument("--sync-every-pages", type=int, default=SYNC_EVERY_PAGES)
    ap.add_argument("--max-minutes", type=float, default=SOFT_BUDGET_MINUTES)
    return ap


def main() -> int:
    ap = _build_arg_parser()
    args, _ = ap.parse_known_args()
    if args.worker:
        return _run_teacher_worker(args)
    return _run_coordinator()


if __name__ == "__main__":
    raise SystemExit(main())

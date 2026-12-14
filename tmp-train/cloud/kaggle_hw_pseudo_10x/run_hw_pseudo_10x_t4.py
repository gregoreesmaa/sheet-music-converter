#!/usr/bin/env python3
"""10x real_hw_pseudo Dual-Teacher Standalone Mining Kernel on Kaggle 2x Tesla T4 (FP16).

Pins Teacher A (iter29_s2_4k_ema, NS=62.46) to cuda:0 and Teacher B (iter27_s2_6k_ema,
NS=59.88) to cuda:1, decoding the non-overlapping 20c_21c + 19c prioritized slice of
`datasets/rlvr/rlvr_megacorp_unlabeled_10k.tar` (skipping pages already assigned to
`omr-exp-d21-preeng-s0`).

Strict guardrails (`.agents/skills/cloud-kaggle/SKILL.md` + `40eaa21`):
  - FP16 ONLY on Turing T4 (SM 7.5) via `amp_utils.resolve_cuda_amp_dtype` + `cuda_autocast`.
    NEVER pass `--bf16` and NEVER consult `torch.cuda.is_bf16_supported()`.
  - Strictly standalone single-page decoding (`standalone_page_only=True`, no `<prev_state>`)
    and `pseudo_consensus_filter.py` with `boundary_tolerant_meter=True`.
  - Stage checkpoints, tar, and extracted pages in `/tmp` (NOT `/kaggle/working`), deleting
    the `.tar` immediately after extraction.
  - Soft budget 630 min (10.5h inside Kaggle's 12h hard kill) + SIGTERM flush + 5-min
    incremental HF Private Hub sync & auto-resume.
  - Mandatory `missing_keys == 0` checkpoint assertion + 2-page fail-fast sanity gate.
"""
from __future__ import annotations

import argparse
from collections import Counter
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

KERNEL_SLUG = os.environ.get("HWP10X_KERNEL_SLUG", "gregoreesmaa/omr-hw-pseudo-10x-s0")
HF_REPO_ID = os.environ.get("HWP10X_HF_REPO_ID", "gregoreesmaa/sheet-music-converter-omr")
HF_TAR_PATH = os.environ.get("HWP10X_HF_TAR_PATH", "datasets/rlvr/rlvr_megacorp_unlabeled_10k.tar")
HF_MANIFEST_PATH = os.environ.get(
    "HWP10X_HF_MANIFEST_PATH", "datasets/rlvr/rlvr_megacorp_unlabeled_10k.jsonl"
)
HF_D21_EXISTING_A = os.environ.get(
    "HWP10X_D21_EXISTING_A",
    "datasets/exp_d21_pre_engraved_consensus/preds/rlvr_megacorp_unlabeled_10k_teacher_a.jsonl",
)
HF_OUT_PREFIX = os.environ.get("HWP10X_HF_OUT_PREFIX", "datasets/hw_pseudo_10x/s0")
HF_RUN_LEDGER = "runs/omr-hw-pseudo-10x-s0.json"

# Skip first 2500 rows of the 10k tar so we have zero overlap with omr-exp-d21-preeng-s0
SKIP_PREFIX_ROWS = int(os.environ.get("HWP10X_SKIP_PREFIX_ROWS", "2500"))
TARGET_LIMIT = int(os.environ.get("HWP10X_LIMIT", "7500"))

TEACHER_A_ID = os.environ.get("HWP10X_TEACHER_A_ID", "iter29_s2_4k_ema")
TEACHER_A_HF_CKPT = os.environ.get(
    "HWP10X_TEACHER_A_CKPT", "checkpoints/iter29_s2/milestones/step_004000_ema.pt"
)
TEACHER_B_ID = os.environ.get("HWP10X_TEACHER_B_ID", "iter27_s2_6k_ema")
TEACHER_B_HF_CKPT = os.environ.get(
    "HWP10X_TEACHER_B_CKPT", "checkpoints/iter27_s2/milestones/step_006000_ema.pt"
)

REPO_GIT_URL = "https://github.com/gregoreesmaa/sheet-music-converter.git"
WORK_ROOT = Path("/tmp/hw_pseudo_10x_work")

MAX_DIM = int(os.environ.get("HWP10X_MAX_DIM", "1536"))
MAX_LEN = int(os.environ.get("HWP10X_MAX_LEN", "4096"))
SOFT_BUDGET_MINUTES = float(os.environ.get("HWP10X_MAX_MINUTES", "630"))
SYNC_EVERY_MINUTES = float(os.environ.get("HWP10X_SYNC_EVERY_MINUTES", "5.0"))
SYNC_EVERY_PAGES = int(os.environ.get("HWP10X_SYNC_EVERY_PAGES", "100"))
USE_OEMER_DEWARP = os.environ.get("HWP10X_OEMER_DEWARP", "1").strip() not in ("0", "false", "False")
USE_SUPPRESS_EARLY_EOS = os.environ.get("HWP10X_SUPPRESS_EARLY_EOS", "1").strip() not in (
    "0",
    "false",
    "False",
)


def _log(msg: str, tag: str = "HWP10X") -> None:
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


def _build_prioritized_manifest(
    pages_dir: Path,
    manifest_jsonl: Path,
    exclude_ids: Set[str],
    skip_prefix: int,
    limit: int,
) -> List[Dict[str, Any]]:
    """Build non-overlapping 20c_21c -> 19c -> <=18c prioritized page list."""
    raw_rows: List[Dict[str, Any]] = []
    if manifest_jsonl.is_file():
        with manifest_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    raw_rows.append(json.loads(line))

    # Build fast basename lookup for extracted images
    img_by_rel: Dict[str, Path] = {}
    img_by_name: Dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        for p in pages_dir.rglob(ext):
            rel = p.relative_to(pages_dir).as_posix()
            img_by_rel[rel] = p
            img_by_name[p.name] = p

    candidates: List[Dict[str, Any]] = []
    for idx, r in enumerate(raw_rows):
        if idx < skip_prefix:
            continue
        img_rel = str(r.get("image_rel") or r.get("image") or "").replace("\\", "/")
        page_id = str(r.get("page_id") or img_rel or Path(img_rel).name)
        if page_id in exclude_ids or img_rel in exclude_ids:
            continue
        cand = img_by_rel.get(img_rel)
        if cand is None:
            cand = img_by_name.get(Path(img_rel).name)
        if cand is None or not cand.is_file():
            continue
        rec = dict(r)
        rec["page_id"] = page_id
        rec["image"] = img_rel or cand.name
        rec["orig_image"] = str(r.get("orig_image") or r.get("image") or img_rel)
        rec["local_image"] = str(cand.resolve())
        rec["domain"] = "real_hw_pseudo"
        rec["era"] = str(r.get("era") or "19c")
        rec["license"] = str(r.get("license") or r.get("license_spdx") or "PDM-1.0")
        rec["archive"] = str(r.get("archive") or r.get("source_repo") or r.get("source") or "megacorp")
        candidates.append(rec)

    # Prioritize 20c_21c first (mdc_catalonia / rism_sbb / rism_onb boost), then 19c, then <=18c
    era_rank = {"20c_21c": 0, "19c": 1, "<=18c": 2}
    candidates.sort(key=lambda r: (era_rank.get(str(r.get("era", "")), 3), str(r.get("page_id", ""))))
    if limit > 0:
        candidates = candidates[:limit]
    return candidates


def _run_teacher_worker(args: argparse.Namespace) -> int:
    """Single-GPU teacher worker pinned via CUDA_VISIBLE_DEVICES (T4 FP16 via amp_utils)."""
    import torch
    from PIL import Image
    from huggingface_hub import HfApi

    tag = f"HWP10X-{args.teacher_id}"
    repo_root = Path(args.repo_root).resolve()
    mvd_dir = repo_root / "tmp-train" / "mvd"
    if str(mvd_dir) not in sys.path:
        sys.path.insert(0, str(mvd_dir))

    import amp_utils  # noqa: E402
    import decode_flags as dflags  # noqa: E402
    import eval_uni_suite31 as ev  # noqa: E402
    import preprocess_dewarp as pdewarp  # noqa: E402
    import uni_omr  # noqa: E402

    hf_token = _read_hf_token()
    api = HfApi(token=hf_token)

    device = torch.device("cuda:0")
    amp_dtype = amp_utils.resolve_cuda_amp_dtype(device)
    assert amp_dtype is not None, "CUDA GPU required!"
    cc = torch.cuda.get_device_capability(0)
    _log(
        f"GPU: {torch.cuda.get_device_name(0)} | cc={cc[0]}.{cc[1]} | "
        f"amp_dtype={amp_dtype} (via amp_utils.py, T4 FP16-safe)",
        tag=tag,
    )

    # Mandatory Checkpoint Integrity Gate
    model, model_cfg, ckpt_meta = ev.load_uni_checkpoint(args.ckpt, device=device)
    missing = ckpt_meta.get("missing_keys") or []
    assert len(missing) == 0, f"FATAL: missing_keys={len(missing)} in {args.ckpt}: {missing[:8]}"
    model.eval()
    _log(f"Loaded {Path(args.ckpt).name} | vocab={model_cfg.vocab_size} | missing_keys=0", tag=tag)

    input_rows: List[Dict[str, Any]] = []
    with Path(args.input_manifest).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                input_rows.append(json.loads(line))

    out_path = Path(args.out_jsonl)
    pred_rows, done_ids = _download_existing_hf_pred(hf_token, args.hf_sync_path, out_path)
    pending = [r for r in input_rows if str(r.get("page_id") or r.get("image")) not in done_ids]
    _log(f"Pages: total={len(input_rows)}, resumed={len(done_ids)}, pending={len(pending)}", tag=tag)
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
            _log(f"Synced {len(pred_rows)} preds -> HF {args.hf_sync_path} ({reason})", tag=tag)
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

            with torch.inference_mode(), amp_utils.cuda_autocast(device, amp_dtype=amp_dtype):
                seq, _ = ev.generate_mtp_spec(
                    model,
                    img_t,
                    max_len=int(args.max_len),
                    use_grammar=True,
                    strict_grammar=False,
                    decode_guard_cfg=guard_cfg,
                    return_stats=True,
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
                "domain": "real_hw_pseudo",
                "license": str(row.get("license") or "PDM-1.0"),
                "era": str(row.get("era") or "19c"),
                "archive": str(row.get("archive") or "megacorp"),
                "composer": str(row.get("composer") or ""),
                "title": str(row.get("title") or ""),
                "standalone_page_only": True,
            }
            pred_rows.append(rec)
            new_since_sync += 1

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


def _run_live_consensus_filter(
    repo_root: Path,
    pred_a_path: Path,
    pred_b_path: Path,
    out_manifest: Path,
    out_summary: Path,
) -> Dict[str, Any]:
    """Run pushed `pseudo_consensus_filter.py` with boundary_tolerant_meter=True & standalone_page_only=True."""
    mvd_dir = repo_root / "tmp-train" / "mvd"
    if str(mvd_dir) not in sys.path:
        sys.path.insert(0, str(mvd_dir))
    import pseudo_consensus_filter as pcf  # noqa: E402

    rows_a, _ = _load_existing_preds(pred_a_path)
    rows_b, _ = _load_existing_preds(pred_b_path)
    map_a = {str(r.get("page_id") or r.get("image")): r for r in rows_a}
    map_b = {str(r.get("page_id") or r.get("image")): r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))

    cfg = pcf.ConsensusConfig(
        boundary_tolerant_meter=True,
        require_rust_compile=False,  # Final Rust Gate-1 verified locally on Windows before manifest merge
        source_id="hw_pseudo_10x_s0_iter29_iter27_standalone",
        generator="multi-teacher-consensus@v2-standalone",
    )

    accepted_rows: List[Dict[str, Any]] = []
    accepted_by_era: Counter[str] = Counter()
    reject_reasons: Counter[str] = Counter()

    for k in common:
        ra, rb = map_a[k], map_b[k]
        ta = pcf.TeacherPrediction(
            bekern_text=str(ra.get("bekern_text") or ""),
            hit_eos=bool(ra.get("hit_eos", True)),
            truncated=bool(ra.get("truncated", False)),
            token_count=ra.get("token_count"),
            mean_logprob=ra.get("mean_logprob"),
            teacher_id=str(ra.get("teacher_id") or TEACHER_A_ID),
        )
        tb = pcf.TeacherPrediction(
            bekern_text=str(rb.get("bekern_text") or ""),
            hit_eos=bool(rb.get("hit_eos", True)),
            truncated=bool(rb.get("truncated", False)),
            token_count=rb.get("token_count"),
            mean_logprob=rb.get("mean_logprob"),
            teacher_id=str(rb.get("teacher_id") or TEACHER_B_ID),
        )
        meta = {
            "image": str(ra.get("image") or k),
            "orig_image": str(ra.get("orig_image") or ra.get("image") or k),
            "era": str(ra.get("era") or "19c"),
            "license": str(ra.get("license") or "PDM-1.0"),
            "archive": str(ra.get("archive") or "megacorp"),
            "composer": str(ra.get("composer") or ""),
            "title": str(ra.get("title") or ""),
            "domain": "real_hw_pseudo",
        }
        res = pcf.evaluate_consensus_pair(meta, ta, tb, cfg)
        if res.accepted and res.row is not None:
            row_out = dict(res.row)
            row_out["bekern_text"] = res.chosen_bekern or ""
            row_out["standalone_page_only"] = True
            row_out["boundary_tolerant_meter"] = True
            row_out["rust_gate_pending_local"] = True
            accepted_rows.append(row_out)
            accepted_by_era[meta["era"]] += 1
        else:
            for reason in res.reasons:
                reject_reasons[reason] += 1

    _atomic_write_jsonl(out_manifest, accepted_rows)
    summary = {
        "kernel": KERNEL_SLUG,
        "teacher_a": TEACHER_A_ID,
        "teacher_b": TEACHER_B_ID,
        "boundary_tolerant_meter": True,
        "standalone_page_only": True,
        "require_rust_compile_on_kaggle": False,
        "n_pred_a": len(map_a),
        "n_pred_b": len(map_b),
        "n_common": len(common),
        "n_accepted_pre_rust": len(accepted_rows),
        "accept_rate_pre_rust": round(len(accepted_rows) / max(1, len(common)), 4),
        "accepted_by_era": dict(accepted_by_era),
        "top_reject_reasons": reject_reasons.most_common(15),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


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
            f"VRAM={mem:.2f} GiB | FP16 via amp_utils.py"
        )

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    repo_root = _setup_repo(WORK_ROOT)

    # Download teacher checkpoints into /tmp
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
    _log(f"Teacher A: {ckpt_a.name} | Teacher B: {ckpt_b.name}")

    # Download manifest + existing D21 teacher A preds to guarantee zero overlap
    meta_dir = WORK_ROOT / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    manifest_jsonl = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            filename=HF_MANIFEST_PATH,
            local_dir=str(meta_dir),
            token=hf_token,
        )
    )
    exclude_ids: Set[str] = set()
    try:
        d21_p = Path(
            hf_hub_download(
                repo_id=HF_REPO_ID,
                repo_type="dataset",
                filename=HF_D21_EXISTING_A,
                local_dir=str(meta_dir),
                token=hf_token,
            )
        )
        _, exclude_ids = _load_existing_preds(d21_p)
        _log(f"Loaded {len(exclude_ids)} existing D21 page_ids to exclude")
    except Exception as exc:  # noqa: BLE001
        _log(f"Note: could not load D21 exclusion list ({exc}); relying on SKIP_PREFIX_ROWS={SKIP_PREFIX_ROWS}")

    # Download and extract 10k tar into /tmp, then immediately unlink tar
    pages_dir = WORK_ROOT / "pages"
    if pages_dir.exists():
        shutil.rmtree(pages_dir, ignore_errors=True)
    pages_dir.mkdir(parents=True, exist_ok=True)
    tar_local = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            filename=HF_TAR_PATH,
            local_dir=str(WORK_ROOT / "tar_in"),
            token=hf_token,
        )
    )
    _log(f"Extracting {tar_local.name} -> {pages_dir}")
    with tarfile.open(tar_local, "r:*") as tf:
        tf.extractall(path=pages_dir)
    try:
        tar_local.unlink()
    except OSError:
        pass

    shard_rows = _build_prioritized_manifest(
        pages_dir,
        manifest_jsonl,
        exclude_ids=exclude_ids,
        skip_prefix=SKIP_PREFIX_ROWS,
        limit=TARGET_LIMIT,
    )
    era_counts = Counter(r.get("era", "unknown") for r in shard_rows)
    _log(f"Prioritized target pool: {len(shard_rows)} pages | eras={dict(era_counts)}")

    input_manifest = WORK_ROOT / "target_manifest.jsonl"
    _atomic_write_jsonl(input_manifest, shard_rows)

    preds_dir = WORK_ROOT / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    pred_a_path = preds_dir / "pred_teacher_a.jsonl"
    pred_b_path = preds_dir / "pred_teacher_b.jsonl"

    remaining_min = max(30.0, SOFT_BUDGET_MINUTES - (time.monotonic() - t0) / 60.0)
    base_cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--repo-root",
        str(repo_root),
        "--input-manifest",
        str(input_manifest),
        "--max-dim",
        str(MAX_DIM),
        "--max-len",
        str(MAX_LEN),
        "--sync-every-minutes",
        str(SYNC_EVERY_MINUTES),
        "--sync-every-pages",
        str(SYNC_EVERY_PAGES),
        "--max-minutes",
        f"{remaining_min:.1f}",
    ]
    if USE_OEMER_DEWARP:
        base_cmd.append("--oemer-dewarp")
    if USE_SUPPRESS_EARLY_EOS:
        base_cmd.append("--suppress-early-eos")

    cmd_a = base_cmd + [
        "--ckpt",
        str(ckpt_a),
        "--teacher-id",
        TEACHER_A_ID,
        "--out-jsonl",
        str(pred_a_path),
        "--hf-sync-path",
        f"{HF_OUT_PREFIX}/pred_teacher_a.jsonl",
    ]
    cmd_b = base_cmd + [
        "--ckpt",
        str(ckpt_b),
        "--teacher-id",
        TEACHER_B_ID,
        "--out-jsonl",
        str(pred_b_path),
        "--hf-sync-path",
        f"{HF_OUT_PREFIX}/pred_teacher_b.jsonl",
    ]

    env_a = os.environ.copy()
    env_a["CUDA_VISIBLE_DEVICES"] = "0"
    env_b = os.environ.copy()
    env_b["CUDA_VISIBLE_DEVICES"] = "1" if n_gpus >= 2 else "0"

    if n_gpus >= 2:
        _log("Launching parallel Dual-Teacher workers on GPU 0 (iter29_s2_4k) & GPU 1 (iter27_s2_6k)")
        p_a = subprocess.Popen(cmd_a, env=env_a)
        p_b = subprocess.Popen(cmd_b, env=env_b)
        rc_a = p_a.wait()
        rc_b = p_b.wait()
        if rc_a != 0 or rc_b != 0:
            raise RuntimeError(f"Worker failure: rc_a={rc_a}, rc_b={rc_b}")
    else:
        subprocess.run(cmd_a, env=env_a, check=True)
        subprocess.run(cmd_b, env=env_b, check=True)

    # Run live standalone page-split-ignorant consensus filter (boundary_tolerant_meter=True)
    out_manifest = preds_dir / "manifest_hw_pseudo_10x_s0_pre_rust.jsonl"
    out_summary = preds_dir / "summary_hw_pseudo_10x_s0.json"
    summary = _run_live_consensus_filter(repo_root, pred_a_path, pred_b_path, out_manifest, out_summary)
    _log(
        f"Live consensus (boundary_tolerant_meter=True, pre-Rust): "
        f"{summary['n_accepted_pre_rust']}/{summary['n_common']} "
        f"({100.0 * summary['accept_rate_pre_rust']:.2f}%) | eras={summary['accepted_by_era']}"
    )

    _upload_file_retry(api, out_manifest, f"{HF_OUT_PREFIX}/manifest_hw_pseudo_10x_s0_pre_rust.jsonl")
    _upload_file_retry(api, out_summary, f"{HF_OUT_PREFIX}/summary_hw_pseudo_10x_s0.json")
    _upload_file_retry(api, out_summary, HF_RUN_LEDGER)
    _log("Uploaded consensus manifest, summary, and run ledger to HF Private Hub.")
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="10x real_hw_pseudo Kaggle 2x T4 FP16 Runner")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--repo-root", type=str, default="")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--teacher-id", type=str, default="")
    ap.add_argument("--input-manifest", type=str, default="")
    ap.add_argument("--out-jsonl", type=str, default="")
    ap.add_argument("--hf-sync-path", type=str, default="")
    ap.add_argument("--max-dim", type=int, default=MAX_DIM)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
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

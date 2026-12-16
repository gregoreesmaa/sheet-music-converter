#!/usr/bin/env python3
"""Diverse-Teacher Standalone Consensus Pseudo-Labeling Pipeline v2 for Kaggle 2x Tesla T4 (FP16).

Pins two architecturally & temporally diverse teachers onto Kaggle's 2x Tesla T4 (16 GB each):
  - GPU 0 (`cuda:0`): Teacher A = `iter29_198M` (`checkpoints/iter29_s2/milestones/step_004000_ema.pt`,
                      12-dec-layer, vocab=747)
  - GPU 1 (`cuda:1`): Teacher B = `iter35_12k_ema` (`checkpoints/iter35/uni_omr_v2_ema_step012000.pt`,
                      144M Two-Gear 8-dec-layer, vocab=750)

Hard Guardrails (`.agents/skills/cloud-kaggle/SKILL.md` + `VARIANCE.md v5`):
  - **FP16 ONLY on Turing T4 (SM 7.5)**: `--amp-dtype fp16` (default). NEVER pass `--amp-dtype bf16`
    on SM < 8 and NEVER consult `torch.cuda.is_bf16_supported()` (PyTorch 2.11+ emulates BF16 on T4).
  - **`<= 15 GB` shard & `/tmp` disk safety**: Stages checkpoints, tar shard, and extracted pages in
    `/tmp/hw_pseudo_v2_work` (NOT `/kaggle/working`), enforces `MAX_SHARD_GB <= 15.0`, and immediately
    unlinks the `.tar` archive after extraction.
  - **Strictly standalone single-page decoding**: `standalone_page_only=True`, zero `<prev_state>`
    carryover, `boundary_tolerant_meter=True`.
  - **Strict 5-Gate Consensus Filtering (`pseudo_consensus_filter.py`)**:
      1. Clean decode (`hit_eos=True`, `truncated=False`, 0 OOV/`U+26A0`, `<= 3950` tok) +
         Rust `assembly-serialize bekern-decode` compile verification.
      2. Cross-teacher agreement: `tok_lcs >= 0.90` AND pitched-note `note_f1 >= 0.92`.
      3. Structural integrity: `r_meter >= 0.95`, 0 repetition loops, 0 phantom extra staves,
         `n_staves >= 2`.
      4. Zero eval leakage (`EvalBlocklist` + `Vault-60` + `v03_eval_blocklist.json`) &
         strict commercial allowlist ONLY (blocks `gallica`, `cvc-muscima`, `openewld`, `NC`, etc.)
         enforced both BEFORE GPU inference (zero wasted T4 burn) and inside `pseudo_consensus_filter.py`.
  - **0.00 Colab CU**: Runs on Kaggle free `2x T4` (or local CPU/GPU dry-run).
  - **Resilience**: 630 min soft budget (10.5h inside Kaggle's 12h kill), SIGTERM flush, incremental
    HF Private Hub sync every 5 min / 100 pages, `missing_keys == 0` assertion, and 2-page fail-fast
    sanity gate.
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
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

# ---------------------------------------------------------------------------
# Configurable Wave / Shard Defaults (override via env vars or CLI flags)
# ---------------------------------------------------------------------------

WAVE_ID = os.environ.get("HWP_V2_WAVE", "w1_rlvr10k")
KERNEL_SLUG = os.environ.get("HWP_V2_KERNEL_SLUG", "gregoreesmaa/omr-hw-pseudo-consensus-v2-w1")
HF_REPO_ID = os.environ.get("HWP_V2_HF_REPO_ID", "gregoreesmaa/sheet-music-converter-omr")
HF_TAR_PATH = os.environ.get("HWP_V2_HF_TAR_PATH", "datasets/rlvr/rlvr_megacorp_unlabeled_10k.tar")
HF_MANIFEST_PATH = os.environ.get(
    "HWP_V2_HF_MANIFEST_PATH", "datasets/rlvr/rlvr_megacorp_unlabeled_10k.jsonl"
)
HF_OUT_PREFIX = os.environ.get("HWP_V2_HF_OUT_PREFIX", f"datasets/hw_pseudo_consensus_v2/{WAVE_ID}")
HF_RUN_LEDGER = os.environ.get(
    "HWP_V2_RUN_LEDGER", f"runs/omr-hw-pseudo-consensus-v2-{WAVE_ID}.json"
)
HF_RUST_BIN_PATH = os.environ.get(
    "HWP_V2_HF_RUST_BIN", "tools/assembly-serialize-linux-x86_64"
)

# Diverse Teacher Pair: 198M (12-dec, vocab=747) vs 144M Two-Gear (8-dec, vocab=750)
TEACHER_A_ID = os.environ.get("HWP_V2_TEACHER_A_ID", "iter29_198M_4k_ema")
TEACHER_A_HF_CKPT = os.environ.get(
    "HWP_V2_TEACHER_A_CKPT", "checkpoints/iter29_s2/milestones/step_004000_ema.pt"
)
TEACHER_B_ID = os.environ.get("HWP_V2_TEACHER_B_ID", "iter35_144M_12k_ema")
TEACHER_B_HF_CKPT = os.environ.get(
    "HWP_V2_TEACHER_B_CKPT", "checkpoints/iter35/uni_omr_v2_ema_step012000.pt"
)

REPO_GIT_URL = "https://github.com/gregoreesmaa/sheet-music-converter.git"
WORK_ROOT = Path(os.environ.get("HWP_V2_WORK_ROOT", "/tmp/hw_pseudo_v2_work"))

# Strict Kaggle disk & precision limits
MAX_SHARD_GB = float(os.environ.get("HWP_V2_MAX_SHARD_GB", "15.0"))
DEFAULT_AMP_DTYPE = os.environ.get("HWP_V2_AMP_DTYPE", "fp16")  # NEVER bf16 on T4!
SHARD_IDX = int(os.environ.get("HWP_V2_SHARD_IDX", "0"))
NUM_SHARDS = int(os.environ.get("HWP_V2_NUM_SHARDS", "1"))
TARGET_LIMIT = int(os.environ.get("HWP_V2_LIMIT", "0"))  # 0 = all pages in shard

# Consensus Gate Thresholds (strict defaults matching pseudo_consensus_filter.py)
MIN_TOK_LCS = float(os.environ.get("HWP_V2_MIN_TOK_LCS", "0.90"))
MIN_NOTE_F1 = float(os.environ.get("HWP_V2_MIN_NOTE_F1", "0.92"))
MIN_R_METER = float(os.environ.get("HWP_V2_MIN_R_METER", "0.95"))
MIN_STAVES = int(os.environ.get("HWP_V2_MIN_STAVES", "2"))

MAX_DIM = int(os.environ.get("HWP_V2_MAX_DIM", "1536"))
MAX_LEN = int(os.environ.get("HWP_V2_MAX_LEN", "4096"))
SOFT_BUDGET_MINUTES = float(os.environ.get("HWP_V2_MAX_MINUTES", "630"))
SYNC_EVERY_MINUTES = float(os.environ.get("HWP_V2_SYNC_EVERY_MINUTES", "5.0"))
SYNC_EVERY_PAGES = int(os.environ.get("HWP_V2_SYNC_EVERY_PAGES", "100"))
USE_OEMER_DEWARP = os.environ.get("HWP_V2_OEMER_DEWARP", "1").strip() not in (
    "0",
    "false",
    "False",
)
USE_SUPPRESS_EARLY_EOS = os.environ.get("HWP_V2_SUPPRESS_EARLY_EOS", "1").strip() not in (
    "0",
    "false",
    "False",
)


def _log(msg: str, tag: str = "HWP-V2") -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}][{tag}] {msg}", flush=True)


def _resolve_amp_dtype(requested: str, device: Any) -> Optional[Any]:
    """Resolve AMP dtype with a hard Turing T4 (SM 7.5) FP16-only safety guard.

    - On CPU (`device.type != 'cuda'` or CUDA unavailable): returns `None`.
    - `--amp-dtype fp16`: returns `torch.float16` on any CUDA GPU (safe on T4 SM 7.5).
    - `--amp-dtype bf16`: HARD-REJECTED on SM < 8 (prevents PyTorch 2.11+ silent slow
      BF16 software emulation on Kaggle T4).
    - `--amp-dtype fp32` / `none`: returns `None` (full FP32).
    - `--amp-dtype auto`: delegates to `amp_utils.resolve_cuda_amp_dtype(device)`.
    """
    import torch

    req = (requested or "fp16").strip().lower()
    if req in ("none", "fp32", "off"):
        return None

    dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0].lower()
    if dev_type != "cuda" or not torch.cuda.is_available():
        return None

    major, minor = torch.cuda.get_device_capability(device)
    if req == "fp16":
        return torch.float16
    if req == "bf16":
        if int(major) < 8:
            raise RuntimeError(
                f"FATAL: --amp-dtype bf16 is forbidden on SM {major}.{minor} (Turing T4). "
                "Use --amp-dtype fp16 to prevent slow software BF16 emulation."
            )
        return torch.bfloat16
    if req == "auto":
        return torch.bfloat16 if int(major) >= 8 else torch.float16
    raise ValueError(f"Unsupported --amp-dtype: {requested!r} (expected fp16|bf16|fp32|auto)")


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
    for p in (
        Path.home() / ".secrets" / "hf-token.txt",
        Path.home() / ".cache" / "huggingface" / "token",
    ):
        if p.is_file():
            cand = p.read_text(encoding="utf-8").strip()
            if cand:
                return cand
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        cand = (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        if cand:
            return cand
    except Exception:
        pass
    raise RuntimeError(
        "HF_TOKEN not found in env, /kaggle/input/**/hf_token.txt (gregoreesmaa/omr-hf-auth), "
        "local ~/.secrets/hf-token.txt, or kaggle_secrets."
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


def _atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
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
    """Locate local checkout if running inside repo, else shallow-clone on Kaggle."""
    script_repo = Path(__file__).resolve().parents[3]
    if (script_repo / "tmp-train" / "mvd" / "pseudo_consensus_filter.py").is_file():
        return script_repo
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


def _resolve_rust_binary(
    repo_root: Path,
    explicit_rust_bin: Optional[Path] = None,
    hf_token: Optional[str] = None,
    work_root: Optional[Path] = None,
) -> Optional[Path]:
    """Find or fetch Rust `assembly-serialize` binary for Gate 1 bekern-decode verification."""
    candidates: List[Path] = []
    if explicit_rust_bin is not None:
        candidates.append(explicit_rust_bin)
    bin_name = "assembly-serialize.exe" if os.name == "nt" else "assembly-serialize"
    candidates.extend(
        [
            repo_root / "converter" / "assembly-serialize" / "target" / "release" / bin_name,
            repo_root / "converter" / "assembly-serialize" / "target" / "debug" / bin_name,
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand

    # On Kaggle Linux, try fetching prebuilt binary from HF if staged
    if os.name != "nt" and hf_token and work_root is not None:
        try:
            from huggingface_hub import hf_hub_download

            dl = Path(
                hf_hub_download(
                    repo_id=HF_REPO_ID,
                    repo_type="dataset",
                    filename=HF_RUST_BIN_PATH,
                    local_dir=str(work_root / "bin"),
                    token=hf_token,
                )
            )
            dl.chmod(0o755)
            _log(f"Fetched prebuilt Linux Rust binary from HF: {dl}")
            return dl
        except Exception:
            pass
    return None


def _dir_size_gb(path: Path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total / (1024.0 ** 3)


def _build_prioritized_manifest(
    repo_root: Path,
    pages_dir: Path,
    manifest_jsonl: Path,
    *,
    shard_idx: int = 0,
    num_shards: int = 1,
    limit: int = 0,
    v03_blocklist_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """Build 20c_21c -> 19c -> <=18c prioritized page list with Gate-5 pre-filtering.

    Pre-filters commercial-quarantined archives (`gallica`, `cvc-muscima`, `openewld`, `NC`)
    and eval-leaked pages (`EvalBlocklist` + `Vault-60` + `v03_eval_blocklist.json`) BEFORE
    GPU inference so zero T4 quota is wasted on non-promotable pages.
    """
    mvd_dir = repo_root / "tmp-train" / "mvd"
    if str(mvd_dir) not in sys.path:
        sys.path.insert(0, str(mvd_dir))
    import audit_hw_variance as ahv  # noqa: E402
    import pseudo_consensus_filter as pcf  # noqa: E402

    vault60 = ahv.load_vault60_blocklist(pcf.DEFAULT_VAULT60_PATH)
    v03_bl = pcf.load_v03_eval_blocklist(v03_blocklist_path)

    raw_rows: List[Dict[str, Any]] = []
    if manifest_jsonl.is_file():
        with manifest_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    raw_rows.append(json.loads(line))

    img_by_rel: Dict[str, Path] = {}
    img_by_name: Dict[str, Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        for p in pages_dir.rglob(ext):
            rel = p.relative_to(pages_dir).as_posix()
            img_by_rel[rel] = p
            img_by_name[p.name] = p

    candidates: List[Dict[str, Any]] = []
    prefilter_drops: Counter = Counter()
    for r in raw_rows:
        img_rel = str(r.get("image_rel") or r.get("image") or "").replace("\\", "/")
        page_id = str(r.get("page_id") or img_rel or Path(img_rel).name)
        cand = img_by_rel.get(img_rel)
        if cand is None:
            cand = img_by_name.get(Path(img_rel).name)
        if cand is None or not cand.is_file():
            prefilter_drops["missing_image"] += 1
            continue

        rec = dict(r)
        rec["page_id"] = page_id
        rec["image"] = img_rel or cand.name
        rec["orig_image"] = str(r.get("orig_image") or r.get("image") or img_rel)
        rec["local_image"] = str(cand.resolve())
        rec["domain"] = "real_hw_pseudo"
        rec["era"] = pcf.normalize_era(r.get("era") or "19c")
        rec["license"] = str(r.get("license") or r.get("license_spdx") or "PDM-1.0")
        rec["source_repo"] = str(
            r.get("source_repo") or r.get("archive") or r.get("source") or "megacorp"
        )

        # Gate-5 pre-filter BEFORE burning GPU cycles
        block_reason = pcf.check_eval_and_quarantine(rec, vault60=vault60, v03_bl=v03_bl)
        if block_reason is not None:
            prefilter_drops[block_reason.split(":")[0]] += 1
            continue
        candidates.append(rec)

    # Prioritize 20c_21c first, then 19c, then <=18c, then unknown
    era_rank = {"20c_21c": 0, "19c": 1, "<=18c": 2, "unknown": 3}
    candidates.sort(
        key=lambda r: (era_rank.get(str(r.get("era", "")), 4), str(r.get("page_id", "")))
    )

    # Deterministic strided sharding across Kaggle waves
    if num_shards > 1:
        candidates = [c for idx, c in enumerate(candidates) if (idx % num_shards) == shard_idx]
    if limit > 0:
        candidates = candidates[:limit]
    return candidates, prefilter_drops


def _run_teacher_worker(args: argparse.Namespace) -> int:
    """Single-GPU teacher worker pinned via CUDA_VISIBLE_DEVICES (T4 FP16-safe)."""
    import torch
    from PIL import Image
    from huggingface_hub import HfApi

    tag = f"HWP-V2-{args.teacher_id}"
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

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dtype = _resolve_amp_dtype(args.amp_dtype, device)
    if device.type == "cuda":
        cc = torch.cuda.get_device_capability(0)
        _log(
            f"GPU: {torch.cuda.get_device_name(0)} | cc={cc[0]}.{cc[1]} | "
            f"requested={args.amp_dtype} -> amp_dtype={amp_dtype} (T4 FP16-safe)",
            tag=tag,
        )
    else:
        _log(f"CPU mode | amp_dtype={amp_dtype}", tag=tag)

    # Mandatory Checkpoint Integrity Gate (zero missing keys)
    model, model_cfg, ckpt_meta = ev.load_uni_checkpoint(args.ckpt, device=device)
    missing = ckpt_meta.get("missing_keys") or []
    assert len(missing) == 0, f"FATAL: missing_keys={len(missing)} in {args.ckpt}: {missing[:8]}"
    model.eval()
    _log(
        f"Loaded {Path(args.ckpt).name} | vocab={model_cfg.vocab_size} | "
        f"n_dec={getattr(model_cfg, 'n_dec_layers', '?')} | missing_keys=0",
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
                width, height = rgb.size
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
                "width": int(row.get("width") or width),
                "height": int(row.get("height") or height),
                "domain": "real_hw_pseudo",
                "license": str(row.get("license") or "PDM-1.0"),
                "era": str(row.get("era") or "19c"),
                "source_repo": str(row.get("source_repo") or row.get("archive") or "megacorp"),
                "work_id": str(row.get("work_id") or Path(page_id).stem),
                "composer": str(row.get("composer") or ""),
                "title": str(row.get("title") or ""),
                "sha256": str(row.get("sha256") or ""),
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


def _run_consensus_filter(
    repo_root: Path,
    pred_a_path: Path,
    pred_b_path: Path,
    out_manifest: Path,
    out_summary: Path,
    *,
    bekern_out_dir: Optional[Path] = None,
    rust_bin: Optional[Path] = None,
    require_rust_compile: bool = True,
    v03_blocklist_path: Optional[Path] = None,
    min_tok_lcs: float = MIN_TOK_LCS,
    min_note_f1: float = MIN_NOTE_F1,
    min_r_meter: float = MIN_R_METER,
    min_staves: int = MIN_STAVES,
) -> Dict[str, Any]:
    """Run strict 5-gate `pseudo_consensus_filter.py` with standalone_page_only=True."""
    mvd_dir = repo_root / "tmp-train" / "mvd"
    if str(mvd_dir) not in sys.path:
        sys.path.insert(0, str(mvd_dir))
    import audit_hw_variance as ahv  # noqa: E402
    import pseudo_consensus_filter as pcf  # noqa: E402

    rows_a, _ = _load_existing_preds(pred_a_path)
    rows_b, _ = _load_existing_preds(pred_b_path)
    map_a = {str(r.get("page_id") or r.get("image")): r for r in rows_a}
    map_b = {str(r.get("page_id") or r.get("image")): r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))

    effective_rust = bool(require_rust_compile and rust_bin is not None and rust_bin.is_file())
    if require_rust_compile and not effective_rust:
        _log(
            "WARNING: Rust `assembly-serialize` binary unavailable in this environment; "
            "marking accepted rows `rust_gate_pending_local=True` for mandatory local Rust verification."
        )

    cfg = pcf.ConsensusConfig(
        min_tok_lcs=float(min_tok_lcs),
        min_note_f1=float(min_note_f1),
        min_r_meter=float(min_r_meter),
        min_staves=int(min_staves),
        boundary_tolerant_meter=True,
        require_rust_compile=effective_rust,
        rust_bin=rust_bin if rust_bin is not None else pcf.DEFAULT_RUST_BIN,
        v03_blocklist_path=v03_blocklist_path,
        source_id=f"hw_pseudo_consensus_v2_{WAVE_ID}",
        generator="diverse-teacher-consensus@v2-iter29-iter35-standalone",
    )
    vault60 = ahv.load_vault60_blocklist(cfg.vault60_path)
    v03_bl = pcf.load_v03_eval_blocklist(cfg.v03_blocklist_path)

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
            "width": int(ra.get("width") or 0),
            "height": int(ra.get("height") or 0),
            "era": str(ra.get("era") or "19c"),
            "license": str(ra.get("license") or "PDM-1.0"),
            "source_repo": str(ra.get("source_repo") or ra.get("archive") or "megacorp"),
            "work_id": str(ra.get("work_id") or Path(k).stem),
            "composer": str(ra.get("composer") or ""),
            "title": str(ra.get("title") or ""),
            "sha256": str(ra.get("sha256") or ""),
            "domain": "real_hw_pseudo",
        }
        res = pcf.evaluate_consensus_pair(
            meta,
            ta,
            tb,
            cfg=cfg,
            vault60=vault60,
            v03_bl=v03_bl,
            bekern_out_dir=bekern_out_dir,
        )
        if res.accepted and res.row is not None:
            row_out = dict(res.row)
            row_out["bekern_text"] = res.chosen_bekern or ""
            row_out["standalone_page_only"] = True
            row_out["boundary_tolerant_meter"] = True
            row_out["rust_compile_verified"] = effective_rust
            row_out["rust_gate_pending_local"] = not effective_rust
            accepted_rows.append(row_out)
            accepted_by_era[str(row_out.get("era") or "unknown")] += 1
        else:
            for reason in res.reasons:
                reject_reasons[reason.split(":")[0]] += 1

    _atomic_write_jsonl(out_manifest, accepted_rows)
    summary = {
        "kernel": KERNEL_SLUG,
        "wave_id": WAVE_ID,
        "teacher_a": TEACHER_A_ID,
        "teacher_b": TEACHER_B_ID,
        "amp_dtype_policy": "fp16_only_on_t4_sm75",
        "max_shard_gb": MAX_SHARD_GB,
        "colab_cu_burned": 0.0,
        "boundary_tolerant_meter": True,
        "standalone_page_only": True,
        "rust_compile_verified": effective_rust,
        "thresholds": {
            "min_tok_lcs": min_tok_lcs,
            "min_note_f1": min_note_f1,
            "min_r_meter": min_r_meter,
            "min_staves": min_staves,
        },
        "n_pred_a": len(map_a),
        "n_pred_b": len(map_b),
        "n_common": len(common),
        "n_accepted": len(accepted_rows),
        "accept_rate": round(len(accepted_rows) / max(1, len(common)), 4),
        "accepted_by_era": dict(accepted_by_era),
        "top_reject_reasons": reject_reasons.most_common(15),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _run_cpu_dry_run(args: argparse.Namespace) -> int:
    """End-to-end CPU dry-run validating AMP guards, Gate-5 prefilter, Rust compile, and metadata."""
    import torch

    _log("Starting CPU dry-run validation (CUDA_VISIBLE_DEVICES='' safe)...")
    repo_root = _setup_repo(WORK_ROOT)

    # 1. Verify kernel-metadata.json invariants (slug == title, private, GPU, omr-hf-auth)
    meta_path = Path(__file__).resolve().parent / "kernel-metadata.json"
    assert meta_path.is_file(), f"Missing {meta_path}"
    kmeta = json.loads(meta_path.read_text(encoding="utf-8"))
    slug = str(kmeta["id"]).split("/", 1)[1]
    assert kmeta["title"] == slug, f"Kaggle title/slug mismatch: {kmeta['title']} != {slug}"
    assert kmeta["is_private"] is True, "Kernel must be private!"
    assert kmeta["enable_gpu"] is True, "Kernel must enable GPU!"
    assert "gregoreesmaa/omr-hf-auth" in kmeta.get("dataset_sources", []), "Missing omr-hf-auth!"
    _log(f"[PASS] kernel-metadata.json valid: id={kmeta['id']}")

    # 2. Verify AMP dtype resolution (CPU -> None; --amp-dtype fp16 accepted)
    cpu_amp = _resolve_amp_dtype(args.amp_dtype, torch.device("cpu"))
    assert cpu_amp is None, f"Expected None on CPU, got {cpu_amp}"
    _log(f"[PASS] AMP guard validated on CPU (requested={args.amp_dtype} -> None)")

    # 3. Verify Rust binary discovery & synthetic 4-case 5-gate consensus filter
    rust_bin = _resolve_rust_binary(
        repo_root, explicit_rust_bin=Path(args.rust_bin) if args.rust_bin else None
    )
    _log(f"Rust binary discovered: {rust_bin} (exists={bool(rust_bin and rust_bin.is_file())})")

    # Build a valid 2-staff 4/4 standalone bekern-full page (3 bars, >=12 notes, r_meter=1.0)
    bar_s1 = "quarter C 4 quarter D 4 quarter E 4 quarter F 4"
    bar_s2 = "half C 3 half G 3"
    valid_bekern = (
        "<schema:full> <sys> "
        "clef-G-2 key0 time-4-4 "
        f"{bar_s1} <staff> clef-F-4 key0 time-4-4 {bar_s2} bar "
        f"{bar_s1} <staff> {bar_s2} bar "
        f"{bar_s1} <staff> {bar_s2} bar-light-heavy"
    )
    mismatched_bekern = valid_bekern.replace("quarter D 4", "quarter A 4").replace(
        "quarter E 4", "quarter B 4"
    )
    bad_meter_bekern = (
        "<schema:full> <sys> "
        "clef-G-2 key0 time-4-4 "
        "quarter C 4 quarter D 4 <staff> clef-F-4 key0 time-4-4 half C 3 bar "
        "quarter C 4 quarter D 4 <staff> half C 3 bar "
        "quarter C 4 quarter D 4 <staff> half C 3 bar-light-heavy"
    )

    with tempfile.TemporaryDirectory(prefix="hwp_v2_dryrun_") as td:
        td_path = Path(td)
        pages_dir = td_path / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("clean_20c.jpg", "mismatch_19c.jpg", "badmeter_19c.jpg", "gallica_nc.jpg"):
            (pages_dir / fname).write_bytes(b"\xff\xd8\xff\xd9")

        # 3a. Verify Gate-5 prefilter drops commercial quarantine (`gallica` / `CC-BY-NC`)
        raw_manifest = td_path / "raw_manifest.jsonl"
        _atomic_write_jsonl(
            raw_manifest,
            [
                {"page_id": "clean_20c", "image": "clean_20c.jpg", "era": "20c_21c", "license": "PDM-1.0", "source_repo": "mdc_catalonia"},
                {"page_id": "mismatch_19c", "image": "mismatch_19c.jpg", "era": "19c", "license": "CC0-1.0", "source_repo": "ulb_darmstadt"},
                {"page_id": "badmeter_19c", "image": "badmeter_19c.jpg", "era": "19c", "license": "PDM-1.0", "source_repo": "alvin_se"},
                {"page_id": "gallica_nc", "image": "gallica_nc.jpg", "era": "20c_21c", "license": "CC-BY-NC-4.0", "source_repo": "bnf_gallica"},
            ],
        )
        filtered, drops = _build_prioritized_manifest(repo_root, pages_dir, raw_manifest)
        assert len(filtered) == 3, f"Expected 3 clean pages after Gate-5 prefilter, got {len(filtered)}"
        assert filtered[0]["page_id"] == "clean_20c", "Expected 20c_21c prioritized first!"
        assert drops.get("quarantine", 0) + drops.get("quarantine_license", 0) == 1, f"Unexpected drops: {drops}"
        _log(f"[PASS] Gate-5 prefilter & 20c_21c prioritization: kept={len(filtered)} drops={dict(drops)}")

        # 3b. Verify full 5-gate consensus filter (including real Rust compile when binary exists)
        pred_a = td_path / "pred_a.jsonl"
        pred_b = td_path / "pred_b.jsonl"
        _atomic_write_jsonl(
            pred_a,
            [
                {"page_id": "clean_20c", "image": "clean_20c.jpg", "era": "20c_21c", "license": "PDM-1.0", "source_repo": "mdc_catalonia", "bekern_text": valid_bekern, "hit_eos": True, "truncated": False, "teacher_id": TEACHER_A_ID},
                {"page_id": "mismatch_19c", "image": "mismatch_19c.jpg", "era": "19c", "license": "CC0-1.0", "source_repo": "ulb_darmstadt", "bekern_text": valid_bekern, "hit_eos": True, "truncated": False, "teacher_id": TEACHER_A_ID},
                {"page_id": "badmeter_19c", "image": "badmeter_19c.jpg", "era": "19c", "license": "PDM-1.0", "source_repo": "alvin_se", "bekern_text": bad_meter_bekern, "hit_eos": True, "truncated": False, "teacher_id": TEACHER_A_ID},
                {"page_id": "gallica_nc", "image": "gallica_nc.jpg", "era": "20c_21c", "license": "CC-BY-NC-4.0", "source_repo": "bnf_gallica", "bekern_text": valid_bekern, "hit_eos": True, "truncated": False, "teacher_id": TEACHER_A_ID},
            ],
        )
        _atomic_write_jsonl(
            pred_b,
            [
                {"page_id": "clean_20c", "image": "clean_20c.jpg", "era": "20c_21c", "license": "PDM-1.0", "source_repo": "mdc_catalonia", "bekern_text": valid_bekern, "hit_eos": True, "truncated": False, "teacher_id": TEACHER_B_ID},
                {"page_id": "mismatch_19c", "image": "mismatch_19c.jpg", "era": "19c", "license": "CC0-1.0", "source_repo": "ulb_darmstadt", "bekern_text": mismatched_bekern, "hit_eos": True, "truncated": False, "teacher_id": TEACHER_B_ID},
                {"page_id": "badmeter_19c", "image": "badmeter_19c.jpg", "era": "19c", "license": "PDM-1.0", "source_repo": "alvin_se", "bekern_text": bad_meter_bekern, "hit_eos": True, "truncated": False, "teacher_id": TEACHER_B_ID},
                {"page_id": "gallica_nc", "image": "gallica_nc.jpg", "era": "20c_21c", "license": "CC-BY-NC-4.0", "source_repo": "bnf_gallica", "bekern_text": valid_bekern, "hit_eos": True, "truncated": False, "teacher_id": TEACHER_B_ID},
            ],
        )
        out_manifest = td_path / "accepted.jsonl"
        out_summary = td_path / "summary.json"
        summary = _run_consensus_filter(
            repo_root,
            pred_a,
            pred_b,
            out_manifest,
            out_summary,
            bekern_out_dir=td_path / "bekerns",
            rust_bin=rust_bin,
            require_rust_compile=not args.no_rust_compile,
        )
        assert summary["n_common"] == 4, summary
        assert summary["n_accepted"] == 1, f"Expected exactly 1 accepted row, got: {summary}"
        assert summary["accepted_by_era"] == {"20c_21c": 1}, summary
        _log(
            f"[PASS] 5-gate consensus filter dry-run PASSED: "
            f"accepted={summary['n_accepted']}/{summary['n_common']} "
            f"| rust_compile_verified={summary['rust_compile_verified']} "
            f"| rejects={summary['top_reject_reasons']}"
        )

    _log("ALL CPU DRY-RUN CHECKS PASSED.")
    return 0


def _run_coordinator(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    _ensure_deps()
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    hf_token = _read_hf_token()
    api = HfApi(token=hf_token)

    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 1, "No CUDA GPU detected! Use --dry-run for CPU validation."
    for i in range(n_gpus):
        cc = torch.cuda.get_device_capability(i)
        mem = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        resolved = _resolve_amp_dtype(args.amp_dtype, torch.device(f"cuda:{i}"))
        _log(
            f"GPU {i}: {torch.cuda.get_device_name(i)} | cc={cc[0]}.{cc[1]} | "
            f"VRAM={mem:.2f} GiB | amp_dtype={resolved}"
        )

    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    repo_root = _setup_repo(WORK_ROOT)

    # Download diverse teacher checkpoints into /tmp
    ckpts_dir = WORK_ROOT / "ckpts"
    ckpts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_a = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            filename=args.teacher_a_ckpt,
            local_dir=str(ckpts_dir),
            token=hf_token,
        )
    )
    ckpt_b = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            filename=args.teacher_b_ckpt,
            local_dir=str(ckpts_dir),
            token=hf_token,
        )
    )
    _log(f"Teacher A ({TEACHER_A_ID}): {ckpt_a.name} | Teacher B ({TEACHER_B_ID}): {ckpt_b.name}")

    # Download manifest + tar shard into /tmp, enforce <= 15 GB disk safety, unlink tar immediately
    meta_dir = WORK_ROOT / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    manifest_jsonl = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            filename=args.hf_manifest_path,
            local_dir=str(meta_dir),
            token=hf_token,
        )
    )

    pages_dir = WORK_ROOT / "pages"
    if pages_dir.exists():
        shutil.rmtree(pages_dir, ignore_errors=True)
    pages_dir.mkdir(parents=True, exist_ok=True)
    tar_local = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            filename=args.hf_tar_path,
            local_dir=str(WORK_ROOT / "tar_in"),
            token=hf_token,
        )
    )
    tar_gb = tar_local.stat().st_size / (1024.0 ** 3)
    assert tar_gb <= MAX_SHARD_GB, f"Shard {tar_local.name} ({tar_gb:.2f} GB) exceeds {MAX_SHARD_GB:.1f} GB limit!"
    _log(f"Extracting {tar_local.name} ({tar_gb:.2f} GB <= {MAX_SHARD_GB:.1f} GB) -> {pages_dir}")
    with tarfile.open(tar_local, "r:*") as tf:
        tf.extractall(path=pages_dir)
    try:
        tar_local.unlink()
    except OSError:
        pass
    extracted_gb = _dir_size_gb(pages_dir)
    _log(f"Extracted shard size: {extracted_gb:.2f} GB (tar deleted)")

    shard_rows, prefilter_drops = _build_prioritized_manifest(
        repo_root,
        pages_dir,
        manifest_jsonl,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        limit=args.limit,
    )
    era_counts = Counter(r.get("era", "unknown") for r in shard_rows)
    _log(
        f"Prioritized clean pool: {len(shard_rows)} pages | eras={dict(era_counts)} | "
        f"prefilter_drops={dict(prefilter_drops)}"
    )

    input_manifest = WORK_ROOT / "target_manifest.jsonl"
    _atomic_write_jsonl(input_manifest, shard_rows)

    preds_dir = WORK_ROOT / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    pred_a_path = preds_dir / f"pred_{TEACHER_A_ID}.jsonl"
    pred_b_path = preds_dir / f"pred_{TEACHER_B_ID}.jsonl"

    remaining_min = max(30.0, float(args.max_minutes) - (time.monotonic() - t0) / 60.0)
    base_cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker",
        "--repo-root",
        str(repo_root),
        "--input-manifest",
        str(input_manifest),
        "--amp-dtype",
        str(args.amp_dtype),
        "--max-dim",
        str(args.max_dim),
        "--max-len",
        str(args.max_len),
        "--sync-every-minutes",
        str(args.sync_every_minutes),
        "--sync-every-pages",
        str(args.sync_every_pages),
        "--max-minutes",
        f"{remaining_min:.1f}",
    ]
    if args.oemer_dewarp:
        base_cmd.append("--oemer-dewarp")
    if args.suppress_early_eos:
        base_cmd.append("--suppress-early-eos")

    cmd_a = base_cmd + [
        "--ckpt",
        str(ckpt_a),
        "--teacher-id",
        TEACHER_A_ID,
        "--out-jsonl",
        str(pred_a_path),
        "--hf-sync-path",
        f"{HF_OUT_PREFIX}/pred_{TEACHER_A_ID}.jsonl",
    ]
    cmd_b = base_cmd + [
        "--ckpt",
        str(ckpt_b),
        "--teacher-id",
        TEACHER_B_ID,
        "--out-jsonl",
        str(pred_b_path),
        "--hf-sync-path",
        f"{HF_OUT_PREFIX}/pred_{TEACHER_B_ID}.jsonl",
    ]

    env_a = os.environ.copy()
    env_a["CUDA_VISIBLE_DEVICES"] = "0"
    env_b = os.environ.copy()
    env_b["CUDA_VISIBLE_DEVICES"] = "1" if n_gpus >= 2 else "0"

    if n_gpus >= 2:
        _log(f"Launching parallel 2x T4 workers: GPU0={TEACHER_A_ID} & GPU1={TEACHER_B_ID}")
        p_a = subprocess.Popen(cmd_a, env=env_a)
        p_b = subprocess.Popen(cmd_b, env=env_b)
        rc_a = p_a.wait()
        rc_b = p_b.wait()
        if rc_a != 0 or rc_b != 0:
            raise RuntimeError(f"Worker failure: rc_a={rc_a}, rc_b={rc_b}")
    else:
        subprocess.run(cmd_a, env=env_a, check=True)
        subprocess.run(cmd_b, env=env_b, check=True)

    # Run strict 5-gate consensus filter
    rust_bin = _resolve_rust_binary(
        repo_root,
        explicit_rust_bin=Path(args.rust_bin) if args.rust_bin else None,
        hf_token=hf_token,
        work_root=WORK_ROOT,
    )
    out_manifest = preds_dir / f"manifest_consensus_v2_{WAVE_ID}.jsonl"
    out_summary = preds_dir / f"summary_consensus_v2_{WAVE_ID}.json"
    summary = _run_consensus_filter(
        repo_root,
        pred_a_path,
        pred_b_path,
        out_manifest,
        out_summary,
        rust_bin=rust_bin,
        require_rust_compile=not args.no_rust_compile,
    )
    _log(
        f"Consensus v2 ({WAVE_ID}): {summary['n_accepted']}/{summary['n_common']} "
        f"({100.0 * summary['accept_rate']:.2f}%) | rust_verified={summary['rust_compile_verified']} "
        f"| eras={summary['accepted_by_era']}"
    )

    _upload_file_retry(api, out_manifest, f"{HF_OUT_PREFIX}/manifest_consensus_v2_{WAVE_ID}.jsonl")
    _upload_file_retry(api, out_summary, f"{HF_OUT_PREFIX}/summary_consensus_v2_{WAVE_ID}.json")
    _upload_file_retry(api, out_summary, HF_RUN_LEDGER)
    _log("Uploaded consensus manifest, summary, and run ledger to HF Private Hub.")
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Diverse-Teacher Standalone Consensus Pseudo-Labeling v2 (Kaggle 2x T4 FP16)"
    )
    ap.add_argument("--worker", action="store_true", help="Internal per-GPU worker mode")
    ap.add_argument("--dry-run", action="store_true", help="CPU-safe end-to-end validation dry-run")
    ap.add_argument("--repo-root", type=str, default="")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--teacher-id", type=str, default="")
    ap.add_argument("--teacher-a-ckpt", type=str, default=TEACHER_A_HF_CKPT)
    ap.add_argument("--teacher-b-ckpt", type=str, default=TEACHER_B_HF_CKPT)
    ap.add_argument("--hf-tar-path", type=str, default=HF_TAR_PATH)
    ap.add_argument("--hf-manifest-path", type=str, default=HF_MANIFEST_PATH)
    ap.add_argument("--input-manifest", type=str, default="")
    ap.add_argument("--out-jsonl", type=str, default="")
    ap.add_argument("--hf-sync-path", type=str, default="")
    ap.add_argument("--amp-dtype", type=str, default=DEFAULT_AMP_DTYPE, help="fp16 (T4 default) | bf16 (SM>=8) | fp32")
    ap.add_argument("--shard-idx", type=int, default=SHARD_IDX)
    ap.add_argument("--num-shards", type=int, default=NUM_SHARDS)
    ap.add_argument("--limit", type=int, default=TARGET_LIMIT)
    ap.add_argument("--max-dim", type=int, default=MAX_DIM)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--oemer-dewarp", action="store_true", default=USE_OEMER_DEWARP)
    ap.add_argument("--no-oemer-dewarp", action="store_false", dest="oemer_dewarp")
    ap.add_argument("--suppress-early-eos", action="store_true", default=USE_SUPPRESS_EARLY_EOS)
    ap.add_argument("--no-suppress-early-eos", action="store_false", dest="suppress_early_eos")
    ap.add_argument("--rust-bin", type=str, default="")
    ap.add_argument("--no-rust-compile", action="store_true")
    ap.add_argument("--sync-every-minutes", type=float, default=SYNC_EVERY_MINUTES)
    ap.add_argument("--sync-every-pages", type=int, default=SYNC_EVERY_PAGES)
    ap.add_argument("--max-minutes", type=float, default=SOFT_BUDGET_MINUTES)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_arg_parser()
    args, _ = ap.parse_known_args(argv)
    if args.dry_run:
        return _run_cpu_dry_run(args)
    if args.worker:
        return _run_teacher_worker(args)
    return _run_coordinator(args)


if __name__ == "__main__":
    raise SystemExit(main())

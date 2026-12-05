#!/usr/bin/env python3
"""EXP-RM-01: CPU Corpus Builder & RTX 4080 SUPER Trainer for SymbolicMusicLM (~14.3M params).

Usage:
    # Step 1 (CPU-only, ~30s): Build 0-leak uint16 token caches + stratified val_pages.jsonl
    python -u tmp-train/mvd/train_music_lm.py --build-cache-only

    # Step 2 (RTX 4080 SUPER, ~15 min, BF16, --no-cudnn): Train 6,000 steps
    python -u tmp-train/mvd/train_music_lm.py --max-steps 6000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as awv
import bekern_full as bf
import music_lm as mlm

DEFAULT_MANIFEST = Path(r"D:\tmp\uni_fullpage_iter26.jsonl")
DEFAULT_OUT_DIR = Path(r"D:\tmp\exp-rm01-music-lm")
ALLOWED_DOMAINS = frozenset({"printed", "hw_sim", "real_hw_gold", "pre_engraved"})
JAZZ_MODERN_RE = re.compile(r"jazz|bigband|big_band|swing|modern|contemporary|lead_sheet|pop|rock|stage", re.I)
PAGE_SUFFIX_RE = re.compile(r"(_photo|_p\d+|_page\d+|_c\d+|_s\d+)$", re.I)


def canonical_piece_id(row: Dict[str, Any]) -> str:
    """Canonical piece ID from xml_ref.sha256 or group, with image-stem fallback."""
    xr = row.get("xml_ref")
    if isinstance(xr, dict) and xr.get("sha256"):
        return f"xml:{str(xr['sha256'])[:16]}"
    grp = str(row.get("group") or "").strip()
    if grp:
        return PAGE_SUFFIX_RE.sub("", grp.lower())
    stem = Path(str(row.get("image") or "")).stem.lower()
    stem = PAGE_SUFFIX_RE.sub("", stem)
    return f"stem:{stem}"


def load_v03_eval_blocklist(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        out: set[str] = set()
        if isinstance(data, dict):
            for k in ("blocked_stems", "stems", "work_ids", "blocked_work_ids", "filenames", "page_ids"):
                for v in data.get(k, []) or []:
                    s = str(v).strip().lower()
                    if len(s) >= 5:
                        out.add(s)
        return out
    except Exception:
        return set()


def build_music_lm_cache(
    manifest_path: Path,
    out_dir: Path,
    *,
    seed: int = 42,
    max_pages_per_piece_train: int = 4,
    val_frac: float = 0.05,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    vault60_bl = awv.load_vault60_blocklist(MVD_DIR / "vault60_blocklist.json")
    v03_bl = load_v03_eval_blocklist(MVD_DIR / "v03_eval_blocklist.json")

    raw_rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[music-lm-cache] Loaded {len(raw_rows)} rows from {manifest_path}", flush=True)

    seen_hashes: set[str] = set()
    docs: List[Dict[str, Any]] = []
    skipped = Counter()
    eval_leaks = 0

    for row in raw_rows:
        dom = str(row.get("domain") or "").strip().lower()
        if dom not in ALLOWED_DOMAINS:
            skipped[f"excluded_domain:{dom}"] += 1
            continue

        # Assert 0 eval leaks
        if awv.check_eval_blocklist(row) is not None or awv.check_vault60_blocklist(row, vault60_bl) is not None:
            eval_leaks += 1
            continue
        stem_low = Path(str(row.get("image") or "")).stem.lower()
        if stem_low in v03_bl:
            eval_leaks += 1
            continue

        beks = row.get("bekerns") or []
        if not beks:
            skipped["empty_bekerns"] += 1
            continue

        toks: List[str] = []
        missing_bk = False
        for bp_str in beks:
            bp = Path(bp_str)
            if not bp.is_file():
                missing_bk = True
                break
            toks.extend(bp.read_text(encoding="utf-8").split())
        if missing_bk or not toks:
            skipped["missing_bekern_file"] += 1
            continue

        ids = mlm.filter_pure_musical_ids(toks)
        if len(ids) < 16:
            skipped["too_short"] += 1
            continue

        h = hashlib.sha256(bytes(np.asarray(ids, dtype=np.uint16).tobytes())).hexdigest()
        if h in seen_hashes:
            skipped["duplicate_musical_sha256"] += 1
            continue
        seen_hashes.add(h)

        pid = canonical_piece_id(row)
        era = str(row.get("era") or "unknown")
        tier = str(row.get("tier") or "T3_keyboard")
        style = str(row.get("style") or "")
        is_jazz_mod = bool(JAZZ_MODERN_RE.search(f"{style} {row.get('purpose', '')} {row.get('source', '')}"))
        docs.append(
            {
                "piece_id": pid,
                "domain": dom,
                "era": era,
                "tier": tier,
                "style": style,
                "is_jazz_modern": is_jazz_mod,
                "ids": ids,
                "image": str(row.get("image") or ""),
            }
        )

    assert eval_leaks == 0, f"HARD FAIL: detected {eval_leaks} eval leaks in {manifest_path}!"
    print(f"[music-lm-cache] Deduplicated pure-musical docs={len(docs)} (eval_leaks=0, skipped={dict(skipped)})", flush=True)

    # Group by canonical piece_id and split deterministically 95/5 stratified by (era, tier)
    piece_to_docs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for d in docs:
        piece_to_docs[d["piece_id"]].append(d)

    strata_to_pieces: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for pid, pdocs in piece_to_docs.items():
        era_top = Counter(x["era"] for x in pdocs).most_common(1)[0][0]
        tier_top = Counter(x["tier"] for x in pdocs).most_common(1)[0][0]
        strata_to_pieces[(era_top, tier_top)].append(pid)

    rng = random.Random(seed)
    train_pieces: set[str] = set()
    val_pieces: set[str] = set()
    for stratum, pids in sorted(strata_to_pieces.items()):
        pids_s = sorted(pids)
        rng.shuffle(pids_s)
        n_val = max(1, int(round(len(pids_s) * val_frac))) if len(pids_s) >= 10 else 0
        val_pieces.update(pids_s[:n_val])
        train_pieces.update(pids_s[n_val:])

    assert not (train_pieces & val_pieces), "Piece overlap between train and val!"

    train_stream: List[int] = []
    val_stream: List[int] = []
    val_pages: List[Dict[str, Any]] = []
    n_train_docs = 0
    n_train_upsampled = 0

    for pid in sorted(train_pieces):
        pdocs = piece_to_docs[pid]
        rng.shuffle(pdocs)
        capped = pdocs[:max_pages_per_piece_train]
        for d in capped:
            reps = 2 if d["is_jazz_modern"] else 1
            if reps == 2:
                n_train_upsampled += 1
            for _ in range(reps):
                train_stream.extend(d["ids"])
                train_stream.append(mlm.EOS_ID)
                n_train_docs += 1

    for pid in sorted(val_pieces):
        for d in piece_to_docs[pid]:
            val_stream.extend(d["ids"])
            val_stream.append(mlm.EOS_ID)
            val_pages.append(
                {
                    "piece_id": d["piece_id"],
                    "domain": d["domain"],
                    "era": d["era"],
                    "tier": d["tier"],
                    "style": d["style"],
                    "ids": d["ids"],
                    "tokens": [bf.FULL_ID_TO_TOKEN[i] for i in d["ids"]],
                }
            )

    train_arr = np.asarray(train_stream, dtype=np.uint16)
    val_arr = np.asarray(val_stream, dtype=np.uint16)
    train_bin = out_dir / "train_tokens.bin"
    val_bin = out_dir / "val_tokens.bin"
    val_jsonl = out_dir / "val_pages.jsonl"
    train_arr.tofile(train_bin)
    val_arr.tofile(val_bin)
    val_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_pages) + "\n", encoding="utf-8")

    meta = {
        "manifest": str(manifest_path),
        "vocab_size": mlm.VOCAB_SIZE,
        "eval_leaks": eval_leaks,
        "unique_docs": len(docs),
        "train_pieces": len(train_pieces),
        "val_pieces": len(val_pieces),
        "train_docs_packed": n_train_docs,
        "train_jazz_modern_upsampled": n_train_upsampled,
        "val_pages": len(val_pages),
        "val_pages_by_era": dict(Counter(r["era"] for r in val_pages)),
        "train_tokens": int(train_arr.size),
        "val_tokens": int(val_arr.size),
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
        "val_pages_jsonl": str(val_jsonl),
        "skipped": dict(skipped),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "cache_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[music-lm-cache] DONE in {meta['elapsed_s']}s: "
        f"train_tokens={meta['train_tokens']:,} ({meta['train_pieces']} pieces), "
        f"val_tokens={meta['val_tokens']:,} ({meta['val_pages']} pages, eras={meta['val_pages_by_era']})",
        flush=True,
    )
    return meta


def _sample_packed_batch(
    tokens_mm: np.memmap,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample 50/50 <fwd>/<rev> packed sequences of length seq_len from uint16 memmap."""
    n = int(tokens_mm.size)
    body_len = seq_len - 1  # prefix with <fwd> or <rev>
    max_start = max(1, n - body_len - 1)
    starts = rng.integers(0, max_start, size=batch_size)
    x_np = np.empty((batch_size, seq_len), dtype=np.int64)
    y_np = np.empty((batch_size, seq_len), dtype=np.int64)
    for i, st in enumerate(starts):
        chunk = tokens_mm[st : st + body_len].astype(np.int64)
        is_rev = (i % 2 == 1)
        if is_rev:
            chunk = chunk[::-1].copy()
            prefix = mlm.REV_ID
        else:
            prefix = mlm.FWD_ID
        full = np.empty(seq_len + 1, dtype=np.int64)
        full[0] = prefix
        full[1 : 1 + body_len] = chunk
        full[1 + body_len] = mlm.EOS_ID
        x_np[i] = full[:-1]
        y_np[i] = full[1:]
    return torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)


@torch.no_grad()
def evaluate_val_and_calibrate_tau(
    model: mlm.SymbolicMusicLM,
    val_mm: np.memmap,
    val_pages_path: Path,
    *,
    seq_len: int,
    device: torch.device,
    use_bf16: bool,
    eval_batches: int = 32,
    calib_pages: int = 200,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(12345)
    loss_sum = 0.0
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else torch.no_grad()
    for _ in range(eval_batches):
        xb, yb = _sample_packed_batch(val_mm, batch_size=4, seq_len=seq_len, rng=rng, device=device)
        with amp_ctx:
            logits = model(xb)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1), ignore_index=mlm.PAD_ID)
        loss_sum += float(loss.item())
    val_nll = loss_sum / float(max(1, eval_batches))
    val_ppl = math.exp(min(20.0, val_nll))

    # Calibrate 20c_21c tau_floor (95th percentile of s_p95 across 20c_21c val pages)
    tau_floor = 4.5
    if val_pages_path.is_file():
        vpages = [json.loads(l) for l in val_pages_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        p20 = [r["ids"] for r in vpages if r.get("era") == "20c_21c"][:calib_pages]
        if p20:
            s_p95_vals: List[float] = []
            for i in range(0, len(p20), 4):
                res = mlm.score_bidirectional_nll(model, p20[i : i + 4], device=device, use_bf16=use_bf16)
                s_p95_vals.extend(float(x["s_p95"]) for x in res)
            s_p95_vals.sort()
            idx95 = min(len(s_p95_vals) - 1, int(math.ceil(0.95 * len(s_p95_vals))) - 1)
            tau_floor = float(s_p95_vals[max(0, idx95)])

    model.train()
    return {"val_nll": round(val_nll, 4), "val_ppl": round(val_ppl, 3), "tau_floor_20c21c_p95": round(tau_floor, 4)}


def train_music_lm(args: argparse.Namespace) -> int:
    # Windows RTX 4080 SUPER guardrails
    torch.backends.cudnn.enabled = False
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = bool(args.bf16 and device.type == "cuda")

    out_dir = Path(args.out_dir)
    train_bin = out_dir / "train_tokens.bin"
    val_bin = out_dir / "val_tokens.bin"
    val_pages_path = out_dir / "val_pages.jsonl"
    if not train_bin.is_file() or not val_bin.is_file():
        build_music_lm_cache(Path(args.manifest), out_dir, seed=args.seed)

    train_mm = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_mm = np.memmap(val_bin, dtype=np.uint16, mode="r")

    cfg = mlm.MusicLMConfig(max_len=int(args.seq_len))
    model = mlm.SymbolicMusicLM(cfg).to(device)
    print(f"[music-lm-train] SymbolicMusicLM params={model.num_parameters():,} device={device} bf16={use_bf16}", flush=True)

    decay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    rng = np.random.default_rng(args.seed)
    best_val_nll = float("inf")
    best_meta: Dict[str, Any] = {}
    t0 = time.perf_counter()
    amp_ctx_fn = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16))
        if use_bf16
        else (lambda: torch.enable_grad())
    )

    for step in range(1, int(args.max_steps) + 1):
        # Cosine LR schedule with linear warmup
        if step <= args.warmup_steps:
            lr_now = args.lr * float(step) / float(max(1, args.warmup_steps))
        else:
            prog = float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(int(args.grad_accum)):
            xb, yb = _sample_packed_batch(train_mm, int(args.micro_bs), int(args.seq_len), rng, device)
            with amp_ctx_fn():
                logits = model(xb)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    yb.reshape(-1),
                    ignore_index=mlm.PAD_ID,
                ) / float(args.grad_accum)
            loss.backward()
            loss_acc += float(loss.item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip)).item())
        if math.isfinite(grad_norm):
            opt.step()

        if step % int(args.log_every) == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(
                f"[music-lm] step {step:5d}/{args.max_steps} loss={loss_acc:.4f} ppl={math.exp(min(20.0, loss_acc)):.2f} "
                f"lr={lr_now:.2e} gnorm={grad_norm:.2f} sps={step/max(1e-3,dt):.2f}",
                flush=True,
            )

        if step % int(args.eval_every) == 0 or step == int(args.max_steps):
            ev = evaluate_val_and_calibrate_tau(
                model, val_mm, val_pages_path, seq_len=int(args.seq_len), device=device, use_bf16=use_bf16
            )
            print(f"[music-lm-eval] step={step} {ev}", flush=True)
            if ev["val_nll"] < best_val_nll:
                best_val_nll = ev["val_nll"]
                best_meta = {
                    "step": step,
                    "config": asdict(cfg),
                    "num_parameters": model.num_parameters(),
                    **ev,
                }
                ckpt_path = out_dir / "best.pt"
                tmp_p = ckpt_path.with_suffix(".pt.tmp")
                torch.save({"model_state_dict": model.state_dict(), **best_meta}, tmp_p)
                os.replace(tmp_p, ckpt_path)
                (out_dir / "meta.json").write_text(json.dumps(best_meta, indent=2) + "\n", encoding="utf-8")
                print(f"[music-lm-save] Saved new best -> {ckpt_path} (val_ppl={ev['val_ppl']}, tau_floor={ev['tau_floor_20c21c_p95']})", flush=True)

    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="EXP-RM-01 SymbolicMusicLM Cache Builder & Trainer")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--build-cache-only", action="store_true", default=False)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cpu", action="store_true", default=False)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.build_cache_only:
        build_music_lm_cache(args.manifest, args.out_dir, seed=args.seed)
        return 0
    return train_music_lm(args)


if __name__ == "__main__":
    raise SystemExit(main())

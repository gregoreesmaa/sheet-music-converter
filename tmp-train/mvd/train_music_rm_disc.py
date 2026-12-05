#!/usr/bin/env python3
r"""EXP-RM-02: RTX 4080 SUPER Trainer for DiscriminativeMusicRM (warm-started from EXP-RM-01 best.pt).

Trains on the exact 0-leak train split from D:\tmp\exp-rm01-music-lm\train_tokens.bin
(asserting 0 SHA-256 overlap with val_pages.jsonl) with Bradley-Terry pairwise ranking
+ per-bar OMR-error BCE across 6 realistic OMR corruptions including anti-simplification pairs.

Usage:
    python -u tmp-train/mvd/train_music_rm_disc.py --max-steps 2000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import music_lm as mlm
import music_rm_disc as rm2

DEFAULT_INIT_LM = Path(r"D:\tmp\exp-rm01-music-lm\best.pt")
DEFAULT_TRAIN_BIN = Path(r"D:\tmp\exp-rm01-music-lm\train_tokens.bin")
DEFAULT_VAL_PAGES = Path(r"D:\tmp\exp-rm01-music-lm\val_pages.jsonl")
DEFAULT_OUT_DIR = Path(r"D:\tmp\exp-rm02-music-rm")
_ACCID_IDS = frozenset({26, 27, 28, 29})  # a-2, a-1, a1, a2


def load_train_docs_zero_leak(train_bin: Path, val_pages_path: Path) -> Tuple[List[List[int]], List[float]]:
    """Split train_tokens.bin by EOS_ID, assert 0 SHA-256 overlap with val_pages.jsonl, and compute chromatic weights."""
    val_hashes: set[str] = set()
    if val_pages_path.is_file():
        for l in val_pages_path.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            ids = json.loads(l)["ids"]
            val_hashes.add(hashlib.sha256(np.asarray(ids, dtype=np.uint16).tobytes()).hexdigest())

    arr = np.fromfile(train_bin, dtype=np.uint16)
    eos_positions = np.flatnonzero(arr == mlm.EOS_ID)
    docs: List[List[int]] = []
    weights: List[float] = []
    st = 0
    leaks = 0
    for ep in eos_positions:
        ep_i = int(ep)
        if ep_i - st >= 24:
            chunk = arr[st:ep_i]
            h = hashlib.sha256(chunk.tobytes()).hexdigest()
            if h in val_hashes:
                leaks += 1
            else:
                seq = chunk.tolist()
                docs.append(seq)
                # 2x upsample dense chromatic / high-accidental pages (hard 20c_21c anti-simplification pairs!)
                n_acc = sum(1 for x in seq if x in _ACCID_IDS)
                weights.append(2.0 if (n_acc / float(len(seq))) >= 0.03 else 1.0)
        st = ep_i + 1
    assert leaks == 0, f"HARD FAIL: {leaks} train docs overlapped val_pages.jsonl!"
    return docs, weights


@torch.no_grad()
def evaluate_val_pairwise(
    model: rm2.DiscriminativeMusicRM,
    val_pages: Sequence[Dict[str, Any]],
    *,
    device: torch.device,
    use_bf16: bool,
    n_pages: int = 120,
) -> Dict[str, Any]:
    model.eval()
    rng = random.Random(12345)
    subset = list(val_pages[:n_pages])
    per_kind_acc: Dict[str, float] = {}
    all_accs: List[float] = []

    for kind in rm2.CORRUPTION_KINDS:
        hits = 0
        tot = 0
        for i in range(0, len(subset), 4):
            batch = subset[i : i + 4]
            clean_ids = [r["ids"][:1536] for r in batch]
            corrupt_ids = [rm2.corrupt_musical_ids(ids, kind, rng)[0][:1536] for ids in clean_ids]
            c_sc, _ = model.forward_batch(clean_ids, device=device, use_bf16=use_bf16)
            k_sc, _ = model.forward_batch(corrupt_ids, device=device, use_bf16=use_bf16)
            hits += int((c_sc > k_sc).sum().item())
            tot += len(batch)
        acc = hits / float(max(1, tot))
        per_kind_acc[kind] = round(acc, 4)
        all_accs.append(acc)

    model.train()
    return {
        "val_pair_acc_mean": round(sum(all_accs) / float(max(1, len(all_accs))), 4),
        "val_pair_acc_by_kind": per_kind_acc,
    }


def train(args: argparse.Namespace) -> int:
    # Windows RTX 4080 SUPER guardrails
    torch.backends.cudnn.enabled = False
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = bool(args.bf16 and device.type == "cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs, doc_weights = load_train_docs_zero_leak(args.train_bin, args.val_pages)
    val_pages = [json.loads(l) for l in args.val_pages.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[rm02-train] Loaded {len(docs):,} 0-leak train docs, {len(val_pages):,} val pages", flush=True)

    backbone, lm_meta = mlm.load_music_lm_checkpoint(args.init_lm, device=device)
    model = rm2.DiscriminativeMusicRM(backbone).to(device)
    model.train()
    print(
        f"[rm02-train] Warm-started from {args.init_lm} (val_ppl={lm_meta.get('val_ppl')}) | "
        f"total_params={sum(p.numel() for p in model.parameters()):,} device={device} bf16={use_bf16}",
        flush=True,
    )

    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": args.backbone_lr, "weight_decay": 0.05},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
    )

    rng = random.Random(args.seed)
    w_probs = np.asarray(doc_weights, dtype=np.float64)
    w_probs /= w_probs.sum()
    np_rng = np.random.default_rng(args.seed)

    # Extra weight on simplify_drop (30%) so LM simplicity bias is decisively crushed!
    kind_choices = [
        "simplify_drop", "simplify_drop", "simplify_drop",
        "wrong_accidental", "wrong_clef_omr", "wrong_key_omr",
        "local_diatonic_drift", "bar_loop_or_trunc",
    ]

    best_acc = -1.0
    t0 = time.perf_counter()

    for step in range(1, int(args.max_steps) + 1):
        # Cosine LR schedule with linear warmup
        if step <= args.warmup_steps:
            lr_mult = float(step) / float(max(1, args.warmup_steps))
        else:
            prog = float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        opt.param_groups[0]["lr"] = args.backbone_lr * lr_mult
        opt.param_groups[1]["lr"] = args.head_lr * lr_mult

        opt.zero_grad(set_to_none=True)
        stat_acc = {"loss": 0.0, "bt_loss": 0.0, "bar_bce": 0.0, "pair_acc": 0.0}

        for _ in range(int(args.grad_accum)):
            idxs = np_rng.choice(len(docs), size=int(args.micro_bs), replace=False, p=w_probs)
            clean_batch: List[List[int]] = []
            corrupt_batch: List[List[int]] = []
            corrupt_labels: List[List[float]] = []
            for idx in idxs:
                seq = docs[int(idx)][: int(args.max_len)]
                kind = rng.choice(kind_choices)
                c_seq, c_lab = rm2.corrupt_musical_ids(seq, kind, rng)
                clean_batch.append(seq)
                corrupt_batch.append(c_seq[: int(args.max_len)])
                corrupt_labels.append(c_lab)

            # Single batched call for clean + corrupt
            all_scores, all_bars = model.forward_batch(clean_batch + corrupt_batch, device=device, use_bf16=use_bf16)
            B = len(clean_batch)
            loss, st = rm2.compute_pairwise_rm_loss(
                all_scores[:B],
                all_scores[B:],
                all_bars[:B],
                all_bars[B:],
                corrupt_labels,
                bar_bce_weight=float(args.bar_bce_weight),
                margin=float(args.margin),
            )
            (loss / float(args.grad_accum)).backward()
            for k in stat_acc:
                stat_acc[k] += st[k] / float(args.grad_accum)

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if math.isfinite(gnorm):
            opt.step()

        if step % int(args.log_every) == 0 or step == 1:
            dt = time.perf_counter() - t0
            print(
                f"[rm02] step {step:4d}/{args.max_steps} loss={stat_acc['loss']:.4f} "
                f"bt={stat_acc['bt_loss']:.4f} bce={stat_acc['bar_bce']:.4f} "
                f"pair_acc={stat_acc['pair_acc']:.3f} gnorm={gnorm:.2f} sps={step/max(1e-3,dt):.2f}",
                flush=True,
            )

        if step % int(args.eval_every) == 0 or step == int(args.max_steps):
            ev = evaluate_val_pairwise(model, val_pages, device=device, use_bf16=use_bf16)
            print(f"[rm02-eval] step={step} {ev}", flush=True)
            if ev["val_pair_acc_mean"] > best_acc:
                best_acc = ev["val_pair_acc_mean"]
                meta = {
                    "step": step,
                    "init_lm": str(args.init_lm),
                    "backbone_config": asdict(model.backbone.cfg),
                    **ev,
                }
                ckpt_p = out_dir / "best.pt"
                tmp_p = ckpt_p.with_suffix(".pt.tmp")
                torch.save({"model_state_dict": model.state_dict(), **meta}, tmp_p)
                os.replace(tmp_p, ckpt_p)
                (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                print(f"[rm02-save] Saved new best -> {ckpt_p} (val_pair_acc={best_acc:.4f})", flush=True)

    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="EXP-RM-02 DiscriminativeMusicRM Trainer")
    ap.add_argument("--init-lm", type=Path, default=DEFAULT_INIT_LM)
    ap.add_argument("--train-bin", type=Path, default=DEFAULT_TRAIN_BIN)
    ap.add_argument("--val-pages", type=Path, default=DEFAULT_VAL_PAGES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--backbone-lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--bar-bce-weight", type=float, default=0.50)
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cpu", action="store_true", default=False)
    return ap.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(train(parse_args()))

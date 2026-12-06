#!/usr/bin/env python3
r"""Kaggle 2x T4 Dual-Teacher Consensus Pseudo-Label Harvester (Wave 14).

Runs two independent UniOMR teachers in parallel across Kaggle's 2x T4 GPUs
(GPU 0 = Teacher A e.g. SFT `iter25_s2 4k` EMA; GPU 1 = Teacher B e.g. RLVR
`EXP-L5b 400` or lightly-jittered multi-view), then applies the strict 5-gate
`tmp-train/mvd/pseudo_consensus_filter.py` to emit VARIANCE.md v4 14-field
canonical `real_hw_pseudo` JSONL rows.

Kaggle Turing T4 Safety:
  - Auto-selects `torch.float16` on Turing (sm_75, T4) — NEVER forces BF16 on T4!
  - Uses `--no-cudnn` (`torch.backends.cudnn.enabled = False`) for variable `(H, W)` pages.
  - `--resume`-safe per-teacher JSONL append with `flush()`, surviving 12h Kaggle limits.

Usage (Kaggle 2x T4):
    python -u scripts/kaggle_wave14_consensus_pseudo.py \
      --input-manifest /kaggle/input/wave14/wave14_consensus_input_5000.jsonl \
      --image-root /kaggle/input/wave14/pages \
      --ckpt-a /kaggle/working/iter25_s2_4k_ema.pt \
      --ckpt-b /kaggle/working/exp_l5b_400.pt \
      --out-dir /kaggle/working/wave14_out \
      --dual-gpu --resume
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MVD_DIR = _REPO_ROOT / "tmp-train" / "mvd"
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))


def select_amp_dtype(device_str: str = "cuda"):
    """Select BF16 on Ampere+ (sm_80+), FP16 on Turing T4 (sm_75), None on CPU."""
    import torch

    if not device_str.startswith("cuda") or not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _resolve_image_path(rec: Dict[str, Any], image_root: Optional[Path]) -> Path:
    raw = str(rec.get("image") or rec.get("orig_image") or "")
    p = Path(raw)
    if p.is_file():
        return p
    if image_root is not None:
        cand = image_root / raw
        if cand.is_file():
            return cand
        cand2 = image_root / p.name
        if cand2.is_file():
            return cand2
    return p


def _load_done_ids(pred_path: Path) -> Set[str]:
    done: Set[str] = set()
    if not pred_path.is_file():
        return done
    with pred_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                pid = str(r.get("page_id") or r.get("image") or "")
                if pid:
                    done.add(pid)
            except Exception:
                continue
    return done


def run_single_teacher(
    *,
    input_manifest: Path,
    image_root: Optional[Path],
    ckpt_path: Path,
    out_jsonl: Path,
    teacher_id: str,
    max_len: int = 3950,
    max_edge: int = 1536,
    limit: int = 0,
    resume: bool = True,
    device: str = "cuda",
    jitter_view: bool = False,
) -> int:
    """Decode all pages in `input_manifest` with one UniOMR teacher checkpoint."""
    import torch
    from PIL import Image, ImageEnhance
    import eval_uni_suite31 as ev
    import harvest_real_hw_pseudolabels as hrv

    torch.backends.cudnn.enabled = False
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    amp_dtype = select_amp_dtype(str(dev))
    print(
        f"[wave14:{teacher_id}] Loading {ckpt_path} on {dev} (amp={amp_dtype}, jitter={jitter_view})",
        flush=True,
    )

    model, model_cfg, ckpt_meta = ev.load_uni_checkpoint(str(ckpt_path), dev)
    model.eval()

    rows: List[Dict[str, Any]] = []
    with input_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if limit > 0:
        rows = rows[:limit]

    done_ids = _load_done_ids(out_jsonl) if resume else set()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (resume and out_jsonl.is_file()) else "w"

    t0 = time.time()
    n_decoded = 0
    n_err = 0

    with out_jsonl.open(mode, encoding="utf-8") as fout:
        for idx, rec in enumerate(rows):
            pid = str(rec.get("page_id") or rec.get("image") or f"p{idx:05d}")
            if pid in done_ids:
                continue
            img_path = _resolve_image_path(rec, image_root)
            if not img_path.is_file():
                n_err += 1
                continue
            try:
                with Image.open(img_path) as im:
                    im = im.convert("RGB")
                    if jitter_view:
                        # Subtle photometrically safe multi-view contrast/brightness perturbation
                        im = ImageEnhance.Contrast(im).enhance(1.06)
                        im = ImageEnhance.Brightness(im).enhance(0.97)
                    w, h = im.size
                    res = hrv.decode_page_model(
                        model,
                        model_cfg,
                        im,
                        device=dev,
                        max_dim=max_edge,
                        max_len=max_len,
                        use_grammar=True,
                        use_mtp_spec=True,
                        use_bf16=(amp_dtype == torch.bfloat16),
                        use_fp16=(amp_dtype == torch.float16),
                    )
                toks = list(res.raw_tokens or [])
                bekern_text = " ".join(toks)
                out_rec = {
                    "page_id": pid,
                    "teacher_id": teacher_id,
                    "bekern_text": bekern_text,
                    "hit_eos": bool(res.hit_eos),
                    "truncated": bool(not res.hit_eos or len(toks) >= max_len),
                    "token_count": int(len(toks)),
                    "mean_logprob": res.mean_token_logprob,
                    "mtp_acc": res.mtp_acc,
                    "meta": {**rec, "width": w, "height": h, "image": str(img_path)},
                }
                fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                fout.flush()
                n_decoded += 1
                if dev.type == "cuda" and (n_decoded % 25 == 0):
                    torch.cuda.empty_cache()
                if n_decoded % 50 == 0:
                    dt = time.time() - t0
                    print(
                        f"[wave14:{teacher_id}] {n_decoded}/{len(rows)} decoded ({n_decoded / max(dt, 1e-3):.2f} p/s, err={n_err})",
                        flush=True,
                    )
            except Exception as exc:
                n_err += 1
                print(f"[wave14:{teacher_id}] ERR on {pid}: {exc}", flush=True)

    print(
        f"[wave14:{teacher_id}] DONE: decoded={n_decoded} skipped_resume={len(done_ids)} err={n_err} elapsed={time.time() - t0:.1f}s",
        flush=True,
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Kaggle 2x T4 Dual-Teacher Consensus Pseudo-Labeler (Wave 14)")
    ap.add_argument("--input-manifest", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, default=None)
    ap.add_argument("--ckpt-a", type=Path, required=True, help="Teacher A checkpoint (e.g. iter25_s2 4k EMA)")
    ap.add_argument("--ckpt-b", type=Path, required=True, help="Teacher B checkpoint (e.g. EXP-L5b 400)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-len", type=int, default=3950)
    ap.add_argument("--max-edge", type=int, default=1536)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dual-gpu", action="store_true", help="Run Teacher A on GPU 0 and Teacher B on GPU 1 in parallel")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--jitter-b", action="store_true", help="Apply light photometric view jitter on Teacher B")
    ap.add_argument("--worker", choices=["a", "b"], default=None, help="Internal worker flag for --dual-gpu")
    ap.add_argument("--min-tok-lcs", type=float, default=0.90)
    ap.add_argument("--min-note-f1", type=float, default=0.92)
    ap.add_argument("--min-r-meter", type=float, default=0.95)
    ap.add_argument("--min-staves", type=int, default=2)
    ap.add_argument("--max-bar-nll-cap", type=float, default=None)
    ap.add_argument("--rm-score-min", type=float, default=None)
    ap.add_argument("--music-lm-ckpt", type=Path, default=None)
    ap.add_argument("--disc-rm-ckpt", type=Path, default=None)
    ap.add_argument("--rust-bin", type=Path, default=None)
    ap.add_argument("--no-rust-compile", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Validate args & environment only; do not decode")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_a = args.out_dir / "pred_teacher_a.jsonl"
    pred_b = args.out_dir / "pred_teacher_b.jsonl"

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "input_manifest": str(args.input_manifest),
                    "ckpt_a": str(args.ckpt_a),
                    "ckpt_b": str(args.ckpt_b),
                    "out_dir": str(args.out_dir),
                    "dual_gpu": bool(args.dual_gpu),
                    "thresholds": {
                        "min_tok_lcs": args.min_tok_lcs,
                        "min_note_f1": args.min_note_f1,
                        "min_r_meter": args.min_r_meter,
                        "min_staves": args.min_staves,
                        "max_len": args.max_len,
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.worker == "a":
        return run_single_teacher(
            input_manifest=args.input_manifest,
            image_root=args.image_root,
            ckpt_path=args.ckpt_a,
            out_jsonl=pred_a,
            teacher_id="teacher_a",
            max_len=args.max_len,
            max_edge=args.max_edge,
            limit=args.limit,
            resume=args.resume,
            device="cuda",
            jitter_view=False,
        )
    if args.worker == "b":
        return run_single_teacher(
            input_manifest=args.input_manifest,
            image_root=args.image_root,
            ckpt_path=args.ckpt_b,
            out_jsonl=pred_b,
            teacher_id="teacher_b",
            max_len=args.max_len,
            max_edge=args.max_edge,
            limit=args.limit,
            resume=args.resume,
            device="cuda",
            jitter_view=args.jitter_b,
        )

    # Orchestrate both teachers
    if args.dual_gpu:
        base_cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--input-manifest",
            str(args.input_manifest),
            "--ckpt-a",
            str(args.ckpt_a),
            "--ckpt-b",
            str(args.ckpt_b),
            "--out-dir",
            str(args.out_dir),
            "--max-len",
            str(args.max_len),
            "--max-edge",
            str(args.max_edge),
            "--limit",
            str(args.limit),
        ]
        if args.image_root is not None:
            base_cmd.extend(["--image-root", str(args.image_root)])
        if args.resume:
            base_cmd.append("--resume")
        if args.jitter_b:
            base_cmd.append("--jitter-b")

        env_a = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
        env_b = dict(os.environ, CUDA_VISIBLE_DEVICES="1")
        p_a = subprocess.Popen(base_cmd + ["--worker", "a"], env=env_a)
        p_b = subprocess.Popen(base_cmd + ["--worker", "b"], env=env_b)
        rc_a = p_a.wait()
        rc_b = p_b.wait()
        if rc_a != 0 or rc_b != 0:
            print(f"[wave14] Worker failed: rc_a={rc_a} rc_b={rc_b}", file=sys.stderr)
            return 1
    else:
        run_single_teacher(
            input_manifest=args.input_manifest,
            image_root=args.image_root,
            ckpt_path=args.ckpt_a,
            out_jsonl=pred_a,
            teacher_id="teacher_a",
            max_len=args.max_len,
            max_edge=args.max_edge,
            limit=args.limit,
            resume=args.resume,
            device="cuda",
            jitter_view=False,
        )
        run_single_teacher(
            input_manifest=args.input_manifest,
            image_root=args.image_root,
            ckpt_path=args.ckpt_b,
            out_jsonl=pred_b,
            teacher_id="teacher_b",
            max_len=args.max_len,
            max_edge=args.max_edge,
            limit=args.limit,
            resume=args.resume,
            device="cuda",
            jitter_view=args.jitter_b,
        )

    # Run strict 5-gate consensus filter
    import pseudo_consensus_filter as pcf

    filt_argv = [
        "--pred-a",
        str(pred_a),
        "--pred-b",
        str(pred_b),
        "--out-manifest",
        str(args.out_dir / "manifest_wave14_consensus_pseudo.jsonl"),
        "--bekern-out-dir",
        str(args.out_dir / "bekerns"),
        "--summary-out",
        str(args.out_dir / "wave14_consensus_summary.json"),
        "--min-tok-lcs",
        str(args.min_tok_lcs),
        "--min-note-f1",
        str(args.min_note_f1),
        "--min-r-meter",
        str(args.min_r_meter),
        "--min-staves",
        str(args.min_staves),
        "--max-tokens",
        str(args.max_len),
    ]
    if args.max_bar_nll_cap is not None:
        filt_argv.extend(["--max-bar-nll-cap", str(args.max_bar_nll_cap)])
    if args.rm_score_min is not None:
        filt_argv.extend(["--rm-score-min", str(args.rm_score_min)])
    if args.music_lm_ckpt is not None:
        filt_argv.extend(["--music-lm-ckpt", str(args.music_lm_ckpt)])
    if args.disc_rm_ckpt is not None:
        filt_argv.extend(["--disc-rm-ckpt", str(args.disc_rm_ckpt)])
    if args.rust_bin is not None:
        filt_argv.extend(["--rust-bin", str(args.rust_bin)])
    if args.no_rust_compile:
        filt_argv.append("--no-rust-compile")

    return pcf.main(filt_argv)


if __name__ == "__main__":
    raise SystemExit(main())

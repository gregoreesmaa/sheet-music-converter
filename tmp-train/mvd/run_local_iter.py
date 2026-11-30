#!/usr/bin/env python3
"""Generic local (Windows RTX 4080 SUPER) trainer launcher for any ``iter_recipe`` stage.

Guards (all enforced here so no ad-hoc ps1 can regress them):
  * refuses to start unless the GPU is free (no training/eval process, no marker, no eval lease);
  * platform rules from ``iter_recipe`` (NCHW, ``--no-cudnn``, B=1, <=1280 px => VRAM < 14 GB);
  * auto-resume from ``<out>/uni_omr_v2_latest.pt``; bounded crash-retry with resume;
  * writes ``<out>/TRAINING.pid`` (eval hook sees it) and halts on ``--stop-flag`` (iter_eval_hook STOP.flag);
  * ``--dry-run`` prints the command and exits (no GPU touch).

  python tmp-train/mvd/run_local_iter.py --recipe iter16a --stage s2_full --out-dir D:\\tmp\\iter16a_s2 \\
      --init-from D:\\tmp\\iter15_64k_ema.pt --teacher-ckpt D:\\tmp\\iter14_teacher.pt \\
      --input fullpage-manifest=D:\\tmp\\uni_fullpage_iter16.jsonl --input strip-dirs=...
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gpu_guard  # noqa: E402
import iter_recipe  # noqa: E402

REPO_ROOT = HERE.parents[1]
LATEST = "uni_omr_v2_latest.pt"


def choose_resume(out_dir: Path) -> Optional[Path]:
    p = Path(out_dir) / LATEST
    return p if p.is_file() else None


def parse_inputs(items: Sequence[str]) -> dict:
    out = {}
    for it in items:
        if "=" not in it:
            raise ValueError(f"--input expects --flag=path, got {it!r}")
        k, v = it.split("=", 1)
        out[k if k.startswith("--") else "--" + k] = v
    return out


def _detect_vram_gb() -> Optional[float]:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 1024**3
    except Exception:
        pass
    return None


def build(a: argparse.Namespace, *, vram_gb: Optional[float]) -> tuple[List[str], List[str], Optional[Path]]:
    out_dir = Path(a.out_dir)
    resume = choose_resume(out_dir) if not a.no_auto_resume else None
    cmd, warns = iter_recipe.build_train_cmd(
        recipe=iter_recipe.get_recipe(a.recipe), stage=a.stage, platform="local", python_exe=a.python,
        train_script=str(HERE / "train_uni_v2.py"), out_dir=str(out_dir), inputs=parse_inputs(a.input),
        resume=str(resume) if resume else None, init_from=a.init_from, teacher_ckpt=a.teacher_ckpt,
        overrides=a.overrides, vram_gb=vram_gb, steps=a.steps,
    )
    return cmd, warns, resume


def run(a: argparse.Namespace) -> int:
    vram = None if a.dry_run else _detect_vram_gb()
    cmd, warns, resume = build(a, vram_gb=vram)
    for w in warns:
        print(f"[run-local] WARN {w}", flush=True)
    print(f"[run-local] resume={resume}\n[run-local] CMD: {' '.join(cmd)}", flush=True)
    if a.dry_run:
        return 0
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / "TRAINING.pid"
    lock = gpu_guard.DEFAULT_LOCK_DIR / "gpu-eval.lock"
    st = gpu_guard.gpu_status(markers=[marker, lock])
    if not st.free:
        print("[run-local] REFUSING to launch: GPU busy:\n  " + "\n  ".join(st.reasons), flush=True)
        return 4
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    stop_flag = Path(a.stop_flag) if a.stop_flag else None
    rc = 1
    for attempt in range(1, a.tries + 1):
        cmd, _, resume = build(a, vram_gb=vram)  # re-evaluate resume each attempt
        log = open(out_dir / "train.log", "ab")
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
        marker.write_text(f"{proc.pid} {int(time.time())}\n", encoding="utf-8")
        try:
            while proc.poll() is None:
                if stop_flag and stop_flag.is_file():
                    print(f"[run-local] STOP flag {stop_flag} -> terminating training", flush=True)
                    proc.terminate()
                    try:
                        proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return 3
                time.sleep(5)
        finally:
            log.close()
            try:
                marker.unlink()
            except OSError:
                pass
        rc = int(proc.returncode or 0)
        print(f"[run-local] attempt {attempt}/{a.tries} rc={rc}", flush=True)
        if rc == 0:
            return 0
        time.sleep(a.cooldown)
    return rc


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recipe", default="iter16a")
    p.add_argument("--stage", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--init-from")
    p.add_argument("--teacher-ckpt")
    p.add_argument("--input", action="append", default=[], metavar="flag=path")
    p.add_argument("--set", action="append", default=[], dest="overrides", metavar="flag=value")
    p.add_argument("--steps", type=int)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--stop-flag", help="path polled for early halt (iter_eval_hook writes STOP.flag)")
    p.add_argument("--tries", type=int, default=5)
    p.add_argument("--cooldown", type=float, default=60.0)
    p.add_argument("--no-auto-resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

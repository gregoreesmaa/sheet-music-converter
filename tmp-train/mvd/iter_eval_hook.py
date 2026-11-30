#!/usr/bin/env python3
"""Generic milestone eval hook: suite31_hw eval + tripwire gates, ONLY when the GPU is free.

Sources of milestone EMA checkpoints (pick one):
  --hf-tag TAG       HF `checkpoints/TAG/milestones/step_XXXXXX_ema.pt` (downloaded to --work-dir)
  --local-dir DIR    local run dir with `uni_omr_v2_ema_step<N>.pt`

For each not-yet-evaluated milestone (ascending): wait until `gpu_guard` says the GPU is free
(training marker/process/memory), take the exclusive EvalLease, run `eval_uni_suite31.py`, then
`iter_gates.evaluate`; results land in `--results-dir/step_XXXXXX_{suite31,gates}.json`.
A STOP verdict writes `--results-dir/STOP.flag` (the launcher/operator halts the run).
It never launches or stops training itself and never runs concurrently with it.

  python iter_eval_hook.py --hf-tag iter16a_s2 --results-dir D:\\tmp\\iter16a-evals --once
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gpu_guard  # noqa: E402
import iter_gates  # noqa: E402

REPO_ROOT = HERE.parents[1]
HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
DEFAULT_MANIFEST = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"
_LOCAL_EMA_RE = re.compile(r"^uni_omr_v2_ema_step(\d+)\.pt$")


def hf_milestone_regex(tag: str) -> "re.Pattern[str]":
    return re.compile(rf"^checkpoints/{re.escape(tag)}/milestones/step_(\d+)_ema\.pt$")


def pending_milestones(
    names: Iterable[str], pattern: "re.Pattern[str]", done_steps: Iterable[int], *, min_step: int = 0
) -> List[Tuple[int, str]]:
    """Ascending ``(step, name)`` for names matching ``pattern`` whose step is not done."""
    done = {int(s) for s in done_steps}
    found = []
    for n in names:
        m = pattern.match(n)
        if m and int(m.group(1)) not in done and int(m.group(1)) >= min_step:
            found.append((int(m.group(1)), n))
    return sorted(found)


def done_steps_in(results_dir: Path) -> List[int]:
    out = []
    for p in results_dir.glob("step_*_gates.json"):
        m = re.match(r"step_(\d+)_gates\.json$", p.name)
        if m:
            out.append(int(m.group(1)))
    return out


def build_eval_cmd(
    *, python_exe: str, ckpt: Path, manifest: Path, out: Path, max_dim: int = 1536, max_len: int = 3584,
    windows: Optional[bool] = None,
) -> List[str]:
    """Same flags the proven Iter-15 watcher used; ``--no-cudnn`` on Windows (cuDNN 9.10 pitfall)."""
    windows = (os.name == "nt") if windows is None else windows
    cmd = [python_exe, "-u", str(HERE / "eval_uni_suite31.py"), "--ckpt", str(ckpt), "--manifest", str(manifest),
           "--max-dim", str(max_dim), "--max-len", str(max_len), "--use-grammar", "--use-mtp-spec", "--out", str(out)]
    if windows:
        cmd.append("--no-cudnn")
    return cmd


def _download(tag: str, name: str, work_dir: Path, token: Optional[str]) -> Path:
    from huggingface_hub import hf_hub_download

    work_dir.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(repo_id=HF_REPO_ID, repo_type="dataset", filename=name, token=token, local_dir=str(work_dir))
    return Path(p)


def process_one(step: int, ckpt: Path, a: argparse.Namespace) -> Dict[str, Any]:
    results = a.results_dir
    results.mkdir(parents=True, exist_ok=True)
    out = results / f"step_{step:06d}_suite31.json"
    cmd = build_eval_cmd(python_exe=a.python, ckpt=ckpt, manifest=a.manifest, out=out,
                         max_dim=a.max_dim, max_len=a.max_len)
    env = dict(os.environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print(f"[eval-hook] step {step}: {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env).returncode
    if rc != 0 or not out.is_file():
        raise RuntimeError(f"suite31 eval failed rc={rc} for step {step}")
    report = json.loads(out.read_text(encoding="utf-8"))
    tl = None
    if a.train_log and Path(a.train_log).is_file():
        tl = json.loads(Path(a.train_log).read_text(encoding="utf-8"))
    res = iter_gates.evaluate(step, report, tl, a.gates)
    (results / f"step_{step:06d}_gates.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(iter_gates.format_result(res), flush=True)
    if res["verdict"] == "STOP":
        (results / "STOP.flag").write_text(f"step {step}\n{iter_gates.format_result(res)}\n", encoding="utf-8")
        print(f"[eval-hook] STOP tripwire at step {step}: wrote {results / 'STOP.flag'}", flush=True)
    return res


def poll_once(a: argparse.Namespace, token: Optional[str]) -> int:
    done = done_steps_in(a.results_dir) if a.results_dir.exists() else []
    if a.local_dir:
        names = [p.name for p in Path(a.local_dir).glob("uni_omr_v2_ema_step*.pt")]
        pend = pending_milestones(names, _LOCAL_EMA_RE, done, min_step=a.min_step)
    else:
        from huggingface_hub import HfApi

        files = HfApi(token=token).list_repo_files(repo_id=HF_REPO_ID, repo_type="dataset")
        pend = pending_milestones(files, hf_milestone_regex(a.hf_tag), done, min_step=a.min_step)
    n = 0
    for step, name in pend:
        markers = [Path(m) for m in a.marker]
        if not gpu_guard.wait_until_free(markers=markers, poll_s=a.gpu_poll_seconds, timeout_s=a.gpu_wait_seconds):
            print(f"[eval-hook] GPU still busy; deferring step {step}", flush=True)
            return n
        lease = gpu_guard.EvalLease(a.lock_dir / "gpu-eval.lock")
        if not lease.acquire():
            print("[eval-hook] eval lease held elsewhere; deferring", flush=True)
            return n
        try:
            ckpt = Path(a.local_dir) / name if a.local_dir else _download(a.hf_tag, name, a.work_dir, token)
            process_one(step, ckpt, a)
            n += 1
        finally:
            lease.release()
    return n


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-tag")
    src.add_argument("--local-dir", type=Path)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=Path(r"D:\tmp\iter-milestones") if os.name == "nt" else Path("/tmp/iter-milestones"))
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--gates", default="iter16a", choices=sorted(iter_gates.GATES))
    p.add_argument("--train-log", type=Path, help="local train_log.json for loss/val tripwires")
    p.add_argument("--marker", action="append", default=[], help="TRAINING.pid marker path(s)")
    p.add_argument("--lock-dir", type=Path, default=gpu_guard.DEFAULT_LOCK_DIR)
    p.add_argument("--max-dim", type=int, default=1536)
    p.add_argument("--max-len", type=int, default=3584)
    p.add_argument("--min-step", type=int, default=0)
    p.add_argument("--poll-seconds", type=float, default=120.0)
    p.add_argument("--gpu-poll-seconds", type=float, default=60.0)
    p.add_argument("--gpu-wait-seconds", type=float, default=None, help="give up per-poll after N s (default: wait)")
    p.add_argument("--once", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = parse_args(argv)
    token = None
    if a.hf_tag:
        from hf_prune import read_token

        token = read_token()
    while True:
        try:
            poll_once(a, token)
        except Exception as exc:
            print(f"[eval-hook] error: {exc!r}", flush=True)
        if a.once:
            return 0
        time.sleep(a.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())

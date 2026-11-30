#!/usr/bin/env python3
"""GPU-free guard: evals and launches must never overlap with training (it crashed a run once).

``gpu_status()`` reports *busy* if ANY of:
  * a ``TRAINING.pid`` marker (written by ``run_local_iter.py``) points at a live process;
  * a process command line mentions ``train_uni_v2`` / ``eval_uni_suite31`` / ``eval_uni_northstar``;
  * ``nvidia-smi`` shows used memory above ``--max-used-mib`` (WDDM often hides per-process rows);
  * an ``EvalLease`` lock held by a live pid exists (blocks *training launches* during evals).

All OS access is injectable so the logic is unit-testable on CPU-only boxes.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

GPU_JOB_MARKERS = ("train_uni_v2", "eval_uni_suite31", "eval_uni_northstar", "run_local_iter")
DEFAULT_MAX_USED_MIB = 2500  # Windows desktop/DWM idles ~1.2-1.8 GiB; any PyTorch job uses >4 GiB  # idle desktop + browser stays below this on the 4080 SUPER
DEFAULT_LOCK_DIR = Path(os.environ.get("ITER_LOCK_DIR", r"D:\tmp" if os.name == "nt" else "/tmp"))

Runner = Callable[[Sequence[str]], str]


def _run_text(cmd: Sequence[str]) -> str:
    try:
        return subprocess.run(list(cmd), capture_output=True, text=True, timeout=30).stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        out = _run_text(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"])
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def gpu_used_mib(runner: Runner = _run_text) -> Optional[int]:
    out = runner(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).strip()
    vals = [int(x) for x in out.replace("\r", "").split("\n") if x.strip().isdigit()]
    return max(vals) if vals else None


def job_cmdlines(runner: Runner = _run_text, self_pid: Optional[int] = None) -> List[str]:
    """Command lines of running processes that mention a GPU job marker (excludes this process & parent venv stub)."""
    skip_pids = {os.getpid(), os.getppid()} if self_pid is None else {self_pid}
    if os.name == "nt":
        out = runner(["powershell", "-NoProfile", "-Command",
                      "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"])
    else:
        out = runner(["ps", "-eo", "pid=,args="])
    hits: List[str] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        pid_s, _, cmd = line.replace("\t", " ", 1).partition(" ")
        if pid_s.isdigit() and int(pid_s) in skip_pids:
            continue
        if any(m in cmd for m in GPU_JOB_MARKERS) and "gpu_guard" not in cmd and "iter_eval_hook" not in cmd:
            hits.append(cmd.strip()[:200])
    return hits


@dataclass
class GpuStatus:
    free: bool
    reasons: List[str] = field(default_factory=list)


def read_marker(path: Path) -> Optional[int]:
    try:
        return int(path.read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return None


def gpu_status(
    *,
    markers: Sequence[Path] = (),
    runner: Runner = _run_text,
    alive: Callable[[int], bool] = pid_alive,
    max_used_mib: int = DEFAULT_MAX_USED_MIB,
    check_processes: bool = True,
    self_pid: Optional[int] = None,
) -> GpuStatus:
    reasons: List[str] = []
    for m in markers:
        pid = read_marker(m)
        if pid is not None and alive(pid):
            reasons.append(f"marker {m} -> live pid {pid}")
    if check_processes:
        for c in job_cmdlines(runner, self_pid):
            reasons.append(f"process: {c}")
    used = gpu_used_mib(runner)
    if used is not None and used > max_used_mib:
        reasons.append(f"nvidia-smi memory.used={used} MiB > {max_used_mib}")
    return GpuStatus(free=not reasons, reasons=reasons)


class EvalLease:
    """Exclusive eval lock file (pid inside). Training launchers treat a live lease as 'GPU busy'."""

    def __init__(self, path: Path, *, alive: Callable[[int], bool] = pid_alive):
        self.path = Path(path)
        self.alive = alive

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        owner = read_marker(self.path)
        if owner is not None and owner != os.getpid() and self.alive(owner):
            return False
        tmp = self.path.with_suffix(self.path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(f"{os.getpid()} {int(time.time())}\n", encoding="utf-8")
        os.replace(tmp, self.path)
        return read_marker(self.path) == os.getpid()

    def release(self) -> None:
        if read_marker(self.path) == os.getpid():
            try:
                self.path.unlink()
            except OSError:
                pass

    def __enter__(self) -> "EvalLease":
        if not self.acquire():
            raise RuntimeError(f"GPU eval lease {self.path} is held by a live process")
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


def wait_until_free(
    *,
    markers: Sequence[Path] = (),
    poll_s: float = 60.0,
    timeout_s: Optional[float] = None,
    status_fn: Optional[Callable[[], GpuStatus]] = None,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
    consecutive_free: int = 2,
) -> bool:
    """Block until the GPU is free for ``consecutive_free`` polls in a row (debounces job hand-offs)."""
    fn = status_fn or (lambda: gpu_status(markers=markers))
    need = 1 if (timeout_s is not None and timeout_s <= 0) else max(1, int(consecutive_free))
    t0 = now()
    streak = 0
    while True:
        st = fn()
        streak = streak + 1 if st.free else 0
        if streak >= need:
            return True
        if timeout_s is not None and now() - t0 >= timeout_s:
            return False
        sleep(poll_s)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Print GPU busy/free; exit 0=free, 1=busy.")
    ap.add_argument("--marker", action="append", default=[], type=Path)
    ap.add_argument("--max-used-mib", type=int, default=DEFAULT_MAX_USED_MIB)
    a = ap.parse_args(argv)
    st = gpu_status(markers=a.marker, max_used_mib=a.max_used_mib)
    print(json.dumps({"free": st.free, "reasons": st.reasons}))
    return 0 if st.free else 1


if __name__ == "__main__":
    raise SystemExit(main())

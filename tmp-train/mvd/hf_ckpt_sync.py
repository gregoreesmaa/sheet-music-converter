#!/usr/bin/env python3
"""HF checkpoint sync primitives shared by the Colab remote runner (pure planners + a syncer thread).

Layout per run tag (``<repo>``: private dataset hub):
  checkpoints/<tag>/latest/{uni_omr_v2_latest.pt, uni_omr_v2_ema_latest.pt, train_log.json, run_state.json, perf_gate_overrides.json}
  checkpoints/<tag>/milestones/step_XXXXXX_ema.pt        (permanent, never overwritten)

Resume policy: HF ``latest/`` restore ONLY (no large ``colab upload``); if ``latest/`` is empty and an
``init`` HF path is configured, the run is warm-started from it via ``--init-from``.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

ROLLING_FILENAMES: Tuple[str, ...] = (
    "uni_omr_v2_latest.pt",
    "uni_omr_v2_ema_latest.pt",
    "train_log.json",
    "run_state.json",
    "perf_gate_overrides.json",
)
_EMA_STEP_RE = re.compile(r"^uni_omr_v2_ema_step(\d+)\.pt$")


def latest_prefix(tag: str) -> str:
    return f"checkpoints/{tag}/latest"


def milestones_prefix(tag: str) -> str:
    return f"checkpoints/{tag}/milestones"


def milestone_repo_path(tag: str, step: int) -> str:
    return f"{milestones_prefix(tag)}/step_{int(step):06d}_ema.pt"


def plan_restore(remote_files: Iterable[str], tag: str) -> Dict[str, Any]:
    """From the repo file list: which rolling files to restore, and which milestones already exist."""
    files = set(remote_files)
    pre = latest_prefix(tag) + "/"
    restore = [f"{pre}{n}" for n in ROLLING_FILENAMES if f"{pre}{n}" in files]
    ms_re = re.compile(rf"^{re.escape(milestones_prefix(tag))}/step_(\d+)_ema\.pt$")
    done = sorted(int(m.group(1)) for f in files if (m := ms_re.match(f)))
    has_ckpt = f"{pre}uni_omr_v2_latest.pt" in files
    has_ema_ckpt = f"{pre}uni_omr_v2_ema_latest.pt" in files
    return {
        "restore": restore,
        "uploaded_milestones": done,
        "has_ckpt": has_ckpt,
        "has_ema_ckpt": has_ema_ckpt,
    }


def scan_new_milestones(local_names: Iterable[str], uploaded: Set[int]) -> List[Tuple[int, str]]:
    by_step: Dict[int, str] = {}
    for n in sorted(local_names):
        m = _EMA_STEP_RE.match(n)
        if m:
            step = int(m.group(1))
            if step not in uploaded and step not in by_step:
                by_step[step] = n
    return sorted(by_step.items())


def _stage_rolling_file(src: Path, dst: Path) -> Path:
    """Snapshot a rolling file into a staging dir so live overwrites never cause SHA mismatch."""
    if src.suffix.lower() != ".pt":
        shutil.copy2(src, dst)
        return dst
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst


class Syncer(threading.Thread):
    """Daemon thread: push rolling latest files + new EMA milestones to HF every ``interval`` s."""

    def __init__(self, *, out_dir: Path, tag: str, repo_id: str, token: str, uploaded: Set[int],
                 interval: float = 300.0, upload_fn: Optional[Callable[[Path, str], None]] = None,
                 log: Callable[[str], None] = print):
        super().__init__(daemon=True)
        self.out_dir, self.tag, self.repo_id, self.token = Path(out_dir), tag, repo_id, token
        self.uploaded = set(uploaded)
        self.interval = interval
        self._upload_fn = upload_fn
        self._api: Optional[Any] = None
        self._halt = threading.Event()
        self._lock = threading.Lock()
        self._sig: Dict[str, Tuple[int, int, int]] = {}
        self.log = log

    def _get_api(self) -> Any:
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi(token=self.token)
        return self._api

    def sync_once(self, *, final: bool = False) -> int:
        with self._lock:
            pending_milestones: List[Tuple[int, Path, str]] = []
            for step, name in scan_new_milestones([p.name for p in self.out_dir.glob("*.pt")], self.uploaded):
                p = self.out_dir / name
                pending_milestones.append((step, p, milestone_repo_path(self.tag, step)))

            pre = latest_prefix(self.tag)
            pending_rolling: List[Tuple[str, Tuple[int, int, int], Path, str]] = []
            now = time.time()
            for fname in ROLLING_FILENAMES:
                p = self.out_dir / fname
                if not p.is_file():
                    continue
                st = p.stat()
                sig = (st.st_size, st.st_mtime_ns, st.st_ino)
                if self._sig.get(fname) == sig:
                    continue
                if not final and now - st.st_mtime < 5:  # still being written (trainer writes tmp+rename, belt & braces)
                    continue
                pending_rolling.append((fname, sig, p, f"{pre}/{fname}"))

            if not pending_milestones and not pending_rolling:
                return 0

            with tempfile.TemporaryDirectory(prefix=".hf_sync_stage_", dir=str(self.out_dir)) as stage_dir:
                stage_root = Path(stage_dir)
                staged_milestones: List[Tuple[int, Path, str]] = []
                for step, p, repo_path in pending_milestones:
                    try:
                        staged_p = _stage_rolling_file(p, stage_root / p.name)
                    except FileNotFoundError:
                        continue
                    staged_milestones.append((step, staged_p, repo_path))

                staged_rolling: List[Tuple[str, Tuple[int, int, int], Path, str]] = []
                for fname, sig, p, repo_path in pending_rolling:
                    try:
                        staged_p = _stage_rolling_file(p, stage_root / fname)
                    except FileNotFoundError:
                        continue
                    staged_rolling.append((fname, sig, staged_p, repo_path))

                if not staged_milestones and not staged_rolling:
                    return 0

                if self._upload_fn is not None:
                    n = 0
                    for step, staged_p, repo_path in staged_milestones:
                        self._upload_fn(staged_p, repo_path)
                        self.uploaded.add(step)
                        n += 1
                        self.log(f"[sync] milestone {step} uploaded")
                    for fname, sig, staged_p, repo_path in staged_rolling:
                        self._upload_fn(staged_p, repo_path)
                        self._sig[fname] = sig
                        n += 1
                    return n

                from huggingface_hub import CommitOperationAdd

                ops = [
                    CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(staged_p))
                    for _, staged_p, repo_path in staged_milestones
                ] + [
                    CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(staged_p))
                    for _, _, staged_p, repo_path in staged_rolling
                ]
                parts = []
                if staged_milestones:
                    parts.append("milestones=" + ",".join(str(step) for step, _, _ in staged_milestones))
                if staged_rolling:
                    parts.append("rolling=" + ",".join(fname for fname, _, _, _ in staged_rolling))
                self._get_api().create_commit(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    operations=ops,
                    commit_message=f"sync {self.tag}: {'; '.join(parts)}",
                )
                for step, _, _ in staged_milestones:
                    self.uploaded.add(step)
                    self.log(f"[sync] milestone {step} uploaded")
                for fname, sig, _, _ in staged_rolling:
                    self._sig[fname] = sig
                return len(ops)

    def run(self) -> None:
        while not self._halt.wait(self.interval):
            try:
                self.sync_once()
            except Exception as exc:  # never kill training over a network blip
                self.log(f"[sync] error {exc!r}")

    def stop(self, final: bool = True) -> None:
        self._halt.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=120.0)
        if final:
            try:
                self.sync_once(final=True)
            except Exception as exc:
                self.log(f"[sync] final error {exc!r}")

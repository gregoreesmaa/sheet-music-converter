#!/usr/bin/env python3
"""HF checkpoint sync primitives shared by the Colab remote runner (pure planners + a syncer thread).

Layout per run tag (``<repo>``: private dataset hub):
  checkpoints/<tag>/latest/{uni_omr_v2_latest.pt, uni_omr_v2_ema_latest.pt, train_log.json, run_state.json}
  checkpoints/<tag>/milestones/step_XXXXXX_ema.pt        (permanent, never overwritten)

Resume policy: HF ``latest/`` restore ONLY (no large ``colab upload``); if ``latest/`` is empty and an
``init`` HF path is configured, the run is warm-started from it via ``--init-from``.
"""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROLLING_FILENAMES: Tuple[str, ...] = (
    "uni_omr_v2_latest.pt",
    "uni_omr_v2_ema_latest.pt",
    "train_log.json",
    "run_state.json",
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
    has_ckpt = f"{pre}uni_omr_v2_latest.pt" in files or f"{pre}uni_omr_v2_ema_latest.pt" in files
    return {"restore": restore, "uploaded_milestones": done, "has_ckpt": has_ckpt}


def scan_new_milestones(local_names: Iterable[str], uploaded: Set[int]) -> List[Tuple[int, str]]:
    out = []
    for n in local_names:
        m = _EMA_STEP_RE.match(n)
        if m and int(m.group(1)) not in uploaded:
            out.append((int(m.group(1)), n))
    return sorted(out)


class Syncer(threading.Thread):
    """Daemon thread: push rolling latest files + new EMA milestones to HF every ``interval`` s."""

    def __init__(self, *, out_dir: Path, tag: str, repo_id: str, token: str, uploaded: Set[int],
                 interval: float = 300.0, upload_fn: Optional[Callable[[Path, str], None]] = None,
                 log: Callable[[str], None] = print):
        super().__init__(daemon=True)
        self.out_dir, self.tag, self.repo_id, self.token = Path(out_dir), tag, repo_id, token
        self.uploaded = set(uploaded)
        self.interval = interval
        self._upload = upload_fn or self._hf_upload
        self._halt = threading.Event()
        self._sig: Dict[str, Tuple[int, int]] = {}
        self.log = log

    def _hf_upload(self, path: Path, repo_path: str) -> None:
        from huggingface_hub import HfApi

        HfApi(token=self.token).upload_file(path_or_fileobj=str(path), path_in_repo=repo_path,
                                            repo_id=self.repo_id, repo_type="dataset")

    def sync_once(self) -> int:
        n = 0
        for step, name in scan_new_milestones([p.name for p in self.out_dir.glob("*.pt")], self.uploaded):
            p = self.out_dir / name
            self._upload(p, milestone_repo_path(self.tag, step))
            self.uploaded.add(step)
            n += 1
            self.log(f"[sync] milestone {step} uploaded")
        pre = latest_prefix(self.tag)
        for fname in ROLLING_FILENAMES:
            p = self.out_dir / fname
            if not p.is_file():
                continue
            st = p.stat()
            sig = (st.st_size, int(st.st_mtime))
            if self._sig.get(fname) == sig:
                continue
            if time.time() - st.st_mtime < 5:  # still being written (trainer writes tmp+rename, belt & braces)
                continue
            self._upload(p, f"{pre}/{fname}")
            self._sig[fname] = sig
            n += 1
        return n

    def run(self) -> None:
        while not self._halt.wait(self.interval):
            try:
                self.sync_once()
            except Exception as exc:  # never kill training over a network blip
                self.log(f"[sync] error {exc!r}")

    def stop(self, final: bool = True) -> None:
        self._halt.set()
        if final:
            try:
                self.sync_once()
            except Exception as exc:
                self.log(f"[sync] final error {exc!r}")

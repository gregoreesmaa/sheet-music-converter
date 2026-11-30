#!/usr/bin/env python3
"""Generic HF dataset-repo LFS pruner: drops *orphaned* LFS versions (overwritten rolling ckpts).

Rolling `latest/*.pt` uploads create a new LFS object each time; old versions stay billed against
the private-repo quota until permanently deleted.  Replaces ``D:\\tmp\\hf_prune_loop.py`` (iter15-bound).

Safety: dry-run unless ``--apply``; never deletes an LFS object referenced by the current HEAD tree;
refuses to act if HEAD lists zero LFS files (would orphan everything) or if the orphan share of
total bytes exceeds ``--max-orphan-frac`` without ``--force``.

  python hf_prune.py --repo gregoreesmaa/sheet-music-converter-omr --apply --loop 600
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

DEFAULT_REPO = "gregoreesmaa/sheet-music-converter-omr"


@dataclass
class PrunePlan:
    orphans: List[Any]
    orphan_bytes: int
    live_bytes: int
    refuse_reason: Optional[str] = None


def plan_prune(
    lfs_files: Sequence[Any],
    current_oids: Set[str],
    *,
    max_orphan_frac: float = 0.98,
    force: bool = False,
) -> PrunePlan:
    """Pure planner. ``lfs_files`` items need ``.file_oid`` and ``.size`` (HF ``LFSFileInfo``)."""
    orphans = [x for x in lfs_files if x.file_oid not in current_oids]
    orphan_bytes = sum(int(x.size) for x in orphans)
    live_bytes = sum(int(x.size) for x in lfs_files if x.file_oid in current_oids)
    reason: Optional[str] = None
    if orphans and not current_oids:
        reason = "HEAD lists zero LFS files; refusing to orphan everything"
    elif orphans and not force:
        total = orphan_bytes + live_bytes
        if total > 0 and orphan_bytes / total > max_orphan_frac and live_bytes < 1:
            reason = "orphans are ~100% of bytes and no live bytes; refusing (use --force)"
    return PrunePlan(orphans, orphan_bytes, live_bytes, reason)


def prune_once(api: Any, repo: str, *, apply: bool, max_orphan_frac: float = 0.98, force: bool = False) -> Dict[str, Any]:
    info = api.dataset_info(repo, files_metadata=True)
    current = {s.lfs.sha256 for s in info.siblings if getattr(s, "lfs", None)}
    lfs = list(api.list_lfs_files(repo, repo_type="dataset"))
    plan = plan_prune(lfs, current, max_orphan_frac=max_orphan_frac, force=force)
    deleted = 0
    if plan.refuse_reason is None and plan.orphans and apply:
        api.permanently_delete_lfs_files(repo, plan.orphans, repo_type="dataset")
        deleted = len(plan.orphans)
    return {
        "orphans": len(plan.orphans),
        "orphan_gb": round(plan.orphan_bytes / 1e9, 3),
        "live_gb": round(plan.live_bytes / 1e9, 3),
        "deleted": deleted,
        "refused": plan.refuse_reason,
        "applied": bool(apply),
    }


def read_token() -> Optional[str]:
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.is_file():
        v = p.read_text(encoding="utf-8").strip()
        if v:
            return v
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--apply", action="store_true", help="actually delete (default: dry-run)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--loop", type=float, default=0.0, help="seconds between passes (0 = once)")
    a = ap.parse_args(argv)
    from huggingface_hub import HfApi

    api = HfApi(token=read_token())
    while True:
        try:
            r = prune_once(api, a.repo, apply=a.apply, force=a.force)
            print(time.strftime("%H:%M:%S"), r, flush=True)
        except Exception as exc:  # network blips must not kill a long-lived loop
            print("prune error", repr(exc)[:200], flush=True)
            if not a.loop:
                return 1
        if not a.loop:
            return 0
        time.sleep(a.loop)


if __name__ == "__main__":
    raise SystemExit(main())

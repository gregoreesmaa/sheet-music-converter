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
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

DEFAULT_REPO = "gregoreesmaa/sheet-music-converter-omr"
DEFAULT_MAX_ORPHAN_FRAC = 0.50
DEFAULT_MIN_AGE_SECONDS = 3600.0


def _pin_d_drive_env() -> None:
    """Ensure Windows temp and Hugging Face caches never write to C:."""
    if os.name != "nt" or not Path("D:/").exists():
        return
    defaults = {
        "TEMP": r"D:\tmp\rerender_full\tmp",
        "TMP": r"D:\tmp\rerender_full\tmp",
        "TMPDIR": r"D:\tmp\rerender_full\tmp",
        "HF_HOME": r"D:\tmp\rerender_full\cache\hf_home",
        "HF_HUB_CACHE": r"D:\tmp\rerender_full\cache\hf_home\hub",
        "HF_XET_CACHE": r"D:\tmp\rerender_full\cache\hf_home\xet",
    }
    for key, val in defaults.items():
        cur = os.environ.get(key, "").strip()
        if not cur or cur.upper().startswith("C:"):
            os.environ[key] = val
    for p in (defaults["TEMP"], defaults["HF_HOME"], defaults["HF_HUB_CACHE"], defaults["HF_XET_CACHE"]):
        try:
            Path(p).mkdir(parents=True, exist_ok=True)
        except OSError:
            pass


@dataclass
class PrunePlan:
    orphans: List[Any]
    orphan_bytes: int
    live_bytes: int
    refuse_reason: Optional[str] = None
    skipped_recent: int = 0
    skipped_prefix: int = 0


def _pushed_at_ts(item: Any) -> Optional[float]:
    """Extract a UTC POSIX timestamp from an LFS item's ``pushed_at`` attribute, if present."""
    val = getattr(item, "pushed_at", None)
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc).timestamp()
        return val.timestamp()
    if isinstance(val, str):
        s = val.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def plan_prune(
    lfs_files: Sequence[Any],
    current_oids: Set[str],
    *,
    max_orphan_frac: float = DEFAULT_MAX_ORPHAN_FRAC,
    force: bool = False,
    min_age_seconds: float = DEFAULT_MIN_AGE_SECONDS,
    prefix: Optional[str] = None,
    now: Optional[float] = None,
) -> PrunePlan:
    """Pure planner. ``lfs_files`` items need ``.file_oid`` and ``.size`` (HF ``LFSFileInfo``)."""
    now_ts = time.time() if now is None else float(now)
    orphans: List[Any] = []
    skipped_recent = 0
    skipped_prefix = 0
    live_bytes = 0

    for x in lfs_files:
        if x.file_oid in current_oids:
            live_bytes += int(x.size)
            continue
        if prefix:
            fname = getattr(x, "filename", None) or getattr(x, "path", None) or ""
            if not str(fname).startswith(prefix):
                skipped_prefix += 1
                continue
        if min_age_seconds > 0:
            pushed_ts = _pushed_at_ts(x)
            if pushed_ts is not None and (now_ts - pushed_ts) < min_age_seconds:
                skipped_recent += 1
                continue
        orphans.append(x)

    orphan_bytes = sum(int(x.size) for x in orphans)
    reason: Optional[str] = None
    if orphans and not current_oids:
        reason = "HEAD lists zero LFS files; refusing to orphan everything"
    elif orphans and not force:
        total = orphan_bytes + live_bytes
        if total > 0 and orphan_bytes / total > max_orphan_frac:
            reason = (
                f"orphan share {orphan_bytes / total:.4f} exceeds max_orphan_frac={max_orphan_frac}; "
                "refusing (use --force)"
            )
    return PrunePlan(orphans, orphan_bytes, live_bytes, reason, skipped_recent=skipped_recent, skipped_prefix=skipped_prefix)


def _current_head_oids(api: Any, repo: str) -> Set[str]:
    """Union live LFS OIDs across all branches and tags so non-main refs are never orphaned."""
    revs: List[str] = []
    if hasattr(api, "list_repo_refs"):
        try:
            refs = api.list_repo_refs(repo, repo_type="dataset", include_pull_requests=True)
        except TypeError:
            refs = api.list_repo_refs(repo, repo_type="dataset")
        for group in (
            getattr(refs, "branches", None) or (),
            getattr(refs, "tags", None) or (),
            getattr(refs, "converts", None) or (),
            getattr(refs, "pull_requests", None) or (),
        ):
            for ref_info in group:
                rev = getattr(ref_info, "ref", None) or getattr(ref_info, "name", None)
                if rev and rev not in revs:
                    revs.append(rev)
    if not revs:
        info = api.dataset_info(repo, files_metadata=True)
        return {s.lfs.sha256 for s in (getattr(info, "siblings", None) or ()) if getattr(s, "lfs", None)}
    oids: Set[str] = set()
    for rev in revs:
        info = api.dataset_info(repo, revision=rev, files_metadata=True)
        oids.update(s.lfs.sha256 for s in (getattr(info, "siblings", None) or ()) if getattr(s, "lfs", None))
    return oids


def prune_once(
    api: Any,
    repo: str,
    *,
    apply: bool,
    max_orphan_frac: float = DEFAULT_MAX_ORPHAN_FRAC,
    force: bool = False,
    min_age_seconds: float = DEFAULT_MIN_AGE_SECONDS,
    prefix: Optional[str] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    # List LFS objects BEFORE fetching HEAD metadata so any upload committed
    # between the two calls is guaranteed to appear in `current` (never deleted).
    lfs = list(api.list_lfs_files(repo, repo_type="dataset"))
    current = _current_head_oids(api, repo)
    plan = plan_prune(
        lfs,
        current,
        max_orphan_frac=max_orphan_frac,
        force=force,
        min_age_seconds=min_age_seconds,
        prefix=prefix,
        now=now,
    )
    deleted = 0
    if plan.refuse_reason is None and plan.orphans and apply:
        # Second HEAD verification immediately before deletion so concurrent uploads
        # that landed after the first snapshot can never be permanently deleted.
        current_verify = _current_head_oids(api, repo)
        if not current_verify:
            return {
                "orphans": len(plan.orphans),
                "orphan_gb": round(plan.orphan_bytes / 1e9, 3),
                "live_gb": round(plan.live_bytes / 1e9, 3),
                "deleted": 0,
                "skipped_recent": plan.skipped_recent,
                "skipped_prefix": plan.skipped_prefix,
                "refused": "second HEAD verification listed zero LFS files; aborting prune",
                "applied": bool(apply),
            }
        safe_current = current | current_verify
        plan = plan_prune(
            lfs,
            safe_current,
            max_orphan_frac=max_orphan_frac,
            force=force,
            min_age_seconds=min_age_seconds,
            prefix=prefix,
            now=now,
        )
        if plan.refuse_reason is None and plan.orphans:
            api.permanently_delete_lfs_files(repo, plan.orphans, repo_type="dataset")
            deleted = len(plan.orphans)
    return {
        "orphans": len(plan.orphans),
        "orphan_gb": round(plan.orphan_bytes / 1e9, 3),
        "live_gb": round(plan.live_bytes / 1e9, 3),
        "deleted": deleted,
        "skipped_recent": plan.skipped_recent,
        "skipped_prefix": plan.skipped_prefix,
        "refused": plan.refuse_reason,
        "applied": bool(apply),
    }


def read_token() -> Optional[str]:
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    token_paths: List[Path] = []
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        token_paths.append(Path(hf_home) / "token")
    token_paths.append(Path.home() / ".cache" / "huggingface" / "token")
    for p in token_paths:
        if p.is_file():
            v = p.read_text(encoding="utf-8").strip()
            if v:
                return v
    try:
        from huggingface_hub import get_token

        v = get_token()
        if v and v.strip():
            return v.strip()
    except Exception:
        pass
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    _pin_d_drive_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--apply", action="store_true", help="actually delete (default: dry-run)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--loop", type=float, default=0.0, help="seconds between passes (0 = once)")
    ap.add_argument(
        "--max-orphan-frac",
        type=float,
        default=DEFAULT_MAX_ORPHAN_FRAC,
        help=f"refuse if orphan byte share exceeds this fraction without --force (default: {DEFAULT_MAX_ORPHAN_FRAC})",
    )
    ap.add_argument(
        "--min-age-seconds",
        type=float,
        default=DEFAULT_MIN_AGE_SECONDS,
        help=f"skip LFS objects pushed within this many seconds (default: {int(DEFAULT_MIN_AGE_SECONDS)})",
    )
    ap.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="optional filename prefix allowlist; only prune orphans under this prefix",
    )
    a = ap.parse_args(argv)
    from huggingface_hub import HfApi

    api = HfApi(token=read_token())
    while True:
        try:
            r = prune_once(
                api,
                a.repo,
                apply=a.apply,
                max_orphan_frac=a.max_orphan_frac,
                force=a.force,
                min_age_seconds=a.min_age_seconds,
                prefix=a.prefix,
            )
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

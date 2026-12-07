from __future__ import annotations

import importlib
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hf_prune  # noqa: E402


class _LfsItem(SimpleNamespace):
    pass


def test_min_age_seconds_skips_recent_uploads() -> None:
    now_dt = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    now_ts = now_dt.timestamp()
    lfs = [
        _LfsItem(file_oid="live", size=100, pushed_at=now_dt - timedelta(days=2), filename="checkpoints/a/latest/x.pt"),
        _LfsItem(file_oid="recent_dt", size=10, pushed_at=now_dt - timedelta(minutes=10), filename="checkpoints/a/latest/y.pt"),
        _LfsItem(file_oid="recent_iso", size=10, pushed_at=(now_dt - timedelta(minutes=5)).isoformat(), filename="checkpoints/a/latest/z.pt"),
        _LfsItem(file_oid="old_dt", size=20, pushed_at=now_dt - timedelta(hours=2), filename="checkpoints/a/latest/old.pt"),
        _LfsItem(file_oid="old_naive", size=15, pushed_at=(now_dt - timedelta(hours=3)).replace(tzinfo=None), filename="checkpoints/a/latest/old2.pt"),
    ]
    plan = hf_prune.plan_prune(lfs, {"live"}, now=now_ts)
    assert [x.file_oid for x in plan.orphans] == ["old_dt", "old_naive"]
    assert plan.skipped_recent == 2
    assert plan.refuse_reason is None

    # Disabling grace period includes the recent orphans too.
    plan_no_grace = hf_prune.plan_prune(lfs, {"live"}, min_age_seconds=0, now=now_ts)
    assert [x.file_oid for x in plan_no_grace.orphans] == ["recent_dt", "recent_iso", "old_dt", "old_naive"]
    assert plan_no_grace.skipped_recent == 0


def test_prefix_allowlist_filter() -> None:
    now_dt = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    old = now_dt - timedelta(hours=4)
    lfs = [
        _LfsItem(file_oid="live", size=100, pushed_at=old, filename="checkpoints/iter26/latest/a.pt"),
        _LfsItem(file_oid="match", size=10, pushed_at=old, filename="checkpoints/iter26/latest/old.pt"),
        _LfsItem(file_oid="other", size=10, pushed_at=old, filename="datasets/shard_001.tar"),
    ]
    plan = hf_prune.plan_prune(lfs, {"live"}, prefix="checkpoints/iter26/", now=now_dt.timestamp())
    assert [x.file_oid for x in plan.orphans] == ["match"]
    assert plan.skipped_prefix == 1
    assert plan.refuse_reason is None


def test_union_live_oids_across_branches_and_tags() -> None:
    now_dt = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    old = now_dt - timedelta(hours=5)
    deleted_batches = []
    queried_revs = []

    class FakeApi:
        def list_repo_refs(self, repo, repo_type):
            assert repo_type == "dataset"
            return SimpleNamespace(
                branches=[
                    SimpleNamespace(name="main", ref="refs/heads/main"),
                    SimpleNamespace(name="exp-branch", ref="refs/heads/exp-branch"),
                ],
                tags=[SimpleNamespace(name="v1.0", ref="refs/tags/v1.0")],
                converts=[],
                pull_requests=None,
            )

        def dataset_info(self, repo, *, revision=None, files_metadata=False):
            queried_revs.append(revision)
            by_rev = {
                "refs/heads/main": ["oid_main"],
                "refs/heads/exp-branch": ["oid_branch"],
                "refs/tags/v1.0": ["oid_tag"],
            }
            return SimpleNamespace(
                siblings=[SimpleNamespace(lfs=SimpleNamespace(sha256=o)) for o in by_rev[revision]]
            )

        def list_lfs_files(self, repo, repo_type):
            return [
                _LfsItem(file_oid="oid_main", size=100, pushed_at=old, filename="checkpoints/a.pt"),
                _LfsItem(file_oid="oid_branch", size=100, pushed_at=old, filename="checkpoints/b.pt"),
                _LfsItem(file_oid="oid_tag", size=100, pushed_at=old, filename="checkpoints/c.pt"),
                _LfsItem(file_oid="oid_orphan", size=20, pushed_at=old, filename="checkpoints/old.pt"),
            ]

        def permanently_delete_lfs_files(self, repo, files, repo_type):
            deleted_batches.append([f.file_oid for f in files])

    res = hf_prune.prune_once(FakeApi(), "org/ds", apply=True, now=now_dt.timestamp())
    assert res["deleted"] == 1
    assert res["refused"] is None
    assert deleted_batches == [["oid_orphan"]]
    assert "refs/heads/exp-branch" in queried_revs
    assert "refs/tags/v1.0" in queried_revs


def test_max_orphan_frac_default_0_50_and_cli_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    now_dt = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
    old = now_dt - timedelta(hours=3)
    lfs = [
        _LfsItem(file_oid="live", size=40, pushed_at=old, filename="checkpoints/live.pt"),
        _LfsItem(file_oid="orphan", size=60, pushed_at=old, filename="checkpoints/old.pt"),
    ]
    # 60% > default 0.50 -> refused without --force
    p_refused = hf_prune.plan_prune(lfs, {"live"}, now=now_dt.timestamp())
    assert p_refused.refuse_reason is not None and "0.5" in p_refused.refuse_reason

    # Allowed when max_orphan_frac raised or --force passed
    p_ok = hf_prune.plan_prune(lfs, {"live"}, max_orphan_frac=0.75, now=now_dt.timestamp())
    assert p_ok.refuse_reason is None

    captured = {}

    def fake_prune_once(api, repo, **kwargs):
        captured["repo"] = repo
        captured.update(kwargs)
        return {"orphans": 0, "orphan_gb": 0.0, "live_gb": 0.0, "deleted": 0, "refused": None, "applied": kwargs["apply"]}

    monkeypatch.setattr(hf_prune, "_pin_d_drive_env", lambda: captured.setdefault("pinned", True))
    monkeypatch.setattr(hf_prune, "prune_once", fake_prune_once)
    monkeypatch.setattr(hf_prune, "read_token", lambda: "tok")
    with patch("huggingface_hub.HfApi", return_value=object()):
        rc = hf_prune.main(
            [
                "--repo",
                "org/repo",
                "--apply",
                "--max-orphan-frac",
                "0.75",
                "--min-age-seconds",
                "120",
                "--prefix",
                "checkpoints/iter26/",
            ]
        )
    assert rc == 0
    assert captured["pinned"] is True
    assert captured["repo"] == "org/repo"
    assert captured["apply"] is True
    assert captured["max_orphan_frac"] == 0.75
    assert captured["min_age_seconds"] == 120.0
    assert captured["prefix"] == "checkpoints/iter26/"


def test_import_does_not_mutate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HOME", r"C:\should_not_be_overwritten_on_import")
    importlib.reload(hf_prune)
    assert os.environ["HF_HOME"] == r"C:\should_not_be_overwritten_on_import"


def test_read_token_hf_home_and_get_token_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "empty_home"))

    # 1. Reads HF_HOME/token when present
    hf_home = tmp_path / "custom_hf_home"
    hf_home.mkdir()
    (hf_home / "token").write_text("hf_from_hf_home\n", encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(hf_home))
    assert hf_prune.read_token() == "hf_from_hf_home"

    # 2. Falls back to huggingface_hub.get_token() when no token files exist
    (hf_home / "token").unlink()
    with patch("huggingface_hub.get_token", return_value="hf_from_get_token"):
        assert hf_prune.read_token() == "hf_from_get_token"


def test_zero_head_refusal_never_deletes() -> None:
    calls = []

    class EmptyHeadApi:
        def dataset_info(self, repo, files_metadata=False):
            return SimpleNamespace(siblings=[])

        def list_lfs_files(self, repo, repo_type):
            return [_LfsItem(file_oid="orphan", size=10, filename="checkpoints/x.pt")]

        def permanently_delete_lfs_files(self, repo, files, repo_type):
            calls.append(files)

    res = hf_prune.prune_once(EmptyHeadApi(), "org/ds", apply=True)
    assert res["deleted"] == 0
    assert res["refused"] is not None
    assert not calls


def test_r2_include_pull_requests_and_none_siblings() -> None:
    seen_kwargs = []

    class PrApi:
        def list_repo_refs(self, repo, repo_type="dataset", include_pull_requests=False):
            seen_kwargs.append(include_pull_requests)
            return SimpleNamespace(
                branches=[SimpleNamespace(ref="refs/heads/main")],
                tags=[],
                converts=[],
                pull_requests=[SimpleNamespace(ref="refs/pr/1")],
            )

        def dataset_info(self, repo, revision=None, files_metadata=False):
            if revision == "refs/pr/1":
                return SimpleNamespace(siblings=None)
            return SimpleNamespace(siblings=[SimpleNamespace(lfs=SimpleNamespace(sha256="live_oid"))])

    oids = hf_prune._current_head_oids(PrApi(), "org/ds")
    assert seen_kwargs == [True]
    assert oids == {"live_oid"}

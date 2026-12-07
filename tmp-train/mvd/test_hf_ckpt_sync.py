from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import hf_ckpt_sync as hs  # noqa: E402


def test_scan_new_milestones_deduplicates_by_step() -> None:
    names = [
        "uni_omr_v2_ema_step4000.pt",
        "uni_omr_v2_ema_step004000.pt",
        "uni_omr_v2_ema_step8000.pt",
        "uni_omr_v2_ema_step008000.pt",
        "uni_omr_v2_ema_step2000.pt",
    ]
    res = hs.scan_new_milestones(names, uploaded={2000})
    assert [step for step, _ in res] == [4000, 8000]
    assert len(res) == 2
    # Deterministic regardless of input ordering
    assert res == hs.scan_new_milestones(reversed(names), uploaded={2000})


def test_sync_once_create_commit_deduplicates_milestones(tmp_path: Path) -> None:
    for fname in ("uni_omr_v2_ema_step4000.pt", "uni_omr_v2_ema_step004000.pt"):
        (tmp_path / fname).write_bytes(b"ckpt4000")

    committed_ops = []

    class FakeApi:
        def create_commit(self, *, repo_id, repo_type, operations, commit_message):
            committed_ops.extend(operations)

    syncer = hs.Syncer(
        out_dir=tmp_path,
        tag="iter26",
        repo_id="org/repo",
        token="tok",
        uploaded=set(),
        log=lambda _m: None,
    )
    syncer._api = FakeApi()

    n = syncer.sync_once(final=True)
    assert n == 1
    repo_paths = [op.path_in_repo for op in committed_ops]
    assert repo_paths == ["checkpoints/iter26/milestones/step_004000_ema.pt"]
    assert 4000 in syncer.uploaded


def test_sync_once_stages_rolling_files_against_live_overwrite(tmp_path: Path) -> None:
    ckpt = tmp_path / "uni_omr_v2_latest.pt"
    log_file = tmp_path / "train_log.json"
    ckpt.write_bytes(b"original-ckpt-bytes-v1")
    log_file.write_bytes(b'{"step": 100}\n')
    old_t = time.time() - 60
    os.utime(ckpt, (old_t, old_t))
    os.utime(log_file, (old_t, old_t))

    observed = {}

    class FakeApi:
        def create_commit(self, *, repo_id, repo_type, operations, commit_message):
            # Simulate live trainer overwriting both files while create_commit is running!
            tmp_ckpt = tmp_path / "uni_omr_v2_latest.pt.tmp"
            tmp_ckpt.write_bytes(b"NEW-OVERWRITTEN-CKPT-V2-DIFFERENT-SHA")
            os.replace(tmp_ckpt, ckpt)
            log_file.write_text('{"step": 200, "overwritten": true}\n', encoding="utf-8")

            for op in operations:
                p = Path(op.path_or_fileobj)
                observed[op.path_in_repo] = (p, p.read_bytes())

    syncer = hs.Syncer(
        out_dir=tmp_path,
        tag="iter26",
        repo_id="org/repo",
        token="tok",
        uploaded=set(),
        log=lambda _m: None,
    )
    syncer._api = FakeApi()

    n = syncer.sync_once(final=False)
    assert n == 2
    ckpt_staged_path, ckpt_bytes = observed["checkpoints/iter26/latest/uni_omr_v2_latest.pt"]
    log_staged_path, log_bytes = observed["checkpoints/iter26/latest/train_log.json"]

    # Staged files were in a temp staging dir, NOT the live paths
    assert ckpt_staged_path != ckpt
    assert log_staged_path != log_file
    assert ckpt_staged_path.parent.name.startswith(".hf_sync_stage_")
    # Staged snapshots preserved original content despite live overwrites!
    assert ckpt_bytes == b"original-ckpt-bytes-v1"
    assert log_bytes == b'{"step": 100}\n'
    # Staging directory was cleaned up after create_commit returned
    assert not ckpt_staged_path.parent.exists()


def test_sync_once_lock_serializes_concurrent_calls(tmp_path: Path) -> None:
    ckpt = tmp_path / "uni_omr_v2_latest.pt"
    ckpt.write_bytes(b"v1")
    old_t = time.time() - 60
    os.utime(ckpt, (old_t, old_t))

    entered = threading.Event()
    release = threading.Event()
    active = 0
    max_active = 0
    commit_count = 0
    guard = threading.Lock()

    class BlockingApi:
        def create_commit(self, *, repo_id, repo_type, operations, commit_message):
            nonlocal active, max_active, commit_count
            with guard:
                active += 1
                max_active = max(max_active, active)
                commit_count += 1
            entered.set()
            release.wait(timeout=5.0)
            with guard:
                active -= 1

    syncer = hs.Syncer(
        out_dir=tmp_path,
        tag="iter26",
        repo_id="org/repo",
        token="tok",
        uploaded=set(),
        log=lambda _m: None,
    )
    syncer._api = BlockingApi()

    results = []
    t1 = threading.Thread(target=lambda: results.append(("t1", syncer.sync_once(final=False))))
    t1.start()
    assert entered.wait(timeout=5.0)

    # Second concurrent call (like stop(final=True) racing run()) must block until t1 releases the lock
    t2 = threading.Thread(target=lambda: results.append(("t2", syncer.sync_once(final=True))))
    t2.start()
    time.sleep(0.05)
    assert max_active == 1

    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert max_active == 1
    assert commit_count == 1
    assert dict(results) == {"t1": 1, "t2": 0}


def test_unused_hf_upload_removed() -> None:
    assert not hasattr(hs.Syncer, "_hf_upload")


def test_r2_milestone_staged_and_sig_uses_mtime_ns_ino(tmp_path: Path) -> None:
    ms = tmp_path / "uni_omr_v2_ema_step4000.pt"
    ms.write_bytes(b"milestone-bytes")
    log_f = tmp_path / "train_log.json"
    log_f.write_text('{"step": 4000}', encoding="utf-8")
    os.utime(log_f, (time.time() - 60,) * 2)

    uploaded_paths = []

    def _upload(p: Path, repo_path: str) -> None:
        uploaded_paths.append((p, repo_path))

    syncer = hs.Syncer(
        out_dir=tmp_path,
        tag="iter28",
        repo_id="org/repo",
        token="tok",
        uploaded=set(),
        upload_fn=_upload,
        log=lambda _m: None,
    )
    assert syncer.sync_once() == 2
    # Milestone must be uploaded from a staged copy inside .hf_sync_stage_*, not the raw out_dir file
    ms_uploads = [p for p, rp in uploaded_paths if "step_004000_ema.pt" in rp]
    assert len(ms_uploads) == 1
    assert ".hf_sync_stage_" in str(ms_uploads[0].parent)
    # _sig must be a 3-tuple (st_size, st_mtime_ns, st_ino)
    assert len(syncer._sig["train_log.json"]) == 3

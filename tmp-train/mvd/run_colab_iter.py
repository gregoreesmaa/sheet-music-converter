#!/usr/bin/env python3
"""Generic Colab launcher (H100/A100/L4) via the official ``colab`` CLI.

Hard rules baked in:
  * resume = HF ``checkpoints/<tag>/latest/`` restore on the VM; warm-start = HF path (``--init-hf-path``).
    NO large ``colab upload``: only bundle + spec + token + remote runner (each <= ``MAX_UPLOAD_MB``);
  * bundle is ``git archive HEAD tmp-train/mvd`` => every run maps to a pushed commit (dirty tree refused);
  * flagship fallback order (``--race-h100-a100``): race H100 + A100 in parallel with a 10-min H100 upgrade
    window and optional ``--local-bridge-dir`` handoff (never kills local until Colab provisions + HF flush succeeds);
  * respects the 2-session Colab cap (``--max-colab-sessions 2``);
  * ``--channels-last`` is stripped by ``iter_recipe`` (fused-Adam resume crash on Colab);
  * optional ``--prune-loop`` runs ``hf_prune.py --apply --loop`` locally to drop orphaned LFS versions.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]


def _pin_d_drive_env() -> None:
    """Ensure Windows temp and Hugging Face caches never write to C:."""
    if os.name != "nt":
        return
    defaults = {
        "TEMP": r"D:\tmp\rerender_full\tmp",
        "TMP": r"D:\tmp\rerender_full\tmp",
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


_pin_d_drive_env()

COLAB_EXE = REPO / ".venv" / "Scripts" / "colab.exe" if os.name == "nt" else Path("colab")
HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
MAX_UPLOAD_MB = 25.0
LOCK_DIR = Path(os.environ.get("ITER_LOCK_DIR", r"D:\tmp" if os.name == "nt" else "/tmp"))
LOCK_PATH = LOCK_DIR / "colab-session.lock"
DEFAULT_GPU_LOCK_TRAINING = LOCK_DIR / "GPU_LOCK_TRAINING"
VALID_GPUS = ("A100", "H100", "L4", "T4")
_SESSION_LINE_RE = re.compile(r"^\[([^\]]+)\]\s+\S+")


# ----------------------------------------------------------------------------- pure helpers
def parse_gpus(s: str) -> List[str]:
    gpus = [g.strip().upper() for g in s.split(",") if g.strip()]
    bad = [g for g in gpus if g not in VALID_GPUS]
    if not gpus or bad:
        raise ValueError(f"--gpus must be a comma list of {VALID_GPUS}, got {s!r}")
    return gpus


def check_upload_sizes(sizes_bytes: Dict[str, int], limit_mb: float = MAX_UPLOAD_MB) -> None:
    for name, sz in sizes_bytes.items():
        if sz > limit_mb * 1e6:
            raise ValueError(f"refusing large colab upload {name}: {sz / 1e6:.1f} MB > {limit_mb} MB "
                             "(use HF restore / --init-hf-path instead)")


def build_spec(a: argparse.Namespace, commit: str) -> Dict[str, Any]:
    shards = []
    for s in a.data_shard:
        hf_path, _, sub = s.partition("=")
        if not sub:
            raise ValueError(f"--data-shard expects hf_path=subdir, got {s!r}")
        shards.append([hf_path, sub])
    inputs = {}
    for it in a.input:
        k, _, v = it.partition("=")
        inputs[k if k.startswith("--") else "--" + k] = v
    return {
        "tag": a.tag, "recipe": a.recipe, "stage": a.stage, "steps": a.steps, "repo_id": a.repo_id,
        "init_hf_path": a.init_hf_path, "teacher_hf_path": a.teacher_hf_path, "data_shards": shards,
        "input_flags": inputs, "overrides": a.overrides, "milestones": a.milestones, "git_commit": commit,
    }


def boot_script_text() -> str:
    return (
        "import os, subprocess, sys\n"
        "os.chmod('/tmp/.hf_token', 0o600)\n"
        "os.makedirs('/content/repo', exist_ok=True)\n"
        "subprocess.check_call(['tar', '-xzf', '/content/mvd_bundle.tar.gz', '-C', '/content/repo'])\n"
        "os.remove('/content/mvd_bundle.tar.gz')\n"
        "subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub', 'hf_transfer'])\n"
        "os.chdir('/content/repo')\n"
        "p = subprocess.Popen([sys.executable, '-u', '/content/colab_remote_train.py'],\n"
        "                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "for line in p.stdout:\n"
        "    print(line, end='', flush=True)\n"
        "rc = p.wait()\n"
        "if rc != 0:\n"
        "    raise RuntimeError(f'remote training exited rc={rc}')\n"
    )


class SessionLock:
    """One Colab session at a time (cross-process, pid-based)."""

    def __init__(self, path: Path = LOCK_PATH):
        self.path = Path(path)

    def acquire(self) -> bool:
        import gpu_guard

        owner = gpu_guard.read_marker(self.path)
        if owner is not None and owner != os.getpid() and gpu_guard.pid_alive(owner):
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(f"{os.getpid()} {int(time.time())}\n", encoding="utf-8")
        return True

    def release(self) -> None:
        import gpu_guard

        if gpu_guard.read_marker(self.path) == os.getpid():
            try:
                self.path.unlink()
            except OSError:
                pass


# ----------------------------------------------------------------------------- side effects
def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=str(REPO), capture_output=True, text=True, check=True).stdout


def build_bundle(dst: Path, allow_dirty: bool) -> str:
    dirty = git("status", "--porcelain", "--", "tmp-train/mvd").strip()
    if dirty and not allow_dirty:
        raise RuntimeError("tmp-train/mvd has uncommitted changes; commit+push first (AGENTS.md git checkpoint)\n" + dirty)
    commit = git("rev-parse", "HEAD").strip()
    data = subprocess.run(["git", "archive", "--format=tar.gz", "HEAD", "tmp-train/mvd"], cwd=str(REPO),
                          capture_output=True, check=True).stdout
    dst.write_bytes(data)
    return commit


def _run(cmd: List[str], timeout: Optional[int] = None) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], cwd=str(REPO), text=True, capture_output=True, timeout=timeout)


def stop_session(session: str) -> None:
    try:
        _run([COLAB_EXE, "stop", "-s", session], timeout=60)
    except Exception as exc:
        print(f"[colab-iter] stop warning: {exc}", flush=True)


def allocate(session: str, gpus: Sequence[str], attempt_timeout: int, rounds: int, sleep_s: float) -> Optional[str]:
    """Sequentially try GPUs (never parallel). Returns the GPU that was provisioned."""
    for r in range(1, rounds + 1):
        for g in gpus:
            try:
                p = _run([COLAB_EXE, "new", "-s", session, "--gpu", g], timeout=attempt_timeout)
            except subprocess.TimeoutExpired:
                print(f"[colab-iter] {g} allocation timed out (round {r})", flush=True)
                stop_session(session)
                continue
            if p.returncode == 0:
                print(f"[colab-iter] provisioned {g} session {session}", flush=True)
                return g
            tail = (p.stdout + p.stderr).strip().splitlines()[-1:] or ["unknown"]
            print(f"[colab-iter] {g} unavailable: {tail[0][:140]}", flush=True)
        time.sleep(sleep_s)
    return None


def hf_token() -> str:
    from hf_prune import read_token

    tok = read_token()
    if not tok:
        raise RuntimeError("no HF token (HF_TOKEN env or ~/.cache/huggingface/token)")
    return tok


def parse_active_sessions(output: str) -> List[str]:
    """Parse ``colab sessions`` stdout into active session names."""
    sessions: List[str] = []
    for line in output.splitlines():
        m = _SESSION_LINE_RE.match(line.strip())
        if m:
            sessions.append(m.group(1).strip())
    return sessions


def active_colab_sessions(runner: Callable[[List[str], Optional[int]], subprocess.CompletedProcess] = None) -> List[str]:
    run_fn = runner or _run
    try:
        r = run_fn([str(COLAB_EXE), "sessions"], 30)
        return parse_active_sessions(r.stdout or "")
    except Exception:
        return []


def terminate_local_pid(pid: int, local_dir: Optional[Path] = None) -> None:
    if os.name == "nt":
        # Kill parent run_local_iter.py wrapper first so its retry loop cannot respawn train_uni_v2.
        if local_dir is not None:
            norm = str(local_dir).replace("'", "''")
            ps = (
                "Get-CimInstance Win32_Process | Where-Object { "
                f"$_.CommandLine -like '*run_local_iter*' -and $_.CommandLine -like '*{norm}*' "
                "} | ForEach-Object { $_.ProcessId }"
            )
            try:
                r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                                   capture_output=True, text=True, timeout=30)
                for line in (r.stdout or "").splitlines():
                    if line.strip().isdigit():
                        subprocess.run(["taskkill", "/T", "/F", "/PID", line.strip()],
                                       capture_output=True, text=True, timeout=30)
            except Exception:
                pass
        if pid > 0:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, text=True, timeout=30)
    else:
        if pid > 0:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass


def handoff_local_to_hf(
    *,
    local_dir: Path,
    tag: str,
    repo_id: str,
    token: str,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_TRAINING,
    upload_fn: Optional[Callable[[Path, str], None]] = None,
    terminate_fn: Callable[[int], None] = terminate_local_pid,
    log: Callable[[str], None] = lambda m: print(m, flush=True),
) -> Dict[str, Any]:
    """Flush local ``latest/`` files to HF, then terminate local training cleanly.

    CRITICAL invariant: local training is NEVER killed unless the HF upload of
    ``uni_omr_v2_latest.pt`` (if present) and companion rolling files succeeds.
    """
    import gpu_guard
    import hf_ckpt_sync as hs

    local_dir = Path(local_dir)
    if upload_fn is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)

        def _up(path: Path, repo_path: str) -> None:
            api.upload_file(path_or_fileobj=str(path), path_in_repo=repo_path, repo_id=repo_id, repo_type="dataset")

        upload_fn = _up

    pre = hs.latest_prefix(tag)
    uploaded: List[str] = []
    for fname in hs.ROLLING_FILENAMES:
        p = local_dir / fname
        if not p.is_file():
            continue
        repo_path = f"{pre}/{fname}"
        log(f"[colab-iter] handoff uploading {p.name} ({p.stat().st_size / 1e6:.1f} MB) -> {repo_path}")
        upload_fn(p, repo_path)
        uploaded.append(repo_path)

    pid_file = local_dir / "TRAINING.pid"
    killed_pid: Optional[int] = None
    pid = gpu_guard.read_marker(pid_file)
    if pid is not None:
        log(f"[colab-iter] HF flush succeeded ({len(uploaded)} files); stopping local PID {pid}")
        if terminate_fn is terminate_local_pid:
            terminate_local_pid(pid, local_dir=local_dir)
        else:
            terminate_fn(pid)
        killed_pid = pid
        try:
            pid_file.unlink()
        except OSError:
            pass

    removed_lock = False
    if gpu_lock_path and Path(gpu_lock_path).exists():
        try:
            Path(gpu_lock_path).unlink()
            removed_lock = True
        except OSError:
            pass
    log(f"[colab-iter] local handoff complete: uploaded={len(uploaded)} killed_pid={killed_pid} lock_removed={removed_lock}")
    return {"uploaded": uploaded, "killed_pid": killed_pid, "lock_removed": removed_lock}


def _upload_and_exec(
    session: str,
    gpu: str,
    bundle: Path,
    spec_path: Path,
    tok_path: Path,
    abort_event: Optional[threading.Event] = None,
) -> int:
    uploads = [(bundle, "/content/mvd_bundle.tar.gz"), (spec_path, "/content/run_spec.json"),
               (tok_path, "/tmp/.hf_token"), (HERE / "colab_remote_train.py", "/content/colab_remote_train.py")]
    check_upload_sizes({str(s): Path(s).stat().st_size for s, _ in uploads})
    for src, dst in uploads:
        if abort_event is not None and abort_event.is_set():
            return -99
        r = _run([COLAB_EXE, "upload", "-s", session, src, dst], timeout=300)
        if r.returncode != 0:
            print(f"[colab-iter] [{gpu}] upload failed {dst}: {r.stderr[:200]}", flush=True)
            return 1
    boot = spec_path.with_name(f"boot_{gpu.lower()}.py")
    boot.write_text(boot_script_text(), encoding="utf-8", newline="\n")
    proc = subprocess.Popen([str(COLAB_EXE), "exec", "-s", session, "--timeout", "0", "-f", str(boot)],
                            cwd=str(REPO))
    while proc.poll() is None:
        if abort_event is not None and abort_event.is_set():
            print(f"[colab-iter] [{gpu}] preempted by H100 upgrade; terminating local exec & stopping {session}", flush=True)
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            return -99
        time.sleep(2)
    return int(proc.returncode or 0)


def _poll_gpu_race(
    gpu: str,
    session: str,
    attempt_timeout: int,
    max_attempts: int,
    retry_sleep: float,
    max_colab_sessions: int,
    stop_event: threading.Event,
    allocated_event: threading.Event,
    deadline_ref: List[Optional[float]],
    own_sessions: Sequence[str],
    run_fn: Optional[Callable[[List[str], Optional[int]], subprocess.CompletedProcess]] = None,
    stop_fn: Optional[Callable[[str], None]] = None,
    sessions_fn: Optional[Callable[[], List[str]]] = None,
) -> None:
    exec_run = run_fn or _run
    exec_stop = stop_fn or stop_session
    exec_sessions = sessions_fn or active_colab_sessions
    for attempt in range(1, max_attempts + 1):
        if stop_event.is_set():
            return
        dl = deadline_ref[0]
        if dl is not None and time.monotonic() >= dl:
            print(f"[colab-iter] {gpu} upgrade window expired; stopping {gpu} poller.", flush=True)
            return
        active = [s for s in exec_sessions() if s not in own_sessions]
        if len(active) >= max_colab_sessions:
            print(f"[colab-iter] WAIT {gpu} (attempt {attempt}): {len(active)}/{max_colab_sessions} Colab slots occupied ({active}); backing off", flush=True)
            if stop_event.wait(max(retry_sleep, 30.0)):
                return
            continue
        try:
            r = exec_run([str(COLAB_EXE), "new", "-s", session, "--gpu", gpu], attempt_timeout)
        except subprocess.TimeoutExpired:
            print(f"[colab-iter] WAIT {gpu} (attempt {attempt}): timed out after {attempt_timeout}s", flush=True)
            exec_stop(session)
            if stop_event.wait(retry_sleep):
                return
            continue
        if r.returncode == 0:
            if stop_event.is_set():
                print(f"[colab-iter] {gpu} allocated after cancellation; releasing {session}", flush=True)
                exec_stop(session)
                return
            print(f"[colab-iter] PROVISIONED {gpu} session '{session}' on attempt {attempt}!", flush=True)
            allocated_event.set()
            return
        tail = (r.stdout + "\n" + r.stderr).strip().splitlines()[-1:] or ["unknown"]
        print(f"[colab-iter] WAIT {gpu} (attempt {attempt}): {tail[0][:150]}", flush=True)
        if stop_event.wait(retry_sleep):
            return


def run_race_segment(
    a: argparse.Namespace,
    bundle: Path,
    spec_path: Path,
    tok_path: Path,
    *,
    handoff_done: List[bool],
    launch_fn: Optional[Callable[[str, str, Path, Path, Path, Optional[threading.Event]], int]] = None,
    poll_fn: Optional[Callable[..., None]] = None,
    stop_fn: Optional[Callable[[str], None]] = None,
    handoff_fn: Optional[Callable[[], None]] = None,
) -> int:
    """Race H100 + A100 in parallel with a 10-min H100 upgrade window and local-bridge handoff."""
    s_h100 = f"{a.session}-h100"[:40]
    s_a100 = f"{a.session}-a100"[:40]
    exec_launch = launch_fn or _upload_and_exec
    exec_poll = poll_fn or _poll_gpu_race
    exec_stop = stop_fn or stop_session

    def _do_handoff_once() -> None:
        if handoff_done[0] or not a.local_bridge_dir:
            return
        if handoff_fn is not None:
            handoff_fn()
        else:
            handoff_local_to_hf(
                local_dir=Path(a.local_bridge_dir),
                tag=a.tag,
                repo_id=a.repo_id,
                token=tok_path.read_text(encoding="utf-8").strip(),
                gpu_lock_path=Path(a.gpu_lock_path),
            )
        handoff_done[0] = True

    stop_h100, stop_a100 = threading.Event(), threading.Event()
    got_h100, got_a100 = threading.Event(), threading.Event()
    h100_deadline: List[Optional[float]] = [None]
    own = (s_h100, s_a100)

    t_h100 = threading.Thread(
        target=exec_poll,
        args=("H100", s_h100, a.attempt_timeout, a.rounds, a.retry_sleep, a.max_colab_sessions,
              stop_h100, got_h100, h100_deadline, own),
        daemon=True,
    )
    t_a100 = threading.Thread(
        target=exec_poll,
        args=("A100", s_a100, a.attempt_timeout, a.rounds, a.retry_sleep, a.max_colab_sessions,
              stop_a100, got_a100, [None], own),
        daemon=True,
    )
    t_h100.start()
    t_a100.start()

    while not (got_h100.is_set() or got_a100.is_set()):
        if not t_h100.is_alive() and not t_a100.is_alive():
            print("[colab-iter] Both H100 and A100 pollers exited without allocation.", flush=True)
            return 5
        time.sleep(0.5)

    if got_h100.is_set():
        stop_a100.set()
        if got_a100.is_set():
            exec_stop(s_a100)
        print("[colab-iter] H100 won the race!", flush=True)
        try:
            _do_handoff_once()
            return exec_launch(s_h100, "H100", bundle, spec_path, tok_path, None)
        finally:
            exec_stop(s_h100)

    # A100 won first: handoff local, start A100 immediately, keep polling H100 for upgrade_window_s
    h100_deadline[0] = time.monotonic() + float(a.upgrade_window_s)
    print(f"[colab-iter] A100 won first! Handing off & starting A100 while polling H100 for {a.upgrade_window_s}s...", flush=True)
    _do_handoff_once()

    abort_a100 = threading.Event()
    a100_rc = [1]

    def _run_a100_bg() -> None:
        try:
            a100_rc[0] = exec_launch(s_a100, "A100", bundle, spec_path, tok_path, abort_a100)
        finally:
            exec_stop(s_a100)

    t_run_a100 = threading.Thread(target=_run_a100_bg, daemon=True)
    t_run_a100.start()

    upgraded = False
    while t_run_a100.is_alive():
        if got_h100.is_set():
            print("[colab-iter] H100 provisioned within upgrade window! Switching A100 -> H100.", flush=True)
            abort_a100.set()
            t_run_a100.join(timeout=60)
            upgraded = True
            break
        time.sleep(0.5)

    stop_h100.set()
    if upgraded:
        try:
            return exec_launch(s_h100, "H100", bundle, spec_path, tok_path, None)
        finally:
            exec_stop(s_h100)

    t_run_a100.join()
    return a100_rc[0]


def run_segment(a: argparse.Namespace, bundle: Path, spec_path: Path, tok_path: Path) -> int:
    gpu = allocate(a.session, parse_gpus(a.gpus), a.attempt_timeout, a.rounds, a.retry_sleep)
    if gpu is None:
        return 5
    try:
        return _upload_and_exec(a.session, gpu, bundle, spec_path, tok_path)
    finally:
        stop_session(a.session)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="HF run tag => checkpoints/<tag>/{latest,milestones}")
    ap.add_argument("--recipe", default="iter16a")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--repo-id", default=HF_REPO_ID)
    ap.add_argument("--init-hf-path")
    ap.add_argument("--teacher-hf-path")
    ap.add_argument("--data-shard", action="append", default=[], metavar="hf_path=subdir")
    ap.add_argument("--input", action="append", default=[], metavar="flag=/content/path")
    ap.add_argument("--set", action="append", default=[], dest="overrides")
    ap.add_argument("--milestones", type=lambda s: [int(x) for x in s.split(",")], default=None)
    ap.add_argument("--gpus", default="H100,A100")
    ap.add_argument("--race-h100-a100", action="store_true",
                    help="Race H100 + A100 in parallel with a 10-min H100 upgrade window")
    ap.add_argument("--upgrade-window-s", type=int, default=600,
                    help="Seconds to keep polling H100 after A100 provisions (default 600)")
    ap.add_argument("--max-colab-sessions", type=int, default=2,
                    help="Max concurrent Colab sessions allowed across all jobs (default 2)")
    ap.add_argument("--local-bridge-dir", default=None,
                    help="Local out_dir to flush to HF latest/ and stop cleanly once Colab provisions")
    ap.add_argument("--gpu-lock-path", default=str(DEFAULT_GPU_LOCK_TRAINING),
                    help="Local GPU lock file to unlink after clean local handoff")
    ap.add_argument("--session", default=None)
    ap.add_argument("--segments", type=int, default=6, help="max auto-resume segments after VM loss")
    ap.add_argument("--attempt-timeout", type=int, default=240)
    ap.add_argument("--rounds", type=int, default=240)
    ap.add_argument("--retry-sleep", type=float, default=5.0)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--prune-loop", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.session = a.session or a.tag.replace("_", "-")[:32]

    _pin_d_drive_env()
    default_tmp = r"D:\tmp\rerender_full\tmp" if os.name == "nt" else "/tmp"
    work = Path(os.environ.get("TEMP", default_tmp)) / f"colab-iter-{a.tag}"
    work.mkdir(parents=True, exist_ok=True)
    bundle = work / "mvd_bundle.tar.gz"
    commit = build_bundle(bundle, a.allow_dirty)
    spec = build_spec(a, commit)
    spec_path = work / "run_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"[colab-iter] commit={commit[:8]} bundle={bundle.stat().st_size / 1e6:.2f} MB spec={spec_path}", flush=True)
    if a.dry_run:
        print(json.dumps(spec, indent=2))
        return 0

    lock = SessionLock()
    if not lock.acquire():
        print(f"[colab-iter] another Colab launcher holds {LOCK_PATH}; one session at a time. Abort.", flush=True)
        return 4
    prune = None
    if a.prune_loop:
        prune = subprocess.Popen([sys.executable, str(HERE / "hf_prune.py"), "--repo", a.repo_id, "--apply", "--loop", "600"])
    tok_path = work / ".hf_token"
    tok_path.write_text(hf_token(), encoding="utf-8")
    handoff_done = [False]
    try:
        rc = 1
        for seg in range(1, a.segments + 1):
            print(f"[colab-iter] === segment {seg}/{a.segments} (race={a.race_h100_a100}) ===", flush=True)
            if a.race_h100_a100:
                rc = run_race_segment(a, bundle, spec_path, tok_path, handoff_done=handoff_done)
            else:
                rc = run_segment(a, bundle, spec_path, tok_path)
            if rc == 0:
                break
            time.sleep(15)  # next segment auto-resumes from HF latest/
        return rc
    finally:
        try:
            tok_path.unlink()
        except OSError:
            pass
        if prune:
            prune.terminate()
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())

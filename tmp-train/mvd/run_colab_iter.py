#!/usr/bin/env python3
"""Generic Colab launcher (A100/H100/L4) via the official ``colab`` CLI. ONE session at a time.

Hard rules baked in:
  * resume = HF ``checkpoints/<tag>/latest/`` restore on the VM; warm-start = HF path (``--init-hf-path``).
    NO large ``colab upload``: only bundle + spec + token + remote runner (each <= ``MAX_UPLOAD_MB``);
  * bundle is ``git archive HEAD tmp-train/mvd`` => every run maps to a pushed commit (dirty tree refused);
  * single session: local lock file + GPUs tried sequentially (``--gpus A100,H100``), never raced in parallel;
  * ``--channels-last`` is stripped by ``iter_recipe`` (fused-Adam resume crash on Colab);
  * optional ``--prune-loop`` runs ``hf_prune.py --apply --loop`` locally to drop orphaned LFS versions.

  python tmp-train/mvd/run_colab_iter.py --tag iter16a_s2 --recipe iter16a --stage s2_full \\
      --init-hf-path checkpoints/iter15p_pro200m_64k/milestones/step_064000_ema.pt \\
      --teacher-hf-path checkpoints/iter14_v2a_stage2_16k/uni_omr_v2_ema_latest.pt \\
      --data-shard datasets/iter16/uni_fullpage_iter16.tar=iter16 --input fullpage-manifest=/content/data/iter16/manifest.jsonl
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]
COLAB_EXE = REPO / ".venv" / "Scripts" / "colab.exe" if os.name == "nt" else Path("colab")
HF_REPO_ID = "gregoreesmaa/sheet-music-converter-omr"
MAX_UPLOAD_MB = 25.0
LOCK_PATH = Path(os.environ.get("ITER_LOCK_DIR", r"D:\tmp" if os.name == "nt" else "/tmp")) / "colab-session.lock"
VALID_GPUS = ("A100", "H100", "L4", "T4")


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


def run_segment(a: argparse.Namespace, bundle: Path, spec_path: Path, tok_path: Path) -> int:
    gpu = allocate(a.session, parse_gpus(a.gpus), a.attempt_timeout, a.rounds, a.retry_sleep)
    if gpu is None:
        return 5
    try:
        uploads = [(bundle, "/content/mvd_bundle.tar.gz"), (spec_path, "/content/run_spec.json"),
                   (tok_path, "/tmp/.hf_token"), (HERE / "colab_remote_train.py", "/content/colab_remote_train.py")]
        check_upload_sizes({str(s): Path(s).stat().st_size for s, _ in uploads})
        for src, dst in uploads:
            r = _run([COLAB_EXE, "upload", "-s", a.session, src, dst], timeout=300)
            if r.returncode != 0:
                print(f"[colab-iter] upload failed {dst}: {r.stderr[:200]}", flush=True)
                return 1
        boot = spec_path.with_name("boot.py")
        boot.write_text(boot_script_text(), encoding="utf-8", newline="\n")
        return subprocess.run([str(COLAB_EXE), "exec", "-s", a.session, "--timeout", "0", "-f", str(boot)],
                              cwd=str(REPO)).returncode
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
    ap.add_argument("--gpus", default="A100,H100")
    ap.add_argument("--session", default=None)
    ap.add_argument("--segments", type=int, default=6, help="max auto-resume segments after VM loss")
    ap.add_argument("--attempt-timeout", type=int, default=240)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--retry-sleep", type=float, default=5.0)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--prune-loop", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.session = a.session or a.tag.replace("_", "-")[:40]

    work = Path(os.environ.get("TEMP", "/tmp")) / f"colab-iter-{a.tag}"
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
    try:
        rc = 1
        for seg in range(1, a.segments + 1):
            print(f"[colab-iter] === segment {seg}/{a.segments} ===", flush=True)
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

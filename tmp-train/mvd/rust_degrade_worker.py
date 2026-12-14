#!/usr/bin/env python3
"""Thread-safe persistent Rust ``photo-degrade --stdin-worker`` helper for online OMR training.

Provides:
- Deterministic 64-bit SplitMix64 seed & coin-flip derivation from ``(base_seed, row_idx, draw_count)``.
- ``RustPhotoDegradeWorkerPool``: lazy per-thread persistent ``photo-degrade.exe --stdin-worker``
  subprocesses (via ``threading.local()``), automatic single-retry restart on broken pipe / EOF,
  per-thread scratch output reuse in ``tempfile.gettempdir()`` (zero disk bloat), and clean
  ``atexit`` + ``.close()`` teardown.
- Clean ``worker_factory`` injection hook so unit tests can exercise the full JSON-lines pipe
  protocol without requiring a compiled release binary (while using the real binary when present).
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from typing import Any, Callable, List, Optional, Sequence, Union
import weakref

import numpy as np
from PIL import Image

MASK64: int = (1 << 64) - 1


def splitmix64(x: int) -> int:
    """Standard 64-bit SplitMix64 mixing step (deterministic across platforms)."""
    z = (int(x) + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def derive_draw_seed(base_seed: int, row_idx: int, draw_count: int) -> int:
    """Derive a deterministic 64-bit seed from ``(base_seed, row_idx, draw_count)``."""
    s = splitmix64(int(base_seed) & MASK64)
    s = splitmix64((s ^ (((int(row_idx) & MASK64) * 0x9E3779B97F4A7C15) & MASK64)) & MASK64)
    s = splitmix64((s ^ (((int(draw_count) & MASK64) * 0xBF58476D1CE4E5B9) & MASK64)) & MASK64)
    return s


def derive_draw_decision_u01(base_seed: int, row_idx: int, draw_count: int) -> float:
    """Derive a deterministic uniform float in ``[0.0, 1.0)`` independent of ``derive_draw_seed``."""
    s = splitmix64((derive_draw_seed(base_seed, row_idx, draw_count) ^ 0x517CC1B727220A95) & MASK64)
    return float(s >> 11) / float(1 << 53)


def default_photo_degrade_bin() -> Path:
    """Auto-detect the repo's release ``photo-degrade`` binary path."""
    repo_root = Path(__file__).resolve().parents[2]
    exe_name = "photo-degrade.exe" if os.name == "nt" else "photo-degrade"
    return repo_root / "data-gen" / "photo-degrade" / "target" / "release" / exe_name


def binary_supports_stdin_worker(bin_path: Optional[Union[str, Path]] = None) -> bool:
    """Return True if ``bin_path`` exists and its ``--help`` advertises ``--stdin-worker``."""
    p = Path(bin_path) if bin_path else default_photo_degrade_bin()
    if not p.is_file():
        return False
    try:
        res = subprocess.run(
            [str(p), "--help"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return "--stdin-worker" in (res.stdout or "") or "--stdin-worker" in (res.stderr or "")
    except Exception:
        return False


def _ext_for_format(fmt: str) -> str:
    f = str(fmt).strip().lower()
    if f in ("jpg", "jpeg"):
        return "jpg"
    if f == "png":
        return "png"
    return "jpg"


class _ThreadWorkerHandle:
    """Owns one persistent subprocess + per-thread scratch file path."""

    def __init__(
        self,
        cmd: List[str],
        scratch_dir: Path,
        scratch_prefix: str,
        worker_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.cmd = list(cmd)
        self.scratch_dir = scratch_dir
        self.scratch_prefix = scratch_prefix
        self.worker_factory = worker_factory
        self.proc: Any = None
        self.used_scratch_paths: set[Path] = set()

    def scratch_path_for(self, fmt: str) -> Path:
        ext = _ext_for_format(fmt)
        p = self.scratch_dir / f"{self.scratch_prefix}.{ext}"
        self.used_scratch_paths.add(p)
        return p

    def ensure_started(self) -> Any:
        if self.proc is not None and self.proc.poll() is None:
            return self.proc
        self._terminate_proc()
        if self.worker_factory is not None:
            self.proc = self.worker_factory()
        else:
            self.proc = subprocess.Popen(
                self.cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        return self.proc

    def restart(self) -> Any:
        self._terminate_proc()
        return self.ensure_started()

    def _terminate_proc(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        for stream_name in ("stdin", "stdout", "stderr"):
            stream = getattr(proc, stream_name, None)
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
        except Exception:
            pass

    def close(self) -> None:
        self._terminate_proc()
        for p in list(self.used_scratch_paths):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        self.used_scratch_paths.clear()


def _weak_close_pool(pool_ref: "weakref.ref[RustPhotoDegradeWorkerPool]") -> None:
    pool = pool_ref()
    if pool is not None:
        pool.close()


class RustPhotoDegradeWorkerPool:
    """Thread-safe pool of persistent ``photo-degrade --stdin-worker`` subprocesses.

    Each calling thread lazily owns one long-lived subprocess via ``threading.local()``
    and reuses a single tiny scratch output path in ``tempfile.gettempdir()``, avoiding
    subprocess spawn overhead and disk bloat while remaining safe under multi-threaded
    DataLoader / ``AsyncThreadPrefetcher`` workers.
    """

    def __init__(
        self,
        bin_path: Optional[Union[str, Path]] = None,
        fmt: str = "jpeg",
        extra_args: Sequence[str] = (),
        worker_factory: Optional[Callable[[], Any]] = None,
        scratch_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.bin_path: Path = Path(bin_path) if bin_path else default_photo_degrade_bin()
        self.fmt: str = str(fmt).strip().lower() or "jpeg"
        self.extra_args: tuple[str, ...] = tuple(str(a) for a in extra_args)
        self._worker_factory = worker_factory
        self._scratch_dir: Path = Path(scratch_dir) if scratch_dir else Path(tempfile.gettempdir())
        self._local = threading.local()
        self._lock = threading.Lock()
        self._workers: List[_ThreadWorkerHandle] = []
        self._closed: bool = False
        atexit.register(_weak_close_pool, weakref.ref(self))

    def _build_cmd(self) -> List[str]:
        return [str(self.bin_path), "--stdin-worker", *self.extra_args]

    def _get_thread_worker(self) -> _ThreadWorkerHandle:
        worker: Optional[_ThreadWorkerHandle] = getattr(self._local, "worker", None)
        if worker is not None:
            return worker
        with self._lock:
            if self._closed:
                raise RuntimeError("RustPhotoDegradeWorkerPool has been closed")
            tid = threading.get_ident()
            prefix = f"uniomr_rust_degrade_{os.getpid()}_{id(self)}_{tid}"
            worker = _ThreadWorkerHandle(
                cmd=self._build_cmd(),
                scratch_dir=self._scratch_dir,
                scratch_prefix=prefix,
                worker_factory=self._worker_factory,
            )
            self._workers.append(worker)
            self._local.worker = worker
            return worker

    def degrade(
        self,
        clean_path: Union[str, Path],
        seed: int,
        max_width: int = 1536,
        fmt: Optional[str] = None,
    ) -> np.ndarray:
        """Degrade ``clean_path`` with ``seed`` and return an RGB ``uint8`` ``(H, W, 3)`` array."""
        if self._closed:
            raise RuntimeError("RustPhotoDegradeWorkerPool has been closed")
        req_fmt = str(fmt or self.fmt).strip().lower() or "jpeg"
        worker = self._get_thread_worker()
        out_path = worker.scratch_path_for(req_fmt)
        payload = {
            "in": str(clean_path),
            "out": str(out_path),
            "seed": int(seed) & MASK64,
            "max_width": int(max_width),
            "format": req_fmt,
        }
        line_out = json.dumps(payload, separators=(",", ":")) + "\n"

        last_err: Optional[Exception] = None
        for attempt in range(2):
            proc = worker.ensure_started() if attempt == 0 else worker.restart()
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(line_out)
                proc.stdin.flush()
                resp_line = proc.stdout.readline()
                if not resp_line:
                    raise EOFError("photo-degrade --stdin-worker closed stdout (EOF)")
                resp = json.loads(resp_line)
                if not isinstance(resp, dict) or not resp.get("ok"):
                    raise RuntimeError(f"photo-degrade --stdin-worker returned error: {resp!r}")
                actual_out = Path(resp.get("out") or out_path)
                with Image.open(actual_out) as im:
                    return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)
            except (BrokenPipeError, EOFError, OSError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt == 0:
                    continue
                raise RuntimeError(
                    f"RustPhotoDegradeWorkerPool failed after worker restart for {clean_path}: {exc}"
                ) from exc

        raise RuntimeError(f"RustPhotoDegradeWorkerPool failed for {clean_path}: {last_err}")

    def close(self) -> None:
        """Terminate all thread-local subprocesses and clean up per-thread scratch files."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            workers = list(self._workers)
            self._workers.clear()
        for w in workers:
            w.close()

    def __enter__(self) -> "RustPhotoDegradeWorkerPool":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

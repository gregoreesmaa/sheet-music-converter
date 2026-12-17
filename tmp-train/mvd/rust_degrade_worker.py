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

REAL_SHEET_JIT_MODES: tuple[str, ...] = ("camera_only", "full", "off")
DEFAULT_FULL_PROFILE_MIX: str = "variance_v4"
DEFAULT_CAMERA_ONLY_PROFILE: str = "camera-only"
DEFAULT_CAMERA_ONLY_STRENGTH: float = 0.40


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


def _open_rgb_white_bg(path_or_img: Union[str, Path, Image.Image]) -> Image.Image:
    """Convert any PIL image (or file path) to RGB, compositing transparency onto pure white."""
    if isinstance(path_or_img, (str, Path)):
        with Image.open(path_or_img) as opened:
            out = _open_rgb_white_bg(opened)
            return out.copy() if out is opened else out
    img = path_or_img
    if img.mode == "RGB":
        return img
    has_transparency = img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_transparency:
        rgba = img if img.mode == "RGBA" else img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert("RGB")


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

    def _build_cmd(
        self,
        *,
        profile: Optional[str] = None,
        profile_mix: Optional[str] = None,
        reduced: Optional[bool] = None,
        fast_banks: Optional[bool] = None,
    ) -> List[str]:
        cmd = [str(self.bin_path), "--stdin-worker"]
        # Keep online training degradation on CPU so persistent stdin-workers
        # never grab WGPU VRAM on the training GPU (avoids Windows WDDM swap cliff).
        if "--gpu" not in self.extra_args and "--cpu" not in self.extra_args:
            cmd.append("--cpu")
        if profile:
            cmd.extend(["--profile", str(profile)])
        elif profile_mix and str(profile_mix).strip().lower() != "single":
            cmd.extend(["--profile-mix", str(profile_mix)])
        if reduced:
            cmd.append("--reduced")
        if fast_banks:
            cmd.append("--fast-banks")
        cmd.extend(self.extra_args)
        return cmd

    def _get_thread_worker(
        self,
        worker_key: tuple[Optional[str], Optional[str], Optional[bool], Optional[bool]] = (None, None, None, None),
    ) -> _ThreadWorkerHandle:
        # In unit-test mock mode (worker_factory provided), reuse a single mock worker per thread
        # so tests inspecting worker spawn counts see 1 worker per thread while still receiving
        # all per-request NDJSON override fields. In real subprocess mode, key by CLI profile
        # tuple so both full variance_v4/variance_v5 and camera-only execute with exact Rust flags.
        eff_key = (None, None, None, None) if self._worker_factory is not None else worker_key
        workers_by_key: Optional[dict[Any, _ThreadWorkerHandle]] = getattr(self._local, "workers_by_key", None)
        if workers_by_key is None:
            workers_by_key = {}
            self._local.workers_by_key = workers_by_key
        worker = workers_by_key.get(eff_key)
        if worker is not None:
            return worker
        with self._lock:
            if self._closed:
                raise RuntimeError("RustPhotoDegradeWorkerPool has been closed")
            tid = threading.get_ident()
            key_idx = len(workers_by_key)
            prefix = f"uniomr_rust_degrade_{os.getpid()}_{id(self)}_{tid}_{key_idx}"
            prof, pmix, red, fb = eff_key
            worker = _ThreadWorkerHandle(
                cmd=self._build_cmd(
                    profile=prof,
                    profile_mix=pmix,
                    reduced=red,
                    fast_banks=fb,
                ),
                scratch_dir=self._scratch_dir,
                scratch_prefix=prefix,
                worker_factory=self._worker_factory,
            )
            self._workers.append(worker)
            workers_by_key[eff_key] = worker
            return worker

    def degrade(
        self,
        clean_path: Union[str, Path],
        seed: int,
        max_width: int = 1536,
        fmt: Optional[str] = None,
        *,
        profile: Optional[str] = None,
        profile_mix: Optional[str] = None,
        strength: Optional[float] = None,
        reduced: Optional[bool] = None,
        fast_banks: Optional[bool] = None,
    ) -> np.ndarray:
        """Degrade ``clean_path`` with ``seed`` and return an RGB ``uint8`` ``(H, W, 3)`` array.

        Optional per-request overrides (``profile``, ``profile_mix``, ``strength``, ``reduced``,
        ``fast_banks``) are emitted in the NDJSON payload (``strength`` is natively applied by
        ``photo-degrade --stdin-worker``; extra fields are safely ignored by older binaries while
        real subprocess mode also routes to a persistent thread-local worker launched with the
        matching CLI flags so ``camera_only`` and ``variance_v4`` both work immediately).
        """
        if self._closed:
            raise RuntimeError("RustPhotoDegradeWorkerPool has been closed")
        req_fmt = str(fmt or self.fmt).strip().lower() or "jpeg"
        norm_profile = str(profile).strip() if profile else None
        norm_profile_mix = (
            None if norm_profile else (str(profile_mix).strip() if profile_mix else None)
        )
        norm_reduced = bool(reduced) if reduced is not None else None
        norm_fast_banks = bool(fast_banks) if fast_banks is not None else None

        worker_key = (norm_profile, norm_profile_mix, norm_reduced, norm_fast_banks)
        worker = self._get_thread_worker(worker_key)
        out_path = worker.scratch_path_for(req_fmt)
        payload: dict[str, Any] = {
            "in": str(clean_path),
            "out": str(out_path),
            "seed": int(seed) & MASK64,
            "max_width": int(max_width),
            "format": req_fmt,
        }
        if norm_profile is not None:
            payload["profile"] = norm_profile
        if norm_profile_mix is not None:
            payload["profile_mix"] = norm_profile_mix
        if strength is not None:
            payload["strength"] = float(max(0.0, min(1.0, strength)))
        if norm_reduced is not None:
            payload["reduced"] = norm_reduced
        if norm_fast_banks is not None:
            payload["fast_banks"] = norm_fast_banks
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
                return np.array(_open_rgb_white_bg(actual_out), dtype=np.uint8, copy=True)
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

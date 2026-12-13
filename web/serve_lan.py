#!/usr/bin/env python3
"""Pure static LAN file server (HTTP + HTTPS) for the 100% client-side Sheet Music Converter.

ZERO backend inference or conversion endpoints — strictly serves static assets
from ``web/`` with Cross-Origin Isolation headers (COOP/COEP/CORP) required for
multi-threaded ``onnxruntime-web`` WASM, SharedArrayBuffer, WebGPU, and mobile
camera access over LAN HTTPS.

Usage:
    python web/serve_lan.py                              # HTTP :8080 + HTTPS :8443
    python web/serve_lan.py --port 8081 --https-port 8444
"""

from __future__ import annotations

import argparse
from collections import deque
import datetime
import json
import os
import re
import socket
import ssl
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

_LOG_LOCK = threading.Lock()
_CLIENT_LOG_PATH: Path | None = None
_MAX_LOG_BYTES = 10 * 1024 * 1024  # 10 MiB before rotating to .1
_LOG_RATE_LIMIT_MAX = 60
_LOG_RATE_LIMIT_WINDOW_S = 60.0
_LOG_RATE_BUCKETS: dict[str, deque[float]] = {}
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def _sanitize_log_text(val: object, limit: int = 500) -> str:
    return _CTRL_CHAR_RE.sub(" ", str(val))[:limit]


def _check_log_rate_limit(ip: str, now: float | None = None) -> bool:
    """Return True if request is allowed, False if rate-limited."""
    ts = time.monotonic() if now is None else now
    cutoff = ts - _LOG_RATE_LIMIT_WINDOW_S
    with _LOG_LOCK:
        if len(_LOG_RATE_BUCKETS) > 1000:
            stale = [k for k, dq in _LOG_RATE_BUCKETS.items() if not dq or dq[-1] < cutoff]
            for k in stale:
                del _LOG_RATE_BUCKETS[k]
        dq = _LOG_RATE_BUCKETS.get(ip)
        if dq is None:
            dq = deque()
            _LOG_RATE_BUCKETS[ip] = dq
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= _LOG_RATE_LIMIT_MAX:
            return False
        dq.append(ts)
        return True


def _append_rotated_log(log_path: Path, line: str) -> None:
    with _LOG_LOCK:
        try:
            if log_path.exists() and log_path.stat().st_size >= _MAX_LOG_BYTES:
                rotated = log_path.with_name(log_path.name + ".1")
                os.replace(log_path, rotated)
        except OSError:
            pass
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line)


class StaticIsolatedHandler(SimpleHTTPRequestHandler):
    """Static-only handler with COOP/COEP/CORP headers and WASM/ONNX MIME types."""

    timeout = 30.0

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
        ".data": "application/octet-stream",
        ".bin": "application/octet-stream",
        ".bcmap": "application/octet-stream",
        ".pfb": "application/octet-stream",
        ".mjs": "application/javascript; charset=utf-8",
        ".js": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".mscz": "application/octet-stream",
        ".musicxml": "application/vnd.recordare.musicxml+xml; charset=utf-8",
    }

    _FORBIDDEN_SUFFIXES = (".key", ".pem", ".pfx", ".p12")
    _FORBIDDEN_FILENAMES = frozenset({"client_logs.jsonl", "client_logs.jsonl.1", "serve_lan.py"})

    @classmethod
    def _has_forbidden_segments(cls, parts: list[str]) -> bool:
        for p in parts:
            # Block Windows NTFS alternate data streams (e.g. /serve_lan.py::$DATA)
            # and drive-letter / colon tricks in any segment.
            if ":" in p:
                return True
        norm_parts = [p.rstrip(". ").lower() for p in parts if p]
        if "certs" in norm_parts:
            return True
        if norm_parts:
            leaf = norm_parts[-1]
            if leaf in cls._FORBIDDEN_FILENAMES or leaf.endswith(cls._FORBIDDEN_SUFFIXES):
                return True
        return False

    def _is_forbidden_path(self) -> bool:
        # 1. Inspect raw URL path (stripped of query '?' and fragment '#') with
        #    Windows NTFS trailing-dot/space normalization so non-existent paths
        #    like /certs./telkutaga.key. or /foo.key#x are always rejected with 403.
        raw_path = unquote(self.path.split("?", 1)[0].split("#", 1)[0]).replace("\\", "/")
        if self._has_forbidden_segments(raw_path.split("/")):
            return True

        # 2. Canonicalize translated filesystem path and enforce strict containment
        #    inside serve_dir.resolve() (blocks symlink escapes & path traversal).
        try:
            serve_root = Path(self.directory).resolve()
            resolved = Path(self.translate_path(self.path)).resolve()
            if not resolved.is_relative_to(serve_root):
                return True
            rel = resolved.relative_to(serve_root)
        except (OSError, ValueError):
            return True

        if self._has_forbidden_segments(list(rel.parts)):
            return True
        return False

    def do_GET(self) -> None:
        if self._is_forbidden_path():
            self.send_error(403, "Forbidden")
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if self._is_forbidden_path():
            self.send_error(403, "Forbidden")
            return
        super().do_HEAD()

    def list_directory(self, path: str | os.PathLike[str]):
        self.send_error(403, "Forbidden")
        return None

    def _is_same_origin_log_request(self) -> bool:
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
            return False
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            if origin.lower() == "null":
                return False
            parsed = urlparse(origin)
            host = (self.headers.get("Host") or "").strip().lower()
            if not parsed.netloc or not host or parsed.netloc.lower() != host:
                return False
        return True

    def do_POST(self) -> None:
        """Crude Rollbar-like client telemetry/error sink (POST /__log)."""
        clean_path = self.path.split("?", 1)[0].split("#", 1)[0]
        if clean_path != "/__log":
            self.send_error(404, "Not Found")
            return
        if not self._is_same_origin_log_request():
            self.send_error(403, "Forbidden")
            return
        client_ip = self.client_address[0] if self.client_address else "unknown"
        if not _check_log_rate_limit(client_ip):
            self.send_error(429, "Too Many Requests")
            return
        try:
            length = min(65536, max(0, int(self.headers.get("Content-Length", "0"))))
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                payload = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
            except Exception:
                payload = {"msg": raw.decode("utf-8", errors="replace")[:2000]}
            if not isinstance(payload, dict):
                payload = {"msg": str(payload)[:2000]}
            # Server-authoritative fields ("ts", "ip") placed AFTER **payload so they cannot be spoofed.
            rec = {
                "level": "info",
                "src": "unknown",
                "msg": "",
                **payload,
                "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "ip": client_ip,
            }
            level = _sanitize_log_text(rec.get("level", "info"), 20).upper()
            src = _sanitize_log_text(rec.get("src", "ui"), 64)
            safe_ip = _sanitize_log_text(rec["ip"], 64)
            msg = _sanitize_log_text(rec.get("msg", ""), 500)
            print(f"[CLIENT {level} | {safe_ip} | {src}] {msg}", flush=True)
            if _CLIENT_LOG_PATH is not None:
                line = json.dumps(rec, ensure_ascii=False) + "\n"
                _append_rotated_log(_CLIENT_LOG_PATH, line)
        except Exception as exc:
            print(f"[CLIENT LOG ERR] {exc}", file=sys.stderr, flush=True)
        self.send_response(204)
        self.end_headers()

    def send_response(self, code: int, message: str | None = None) -> None:
        self._response_status = code
        super().send_response(code, message)

    def end_headers(self) -> None:
        # Required for SharedArrayBuffer (multi-threaded ORT WASM) + WebGPU isolation.
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        status = getattr(self, "_response_status", None)
        path_lower = self.path.split("?", 1)[0].lower()
        if (
            isinstance(status, int)
            and 200 <= status < 300
            and path_lower.endswith((".onnx", ".wasm", ".data", ".bin", ".bcmap", ".pfb"))
        ):
            self.send_header("Cache-Control", "public, max-age=3600")
        else:
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class ReusableThreadingHTTPSServer(ReusableThreadingHTTPServer):
    """Threading HTTPS server that performs TLS handshake per-connection with a timeout.

    Wrapping each accepted socket inside the worker thread prevents a single
    stalled TCP client from blocking accept() for all other HTTPS requests.
    """

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass,
        ssl_context: ssl.SSLContext,
        handshake_timeout: float = 10.0,
    ) -> None:
        self.ssl_context = ssl_context
        self.handshake_timeout = handshake_timeout
        super().__init__(server_address, RequestHandlerClass)

    def process_request_thread(self, request, client_address) -> None:
        try:
            request.settimeout(self.handshake_timeout)
            tls_conn = self.ssl_context.wrap_socket(request, server_side=True)
            tls_conn.settimeout(30.0)
        except (ssl.SSLError, OSError):
            self.shutdown_request(request)
            return
        try:
            self.finish_request(tls_conn, client_address)
        except Exception:
            self.handle_error(tls_conn, client_address)
        finally:
            self.shutdown_request(tls_conn)


def detect_lan_ip() -> str:
    """Best-effort LAN IPv4 address without sending any network packets."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve the 100% client-side Sheet Music Converter web app over LAN (HTTP + HTTPS)."
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    parser.add_argument(
        "--https-port",
        type=int,
        default=8443,
        help="HTTPS port (default: 8443; set 0 to disable HTTPS)",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Static directory to serve (default: web/)",
    )
    parser.add_argument(
        "--cert",
        type=Path,
        default=None,
        help="TLS certificate PEM path (default: <dir>/certs/telkutaga.crt)",
    )
    parser.add_argument(
        "--key",
        type=Path,
        default=None,
        help="TLS private key PEM path (default: <dir>/certs/telkutaga.key)",
    )
    args = parser.parse_args()

    serve_dir = args.dir.resolve()
    if not serve_dir.is_dir():
        print(f"Error: directory does not exist: {serve_dir}", file=sys.stderr)
        sys.exit(1)

    cert_path = (args.cert or (serve_dir / "certs" / "telkutaga.crt")).resolve()
    key_path = (args.key or (serve_dir / "certs" / "telkutaga.key")).resolve()

    global _CLIENT_LOG_PATH
    _CLIENT_LOG_PATH = serve_dir / "client_logs.jsonl"
    os.chdir(serve_dir)
    lan_ip = detect_lan_ip()

    servers: list[tuple[str, ThreadingHTTPServer]] = []
    threads: list[threading.Thread] = []

    http_server = ReusableThreadingHTTPServer((args.host, args.port), StaticIsolatedHandler)
    servers.append(("HTTP", http_server))

    https_server: ThreadingHTTPServer | None = None
    if args.https_port > 0:
        if cert_path.is_file() and key_path.is_file():
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
            https_server = ReusableThreadingHTTPSServer(
                (args.host, args.https_port),
                StaticIsolatedHandler,
                ssl_context=ctx,
                handshake_timeout=10.0,
            )
            servers.append(("HTTPS", https_server))
        else:
            print(
                f"Warning: TLS cert/key not found ({cert_path}, {key_path}); HTTPS disabled.",
                file=sys.stderr,
            )

    for label, srv in servers:
        t = threading.Thread(target=srv.serve_forever, name=f"serve-{label}", daemon=True)
        t.start()
        threads.append(t)

    print("Sheet Music Converter — 100% Client-Side Static Server", flush=True)
    print(f"  Serving:     {serve_dir}", flush=True)
    if https_server is not None:
        print(f"  HTTPS (LAN): https://telkutaga.local:{args.https_port}/", flush=True)
        print(f"  HTTPS (IP):  https://{lan_ip}:{args.https_port}/", flush=True)
        print(f"  TLS Cert:    {cert_path}", flush=True)
    print(f"  HTTP  (LAN): http://telkutaga.local:{args.port}/", flush=True)
    print(f"  HTTP  (IP):  http://{lan_ip}:{args.port}/", flush=True)
    print("  Headers:     COOP=same-origin, COEP=require-corp, CORP=same-origin", flush=True)
    print("  Press Ctrl+C to stop.", flush=True)

    try:
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.5)
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
    finally:
        for _, srv in servers:
            srv.shutdown()
            srv.server_close()
        print("Stopped.", flush=True)


if __name__ == "__main__":
    main()

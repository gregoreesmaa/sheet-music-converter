#!/usr/bin/env python3
"""Security unit tests for web/serve_lan.py path canonicalization & blocklist."""

from __future__ import annotations

import functools
import http.client
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import serve_lan
from serve_lan import (
    ReusableThreadingHTTPServer,
    ReusableThreadingHTTPSServer,
    StaticIsolatedHandler,
)

WEB_DIR = Path(__file__).resolve().parent


class QuietHandler(StaticIsolatedHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


class TestServeLanSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        handler_cls = functools.partial(QuietHandler, directory=str(WEB_DIR))
        cls.server = ReusableThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2.0)

    def _request(
        self,
        method: str,
        raw_target: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        try:
            conn.request(method, raw_target, body=body, headers=headers or {})
            resp = conn.getresponse()
            resp.read()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}
        finally:
            conn.close()

    def test_blocks_ntfs_trailing_dot_and_space_bypasses(self) -> None:
        for path in (
            "/certs./telkutaga.key.",
            "/certs%20/telkutaga.key%20",
            "/certs/telkutaga.key",
            "/CERTS./foo.crt.",
            "/foo.key.",
            "/foo.pem.",
            "/foo.pfx.",
            "/foo.p12.",
            "/client_logs.jsonl",
            "/client_logs.jsonl.",
            "/client_logs.jsonl.1",
            "/serve_lan.py",
            "/serve_lan.py.",
            "/serve_lan.py%20",
        ):
            with self.subTest(path=path):
                self.assertEqual(self._request("GET", path)[0], 403, f"GET {path} must be 403")
                self.assertEqual(self._request("HEAD", path)[0], 403, f"HEAD {path} must be 403")

    def test_blocks_ntfs_ads_colon_bypasses(self) -> None:
        for path in (
            "/serve_lan.py::$DATA",
            "/client_logs.jsonl::$DATA",
            "/custom.key::$DATA",
            "/certs/telkutaga.key::$DATA",
            "/index.html:hidden",
            "/serve_lan.py%3A%3A$DATA",
        ):
            with self.subTest(path=path):
                self.assertEqual(self._request("GET", path)[0], 403, f"GET {path} must be 403")
                self.assertEqual(self._request("HEAD", path)[0], 403, f"HEAD {path} must be 403")

    def test_blocks_fragment_and_query_bypasses(self) -> None:
        for path in (
            "/foo.key#x",
            "/foo.key?v=1",
            "/certs/telkutaga.key#frag",
            "/certs./telkutaga.key.#frag",
            "/serve_lan.py#x",
            "/client_logs.jsonl#x",
        ):
            with self.subTest(path=path):
                self.assertEqual(self._request("GET", path)[0], 403, f"GET {path} must be 403")

    def test_blocks_parent_traversal(self) -> None:
        for path in ("/../AGENTS.md", "/..%2fAGENTS.md"):
            with self.subTest(path=path):
                status, _ = self._request("GET", path)
                self.assertIn(status, (403, 404), f"GET {path} must be blocked (got {status})")

    def test_blocks_directory_listing(self) -> None:
        for path in ("/wasm/", "/models/"):
            if (WEB_DIR / path.strip("/")).is_dir():
                with self.subTest(path=path):
                    self.assertEqual(self._request("GET", path)[0], 403, f"Dir listing {path} must be 403")

    def test_caches_onnx_wasm_and_data_shards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "weights.onnx.data").write_bytes(b"1234")
            handler_cls = functools.partial(QuietHandler, directory=str(p))
            srv = ReusableThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                conn.request("GET", "/weights.onnx.data")
                resp = conn.getresponse()
                resp.read()
                cc = resp.getheader("Cache-Control")
                conn.close()
                self.assertEqual(resp.status, 200)
                self.assertEqual(cc, "public, max-age=3600")
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)

    def test_log_endpoint_origin_antispoof_sanitize_rotate_and_ratelimit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "client_logs.jsonl"
            serve_lan._LOG_RATE_BUCKETS.clear()
            with (
                mock.patch.object(serve_lan, "_CLIENT_LOG_PATH", log_path),
                mock.patch.object(serve_lan, "_MAX_LOG_BYTES", 200),
                mock.patch.object(serve_lan, "_LOG_RATE_LIMIT_MAX", 3),
            ):
                # Cross-origin Origin rejected
                st, _ = self._request(
                    "POST",
                    "/__log",
                    body=b'{"msg":"hi"}',
                    headers={"Origin": "https://evil.example", "Content-Type": "application/json"},
                )
                self.assertEqual(st, 403)

                # Cross-site Sec-Fetch-Site rejected
                st, _ = self._request(
                    "POST",
                    "/__log",
                    body=b'{"msg":"hi"}',
                    headers={"Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"},
                )
                self.assertEqual(st, 403)

                # Same-origin accepted, server ts/ip cannot be spoofed, control chars stripped on stdout
                spoof_body = json.dumps({
                    "ts": "1999-01-01T00:00:00Z",
                    "ip": "8.8.8.8",
                    "level": "warn\r\nFAKE",
                    "src": "ui\x1b[31m",
                    "msg": "line1\nline2\x00" + "x" * 180,
                }).encode("utf-8")
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    st1, _ = self._request(
                        "POST",
                        "/__log",
                        body=spoof_body,
                        headers={
                            "Origin": f"http://127.0.0.1:{self.port}",
                            "Sec-Fetch-Site": "same-origin",
                            "Content-Type": "application/json",
                        },
                    )
                self.assertEqual(st1, 204)
                printed = buf.getvalue()
                self.assertNotIn("\x1b", printed)
                self.assertNotIn("\x00", printed)
                self.assertEqual(len(printed.strip().splitlines()), 1)

                rec = json.loads(log_path.read_text(encoding="utf-8").strip())
                self.assertEqual(rec["ip"], "127.0.0.1")
                self.assertNotEqual(rec["ts"], "1999-01-01T00:00:00Z")

                # Second post triggers rotation since file >= 200 bytes
                st2, _ = self._request(
                    "POST",
                    "/__log",
                    body=b'{"msg":"second"}',
                    headers={"Origin": f"http://127.0.0.1:{self.port}", "Content-Type": "application/json"},
                )
                self.assertEqual(st2, 204)
                rotated = log_path.with_name(log_path.name + ".1")
                self.assertTrue(rotated.exists(), "Log file should rotate to .1 at _MAX_LOG_BYTES")

                # Third post allowed (limit=3), fourth rate-limited (429)
                st3, _ = self._request("POST", "/__log", body=b'{"msg":"third"}')
                st4, _ = self._request("POST", "/__log", body=b'{"msg":"fourth"}')
                self.assertEqual(st3, 204)
                self.assertEqual(st4, 429)
            serve_lan._LOG_RATE_BUCKETS.clear()

    def test_https_server_wraps_per_connection_in_worker_thread(self) -> None:
        fake_ctx = mock.MagicMock()
        fake_conn = mock.MagicMock()
        fake_tls = mock.MagicMock()
        fake_ctx.wrap_socket.return_value = fake_tls

        srv = ReusableThreadingHTTPSServer(
            ("127.0.0.1", 0),
            QuietHandler,
            ssl_context=fake_ctx,
            handshake_timeout=10.0,
        )
        try:
            # Listening socket is NOT wrapped synchronously in __init__
            fake_ctx.wrap_socket.assert_not_called()
            with (
                mock.patch.object(srv, "finish_request") as finish_mock,
                mock.patch.object(srv, "shutdown_request") as shutdown_mock,
            ):
                srv.process_request_thread(fake_conn, ("127.0.0.1", 55555))
                fake_conn.settimeout.assert_called_once_with(10.0)
                fake_ctx.wrap_socket.assert_called_once_with(fake_conn, server_side=True)
                finish_mock.assert_called_once_with(fake_tls, ("127.0.0.1", 55555))
                shutdown_mock.assert_called_once_with(fake_tls)
        finally:
            srv.server_close()

    def test_allows_normal_static_asset(self) -> None:
        self.assertEqual(self._request("GET", "/index.html")[0], 200)
        self.assertEqual(self._request("HEAD", "/index.html")[0], 200)

    def test_round2_timeout_origin_no_host_and_error_cache_control(self) -> None:
        # 1. Socket timeout configured on handler
        self.assertEqual(StaticIsolatedHandler.timeout, 30.0)

        # 2. Missing .onnx returns 404 with Cache-Control: no-cache (never public, max-age=3600)
        status, headers = self._request("GET", "/does_not_exist_r2.onnx")
        self.assertEqual(status, 404)
        self.assertEqual(headers.get("cache-control"), "no-cache")

        # 3. Origin header with omitted Host is rejected by _is_same_origin_log_request
        dummy = QuietHandler.__new__(QuietHandler)
        dummy.headers = {"Origin": "http://evil.example"}
        self.assertFalse(dummy._is_same_origin_log_request())

    def test_task3_bin_bcmap_pfb_mime_and_cache_and_sw_exists(self) -> None:
        self.assertEqual(StaticIsolatedHandler.extensions_map.get(".bin"), "application/octet-stream")
        self.assertEqual(StaticIsolatedHandler.extensions_map.get(".bcmap"), "application/octet-stream")
        self.assertEqual(StaticIsolatedHandler.extensions_map.get(".pfb"), "application/octet-stream")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for fname in ("enc_weights.bin", "Adobe-GB1-UCS2.bcmap", "NimbusRoman.pfb"):
                (p / fname).write_bytes(b"ABCD")
            handler_cls = functools.partial(QuietHandler, directory=str(p))
            srv = ReusableThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                for fname in ("enc_weights.bin", "Adobe-GB1-UCS2.bcmap", "NimbusRoman.pfb"):
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                    conn.request("GET", f"/{fname}")
                    resp = conn.getresponse()
                    resp.read()
                    cc = resp.getheader("Cache-Control")
                    ct = resp.getheader("Content-Type")
                    conn.close()
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(cc, "public, max-age=3600")
                    self.assertEqual(ct, "application/octet-stream")
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)

        sw_path = WEB_DIR / "sw.js"
        self.assertTrue(sw_path.exists(), "web/sw.js must exist for offline PWA support")
        sw_text = sw_path.read_text(encoding="utf-8")
        self.assertIn("/models/", sw_text)
        self.assertIn("Cross-Origin-Opener-Policy", sw_text)
        self.assertIn("Cross-Origin-Embedder-Policy", sw_text)
        self.assertIn("Cross-Origin-Resource-Policy", sw_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)

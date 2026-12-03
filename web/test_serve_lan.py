#!/usr/bin/env python3
"""Security unit tests for web/serve_lan.py path canonicalization & blocklist."""

from __future__ import annotations

import functools
import http.client
import threading
import unittest
from pathlib import Path

from serve_lan import ReusableThreadingHTTPServer, StaticIsolatedHandler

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

    def _request(self, method: str, raw_target: str) -> int:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        try:
            conn.request(method, raw_target)
            resp = conn.getresponse()
            resp.read()
            return resp.status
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
            "/serve_lan.py",
            "/serve_lan.py.",
            "/serve_lan.py%20",
        ):
            with self.subTest(path=path):
                self.assertEqual(self._request("GET", path), 403, f"GET {path} must be 403")
                self.assertEqual(self._request("HEAD", path), 403, f"HEAD {path} must be 403")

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
                self.assertEqual(self._request("GET", path), 403, f"GET {path} must be 403")

    def test_blocks_parent_traversal(self) -> None:
        for path in ("/../AGENTS.md", "/..%2fAGENTS.md"):
            with self.subTest(path=path):
                status = self._request("GET", path)
                self.assertIn(status, (403, 404), f"GET {path} must be blocked (got {status})")

    def test_allows_normal_static_asset(self) -> None:
        self.assertEqual(self._request("GET", "/index.html"), 200)
        self.assertEqual(self._request("HEAD", "/index.html"), 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)

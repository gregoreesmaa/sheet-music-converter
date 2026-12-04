#!/usr/bin/env python3
"""Distributed SQLite WAL Deduplication Ledger for 10-Agent HW Harvesting Fleet (HWFleet-01..10).

Prevents duplicate manuscript/page downloads across parallel archives (RISM, BSB, SLUB,
e-manuscripta, Polona, IA, Wikimedia, ONB, LoC, Gallica-EXCLUDED) via atomic SQLite
WAL transactions (`busy_timeout=30000`, `BEGIN IMMEDIATE`) checking:
  1. Pre-download skip: `has_url(url_hash)` & `has_work(source_work_id)`
  2. Post-download atomic claim: `try_claim_page(...)` rejecting exact `sha256`,
     exact `url_hash`, OR exact `dhash` (`hamming == 0` cross-archive scan dedup!)
  3. Disk safety guard: `check_disk_guard(min_free_gb=55.0)`
  4. Live telemetry: `get_fleet_stats()` (total GB, per-agent GB, era counts)

0 bytes on C:. Default DB: `D:\\tmp\\mega_corpus_200gb\\unlabeled_hw\\global_ledger.sqlite`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image, ImageOps

DEFAULT_DB = pathlib.Path(r"D:\tmp\mega_corpus_200gb\unlabeled_hw\global_ledger.sqlite")

PRESEED_SOURCES: List[Tuple[str, pathlib.Path, str]] = [
    ("mega_unlabeled_hw", pathlib.Path(r"D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest.jsonl"), "image"),
    ("hw_corpus_20c21c", pathlib.Path(r"D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl"), "image_path"),
    ("unlabeled_rism_hw", pathlib.Path(r"D:\tmp\unlabeled-10k-real\rism_hw\manifest.jsonl"), "image_path"),
    ("unlabeled_intl_hw", pathlib.Path(r"D:\tmp\unlabeled-10k-real\intl_hw\manifest.jsonl"), "image_path"),
    ("hw_corpus_50k", pathlib.Path(r"D:\tmp\hw-corpus-50k\verified_hw_index.jsonl"), "path"),
]


def norm_title(title: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(title or "").lower())).strip()


def make_url_hash(url: str) -> str:
    return hashlib.sha256(str(url or "").strip().encode("utf-8")).hexdigest()


def compute_dhash_hex(img_or_bytes: Union[pathlib.Path, str, bytes, Image.Image]) -> str:
    """Compute a 64-bit horizontal difference hash (16-char lowercase hex)."""
    if isinstance(img_or_bytes, Image.Image):
        im = img_or_bytes
        close_im = False
    elif isinstance(img_or_bytes, (bytes, bytearray)):
        im = Image.open(io.BytesIO(img_or_bytes))
        close_im = True
    else:
        im = Image.open(img_or_bytes)
        close_im = True
    try:
        g = ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        px = list(g.getdata())
    finally:
        if close_im:
            im.close()
    bits = 0
    for row in range(8):
        off = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if px[off + col] > px[off + col + 1] else 0)
    return f"{bits:016x}"


def check_disk_guard(drive: str = "D:\\", min_free_gb: float = 55.0) -> bool:
    """Return True iff free disk space on `drive` is >= `min_free_gb`."""
    _total, _used, free = shutil.disk_usage(drive)
    return (free / (1024.0 ** 3)) >= float(min_free_gb)


class HWFleetLedger:
    """Process-safe SQLite WAL ledger shared across HWFleet-01..10."""

    def __init__(self, db_path: Union[pathlib.Path, str] = DEFAULT_DB, busy_timeout_ms: int = 30000) -> None:
        self.db_path = pathlib.Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.busy_timeout_ms = int(busy_timeout_ms)
        self.conn = sqlite3.connect(
            str(self.db_path),
            timeout=max(5.0, busy_timeout_ms / 1000.0),
            isolation_level=None,  # explicit BEGIN IMMEDIATE for multi-process atomicity
        )
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA synchronous = NORMAL;")
        self.conn.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms};")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS pages (
                sha256 TEXT PRIMARY KEY,
                dhash TEXT,
                url_hash TEXT UNIQUE,
                source_work_id TEXT,
                page_idx INTEGER,
                agent_id TEXT,
                source_repo TEXT,
                era TEXT,
                license_spdx TEXT,
                bytes INTEGER,
                rel_path TEXT,
                created_utc TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_pages_dhash ON pages(dhash);
            CREATE INDEX IF NOT EXISTS idx_pages_work ON pages(source_work_id);
            CREATE INDEX IF NOT EXISTS idx_pages_agent ON pages(agent_id);

            CREATE TABLE IF NOT EXISTS works (
                source_work_id TEXT PRIMARY KEY,
                agent_id TEXT,
                composer TEXT,
                title_norm TEXT,
                n_pages INTEGER,
                bytes INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_works_title ON works(title_norm);
            """
        )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "HWFleetLedger":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def has_url(self, url_hash_val: str) -> bool:
        if not url_hash_val:
            return False
        row = self.conn.execute("SELECT 1 FROM pages WHERE url_hash = ? LIMIT 1", (url_hash_val,)).fetchone()
        return row is not None

    def has_work(self, source_work_id: str) -> bool:
        if not source_work_id:
            return False
        row = self.conn.execute("SELECT 1 FROM works WHERE source_work_id = ? LIMIT 1", (source_work_id,)).fetchone()
        return row is not None

    def try_claim_work(
        self,
        source_work_id: str,
        agent_id: str,
        composer: str = "",
        title_norm: str = "",
        n_pages: int = 0,
        n_bytes: int = 0,
    ) -> bool:
        """Atomically claim a manuscript work_id before downloading its folios."""
        if not source_work_id:
            return False
        cur = self.conn.cursor()
        try:
            cur.execute("BEGIN IMMEDIATE")
            if cur.execute("SELECT 1 FROM works WHERE source_work_id = ?", (source_work_id,)).fetchone():
                cur.execute("ROLLBACK")
                return False
            cur.execute(
                "INSERT INTO works (source_work_id, agent_id, composer, title_norm, n_pages, bytes) VALUES (?, ?, ?, ?, ?, ?)",
                (source_work_id, agent_id, composer, norm_title(title_norm), int(n_pages), int(n_bytes)),
            )
            cur.execute("COMMIT")
            return True
        except Exception:
            try:
                cur.execute("ROLLBACK")
            except Exception:
                pass
            raise

    def try_claim_page(
        self,
        sha256: str,
        dhash: str,
        url_hash: Optional[str],
        source_work_id: str,
        page_idx: int,
        agent_id: str,
        source_repo: str,
        era: str,
        license_spdx: str,
        n_bytes: int,
        rel_path: str,
        *,
        composer: str = "",
        title_norm: str = "",
    ) -> Tuple[bool, str]:
        """Atomically claim a downloaded page; reject exact sha256, url_hash, or dhash collision."""
        sha = str(sha256 or "").strip().lower()
        dh = str(dhash or "").strip().lower()
        uh = str(url_hash).strip().lower() if url_hash else None
        if not sha:
            return False, "empty_sha256"

        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cur = self.conn.cursor()
        try:
            cur.execute("BEGIN IMMEDIATE")
            if cur.execute("SELECT 1 FROM pages WHERE sha256 = ? LIMIT 1", (sha,)).fetchone():
                cur.execute("ROLLBACK")
                return False, "dup_sha256"
            if uh and cur.execute("SELECT 1 FROM pages WHERE url_hash = ? LIMIT 1", (uh,)).fetchone():
                cur.execute("ROLLBACK")
                return False, "dup_url_hash"
            if dh and cur.execute("SELECT 1 FROM pages WHERE dhash = ? LIMIT 1", (dh,)).fetchone():
                cur.execute("ROLLBACK")
                return False, "dup_dhash"

            cur.execute(
                "INSERT INTO pages (sha256, dhash, url_hash, source_work_id, page_idx, agent_id, source_repo, era, license_spdx, bytes, rel_path, created_utc) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (sha, dh, uh, source_work_id, int(page_idx), agent_id, source_repo, era, license_spdx, int(n_bytes), rel_path, now_utc),
            )
            if source_work_id:
                cur.execute(
                    "INSERT INTO works (source_work_id, agent_id, composer, title_norm, n_pages, bytes) "
                    "VALUES (?, ?, ?, ?, 1, ?) "
                    "ON CONFLICT(source_work_id) DO UPDATE SET n_pages = n_pages + 1, bytes = bytes + excluded.bytes",
                    (source_work_id, agent_id, composer, norm_title(title_norm), int(n_bytes)),
                )
            cur.execute("COMMIT")
            return True, "claimed"
        except sqlite3.IntegrityError as exc:
            try:
                cur.execute("ROLLBACK")
            except Exception:
                pass
            msg = str(exc).lower()
            if "url_hash" in msg:
                return False, "dup_url_hash"
            return False, "dup_sha256"
        except Exception:
            try:
                cur.execute("ROLLBACK")
            except Exception:
                pass
            raise

    def get_fleet_stats(self, drive: str = "D:\\", min_free_gb: float = 55.0) -> Dict[str, Any]:
        cur = self.conn.cursor()
        tot_pages, tot_bytes = cur.execute("SELECT COUNT(*), COALESCE(SUM(bytes), 0) FROM pages").fetchone()
        tot_works = cur.execute("SELECT COUNT(*) FROM works").fetchone()[0]
        by_agent = {
            str(r[0]): {"pages": int(r[1]), "gb": round(float(r[2]) / (1024.0 ** 3), 3)}
            for r in cur.execute("SELECT agent_id, COUNT(*), COALESCE(SUM(bytes), 0) FROM pages GROUP BY agent_id ORDER BY COUNT(*) DESC")
        }
        by_era = {
            str(r[0]): int(r[1])
            for r in cur.execute("SELECT era, COUNT(*) FROM pages GROUP BY era ORDER BY COUNT(*) DESC")
        }
        by_repo = {
            str(r[0]): int(r[1])
            for r in cur.execute("SELECT source_repo, COUNT(*) FROM pages GROUP BY source_repo ORDER BY COUNT(*) DESC LIMIT 20")
        }
        _t, _u, free = shutil.disk_usage(drive)
        free_gb = round(free / (1024.0 ** 3), 2)
        return {
            "total_pages": int(tot_pages),
            "total_works": int(tot_works),
            "total_gb": round(float(tot_bytes) / (1024.0 ** 3), 3),
            "by_agent": by_agent,
            "by_era": by_era,
            "by_source_repo": by_repo,
            "disk_free_gb": free_gb,
            "disk_guard_ok": free_gb >= float(min_free_gb),
        }


def preseed_ledger(db_path: pathlib.Path = DEFAULT_DB) -> Dict[str, Any]:
    """Pre-seed global_ledger.sqlite from all existing clean HW manifests on disk."""
    t0 = time.time()
    ledger = HWFleetLedger(db_path)
    cur = ledger.conn.cursor()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    per_source: Dict[str, int] = {}
    skipped_dup = 0
    cur.execute("BEGIN IMMEDIATE")
    try:
        for tag, mp, img_key in PRESEED_SOURCES:
            if not mp.is_file():
                continue
            added = 0
            with mp.open("r", encoding="utf-8") as f:
                for idx_l, line in enumerate(f):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    img_s = str(r.get(img_key) or r.get("image") or r.get("image_path") or r.get("path") or "").strip()
                    if not img_s:
                        continue
                    sha = str(r.get("sha256") or "").strip().lower()
                    if not sha:
                        # Fast deterministic path-based key if file hash not recorded in legacy index
                        p = pathlib.Path(img_s)
                        if p.is_file() and p.stat().st_size < 25_000_000 and tag != "hw_corpus_50k":
                            sha = hashlib.sha256(p.read_bytes()).hexdigest()
                        else:
                            sha = "path:" + hashlib.sha256(img_s.lower().encode("utf-8")).hexdigest()
                    dh = str(r.get("dhash_hex") or r.get("dhash") or "").strip().lower()
                    url_s = str(r.get("download_url") or r.get("source_url") or "").strip()
                    uh = make_url_hash(url_s) if url_s else None
                    wid = str(r.get("work_id") or r.get("item_id") or f"{tag}:{pathlib.Path(img_s).stem}")
                    era = str(r.get("era") or "unknown")
                    lic = str(r.get("license_spdx") or r.get("license") or "PDM-1.0")
                    src = str(r.get("source_repo") or r.get("source") or tag)
                    n_bytes = int(r.get("file_bytes") or r.get("bytes") or 0)
                    if n_bytes == 0:
                        p = pathlib.Path(img_s)
                        if p.is_file():
                            n_bytes = p.stat().st_size
                    page_idx = int(r.get("page_idx") or r.get("folio_idx") or idx_l)

                    try:
                        cur.execute(
                            "INSERT OR IGNORE INTO pages (sha256, dhash, url_hash, source_work_id, page_idx, agent_id, source_repo, era, license_spdx, bytes, rel_path, created_utc) "
                            "VALUES (?, ?, ?, ?, ?, 'preseeded', ?, ?, ?, ?, ?, ?)",
                            (sha, dh, uh, wid, page_idx, src, era, lic, n_bytes, img_s.replace("\\", "/"), now_utc),
                        )
                        if cur.rowcount > 0:
                            added += 1
                            cur.execute(
                                "INSERT INTO works (source_work_id, agent_id, composer, title_norm, n_pages, bytes) "
                                "VALUES (?, 'preseeded', ?, ?, 1, ?) "
                                "ON CONFLICT(source_work_id) DO UPDATE SET n_pages = n_pages + 1, bytes = bytes + excluded.bytes",
                                (wid, str(r.get("composer") or r.get("creator") or ""), norm_title(str(r.get("title") or "")), n_bytes),
                            )
                        else:
                            skipped_dup += 1
                    except sqlite3.IntegrityError:
                        skipped_dup += 1
            per_source[tag] = added
            print(f"[PRESEED] {tag:22s}: +{added:6d} rows", flush=True)
        cur.execute("COMMIT")
    except Exception:
        cur.execute("ROLLBACK")
        ledger.close()
        raise

    stats = ledger.get_fleet_stats()
    stats["preseed_by_source"] = per_source
    stats["preseed_skipped_dup"] = skipped_dup
    stats["elapsed_s"] = round(time.time() - t0, 1)
    ledger.close()
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="HWFleet-01..10 Shared SQLite WAL Deduplication Ledger.")
    ap.add_argument("--db", type=pathlib.Path, default=DEFAULT_DB)
    ap.add_argument("--preseed", action="store_true", help="Pre-seed ledger from all existing HW pools on D:\\tmp")
    ap.add_argument("--stats", action="store_true", help="Print live fleet stats JSON")
    args = ap.parse_args()

    if args.preseed:
        stats = preseed_ledger(args.db)
        print(json.dumps(stats, indent=2))
        return 0
    with HWFleetLedger(args.db) as ledger:
        print(json.dumps(ledger.get_fleet_stats(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

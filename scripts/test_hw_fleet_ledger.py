"""Unit tests for scripts/hw_fleet_ledger.py (10-agent WAL deduplication ledger)."""
from __future__ import annotations

import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import hw_fleet_ledger as hfl  # type: ignore


def test_claim_dedup_sha256_url_hash_and_dhash(tmp_path: pathlib.Path) -> None:
    db = tmp_path / "global_ledger.sqlite"
    with hfl.HWFleetLedger(db) as ledger:
        u1 = hfl.make_url_hash("https://archive.org/item/a/p1.jpg")
        assert ledger.has_url(u1) is False
        assert ledger.has_work("work_A") is False

        ok, reason = ledger.try_claim_page(
            sha256="aaa111", dhash="0123456789abcdef", url_hash=u1,
            source_work_id="work_A", page_idx=1, agent_id="HWFleet-01",
            source_repo="rism_bsb", era="19c", license_spdx="PDM-1.0",
            n_bytes=500_000, rel_path="rism_bsb/work_A/p1.jpg",
            composer="Chopin", title_norm="Nocturne Op. 9",
        )
        assert ok is True and reason == "claimed"
        assert ledger.has_url(u1) is True
        assert ledger.has_work("work_A") is True

        # Exact sha256 collision rejected
        ok2, r2 = ledger.try_claim_page(
            sha256="aaa111", dhash="ffffffffffffffff", url_hash=hfl.make_url_hash("https://other/x.jpg"),
            source_work_id="work_B", page_idx=1, agent_id="HWFleet-02",
            source_repo="ia", era="19c", license_spdx="PDM-1.0", n_bytes=500_000, rel_path="ia/x.jpg",
        )
        assert ok2 is False and r2 == "dup_sha256"

        # Exact url_hash collision rejected
        ok3, r3 = ledger.try_claim_page(
            sha256="bbb222", dhash="ffffffffffffffff", url_hash=u1,
            source_work_id="work_B", page_idx=1, agent_id="HWFleet-02",
            source_repo="ia", era="19c", license_spdx="PDM-1.0", n_bytes=500_000, rel_path="ia/x.jpg",
        )
        assert ok3 is False and r3 == "dup_url_hash"

        # Exact dhash collision across different archive/sha/url rejected!
        ok4, r4 = ledger.try_claim_page(
            sha256="ccc333", dhash="0123456789abcdef", url_hash=hfl.make_url_hash("https://wikimedia/scan.jpg"),
            source_work_id="work_C", page_idx=1, agent_id="HWFleet-03",
            source_repo="wikimedia", era="19c", license_spdx="PDM-1.0", n_bytes=480_000, rel_path="wm/scan.jpg",
        )
        assert ok4 is False and r4 == "dup_dhash"

        stats = ledger.get_fleet_stats(drive="D:\\", min_free_gb=1.0)
        assert stats["total_pages"] == 1
        assert stats["total_works"] == 1
        assert stats["by_agent"]["HWFleet-01"]["pages"] == 1
        assert stats["disk_guard_ok"] is True


def test_concurrent_10_agents_claim_atomicity(tmp_path: pathlib.Path) -> None:
    db = tmp_path / "concurrent_ledger.sqlite"
    # Initialize schema first
    with hfl.HWFleetLedger(db):
        pass

    def _worker(agent_num: int) -> Tuple[bool, str]:
        with hfl.HWFleetLedger(db) as lg:
            return lg.try_claim_page(
                sha256="same_sha_race", dhash="1122334455667788",
                url_hash=hfl.make_url_hash(f"https://mirror-{agent_num}/p1.jpg"),
                source_work_id=f"w_{agent_num}", page_idx=1, agent_id=f"HWFleet-{agent_num:02d}",
                source_repo="rism", era="20c_21c", license_spdx="PDM-1.0", n_bytes=100_000, rel_path="p1.jpg",
            )

    with ThreadPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(_worker, range(1, 11)))

    claimed = [r for r in results if r[0] is True]
    rejected = [r for r in results if r[0] is False]
    assert len(claimed) == 1
    assert len(rejected) == 9


def test_dhash_helper_and_disk_guard(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "img.jpg"
    Image.new("RGB", (64, 64), (200, 180, 150)).save(p)
    dh = hfl.compute_dhash_hex(p)
    assert len(dh) == 16
    assert hfl.check_disk_guard("D:\\", min_free_gb=1.0) is True

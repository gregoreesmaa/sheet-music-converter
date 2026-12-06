"""Unit tests for tmp-train/mvd/prepare_pre_engraved_l8_pool.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import prepare_pre_engraved_l8_pool as prep  # noqa: E402


def _make_row(idx: int, **overrides: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "image": f"D:/tmp/fake/{overrides.get('source', 'polona_pl')}/work_{idx // 5}/p{idx + 10:04d}.jpg",
        "source": "polona_pl",
        "source_repo": "Polona / National Library of Poland (PL-Wn)",
        "work_id": f"work_{idx // 5}",
        "page_idx": idx % 5 + 10,
        "license": "PDM-1.0",
        "license_spdx": "PDM-1.0",
        "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
        "rights_statement_raw": "PDM 1.0",
        "commercial_use_allowed": True,
        "composer": f"Composer {idx % 30}",
        "composer_death_year": 1890,
        "era": "19c",
        "orientation": "portrait" if idx % 3 else "landscape",
        "n_staves": (idx % 6) + 1,
        "domain": "pre_engraved",
        "sha256": f"{idx:064x}",
        "dhash": f"{(idx + 1) * 0x101010101:016x}"[-16:],
        "title": f"Sonata No {idx}",
    }
    row.update(overrides)
    return row


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_license_and_quarantine_gate_strict() -> None:
    # Allowed commercial licenses
    for lic in ("PDM-1.0", "CC0-1.0", "CC-BY-4.0", "MIT", "Apache-2.0"):
        ok, reason, canon, used_spdx = prep.validate_row_license_and_quarantine(
            _make_row(1, license=lic, license_spdx=lic)
        )
        assert ok, f"expected {lic} to pass, got {reason}"
        assert canon == lic
        assert not used_spdx

    # Reject unk / missing both license & license_spdx
    for bad in ("unk", "unknown", "", None):
        ok, reason, _, _ = prep.validate_row_license_and_quarantine(
            _make_row(2, license=bad, license_spdx=bad)
        )
        assert not ok and reason == "unknown_or_disallowed_license"

    # Reject CC-BY-NC, All Rights Reserved, commercial_use_allowed=False
    ok, reason, _, _ = prep.validate_row_license_and_quarantine(
        _make_row(3, license="CC-BY-NC-4.0", license_spdx="CC-BY-NC-4.0")
    )
    assert not ok and reason == "blocked_license"

    ok, reason, _, _ = prep.validate_row_license_and_quarantine(
        _make_row(4, rights_statement_raw="All Rights Reserved")
    )
    assert not ok and reason == "blocked_license"

    ok, reason, _, _ = prep.validate_row_license_and_quarantine(
        _make_row(5, commercial_use_allowed=False)
    )
    assert not ok and reason == "commercial_use_disallowed"

    # Reject quarantine sources (cvc-muscima, Gallica, DoReMi, openewld without death<=1950)
    for bad_src in ("cvc-muscima", "https://gallica.bnf.fr/ark:/12148/btv1b1234", "doremi_v1"):
        ok, reason, _, _ = prep.validate_row_license_and_quarantine(
            _make_row(6, source_url=bad_src)
        )
        assert not ok and reason == "quarantine"

    ok, reason, _, _ = prep.validate_row_license_and_quarantine(
        _make_row(7, source="openewld", composer_death_year=1965)
    )
    assert not ok and reason == "quarantine"

    # 20c PD gate: PDM-1.0 with death > 1950 rejected; CC-BY-4.0 with death > 1950 allowed
    ok, reason, _, _ = prep.validate_row_license_and_quarantine(
        _make_row(8, license="PDM-1.0", license_spdx="PDM-1.0", composer_death_year=1960)
    )
    assert not ok and reason == "death_year_gt_1950"

    ok, reason, canon, _ = prep.validate_row_license_and_quarantine(
        _make_row(9, license="CC-BY-4.0", license_spdx="CC-BY-4.0", composer_death_year=1975)
    )
    assert ok and canon == "CC-BY-4.0"

    # Regression: benign tos_audit_note mentioning "Gallica" excluded and
    # LoC "No known copyright restrictions" must NOT trigger false-positive rejections.
    ok, reason, canon, _ = prep.validate_row_license_and_quarantine(
        _make_row(
            10,
            source="wikimedia_commons",
            tos_audit_note="Verified Wikimedia Commons: all CC-BY-NC / Gallica excluded",
            rights_statement_raw="No known copyright restrictions; PDM-1.0",
        )
    )
    assert ok and reason == "ok" and canon == "PDM-1.0"


def test_verified_spdx_fallback_and_explicit_flag() -> None:
    wien_row = _make_row(
        10,
        source="wienbibliothek",
        source_repo="Wienbibliothek im Rathaus — Vienna City Library (A-Wst)",
        license=None,
        license_spdx="PDM-1.0",
        license_url="https://creativecommons.org/publicdomain/mark/1.0/",
        rights_statement_raw="PDM 1.0",
        commercial_use_allowed=True,
    )
    ok, reason, canon, used_spdx = prep.validate_row_license_and_quarantine(wien_row)
    assert ok and reason == "ok" and canon == "PDM-1.0" and used_spdx

    # Strict explicit mode rejects missing row["license"]
    ok_strict, reason_strict, _, _ = prep.validate_row_license_and_quarantine(
        wien_row, require_explicit_license_field=True
    )
    assert not ok_strict and reason_strict == "unknown_or_disallowed_license"

    # Unverified fallback (missing commercial_use_allowed=True or missing rights/url) is rejected
    unverified = dict(wien_row, commercial_use_allowed=None)
    ok_unv, reason_unv, _, _ = prep.validate_row_license_and_quarantine(unverified)
    assert not ok_unv and reason_unv == "unknown_or_disallowed_license"

    no_evidence = dict(wien_row, license_url="", rights_statement_raw="")
    ok_ne, reason_ne, _, _ = prep.validate_row_license_and_quarantine(no_evidence)
    assert not ok_ne and reason_ne == "unknown_or_disallowed_license"


def test_eval_blocklist_vault60_and_dedup(tmp_path: Path) -> None:
    vault_bl = {
        "page_ids": ["vault-als-01"],
        "work_ids": ["vault_secret_work"],
        "manuscript_ids": [],
        "image_stems": ["secret-stem-99"],
        "composer_titles": ["johann-sebastian-bach--bach-wtc-bwv-846-prelude"],
        "image_sha256s": ["a" * 64],
        "source_sha256s": [],
        "gt_sha256s": [],
        "image_phashes": ["0101010301030f0f"],
    }
    v60_path = tmp_path / "vault60.json"
    v60_path.write_text(json.dumps(vault_bl), encoding="utf-8")

    rows = [
        _make_row(1, source="internet_archive", work_id="clean_w1"),
        # Duplicate image path of row 1
        _make_row(1, source="internet_archive", work_id="clean_w1", sha256="b" * 64, dhash="f0f0f0f0f0f0f0f0"),
        # Duplicate sha256 of row 1
        _make_row(2, source="internet_archive", work_id="clean_w2", sha256=f"{1:064x}"),
        # EvalBlocklist hit (mozart-k458)
        _make_row(3, source="internet_archive", work_id="mozart-k458-p1", title="Mozart K458"),
        # Vault-60 SHA-256 hit
        _make_row(4, source="internet_archive", work_id="clean_w4", sha256="a" * 64),
        # Vault-60 pHash hit (Hamming distance 1 from 0101010301030f0f)
        _make_row(5, source="internet_archive", work_id="clean_w5", dhash="0101010301030f0e"),
        # Vault-60 composer+title hit
        _make_row(
            6,
            source="internet_archive",
            work_id="clean_w6",
            composer="Johann Sebastian Bach",
            title="Bach WTC BWV 846 Prelude",
        ),
        # Vault-60 work_id hit
        _make_row(7, source="internet_archive", work_id="vault_secret_work"),
        # Clean second row
        _make_row(8, source="mzk_czech_hw", work_id="clean_w8"),
    ]
    in_path = tmp_path / "in.jsonl"
    out_path = tmp_path / "out.jsonl"
    sum_path = tmp_path / "summary.json"
    _write_jsonl(in_path, rows)

    summary = prep.build_pre_engraved_l8_pool(
        in_path,
        out_path,
        sum_path,
        max_per_source=100,
        vault60_blocklist_path=v60_path,
    )
    assert summary["counts"]["final_kept"] == 2
    assert summary["eval_leakage_audit"]["vault60_dropped"] == 4
    assert summary["eval_leakage_audit"]["eval_blocklist_dropped"] == 1
    assert summary["eval_leakage_audit"]["post_filter_vault60_overlap"] == 0
    assert summary["eval_leakage_audit"]["post_filter_eval_overlap"] == 0
    assert summary["counts"]["drop_reasons"]["duplicate_image"] == 1
    assert summary["counts"]["drop_reasons"]["duplicate_sha256"] == 1


def test_house_balancing_and_determinism(tmp_path: Path) -> None:
    rows: List[Dict[str, Any]] = []
    # Oversized polona_pl: 120 rows across 12 works, multiple eras/orientations/tiers
    for i in range(120):
        rows.append(
            _make_row(
                i + 1,
                source="polona_pl",
                work_id=f"polona_w{i % 12}",
                era="19c" if i % 4 == 0 else ("<=18c" if i % 10 == 0 else "20c_21c"),
                orientation="landscape" if i % 4 == 0 else "portrait",
                n_staves=(i % 10) + 1,
            )
        )
    # Smaller distinct houses preserved in full
    small_houses = [
        ("internet_archive", 20),
        ("mzk_czech_hw", 15),
        ("wikimedia_commons", 12),
        ("alvin_se", 8),
        ("ub_frankfurt", 5),
        ("wienbibliothek", 4),
    ]
    idx = 1000
    for h, cnt in small_houses:
        for j in range(cnt):
            idx += 1
            extra = (
                {"license": None, "license_spdx": "PDM-1.0"}
                if h == "wienbibliothek"
                else {}
            )
            rows.append(
                _make_row(
                    idx,
                    source=h,
                    work_id=f"{h}_w{j // 2}",
                    **extra,
                )
            )
    # Also test BSB row with source=None mapped to bsb_munich
    idx += 1
    rows.append(
        _make_row(
            idx,
            source=None,
            source_repo="Bavarian State Library / BSB Munich MDZ (D-Mbs)",
            license=None,
            license_spdx="PDM-1.0",
            work_id="bsb_w1",
        )
    )

    v60_empty = tmp_path / "v60_empty.json"
    v60_empty.write_text(json.dumps({}), encoding="utf-8")

    in_path = tmp_path / "in.jsonl"
    out1 = tmp_path / "out1.jsonl"
    sum1 = tmp_path / "sum1.json"
    out2 = tmp_path / "out2.jsonl"
    sum2 = tmp_path / "sum2.json"
    _write_jsonl(in_path, rows)

    s1 = prep.build_pre_engraved_l8_pool(
        in_path,
        out1,
        sum1,
        max_per_source=30,
        max_composer_share=0.25,
        seed=42,
        vault60_blocklist_path=v60_empty,
    )
    s2 = prep.build_pre_engraved_l8_pool(
        in_path,
        out2,
        sum2,
        max_per_source=30,
        max_composer_share=0.25,
        seed=42,
        vault60_blocklist_path=v60_empty,
    )

    # Byte-identical determinism
    assert out1.read_bytes() == out2.read_bytes()

    # polona_pl capped at 30, all smaller houses 100% preserved
    hb = s1["house_breakdown_final"]
    assert hb["polona_pl"]["pages"] == 30
    assert hb["polona_pl"]["unique_works"] >= 10  # work-spread preserved
    for h, cnt in small_houses:
        assert hb[h]["pages"] == cnt
    assert hb["bsb_munich"]["pages"] == 1
    assert s1["counts"]["final_kept"] == 30 + sum(c for _, c in small_houses) + 1
    assert s1["license_audit"]["verified_via_license_spdx"] == 5
    assert s1["license_audit"]["post_filter_unknown_or_disallowed"] == 0

    # Verify every emitted row has canonical non-null license & house
    emitted = [json.loads(line) for line in out1.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(emitted) == s1["counts"]["final_kept"]
    assert all(r["license"] == "PDM-1.0" for r in emitted)
    assert all(bool(r["house"]) and bool(r["source"]) for r in emitted)
    assert all(r["domain"] == "pre_engraved" for r in emitted)


def test_max_per_work_and_composer_cap(tmp_path: Path) -> None:
    rows = [
        _make_row(i + 1, source="polona_pl", work_id="huge_work", composer="Same Composer")
        for i in range(40)
    ] + [
        _make_row(i + 100, source="internet_archive", work_id=f"w_{i}", composer=f"Other {i}")
        for i in range(40)
    ]
    v60_empty = tmp_path / "v60_empty.json"
    v60_empty.write_text(json.dumps({}), encoding="utf-8")

    in_path = tmp_path / "in.jsonl"
    out_path = tmp_path / "out.jsonl"
    sum_path = tmp_path / "sum.json"
    _write_jsonl(in_path, rows)

    summary = prep.build_pre_engraved_l8_pool(
        in_path,
        out_path,
        sum_path,
        max_per_source=100,
        max_per_work=10,
        max_composer_share=0.15,
        seed=7,
        vault60_blocklist_path=v60_empty,
    )
    assert summary["concentration_audit"]["max_work_pages"] <= 10
    assert summary["concentration_audit"]["max_known_composer_share"] <= 0.15

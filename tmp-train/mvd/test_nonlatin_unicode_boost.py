#!/usr/bin/env python3
"""Pytest suite for `build_nonlatin_unicode_boost.py`."""

from __future__ import annotations

import gzip
import json
import os
import pathlib
import shutil
import sys
import unicodedata
import xml.etree.ElementTree as ET

import pytest

# Keep any temp artifacts on D: (zero bytes on C:)
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import audit_hw_variance as ahv  # noqa: E402
import build_nonlatin_unicode_boost as bnu  # noqa: E402


def test_deterministic_xml_and_nfc_all_scripts() -> None:
    for sc in bnu.TARGET_SCRIPTS:
        x1, m1 = bnu.build_nonlatin_vocal_score(sc, 3, seed=42)
        x2, m2 = bnu.build_nonlatin_vocal_score(sc, 3, seed=42)
        assert x1 == x2
        assert m1 == m2
        assert unicodedata.is_normalized("NFC", x1)
        ET.fromstring(x1.encode("utf-8"))


def test_verify_rejects_nfd_text_span() -> None:
    nfd_str = unicodedata.normalize("NFD", "Café")
    sys_txt = f"<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar <sys_lyr> v=1 @0 {nfd_str} </text_span>"
    ok, _, err = bnu.verify_bekern_full_systems([sys_txt])
    assert not ok
    assert err is not None and "not_nfc" in err


def test_end_to_end_mini_build_roundtrip_nfc_and_schema() -> None:
    assert bnu.DEFAULT_ASER_BIN.is_file(), f"Missing {bnu.DEFAULT_ASER_BIN}"
    out_dir = pathlib.Path(r"D:\tmp\rerender_full\tmp\pytest_nonlatin_unicode_mini")
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)

    try:
        report = bnu.generate_nonlatin_unicode_boost(
            out_dir=out_dir,
            aser_bin=bnu.DEFAULT_ASER_BIN,
            count_cyrillic=8,
            count_greek=4,
            count_cjk=8,
            count_rtl=4,
            seed=12345,
            max_workers=4,
        )
        assert report["total_generated_scores"] == 24
        assert report["script_group_counts"] == {"cyrillic": 8, "greek": 4, "cjk": 8, "rtl": 4}
        assert report["oov_failures"] == 0
        assert report["fsa_failures"] == 0
        assert report["nfc_failures"] == 0
        assert report["roundtrip_failures"] == 0
        assert report["v3_schema_failures"] == 0
        assert report["bekern_full_non_full_count"] == 0

        for ch in bnu.TARGET_TYPOGRAPHY:
            assert report["typography_bekern_doc_counts"][ch] >= 1, f"Missing typography char {ch!r}"

        manifest_path = out_dir / "manifest.jsonl"
        assert manifest_path.is_file()
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 24

        for row in rows:
            assert ahv.validate_v3_row_schema(row) == []
            assert row["license"] == "CC0 1.0"
            assert row["bekern_version"] == "full"
            assert row["layer_mask"] == 15
            assert row["unicode_nfc"] is True
            gz_p = pathlib.Path(row["xml_sidecar_gz"])
            assert gz_p.is_file()
            raw_xml = gzip.decompress(gz_p.read_bytes()).decode("utf-8")
            assert "<score-partwise" in raw_xml
            assert unicodedata.is_normalized("NFC", raw_xml)

            sys_texts = [pathlib.Path(bp).read_text(encoding="utf-8").strip() for bp in row["bekerns"]]
            ok, _, err = bnu.verify_bekern_full_systems(sys_texts)
            assert ok, f"Verification failed: {err}"

        ahv_rep = ahv.audit_rows(
            rows,
            require_v3_schema=True,
            require_bekern_full=True,
            check_pixels=False,
            min_distribution_rows=20,
        )
        assert ahv_rep["unicode_nfc_audit"]["non_nfc_span_count"] == 0
        assert ahv_rep["nonlatin_script_coverage"]["script_counts"] == {
            "cyrillic": 8,
            "greek": 4,
            "cjk": 8,
            "rtl": 4,
        }
        assert "unicode_non_nfc_text_span" not in {b["code"] for b in ahv_rep["p0_blockers"]}
        assert "nonlatin_script_coverage" not in {w["code"] for w in ahv_rep["p1_warnings"]}
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def test_production_manifest_on_disk() -> None:
    manifest_path = bnu.DEFAULT_OUT_DIR / "manifest.jsonl"
    report_path = bnu.DEFAULT_OUT_DIR / "report.json"
    if not manifest_path.is_file():
        pytest.skip("Production manifest not generated yet")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["total_generated_scores"] == 240
    assert report["script_group_counts"] == {"cyrillic": 80, "greek": 40, "cjk": 80, "rtl": 40}
    assert report["oov_failures"] == 0
    assert report["fsa_failures"] == 0
    assert report["nfc_failures"] == 0
    assert report["roundtrip_failures"] == 0
    assert report["v3_schema_failures"] == 0
    assert report["bekern_full_non_full_count"] == 0
    for ch in bnu.TARGET_TYPOGRAPHY:
        assert report["typography_bekern_doc_counts"][ch] >= 20, f"Low typography doc count for {ch!r}"

    rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 240
    for row in rows:
        assert ahv.validate_v3_row_schema(row) == []
        assert row["license"] == "CC0 1.0"
        assert row["bekern_version"] == "full"
        assert row["layer_mask"] == 15

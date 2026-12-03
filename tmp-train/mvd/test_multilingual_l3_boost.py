#!/usr/bin/env python3
"""Pytest suite for Gap-T11 (`build_multilingual_l3_boost.py`)."""

from __future__ import annotations

import collections
import gzip
import json
import os
import pathlib
import sys
import xml.etree.ElementTree as ET

import pytest

# Keep any temp artifacts on D: (zero bytes on C:)
os.environ["TEMP"] = r"D:\tmp\rerender_full\tmp"
os.environ["TMP"] = r"D:\tmp\rerender_full\tmp"

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import audit_hw_variance as ahv  # noqa: E402
import bekern_full as bf  # noqa: E402
import build_multilingual_l3_boost as bml  # noqa: E402


def test_license_and_quarantine_filters() -> None:
    for ok in ("CC0-1.0", "PDM-1.0", "CC-BY-4.0", "MIT", "Apache-2.0", "PD", "Public Domain"):
        assert bml.is_permissive_license(ok), f"Expected permissive: {ok}"
    for bad in ("", "CC-BY-NC-4.0", "CC-BY-NC-SA", "All Rights Reserved", "ARR", "non-commercial", "gallica"):
        assert not bml.is_permissive_license(bad), f"Expected rejected: {bad}"

    for q in ("deb_001.mxl", "cvc-muscima/p1.xml", "openewld/song.mxl", "DoReMi/x.xml", "rism-pdm-hw-intl/a.xml"):
        assert bml.is_quarantined(q), f"Expected quarantined: {q}"
    assert not bml.is_quarantined(r"D:\tmp\hw_scale_100x\digital_scores_pd\bach_bwv_1.mxl")


def test_deterministic_xml_generation() -> None:
    x1, m1 = bml.build_vocal_multilingual_score(7, seed=42)
    x2, m2 = bml.build_vocal_multilingual_score(7, seed=42)
    assert x1 == x2
    assert m1 == m2
    ET.fromstring(x1.encode("utf-8"))

    fb1, fm1 = bml.build_baroque_continuo_score(13, seed=42)
    fb2, fm2 = bml.build_baroque_continuo_score(13, seed=42)
    assert fb1 == fb2
    assert fm1 == fm2
    ET.fromstring(fb1.encode("utf-8"))

    rt1, rm1 = bml.build_rehearsal_tempo_score(5, total_count=20, seed=42)
    rt2, rm2 = bml.build_rehearsal_tempo_score(5, total_count=20, seed=42)
    assert rt1 == rt2
    assert rm1 == rm2
    ET.fromstring(rt1.encode("utf-8"))


def test_rehearsal_mix_50_35_15() -> None:
    total = 150
    counts = collections.Counter()
    enclosures = collections.Counter()
    for i in range(total):
        xml_s, meta = bml.build_rehearsal_tempo_score(i, total_count=total, seed=20261203)
        counts[meta["reh_kind"]] += 1
        enclosures[meta["reh_enclosure"]] += 1
        assert f'enclosure="{meta["reh_enclosure"]}"' in xml_s
        assert "<metronome>" in xml_s

    assert counts["letters"] == 75  # 50.0%
    assert counts["boxed_bars"] == 52  # ~34.7% (round(150 * 0.35) == 52)
    assert counts["circled_numerals"] == 23  # ~15.3%
    assert enclosures["circle"] == 23


def test_end_to_end_mini_build_roundtrip_and_schema() -> None:
    assert bml.DEFAULT_ASER_BIN.is_file(), f"Missing {bml.DEFAULT_ASER_BIN}"
    out_dir = pathlib.Path(r"D:\tmp\rerender_full\tmp\pytest_multilingual_l3_mini")
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)

    try:
        report = bml.generate_l3_boost_corpus(
            out_dir=out_dir,
            aser_bin=bml.DEFAULT_ASER_BIN,
            count_vocal=16,
            count_fb=10,
            count_reh_tempo=10,
            seed=12345,
            max_workers=4,
            skip_banked_scan=True,
        )
        assert report["total_generated_scores"] == 36
        assert report["oov_failures"] == 0
        assert report["fsa_failures"] == 0
        assert report["roundtrip_failures"] == 0
        assert report["v3_schema_failures"] == 0

        # Every single target diacritic must appear in bekern-full decoded spans
        for ch in bml.TARGET_DIACRITICS:
            assert report["target_diacritic_bekern_doc_counts"][ch] >= 1, f"Missing diacritic {ch!r}"

        # All 8 languages covered
        assert set(report["language_doc_counts"].keys()) == set(bml.LANGUAGE_ORDER)
        assert report["vocal_bilingual_count"] >= 4
        assert report["vocal_3plus_verse_count"] >= 4
        assert report["layer3_span_totals"]["fb"] >= 50
        assert report["layer3_span_totals"]["reh"] >= 30
        assert report["layer3_span_totals"]["tempo"] >= 40
        assert report["layer3_span_totals"]["sys_lyr"] >= 50

        manifest_path = out_dir / "manifest.jsonl"
        assert manifest_path.is_file()
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 36

        for row in rows:
            assert ahv.validate_v3_row_schema(row) == []
            assert row["license"] == "CC0-1.0"
            assert row["layer_mask"] == 15
            gz_p = pathlib.Path(row["xml_sidecar_gz"])
            assert gz_p.is_file()
            raw_xml = gzip.decompress(gz_p.read_bytes()).decode("utf-8")
            assert "<score-partwise" in raw_xml

            # Verify <schema:full> on s00 only + 0 OOV encode/decode round-trip
            sys_texts = [pathlib.Path(bp).read_text(encoding="utf-8").strip() for bp in row["bekerns"]]
            ok, _, err = bml.verify_bekern_full_systems(sys_texts)
            assert ok, f"Failed verification: {err}"
    finally:
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)


def test_production_manifest_on_disk() -> None:
    manifest_path = bml.DEFAULT_OUT_DIR / "manifest.jsonl"
    report_path = bml.DEFAULT_OUT_DIR / "report.json"
    banked_path = bml.DEFAULT_OUT_DIR / "banked_index.jsonl"
    if not manifest_path.is_file():
        pytest.skip("Production manifest not generated yet")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["total_generated_scores"] >= 600
    assert report["category_counts"]["vocal_multilingual"] >= 250
    assert report["category_counts"]["baroque_continuo"] >= 200
    assert report["category_counts"]["rehearsal_tempo"] >= 150
    assert report["oov_failures"] == 0
    assert report["fsa_failures"] == 0
    assert report["roundtrip_failures"] == 0
    assert report["v3_schema_failures"] == 0
    for ch in bml.TARGET_DIACRITICS:
        assert report["target_diacritic_bekern_doc_counts"][ch] >= 20, f"Low diacritic count for {ch!r}"

    assert banked_path.is_file()
    banked_lines = [ln for ln in banked_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(banked_lines) > 0

    rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == report["total_generated_scores"]
    for row in rows:
        assert ahv.validate_v3_row_schema(row) == []
        assert row["license"] == "CC0-1.0"

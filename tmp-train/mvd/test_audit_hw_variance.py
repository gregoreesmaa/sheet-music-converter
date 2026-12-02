#!/usr/bin/env python3
"""Unit tests for tmp-train/mvd/audit_hw_variance.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import audit_hw_variance as ahv


def test_composer_and_era_inference_heuristics():
    # Garbage URI composer falls back to query_composer
    row_slub = {
        "composer": "http://id.loc.gov/vocabulary/relators/cre",
        "query_composer": "schubert",
        "title": "Lieder; Manuscript copy",
        "license": "PDM 1.0",
    }
    ck, raw = ahv.extract_composer(row_slub)
    assert ck == "schubert"
    assert ahv.infer_era(row_slub, ck, raw) == "19c"

    # Explicit date range overrides / resolves lesser-known composers
    row_dates = {
        "composer": "Sammartini, Giovanni Battista (1700c-1775)",
        "license": "PD (pre-1900_ms)",
    }
    ck2, raw2 = ahv.extract_composer(row_dates)
    assert ck2 == "sammartini"
    assert ahv.infer_era(row_dates, ck2, raw2) == "<=18c"

    # 20c composer via path extraction
    row_gold = {
        "composer": "",
        "matched_digital_score_path": r"D:\tmp\openscore-sq-repo\scores\Bartok,_Bela\Quartet_No.1\q1.mxl",
        "manuscript_license": "Public Domain Mark 1.0",
        "digital_license": "CC0-1.0",
    }
    ck3, raw3 = ahv.extract_composer(row_gold)
    assert ck3 == "bartok"
    assert ahv.infer_era(row_gold, ck3, raw3) == "20c_21c"

    # Explicit era_bucket wins
    row_explicit = {"composer": "Bach, J.S.", "era_bucket": "20c_21c"}
    assert ahv.infer_era(row_explicit, "bach", "Bach, J.S.") == "20c_21c"


def test_license_allowlist_and_quarantine():
    assert ahv.check_license_compliance({"license": "PDM 1.0"})[0] is True
    assert ahv.check_license_compliance({"license": "CC0-1.0"})[0] is True
    assert ahv.check_license_compliance({"license": "CC-BY 4.0"})[0] is True
    assert ahv.check_license_compliance({"license": "PD (pre-1900_ms)"})[0] is True
    assert ahv.check_license_compliance({"license": "PD (author_death<=1950)"})[0] is True
    assert ahv.check_license_compliance({"license": "creativecommons.org/publicdomain/mark/1.0"})[0] is True
    assert ahv.check_license_compliance({"license": "PDM 1.0 (Domena Publiczna)"})[0] is True
    assert ahv.check_license_compliance({"license": "Domena Publiczna (PDM 1.0 - commercial use permitted)"})[0] is True
    assert ahv.check_license_compliance({"license": "EU-POPC2-PD-Art14"})[0] is True
    assert ahv.check_license_compliance({"license": "cc-zero"})[0] is True
    assert ahv.check_license_compliance({"license": "CC0-1.0 (OpenScore Lieder)"})[0] is True
    assert ahv.check_license_compliance({"license": "CC-BY-4.0 (Zenodo 5084914)"})[0] is True
    assert ahv.check_license_compliance({"license": "publicdomain"})[0] is True
    assert ahv.check_license_compliance(
        {"manuscript_license": "Public Domain Mark 1.0", "digital_license": "CC0-1.0"}
    )[0] is True
    assert ahv.extract_composer({"composer": "Anonymus"})[0] == "unknown"

    # Blocked / quarantined
    ok, reason = ahv.check_license_compliance({"license": "CC-BY-NC-4.0"})
    assert ok is False and "blocked_license" in reason

    ok, reason = ahv.check_license_compliance({"license": "PDM 1.0", "archive": "BnF Gallica"})
    assert ok is False and "quarantined_source" in reason

    ok, reason = ahv.check_license_compliance(
        {"license": "PDM 1.0", "image": r"D:\tmp\corpus10x-NC\cvc-muscima\p1.png"}
    )
    assert ok is False and "quarantined_source" in reason

    ok, reason = ahv.check_license_compliance({"license": "PDM 1.0", "source": "openewld"})
    assert ok is False and "quarantined_source" in reason

    ok, reason = ahv.check_license_compliance({"title": "No license field"})
    assert ok is False and reason == "missing_or_unknown_license"

    # Quarantined constituent strip inside stitched row
    ok, reason = ahv.check_license_compliance({
        "license": "PDM 1.0",
        "constituent_strips": [
            {"source_pool": "debussy-omr", "license": "PDM 1.0"},
        ],
    })
    assert ok is False and "quarantined_strip" in reason


def test_tiers_orientation_photo_and_caps():
    rows = []
    # 20 rows: 4 from same composer (20% > 15% cap) and 2 from same work (10% > 5% cap)
    for i in range(4):
        rows.append({
            "image": f"D:/tmp/p_{i}_clean.jpg",
            "composer": "Bach, J.S.",
            "rism_id": "1001" if i < 2 else f"100{i}",
            "title": "String Quartet in G",
            "width": 1600,
            "height": 1200,
            "license": "PDM 1.0",
            "archive": "slub_dresden",
        })
    for i in range(16):
        rows.append({
            "image": f"D:/tmp/m_{i}_photo.jpg",
            "composer": f"Composer{i}",
            "era_bucket": "20c_21c" if i < 8 else "19c",
            "rism_id": f"200{i}",
            "title": "Piano Sonata" if i < 8 else "Jazz Lead Sheet",
            "width": 1200,
            "height": 1800,
            "license": "CC0 1.0",
            "archive": "etmm",
        })

    rep = ahv.audit_rows(rows, name="unit_test")
    assert rep["row_count"] == 20
    assert rep["composer_cap_flagged"] is True
    assert rep["top_composer_share"] == pytest.approx(0.20)
    assert rep["work_cap_flagged"] is True
    assert rep["top_work_share"] == pytest.approx(0.10)
    assert rep["license_compliance"]["pass"] is True
    assert rep["photo_or_clean_distribution"]["photo"]["count"] == 16
    assert rep["photo_or_clean_distribution"]["clean"]["count"] == 4
    assert rep["orientation_distribution"]["landscape"]["count"] == 4
    assert rep["orientation_distribution"]["portrait"]["count"] == 16
    assert rep["instrumentation_tier_distribution"]["T4"]["count"] == 4
    assert rep["instrumentation_tier_distribution"]["T3"]["count"] == 8
    assert rep["style_distribution"]["jazz_lead_sheet"]["count"] == 8

    gap_cats = {g["category"] for g in rep["gap_report"]}
    assert "composer_cap" in gap_cats
    assert "work_cap" in gap_cats
    assert "license_allowlist" not in gap_cats


def test_cli_end_to_end_and_strict_mode(tmp_path: Path):
    m1 = tmp_path / "good.jsonl"
    m2 = tmp_path / "bad.jsonl"
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"

    m1.write_text(
        json.dumps({
            "image": "a_photo.jpg",
            "composer": "Bartok, Bela (1881-1945)",
            "rism_id": "1",
            "title": "String Quartet",
            "width": 1200,
            "height": 1600,
            "license": "CC0 1.0",
            "archive": "etmm",
        }) + "\n",
        encoding="utf-8",
    )
    m2.write_text(
        json.dumps({
            "image": "b_clean.jpg",
            "composer": "Debussy, Claude",
            "rism_id": "2",
            "title": "Preludes",
            "width": 1200,
            "height": 1600,
            "license": "CC-BY-NC",
            "archive": "gallica",
        }) + "\n",
        encoding="utf-8",
    )

    rc_ok = ahv.main([str(m1), "--out", str(out_json), "--md-out", str(out_md), "--strict"])
    assert rc_ok == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["combined"] is None
    assert list(data["manifests"].values())[0]["license_compliance"]["pass"] is True
    assert out_md.exists()

    rc_fail = ahv.main([str(m1), str(m2), "--out", str(out_json), "--strict"])
    assert rc_fail == 2
    data2 = json.loads(out_json.read_text(encoding="utf-8"))
    assert data2["combined"]["row_count"] == 2
    assert data2["combined"]["license_compliance"]["non_compliant_count"] == 1

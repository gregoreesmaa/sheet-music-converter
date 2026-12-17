#!/usr/bin/env python3
"""Comprehensive unit & CI-gate tests for VARIANCE.md v3 auditor (`audit_hw_variance.py`)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest
from PIL import Image

import audit_hw_variance as ahv


# ---------------------------------------------------------------------------
# Helpers for building v3-compliant fixtures
# ---------------------------------------------------------------------------

def _make_v3_row(idx: int, **overrides: Any) -> Dict[str, Any]:
    """Create a valid 14-field v3 row that passes all per-row P0 checks."""
    is_photo = (idx % 10) < 6  # 60% photo -> inside [0.55, 0.68]
    capture = "photo" if is_photo else "clean"
    ext = "_photo.jpg" if is_photo else "_clean.png"
    ori = "landscape" if (idx % 3 == 0) else "portrait"
    w, h = (1800, 1200) if ori == "landscape" else (1200, 1800)
    tiers = ("T1_solo", "T3_keyboard", "T4_quartet_satb", "T5_vocal_ensemble")
    row: Dict[str, Any] = {
        "image": f"D:/tmp/synth/item_{idx:05d}{ext}",
        "bekerns": ["<schema:full> clef-G-2 key-0 time-4/4 quarter C 4 bar"],
        "layer_mask": 15,
        "domain": "printed",
        "license": "CC0 1.0",
        "source_id": f"src_{idx:05d}",
        "xml_ref": {
            "sha256": f"sha_{idx:05d}",
            "xml_entry": f"score_{idx:05d}.musicxml",
            "page": [1, 2],
            "measures": [[1, 4]],
        },
        "generator": "verovio@4.3.1",
        "capture": capture,
        "era": "19c",
        "style": "romantic",
        "purpose": "solo_piano",
        "tier": tiers[idx % 4],
        "orientation": ori,
        "composer": f"Composer{idx}",
        "work_id": f"work_{idx:05d}",
        "width": w,
        "height": h,
        "min_staff_space_px": 10.0,
        "dpi": 200,
        "split": "train",
    }
    row.update(overrides)
    return row


def _make_compliant_full_corpus(n: int = 100) -> List[Dict[str, Any]]:
    """Build a 100-row multi-domain manifest that passes EVERY [P0] gate in VARIANCE.md v3."""
    rows: List[Dict[str, Any]] = []
    # 30 real_hw_gold: 10 <=18c (33.3%<=45%), 8 19c (26.7%>=20%), 12 20c_21c (40%>=35%)
    for i in range(30):
        era = "<=18c" if i < 10 else ("19c" if i < 18 else "20c_21c")
        rows.append(_make_v3_row(
            i,
            domain="real_hw_gold",
            generator="gold_harvest@2.5",
            era=era,
            xml_ref=None,
        ))
    # 30 hw_sim: 18 20c_21c (60% in [50%, 65%]), 12 19c
    for i in range(30, 60):
        era = "20c_21c" if (i - 30) < 18 else "19c"
        rows.append(_make_v3_row(
            i,
            domain="hw_sim",
            generator="hw-score-sim@0.9",
            era=era,
        ))
    # 25 printed: 2 with valid <harm> (8% in [6%, 10%])
    for i in range(60, 85):
        bk = ["<schema:full> clef-G-2 key-0 time-4/4 quarter C 4 bar"]
        if i in (60, 61):
            bk = ["<schema:full> <harm> @0 Cmaj7 G7/B </harm> clef-G-2 key-0 time-4/4 quarter C 4 bar"]
        rows.append(_make_v3_row(
            i,
            domain="printed",
            generator="verovio@4.3.1",
            bekerns=bk,
        ))
    # 12 pre_engraved
    for i in range(85, 97):
        rows.append(_make_v3_row(
            i,
            domain="pre_engraved",
            generator="lilypond@2.24",
            source="mutopia",
        ))
    # 3 neg_control (3.0% in [2.0%, 3.5%])
    for i in range(97, 100):
        rows.append(_make_v3_row(
            i,
            domain="neg_control",
            generator="nc_harvest@1.0",
            bekerns=[],
            layer_mask=15,
            xml_ref=None,
            tier="neg_control",
        ))
    return rows


# ---------------------------------------------------------------------------
# Existing backward-compatibility tests
# ---------------------------------------------------------------------------

def test_composer_and_era_inference_heuristics():
    row_slub = {
        "composer": "http://id.loc.gov/vocabulary/relators/cre",
        "query_composer": "schubert",
        "title": "Lieder; Manuscript copy",
        "license": "PDM 1.0",
    }
    ck, raw = ahv.extract_composer(row_slub)
    assert ck == "schubert"
    assert ahv.infer_era(row_slub, ck, raw) == "19c"

    row_dates = {
        "composer": "Sammartini, Giovanni Battista (1700c-1775)",
        "license": "PD (pre-1900_ms)",
    }
    ck2, raw2 = ahv.extract_composer(row_dates)
    assert ck2 == "sammartini"
    assert ahv.infer_era(row_dates, ck2, raw2) == "<=18c"

    row_gold = {
        "composer": "",
        "matched_digital_score_path": r"D:\tmp\openscore-sq-repo\scores\Bartok,_Bela\Quartet_No.1\q1.mxl",
        "manuscript_license": "Public Domain Mark 1.0",
        "digital_license": "CC0-1.0",
    }
    ck3, raw3 = ahv.extract_composer(row_gold)
    assert ck3 == "bartok"
    assert ahv.infer_era(row_gold, ck3, raw3) == "20c_21c"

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

    # Full 4-line quarantine (§6.1)
    assert ahv.check_license_compliance({"license": "CC-BY-NC-4.0"})[0] is False
    assert ahv.check_license_compliance({"license": "PDM 1.0", "archive": "BnF Gallica"})[0] is False
    assert ahv.check_license_compliance({"license": "PDM 1.0", "image": r"D:\tmp\corpus10x-NC\cvc-muscima\p1.png"})[0] is False
    assert ahv.check_license_compliance({"license": "PDM 1.0", "source": "openewld"})[0] is False
    assert ahv.check_license_compliance({"license": "PDM 1.0", "image": r"D:\tmp\deb_0042.jpg"})[0] is False
    assert ahv.check_license_compliance({"license": "CC0 1.0", "source": "DoReMi"})[0] is False
    assert ahv.check_license_compliance({"license": "PDM 1.0", "image": r"D:\tmp\rism-pdm-hw-intl\p1.jpg"})[0] is False
    assert ahv.check_license_compliance({"license": "CC0 1.0", "image": r"D:\tmp\hw-sim-train-v03-clean\stage2_strips\s1.png"})[0] is False
    assert ahv.check_license_compliance({"title": "No license field"}) == (False, "missing_or_unknown_license")

    # openewld exception: both composer & lyricist death <= 1950 allowed
    assert ahv.check_license_compliance({
        "license": "PDM 1.0",
        "source": "openewld",
        "composer_death_year": 1937,
        "lyricist_death_year": 1945,
    })[0] is True
    # openewld with lyricist > 1950 rejected
    assert ahv.check_license_compliance({
        "license": "PDM 1.0",
        "source": "openewld",
        "composer_death_year": 1937,
        "lyricist_death_year": 1983,
    })[0] is False

    # 20c PD gate: PD/PDM with death > 1950 rejected, CC-BY 4.0 allowed
    ok, reason = ahv.check_license_compliance({
        "license": "PDM 1.0",
        "composer": "Stravinsky, Igor (1882-1971)",
    })
    assert ok is False and "pd_20c_death_after_1950" in reason
    assert ahv.check_license_compliance({
        "license": "CC-BY 4.0",
        "composer": "Contemporary, Alice (1980-2020)",
    })[0] is True

    # XML rights copyright marker rejected
    ok, reason = ahv.check_license_compliance({
        "license": "PDM 1.0",
        "xml_rights": "© 1962 Universal Edition. All Rights Reserved.",
    })
    assert ok is False and "pd_20c_copyright_marker" in reason

    # Quarantined constituent strip inside stitched row
    ok, reason = ahv.check_license_compliance({
        "license": "PDM 1.0",
        "constituent_strips": [{"source_pool": "debussy-omr", "license": "PDM 1.0"}],
    })
    assert ok is False and "quarantined_strip" in reason


def test_tiers_orientation_photo_and_caps():
    rows = []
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

    # Real-HW-only manifest: composer & work caps are P1/Advisory per Real-HW Scarcity Policy (not P0 blockers!)
    p0_codes = {b["code"] for b in rep["p0_blockers"]}
    p1_codes = {w["code"] for w in rep["p1_warnings"]}
    assert rep["real_hw_scarcity_advisory"] is True
    assert "composer_cap_exceeded" not in p0_codes
    assert "work_cap_exceeded" not in p0_codes
    assert "composer_cap_exceeded" in p1_codes
    assert "work_cap_exceeded" in p1_codes
    gap_cats = {g["category"] for g in rep["gap_report"]}
    assert "composer_cap" in gap_cats
    assert "work_cap" in gap_cats
    assert "license_allowlist" not in gap_cats

    # Printed/mixed manifest: composer & work caps remain strict P0 blockers!
    printed_rows = [dict(r, domain="printed", generator="musescore@4.4") for r in rows]
    rep_p = ahv.audit_rows(printed_rows, name="unit_test_printed")
    assert rep_p["real_hw_scarcity_advisory"] is False
    p0_codes_p = {b["code"] for b in rep_p["p0_blockers"]}
    assert "composer_cap_exceeded" in p0_codes_p
    assert "work_cap_exceeded" in p0_codes_p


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


# ---------------------------------------------------------------------------
# VARIANCE.md v3 Full 6-Axis [P0] Gate Tests
# ---------------------------------------------------------------------------

def test_v3_compliant_full_corpus_passes_strict_and_schema(tmp_path: Path):
    rows = _make_compliant_full_corpus(100)
    mf = tmp_path / "v3_compliant.jsonl"
    mf.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rc = ahv.main([str(mf), "--strict", "--require-v3-schema"])
    assert rc == 0
    rep = ahv.audit_rows(rows, require_v3_schema=True)
    assert rep["p0_pass"] is True
    assert rep["p0_blockers"] == []


def test_axis1_pseudo_nc_and_harm_p0_gates():
    # 1. real_hw_pseudo > 15%
    rows = _make_compliant_full_corpus(100)
    for i in range(16):
        rows[i]["domain"] = "real_hw_pseudo"
    rep = ahv.audit_rows(rows)
    assert "pseudo_share_cap" in {b["code"] for b in rep["p0_blockers"]}

    # 2. neg_control > 4% hard cap, non-empty bekerns, layer_mask != 15
    rows_nc = _make_compliant_full_corpus(100)
    for i in range(95, 100):  # 5% > 4%
        rows_nc[i]["domain"] = "neg_control"
        rows_nc[i]["bekerns"] = []
        rows_nc[i]["layer_mask"] = 15
    rows_nc[99]["bekerns"] = ["clef-G-2 quarter C 4 bar"]
    rows_nc[98]["layer_mask"] = 14
    rep_nc = ahv.audit_rows(rows_nc)
    codes_nc = {b["code"] for b in rep_nc["p0_blockers"]}
    assert "neg_control_hard_cap" in codes_nc
    assert "neg_control_nonempty_bekerns" in codes_nc
    assert "neg_control_layer_mask" in codes_nc

    # 3. neg_control < 2.0% band
    rows_nc_low = _make_compliant_full_corpus(100)
    for r in rows_nc_low[97:]:
        r["domain"] = "printed"
        r["bekerns"] = ["<schema:full> clef-G-2 key-0 time-4/4 quarter C 4 bar"]
    rep_nc_low = ahv.audit_rows(rows_nc_low)
    assert "neg_control_band" in {b["code"] for b in rep_nc_low["p0_blockers"]}

    # 4. <harm> regex leaks & printed <harm> rate out of [0.06, 0.10]
    rows_harm = _make_compliant_full_corpus(100)
    rows_harm[60]["bekerns"] = ["<schema:full> <harm> dominant-seventh CD7 </harm> clef-G-2 quarter C 4 bar"]
    rows_harm[61]["bekerns"] = ["<schema:full> clef-G-2 quarter C 4 bar"]
    rep_harm = ahv.audit_rows(rows_harm)
    codes_h = {b["code"] for b in rep_harm["p0_blockers"]}
    assert "harm_regex_leak" in codes_h
    assert "harm_page_rate" in codes_h  # 1/25 = 4% < 6%


def test_axis2_pre_engraved_mislabel_and_invalid_dims():
    r1 = _make_v3_row(1, domain="pre_engraved", generator="musescore@4.3")
    r2 = _make_v3_row(2, domain="printed", generator="lilypond@2.24")
    r3 = _make_v3_row(3, width=0, height=1200)
    rep = ahv.audit_rows([r1, r2, r3])
    codes = {b["code"] for b in rep["p0_blockers"]}
    assert "pre_engraved_mislabel" in codes
    assert "invalid_dims" in codes


def test_axis3_era_floors_and_caps_real_and_synth_hw():
    # Real HW era concentration is P1 / Advisory per Real-HW Scarcity Policy (never fails P0!)
    real_bad = [_make_v3_row(i, domain="real_hw_gold", era="<=18c") for i in range(15)]
    real_bad += [_make_v3_row(i, domain="real_hw_gold", era="19c") for i in range(15, 17)]
    real_bad += [_make_v3_row(i, domain="real_hw_gold", era="20c_21c") for i in range(17, 20)]
    real_bad += [_make_v3_row(i, domain="real_hw_gold", era="unknown", composer="Anon") for i in range(20, 23)]
    rep_r = ahv.audit_rows(real_bad)
    p0_codes_r = {b["code"] for b in rep_r["p0_blockers"]}
    p1_codes_r = {w["code"] for w in rep_r["p1_warnings"]}
    for code in ("real_hw_era_18c_cap", "real_hw_era_19c_floor", "real_hw_era_20c_21c_floor", "real_hw_era_unknown_cap"):
        assert code not in p0_codes_r
        assert code in p1_codes_r

    # Synth HW violations remain strict P0: 20c_21c > 65% (too high) and < 50% (too low)
    synth_hi = [_make_v3_row(i, domain="hw_sim", era="20c_21c") for i in range(20)]
    assert "synth_hw_era_20c_21c_band" in {b["code"] for b in ahv.audit_rows(synth_hi)["p0_blockers"]}
    synth_lo = [_make_v3_row(i, domain="hw_sim", era="19c") for i in range(20)]
    assert "synth_hw_era_20c_21c_band" in {b["code"] for b in ahv.audit_rows(synth_lo)["p0_blockers"]}


def test_real_hw_scarcity_policy_passes_p0_and_reports_p1_advisory():
    # 100% single composer (Bach), 100% single work, 100% <=18c, clean commercial license, valid p_eff
    rows = []
    for i in range(20):
        is_photo = i < 13  # 65% photo -> p_eff=0.65 in [0.55, 0.68]
        rows.append(
            _make_v3_row(
                i,
                domain="real_hw_gold",
                era="<=18c",
                composer="Bach, Johann Sebastian",
                work_id="bwv_9999_verified",
                capture="photo" if is_photo else "clean",
                image=f"D:/tmp/real_hw_{i}_photo.jpg" if is_photo else f"D:/tmp/real_hw_{i}.jpg",
                license="PDM 1.0",
            )
        )
    rep = ahv.audit_rows(rows, name="real_hw_scarcity_test", p_on=0.0)
    assert rep["p0_pass"] is True, f"Unexpected P0 blockers: {rep['p0_blockers']}"
    assert rep["p0_blocker_count"] == 0
    assert rep["real_hw_scarcity_advisory"] is True
    assert rep["composer_cap_flagged"] is True
    assert rep["work_cap_flagged"] is True

    p1_by_code = {w["code"]: w["message"] for w in rep["p1_warnings"]}
    for code in (
        "real_hw_era_18c_cap",
        "real_hw_era_19c_floor",
        "real_hw_era_20c_21c_floor",
        "composer_cap_exceeded",
        "work_cap_exceeded",
    ):
        assert code in p1_by_code
        assert "Real-HW Scarcity Policy" in p1_by_code[code]

    # Commercial allowlist & eval-leakage MUST remain strict P0 even on real-HW manifests!
    rows_bad_lic = list(rows)
    rows_bad_lic[0] = dict(rows_bad_lic[0], license="CC-BY-NC 4.0")
    rep_lic = ahv.audit_rows(rows_bad_lic, name="real_hw_bad_lic", p_on=0.0)
    assert rep_lic["p0_pass"] is False
    assert "license_allowlist" in {b["code"] for b in rep_lic["p0_blockers"]}

    rows_bad_eval = list(rows)
    rows_bad_eval[0] = dict(rows_bad_eval[0], title="Dichterliebe Op. 48")
    rep_eval = ahv.audit_rows(rows_bad_eval, name="real_hw_bad_eval", p_on=0.0)
    assert rep_eval["p0_pass"] is False
    assert "eval_leakage" in {b["code"] for b in rep_eval["p0_blockers"]}


def test_axis4_resolution_capture_p_eff_and_double_deg():
    bad_rows = [
        _make_v3_row(1, width=2600),  # > 2480
        _make_v3_row(2, min_staff_space_px=5.9),  # < 6.5 raw
        _make_v3_row(3, sp_at_1024=4.1),  # < 4.5 sp@1024
        _make_v3_row(4, double_degraded=True),
        _make_v3_row(5, domain="real_hw_gold", do_archival=True),
        _make_v3_row(6, capture="photo", image="D:/tmp/clean_name.jpg"),  # missing _PRE_DEGRADED_RE
        _make_v3_row(7, capture="photo", offline_degraded=True, image="D:/tmp/x_photo.png"),  # not *_photo.jpg
        _make_v3_row(8, capture="clean", image="D:/tmp/my_photo_scan.png"),  # false _PRE_DEGRADED_RE
    ]
    rep = ahv.audit_rows(bad_rows)
    codes = {b["code"] for b in rep["p0_blockers"]}
    assert "max_width_exceeded" in codes
    assert "staff_space_raw_floor" in codes
    assert "staff_space_1024_floor" in codes
    assert "double_degraded" in codes
    assert "do_archival_on_hw" in codes
    assert "photo_missing_pre_degraded_marker" in codes
    assert "photo_naming_not_photo_jpg" in codes
    assert "clean_false_pre_degraded_match" in codes

    # p_eff band check: clean-only fails with p_on=0, passes with p_on=0.62
    clean_20 = [_make_v3_row(i, capture="clean", image=f"D:/tmp/c_{i:03d}_clean.png") for i in range(20)]
    rep_zero = ahv.audit_rows(clean_20, p_on=0.0)
    assert "global_p_eff_band" in {b["code"] for b in rep_zero["p0_blockers"]}
    assert "domain_p_eff_band:printed" in {b["code"] for b in rep_zero["p0_blockers"]}
    rep_on = ahv.audit_rows(clean_20, p_on=0.62)
    assert "global_p_eff_band" not in {b["code"] for b in rep_on["p0_blockers"]}
    assert "domain_p_eff_band:printed" not in {b["code"] for b in rep_on["p0_blockers"]}


def test_axis5_hygiene_dedup_canon_strips_l3_and_anti_collapse():
    rows = [
        _make_v3_row(1, split="train", work_id="shared_w", dhash="0123456789abcdef"),
        _make_v3_row(2, split="val", work_id="shared_w", dhash="0123456789abcdee"),  # Hamming 1!
        # Non-idempotent bekern (stacc dot -> dot stacc)
        _make_v3_row(3, bekerns=["<schema:full> clef-G-2 quarter C 4 stacc dot bar"]),
        # Stitched strip overlap across splits
        _make_v3_row(
            4,
            domain="real_hw_stitched",
            split="train",
            constituent_strips=[{"strip_id": "strip_99", "license": "PDM 1.0"}],
        ),
        _make_v3_row(
            5,
            domain="real_hw_stitched",
            split="val",
            constituent_strips=[{"strip_id": "strip_99", "license": "PDM 1.0"}],
        ),
        # L3 non-poisoning violations
        _make_v3_row(6, layer_mask=7),
        _make_v3_row(7, layer_mask=15, l3_tags_rendered_count=3),
        _make_v3_row(8, bekerns=["<schema:full> clef-G-2 bar", "<schema:full> clef-G-2 bar"]),
        _make_v3_row(9, oov_count=2, fsa_valid=False, n_music_ids=4001, decorative_text_prob=0.1),
        # Cross-modal alignment & pseudo drift guard
        _make_v3_row(10, domain="real_hw_gold", visual_system_count=3),
        _make_v3_row(11, domain="real_hw_pseudo", recursive_pseudo=True, min_mtp_acc=0.88, min_logprob=-0.25),
    ]
    rep = ahv.audit_rows(
        rows,
        variance_stats={"variance_ratio": 0.25, "within_page_std_ratio": 0.50},
    )
    codes = {b["code"] for b in rep["p0_blockers"]}
    assert "group_split_leak" in codes
    assert "dhash_cross_split_leak" in codes
    assert "bekern_canon_non_idempotent" in codes
    assert "stitched_strip_cross_split_overlap" in codes
    assert "l3_invalid_layer_mask" in codes
    assert "l3_mask15_incomplete" in codes
    assert "l3_schema_full_not_s00_only" in codes
    assert "l3_oov_tokens" in codes
    assert "l3_fsa_invalid" in codes
    assert "l3_token_budget_exceeded" in codes
    assert "l3_decorative_text_overlay" in codes
    assert "cross_modal_alignment_fail" in codes
    assert "pseudo_recursive_label" in codes
    assert "pseudo_mtp_acc_floor" in codes
    assert "pseudo_logprob_floor" in codes
    assert "anti_collapse_variance_ratio" in codes
    assert "anti_collapse_within_page_std" in codes


def test_axis5_pixel_hygiene_corrupt_exif_and_rgba(tmp_path: Path):
    # 1. Corrupt image
    corrupt_p = tmp_path / "corrupt_clean.jpg"
    corrupt_p.write_bytes(b"not a real jpeg")

    # 2. Unbaked EXIF orientation = 6
    exif_p = tmp_path / "exif_clean.jpg"
    im_rgb = Image.new("RGB", (64, 64), (255, 255, 255))
    exif = im_rgb.getexif()
    exif[274] = 6
    im_rgb.save(exif_p, format="JPEG", exif=exif)

    # 3. Uncomposited RGBA PNG
    rgba_p = tmp_path / "rgba_clean.png"
    Image.new("RGBA", (64, 64), (255, 255, 255, 128)).save(rgba_p, format="PNG")

    rows = [
        _make_v3_row(1, capture="clean", image=str(corrupt_p)),
        _make_v3_row(2, capture="clean", image=str(exif_p)),
        _make_v3_row(3, capture="clean", image=str(rgba_p)),
    ]
    rep = ahv.audit_rows(rows, check_pixels=True)
    codes = {b["code"] for b in rep["p0_blockers"]}
    assert "pixel_corrupt_image" in codes
    assert "pixel_unbaked_exif_orientation" in codes
    assert "pixel_uncomposited_rgba" in codes


def test_axis6_eval_blocklist_and_v3_schema_flag(tmp_path: Path):
    # EvalBlocklist leak (mozart-k458)
    r_leak = _make_v3_row(1, title="Mozart String Quartet K.458")
    rep_leak = ahv.audit_rows([r_leak])
    assert "eval_leakage" in {b["code"] for b in rep_leak["p0_blockers"]}

    # Legacy row missing v3 fields: passes without --require-v3-schema, fails Exit 2 with --require-v3-schema
    legacy_row = {
        "image": "legacy_photo.jpg",
        "composer": "Bartok, Bela (1881-1945)",
        "license": "CC0 1.0",
        "width": 1200,
        "height": 1600,
    }
    mf = tmp_path / "legacy.jsonl"
    mf.write_text(json.dumps(legacy_row) + "\n", encoding="utf-8")
    assert ahv.main([str(mf), "--strict"]) == 0
    assert ahv.main([str(mf), "--strict", "--require-v3-schema"]) == 2


def test_p1_warn_trackers_do_not_trigger_exit_2(tmp_path: Path):
    rows = _make_compliant_full_corpus(100)
    # Skew landscape to 0% (P1 warn), set DPI > 300 (P1 warn), set variance_ratio=0.75 (P1 warn, >=0.35 P0 floor)
    for r in rows:
        r["orientation"] = "portrait"
        r["width"], r["height"] = 1200, 1800
        r["dpi"] = 350
    rep = ahv.audit_rows(
        rows,
        require_v3_schema=True,
        variance_stats={"variance_ratio": 0.75, "within_page_std_ratio": 0.75},
    )
    assert rep["p0_pass"] is True
    p1_codes = {w["code"] for w in rep["p1_warnings"]}
    assert "landscape_quota" in p1_codes
    assert "dpi_over_300" in p1_codes
    assert "anti_collapse_variance_ratio_band" in p1_codes
    assert "anti_collapse_within_page_std_band" in p1_codes

    mf = tmp_path / "p1_warn_only.jsonl"
    mf.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert ahv.main([str(mf), "--strict", "--require-v3-schema"]) == 0


def test_performance_60k_rows_under_50s():
    """Verify VARIANCE.md §6.3 CPU performance budget (< 50s on 60,000 rows)."""
    base = _make_compliant_full_corpus(100)
    rows_60k = []
    for chunk in range(600):
        for j, r in enumerate(base):
            copy = dict(r)
            idx = chunk * 100 + j
            copy["source_id"] = f"s_{idx}"
            copy["work_id"] = f"w_{idx}"
            copy["composer"] = f"C_{idx % 50}"
            rows_60k.append(copy)
    t0 = time.perf_counter()
    rep = ahv.audit_rows(rows_60k, require_v3_schema=True, check_pixels=False)
    elapsed = time.perf_counter() - t0
    assert rep["row_count"] == 60000
    assert rep["p0_pass"] is True
    assert elapsed < 50.0, f"60k-row audit took {elapsed:.2f}s (> 50s budget)"


def test_r1_fixes_work_id_bekern_paths_provenance_sp1024_license_and_multimanifest(tmp_path: Path):
    # 1. extract_work_id must NOT collapse on source_id
    r_a = {"source_id": "openscore_lieder", "xml_ref": {"sha256": "aaa"}, "image": "a.jpg"}
    r_b = {"source_id": "openscore_lieder", "xml_ref": {"sha256": "bbb"}, "image": "b.jpg"}
    assert ahv.extract_work_id(r_a) != ahv.extract_work_id(r_b)
    assert ahv.extract_work_id(r_a) == "xml:aaa"

    # 2. License normalization (CC0-1.0 == CC0 1.0, PDM-1.0 == PDM 1.0, CC-BY-4.0 == CC-BY 4.0)
    assert ahv.normalize_license("CC0-1.0") == ahv.normalize_license("CC0 1.0") == "CC0 1.0"
    assert ahv.normalize_license("PDM-1.0") == ahv.normalize_license("PDM 1.0") == "PDM 1.0"
    assert ahv.normalize_license("CC-BY-4.0") == ahv.normalize_license("CC-BY 4.0") == "CC-BY 4.0"
    assert ahv.check_license_compliance({"license": "CC0-1.0"}) == (True, "CC0 1.0")
    assert ahv.check_license_compliance({"license": "PDM-1.0"}) == (True, "PDM 1.0")
    assert ahv.check_license_compliance({"license": "CC-BY-4.0"}) == (True, "CC-BY 4.0")

    # 3. bekern .txt/.bekern file paths on disk are read for harm, canon, L3, and notation tails
    s0_bad_harm = tmp_path / "sys0.txt"
    s0_bad_harm.write_text(
        "<schema:full> <harm> Cdominant-seventh </text_span> clef-G-2 voice-2 quarter C 4 stacc dot bar",
        encoding="utf-8",
    )
    s1_leak_schema = tmp_path / "sys1.bekern"
    s1_leak_schema.write_text(
        "<schema:full> clef-G-2 tup-open quarter D 4 bar",
        encoding="utf-8",
    )
    r_disk = _make_v3_row(1, bekerns=[str(s0_bad_harm), str(s1_leak_schema)])
    rep_disk = ahv.audit_rows([r_disk])
    codes_disk = {b["code"] for b in rep_disk["p0_blockers"]}
    assert "harm_regex_leak" in codes_disk
    assert "bekern_canon_non_idempotent" in codes_disk
    assert "l3_schema_full_not_s00_only" in codes_disk
    assert rep_disk["notation_tail_distribution"]["multi_voice"]["count"] == 1
    assert rep_disk["notation_tail_distribution"]["tuplet"]["count"] == 1

    # 4. Nested provenance fallback + sp@1024 uses 1024 / max(w, h) + capture=='photo' enforces *_photo.jpg
    r_prov_bad = _make_v3_row(
        2,
        width=1200,
        height=1800,
        capture="photo",
        image="D:/tmp/item_00002_photo.png",  # photo capture without offline_degraded -> still must end in *_photo.jpg
    )
    del r_prov_bad["min_staff_space_px"]
    del r_prov_bad["dpi"]
    r_prov_bad["provenance"] = {
        "min_staff_space_px": 7.0,  # 7.0 * (1024 / 1800) = 3.98 < 4.5! (would falsely pass with 1024 / 1200 = 5.97)
        "dpi": 200,
        "jpeg_quality": 85,
        "layer3_counts": {"harm": 1},
        "canonical_xml_sha256": "shared_prov_sha",
        "degraded": True,
    }
    r_prov_val = _make_v3_row(3, split="val", xml_ref=None)
    r_prov_val["provenance"] = {"canonical_xml_sha256": "shared_prov_sha"}
    rep_prov = ahv.audit_rows([r_prov_bad, r_prov_val])
    codes_prov = {b["code"] for b in rep_prov["p0_blockers"]}
    assert "staff_space_1024_floor" in codes_prov
    assert "photo_naming_not_photo_jpg" in codes_prov
    assert "group_split_leak" in codes_prov
    assert rep_prov["harm_audit"]["printed_harm_pages"] >= 1

    # 5. Multi-manifest --strict evaluates corpus-ratio gates on COMBINED_ALL_MANIFESTS
    full_rows = _make_compliant_full_corpus(100)
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in full_rows:
        by_dom.setdefault(r["domain"], []).append(r)
    shard_paths = []
    for dom, dom_rows in sorted(by_dom.items()):
        sp = tmp_path / f"shard_{dom}.jsonl"
        sp.write_text("\n".join(json.dumps(x) for x in dom_rows) + "\n", encoding="utf-8")
        shard_paths.append(str(sp))
    # Standalone neg_control shard has 100% NC (>4% hard cap), but combined has 3% NC -> must PASS --strict!
    rc_multi = ahv.main(shard_paths + ["--strict", "--require-v3-schema"])
    assert rc_multi == 0


def test_r2_fixes_crlf_bekern_strip_and_unresolved_remote_harm_denom(tmp_path: Path):
    # 1. Windows CRLF trailing newline in .txt bekern file must NOT trigger bekern_canon_non_idempotent
    crlf_bk = tmp_path / "sys_crlf.txt"
    crlf_bk.write_bytes(b"<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar\r\n")
    resolved = ahv.resolve_bekern_entry(str(crlf_bk))
    assert resolved == "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar"
    r_crlf = _make_v3_row(1, bekerns=[str(crlf_bk)])
    rep_crlf = ahv.audit_rows([r_crlf])
    assert "bekern_canon_non_idempotent" not in {b["code"] for b in rep_crlf["p0_blockers"]}

    # 2. Unresolved remote .txt paths without has_harm/layer3_counts must NOT inflate printed_bekern_pages
    remote_rows = [
        _make_v3_row(i, domain="printed", bekerns=[f"/remote/nonexistent/p{i:03d}_s00.txt"])
        for i in range(20)
    ]
    rep_remote = ahv.audit_rows(remote_rows)
    assert rep_remote["harm_audit"]["printed_bekern_pages"] == 0
    assert "harm_page_rate" not in {b["code"] for b in rep_remote["p0_blockers"]}


def test_pre_bekern_full_l3_poison_always_on_and_require_bekern_full_gate(tmp_path: Path):
    # 1. Always-on [P0] pre_bekern_full_l3_poison: music row declaring layer_mask=15 or bekern_version=full
    #    without <schema:full> on bekerns[0] MUST fail Exit 2 even without --require-bekern-full.
    v2a_file = tmp_path / "legacy_s00.txt"
    v2a_file.write_text("<schema:v2a> clef-G-2 key+0 time-4-4 quarter C 4 bar\n", encoding="utf-8")

    r_poison_lm15 = _make_v3_row(
        1,
        bekerns=["clef-G-2 key+0 time-4-4 quarter C 4 bar"],
        layer_mask=15,
        bekern_version="v2a",
    )
    r_poison_bv_full = _make_v3_row(
        2,
        bekerns=[str(v2a_file)],
        layer_mask=14,
        bekern_version="full",
    )
    rep_poison = ahv.audit_rows([r_poison_lm15, r_poison_bv_full])
    codes_poison = {b["code"] for b in rep_poison["p0_blockers"]}
    assert "pre_bekern_full_l3_poison" in codes_poison
    assert rep_poison["bekern_full_audit"]["l3_poison_count"] == 2

    mf_poison = tmp_path / "poison.jsonl"
    mf_poison.write_text(json.dumps(r_poison_lm15) + "\n", encoding="utf-8")
    assert ahv.main([str(mf_poison), "--strict"]) == 2

    # 2. Legacy v2a row (layer_mask=14, bekern_version="v2a", <schema:v2a>):
    #    passes without --require-bekern-full, FAILS Exit 2 with --require-bekern-full.
    r_legacy_ok = _make_v3_row(
        3,
        bekerns=[str(v2a_file)],
        layer_mask=14,
        bekern_version="v2a",
    )
    rep_leg_off = ahv.audit_rows([r_legacy_ok], require_bekern_full=False)
    assert "pre_bekern_full_l3_poison" not in {b["code"] for b in rep_leg_off["p0_blockers"]}
    assert "require_bekern_full_violation" not in {b["code"] for b in rep_leg_off["p0_blockers"]}

    rep_leg_on = ahv.audit_rows([r_legacy_ok], require_bekern_full=True)
    assert "require_bekern_full_violation" in {b["code"] for b in rep_leg_on["p0_blockers"]}
    assert rep_leg_on["bekern_full_audit"]["non_full_music_count"] == 1

    mf_leg = tmp_path / "legacy_v2a.jsonl"
    mf_leg.write_text(json.dumps(r_legacy_ok) + "\n", encoding="utf-8")
    assert ahv.main([str(mf_leg), "--strict"]) == 0
    assert ahv.main([str(mf_leg), "--strict", "--require-bekern-full"]) == 2

    # 3. Pure bekern-full music row + neg_control (bekerns=[], layer_mask=15) PASSES --require-bekern-full!
    full_file = tmp_path / "full_s00.txt"
    full_file.write_text("<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 bar\n", encoding="utf-8")
    r_pure_full = _make_v3_row(
        4,
        bekerns=[str(full_file)],
        layer_mask=15,
        bekern_version="full",
    )
    r_nc = _make_v3_row(
        5,
        domain="neg_control",
        bekerns=[],
        layer_mask=15,
        xml_ref=None,
        tier="neg_control",
    )
    mf_clean = tmp_path / "pure_full_and_nc.jsonl"
    mf_clean.write_text(
        json.dumps(r_pure_full) + "\n" + json.dumps(r_nc) + "\n",
        encoding="utf-8",
    )
    assert ahv.main([str(mf_clean), "--strict", "--require-bekern-full"]) == 0

    # 4. Pure <schema:full> text with wrong bekern_version or layer_mask!=15 still fails --require-bekern-full.
    r_wrong_bv = _make_v3_row(6, bekerns=[str(full_file)], layer_mask=15, bekern_version="v2a")
    r_wrong_lm = _make_v3_row(7, bekerns=[str(full_file)], layer_mask=14, bekern_version="full")
    rep_meta = ahv.audit_rows([r_wrong_bv, r_wrong_lm], require_bekern_full=True)
    assert "require_bekern_full_violation" in {b["code"] for b in rep_meta["p0_blockers"]}
    assert rep_meta["bekern_full_audit"]["non_full_music_count"] == 2


def test_axis1_unicode_nfc_p0_and_nonlatin_script_p1(tmp_path: Path):
    import unicodedata

    # 1. NFD decomposed text inside <schema:full> text span MUST trigger [P0] unicode_non_nfc_text_span (Exit 2)
    nfd_word = unicodedata.normalize("NFD", "Café")  # 'e' + U+0301
    nfc_word = unicodedata.normalize("NFC", "Café")  # U+00E9
    assert nfd_word != nfc_word

    s0_nfd_file = tmp_path / "nfd_s00.txt"
    s0_nfd_file.write_text(
        f"<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar <sys_lyr> v=1 @0 {nfd_word} </text_span>\n",
        encoding="utf-8",
    )
    s1_nfd_inline = f"clef-G-2 quarter D 4 bar <dir> @0 {unicodedata.normalize('NFD', 'Träumerei')} </text_span>"

    r_nfd_1 = _make_v3_row(1, bekerns=[str(s0_nfd_file)], bekern_version="full")
    r_nfd_2 = _make_v3_row(
        2,
        bekerns=[
            "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar",
            s1_nfd_inline,
        ],
        bekern_version="full",
    )
    rep_nfd = ahv.audit_rows([r_nfd_1, r_nfd_2])
    codes_nfd = {b["code"] for b in rep_nfd["p0_blockers"]}
    assert "unicode_non_nfc_text_span" in codes_nfd
    assert rep_nfd["unicode_nfc_audit"]["non_nfc_span_count"] == 2

    mf_nfd = tmp_path / "nfd.jsonl"
    mf_nfd.write_text(json.dumps(r_nfd_1) + "\n", encoding="utf-8")
    assert ahv.main([str(mf_nfd), "--strict"]) == 2

    # 2. NFC-normalized Latin + Cyrillic + Greek + CJK + RTL + European ligatures/punctuation PASSES P0
    #    and satisfies [P1] nonlatin_script_coverage (>= 6% + all 4 scripts present)
    rows_ok: List[Dict[str, Any]] = []
    nonlatin_samples = [
        "Вечерний звон — «тихо»",              # Cyrillic + em-dash + guillemets
        "Άξιον εστίν „φως“",                    # Greek + German low-high quotes
        "さくら 花が咲く 노래 春風",             # CJK (JP + KO + ZH)
        "שלום עליכם مرحبا بالسلام",             # RTL (Hebrew + Arabic)
    ]
    for i in range(24):
        if i < 4:
            lyr = unicodedata.normalize("NFC", nonlatin_samples[i])
        else:
            lyr = unicodedata.normalize("NFC", f"{nfc_word} cœur süß — «voix»")
        bk = [f"<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar <sys_lyr> v=1 @0 {lyr} </text_span>"]
        rows_ok.append(_make_v3_row(i, bekerns=bk, bekern_version="full"))

    rep_ok = ahv.audit_rows(rows_ok, min_distribution_rows=20)
    assert "unicode_non_nfc_text_span" not in {b["code"] for b in rep_ok["p0_blockers"]}
    assert rep_ok["unicode_nfc_audit"]["non_nfc_span_count"] == 0
    nl = rep_ok["nonlatin_script_coverage"]
    assert nl["sys_lyr_pages"] == 24
    assert nl["nonlatin_sys_lyr_pages"] == 4
    assert nl["script_counts"] == {"cyrillic": 1, "greek": 1, "cjk": 1, "rtl": 1}
    assert "nonlatin_script_coverage" not in {w["code"] for w in rep_ok["p1_warnings"]}

    # 3. Missing scripts or < 6% non-Latin share emits [P1] nonlatin_script_coverage (WARN only, not P0)
    rows_latin_only = [
        _make_v3_row(
            i,
            bekerns=[f"<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar <sys_lyr> v=1 @0 {nfc_word} </text_span>"],
            bekern_version="full",
        )
        for i in range(25)
    ]
    rep_lo = ahv.audit_rows(rows_latin_only, min_distribution_rows=20)
    assert "unicode_non_nfc_text_span" not in {b["code"] for b in rep_lo["p0_blockers"]}
    assert "nonlatin_script_coverage" in {w["code"] for w in rep_lo["p1_warnings"]}
    assert rep_lo["nonlatin_script_coverage"]["nonlatin_sys_lyr_pages"] == 0


def test_legal_audit_wave1_quarantine_banned_poets_and_v03_eval_sibling(tmp_path: Path):
    # 1. All 5 newly hardened quarantine substrings MUST fail check_license_compliance
    for sub, field, val in [
        ("real-hw-train-debussy", "image", r"D:\tmp\real-hw-train-debussy\p01.jpg"),
        ("hw-debussy-", "slug", "hw-debussy-lindaraja-p1"),
        ("btv1b", "iiif_manifest", "https://gallica.example/iiif/ark:/12148/btv1b55001234/manifest.json"),
        ("12148_btv1b", "image", r"D:\tmp\archival\12148_btv1b55009999_p1.jpg"),
        ("_quarantine", "image", r"D:\tmp\exports\_quarantine\page_01.png"),
    ]:
        ok, reason = ahv.check_license_compliance({"license": "PDM 1.0", field: val})
        assert ok is False, f"Expected quarantine failure for {sub}"
        assert "quarantined_source:" in reason

    # 2. All 3 purged EU life+70 banned OpenScore Lieder poet IDs MUST fail check_license_compliance
    for poet_id in ("lc6245973", "lc6198815", "lc6990723"):
        ok, reason = ahv.check_license_compliance({
            "license": "CC0-1.0",
            "work_id": f"openscore_lieder_{poet_id}_p1",
        })
        assert ok is False
        assert reason == f"eu_life70_banned_poet:{poet_id}"

        # Also caught inside constituent_strips
        ok_st, reason_st = ahv.check_license_compliance({
            "license": "CC0-1.0",
            "constituent_strips": [{"source_page": f"lieder/{poet_id}_s0.png", "license": "CC0-1.0"}],
        })
        assert ok_st is False
        assert reason_st == f"eu_life70_banned_poet_strip:{poet_id}"

    # 3. NorthStar v0.3 eval sibling `065-1-BH-004-violoncello` MUST trigger EvalBlocklist P0
    r_v03 = _make_v3_row(1, work_id="065-1-BH-004-violoncello_p1", slug="065-1-BH-004-violoncello")
    assert ahv.check_eval_blocklist(r_v03) == "065-1-bh-004-violoncello"
    mf_v03 = tmp_path / "v03_leak.jsonl"
    mf_v03.write_text(json.dumps(r_v03) + "\n", encoding="utf-8")
    assert ahv.main([str(mf_v03), "--strict"]) == 2


def test_require_legal_chain_and_emit_legal_ledger(tmp_path: Path):
    def _with_chain(row: Dict[str, Any], **overrides: Any) -> Dict[str, Any]:
        out = dict(row)
        out.update({
            "license_spdx": "CC-BY-4.0",
            "source_url": "https://polishscores.org/scores/example.krn",
            "rights_statement_raw": "Creative Commons Attribution 4.0 International (CC-BY-4.0)",
            "fetched_at_utc": "2026-12-04T00:00:00Z",
            "sha256": "a" * 64,
            "commercial_use_allowed": True,
            "archive_institution": "NIFC (polishscores.org)",
            "attribution_text": "Fryderyk Chopin Institute (NIFC), CC-BY-4.0",
        })
        out.update(overrides)
        return out

    # 1. Valid legal chain passes --strict --require-legal-chain and emits EU AI Act ledger + CC-BY md
    r_ok_ccby = _with_chain(_make_v3_row(1, license="CC-BY 4.0", archive="nifc"))
    r_ok_cc0 = _with_chain(
        _make_v3_row(2, license="CC0 1.0", archive="openscore"),
        license_spdx="CC0-1.0",
        source_url="https://github.com/OpenScore/Lieder",
        rights_statement_raw="CC0 1.0 Universal",
        archive_institution="OpenScore",
        attribution_text=None,
    )
    mf_ok = tmp_path / "legal_ok.jsonl"
    mf_ok.write_text(json.dumps(r_ok_ccby) + "\n" + json.dumps(r_ok_cc0) + "\n", encoding="utf-8")

    ledger_dir = tmp_path / "ledger"
    rc = ahv.main([
        str(mf_ok),
        "--strict",
        "--require-legal-chain",
        "--emit-legal-ledger",
        str(ledger_dir),
    ])
    assert rc == 0

    summary_p = ledger_dir / "eu_ai_act_art53_summary.json"
    ccby_p = ledger_dir / "cc_by_attributions.md"
    assert summary_p.is_file()
    assert ccby_p.is_file()

    ledger = json.loads(summary_p.read_text(encoding="utf-8"))
    assert ledger["schema_version"] == "eu_ai_act_art53_v1"
    assert ledger["total_rows"] == 2
    assert ledger["p0_pass"] is True
    assert ledger["generated_at_utc"].endswith("Z")
    assert ledger["corpus_source_counts"]["NIFC (polishscores.org)"] == 1
    assert ledger["corpus_source_counts"]["OpenScore"] == 1
    assert "license_breakdown" in ledger and len(ledger["license_breakdown"]) >= 1
    assert "era_breakdown" in ledger and "19c" in ledger["era_breakdown"]

    ccby_md = ccby_p.read_text(encoding="utf-8")
    assert "NIFC (polishscores.org)" in ccby_md
    assert "Fryderyk Chopin Institute (NIFC), CC-BY-4.0" in ccby_md

    # 2. Missing sha256 or commercial_use_allowed=False MUST fail --require-legal-chain with exit 2
    r_missing = _with_chain(_make_v3_row(3, license="CC0 1.0"), sha256="")
    r_false = _with_chain(_make_v3_row(4, license="CC0 1.0"), commercial_use_allowed=False)
    rep_bad = ahv.audit_rows([r_missing, r_false], require_legal_chain=True)
    assert "legal_chain_violation" in {b["code"] for b in rep_bad["p0_blockers"]}
    assert rep_bad["legal_chain_audit"]["violation_count"] == 2

    mf_bad = tmp_path / "legal_bad.jsonl"
    mf_bad.write_text(json.dumps(r_missing) + "\n", encoding="utf-8")
    assert ahv.main([str(mf_bad), "--strict", "--require-legal-chain"]) == 2


# ---------------------------------------------------------------------------
# VARIANCE.md v4 Joint-Coverage & Zero-Blind-Spot Tests
# ---------------------------------------------------------------------------

def test_v4_harm_rate_max_and_purpose_aliases():
    assert ahv.HARM_RATE_MAX == 0.16

    # 14% printed <harm> (7 / 50) MUST pass under HARM_RATE_MAX == 0.16
    rows_14 = []
    for i in range(50):
        bk = ["<schema:full> <staff-def> clef-G-2 key-0 time-4/4 quarter C 4 bar"]
        if i < 7:
            bk = ["<schema:full> <staff-def> <harm> @0 Cmaj7 G7/B </harm> clef-G-2 quarter C 4 bar"]
        rows_14.append(_make_v3_row(i, domain="printed", bekerns=bk))
    rep_14 = ahv.audit_rows(rows_14)
    assert "harm_page_rate" not in {b["code"] for b in rep_14["p0_blockers"]}

    # 18% printed <harm> (9 / 50) MUST fail harm_page_rate (> 16%)
    rows_18 = list(rows_14)
    for i in (7, 8):
        rows_18[i] = _make_v3_row(
            i,
            domain="printed",
            bekerns=["<schema:full> <staff-def> <harm> @0 Am7 D7 </harm> clef-G-2 quarter C 4 bar"],
        )
    rep_18 = ahv.audit_rows(rows_18)
    assert "harm_page_rate" in {b["code"] for b in rep_18["p0_blockers"]}

    # Purpose alias normalization (VarAudit-07)
    assert ahv.infer_purpose_bucket({"purpose": "performance_parts"}, "T1") == "performance_part"
    assert ahv.infer_purpose_bucket({"purpose": "performance_part"}, "T1") == "performance_part"
    assert ahv.infer_purpose_bucket({"purpose": "conductor_ensemble"}, "T5") == "conductor_full_score"
    assert ahv.infer_purpose_bucket({"purpose": "conductor_full_score"}, "T5") == "conductor_full_score"


def test_v4_structural_staves_cutaway_and_tier_nst_mismatch():
    # Cutaway: sys0 has 5 staves, sys1 has 2 staves
    sys0 = "<schema:full> " + " ".join("<staff-def> clef-G-2" for _ in range(5)) + " quarter C 4 bar"
    sys1 = " ".join("<staff-def> clef-G-2" for _ in range(2)) + " quarter D 4 bar"
    feat_cut = ahv.extract_bekern_structural_features([(0, sys0), (1, sys1)], f"{sys0} {sys1}")
    assert feat_cut["n_sys"] == 2
    assert feat_cut["max_staves"] == 5
    assert feat_cut["min_staves"] == 2
    assert feat_cut["is_cutaway"] is True
    assert ahv.staves_to_band(feat_cut["max_staves"]) == "5-7"

    # Non-cutaway: 2 systems each with 2 staves
    feat_eq = ahv.extract_bekern_structural_features([(0, sys1), (1, sys1)], f"{sys1} {sys1}")
    assert feat_eq["max_staves"] == 2
    assert feat_eq["min_staves"] == 2
    assert feat_eq["is_cutaway"] is False

    # tier_nst_mismatch ([P1] warn): T1_solo declaring 2 staves in bekern
    r_mismatch = _make_v3_row(1, tier="T1_solo", bekerns=[sys1])
    # hw_sim percussion fallback ([P1] warn): percussion part using clef-G-2 without clef-p-2/lines-1..4
    r_perc_fb = _make_v3_row(
        2,
        domain="hw_sim",
        generator="hw-score-sim@1.0",
        title="Snare Drum Percussion Etude",
        tier="T1_solo",
        bekerns=["<schema:full> <staff-def> clef-G-2 quarter C 4 bar"],
    )
    rep = ahv.audit_rows([r_mismatch, r_perc_fb])
    p1_codes = {w["code"] for w in rep["p1_warnings"]}
    assert "tier_nst_mismatch" in p1_codes
    assert rep["joint_coverage_v4"]["tier_nst_mismatch"]["count"] == 1
    assert "hw_sim_percussion_fallback" in p1_codes
    assert rep["joint_coverage_v4"]["hw_sim_percussion_fallback"]["count"] == 1


def test_v4_decoupled_cue_vs_grace_and_multirest_buckets():
    r_grace = _make_v3_row(
        1,
        tier="T1_solo",
        bekerns=["<schema:full> <staff-def> clef-G-2 grace eighth D 5 quarter C 5 bar"],
    )
    r_cue = _make_v3_row(
        2,
        tier="T1_solo",
        bekerns=["<schema:full> <staff-def> clef-G-2 <multirest> 8 bar cue quarter E 5 bar"],
    )
    r_mr1 = _make_v3_row(
        3,
        tier="T1_solo",
        bekerns=["<schema:full> <staff-def> clef-G-2 <multirest> 1 bar"],
    )
    r_mr_buckets = _make_v3_row(
        4,
        tier="T1_solo",
        bekerns=[
            "<schema:full> <staff-def> clef-G-2 <multirest> 2 bar <multirest> 6 bar "
            "<multirest> 12 bar <multirest> 24 bar <multirest> 40 bar"
        ],
    )
    rep = ahv.audit_rows([r_grace, r_cue, r_mr1, r_mr_buckets])
    jc = rep["joint_coverage_v4"]
    tails = rep["notation_tail_distribution"]

    # Grace & cue cleanly decoupled
    assert tails["grace"]["count"] == 1
    assert tails["cue"]["count"] == 1
    assert jc["primitives"]["cue"]["pages"] == 1

    # Degenerate <multirest> 1 tracked separately from multirest_ge2
    assert jc["primitives"]["multirest_ge2"]["pages"] == 2
    assert jc["primitive_details"]["multirest_eq1_degenerate_pages"] == 1
    assert jc["primitive_details"]["multirest_plus_cue_1staff_pages"] == 1
    assert jc["surgical_triples"]["dense_1st_part_multirest_cue"]["pages"] == 1
    buckets = jc["primitive_details"]["multirest_length_buckets"]
    assert buckets == {"2-3": 1, "4-7": 1, "8-15": 2, "16-31": 1, "32+": 1}


def test_v4_tab_empty_fret_guard_catches_broken_gt(tmp_path: Path):
    r_broken_tab = _make_v3_row(
        1,
        tier="T1_solo",
        bekerns=["<schema:full> <staff-def> clef-T-6 key-0 time-4/4 quarter C 4 bar"],
    )
    r_valid_tab = _make_v3_row(
        2,
        tier="T3_keyboard",
        bekerns=[
            "<schema:full> <staff-def> clef-G-2 <staff-def> clef-T-6 "
            "quarter E 4 <staff> quarter fret-5 hopo bend bar"
        ],
    )

    # Broken TAB alone: 100% empty-fret -> fails guard
    mf_broken = tmp_path / "broken_tab.jsonl"
    mf_broken.write_text(json.dumps(r_broken_tab) + "\n", encoding="utf-8")

    # warn mode: Exit 0, P1 warn recorded
    rep_warn = ahv.audit_rows([r_broken_tab], joint_coverage_mode="warn")
    assert rep_warn["joint_coverage_v4"]["tab_empty_fret_guard"]["pass"] is False
    assert rep_warn["joint_coverage_v4"]["tab_empty_fret_guard"]["tab_empty_fret_rate"] == 1.0
    assert "joint_v4_tab_empty_fret_guard" in {w["code"] for w in rep_warn["p1_warnings"]}
    assert ahv.main([str(mf_broken), "--joint-coverage-mode", "warn"]) == 0

    # strict mode: Exit 2, P0 blocker recorded
    rep_strict = ahv.audit_rows([r_broken_tab], joint_coverage_mode="strict")
    assert rep_strict["joint_coverage_v4"]["p0_pass"] is False
    assert "joint_v4_tab_empty_fret_guard" in {b["code"] for b in rep_strict["p0_blockers"]}
    assert ahv.main([str(mf_broken), "--joint-coverage-mode", "strict"]) == 2

    # Valid TAB: passes guard and records dual_std_tab, hopo, bend
    rep_ok = ahv.audit_rows([r_valid_tab], joint_coverage_mode="strict")
    jc_ok = rep_ok["joint_coverage_v4"]
    assert jc_ok["tab_empty_fret_guard"]["pass"] is True
    assert jc_ok["tab_empty_fret_guard"]["tab_empty_fret_pages"] == 0
    assert jc_ok["primitive_details"]["dual_std_tab_pages"] == 1
    assert jc_ok["primitive_details"]["hopo_pages"] == 1
    assert jc_ok["primitive_details"]["bend_pages"] == 1


def _make_v4_zero_blindspot_manifest() -> List[Dict[str, Any]]:
    """Minimal manifest that populates all 14 primitives, 8 triples, and core 2D matrix cells."""
    st1 = "<staff-def> clef-G-2"
    st2 = "<staff-def> clef-G-2 <staff-def> clef-F-4"
    st3 = "<staff-def> clef-G-2 <staff-def> clef-G-2 <staff-def> clef-F-4"
    st4 = " ".join("<staff-def> clef-G-2" for _ in range(4))
    st12 = " ".join("<staff-def> clef-G-2" for _ in range(12))

    rows: List[Dict[str, Any]] = [
        # 0: printed clean portrait 1-staff: multirest_ge2 + cue + mrep + nh_slash + dense_1st_part_multirest_cue
        _make_v3_row(
            0,
            domain="printed",
            capture="clean",
            image="D:/tmp/v4/r0_clean.png",
            orientation="portrait",
            width=1200,
            height=1800,
            tier="T1_solo",
            purpose="performance_parts",
            capture_profile="flat_scan",
            binding_mode="loose_leaf",
            bekerns=[
                f"<schema:full> {st1} <multirest> 8 bar cue quarter C 5 mrep-1 nh-slash bar"
            ],
        ),
        # 1: printed photo landscape 1-staff: drumkit_perc + harmonics + breath + caesura
        _make_v3_row(
            1,
            domain="printed",
            capture="photo",
            image="D:/tmp/v4/r1_photo.jpg",
            orientation="landscape",
            width=1800,
            height=1200,
            tier="T1_solo",
            bekerns=[
                "<schema:full> <staff-def> clef-p-2 lines-5 quarter C 4 harmonics breath caesura bar"
            ],
        ),
        # 2: hw_sim clean portrait 2-staff: closed_satb_hymnal + pedaling + ottava_ext + Italian/Latin lyrics
        _make_v3_row(
            2,
            domain="hw_sim",
            generator="hw-score-sim@1.0",
            capture="clean",
            image="D:/tmp/v4/r2_clean.png",
            orientation="portrait",
            width=1200,
            height=1800,
            era="20c_21c",
            tier="T3_keyboard",
            style="folk_hymnal_liturgical",
            hw_meta={
                "subera": "late_20c",
                "implement": "ballpoint_blue",
                "substrate": "green_pad",
                "binding": "spiral",
                "is_tablet_stylus": False,
                "has_rehearsal_marks": True,
            },
            bekerns=[
                f"<schema:full> {st2} voice-2 pedal-sost-open ottava-8vb "
                "<sys_lyr> Kyrie eleison, dolce amore </text_span> quarter C 4 <staff> quarter C 3 bar"
            ],
        ),
        # 3: hw_sim photo landscape 2-staff: dual_std_tab + hopo + bend + tup_57911 + reh
        _make_v3_row(
            3,
            domain="hw_sim",
            generator="hw-score-sim@1.0",
            capture="photo",
            image="D:/tmp/v4/r3_photo.jpg",
            orientation="landscape",
            width=1800,
            height=1200,
            era="20c_21c",
            tier="T3_keyboard",
            bekerns=[
                "<schema:full> <staff-def> clef-G-2 <staff-def> clef-T-6 <reh> A </text_span> "
                "tup-open-5:4 quarter E 4 <staff> quarter fret-5 hopo bend bar"
            ],
        ),
        # 4: real_hw_gold clean portrait 4-staff: Polish + Cyrillic lyrics
        _make_v3_row(
            4,
            domain="real_hw_gold",
            generator="gold_harvest@2.5",
            capture="clean",
            image="D:/tmp/v4/r4_clean.png",
            orientation="portrait",
            width=1200,
            height=1800,
            era="19c",
            tier="T4_quartet_satb",
            xml_ref=None,
            bekerns=[
                f"<schema:full> {st4} <sys_lyr> Pieśń łódź Привет </text_span> quarter C 4 bar"
            ],
        ),
        # 5: real_hw_gold photo landscape 4-staff
        _make_v3_row(
            5,
            domain="real_hw_gold",
            generator="gold_harvest@2.5",
            capture="photo",
            image="D:/tmp/v4/r5_photo.jpg",
            orientation="landscape",
            width=1800,
            height=1200,
            era="20c_21c",
            tier="T4_quartet_satb",
            xml_ref=None,
            hw_meta={
                "subera": "early_21c",
                "implement": "tablet_stylus",
                "substrate": "dark_tablet",
                "binding": "tablet",
                "is_tablet_stylus": True,
                "has_rehearsal_marks": False,
            },
            bekerns=[f"<schema:full> {st4} quarter D 4 bar"],
        ),
        # 6: printed clean landscape 12-staff cutaway: t6_landscape_band + cutaway_vocal_orch + orch_markings
        _make_v3_row(
            6,
            domain="printed",
            capture="clean",
            image="D:/tmp/v4/r6_clean.png",
            orientation="landscape",
            width=1800,
            height=1200,
            tier="T5_vocal_ensemble",
            purpose="conductor_ensemble",
            style="band_orchestral",
            bekerns=[
                f"<schema:full> {st12} <dir> a2 div. </text_span> <inst-change> quarter C 4 bar",
                f"{st4} quarter D 4 bar",
            ],
        ),
        # 7: printed photo portrait 3-staff: pvg_chord_box (<harm> + <frame>)
        _make_v3_row(
            7,
            domain="printed",
            capture="photo",
            image="D:/tmp/v4/r7_photo.jpg",
            orientation="portrait",
            width=1200,
            height=1800,
            tier="T5_vocal_ensemble",
            purpose="vocal_pvg_choral",
            bekerns=[
                f"<schema:full> {st3} <harm> @0 Cmaj7 </harm> <frame> quarter C 4 bar"
            ],
        ),
    ]
    return rows


def test_v4_joint_coverage_strict_cli_exit_2_on_blind_spot_and_exit_0_when_populated(tmp_path: Path):
    rows_full = _make_v4_zero_blindspot_manifest()
    mf_full = tmp_path / "v4_full.jsonl"
    mf_full.write_text("\n".join(json.dumps(r) for r in rows_full) + "\n", encoding="utf-8")
    out_json = tmp_path / "v4_full_report.json"

    rc_ok = ahv.main([
        str(mf_full),
        "--joint-coverage-mode",
        "strict",
        "--min-joint-rows",
        "5",
        "--out",
        str(out_json),
    ])
    assert rc_ok == 0

    rep_data = json.loads(out_json.read_text(encoding="utf-8"))
    sec = next(iter(rep_data["manifests"].values()))
    jc = sec["joint_coverage_v4"]
    assert jc["p0_pass"] is True
    assert jc["zero_cell_blind_spot_count"] == 0
    assert jc["hw_meta_coverage"]["rows_with_hw_meta"] == 2
    assert jc["hw_meta_coverage"]["is_tablet_stylus_count"] == 1
    assert jc["hw_meta_coverage"]["has_rehearsal_marks_count"] == 1
    assert jc["capture_profile_distribution"]["flat_scan"] == 1
    assert jc["binding_mode_distribution"]["loose_leaf"] == 1
    assert jc["binding_mode_distribution"]["spiral"] == 1
    assert jc["primitive_details"]["has_chord_diagrams_pages"] == 1
    ml_hw_sim = jc["multilingual_sys_lyr_by_domain"]["hw_sim"]["tag_counts"]
    assert ml_hw_sim.get("latin", 0) == 1
    assert ml_hw_sim.get("italian", 0) == 1
    ml_real_hw = jc["multilingual_sys_lyr_by_domain"]["real_hw"]["tag_counts"]
    assert ml_real_hw.get("polish", 0) == 1
    assert ml_real_hw.get("cyrillic", 0) == 1

    # Remove `mrep-1` from row 0 -> creates a 0-cell blind spot on primitive `mrep`
    rows_missing = _make_v4_zero_blindspot_manifest()
    rows_missing[0]["bekerns"] = [rows_missing[0]["bekerns"][0].replace("mrep-1", "")]
    mf_missing = tmp_path / "v4_missing.jsonl"
    mf_missing.write_text("\n".join(json.dumps(r) for r in rows_missing) + "\n", encoding="utf-8")

    # strict mode MUST fail Exit 2
    rc_fail = ahv.main([
        str(mf_missing),
        "--joint-coverage-mode",
        "strict",
        "--min-joint-rows",
        "5",
    ])
    assert rc_fail == 2

    # warn mode MUST NOT fail Exit 2 (backward-compatible legacy behavior)
    rc_warn = ahv.main([
        str(mf_missing),
        "--joint-coverage-mode",
        "warn",
        "--min-joint-rows",
        "5",
    ])
    assert rc_warn == 0

    # off mode disables joint_coverage_v4
    rep_off = ahv.audit_rows(rows_missing, joint_coverage_mode="off", min_joint_rows=5)
    assert rep_off["joint_coverage_v4"]["enabled"] is False
    assert rep_off["joint_coverage_v4"]["p0_pass"] is True


def test_v4_font_diversity_catches_monopoly_and_passes_10x_diverse():
    # 1. Single-font monopoly (90% Leland, 2 music fonts, 2 text fonts) on 1,000 printed rows
    monopoly_rows: List[Dict[str, Any]] = []
    for i in range(1000):
        is_leland = i < 900
        monopoly_rows.append(
            _make_v3_row(
                i,
                domain="printed",
                music_font="Leland" if is_leland else "Bravura",
                music_font_tier="standard",
                text_font="Edwin" if is_leland else "FreeSerif",
                text_font_tier="standard",
            )
        )
    rep_mono = ahv.audit_rows(monopoly_rows, joint_coverage_mode="off")
    fd_mono = rep_mono["font_diversity_v4"]
    assert fd_mono["printed_rows"] == 1000
    assert fd_mono["gate_active"] is True
    assert fd_mono["unique_music_fonts"] == 2
    assert fd_mono["unique_text_fonts"] == 2
    assert fd_mono["max_single_music_font_share"] == pytest.approx(0.90)
    assert fd_mono["max_single_text_font_share"] == pytest.approx(0.90)
    assert fd_mono["distinctive_music_font_share"] == pytest.approx(0.0)
    assert fd_mono["distinctive_text_font_share"] == pytest.approx(0.0)
    assert fd_mono["top_10_music_fonts"][0]["font"] == "Leland"

    mono_p1_codes = {w["code"] for w in rep_mono["p1_warnings"]}
    assert "font_diversity_v4:unique_music_fonts" in mono_p1_codes
    assert "font_diversity_v4:unique_text_fonts" in mono_p1_codes
    assert "font_diversity_v4:music_font_monopoly" in mono_p1_codes
    assert "font_diversity_v4:distinctive_music_font_share" in mono_p1_codes
    # Must be P1 WARN only, never a P0 blocker
    assert not any(b["code"].startswith("font_diversity_v4:") for b in rep_mono["p0_blockers"])

    # 2. Diverse 10x corpus: 25 music fonts (48% distinctive/morphed), 40 text fonts (50% distinctive)
    music_fonts = [
        ("Leland", "standard"),
        ("Bravura", "standard"),
        ("Gonville", "standard"),
        ("Gootville", "standard"),
        ("MScore", "standard"),
        ("Finale Maestro", "standard"),
        ("Campania", "standard"),
        ("AcademicoMusic", "standard"),
        ("ClassicEngraverA", "standard"),
        ("ClassicEngraverB", "standard"),
        ("ClassicEngraverC", "standard"),
        ("ClassicEngraverD", "standard"),
        ("ClassicEngraverE", "standard"),
        # 12 distinctive / morphed (12/25 = 48% >= 40%)
        ("MuseJazz", ""),  # detected via known distinctive name regex
        ("Petaluma", ""),  # detected via known distinctive name regex
        ("Finale Broadway", "distinctive"),
        ("LilyJazz", "distinctive"),
        ("Sebastian", "distinctive"),
        ("Gutenberg1939", "distinctive"),
        ("Improviso", "distinctive"),
        ("Leland-Condensed", "morphed"),
        ("Bravura-Expanded", "morphed"),
        ("Leland-Oblique", "morphed"),
        ("Bravura-Heavy", "morphed"),
        ("Leland-Jitter", "morphed"),
    ]
    assert len(music_fonts) == 25
    text_fonts = [
        (f"TextFont_{k:02d}", "distinctive" if k < 20 else "standard")
        for k in range(40)
    ]

    diverse_rows: List[Dict[str, Any]] = []
    for i in range(1000):
        mf, mt = music_fonts[i % len(music_fonts)]
        tf, tt = text_fonts[i % len(text_fonts)]
        row = _make_v3_row(
            i,
            domain="printed",
            font=mf,
            text_font=tf,
            text_font_tier=tt,
        )
        if mt:
            row["music_font_tier"] = mt
        diverse_rows.append(row)

    rep_div = ahv.audit_rows(diverse_rows, joint_coverage_mode="off")
    fd_div = rep_div["font_diversity_v4"]
    assert fd_div["gate_active"] is True
    assert fd_div["unique_music_fonts"] == 25
    assert fd_div["unique_text_fonts"] == 40
    assert fd_div["max_single_music_font_share"] == pytest.approx(0.04)
    assert fd_div["max_single_text_font_share"] == pytest.approx(0.025)
    assert fd_div["distinctive_music_font_share"] == pytest.approx(0.48)
    assert fd_div["distinctive_text_font_share"] == pytest.approx(0.50)
    assert len(fd_div["top_10_music_fonts"]) == 10
    assert len(fd_div["top_10_text_fonts"]) == 10

    div_p1_codes = {w["code"] for w in rep_div["p1_warnings"]}
    assert not any(c.startswith("font_diversity_v4:") for c in div_p1_codes)

    # 3. Small printed manifest (< 1000 rows): gate_active=False -> no font_diversity_v4 warnings
    rep_small = ahv.audit_rows(monopoly_rows[:50], joint_coverage_mode="off")
    assert rep_small["font_diversity_v4"]["gate_active"] is False
    assert not any(w["code"].startswith("font_diversity_v4:") for w in rep_small["p1_warnings"])


def test_audit_rare_tokens_floors_and_non_breaking_warnings():
    # Verify documented VARIANCE.md §0.4 floors match exact constants
    expected_floors = {
        "pedal_damper": 0.020,
        "multirest_ge2": 0.025,
        "staff_hidden_cutaway": 0.010,
        "clef_octave_ext": 0.003,
        "slash_notation": 0.015,
        "mrep": 0.015,
        "cue": 0.010,
        "tab": 0.015,
        "drumkit_2voice": 0.015,
        "orchestral_8plus": 0.050,
    }
    assert ahv.RARE_TOKEN_FLOORS == expected_floors

    # 1. Empty / bare manifest -> emits deficit warnings for all 10 keys, yet stays non-breaking (p0_pass=True)
    plain_rows = [
        _make_v3_row(i, bekerns=["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 bar"])
        for i in range(100)
    ]
    rt_def = ahv.audit_rare_tokens(plain_rows)
    assert rt_def["p0_pass"] is True
    assert rt_def["all_pass"] is False
    assert rt_def["deficit_count"] == len(expected_floors)
    assert len(rt_def["warnings"]) == len(expected_floors)
    assert rt_def["per_token"]["pedal_damper"]["pages_needed"] == 2
    assert rt_def["per_token"]["multirest_ge2"]["pages_needed"] == 3
    assert rt_def["per_token"]["orchestral_8plus"]["pages_needed"] == 5

    # 2. Manifest meeting every floor -> all_pass=True and zero deficit warnings
    rich_rows = list(plain_rows)
    for i in range(3):
        rich_rows[i] = _make_v3_row(
            i,
            bekerns=["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 pedal-start quarter C 4 pedal-stop bar"],
        )
    for i in range(3, 6):
        rich_rows[i] = _make_v3_row(
            i,
            bekerns=["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 <multirest> multirest-4 bar-rest bar"],
        )
    for i in range(6, 8):
        rich_rows[i] = _make_v3_row(
            i,
            bekerns=["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 <staff-hidden> bar-rest bar"],
        )
    rich_rows[8] = _make_v3_row(
        8,
        bekerns=["<schema:full> <staff-def> clef-G-2-15ma key+0 time-4-4 quarter C 6 bar"],
    )
    rich_rows[9] = _make_v3_row(
        9,
        bekerns=["<schema:full> <staff-def> clef-F-4-8va key+0 time-4-4 quarter C 4 bar"],
    )
    for i in range(10, 12):
        rich_rows[i] = _make_v3_row(
            i,
            bekerns=["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 <slash-start> unpitched quarter B 4 nh-slash <slash-stop> bar"],
        )
    for i in range(12, 14):
        rich_rows[i] = _make_v3_row(
            i,
            bekerns=["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 mrep-1 bar-rest bar"],
        )
    for i in range(14, 16):
        rich_rows[i] = _make_v3_row(
            i,
            bekerns=["<schema:full> <staff-def> clef-G-2 key+0 time-4-4 cue quarter C 4 bar"],
        )
    for i in range(16, 18):
        rich_rows[i] = _make_v3_row(
            i,
            bekerns=["<schema:full> <staff-def> lines-6 tuning-guitar-std clef-T-5 key+0 time-4-4 quarter E 4 str-1 fret-0 bar"],
        )
    for i in range(18, 20):
        rich_rows[i] = _make_v3_row(
            i,
            bekerns=["<schema:full> <staff-def> clef-p-2 key+0 time-4-4 voice-1 unpitched quarter C 5 nh-x voice-2 unpitched quarter F 4 bar"],
        )
    for i in range(20, 26):
        orch_hdr = " ".join("<staff-def> clef-G-2" for _ in range(8))
        rich_rows[i] = _make_v3_row(
            i,
            bekerns=[f"<schema:full> {orch_hdr} key+0 time-4-4 quarter C 4 bar"],
        )

    rt_ok = ahv.audit_rare_tokens(rich_rows)
    assert rt_ok["p0_pass"] is True
    assert rt_ok["all_pass"] is True
    assert rt_ok["deficit_count"] == 0
    assert rt_ok["warnings"] == []

    # 3. Wired into audit_rows(...) without breaking P0
    rep = ahv.audit_rows(rich_rows[:20], joint_coverage_mode="off")
    assert "rare_token_audit" in rep
    assert rep["rare_token_audit"]["p0_pass"] is True


def test_three_tier_license_allowlist_art4_private_train_and_hard_denylist(tmp_path: Path):
    """Verify VARIANCE.md §6.1 3-Tier Policy:
    - Tier 1: Public commercial allowlist (incl. BSD).
    - Tier 2: Cleared Art. 4 / § 107 private-training-only sources PASS P0 with art4_private_train_rows > 0.
    - Tier 3: Permanent hard-blocked denylist sources ALWAYS strictly fail P0.
    """
    # Tier 1: BSD allowlisted
    assert ahv.check_license_compliance({"license": "BSD"})[0] is True
    assert ahv.check_license_compliance({"license": "BSD-3-Clause"})[0] is True
    assert ahv.check_license_compliance({"license": "BSD-2-Clause"})[0] is True

    # Tier 2: Cleared Art. 4 / § 107 private-training-only sources PASS P0
    tier2_cases = [
        ("musicorpus", "CC-BY-NC-SA-4.0", False),
        ("jazzmus", "CC-BY-NC-4.0", False),
        ("cvc-muscima", "CC-BY-NC-SA-4.0", False),
        ("muscima++", "CC-BY-NC-SA-4.0", False),
        ("openewld", "MIT-US-PD-ART4", False),
        ("praig-smb", "CC-BY-NC", False),
        ("openewld", "MIT", True),
    ]
    rows = _make_compliant_full_corpus(100)
    for idx, (slug, lic, flag) in enumerate(tier2_cases):
        overrides: Dict[str, Any] = {
            "source": slug,
            "source_id": f"{slug}_item_{idx:03d}",
            "license": lic,
        }
        if flag:
            overrides["private_train_art4"] = True
        rows[idx].update(overrides)
        ok, reason = ahv.check_license_compliance(rows[idx])
        assert ok is True, f"Expected Tier-2 PASS for {slug} ({lic}, flag={flag}), got {reason}"
        assert reason == f"ART4_FAIR_USE_PRIVATE_TRAIN:{slug}"

    rep = ahv.audit_rows(rows, require_v3_schema=True)
    assert rep["p0_pass"] is True, f"Unexpected P0 blockers: {rep['p0_blockers']}"
    assert rep["art4_private_train_rows"] == len(tier2_cases)
    assert rep["art4_private_train_rows"] > 0
    assert rep["art4_private_train_status"] == "PASS (Private Training Only — Do Not Redistribute)"
    assert rep["license_compliance"]["pass"] is True
    assert rep["license_compliance"]["art4_private_train_rows"] == len(tier2_cases)
    assert set(rep["license_compliance"]["art4_private_train_slugs"].keys()) == {
        "musicorpus",
        "jazzmus",
        "cvc-muscima",
        "muscima++",
        "openewld",
        "praig-smb",
    }

    # CLI --strict exits 0 and markdown report records Private Training Only PASS status
    mf = tmp_path / "tier2_ok.jsonl"
    out_md = tmp_path / "tier2_ok.md"
    mf.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert ahv.main([str(mf), "--strict", "--require-v3-schema", "--md-out", str(out_md)]) == 0
    md_text = out_md.read_text(encoding="utf-8")
    assert "PASS (Private Training Only — Do Not Redistribute)" in md_text

    # Unlisted NC source MUST still fail P0 even with private_train_art4=True
    ok_unlisted, reason_unlisted = ahv.check_license_compliance({
        "source": "random-unlisted-nc-site",
        "license": "CC-BY-NC-4.0",
        "private_train_art4": True,
    })
    assert ok_unlisted is False
    assert "blocked_license:" in reason_unlisted

    # Tier 3: Permanent HARD-BLOCKED [P0] denylist sources MUST strictly fail P0
    # even when tagged with CC0 1.0, CC-BY-NC-4.0, or private_train_art4=True!
    tier3_cases = [
        ("debussy-omr", "source", "debussy-omr"),
        ("bnf-gallica", "archive", "bnf-gallica"),
        ("collabscore", "source", "collabscore"),
        ("beethoven-haus", "archive", "beethoven-haus"),
        ("beethovens-werkstatt", "source", "beethovens-werkstatt"),
        ("morgan-library", "archive", "morgan-library"),
        ("doremi", "source", "doremi"),
        ("musescore-live", "source", "musescore-live"),
        ("adactio/thesession-data", "source_id", "adactio/thesession-data"),
        ("rism-pdm-hw-intl", "image", "D:/tmp/rism-pdm-hw-intl/p001.jpg"),
    ]
    for label, field, val in tier3_cases:
        for lic, flag in (("CC0 1.0", False), ("CC-BY-NC-4.0", True)):
            bad_row = _make_v3_row(900, license=lic, **{field: val})
            if flag:
                bad_row["private_train_art4"] = True
            ok_t3, reason_t3 = ahv.check_license_compliance(bad_row)
            assert ok_t3 is False, f"Tier-3 {label} MUST fail P0 (lic={lic}, flag={flag})"
            assert "quarantined_source:" in reason_t3
            rep_t3 = ahv.audit_rows([bad_row], p_on=0.62)
            assert rep_t3["p0_pass"] is False
            assert "license_allowlist" in {b["code"] for b in rep_t3["p0_blockers"]}

    # Eval leakage MUST still fail P0 even on cleared Tier-2 sources
    leak_row = _make_v3_row(
        950,
        source="musicorpus",
        license="CC-BY-NC-SA-4.0",
        title="Dichterliebe Op. 48",
    )
    rep_leak = ahv.audit_rows([leak_row], p_on=0.62)
    assert rep_leak["p0_pass"] is False
    assert "eval_leakage" in {b["code"] for b in rep_leak["p0_blockers"]}


def test_art4_governance_hardening_tier1_only_ledger_and_decision_gate(tmp_path: Path):
    """Verify governance hardening fixes:
    1. --tier1-only / --disallow-art4 fails [P0] Exit 2 when art4_private_train_rows > 0.
    2. emit_legal_ledger() never leaks CC-BY-NC / CC-BY-NC-SA / ART4 into cc_by_attributions.md.
    3. eu_ai_act_art53_summary.json emits manifest_lineage_tier and art4_private_train_slugs.
    4. _has_art4_reasoning_doc() requires BOTH slug in ART4_PRIVATE_TRAIN_SLUGS AND
       'PULLED (Private Training Only' on its Decision: line.
    5. License-less bypass is removed (private_train_art4=True without license fails P0).
    """
    # 1. License-less bypass removed
    ok_nolic, reason_nolic = ahv.check_license_compliance({
        "source": "musicorpus",
        "private_train_art4": True,
    })
    assert ok_nolic is False
    assert reason_nolic == "missing_or_unknown_license"

    # 2. _has_art4_reasoning_doc() checks BOTH allowlist membership AND Decision: line
    fake_repo = tmp_path / "repo"
    # (a) Allowlisted slug with PULLED (Private Training Only -> True
    d_ok = fake_repo / "harvests" / "musicorpus"
    d_ok.mkdir(parents=True)
    (d_ok / "REASONING.md").write_text(
        "# Legal\n- **Decision:** `PULLED (Private Training Only — Zero Redistribution)`\n",
        encoding="utf-8",
    )
    assert ahv._has_art4_reasoning_doc("musicorpus", repo_root=fake_repo) is True

    # (b) Allowlisted slug reclassified to PRUNED -> False
    d_pruned = fake_repo / "harvests" / "cvc-muscima"
    d_pruned.mkdir(parents=True)
    (d_pruned / "REASONING.md").write_text(
        "# Legal\n- **Decision:** `PRUNED / HARD_BLOCKED_UNLAWFUL_SOURCE`\n",
        encoding="utf-8",
    )
    assert ahv._has_art4_reasoning_doc("cvc-muscima", repo_root=fake_repo) is False

    # (c) Non-allowlisted slug even with PULLED Decision -> False
    d_unlisted = fake_repo / "harvests" / "random-site"
    d_unlisted.mkdir(parents=True)
    (d_unlisted / "REASONING.md").write_text(
        "# Legal\n- **Decision:** `PULLED (Private Training Only)`\n",
        encoding="utf-8",
    )
    assert ahv._has_art4_reasoning_doc("random-site", repo_root=fake_repo) is False

    # 3. --tier1-only / --disallow-art4 + emit_legal_ledger non-leakage & lineage fields
    r_ccby = _make_v3_row(1, license="CC-BY 4.0", archive="nifc")
    r_ccby["archive_institution"] = "NIFC (polishscores.org)"
    r_ccby["attribution_text"] = "Fryderyk Chopin Institute (NIFC), CC-BY-4.0"

    r_art4 = _make_v3_row(2, license="CC-BY-NC-SA-4.0", source="musicorpus", archive="musicorpus")
    r_art4["license_spdx"] = "CC-BY-NC-SA-4.0"
    r_art4["archive_institution"] = "MusiCorpus (LINDAT)"
    r_art4["private_train_art4"] = True

    mf_mixed = tmp_path / "mixed_t1_t2.jsonl"
    mf_mixed.write_text(json.dumps(r_ccby) + "\n" + json.dumps(r_art4) + "\n", encoding="utf-8")

    ledger_mixed = tmp_path / "ledger_mixed"
    assert ahv.main([str(mf_mixed), "--strict", "--emit-legal-ledger", str(ledger_mixed)]) == 0
    # --tier1-only and --disallow-art4 MUST fail Exit 2 on mixed manifest
    assert ahv.main([str(mf_mixed), "--tier1-only"]) == 2
    assert ahv.main([str(mf_mixed), "--disallow-art4"]) == 2
    assert ahv.main([str(mf_mixed), "--strict", "--tier1-only"]) == 2

    summary_mixed = json.loads((ledger_mixed / "eu_ai_act_art53_summary.json").read_text(encoding="utf-8"))
    assert summary_mixed["manifest_lineage_tier"] == "TIER2_ART4_PRIVATE_TRAIN"
    assert summary_mixed["art4_private_train_slugs"] == {"musicorpus": 1}
    assert summary_mixed["license_compliance"]["manifest_lineage_tier"] == "TIER2_ART4_PRIVATE_TRAIN"
    assert summary_mixed["license_compliance"]["art4_private_train_slugs"] == {"musicorpus": 1}

    ccby_md = (ledger_mixed / "cc_by_attributions.md").read_text(encoding="utf-8")
    assert "NIFC (polishscores.org)" in ccby_md
    assert "MusiCorpus (LINDAT)" not in ccby_md
    assert "musicorpus" not in ccby_md.lower()

    # Pure Tier-1 manifest passes --tier1-only and emits TIER1_CLEAN_ROOM
    mf_t1 = tmp_path / "tier1_only.jsonl"
    mf_t1.write_text(json.dumps(r_ccby) + "\n", encoding="utf-8")
    ledger_t1 = tmp_path / "ledger_t1"
    assert ahv.main([str(mf_t1), "--strict", "--tier1-only", "--emit-legal-ledger", str(ledger_t1)]) == 0
    summary_t1 = json.loads((ledger_t1 / "eu_ai_act_art53_summary.json").read_text(encoding="utf-8"))
    assert summary_t1["manifest_lineage_tier"] == "TIER1_CLEAN_ROOM"
    assert summary_t1["art4_private_train_slugs"] == {}









"""CPU unit tests for Shift4 NorthStar-Vault-60 governance & blind evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import audit_hw_variance as audit  # noqa: E402
import eval_vault60_blind as blind  # noqa: E402


def _make_clean_row(**overrides) -> dict:
    base = {
        "image": "D:/tmp/clean_unrelated/page_999999.png",
        "bekerns": ["clef-G-2 key+0 time-4-4 quarter C 4 bar"],
        "layer_mask": 15,
        "domain": "printed",
        "license": "CC0-1.0",
        "source_id": "unrelated_clean_corpus_xyz",
        "work_id": "unrelated_work_xyz_999",
        "composer": "Unrelated Composer",
        "title": "Unrelated Study No 999",
        "xml_ref": {"sha256": "a" * 64},
        "generator": "musescore",
        "capture": "clean",
        "era": "19c",
        "style": "engraved",
        "purpose": "train",
        "tier": "T1_solo",
        "orientation": "portrait",
    }
    base.update(overrides)
    return base


def _make_fake_vault_blocklist(tmp_path: Path) -> Path:
    bl = {
        "schema_version": "vault60-blocklist-v1",
        "counts": {"total_pages": 60, "HWM": 25, "NC": 15, "ALS": 10, "CDR": 5, "RWP": 5},
        "page_ids": ["vault-hwm-01", "vault-nc-01"],
        "work_ids": ["nifc_chopin_sealed_work_01"],
        "manuscript_ids": ["polona_sealed_ms_777"],
        "composer_titles": ["chopin-fryderyk--sealed-nocturne-op99"],
        "image_stems": ["polona_sealed_ms_777_c0012"],
        "image_sha256s": ["1" * 64, "2" * 64],
        "source_sha256s": ["3" * 64],
        "image_phashes": ["0f0f0f0f0f0f0f0f"],
    }
    p = tmp_path / "vault60_blocklist.json"
    p.write_text(json.dumps(bl), encoding="utf-8")
    return p


def test_real_vault60_blocklist_present_and_well_formed():
    bl_path = MVD_DIR / "vault60_blocklist.json"
    assert bl_path.is_file(), "tmp-train/mvd/vault60_blocklist.json must exist"
    data = json.loads(bl_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "vault60-blocklist-v1"
    assert data["counts"] == {"total_pages": 60, "HWM": 25, "NC": 15, "ALS": 10, "CDR": 5, "RWP": 5}
    assert len(data["work_ids"]) >= 45
    assert len(data["manuscript_ids"]) >= 35
    assert len(data["image_sha256s"]) >= 40
    assert len(data["image_phashes"]) >= 40


def test_audit_hw_variance_enforces_vault60_blocklist(tmp_path: Path):
    vbl = audit.load_vault60_blocklist(_make_fake_vault_blocklist(tmp_path))
    assert vbl["loaded"] is True

    # 1. Clean unrelated row passes Vault-60 check
    clean = _make_clean_row()
    assert audit.check_vault60_blocklist(clean, vbl) is None

    # 2. work_id leak blocked
    r_wid = _make_clean_row(work_id="nifc_chopin_sealed_work_01")
    hit = audit.check_vault60_blocklist(r_wid, vbl)
    assert hit and hit.startswith("vault60_id:")

    # 3. manuscript_id leak blocked
    r_ms = _make_clean_row(manuscript_id="polona_sealed_ms_777")
    hit = audit.check_vault60_blocklist(r_ms, vbl)
    assert hit and hit.startswith("vault60_id:")

    # 4. SHA-256 leak blocked even on domain == "neg_control"!
    r_nc_sha = _make_clean_row(domain="neg_control", image_sha256="2" * 64)
    hit = audit.check_vault60_blocklist(r_nc_sha, vbl)
    assert hit and hit.startswith("vault60_sha256:")

    # 5. pHash leak blocked (exact & Hamming distance == 1 <= 4)
    r_phash = _make_clean_row(phash="0f0f0f0f0f0f0f0e")
    hit = audit.check_vault60_blocklist(r_phash, vbl)
    assert hit and hit.startswith("vault60_phash:")

    # 6. composer + title leak blocked
    r_ct = _make_clean_row(composer="Chopin, Fryderyk", title="Sealed Nocturne Op99")
    hit = audit.check_vault60_blocklist(r_ct, vbl)
    assert hit and hit.startswith("vault60_composer_title:")

    # 7. End-to-end audit_rows triggers P0 eval_leakage on neg_control Vault-60 SHA leak
    rep = audit.audit_rows(
        [clean, r_nc_sha],
        name="vault_leak_test",
        check_pixels=False,
        vault60_blocklist=vbl,
        min_distribution_rows=999,
    )
    codes = {b["code"] for b in rep["p0_blockers"]}
    assert "eval_leakage" in codes
    assert rep["p0_pass"] is False


def _make_mock_report(ns_score: float, hwm_q: float) -> dict:
    return {
        "composite": {"ns_score": ns_score},
        "domains": {
            "HWM": {"mean_q": hwm_q, "cfr": 0.16},
            "ALS": {"mean_q": 0.81, "cfr": 0.0},
            "CDR": {"mean_q": 0.94, "cfr": 0.0},
            "RWP": {"mean_q": 0.88, "cfr": 0.0},
        },
        "negative_controls": {"pass_rate": 0.9333, "n_total": 15, "n_passed": 14},
        "pages": [
            {
                "page_id": "vault-hwm-01",
                "domain": "HWM",
                "q_score": hwm_q,
                "image_path": "D:/tmp/secret_vault_image.jpg",
                "is_negative_control": False,
            },
            {
                "page_id": "vault-nc-01",
                "domain": "NC",
                "is_negative_control": True,
                "nc_passed": True,
                "image_path": "D:/tmp/secret_nc_image.jpg",
            },
        ],
    }


def test_eval_vault60_blind_suppresses_per_page_and_computes_delta_heur(tmp_path: Path, capsys):
    guarded_p = tmp_path / "guarded.json"
    raw_p = tmp_path / "raw.json"
    out_p = tmp_path / "agg_out.json"
    guarded_p.write_text(json.dumps(_make_mock_report(64.5, 0.52)), encoding="utf-8")
    raw_p.write_text(json.dumps(_make_mock_report(61.0, 0.48)), encoding="utf-8")

    rc = blind.main(
        [
            "--report-json",
            str(guarded_p),
            "--raw-report-json",
            str(raw_p),
            "--system-name",
            "uni-test",
            "--out",
            str(out_p),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert payload["NS_vault"] == pytest.approx(64.5)
    assert payload["HWM_vault"] == pytest.approx(0.52)
    assert payload["CFR_HWM_vault"] == pytest.approx(0.16)
    assert payload["NC_pass_rate"] == pytest.approx(0.9333)
    assert payload["ALS_vault"] == pytest.approx(0.81)
    assert payload["CDR_RWP_vault"] == pytest.approx(0.91)
    assert payload["NS_raw"] == pytest.approx(61.0)
    assert payload["delta_heur"] == pytest.approx(3.5)
    assert payload["delta_heur_HWM"] == pytest.approx(0.04)

    # Zero per-page IDs or image paths may leak in sealed output!
    assert "vault-hwm-01" not in captured
    assert "secret_vault_image.jpg" not in captured
    for bad_key in blind.FORBIDDEN_SEALED_KEYS:
        assert bad_key not in payload


def test_eval_vault60_blind_break_glass_refusal_and_audit_log(tmp_path: Path):
    guarded_p = tmp_path / "guarded.json"
    dump_p = tmp_path / "dump.json"
    audit_log = tmp_path / "break_glass_audit.jsonl"
    guarded_p.write_text(json.dumps(_make_mock_report(64.5, 0.52)), encoding="utf-8")

    # 1. Refused without --break-glass-audit
    rc1 = blind.main(["--report-json", str(guarded_p), "--dump-per-page", str(dump_p)])
    assert rc1 == 2
    assert not dump_p.exists()
    assert not audit_log.exists()

    # 2. Refused with too-short reason
    rc2 = blind.main(
        [
            "--report-json",
            str(guarded_p),
            "--dump-per-page",
            str(dump_p),
            "--break-glass-audit",
            "--break-glass-reason",
            "short",
            "--audit-log",
            str(audit_log),
        ]
    )
    assert rc2 == 2
    assert not dump_p.exists()

    # 3. Allowed with valid --break-glass-audit + reason, and logged append-only
    rc3 = blind.main(
        [
            "--report-json",
            str(guarded_p),
            "--dump-per-page",
            str(dump_p),
            "--break-glass-audit",
            "--break-glass-reason",
            "Authorized release audit for milestone v1.0",
            "--audit-log",
            str(audit_log),
        ]
    )
    assert rc3 == 0
    assert dump_p.is_file()
    assert audit_log.is_file()
    lines = audit_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["event"] == "VAULT60_BREAK_GLASS_AUDIT"
    assert "Authorized release audit" in rec["reason"]

#!/usr/bin/env python3
"""Unit tests for MegaCorpus-Digital-15GB harvester & Interior-GOLD shingle index."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import harvest_mega_digital_sources as hm
import build_interior_shingle_index as bi


def test_eval_blocklist_and_quarantine():
    bl = hm.GlobalEvalBlocklist()
    assert bl.is_blocked("String Quartet No. 17 K. 458", "Wolfgang Amadeus Mozart", "k458.mxl")
    assert bl.is_blocked("Maple Leaf Rag", "Scott Joplin", "joplin.krn")
    assert bl.is_blocked("Mazurka Op. 6 No. 2", "Frederic Chopin", "chopin.mxl")
    assert bl.is_blocked("Some Song", "Composer", "D:/tmp/cvc-muscima/foo.xml")
    assert bl.is_blocked("Some Song", "Composer", "https://gallica.bnf.fr/ark:/123")
    # LegalAudit-02 EU life+70 poet exclusions
    assert bl.is_blocked("Song", "Composer", "openscore-lieder/lc6245973.mxl")
    assert bl.is_blocked("Song", "Composer", "openscore-lieder/lc6198815.mxl")
    assert bl.is_blocked("Song", "Composer", "openscore-lieder/lc6990723.mxl")
    assert not bl.is_blocked("Nocturne Op. 9 No. 2", "Frederic Chopin", "chopin_op9_2.mxl")


def test_commercial_allowlist_and_20c_pd_gate():
    # Allowed 19c PD
    dy, era = hm.infer_death_year_and_era("Frederic Chopin", "Public Domain")
    assert dy == 1849 and era == "19c"
    ok, _ = hm.is_commercial_clean("Public Domain", "Frederic Chopin", "Nocturne Op. 9 No. 2", dy)
    assert ok

    # Allowed 20c PD (death <= 1950)
    dy2, era2 = hm.infer_death_year_and_era("Maurice Ravel", "Public Domain")
    assert dy2 == 1937 and era2 == "20c_21c"
    ok2, _ = hm.is_commercial_clean("Public Domain", "Maurice Ravel", "Pavane", dy2)
    assert ok2

    # Blocked CC-BY-NC-SA
    ok3, reason3 = hm.is_commercial_clean("CC-BY-NC-SA 4.0", "Wolfgang Amadeus Mozart", "Sonata", 1791)
    assert not ok3 and "blocked_license" in reason3

    # Blocked copyrighted modern franchise mislabeled as CC0 / PD
    ok4, reason4 = hm.is_commercial_clean("CC0-1.0", "Toby Fox", "Megalovania", None)
    assert not ok4 and reason4 == "copyrighted_franchise"
    ok5, reason5 = hm.is_commercial_clean("Public Domain", "Dmitri Shostakovich", "Symphony No. 5", None)
    assert not ok5 and reason5 == "copyrighted_franchise"

    # Blocked unverified PD composer
    ok6, reason6 = hm.is_commercial_clean("Public Domain", "Random Unknown Living Person", "My Song", None)
    assert not ok6 and reason6 == "pd_unverified_composer"

    # Allowed modern CC0 original
    dy7, era7 = hm.infer_death_year_and_era("Jane Doe", "CC0-1.0")
    assert era7 == "20c_21c"
    ok7, _ = hm.is_commercial_clean("CC0-1.0", "Jane Doe", "Original Etude No. 1", dy7)
    assert ok7


def test_legal_provenance_and_attribution_md():
    row = {
        "work_id": "test_prov_1",
        "title": "Nocturne Op. 9 No. 2",
        "composer": "Frederic Chopin",
        "death_year": 1849,
        "era": "19c",
        "source": "nifc_chopin",
        "license": "CC-BY-4.0",
        "format": "krn",
        "path": "D:/tmp/nifc-chopin-repo/foo.krn",
        "sha256": "a" * 64,
        "n_staves_est": 2,
    }
    hm.enrich_legal_provenance(row, "nifc_chopin", "CC-BY-4.0", rights_raw="CC-BY-4.0 NIFC")
    required_fields = (
        "source_repo", "source_url", "download_url", "license_spdx", "license_url",
        "rights_statement_raw", "attribution_required", "attribution_text",
        "commercial_use_allowed", "composer", "composer_death_year", "lyricist_death_year",
        "copyright_basis", "fetched_at_utc", "sha256", "tos_audit_note",
    )
    for f in required_fields:
        assert f in row, f"Missing legal provenance field: {f}"
    assert row["commercial_use_allowed"] is True
    assert row["license_spdx"] == "CC-BY-4.0"
    assert row["attribution_required"] is True
    assert "NIFC" in row["attribution_text"]
    assert row["composer_death_year"] == 1849

    attr_path = hm.TMP_ROOT / "test_attribution.md"
    hm.write_attribution_md([row], attr_path)
    txt = attr_path.read_text(encoding="utf-8")
    assert "nifc_chopin" in txt
    assert "CC-BY-4.0" in txt


def test_non_latin_detection():
    assert hm.has_non_latin("加藤 洋平")
    assert hm.has_non_latin("Чайковский")
    assert not hm.has_non_latin("Ludwig van Beethoven")


def test_shingle_invariance_and_sqlite_query():
    tmp_dir = hm.TMP_ROOT / "test_shingle_unit"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Create a tiny valid MusicXML score
    xml_path = tmp_dir / "sample_score.musicxml"
    notes_pitches = [("C", 4), ("E", 4), ("G", 4), ("A", 4), ("F", 4), ("D", 4), ("G", 4), ("C", 5)]
    notes_durs = [2, 1, 1, 2, 2, 1, 1, 4]
    note_xml = []
    for (st, oc), du in zip(notes_pitches, notes_durs):
        note_xml.append(f"<note><pitch><step>{st}</step><octave>{oc}</octave></pitch><duration>{du}</duration></note>")
    xml_content = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise><part id="P1"><measure number="1">'
        '<attributes><divisions>2</divisions></attributes>'
        + "".join(note_xml)
        + "</measure></part></score-partwise>"
    )
    xml_path.write_text(xml_content, encoding="utf-8")

    manifest = tmp_dir / "manifest.jsonl"
    manifest.write_text(
        json.dumps({
            "work_id": "test_w1",
            "title": "Test Melody",
            "composer": "Test Composer",
            "era": "19c",
            "source": "unit_test",
            "format": "musicxml",
            "path": str(xml_path),
        }) + "\n",
        encoding="utf-8",
    )

    idx_dir = tmp_dir / "idx"
    stats = bi.build_index(manifest_path=manifest, index_dir=idx_dir, workers=1)
    assert stats["indexed_works"] == 1
    assert stats["unique_shingles"] >= 3

    # Query transposed +7 semitones (different clef/key!) and 2x slower durations (different tempo!)
    midi_orig = [60, 64, 67, 69, 65, 62, 67, 72]
    dur_orig = [1.0, 0.5, 0.5, 1.0, 1.0, 0.5, 0.5, 2.0]
    query_stream = [(p + 7, d * 2.0, 1) for p, d in zip(midi_orig, dur_orig)]

    idx = bi.InteriorShingleIndex(idx_dir / "shingles.sqlite")
    hits = idx.query_notes(query_stream, top_k=3)
    idx.close()
    assert len(hits) == 1
    assert hits[0]["work_id"] == "test_w1"
    assert hits[0]["votes"] >= 3

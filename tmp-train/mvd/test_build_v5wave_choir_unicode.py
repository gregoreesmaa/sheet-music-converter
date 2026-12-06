"""Unit tests for V5Wave-Choir-Unicode-Lyrics builder & auditor."""

from __future__ import annotations

import json
import pathlib
import sys
import unicodedata
from typing import Any, Dict

import pytest

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import audit_hw_variance as ahv
import build_v5wave_choir_unicode as mod


def _make_valid_choir_row(**overrides: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "image": "D:/tmp/cpdl_pd/satb_001_p1.png",
        "bekerns": [
            "<schema:full> <part> <part_name> Soprano </text_span> clef-G-2 key-0 time-4/4 "
            "quarter C 4 <sys_lyr> Põh-ja-maa___ </text_span> "
            "<sys_lyr:2> Lõu-na-tuul‿ </text_span> "
            "<sys_lyr:3> Är-ka nüüd___ </text_span> "
            "<sys_lyr:4> Õi-ge tee </text_span> bar "
            "<part> <part_name> Alto </text_span> clef-G-2 quarter G 3 bar "
            "<part> <part_name> Tenor </text_span> clef-G-2 quarter E 3 bar "
            "<part> <part_name> Bass </text_span> clef-F-4 quarter C 3 bar"
        ],
        "layer_mask": 15,
        "domain": "printed",
        "license": "PDM 1.0",
        "source_id": "cpdl-pd",
        "xml_ref": {
            "sha256": "a" * 64,
            "xml_entry": "cpdl-pd/satb_001.musicxml",
            "page": [1, 2],
            "measures": [[1, 4]],
        },
        "generator": "musescore@4.4",
        "capture": "clean",
        "era": "19c",
        "style": "choral_satb",
        "purpose": "vocal_choral_satb",
        "tier": "T4_quartet_satb",
        "orientation": "portrait",
        "work_id": "cpdl_satb_001",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# 1. Commercial-Clean License & Quarantine Filtering
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw_lic", "expected_canon"),
    [
        ("CC0 1.0", "CC0 1.0"),
        ("cc0-1.0", "CC0 1.0"),
        ("PDM 1.0", "PDM 1.0"),
        ("Public Domain", "PDM 1.0"),
        ("CPDL-PD", "PDM 1.0"),
        ("CC-BY 4.0", "CC-BY 4.0"),
        ("CC-BY-4.0", "CC-BY 4.0"),
        ("MIT", "MIT"),
        ("Apache-2.0", "Apache-2.0"),
    ],
)
def test_commercial_license_allowlist_accepts(raw_lic: str, expected_canon: str) -> None:
    ok, canon, err = mod.normalize_commercial_license(raw_lic)
    assert ok is True
    assert canon == expected_canon
    assert err == ""


@pytest.mark.parametrize(
    "bad_lic",
    [
        "CC-BY-NC 4.0",
        "CC-BY-NC-SA 3.0",
        "CC-BY-SA 4.0",
        "Non-Commercial",
        "All Rights Reserved",
        "In Copyright",
        "GPL-3.0",
        "AGPL-3.0",
        "unknown",
        "",
        None,
    ],
)
def test_commercial_license_rejects_noncommercial_and_unknown(bad_lic: Any) -> None:
    row = _make_valid_choir_row(license=bad_lic)
    out, err = mod.filter_and_normalize_row(row)
    assert out is None
    assert err is not None
    assert err.startswith("license_")


@pytest.mark.parametrize(
    "bad_source",
    [
        "cvc-muscima",
        "debussy-omr",
        "bnf_gallica_123",
        "doremi",
        "rism-pdm-hw-intl",
        "hw-mozart-k458",
        "openewld",
    ],
)
def test_quarantined_sources_rejected(bad_source: str) -> None:
    row = _make_valid_choir_row(source_id=bad_source)
    out, err = mod.filter_and_normalize_row(row)
    assert out is None
    assert err is not None
    assert "quarantined_source" in err


def test_openewld_allowed_only_if_both_composer_and_lyricist_death_le_1950() -> None:
    blocked = _make_valid_choir_row(source_id="openewld", composer_death=1940, lyricist_death=1965)
    out_b, err_b = mod.filter_and_normalize_row(blocked)
    assert out_b is None
    assert err_b == "quarantined_source:openewld"

    allowed = _make_valid_choir_row(source_id="openewld", composer_death=1920, lyricist_death=1945)
    out_a, err_a = mod.filter_and_normalize_row(allowed)
    assert out_a is not None
    assert err_a is None


def test_20c_pd_gate_rejects_post_1950_death() -> None:
    row = _make_valid_choir_row(license="PDM 1.0", composer_death=1972)
    out, err = mod.filter_and_normalize_row(row)
    assert out is None
    assert err == "20c_pd_gate_failed:composer_death=1972"


# ---------------------------------------------------------------------------
# 2. Multi-Verse, Melisma & Unicode Diacritic Detection
# ---------------------------------------------------------------------------

def test_multiverse_melisma_and_diacritics_bekern() -> None:
    row = _make_valid_choir_row()
    out, err = mod.filter_and_normalize_row(row)
    assert err is None
    assert out is not None

    meta = out["choir_unicode_meta"]
    assert meta["max_verse"] == 4
    assert meta["verse_numbers"] == [1, 2, 3, 4]
    assert meta["has_multiverse"] is True
    assert meta["has_v3plus"] is True
    assert meta["has_melisma"] is True
    assert meta["is_choral_melisma_multiverse"] is True
    assert meta["has_hyphenated_syllables"] is True
    assert meta["has_latin_ext"] is True
    assert meta["has_diacritics"] is True
    assert "estonian_finnish" in meta["scripts"]
    assert out["var10"]["font_script"] == "latin_ext_diacritics"
    assert "choral_vocal" in out["var10"]["idiom"]
    assert ahv.validate_v3_row_schema(out) == []


@pytest.mark.parametrize(
    ("lyric_sample", "expected_script", "expected_font_script"),
    [
        ("Über allen Gipfeln ist Ruhß", "german", "latin_ext_diacritics"),
        ("Chœur d'été, déjà près de l'âme", "french", "latin_ext_diacritics"),
        ("Più dolce è la città", "italian", "latin_ext_diacritics"),
        ("Święta miłości kochanej ojczyzny", "polish", "latin_ext_diacritics"),
        ("Слава в вышних Богу___", "cyrillic", "nonlatin_unicode"),
        ("Κύριε ἐλέησον___", "greek", "nonlatin_unicode"),
        ("さくら さくら___", "cjk", "nonlatin_unicode"),
    ],
)
def test_multilingual_scripts_and_var10_font_script(
    lyric_sample: str, expected_script: str, expected_font_script: str
) -> None:
    bk = f"<schema:full> <part> clef-G-2 quarter C 4 <sys_lyr> {lyric_sample} </text_span> bar"
    row = _make_valid_choir_row(bekerns=[bk], source_id="polona")
    out, err = mod.filter_and_normalize_row(row)
    assert err is None
    assert out is not None
    assert expected_script in out["choir_unicode_meta"]["scripts"]
    assert out["choir_unicode_meta"]["has_diacritics"] is True
    assert out["var10"]["font_script"] == expected_font_script


def test_unicode_nfc_normalization_applied() -> None:
    # Decomposed 'e' + combining acute accent (NFD)
    nfd_lyric = "e\u0301te\u0301"
    bk = f"<schema:full> <part> clef-G-2 quarter C 4 <sys_lyr> {nfd_lyric} </text_span> bar"
    row = _make_valid_choir_row(bekerns=[bk])
    out, err = mod.filter_and_normalize_row(row)
    assert err is None
    assert out is not None
    assert unicodedata.is_normalized("NFC", out["bekerns"][0])
    assert "été" in out["bekerns"][0]


def test_musicxml_multiverse_melisma_analysis() -> None:
    xml_sample = """<?xml version="1.0" encoding="UTF-8"?>
    <score-partwise version="3.1">
      <identification><rights>CC0 1.0 Public Domain</rights></identification>
      <part id="P1"><measure number="1"><note>
        <lyric number="1"><syllabic>begin</syllabic><text>Głó</text><extend/></lyric>
        <lyric number="2"><syllabic>single</syllabic><text>Śpiew</text></lyric>
        <lyric number="3"><syllabic>single</syllabic><text>Życie</text></lyric>
      </note></measure></part>
    </score-partwise>
    """
    info = mod.analyze_musicxml_text(xml_sample)
    assert info["max_verse"] == 3
    assert info["has_v3plus"] is True
    assert info["has_melisma"] is True
    assert info["is_choral_melisma_multiverse"] is True
    assert info["has_hyphenated_syllables"] is True
    assert "polish" in info["scripts"]
    assert info["copyright_rights_leaks"] == []
    assert info["corrupt_unicode"] is None


# ---------------------------------------------------------------------------
# 3. U+FFFD, U+26A0 & Copyright <dir> Leak Rejection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_char", ["\ufffd", "\u26a0"])
def test_corrupt_unicode_rejected(bad_char: str) -> None:
    bk = f"<schema:full> <part> clef-G-2 quarter C 4 <sys_lyr> Hal-le{bad_char}lu-jah </text_span> bar"
    row = _make_valid_choir_row(bekerns=[bk])
    out, err = mod.filter_and_normalize_row(row)
    assert out is None
    assert err is not None
    assert err.startswith("corrupt_unicode:")


@pytest.mark.parametrize(
    "dir_payload",
    [
        "© 2021 Choir Press",
        "Copyright 1998 Edition Peters",
        "All Rights Reserved",
        "CCLI License #123456",
        "Downloaded from cpdl.org",
        "imslp.org",
    ],
)
def test_copyright_dir_leaks_rejected(dir_payload: str) -> None:
    bk = (
        f"<schema:full> <part> clef-G-2 quarter C 4 "
        f"<dir> {dir_payload} </text_span> "
        f"<sys_lyr> Ky-ri-e___ </text_span> bar"
    )
    row = _make_valid_choir_row(bekerns=[bk])
    out, err = mod.filter_and_normalize_row(row)
    assert out is None
    assert err is not None
    assert err.startswith("copyright_dir_leak:")


def test_harm_leaked_into_dir_rejected() -> None:
    bk = (
        "<schema:full> <part> clef-G-2 quarter C 4 "
        "<dir> Gmaj7 </text_span> "
        "<sys_lyr> A-men___ </text_span> bar"
    )
    row = _make_valid_choir_row(bekerns=[bk])
    out, err = mod.filter_and_normalize_row(row)
    assert out is None
    assert err == "harm_leaked_into_dir"


def test_musicxml_file_corrupt_or_copyright_rejected(tmp_path: pathlib.Path) -> None:
    bad_xml = tmp_path / "bad_rights.musicxml"
    bad_xml.write_text(
        "<score-partwise><identification><rights>© 2020 Modern Publisher All Rights Reserved</rights></identification></score-partwise>",
        encoding="utf-8",
    )
    row = _make_valid_choir_row(musicxml_path=str(bad_xml))
    out, err = mod.filter_and_normalize_row(row)
    assert out is None
    assert err is not None
    assert err.startswith("musicxml_copyright_rights:")


# ---------------------------------------------------------------------------
# 4. layer_mask=15 Strict Enforcement
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_mask", [0, 14, 7, None, "15", True])
def test_layer_mask_15_enforced(bad_mask: Any) -> None:
    row = _make_valid_choir_row(layer_mask=bad_mask)
    out, err = mod.filter_and_normalize_row(row)
    assert out is None
    assert err is not None
    assert err.startswith("invalid_layer_mask:")


# ---------------------------------------------------------------------------
# 5. End-to-End build_wave & CLI Audit Output
# ---------------------------------------------------------------------------

def test_build_wave_and_cli_end_to_end(tmp_path: pathlib.Path) -> None:
    candidates = [
        _make_valid_choir_row(image="D:/tmp/cpdl/p1.png", work_id="w1", source_id="cpdl-pd"),
        _make_valid_choir_row(
            image="D:/tmp/lieder/p2.png",
            work_id="w2",
            source_id="openscore-lieder",
            license="CC0-1.0",
            bekerns=[
                "<schema:full> <part> clef-G-2 quarter A 4 "
                "<sys_lyr> Ich träu-me___ </text_span> "
                "<sys_lyr:2> Von wei-tem </text_span> bar"
            ],
        ),
        # Should be rejected: CC-BY-NC
        _make_valid_choir_row(image="D:/tmp/bad/nc.png", license="CC-BY-NC 4.0"),
        # Should be rejected: layer_mask=14
        _make_valid_choir_row(image="D:/tmp/bad/lm14.png", layer_mask=14),
        # Should be rejected: U+FFFD
        _make_valid_choir_row(
            image="D:/tmp/bad/fffd.png",
            bekerns=["<schema:full> <part> clef-G-2 quarter C 4 <sys_lyr> Bad\ufffd </text_span> bar"],
        ),
        # Should be rejected: copyright <dir> leak
        _make_valid_choir_row(
            image="D:/tmp/bad/copy.png",
            bekerns=[
                "<schema:full> <part> clef-G-2 quarter C 4 "
                "<dir> © 2022 Publisher </text_span> <sys_lyr> Hi </text_span> bar"
            ],
        ),
    ]

    in_file = tmp_path / "candidates.jsonl"
    out_file = tmp_path / "manifest.jsonl"
    rep_file = tmp_path / "report.json"
    in_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in candidates) + "\n", encoding="utf-8")

    rc = mod.main(["--input", str(in_file), "--out", str(out_file), "--report-out", str(rep_file)])
    assert rc == 0

    emitted = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(emitted) == 2
    for row in emitted:
        assert row["layer_mask"] == 15
        assert ahv.validate_v3_row_schema(row) == []
        assert "var10" in row
        assert "choir_unicode_meta" in row

    rep = json.loads(rep_file.read_text(encoding="utf-8"))
    assert rep["kept_rows"] == 2
    assert rep["rejected_rows"] == 4
    assert rep["metrics"]["diacritics_pct"] == 100.0
    assert rep["metrics"]["choral_v3plus_pages"] == 1
    assert rep["metrics"]["choral_melisma_multiverse_pages"] == 1
    assert rep["hygiene"]["corrupt_unicode_leaks"] == 0
    assert rep["hygiene"]["copyright_dir_leaks"] == 0
    assert rep["v5_10d"]["choral_melisma_multiverse"]["pages"] == 1

    # Strict quotas should fail with exit code 2 because 1 < 150 melisma_multiverse pages
    rc_strict = mod.main(
        ["--input", str(in_file), "--out", str(out_file), "--report-out", str(rep_file), "--strict-quotas"]
    )
    assert rc_strict == 2

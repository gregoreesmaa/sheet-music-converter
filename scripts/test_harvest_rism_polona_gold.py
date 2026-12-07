#!/usr/bin/env python3
"""Unit tests for scripts/harvest_rism_polona_gold.py (100% CPU, zero network)."""
from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import harvest_rism_polona_gold as hrp


def test_polish_diacritics_and_composer_normalization():
    assert hrp.strip_accents("Żeleński, Władysław") == "Zelenski, Wladyslaw"
    assert hrp.normalize_composer("Żeleński, Władysław (1837-1921) Kompozytor") == "zelenski"
    assert hrp.normalize_composer("Chopin, Fryderyk (1810-1849)") == "chopin"
    assert hrp.normalize_composer("Moniuszko, Stanisław (1819-1872)") == "moniuszko"
    assert hrp.normalize_composer("Szymanowski, Karol (1882-1937)") == "szymanowski"
    assert hrp.normalize_composer("Tschaikowsky, Pjotr") == "tchaikovsky"


def test_death_year_and_commercial_clean_guardrail():
    assert hrp.parse_death_year(None, "Szymanowski, Karol (1882-1937)", "", "szymanowski") == 1937
    assert hrp.is_commercial_clean_death_ok(1937, 1915, "szymanowski") is True
    assert hrp.is_commercial_clean_death_ok(1957, 1920, "sibelius") is False
    assert hrp.is_commercial_clean_death_ok(None, None, "prokofiev") is False
    assert hrp.is_commercial_clean_death_ok(1948, 1930, "friedman") is True
    # Open-ended birth year (living/post-1950) must be rejected
    dy = hrp.parse_death_year(None, "Composer, Modern (1925-)", "", "modern")
    assert dy is not None and dy > 1950
    assert hrp.is_commercial_clean_death_ok(dy, None, "modern") is False


def test_era_classification():
    assert hrp.classify_era(1937, None) == "20c_21c"
    assert hrp.classify_era(1849, None) == "19c"
    assert hrp.classify_era(1750, None) == "<=18c"
    assert hrp.classify_era(None, 1918) == "20c_21c"


def test_catalog_key_extraction():
    assert "op:8:no:1" in hrp.extract_catalog_keys("Légende : pour piano : op. 8 no. 1", "stojowski")
    assert "op:25:no:6" in hrp.extract_catalog_keys("Pieśni Gabryelli : op. 25. No 6", "zelenski")
    assert "op:67:no:4" in hrp.extract_catalog_keys("Mazurka : Op. 67 No. 4", "chopin")
    assert "d:911" in hrp.extract_catalog_keys("Winterreise D. 911", "schubert")
    assert "bwv:846" in hrp.extract_catalog_keys("Präludium BWV 846", "bach")


def test_iiif_manifest_url_derivation_and_pdm_gate():
    assert hrp.derive_iiif_manifest_url(
        "D-Mbs", "http://www.mdz-nbn-resolving.de/urn/resolver.pl?urn=urn:nbn:de:bvb:12-bsb10333986-1"
    ) == "https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb10333986/manifest"
    assert hrp.derive_iiif_manifest_url(
        "D-B", "https://digital.staatsbibliothek-berlin.de/werkansicht/?PPN=PPN770123456"
    ) == "https://content.staatsbibliothek-berlin.de/dc/PPN770123456/manifest"
    assert hrp.derive_iiif_manifest_url(
        "CH-E", "https://iiif.rism.digital/manifest/ch/400011734.json"
    ) == "https://iiif.rism.digital/manifest/ch/400011734.json"
    assert hrp.derive_iiif_manifest_url(
        "D-Dl", "http://www.wasserzeichen-online.de/?ref=DE1935-2392E540"
    ) is None

    # D-Mbs strictly requires PDM/CC0
    ok, _ = hrp._manifest_is_pdm_clean("D-Mbs", {"license": "https://creativecommons.org/publicdomain/mark/1.0/"})
    assert ok is True
    ok, _ = hrp._manifest_is_pdm_clean("D-Mbs", {"license": "https://creativecommons.org/licenses/by-nc-sa/4.0/"})
    assert ok is False
    ok, _ = hrp._manifest_is_pdm_clean("D-Mbs", {})
    assert ok is False


def test_parse_rism_record_filters_prints_and_parses_manuscript():
    ms_xml = b"""<record>
      <controlfield tag="001">sources/450012345</controlfield>
      <datafield tag="100"><subfield code="a">Schumann, Robert</subfield><subfield code="d">1810-1856</subfield></datafield>
      <datafield tag="240"><subfield code="a">Kinderszenen</subfield><subfield code="n">op. 15</subfield></datafield>
      <datafield tag="593"><subfield code="a">Autograph manuscript</subfield></datafield>
      <datafield tag="852"><subfield code="a">D-B</subfield><subfield code="c">Mus.ms.autogr. Schumann 12</subfield></datafield>
      <datafield tag="856"><subfield code="u">https://digital.staatsbibliothek-berlin.de/werkansicht/?PPN=PPN881234567</subfield><subfield code="x">Digitized</subfield></datafield>
    </record>"""
    rec = hrp.parse_rism_record_bytes(ms_xml.replace(b"</record>", b""))
    assert rec is not None
    assert rec["siglum"] == "D-B"
    assert rec["iiif_manifest_url"] == "https://content.staatsbibliothek-berlin.de/dc/PPN881234567/manifest"

    print_xml = ms_xml.replace(b"Autograph manuscript", b"Print")
    assert hrp.parse_rism_record_bytes(print_xml.replace(b"</record>", b"")) is None

    # Gallica / BnF 856$u IIIF URLs must NEVER bypass quarantine
    assert hrp.is_usable_digital_url(
        "D-B", "https://gallica.bnf.fr/iiif/ark:/12148/btv1b52500001x/manifest.json", "IIIF"
    ) is False
    gallica_xml = ms_xml.replace(
        b"https://digital.staatsbibliothek-berlin.de/werkansicht/?PPN=PPN881234567",
        b"https://gallica.bnf.fr/iiif/ark:/12148/btv1b52500001x/manifest.json",
    )
    assert hrp.parse_rism_record_bytes(gallica_xml.replace(b"</record>", b"")) is None


def test_mutopia_license_gate_fails_closed(tmp_path):
    idx = object.__new__(hrp.DigitalIndex)
    idx.blocklist = type("_BL", (), {"is_blocked": staticmethod(lambda *a, **kw: False)})()
    idx.works = []
    idx.by_comp = hrp.defaultdict(list)
    idx.by_comp_cat = hrp.defaultdict(list)
    assert idx._is_allowed_mutopia_license("PDM 1.0") is True
    assert idx._is_allowed_mutopia_license("Public Domain") is True
    assert idx._is_allowed_mutopia_license("CC0 1.0") is True
    assert idx._is_allowed_mutopia_license("CC-BY-4.0") is True
    assert idx._is_allowed_mutopia_license("") is False
    assert idx._is_allowed_mutopia_license("CC-BY-3.0") is False
    assert idx._is_allowed_mutopia_license("CC-BY-ND-4.0") is False
    assert idx._is_allowed_mutopia_license("CC-BY-SA-4.0") is False
    assert idx._is_allowed_mutopia_license("CC-BY-NC-4.0") is False

    # End-to-end _load_mutopia using lic_by_slug and failing closed when missing
    import json
    (tmp_path / "mutopia_catalog_1377.json").write_text(
        json.dumps({
            "items": [
                {"slug": "chopin_ok", "license": "CC0 1.0"},
                {"slug": "chopin_bad30", "license": "CC-BY-3.0"},
            ]
        }),
        encoding="utf-8",
    )
    for sub in ("chopin_ok", "chopin_bad30", "chopin_missing"):
        d = tmp_path / sub
        d.mkdir()
        (d / f"{sub}.musicxml").write_text("<score-partwise/>", encoding="utf-8")
        (d / f"{sub}.json").write_text(
            json.dumps({"composer": "Chopin, Fryderyk", "title": f"Mazurka Op. 7 No. 1 ({sub})"}),
            encoding="utf-8",
        )
    idx._load_mutopia(tmp_path)
    loaded_titles = [w["title"] for w in idx.works]
    assert len(loaded_titles) == 1
    assert "chopin_ok" in loaded_titles[0]

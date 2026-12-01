#!/usr/bin/env python3
"""Unit tests for tmp-train/mvd/harvest_20c_modernist.py (CPU-only)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import harvest_20c_modernist as h20  # noqa: E402


def test_cpu_only_env() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""


def test_domain_allowlist_and_hard_blocks() -> None:
    assert h20.is_allowed_url("https://iiif.slub-dresden.de/iiif/2/12345/manifest.json")
    assert h20.is_allowed_url("https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb123456/manifest")
    assert h20.is_allowed_url("https://www.e-manuscripta.ch/i3f/v20/99999/manifest")
    assert h20.is_allowed_url("https://polona2.pl/api/entities/abc123")
    assert h20.is_allowed_url("https://iiif.onb.ac.at/presentation/ABO/+Z123/manifest")
    assert h20.is_allowed_url("https://content.staatsbibliothek-berlin.de/dc/PPN12345/manifest")

    # Hard-blocked domains
    assert not h20.is_allowed_url("https://gallica.bnf.fr/iiif/ark:/12148/btv1b123/manifest.json")
    assert not h20.is_allowed_url("https://data.bnf.fr/12345")
    assert not h20.is_allowed_url("https://cvc.uab.es/cvcmuscima/foo.jpg")
    assert not h20.is_allowed_url("https://example.org/manifest.json")


def test_commercial_license_gate() -> None:
    ok, lic = h20.verify_commercial_license(["https://creativecommons.org/publicdomain/mark/1.0/"])
    assert ok and lic == "PDM 1.0"

    ok, lic = h20.verify_commercial_license(["Public Domain Mark 1.0"])
    assert ok and lic == "PDM 1.0"

    ok, lic = h20.verify_commercial_license(["https://creativecommons.org/publicdomain/zero/1.0/"])
    assert ok and lic == "CC0"

    ok, lic = h20.verify_commercial_license(["https://creativecommons.org/licenses/by/4.0/"])
    assert ok and lic == "CC-BY-4.0"

    ok, lic = h20.verify_commercial_license([
        "Domena Publiczna. Wolno zwielokrotniać, nawet w celach komercyjnych."
    ])
    assert ok and lic == "PDM 1.0"

    # Rejections
    for bad in (
        ["https://creativecommons.org/licenses/by-nc/4.0/"],
        ["CC-BY-NC-SA 4.0"],
        ["CC-BY-ND 4.0"],
        ["In Copyright - http://rightsstatements.org/vocab/InC/1.0/"],
        ["gallica.bnf.fr / Bibliothèque nationale de France"],
        ["Non-commercial use only"],
        ["All rights reserved"],
        ["CVC-MUSCIMA"],
        [""],
    ):
        ok, _ = h20.verify_commercial_license(bad)
        assert not ok, f"Should have rejected: {bad}"


def test_composer_death_year_gate() -> None:
    # Registry composers (death <= 1950)
    for raw, exp_canon, exp_death in (
        ("Mahler, Gustav (1860-1911)", "Mahler, Gustav", 1911),
        ("Reger, Max", "Reger, Max", 1916),
        ("Strauss, Richard (1864-1949)", "Strauss, Richard", 1949),
        ("Szymanowski, Karol (1882-1937)", "Szymanowski, Karol", 1937),
        ("Webern, Anton", "Webern, Anton", 1945),
        ("Bartók, Béla (1881-1945)", "Bartok, Bela", 1945),
        ("Busoni, Ferruccio", "Busoni, Ferruccio", 1924),
        ("Janáček, Leoš", "Janacek, Leos", 1928),
    ):
        canon, death, safe = h20.resolve_composer_and_death_year(raw)
        assert safe, f"Expected safe for {raw}"
        assert canon == exp_canon
        assert death == exp_death

    # Fallback explicit lifespan <= 1950
    canon, death, safe = h20.resolve_composer_and_death_year("Müller, Karl (1872-1941)")
    assert safe and death == 1941

    # Hard rejections (> 1950, still alive, unknown death, or wrong namesake)
    for bad in (
        "Schoenberg, Arnold (1874-1951)",
        "Prokofiev, Sergei",
        "Sibelius, Jean (1865-1957)",
        "Schoeck, Othmar (1886-1957)",
        "Stravinsky, Igor",
        "Nowak, Jan (1947- )",
        "Unknown Composer",
        "Strauss, Johann (1825-1899)",
        "Berg, Johann (1810-1880)",
    ):
        _, _, safe = h20.resolve_composer_and_death_year(bad)
        assert not safe, f"Should have rejected: {bad}"


def test_20c_date_filter() -> None:
    assert h20.is_20c_modernist_date_ok(1912, 1937, "Szymanowski, Karol")
    assert h20.is_20c_modernist_date_ok(1900, 1916, "Reger, Max")
    assert h20.is_20c_modernist_date_ok(1949, 1949, "Strauss, Richard")
    assert h20.is_20c_modernist_date_ok(None, 1924, "Busoni, Ferruccio")

    # Reject out-of-window dates or post-1950 death
    assert not h20.is_20c_modernist_date_ok(1885, 1921, "Saint-Saens, Camille")
    assert not h20.is_20c_modernist_date_ok(1952, 1949, "Strauss, Richard")
    assert not h20.is_20c_modernist_date_ok(1920, 1951, "Schoenberg, Arnold")
    assert not h20.is_20c_modernist_date_ok(1910, 1897, "Brahms, Johannes")


def test_instrumentation_style_classifier() -> None:
    assert h20.classify_instrumentation_style("Symphonie Nr. 9 Partitur") == "orchestral"
    assert h20.classify_instrumentation_style("Streichquartett op. 109") == "string_quartet"
    assert h20.classify_instrumentation_style("Die ägyptische Helena. Skizzen") == "sketch_autograph"
    assert h20.classify_instrumentation_style("Klaviersonate op. 21") == "piano"
    assert h20.classify_instrumentation_style("Klaviertrio op. 102") == "chamber"
    assert h20.classify_instrumentation_style("Sechs Lieder für Singstimme") == "vocal_lied"


def test_eval_exclusions() -> None:
    slugs = h20.load_all_eval_slugs()
    assert h20.is_eval_excluded("Lieder eines fahrenden Gesellen", "Mahler, Gustav", "w1", slugs)[0]
    assert h20.is_eval_excluded("String Quartet K.458", "Mozart", "hw-mozart-k458", slugs)[0]
    assert h20.is_eval_excluded("Lindaraja", "Debussy", "w2", slugs)[0]
    assert not h20.is_eval_excluded("Symphonie Nr. 5", "Mahler, Gustav", "rism20c_999999", slugs)[0]


def test_tdm_and_403_skip() -> None:
    sess = MagicMock()
    resp_tdm = MagicMock()
    resp_tdm.headers = {"TDM-Reservation": "1"}
    resp_tdm.status_code = 200
    sess.get.return_value = resp_tdm

    h20._TDM_OPTED_OUT_HOSTS.clear()
    h20._BLOCKED_403_HOSTS.clear()

    out = h20.http_get(sess, "https://polona2.pl/api/entities/test", retries=1)
    assert out is None
    assert "polona2.pl" in h20._TDM_OPTED_OUT_HOSTS
    h20._TDM_OPTED_OUT_HOSTS.clear()

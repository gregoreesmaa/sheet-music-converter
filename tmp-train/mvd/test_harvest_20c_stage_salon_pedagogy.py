#!/usr/bin/env python3
"""Unit tests for tmp-train/mvd/harvest_20c_stage_salon_pedagogy.py (CPU-only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import harvest_20c_stage_salon_pedagogy as h


def test_license_verification_strict() -> None:
    # Accepted commercial-safe licenses
    for lic, expected in (
        (["https://creativecommons.org/publicdomain/mark/1.0/"], "PDM 1.0"),
        (["Public Domain Mark 1.0"], "PDM 1.0"),
        (["https://creativecommons.org/publicdomain/zero/1.0/"], "CC0"),
        (["https://creativecommons.org/licenses/by/4.0/"], "CC-BY-4.0"),
        (["Domena publiczna. Wolno używać w celach komercyjnych."], "PDM 1.0"),
    ):
        ok, norm = h.verify_license_text(lic)
        assert ok, f"Expected accept for {lic}, got {norm}"
        assert norm == expected

    # Rejected non-commercial / ND / InC / Gallica / VGWort
    for bad in (
        [],
        [""],
        ["https://creativecommons.org/licenses/by-nc-sa/4.0/"],
        ["https://rightsstatements.org/vocab/NoC-NC/1.0/"],
        ["https://rightsstatements.org/vocab/InC/1.0/"],
        ["https://creativecommons.org/licenses/by-nd/4.0/"],
        ["https://digitale-sammlungen.de/en/rightsstatement-vgwort"],
        ["https://gallica.bnf.fr/ark:/12148/btv1b550064234"],
        ["All rights reserved"],
        ["Chronione prawem autorskim"],
        ["Urheberrechtsschutz 1.0"],
    ):
        ok, reason = h.verify_license_text(bad)
        assert not ok, f"Expected reject for {bad}, got accepted ({reason})"


def test_creator_death_years() -> None:
    # All deceased <= 1950 (Leo Fall 1873-1925, Schanzer 1875-1944, Welisch 1875-1941)
    ok, tag = h.check_creator_death_years(
        [
            "<span>Fall, Leo, 1873-1925 [KomponistIn]</span>",
            "<span>Schanzer, Rudolph, 1875-1944 [LibrettistIn]</span>",
            "<span>Welisch, Ernst, 1875-1941 [LibrettistIn]</span>",
        ],
        require_all_verified=True,
    )
    assert ok and "1944" in tag

    # Any creator deceased > 1950 -> REJECT
    ok2, reason2 = h.check_creator_death_years(
        ["Fall, Leo, 1873-1925", "Korngold, Erich Wolfgang, 1897-1957"],
        require_all_verified=False,
    )
    assert not ok2 and "1957" in reason2

    # Open birth span -> REJECT
    ok3, _ = h.check_creator_death_years(["Kowalski, Jan, 1912-"], require_all_verified=False)
    assert not ok3

    # Missing death year when require_all_verified=True (ONB v3 rule) -> REJECT
    ok4, _ = h.check_creator_death_years(["Anonymous"], require_all_verified=True)
    assert not ok4


def test_extract_20c_year() -> None:
    assert h.extract_20c_year(["1922"]) == 1922
    assert h.extract_20c_year(["[um 1905]"]) == 1905
    assert h.extract_20c_year(["1939-01-01T00:00:00"]) == 1939
    assert h.extract_20c_year(["1900"]) == 1900
    assert h.extract_20c_year(["1950"]) == 1950

    # Outside 1900-1950 -> None
    assert h.extract_20c_year(["1899"]) is None
    assert h.extract_20c_year(["1951"]) is None
    assert h.extract_20c_year(["1920-1962"]) is None
    assert h.extract_20c_year(["[19. Jh.]"]) is None


def test_domain_allowlist_and_antibot() -> None:
    assert h.is_allowed_url("https://api.onb.ac.at/iiif/presentation/v3/manifest/100402C2")
    assert h.is_allowed_url("https://polona2.pl/api/entities/MTA3NzgzMzI4")
    assert h.is_allowed_url("https://www.e-manuscripta.ch/i3f/v20/12345/manifest")
    assert h.is_allowed_url("https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb00106380/manifest")
    assert not h.is_allowed_url("https://gallica.bnf.fr/iiif/ark:/12148/btv1b550064234/manifest.json")
    assert not h.is_allowed_url("https://bnf.fr/something")
    assert not h.is_allowed_url("https://example.com/manifest.json")

    incap = SimpleNamespace(
        status_code=200,
        headers={"Content-Type": "text/html"},
        content=b"<html><script src='/_Incapsula_Resource?SWJIYLWA=1'></script></html>",
        text="<html><script src='/_Incapsula_Resource?SWJIYLWA=1'></script></html>",
    )
    assert h.is_antibot_response(incap)  # type: ignore[arg-type]

    normal_json = SimpleNamespace(
        status_code=200,
        headers={"Content-Type": "application/json"},
        content=b'{"hits":[]}',
        text='{"hits":[]}',
    )
    assert not h.is_antibot_response(normal_json)  # type: ignore[arg-type]


def test_eval_exclusions() -> None:
    assert h.is_eval_excluded("String Quartet K. 458", "Mozart")[0]
    assert h.is_eval_excluded("Six Little Piano Pieces Op. 19", "Schoenberg")[0]
    assert h.is_eval_excluded("Berceuse heroique", "Claude Debussy")[0]
    assert h.is_eval_excluded("Maple Leaf Rag", "Scott Joplin")[0]
    assert not h.is_eval_excluded("Madame Pompadour : Operette in 3 Akten", "Leo Fall")[0]


def test_genre_classification() -> None:
    assert h.classify_genre_purpose("Kinomusik : Stummfilm cue sheet")[0] == "silent_film_cue"
    assert h.classify_genre_purpose("Madame Pompadour : Operette in drei Akten")[0] == "stage_operetta_theater"
    assert h.classify_genre_purpose("Kontrapunkt-Übungen und Fugenexpositionen")[0] == "conservatory_pedagogy"
    assert h.classify_genre_purpose("Klavierauszug mit Dirigierstrichen, Skizzen")[0] == "rehearsal_conductor_sketch"
    assert h.classify_genre_purpose("Wiener Walzer für Klavier und Gesang")[0] == "salon_dance_vocal"


def test_music_page_sanity_and_jpeg_encoder() -> None:
    # 1. Blank page -> rejected
    blank = Image.new("RGB", (1000, 1400), (245, 240, 230))
    ok, _, _, reason = h.check_music_page_sanity(blank)
    assert not ok and "blank" in reason

    # 2. Dark cover -> rejected
    dark = Image.new("RGB", (1000, 1400), (30, 25, 20))
    ok_d, _, _, _ = h.check_music_page_sanity(dark)
    assert not ok_d

    # 3. Synthetic music page with 4 staves, barlines, and noteheads -> accepted
    score = Image.new("RGB", (1800, 2200), (242, 236, 222))
    dr = ImageDraw.Draw(score)
    for s_idx in range(4):
        y0 = 220 + s_idx * 450
        for line_i in range(5):
            y = y0 + line_i * 22
            dr.line([(160, y), (1640, y)], fill=(40, 35, 30), width=3)
        # Vertical barlines
        for bx in (160, 520, 900, 1280, 1640):
            dr.line([(bx, y0), (bx, y0 + 88)], fill=(35, 30, 25), width=4)
        # Noteheads + stems
        for nx in range(210, 1600, 55):
            ny = y0 + ((nx // 55) % 5) * 20
            dr.ellipse([(nx - 10, ny - 7), (nx + 10, ny + 7)], fill=(30, 25, 20))
            dr.line([(nx + 9, ny), (nx + 9, ny - 55)], fill=(30, 25, 20), width=3)

    ok_s, n_staves, n_bars, reason_s = h.check_music_page_sanity(score)
    assert ok_s, f"Expected synthetic music page to pass, got {reason_s} (staves={n_staves}, bars={n_bars})"
    assert n_staves >= 4 and n_bars >= 4

    jpg_bytes, ow, oh = h.encode_jpeg_max_dim(score, max_dim=1600, quality=85)
    assert max(ow, oh) == 1600
    assert jpg_bytes[:2] == b"\xff\xd8"


def test_dedup_against_50k_manifest(tmp_path: Path) -> None:
    m50k = tmp_path / "m50k.jsonl"
    m50k.write_text(
        json.dumps(
            {
                "work_id": "polona_XYZ123",
                "manifest_url": "https://polona2.pl/api/entities/XYZ123",
                "canvas_idx": 4,
                "sha256": "deadbeef" * 8,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_m = tmp_path / "out.jsonl"
    seen_pages, seen_wids, seen_sha, _, _, _, cnt = h.load_existing_dedup_state(out_m, [m50k])
    assert cnt == 0
    assert "polona_XYZ123" in seen_wids
    assert ("https://polona2.pl/api/entities/XYZ123", 4) in seen_pages
    assert ("deadbeef" * 8) in seen_sha


if __name__ == "__main__":
    import tempfile

    test_license_verification_strict()
    test_creator_death_years()
    test_extract_20c_year()
    test_domain_allowlist_and_antibot()
    test_eval_exclusions()
    test_genre_classification()
    test_music_page_sanity_and_jpeg_encoder()
    with tempfile.TemporaryDirectory() as td:
        test_dedup_against_50k_manifest(Path(td))
    print("ALL UNIT TESTS PASSED!")

#!/usr/bin/env python3
"""Unit tests for scripts/harvest_loc_20c_gold.py."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import harvest_loc_20c_gold as hloc


# ---------------------------------------------------------------------------
# 1. Rights / Public Domain Filter
# ---------------------------------------------------------------------------

def test_loc_pd_rights_accepts_no_known_restrictions() -> None:
    item = {
        "access_restricted": False,
        "rights_advisory": "No known restrictions on publication.",
    }
    ok, rsn = hloc.is_loc_public_domain(item)
    assert ok is True
    assert rsn == "ok"


@pytest.mark.parametrize(
    "item,expected_prefix",
    [
        ({"access_restricted": True, "rights_advisory": "No known restrictions"}, "access_restricted"),
        ({"access_restricted": False, "rights_advisory": ""}, "missing_rights_advisory"),
        ({"access_restricted": False, "rights_advisory": "In copyright. Permission required."}, "rights_negative"),
        ({"access_restricted": False, "rights_advisory": "CC-BY-NC-4.0 non-commercial"}, "rights_negative"),
        ({"access_restricted": False, "rights_advisory": "See Library of Congress for details."}, "no_explicit_pd_statement"),
    ],
)
def test_loc_pd_rights_rejects_restricted_or_unclear(item: dict, expected_prefix: str) -> None:
    ok, rsn = hloc.is_loc_public_domain(item)
    assert ok is False
    assert rsn.startswith(expected_prefix)


# ---------------------------------------------------------------------------
# 2. Manuscript / Holograph Format Filter
# ---------------------------------------------------------------------------

def test_is_manuscript_item() -> None:
    assert hloc.is_manuscript_item({"original_format": ["notated music"], "title": "Stars and Stripes [holograph]"})[0]
    assert hloc.is_manuscript_item({"original_format": ["manuscript/mixed material"], "title": "March"})[0]
    assert not hloc.is_manuscript_item({"original_format": ["notated music"], "title": "Stars and Stripes (printed edition)"})[0]


# ---------------------------------------------------------------------------
# 3. Composer & Lyricist Death <= 1950 Filter
# ---------------------------------------------------------------------------

def test_death_filter_allows_pd_20c_and_19c_composers() -> None:
    ok, _, comp, dy, era = hloc.check_composer_and_lyricist_death(
        {"contributor": ["Sousa, John Philip, 1854-1932"], "title": "The Stars and Stripes Forever"}
    )
    assert ok and comp == "sousa" and dy == 1932 and era == "20c_21c"

    ok, _, comp, dy, era = hloc.check_composer_and_lyricist_death(
        {"contributor": ["Gershwin, George, 1898-1937"], "title": "Rhapsody in Blue (piano solo holograph)"}
    )
    assert ok and comp == "gershwin" and dy == 1937 and era == "20c_21c"

    ok, _, comp, dy, era = hloc.check_composer_and_lyricist_death(
        {"contributor": ["Brahms, Johannes, 1833-1897"], "title": "Intermezzo, Op. 118, No. 2"}
    )
    assert ok and comp == "brahms" and dy == 1897 and era == "19c"

    ok, _, comp, dy, era = hloc.check_composer_and_lyricist_death(
        {"contributor": ["Rachmaninoff, Sergei, 1873-1943"], "title": "Prelude in C-sharp minor, Op. 3, No. 2"}
    )
    assert ok and comp == "rachmaninoff" and dy == 1943 and era == "20c_21c"


@pytest.mark.parametrize(
    "item",
    [
        {"contributor": ["Copland, Aaron, 1900-1990"], "title": "Appalachian Spring"},
        {"contributor": ["Gershwin, George, 1898-1937", "Gershwin, Ira, 1896-1983"], "title": "I Got Rhythm"},
        {"contributor": ["Gershwin, George, 1898-1937"], "title": "Summertime, song with lyrics"},
        {"contributor": ["Stravinsky, Igor, 1882-1971"], "title": "The Rite of Spring"},
        {"contributor": ["Prokofiev, Sergei, 1891-1953"], "title": "Peter and the Wolf"},
        {"contributor": ["Rachmaninoff, Sergei, 1873-1943", "Bunin, Ivan, 1870-1953"], "title": "Six Songs, Op. 38"},
        {"contributor": ["Unknown Composer, 1880-1962"], "title": "Sonata in D"},
    ],
)
def test_death_filter_rejects_post_1950_composers_and_lyricists(item: dict) -> None:
    ok, _rsn, _comp, _dy, _era = hloc.check_composer_and_lyricist_death(item, max_death_year=1950)
    assert ok is False


def test_death_filter_allows_parsed_pre_1950_unknown_composer() -> None:
    ok, rsn, comp, dy, era = hloc.check_composer_and_lyricist_death(
        {"contributor": ["Pryor, Arthur, 1870-1942"], "title": "The Whistler and His Dog"}
    )
    assert ok and rsn == "ok_parsed_death" and comp == "pryor" and dy == 1942 and era == "20c_21c"


# ---------------------------------------------------------------------------
# 4. Digital Score Catalog Matcher
# ---------------------------------------------------------------------------

def test_catalog_matcher_opus_and_title_matching(tmp_path: Path) -> None:
    cat = hloc.DigitalScoreCatalog()
    f1 = tmp_path / "brahms_op118_no2.mxl"
    f2 = tmp_path / "sousa_stars_and_stripes.mxl"
    f3 = tmp_path / "chopin_op28_no4.mxl"
    for f in (f1, f2, f3):
        f.write_bytes(b"mock")

    cat.add_work(
        hloc.DigitalWork(
            work_id="pdmx_brahms_118_2",
            composer_surname="brahms",
            composer_raw="Brahms, Johannes",
            title="Intermezzo in A major, Op. 118, No. 2",
            source="pdmx_curated",
            license_str="CC0-1.0",
            fmt="mxl",
            path=str(f1),
            catalog_keys=hloc.extract_catalog_keys("Intermezzo in A major, Op. 118, No. 2"),
            title_tokens=hloc.extract_distinctive_title_tokens("Intermezzo in A major, Op. 118, No. 2"),
            norm_title="intermezzo in a major op 118 no 2",
        )
    )
    cat.add_work(
        hloc.DigitalWork(
            work_id="pdmx_sousa_stars",
            composer_surname="sousa",
            composer_raw="Sousa, John Philip",
            title="The Stars and Stripes Forever",
            source="pdmx_curated",
            license_str="CC0-1.0",
            fmt="mxl",
            path=str(f2),
            catalog_keys=hloc.extract_catalog_keys("The Stars and Stripes Forever"),
            title_tokens=hloc.extract_distinctive_title_tokens("The Stars and Stripes Forever"),
            norm_title="the stars and stripes forever",
        )
    )
    cat.add_work(
        hloc.DigitalWork(
            work_id="nifc_chopin_28_4",
            composer_surname="chopin",
            composer_raw="Chopin, Frederic",
            title="Prelude Op. 28 No. 4",
            source="nifc_chopin",
            license_str="CC-BY-4.0",
            fmt="mxl",
            path=str(f3),
            catalog_keys=hloc.extract_catalog_keys("Prelude Op. 28 No. 4"),
            title_tokens=hloc.extract_distinctive_title_tokens("Prelude Op. 28 No. 4"),
            norm_title="prelude op 28 no 4",
        )
    )

    m1 = cat.match("brahms", "Klavierstucke, Op. 118, No. 2 (holograph)")
    assert len(m1) == 1
    assert m1[0][2].work_id == "pdmx_brahms_118_2"
    assert m1[0][0] >= 1.0

    m2 = cat.match("sousa", "The Stars and Stripes Forever : march (manuscript)")
    assert len(m2) == 1
    assert m2[0][2].work_id == "pdmx_sousa_stars"

    # Cross-composer isolation
    assert cat.match("brahms", "Prelude Op. 28 No. 4") == []


# ---------------------------------------------------------------------------
# 5. End-to-End Offline Harvest & Cloudflare Detection
# ---------------------------------------------------------------------------

def test_harvest_items_offline_stages_scores_and_filters(tmp_path: Path) -> None:
    score_file = tmp_path / "sousa_stars.mxl"
    score_file.write_bytes(b"PK_MOCK_MXL")

    cat = hloc.DigitalScoreCatalog()
    cat.add_work(
        hloc.DigitalWork(
            work_id="pdmx_sousa_stars",
            composer_surname="sousa",
            composer_raw="Sousa, John Philip",
            title="The Stars and Stripes Forever",
            source="pdmx_curated",
            license_str="CC0-1.0",
            fmt="mxl",
            path=str(score_file),
            catalog_keys=[],
            title_tokens=hloc.extract_distinctive_title_tokens("The Stars and Stripes Forever"),
            norm_title="the stars and stripes forever",
        )
    )

    raw_items = [
        {
            "id": "https://www.loc.gov/item/ihas.200033281/",
            "title": "The Stars and Stripes Forever [holograph manuscript]",
            "contributor": ["Sousa, John Philip, 1854-1932"],
            "original_format": ["notated music", "manuscript"],
            "rights_advisory": "No known restrictions on publication.",
            "access_restricted": False,
        },
        {
            "id": "https://www.loc.gov/item/copland.999/",
            "title": "Appalachian Spring [holograph manuscript]",
            "contributor": ["Copland, Aaron, 1900-1990"],
            "original_format": ["notated music", "manuscript"],
            "rights_advisory": "No known restrictions on publication.",
            "access_restricted": False,
        },
    ]

    guard = hloc.EvalBlocklistGuard(v03_blocklist_path=tmp_path / "nonexistent.json")
    out_dir = tmp_path / "out_loc"
    report = hloc.harvest_items(raw_items, cat, guard, out_dir, client=None, download=False)
    assert report["matched_works_count"] == 1
    assert report["stats"]["rej_death:excluded_creator"] == 1
    assert (out_dir / "matched_works.jsonl").is_file()
    mw = json.loads((out_dir / "matched_works.jsonl").read_text(encoding="utf-8").strip())
    assert mw["composer"] == "sousa"
    assert mw["era"] == "20c_21c"
    assert Path(mw["top_match"]["digital_path"]).is_file()


def test_cloudflare_challenge_detection() -> None:
    cf_resp = SimpleNamespace(
        status_code=403,
        headers={"server": "cloudflare"},
        text="<!DOCTYPE html><title>Just a moment...</title>",
    )
    assert hloc.PoliteLocClient._is_cloudflare_challenge(cf_resp) is True

    normal_403 = SimpleNamespace(
        status_code=403,
        headers={"server": "nginx"},
        text="Access denied for this item",
    )
    assert hloc.PoliteLocClient._is_cloudflare_challenge(normal_403) is False

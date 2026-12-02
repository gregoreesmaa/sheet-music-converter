#!/usr/bin/env python3
"""Unit tests for tmp-train/mvd/match_cross_archive_gold.py (CPU-only)."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import fingerprint_harvester as fh  # noqa: E402
import match_cross_archive_gold as mcag  # noqa: E402


def test_license_and_exclusion_gates() -> None:
    assert mcag.is_commercial_clean_license("PDM 1.0")
    assert mcag.is_commercial_clean_license("creativecommons.org/publicdomain/mark/1.0")
    assert mcag.is_commercial_clean_license("CC0-1.0")
    assert mcag.is_commercial_clean_license("CC-BY-4.0")
    assert mcag.is_commercial_clean_license("EU-POPC2-PD-Art14")
    assert not mcag.is_commercial_clean_license("")
    assert not mcag.is_commercial_clean_license("CC-BY-NC-4.0")
    assert not mcag.is_commercial_clean_license("All Rights Reserved")
    assert not mcag.is_commercial_clean_license("Non-Commercial Public Domain")

    assert mcag.is_excluded_path(r"D:\tmp\debussy-omr\train_pages\p1.jpg")
    assert mcag.is_excluded_path(r"D:\tmp\corpus10x\openewld\scores\foo.mxl")
    assert mcag.is_excluded_path(r"D:\tmp\corpus10x-NC\cvc-muscima\p1.png")
    assert mcag.is_excluded_path(r"D:\tmp\rism-pdm-hw-intl\pages\x.jpg")
    assert not mcag.is_excluded_path(r"D:\tmp\openscore-sq-repo\scores\Mozart\sq1.mxl")


def test_composer_and_catalog_extraction() -> None:
    assert mcag.extract_composer("Bach, Johann Sebastian (1685-1750)") == "bach"
    assert mcag.extract_composer("Bach, Carl Philipp Emanuel") == ""
    assert mcag.extract_composer("Haydn, Michael") == "mhaydn"
    assert mcag.extract_composer("Schumann, Clara") == "cschumann"
    assert mcag.extract_composer("Partitas; BWV 830") == "bach"
    assert mcag.extract_composer("Quartet; KV 387") == "mozart"

    cats_bwv = mcag.extract_catalog_keys("Schau lieber Gott; BWV 153/5; BWV Anh. 114")
    assert "bwv:153" in cats_bwv
    assert "bwv:153:5" in cats_bwv
    assert "bwv:114" not in cats_bwv

    cats_op = mcag.extract_catalog_keys("Prelude Op. 28 No. 15, Hob. III:77, D. 958, WoO 59")
    assert {"op:28", "op:28:15", "hob:iii:77", "d:958", "woo:59"} <= cats_op
    assert mcag.is_specific_catalog_key("op:28:15")
    assert not mcag.is_specific_catalog_key("op:28")
    assert mcag.is_specific_catalog_key("bwv:846")


def test_title_normalization_and_generic_rejection() -> None:
    phrase, toks = mcag.normalize_title_tokens("Er ist gekommen in Sturm und Regen–F minor; Autograph; Op. 12/2")
    assert "sturm" in toks and "regen" in toks and "gekommen" in toks
    assert "minor" not in toks and "autograph" not in toks

    # Generic titles should yield < 2 informative tokens so they never false-match
    _, gen_toks = mcag.normalize_title_tokens("Sonata in C major for Piano; Manuscript copy")
    assert len(gen_toks) < 2


def test_pae_parser_and_entropy() -> None:
    pae = "%G-2 $bBEA @c 4.'E8B{GE'BG}/4.''C8G{EC'GE}/"
    key_f, ts, meas_notes = mcag.parse_raw_pae_to_notes(pae)
    notes = [ne for _, ne in meas_notes]
    assert key_f == -3
    assert ts == "4/4"
    assert len(notes) >= 12
    uniq, nz = mcag.pae_entropy_stats(notes)
    assert uniq >= 4
    assert nz >= 0.45

    # Self-alignment F1 must be 1.0 with delta_midi == 0
    iv_f1, rh_f1, d_midi = mcag._interval_rhythm_f1(notes, notes)
    assert iv_f1 == 1.0 and rh_f1 == 1.0 and d_midi == 0

    # Ostinato repeated single note must fail entropy check
    _, _, ost_meas_notes = mcag.parse_raw_pae_to_notes("%G-2 $n @c 4'CCCC/CCCC/")
    u_ost, nz_ost = mcag.pae_entropy_stats([ne for _, ne in ost_meas_notes])
    assert u_ost == 1
    assert nz_ost == 0.0


def test_priority_tier_classification() -> None:
    t4, r4 = mcag.classify_priority_tier(
        digital_corpus="openscore_sq", work_n_staves=4, ms_n_staves=4, title="Quartet", digital_path="sq.mxl"
    )
    t5, r5 = mcag.classify_priority_tier(
        digital_corpus="openscore_lieder", work_n_staves=3, ms_n_staves=3, title="Lied", digital_path="lied.mxl"
    )
    t3, r3 = mcag.classify_priority_tier(
        digital_corpus="nifc_chopin", work_n_staves=2, ms_n_staves=2, title="Prelude", digital_path="p.krn"
    )
    assert (t4, r4) == ("T4_string_quartet", 1)
    assert (t5, r5) == ("T5_vocal_piano_lieder", 2)
    assert (t3, r3) == ("T3_keyboard_piano", 3)
    assert r4 < r5 < r3


def test_cross_archive_match_eval_guard_ranking_and_pae_boost(tmp_path: Path) -> None:
    # Create dummy manuscript & digital files in tmp_path
    ms_sq = tmp_path / "mozart_k387_p1.jpg"
    ms_lied = tmp_path / "cschumann_sturm_p1.jpg"
    ms_eval = tmp_path / "mozart_k458_p1.jpg"
    ms_dhash = tmp_path / "chopin_op28_dup.jpg"
    ms_nonmusic = tmp_path / "chopin_titlepage.jpg"
    for p in (ms_sq, ms_lied, ms_eval, ms_dhash, ms_nonmusic):
        p.write_bytes(b"fakejpg")

    dig_sq = tmp_path / "mozart_k387.mxl"
    dig_lied = tmp_path / "er_ist_gekommen.mxl"
    dig_chopin = tmp_path / "028-1-BH-015.krn"
    for p in (dig_sq, dig_lied, dig_chopin):
        p.write_bytes(b"fakedig")

    cat = mcag.DigitalScoreCatalog()
    cat.add_record({
        "corpus": "openscore_sq",
        "work_id": "openscore_sq:k387",
        "path": str(dig_sq),
        "composer": "mozart",
        "title": "String Quartet No. 14 in G major, K. 387",
        "license": "CC0-1.0",
        "n_staves": 4,
    })
    cat.add_record({
        "corpus": "openscore_lieder",
        "work_id": "openscore_lieder:sturm",
        "path": str(dig_lied),
        "composer": "cschumann",
        "title": "Er ist gekommen in Sturm und Regen",
        "license": "CC0-1.0",
        "n_staves": 3,
    })
    cat.add_record({
        "corpus": "nifc_chopin",
        "work_id": "nifc_chopin:028-1-BH-015",
        "path": str(dig_chopin),
        "composer": "chopin",
        "title": "Prelude Op. 28 No. 15",
        "cats": {"op:28", "op:28:15"},
        "license": "CC-BY-4.0",
        "n_staves": 2,
    })

    ms_pages = [
        {
            "manuscript_page_path": str(ms_sq),
            "rism_id": "1001001",
            "archive_work_id": "rism:1001001",
            "archive_source": "rism_iiif",
            "canvas_idx": 1,
            "composer": "Mozart, Wolfgang Amadeus",
            "title": "String Quartet in G major; KV 387",
            "manuscript_license": "PDM 1.0",
            "n_staves": 4,
            "n_bars": 20,
        },
        {
            "manuscript_page_path": str(ms_lied),
            "rism_id": "1001002",
            "archive_work_id": "rism:1001002",
            "archive_source": "rism_iiif",
            "canvas_idx": 1,
            "composer": "Schumann, Clara",
            "title": "Er ist gekommen in Sturm und Regen–F minor; Autograph",
            "manuscript_license": "PDM 1.0",
            "n_staves": 3,
            "n_bars": 12,
        },
        {
            "manuscript_page_path": str(ms_eval),
            "rism_id": "hw-mozart-k458",
            "archive_work_id": "hw-mozart-k458",
            "archive_source": "rism_iiif",
            "canvas_idx": 1,
            "composer": "Mozart, Wolfgang Amadeus",
            "title": "String Quartet K. 458",
            "manuscript_license": "PDM 1.0",
            "n_staves": 4,
            "n_bars": 20,
        },
        {
            "manuscript_page_path": str(ms_dhash),
            "rism_id": "1001003",
            "archive_work_id": "rism:1001003",
            "archive_source": "archives_pd",
            "canvas_idx": 1,
            "composer": "Chopin, Fryderyk",
            "title": "Prelude Op. 28 No. 15",
            "manuscript_license": "PDM 1.0",
            "n_staves": 2,
            "n_bars": 16,
        },
        {
            "manuscript_page_path": str(ms_nonmusic),
            "rism_id": "1001004",
            "archive_work_id": "rism:1001004",
            "archive_source": "archives_pd",
            "canvas_idx": 1,
            "composer": "Chopin, Fryderyk",
            "title": "Prelude Op. 28 No. 15",
            "manuscript_license": "PDM 1.0",
            "n_staves": 0,
            "n_bars": 0,
        },
    ]

    verified_q = {
        str(ms_sq).lower(): {"passed": True, "is_music": True, "n_staves": 4, "n_bars": 20, "eval_min_dhash_dist": 24},
        str(ms_lied).lower(): {"passed": True, "is_music": True, "n_staves": 3, "n_bars": 12, "eval_min_dhash_dist": 22},
        str(ms_dhash).lower(): {"passed": True, "is_music": True, "n_staves": 2, "n_bars": 16, "eval_min_dhash_dist": 4},
        str(ms_nonmusic).lower(): {"passed": False, "is_music": False, "n_staves": 0, "n_bars": 0, "eval_min_dhash_dist": 30},
    }

    # PAE match on the same Mozart K.387 should merge with catalog -> pae_and_catalog (conf >= 0.99)
    pre_pae = {
        "1001001": [
            {
                "work_id": "openscore_sq:k387",
                "work_source_path": str(dig_sq),
                "work_n_staves": 4,
                "vote_score": 15.2,
                "interval_f1": 0.98,
                "rhythm_f1": 0.96,
                "combined_f1": 0.97,
            }
        ]
    }

    guard = fh.EvalLeakageGuard(
        exact_slugs={"hw-mozart-k458", "mozart-k458"},
        base_work_keys={"hw-mozart-k458", "mozart-k458"},
    )

    rows, stats = mcag.run_cross_archive_match(
        catalog=cat,
        manuscript_pages=ms_pages,
        verified_hw_quality=verified_q,
        precomputed_pae_gold=pre_pae,
        live_pae_gold={},
        guards=[("test_eval", guard)],
        max_digital_per_page=3,
        require_existing_ms_file=True,
    )

    assert len(rows) == 2
    assert stats["skipped_eval_metadata"] == 1
    assert stats["skipped_eval_dhash"] == 1
    assert stats["skipped_non_music_verified_hw"] == 1

    # Ranking: T4 String Quartet first (with pae_and_catalog boost), then T5 Lieder (composer_title_exact)
    assert rows[0]["priority_tier"] == "T4_string_quartet"
    assert rows[0]["match_method"] == "pae_and_catalog"
    assert rows[0]["match_confidence"] >= 0.99
    assert rows[1]["priority_tier"] == "T5_vocal_piano_lieder"
    assert rows[1]["match_method"] == "composer_title_exact"

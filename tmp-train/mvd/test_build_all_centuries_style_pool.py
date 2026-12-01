"""Unit tests for the Pure-HW Whitelist & Hard-Ban filters in build_all_centuries_style_pool.py."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from build_all_centuries_style_pool import (
    _resize_one,
    filter_20c21c_row,
    filter_50k_row,
)


def test_50k_whitelist_allows_pure_hw_sources() -> None:
    eval_stems = {"hw-mozart-k458-p1"}
    allowed_cases = [
        ({"source": "rism_hw", "orig_w": 1800, "orig_h": 1300}, r"D:\tmp\unlabeled-10k-real\rism_hw\images\rism-ch_1001.jpg", "18c19c_rism_hw"),
        ({"source": "rism_iiif", "orig_w": 1600, "orig_h": 1200}, r"D:\tmp\hw-corpus-50k\rism_iiif\pages\D-Dl\02\D-Dl_2700_c003.jpg", "18c19c_rism_iiif"),
        ({"source": "archives_pd", "orig_w": 1400, "orig_h": 1000}, r"D:\tmp\hw-corpus-50k\archives_pd\images\slub_dresden\slub_12345_c0003.jpg", "18c19c_slub_dresden"),
        ({"source": "rism-pdm-hw", "orig_w": 1200, "orig_h": 900}, r"D:\tmp\rism-pdm-hw\pages\foo_p01.jpg", "18c19c_rism-pdm-hw"),
        ({"source": "rism-gold-multicanvas", "orig_w": 1200, "orig_h": 900}, r"D:\tmp\rism-gold-multicanvas\pages\bar_p01.jpg", "18c19c_rism-gold-multicanvas"),
        ({"source": "pdm-openscore-hw", "orig_w": 1200, "orig_h": 900}, r"D:\tmp\pdm-openscore-hw\pages\schubert\page_001.jpg", "18c19c_pdm-openscore-hw"),
        ({"source": "pdm-openscore-sq-hw", "orig_w": 1200, "orig_h": 900}, r"D:\tmp\pdm-openscore-sq-hw\pages\beethoven\page_001.jpg", "18c19c_pdm-openscore-sq-hw"),
    ]
    for row, path, expected_bucket in allowed_cases:
        ok, bucket = filter_50k_row(row, path, eval_stems)
        assert ok, f"Expected allowed for {row} / {path}, got rejected: {bucket}"
        assert bucket == expected_bucket


def test_50k_hard_bans_contaminated_and_endpapers() -> None:
    eval_stems = {"hw-mozart-k458-p1"}
    banned_cases = [
        # SLUB endpapers
        ({"source": "archives_pd", "orig_w": 1400, "orig_h": 1000}, r"D:\tmp\hw-corpus-50k\archives_pd\images\slub_dresden\slub_12345_c0001.jpg"),
        ({"source": "archives_pd", "orig_w": 1400, "orig_h": 1000}, r"D:\tmp\hw-corpus-50k\archives_pd\images\slub_dresden\slub_12345_c0002.jpg"),
        # Hard-banned archives_pd subdirs & sources
        ({"source": "archives_pd", "orig_w": 1400, "orig_h": 1000}, r"D:\tmp\hw-corpus-50k\archives_pd\images\polona_pl\polona_999_c0005.jpg"),
        ({"source": "archives_pd", "orig_w": 1400, "orig_h": 1000}, r"D:\tmp\hw-corpus-50k\archives_pd\images\e_manuscripta\emanus_1110775_c0005.jpg"),
        ({"source": "nifc-polish-hw", "orig_w": 1400, "orig_h": 1000}, r"D:\tmp\nifc-polish-hw\chopin_p01.jpg"),
        ({"source": "rism_hw", "orig_w": 1400, "orig_h": 1000}, r"D:\tmp\debussy-omr\train_pages\p01.jpg"),
        ({"source": "rism_hw", "orig_w": 1400, "orig_h": 1000}, r"D:\tmp\gallica\ms_001.jpg"),
        ({"source": "rism_hw", "orig_w": 1400, "orig_h": 1000}, r"D:\tmp\corpus10x-NC\cvc-muscima\p01.jpg"),
        # Too small (min_dim < 400)
        ({"source": "rism_hw", "orig_w": 399, "orig_h": 1200}, r"D:\tmp\rism_hw\small.jpg"),
        # Eval overlap
        ({"source": "rism_hw", "orig_w": 1200, "orig_h": 1200}, r"D:\tmp\rism_hw\hw-mozart-k458-p1.jpg"),
        # Unknown source
        ({"source": "mystery_print_corpus", "orig_w": 1200, "orig_h": 1200}, r"D:\tmp\mystery\p01.jpg"),
    ]
    for row, path in banned_cases:
        ok, reason = filter_50k_row(row, path, eval_stems)
        assert not ok, f"Expected BANNED for {row} / {path}, but was allowed into {reason}"


def test_20c21c_whitelist_allows_pure_hw_sources() -> None:
    eval_stems = set()
    allowed_cases = [
        (
            {"source": "polona_pl", "subdir": "early20c_modernist", "width": 800, "height": 1098},
            r"D:\tmp\hw-corpus-20c21c\early20c_modernist\images\polona_pl\polona20c_MTYxODE2Mzg1_c0002.jpg",
            "20c21c_polona_early20c",
        ),
        (
            {"source": "onb_vienna", "subdir": "stage_salon_pedagogy", "width": 1200, "height": 1600},
            r"D:\tmp\hw-corpus-20c21c\stage_salon_pedagogy\images\onb_vienna__onb_rism_600101496__p0007.jpg",
            "20c21c_onb_vienna",
        ),
        (
            {"source": "contemporary_21c", "subdir": "contemporary_21c", "width": 1000, "height": 1400},
            r"D:\tmp\hw-corpus-20c21c\contemporary_21c\images\ia_ms_12345_p01.jpg",
            "20c21c_contemporary_21c",
        ),
        (
            {"source": "slub_dresden", "subdir": "early20c_modernist", "width": 1000, "height": 1400},
            r"D:\tmp\hw-corpus-20c21c\early20c_modernist\images\slub_dresden\rism20c_290001872_c0055.jpg",
            "20c21c_slub_dresden",
        ),
    ]
    for row, path, expected_bucket in allowed_cases:
        ok, bucket = filter_20c21c_row(row, path, eval_stems)
        assert ok, f"Expected allowed for {row} / {path}, got rejected: {bucket}"
        assert bucket == expected_bucket


def test_20c21c_hard_bans_contaminated_sources_and_subdirs() -> None:
    eval_stems = set()
    banned_cases = [
        ({"source": "polona_pl", "subdir": "folk_choral_jazz", "width": 900, "height": 1200}, r"D:\tmp\hw-corpus-20c21c\folk_choral_jazz\images\polona_pl__polona_123__p0002.jpg"),
        ({"source": "polona_pl", "subdir": "stage_salon_pedagogy", "width": 900, "height": 1200}, r"D:\tmp\hw-corpus-20c21c\stage_salon_pedagogy\images\polona_pl__polona_456__p0002.jpg"),
        ({"source": "commons_wikimedia", "subdir": "early20c_modernist", "width": 900, "height": 1200}, r"D:\tmp\hw-corpus-20c21c\early20c_modernist\images\commons_wikimedia\commons20c_73576468_c0000.jpg"),
        ({"source": "wikimedia_commons", "subdir": "folk_choral_jazz", "width": 900, "height": 1200}, r"D:\tmp\hw-corpus-20c21c\folk_choral_jazz\images\wikimedia_commons__wmc_113505636__p0000.jpg"),
        ({"source": "internet_archive", "subdir": "folk_choral_jazz", "width": 900, "height": 1200}, r"D:\tmp\hw-corpus-20c21c\folk_choral_jazz\images\internet_archive__ia_gypsy__p0000.jpg"),
        ({"source": "bsb_munich", "subdir": "early20c_modernist", "width": 900, "height": 1200}, r"D:\tmp\hw-corpus-20c21c\early20c_modernist\images\bsb_munich\rism20c_1001.jpg"),
        ({"source": "bsb_mdz", "subdir": "stage_salon_pedagogy", "width": 900, "height": 1200}, r"D:\tmp\hw-corpus-20c21c\stage_salon_pedagogy\images\bsb_mdz__bsb_1001.jpg"),
        ({"source": "onb_vienna", "subdir": "stage_salon_pedagogy", "synthetic": True, "width": 900, "height": 1200}, r"D:\tmp\hw-corpus-20c21c\stage_salon_pedagogy\images\onb_vienna__synth.jpg"),
        ({"source": "onb_vienna", "subdir": "stage_salon_pedagogy", "width": 300, "height": 1200}, r"D:\tmp\hw-corpus-20c21c\stage_salon_pedagogy\images\onb_vienna__tiny.jpg"),
    ]
    for row, path in banned_cases:
        ok, reason = filter_20c21c_row(row, path, eval_stems)
        assert not ok, f"Expected BANNED for {row} / {path}, but was allowed into {reason}"


def test_resize_one_enforces_min_dim(tmp_path: Path) -> None:
    small_img = tmp_path / "small.png"
    Image.new("RGB", (350, 800), (240, 235, 220)).save(small_img)
    ok, _, info = _resize_one((0, "18c19c_rism_hw", str(small_img), tmp_path / "out", 768, 80, 400))
    assert not ok
    assert "min_dim" in info

    ok_img = tmp_path / "good.png"
    Image.new("RGB", (600, 900), (240, 235, 220)).save(ok_img)
    ok2, bucket, dst = _resize_one((1, "18c19c_rism_hw", str(ok_img), tmp_path / "out", 768, 80, 400))
    assert ok2
    assert bucket == "18c19c_rism_hw"
    assert Path(dst).is_file()

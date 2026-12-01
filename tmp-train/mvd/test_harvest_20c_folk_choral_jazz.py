#!/usr/bin/env python3
"""Unit tests for harvest_20c_folk_choral_jazz.py (CPU-only, offline)."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import harvest_20c_folk_choral_jazz as h  # noqa: E402


def _make_synthetic_music_page(with_notes: bool = True) -> Image.Image:
    H, W = 1200, 900
    img = np.full((H, W, 3), (236, 226, 206), dtype=np.uint8)
    ink = (42, 34, 28)
    for s in range(4):
        y0 = 160 + s * 230
        for l in range(5):
            y = y0 + l * 14
            cv2.line(img, (80, y), (W - 80, y), ink, 2)
        if with_notes:
            for x in (140, 320, 510, 700, 810):
                cv2.line(img, (x, y0), (x, y0 + 56), ink, 2)
            for bx in range(170, 780, 45):
                ny = y0 + ((bx * 7) % 48)
                cv2.ellipse(img, (bx, ny), (7, 5), -20, 0, 360, ink, -1)
                cv2.line(img, (bx + 6, ny), (bx + 6, max(y0 - 15, ny - 34)), ink, 2)
            cv2.line(img, (176, y0 - 8), (300, y0 - 12), ink, 4)
    return Image.fromarray(img, mode="RGB")


def test_commercial_license_strict():
    # Accepted commercial-safe licenses
    ok, lic = h.verify_commercial_license(["https://creativecommons.org/publicdomain/mark/1.0/"], "Joteyko (1872-1932)")
    assert ok is True and lic == "PDM 1.0"

    ok, lic = h.verify_commercial_license(["https://creativecommons.org/publicdomain/zero/1.0/"], "Living Author (1985-)")
    assert ok is True and lic == "CC0"

    ok, lic = h.verify_commercial_license(["CC BY 4.0"], "Modern Composer (1990-2024)")
    assert ok is True and lic == "CC-BY-4.0"

    ok, lic = h.verify_commercial_license(
        ["Domena Publiczna. Wolno zwielokrotniać w celach komercyjnych"], "Garbusiński (1883-1945)"
    )
    assert ok is True and lic == "PDM 1.0"

    # PD author death > 1950 MUST be rejected
    assert h.verify_commercial_license(["Public Domain Mark 1.0"], "Author (1890-1965)")[0] is False
    assert h.verify_commercial_license(["PD-old-70"], "Composer d. 1972")[0] is False
    assert h.verify_commercial_license(["Public domain"], "Twórca zm. 1955")[0] is False

    # CC-BY-SA, CC-BY-NC, CC-BY-ND, Gallica, InC, GFDL, empty MUST be rejected
    assert h.verify_commercial_license(["CC BY-SA 4.0"])[0] is False
    assert h.verify_commercial_license(["CC BY-NC 4.0"])[0] is False
    assert h.verify_commercial_license(["CC BY-ND 4.0"])[0] is False
    assert h.verify_commercial_license(["CC-BY-NC-SA 3.0"])[0] is False
    assert h.verify_commercial_license(["Gallica - Domaine public"])[0] is False
    assert h.verify_commercial_license(["In Copyright"])[0] is False
    assert h.verify_commercial_license(["GFDL"])[0] is False
    assert h.verify_commercial_license(["All rights reserved"])[0] is False
    assert h.verify_commercial_license([])[0] is False


def test_hard_block_sources():
    assert h.contains_hard_blocked_source("https://gallica.bnf.fr/ark:/12148/btv1b10866279g")[0] is True
    assert h.contains_hard_blocked_source("Manuscript btv1b55001234x")[0] is True
    assert h.contains_hard_blocked_source("Source: Bibliothèque nationale de France")[0] is True
    assert h.contains_hard_blocked_source("openewld jazz lead sheet")[0] is True
    assert h.contains_hard_blocked_source("Polona National Library of Poland folk song")[0] is False


def test_eval_exclusions():
    slugs = h.load_all_eval_slugs()
    assert h.is_eval_excluded("Maple Leaf Rag", "Scott Joplin", "w1", slugs)[0] is True
    assert h.is_eval_excluded("hw-mozart-k458", "", "w2", slugs)[0] is True
    assert h.is_eval_excluded("Berceuse héroïque", "Claude Debussy", "w3", slugs)[0] is True
    assert h.is_eval_excluded("Jay Hawk Ragtime Handwritten", "Parke Hunter", "ia_jayhawk", slugs)[0] is False


def test_category_classifier():
    assert h.classify_category("Jay Hawk Ragtime Lead Sheet") == "jazz_ragtime_lead"
    assert h.classify_category("Pieśń ludowa krakowiak śpiewnik") == "folk_ethno"
    assert h.classify_category("Marsz dla orkiestry dętej") == "band_march"
    assert h.classify_category("Kolęda na chór mieszany") == "choral_hymn"
    assert h.classify_category("Untitled Notebook 1922") == "amateur_misc_20c"


def test_bar_staffline_sanity_check():
    ok, n_staves, n_bars, reason = h.check_music_page_sanity(_make_synthetic_music_page(with_notes=True))
    assert ok is True, f"Expected pass, got {reason}"
    assert n_staves == 4
    assert n_bars >= 8

    ok2, _, _, _ = h.check_music_page_sanity(_make_synthetic_music_page(with_notes=False))
    assert ok2 is False

    ok3, _, _, _ = h.check_music_page_sanity(Image.fromarray(np.full((1200, 900, 3), 240, dtype=np.uint8)))
    assert ok3 is False

    ok4, _, _, _ = h.check_music_page_sanity(Image.fromarray(np.full((1200, 900, 3), 20, dtype=np.uint8)))
    assert ok4 is False


def test_encode_jpeg_max_dim():
    im = Image.fromarray(np.full((2400, 1800, 3), 200, dtype=np.uint8))
    data, w, h_px = h.encode_jpeg_max_dim(im, max_dim=1600, quality=85)
    assert max(w, h_px) == 1600
    assert data[:2] == b"\xff\xd8"


def test_dedup_state_loader(tmp_path: Path):
    out_m = tmp_path / "manifest.jsonl"
    out_m.write_text(
        json.dumps(
            {
                "work_id": "polona_1",
                "source_url": "https://ex/1.jpg",
                "sha256": "abc123",
                "archive": "polona_pl",
                "category": "folk_ethno",
                "license": "PDM 1.0",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ext_m = tmp_path / "50k.jsonl"
    ext_m.write_text(
        json.dumps(
            {
                "work_id": "polona_old",
                "manifest_url": "https://polona2.pl/api/entities/old",
                "sha256": "def456",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    wids, urls, shas, ac, cc, lc, n = h.load_existing_dedup_state(out_m, [ext_m])
    assert n == 1
    assert "polona_1" in wids and "polona_old" in wids
    assert "https://ex/1.jpg" in urls and "https://polona2.pl/api/entities/old" in urls
    assert "abc123" in shas and "def456" in shas
    assert ac["polona_pl"] == 1
    assert cc["folk_ethno"] == 1
    assert lc["PDM 1.0"] == 1


def test_interleave_works():
    works = [
        h.WorkCandidate("polona_pl", "p1", "t1", "", "folk_ethno", "1920", "PDM 1.0", "u1"),
        h.WorkCandidate("polona_pl", "p2", "t2", "", "folk_ethno", "1921", "PDM 1.0", "u2"),
        h.WorkCandidate("wikimedia_commons", "w1", "t3", "", "jazz_ragtime_lead", "1915", "CC0", "u3"),
        h.WorkCandidate("internet_archive", "i1", "t4", "", "choral_hymn", "1910", "PDM 1.0", "u4"),
    ]
    ordered = h.interleave_works_by_archive_and_category(works)
    assert len(ordered) == 4
    assert {w.archive for w in ordered[:3]} == {"polona_pl", "wikimedia_commons", "internet_archive"}

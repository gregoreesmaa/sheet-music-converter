#!/usr/bin/env python3
"""Unit tests for harvest_archives_pd_50k.py (CPU-only, offline)."""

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

import harvest_archives_pd_50k as h  # noqa: E402


def _make_synthetic_music_page(with_notes: bool = True) -> Image.Image:
    """Create a synthetic sepia-toned manuscript page with 4 staves (+ optional notes & barlines)."""
    H, W = 1200, 900
    img = np.full((H, W, 3), (235, 224, 200), dtype=np.uint8)
    ink = (45, 35, 28)
    for s in range(4):
        y0 = 160 + s * 230
        for l in range(5):
            y = y0 + l * 14
            cv2.line(img, (80, y), (W - 80, y), ink, 2)
        if with_notes:
            # Barlines spanning staff height
            for x in (140, 320, 510, 700, 810):
                cv2.line(img, (x, y0), (x, y0 + 56), ink, 2)
            # Noteheads + stems + beams
            for bx in range(170, 780, 45):
                ny = y0 + ((bx * 7) % 48)
                cv2.ellipse(img, (bx, ny), (7, 5), -20, 0, 360, ink, -1)
                cv2.line(img, (bx + 6, ny), (bx + 6, max(y0 - 15, ny - 34)), ink, 2)
            cv2.line(img, (176, y0 - 8), (300, y0 - 12), ink, 4)
    return Image.fromarray(img, mode="RGB")


def test_license_verification_strict():
    assert h.verify_license_text(["http://creativecommons.org/publicdomain/mark/1.0/"])[0] is True
    assert h.verify_license_text(["Public Domain Mark 1.0"])[0] is True
    assert h.verify_license_text(["https://creativecommons.org/publicdomain/zero/1.0/"])[0] is True
    assert h.verify_license_text(["CC-BY 4.0"])[0] is True
    assert h.verify_license_text(["Domena publiczna. Wolno zwielokrotniać w celach komercyjnych"])[0] is True

    # Reject NC, Gallica, InC, restricted, empty
    assert h.verify_license_text(["CC BY-NC-SA 4.0 International"])[0] is False
    assert h.verify_license_text(["CC-BY-NC 4.0"])[0] is False
    assert h.verify_license_text(["Gallica - Domaine public"])[0] is False
    assert h.verify_license_text(["In Copyright"])[0] is False
    assert h.verify_license_text(["All rights reserved"])[0] is False
    assert h.verify_license_text(["Chronione prawem autorskim"])[0] is False
    assert h.verify_license_text([])[0] is False


def test_eval_exclusions():
    slugs = h.load_all_eval_slugs()
    assert h.is_eval_excluded("String Quartet Op. 135", "Ludwig van Beethoven", "w1", slugs)[0] is True
    assert h.is_eval_excluded("Streichquartett KV 458 Jagdquartett", "W. A. Mozart", "w2", slugs)[0] is True
    assert h.is_eval_excluded("Der Tod und das Mädchen D. 810", "Franz Schubert", "w3", slugs)[0] is True
    assert h.is_eval_excluded("Berceuse héroïque", "Claude Debussy", "w4", slugs)[0] is True
    assert h.is_eval_excluded("hw-mozart-k458", "", "w5", slugs)[0] is True
    # Safe non-eval manuscript should pass
    assert h.is_eval_excluded("Sonata a 4 in D-Dur Mus.3117-N-1", "Christlieb Siegmund Binder", "slub_323420885", slugs)[0] is False


def test_bar_staffline_sanity_check():
    # Real-like music page passes
    music_im = _make_synthetic_music_page(with_notes=True)
    ok, n_staves, n_bars, reason = h.check_music_page_sanity(music_im)
    assert ok is True, f"Expected pass, got {reason}"
    assert n_staves == 4
    assert n_bars >= 8

    # Blank pre-ruled manuscript paper (staves but zero notes) is rejected
    blank_staff_im = _make_synthetic_music_page(with_notes=False)
    ok2, _, _, reason2 = h.check_music_page_sanity(blank_staff_im)
    assert ok2 is False, f"Expected blank staff reject, got {reason2}"

    # Pure blank page is rejected
    blank_im = Image.fromarray(np.full((1200, 900, 3), 240, dtype=np.uint8))
    ok3, _, _, _ = h.check_music_page_sanity(blank_im)
    assert ok3 is False

    # Solid dark cover is rejected
    dark_im = Image.fromarray(np.full((1200, 900, 3), 25, dtype=np.uint8))
    ok4, _, _, _ = h.check_music_page_sanity(dark_im)
    assert ok4 is False


def test_encode_jpeg_max_dim():
    im = Image.fromarray(np.full((2400, 1800, 3), 200, dtype=np.uint8))
    data, w, h_px = h.encode_jpeg_max_dim(im, max_dim=1600, quality=85)
    assert max(w, h_px) == 1600
    assert data[:2] == b"\xff\xd8"


def test_priority_and_interleave():
    works = [
        h.WorkCandidate("slub_dresden", "s1", "u1", "Messe in C", "Anon", priority=0),
        h.WorkCandidate("slub_dresden", "s2", "u2", "Streichquartett in G", "Haydn", priority=5),
        h.WorkCandidate("e_manuscripta", "e1", "u3", "Klavier Sonata", "Hegar", priority=6),
        h.WorkCandidate("polona_pl", "p1", "u4", "Kwartet smyczkowy", "Elsner", priority=5),
    ]
    ordered = h.interleave_works_by_archive(works)
    assert ordered[0].work_id == "s2"  # higher priority first within slub
    assert {w.archive for w in ordered} == {"slub_dresden", "e_manuscripta", "polona_pl"}


def test_dedup_resume_loader(tmp_path: Path):
    m1 = tmp_path / "manifest.jsonl"
    m1.write_text(
        json.dumps({"manifest_url": "https://a/m1", "canvas_idx": 3, "archive": "slub_dresden"}) + "\n",
        encoding="utf-8",
    )
    m2 = tmp_path / "intl.jsonl"
    m2.write_text(
        json.dumps({"manifest_url": "https://b/m2", "page_index": 2, "work_id": "emanus_99"}) + "\n",
        encoding="utf-8",
    )
    seen_pages, seen_ids, counts, existing = h.load_existing_dedup_keys(m1, [m2])
    assert existing == 1
    assert counts["slub_dresden"] == 1
    assert ("https://a/m1", 3) in seen_pages
    assert ("https://b/m2", 2) in seen_pages
    assert "emanus_99" in seen_ids

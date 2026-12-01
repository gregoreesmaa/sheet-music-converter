#!/usr/bin/env python3
"""Unit tests for tmp-train/mvd/harvest_rism_iiif_50k.py (CPU-only, offline)."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import harvest_rism_iiif_50k as h  # noqa: E402


def test_eval_exclusions_cover_all_15_hw_works():
    slugs = h.load_eval_exclusions()
    must_block = [
        ("Wolfgang Amadeus Mozart", "Quartet in B-flat major, K. 458", "1001"),
        ("Mozart", "String Quartet K.421", "1002"),
        ("Mozart", "Quartet K. 464", "1003"),
        ("Mozart", "Quartet K 387", "1004"),
        ("Franz Schubert", "String Quartet D 810 Death and the Maiden", "1005"),
        ("Ludwig van Beethoven", "String Quartet Op. 135", "1006"),
        ("Claude Debussy", "Lindaraja", "1007"),
        ("Claude Debussy", "Berceuse héroïque", "1008"),
        ("Claude Debussy", "La plus que lente", "1009"),
        ("Claude Debussy", "Noël des enfants / Vêtement du blessé", "1010"),
        ("Fanny Hensel", "Im Herbste", "1011"),
        ("Fanny Hensel", "Morgengruss", "1012"),
        ("Felix Mendelssohn", "Herbstlied", "1013"),
        ("Beethoven", "Das Blümchen Wunderhold", "1014"),
        ("Peter Cornelius", "Botschaft", "1015"),
    ]
    for comp, title, rid in must_block:
        excl, reason = h.is_eval_excluded(comp, title, rid, slugs)
        assert excl, f"Failed to exclude {comp} / {title}"
        assert reason

    # Non-eval work must NOT be excluded
    excl, _ = h.is_eval_excluded("Johann Sebastian Bach", "Cantata BWV 140", "999999", slugs)
    assert not excl


def test_license_gate_strict_pd_only():
    ok, _ = h.verify_iiif_license(
        {"license": "https://creativecommons.org/publicdomain/mark/1.0/"},
        "https://iiif.slub-dresden.de/iiif/2/12345/manifest.json",
    )
    assert ok

    ok_ccby, _ = h.verify_iiif_license(
        {"rights": "https://creativecommons.org/licenses/by/4.0/"},
        "https://www.e-manuscripta.ch/i3f/v20/12345/manifest",
    )
    assert ok_ccby

    # Reject CC-BY-NC
    bad_nc, _ = h.verify_iiif_license(
        {"license": "https://creativecommons.org/licenses/by-nc/4.0/"},
        "https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb00012345/manifest",
    )
    assert not bad_nc

    # Reject NoC-NC
    bad_nocnc, _ = h.verify_iiif_license(
        {"rights": "https://rightsstatements.org/vocab/NoC-NC/1.0/"},
        "https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb00012345/manifest",
    )
    assert not bad_nocnc

    # Reject Gallica BnF even with PD string
    bad_gallica, _ = h.verify_iiif_license(
        {"license": "Public Domain"},
        "https://gallica.bnf.fr/iiif/ark:/12148/btv1b12345/manifest.json",
    )
    assert not bad_gallica


def test_bar_staff_sanity_accepts_music_and_rejects_nonmusic():
    # Blank page -> reject
    blank = np.full((1200, 900, 3), 240, dtype=np.uint8)
    ok, ns, nb, _ = h.check_bar_staff_sanity(blank)
    assert not ok

    # Text-only page -> reject
    txt = Image.new("RGB", (900, 1200), (242, 236, 220))
    d = ImageDraw.Draw(txt)
    for y in range(100, 1100, 28):
        d.text((80, y), "Lorem ipsum dolor sit amet, consectetur adipiscing elit sed do eiusmod", fill=(30, 25, 20))
    ok, ns, nb, _ = h.check_bar_staff_sanity(np.array(txt))
    assert not ok

    # Empty ruled manuscript paper (staves without barlines/notes) -> reject
    ruled = np.full((1200, 900, 3), 240, dtype=np.uint8)
    for s in range(6):
        y0 = 120 + s * 150
        for k in range(5):
            ruled[y0 + k * 10 : y0 + k * 10 + 2, 80:820] = 45
    ok, ns, nb, _ = h.check_bar_staff_sanity(ruled)
    assert not ok and ns >= 2 and nb < 2

    # Valid music page (staves + vertical barlines + stems) -> accept
    music = ruled.copy()
    for s in range(6):
        y0 = 120 + s * 150
        for x in (160, 320, 480, 640, 800):
            music[y0 : y0 + 42, x : x + 3] = 30
    ok, ns, nb, _ = h.check_bar_staff_sanity(music)
    assert ok and ns >= 2 and nb >= 2


if __name__ == "__main__":
    test_eval_exclusions_cover_all_15_hw_works()
    test_license_gate_strict_pd_only()
    test_bar_staff_sanity_accepts_music_and_rejects_nonmusic()
    print("ALL TESTS PASSED")

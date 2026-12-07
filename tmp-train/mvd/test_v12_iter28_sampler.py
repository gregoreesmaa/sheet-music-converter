#!/usr/bin/env python3
"""Unit tests for V12_ITER28 stratified sampler preset and pre_engraved online aug parity."""
from __future__ import annotations

import math
import sys
from pathlib import Path

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import train_uni_v2 as tv2  # noqa: E402
import uni_omr  # noqa: E402


def test_v12_iter28_weights_sum_and_zero_pseudo():
    w = tv2.STRATIFIED_FULLPAGE_WEIGHTS_V12_ITER28
    assert math.isclose(sum(w.values()), 1.0, abs_tol=1e-9)
    assert "real_hw_pseudo" not in w
    assert w == {
        "real_hw_archival": 0.080,
        "pre_engraved": 0.050,
        "non_musescore_engraved": 0.130,
        "legacy_printed": 0.170,
        "orchestral_8plus": 0.050,
        "synth_hw_3plus": 0.290,
        "synth_hw_1_2": 0.160,
        "neg_control": 0.070,
    }


def test_v12_iter28_bucket_routing_and_repeat_cap():
    bk_1st = "<schema:full> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 bar"
    bk_3st = "<schema:full> <staff-def> clef-G-2 <staff-def> clef-G-2 <staff-def> clef-F-4 key+0 time-4-4 bar"
    bk_8st = "<schema:full> " + " ".join("<staff-def> clef-G-2" for _ in range(8)) + " bar"

    pairs = [
        ("D:/tmp/symbolic_hw_gold/berg_p01.jpg", [bk_3st], "real_hw_gold"),
        ("D:/tmp/nifc_engraved_wave1/chopin_plate_p01.jpg", [bk_3st], "pre_engraved"),
        ("D:/tmp/verovio_engraved_wave1/v_001.jpg", [bk_3st], "printed"),
        ("D:/tmp/lilypond_pdmx_wave1/lp_001.jpg", [bk_3st], "printed"),
        ("D:/tmp/mutopia_wave1/mut_001.jpg", [bk_3st], "printed"),
        ("D:/tmp/fontwave_7k/ms_001.jpg", [bk_3st], "printed"),
        ("D:/tmp/orch/symph_001.jpg", [bk_8st], "printed"),
        ("D:/tmp/exp_d23/hw_3st_001.jpg", [bk_3st], "hw_sim"),
        ("D:/tmp/exp_d23/hw_1st_001.jpg", [bk_1st], "hw_sim"),
        ("D:/tmp/nc/blank_001.jpg", [], "neg_control"),
    ]
    sampler = tv2.ArchivalStratifiedFullPageSampler(pairs, preset="v12_iter28", epoch_size=1000, max_image_repeats=7)
    counts = sampler.bucket_counts()
    assert counts == {
        "real_hw_archival": 1,
        "pre_engraved": 1,
        "non_musescore_engraved": 3,
        "legacy_printed": 1,
        "orchestral_8plus": 1,
        "synth_hw_3plus": 1,
        "synth_hw_1_2": 1,
        "neg_control": 1,
    }
    rep = sampler.compute_repeat_stats()
    assert rep["per_bucket"]["pre_engraved"]["effective_max_repeats"] == 7
    assert rep["per_bucket"]["real_hw_archival"]["effective_max_repeats"] == 7


def test_pre_engraved_online_photo_aug_parity():
    assert "pre_engraved" in uni_omr._ARCHIVAL_PHOTO_AUG_DOMAINS
    assert "real_hw_gold" in uni_omr._ARCHIVAL_PHOTO_AUG_DOMAINS
    # Must NOT pollute _ALL_HW_DOMAINS (keeps HW-only losses/metrics clean)
    assert "pre_engraved" not in uni_omr._ALL_HW_DOMAINS

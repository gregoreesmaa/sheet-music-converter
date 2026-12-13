#!/usr/bin/env python3
"""CPU unit tests for V14_ITER30 11-bucket micro-epoch cyclic deck sampler."""
from __future__ import annotations

import collections
import math
import random
import sys
from pathlib import Path

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import train_uni_v2 as tv2  # noqa: E402


def test_v14_iter30_weights_and_variance_compliance():
    w = tv2.STRATIFIED_FULLPAGE_WEIGHTS_V14_ITER30
    assert len(w) == 11
    assert math.isclose(sum(w.values()), 1.0, abs_tol=1e-9)
    # VARIANCE.md §1.1 [P0] neg_control <= 4.0% cap & easy/NC <= 30%
    assert w["neg_control"] <= 0.040
    assert w["legacy_printed"] + w["synth_hw_1_2"] + w["neg_control"] <= 0.300
    assert "synth_hw_8plus" in w and w["synth_hw_8plus"] == 0.060
    assert w["real_hw_archival"] == 0.090


def test_v14_iter30_cli_preset():
    args = tv2.build_arg_parser().parse_args(["--stratified-preset", "v14_iter30"])
    assert args.stratified_preset == "v14_iter30"


def test_v14_iter30_all_11_buckets_and_synth_hw_8plus_routing():
    bk_1st = "<schema:full> <staff-def> clef-G-2 key+0 time-4-4 bar"
    bk_4st = "<schema:full> " + " ".join("<staff-def> clef-G-2" for _ in range(4)) + " bar"
    bk_8st = "<schema:full> " + " ".join("<staff-def> clef-G-2" for _ in range(8)) + " bar"
    bk_perc = "<schema:full> <staff-def> clef-perc time-4-4 bar"

    rows = [
        {"image": "/content/data/s00/leg.jpg", "bekerns": [bk_4st], "domain": "printed"},
        {"image": "/content/data/s00/ver.jpg", "bekerns": [bk_4st], "domain": "printed", "engraver": "verovio"},
        {"image": "/content/data/s00/orch_pr.jpg", "bekerns": [bk_8st], "domain": "printed"},
        {"image": "/content/data/s00/perc.jpg", "bekerns": [bk_perc], "domain": "printed"},
        {"image": "/content/data/s00/pre.jpg", "bekerns": [bk_4st], "domain": "pre_engraved"},
        {"image": "/content/data/s00/gold.jpg", "bekerns": [bk_4st], "domain": "real_hw_gold"},
        {"image": "/content/data/s00/pseudo.jpg", "bekerns": [bk_4st], "domain": "real_hw_pseudo"},
        {"image": "/content/data/s00/hw_orch_hdr.jpg", "bekerns": [bk_8st], "domain": "hw_sim"},
        {"image": "/content/data/s00/hw_orch_tier.jpg", "bekerns": [bk_4st], "domain": "hw_sim", "tier": "T6_large_band_orch"},
        {"image": "/content/data/s00/hw_4st.jpg", "bekerns": [bk_4st], "domain": "hw_sim"},
        {"image": "/content/data/s00/hw_1st.jpg", "bekerns": [bk_1st], "domain": "hw_sim"},
        {"image": "/content/data/s00/nc.jpg", "bekerns": [], "domain": "neg_control"},
    ]
    sampler = tv2.ArchivalStratifiedFullPageSampler(rows, preset="v14_iter30")
    assert sampler.bucket_counts() == {
        "legacy_printed": 1,
        "non_musescore_engraved": 1,
        "orchestral_8plus": 1,
        "printed_tails_perc_tab": 1,
        "pre_engraved": 1,
        "real_hw_archival": 1,
        "real_hw_pseudo": 1,
        "synth_hw_8plus": 2,
        "synth_hw_3plus": 1,
        "synth_hw_1_2": 1,
        "neg_control": 1,
    }


def test_v14_iter30_cyclic_deck_zero_unseen_and_max_min_le_1():
    bk_1st = "<schema:full> <staff-def> clef-G-2 bar"
    bk_4st = "<schema:full> " + " ".join("<staff-def> clef-G-2" for _ in range(4)) + " bar"
    bk_8st = "<schema:full> " + " ".join("<staff-def> clef-G-2" for _ in range(8)) + " bar"
    bk_perc = "<schema:full> <staff-def> clef-perc bar"

    # Scaled-down mirror of iter29 manifest proportions (> 4096 rows to test default micro-epoch)
    rows = []
    rows.extend({"image": f"/d/leg_{i}.jpg", "bekerns": [bk_4st], "domain": "printed"} for i in range(1600))
    rows.extend({"image": f"/d/nm_{i}.jpg", "bekerns": [bk_4st], "domain": "printed", "engraver": "verovio"} for i in range(950))
    rows.extend({"image": f"/d/op_{i}.jpg", "bekerns": [bk_8st], "domain": "printed"} for i in range(20))
    rows.extend({"image": f"/d/pt_{i}.jpg", "bekerns": [bk_perc], "domain": "printed"} for i in range(30))
    rows.extend({"image": f"/d/pe_{i}.jpg", "bekerns": [bk_4st], "domain": "pre_engraved"} for i in range(40))
    rows.extend({"image": f"/d/gold_{i}.jpg", "bekerns": [bk_4st], "domain": "real_hw_gold"} for i in range(50))
    rows.extend({"image": f"/d/ps_{i}.jpg", "bekerns": [bk_4st], "domain": "real_hw_pseudo"} for i in range(150))
    rows.extend({"image": f"/d/h8_{i}.jpg", "bekerns": [bk_8st], "domain": "hw_sim"} for i in range(170))
    rows.extend({"image": f"/d/h3_{i}.jpg", "bekerns": [bk_4st], "domain": "hw_sim"} for i in range(1800))
    rows.extend({"image": f"/d/h1_{i}.jpg", "bekerns": [bk_1st], "domain": "hw_sim"} for i in range(600))
    rows.extend({"image": f"/d/nc_{i}.jpg", "bekerns": [], "domain": "neg_control"} for i in range(110))

    sampler = tv2.ArchivalStratifiedFullPageSampler(rows, preset="v14_iter30", max_image_repeats=4)
    assert sampler.raw_epoch_size == tv2.DEFAULT_MICRO_EPOCH_SIZE_V14 == 4096

    # real_hw_archival must NEVER be clipped even on a full-size epoch with max_image_repeats=4
    sampler_full = tv2.ArchivalStratifiedFullPageSampler(
        rows, preset="v14_iter30", epoch_size=len(rows), max_image_repeats=4
    )
    stats_full = sampler_full.compute_repeat_stats()
    assert "real_hw_archival" not in stats_full["capped_buckets"]
    assert stats_full["per_bucket"]["real_hw_archival"]["effective_quota"] == stats_full["per_bucket"]["real_hw_archival"]["uncapped_quota"]

    # Draw 3 micro-epochs (~12,288 draws > 2.2x dataset) and verify 0 unseen & max-min <= 1 in EVERY bucket
    rng = random.Random(42)
    draws = []
    for _ in range(3):
        ep = sampler.sample_epoch(rng)
        assert len(ep) == sampler.epoch_size
        draws.extend(ep)

    counts = collections.Counter(draws)
    for bname, pool in sampler.buckets.items():
        b_counts = [counts[idx] for idx in pool]
        assert max(b_counts) - min(b_counts) <= 1, f"{bname}: max={max(b_counts)} min={min(b_counts)}"
        assert min(b_counts) >= 1, f"{bname} had unseen rows: {b_counts.count(0)}"

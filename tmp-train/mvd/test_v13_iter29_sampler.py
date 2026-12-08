#!/usr/bin/env python3
"""CPU unit tests for V13_ITER29 stratified sampler preset, pure-printed orchestral_8plus,
and Colab-path-rewrite-safe printed_tails_perc_tab routing.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import train_uni_v2 as tv2  # noqa: E402


def test_v13_iter29_weights_sum_and_exact_values():
    w = tv2.STRATIFIED_FULLPAGE_WEIGHTS_V13_ITER29
    assert math.isclose(sum(w.values()), 1.0, abs_tol=1e-9)
    assert w == {
        "legacy_printed": 0.210,
        "non_musescore_engraved": 0.110,
        "orchestral_8plus": 0.050,
        "printed_tails_perc_tab": 0.030,
        "pre_engraved": 0.040,
        "real_hw_archival": 0.070,
        "real_hw_pseudo": 0.030,
        "synth_hw_3plus": 0.260,
        "synth_hw_1_2": 0.130,
        "neg_control": 0.070,
    }


def test_v13_iter29_cli_preset_choice():
    parser = tv2.build_arg_parser()
    args = parser.parse_args(["--stratified-preset", "v13_iter29"])
    assert args.stratified_preset == "v13_iter29"


def test_orchestral_8plus_excludes_hw_sim_and_real_hw():
    """EXP-D25..D30 t6_large_band_orch hw_sim rows (>=8 staves) must route to synth_hw_3plus,
    NEVER orchestral_8plus; real_hw >=8 staves must route to real_hw_archival;
    printed >=8 staves (even with a percussion staff) must route to orchestral_8plus.
    """
    bk_8st = "<schema:full> " + " ".join("<staff-def> clef-G-2" for _ in range(8)) + " bar"
    bk_8st_with_perc = (
        "<schema:full> "
        + " ".join("<staff-def> clef-G-2" for _ in range(7))
        + " <staff-def> clef-perc bar"
    )
    bk_10st = "<schema:full> " + " ".join("<staff-def> clef-F-4" for _ in range(10)) + " bar"

    # Direct classify_fullpage_bucket_v2 checks
    assert (
        tv2.classify_fullpage_bucket_v2(
            "/content/data/exp_d25/t6_large_band_orch_001.jpg",
            "hw_sim",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_synth_hw_staves=True,
            split_iter24_buckets=True,
            split_iter28_buckets=True,
            split_iter29_buckets=True,
            beks=[bk_10st],
        )
        == "synth_hw_3plus"
    )
    assert (
        tv2.classify_fullpage_bucket_v2(
            "/content/data/real_hw_gold/orch_ms_001.jpg",
            "real_hw_gold",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_synth_hw_staves=True,
            split_iter24_buckets=True,
            split_iter28_buckets=True,
            split_iter29_buckets=True,
            beks=[bk_10st],
        )
        == "real_hw_archival"
    )
    assert (
        tv2.classify_fullpage_bucket_v2(
            "/content/data/orch/symphony_001.jpg",
            "printed",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_synth_hw_staves=True,
            split_iter24_buckets=True,
            split_iter28_buckets=True,
            split_iter29_buckets=True,
            beks=[bk_8st_with_perc],
        )
        == "orchestral_8plus"
    )

    # Sampler check on both v12_iter28 and v13_iter29
    pairs = [
        ("D:/tmp/exp_d25/t6_large_band_orch_001.jpg", [bk_10st], "hw_sim"),
        ("D:/tmp/exp_d30/t6_large_band_orch_002.jpg", [bk_8st], "hw_sim"),
        ("D:/tmp/orch/symphony_001.jpg", [bk_8st_with_perc], "printed"),
    ]
    for preset in ("v12_iter28", "v13_iter29"):
        sampler = tv2.ArchivalStratifiedFullPageSampler(pairs, preset=preset, epoch_size=100)
        counts = sampler.bucket_counts()
        assert counts["orchestral_8plus"] == 1, f"{preset}: {counts}"
        assert counts["synth_hw_3plus"] == 2, f"{preset}: {counts}"


def test_v13_iter29_all_10_buckets_and_colab_rewritten_printed_tails(tmp_path: Path):
    """Verify all 10 v13_iter29 buckets populate and printed_tails_perc_tab survives Colab path
    rewriting via both metadata (iter27_source/source/domain) and bekern headers (clef-perc/clef-TAB).
    """
    bk_1st = "<schema:full> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 bar"
    bk_3st = "<schema:full> <staff-def> clef-G-2 <staff-def> clef-G-2 <staff-def> clef-F-4 key+0 time-4-4 bar"
    bk_8st = "<schema:full> " + " ".join("<staff-def> clef-G-2" for _ in range(8)) + " bar"
    bk_perc = "<schema:full> <staff-def> clef-perc time-4-4 voice-1 quarter C 4 bar"
    bk_tab = "<schema:full> <staff-def> clef-TAB time-4-4 voice-1 quarter C 4 bar"

    # 1. Dict-style rows with Colab-rewritten paths
    dict_rows = [
        {"image": "/content/data/s00/p_001.jpg", "bekerns": [bk_3st], "domain": "printed"},
        {"image": "/content/data/s00/p_002.jpg", "bekerns": [bk_3st], "domain": "printed", "iter28_source": "verovio_w1"},
        {"image": "/content/data/s00/p_003.jpg", "bekerns": [bk_8st], "domain": "printed"},
        {"image": "/content/data/s00/p_004.jpg", "bekerns": [bk_1st], "domain": "printed", "iter27_source": "iter24_printed_tails"},
        {"image": "/content/data/s00/p_005.jpg", "bekerns": [bk_1st], "domain": "printed", "source": "printed_tails_batch"},
        {"image": "/content/data/s00/p_006.jpg", "bekerns": [bk_perc], "domain": "printed"},
        {"image": "/content/data/s00/p_007.jpg", "bekerns": [bk_tab], "domain": "printed"},
        {"image": "/content/data/s00/p_008.jpg", "bekerns": [bk_3st], "domain": "pre_engraved"},
        {"image": "/content/data/s00/p_009.jpg", "bekerns": [bk_3st], "domain": "real_hw_gold"},
        {"image": "/content/data/s00/p_010.jpg", "bekerns": [bk_3st], "domain": "real_hw_pseudo"},
        {"image": "/content/data/s00/p_011.jpg", "bekerns": [bk_3st], "domain": "hw_sim"},
        {"image": "/content/data/s00/p_012.jpg", "bekerns": [bk_1st], "domain": "hw_sim"},
        # hw_sim with clef-perc must NOT route to printed_tails_perc_tab (stays synth_hw_1_2)
        {"image": "/content/data/s00/p_013.jpg", "bekerns": [bk_perc], "domain": "hw_sim"},
        {"image": "/content/data/s00/p_014.jpg", "bekerns": [], "domain": "neg_control"},
    ]
    sampler = tv2.ArchivalStratifiedFullPageSampler(dict_rows, preset="v13_iter29", epoch_size=1000)
    assert sampler.bucket_counts() == {
        "legacy_printed": 1,
        "non_musescore_engraved": 1,
        "orchestral_8plus": 1,
        "printed_tails_perc_tab": 4,
        "pre_engraved": 1,
        "real_hw_archival": 1,
        "real_hw_pseudo": 1,
        "synth_hw_3plus": 1,
        "synth_hw_1_2": 2,
        "neg_control": 1,
    }

    # 2. Full manifest JSONL loaded via load_fullpage_manifest_rows (tuple path used in Colab training!)
    pages_dir = tmp_path / "iter29_shards" / "pages" / "s00"
    pages_dir.mkdir(parents=True, exist_ok=True)
    bk_plain_p = pages_dir / "plain.txt"
    bk_plain_p.write_text(bk_1st, encoding="utf-8")
    bk_perc_p = pages_dir / "perc.txt"
    bk_perc_p.write_text(bk_perc, encoding="utf-8")
    bk_tab_p = pages_dir / "tab.txt"
    bk_tab_p.write_text(bk_tab, encoding="utf-8")
    bk_orch_hw_p = pages_dir / "orch_hw.txt"
    bk_orch_hw_p.write_text(bk_8st, encoding="utf-8")

    specs = [
        ("p_000001.jpg", bk_plain_p, "printed", {"iter27_source": "iter24_printed_tails"}),
        ("p_000002.jpg", bk_plain_p, "printed", {"source": "printed_tails_extra"}),
        ("p_000003.jpg", bk_perc_p, "printed", {}),
        ("p_000004.jpg", bk_tab_p, "printed", {}),
        ("p_000005.jpg", bk_plain_p, "printed", {"iter28_source": "lilypond_w2"}),
        ("p_000006.jpg", bk_plain_p, "printed", {}),
        ("p_000007.jpg", bk_orch_hw_p, "hw_sim", {}),
    ]
    manifest_rows = []
    for fname, bkp, dom, extra in specs:
        im_p = pages_dir / fname
        im_p.write_bytes(b"\xff\xd8\xff\xd9")
        row = {
            "image": str(im_p),
            "bekerns": [str(bkp)],
            "domain": dom,
            "bekern_version": "full",
            "layer_mask": 15,
        }
        row.update(extra)
        manifest_rows.append(row)

    mf_p = tmp_path / "colab_iter29_manifest.jsonl"
    mf_p.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    loaded = tv2.load_fullpage_manifest_rows(mf_p)
    assert len(loaded) == 7
    sampler2 = tv2.ArchivalStratifiedFullPageSampler(loaded, preset="v13_iter29", epoch_size=100)
    counts2 = sampler2.bucket_counts()
    assert counts2["printed_tails_perc_tab"] == 4
    assert counts2["non_musescore_engraved"] == 1
    assert counts2["legacy_printed"] == 1
    assert counts2["synth_hw_3plus"] == 1
    assert counts2["orchestral_8plus"] == 0

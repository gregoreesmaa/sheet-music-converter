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


def test_v13_iter29_cutaway_routes_to_printed_tails_perc_tab(tmp_path: Path):
    """Cutaway scores (v4wave03_cutaway or 'cutaway' in source/source_id/path) must route
    into printed_tails_perc_tab in v13_iter29 even when engraved by Verovio/LilyPond or
    after Colab path rewriting, without leaking hw_sim cutaway rows into printed_tails_perc_tab.
    """
    bk_3st = "<schema:full> <staff-def> clef-G-2 <staff-def> clef-G-2 <staff-def> clef-F-4 key+0 time-4-4 bar"

    # 1. Direct classify_fullpage_bucket_v2 path-based routing (even with non-MuseScore engraver)
    assert (
        tv2.classify_fullpage_bucket_v2(
            "D:/tmp/v4wave03_cutaway/aloha_oe_p01.jpg",
            "printed",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_synth_hw_staves=True,
            split_iter24_buckets=True,
            split_iter28_buckets=True,
            split_iter29_buckets=True,
            beks=[bk_3st],
            engraver="lilypond",
        )
        == "printed_tails_perc_tab"
    )
    # hw_sim with 'cutaway' in path must remain synth_hw_3plus
    assert (
        tv2.classify_fullpage_bucket_v2(
            "D:/tmp/hw_sim/cutaway_sim_001.jpg",
            "hw_sim",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_synth_hw_staves=True,
            split_iter24_buckets=True,
            split_iter28_buckets=True,
            split_iter29_buckets=True,
            beks=[bk_3st],
        )
        == "synth_hw_3plus"
    )

    # 2. Dict-style rows with Colab-rewritten paths & non-MuseScore engraver metadata
    dict_rows = [
        {
            "image": "/content/data/iter29_delta/pages/s00/p_001.jpg",
            "bekerns": [bk_3st],
            "domain": "printed",
            "source": "v4wave03_cutaway",
            "engraver": "lilypond",
        },
        {
            "image": "/content/data/iter29_delta/pages/s00/p_002.jpg",
            "bekerns": [bk_3st],
            "domain": "non_musescore_engraved",
            "source_id": "aloha_oe_cutaway_p01",
            "engraver": "verovio",
        },
        {
            "image": "/content/data/iter29_delta/pages/s00/p_003.jpg",
            "bekerns": [bk_3st],
            "domain": "printed",
            "iter28_source": "lilypond_w2",
            "engraver": "lilypond",
        },
    ]
    sampler = tv2.ArchivalStratifiedFullPageSampler(dict_rows, preset="v13_iter29", epoch_size=100)
    counts = sampler.bucket_counts()
    assert counts["printed_tails_perc_tab"] == 2
    assert counts["non_musescore_engraved"] == 1

    # 3. Full manifest JSONL loaded via load_fullpage_manifest_rows (Colab tuple path)
    # Use a neutral temp dir prefix so the test function's tmp_path name does not inject 'cutaway' into p_000003.jpg.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="iter29_shards_") as td:
        td_path = Path(td)
        pages_dir = td_path / "pages" / "s00"
        pages_dir.mkdir(parents=True, exist_ok=True)
        bk_p = pages_dir / "score.txt"
        bk_p.write_text(bk_3st, encoding="utf-8")

        specs = [
            ("p_000001.jpg", "printed", {"source": "v4wave03_cutaway", "engraver": "lilypond"}),
            ("p_000002.jpg", "printed", {"source_id": "cutaway_verovio_002", "iter28_source": "verovio_w1"}),
            ("p_000003.jpg", "printed", {"iter28_source": "lilypond_w2", "engraver": "lilypond"}),
            ("p_000004.jpg", "hw_sim", {"source": "v4wave03_cutaway"}),
        ]
        manifest_rows = []
        for fname, dom, extra in specs:
            im_p = pages_dir / fname
            im_p.write_bytes(b"\xff\xd8\xff\xd9")
            row = {
                "image": str(im_p),
                "bekerns": [str(bk_p)],
                "domain": dom,
                "bekern_version": "full",
                "layer_mask": 15,
            }
            row.update(extra)
            manifest_rows.append(row)

        mf_p = td_path / "manifest.jsonl"
        mf_p.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

        loaded = tv2.load_fullpage_manifest_rows(mf_p)
        assert len(loaded) == 4
        sampler2 = tv2.ArchivalStratifiedFullPageSampler(loaded, preset="v13_iter29", epoch_size=100)
        counts2 = sampler2.bucket_counts()
        assert counts2["printed_tails_perc_tab"] == 2
        assert counts2["non_musescore_engraved"] == 1
        assert counts2["synth_hw_3plus"] == 1


def test_c31_bekern_header_info_full_vocab_perc_tab_and_fret():
    """C3.1: _bekern_header_info detects FULL_VOCAB clef-p-*, clef-T-* (case-insensitive),
    body fret-* tokens, and legacy clef-perc/clef-tab without false positives on pitched scores.
    """
    bk_pitched = "<schema:full> <staff-def> clef-G-2 <staff-def> clef-F-4 <sys> <staff> quarter C 4 bar"
    assert tv2._bekern_header_info([bk_pitched]) == (2, False)

    bk_perc_p1 = "<schema:full> <staff-def> clef-p-1 time-4-4 <sys> <staff> quarter C 4 bar"
    assert tv2._bekern_header_info([bk_perc_p1]) == (1, True)

    bk_perc_p5 = "<schema:full> <staff-def> clef-P-5 time-4-4 <sys> <staff> quarter C 4 bar"
    assert tv2._bekern_header_info([bk_perc_p5]) == (1, True)

    bk_tab_t6 = "<schema:full> <staff-def> clef-T-6 time-4-4 <sys> <staff> quarter C 4 bar"
    assert tv2._bekern_header_info([bk_tab_t6]) == (1, True)

    bk_tab_t4_lower = "<schema:full> <staff-def> clef-t-4 time-4-4 <sys> <staff> quarter C 4 bar"
    assert tv2._bekern_header_info([bk_tab_t4_lower]) == (1, True)

    bk_fret_body = "<schema:full> <staff-def> clef-G-2 time-4-4 <sys> <staff> voice-1 fret-3 quarter C 4 bar"
    assert tv2._bekern_header_info([bk_fret_body]) == (1, True)

    bk_legacy_perc = "<schema:full> <staff-def> clef-perc time-4-4 bar"
    assert tv2._bekern_header_info([bk_legacy_perc]) == (1, True)

    bk_legacy_tab = "<schema:full> <staff-def> clef-TAB time-4-4 bar"
    assert tv2._bekern_header_info([bk_legacy_tab]) == (1, True)


def test_c31_cutaway_before_orchestral_8plus_and_orch_perc_preserved():
    """C3.1: Explicit cutaway/printed_tails rows route to printed_tails_perc_tab BEFORE
    orchestral_8plus even with >=8 staves, while >=8-staff orchestral scores with perc/tab
    staves stay in orchestral_8plus (not drained), and <8-staff perc/tab routes to
    printed_tails_perc_tab.
    """
    bk_10st = "<schema:full> " + " ".join("<staff-def> clef-G-2" for _ in range(10)) + " bar"
    bk_10st_perc = (
        "<schema:full> "
        + " ".join("<staff-def> clef-G-2" for _ in range(9))
        + " <staff-def> clef-p-5 bar"
    )
    bk_2st_tab = "<schema:full> <staff-def> clef-G-2 <staff-def> clef-T-6 bar"
    bk_2st_fret = "<schema:full> <staff-def> clef-G-2 <sys> <staff> fret-0 quarter E 2 bar"

    kw = dict(
        split_archival_hw=True,
        support_v3_buckets=True,
        split_synth_hw_staves=True,
        split_iter24_buckets=True,
        split_iter28_buckets=True,
        split_iter29_buckets=True,
    )
    # 1) Explicit cutaway >=8 staves -> printed_tails_perc_tab (NOT orchestral_8plus)
    assert (
        tv2.classify_fullpage_bucket_v2(
            "D:/tmp/v4wave03_cutaway/mahler_cutaway_10st.jpg",
            "printed",
            beks=[bk_10st],
            **kw,
        )
        == "printed_tails_perc_tab"
    )
    # 2) Explicit printed_tails >=8 staves -> printed_tails_perc_tab
    assert (
        tv2.classify_fullpage_bucket_v2(
            "D:/tmp/iter24_printed_tails/orch_tail_10st.jpg",
            "printed",
            beks=[bk_10st],
            **kw,
        )
        == "printed_tails_perc_tab"
    )
    # 3) Regular orchestral >=8 staves with clef-p-5 -> stays orchestral_8plus (not drained!)
    assert (
        tv2.classify_fullpage_bucket_v2(
            "D:/tmp/orch/beethoven_sym9_p01.jpg",
            "printed",
            beks=[bk_10st_perc],
            **kw,
        )
        == "orchestral_8plus"
    )
    # 4) <8-staff tab (clef-T-6) and fret-* body -> printed_tails_perc_tab
    assert (
        tv2.classify_fullpage_bucket_v2(
            "/content/data/s00/p_tab.jpg",
            "printed",
            beks=[bk_2st_tab],
            **kw,
        )
        == "printed_tails_perc_tab"
    )
    assert (
        tv2.classify_fullpage_bucket_v2(
            "/content/data/s00/p_fret.jpg",
            "printed",
            beks=[bk_2st_fret],
            **kw,
        )
        == "printed_tails_perc_tab"
    )

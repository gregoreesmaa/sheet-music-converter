#!/usr/bin/env python3
"""CPU-only unit tests for ``harvest_real_hw_pseudolabels.py``."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from fingerprint_harvester import EvalLeakageGuard  # noqa: E402
import harvest_real_hw_pseudolabels as h  # noqa: E402


def _make_measure(pitches: list[tuple[str, str]], barline: str = "bar") -> list[str]:
    toks = ["voice-1"]
    for step, octave in pitches:
        toks.extend(["quarter", step, octave])
    toks.append(barline)
    return toks


def _make_system(
    n_measures: int = 3,
    staves: int = 1,
    rest_bars: int = 0,
    sys_idx: int = 0,
    vary: bool = True,
) -> list[str]:
    pitch_sets = [
        [("quarter", "C"), ("quarter", "D"), ("quarter", "E"), ("quarter", "F")],
        [("eighth", "G"), ("eighth", "A"), ("quarter", "B"), ("half", "C")],
        [("half", "E"), ("quarter", "G"), ("eighth", "F"), ("eighth", "D")],
        [("quarter", "A"), ("eighth", "G"), ("eighth", "F"), ("eighth", "E"), ("eighth", "D")],
        [("quarter", "D"), ("quarter", "F"), ("half", "A")],
    ]
    toks: list[str] = []
    for s in range(staves):
        clef = "clef-G-2" if s == 0 else "clef-F-4"
        toks.extend([clef, "key+0", "time-4-4"])
    for m in range(n_measures):
        for s in range(staves):
            if s > 0:
                toks.append("<staff>")
            if m < rest_bars:
                toks.extend(["voice-1", "bar-rest"])
            else:
                base_oct = "4" if s == 0 else "3"
                pat = pitch_sets[(sys_idx * 2 + m + s) % len(pitch_sets)] if vary else pitch_sets[0]
                toks.append("voice-1")
                for dur, step in pat:
                    toks.extend([dur, step, base_oct])
        toks.append("bar")
    return toks


def _make_page_tokens(
    n_systems: int = 3,
    measures_per_sys: int = 3,
    staves: int = 1,
    rest_bars_per_sys: int = 0,
    vary_systems: bool = True,
) -> list[str]:
    toks: list[str] = []
    for i in range(n_systems):
        if i > 0:
            toks.append("<sys>")
        m_cnt = measures_per_sys + (i % 2 if vary_systems and measures_per_sys >= 2 else 0)
        toks.extend(
            _make_system(
                n_measures=m_cnt,
                staves=staves,
                rest_bars=rest_bars_per_sys,
                sys_idx=i,
                vary=vary_systems,
            )
        )
    return toks


def _ok_candidate(**overrides) -> h.IndexCandidate:
    base = dict(
        image_path=r"D:\tmp\unlabeled-10k-real\rism_hw\images\rism-ch_1001257463.jpg",
        archive="rism_hw",
        license="PDM 1.0",
        n_staves=3,
        n_bars=12,
        width=1800,
        height=1312,
        dhash="d1cba58189e183c1",
        eval_min_dhash_dist=20,
    )
    base.update(overrides)
    return h.IndexCandidate(**base)


@pytest.fixture(scope="module")
def real_vocab() -> set[str]:
    return h.load_vocab(h.DEFAULT_VOCAB_PATH)


def test_parse_both_index_schemas_and_dedup(tmp_path: Path) -> None:
    idx1 = tmp_path / "verified_hw_index.jsonl"
    idx2 = tmp_path / "verified_20c21c_index.jsonl"
    idx1.write_text(
        json.dumps(
            {
                "passed": True,
                "is_music": True,
                "n_staves": 10,
                "n_bars_detected": 18,
                "orig_w": 1800,
                "orig_h": 1312,
                "dhash": "abc123",
                "eval_min_dhash_dist": 22,
                "path": r"D:\tmp\rism\page_a.jpg",
                "source": "rism_hw",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    idx2.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "image_path": r"D:/tmp/rism/page_a.jpg",  # duplicate of idx1
                        "source": "polona_pl",
                        "license": "PDM 1.0",
                    }
                ),
                json.dumps(
                    {
                        "image_path": r"D:\tmp\polona\page_b.jpg",
                        "source": "polona_pl",
                        "license": "CC-BY-4.0",
                        "width": 800,
                        "height": 1100,
                        "dhash_hex": "def456",
                        "composer": "Surzynski, Mieczyslaw",
                        "title": "Fantazja op. 30",
                        "synthetic": False,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cands = h.load_index_candidates([idx1, idx2])
    assert len(cands) == 2
    assert cands[0].archive == "rism_hw"
    assert cands[0].n_staves == 10
    assert cands[0].n_bars == 18
    assert cands[0].width == 1800
    assert cands[0].license == "UNKNOWN"
    assert cands[1].archive == "polona_pl"
    assert cands[1].license == "CC-BY-4.0"
    assert cands[1].n_staves is None
    assert cands[1].n_bars is None
    assert cands[1].dhash == "def456"

    limited = h.load_index_candidates([idx1, idx2], limit=1)
    assert len(limited) == 1


@pytest.mark.parametrize(
    "overrides,expected_ok",
    [
        ({}, True),
        ({"license": "CC-BY-4.0", "archive": "polona_pl", "title": "French Concerto in C"}, True),
        ({"license": "CC0", "composer": "Francesca Caccini", "title": "Syncopation Study"}, True),
        ({"archive": "gallica_bnf"}, False),
        ({"image_path": r"D:\tmp\bnf_scans\p01.jpg"}, False),
        ({"image_path": r"D:\tmp\debussy-omr\train_pages\p01.jpg"}, False),
        ({"image_path": r"D:\tmp\corpus10x-NC\cvc-muscima\p01.png"}, False),
        ({"license": "CC-BY-NC-4.0"}, False),
        ({"license": "NC"}, False),
        ({"license": "Non-Commercial Only"}, False),
        ({"archive": "openewld"}, False),
        ({"synthetic": True}, False),
    ],
)
def test_commercial_purity_gate(overrides: dict, expected_ok: bool) -> None:
    cand = _ok_candidate(**overrides)
    ok, reason = h.check_commercial_purity(cand)
    assert ok is expected_ok, f"Unexpected result for {overrides}: {(ok, reason)}"


def test_eval_leakage_guard_and_dhash_gate() -> None:
    guard = EvalLeakageGuard()
    guard._register_slug("hw-mozart-k458-1")
    guard._register_slug("hwm-clean-bach-bwv1001")

    clean_cand = _ok_candidate(
        image_path=r"D:\tmp\rism\rism-ch_1001257463.jpg",
        title="Sonata in D",
        eval_min_dhash_dist=20,
    )
    ok, _ = h.check_eval_leakage(clean_cand, guard=guard)
    assert ok

    leaked_slug = _ok_candidate(image_path=r"D:\tmp\rism\hw-mozart-k458-1.jpg")
    ok, reason = h.check_eval_leakage(leaked_slug, guard=guard)
    assert not ok and "eval_leakage" in reason

    leaked_cat = _ok_candidate(composer="Mozart", title="String Quartet KV 458")
    ok, reason = h.check_eval_leakage(leaked_cat, guard=guard)
    assert not ok and "eval_leakage" in reason

    too_close = _ok_candidate(eval_min_dhash_dist=5)
    ok, reason = h.check_eval_leakage(too_close, guard=guard, min_eval_dhash_dist=8)
    assert not ok and "eval_dhash_too_close" in reason


def test_happy_path_all_gates_pass(real_vocab: set[str], tmp_path: Path) -> None:
    raw_toks = _make_page_tokens(n_systems=3, measures_per_sys=3, staves=1)
    cand = _ok_candidate(n_staves=3, n_bars=12)
    dec = h.DecodeResult(
        raw_tokens=raw_toks,
        hit_eos=True,
        mtp_acc=0.96,
        mean_token_logprob=-0.05,
        n_generated_tokens=len(raw_toks) + 1,
    )
    cfg = h.HarvestGateConfig()
    res = h.evaluate_decoded_page(
        cand=cand,
        dec=dec,
        vocab=real_vocab,
        cfg=cfg,
        strict_decode_fn=lambda toks: (True, "ok"),
    )
    assert res["accepted"], f"Expected accept, got {res['reject_reasons']}"
    assert res["stats"]["n_systems"] == 3
    assert res["stats"]["n_measures"] == 10
    assert res["stats"]["n_notes"] >= 30
    assert res["stats"]["pred_total_staves"] == 3
    assert res["stats"]["rest_bar_frac"] == 0.0

    # Verify manifest row and atomic bekern writes
    key = h.make_page_key(cand.image_path)
    bek_paths = h.write_accepted_bekerns(res["canon_systems"], tmp_path / "bekerns", key)
    assert len(bek_paths) == 3
    for bp in bek_paths:
        assert Path(bp).is_file()

    row = h.build_manifest_row(
        cand=cand,
        eval_res=res,
        bekern_paths=bek_paths,
        ckpt="D:/tmp/exp_arch_02/step_007253.pt",
        ckpt_step=7253,
        max_dim=1536,
    )
    assert row["domain"] == "real_hw_pseudo"
    assert row["source"] == "noisy_student_patchmerger1x2_v1"
    assert row["bekern_canon"] is True
    assert row["license"] == "PDM 1.0"
    assert row["archive"] == "rism_hw"
    assert row["mtp_acc"] == 0.96
    assert row["mean_token_logprob"] == -0.05
    assert row["n_bars_visual"] == 12


def test_post_decode_gates_reject_each_failure_mode(real_vocab: set[str]) -> None:
    good_toks = _make_page_tokens(n_systems=3, measures_per_sys=3, staves=1)
    cfg = h.HarvestGateConfig()
    ok_dec = lambda toks: (True, "ok")

    # 1. Truncated (hit_eos=False)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3),
        h.DecodeResult(good_toks, hit_eos=False, mtp_acc=0.97, mean_token_logprob=-0.05),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and "no_eos_truncated" in res["reject_reasons"]

    # 2. Low MTP acceptance
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3),
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.91, mean_token_logprob=-0.05),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("low_mtp_acc" in r for r in res["reject_reasons"])

    # 3. Low mean token logprob (tightened default -0.09 rejects -0.12)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3),
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.12),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("low_mean_logprob" in r for r in res["reject_reasons"])

    # 4. OOV token
    oov_toks = list(good_toks) + ["hallucinated-oov-token"]
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3),
        h.DecodeResult(oov_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.05),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("oov_tokens" in r for r in res["reject_reasons"])

    # 5. Too few systems (< 2)
    one_sys = _make_page_tokens(n_systems=1, measures_per_sys=8, staves=1)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=1),
        h.DecodeResult(one_sys, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.05),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("too_few_systems" in r for r in res["reject_reasons"])

    # 6. Too few measures (< 4) and too few notes (< 25)
    tiny_toks = _make_page_tokens(n_systems=2, measures_per_sys=1, staves=1)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=2),
        h.DecodeResult(tiny_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.05),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"]
    assert any("too_few_measures" in r for r in res["reject_reasons"])
    assert any("too_few_notes" in r for r in res["reject_reasons"])

    # 7. High rest-bar fraction (> 0.35): 2 of 4 measures per sys are rest-only -> >= 0.44
    resty_toks = _make_page_tokens(
        n_systems=4, measures_per_sys=4, staves=1, rest_bars_per_sys=2
    )
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=4),
        h.DecodeResult(resty_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.05),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("high_rest_bar_frac" in r for r in res["reject_reasons"])

    # 8. Visual n_staves mismatch (3 single-staff systems predicted on 10-staff page)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=10),
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.05),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("sys_staves_mismatch" in r for r in res["reject_reasons"])

    # 9. Multi-staff piano page: n_staves=6, 2 staves/sys -> pred_total=6 -> PASS
    piano_toks = _make_page_tokens(n_systems=3, measures_per_sys=3, staves=2)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=6),
        h.DecodeResult(piano_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.05),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert res["accepted"], f"Piano multi-staff should pass: {res['reject_reasons']}"

    # 10. Missing visual n_staves (unit test without image) -> PASS
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=None, n_bars=None),
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.05),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert res["accepted"]

    # 11. Strict bekern-decode failure
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3),
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.05),
        real_vocab,
        cfg,
        lambda toks: (False, "bekern_decode_rc(1)"),
    )
    assert not res["accepted"] and any("strict_decode_fail" in r for r in res["reject_reasons"])


def test_real_strict_bekern_decode_binary(tmp_path: Path) -> None:
    """Exercise the real ``assembly-serialize.exe bekern-decode`` binary (NO --lenient)."""
    good_toks = _make_page_tokens(n_systems=2, measures_per_sys=2, staves=1)
    stitched, _ = h.ev.stitch_uni_tokens(good_toks)
    ok, msg = h.check_strict_bekern_decode(stitched, workdir=tmp_path, stem="good")
    assert ok, f"Expected strict bekern-decode to succeed on valid tokens, got {msg}"

    # Garbage token stream must fail strict decode
    bad_ok, _ = h.check_strict_bekern_decode(
        ["clef-G-2", "not-a-valid-token", "bar"], workdir=tmp_path, stem="bad"
    )
    assert not bad_ok


def test_resume_seen_keys_and_cli_parser(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest_real_hw_pseudo.jsonl"
    ledger = tmp_path / "processed_ledger.jsonl"
    manifest.write_text(
        json.dumps({"image": "D:/tmp/rism/a.jpg"}) + "\n", encoding="utf-8"
    )
    ledger.write_text(
        json.dumps({"image": r"D:\tmp\rism\b.jpg", "status": "rejected"}) + "\n",
        encoding="utf-8",
    )
    seen = h._load_seen_keys(manifest, ledger)
    assert h._norm_path_key(r"D:\tmp\rism\a.jpg") in seen
    assert h._norm_path_key("D:/tmp/rism/b.jpg") in seen

    parser = h.build_arg_parser()
    args = parser.parse_args(
        [
            "--ckpt",
            r"D:\tmp\exp_arch_02\step_007253.pt",
            "--index",
            r"D:\tmp\hw-corpus-50k\verified_hw_index.jsonl",
            r"D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl",
            "--out-dir",
            r"D:\tmp\real-hw-pseudolabels-v1",
            "--limit",
            "500",
            "--resume",
            "--min-mtp-acc",
            "0.93",
            "--min-mean-logprob",
            "-0.25",
            "--max-dim",
            "1536",
            "--max-len",
            "3584",
            "--use-grammar",
            "--use-mtp-spec",
            "--bf16",
            "--no-cudnn",
        ]
    )
    assert len(args.index) == 2
    assert args.limit == 500
    assert args.resume is True
    assert args.min_mtp_acc == pytest.approx(0.93)
    assert args.min_mean_logprob == pytest.approx(-0.25)
    assert args.max_dim == 1536
    assert args.max_len == 3584
    assert args.use_grammar is True
    assert args.use_mtp_spec is True
    assert args.bf16 is True
    assert args.no_cudnn is True
    assert args.exclude_printed_suspects is True
    assert args.max_archive_frac == pytest.approx(0.35)

    # Verify tightened default --min-mean-logprob (-0.09)
    default_args = parser.parse_args(["--ckpt", "x.pt", "--index", "idx.jsonl"])
    assert default_args.min_mean_logprob == pytest.approx(-0.09)
    assert default_args.exclude_printed_suspects is True
    assert default_args.max_archive_frac == pytest.approx(0.35)


def test_total_staves_and_visual_bars_gates(real_vocab: set[str]) -> None:
    cfg = h.HarvestGateConfig()
    ok_dec = lambda toks: (True, "ok")

    # 12-staff monophonic part -> 28-staff SQ hallucination (7 systems x 4 staves) MUST REJECT
    sq_halluc = _make_page_tokens(n_systems=7, measures_per_sys=3, staves=4)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=12, n_bars=20),
        h.DecodeResult(sq_halluc, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.04),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"]
    assert res["stats"]["pred_total_staves"] == 28
    assert any("sys_staves_mismatch" in r for r in res["reject_reasons"])

    # Boundary tolerance: abs(pred_total - vis) <= max(1, int(0.15 * vis))
    assert h.check_visual_staves_consistency(13, 1.0, n_staves=12, pred_total_staves=13)[0] is True
    assert h.check_visual_staves_consistency(14, 1.0, n_staves=12, pred_total_staves=14)[0] is False
    assert h.check_visual_staves_consistency(12, 1.0, n_staves=14, pred_total_staves=12)[0] is True
    assert h.check_visual_staves_consistency(11, 1.0, n_staves=14, pred_total_staves=11)[0] is False
    assert h.check_visual_staves_consistency(3, 1.0, n_staves=0, pred_total_staves=3)[0] is False

    # Visual n_bars < 4 rejects barless mensural / plainchant manuscripts
    barless_cand = _ok_candidate(n_staves=3, n_bars=2)
    pre_reasons = h.check_pre_decode_gates(barless_cand, guard=None, cfg=cfg)
    assert any("too_few_visual_bars" in r for r in pre_reasons)

    good_toks = _make_page_tokens(n_systems=3, measures_per_sys=3, staves=1)
    res_barless = h.evaluate_decoded_page(
        barless_cand,
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.04),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res_barless["accepted"]
    assert any("too_few_visual_bars" in r for r in res_barless["reject_reasons"])

    # Exactly n_bars == 4 passes
    res_four = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3, n_bars=4),
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.04),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert res_four["accepted"], f"n_bars=4 should pass: {res_four['reject_reasons']}"


def test_inline_visual_staves_and_bars_preserves_cuda_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    from PIL import Image, ImageDraw

    # Draw a clean synthetic 3-staff score with vertical barlines on white paper
    img = Image.new("L", (800, 1000), color=245)
    draw = ImageDraw.Draw(img)
    for s_idx in range(3):
        y0 = 150 + s_idx * 250
        for line in range(5):
            y = y0 + line * 10
            draw.line([(60, y), (740, y)], fill=20, width=2)
        for bx in (180, 320, 460, 600, 730):
            draw.line([(bx, y0), (bx, y0 + 40)], fill=20, width=2)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    n_staves, n_bars = h.compute_visual_staves_and_bars(img)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    assert n_staves == 3
    assert n_bars is not None and n_bars >= 4


def test_degenerate_loop_and_repetition_gates(real_vocab: set[str]) -> None:
    cfg = h.HarvestGateConfig()
    ok_dec = lambda toks: (True, "ok")

    # 1. Identical token length across 3 systems (even with different pitches)
    sys_a = _make_system(n_measures=3, staves=1, sys_idx=0, vary=False)
    sys_b = [t if t != "C" else "G" for t in sys_a]
    sys_c = [t if t != "C" else "A" for t in sys_a]
    assert len(sys_a) == len(sys_b) == len(sys_c)
    rep_len = h.check_degenerate_repetition([sys_a, sys_b, sys_c])
    assert any("degenerate_identical_sys_lens" in r for r in rep_len)

    # 2. Identical notes/bars ratio across 4 systems with different token lengths & low overlap
    # Each system has 2 notes per bar (e.g., 2 bars = 4 notes, 3 bars = 6 notes, etc.)
    pitches_per_sys = [
        [("C", "4"), ("D", "4"), ("E", "4"), ("F", "4")],
        [("G", "4"), ("A", "4"), ("B", "4"), ("C", "5"), ("D", "5"), ("E", "5")],
        [("F", "5"), ("E", "5"), ("D", "5"), ("C", "5"), ("B", "4"), ("A", "4"), ("G", "4"), ("F", "4")],
        [("A", "3"), ("B", "3"), ("C", "4"), ("D", "4"), ("E", "4"), ("F", "4"), ("G", "4"), ("A", "4"), ("B", "4"), ("C", "5")],
    ]
    ratio_systems: list[list[str]] = []
    for idx, plist in enumerate(pitches_per_sys):
        stoks = ["clef-G-2", "key+0", "time-4-4"]
        for m in range(0, len(plist), 2):
            stoks.extend(
                ["voice-1", "half", plist[m][0], plist[m][1], "half", plist[m + 1][0], plist[m + 1][1], "bar"]
            )
        ratio_systems.append(stoks)
    rep_ratio = h.check_degenerate_repetition(ratio_systems)
    assert any("degenerate_identical_notes_per_bar" in r for r in rep_ratio)
    assert not any("degenerate_identical_sys_lens" in r for r in rep_ratio)

    # 3. High consecutive-system 4-gram Jaccard (> 0.75) with different token lengths
    base_sys = _make_system(n_measures=4, staves=1, sys_idx=0, vary=True)
    near_dup_1 = list(base_sys)
    near_dup_2 = list(base_sys) + ["voice-1", "quarter", "C", "4", "bar"]
    near_dup_3 = list(base_sys) + ["voice-1", "quarter", "D", "4", "quarter", "E", "4", "bar"]
    rep_jacc = h.check_degenerate_repetition([near_dup_1, near_dup_2, near_dup_3])
    assert any("degenerate_consec_4gram_jaccard" in r for r in rep_jacc)

    # End-to-end rejection through evaluate_decoded_page on identical repeated systems
    loop_toks = _make_page_tokens(n_systems=4, measures_per_sys=3, staves=1, vary_systems=False)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=4, n_bars=12),
        h.DecodeResult(loop_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.04),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"]
    assert any("degenerate_identical_sys_lens" in r for r in res["reject_reasons"])
    assert any("degenerate_identical_notes_per_bar" in r for r in res["reject_reasons"])
    assert any("degenerate_consec_4gram_jaccard" in r for r in res["reject_reasons"])


@pytest.mark.parametrize(
    "overrides,expected_ok",
    [
        ({}, True),
        ({"image_path": r"D:\tmp\hw-corpus-20c21c\folk_choral_jazz\polona_001.jpg"}, False),
        ({"title": "Śpiewnik szkolny i domowy"}, False),
        ({"title": "Spiewnik polski"}, False),
        ({"title": "Traditional Folk Songbook"}, False),
        ({"title": "Musikverlag Schott No. 42"}, False),
        ({"title": "Edition Peters 1890"}, False),
        ({"title": "Engraved Vocal Score"}, False),
        ({"title": "Printed Piano Reduction"}, False),
        ({"title": "Autograph Sonata in G minor"}, True),
    ],
)
def test_printed_score_contamination_guard(overrides: dict, expected_ok: bool) -> None:
    cand = _ok_candidate(**overrides)
    ok, reason = h.check_printed_score_contamination(cand)
    assert ok is expected_ok, f"Unexpected printed guard for {overrides}: {(ok, reason)}"

    # Verify flag toggle in check_pre_decode_gates
    cfg_on = h.HarvestGateConfig(exclude_printed_suspects=True)
    cfg_off = h.HarvestGateConfig(exclude_printed_suspects=False)
    reasons_on = h.check_pre_decode_gates(cand, guard=None, cfg=cfg_on)
    reasons_off = h.check_pre_decode_gates(cand, guard=None, cfg=cfg_off)
    if not expected_ok:
        assert any("printed_suspect" in r for r in reasons_on)
        assert not any("printed_suspect" in r for r in reasons_off)


def test_sample_candidates_with_archive_cap() -> None:
    cands: list[h.IndexCandidate] = []
    for i in range(60):
        cands.append(_ok_candidate(image_path=f"D:/tmp/a1/p{i}.jpg", archive="polona_pl"))
    for i in range(40):
        cands.append(_ok_candidate(image_path=f"D:/tmp/a2/p{i}.jpg", archive="rism_hw"))
    for i in range(40):
        cands.append(_ok_candidate(image_path=f"D:/tmp/a3/p{i}.jpg", archive="slub_dresden"))
    for i in range(40):
        cands.append(_ok_candidate(image_path=f"D:/tmp/a4/p{i}.jpg", archive="loc_gov"))

    sampled = h.sample_candidates_with_archive_cap(cands, limit=100, max_archive_frac=0.35)
    assert len(sampled) == 100
    counts: dict[str, int] = {}
    for c in sampled:
        counts[c.archive] = counts.get(c.archive, 0) + 1
    assert max(counts.values()) <= 35
    assert counts["polona_pl"] == 35
    assert counts["rism_hw"] == 35
    assert counts["slub_dresden"] == 30


@pytest.mark.parametrize(
    "overrides,expected_ok",
    [
        # Allowed 50k archives
        ({"archive": "rism_hw"}, True),
        ({"archive": "rism_iiif"}, True),
        ({"archive": "rism-gold-multicanvas"}, True),
        ({"archive": "pdm-openscore-hw"}, True),
        ({"archive": "pdm-openscore-sq-hw"}, True),
        ({"archive": "nifc-polish-hw"}, False),
        (
            {
                "archive": "archives_pd",
                "image_path": r"D:\tmp\hw-corpus-50k\archives_pd\images\slub_dresden\slub_426603486_c0010.jpg",
            },
            True,
        ),
        # SLUB front-matter _c0001/_c0002 excluded by default
        (
            {
                "archive": "archives_pd",
                "image_path": r"D:\tmp\hw-corpus-50k\archives_pd\images\slub_dresden\slub_426603486_c0002.jpg",
            },
            False,
        ),
        (
            {
                "archive": "slub_dresden",
                "image_path": r"D:\tmp\slub_dresden\slub_12345_c0001.jpg",
            },
            False,
        ),
        # Allowed 20c21c archives
        ({"archive": "onb_vienna"}, True),
        ({"archive": "contemporary_21c"}, True),
        (
            {
                "archive": "slub_dresden",
                "image_path": r"D:\tmp\hw-corpus-20c21c\early20c_modernist\images\slub_dresden\rism20c_999_c0005.jpg",
            },
            True,
        ),
        # polona_pl ONLY allowed in early20c_modernist with polona20c_* filename
        (
            {
                "archive": "polona_pl",
                "style_bucket": "early20c_modernist",
                "image_path": r"D:\tmp\hw-corpus-20c21c\early20c_modernist\images\polona_pl\polona20c_12345_c0003.jpg",
            },
            True,
        ),
        # Hard-banned by default
        (
            {
                "archive": "archives_pd",
                "image_path": r"D:\tmp\hw-corpus-50k\archives_pd\images\polona_pl\polona_NzYwOTE1MjQ_c0079.jpg",
            },
            False,
        ),
        (
            {
                "archive": "polona_pl",
                "style_bucket": "stage_salon_pedagogy",
                "image_path": r"D:\tmp\hw-corpus-20c21c\stage_salon_pedagogy\images\polona_pl\polona20c_999_c0004.jpg",
            },
            False,
        ),
        (
            {
                "archive": "archives_pd",
                "image_path": r"D:\tmp\hw-corpus-50k\archives_pd\images\e_manuscripta\em_123_c0005.jpg",
            },
            False,
        ),
        ({"archive": "commons_wikimedia"}, False),
        ({"archive": "wikimedia_commons"}, False),
        ({"archive": "internet_archive"}, False),
    ],
)
def test_default_pure_manuscript_archive_filter(overrides: dict, expected_ok: bool) -> None:
    cand = _ok_candidate(**overrides)
    ok, reason = h.check_noisy_archive(cand)
    assert ok is expected_ok, f"Unexpected archive verdict for {overrides}: {(ok, reason)}"

    # Verify --include-noisy-archives opt-in bypasses archive quarantine in pre-decode gates
    cfg_default = h.HarvestGateConfig(include_noisy_archives=False)
    cfg_optin = h.HarvestGateConfig(include_noisy_archives=True)
    r_def = h.check_pre_decode_gates(cand, guard=None, cfg=cfg_default)
    r_opt = h.check_pre_decode_gates(cand, guard=None, cfg=cfg_optin)
    if not expected_ok:
        assert any(("noisy_archive" in r or "slub_frontmatter_canvas" in r) for r in r_def)
        assert not any(("noisy_archive" in r or "slub_frontmatter_canvas" in r) for r in r_opt)


def test_rism_pdm_hw_requires_five_bars_and_priority_ordering() -> None:
    cfg = h.HarvestGateConfig()
    pdm_4 = _ok_candidate(archive="rism-pdm-hw", n_bars=4)
    pdm_5 = _ok_candidate(archive="rism-pdm-hw", n_bars=5)
    assert any("too_few_visual_bars" in r for r in h.check_pre_decode_gates(pdm_4, guard=None, cfg=cfg))
    assert not any("too_few_visual_bars" in r for r in h.check_pre_decode_gates(pdm_5, guard=None, cfg=cfg))

    cands = [
        _ok_candidate(image_path="D:/tmp/other/a.jpg", archive="unknown_archive"),
        _ok_candidate(image_path="D:/tmp/polona_pl/b.jpg", archive="polona_pl"),
        _ok_candidate(image_path="D:/tmp/rism_hw/c.jpg", archive="rism_hw"),
        _ok_candidate(image_path="D:/tmp/e_manuscripta/d.jpg", archive="e_manuscripta"),
    ]
    filtered = h.filter_and_prioritize_candidates(cands, include_noisy_archives=False)
    assert [c.archive for c in filtered] == ["rism_hw", "unknown_archive"]


def test_visual_pre_decode_gates_synthetic_cases() -> None:
    import numpy as np
    from PIL import Image

    cfg = h.HarvestGateConfig()

    # 1. Tiny low-res + .gif title
    tiny = Image.new("RGB", (633, 322), color=(255, 255, 255))
    reasons, _ = h.check_visual_pre_decode_gates(
        tiny, image_path="Mahler-2-1.jpg", title="Mahler-2-1.GIF", cfg=cfg
    )
    assert any("digital_typeset:gif" in r for r in reasons)
    assert any("low_res" in r for r in reasons)
    assert any("digital_typeset_pure_white" in r for r in reasons)

    # 2. High-saturation colorful marbled endpaper / cover
    rng = np.random.default_rng(7)
    vivid = np.zeros((600, 600, 3), dtype=np.uint8)
    vivid[..., 0] = rng.integers(140, 230, size=(600, 600))
    vivid[..., 1] = rng.integers(20, 80, size=(600, 600))
    vivid[..., 2] = rng.integers(20, 80, size=(600, 600))
    reasons_sat, _ = h.check_visual_pre_decode_gates(
        Image.fromarray(vivid), image_path="slub_123_c0002.jpg", cfg=cfg
    )
    assert any("paper_high_saturation" in r for r in reasons_sat)
    assert any("paper_high_colorfulness" in r for r in reasons_sat)

    # 3. Dark leather cover (median luminance < 80)
    dark = Image.new("RGB", (600, 600), color=(45, 40, 35))
    reasons_dark, _ = h.check_visual_pre_decode_gates(dark, image_path="p_c0005.jpg", cfg=cfg)
    assert any("paper_too_dark" in r for r in reasons_dark)

    # 4. Realistic parchment manuscript page passes visual gates
    parch = np.clip(
        rng.normal(loc=[210, 198, 175], scale=[6, 6, 6], size=(700, 600, 3)), 0, 255
    ).astype(np.uint8)
    reasons_ok, _ = h.check_visual_pre_decode_gates(
        Image.fromarray(parch), image_path="rism_12345_c0008.jpg", cfg=cfg
    )
    assert reasons_ok == [], f"Expected clean parchment to pass, got {reasons_ok}"


def test_compute_music_stats_counts_leading_clefs_without_staff_seps(real_vocab: set[str]) -> None:
    # Pilot v2 Row 1 failure mode: 4 opening clefs with 0 <staff> tokens across 2 systems -> 8 staves
    four_clef_sys_0 = [
        "clef-G-2", "key+0", "time-4-4",
        "clef-G-2", "key+0", "time-4-4",
        "clef-F-4", "key+0", "time-4-4",
        "clef-F-4", "key+0", "time-4-4",
        "voice-1", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
        "voice-1", "quarter", "G", "4", "quarter", "A", "4", "quarter", "B", "4", "quarter", "C", "5", "bar",
    ]
    four_clef_sys_1 = list(four_clef_sys_0)
    stats = h.compute_music_stats([four_clef_sys_0, four_clef_sys_1])
    assert stats["staves_per_sys_list"] == [4, 4]
    assert stats["pred_total_staves"] == 8

    # Must reject against vis_staves=3
    ok_vis, reason = h.check_visual_staves_consistency(
        n_systems=stats["n_systems"],
        mean_staves_per_sys=stats["mean_staves_per_sys"],
        n_staves=3,
        pred_total_staves=stats["pred_total_staves"],
    )
    assert not ok_vis and "pred_total=8" in reason

    # Mid-measure clef change must NOT inflate staff count
    mid_clef_sys = [
        "clef-G-2", "key+0", "time-4-4",
        "voice-1", "quarter", "C", "4", "clef-F-4", "quarter", "C", "3", "bar",
    ]
    stats_mid = h.compute_music_stats([mid_clef_sys])
    assert stats_mid["pred_total_staves"] == 1


def test_intra_system_consecutive_bar_repetition_and_dhash_dedup(tmp_path: Path) -> None:
    # 1. >= 3 identical consecutive non-rest bars inside a single system (even with n_systems=2)
    rep_bar = ["voice-1", "16th", "G", "3", "16th", "E", "3", "quarter", "C", "4", "half", "D", "4"]
    other_bar = ["voice-1", "half", "A", "4", "half", "B", "4"]
    sys_loop = (
        ["clef-F-4", "key-3", "time-4-4"]
        + other_bar + ["bar"]
        + rep_bar + ["bar"]
        + rep_bar + ["bar"]
        + rep_bar + ["bar-double"]
    )
    sys_ok = _make_system(n_measures=4, staves=1, sys_idx=1, vary=True)
    reasons_ident = h.check_degenerate_repetition([sys_loop, sys_ok])
    assert any("degenerate_intra_sys_identical_bars" in r for r in reasons_ident)

    # 2. >= 4 consecutive bars with pairwise multiset Jaccard >= 0.85 (slightly mutated each bar)
    b0 = ["voice-1", "16th", "G", "3", "16th", "E", "3", "16th", "G", "3", "16th", "E", "3", "quarter", "C", "4", "quarter", "D", "4"]
    b1 = ["voice-1", "16th", "G", "3", "16th", "E", "3", "16th", "G", "3", "16th", "E", "3", "quarter", "C", "4", "quarter", "E", "4"]
    b2 = ["voice-1", "16th", "G", "3", "16th", "E", "3", "16th", "G", "3", "16th", "E", "3", "quarter", "C", "4", "quarter", "F", "4"]
    b3 = ["voice-1", "16th", "G", "3", "16th", "E", "3", "16th", "G", "3", "16th", "E", "3", "quarter", "C", "4", "quarter", "G", "4"]
    sys_sim = ["clef-F-4", "key+0", "time-4-4"] + b0 + ["bar"] + b1 + ["bar"] + b2 + ["bar"] + b3 + ["bar"]
    reasons_sim = h.check_degenerate_repetition([sys_sim])
    assert any("degenerate_intra_sys_similar_bars" in r for r in reasons_sim)

    # 3. Consecutive rest-only bars should NOT trigger intra-system pitched repetition
    sys_rests = [
        "clef-G-2", "key+0", "time-4-4",
        "voice-1", "bar-rest", "bar",
        "voice-1", "bar-rest", "bar",
        "voice-1", "bar-rest", "bar",
        "voice-1", "quarter", "C", "4", "quarter", "D", "4", "bar",
    ]
    assert h.check_degenerate_repetition([sys_rests]) == []

    # 4. Intra-manifest dHash dedup (Hamming <= 10 and Pilot v2 Rows 2 & 3 exact hashes: dist == 11)
    dh_row2 = "e8c0b8b0aae8baf8"
    dh_row3 = "e0ecbeb8aaa8e8f8"
    assert h.dhash_hamming_distance(dh_row2, dh_row3) == 11
    is_dup, dist = h.is_near_duplicate_dhash(dh_row3, [dh_row2], max_hamming_dist=12)
    assert is_dup and dist == 11
    # Exact <= 10 boundary check
    dh_near10 = f"{int(dh_row2, 16) ^ 0x3FF:016x}"
    assert h.dhash_hamming_distance(dh_row2, dh_near10) == 10
    is_dup10, dist10 = h.is_near_duplicate_dhash(dh_near10, [dh_row2], max_hamming_dist=10)
    assert is_dup10 and dist10 == 10

    is_dup_far, _ = h.is_near_duplicate_dhash("145a7a7052d4a43b", [dh_row2], max_hamming_dist=10)
    assert not is_dup_far

    # 5. Resume loads existing accepted dhashes from manifest
    manifest = tmp_path / "manifest_real_hw_pseudo.jsonl"
    manifest.write_text(json.dumps({"image": "a.jpg", "dhash": dh_row2}) + "\n", encoding="utf-8")
    loaded = h._load_accepted_dhashes(manifest)
    assert loaded == [dh_row2]

    # 6. CLI flag --include-noisy-archives defaults to False
    parser = h.build_arg_parser()
    assert parser.parse_args(["--ckpt", "x.pt", "--index", "idx.jsonl"]).include_noisy_archives is False
    assert (
        parser.parse_args(["--ckpt", "x.pt", "--index", "idx.jsonl", "--include-noisy-archives"]).include_noisy_archives
        is True
    )


def test_phantom_staff_gate(real_vocab: set[str]) -> None:
    cfg = h.HarvestGateConfig()
    ok_dec = lambda toks: (True, "ok")

    # 1. Header declares K=2 staves, body bars emit 0 <staff> seps and only voice-1 -> REJECT
    phantom_sys_0 = [
        "clef-G-2", "key+0", "time-4-4",
        "clef-G-2", "key+0", "time-4-4",
        "voice-1", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
        "voice-1", "quarter", "G", "4", "quarter", "A", "4", "quarter", "B", "4", "quarter", "C", "5", "bar",
        "voice-1", "half", "D", "5", "quarter", "E", "5", "quarter", "F", "5", "bar",
    ]
    phantom_sys_1 = [
        "clef-G-2", "key+0", "time-4-4",
        "clef-G-2", "key+0", "time-4-4",
        "voice-1", "quarter", "E", "4", "quarter", "F", "4", "quarter", "G", "4", "quarter", "A", "4", "bar",
        "voice-1", "quarter", "B", "4", "quarter", "C", "5", "quarter", "D", "5", "quarter", "E", "5", "bar",
        "voice-1", "half", "F", "5", "quarter", "G", "5", "quarter", "A", "5", "bar",
    ]
    reasons = h.check_phantom_staves([phantom_sys_0, phantom_sys_1])
    assert any("phantom_staves_single_voice" in r for r in reasons)

    # End-to-end rejection through evaluate_decoded_page
    raw_phantom = phantom_sys_0 + ["<sys>"] + phantom_sys_1
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=4, n_bars=8),
        h.DecodeResult(raw_phantom, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.05),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"]
    assert any("phantom_staves" in r for r in res["reject_reasons"])

    # 2. Mixed 2-system page: 1 populated K=2 system + 1 phantom K=2 system -> median 1.5 < 2.0 -> REJECT
    good_2staff = _make_system(n_measures=3, staves=2, sys_idx=0, vary=True)
    reasons_mix = h.check_phantom_staves([good_2staff, phantom_sys_1])
    assert any("phantom_staves_underpopulated" in r for r in reasons_mix)

    # 3. Valid K=3 multi-voice encoding (0 <staff> seps, voice-1..voice-3 in every bar) -> PASS
    mv_sys = [
        "clef-G-2", "key+0", "time-4-4",
        "clef-G-2", "key+0", "time-4-4",
        "clef-F-4", "key+0", "time-4-4",
        "voice-1", "half", "C", "5", "half", "D", "5",
        "voice-2", "half", "E", "4", "half", "F", "4",
        "voice-3", "whole", "C", "3", "bar",
        "voice-1", "half", "E", "5", "half", "F", "5",
        "voice-2", "half", "G", "4", "half", "A", "4",
        "voice-3", "whole", "G", "2", "bar",
    ]
    assert h.check_phantom_staves([mv_sys, mv_sys]) == []

    # 4. Valid K=2 <staff>-separated encoding -> PASS
    assert h.check_phantom_staves([good_2staff, _make_system(n_measures=3, staves=2, sys_idx=1, vary=True)]) == []


def test_repeated_pitch_runs_tail_2bar_and_near_max_len_gates(real_vocab: set[str]) -> None:
    cfg = h.HarvestGateConfig()
    ok_dec = lambda toks: (True, "ok")

    # 1. Repeated-pitch run loop (Row 2 pattern: A4x4 C5x4 E5x4 G5x4 in >= 40% of bars)
    def _run4_bar(p1: str, p2: str) -> list[str]:
        return (
            ["voice-1"]
            + ["16th", p1, "4"] * 4
            + ["16th", p2, "5"] * 4
            + ["bar"]
        )

    run_sys = (
        ["clef-G-2", "key+0", "time-4-4"]
        + _run4_bar("A", "C")
        + _run4_bar("B", "D")
        + _run4_bar("G", "E")
    )
    rep_runs = h.check_degenerate_repetition([run_sys])
    assert any("degenerate_repeated_pitch_runs" in r for r in rep_runs)

    # 2. Multi-voice orchestral bar where ONLY bass voice repeats 4 eighths (< 50% of bar notes) -> PASS
    orch_sys = [
        "clef-G-2", "key+0", "time-4-4",
        "clef-F-4", "key+0", "time-4-4",
        "voice-1", "eighth", "C", "5", "eighth", "D", "5", "eighth", "E", "5", "eighth", "F", "5",
        "eighth", "G", "5", "eighth", "A", "5", "eighth", "B", "5", "eighth", "C", "6",
        "voice-2", "eighth", "C", "3", "eighth", "C", "3", "eighth", "C", "3", "eighth", "C", "3", "half", "G", "2", "bar",
        "voice-1", "eighth", "B", "5", "eighth", "A", "5", "eighth", "G", "5", "eighth", "F", "5",
        "eighth", "E", "5", "eighth", "D", "5", "eighth", "C", "5", "eighth", "B", "4",
        "voice-2", "eighth", "G", "2", "eighth", "G", "2", "eighth", "G", "2", "eighth", "G", "2", "half", "C", "3", "bar",
    ]
    assert h.check_degenerate_repetition([orch_sys]) == []

    # 3. Exact tail 2-bar block duplication: (b[-4], b[-3]) == (b[-2], b[-1])
    b_a = ["voice-1", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4"]
    b_b = ["voice-1", "eighth", "G", "4", "eighth", "A", "4", "quarter", "B", "4", "half", "C", "5"]
    b_0 = ["voice-1", "half", "D", "4", "half", "A", "4"]
    tail_exact = (
        ["clef-G-2", "key+0", "time-4-4"]
        + b_0 + ["bar"]
        + b_a + ["bar"]
        + b_b + ["bar"]
        + b_a + ["bar"]
        + b_b + ["bar"]
    )
    rep_tail = h.check_degenerate_repetition([tail_exact])
    assert any("degenerate_tail_2bar_loop" in r for r in rep_tail)

    # 4. Transposed tail 2-bar block duplication (matching Pilot v3 Row 1 s01 pattern)
    t_a1 = [
        "voice-1", "quarter", "B", "4", "rest", "quarter", "half", "G", "5",
        "voice-2", "rest", "half", "eighth", "A", "3", "eighth", "G", "3", "eighth", "F", "3", "eighth", "E", "3",
        "voice-3", "quarter", "D", "3", "quarter", "D", "3", "quarter", "D", "3", "quarter", "D", "3",
    ]
    t_b1 = [
        "voice-1", "quarter", "F", "5", "eighth", "E", "5", "eighth", "F", "5", "eighth", "G", "5", "eighth", "F", "5",
        "voice-2", "bar-rest",
        "voice-3", "quarter", "D", "3", "quarter", "D", "3", "quarter", "D", "3", "quarter", "D", "3",
    ]
    t_a2 = [
        "voice-1", "quarter", "C", "5", "rest", "quarter", "half", "G", "5",
        "voice-2", "rest", "half", "eighth", "A", "3", "eighth", "G", "3", "eighth", "F", "3", "eighth", "E", "3",
        "voice-3", "quarter", "A", "3", "quarter", "A", "3", "quarter", "A", "3", "quarter", "A", "3",
    ]
    t_b2 = [
        "voice-1", "quarter", "F", "5", "eighth", "E", "5", "eighth", "F", "5", "eighth", "G", "5", "eighth", "F", "5",
        "voice-2", "bar-rest",
        "voice-3", "quarter", "A", "3", "quarter", "A", "3", "quarter", "A", "3", "quarter", "A", "3",
    ]
    tail_transp = (
        ["clef-G-2", "key+0", "time-4-4", "clef-G-2", "key+0", "time-4-4", "clef-F-4", "key+0", "time-4-4"]
        + t_a1 + ["bar"]
        + t_b1 + ["bar"]
        + t_a2 + ["bar"]
        + t_b2 + ["bar"]
    )
    rep_transp = h.check_degenerate_repetition([tail_transp])
    assert any("degenerate_tail_2bar_loop" in r for r in rep_transp)

    # 5. Near-max_len truncation guard (hit_eos=True but n_generated_tokens >= max_len - 2)
    good_toks = _make_page_tokens(n_systems=3, measures_per_sys=3, staves=1)
    res_trunc = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3, n_bars=12),
        h.DecodeResult(
            raw_tokens=good_toks,
            hit_eos=True,
            mtp_acc=0.96,
            mean_token_logprob=-0.05,
            n_generated_tokens=3582,
            max_len=3584,
        ),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res_trunc["accepted"]
    assert any("near_max_len_truncated" in r for r in res_trunc["reject_reasons"])

    res_ok = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3, n_bars=12),
        h.DecodeResult(
            raw_tokens=good_toks,
            hit_eos=True,
            mtp_acc=0.96,
            mean_token_logprob=-0.05,
            n_generated_tokens=len(good_toks) + 1,
            max_len=3584,
        ),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert res_ok["accepted"], f"Expected clean decode below max_len to pass: {res_ok['reject_reasons']}"


def test_resume_skips_decided_statuses_but_retries_error_rows(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest_real_hw_pseudo.jsonl"
    ledger = tmp_path / "processed_ledger.jsonl"
    manifest.write_text(
        json.dumps({"image": "D:/tmp/rism/acc_manifest.jpg"}) + "\n", encoding="utf-8"
    )
    ledger.write_text(
        "\n".join(
            [
                json.dumps({"image": r"D:\tmp\rism\acc.jpg", "status": "accepted"}),
                json.dumps({"image": r"D:\tmp\rism\rej.jpg", "status": "rejected"}),
                json.dumps({"image": r"D:\tmp\rism\pre.jpg", "status": "pre_rejected"}),
                json.dumps({"image": r"D:\tmp\rism\oom_only.jpg", "status": "error"}),
                json.dumps({"image": r"D:\tmp\rism\oom_then_rej.jpg", "status": "error"}),
                json.dumps({"image": r"D:\tmp\rism\oom_then_rej.jpg", "status": "rejected"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    seen = h._load_seen_keys(manifest, ledger)
    assert h._norm_path_key(r"D:\tmp\rism\acc_manifest.jpg") in seen
    assert h._norm_path_key(r"D:\tmp\rism\acc.jpg") in seen
    assert h._norm_path_key(r"D:\tmp\rism\rej.jpg") in seen
    assert h._norm_path_key(r"D:\tmp\rism\pre.jpg") in seen
    assert h._norm_path_key(r"D:\tmp\rism\oom_then_rej.jpg") in seen
    # Transient error-only row must NOT be skipped on --resume
    assert h._norm_path_key(r"D:\tmp\rism\oom_only.jpg") not in seen


def test_cuda_oom_detection_and_decode_retry_and_inference_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from PIL import Image
    import torch

    class AcceleratorError(RuntimeError):
        pass

    assert h._is_cuda_oom_error(AcceleratorError("CUDA error: out of memory")) is True
    assert h._is_cuda_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 128 MiB")) is True
    assert h._is_cuda_oom_error(RuntimeError("shape mismatch")) is False
    assert h._is_cuda_oom_error(ValueError("bad image")) is False

    pad_id, bos_id, eos_id, _, _, _ = h.ev._vocab_spec(256)
    cfg = SimpleNamespace(vocab_size=256)
    pil_im = Image.new("RGB", (64, 64), color=(240, 235, 220))

    # 1. First attempt raises WDDM AcceleratorError OOM -> gc+empty_cache -> retry succeeds under inference_mode
    calls = {"n": 0, "inf_mode": []}
    cleanup_calls: list[bool] = []

    def _fake_generate_mtp_spec(model, img_t, **kwargs):
        calls["n"] += 1
        calls["inf_mode"].append(torch.is_inference_mode_enabled())
        if calls["n"] == 1:
            raise AcceleratorError("CUDA error: out of memory")
        seq = torch.tensor([[bos_id, 10, 11, eos_id]], dtype=torch.long)
        return seq, {"acceptance_rate": 0.96}

    def _fake_mean_lp(model, img_t, seq, pad_id):
        assert torch.is_inference_mode_enabled()
        return -0.04

    monkeypatch.setattr(h.ev, "generate_mtp_spec", _fake_generate_mtp_spec)
    monkeypatch.setattr(h.ev, "compute_sequence_mean_logprob", _fake_mean_lp)
    monkeypatch.setattr(
        h,
        "_cleanup_cuda_memory",
        lambda device, *, run_gc=False: cleanup_calls.append(bool(run_gc)),
    )

    res = h.decode_page_model(
        model=object(),
        cfg=cfg,
        pil_im=pil_im,
        device=torch.device("cpu"),
        max_dim=64,
        max_len=32,
        use_grammar=True,
        use_mtp_spec=True,
        use_bf16=False,
        min_mtp_acc_for_logprob=0.90,
        oom_retries=1,
    )
    assert calls["n"] == 2
    assert calls["inf_mode"] == [True, True]
    assert cleanup_calls == [True, False]
    assert res.hit_eos is True
    assert res.mtp_acc == pytest.approx(0.96)
    assert res.mean_token_logprob == pytest.approx(-0.04)

    # 2. Persistent OOM across both attempts cleans up with run_gc=True and re-raises
    cleanup_calls.clear()

    def _always_oom(model, img_t, **kwargs):
        raise AcceleratorError("CUDA error: out of memory")

    monkeypatch.setattr(h.ev, "generate_mtp_spec", _always_oom)
    with pytest.raises(AcceleratorError, match="out of memory"):
        h.decode_page_model(
            model=object(),
            cfg=cfg,
            pil_im=pil_im,
            device=torch.device("cpu"),
            max_dim=64,
            max_len=32,
            use_grammar=True,
            use_mtp_spec=True,
            use_bf16=False,
            oom_retries=1,
        )
    assert cleanup_calls == [True, True]


def test_cross_system_bar_copy_and_duplicate_voice_gates() -> None:
    # 1. Cross-system verbatim/near-verbatim bar copy (>= 50% symmetric share across consecutive systems)
    b1 = ["voice-1", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4"]
    b2 = ["voice-1", "eighth", "G", "4", "eighth", "A", "4", "quarter", "B", "4", "half", "C", "5"]
    b3 = ["voice-1", "half", "D", "5", "quarter", "E", "5", "quarter", "F", "5"]
    b4 = ["voice-1", "quarter", "G", "5", "quarter", "F", "5", "quarter", "E", "5", "quarter", "D", "5"]
    b5 = ["voice-1", "half", "A", "4", "half", "B", "4"]
    b6 = ["voice-1", "quarter", "F", "4", "quarter", "G", "4", "half", "A", "4"]

    sys_0 = ["clef-G-2", "key+0", "time-4-4"] + b1 + ["bar"] + b2 + ["bar"] + b3 + ["bar"] + b4 + ["bar"]
    # Phantom copy of 3/4 bars from sys_0 -> shared = (3+3)/(4+4) = 0.75 >= 0.50 -> REJECT
    sys_1_copy = ["clef-G-2", "key+0", "time-4-4"] + b1 + ["bar"] + b2 + ["bar"] + b3 + ["bar"] + b5 + ["bar"]
    rep_cs = h.check_degenerate_repetition([sys_0, sys_1_copy])
    assert any("degenerate_cross_sys_bar_copy" in r for r in rep_cs)

    # Only 2/5 + 2/4 = 4/9 = 0.444 < 0.50 shared (legitimate recurring accompaniment motif) -> PASS
    sys_0_legit = ["clef-G-2", "key+0", "time-4-4"] + b1 + ["bar"] + b2 + ["bar"] + b3 + ["bar"] + b4 + ["bar"] + b5 + ["bar"]
    sys_1_legit = ["clef-G-2", "key+0", "time-4-4"] + b1 + ["bar"] + b2 + ["bar"] + b6 + ["bar"] + ["voice-1", "whole", "E", "4", "bar"]
    rep_legit = h.check_degenerate_repetition([sys_0_legit, sys_1_legit])
    assert not any("degenerate_cross_sys_bar_copy" in r for r in rep_legit)

    # 2. Duplicate-voice gate: voice-4 and voice-5 identical in 4/4 (100% >= 70%) non-rest bars -> REJECT
    dup_bars: list[str] = ["clef-G-2", "key+0", "time-4-4", "clef-F-4", "key+0", "time-4-4"]
    for p1, p2 in [("C", "D"), ("E", "F"), ("G", "A"), ("B", "C")]:
        bass = ["half", p1, "3", "half", p2, "3"]
        dup_bars.extend(
            ["voice-1", "quarter", p1, "5", "quarter", p2, "5", "half", "G", "5"]
            + ["voice-4"] + bass
            + ["voice-5"] + bass
            + ["bar"]
        )
    rep_dup = h.check_degenerate_repetition([dup_bars])
    assert any("degenerate_duplicate_voice(voice-4=voice-5" in r for r in rep_dup)

    # Distinct voices (0% identical) -> PASS
    distinct_bars: list[str] = ["clef-G-2", "key+0", "time-4-4", "clef-F-4", "key+0", "time-4-4"]
    for p1, p2 in [("C", "D"), ("E", "F"), ("G", "A"), ("B", "C")]:
        distinct_bars.extend(
            ["voice-1", "quarter", p1, "5", "quarter", p2, "5", "half", "G", "5"]
            + ["voice-4", "half", p1, "3", "half", p2, "3"]
            + ["voice-5", "whole", p1, "2"]
            + ["bar"]
        )
    assert not any("degenerate_duplicate_voice" in r for r in h.check_degenerate_repetition([distinct_bars]))


def test_fp16_arg_and_mutual_exclusion(tmp_path: Path) -> None:
    parser = h.build_arg_parser()
    args = parser.parse_args(["--ckpt", "dummy.pt", "--index", "idx.jsonl", "--fp16"])
    assert args.fp16 is True

    args_default = parser.parse_args(["--ckpt", "dummy.pt", "--index", "idx.jsonl"])
    assert args_default.fp16 is False
    assert args_default.bf16 is True

    im = h.Image.new("RGB", (64, 64), (240, 235, 220))
    with pytest.raises(ValueError, match="Cannot enable both use_bf16 and use_fp16"):
        h.decode_page_model(
            model=None,
            cfg=type("Cfg", (), {"vocab_size": 100})(),
            pil_im=im,
            device=h.torch.device("cpu"),
            max_dim=64,
            max_len=16,
            use_grammar=False,
            use_mtp_spec=False,
            use_bf16=True,
            use_fp16=True,
        )


def test_resolve_harvest_vocab_auto_detects_bekern_full() -> None:
    vocab_746, is_full_746 = h.resolve_harvest_vocab(h.DEFAULT_VOCAB_PATH, vocab_size=746)
    assert is_full_746 is True
    assert "<schema:full>" in vocab_746
    assert "<dir>" in vocab_746
    assert "</text_span>" in vocab_746
    assert len(vocab_746) == 746

    # Free-text payload inside Layer-3 span is allowed; bogus token outside span is OOV
    oov_clean = h.find_oov_tokens(
        [["<schema:full>", "clef-G-2", "<dir>", "Allegro", "</text_span>", "bar"]],
        vocab_746,
        is_bekern_full=True,
    )
    assert oov_clean == []
    oov_bad = h.find_oov_tokens(
        [["<schema:full>", "clef-G-2", "<dir>", "Allegro", "</text_span>", "BOGUS_TOK"]],
        vocab_746,
        is_bekern_full=True,
    )
    assert oov_bad == ["BOGUS_TOK"]

    vocab_747, is_full_747 = h.resolve_harvest_vocab(h.DEFAULT_VOCAB_PATH, vocab_size=747)
    assert is_full_747 is True
    assert len(vocab_747) == 747

    vocab_v2a, is_full_v2a = h.resolve_harvest_vocab(h.DEFAULT_VOCAB_PATH, vocab_size=558)
    assert is_full_v2a is False
    assert "<schema:full>" not in vocab_v2a


def test_build_manifest_row_bekern_full_metadata() -> None:
    cand = h.IndexCandidate(
        image_path="D:/tmp/example.jpg",
        archive="rism:onb_vienna",
        license="PDM 1.0",
        width=1200,
        height=1600,
        n_staves=4,
        n_bars=8,
    )
    eval_res = {
        "stats": {
            "n_systems": 2,
            "n_measures": 8,
            "n_notes": 40,
            "rest_bar_frac": 0.0,
            "n_tokens": 220,
        },
        "mtp_acc": 0.96,
        "mean_token_logprob": -0.05,
    }
    row_full = h.build_manifest_row(
        cand=cand,
        eval_res=eval_res,
        bekern_paths=["bekerns/ex_s00.txt", "bekerns/ex_s01.txt"],
        ckpt="checkpoints/exp_l2_grpo_iter19_full/step_000400.pt",
        ckpt_step=400,
        max_dim=1536,
        bekern_version="full",
        layer_mask=15,
    )
    assert row_full["bekern_version"] == "full"
    assert row_full["layer_mask"] == 15

    row_v2a = h.build_manifest_row(
        cand=cand,
        eval_res=eval_res,
        bekern_paths=["bekerns/ex_s00.txt"],
        ckpt="checkpoints/exp_l1/step_000400.pt",
        ckpt_step=400,
        max_dim=1536,
    )
    assert row_v2a["bekern_version"] == "v2a"
    assert row_v2a["layer_mask"] == 14


def test_split_systems_strips_prev_state_and_counts_trailing_partial_bar() -> None:
    """Item #10 + #3: split_systems drops <prev_state>, compute_music_stats counts trailing <partial_bar>."""
    raw = [
        "<prev_state>", "clef-G-2", "key-0", "time-4-4", "</prev_state>",
        "<schema:full>", "clef-G-2", "key-0",
        "voice-1", "quarter", "C", "4", "quarter", "D", "4", "bar",
        "voice-1", "half", "E", "4", "<partial_bar>",
    ]
    systems = h.split_systems(raw)
    assert len(systems) == 1
    assert "<prev_state>" not in systems[0]
    assert "</prev_state>" not in systems[0]
    stats = h.compute_music_stats(systems)
    assert stats["n_measures"] == 2
    assert stats["n_notes"] == 3




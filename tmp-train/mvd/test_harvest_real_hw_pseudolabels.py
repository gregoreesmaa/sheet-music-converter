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


def _make_system(n_measures: int = 3, staves: int = 1, rest_bars: int = 0) -> list[str]:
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
                toks.extend(
                    [
                        "voice-1",
                        "quarter",
                        "C",
                        base_oct,
                        "quarter",
                        "D",
                        base_oct,
                        "quarter",
                        "E",
                        base_oct,
                        "quarter",
                        "F",
                        base_oct,
                    ]
                )
        toks.append("bar")
    return toks


def _make_page_tokens(
    n_systems: int = 3,
    measures_per_sys: int = 3,
    staves: int = 1,
    rest_bars_per_sys: int = 0,
) -> list[str]:
    toks: list[str] = []
    for i in range(n_systems):
        if i > 0:
            toks.append("<sys>")
        toks.extend(
            _make_system(
                n_measures=measures_per_sys,
                staves=staves,
                rest_bars=rest_bars_per_sys,
            )
        )
    return toks


def _ok_candidate(**overrides) -> h.IndexCandidate:
    base = dict(
        image_path=r"D:\tmp\unlabeled-10k-real\rism_hw\images\rism-ch_1001257463.jpg",
        archive="rism_hw",
        license="PDM 1.0",
        n_staves=3,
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
    assert cands[0].width == 1800
    assert cands[0].license == "PDM 1.0"
    assert cands[1].archive == "polona_pl"
    assert cands[1].license == "CC-BY-4.0"
    assert cands[1].n_staves is None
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
    cand = _ok_candidate(n_staves=3)
    dec = h.DecodeResult(
        raw_tokens=raw_toks,
        hit_eos=True,
        mtp_acc=0.96,
        mean_token_logprob=-0.12,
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
    assert res["stats"]["n_measures"] == 9
    assert res["stats"]["n_notes"] == 36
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
    assert row["mean_token_logprob"] == -0.12


def test_post_decode_gates_reject_each_failure_mode(real_vocab: set[str]) -> None:
    good_toks = _make_page_tokens(n_systems=3, measures_per_sys=3, staves=1)
    cfg = h.HarvestGateConfig()
    ok_dec = lambda toks: (True, "ok")

    # 1. Truncated (hit_eos=False)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3),
        h.DecodeResult(good_toks, hit_eos=False, mtp_acc=0.97, mean_token_logprob=-0.10),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and "no_eos_truncated" in res["reject_reasons"]

    # 2. Low MTP acceptance
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3),
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.91, mean_token_logprob=-0.10),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("low_mtp_acc" in r for r in res["reject_reasons"])

    # 3. Low mean token logprob
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3),
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.31),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("low_mean_logprob" in r for r in res["reject_reasons"])

    # 4. OOV token
    oov_toks = list(good_toks) + ["hallucinated-oov-token"]
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3),
        h.DecodeResult(oov_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.10),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("oov_tokens" in r for r in res["reject_reasons"])

    # 5. Too few systems (< 2)
    one_sys = _make_page_tokens(n_systems=1, measures_per_sys=8, staves=1)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=1),
        h.DecodeResult(one_sys, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.10),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("too_few_systems" in r for r in res["reject_reasons"])

    # 6. Too few measures (< 4) and too few notes (< 25)
    tiny_toks = _make_page_tokens(n_systems=2, measures_per_sys=1, staves=1)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=2),
        h.DecodeResult(tiny_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.10),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"]
    assert any("too_few_measures" in r for r in res["reject_reasons"])
    assert any("too_few_notes" in r for r in res["reject_reasons"])

    # 7. High rest-bar fraction (> 0.35): 2 of 4 measures per sys are rest-only -> 0.50
    resty_toks = _make_page_tokens(
        n_systems=4, measures_per_sys=4, staves=1, rest_bars_per_sys=2
    )
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=4),
        h.DecodeResult(resty_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.10),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("high_rest_bar_frac" in r for r in res["reject_reasons"])

    # 8. Visual n_staves mismatch (3 single-staff systems predicted on 10-staff page)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=10),
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.10),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert not res["accepted"] and any("sys_staves_mismatch" in r for r in res["reject_reasons"])

    # 9. Multi-staff piano page: n_staves=6, 2 staves/sys -> est_systems=3 -> PASS
    piano_toks = _make_page_tokens(n_systems=3, measures_per_sys=3, staves=2)
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=6),
        h.DecodeResult(piano_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.10),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert res["accepted"], f"Piano multi-staff should pass: {res['reject_reasons']}"

    # 10. Missing visual n_staves (20c21c index) -> PASS
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=None),
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.10),
        real_vocab,
        cfg,
        ok_dec,
    )
    assert res["accepted"]

    # 11. Strict bekern-decode failure
    res = h.evaluate_decoded_page(
        _ok_candidate(n_staves=3),
        h.DecodeResult(good_toks, hit_eos=True, mtp_acc=0.96, mean_token_logprob=-0.10),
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

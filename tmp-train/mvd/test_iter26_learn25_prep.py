"""CPU unit tests for Iter 26 / Learn25 SFT & RLVR prep knobs."""
from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tmp-train" / "mvd"))

import train_grpo_rlvr as rlvr
import train_uni_v2 as tuv2


def test_v11_iter26_stratified_weights_sum_and_buckets() -> None:
    w = tuv2.STRATIFIED_FULLPAGE_WEIGHTS_V11_ITER26
    assert math.isclose(sum(w.values()), 1.0, abs_tol=1e-9)
    assert set(w.keys()) == set(tuv2.STRATIFIED_FULLPAGE_WEIGHTS_V10_ITER24.keys())
    assert w["real_hw_archival"] == 0.065
    assert w["real_hw_pseudo"] == 0.095
    assert w["orchestral_8plus"] == 0.050
    assert w["neg_control"] == 0.070


def test_v11_iter26_sampler_instantiates_cleanly(tmp_path: Path) -> None:
    bk = tmp_path / "s00.txt"
    bk.write_text("<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 bar", encoding="utf-8")
    img_hw = tmp_path / "real_hw_01_photo.jpg"
    img_ps = tmp_path / "real_hw_pseudo_01_photo.jpg"
    img_sh = tmp_path / "hw_sim_01_photo.jpg"
    img_pr = tmp_path / "printed_01.jpg"
    img_nc = tmp_path / "neg_control_01.jpg"
    for p in (img_hw, img_ps, img_sh, img_pr, img_nc):
        p.write_bytes(b"\xff\xd8\xff\xd9")

    pairs = [
        (img_hw, [bk], "real_hw_gold"),
        (img_ps, [bk], "real_hw_pseudo"),
        (img_sh, [bk], "hw_sim"),
        (img_pr, [bk], "printed"),
        (img_nc, [], "neg_control"),
    ]
    sampler = tuv2.ArchivalStratifiedFullPageSampler(pairs, preset="v11_iter26", max_image_repeats=7)
    assert sampler.preset == "v11_iter26"
    b_counts = sampler.bucket_counts()
    assert sum(b_counts.values()) == len(pairs)
    assert math.isclose(sum(sampler.active_weights.values()), 1.0, abs_tol=1e-6)


def test_expr_preserve_penalty_nc_bypass_and_no_hallucination_bonus() -> None:
    ref_expr = ["<schema:full>", "<dir>", "<text_span>", "dyn-f", "pedal-start", "quarter", "C", "4", "bar"]
    # NC strictly returns 0.0 even when hyp drops everything
    assert rlvr.compute_expr_preservation_penalty([], ref_expr, is_neg_control=True) == 0.0
    assert rlvr.compute_expr_preservation_penalty(["dyn-f"], ref_expr, is_neg_control=True) == 0.0
    # Plain ref with 0 expressive tokens returns 0.0 (never rewards hallucinating expressive tokens)
    ref_plain = ["<schema:full>", "clef-G-2", "quarter", "C", "4", "bar"]
    assert rlvr.compute_expr_preservation_penalty(["quarter", "C", "4"], ref_plain) == 0.0
    assert rlvr.compute_expr_preservation_penalty(["dyn-f", "pedal-start", "quarter", "C", "4"], ref_plain) == 0.0


def test_expr_preserve_penalty_erasure_and_preservation() -> None:
    ref = ["<schema:full>", "<dir>", "<text_span>", "dyn-f", "pedal-start", "quarter", "C", "4", "bar"]
    # Ref has 4 expr/text tokens: <dir>, <text_span>, dyn-f, pedal-start
    assert rlvr.count_expr_text_tokens(ref) == 4
    # Complete erasure -> -1.0
    assert math.isclose(rlvr.compute_expr_preservation_penalty(["quarter", "C", "4", "bar"], ref), -1.0)
    # Half dropped (2/4) -> -0.5
    assert math.isclose(rlvr.compute_expr_preservation_penalty(["<dir>", "dyn-f", "quarter", "C", "4"], ref), -0.5)
    # Exact preservation (4/4) -> 0.0
    assert rlvr.compute_expr_preservation_penalty(ref, ref) == 0.0
    # Over-emission (6/4) -> STILL 0.0 (zero bonus for hallucinating extra dynamics)
    hyp_over = ref + ["dyn-ff", "fermata"]
    assert rlvr.compute_expr_preservation_penalty(hyp_over, ref) == 0.0


def test_grpo_config_expr_preserve_default_and_cli() -> None:
    cfg = rlvr.GRPOTrainerConfig()
    assert cfg.expr_preserve_weight == 0.0
    ap = rlvr.build_arg_parser()
    args = ap.parse_args(["--expr-preserve-weight", "0.15"])
    assert math.isclose(args.expr_preserve_weight, 0.15)

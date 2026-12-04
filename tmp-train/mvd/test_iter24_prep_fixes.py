#!/usr/bin/env python3
"""CPU unit tests for Learn23-4k6k Improvement Wave 1 (Iter 24 Prep Fixes):
1. decode_flags.py: 8-staff orchestral measure 1 with 8 bar-rests does NOT false-trigger rest-loop break.
2. uni_omr_v2.py: UTF-8 syllable/token repetition breaker stops 1-tok x 3 and 2-tok x 3 loops cleanly.
3. train_uni_v2.py: STRATIFIED_FULLPAGE_WEIGHTS_V10_ITER24 sums to 1.0 & routes orchestral_8plus/printed_tails cleanly.
4. uni_omr.py: EXP-U02 online real-substrate Beer-Lambert transplanting works & prob=0.0 is bit-identical.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bekern_full  # noqa: E402
import decode_flags as DF  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
import uni_omr  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Learn23-4k6k-03: Orchestral 8-staff measure 1 must NOT trigger rest-loop break
# ---------------------------------------------------------------------------

def test_orchestral_8staff_measure1_does_not_trigger_rest_loop_break():
    cfg = DF.DecodeGuardConfig(max_consec_rest_bars=8)
    st = DF.DecodeGuardState(cfg, expected_sys_count=2.0)

    # Measure 1 of an 8-staff orchestral score: 8 staves each with `bar-rest`, terminated by 1 `bar`
    for s in range(8):
        if s > 0:
            st.update("<staff>")
        st.update("bar-rest")
    st.update("bar")

    assert st.consecutive_rest_bars == 8
    assert st.consecutive_pure_rest_bars == 1
    # CRITICAL: must NOT fire at measure 1!
    assert st.should_break_consec_rest_bar_loop() is False
    assert st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, sys_id=3) == {}

    # Measure 2: 7 resting staves + 1 pitched staff -> resets consecutive_pure_rest_bars to 0!
    for s in range(7):
        if s > 0:
            st.update("<staff>")
        st.update("bar-rest")
    st.update("<staff>")
    st.update("quarter")
    st.update("C")
    st.update("4")
    st.update("bar")
    assert st.consecutive_pure_rest_bars == 0
    assert st.should_break_consec_rest_bar_loop() is False

    # Genuine 8 consecutive whole-measure pure-rest bars STILL triggers on bar 8
    for m in range(7):
        st.update("bar-rest")
        st.update("bar")
        assert st.should_break_consec_rest_bar_loop() is False
    st.update("bar-rest")
    st.update("bar")
    assert st.consecutive_pure_rest_bars == 8
    assert st.should_break_consec_rest_bar_loop() is True


# ---------------------------------------------------------------------------
# 2. Learn23-4k6k-05: UTF-8 syllable/token repetition breaker
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw_text,expected_trimmed",
    [
        ("@0 Son Son Son ", "@0 Son"),
        ("@0 Son nen Son nen Son nen ", "@0 Son nen"),
        ("@0 Die Son nen strah len Son nen Son nen Son nen ", "@0 Die Son nen strah len Son nen"),
    ],
)
def test_utf8_text_span_syllable_repetition_breaker(monkeypatch, raw_text: str, expected_trimmed: str):
    cfg = UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        mtp_k=1,
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        use_text_aux_head=True,
        text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
    )
    model = UniOMRv2Net(cfg).eval()
    payload = list(raw_text.encode("utf-8")) + list(b"EXTRA NEVER REACHED") + [bekern_full.TEXT_EOS_ID]
    idx = {"i": 0}

    def _fake_decode_impl(cur, **kwargs):
        logits = torch.full((1, 1, bekern_full.TEXT_VOCAB_SIZE), -10.0)
        tok = payload[min(idx["i"], len(payload) - 1)]
        idx["i"] += 1
        logits[0, 0, tok] = 10.0
        return None, None, None, logits, kwargs.get("past_kvs")

    monkeypatch.setattr(model, "_decode_tokens_impl", _fake_decode_impl)
    monkeypatch.setattr(model, "precompute_cross_kv", lambda mem_b, coord_feat=None: {})

    out_bytes = model._decode_utf8_text_span(
        torch.zeros((1, 4, 64)),
        None,
        open_tok_id=bekern_full.FULL_TOKEN_TO_ID["<sys_lyr>"],
    )
    assert out_bytes[0] == bekern_full.TEXT_BOS_ID
    assert out_bytes[-1] == bekern_full.TEXT_EOS_ID
    decoded = bytes(out_bytes[1:-1]).decode("utf-8")
    assert decoded == expected_trimmed


# ---------------------------------------------------------------------------
# 3. Learn23-4k6k-06 + 02: v10_iter24 preset & bucket routing
# ---------------------------------------------------------------------------

def test_v10_iter24_preset_weights_and_bucket_routing():
    w = tv2.STRATIFIED_FULLPAGE_WEIGHTS_V10_ITER24
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    assert set(w.keys()) == {
        "real_hw_archival",
        "real_hw_pseudo",
        "synth_hw_3plus",
        "synth_hw_1_2",
        "orchestral_8plus",
        "printed_tails",
        "legacy_printed",
        "neg_control",
    }

    # CLI accepts --stratified-preset v10_iter24 & --real-substrate-*
    args = tv2.build_arg_parser().parse_args([
        "--stratified-preset", "v10_iter24",
        "--real-substrate-dir", "D:/tmp/substrates",
        "--real-substrate-prob", "0.40",
    ])
    assert args.stratified_preset == "v10_iter24"
    assert args.real_substrate_dir == "D:/tmp/substrates"
    assert args.real_substrate_prob == pytest.approx(0.40)

    eight_staves_bk = ["<schema:full> " + " ".join(["<staff-def> clef-G-2"] * 8) + " bar"]
    four_staves_bk = ["<schema:full> " + " ".join(["<staff-def> clef-G-2"] * 4) + " bar"]
    one_staff_bk = ["<schema:full> <staff-def> clef-G-2 bar"]

    pairs = [
        ("D:/tmp/real_hw/archival_p1.jpg", four_staves_bk, "real_hw_gold"),
        ("D:/tmp/real_hw_pseudo/rism_p1.jpg", four_staves_bk, "real_hw_pseudo"),
        ("D:/tmp/hw_sim/quartet_p1.png", four_staves_bk, "hw_sim"),
        ("D:/tmp/hw_sim/solo_p1.png", one_staff_bk, "hw_sim"),
        ("D:/tmp/iter24_orchestral_boost/sym_p1.png", four_staves_bk, "printed"),
        ("D:/tmp/printed/beethoven_sym9.png", eight_staves_bk, "printed"),
        ("D:/tmp/iter24_printed_tails/perc_p1.png", one_staff_bk, "printed"),
        ("D:/tmp/printed/chopin_p1.png", one_staff_bk, "printed"),
        ("D:/tmp/neg_control/chord_lyric_01.png", [], "neg_control"),
    ]
    sampler = tv2.ArchivalStratifiedFullPageSampler(pairs, preset="v10_iter24")
    bc = sampler.bucket_counts()
    assert bc["real_hw_archival"] == 1
    assert bc["real_hw_pseudo"] == 1
    assert bc["synth_hw_3plus"] == 1
    assert bc["synth_hw_1_2"] == 1
    assert bc["orchestral_8plus"] == 2  # both iter24_orchestral_boost AND 8-staff printed
    assert bc["printed_tails"] == 1
    assert bc["legacy_printed"] == 1
    assert bc["neg_control"] == 1


# ---------------------------------------------------------------------------
# 4. EXP-U02: Online Real-Substrate Transplanting (prob=0.0 bit-identical, prob=1.0 blends)
# ---------------------------------------------------------------------------

def test_exp_u02_online_real_substrate_transplanting(tmp_path: Path):
    # Create a clean white hw_sim page with dark ink lines
    clean_arr = np.full((128, 160, 3), 252, dtype=np.uint8)
    clean_arr[40:44, 20:140, :] = 20
    clean_arr[60:72, 50:62, :] = 15
    clean_p = tmp_path / "hw_sim_page_clean.png"
    Image.fromarray(clean_arr, mode="RGB").save(clean_p)

    # Create a warm parchment substrate JPEG in a substrate dir
    sub_dir = tmp_path / "substrates"
    sub_dir.mkdir()
    sub_arr = np.zeros((128, 160, 3), dtype=np.uint8)
    sub_arr[:, :, 0] = 225  # warm sepia R
    sub_arr[:, :, 1] = 205  # G
    sub_arr[:, :, 2] = 170  # B
    Image.fromarray(sub_arr, mode="RGB").save(sub_dir / "parchment_01.jpg", quality=95)

    bk_p = tmp_path / "s00.txt"
    bk_p.write_text("<schema:full> clef-G-2 quarter C 4 bar\n", encoding="utf-8")

    entry = {"image": str(clean_p), "bekerns": [str(bk_p)], "domain": "hw_sim", "bekern_version": "full", "layer_mask": 15}

    # prob=0.0 -> zero substrate blending, bit-identical to default
    ds_off = uni_omr.UniFullPageDataset(
        [entry], fullpage_max_dim=160, augment=False, multi_scale=False, bekern_full=True,
        real_substrate_dir=sub_dir, real_substrate_prob=0.0,
    )
    ds_def = uni_omr.UniFullPageDataset(
        [entry], fullpage_max_dim=160, augment=False, multi_scale=False, bekern_full=True,
    )
    assert torch.equal(ds_off[0]["image"], ds_def[0]["image"])

    # prob=1.0 -> Beer-Lambert blend onto warm parchment substrate (blue channel drops noticeably vs white!)
    ds_on = uni_omr.UniFullPageDataset(
        [entry], fullpage_max_dim=160, augment=False, multi_scale=False, bekern_full=True,
        real_substrate_dir=sub_dir, real_substrate_prob=1.0,
    )
    im_on = ds_on[0]["image"]
    im_off = ds_off[0]["image"]
    assert im_on.shape == im_off.shape
    assert not torch.equal(im_on, im_off)
    # Warm parchment has R > B on background pixels
    assert float(im_on[0].mean().item()) > float(im_on[2].mean().item()) + 0.10

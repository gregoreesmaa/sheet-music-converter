#!/usr/bin/env python3
"""CPU unit tests for Learn23 Fix Wave 2 (Learn23-01, Learn23-02/04, Learn23-05)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bekern_full  # noqa: E402
import decode_flags as DF  # noqa: E402
import eval_uni_northstar_infer as NS  # noqa: E402
import eval_uni_suite31 as E  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


# ---------------------------------------------------------------------------
# Learn23-05: Layer-3 UTF-8 text span max_len (640 for <sys_lyr>, 512 others)
# ---------------------------------------------------------------------------

def test_learn23_05_resolve_text_span_max_len():
    sys_lyr_id = bekern_full.FULL_TOKEN_TO_ID["<sys_lyr>"]
    assert UniOMRv2Net.resolve_text_span_max_len(sys_lyr_id) == 640
    for tag in ("<harm>", "<tempo>", "<dir>", "<reh>", "<fb>", "<part_name>"):
        tid = bekern_full.FULL_TOKEN_TO_ID[tag]
        assert UniOMRv2Net.resolve_text_span_max_len(tid) == 512
    assert UniOMRv2Net.resolve_text_span_max_len(None) == 512


def test_learn23_05_decode_utf8_span_exceeds_128_bytes(monkeypatch):
    """Verify _decode_utf8_text_span with default max_len=None decodes > 128 bytes without truncating."""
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

    # Emit 160 non-cyclic ASCII bytes followed by TEXT_EOS_ID
    payload = [33 + ((i * 7 + (i // 13)) % 90) for i in range(160)] + [bekern_full.TEXT_EOS_ID]
    step_idx = {"i": 0}

    def _fake_decode_impl(cur, **kwargs):
        logits = torch.full((1, 1, bekern_full.TEXT_VOCAB_SIZE), -10.0)
        tok = payload[min(step_idx["i"], len(payload) - 1)]
        step_idx["i"] += 1
        logits[0, 0, tok] = 10.0
        return None, None, None, logits, kwargs.get("past_kvs")

    monkeypatch.setattr(model, "_decode_tokens_impl", _fake_decode_impl)
    monkeypatch.setattr(model, "precompute_cross_kv", lambda mem_b, coord_feat=None: {})

    mem_b = torch.zeros((1, 4, 64))
    sys_lyr_id = bekern_full.FULL_TOKEN_TO_ID["<sys_lyr>"]
    out_bytes = model._decode_utf8_text_span(mem_b, None, open_tok_id=sys_lyr_id)
    # 1 TEXT_BOS + 160 payload bytes + 1 TEXT_EOS = 162 (would have been truncated at 129 before Learn23-05!)
    assert len(out_bytes) == 162
    assert out_bytes[0] == bekern_full.TEXT_BOS_ID
    assert out_bytes[-1] == bekern_full.TEXT_EOS_ID


# ---------------------------------------------------------------------------
# Learn23-02/04: Consecutive pure-rest-measure loop breaker
# ---------------------------------------------------------------------------

def test_learn23_02_consec_rest_bar_loop_breaker():
    # Default max_consec_rest_bars is 8
    cfg = DF.DecodeGuardConfig()
    assert cfg.max_consec_rest_bars == 8
    assert cfg.active is True

    # 1. Single-staff multirest loop (`bar-rest bar` x 8) breaks into <sys> when below expected_sys_count
    st = DF.DecodeGuardState(cfg, expected_sys_count=3.0, expected_from_sys_count_pred=True)
    st.update("clef-G-2")
    st.update("quarter")
    st.update("C")
    st.update("4")
    st.update("bar")
    for i in range(7):
        st.update("bar-rest")
        st.update("bar")
        assert st.should_break_consec_rest_bar_loop() is False, f"Should not fire at bar {i+1}"
    st.update("bar-rest")
    st.update("bar")
    assert st.should_break_consec_rest_bar_loop() is True
    pens = st.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, sys_id=3)
    assert pens[3] == pytest.approx(-cfg.consec_rest_loop_break_boost)
    assert pens[10] >= cfg.all_rest_penalty
    assert st.consec_rest_bar_loop_breaks == 1

    # 2. Pure `whole rest bar` loop (no literal `bar-rest` token!) also breaks at 8 -> <eos> when at expected_sys_count
    st2 = DF.DecodeGuardState(
        DF.DecodeGuardConfig(suppress_early_eos=True, max_consec_rest_bars=8),
        expected_sys_count=1.0,
    )
    for _ in range(8):
        st2.update("whole")
        st2.update("rest")
        st2.update("bar")
    assert st2.consecutive_pure_rest_bars == 8
    assert st2.should_break_consec_rest_bar_loop() is True
    pens2 = st2.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, sys_id=3)
    assert pens2[2] == pytest.approx(-30.0)

    # 3. Pitched note resets counter
    st2.update("quarter")
    st2.update("G")
    st2.update("4")
    st2.update("bar")
    assert st2.consecutive_pure_rest_bars == 0
    assert st2.should_break_consec_rest_bar_loop() is False

    # 4. max_consec_rest_bars=0 disables the guard
    cfg_off = DF.DecodeGuardConfig(max_consec_rest_bars=0)
    assert cfg_off.active is False
    st_off = DF.DecodeGuardState(cfg_off)
    for _ in range(15):
        st_off.update("bar-rest")
        st_off.update("bar")
    assert st_off.should_break_consec_rest_bar_loop() is False
    assert st_off.logit_penalties(eos_id=2, rest_ids=(10, 11), bar_rest_id=10, sys_id=3) == {}


# ---------------------------------------------------------------------------
# Learn23-01: Soft sys_count_pred overrun penalty
# ---------------------------------------------------------------------------

def test_learn23_01_soft_sys_overrun_penalty():
    # Default OFF
    assert DF.DecodeGuardConfig().soft_sys_overrun_penalty == 0.0

    # Opt-in 6.0 on clara-op17-3 (sys_count_pred=2.93, round=3 -> fires at emitted_systems >= 4)
    cfg = DF.DecodeGuardConfig(max_consec_rest_bars=0, soft_sys_overrun_penalty=6.0)
    assert cfg.active is True
    assert cfg.needs_expected_sys_count is True

    st = DF.DecodeGuardState(cfg, expected_sys_count=2.93, expected_from_sys_count_pred=True)
    st.update("C")  # emitted_systems = 1
    assert st.should_soft_penalize_sys() is False
    st.update("<sys>")  # 2
    assert st.should_soft_penalize_sys() is False
    st.update("<sys>")  # 3 (== round(2.93))
    assert st.should_soft_penalize_sys() is False
    st.update("<sys>")  # 4 (== round(2.93) + 1)
    assert st.should_soft_penalize_sys() is True
    pens = st.logit_penalties(eos_id=2, sys_id=3)
    assert pens == {3: 6.0}
    assert st.soft_sys_overrun_penalties == 1

    # Guard against 1-system pages (sys_count_pred < 1.5 never triggers)
    st_one = DF.DecodeGuardState(cfg, expected_sys_count=1.2, expected_from_sys_count_pred=True)
    st_one.update("C")
    st_one.update("<sys>")
    st_one.update("<sys>")
    assert st_one.should_soft_penalize_sys() is False
    assert st_one.logit_penalties(eos_id=2, sys_id=3) == {}


def test_learn23_cli_defaults_wired_in_both_eval_scripts():
    args_s31 = E.build_arg_parser().parse_args(["--ckpt", "dummy.pt"])
    assert args_s31.max_consec_rest_bars == 8
    assert args_s31.soft_sys_overrun_penalty == 0.0
    cfg_s31 = E._build_decode_guard_cfg(args_s31)
    assert cfg_s31 is not None
    assert cfg_s31.max_consec_rest_bars == 8
    assert cfg_s31.soft_sys_overrun_penalty == 0.0

    args_s31_soft = E.build_arg_parser().parse_args(
        ["--ckpt", "dummy.pt", "--soft-sys-overrun-penalty", "6.0", "--max-consec-rest-bars", "0"]
    )
    cfg_soft = E._build_decode_guard_cfg(args_s31_soft)
    assert cfg_soft is not None
    assert cfg_soft.max_consec_rest_bars == 0
    assert cfg_soft.soft_sys_overrun_penalty == 6.0

    args_ns = NS.build_args(["--ckpt", "dummy.pt", "--manifest", "m.json", "--pred-dir", "out"])
    assert args_ns.max_consec_rest_bars == 8
    assert args_ns.soft_sys_overrun_penalty == 0.0

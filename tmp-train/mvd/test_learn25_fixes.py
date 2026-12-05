#!/usr/bin/env python3
"""CPU unit tests for Learn25 0-CU export/decode bug fixes."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import bekern_full
import decode_flags


def test_bekern_full_strips_u26a0_warning_and_fffd_on_encode_and_decode():
    # Encode strips U+26A0 & U+FFFD from training targets
    ids = bekern_full.encode_text_span_utf8("dolce \u26a0 \ufffd", add_bos_eos=True)
    dec = bekern_full.decode_text_span_utf8(ids)
    assert "\u26a0" not in dec and "\ufffd" not in dec
    assert "dolce" in dec

    # Direct decode of raw UTF-8 bytes for U+26A0 (E2 9A A0) strips it cleanly
    raw_u26a0_ids = [bekern_full.TEXT_BOS_ID, 0xE2, 0x9A, 0xA0, bekern_full.TEXT_EOS_ID]
    assert bekern_full.decode_text_span_utf8(raw_u26a0_ids) == ""
    assert bekern_full.sanitize_decoded_text_span("Allegro \u26a0") == "Allegro"


def test_decode_flags_sys_count_pred_uses_safe_ceil_overrun():
    cfg = decode_flags.DecodeGuardConfig(safe_sys_ceil_overrun=2)
    assert cfg.active and cfg.needs_expected_sys_count
    # Fractional sys_count_pred = 3.2 -> ceil(3.2) + 2 = 6 (never truncates at 5!)
    st = decode_flags.DecodeGuardState(
        cfg, expected_sys_count=3.2, expected_from_sys_count_pred=True
    )
    for _ in range(4):
        st.update("C")
        st.update("bar")
        st.update("<sys>")
    assert st.emitted_systems == 5
    assert st.should_suppress_sys() is False
    st.update("C")
    st.update("bar")
    st.update("<sys>")
    assert st.emitted_systems == 6
    assert st.should_suppress_sys() is True

    # Non-sys_count_pred (visual fallback) does not trigger safe_sys_ceil_overrun
    st_vis = decode_flags.DecodeGuardState(
        cfg, expected_sys_count=3.2, expected_from_sys_count_pred=False
    )
    for _ in range(5):
        st_vis.update("C")
        st_vis.update("<sys>")
    assert st_vis.emitted_systems == 6
    assert st_vis.should_suppress_sys() is False

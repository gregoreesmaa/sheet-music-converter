#!/usr/bin/env python3
"""Targeted Round-1 regression tests for grammar.py, bar_kv_rewind.py, and text_decode_guards.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bar_kv_rewind  # noqa: E402
import bekern_full  # noqa: E402
import grammar  # noqa: E402
import text_decode_guards  # noqa: E402


def test_canonicalize_measure_voices_preserves_staff_boundary() -> None:
    """Multi-staff bars with voice-1/voice-2 on both staves must NEVER merge across <staff>."""
    toks = [
        "voice-2", "quarter", "E", "4",
        "voice-1", "quarter", "C", "4",
        "<staff>",
        "voice-2", "quarter", "G", "2",
        "voice-1", "quarter", "C", "3",
        "bar",
    ]
    got = grammar.canonicalize_measure_voices(toks)
    assert got == [
        "voice-1", "quarter", "C", "4",
        "voice-2", "quarter", "E", "4",
        "<staff>",
        "voice-1", "quarter", "C", "3",
        "voice-2", "quarter", "G", "2",
        "bar",
    ]
    # Also verify _record_completed_bar keeps <staff> intact in last_mv_bar_canon
    st = grammar.PrefixState(strict=False)
    for tok in ["clef-G-2", "key+0", "time-4-4"] + toks:
        st.step(tok)
    assert st.last_mv_bar_canon is not None
    assert "<staff>" in st.last_mv_bar_canon
    staff_pos = st.last_mv_bar_canon.index("<staff>")
    assert "C" in st.last_mv_bar_canon[:staff_pos]
    assert "3" in st.last_mv_bar_canon[staff_pos + 1 :]


def test_compute_bar_errors_1based_voice_indexing() -> None:
    """1-based PrefixState.opened ({1, 2}) must map to 0-based vcurs indices ({0, 1})."""
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE)
    t2i = bekern_full.FULL_TOKEN_TO_ID

    # Prime total_bars = 1 so opening anacrusis exemption does not mask underfill
    for tok in ("<schema:full>", "clef-G-2", "time-4-4", "whole", "C", "4"):
        mon.observe_token(t2i[tok])
    mon.observe_token(t2i["bar"])
    mon.commit_bar_close("bar")

    # Single-voice bar with explicit voice-1 and tie-stop (drains pending to 0.0 -> vcurs[0] = 2.0)
    for tok in ("voice-1", "half", "C", "4", "tie-stop"):
        mon.observe_token(t2i[tok])
    errs1 = mon.compute_bar_errors("bar")
    assert errs1["meter_err"] == pytest.approx(2.0, abs=1e-3)
    mon.commit_bar_close("bar")

    # 2-voice bar where voice-1 is underfilled (2.0 in 4/4) and voice-2 is full (4.0 in 4/4)
    for tok in ("voice-1", "half", "C", "4", "voice-2", "whole", "E", "4"):
        mon.observe_token(t2i[tok])
    errs2 = mon.compute_bar_errors("bar")
    assert errs2["meter_err"] == pytest.approx(2.0, abs=1e-3)
    assert errs2["voice_err"] == pytest.approx(2.0, abs=1e-3)


def test_bar_kv_rewind_excludes_bar_repeat_left_and_handles_post_octave_alter() -> None:
    assert "bar-repeat-left" not in bar_kv_rewind._BAR_CLOSE_TOKENS
    assert bar_kv_rewind._BAR_CLOSE_TOKENS == set(grammar.BAR_LIKES)

    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE)
    t2i = bekern_full.FULL_TOKEN_TO_ID
    for tok in ("<schema:full>", "clef-G-2", "time-4-4", "bar-repeat-left"):
        ev = mon.observe_token(t2i[tok])
        assert ev == "normal"

    # C4 (60) + a1 -> 61; D4 (62) + a-2 -> 60
    for tok in ("quarter", "C", "4", "a1", "quarter", "D", "4", "a-2"):
        mon.observe_token(t2i[tok])
    assert mon.cur_bar_all_pitches == [61, 60]
    assert mon.cur_bar_pitches_by_staff[0] == [61, 60]


def test_prefix_state_step_atomic_rollback_on_value_error() -> None:
    st = grammar.PrefixState(strict=True)
    for tok in ("clef-G-2", "key+0", "time-4-4", "quarter", "C", "4"):
        st.step(tok)

    snap_recent = list(st.recent)
    snap_sys = list(st.cur_sys_tokens)
    snap_bar = list(st.cur_bar_tokens)
    snap_toks_sys = st.tokens_in_system
    snap_toks_bar = st.tokens_since_bar
    snap_run_tok = st.run_tok
    snap_run_len = st.run_len

    # Invalid token: non-sequential voice-3 in strict mode
    with pytest.raises(ValueError):
        st.step("voice-3")

    assert st.recent == snap_recent
    assert st.cur_sys_tokens == snap_sys
    assert st.cur_bar_tokens == snap_bar
    assert st.tokens_in_system == snap_toks_sys
    assert st.tokens_since_bar == snap_toks_bar
    assert st.run_tok == snap_run_tok
    assert st.run_len == snap_run_len


def test_grammar_allowed_tuplet_n_time_den_multirest_and_capped_pending() -> None:
    vm = bekern_full.FULL_TOKEN_TO_ID

    # 1. MULTIREST_KW must be blocked while a tuplet is open
    st_mr = grammar.PrefixState(strict=False, vocab_map=vm)
    for tok in ("clef-G-2", "key+0", "time-4-4", "tuplet-start-3-2"):
        st_mr.step(tok)
    allow_mr, _ = st_mr.allowed()
    if grammar.MULTIREST_KW in vm:
        assert vm[grammar.MULTIREST_KW] not in allow_mr

    # 2. time-den (N/1) must set last_was_time=True before add_boundary() so second time-* is masked
    st_td = grammar.PrefixState(strict=False, vocab_map=vm)
    for tok in ("clef-G-2", "key+0", "time", "2", "/", "1"):
        st_td.step(tok)
    assert st_td.mode == "time-den"
    allow_td, _ = st_td.allowed()
    assert vm["time-4-4"] not in allow_td
    if grammar.TIME_KW in vm:
        assert vm[grammar.TIME_KW] not in allow_td

    # 3. tuplet-n must mirror tup-open-n temporary (comp_num, comp_val) push
    st_tn = grammar.PrefixState(strict=True, max_tuplet_depth=1, vocab_map=vm)
    for tok in ("clef-G-2", "key+0", "time-4-4", "tuplet-start", "3", "/", "2"):
        st_tn.step(tok)
    assert st_tn.mode == "tuplet-n"
    allow_tn, eos_tn = st_tn.allowed()
    assert eos_tn is False
    # max_tuplet_depth=1 -> nested tuplet start must be masked because pending is temporarily +1
    assert vm["tuplet-start-3-2"] not in allow_tn
    # State must be cleanly restored after allowed()
    assert st_tn.pending == 0
    assert st_tn.pend_spans == []

    # 4. Capped pending > 0 on a full bar must never deadlock (set(), False)
    st_cap = grammar.PrefixState(strict=True, vocab_map=vm)
    for tok in ("clef-G-2", "key+0", "time-4-4", "whole", "C", "4", "tie-stop"):
        st_cap.step(tok)
    assert st_cap.mode == "bound" and st_cap._bar_is_full()
    # Simulate bar_tok_capped with pending > 0 on a full bar
    st_cap.pending = 1
    st_cap.pend_spans.append((3, 2))
    st_cap.tokens_since_bar = st_cap._effective_max_tokens_per_bar()
    allow_cap, eos_cap = st_cap.allowed()
    assert allow_cap, "bar_tok_capped + pending > 0 on full bar must not deadlock"
    assert eos_cap is False
    assert vm[grammar.GRACE] in allow_cap
    # Also verify sys_capped with pending > 0 on a full bar
    st_cap.tokens_since_bar = 0
    st_cap.tokens_in_system = st_cap._effective_max_tokens_per_system()
    allow_syscap, eos_syscap = st_cap.allowed()
    assert allow_syscap, "sys_capped + pending > 0 on full bar must not deadlock"
    assert eos_syscap is False
    assert vm[grammar.GRACE] in allow_syscap


def test_utf8_automaton_o1_tail_parity_with_long_and_corrupted_prefixes() -> None:
    prefix = [text_decode_guards.DEFAULT_TEXT_BOS_ID] + list(("Õhtune äike € 𝄞 " * 50).encode("utf-8"))
    # At boundary
    m_bound = text_decode_guards.utf8_valid_next_byte_mask(prefix)
    assert m_bound[text_decode_guards.DEFAULT_TEXT_EOS_ID] is True
    # Mid 3-byte char (0xE0 requires 0xA0..0xBF)
    m_e0 = text_decode_guards.utf8_valid_next_byte_mask(prefix + [0xE0])
    assert m_e0[text_decode_guards.DEFAULT_TEXT_EOS_ID] is False
    assert m_e0[0xA0] is True and m_e0[0x80] is False
    # Corrupted 4+ stray continuation bytes reset to boundary
    m_corr = text_decode_guards.utf8_valid_next_byte_mask(prefix + [0x80, 0x80, 0x80, 0x80])
    assert m_corr[text_decode_guards.DEFAULT_TEXT_EOS_ID] is True


def test_round3_grammar_rest_tail_forbids_chord_and_time_den_atomic_rollback() -> None:
    st = grammar.PrefixState(strict=True)
    vm = st.vocab_map
    for tok in ("clef-G-2", "time-4-4", "rest", "quarter"):
        st.step(tok)
    assert st.mode == "rest-tail"
    allow, _ = st.allowed()
    assert vm[grammar.CHORD] not in allow, "rest-tail must not allow CHORD (add_boundary(placed=False))"

    # Atomic rollback on invalid follow-up after time-den '1' (N/1 fallthrough)
    vm_comp = dict(vm)
    for extra in (grammar.TIME_KW, grammar.SLASH, "1", "2", "3", "4", "8"):
        if extra not in vm_comp:
            vm_comp[extra] = len(vm_comp) + 4
    st2 = grammar.PrefixState(vocab_map=vm_comp, strict=True)
    st2.step("clef-G-2")
    st2.step(grammar.TIME_KW)
    st2.step("3")
    st2.step(grammar.SLASH)
    st2.step("1")
    assert st2.mode == "time-den"
    tsig_before = st2.tsig
    comp_num_before = st2.comp_num
    try:
        st2.step("BOGUS_INVALID_TOKEN")
        assert False, "Expected ValueError on invalid token after time-den '1'"
    except ValueError:
        pass
    assert st2.mode == "time-den"
    assert st2.tsig == tsig_before
    assert st2.comp_num == comp_num_before


def test_round3_remaining_beat_forbidden_chord_grace_and_active_tsig() -> None:
    st = grammar.PrefixState(strict=False)
    vm = st.vocab_map
    for tok in ("clef-G-2", "time-4-4", "whole", "C", "4"):
        st.step(tok)
    # Full bar: normally durations are forbidden
    forb_full = bar_kv_rewind._remaining_beat_forbidden_ids(st, vm)
    assert vm["quarter"] in forb_full

    # Inside chord mode (0-beat duration): must return empty set
    st_ch = st.copy()
    st_ch.step(grammar.CHORD)
    assert st_ch.mode == "chord"
    assert bar_kv_rewind._remaining_beat_forbidden_ids(st_ch, vm) == set()

    # Inside grace mode (0-beat duration): must return empty set
    st_gr = st.copy()
    st_gr.step(grammar.GRACE)
    assert st_gr.mode == "grace"
    assert bar_kv_rewind._remaining_beat_forbidden_ids(st_gr, vm) == set()

    # Polymeter: per-staff tsig_rat_by_staff read via _active_tsig()
    st_poly = grammar.PrefixState(strict=False)
    st_poly.step("clef-G-2")
    st_poly.tsig = None
    st_poly.tsig_rat = None
    st_poly.tsig_rat_by_staff[0] = (2, 1)  # 2 beats on staff 0
    forb_poly = bar_kv_rewind._remaining_beat_forbidden_ids(st_poly, vm)
    assert vm["whole"] in forb_poly
    assert vm["quarter"] not in forb_poly


def test_group_and_staff_def_forbid_bar_likes_and_restrict_group_symbols() -> None:
    """Scout 2/6: <group> restricts successors to _GROUP_SYMBOLS; <staff-def> & <schema:full> header forbid BAR_LIKES."""
    t2i = bekern_full.FULL_TOKEN_TO_ID
    st = bekern_full.BekernFullGrammarState(strict=False, allow_percussion_tab=True)
    st.step("<schema:full>")
    st.step("<group>")
    allow_grp, eos_grp = st.allowed()
    assert eos_grp is False
    expected_grp_ids = {t2i[s] for s in grammar._GROUP_SYMBOLS if s in t2i}
    assert allow_grp == expected_grp_ids
    for bt in grammar.BAR_LIKES:
        assert t2i[bt] not in allow_grp
    with pytest.raises(ValueError):
        st.step("bar")
    st.step("brace")

    st.step("<part>")
    st.step("<staff-def>")
    allow_sd, _ = st.allowed()
    for bt in grammar.BAR_LIKES:
        assert t2i[bt] not in allow_sd
    with pytest.raises(ValueError):
        st.step("bar")
    with pytest.raises(ValueError):
        st.step("bar-double")

    # Still in <schema:full> system header after clef/key/time: BAR_LIKES remain forbidden until a musical event
    for tok in ("clef-G-2", "key+0", "time-4-4"):
        st.step(tok)
    allow_hdr, _ = st.allowed()
    for bt in grammar.BAR_LIKES:
        assert t2i[bt] not in allow_hdr
    with pytest.raises(ValueError):
        st.step("bar")

    # Once a musical event is emitted, barline becomes legal again
    for tok in ("whole", "C", "4"):
        st.step(tok)
    allow_body, _ = st.allowed()
    assert t2i["bar"] in allow_body
    st.step("bar")


"""Regression test for P0 inference grammar fix: allow_percussion_tab=True in eval & bar_kv_rewind."""
from __future__ import annotations

import sys
from pathlib import Path

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_full
import bar_kv_rewind
import eval_uni_suite31


def _allowed_set(st: bekern_full.BekernFullGrammarState) -> set[int]:
    res = st.allowed()
    return set(res[0]) if isinstance(res, tuple) else set(res)


def _step_tokens(st: bekern_full.BekernFullGrammarState, toks: list[str]) -> None:
    for tok in toks:
        tid = bekern_full.FULL_TOKEN_TO_ID[tok]
        allowed = _allowed_set(st)
        assert tid in allowed, f"Token {tok!r} (id={tid}) was masked out!"
        st.step(tid)


def test_make_grammar_state_747_allows_percussion_and_tab():
    """eval_uni_suite31._make_grammar_state(747) must allow unpitched, nh-x, nh-slash, and TAB tokens."""
    st = eval_uni_suite31._make_grammar_state(bekern_full.FULL_VOCAB_SIZE, strict=False)
    assert isinstance(st, bekern_full.BekernFullGrammarState)
    assert st.music_state.allow_percussion_tab is True

    # 1. Percussion + jazz slash noteheads (unpitched, nh-x, nh-slash)
    _step_tokens(st, ["<schema:full>", "<part>", "<staff-def>", "clef-G-2", "key+0", "time-4-4", "voice-1"])
    allowed_before_note = _allowed_set(st)
    assert bekern_full.FULL_TOKEN_TO_ID["unpitched"] in allowed_before_note
    _step_tokens(st, ["unpitched", "quarter", "C", "5"])
    allowed_mods = _allowed_set(st)
    assert bekern_full.FULL_TOKEN_TO_ID["nh-x"] in allowed_mods
    assert bekern_full.FULL_TOKEN_TO_ID["nh-slash"] in allowed_mods
    _step_tokens(st, ["nh-x"])

    # 2. TAB string/fret tokens (str-1, fret-0)
    st_tab = eval_uni_suite31._make_grammar_state(bekern_full.FULL_VOCAB_SIZE, strict=False)
    _step_tokens(st_tab, ["<schema:full>", "<part>", "<staff-def>", "clef-G-2", "key+0", "time-4-4", "voice-1", "quarter", "E", "4"])
    allowed_tab_mods = _allowed_set(st_tab)
    assert bekern_full.FULL_TOKEN_TO_ID["str-1"] in allowed_tab_mods
    _step_tokens(st_tab, ["str-1"])
    assert bekern_full.FULL_TOKEN_TO_ID["fret-0"] in _allowed_set(st_tab)


def test_bar_anchor_monitor_allows_percussion_tab_and_default_preserved():
    """BarAnchorMonitor(747) must enable allow_percussion_tab=True while BekernFullGrammarState default stays False."""
    mon = bar_kv_rewind.BarAnchorMonitor(vocab_size=bekern_full.FULL_VOCAB_SIZE, strict=False)
    assert mon.grammar_state.music_state.allow_percussion_tab is True

    st_default = bekern_full.BekernFullGrammarState(strict=False)
    assert st_default.music_state.allow_percussion_tab is False

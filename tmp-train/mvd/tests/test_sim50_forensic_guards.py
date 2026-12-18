#!/usr/bin/env python3
"""Unit tests for Sim50 forensic inference & grammar guards (Package 2)."""
from __future__ import annotations

import sys
from pathlib import Path

MVD_DIR = Path(__file__).resolve().parent.parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_full as bf  # noqa: E402
import grammar  # noqa: E402


def test_bekern_full_sys_lyr_ngram_repeat_cap_forces_close():
    """Scout-6: runaway <sys_lyr> 3x consecutive 2-4 token n-gram repeat must force </text_span>."""
    st = bf.BekernFullGrammarState(strict=False)
    for tok in ["<schema:full>", "clef-G-2", "key+0", "time-4-4", "voice-1", "quarter", "C", "4", "bar", "<sys_lyr>"]:
        st.step(tok)
    # Emit 3 consecutive repeats of a 3-token byte/syllable pattern inside <sys_lyr>
    body_toks = [t for t in sorted(bf._LAYER3_BODY_SET) if not t.startswith("@")][:3]
    assert len(body_toks) == 3
    for _ in range(3):
        for bt in body_toks:
            st.step(bt)
    allowed_ids, eos_ok = st.allowed()
    assert eos_ok is False
    assert allowed_ids == {bf.TEXT_SPAN_CLOSE_TOKEN_ID}


def test_bekern_full_sys_lyr_onset_cap_forces_close():
    """Scout-6: runaway <sys_lyr> onset count exceeding max(40, 2 * sys_notes) forces </text_span>."""
    st = bf.BekernFullGrammarState(strict=False)
    for tok in ["<schema:full>", "clef-G-2", "key+0", "time-4-4", "voice-1", "quarter", "C", "4", "bar", "<sys_lyr>"]:
        st.step(tok)
    # 1 note in system -> onset_cap = max(40, 2*1) = 40; emit 40 distinct onset markers
    onset_tok = next(t for t in sorted(bf._LAYER3_BODY_SET) if t.startswith("@") or t.startswith("lyr-"))
    for _ in range(40):
        st.step(onset_tok)
    allowed_ids, eos_ok = st.allowed()
    assert eos_ok is False
    assert allowed_ids == {bf.TEXT_SPAN_CLOSE_TOKEN_ID}


def test_grammar_declared_staff_cap_opt_in_on_16_staff_orch():
    """Sim50-Scout-1 (sim50_08): opt-in enforce_declared_staff_cap=True on 16-staff T6_orch caps <staff> at 15."""
    st = grammar.PrefixState(strict=False, enforce_declared_staff_cap=True)
    assert st.enforce_declared_staff_cap is True
    for _ in range(16):
        st.step("clef-G-2")
    st.step("key+0")
    st.step("time-4-4")
    # Emit 15 <staff> separators (16 staves total) in bar 1 -> all 15 allowed!
    for s_idx in range(15):
        st.step("voice-1")
        st.step("bar-rest")
        st.step("<staff>")
    st.step("voice-1")
    st.step("bar-rest")
    # 16th <staff> separator (which would spawn a phantom 17th staff) MUST be blocked!
    allow_ids, _ = st.allowed()
    staff_id = st.vocab_map["<staff>"]
    assert staff_id not in allow_ids

    # Also verify BekernFullGrammarState forwards enforce_declared_staff_cap=True cleanly
    bf_st = bf.BekernFullGrammarState(strict=False, enforce_declared_staff_cap=True)
    assert bf_st.music_state.enforce_declared_staff_cap is True
